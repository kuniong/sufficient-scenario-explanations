"""Evaluate four full-margin endpoints on the public models."""

import gzip
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sse import Canonical


def association(frame, endpoint):
    sample = frame[["rho", endpoint]].dropna()
    if len(sample) < 3 or sample.nunique().min() <= 1:
        return None
    return float(spearmanr(sample.rho, sample[endpoint]).statistic)


def run(root):
    cfg = json.loads((root / "protocols/margin_replication.json").read_text())
    out = root / "analysis"
    prices = pd.read_csv(root / "observations/prices.csv")
    signed = pd.read_csv(root / "observations/queries.csv")
    joins = ["base_id", "property_id"]
    eligible = prices.merge(signed[joins + ["rho"]], on=joins, validate="one_to_one")
    records = []
    with gzip.open(out / "margin_triples.jsonl.gz", "wt", encoding="utf8") as log:
        for path in sorted((root / "matrices").glob("*.json")):
            meta = json.loads(path.read_text())
            if meta["m"] != cfg["m"]:
                continue
            with np.load(path.with_suffix(".npz")) as archive:
                A, G = archive["costs"], archive["properties"]
            rng = np.random.default_rng([cfg["seed"], meta["seed"]])
            sets = [
                np.sort(rng.choice(meta["m"], cfg["set_size"], replace=False))
                for _ in range(cfg["draws"])
            ]
            for row in eligible[eligible.base_id == meta["base_id"]].itertuples():
                good = G[:, meta["property_ids"].index(row.property_id)]
                oracle = Canonical(A, good)
                failures, reversed_successes = 0, 0
                for trial, C in enumerate(sets):
                    costs = A[:, C].max(axis=1)
                    delta = int(costs[~good].min() - costs[good].min())
                    witness = oracle.strength(C)
                    gamma = witness["gamma"]
                    assert gamma <= delta
                    failures += int(delta <= 0)
                    reversed_successes += int(delta > 0 and gamma <= 0)
                    log.write(
                        json.dumps(
                            dict(
                                base_id=row.base_id,
                                property_id=row.property_id,
                                trial=trial,
                                C=C.tolist(),
                                delta=delta,
                                gamma=gamma,
                                worst_U=hex(sum(1 << int(s) for s in witness["U"])),
                            )
                        )
                        + "\n"
                    )
                success = len(sets) - failures
                records.append(
                    dict(
                        base_id=row.base_id,
                        property_id=row.property_id,
                        model=row.model,
                        family=row.family_id,
                        rho=row.rho,
                        minimum_k=row.min_k,
                        separated_ratio=row.min_sep_k / row.min_k,
                        draws=len(sets),
                        initial_failures=failures,
                        initially_successful=success,
                        defeated_after_success=reversed_successes,
                        initial_failure_rate=failures / len(sets),
                        conditional_failure_rate=reversed_successes / success if success else None,
                    )
                )
    queries = pd.DataFrame(records)
    queries.to_csv(out / "margin_query_rates.csv", index=False)
    summary = []
    for model, frame in queries.groupby("model"):
        for endpoint in [
            "minimum_k",
            "separated_ratio",
            "initial_failure_rate",
            "conditional_failure_rate",
        ]:
            values = [
                association(frame[frame.family != family], endpoint)
                for family in frame.family.unique()
            ]
            finite = [x for x in values if x is not None]
            summary.append(
                dict(
                    model=model,
                    endpoint=endpoint,
                    eligible=len(frame),
                    defined=frame[endpoint].count(),
                    families=frame.family.nunique(),
                    spearman=association(frame, endpoint),
                    deletion_min=min(finite, default=None),
                    deletion_max=max(finite, default=None),
                )
            )
    pd.DataFrame(summary).to_csv(out / "margin_associations.csv", index=False)
    print(
        queries.groupby("model")[
            ["draws", "initial_failures", "initially_successful", "defeated_after_success"]
        ]
        .sum()
        .to_string()
    )
    print(pd.DataFrame(summary).to_string(index=False))
