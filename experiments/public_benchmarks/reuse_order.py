"""Paired, order-rotated property-session timings on public reference-size streams."""

import json

import numpy as np
import pandas as pd

from .separation import solve


def main(root):
    out = root / "analysis"
    cfg = json.loads((root / "protocols/hierarchy.json").read_text())
    orders = json.loads((root / "protocols/reuse_order.json").read_text())
    ref = pd.read_csv(root / "observations/independent_optima.csv").set_index(
        ["base_id", "property_id", "objective"]
    )
    result = []
    for ii, path in enumerate(sorted((root / "matrices").glob("*.json"))):
        spec = json.loads(path.read_text(encoding="utf-8"))
        if spec["m"] != orders["m"]:
            continue
        with np.load(path.with_suffix(".npz")) as z:
            A = z["costs"]
            G = z["properties"]
            eff = z["weights"]
        ids = spec["property_ids"]
        full = A.max(axis=1)
        eligible = [j for j in range(G.shape[1]) if full[G[:, j]].min() < full[~G[:, j]].min()]
        for iw, (obj, w) in enumerate([("unit", np.ones(A.shape[1], int)), ("effort", eff)]):
            for jo, (label, ordering) in enumerate(
                [("forward", eligible), ("reverse", eligible[::-1])]
            ):
                for rep in range(orders["repeats"]):
                    arms = ["hybrid", "hybrid_reuse"]
                    if (ii + iw + jo + rep) % 2:
                        arms.reverse()
                    for mode in arms:
                        pool = {}
                        ncut = calls = checks = transfers = 0
                        wall = 0.0
                        for j in ordering:
                            C, s, _ = solve(A, G[:, j], w, mode, cfg, pool, ids[j])
                            expected = ref.loc[(spec["base_id"], ids[j], obj), "exact"]
                            assert s["lower_bound"] == s["upper_bound"] == expected
                            wall += s["wall_s"]
                            ncut += s["new_cuts"]
                            calls += s["adversary_calls"]
                            checks += s["transfer_tests"]
                            transfers += s["transferred"]
                        result.append(
                            dict(
                                base_id=spec["base_id"],
                                model=spec["model"],
                                objective=obj,
                                order=label,
                                repeat=rep,
                                mode=mode,
                                eligible=len(ordering),
                                wall_s=wall,
                                new_cuts=ncut,
                                adversary_calls=calls,
                                transfer_tests=checks,
                                transferred=transfers,
                            )
                        )
    tab = pd.DataFrame(result)
    tab.to_csv(out / "order_sensitivity.csv.gz", index=False)
    group = ["base_id", "model", "objective", "order", "mode"]
    med = (
        tab.groupby(group)
        .agg(
            median_s=("wall_s", "median"),
            calls=("adversary_calls", "first"),
            eligible=("eligible", "first"),
            new_cuts=("new_cuts", "first"),
        )
        .reset_index()
    )
    summ = med.groupby(["model", "objective", "order", "mode"]).agg(
        session_median_time_sum_s=("median_s", "sum"),
        streams=("base_id", "size"),
        queries=("eligible", "sum"),
        calls=("calls", "sum"),
        new_cuts=("new_cuts", "sum"),
    )
    summ.to_csv(out / "order_summary.csv")
    print(len(tab), "charged sessions")
