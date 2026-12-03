"""Solve signed facility and network queries under cardinality and weighted objectives."""

import gzip
import json
from time import perf_counter

import numpy as np
import pandas as pd

from sse import Canonical, cover, greedy

from .separation import encode, separated_rows, solve, weight


def run_input(path, root, cfg):
    meta = json.loads(path.read_text(encoding="utf-8"))
    with np.load(path.with_suffix(".npz")) as d:
        A = d["costs"]
        G = d["properties"]
        effort = d["weights"]
    assert (
        A.dtype.kind in "iu" and G.dtype == bool and effort.dtype.kind in "iu" and min(effort) > 0
    )
    n, m = A.shape
    assert G.shape == (n, len(meta["property_ids"])) and len(effort) == m and m == meta["m"]
    base = {k: meta[k] for k in ("base_id", "model", "source_id", "cluster_id", "seed", "m")}
    base["family_id"] = meta.get("family_id", meta["cluster_id"])
    queries = []
    methods = []
    traces = []
    prices = []
    pools = {key: {} for key in ["unit", "effort"]}
    for i, pid in enumerate(meta["property_ids"]):
        good = G[:, i]
        key = dict(**base, property_id=pid)
        if not good.any() or good.all():
            raise ValueError("empty property class")
        full = A.max(axis=1)
        p = int(full[good].min())
        n = int(full[~good].min())
        delta = n - p
        q = dict(
            **key,
            rho=delta / max(1, abs(p)),
            plus_full=p,
            minus_full=n,
            delta=delta,
            status="ELIGIBLE" if delta > 0 else "TIE" if delta == 0 else "OPPOSITE",
        )
        queries.append(q)
        if delta <= 0:
            continue
        t0 = perf_counter()
        canon = Canonical(A, good)
        rows = canon.rows(0)
        refprep = perf_counter() - t0
        t0 = perf_counter()
        sep = separated_rows(A, good, p)
        sepprep = perf_counter() - t0
        lex = effort + (int(effort.sum()) + 1)
        lex_s, lit = cover(rows, m, lex)
        lex_t, sit = cover(sep, m, lex)
        assert lit["status"] == sit["status"] == "OPTIMAL"
        price = dict(
            **key,
            min_k=len(lex_s),
            min_sep_k=len(lex_t),
            cheapest_min_k_effort=weight(lex_s, effort),
            cheapest_min_sep_k_effort=weight(lex_t, effort),
            lex_exact=json.dumps(lex_s),
            lex_separated=json.dumps(lex_t),
        )
        for label, w in [("unit", np.ones(m, dtype=np.int64)), ("effort", effort)]:
            labelkey = dict(**key, objective=label)
            reference = None
            for mode in cfg["exact_modes"]:
                if mode in ("canonical", "separated_opt", "separated_greedy"):
                    t0 = perf_counter()
                    if mode == "separated_greedy":
                        C = greedy(sep, m, w)
                        s = {"status": "CERTIFIED_FEASIBLE", "lb": None}
                    else:
                        C, s = cover(
                            rows if mode == "canonical" else sep,
                            m,
                            w,
                            time_limit=cfg["master_limit_s"],
                        )
                    wall = perf_counter() - t0 + (refprep if mode == "canonical" else sepprep)
                    if not C:
                        raise RuntimeError(f"reference solve failed {key} {mode} {s}")
                    metrics = dict(
                        status=s["status"],
                        lower_bound=s["lb"],
                        upper_bound=weight(C, w),
                        k=len(C),
                        wall_s=wall,
                    )
                    if mode == "canonical":
                        assert s["status"] == "OPTIMAL"
                        reference = weight(C, w)
                    if label == "effort" and mode in ("canonical", "separated_opt"):
                        assert s["status"] == "OPTIMAL"
                        price["effort_exact" if mode == "canonical" else "effort_sep"] = weight(
                            C, w
                        )
                        price["k_effort_opt" if mode == "canonical" else "k_effort_sep_opt"] = len(
                            C
                        )
                else:
                    C, metrics, trace = solve(
                        A, good, w, mode, cfg, pools[label] if mode == "hybrid_reuse" else None, pid
                    )
                    traces.extend(dict(**labelkey, mode=mode, **t) for t in trace)
                    assert metrics["lower_bound"] <= reference <= metrics["upper_bound"]
                    if metrics["status"] == "OPTIMAL":
                        assert metrics["upper_bound"] == reference
                verified = canon.strength(C)
                v = A[:, C].max(axis=1)
                assert verified["gamma"] > 0
                if mode.startswith("separated"):
                    assert v[~good].min() > p
                methods.append(
                    dict(
                        **labelkey,
                        mode=mode,
                        **metrics,
                        C=json.dumps(C),
                        gamma=verified["gamma"],
                        Lsep=int(v[~good].min()) - p,
                        worst_U=hex(encode(verified["U"])),
                        worst_plus=verified["vplus"],
                        worst_minus=verified["vminus"],
                        canonical_row=verified["x"],
                        canonical_threshold=verified["t"],
                    )
                )
        price.update(
            unit_saving=(price["min_sep_k"] - price["min_k"]) / price["min_sep_k"],
            effort_saving=(price["effort_sep"] - price["effort_exact"]) / price["effort_sep"],
        )
        prices.append(price)
    return queries, methods, traces, prices


def main(root):
    cfg = json.loads((root / "protocols/hierarchy.json").read_text())
    target = root / "observations"
    target.mkdir(parents=True, exist_ok=True)
    methods = []
    queries = []
    prices = []
    total = 0
    with gzip.open(target / "trace.jsonl.gz", "wt", encoding="utf-8", compresslevel=4) as f:
        for path in sorted((root / "matrices").glob("*.json")):
            q, v, t, h = run_input(path, root, cfg)
            queries += q
            methods += v
            prices += h
            for row in t:
                f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            total += 1
        if not total:
            raise RuntimeError("no public inputs")
    for name, tab in [("queries", queries), ("methods", methods), ("prices", prices)]:
        pd.DataFrame(tab).to_csv(target / (name + ".csv"), index=False)
    print(
        f"{total} public configurations, {len(queries)} properties, {len(methods)} evaluated method returns"
    )
