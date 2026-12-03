"""Independent endpoint-interval coverage, CP-SAT optima, and cross-property cut replay."""

import gzip
import json
from collections import Counter
from time import perf_counter

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model


def cols(bits):
    result = []
    while bits:
        low = bits & -bits
        result.append(low.bit_length() - 1)
        bits ^= low
    return result


def bits(col):
    return sum(1 << int(i) for i in col)


def exclusion(A, g, epsilon):
    """Each good row covers candidate t by closed intervals [bad_cost_s, good_cost_s + epsilon]."""
    rows = []
    pos = A[g]
    for neg in A[~g]:
        thresholds, lower = np.unique(neg, return_inverse=True)
        # Shift each row into its own contiguous histogram; upper index is exclusive.
        upper = np.searchsorted(thresholds, pos + epsilon, side="right")
        valid = upper > lower
        stride = len(thresholds) + 1
        offset = stride * np.arange(len(pos))[:, None]
        left = (offset + lower)[valid]
        right = (offset + upper)[valid]
        size = stride * len(pos)
        diff = np.bincount(left, minlength=size) - np.bincount(right, minlength=size)
        all_desirable = (diff.reshape(len(pos), stride).cumsum(axis=1)[:, :-1] > 0).all(axis=0)
        if all_desirable.any():
            tau = thresholds[np.flatnonzero(all_desirable)[-1]]
            rows.append(bits(np.flatnonzero(neg > tau)))
    return set(rows)


def cpsat(rows, w):
    model = cp_model.CpModel()
    z = [model.new_bool_var("s" + str(i)) for i in range(len(w))]
    model.add(sum(z) >= 1)
    for row in rows:
        model.add(sum(z[j] for j in cols(row)) >= 1)
    model.minimize(sum(int(w[j]) * z[j] for j in range(len(w))))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = 20
    status = solver.solve(model)
    assert status == cp_model.OPTIMAL
    return int(round(solver.objective_value))


def main(root):
    start = perf_counter()
    pub = root / "observations"
    query = pd.read_csv(pub / "queries.csv")
    methods = pd.read_csv(pub / "methods.csv")
    prices = pd.read_csv(pub / "prices.csv").set_index(["base_id", "property_id"])
    trace = {}
    with gzip.open(pub / "trace.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["event"] in ("transfer", "bad_completion"):
                trace.setdefault((r["base_id"], r["property_id"]), []).append(r)
    count = Counter()
    proofs = []
    for iid, tab in query.groupby("base_id"):
        path = root / "matrices" / (iid + ".npz")
        with np.load(path) as inp:
            A = inp["costs"]
            G = inp["properties"]
            w = inp["weights"]
        ids = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["property_ids"]
        for r in tab.itertuples():
            g = G[:, ids.index(r.property_id)]
            full = A.max(axis=1)
            p = int(full[g].min())
            n = int(full[~g].min())
            assert n - p == r.delta and p == r.plus_full and n == r.minus_full
            count["signed_queries"] += 1
            if r.status != "ELIGIBLE":
                assert n - p <= 0
                continue
            exact = exclusion(A, g, 0)
            separate = set(bits(np.flatnonzero(x > p)) for x in A[~g])
            gm = {}
            d = methods[(methods.base_id == iid) & (methods.property_id == r.property_id)]
            for obj, weights in [("unit", np.ones(len(w), int)), ("effort", w)]:
                e = cpsat(exact, weights)
                s = cpsat(separate, weights)
                count["independent_target_optima"] += 2
                proofs.append(
                    dict(
                        base_id=iid, property_id=r.property_id, objective=obj, exact=e, separated=s
                    )
                )
                for v in d[d.objective == obj].itertuples():
                    C = json.loads(v.C)
                    c = bits(C)
                    ww = sum(int(weights[j]) for j in C)
                    assert ww == v.upper_bound and all(c & row for row in exact)
                    target = s if v.mode.startswith("separated") else e
                    if v.status == "OPTIMAL":
                        assert ww == target
                    if pd.notna(v.lower_bound):
                        assert v.lower_bound <= target <= ww
                    assert v.gamma > 0
                    U = int(v.worst_U, 16)
                    sc = A[:, cols(U)].max(axis=1)
                    assert c & U == c and int(sc[~g].min()) - int(sc[g].min()) == v.gamma
                    # This witness gives an upper bound on Gamma; these inequality rows give its lower bound.
                    if v.gamma not in gm:
                        gm[v.gamma] = exclusion(A, g, int(v.gamma) - 1)
                    assert all(c & row for row in gm[v.gamma])
                    count["verified_strengths_and_certificates"] += 1
            for v in trace.get((iid, r.property_id), []):
                U = int(v["U"], 16)
                value = A[:, cols(U)].max(axis=1)
                opt = np.flatnonzero(value == min(value))
                assert (
                    not g[opt].all()
                    and bits(opt) == int(v["argmins"], 16)
                    and min(value) == v["global_value"]
                )
                if v["event"] == "bad_completion":
                    assert bits(json.loads(v["C"])) & U == bits(json.loads(v["C"]))
                count[v["event"] + "_replays"] += 1
            pr = prices.loc[(iid, r.property_id)]
            big = int(w.sum()) + 1
            assert cpsat(exact, w + big) == int(pr.min_k) * big + int(pr.cheapest_min_k_effort)
            assert cpsat(separate, w + big) == int(pr.min_sep_k) * big + int(
                pr.cheapest_min_sep_k_effort
            )
            count["lexicographic_checks"] += 2
    pd.DataFrame(proofs).to_csv(pub / "independent_optima.csv", index=False)
    info = dict(status="PASS", counts=dict(count), wall_s=perf_counter() - start)
    (pub / "audit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info), flush=True)
