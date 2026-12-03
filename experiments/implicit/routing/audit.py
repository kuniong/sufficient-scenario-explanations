"""Independent certificate and recourse replay for the adaptive studies."""

import gzip
import json
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations
from time import perf_counter

import numpy as np
import pandas as pd
from numba import njit
from ortools.sat.python import cp_model


@njit
def reverse_price(mat, dem, dual, o, Q, scale):
    """Remaining-capacity suffix Bellman recursion with optional depot return."""
    n = len(dem)
    root = n + o
    low = np.empty((Q + 1, n), np.int64)
    next_low = np.empty_like(low)
    runner = np.empty_like(low)
    for q in range(Q + 1):
        for i in range(n):
            val = scale * mat[i, root]
            alt = 2**56
            idx = -1
            for j in range(n):
                if j == i or dem[j] > q:
                    continue
                cap = q - dem[j]
                tail = runner[cap, j] if next_low[cap, j] == i else low[cap, j]
                v = scale * mat[i, j] - dual[j] + tail
                if v < val:
                    val, alt, idx = v, val, j
                elif v < alt:
                    alt = v
            low[q, i] = val
            runner[q, i] = alt
            next_low[q, i] = idx
    value = 2**56
    for i in range(n):
        if dem[i] <= Q:
            value = min(value, scale * (35 + mat[root, i]) - dual[i] + low[Q - dem[i], i])
    return value


def cp_cell(mat, d, o, Q):
    n = len(d)
    depot = n + o
    mod = cp_model.CpModel()
    by = [[] for j in d]
    cost = []
    bits = []
    for k in range(1, min(n, Q // int(d.min())) + 1):
        for group in combinations(range(n), k):
            if sum(int(d[i]) for i in group) > Q:
                continue
            distances = [
                sum(int(mat[a, b]) for a, b in zip((depot,) + t, t + (depot,)))
                for t in permutations(group)
            ]
            bit = mod.new_bool_var("")
            bits.append(bit)
            cost.append(35 + min(distances))
            for i in group:
                by[i].append(bit)
    for variables in by:
        mod.add_exactly_one(variables)
    mod.minimize(cp_model.LinearExpr.weighted_sum(bits, cost))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = 12
    result = solver.solve(mod)
    assert result == cp_model.OPTIMAL
    return 40 + 4 * o + sum(v * solver.value(b) for v, b in zip(cost, bits))


def prefix_scores(pos, neg, good, C):
    m = pos.shape[1]
    singles = np.full(m, 2**60, np.int64)
    worst = 2**60
    for row in neg[~good]:
        for t in np.unique(row):
            U = row <= t
            v = int(t - pos[good][:, U].max(axis=1).min())
            singles[U] = np.minimum(singles[U], v)
            if C and U[C].all():
                worst = min(worst, v)
    return singles, worst


def independently_check_initial(a, m, Q, lo, hi):
    n = a["demand"].shape[1]
    orders = a["orders"]
    mats = []
    for s, d in enumerate(a["demand"][:m]):
        mat = a["base_distance"].copy()
        for k, reg in enumerate(a["zones"]):
            mat += int(a["tolls"][s, k]) * np.logical_xor(reg[:, None], reg[None, :])
        mats.append(mat)
        for o in range(3):
            depot = n + o
            site = 40 + 4 * o
            minvehicles = (int(d.sum()) + Q - 1) // Q
            demands = (
                np.logical_xor(a["strip_right"][:, :n], a["strip_right"][:, depot, None]).astype(
                    np.int64
                )
                @ d
            )
            strip = int(
                2
                * np.dot(
                    (demands + Q - 1) // Q,
                    a["strip_width"] + a["strip_is_wall"] * a["tolls"][s, a["strip_axis"]],
                )
            )
            radial = (int(2 * d @ mat[depot, :n]) + Q - 1) // Q
            edges = mat[:n, :n].copy()
            np.fill_diagonal(edges, 10**7)
            two = np.sort(np.column_stack((edges, mat[:n, depot], mat[:n, depot])), axis=1)[:, :2]
            degree = (
                int(two.sum()) + 2 * int(np.sort(mat[:n, depot])[:minvehicles].sum()) + 1
            ) // 2
            assert lo[o, s] == site + 35 * minvehicles + max(strip, radial, degree)
            # Reverse giant-tour split DP, independent of forward origination.
            best_full = 10**9
            for order in orders[o]:
                v = np.zeros(n + 1, dtype=np.int64)
                for j in range(n - 1, -1, -1):
                    load = 0
                    seg = 0
                    last = depot
                    ans = 10**9
                    for k in range(j, n):
                        i = order[k]
                        load += int(d[i])
                        if load > Q:
                            break
                        seg += int(mat[last, i])
                        last = i
                        ans = min(ans, 35 + seg + int(mat[i, depot]) + v[k + 1])
                    v[j] = ans
                best_full = min(best_full, v[0])
            assert hi[o, s] == site + best_full
    return mats


def audit(root, group, quick=False):
    tic = perf_counter()
    out = root / "records/routing"
    runs = pd.read_csv(out / (group + "_runs.csv"))
    props = pd.read_csv(out / (group + "_properties.csv"))
    with gzip.open(out / (group + "_calls.jsonl.gz"), "rt", encoding="utf8") as f:
        evidence = [json.loads(line) for line in f]
    totals = Counter()
    meta = []
    truth = {}
    certificates = []
    used_models = set()
    for base, r in runs.groupby("base_id", sort=False):
        item = r.iloc[0]
        src = item.source
        n = int(item.n)
        Q = int(item.Q)
        m = int(item.m)
        filename = f"route_{src}_{n}_model.npz"
        path = root / "models/routing" / filename
        if filename not in used_models:
            meta.append(dict(model=filename, sha256=sha256(path.read_bytes()).hexdigest()))
            used_models.add(filename)
        with np.load(path) as d:
            a = {k: d[k] for k in d.files}
        with np.load(root / "records/routing" / (base + "_initial.npz")) as bound:
            raw_L = bound["lb"]
            raw_H = bound["ub"]
        mats = independently_check_initial(a, m, Q, raw_L, raw_H)
        totals["initial_cell_bounds"] += 3 * m
        for arm in r.arm:
            lo = raw_L.copy()
            hi = raw_H.copy()
            trace = [v for v in evidence if v["base_id"] == base and v["arm"] == arm]
            assert len(trace) == r.loc[r.arm == arm, "calls"].item()
            charged = set()
            for num, ev in enumerate(trace, 1):
                o = ev["depot"]
                s = ev["scenario"]
                d = a["demand"][s]
                mat = mats[s]
                assert ev["call"] == num and (o, s) not in charged
                charged.add((o, s))
                plan = ev["routes"]
                depot = n + o
                if ev["ub"] is not None:
                    assert sorted(i for path in plan for i in path) == list(range(n))
                    assert all(d[path].sum() <= Q for path in plan)
                    val = (
                        40
                        + 4 * o
                        + 35 * len(plan)
                        + sum(
                            int(mat[i, j]) for t in plan for i, j in zip([depot] + t, t + [depot])
                        )
                    )
                    assert val == ev["ub"]
                    hi[o, s] = min(hi[o, s], val)
                    totals["feasible_routesets_replayed"] += 1
                if group == "hard":
                    dual = np.asarray(ev["dual_scaled"], np.int64)
                    scale = ev["scale"]
                    red = reverse_price(mat, d, dual, o, Q, scale)
                    assert red == ev["minimum_reduced_cost"] and red >= 0
                    assert ev["lb"] == 40 + 4 * o - int((-dual.sum()) // scale)
                    totals["independent_qroute_dual_proofs"] += 1
                elif not quick:
                    key = src, o, s
                    if key not in truth:
                        truth[key] = cp_cell(mat, d, o, Q)
                        totals["independent_cp_sat_optima"] += 1
                    assert ev["ub"] >= truth[key] >= ev["lb"]
                if ev["lb"] is not None:
                    lo[o, s] = max(lo[o, s], ev["lb"])
                assert lo[o, s] <= hi[o, s]
            for p in props[(props.base_id == base) & (props.arm == arm)].itertuples():
                g = np.array([True, False, p.property_id == "exclude_1"])
                plo = int(lo[g].max(axis=1).min())
                phi = int(hi[g].max(axis=1).min())
                nlo = int(lo[~g].max(axis=1).min())
                nhi = int(hi[~g].max(axis=1).min())
                assert (plo, phi, nlo, nhi) == (p.vplus_lb, p.vplus_ub, p.vminus_lb, p.vminus_ub)
                C = json.loads(p.C)
                if p.status == "INELIGIBLE":
                    assert nhi <= plo
                elif p.status == "UNKNOWN_SIGN":
                    assert nlo <= phi and nhi > plo
                else:
                    assert nlo > phi and len(C) == p.kappa_ub
                    _, sg = prefix_scores(hi, lo, g, C)
                    assert sg > 0
                    if p.kappa_lb == 2:
                        assert prefix_scores(lo, hi, g, C)[0].max() <= 0
                    if p.status == "OPTIMAL":
                        assert p.kappa_lb == len(C)
                totals["independently_verified_terminal_queries"] += 1
                if group == "reference" and not quick:
                    # All eager costs will have an independent CP-SAT check
                    # when the other arms for this case have been processed.
                    certificates.append((src, m, p.property_id, p.status, C))
    if group == "reference" and not quick:
        for src, m, pname, classification, C in certificates:
            v = np.array([[truth[src, o, s] for s in range(m)] for o in range(3)])
            g = np.array([True, False, pname == "exclude_1"])
            full = v.max(axis=1)
            gap = int(full[~g].min() - full[g].min())
            if gap <= 0:
                assert classification == "INELIGIBLE"
            else:
                singles, gamma = prefix_scores(v, v, g, C)
                assert (
                    gamma > 0
                    and classification == "OPTIMAL"
                    and len(C) == (1 if max(singles) > 0 else 2)
                )
            totals["agreements_with_fully_exact_matrix"] += 1
    summary = dict(status="PASS", **dict(totals), wall_s=perf_counter() - tic, quick=quick)
    if not quick:
        (out / (group + "_audit.json")).write_text(json.dumps(summary, indent=2), encoding="utf8")
        pd.DataFrame(meta).to_csv(out / (group + "_model_hashes.csv"), index=False)
    print(summary)
    return summary
