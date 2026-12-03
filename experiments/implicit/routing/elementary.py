"""Complete elementary routing recourse, selectively queried after walk refinement."""

import gzip
import json
import warnings
from time import perf_counter

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix

from .policies import GOOD, PROPERTIES, classify, pick, prices, tol_evidence


@njit
def elementary_catalog(demand, mat, depot, Q):
    """Optimal tour for every capacity-feasible customer subset, in mask order."""
    n = len(demand)
    full = 1 << n
    index = np.zeros(full, np.int8)
    mass = np.zeros(full, np.int32)
    for j in range(n):
        index[1 << j] = j
    for mask in range(1, full):
        b = mask & -mask
        mass[mask] = mass[mask ^ b] + demand[index[b]]
    masks = np.flatnonzero(mass <= Q)
    N = len(masks)
    id_of = np.full(full, -1, np.int32)
    id_of[masks] = np.arange(N, dtype=np.int32)
    dp = np.full((N, n), 2**30, np.int32)
    pred = np.full((N, n), -1, np.int8)
    terminal = np.zeros(N, np.int8)
    cost = np.zeros(N, np.int32)
    ptr = np.zeros(N, np.int32)
    for ix in range(1, N):
        mask = masks[ix]
        rem = mask
        shortest = 2**30
        count = 0
        while rem:
            b = rem & -rem
            i = index[b]
            old = mask ^ b
            oid = id_of[old]
            count += 1
            if old == 0:
                v = mat[depot, i]
            else:
                other = old
                v = 2**30
                while other:
                    c = other & -other
                    j = index[c]
                    cand = dp[oid, j] + mat[j, i]
                    if cand < v:
                        v = cand
                        pred[ix, i] = j
                    other ^= c
            dp[ix, i] = v
            if v + mat[i, depot] < shortest:
                shortest = v + mat[i, depot]
                terminal[ix] = i
            rem ^= b
        cost[ix] = shortest + 35
        ptr[ix] = ptr[ix - 1] + count
    rows = np.empty(ptr[-1], np.int32)
    k = 0
    for mask in masks[1:]:
        while mask:
            b = mask & -mask
            rows[k] = index[b]
            k += 1
            mask ^= b
    return masks, id_of, terminal, pred, cost[1:], ptr, rows


def price_all(demand, mat, o, cfg):
    tic = perf_counter()
    n = len(demand)
    depot = n + o
    masks, ids, terminal, pred, cost, ptr, rows = elementary_catalog(demand, mat, depot, 80)
    A = csc_matrix((np.ones(len(rows)), rows, ptr), shape=(n, len(cost)))
    opening = 40 + 4 * o
    scale = 1000
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options")
        lp = linprog(
            cost,
            A_eq=A,
            b_eq=np.ones(n),
            bounds=(0, None),
            method="highs",
            options={"time_limit": cfg["complete_mip_time_s"], "threads": 1},
        )
        raw = lp.eqlin.marginals
        dual = (
            np.floor(scale * raw).astype(np.int64)
            if raw is not None and np.isfinite(raw).all()
            else np.zeros(n, np.int64)
        )
        slack = scale * cost.astype(np.int64) - np.add.reduceat(dual[rows], ptr[:-1])
        dual -= max(0, -int(slack.min()))
        slack = scale * cost.astype(np.int64) - np.add.reduceat(dual[rows], ptr[:-1])
        assert slack.min() >= 0
        lp_lb = opening - int((-int(dual.sum())) // scale)
        sol = milp(
            cost,
            integrality=np.ones(len(cost)),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(A, 1, 1),
            options={"threads": 1, "time_limit": cfg["complete_mip_time_s"], "mip_rel_gap": 0},
        )
    dual_mip = getattr(sol, "mip_dual_bound", None)
    mlb = (
        opening + int(np.ceil(dual_mip - 1e-6))
        if dual_mip is not None and np.isfinite(dual_mip)
        else None
    )
    lb = max(lp_lb, mlb if mlb is not None else lp_lb)
    routes = []
    ub = None
    if sol.x is not None and np.max(abs(sol.x - np.rint(sol.x))) < 1e-6:
        use = sol.x > 0.5
        assert (A[:, use].sum(axis=1) == 1).all()
        ub = opening + int(cost[use].sum())
        for j in np.flatnonzero(use):
            mask = int(masks[j + 1])
            end = int(terminal[j + 1])
            route = []
            while mask:
                route.append(end)
                old = int(ids[mask])
                mask ^= 1 << end
                end = int(pred[old, end])
            routes.append(route)
        assert ub >= lb
    if sol.status == 0:
        assert ub == lb
    return dict(
        kind="COMPLETE_HELD_KARP_PARTITION",
        solver_status=int(sol.status),
        seconds=perf_counter() - tic,
        columns=len(cost),
        dual_scaled=dual.tolist(),
        dual_scale=scale,
        lp_integer_lb=lp_lb,
        mip_lb=mlb,
        lb=lb,
        ub=ub,
        routes=routes,
    )


def run(root):
    cfg = json.loads((root / "settings/elementary.json").read_text())
    out = root / "records/routing"
    previous = pd.read_csv(out / "hard_runs.csv")
    with gzip.open(out / "hard_calls.jsonl.gz", "rt", encoding="utf8") as f:
        old = [json.loads(s) for s in f]
    runs = []
    props = []
    t = perf_counter()
    elementary_catalog(np.array([12, 15], np.int32), np.zeros((5, 5), np.int64), 2, 80)
    compile_s = perf_counter() - t
    with gzip.open(out / "escalation_calls.jsonl.gz", "wt", encoding="utf8") as f:
        for r in previous[previous.n == 20].itertuples():
            base = r.base_id
            arm = r.arm
            m = int(r.m)
            with np.load(root / "records/routing" / (base + "_initial.npz")) as a:
                L = a["lb"]
                H = a["ub"]
            for e in old:
                if e["base_id"] != base or e["arm"] != arm:
                    continue
                o = e["depot"]
                s = e["scenario"]
                L[o, s] = max(L[o, s], e["lb"])
                H[o, s] = min(H[o, s], e["ub"])
            with np.load(root / "models/routing" / f"route_{r.source}_20_model.npz") as a:
                dem = a["demand"]
                dist = a["base_distance"]
                zones = a["zones"]
                toll = a["tolls"]
            ids = np.random.default_rng(
                [991371, ["syn73101", "syn73102", "syn73103", "R101", "C101"].index(r.source)]
            ).permutation(3 * m)
            seen = np.zeros_like(H, bool)
            count = 0
            k = 0
            exact = 0
            status0 = 0
            beg = perf_counter()
            proofdata = {}
            while True:
                cert = [classify(L, H, g) for g in GOOD]
                for h, cc in enumerate(cert):
                    if cc["status"] in ("OPTIMAL", "INELIGIBLE") and h not in proofdata:
                        proofdata[h] = (count, perf_counter() - beg)
                if (
                    len(proofdata) == 2
                    or count >= cfg["max_exact_attempts_per_config_arm"]
                    or perf_counter() - beg >= cfg["extra_wall_limit_s"]
                ):
                    break
                if arm == "ADAPTIVE":
                    cell = pick(L, H, seen, GOOD)
                else:
                    cell = None
                    while k < len(ids):
                        o, s = divmod(int(ids[k]), m)
                        k += 1
                        if H[o, s] > L[o, s]:
                            cell = (o, s)
                            break
                if cell is None:
                    break
                o, s = cell
                seen[o, s] = True
                count += 1
                mat = prices(dist, zones, toll[s])
                ev = price_all(dem[s], mat, o, cfg)
                oldl, oldu = int(L[o, s]), int(H[o, s])
                L[o, s] = max(oldl, ev["lb"])
                if ev["ub"] is not None:
                    H[o, s] = min(oldu, ev["ub"])
                assert L[o, s] <= H[o, s]
                exact += int(L[o, s] == H[o, s])
                status0 += int(ev["solver_status"] == 0)
                f.write(
                    json.dumps(
                        dict(
                            base_id=base,
                            arm=arm,
                            call=count,
                            depot=o,
                            scenario=s,
                            old_lb=oldl,
                            old_ub=oldu,
                            **ev,
                        ),
                        default=tol_evidence,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            delta = perf_counter() - beg
            f.flush()
            runs.append(
                dict(
                    base_id=base,
                    arm=arm,
                    source=r.source,
                    previous_calls=r.calls,
                    previous_wall_s=r.total_s,
                    complete_attempts=count,
                    exact_new_cells=exact,
                    optimal_mip_statuses=status0,
                    extra_wall_s=delta,
                    combined_wall_s=r.total_s + delta,
                    previous_resolved=r.resolved,
                    resolved=len(proofdata),
                    compilation_once_s=compile_s,
                )
            )
            for i, cc in enumerate(cert):
                props.append(
                    dict(
                        base_id=base,
                        source=r.source,
                        arm=arm,
                        property_id=PROPERTIES[i],
                        **cc,
                        additional_calls_to_resolution=proofdata[i][0] if i in proofdata else None,
                    )
                )
            pd.DataFrame(runs).to_csv(out / "escalation_runs.csv", index=False)
            pd.DataFrame(props).to_csv(out / "escalation_properties.csv", index=False)
            print(
                base,
                arm,
                count,
                "extra calls",
                exact,
                "exact",
                len(proofdata),
                "resolved",
                round(delta, 2),
                "s",
                flush=True,
            )
