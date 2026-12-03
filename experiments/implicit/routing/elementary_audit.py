"""Independent enumeration of elementary tours for the escalation subset."""

import gzip
import json
from time import perf_counter

import numpy as np
import pandas as pd
from numba import njit
from ortools.sat.python import cp_model

from .audit import prefix_scores


@njit
def enumerate_tours(d, mat, depot, capacity):
    # Explicit depth-first traversal of all feasible tour orders. No Held遯ｶ驕ｩarp
    # recurrence or primary algorithm cost is used in this checker.
    n = len(d)
    full = 1 << n
    best = np.full(full, 2**29, np.int32)
    nxt = np.zeros(n + 1, np.int32)
    masks = np.zeros(n + 1, np.int32)
    mass = np.zeros(n + 1, np.int32)
    cost = np.zeros(n + 1, np.int32)
    last = np.full(n + 1, depot, np.int32)
    depth = 0
    while depth >= 0:
        v = nxt[depth]
        if v == n:
            depth -= 1
            continue
        nxt[depth] += 1
        bit = 1 << v
        p = masks[depth]
        if (p & bit) or mass[depth] + d[v] > capacity:
            continue
        mask = p | bit
        c = cost[depth] + mat[last[depth], v]
        best[mask] = min(best[mask], c + mat[v, depot] + 35)
        mass[depth + 1] = mass[depth] + d[v]
        cost[depth + 1] = c
        masks[depth + 1] = mask
        last[depth + 1] = v
        depth += 1
        nxt[depth] = 0
    return best


@njit
def partition_within(remaining, budget, order, starts, route_ids, masks, rc, failed):
    """Exhaust exact covers subject to a scaled reduced-cost budget."""
    if not remaining:
        return True
    if budget <= failed[remaining]:
        return False
    pivot = 0
    for customer in order:
        if remaining & (1 << customer):
            pivot = customer
            break
    for k in range(starts[pivot], starts[pivot + 1]):
        j = route_ids[k]
        if rc[j] > budget:
            break
        if masks[j] & remaining == masks[j]:
            if partition_within(
                remaining ^ masks[j], budget - rc[j], order, starts, route_ids, masks, rc, failed
            ):
                return True
    failed[remaining] = budget
    return False


def verify_integer_lb(masks, rc, dual_sum, target, scale, n):
    # For an exact partition all customer duals occur precisely once.
    # A better integer solution would leave this much nonnegative slack.
    budget = int(scale * (target - 1) - dual_sum)
    if budget < 0:
        return
    eligible = np.flatnonzero(rc <= budget)
    eligible = eligible[np.argsort(rc[eligible], kind="stable")]
    by_customer = [eligible[(masks[eligible] >> i) & 1 != 0] for i in range(n)]
    counts = np.array([len(rows) for rows in by_customer])
    starts = np.r_[0, np.cumsum(counts)]
    assert not partition_within(
        (1 << n) - 1,
        budget,
        np.argsort(counts),
        starts,
        np.concatenate(by_customer),
        masks,
        rc,
        np.full(1 << n, -1, np.int64),
    )


def verify(root, quick=False):
    out = root / "records/routing"
    started = perf_counter()

    def evidence(name):
        with gzip.open(out / name, "rt", encoding="utf8") as f:
            return [json.loads(x) for x in f]

    old = evidence("hard_calls.jsonl.gz")
    current = evidence("escalation_calls.jsonl.gz")
    props = pd.read_csv(out / "escalation_properties.csv")
    runs = pd.read_csv(out / "escalation_runs.csv")
    cert_count = 0
    visited = 0
    matches = 0
    subset = []
    opt = 0
    integer_checked = 0
    cache = {}
    for run in runs.itertuples():
        base = run.base_id
        arm = run.arm
        src = run.source
        with np.load(root / "records/routing" / (base + "_initial.npz")) as f:
            lower = f["lb"]
            h = f["ub"]
            l_rational = lower.copy()
        with np.load(root / "models/routing" / f"route_{src}_20_model.npz") as f:
            dem = f["demand"]
            geom = f["base_distance"]
            tolls = f["tolls"]
            zones = f["zones"]
        for x in old:
            if x["base_id"] == base and x["arm"] == arm:
                o = x["depot"]
                s = x["scenario"]
                lower[o, s] = max(lower[o, s], x["lb"])
                l_rational[o, s] = lower[o, s]
                h[o, s] = min(h[o, s], x["ub"])
        for x in current:
            if x["base_id"] != base or x["arm"] != arm:
                continue
            o = x["depot"]
            s = x["scenario"]
            d = dem[s]
            opening = 40 + 4 * o
            mat = geom + sum(
                np.not_equal(z[:, None], z[None, :]) * int(t) for t, z in zip(tolls[s], zones)
            )
            key = (src, o, s)
            if key not in cache:
                allcost = enumerate_tours(d, mat, 20 + o, 80)
                masks = np.flatnonzero(allcost < 2**29)
                cache[key] = masks, allcost[masks]
            masks, cost = cache[key]
            assert x["columns"] == len(masks)
            dual = np.asarray(x["dual_scaled"], dtype=np.int64)
            scale = x["dual_scale"]
            left = np.zeros(len(masks), dtype=np.int64)
            for j in range(20):
                left += dual[j] * ((masks >> j) & 1)
            assert np.all(left <= scale * cost) and x["lp_integer_lb"] == opening - int(
                (-dual.sum()) // scale
            )
            visited += len(cost)
            cert_count += 1
            assert (x["old_lb"], x["old_ub"]) == (lower[o, s], h[o, s])
            if x["lb"] > x["lp_integer_lb"]:
                verify_integer_lb(
                    masks, scale * cost - left, dual.sum(), x["lb"] - opening, scale, 20
                )
                integer_checked += 1
            if x["ub"] is not None:
                routes = x["routes"]
                depot = 20 + o
                assert sorted(i for t in routes for i in t) == list(range(20))
                assert all(d[r].sum() <= 80 for r in routes)
                value = (
                    opening
                    + 35 * len(routes)
                    + sum(int(mat[i, j]) for r in routes for i, j in zip([depot] + r, r + [depot]))
                )
                assert value == x["ub"]
                h[o, s] = min(h[o, s], value)
            lower[o, s] = max(lower[o, s], x["lb"])
            l_rational[o, s] = max(l_rational[o, s], x["lp_integer_lb"])
            if x["call"] == 1 and arm == "ADAPTIVE" and not quick:
                mod = cp_model.CpModel()
                bits = [mod.new_bool_var("") for _ in cost]
                for i in range(20):
                    mod.add_exactly_one([bits[j] for j in np.flatnonzero((masks >> i) & 1)])
                mod.minimize(cp_model.LinearExpr.weighted_sum(bits, cost.tolist()))
                sv = cp_model.CpSolver()
                sv.parameters.num_search_workers = 1
                sv.parameters.max_time_in_seconds = 5
                rc = sv.solve(mod)
                status = sv.status_name(rc)
                if rc == cp_model.OPTIMAL:
                    val = opening + round(sv.objective_value)
                    assert lower[o, s] <= val <= h[o, s]
                    opt += 1
                else:
                    val = None
                subset.append(
                    dict(base_id=base, arm=arm, depot=o, s=s, cp_status=status, cp_optimum=val)
                )
        for rec in props[(props.base_id == base) & (props.arm == arm)].itertuples():
            g = np.array([True, False, rec.property_id == "exclude_1"])
            pu = h[g].max(axis=1).min()
            nl = lower[~g].max(axis=1).min()
            nu = h[~g].max(axis=1).min()
            pl = lower[g].max(axis=1).min()
            assert (pu, pl, nu, nl) == (rec.vplus_ub, rec.vplus_lb, rec.vminus_ub, rec.vminus_lb)
            if rec.status == "INELIGIBLE":
                assert nu <= pl
            elif rec.status == "UNKNOWN_SIGN":
                assert nu > pl and nl <= pu
            else:
                C = json.loads(rec.C)
                _, gamma = prefix_scores(h, lower, g, C)
                assert nl > pu and gamma > 0 and len(C) == rec.kappa_ub
                if rec.kappa_lb == 2:
                    assert prefix_scores(lower, h, g, C)[0].max() <= 0
            # Does the independently verified (no MIP lower-bound reliance)
            # rational-only box establish the same certified conclusions?
            if rec.status == "INELIGIBLE":
                complete = nu <= l_rational[g].max(axis=1).min()
            elif rec.status == "OPTIMAL":
                complete = prefix_scores(h, l_rational, g, json.loads(rec.C))[1] > 0 and (
                    rec.kappa_lb == 1
                    or prefix_scores(l_rational, h, g, json.loads(rec.C))[0].max() <= 0
                )
            else:
                continue
            matches += int(complete)
    result = dict(
        status="PASS",
        complete_catalog_call_records=cert_count,
        independent_customer_subset_inequalities=visited,
        distinct_complete_catalogs=len(cache),
        terminal_query_records=len(props),
        final_resolved_across_arms=int(props.status.isin(["OPTIMAL", "INELIGIBLE"]).sum()),
        resolved_also_proved_with_rational_lower_bounds=matches,
        additional_integer_lower_bounds_exhaustively_verified=integer_checked,
        resolved_verified_independently_with_integer_bounds=int(
            props.status.isin(["OPTIMAL", "INELIGIBLE"]).sum()
        ),
        alternate_cp_sat_sample=len(subset),
        alternate_cp_sat_proved=opt,
        wall_s=perf_counter() - started,
    )
    if not quick:
        pd.DataFrame(subset).to_csv(out / "escalation_cp_sat_checks.csv", index=False)
        (out / "escalation_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result, flush=True)
