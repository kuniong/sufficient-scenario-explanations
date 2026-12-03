"""Auditable lower/upper routing costs for high-capacity interval refinement."""

import warnings
from time import perf_counter

import numpy as np
from numba import njit
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csc_matrix


@njit
def price(mat, demand, dual, depot, Q, fee, scale, wanted):
    """Minimum reduced cost over walks without immediate reversals.

    Every elementary tour is feasible for this relaxation. At state (load,end)
    two cheapest distinct penultimates suffice, since a transition forbids only
    its proposed next customer from being the previous customer.
    """
    n = len(demand)
    INF = 2**54
    best = np.full((Q + 1, n, 2), INF, np.int64)
    pred = np.full((Q + 1, n, 2), -2, np.int32)
    parent = np.zeros((Q + 1, n, 2), np.int8)
    finish = np.full((Q + 1, n), INF, np.int64)
    for w in range(1, Q + 1):
        for i in range(n):
            old = w - demand[i]
            if old < 0:
                continue
            if old == 0:
                best[w, i, 0] = scale * mat[depot, i] - dual[i]
                pred[w, i, 0] = -1
            else:
                for j in range(n):
                    if i == j:
                        continue
                    r = int(pred[old, j, 0] == i)
                    if best[old, j, r] == INF:
                        continue
                    val = best[old, j, r] + scale * mat[j, i] - dual[i]
                    if val < best[w, i, 0]:
                        best[w, i, 1] = best[w, i, 0]
                        pred[w, i, 1] = pred[w, i, 0]
                        parent[w, i, 1] = parent[w, i, 0]
                        best[w, i, 0] = val
                        pred[w, i, 0] = j
                        parent[w, i, 0] = r
                    elif val < best[w, i, 1]:
                        best[w, i, 1] = val
                        pred[w, i, 1] = j
                        parent[w, i, 1] = r
            if best[w, i, 0] != INF:
                finish[w, i] = best[w, i, 0] + scale * (mat[i, depot] + fee)
    minimum = finish.min()
    walks = np.full((wanted, Q // demand.min()), -1, np.int32)
    if wanted and minimum < 0:
        for k, idx in enumerate(np.argsort(finish.ravel())[:wanted]):
            w = idx // n
            i = idx % n
            if finish[w, i] >= 0:
                break
            r = 0
            at = 0
            while i >= 0:
                walks[k, at] = i
                at += 1
                j = pred[w, i, r]
                r = parent[w, i, r]
                w -= demand[i]
                i = j
    return minimum, walks


def route_price(route, dist, root):
    return int(
        35
        + dist[root, route[0]]
        + dist[route[-1], root]
        + sum(dist[i, j] for i, j in zip(route, route[1:]))
    )


def matrix(cols, n):
    costs = []
    paths = []
    a = []
    b = []
    for j, (cost, route) in enumerate(cols.values()):
        costs.append(cost)
        paths.append(route)
        a.extend(route)
        b.extend([j] * len(route))
    A = csc_matrix((np.ones(len(a)), (a, b)), shape=(n, len(costs)))
    return np.asarray(costs), paths, A


def walk_refinement(demand, mat, o, orders, initial_plan, cfg):
    timer = perf_counter()
    n = len(demand)
    depot = n + o
    scale = 1000
    capacity = 80
    mat = np.ascontiguousarray(mat, dtype=np.int64)
    demand = np.ascontiguousarray(demand, dtype=np.int32)
    cols = {}

    def put(tour):
        key = tuple(sorted(tour))
        cost = route_price(tour, mat, depot)
        old = cols.get(key)
        if old is None or old[0] > cost:
            cols[key] = (cost, tuple(tour))
            return True
        return False

    for i in range(n):
        put((i,))
        for j in range(i):
            if int(demand[j]) + demand[i] <= capacity:
                put((i, j))
    for route in initial_plan:
        put(route)
    for order in orders:
        for start in range(n):
            mass = 0
            for end in range(start, n):
                mass += int(demand[order[end]])
                if mass > capacity:
                    break
                if end - start >= 2:
                    put(order[start : end + 1].tolist())
    rounds = 0
    best_dual = np.zeros(n, np.int64)
    pricing_calls = 0
    lp_status = None
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options")
        for h in range(cfg["lp_rounds"]):
            rounds += 1
            cost, paths, A = matrix(cols, n)
            lp = linprog(
                cost,
                A_eq=A,
                b_eq=np.ones(n),
                bounds=(0, None),
                method="highs",
                options={"time_limit": cfg["lp_limit_s"], "threads": 1},
            )
            lp_status = int(lp.status)
            raw = lp.eqlin.marginals
            if raw is None or not np.isfinite(raw).all():
                break
            dual = np.floor(scale * raw).astype(np.int64)
            value, walks = price(mat, demand, dual, depot, capacity, 35, scale, 24)
            pricing_calls += 1
            # Find a certified dual by uniformly lowering prices. From an
            # optimal negative walk of k visits, any feasible correction must
            # be at least ceil(-reduced_cost/k). Iterate until pricing proves
            # feasibility; each iteration strictly increases correction.
            corrected = dual.copy()
            violation = value
            cut = walks[0] if len(walks) else np.empty(0, dtype=int)
            for _ in range(8):
                if violation >= 0:
                    break
                length = max(1, int((cut >= 0).sum()))
                adjust = (-int(violation) + length - 1) // length
                corrected -= adjust
                violation, path = price(mat, demand, corrected, depot, capacity, 35, scale, 1)
                pricing_calls += 1
                cut = path[0]
            if violation < 0:
                corrected += int(violation)
                violation, _ = price(mat, demand, corrected, depot, capacity, 35, scale, 0)
                pricing_calls += 1
            assert violation >= 0
            if corrected.sum() > best_dual.sum():
                best_dual = corrected.copy()
            if value >= 0:
                break
            changed = False
            for walk in walks:
                t = [int(k) for k in walk if k >= 0]
                if not t:
                    break
                changed = put(t) or changed
                unique = list(dict.fromkeys(t))
                if len(unique) < len(t):
                    changed = put(unique) or changed
            if not changed:
                break
        # Primal IP admits elementary routes only. Restricted route libraries
        # give feasible upper bounds even when this IP is solved to optimality.
        elementary = {key: val for key, val in cols.items() if len(set(key)) == len(key)}
        cost, paths, A = matrix(elementary, n)
        sol = milp(
            cost,
            integrality=np.ones(len(cost)),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(A, 1, 1),
            options={"threads": 1, "time_limit": cfg["mip_limit_s"], "mip_rel_gap": 0},
        )
    routes = initial_plan
    amt = sum(route_price(r, mat, depot) for r in routes)
    if sol.x is not None and np.max(np.abs(sol.x - np.rint(sol.x))) < 1e-6:
        chosen = sol.x > 0.5
        assert (A[:, chosen].sum(axis=1) == 1).all()
        if int(cost[chosen].sum()) < amt:
            amt = int(cost[chosen].sum())
            routes = [list(paths[k]) for k in np.flatnonzero(chosen)]
    dual_min, _ = price(mat, demand, best_dual, depot, capacity, 35, scale, 0)
    pricing_calls += 1
    assert dual_min >= 0 and sorted(j for r in routes for j in r) == list(range(n))
    assert all(demand[r].sum() <= capacity for r in routes)
    lb = 40 + 4 * o + int(-((-best_dual.sum()) // scale))
    ub = 40 + 4 * o + amt
    assert lb <= ub
    return dict(
        kind="CAPACITY_WALK_DUAL",
        solver_status=int(sol.status),
        lp_status=lp_status,
        rounds=rounds,
        dual_scaled=best_dual.tolist(),
        scale=scale,
        minimum_reduced_cost=int(dual_min),
        pricing_calls=pricing_calls,
        columns=len(elementary),
        lb=lb,
        ub=ub,
        routes=routes,
        seconds=perf_counter() - timer,
    )
