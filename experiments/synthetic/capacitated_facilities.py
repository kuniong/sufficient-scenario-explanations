"""Regional demand and capacity shocks with integer min-cost transportation recourse."""

from itertools import combinations
from time import perf_counter

import numpy as np
from ortools.graph.python import min_cost_flow
from scipy.optimize import linprog


def ordinary_layout(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 14]))
    site = rng.uniform(0.0, 100.0, (8, 2))
    customer = rng.uniform(0.0, 100.0, (18, 2))
    cost = (
        2 + np.rint(np.sqrt(np.square(site[:, None, :] - customer[None, :, :]).sum(axis=2)))
    ).astype(int)
    demand = rng.integers(12, 43, len(customer))
    capacity = np.rint(demand.sum() / 3 * rng.uniform(1.03, 1.20, len(site))).astype(int)
    return {
        "p": 3,
        "opening": rng.integers(300, 1051, len(site)),
        "capacity": capacity,
        "demand": demand,
        "transport": cost,
        "site_xy": site,
        "customer_xy": customer,
        "site_region": np.minimum((site[:, 0] // (100 / 3)).astype(int), 2),
        "customer_region": np.minimum((customer[:, 0] // (100 / 3)).astype(int), 2),
    }


def pct(arr, factors):
    return (arr * factors + 50) // 100


def disruptions(layout, n, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 63]))
    # 0 correlated facility outage; 1 customer migration; 2 cross-region embargo.
    mode = rng.choice(3, n, p=[0.45, 0.35, 0.20])
    region = rng.integers(0, 3, n)
    severity = rng.integers(25, 71, n)
    supplies = []
    demands = []
    prices = []
    base = layout["transport"]
    for r, k, v in zip(region, mode, severity):
        affected_sites = (layout["site_region"] == r).astype(int)
        affected_customers = (layout["customer_region"] == r).astype(int)
        incoming = (1 - affected_sites[:, None]) * affected_customers[None, :]
        cf = 100 + rng.integers(-4, 5, len(affected_sites))
        df = 100 + rng.integers(-7, 8, len(affected_customers))
        if k == 0:
            cf -= v * affected_sites
            df += (v // 3) * affected_customers
            tf = 100 + (v // 2) * incoming
        elif k == 1:
            cf -= (v // 4) * affected_sites
            df += v * affected_customers - (v // 4) * (1 - affected_customers)
            tf = 100 + (v // 5) * incoming
        else:
            df += (v // 4) * affected_customers
            tf = 100 + 2 * v * incoming
        supplies.append(np.maximum(1, pct(layout["capacity"], cf)))
        demands.append(np.maximum(1, pct(layout["demand"], df)))
        prices.append(pct(base, tf))
    return {
        "supply": np.array(supplies),
        "demand": np.array(demands),
        "price": np.array(prices),
        "regime": mode,
        "region": region,
        "severity": severity,
    }


def lp_audit(cap, demand, cost, opened, penalty, flow_value, include_vectors=False):
    sites = np.flatnonzero(opened)
    prices = np.vstack([cost[sites], np.full(demand.size, penalty)])
    ni, nj = prices.shape
    eq = np.tile(np.eye(nj), ni)
    upper = np.kron(np.eye(ni), np.ones((1, nj)))[:-1]
    res = linprog(
        prices.ravel(),
        A_ub=upper,
        b_ub=cap[sites],
        A_eq=eq,
        b_eq=demand,
        bounds=(0, None),
        method="highs",
    )
    if not res.success:
        raise RuntimeError("independent transport LP did not solve")
    y = np.rint(res.x).astype(np.int64).reshape(ni, nj)
    f = np.rint(res.ineqlin.marginals).astype(np.int64)
    d = np.rint(res.eqlin.marginals).astype(np.int64)
    # Objective is independently certified by integral primal and dual vectors.
    primal = int(np.sum(prices * y))
    dual = int(d @ demand + f @ cap[sites])
    assert (
        (y >= 0).all()
        and np.array_equal(y.sum(axis=0), demand)
        and (y[:-1].sum(axis=1) <= cap[sites]).all()
    )
    assert (f <= 0).all() and (d[None, :] + np.r_[f, 0][:, None] <= prices).all()
    assert primal == dual == int(flow_value)
    result = {
        "primal": primal,
        "dual": dual,
        "emergency_units_in_lp": int(y[-1].sum()),
        "binding_open_caps": int(np.sum(y[:-1].sum(axis=1) == cap[sites])),
        "split_customers": int(np.sum((y > 0).sum(axis=0) > 1)),
    }
    if include_vectors:
        result.update(
            sites=sites.tolist(),
            shipments=[[int(i), int(j), int(y[i, j])] for i, j in zip(*np.nonzero(y))],
            capacity_multipliers=f.tolist(),
            demand_multipliers=d.tolist(),
        )
    return result


def price_layout(layout, sc, penalty, audit_coords):
    nf, nc = layout["transport"].shape
    opened = np.zeros((len(list(combinations(range(nf), layout["p"]))), nf), dtype=bool)
    for x, ids in enumerate(combinations(range(nf), layout["p"])):
        opened[x, list(ids)] = True
    costs = np.empty((len(opened), len(sc["demand"])), dtype=np.int64)
    emerg = np.empty_like(costs)
    first = opened @ layout["opening"]
    # Source -> candidate warehouses and a backup -> demand nodes. Only
    # source-to-candidate capacities change when traversing openings at fixed s.
    nodes = np.arange(1, nf + 1)
    customers = np.arange(nf + 2, nf + 2 + nc)
    fn = np.arange(nf, dtype=np.int32)
    audit = []
    audit_time = 0.0
    for s, (cap, dem, tariff) in enumerate(zip(sc["supply"], sc["demand"], sc["price"])):
        model = min_cost_flow.SimpleMinCostFlow()
        total = int(dem.sum())
        model.add_arcs_with_capacity_and_unit_cost(np.zeros(nf, int), nodes, cap, np.zeros(nf, int))
        backup = model.add_arc_with_capacity_and_unit_cost(0, nf + 1, total, 0)
        model.add_arcs_with_capacity_and_unit_cost(
            np.repeat(nodes, nc), np.tile(customers, nf), np.full(nf * nc, total), tariff.ravel()
        )
        model.add_arcs_with_capacity_and_unit_cost(
            np.full(nc, nf + 1), customers, dem, np.full(nc, penalty)
        )
        model.set_node_supply(0, total)
        model.set_nodes_supplies(customers, -dem)
        for x, available in enumerate(opened * cap):
            model.set_arc_capacities(fn, available)
            if model.solve() != model.OPTIMAL:
                raise RuntimeError(f"flow oracle did not prove optimality at {(x, s)}")
            obj = model.optimal_cost()
            costs[x, s] = first[x] + obj
            emerg[x, s] = model.flow(backup)
            if (x, s) in audit_coords:
                start = perf_counter()
                row = lp_audit(cap, dem, tariff, opened[x], penalty, obj)
                row.update(
                    decision=x,
                    scenario=s,
                    recourse_flow=obj,
                    opening_cost=int(first[x]),
                    total=int(costs[x, s]),
                    ortools_emergency_units=int(emerg[x, s]),
                    status="PRIMAL_DUAL_MATCH",
                )
                audit.append(row)
                audit_time += perf_counter() - start
    return costs, opened, emerg, audit, audit_time
