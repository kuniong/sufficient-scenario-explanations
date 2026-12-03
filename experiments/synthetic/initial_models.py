"""Synthetic robust path, uncapacitated location, and integer location-routing models."""

from itertools import combinations, pairwise, permutations, product
from time import perf_counter

import numpy as np


def _labels(prefix, count):
    return [f"{prefix}{i}" for i in range(count)]


def path_data(layers, m, regime, seed, width=2):
    """Generate a complete layered DAG and its scenario costs without listing paths."""
    rng = np.random.default_rng(seed)
    sink = layers * width + 1
    levels = [[0]]
    for layer in range(layers):
        first = 1 + layer * width
        levels.append(list(range(first, first + width)))
    levels.append([sink])
    arcs = [(a, b) for left, right in pairwise(levels) for a in left for b in right]
    # Destination lane defines the corridor; a terminal arc inherits its origin lane.
    lanes = np.array([((b if b != sink else a) - 1) % width for a, b in arcs])
    switches = np.array(
        [a != 0 and b != sink and (a - 1) % width != (b - 1) % width for a, b in arcs]
    )
    base = rng.integers(3, 10, len(arcs)) + switches * 4
    costs = base[:, None] + rng.integers(0, 4, (len(arcs), m))
    if regime == "cluster":
        for s in range(m):
            lane = rng.integers(width)
            costs[lanes == lane, s] += rng.integers(3, 11)
    elif regime == "shock":
        for s in range(m):
            if rng.random() < 0.30:
                costs[rng.integers(len(arcs)), s] += rng.integers(18, 36)
    else:
        raise ValueError(regime)
    return {
        "nodes": list(range(sink + 1)),
        "levels": levels,
        "arcs": [list(a) for a in arcs],
        "arc_costs": costs.tolist(),
        "base_arc_costs": base.tolist(),
        "source": 0,
        "sink": sink,
        "width": width,
        "interior_layers": layers,
        "candidate_labels": _labels("a", len(arcs)),
        "scenario_labels": _labels("s", m),
        "cost_units": "integer travel cost",
    }


def _path(size, regime, seed):
    start = perf_counter()
    layers, m = (4, 8) if size == "small" else (7, 20)
    spec = path_data(layers, m, regime, seed)
    setup_s = perf_counter() - start
    start = perf_counter()
    edge = {tuple(a): i for i, a in enumerate(spec["arcs"])}
    paths = []
    for interior in product(*spec["levels"][1:-1]):
        vertices = (0, *interior, spec["sink"])
        paths.append([edge[pair] for pair in pairwise(vertices)])
    feat = np.zeros((len(paths), len(edge)), dtype=bool)
    for i, p in enumerate(paths):
        feat[i, p] = True
    costs = feat.astype(np.int64) @ np.asarray(spec["arc_costs"], dtype=np.int64)
    spec["decisions"] = paths
    return (
        costs,
        feat,
        spec,
        {"generation_s": setup_s, "matrix_s": perf_counter() - start, "recourse_solves": 0},
    )


def _dist(a, b):
    return np.rint(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)).astype(np.int64)


def _demands(rng, customers, m, regime, routing):
    n = len(customers)
    base = rng.integers(1, 4 if routing else 6, n)
    dem = base + rng.integers(0, 2 if routing else 3, (m, n))
    for row in dem:
        if regime == "cluster":
            band = rng.integers(3)
            mask = np.minimum(2, customers[:, 0] // 34) == band
            row[mask] += rng.integers(1, 4 if routing else 8)
        elif regime == "shock":
            if rng.random() < 0.30:
                row[rng.integers(n)] += rng.integers(3, 6 if routing else 18)
        else:
            raise ValueError(regime)
    return dem


def _opening_data(kind, size, regime, seed):
    rng = np.random.default_rng(seed)
    routing = kind == "routing"
    if routing:
        if size != "small":
            raise ValueError("Only tiny exact routing is configured")
        f, n, p, m = 4, 6, 2, 8
    else:
        f, n, p, m = (7, 10, 2, 8) if size == "small" else (10, 22, 3, 20)
    sites = rng.integers(0, 101, (f, 2))
    cust = rng.integers(0, 101, (n, 2))
    opening = rng.integers(15, 61, f)
    dem = _demands(rng, cust, m, regime, routing)
    spec = {
        "candidate_labels": _labels("d" if routing else "f", f),
        "scenario_labels": _labels("s", m),
        "p": p,
        "n_customers": n,
        "site_xy": sites.tolist(),
        "customer_xy": cust.tolist(),
        "opening_cost": opening.tolist(),
        "demand": dem.tolist(),
        "site_customer_cost": _dist(sites, cust).tolist(),
        "cost_units": "integer model cost",
        "distance_rule": "Euclidean distance rounded to nearest integer",
    }
    if routing:
        spec.update(
            vehicle_capacity=10,
            vehicle_fixed_cost=12,
            vehicles="unlimited per open depot",
            split_delivery=False,
            outsourcing=False,
            customer_distance=_dist(cust, cust).tolist(),
        )
    else:
        spec.update(capacity="unlimited", emergency_unit_cost=150)
    return spec


def _tour_catalog(depot_dist, customer_dist):
    """All elementary tours; retain one lexicographic minimizer per (depot, subset)."""
    depots, n = depot_dist.shape
    catalogs = []
    for depot in range(depots):
        by_mask = {}
        for k in range(1, n + 1):
            for group in combinations(range(n), k):
                mask = sum(1 << i for i in group)
                best = min(
                    (
                        int(
                            depot_dist[depot, tour[0]]
                            + depot_dist[depot, tour[-1]]
                            + sum(customer_dist[a, b] for a, b in pairwise(tour))
                        ),
                        tour,
                    )
                    for tour in permutations(group)
                )
                by_mask[mask] = best
        catalogs.append(by_mask)
    return catalogs


def _partition_cost(open_ids, feasible, tours, fixed, n):
    """Exact minimum cost disjoint partition DP. Every partition has one block with its least customer."""
    full = (1 << n) - 1
    choice = {}
    blocks = {}
    for mask in feasible:
        length, depot, tour = min((tours[d][mask][0], d, tours[d][mask][1]) for d in open_ids)
        blocks[mask] = (length + fixed, depot, tour)
    best = [0] * (full + 1)
    for mask in range(1, full + 1):
        remaining = mask
        options = []
        while remaining:
            if remaining & (mask & -mask) and remaining in blocks:
                options.append((blocks[remaining][0] + best[mask ^ remaining], remaining))
            remaining = (remaining - 1) & mask
        best[mask], choice[mask] = min(options)
    plan = []
    mask = full
    while mask:
        block = choice[mask]
        _, d, stops = blocks[block]
        plan.append([d, list(stops)])
        mask ^= block
    return best[full], plan


def _routing_cost(spec, decisions):
    dist = np.asarray(spec["site_customer_cost"])
    inter = np.asarray(spec["customer_distance"])
    n = dist.shape[1]
    demands = np.asarray(spec["demand"])
    cap = spec["vehicle_capacity"]
    assert np.all(demands <= cap)
    fixed = spec["vehicle_fixed_cost"]
    opening = np.asarray(spec["opening_cost"])
    start = perf_counter()
    tours = _tour_catalog(dist, inter)
    feasible = [
        [
            mask
            for mask in range(1, 1 << n)
            if sum(row[j] for j in range(n) if mask & (1 << j)) <= cap
        ]
        for row in demands
    ]
    catalog_s = perf_counter() - start
    costs = np.empty((len(decisions), len(demands)), dtype=np.int64)
    plans = []
    durations = []
    for i, opened in enumerate(decisions):
        opening_cost = int(opening[opened].sum())
        scenarios = []
        for s, mask_list in enumerate(feasible):
            start = perf_counter()
            value, plan = _partition_cost(opened, mask_list, tours, fixed, n)
            durations.append(perf_counter() - start)
            # Audit the realized route plan against its integer recourse optimum.
            visited = []
            audit = 0
            for depot, customers in plan:
                assert depot in opened and demands[s, customers].sum() <= cap
                visited.extend(customers)
                audit += dist[depot, customers[0]] + dist[depot, customers[-1]] + fixed
                audit += sum(inter[j, k] for j, k in pairwise(customers))
            assert sorted(visited) == list(range(n)) and audit == value
            costs[i, s] = opening_cost + value
            scenarios.append(plan)
        plans.append(scenarios)
    spec["route_plans"] = plans
    return costs, {
        "tour_and_feasibility_s": catalog_s,
        "recourse_s": sum(durations),
        "recourse_mean_s": float(np.mean(durations)),
        "recourse_max_s": max(durations),
    }


def generate(kind, size, regime, seed):
    """Return integer cost matrix, Boolean candidate membership, JSON-ready model and timing stats."""
    if size not in ("small", "medium") or regime not in ("cluster", "shock"):
        raise ValueError((size, regime))
    if kind == "path":
        costs, feat, spec, stats = _path(size, regime, seed)
    elif kind in ("facility", "routing"):
        start = perf_counter()
        spec = _opening_data(kind, size, regime, seed)
        generation_s = perf_counter() - start
        start = perf_counter()
        f = len(spec["opening_cost"])
        decisions = [list(a) for a in combinations(range(f), spec["p"])]
        feat = np.zeros((len(decisions), f), dtype=bool)
        for i, d in enumerate(decisions):
            feat[i, d] = True
        spec["decisions"] = decisions
        extra = {}
        if kind == "facility":
            opened = np.asarray(decisions)
            nearest = np.asarray(spec["site_customer_cost"])[opened].min(axis=1)
            np.minimum(nearest, spec["emergency_unit_cost"], out=nearest)
            costs = (
                np.asarray(spec["opening_cost"])[opened].sum(axis=1)[:, None]
                + nearest @ np.asarray(spec["demand"]).T
            )
        else:
            costs, extra = _routing_cost(spec, decisions)
        stats = dict(
            generation_s=generation_s,
            matrix_s=perf_counter() - start,
            recourse_solves=int(costs.size),
            **extra,
        )
    else:
        raise ValueError(kind)
    spec.update(kind=kind, size=size, regime=regime, seed=int(seed))
    return costs, feat, spec, stats
