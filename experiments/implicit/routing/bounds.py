"""Integer bounds, feasible sweeps and elementary triple-route catalog."""

from functools import lru_cache
from itertools import combinations

import numpy as np
from numba import njit
from scipy.sparse import csc_matrix


@njit
def split(order, demand, dist, depot, Q, fee):
    n = len(order)
    best = np.full(n + 1, 1_000_000_000, np.int64)
    prev = np.empty(n + 1, np.int64)
    best[0] = 0
    for start in range(n):
        load = 0
        path = 0
        last = depot
        for j in range(start, n):
            cust = order[j]
            load += demand[cust]
            if load > Q:
                break
            path += dist[last, cust]
            last = cust
            cost = best[start] + fee + path + dist[cust, depot]
            if cost < best[j + 1]:
                best[j + 1] = cost
                prev[j + 1] = start
    ends = np.zeros(n, np.uint8)
    j = n
    while j > 0:
        ends[j - 1] = 1
        j = prev[j]
    return best[n], ends


@njit
def bounded_cells(demand, tolls, orders, base_dist, zones, strips, widths, direction, wall, Q, fee):
    scenarios, n = demand.shape
    lb = np.empty((3, scenarios), np.int32)
    ub = lb.copy()
    order_id = np.empty_like(lb)
    ends = np.zeros((3, scenarios, n), np.uint8)
    parts = np.empty((3, scenarios, 3), np.int32)
    for s in range(scenarios):
        d = demand[s]
        total = np.sum(d)
        routes = (total + Q - 1) // Q
        dist = base_dist.copy()
        for k in range(2):
            for i in range(n + 3):
                for j in range(n + 3):
                    if zones[k, i] != zones[k, j]:
                        dist[i, j] += tolls[s, k]
        for o in range(3):
            depot = n + o
            strip_cost = 0
            for j in range(len(widths)):
                opposite_demand = 0
                for i in range(n):
                    if strips[j, i] != strips[j, depot]:
                        opposite_demand += d[i]
                width = widths[j] + (tolls[s, direction[j]] if wall[j] else 0)
                strip_cost += 2 * width * ((opposite_demand + Q - 1) // Q)
            radial = (2 * np.sum(d * dist[depot, :n]) + Q - 1) // Q
            customer_degree = 0
            for i in range(n):
                first = dist[i, depot]
                second = first
                for j in range(n):
                    if j == i:
                        continue
                    cost = dist[i, j]
                    if cost < first:
                        second = first
                        first = cost
                    elif cost < second:
                        second = cost
                customer_degree += first + second
            # The two depot edges of a singleton can share their customer endpoint.
            endpoints = np.sort(dist[depot, :n])
            degree = (customer_degree + 2 * np.sum(endpoints[:routes]) + 1) // 2
            site_cost = 40 + 4 * o
            parts[o, s, 0] = strip_cost
            parts[o, s, 1] = radial
            parts[o, s, 2] = degree
            lb[o, s] = site_cost + fee * routes + max(strip_cost, radial, degree)
            record = 1_000_000_000
            for j in range(len(orders[o])):
                value, breaks = split(orders[o, j], d, dist, depot, Q, fee)
                if value < record:
                    record = value
                    order_id[o, s] = j
                    ends[o, s] = breaks
            ub[o, s] = site_cost + record
    return lb, ub, order_id, ends, parts


def prices(dist, zones, toll):
    return dist + sum(
        int(t) * (region[:, None] != region[None, :]) for t, region in zip(toll, zones)
    )


def check_plans(demand, tolls, orders, dist, zones, Q, fee, lb, ub, order_id, ends):
    """Replay every returned route edge and every route load, independently of split."""
    n = demand.shape[1]
    if not np.all(lb <= ub):
        raise ValueError("Reversed bounds")
    for s, dem in enumerate(demand):
        mat = prices(dist, zones, tolls[s])
        for o in range(3):
            order = orders[o, order_id[o, s]]
            terminates = ends[o, s].astype(bool)
            assert np.array_equal(np.sort(order), np.arange(n)) and terminates[-1]
            end = np.flatnonzero(terminates)
            start = np.r_[0, end[:-1] + 1]
            depot = n + o
            run = int(mat[depot, order[start]].sum() + mat[depot, order[end]].sum())
            run += int(mat[order[:-1], order[1:]][~terminates[:-1]].sum())
            assert (np.add.reduceat(dem[order], start) <= Q).all()
            assert 40 + 4 * o + fee * len(end) + run == ub[o, s]


@lru_cache(maxsize=3)
def all_groups(n):
    return tuple(np.array(list(combinations(range(n), k)), dtype=np.int32) for k in (1, 2, 3))


def catalog(demand, Q, mat, o, fee):
    n = len(demand)
    root = n + o
    assert 4 * int(demand.min()) > Q
    groups = []
    costs = []
    cols = []
    indexes = []
    for k, g in enumerate(all_groups(n), 1):
        g = g[demand[g].sum(axis=1) <= Q]
        if not len(g):
            continue
        if k == 1:
            cost = 2 * mat[root, g[:, 0]]
        elif k == 2:
            cost = mat[root, g[:, 0]] + mat[g[:, 0], g[:, 1]] + mat[g[:, 1], root]
        else:
            i, j, third = g.T
            vals = np.stack(
                (
                    mat[root, i] + mat[i, j] + mat[j, third] + mat[third, root],
                    mat[root, j] + mat[j, i] + mat[i, third] + mat[third, root],
                    mat[root, i] + mat[i, third] + mat[third, j] + mat[j, root],
                ),
                axis=1,
            )
            choice = vals.argmin(axis=1)
            cost = vals[np.arange(len(g)), choice]
            g = g.copy()
            sel = choice == 1
            g[sel] = g[sel][:, [1, 0, 2]]
            sel = choice == 2
            g[sel] = g[sel][:, [0, 2, 1]]
        start = sum(len(x) for x in groups)
        groups.append(g)
        cols.append(np.repeat(np.arange(start, start + len(g)), k))
        indexes.append(g.ravel())
        costs.append(cost + fee)
    cost = np.concatenate(costs).astype(np.int64)
    A = csc_matrix(
        (np.ones(sum(len(a) for a in cols)), (np.concatenate(indexes), np.concatenate(cols))),
        shape=(n, len(cost)),
    )
    return groups, cost, A
