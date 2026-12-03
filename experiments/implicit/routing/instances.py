"""Geometry and correlated-demand generation from fixed seeds and numeric benchmark inputs."""

import numpy as np


def geometry(source, n, seed, pub):
    if source in pub:
        xy, base_demand, depot = pub[source]
    else:
        rng = np.random.default_rng(seed)
        xy = rng.integers(0, 101, (100, 2))
        base_demand = rng.integers(1, 34, 100)
        depot = np.array([50, 50])
    xy = xy[:n]
    alternative = np.rint(np.quantile(xy, [0.25, 0.75], axis=0)).astype(int)
    all_xy = np.vstack((xy, depot, alternative))
    dist = np.abs(all_xy[:, None, :] - all_xy[None, :, :]).sum(axis=2)
    thresholds = np.median(xy, axis=0)
    strips = []
    widths = []
    direction = []
    wall = []
    for k in [0, 1]:
        values = np.unique(all_xy[:, k])
        for lo, hi in zip(values[:-1], values[1:]):
            strips.append(all_xy[:, k] >= hi)
            widths.append(hi - lo)
            direction.append(k)
            wall.append(lo <= thresholds[k] < hi)
    zones = (all_xy > thresholds).T
    orders = []
    for d in range(3):
        offset = xy - all_xy[n + d]
        angles = np.arctan2(offset[:, 1], offset[:, 0])
        sweep = np.lexsort((np.arange(n), angles))
        # Capacity-optimal splits of four rotations of the geometric sweep.
        candidates = [np.roll(sweep, j * n // 4) for j in range(4)]
        # Two deterministic nearest-neighbor giant tours, with different initial customers.
        for first in (int(np.argmin(dist[n + d, :n])), int(np.argmax(dist[n + d, :n]))):
            used = {first}
            order = [first]
            while len(order) < n:
                j = min(
                    (i for i in range(n) if i not in used), key=lambda i: (dist[order[-1], i], i)
                )
                order.append(j)
                used.add(j)
            candidates.append(np.array(order))
        orders.append(candidates)
    return (
        dist.astype(np.int32),
        np.array(strips, np.int8),
        np.array(widths, np.int32),
        np.array(direction),
        np.array(wall),
        zones,
        np.array(orders),
        base_demand[:n],
    )


def scenario_data(seed, n, base, zones):
    rng = np.random.default_rng(np.random.SeedSequence([seed, n, 771]))
    count = 500
    axes = rng.integers(0, 2, count)
    sides = rng.integers(0, 2, count)
    shock = rng.integers(2, 10, count)
    tolls = rng.integers(0, 10, (count, 2))
    tolls[np.arange(count), axes] = rng.integers(12, 56, count)
    demands = 11 + np.minimum(8, base // 4) + rng.integers(0, 3, (count, n))
    demands += shock[:, None] * (zones[axes, :n] == sides[:, None])
    return demands.astype(np.int32), tolls.astype(np.int32), axes, sides
