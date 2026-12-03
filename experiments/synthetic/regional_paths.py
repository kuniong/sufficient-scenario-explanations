"""Staged graph geometry, disruption regimes and elementary path enumeration."""

from itertools import product

import numpy as np


def topology(layers):
    # Topological vertex order: source, then entry pair / exit pair at each stage, sink.
    labels = []
    arcs = []
    midpoint = []
    sensitivity = []
    kind = []

    def arc(name, u, v, x, y, exposure, asset):
        labels.append(name)
        arcs.append((u, v))
        midpoint.append((x, y))
        sensitivity.append(exposure)
        kind.append(asset)

    def entry(j, lane):
        return 1 + 4 * j + lane

    sink = 4 * layers + 1
    for lane in (0, 1):
        arc(f"enter_{lane}", 0, entry(0, lane), -0.25, lane, 30, "access")
    for j in range(layers):
        for lane in (0, 1):
            arc(f"segment_{j}_{lane}", entry(j, lane), entry(j, lane) + 2, j, lane, 100, "segment")
        for lane in (0, 1):
            if j == layers - 1:
                arc(f"exit_{lane}", entry(j, lane) + 2, sink, j + 0.25, lane, 30, "access")
            else:
                for to in (0, 1):
                    asset = "interchange" if lane != to else "connector"
                    arc(
                        f"link_{j}_{lane}_{to}",
                        entry(j, lane) + 2,
                        entry(j + 1, to),
                        j + 0.5,
                        (lane + to) / 2,
                        55,
                        asset,
                    )
    return arcs, labels, np.array(midpoint), np.array(sensitivity), kind


def footprint(rng, regime, midpoint):
    x, y = midpoint.T
    if regime < 2:
        center = rng.uniform(1.9, 3.1)
        width = rng.uniform(1.5, 2.5)
        lateral = np.maximum(0, 1 - abs(y - regime) * rng.uniform(0.72, 1.05))
        spatial = np.maximum(0, np.minimum(1, (width + 0.9 - abs(x - center)) / 0.9))
        return lateral * spatial
    if regime < 4:
        center = rng.uniform(0.65, 1.4) if regime == 2 else rng.uniform(3.6, 4.35)
        return np.maximum(0, 1 - abs(x - center) / rng.uniform(2.0, 3.25)) * (
            0.85 + 0.15 * np.abs(y - 0.5) * 2
        )
    split = rng.uniform(1.8, 3.2)
    target = np.where(x < split, regime - 4, 5 - regime)
    return np.maximum(0, 1 - np.abs(y - target) * rng.uniform(0.73, 1.0))


def network_assets(settings, seed, normalize_geometry=False):
    rng = np.random.default_rng(seed)
    layers = settings["layers"]
    arcs, labels, mid, exposure, assets = topology(layers)
    if normalize_geometry:
        mid[:, 0] *= 5 / (layers - 1)
    count = len(arcs)
    m = max(settings["scenario_counts"])
    ranges = {"segment": (22, 46), "interchange": (13, 30), "connector": (4, 12), "access": (4, 18)}
    base = np.array([rng.integers(*ranges[asset], endpoint=True) for asset in assets])
    sensitivity = exposure * rng.integers(82, 119, count) / 100
    probs = np.asarray(settings["regime_weights"]) / sum(settings["regime_weights"])
    primary = np.empty(m, int)
    secondary = np.full(m, -1, int)
    costs = np.empty((count, m), np.int32)
    for s in range(m):
        primary[s] = rng.choice(6, p=probs)
        impact = rng.integers(26, 94) * footprint(rng, primary[s], mid)
        if rng.random() < settings["second_independent_footprint_probability"]:
            secondary[s] = rng.choice(6, p=probs)
            impact += (
                rng.integers(26, 94) * rng.uniform(0.45, 0.75) * footprint(rng, secondary[s], mid)
            )
        costs[:, s] = (
            base + np.rint(impact * sensitivity / 100).astype(int) + rng.integers(0, 6, count)
        )
    sink = 4 * layers + 1
    spec = {
        "nodes": list(range(sink + 1)),
        "arcs": arcs,
        "source": 0,
        "sink": sink,
        "arc_labels": labels,
        "asset_classes": assets,
        "midpoints": mid.tolist(),
        "base_cost": base.tolist(),
        "sensitivity": sensitivity.tolist(),
        "primary_regime": primary.tolist(),
        "secondary_regime": secondary.tolist(),
        "seed": seed,
    }
    return spec, costs


def graph_data(settings, seed):
    spec, costs = network_assets(settings, seed)
    layers = settings["layers"]
    labels = spec["arc_labels"]
    # Model enumeration using a northern/southern lane choice in each stage.
    decisions = []
    for lanes in product((0, 1), repeat=layers):
        path = [f"enter_{lanes[0]}"]
        for j, lane in enumerate(lanes):
            path.append(f"segment_{j}_{lane}")
            if j < layers - 1:
                path.append(f"link_{j}_{lane}_{lanes[j + 1]}")
        path.append(f"exit_{lanes[-1]}")
        decisions.append([labels.index(label) for label in path])
    spec["paths_as_arc_ids"] = decisions
    features = np.zeros((len(decisions), len(labels)), bool)
    for j, path in enumerate(decisions):
        features[j, path] = True
    return spec, costs, features


def dfs_paths(spec):
    children = {v: [] for v in spec["nodes"]}
    for a, (u, v) in enumerate(spec["arcs"]):
        children[u].append((a, v))

    def visit(v, path):
        if v == spec["sink"]:
            yield path
        else:
            for a, n in children[v]:
                yield from visit(n, path + [a])

    return list(visit(spec["source"], []))
