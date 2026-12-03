"""Study enrollment, scenario streams and reproducible model reconstruction."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
OBSERVATIONS = DATA / "observations"


def writable_output(folder):
    folder = Path(folder).resolve()
    if folder == DATA or DATA in folder.parents:
        raise ValueError("Choose an output directory outside the distributed data directory.")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def stream_catalog():
    return pd.read_csv(DATA / "streams.csv", keep_default_na=False)


def fingerprint(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read_matrix(stream, directory=None):
    directory = DATA / "matrices" if directory is None else Path(directory)
    with np.load(directory / (stream.stream_id + ".npz"), allow_pickle=False) as inputs:
        costs, features = inputs["costs"], inputs["features"]
    if (
        costs.dtype.kind not in "iu"
        or features.dtype != np.bool_
        or costs.shape != (stream.decisions, stream.scenarios)
        or features.shape != (stream.decisions, stream.features)
    ):
        raise ValueError(f"Invalid matrix dimensions or types for {stream.stream_id}")
    if (fingerprint(costs), fingerprint(features)) != (stream.cost_sha256, stream.feature_sha256):
        raise ValueError(f"Matrix or feature fingerprint differs for {stream.stream_id}")
    return costs, features


def regenerate(output, cohort=None, seed=None):
    from .capacitated_facilities import disruptions, ordinary_layout, price_layout
    from .initial_models import generate
    from .regional_paths import dfs_paths, graph_data

    output = writable_output(output)
    streams = stream_catalog()
    if cohort:
        streams = streams[streams.cohort == cohort]
    if seed is not None:
        streams = streams[streams.seed == seed]
    if streams.empty:
        raise ValueError("No enrolled stream matches the requested cohort and seed.")
    for stream in streams.itertuples():
        if stream.cohort == "initial":
            costs, features, _, _ = generate(stream.model, stream.size, stream.regime, stream.seed)
        elif stream.model == "path":
            settings = {
                "layers": 6,
                "scenario_counts": [stream.scenarios],
                "regime_weights": [20, 20, 10, 10, 20, 20],
                "second_independent_footprint_probability": 0.25,
            }
            graph, arc_costs, features = graph_data(settings, stream.seed)
            paths = graph["paths_as_arc_ids"]
            assert {tuple(path) for path in paths} == {tuple(path) for path in dfs_paths(graph)}
            costs = features.astype(np.int32) @ arc_costs
            assert all(
                np.array_equal(costs[i], arc_costs[path].sum(axis=0))
                for i, path in enumerate(paths)
            )
        else:
            layout = ordinary_layout(stream.seed)
            # The facility generator draws a length-500 vector of regimes before
            # the affected regions and severities. A holdout is its first 100.
            scenarios = {
                k: v[: stream.scenarios] for k, v in disruptions(layout, 500, stream.seed).items()
            }
            penalty = 3 * int(layout["transport"].max()) + 1
            rng = np.random.default_rng([stream.seed, 7009])
            checks = {
                divmod(int(i), stream.scenarios)
                for i in rng.choice(56 * stream.scenarios, 8, replace=False)
            }
            costs, features, _, _, _ = price_layout(layout, scenarios, penalty, checks)
        if (fingerprint(costs), fingerprint(features)) != (
            stream.cost_sha256,
            stream.feature_sha256,
        ):
            raise ValueError(f"Reconstructed arrays differ for {stream.stream_id}")
        np.savez_compressed(output / (stream.stream_id + ".npz"), costs=costs, features=features)
    return len(streams)


def design(stream, costs, features):
    """Yield prefix, property, candidate, direction, intervention and integer offset."""
    if stream.cohort == "initial":
        rng = np.random.default_rng([stream.seed, 991])
        full = costs.max(axis=1)
        for idx in rng.permutation(features.shape[1]):
            member = features[:, idx]
            if member.all() or not member.any():
                continue
            inside, outside = full[member].min(), full[~member].min()
            if inside != outside:
                direction = "include" if inside < outside else "exclude"
                yield costs.shape[1], f"{direction}_{idx}", int(idx), direction, "natural", 0
                return
        raise ValueError(f"No eligible initial property on {stream.stream_id}")

    if stream.model == "path":
        questions = [
            ("include_north_entrance", 0, "include"),
            ("exclude_south_central_bridge", 21, "exclude"),
        ]
    else:
        questions = [("include_site_0", 0, "include"), ("exclude_site_1", 1, "exclude")]
    prefixes = [100] if stream.cohort == "holdout" else [20, 50, 100, 200, 500]
    for m in prefixes:
        for name, idx, direction in questions:
            yield m, name, idx, direction, "natural", 0
            if stream.cohort != "development" or m != 100:
                continue
            good = features[:, idx] if direction == "include" else ~features[:, idx]
            worst = costs[:, :m].max(axis=1)
            plus = int(worst[good].min())
            gap = int(worst[~good].min()) - plus
            scale = max(1, abs(plus))
            for level, target in [
                ("gap1", 1),
                ("pct01", (scale + 99) // 100),
                ("pct05", (5 * scale + 99) // 100),
                ("pct15", (15 * scale + 99) // 100),
            ]:
                yield m, name, idx, direction, level, target - gap


def query_matrix(costs, features, m, index, direction, offset):
    good = features[:, index] if direction == "include" else ~features[:, index]
    matrix = costs[:, :m]
    if offset:
        matrix = matrix.astype(np.int64, copy=True)
        matrix[~good] += offset
    return matrix, good
