"""Solve the finite cohort models and replay the prespecified random subsets."""

import json
from time import perf_counter

import numpy as np
import pandas as pd

from sse import Canonical, cover, greedy

from .inputs import DATA, design, query_matrix, read_matrix, stream_catalog, writable_output


def subsequence(key):
    return np.random.default_rng([916211, int(key, 16)])


def deletion(matrix, good, order):
    """Delete in the given order only while the reduced problem still reproduces P."""
    suffix = np.maximum.accumulate(matrix[:, order[::-1]], axis=1)[:, ::-1]
    retained_max = np.full(len(matrix), int(matrix.min()) - 1, dtype=np.int64)
    retained = []
    for j, s in enumerate(order):
        if j + 1 == len(order) and not retained:
            retained.append(int(s))
            break
        after = np.maximum(retained_max, suffix[:, j + 1]) if j + 1 < len(order) else retained_max
        if after[~good].min() <= after[good].min():
            retained.append(int(s))
            np.maximum(retained_max, matrix[:, s], out=retained_max)
    return sorted(retained)


def sample_chains(matrix, good, selected, seed):
    rng = subsequence(seed)
    omitted = np.ones(matrix.shape[1], dtype=bool)
    omitted[selected] = False
    if not omitted.any():
        return []
    initial = matrix[:, selected].max(axis=1)
    rows = []
    for j in range(64):
        order = rng.permutation(len(omitted))
        added = order[omitted[order]]
        costs = np.maximum.accumulate(np.maximum(matrix[:, added], initial[:, None]), axis=1)
        gaps = costs[~good].min(axis=0) - costs[good].min(axis=0)
        fails = np.flatnonzero(gaps[:-1] <= 0)
        rows.append(
            {
                "chain_id": j,
                "bad_steps": len(fails),
                "first_bad_step": int(fails[0] + 1) if len(fails) else None,
                "min_gap": min(int(gaps.min()), int(initial[~good].min() - initial[good].min())),
                "final_gap": int(gaps[-1]),
            }
        )
    return rows


def evaluate(matrix, good, oracle, selected):
    selected = sorted(map(int, selected))
    certificate = oracle.strength(selected)
    reduced = matrix[:, selected].max(axis=1)
    p, n = int(reduced[good].min()), int(reduced[~good].min())
    return {
        "C": json.dumps(selected, separators=(",", ":")),
        "k": len(selected),
        "plus_C": p,
        "minus_C": n,
        "delta_C": n - p,
        "gamma": int(certificate["gamma"]),
        "U_bits": hex(sum(1 << int(i) for i in certificate["U"])),
        "worst_plus": int(certificate["vplus"]),
        "worst_minus": int(certificate["vminus"]),
    }


def solve_query(matrix, good, row, seeds):
    full = matrix.max(axis=1)
    p, n = int(full[good].min()), int(full[~good].min())
    gap = n - p
    row.update(
        vplus=p,
        vminus=n,
        gap=gap,
        rho=gap / max(1, abs(p)),
        status="ELIGIBLE" if gap > 0 else "INELIGIBLE_TIE" if gap == 0 else "INELIGIBLE_OPPOSITE",
    )
    if gap <= 0:
        return [], [], []
    m = matrix.shape[1]
    oracle = Canonical(matrix, good)
    supports = oracle.rows(0)
    if row["cohort"] == "initial":
        order = np.random.default_rng([row["seed"], 721]).permutation(m)
    else:
        order = subsequence(seeds.deletion_seed).permutation(m)
    strategies = ["SSE-EXACT", "SEPARATED-EXACT", "SSE-GREEDY", "PROPERTY-DELETION"]
    if row["cohort"] == "initial":
        strategies.append("VALUE-EXACT")
    methods = []
    for method in strategies:
        start = perf_counter()
        solver_status = "EVALUATED"
        lower = None
        if method == "PROPERTY-DELETION":
            selected = deletion(matrix, good, order)
        elif method == "SSE-GREEDY":
            selected = greedy(supports, m)
            if row["cohort"] == "initial":
                # The initial comparison also records the already proven exact
                # lower bound alongside each feasible greedy incumbent.
                lower = methods[0]["lower_bound"]
        else:
            if method == "SSE-EXACT":
                constraints = supports
            elif method == "SEPARATED-EXACT":
                constraints = [np.flatnonzero(x > p).tolist() for x in matrix[~good]]
            else:
                constraints = [np.flatnonzero(x >= p).tolist() for x in matrix]
            selected, proof = cover(constraints, m, time_limit=60)
            solver_status, lower = proof["status"], proof["lb"]
            if solver_status != "OPTIMAL" or lower != len(selected):
                raise RuntimeError(f"No minimum proof on {row['query_id']}, {method}: {proof}")
        elapsed = perf_counter() - start
        result = evaluate(matrix, good, oracle, selected)
        methods.append(
            dict(
                query_id=row["query_id"],
                method=method,
                solver_status=solver_status,
                lower_bound=lower,
                method_s=elapsed,
                **result,
            )
        )
    by_method = {s["method"]: s for s in methods}
    sse, sep = by_method["SSE-EXACT"], by_method["SEPARATED-EXACT"]
    deleted = by_method["PROPERTY-DELETION"]
    row.update(
        kappa=sse["k"],
        sep_size=sep["k"],
        sep_ratio=sep["k"] / sse["k"],
        greedy_size=by_method["SSE-GREEDY"]["k"],
        del_initial_gap=deleted["delta_C"],
        del_gamma=deleted["gamma"],
    )
    draws, chains = [], []
    if row["cohort"] == "holdout":
        rng = subsequence(seeds.triple_seed)
        for j in range(24):
            values = evaluate(matrix, good, oracle, rng.choice(m, 3, replace=False))
            draws.append(
                dict(
                    query_id=row["query_id"],
                    draw=j,
                    **{k: values[k] for k in ["C", "delta_C", "gamma", "U_bits"]},
                )
            )
        ok = sum(d["delta_C"] > 0 for d in draws)
        row.update(
            fixed3_draws=len(draws),
            fixed3_initial_success=ok,
            fixed3_bad_given_success=sum(d["delta_C"] > 0 and d["gamma"] <= 0 for d in draws),
            fixed3_initial_failure_p=1 - ok / len(draws),
        )
        chains = [
            dict(query_id=row["query_id"], **r)
            for r in sample_chains(matrix, good, json.loads(deleted["C"]), seeds.reinstatement_seed)
        ]
        row.update(
            del_chains=len(chains), del_failed_chains=sum(c["bad_steps"] > 0 for c in chains)
        )
    return methods, draws, chains


def run(output, cohort=None, seed=None, matrix_dir=None):
    output = writable_output(output)
    streams = stream_catalog()
    if cohort:
        streams = streams[streams.cohort == cohort]
    if seed is not None:
        streams = streams[streams.seed == seed]
    if streams.empty:
        raise ValueError("No matching stream.")
    keys = pd.read_csv(DATA / "substream_seeds.csv.gz").set_index(["stream_id", "m", "property_id"])
    queries, methods, draws, chains = [], [], [], []
    for stream in streams.itertuples():
        costs, features = read_matrix(stream, matrix_dir)
        for m, prop, index, direction, variant, offset in design(stream, costs, features):
            matrix, good = query_matrix(costs, features, m, index, direction, offset)
            key = f"{stream.stream_id}/m{m}/{prop}/{variant}"
            row = {
                "query_id": key,
                "stream_id": stream.stream_id,
                "cohort": stream.cohort,
                "model": stream.model,
                "seed": stream.seed,
                "m": m,
                "property_id": prop,
                "direction": direction,
                "candidate_index": index,
                "variant": variant,
                "offset": offset,
            }
            rng_keys = None if stream.cohort == "initial" else keys.loc[(stream.stream_id, m, prop)]
            mr, tr, cr = solve_query(matrix, good, row, rng_keys)
            queries.append(row)
            methods.extend(mr)
            draws.extend(tr)
            chains.extend(cr)
    for name, rows, columns in [
        ("queries", queries, []),
        ("certificates", methods, []),
        ("uniform_triples", draws, ["query_id", "draw", "C", "delta_C", "gamma", "U_bits"]),
        (
            "reinstatement",
            chains,
            ["query_id", "chain_id", "bad_steps", "first_bad_step", "min_gap", "final_gap"],
        ),
    ]:
        frame = pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)
        frame.to_csv(output / (name + ".csv.gz"), index=False)
    return len(queries)
