"""Verify saved integer certificates against costs, membership and deterministic draws."""

import json

import numpy as np
import pandas as pd

from .analysis import sample_chains, subsequence
from .inputs import DATA, OBSERVATIONS, design, query_matrix, read_matrix, stream_catalog


class MarginCheck:
    """Per-rival canonical scores; the query checks the minimum admissible threshold."""

    def __init__(self, matrix, good):
        matrix.shape[1]
        self.rivals = np.asarray(matrix[~good], dtype=np.int64)
        self.costs = np.sort(self.rivals, axis=1)
        self.scores = np.empty_like(self.costs)
        for i, row in enumerate(self.rivals):
            order = np.argsort(row, kind="stable")
            thresholds = self.costs[i]
            tie_end = np.searchsorted(thresholds, thresholds, side="right") - 1
            good_costs = np.maximum.accumulate(matrix[good][:, order], axis=1)
            self.scores[i] = thresholds - good_costs.min(axis=0)[tie_end]

    def strength(self, selected):
        admissible = self.costs >= self.rivals[:, selected].max(axis=1)[:, None]
        return int(self.scores[admissible].min())


def verify(observations=OBSERVATIONS, matrix_dir=None):
    rows = pd.read_csv(observations / "queries.csv.gz").set_index("query_id", verify_integrity=True)
    methods = pd.read_csv(observations / "certificates.csv.gz")
    draws = pd.read_csv(observations / "uniform_triples.csv.gz")
    chains = pd.read_csv(observations / "reinstatement.csv.gz")
    assert not methods.duplicated(["query_id", "method"]).any()
    assert not draws.duplicated(["query_id", "draw"]).any()
    assert not chains.duplicated(["query_id", "chain_id"]).any()
    by_method = {key: g for key, g in methods.groupby("query_id")}
    initial_attempts = pd.read_csv(OBSERVATIONS / "initial_property_selection.csv")
    by_draw = {key: g.sort_values("draw") for key, g in draws.groupby("query_id")}
    by_chain = {key: g.sort_values("chain_id") for key, g in chains.groupby("query_id")}
    seeds = pd.read_csv(DATA / "substream_seeds.csv.gz").set_index(
        ["stream_id", "m", "property_id"]
    )
    visited = set()
    small_sufficient = 0
    for stream in stream_catalog().itertuples():
        costs, features = read_matrix(stream, matrix_dir)
        if stream.cohort == "initial":
            trials = initial_attempts[initial_attempts.instance_id == stream.stream_id].sort_values(
                "rank"
            )
            perm = np.random.default_rng([stream.seed, 991]).permutation(stream.features)
            assert list(trials.candidate_index) == list(perm[: len(trials)])
            assert (
                trials.status.iloc[-1] == "SELECTED"
                and trials.status.iloc[:-1].eq("FULL_TIE").all()
            )
            for trial in trials.itertuples():
                inside = features[:, trial.candidate_index]
                full = costs.max(axis=1)
                assert (full[inside].min(), full[~inside].min()) == (trial.v_in, trial.v_out)
        for m, prop, index, direction, variant, offset in design(stream, costs, features):
            key = f"{stream.stream_id}/m{m}/{prop}/{variant}"
            result = rows.loc[key]
            visited.add(key)
            assert (
                result.m,
                result.seed,
                result.property_id,
                result.candidate_index,
                result.offset,
            ) == (m, stream.seed, prop, index, offset)
            A, good = query_matrix(costs, features, m, index, direction, offset)
            full = A.max(axis=1)
            p, n = int(full[good].min()), int(full[~good].min())
            assert (p, n, n - p) == (result.vplus, result.vminus, result.gap)
            assert np.isclose((n - p) / max(1, abs(p)), result.rho)
            if n <= p:
                assert key not in by_method and key not in by_draw and key not in by_chain
                assert result.status == ("INELIGIBLE_TIE" if n == p else "INELIGIBLE_OPPOSITE")
                continue
            assert result.status == "ELIGIBLE"
            oracle = MarginCheck(A, good)
            if stream.cohort == "initial":
                small_sufficient += int(all(oracle.strength([s]) > 0 for s in range(m)))
            sizes = {}
            for record in by_method[key].itertuples():
                C = json.loads(record.C)
                assert len(set(C)) == len(C) == record.k and min(C) >= 0 and max(C) < m
                u = int(record.U_bits, 16)
                assert not u >> m
                U = [s for s in range(m) if (u >> s) & 1]
                assert set(C) <= set(U)
                a, b = A[:, C].max(axis=1), A[:, U].max(axis=1)
                plus, minus = a[good].min(), a[~good].min()
                wp, wn = b[good].min(), b[~good].min()
                assert (plus, minus, minus - plus) == (
                    record.plus_C,
                    record.minus_C,
                    record.delta_C,
                )
                assert (wp, wn, wn - wp) == (record.worst_plus, record.worst_minus, record.gamma)
                assert oracle.strength(C) == record.gamma
                sizes[record.method] = len(C)
                if record.method.endswith("-EXACT"):
                    assert record.solver_status == "OPTIMAL" and record.lower_bound == len(C)
                if record.method == "SEPARATED-EXACT":
                    assert minus > p
                if record.method == "VALUE-EXACT":
                    assert min(plus, minus) == p
                if record.method == "PROPERTY-DELETION":
                    assert (
                        record.delta_C == result.del_initial_gap > 0
                        and record.gamma == result.del_gamma
                    )
                    deleted = C
                if record.method in ["SSE-EXACT", "SSE-GREEDY", "SEPARATED-EXACT"]:
                    assert record.gamma > 0
            assert (
                sizes["SSE-EXACT"] == result.kappa and sizes["SEPARATED-EXACT"] == result.sep_size
            )
            assert sizes["SSE-GREEDY"] == result.greedy_size
            if stream.cohort == "holdout":
                sub = seeds.loc[(stream.stream_id, m, prop)]
                rng = subsequence(sub.triple_seed)
                g = by_draw[key]
                assert len(g) == 24 and list(g.draw) == list(range(24))
                for d in g.itertuples():
                    C = sorted(map(int, rng.choice(m, 3, replace=False)))
                    assert C == json.loads(d.C)
                    x = A[:, C].max(axis=1)
                    assert (
                        x[~good].min() - x[good].min() == d.delta_C
                        and oracle.strength(C) == d.gamma
                    )
                    um = int(d.U_bits, 16)
                    U = [s for s in range(m) if (um >> s) & 1]
                    z = A[:, U].max(axis=1)
                    assert set(C) <= set(U) and z[~good].min() - z[good].min() == d.gamma
                assert (g.delta_C > 0).sum() == result.fixed3_initial_success
                assert ((g.delta_C > 0) & (g.gamma <= 0)).sum() == result.fixed3_bad_given_success
                new = pd.DataFrame(sample_chains(A, good, deleted, sub.reinstatement_seed))
                saved = by_chain[key][new.columns].reset_index(drop=True)
                pd.testing.assert_frame_equal(new.astype(float), saved.astype(float))
                assert (new.bad_steps > 0).sum() == result.del_failed_chains and len(
                    new
                ) == result.del_chains
    eligible = set(rows[rows.status == "ELIGIBLE"].index)
    sampled = set(rows[(rows.cohort == "holdout") & (rows.status == "ELIGIBLE")].index)
    assert (
        visited == set(rows.index)
        and set(by_method) == eligible
        and set(by_draw) == set(by_chain) == sampled
    )
    assert small_sufficient == 36 and len(rows) == 1138 and len(sampled) == 214
    return {
        "streams": stream_catalog().shape[0],
        "queries": len(rows),
        "certificates": len(methods),
        "initial_every_singleton_sufficient": small_sufficient,
        "uniform_triples": len(draws),
        "reinstatement_chains": len(chains),
    }
