"""Check the finite-matrix oracle against the definition over all completions."""

from itertools import combinations

import numpy as np
import pytest

from sse import Canonical, cover, greedy


def subsets(size):
    return [tuple(s) for k in range(1, size + 1) for s in combinations(range(size), k)]


@pytest.mark.parametrize("seed", range(10))
def test_all_completions_and_weighted_minima(seed):
    rng = np.random.default_rng(seed)
    A = rng.integers(-3, 6, size=(5, 5))
    good = np.array([True, False, True, False, True])
    w = rng.integers(1, 5, size=A.shape[1])
    oracle = Canonical(A, good)
    all_sets = subsets(A.shape[1])
    gaps = {}
    for u in all_sets:
        costs = A[:, u].max(axis=1)
        gaps[u] = int(costs[~good].min() - costs[good].min())
    strengths = {c: min(gaps[u] for u in all_sets if set(c) <= set(u)) for c in all_sets}
    for c, gamma in strengths.items():
        witness = oracle.strength(c)
        assert set(c) <= set(witness["U"])
        assert gamma == witness["gamma"] == gaps[tuple(witness["U"])]
    for eps in (0, 1):
        rows = oracle.rows(eps)
        expected = [int(w[list(c)].sum()) for c, gamma in strengths.items() if gamma > eps]
        chosen, proof = cover(rows, len(w), w)
        if expected:
            assert proof["status"] == "OPTIMAL"
            assert proof["objective"] == min(expected) == proof["lb"] == w[chosen].sum()
            assert strengths[tuple(chosen)] > eps
            assert strengths[tuple(greedy(rows, len(w), w))] > eps
        else:
            assert proof["status"] == "INFEASIBLE" and chosen == []


def test_inconclusive_separated_bound_can_have_a_sufficient_singleton():
    matrix = np.array([[1, 10, 1], [1, 1, 10], [2, 11, 0], [2, 0, 11]])
    mask = np.array([True, True, False, False])
    oracle = Canonical(matrix, mask)
    selected, proof = cover(oracle.rows(0), 3, [1, 4, 4])
    assert selected == [0] and proof["objective"] == 1
    assert oracle.strength(selected)["gamma"] == 1
    full_desirable = matrix[mask].max(axis=1).min()
    separated = [np.flatnonzero(row > full_desirable) for row in matrix[~mask]]
    assert cover(separated, 3, [1, 4, 4])[1]["objective"] == 8


def test_empty_rows_nonempty_evidence_and_weight_validation():
    assert cover([], 3, [4, 2, 3])[0] == [1]
    assert cover([[]], 3)[1]["status"] == "INFEASIBLE"
    with pytest.raises(ValueError):
        cover([[0]], 2, [1, 0])
    oracle = Canonical([[1], [2]], np.array([True, False]))
    with pytest.raises(ValueError):
        oracle.strength([])


def test_integer_indices_exclude_booleans_and_allow_duplicate_scenarios():
    with pytest.raises(ValueError):
        cover([[1, True]], 2)
    with pytest.raises(ValueError):
        greedy([[0]], True)
    assert cover([[1, 1]], 2)[0] == [1]
    oracle = Canonical([[1], [2]], [True, False])
    with pytest.raises(ValueError):
        oracle.strength([False])
    with pytest.raises(ValueError):
        oracle.rows(True)
