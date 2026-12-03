"""Paired exhaustive and canonical verification on fixed 12-decision matrices."""

from time import perf_counter

import numpy as np

from sse import Canonical, cover


def indices(mask, m):
    return [s for s in range(m) if mask >> s & 1]


def restricted(A, good, C):
    values = A[:, C].max(axis=1)
    return int(values[good].min()), int(values[~good].min())


def oracle(A, good):
    """Exhaust all completion values, then take the minimum over supersets."""
    m = A.shape[1]
    if m > 16:
        raise ValueError("Explicit oracle is capped at 16 scenarios.")
    vp, vm = np.zeros((2, 1 << m), dtype=np.int64)
    for mask in range(1, 1 << m):
        vp[mask], vm[mask] = restricted(A, good, indices(mask, m))
    delta = vm - vp
    gamma = delta.copy()
    for j in range(m):
        step = 1 << j
        blocks = gamma.reshape(-1, 2 * step)
        blocks[:, :step] = np.minimum(blocks[:, :step], blocks[:, step:])
    # Empty scenario set has no model value and is never queried.
    return vp, vm, delta, gamma


def scaling(m, seed):
    rng = np.random.default_rng(seed)
    n = 12
    A = rng.integers(0, 19, size=(n, m))
    A[0] = np.minimum(A[0], 16)
    good = np.arange(n) < 6
    for x in range(6, n):
        A[x, int(rng.integers(m))] = 20
    start = perf_counter()
    _, _, _, gamma = oracle(A, good)
    opt = min(s.bit_count() for s in range(1, len(gamma)) if gamma[s] > 0)
    tex = perf_counter() - start
    start = perf_counter()
    k = Canonical(A, good)
    C, p = cover(k.rows(0), m)
    assert k.strength(C)["gamma"] == gamma[sum(1 << s for s in C)]
    tcan = perf_counter() - start
    assert len(C) == opt and p["status"] == "OPTIMAL"
    return {
        "m": m,
        "seed": seed,
        "n": n,
        "completion_count": (1 << m) - 1,
        "sse_size": opt,
        "exhaustive_s": tex,
        "canonical_cover_s": tcan,
        "canonical_count": k.stats["canonical_count"],
        "distinct_completions": k.stats["distinct_completions"],
        "retained_rows": p["retained_rows"],
        "status": "OPTIMAL",
    }
