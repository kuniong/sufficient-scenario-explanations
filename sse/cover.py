"""Exact and greedy minimum-weight covers over scenario indices."""

import warnings
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix


def _reduced_rows(rows, m):
    raw = list(rows)
    unique = set()
    for row in raw:
        ids = list(row)
        if any(
            isinstance(s, (bool, np.bool_))
            or not isinstance(s, (int, np.integer))
            or not 0 <= s < m
            for s in ids
        ):
            raise ValueError("Cover row contains an invalid scenario ID.")
        unique.add(sum(1 << int(s) for s in set(ids)))
    retained = []
    # A subset row implies its superset. Check in nondecreasing cardinality order.
    for row in sorted(unique, key=lambda v: (v.bit_count(), v)):
        if not any(row & earlier == earlier for earlier in retained):
            retained.append(row)
    return retained, len(raw), len(unique)


def _weights(m, weights):
    if isinstance(m, (bool, np.bool_)) or not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError("The number of scenarios must be a positive integer.")
    w = np.ones(m, dtype=np.int64) if weights is None else np.asarray(weights)
    if w.shape != (m,) or w.dtype.kind not in "iu" or np.any(w <= 0):
        raise ValueError("Use a positive integer verification cost per scenario.")
    if sum(map(int, w)) > 2**45:
        raise ValueError("Cover weights exceed the numerical range of this solver wrapper.")
    return w


def cover(rows, m, weights=None, time_limit=30.0):
    """Minimum nonempty cover. Report a solver bound separately from any incumbent."""
    start = perf_counter()
    w = _weights(m, weights)
    reduced, raw_count, uniq_count = _reduced_rows(rows, m)
    meta = dict(
        raw_rows=raw_count,
        unique_rows=uniq_count,
        retained_rows=len(reduced),
        preprocess_s=perf_counter() - start,
        solve_s=0.0,
        nodes=0,
        lb=None,
        objective=None,
        status="INFEASIBLE",
    )
    if 0 in reduced:
        return [], meta
    if not reduced:
        sid = int(w.argmin())
        meta.update(status="OPTIMAL", lb=int(w[sid]), objective=int(w[sid]))
        return [sid], meta
    # Every nonempty row already enforces that at least one scenario is selected.
    start = perf_counter()
    matrix = csr_matrix([[int(mask >> s & 1) for s in range(m)] for mask in reduced], dtype=float)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
        res = milp(
            w.astype(float),
            integrality=np.ones(m),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(matrix, 1, np.inf),
            options=dict(mip_rel_gap=0.0, time_limit=time_limit, threads=1),
        )
    meta.update(
        solve_s=perf_counter() - start,
        status={0: "OPTIMAL", 1: "TIME_LIMIT", 2: "INFEASIBLE", 3: "UNBOUNDED", 4: "ERROR"}.get(
            res.status, "UNKNOWN"
        ),
        nodes=getattr(res, "mip_node_count", None),
    )
    bound = getattr(res, "mip_dual_bound", None)
    if bound is not None and np.isfinite(bound):
        meta["lb"] = float(bound)
    if res.x is None:
        return [], meta
    if np.max(np.abs(res.x - np.rint(res.x))) > 1e-6:
        raise ArithmeticError("Nonintegral cover incumbent.")
    chosen = np.flatnonzero(res.x > 0.5).tolist()
    bits = sum(1 << s for s in chosen)
    if not all(bits & row for row in reduced):
        raise ArithmeticError("Solver incumbent violates a cover row.")
    obj = sum(int(w[s]) for s in chosen)
    if meta["status"] == "OPTIMAL" and (meta["lb"] is None or abs(obj - meta["lb"]) > 1e-6):
        raise ArithmeticError("Optimal solver status lacks matching lower bound.")
    meta["objective"] = obj
    return chosen, meta


def greedy(rows, m, weights=None):
    """Greedy maximum uncovered retained rows per unit cost, lowest-ID ties."""
    w = _weights(m, weights)
    uncovered, _, _ = _reduced_rows(rows, m)
    if 0 in uncovered:
        return []
    if not uncovered:
        return [int(w.argmin())]
    chosen = []
    while uncovered:
        best, best_gain = 0, -1
        for s in range(m):
            gain = sum(bool(mask & (1 << s)) for mask in uncovered)
            if gain * int(w[best]) > best_gain * int(w[s]):
                best, best_gain = s, gain
        chosen.append(best)
        uncovered = [mask for mask in uncovered if not (mask & (1 << best))]
    return sorted(chosen)
