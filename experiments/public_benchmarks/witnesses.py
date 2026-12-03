"""Integer-cost witness portfolios at strict tolerance zero (Theorem 4)."""

from collections import namedtuple
from math import ceil, isfinite
from time import perf_counter

import numpy as np
from ortools.linear_solver import pywraplp

Rows = namedtuple("Rows", "supports raw_count unique_count")


def bits(indices):
    return sum(1 << int(i) for i in indices)


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def covering_rows(A, good):
    """Build R_xt and D_xt for every attained threshold, grouping ties."""
    positive = A[good]
    m = A.shape[1]
    universe = (1 << m) - 1
    unique = set()
    raw = 0
    for row in A[~good]:
        order = np.argsort(row, kind="stable")
        begin = 0
        removal = universe
        vmax = np.full(len(positive), np.iinfo(np.int64).min, dtype=np.int64)
        for end in np.r_[np.flatnonzero(np.diff(row[order])) + 1, m]:
            group = order[begin:end]
            threshold = row[group[0]]
            removal ^= bits(group)
            vmax = np.maximum(vmax, positive[:, group].max(axis=1))
            unique.add(removal | (bits(np.flatnonzero(vmax < threshold)) << m))
            raw += 1
            begin = end
    # A superset is redundant because hitting its retained subset entails it.
    retained = []
    for support in sorted(unique, key=lambda v: (v.bit_count(), v)):
        if not any((small & support) == small for small in retained):
            retained.append(support)
    return Rows(tuple(retained), raw, len(unique))


def canonical(A, good, C, Y):
    """Direct integer check, independent of the joint covering-row builder.

    Y always uses original decision indices. Return one attaining completion.
    """
    C, Y = list(C), list(Y)
    assert C and Y and all(good[Y])
    best = None
    for x in np.flatnonzero(~good):
        row = A[x]
        minimum_threshold = row[C].max()
        for threshold in np.unique(row):
            if threshold < minimum_threshold:
                continue
            U = np.flatnonzero(row <= threshold)
            plus = int(A[np.ix_(Y, U)].max(axis=1).min())
            delta = int(threshold) - plus
            if best is None or delta < best[0]:
                best = (delta, int(x), int(threshold), U, plus)
    gamma, x, t, U, plus = best
    neg = np.flatnonzero(~good)
    minus = int(A[np.ix_(neg, U)].max(axis=1).min())
    assert minus - plus == gamma and set(C) <= set(U)
    return dict(
        gamma=gamma,
        worst_U=U.tolist(),
        canonical_violator=x,
        threshold=t,
        v_Yplus=plus,
        v_minus=minus,
    )


def assess(A, good, w, C, Y, k, sep, sep_size):
    C, Y = sorted(C), sorted(Y)
    assert len(C) == len(set(C)) > 0 and len(Y) == len(set(Y)) > 0
    assert 0 <= C[0] and C[-1] < len(w) and len(Y) <= k
    assert 0 <= Y[0] and Y[-1] < len(good)
    evidence_cost = int(w[C].sum())
    checked = canonical(A, good, C, Y)
    assert checked["gamma"] > 0
    worst = list(map(int, A[Y].argmax(axis=1)))
    augmented = sorted(set(C) | set(worst))
    sep_margin = int(A[~good][:, augmented].max(axis=1).min() - A[good].max(axis=1).min())
    cost_aug = int(w[augmented].sum())
    assert sep_margin > 0
    assert sep_size <= len(augmented) <= len(C) + len(Y)
    assert sep <= cost_aug <= evidence_cost + len(Y) * int(max(w))
    return dict(
        C=C,
        Y=Y,
        width_cap=k,
        actual_width=len(Y),
        weight=evidence_cost,
        **checked,
        witness_worst_scenarios=worst,
        augmented_C=augmented,
        augmented_separated_margin=sep_margin,
        augmented_weight=cost_aug,
    )


def optimize(rows, good, w, k, lower=0, incumbent=None, seconds=60, seed=41310):
    """Exact binary MILP. A certified incumbent remains available on timeout."""
    start = perf_counter()
    s = pywraplp.Solver.CreateSolver("SCIP")
    if s is None:
        raise RuntimeError("The installed OR-Tools build lacks SCIP.")
    if not s.SetNumThreads(1):
        raise RuntimeError("SCIP rejected the requested single-thread mode.")
    settings = (
        f"randomization/randomseedshift={seed}\n"
        f"randomization/permutationseed={seed}\nlimits/gap=0\nlimits/absgap=0"
    )
    if not s.SetSolverSpecificParametersAsString(settings):
        raise RuntimeError("SCIP rejected the fixed seed or gap limit.")
    pos = np.flatnonzero(good)
    Z = [s.BoolVar(f"z_{i}") for i in range(len(w))]
    P = [s.BoolVar(f"a_{i}") for i in pos]
    variables = Z + P
    s.Add(s.Sum(Z) >= 1)
    s.Add(s.Sum(P) >= 1)
    s.Add(s.Sum(P) <= k)
    for mask in rows.supports:
        constraint = s.RowConstraint(1, s.infinity(), "")
        for j in indices(mask):
            constraint.SetCoefficient(variables[j], 1)
    objective = s.Sum([int(v) * z for v, z in zip(w, Z)])
    s.Add(objective >= lower)
    best = incumbent
    if incumbent is not None:
        C, Y = incumbent
        s.Add(objective <= int(w[C].sum()))
        s.SetHint(variables, [int(j in C) for j in range(len(w))] + [int(i in Y) for i in pos])
    s.Minimize(objective)
    construction_s = perf_counter() - start
    remaining = seconds - construction_s
    if remaining <= 0:
        return dict(
            status="BUILD_LIMIT",
            C=best[0] if best else [],
            Y=best[1] if best else [],
            lb=lower,
            reported_bound=None,
            wall_s=construction_s,
            build_s=construction_s,
            solver_version=s.SolverVersion(),
            nodes=None,
        )
    s.SetTimeLimit(max(1, int(1000 * remaining)))
    rc = s.Solve()
    names = {
        s.OPTIMAL: "OPTIMAL",
        s.FEASIBLE: "FEASIBLE",
        s.INFEASIBLE: "INFEASIBLE",
        s.ABNORMAL: "ABNORMAL",
        s.NOT_SOLVED: "NOT_SOLVED",
        s.UNBOUNDED: "UNBOUNDED",
    }
    if rc in (s.OPTIMAL, s.FEASIBLE):
        C = [j for j, z in enumerate(Z) if z.solution_value() > 0.5]
        Y = [int(i) for i, a in zip(pos, P) if a.solution_value() > 0.5]
        assert C and Y and len(Y) <= k and abs(s.Objective().Value() - int(w[C].sum())) < 1e-6
        if best is None or int(w[C].sum()) <= int(w[best[0]].sum()):
            best = (C, Y)
    raw_bound = s.Objective().BestBound() if rc in (s.OPTIMAL, s.FEASIBLE) else None
    if raw_bound is not None and isfinite(raw_bound) and abs(raw_bound) < 1e18:
        lower = max(lower, ceil(raw_bound - 1e-6))
    else:
        raw_bound = None
    if rc == s.OPTIMAL:
        assert lower == int(w[best[0]].sum())
    if rc == s.INFEASIBLE:
        assert incumbent is None
    return dict(
        status=names.get(rc, str(rc)),
        C=best[0] if best else [],
        Y=best[1] if best else [],
        lb=int(lower),
        reported_bound=raw_bound,
        wall_s=perf_counter() - start,
        build_s=construction_s,
        solver_version=s.SolverVersion(),
        nodes=int(s.nodes()),
    )
