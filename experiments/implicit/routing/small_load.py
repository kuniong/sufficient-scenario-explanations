"""Complete small-load route LP dual and feasible integer upper plan for C101."""

import warnings
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from .bounds import catalog


def cell(demand, mat, o, cfg, opening, fee):
    start = perf_counter()
    n = len(demand)
    groups, cost, A = catalog(demand, 40, mat, o, fee)
    options = dict(threads=1, time_limit=cfg["lp_limit_s"])
    scale = cfg["integer_dual_scale"]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options")
        lp = linprog(
            cost, A_eq=A, b_eq=np.ones(n), bounds=(0, None), method="highs", options=options
        )
        raw = lp.eqlin.marginals
        dual = (
            np.floor(scale * raw).astype(np.int64)
            if raw is not None and np.isfinite(raw).all()
            else np.zeros(n, np.int64)
        )
        reduced = scale * cost - np.concatenate([dual[g].sum(axis=1) for g in groups])
        correction = max(0, -int(reduced.min()))
        dual -= correction
        assert np.all(scale * cost >= np.concatenate([dual[g].sum(axis=1) for g in groups]))
        dv = opening + (-int((-dual.sum()) // scale))
        sol = milp(
            cost,
            integrality=np.ones(len(cost)),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(A, 1, 1),
            options={"threads": 1, "mip_rel_gap": 0, "time_limit": cfg["milp_limit_s"]},
        )
    routes = []
    uv = None
    if sol.x is not None and np.max(abs(sol.x - np.rint(sol.x))) <= 1e-5:
        picked = sol.x > 0.5
        assert (A[:, picked].sum(axis=1) == 1).all()
        idx = 0
        for g in groups:
            routes += g[picked[idx : idx + len(g)]].tolist()
            idx += len(g)
        uv = opening + int(cost[picked].sum())
        assert dv <= uv
    return dict(
        lp_status=int(lp.status),
        milp_status=int(sol.status),
        columns=len(cost),
        dual_lb=dv,
        primal_ub=uv,
        milp_dual_metadata=float(sol.mip_dual_bound)
        if getattr(sol, "mip_dual_bound", None) is not None
        else None,
        dual_scaled=dual.tolist(),
        primal_routes=routes,
        dual_correction=correction,
        run_s=perf_counter() - start,
    )
