"""Original complete OR-Library nominal models for the two 50-customer sources."""

import warnings
from decimal import Decimal
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def test(root, name, target):
    it = iter((root / "sources" / (name + ".txt")).read_text().split())
    nf, nc = int(next(it)), int(next(it))
    opening = []
    cap = []
    for i in range(nf):
        cap.append(int(next(it)))
        f = 80 * Decimal(next(it))
        assert int(f) == f
        opening.append(int(f))
    alloc = []
    dem = []
    for j in range(nc):
        d = int(next(it))
        dem.append(d)
        row = []
        for i in range(nf):
            v = 80 * Decimal(next(it))
            assert int(v) == v and int(v) % d == 0
            row.append(int(v))
        alloc.append(row)
    alloc = np.array(alloc, np.int64).T
    dem = np.array(dem)
    cap = np.array(cap)
    opening = np.array(opening)
    # Assignment fraction per customer. Capacity and per-facility activation constraints.
    f = nf + np.arange(nf * nc).reshape(nf, nc)
    rid = np.r_[
        np.tile(np.arange(nc), nf),
        nc + np.arange(nf * nc),
        nc + np.arange(nf * nc),
        nc + nf * nc + np.repeat(np.arange(nf), nc),
        nc + nf * nc + np.arange(nf),
    ]
    cid = np.r_[f.ravel(), f.ravel(), np.repeat(np.arange(nf), nc), f.ravel(), np.arange(nf)]
    val = np.r_[np.ones(2 * nf * nc), -np.ones(nf * nc), np.tile(dem, nf), -cap]
    mat = coo_matrix((val, (rid, cid)), shape=(nc + nf * nc + nf, nf + nf * nc)).tocsr()
    con = LinearConstraint(
        mat,
        np.r_[np.ones(nc), np.full(nf * nc + nf, -np.inf)],
        np.r_[np.ones(nc), np.zeros(nf * nc + nf)],
    )
    start = perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
        res = milp(
            np.r_[opening, alloc.ravel()],
            bounds=Bounds(0, 1),
            integrality=np.r_[np.ones(nf), np.zeros(nf * nc)],
            constraints=con,
            options=dict(threads=1, time_limit=90, mip_rel_gap=0),
        )
    elapsed = perf_counter() - start
    result = dict(
        source_id=name,
        full_original_sites=nf,
        full_original_customers=nc,
        published=target,
        status=res.message,
        elapsed_s=elapsed,
        solver_lb=res.mip_dual_bound / 80,
        solver_ub=res.fun / 80,
    )
    chosen = res.x[:nf] > 0.5
    flow = np.rint(res.x[nf:].reshape(nf, nc) * dem).astype(int)
    assert np.array_equal(flow.sum(axis=0), dem) and np.all(flow.sum(axis=1) <= chosen * cap)
    objective = int(opening[chosen].sum() + np.sum((alloc // dem) * flow))
    assert abs(objective - res.fun) < 1e-3
    if res.status == 0 and objective - 1 < res.mip_dual_bound <= objective + 0.001:
        assert abs(objective / 80 - target) <= 0.000501
        result.update(
            status="OPTIMAL_REFERENCE_MATCH",
            objective=objective / 80,
            open_original_ids=" ".join(map(str, np.flatnonzero(chosen))),
        )
    return result
