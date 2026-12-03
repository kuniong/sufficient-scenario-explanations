"""Classical nested separation with a hitting master and a flow-based inner oracle."""

import gzip
import json
from time import perf_counter

import numpy as np

from .flow import Flow, Unresolved


def model(root, seed):
    folder = root / "models/paths"
    p = next(folder.glob(f"pathlarge_{seed}_*.json"))
    spec = json.loads(p.read_text(encoding="utf8"))
    with np.load(p.with_suffix(".npz")) as z:
        spec["arc_costs"] = z["arc_costs"]
    return p.stem, spec


def common(run, a, d, r):
    S = list(range(run.m))
    g = run.restricted(a, d, S)
    b = run.restricted(a, 1 - d, S)
    assert g is not None and b is not None
    r.update(vplus=g[0], vminus=b[0])
    if b[0] <= g[0]:
        r["status"] = "INELIGIBLE"
        return None
    r.update(lb=1, ub=run.m, C=S, first_certificate_s=perf_counter() - run.start)
    return g, b


def baseline(run, a, d, r):
    full = common(run, a, d, r)
    if not full:
        return
    g, _ = full
    pool = [g[1]]
    cuts = []
    while True:
        C = run.master(cuts)
        r["lb"] = len(C)
        run.record("master_candidate", C=C, LB=len(C), UB=r["ub"])
        while True:
            z = run.inner(C, a, d, pool, 0)
            if z is None:
                r.update(
                    status="OPTIMAL", C=C, ub=len(C), first_compact_s=perf_counter() - run.start
                )
                run.record("minimum_proven", C=C, LB=len(C), UB=len(C), proof="inner infeasible")
                return
            x, t, U = z
            p = run.restricted(a, d, U)
            if t <= p[0]:
                v = run.restricted(a, 1 - d, U)
                assert v[0] <= t <= p[0]
                cut = sorted(set(range(run.m)) - set(U))
                assert cut and set(C).isdisjoint(cut)
                cuts.append(cut)
                run.record(
                    "bad_completion",
                    C=C,
                    U=U,
                    cut=cut,
                    t=t,
                    x=np.flatnonzero(x).tolist(),
                    vplus=p[0],
                    vminus=v[0],
                )
                break
            assert not any(np.array_equal(p[1], y) for y in pool)
            pool.append(p[1])
            run.record(
                "desirable_refinement", C=C, U=U, t=t, vplus=p[0], y=np.flatnonzero(p[2]).tolist()
            )


def solve(root, seed, j, method):
    config = json.loads((root / "settings/paths.json").read_text())
    iid, sp = model(root, seed)
    L = (len(sp["nodes"]) - 2) // 4
    a = sp["arc_labels"].index(["enter_0", f"segment_{L // 2}_1"][j])
    d = 1 - j
    pid = config["directions"][j]
    trace = []
    runner = Flow(
        sp,
        dict(
            per_case_limit_s=config["per_query_method_seconds"],
            solve_limit_s=config["per_milp_max_seconds"],
        ),
        trace,
        iid,
        method,
    )
    r = dict(
        base_id=iid,
        seed=seed,
        property_id=pid,
        m=runner.m,
        layers=L,
        method=method,
        status="UNKNOWN",
        lb=None,
        ub=None,
        C=None,
        first_certificate_s=None,
        first_compact_s=None,
        note=None,
    )
    try:
        if method == "NESTED_LONG":
            baseline(runner, a, d, r)
        else:
            from .hybrid import hybrid

            hybrid(runner, a, d, r)
    except Unresolved as e:
        r["note"] = str(e)
    r.update(
        wall_s=perf_counter() - runner.start,
        outer_candidates=sum(e["event"] == "master_candidate" for e in trace),
        bad_cuts=sum(e["event"] == "bad_completion" for e in trace),
        inner_disjunctive_solves=sum(e["event"] == "inner" for e in trace),
        gap=(r["ub"] - r["lb"]) / r["ub"] if r["ub"] else None,
    )
    out = root / "records/paths"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{seed}_{j}_{method}"
    with gzip.open(out / (stem + "_trace.jsonl.gz"), "wt", encoding="utf8") as f:
        for e in trace:
            f.write(json.dumps(e, default=lambda x: x.item(), allow_nan=False) + "\n")
    (out / (stem + ".json")).write_text(
        json.dumps(r, indent=2, default=lambda x: x.item(), allow_nan=False), encoding="utf8"
    )
    print(iid, pid, method, r["status"], r["lb"], r["ub"], round(r["wall_s"], 2), flush=True)
    return r
