"""Warm comparable classical inner MILP, with no prefix or cut-bank acceleration."""

import gzip
import json
from time import perf_counter

import numpy as np

from .flow import Flow, Unresolved
from .separation import common, model


def run_one(root, seed, j):
    cfg = json.loads((root / "settings/paths.json").read_text())
    iid, sp = model(root, seed)
    L = (len(sp["nodes"]) - 2) // 4
    a = sp["arc_labels"].index(["enter_0", f"segment_{L // 2}_1"][j])
    d = 1 - j
    method = "WARM_CLASSICAL"
    ev = []
    run = Flow(
        sp,
        dict(
            per_case_limit_s=cfg["per_query_method_seconds"],
            solve_limit_s=cfg["per_milp_max_seconds"],
        ),
        ev,
        iid,
        method,
    )
    r = dict(
        base_id=iid,
        method=method,
        seed=seed,
        property_id=cfg["directions"][j],
        m=run.m,
        layers=L,
        status="UNKNOWN",
        lb=None,
        ub=None,
        C=None,
        first_certificate_s=None,
        first_compact_s=None,
        note=None,
    )
    try:
        full = common(run, a, d, r)
        if full is None:
            raise Unresolved("Full model proves this direction ineligible.")
        g, b = full
        B = g[0]
        C = [int(b[1].argmax())]
        while True:
            b = run.restricted(a, 1 - d, C)
            if b[0] > B:
                break
            s = int(b[1].argmax())
            assert s not in C
            C.append(s)
        r.update(
            ub=len(C), C=sorted(C), warm_size=len(C), first_compact_s=perf_counter() - run.start
        )
        run.record("warm_separated", C=r["C"], UB=r["ub"], LB=r["lb"], B=B, vminus=b[0])
        pool = [g[1]]
        cuts = []
        while True:
            C = run.master(cuts)
            r["lb"] = len(C)
            run.record("master_candidate", C=C, LB=len(C), UB=r["ub"])
            if len(C) == r["ub"]:
                r["status"] = "OPTIMAL"
                run.record("minimum_proven", proof="warm incumbent meets lower bound")
                break
            v = run.restricted(a, 1 - d, C)
            run.record("separated_screen", C=C, decisive=v[0] > B, vminus=v[0], B=B)
            if v[0] > B:
                r.update(C=C, ub=len(C), status="OPTIMAL")
                run.record("minimum_proven", proof="separated bound")
                break
            while True:
                z = run.inner(C, a, d, pool, 0)
                if z is None:
                    r.update(C=C, ub=len(C), status="OPTIMAL")
                    run.record("minimum_proven", proof="inner infeasible")
                    break
                x, t, U = z
                p = run.restricted(a, d, U)
                if t <= p[0]:
                    v = run.restricted(a, 1 - d, U)
                    assert v[0] <= t <= p[0]
                    cut = sorted(set(range(run.m)) - set(U))
                    assert cut and not set(C) & set(cut) and cut not in cuts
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
                    "desirable_refinement",
                    C=C,
                    U=U,
                    t=t,
                    vplus=p[0],
                    y=np.flatnonzero(p[2]).tolist(),
                )
            if r["status"] == "OPTIMAL":
                break
    except Unresolved as e:
        r["note"] = str(e)
    r.update(
        wall_s=perf_counter() - run.start,
        outer_candidates=sum(e["event"] == "master_candidate" for e in ev),
        bad_cuts=sum(e["event"] == "bad_completion" for e in ev),
        inner_disjunctive_solves=sum(e["event"] == "inner" for e in ev),
        gap=(r["ub"] - r["lb"]) / r["ub"] if r["ub"] else None,
    )
    out = root / "records/paths"
    stem = f"{seed}_{j}_{method}"
    with gzip.open(out / (stem + "_trace.jsonl.gz"), "wt", encoding="utf8") as f:
        for e in ev:
            f.write(json.dumps(e, default=lambda x: x.item(), allow_nan=False) + "\n")
    (out / (stem + ".json")).write_text(json.dumps(r, indent=2), encoding="utf8")
    print(stem, r["status"], r["lb"], r["ub"], r["wall_s"], flush=True)
