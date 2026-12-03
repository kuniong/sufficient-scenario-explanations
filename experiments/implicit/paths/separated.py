"""Minimum separated-value certificate with exact implicit negative-path cut generation."""

import json
from itertools import combinations
from time import perf_counter

import numpy as np

from .flow import Flow, Unresolved
from .hybrid import ids
from .pruning import LaneDAG
from .separation import common, model


def solve(root, seed, j, properties):
    cfg = json.loads((root / "settings/paths.json").read_text())
    iid, sp = model(root, seed)
    L = (len(sp["nodes"]) - 2) // 4
    a = sp["arc_labels"].index(["enter_0", f"segment_{L // 2}_1"][j])
    d = 1 - j
    run = Flow(
        sp,
        dict(
            per_case_limit_s=cfg["per_query_method_seconds"],
            solve_limit_s=cfg["per_milp_max_seconds"],
        ),
        [],
        iid,
        "MIN_SEPARATED",
    )
    r = dict(
        base_id=iid,
        property_id=properties[j],
        seed=seed,
        j=j,
        m=run.m,
        status="UNKNOWN",
        lb=None,
        ub=None,
        C=None,
        first_compact_s=None,
    )
    cuts = {}
    seen = set()
    try:
        full = common(run, a, d, r)
        if full:
            good, bad = full
            B = good[0]
            dag = LaneDAG(run, a, d)
            free = [1 << (L - 1 - i) for i in range(L) if i != dag.fixed_stage]
            flips = [0, *free, *[u ^ v for u, v in combinations(free, 2)]]

            def add(code):
                other = sorted({code ^ f for f in flips} - seen)
                seen.update(other)
                for st in range(0, len(other), 128):
                    local = other[st : st + 128]
                    for x, vec in zip(local, dag.costs(local)):
                        mask = int.from_bytes(
                            np.packbits(vec > B, bitorder="little").tobytes(), "little"
                        )
                        assert mask
                        if any(mask & e == e for e in cuts):
                            continue
                        for e in [e for e in cuts if e & mask == mask]:
                            del cuts[e]
                        cuts[mask] = int(x)

            add(dag.code(bad[2]))
            C = [int(bad[1].argmax())]
            while True:
                v = run.restricted(a, 1 - d, C)
                add(dag.code(v[2]))
                if v[0] > B:
                    break
                s = int(v[1].argmax())
                assert s not in C
                C.append(s)
            r.update(C=sorted(C), ub=len(C), first_compact_s=perf_counter() - run.start)
            it = 0
            while True:
                C = run.master([ids(mask) for mask in cuts])
                r["lb"] = len(C)
                it += 1
                if r["lb"] == r["ub"]:
                    r["status"] = "OPTIMAL"
                    break
                v = run.restricted(a, 1 - d, C)
                if v[0] > B:
                    r.update(status="OPTIMAL", C=C, ub=len(C))
                    break
                add(dag.code(v[2]))
            r["iterations"] = it
    except Unresolved as e:
        r["note"] = str(e)
    r.update(
        solver_wall_s=perf_counter() - run.start, retained_rows=len(cuts), path_samples=len(seen)
    )
    proof = dict(
        base_id=iid,
        j=j,
        B=r.get("vplus"),
        retained_rows=[dict(mask=hex(k), negative_code=c) for k, c in cuts.items()],
    )
    print(seed, j, r["status"], r["lb"], r["ub"], flush=True)
    return r, proof
