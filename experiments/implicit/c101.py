"""Replay the equal-margin depot example using integer route bounds."""

import json
from pathlib import Path

import numpy as np

from .routing.audit import independently_check_initial, prefix_scores
from .routing.bounds import catalog


def rerun(root):
    """Use the three increasing prefixes and the original per-depot refinement cap."""
    from .routing.bounds import bounded_cells, prices
    from .routing.policies import GOOD, PROPERTIES, classify
    from .routing.small_load import cell

    with np.load(root / "models/routing/route_C101_100_model.npz") as data:
        a = dict(data)
    Q, fee = 40, 35
    fields = [
        "orders",
        "base_distance",
        "zones",
        "strip_right",
        "strip_width",
        "strip_axis",
        "strip_is_wall",
    ]
    L, H, *_ = bounded_cells(a["demand"][:100], a["tolls"][:100], *[a[k] for k in fields], Q, fee)
    done = np.zeros_like(L, dtype=bool)
    settings = {"integer_dual_scale": 1024, "lp_limit_s": 1, "milp_limit_s": 0.3}
    out = root / "records/c101"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    with (out / "refinements.jsonl").open("w", encoding="utf8") as log:
        for m in [20, 50, 100]:
            for o in range(3):
                for _ in range(4):
                    available = np.flatnonzero(~done[o, :m])
                    if not len(available):
                        break
                    s = int(available[np.argmax(H[o, available])])
                    if H[o, s] <= L[o, :m].max():
                        break
                    matrix = prices(a["base_distance"], a["zones"], a["tolls"][s])
                    report = cell(a["demand"][s], matrix, o, settings, 40 + 4 * o, fee)
                    log.write(
                        json.dumps(
                            dict(
                                base_id="route_C101_100_q40",
                                prefix=m,
                                depot=o,
                                scenario=s,
                                **report,
                            )
                        )
                        + "\n"
                    )
                    L[o, s] = max(L[o, s], report["dual_lb"])
                    if report["primal_ub"] is not None:
                        H[o, s] = min(H[o, s], report["primal_ub"])
                    assert L[o, s] <= H[o, s]
                    done[o, s] = True
            for prop, good in zip(PROPERTIES, GOOD):
                results.append(dict(prefix=m, property=prop, **classify(L[:, :m], H[:, :m], good)))
    (out / "queries.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    print(json.dumps(results[-2:], indent=2))


def verify(root: Path):
    folder = root / "records/c101"
    case = json.loads((folder / "paired_properties.json").read_text())
    m, n, Q, scale = case["m"], case["n"], 40, 1024
    with np.load(root / "models/routing/route_C101_100_model.npz") as data:
        model = dict(data)
    with np.load(root / "models/c101/initial_bounds.npz") as data:
        lo, hi = data["lb"][:, :m].copy(), data["ub"][:, :m].copy()
    distances = independently_check_initial(model, m, Q, lo, hi)
    checked = 0
    for line in (folder / "refinements.jsonl").read_text().splitlines():
        r = json.loads(line)
        s, o = r["scenario"], r["depot"]
        assert s < r["prefix"] <= m and r["base_id"] == case["base_id"]
        d, mat = model["demand"][s], distances[s]
        groups, costs, _ = catalog(d, Q, mat, o, 35)
        dual = np.asarray(r["dual_scaled"], dtype=np.int64)
        lhs = np.concatenate([dual[g].sum(axis=1) for g in groups])
        assert len(lhs) == r["columns"] and np.all(lhs <= scale * costs)
        lb = 40 + 4 * o - int((-dual.sum()) // scale)
        assert lb == r["dual_lb"]
        lo[o, s] = max(lo[o, s], lb)
        if r["primal_ub"] is not None:
            routes = r["primal_routes"]
            assert sorted(i for route in routes for i in route) == list(range(n))
            assert all(len(route) and d[route].sum() <= Q for route in routes)
            ub = 40 + 4 * o + len(routes) * 35
            for route in routes:
                cycle = np.array([n + o, *route, n + o])
                ub += int(mat[cycle[:-1], cycle[1:]].sum())
            assert ub == r["primal_ub"]
            hi[o, s] = min(hi[o, s], ub)
        assert lo[o, s] <= hi[o, s]
        checked += 1
    values = lo.max(axis=1)
    assert np.array_equal(values, hi.max(axis=1))
    assert values.tolist() == case["site_worst_lb"] == case["site_worst_ub"]
    queries = {}
    for name, g in [
        ("include_0", np.array([True, False, False])),
        ("exclude_1", np.array([True, False, True])),
    ]:
        C = case[name + "_minimum"]
        singles, _ = prefix_scores(lo, hi, g, C)
        _, gamma_lb = prefix_scores(hi, lo, g, C)
        assert gamma_lb > 0 and (len(C) == 1 or np.max(singles) <= 0)
        sep_lb = int(lo[~g][:, C].max(axis=1).min() - values[g].min())
        assert sep_lb > 0
        queries[name] = dict(
            vplus=int(values[g].min()),
            vminus=int(values[~g].min()),
            C=C,
            minimum=len(C),
            minimum_separated=len(C),
            strength_lower=int(gamma_lb),
            excluded_singletons=int((singles <= 0).sum()),
        )
    U = case["completion_defeating_include_0_for_exclusion_singleton"]
    c = case["competing_depot"]
    good_lb = int(lo[0, U].max())
    bad_ub = int(hi[c, U].max())
    assert set(case["exclude_1_minimum"]) <= set(U) and c == 2 and bad_ub < good_lb
    assert (good_lb, bad_ub) == (case["site0_cost_lb"], case["winner_cost_ub"])
    return dict(
        exact_depot_costs=values.tolist(),
        refined_cells=checked,
        properties=queries,
        defeating_completion_size=len(U),
        depot_0_lower=good_lb,
        depot_2_upper=bad_ub,
    )
