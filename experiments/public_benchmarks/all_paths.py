"""Complete-path Sioux Falls sensitivity with scenario-wise exact dominance certificates."""

import json
import tempfile
from decimal import Decimal
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np
import pandas as pd

from sse import Canonical, cover

from .generation import rounded, source_data


def create(root):
    name = "SiouxFalls"
    seed = 930000
    m = 100
    stem = root / "models" / "SiouxFalls_complete"
    md = json.loads((root / "models/SiouxFalls_nominal.json").read_text())
    with np.load(root / "models/SiouxFalls_930000.npz") as z:
        cached = {k: z[k] for k in z.files}
    g = nx.DiGraph()
    arcs = []
    cost = []
    raw = source_data(root, name, Path(tempfile.gettempdir()) / "transportation_networks_cache")
    for line in raw.splitlines():
        v = line.strip().strip(";").split()
        if not v or not v[0].isdigit():
            continue
        u, t = map(int, v[:2])
        b = max(1, rounded(Decimal(v[4]) * 1000))
        arcs.append((u, t))
        cost.append(b)
        assert u >= md["first_thru"] and t >= md["first_thru"] and not g.has_edge(u, t)
        g.add_edge(u, t, id=len(cost) - 1)
    arc = np.asarray(arcs)
    b = np.asarray(cost, dtype=int)
    distances = [
        nx.single_source_shortest_path_length(g.to_undirected(), i) for i in md["landmark_nodes"]
    ]
    region = {u: int(np.argmin([d[u] for d in distances])) for u in g}
    start = np.array([region[i] for i in arc[:, 0]])
    end = np.array([region[i] for i in arc[:, 1]])
    main = np.asarray(md["arc_ids_native"])
    outside = np.setdiff1d(np.arange(len(b)), main)
    all_costs = np.empty((len(b), m), dtype=np.int64)
    all_costs[main] = cached["arc_scenario_cost"][:, :m]
    rng = np.random.default_rng([seed, 9093])
    for s in range(m):
        a = cached["area"][s]
        other = cached["other_area"][s]
        v = cached["severity"][s]
        mode = cached["mode"][s]
        hit = (start == a) | (end == a)
        if mode == 0:
            extra = 3 * v * hit
        elif mode == 1:
            extra = 2 * v * hit + v * ((start == other) | (end == other))
        else:
            extra = 4 * v * ((start != end) & ((end == a) | (end == other))) + (v // 2) * (
                start == a
            )
        pct = 100 + rng.integers(0, 16, len(outside)) + extra[outside]
        all_costs[outside, s] = np.maximum(1, (b[outside] * pct + 50) // 100)
    paths = list(nx.all_simple_paths(g, md["origin"], md["destination"]))
    incidence = np.zeros((len(paths), len(b)), bool)
    for i, p in enumerate(paths):
        incidence[i, [g.edges[u, v]["id"] for u, v in zip(p, p[1:])]] = True
    # Count all simple paths independently with a memoized subset DFS.
    from functools import lru_cache

    @lru_cache(None)
    def count(u, visited):
        if u == md["destination"]:
            return 1
        return sum(count(v, visited | 1 << v) for v in g.successors(u) if not (visited >> v) & 1)

    assert len(paths) == count(md["origin"], 1 << md["origin"])
    chains = [[int(main[i]) for i in part] for part in md["property_chains_local_arcs"]]
    ids = []
    for p in md["path_node_ids"]:
        ids.append(paths.index(p))
    np.savez_compressed(
        stem.with_suffix(".npz"),
        arcs=arc,
        nominal=b,
        arc_costs=all_costs.astype(np.int32),
        paths=np.packbits(incidence, axis=1),
        main_path_ids=np.array(ids),
        chains=np.array(chains),
        weights=cached["weights"][:m].astype(int),
    )


def frontier(A, valid):
    ids = np.flatnonzero(valid)
    ordered = ids[np.argsort(A[ids].sum(axis=1), kind="stable")]
    representatives = []
    mapping = np.zeros(len(A), dtype=int)
    for i in ordered:
        if representatives:
            reduced = np.asarray(representatives)
            dom = np.flatnonzero(np.all(A[reduced] <= A[i], axis=1))
            if len(dom):
                mapping[i] = reduced[dom[0]]
                continue
        representatives.append(int(i))
        mapping[i] = i
    assert np.all(A[mapping[ids]] <= A[ids])
    return representatives, mapping[ids]


def calc(A, g, w):
    worst = A.max(axis=1)
    vp = int(worst[g].min())
    vn = int(worst[~g].min())
    status = "ELIGIBLE" if vn > vp else "TIE" if vn == vp else "OPPOSITE"
    data = dict(vplus=vp, vminus=vn, margin=vn - vp, status=status)
    if status != "ELIGIBLE":
        return data, [], None
    oracle = Canonical(A, g)
    C, r = cover(oracle.rows(0), A.shape[1], weights=w)
    D, se = cover([np.flatnonzero(v > vp).tolist() for v in A[~g]], A.shape[1], weights=w)
    assert r["status"] == se["status"] == "OPTIMAL"
    cert = oracle.strength(C)
    assert cert["gamma"] > 0
    data.update(
        optimum=int(w[C].sum()),
        C=json.dumps(C),
        k=len(C),
        separated=int(w[D].sum()),
        gamma=cert["gamma"],
        lb=r["lb"],
        separated_lb=se["lb"],
    )
    return data, C, oracle


def main(root, rebuild):
    prefix = root / "models/SiouxFalls_complete.npz"
    if rebuild or not prefix.exists():
        create(root)
    with np.load(prefix) as z:
        inc = np.unpackbits(z["paths"], axis=1)[:, : len(z["arcs"])].astype(bool)
        A = inc.astype(np.int64) @ z["arc_costs"]
        approx = z["main_path_ids"]
        w = z["weights"]
        chains = z["chains"]
    meta = json.loads((root / "matrices/SiouxFalls_930000_m100.json").read_text())
    ma = np.load(root / "matrices/SiouxFalls_930000_m100.npz")
    assert np.array_equal(A[approx], ma["costs"]) and np.array_equal(w, ma["weights"])
    out = []
    maps = []
    for j, prop in enumerate(meta["property_ids"]):
        mask = inc[:, chains[j // 3, : (j % 3 + 1)]].any(axis=1)
        if j >= 3:
            mask = ~mask
        assert np.array_equal(mask[approx], ma["properties"][:, j])
        pos, mp = frontier(A, mask)
        neg, mn = frontier(A, ~mask)
        allmap = np.zeros(len(A), np.int32)
        allmap[mask] = mp
        allmap[~mask] = mn
        maps.append(allmap)
        rg = np.r_[np.ones(len(pos), bool), np.zeros(len(neg), bool)]
        reduced = A[pos + neg]
        for objective, weights in [("cardinality", np.ones(len(w), int)), ("weighted", w)]:
            t = perf_counter()
            d, C, oracle = calc(reduced, rg, weights)
            e, menu, _ = calc(A[approx], mask[approx], weights)
            row = dict(
                property_id=prop,
                objective=objective,
                paths=len(A),
                positive_paths=int(mask.sum()),
                positive_representatives=len(pos),
                negative_representatives=len(neg),
                **d,
                **{"menu_" + k: v for k, v in e.items()},
                elapsed_both_covers_s=perf_counter() - t,
            )
            if menu:
                if oracle is None:
                    oracle = Canonical(reduced, rg)
                ev = oracle.strength(menu)
                row.update(
                    transferred_menu_gamma=ev["gamma"],
                    transferred_menu_worst_U=json.dumps(ev["U"]),
                    transferred_menu_worst_good_x=(pos + neg)[ev["good_x"]],
                    transferred_menu_worst_bad_x=(pos + neg)[ev["bad_x"]],
                )
            if C:
                witnessed = oracle.strength(C)
                vals = A[:, witnessed["U"]].max(axis=1)
                assert int(vals[~mask].min() - vals[mask].min()) == d["gamma"]
            out.append(row)
    dest = root / "observations"
    np.savez_compressed(dest / "complete_path_dominance.npz", mapping=np.array(maps))
    pd.DataFrame(out).to_csv(dest / "complete_network.csv", index=False)
    print(
        pd.DataFrame(out)[
            [
                "property_id",
                "objective",
                "status",
                "menu_status",
                "optimum",
                "menu_optimum",
                "transferred_menu_gamma",
            ]
        ].to_string(index=False)
    )
