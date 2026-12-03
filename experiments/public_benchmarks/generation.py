"""Generate fixed public-benchmark route menus and capacitated facility models."""

import hashlib
import json
import re
import tempfile
from decimal import ROUND_HALF_UP, Decimal
from itertools import islice
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .transportation import disruptions, price_layout


def packed(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


def rounded(v):
    return int(v.to_integral_value(rounding=ROUND_HALF_UP))


def source_data(root, name, cache):
    sources = json.loads((root / "sources/checksums.json").read_text())
    meta = sources[name]
    path = cache / meta["filename"]
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        data = urlopen(
            Request(meta["url"], headers={"User-Agent": "scientific-benchmark-reproduction"}),
            timeout=30,
        ).read()
        if hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise ValueError(f"source identity changed for {name}")
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["sha256"]:
        raise ValueError(f"archived source mismatch for {name}")
    return data.decode("utf-8-sig")


def fixed_chains(features):
    """Nominal feature-incidence choices. A strict feature expansion is required."""
    used = set()
    chains = []
    for j in range(2):
        state = np.zeros(features.shape[0], bool)
        chain = []
        for level in (0.35, 0.60, 0.80):
            options = []
            for i, col in enumerate(features.T):
                if i in chain:
                    continue
                expanded = state | col
                if not expanded.all() and np.any(expanded != state):
                    options.append((i in used, abs(expanded.mean() - level), i))
            if not options:
                raise ValueError("nominal menu has insufficient independent incidence columns")
            i = min(options)[2]
            chain.append(i)
            state |= features[:, i]
        used.update(chain)
        chains.append(chain)
    return chains


def props(feat, chains):
    cols = []
    ids = []
    for j, chain in enumerate(chains):
        for k in range(1, 4):
            z = np.any(feat[:, chain[:k]], axis=1)
            cols.append(z if j == 0 else ~z)
            ids.append(("use_any_" if j == 0 else "avoid_all_") + "_".join(map(str, chain[:k])))
    return np.column_stack(cols), ids


def network_model(root, name, rebuild):
    dest = root / "models" / (name + "_nominal.json")
    if dest.exists() and not rebuild:
        return json.loads(dest.read_text())
    raw = source_data(root, name, Path(tempfile.gettempdir()) / "transportation_networks_cache")
    first = int(re.search(r"<FIRST THRU NODE>\s*(\d+)", raw, re.IGNORECASE).group(1))
    graph = nx.DiGraph()
    edgeid = 0
    for line in raw.splitlines():
        if not re.match(r"\s*\d", line):
            continue
        v = line.replace(";", "").split()
        i, j = map(int, v[:2])
        cost = max(1, rounded(1000 * Decimal(v[4])))
        if (
            i >= first
            and j >= first
            and (not graph.has_edge(i, j) or graph.edges[i, j]["w"] > cost)
        ):
            graph.add_edge(i, j, w=cost, arc=edgeid)
        edgeid += 1
    giant = min(nx.strongly_connected_components(graph), key=lambda s: (-len(s), min(s)))
    graph = graph.subgraph(sorted(giant)).copy()

    def far(u):
        ds = nx.single_source_dijkstra_path_length(graph, u, weight="w")
        return min(ds, key=lambda v: (-ds[v], v))

    origin = far(min(graph))
    target = far(origin)
    nodes = list(islice(nx.shortest_simple_paths(graph, origin, target, weight="w"), 48))
    paths = [[graph.edges[u, v]["arc"] for u, v in zip(x, x[1:])] for x in nodes]
    union = sorted(set(a for p in paths for a in p))
    byid = {v["arc"]: [u, w, v["w"]] for u, w, v in graph.edges(data=True)}
    ar = np.array([byid[i] for i in union], dtype=np.int64)
    participants = sorted(set(ar[:, :2].flat))
    und = graph.to_undirected(as_view=True)
    landmarks = [origin]
    labels = []
    for j in range(5):
        labels.append(nx.single_source_shortest_path_length(und, landmarks[-1]))
        if j < 4:
            landmarks.append(int(min(participants, key=lambda n: (-min(d[n] for d in labels), n))))
    region = {int(n): int(np.argmin([d[n] for d in labels])) for n in participants}
    lookup = {x: i for i, x in enumerate(union)}
    route_ids = [[lookup[a] for a in x] for x in paths]
    inc = np.zeros((len(paths), len(union)), bool)
    for i, p in enumerate(route_ids):
        inc[i, p] = True
    chains = fixed_chains(inc)
    # Independent SciPy shortest path over the entire selected source graph.
    node_order = sorted(graph)
    remap = {n: j for j, n in enumerate(node_order)}
    triples = [(remap[u], remap[v], d["w"]) for u, v, d in graph.edges(data=True)]
    mat = csr_matrix(
        ([d for u, v, d in triples], ([u for u, v, d in triples], [v for u, v, d in triples])),
        shape=(len(graph), len(graph)),
    )
    opt = int(dijkstra(mat, directed=True, indices=remap[origin])[remap[target]])
    nominal = inc.astype(np.int64) @ ar[:, 2]
    assert (
        opt == nominal[0]
        and np.all(nominal[:-1] <= nominal[1:])
        and len(set(map(tuple, paths))) == len(paths)
    )
    assert all(
        len(set(path)) == len(path) and path[0] == origin and path[-1] == target for path in nodes
    )
    spec = dict(
        source_id=name,
        original_arc_rows=edgeid,
        first_thru=first,
        scc_nodes=len(graph),
        scc_arcs=graph.number_of_edges(),
        origin=origin,
        destination=target,
        nominal_optimum_scipy=opt,
        nominal_menu_worst=int(nominal[-1]),
        landmark_nodes=landmarks,
        arc_ids_native=union,
        arc_endpoints=ar[:, :2].tolist(),
        nominal_arc_cost=ar[:, 2].tolist(),
        origin_region=[region[int(n)] for n in ar[:, 0]],
        dest_region=[region[int(n)] for n in ar[:, 1]],
        path_node_ids=nodes,
        paths_as_local_arcs=route_ids,
        property_chains_local_arcs=chains,
    )
    packed(dest, spec)
    return spec


def draw_network(spec, m, seed):
    base = np.array(spec["nominal_arc_cost"], dtype=np.int64)
    start = np.array(spec["origin_region"])
    end = np.array(spec["dest_region"])
    rng = np.random.default_rng(seed)
    mode = rng.choice(3, m, p=[0.45, 0.35, 0.20])
    area = rng.integers(5, size=m)
    other = (area + rng.integers(1, 5, size=m)) % 5
    severity = rng.integers(25, 86, size=m)
    cost = np.empty((len(base), m), dtype=np.int64)
    for s in range(m):
        hit = (start == area[s]) | (end == area[s])
        enter = (start != end) & ((end == area[s]) | (end == other[s]))
        noise = rng.integers(0, 16, len(base))
        if mode[s] == 0:
            pct = 100 + noise + 3 * severity[s] * hit
        elif mode[s] == 1:
            pct = (
                100
                + noise
                + 2 * severity[s] * hit
                + severity[s] * ((start == other[s]) | (end == other[s]))
            )
        else:
            pct = 100 + noise + 4 * severity[s] * enter + (severity[s] // 2) * (start == area[s])
        cost[:, s] = np.maximum(1, (base * pct + 50) // 100)
    routes = spec["paths_as_local_arcs"]
    inc = np.zeros((len(routes), len(base)), dtype=bool)
    for i, route in enumerate(routes):
        inc[i, route] = True
    full = inc.astype(np.int64) @ cost
    for i, route in enumerate(routes):
        assert np.array_equal(cost[route, :].sum(axis=0), full[i])
    prop, ids = props(inc, spec["property_chains_local_arcs"])
    return (
        full,
        prop,
        ids,
        dict(arc_scenario_cost=cost, mode=mode, area=area, other_area=other, severity=severity),
    )


def facility_model(root, name):
    raw = source_data(root, name, root / "sources")
    tok = iter(raw.split())
    nf, nc = int(next(tok)), int(next(tok))
    all_cap = []
    fees = []
    for i in range(nf):
        cap = next(tok)
        f = Decimal(next(tok))
        all_cap.append(int(cap) if cap != "capacity" else {"capa": 8000, "capb": 5000}[name])
        fees.append(f)
    sites = np.rint(np.linspace(0, nf - 1, 8)).astype(int)
    cust = np.rint(np.linspace(0, nc - 1, min(50, nc))).astype(int)
    cd = set(cust)
    demand = []
    prices = []
    for j in range(nc):
        d = int(next(tok))
        demand.append(d)
        vals = [next(tok) for _ in range(nf)]
        if j in cd:
            prices.append([rounded(1000 * Decimal(vals[i]) / d) for i in sites])
    assert next(tok, None) is None
    full_d = sum(demand)
    dem = np.array(demand, dtype=np.int64)[cust]
    kept_d = int(dem.sum())
    opening = np.array([rounded(1000 * fees[i] * kept_d / full_d) for i in sites], dtype=np.int64)
    cap = np.array(all_cap, dtype=np.int64)[sites]
    capacity = np.rint(cap * (1.12 * kept_d / (4 * cap.mean()))).astype(np.int64)
    price = np.array(prices, dtype=np.int64).T
    anchors = [0, 3, 7]
    sr = (
        np.square(price[:, None, :].astype(float) - price[anchors][None, :, :])
        .sum(axis=2)
        .argmin(axis=1)
    )
    return dict(
        p=4,
        opening=opening,
        capacity=capacity,
        demand=dem,
        transport=price,
        site_region=sr,
        customer_region=price[anchors].argmin(axis=0),
        original_site_ids=sites,
        original_customer_ids=cust,
        full_site_count=nf,
        full_customer_count=nc,
        original_total_demand=full_d,
    )


def main(root, select=None, rebuild=False):
    cfg = json.loads((root / "protocols/public.json").read_text())
    modeldir = root / "models"
    inputs = root / "matrices"
    out = root / "observations"
    for d in (modeldir, inputs, out):
        d.mkdir(parents=True, exist_ok=True)
    build_rows = []
    net_checks = []
    flow_checks = []
    sources = cfg["network_sources"] + cfg["facility_sources"]
    for ix, name in enumerate(sources):
        model = "network" if name in cfg["network_sources"] else "facility"
        if select and select not in [model, name]:
            continue
        spec = (
            network_model(root, name, rebuild) if model == "network" else facility_model(root, name)
        )
        family = "OR50" if name in ("cap41", "cap131") else name
        for rep in range(3):
            t0 = perf_counter()
            prefixes = [100, 200, 500] if rep == 0 else [100]
            m = max(prefixes)
            seed = 930000 + 100 * ix + rep
            run_id = f"{name}_{seed}"
            modelpath = "models/" + run_id + ".npz"
            penalty = None
            if model == "network":
                A, P, ids, e = draw_network(spec, m, seed)
                dec_ref = name + "_nominal.json"
                checks = m * len(A)
                net_checks.append(
                    dict(
                        source_id=name,
                        seed=seed,
                        source_arc_count=spec["original_arc_rows"],
                        full_graph_shortest=spec["nominal_optimum_scipy"],
                        paths=len(A),
                        direct_sums=checks,
                        status="PASS",
                    )
                )
                audit_s = 0.0
                emshare = None
            else:
                sc = disruptions(spec, m, seed)
                penalty = 3 * int(spec["transport"].max()) + 1
                coord = np.random.default_rng([seed, 407]).choice(70 * m, 6, replace=False)
                coords = set((int(i // m), int(i % m)) for i in coord)
                A, opened, em, checks, audit_s = price_layout(spec, sc, penalty, coords)
                for row in checks:
                    flow_checks.append(dict(source_id=name, seed=seed, **row))
                P, ids = props(opened, [[0, 2, 4], [1, 3, 5]])
                e = dict(
                    **sc,
                    mode=sc["regime"],
                    opened=opened,
                    **{"nominal_" + k: v for k, v in spec.items() if k != "p"},
                    emergency_unit_cost=penalty,
                )
                emshare = float(np.mean(em / sc["demand"].sum(axis=1)))
                dec_ref = "rows of 'opened' boolean matrix in model_path"
            periodic = (e["mode"] != 0).astype(int)
            w = 1 + 3 * periodic + 7 * (e["severity"] >= 65) + 11 * (e["mode"] == 2)
            e.update(weights=w.astype(np.int16), multi_region=periodic.astype(bool))
            np.savez_compressed(root / modelpath, **e)
            assert P.dtype == bool and P.any(axis=0).all() and (~P).any(axis=0).all()
            build_s = perf_counter() - t0
            for n in prefixes:
                iid = f"{run_id}_m{n}"
                path = inputs / (iid + ".npz")
                np.savez_compressed(
                    path, costs=A[:, :n], properties=P, weights=w[:n].astype(np.int64)
                )
                meta = dict(
                    base_id=iid,
                    model=model,
                    source_id=name,
                    cluster_id=name,
                    family_id=family,
                    seed=seed,
                    m=n,
                    property_ids=ids,
                    scenario_indices="columns 0 through m-1 of full stream",
                    model_path=modelpath,
                    decision_encoding=dec_ref,
                    nominal_model_path="models/" + name + "_nominal.json"
                    if model == "network"
                    else None,
                    weight_definition=cfg["weights"],
                    dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    source_record="sources/checksums.json",
                    cost_units="1/1000 nominal time or currency unit",
                    model_scope=cfg[model]["model"]
                    if model == "network"
                    else cfg[model]["subsets"],
                )
                tmp = inputs / (iid + ".partial")
                packed(tmp, meta)
                tmp.replace(inputs / (iid + ".json"))
            build_rows.append(
                dict(
                    source_id=name,
                    model=model,
                    seed=seed,
                    family_id=family,
                    scenarios=m,
                    decisions=len(A),
                    properties=P.shape[1],
                    matrix_cells=A.size,
                    prefix_count=len(prefixes),
                    min_weight=int(w.min()),
                    max_weight=int(w.max()),
                    mean_backup_demand_share=emshare,
                    matrix_and_export_model_s=build_s,
                    independent_audit_s=audit_s,
                    status="OPTIMAL_COSTS",
                )
            )
            print(name, seed, A.shape, "published", flush=True)
    for name, rows in [
        ("build", build_rows),
        ("network_audit", net_checks),
        ("facility_audit", flow_checks),
    ]:
        if rows:
            f = out / (name + ".csv")
            n = pd.DataFrame(rows)
            if select and f.exists():
                prev = pd.read_csv(f)
                n = pd.concat(
                    [prev[~prev.source_id.isin(n.source_id.unique())], n], ignore_index=True
                )
            n.to_csv(f, index=False)
