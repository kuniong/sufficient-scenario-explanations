"""Blind, independently timed routing-recourse policies for paired properties.

Fresh lower bounds and feasible route plans are computed from raw geometry and
scenario arrays. Each policy calculates its own bounds and purchases its own cell refinements.
"""

import gzip
import json
import warnings
from time import perf_counter

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import Bounds, LinearConstraint, milp

from .bounds import bounded_cells, catalog, prices

PROPERTIES = ("include_0", "exclude_1")
GOOD = np.array([[True, False, False], [True, False, True]])


@njit
def singleton_profile(pos, neg, good):
    """Exact Gamma for all singletons in a matrix assembled by decision class."""
    m = pos.shape[1]
    out = np.full(m, 2**50, np.int64)
    for x in range(3):
        if good[x]:
            continue
        order = np.argsort(neg[x])
        row = neg[x, order]
        vmax = np.full(3, -(2**50), np.int64)
        score = np.empty(m, np.int64)
        start = 0
        while start < m:
            end = start
            while end < m and row[end] == row[start]:
                s = order[end]
                for h in range(3):
                    if good[h]:
                        vmax[h] = max(vmax[h], pos[h, s])
                end += 1
            vp = 2**50
            for h in range(3):
                if good[h]:
                    vp = min(vp, vmax[h])
            score[start:end] = row[start] - vp
            start = end
        val = 2**50
        for j in range(m - 1, -1, -1):
            val = min(val, score[j])
            out[order[j]] = min(out[order[j]], val)
    return out


def classify(L, H, good):
    pl = int(L[good].max(axis=1).min())
    pu = int(H[good].max(axis=1).min())
    nl = int(L[~good].max(axis=1).min())
    nu = int(H[~good].max(axis=1).min())
    basic = dict(
        vplus_lb=pl,
        vplus_ub=pu,
        vminus_lb=nl,
        vminus_ub=nu,
        margin_lb=nl - pu,
        margin_ub=nu - pl,
        kappa_lb=None,
        kappa_ub=None,
        C=[],
        canonical_passes=0,
    )
    if nu <= pl:
        return dict(**basic, status="INELIGIBLE", layer="FULL_SIGN")
    if nl <= pu:
        return dict(**basic, status="UNKNOWN_SIGN", layer="FULL_SIGN")
    # Each undesirable row can be eliminated by at least one scenario because
    # this positive full lower bound is exactly the separated bound for full S.
    cover = L[~good] > pu
    both = np.flatnonzero(cover.all(axis=0))
    basic.update(kappa_lb=1)
    if len(both):
        basic.update(kappa_ub=1, C=[int(both[0])])
        return dict(**basic, status="OPTIMAL", layer="SEPARATED_SINGLETON")
    sep = sorted({int(np.flatnonzero(row)[0]) for row in cover})
    basic.update(kappa_ub=len(sep), C=sep, canonical_passes=1)
    optimistic = singleton_profile(L, H, good)
    if max(optimistic) <= 0:
        assert len(sep) == 2
        basic.update(kappa_lb=2)
        return dict(**basic, status="OPTIMAL", layer="SEPARATED_UPPER_CANONICAL_LOWER")
    basic["canonical_passes"] = 2
    pessimistic = singleton_profile(H, L, good)
    singleton = np.flatnonzero(pessimistic > 0)
    if len(singleton):
        basic.update(kappa_ub=1, C=[int(singleton[0])])
        return dict(**basic, status="OPTIMAL", layer="CANONICAL_SINGLETON")
    return dict(**basic, status="FEASIBLE_INTERVAL", layer="AMBIGUOUS_SINGLETON")


@njit
def loss(L, H, goods, scale):
    """Scheduling score only. A hypothetical cell midpoint never enters a proof."""
    ans = 0.0
    for g in goods:
        pl = 2**50
        pu = 2**50
        nl = 2**50
        nu = 2**50
        for i in range(3):
            if g[i]:
                pl = min(pl, L[i].max())
                pu = min(pu, H[i].max())
            else:
                nl = min(nl, L[i].max())
                nu = min(nu, H[i].max())
        if nu <= pl:
            continue
        if nl <= pu:
            ans += 12.0 + (nu - pl + pu - nl) / scale
            continue
        has_sep = False
        for s in range(L.shape[1]):
            minneg = 2**50
            for i in range(3):
                if not g[i]:
                    minneg = min(minneg, L[i, s])
            if minneg > pu:
                has_sep = True
                break
        if has_sep:
            continue
        gu = singleton_profile(L, H, g)
        if gu.max() <= 0:
            continue
        gl = singleton_profile(H, L, g)
        if gl.max() > 0:
            continue
        ans += 5.0 + np.mean(gu > 0.0) + (gu.max() - gl.max()) / scale
    return ans


def pick(L, H, seen, goods):
    # Candidate pool covers high row maxima, wide cells and scenarios that can
    # potentially become an exact singleton, including currently defeated ones.
    valid = (H > L) & (~seen)
    candidates = set()
    scale = max(1, H.max() - L.min())
    for i in range(3):
        ids = np.flatnonzero(valid[i])
        for score in [H[i], H[i] - L[i]]:
            ids_sorted = ids[np.argsort(-score[ids], kind="stable")]
            candidates.update((i, int(s)) for s in ids_sorted[:3])
    for good in goods:
        if L[~good].max(axis=1).min() <= H[good].max(axis=1).min():
            continue
        gl = singleton_profile(H, L, good)
        gu = singleton_profile(L, H, good)
        sids = np.flatnonzero((gl <= 0) & (gu > 0))
        for s in list(sids[np.argsort(-gl[sids], kind="stable")][:2]) + list(
            sids[np.argsort(-gu[sids], kind="stable")][:2]
        ):
            candidates.update((i, int(s)) for i in range(3) if valid[i, s])
    if not candidates:
        return None
    best = None
    for i, s in sorted(candidates):
        lower, h = int(L[i, s]), int(H[i, s])
        # A low or high realization can resolve different questions. Endpoints
        # measure the potential progress; only oracle-proven values are stored.
        H[i, s] = lower
        a = loss(L, H, goods, scale)
        H[i, s] = h
        L[i, s] = h
        b = loss(L, H, goods, scale)
        L[i, s] = lower
        key = (a + b, -int(h >= L[i].max()), -h, -(h - lower), i, s)
        if best is None or key < best:
            best = key
    return best[-2:]


def exact_cell(demand, mat, o, limit):
    t = perf_counter()
    groups, cost, A = catalog(demand, 40, mat, o, 35)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options")
        sol = milp(
            cost,
            integrality=np.ones(len(cost)),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(A, 1, 1),
            options={"time_limit": limit, "mip_rel_gap": 0, "threads": 1},
        )
    opening = 40 + 4 * o
    routes = []
    ub = None
    if sol.x is not None and np.max(np.abs(sol.x - np.rint(sol.x))) < 1e-6:
        mask = sol.x > 0.5
        assert (A[:, mask].sum(axis=1) == 1).all()
        start = 0
        for g in groups:
            routes.extend(g[mask[start : start + len(g)]].tolist())
            start += len(g)
        ub = opening + int(cost[mask].sum())
    val = getattr(sol, "mip_dual_bound", None)
    lb = opening + int(np.ceil(val - 1e-6)) if val is not None and np.isfinite(val) else None
    if sol.status == 0:
        assert lb == ub
    return dict(
        kind="EXACT_PARTITION",
        solver_status=int(sol.status),
        lb=lb,
        ub=ub,
        routes=routes,
        columns=len(cost),
        seconds=perf_counter() - t,
    )


def tol_evidence(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    raise TypeError(type(obj))


def experiment(root, group, source=None, customers=None, scenarios=None):
    c = json.loads((root / "settings/routing.json").read_text())
    cfg = c["exact_reference" if group == "reference" else "hard_refinement"]
    Q = cfg["capacity"]
    out = root / "records/routing"
    out.mkdir(parents=True, exist_ok=True)
    tables = {k: [] for k in ("runs", "properties", "trace", "initialization")}
    proof = out / (group + "_calls.jsonl.gz")
    configs = [
        (src, n, m)
        for src in c["sources"]
        for n in ([cfg["customers"]] if group == "reference" else cfg["customers"])
        for m in cfg["scenarios"]
    ]
    # Compile ahead once, including a real single-scenario bounds kernel and a
    # dummy loss invocation. No useful min-cost solution is handed to any arm.
    warm = perf_counter()
    path = root / "models/routing" / f"route_{c['sources'][0]}_20_model.npz"

    def arguments(a, m):
        keys = [
            "orders",
            "base_distance",
            "zones",
            "strip_right",
            "strip_width",
            "strip_axis",
            "strip_is_wall",
        ]
        return [a["demand"][:m].copy(), a["tolls"][:m].copy(), *[a[k] for k in keys], Q, 35]

    with np.load(path) as a:
        bounded_cells(*arguments(a, 1))
    tiny = np.array([[1, 6], [4, 1], [2, 3]], np.int32)
    singleton_profile(tiny, tiny, GOOD[0])
    loss(tiny, np.ascontiguousarray(tiny + 1), GOOD, 6.0)
    if group == "reference":
        loss(tiny, np.ascontiguousarray(tiny + 1), GOOD, np.int32(6))
    if group == "hard":
        from .walks import price, walk_refinement

        price(
            np.zeros((4, 4), np.int64),
            np.ones(3, np.int32),
            np.zeros(3, np.int64),
            3,
            80,
            35,
            1000,
            1,
        )
    compilation = perf_counter() - warm
    with gzip.open(proof, "wt", encoding="utf-8") as f:
        for no, (src, n, m) in enumerate(configs):
            if (
                (source is not None and src != source)
                or (customers is not None and n != customers)
                or (scenarios is not None and m != scenarios)
            ):
                continue
            arms = cfg["arms"]
            arms = arms[no % len(arms) :] + arms[: no % len(arms)]
            model = root / "models/routing" / f"route_{src}_{n}_model.npz"
            with np.load(model) as af:
                args = arguments(af, m)
            demand, tolls, orders, dist, zones = args[:5]
            for arm in arms:
                ts = perf_counter()
                L, H, order_id, ends, _ = bounded_cells(*args)
                init_s = perf_counter() - ts
                base = f"{src}_n{n}_q{Q}_m{m}"
                rows = dict(base_id=base, source=src, n=n, Q=Q, m=m, arm=arm)
                initial_file = root / "records/routing" / (base + "_initial.npz")
                if arm == arms[0]:
                    np.savez_compressed(initial_file, lb=L, ub=H)
                else:
                    with np.load(initial_file) as af:
                        assert np.array_equal(L, af["lb"]) and np.array_equal(H, af["ub"])
                rng = np.random.default_rng([88130, c["sources"].index(src), n, Q, m])
                order = rng.permutation(3 * m)
                k = 0
                count = 0
                queried = np.zeros((3, m), bool)
                compare_s = select_s = oracle_s = 0.0
                records = {}
                prop_done = {}
                productive = 0
                max_calls = 3 * m if group == "reference" else cfg["max_calls"]
                while True:
                    start = perf_counter()
                    for h, g in enumerate(GOOD):
                        if h in prop_done:
                            continue
                        if (
                            arm == "EAGER"
                            and count < max_calls
                            and perf_counter() - ts < cfg["wall_limit_per_arm_s"]
                        ):
                            continue
                        record = classify(L, H, g)
                        records[h] = record
                        if record["status"] in ("OPTIMAL", "INELIGIBLE"):
                            prop_done[h] = (count, perf_counter() - ts)
                    compare_s += perf_counter() - start
                    if arm != "EAGER" and len(prop_done) == 2:
                        break
                    if count >= max_calls or perf_counter() - ts >= cfg["wall_limit_per_arm_s"]:
                        break
                    begin = perf_counter()
                    if arm == "ADAPTIVE":
                        cell = pick(L, H, queried, GOOD)
                    else:
                        cell = None
                        while k < len(order):
                            flat = int(order[k])
                            k += 1
                            o, s = divmod(flat, m)
                            if H[o, s] > L[o, s] or arm == "EAGER":
                                cell = (o, s)
                                break
                    select_s += perf_counter() - begin
                    if cell is None:
                        break
                    o, s = cell
                    assert not queried[o, s]
                    queried[o, s] = True
                    count += 1
                    orig_l, orig_h = int(L[o, s]), int(H[o, s])
                    start = perf_counter()
                    mat = prices(dist, zones, tolls[s])
                    if group == "reference":
                        ev = exact_cell(demand[s], mat, o, cfg["cell_mip_limit_s"])
                    else:
                        init_sweep = orders[o, order_id[o, s]]
                        cuts = np.flatnonzero(ends[o, s]) + 1
                        route0 = [a.tolist() for a in np.split(init_sweep, cuts[:-1])]
                        ev = walk_refinement(demand[s], mat, o, orders[o], route0, cfg)
                    oracle_s += perf_counter() - start
                    if ev["lb"] is not None:
                        L[o, s] = max(orig_l, ev["lb"])
                    if ev["ub"] is not None:
                        H[o, s] = min(orig_h, ev["ub"])
                    assert orig_l <= L[o, s] <= H[o, s] <= orig_h
                    productive += int(L[o, s] > orig_l or H[o, s] < orig_h)
                    f.write(
                        json.dumps(
                            dict(**rows, call=count, depot=o, scenario=s, **ev),
                            default=tol_evidence,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    tables["trace"].append(
                        dict(
                            **rows,
                            call=count,
                            depot=o,
                            scenario=s,
                            lb_before=orig_l,
                            ub_before=orig_h,
                            lb_after=L[o, s],
                            ub_after=H[o, s],
                            exact_after=L[o, s] == H[o, s],
                            elapsed_s=perf_counter() - ts,
                        )
                    )
                elapsed = perf_counter() - ts
                tables["runs"].append(
                    dict(
                        **rows,
                        calls=count,
                        call_limit=max_calls,
                        changed=count and productive or 0,
                        exact_cells=int((L == H).sum()),
                        init_s=init_s,
                        comparison_s=compare_s,
                        selection_s=select_s,
                        oracle_s=oracle_s,
                        total_s=elapsed,
                        resolved=len(prop_done),
                        compiled_once_group_s=compilation,
                        wall_limit_s=cfg["wall_limit_per_arm_s"],
                    )
                )
                for h, g in enumerate(GOOD):
                    terminal = classify(L, H, g)
                    first = prop_done.get(h)
                    tables["properties"].append(
                        dict(
                            **rows,
                            property_id=PROPERTIES[h],
                            **terminal,
                            first_proof_layer=records[h]["layer"] if first else None,
                            first_proof_calls=first[0] if first else None,
                            first_proof_s=first[1] if first else None,
                        )
                    )
                f.flush()
                for key in ("runs", "properties", "trace"):
                    pd.DataFrame(tables[key]).to_csv(
                        out / (group + "_" + key + (".csv.gz" if key == "trace" else ".csv")),
                        index=False,
                    )
                print(
                    f"{base} {arm} calls {count}/{3 * m}; resolved {len(prop_done)}/2; {elapsed:.2f}s",
                    flush=True,
                )
