"""Integer canonical-completion audit of the capa site-opening example in Table 6."""

import csv
import json
from decimal import ROUND_HALF_UP, Decimal
from itertools import combinations

import numpy as np
import pandas as pd

BASE = "capa_930602_m100"
PROPERTY = "use_any_0_2"
C = (18, 46)
SEP = (79, 83)
SELECTED = C + SEP


def jlist(a):
    return json.dumps([int(v) for v in a], separators=(",", ":"))


def save_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def indices(mask):
    return np.flatnonzero(mask).tolist()


def source_check(text, model):
    """Reconstruct adapted nominal arrays from the unmodified public source."""
    tokens = iter(text.split())
    nf, nc = int(next(tokens)), int(next(tokens))
    fees = []
    for _ in range(nf):
        assert next(tokens) == "capacity"
        fees.append(Decimal(next(tokens)))
    original_demand = []
    original_cost = []
    for _ in range(nc):
        original_demand.append(int(next(tokens)))
        original_cost.append([Decimal(next(tokens)) for _ in range(nf)])
    assert next(tokens, None) is None
    sites = np.rint(np.linspace(0, nf - 1, 8)).astype(int)
    clients = np.rint(np.linspace(0, nc - 1, 50)).astype(int)
    assert np.array_equal(sites, model["nominal_original_site_ids"])
    assert np.array_equal(clients, model["nominal_original_customer_ids"])
    dem = [original_demand[c] for c in clients]

    def rounded(v):
        return int(v.to_integral_value(rounding=ROUND_HALF_UP))

    price = [
        [rounded(1000 * original_cost[c][i] / original_demand[c]) for c in clients] for i in sites
    ]
    opening = [rounded(1000 * fees[i] * sum(dem) / sum(original_demand)) for i in sites]
    assert np.array_equal(price, model["nominal_transport"])
    assert np.array_equal(opening, model["nominal_opening"])
    assert np.array_equal(dem, model["nominal_demand"])
    assert np.all(model["nominal_capacity"] == round(1.12 * sum(dem) / 4))
    return nf, nc


def scenario_rows(model, weights):
    sr = model["nominal_site_region"]
    cr = model["nominal_customer_region"]
    cap = model["nominal_capacity"]
    assert np.array_equal(model["mode"], model["regime"])
    mode = model["mode"]
    severity = model["severity"]
    assert np.array_equal(model["multi_region"], mode != 0)
    assert np.array_equal(weights, 1 + 3 * (mode != 0) + 7 * (severity >= 65) + 11 * (mode == 2))
    outcomes = []
    for s in SELECTED:
        region = int(model["region"][s])
        v = int(severity[s])
        assert mode[s] == 0  # The four manuscript case events all use this branch.
        hit = sr == region
        incoming = (~hit[:, None]) & (cr[None, :] == region)
        assert np.array_equal(
            model["price"][s],
            (model["nominal_transport"] * (100 + (v // 2) * incoming) + 50) // 100,
        )
        capacities = model["supply"][s]
        factors = []
        for i, base in enumerate(cap):
            systematic = 100 - v * int(hit[i])
            possible = [
                f
                for f in range(systematic - 4, systematic + 5)
                if (base * f + 50) // 100 == capacities[i]
            ]
            assert len(possible) == 1
            factors.append(possible[0])
        d = model["demand"][s]
        outcomes.append(
            dict(
                base_id=BASE,
                property_id=PROPERTY,
                scenario_id=s,
                index_base=0,
                pair="exact" if s in C else "separated",
                regime_code=int(mode[s]),
                regime="correlated facility outage",
                region=region,
                severity=v,
                affected_local_sites=jlist(indices(hit)),
                affected_source_sites=jlist(model["nominal_original_site_ids"][hit]),
                nominal_capacity_per_affected_site=jlist(cap[hit]),
                realized_capacity_per_affected_site=jlist(capacities[hit]),
                realized_capacity_percent_per_affected_site=jlist(np.array(factors)[hit]),
                nominal_total_demand=int(model["nominal_demand"].sum()),
                scenario_total_demand=int(d.sum()),
                scenario_demand_by_region_0_1_2=jlist([d[cr == r].sum() for r in range(3)]),
                affected_demand_systematic_increment_percentage_points=v // 3,
                incoming_unit_transport_tariff_percent=100 + v // 2,
                desk_points=1,
                multi_region_points=0,
                high_severity_points=7 * int(v >= 65),
                cross_jurisdiction_points=0,
                scenario_evidence_points=int(weights[s]),
            )
        )
    return outcomes


def canonical(A, positive):
    """Evaluate every distinct canonical threshold by direct set slicing."""
    records = []
    for x in indices(~positive):
        for threshold in np.unique(A[x]):
            t = int(threshold)
            u = indices(A[x] <= t)
            costs = A[:, u].max(axis=1)
            vp = int(costs[positive].min())
            vn = int(costs[~positive].min())
            records.append(
                dict(
                    x=x,
                    t=t,
                    u=u,
                    h=t - vp,
                    vp=vp,
                    vn=vn,
                    delta=vn - vp,
                    good=indices(positive & (costs == vp)),
                    bad=indices(~positive & (costs == vn)),
                )
            )
    return records


def worst(A, records, candidate):
    row_max = A[:, candidate].max(axis=1)
    eligible = [r for r in records if r["t"] >= row_max[r["x"]]]
    r = min(eligible, key=lambda v: (v["h"], v["x"], v["t"]))
    # Independent minimization of the directly evaluated two-class gaps over
    # the same canonical completions, ordered by scenario set rather than row cost.
    actual = min(v["delta"] for v in records if set(candidate).issubset(v["u"]))
    assert r["h"] == r["delta"] == actual and set(candidate).issubset(r["u"])
    return r


def run(folder, output):
    meta = json.loads((folder / "matrices" / (BASE + ".json")).read_text())

    def arrays(path):
        with np.load(path, allow_pickle=False) as z:
            return dict(z)

    inputs = arrays(folder / "matrices" / (BASE + ".npz"))
    model = arrays(folder / meta["model_path"])
    source_check((folder / "sources/capa.txt").read_text(), model)

    def matches(name):
        frame = pd.read_csv(folder / "observations" / (name + ".csv"))
        return frame[(frame.base_id == BASE) & (frame.property_id == PROPERTY)]

    price = matches("prices").iloc[0]
    query = matches("queries").iloc[0]
    independent = matches("independent_optima").set_index("objective", verify_integrity=True)
    methods = matches("methods").set_index(["objective", "mode"], verify_integrity=True)
    A, weights, opened = inputs["costs"], inputs["weights"], model["opened"]
    assert (
        A.shape == (70, 100) and inputs["properties"].shape == (70, 6) and weights.shape == (100,)
    )
    assert A.dtype.kind in "iu" and weights.dtype.kind in "iu" and np.all(weights > 0)
    positive = inputs["properties"][:, meta["property_ids"].index(PROPERTY)]
    assert np.array_equal(positive, opened[:, 0] | opened[:, 2])
    assert np.array_equal(weights, model["weights"])
    assert [tuple(indices(row)) for row in opened] == list(combinations(range(8), 4))
    assert tuple(json.loads(price.lex_exact)) == C and tuple(json.loads(price.lex_separated)) == SEP
    native = model["nominal_original_site_ids"]

    def local(x):
        return indices(opened[x])

    def native_ids(x):
        return native[opened[x]].tolist()

    full = A.max(axis=1)
    B = int(full[positive].min())
    vn_full = int(full[~positive].min())
    assert (B, vn_full) == (query.plus_full, query.minus_full)
    assert B < vn_full
    records = canonical(A, positive)
    coverage = []
    forced_separated = {}
    for x in indices(~positive):
        rows = [r for r in records if r["x"] == x]
        bad = [r for r in rows if r["h"] <= 0]
        tau = max((r["t"] for r in bad), default=None)
        exclude = indices(A[x] > tau) if tau is not None else list(range(len(weights)))
        sep_exclude = indices(A[x] > B)
        w = min((r for r in rows if r["t"] >= A[x, list(C)].max()), key=lambda v: (v["h"], v["t"]))
        c_hits = sorted(set(exclude).intersection(C))
        assert c_hits and w["h"] > 0 and set(SEP).intersection(sep_exclude)
        if len(sep_exclude) == 1:
            forced_separated[x] = sep_exclude[0]
        coverage.append(
            dict(
                base_id=BASE,
                property_id=PROPERTY,
                violating_row=x,
                local_open_sites=jlist(local(x)),
                native_open_sites=jlist(native_ids(x)),
                threshold_count=len(rows),
                bad_threshold_count=len(bad),
                tau_zero=tau,
                g18=int(A[x, 18]),
                g46=int(A[x, 46]),
                F_exact_C=int(A[x, list(C)].max()),
                exclusion_scenarios_in_C=jlist(c_hits),
                all_exact_exclusion_scenarios=jlist(exclude),
                g79=int(A[x, 79]),
                g83=int(A[x, 83]),
                F_separated_pair=int(A[x, list(SEP)].max()),
                all_separated_exclusion_scenarios=jlist(sep_exclude),
                min_canonical_h_above_F_C=w["h"],
                attaining_t=w["t"],
                canonical_U_at_t=jlist(w["u"]),
                cheapest_desirable_rows_on_U=jlist(w["good"]),
                vplus_on_U=w["vp"],
                vminus_on_U=w["vn"],
            )
        )
    # Two distinct singleton supports force those scenarios in every separated set.
    forced = sorted(set(forced_separated.values()))
    assert set(forced) == set(SEP)
    scenario_data = scenario_rows(model, weights)
    minimality = []
    witnesses = []
    pair_stats = {}
    cases = [("singleton", (i,)) for i in range(A.shape[1])] + [
        ("exact_pair", C),
        ("separated_pair", SEP),
    ]
    for kind, candidate in cases:
        r = worst(A, records, list(candidate))
        costs = A[:, list(candidate)].max(axis=1)
        vp, vn = int(costs[positive].min()), int(costs[~positive].min())
        if kind == "singleton":
            assert r["h"] <= 0
        minimality.append(
            dict(
                base_id=BASE,
                property_id=PROPERTY,
                candidate_type=kind,
                scenario_ids=jlist(candidate),
                evidence_points=int(weights[list(candidate)].sum()),
                vplus_C=vp,
                vminus_C=vn,
                delta_C=vn - vp,
                L_sep=vn - B,
                Gamma=r["h"],
                exact_sufficient=int(r["h"] > 0),
                separated_sufficient=int(vn > B),
                worst_U=jlist(r["u"]),
                canonical_row=r["x"],
                canonical_threshold=r["t"],
                vplus_worst=r["vp"],
                vminus_worst=r["vn"],
                best_desirable_row=r["good"][0],
                best_violating_row=r["bad"][0],
            )
        )
        if kind.endswith("pair"):
            pair_stats[kind] = minimality[-1].copy()
            for criterion, mask, obj in [
                ("desirable", positive, r["vp"]),
                ("violating", ~positive, r["vn"]),
            ]:
                winners = r["good"] if criterion == "desirable" else r["bad"]
                for x in winners:
                    witnesses.append(
                        dict(
                            context=kind + "_worst_completion",
                            class_label=criterion,
                            row=x,
                            local_sites=jlist(local(x)),
                            source_sites=jlist(native_ids(x)),
                            canonical_row=r["x"],
                            threshold=r["t"],
                            U=jlist(r["u"]),
                            F_U=obj,
                            attaining_scenarios=jlist([s for s in r["u"] if A[x, s] == obj]),
                            F_selected=int(costs[x]),
                            g18=int(A[x, 18]),
                            g46=int(A[x, 46]),
                            g79=int(A[x, 79]),
                            g83=int(A[x, 83]),
                        )
                    )
    # Select the worst-completion rival when relevant, then the first row
    # exclusively excluded by the other observation.
    relevant = []
    for s in C:
        candidates = [row for row in coverage if json.loads(row["exclusion_scenarios_in_C"]) == [s]]
        rival = min(
            candidates,
            key=lambda r: (
                r["violating_row"] != pair_stats["exact_pair"]["canonical_row"],
                r["violating_row"],
            ),
        )
        x = rival["violating_row"]
        r = next(r for r in records if r["x"] == x and r["t"] == rival["F_exact_C"])
        for label, decisions in [("desirable", r["good"]), ("violating", r["bad"])]:
            for y in decisions:
                obj = int(A[y, r["u"]].max())
                witnesses.append(
                    dict(
                        context=f"scenario_{s}_rival_at_F_C",
                        class_label=label,
                        row=y,
                        local_sites=jlist(local(y)),
                        source_sites=jlist(native_ids(y)),
                        canonical_row=x,
                        threshold=r["t"],
                        U=jlist(r["u"]),
                        F_U=obj,
                        attaining_scenarios=jlist([q for q in r["u"] if A[y, q] == obj]),
                        F_selected=int(A[y, list(C)].max()),
                        g18=int(A[y, 18]),
                        g46=int(A[y, 46]),
                        g79=int(A[y, 79]),
                        g83=int(A[y, 83]),
                    )
                )
        relevant.append(rival)
    assert all(
        row["exact_sufficient"] == 0 for row in minimality if row["candidate_type"] == "singleton"
    )
    lower_bounds = {
        "unit": (2, len(forced)),
        "effort": (2 * int(weights.min()), int(weights[forced].sum())),
    }
    for objective, (exact_lb, sep_lb) in lower_bounds.items():
        ref = independent.loc[objective]
        assert (ref.exact, ref.separated) == (exact_lb, sep_lb)
        for mode, lb in [("canonical", exact_lb), ("separated_opt", sep_lb)]:
            m = methods.loc[(objective, mode)]
            assert m.status == "OPTIMAL" and m.lower_bound == m.upper_bound == lb
            if objective == "effort":
                # Check that *our* candidate realizes the objective; a tie can give a different optimizer.
                pair = pair_stats["exact_pair" if mode == "canonical" else "separated_pair"]
                assert pair["evidence_points"] == lb
                assert pair["Gamma"] > 0 and (mode == "canonical" or pair["L_sep"] > 0)
                if json.loads(m.C) == json.loads(pair["scenario_ids"]):
                    assert (pair["Gamma"], pair["L_sep"]) == (m.gamma, m.Lsep)
    assert (price.min_k, price.min_sep_k) == lower_bounds["unit"]
    assert (price.cheapest_min_k_effort, price.cheapest_min_sep_k_effort) == lower_bounds["effort"]
    assert (price.effort_exact, price.effort_sep) == lower_bounds["effort"]

    # Enumerating the 4,950 pairs is inexpensive and reveals tied optima. With
    # weights at least one, every optimum of weight two must be such a pair.
    def valid_pairs(field):
        covers = [set(json.loads(row[field])) for row in coverage]
        return [
            pair
            for pair in combinations(range(len(weights)), 2)
            if all(hit.intersection(pair) for hit in covers)
        ]

    exact_pairs = valid_pairs("all_exact_exclusion_scenarios")
    separated_pairs = valid_pairs("all_separated_exclusion_scenarios")
    cheapest = [
        list(pair)
        for pair in exact_pairs
        if int(weights[list(pair)].sum()) == lower_bounds["effort"][0]
    ]
    assert (
        list(C) in cheapest
        and separated_pairs == [SEP]
        and lower_bounds["effort"][0] < 3 * weights.min()
    )

    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("scenarios", scenario_data),
        ("coverage", coverage),
        ("minimality", minimality),
        ("witnesses", [dict(base_id=BASE, property_id=PROPERTY, **r) for r in witnesses]),
    ]:
        save_rows(output / ("facility_case_" + name + ".csv"), rows)
    summary = dict(
        base_id=BASE,
        property_id=PROPERTY,
        site_indices=native.tolist(),
        positive=int(positive.sum()),
        violating=int((~positive).sum()),
        vplus_full=B,
        vminus_full=vn_full,
        exact_pair=pair_stats["exact_pair"],
        separated_pair=pair_stats["separated_pair"],
        all_minimum_weight_exact_sets=cheapest,
        forced_separated_scenarios=forced,
        examined_singletons=len(weights),
        tested_thresholds=len(records),
        unit_optima=list(lower_bounds["unit"]),
        evidence_cost_optima=list(lower_bounds["effort"]),
    )
    (output / "facility_case.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )
    return summary
