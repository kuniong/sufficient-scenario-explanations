"""Cost-optimal evidence with bounded sets of desirable witnesses on eight stratified queries."""

import json
from hashlib import sha256
from time import perf_counter

import numpy as np
import pandas as pd

from .witnesses import assess, bits, covering_rows, optimize

SEED = 41310
MAX_S = 1800
CAP_S = 60
MANDATED = ("capa_930602_m100", "use_any_0_2")
ORDER = ["source_id", "base_id", "property_id"]


def matrix(data, base, prop):
    stem = data / "matrices" / base
    metadata = stem.with_suffix(".json")
    model = stem.with_suffix(".npz")
    meta = json.loads(metadata.read_text())
    with np.load(model, allow_pickle=False) as z:
        A, G, w = z["costs"], z["properties"], z["weights"]
    return (
        A,
        G[:, meta["property_ids"].index(prop)],
        w,
        dict(
            matrix_member=f"matrices/{model.name}",
            matrix_sha256=sha256(model.read_bytes()).hexdigest(),
            metadata_member=f"matrices/{metadata.name}",
            metadata_sha256=sha256(metadata.read_bytes()).hexdigest(),
        ),
    )


def candidates(data):
    q = pd.read_csv(data / "observations/queries.csv")
    p = pd.read_csv(data / "observations/prices.csv")
    keys = ["base_id", "property_id"]
    meta = ["model", "source_id", "seed", "m"]
    assert (
        len(q) == 240
        and len(p) == 98
        and not q.duplicated(keys).any()
        and not p.duplicated(keys).any()
    )
    d = (
        q.loc[q.status == "ELIGIBLE", keys + meta]
        .merge(p[keys + meta + ["effort_exact", "effort_sep"]], on=keys + meta, validate="1:1")
        .sort_values(ORDER)
        .reset_index(drop=True)
    )
    assert len(d) == 98 and (d.effort_sep >= d.effort_exact).all() and (d.effort_exact > 0).all()
    d["stratum"] = np.where(d.effort_sep > d.effort_exact, "positive", "zero")
    d["rank_within_stratum"] = d.groupby(["model", "stratum"]).cumcount() + 1
    d["selection_order"] = pd.Series(pd.NA, index=d.index, dtype="Int64")
    d["selection_reason"] = "quota filled"
    rank = 0
    for model in ["facility", "network"]:
        used_bases = set()
        for level in ["positive", "zero"]:
            pool = list(d.index[(d.model == model) & (d.stratum == level)])
            if model == "facility" and level == "positive":
                forced = [
                    i for i in pool if (d.at[i, "base_id"], d.at[i, "property_id"]) == MANDATED
                ]
                assert len(forced) == 1
                pool = forced + [i for i in pool if i != forced[0]]
            first_two = []
            for i in pool:
                if len(first_two) == 2:
                    break
                base = d.at[i, "base_id"]
                if base in used_bases:
                    d.at[i, "selection_reason"] = "earlier selected base in class"
                    continue
                first_two.append(i)
                used_bases.add(base)
            if len(first_two) < 2:
                first_two += [i for i in pool if i not in first_two][: 2 - len(first_two)]
            for i in first_two:
                rank += 1
                d.at[i, "selection_order"] = rank
                d.at[i, "selection_reason"] = (
                    "mandated"
                    if (d.at[i, "base_id"], d.at[i, "property_id"]) == MANDATED
                    else "eligible in lexicographic order"
                )
    return d


def archived(meth, ref, price, base, prop):
    M = meth[(meth.base_id == base) & (meth.property_id == prop) & (meth.objective == "effort")]

    def recover(mode):
        r = M[M["mode"] == mode]
        assert len(r) == 1 and r.iloc[0].status == "OPTIMAL"
        row = r.iloc[0]
        assert row.lower_bound == row.upper_bound
        return int(row.lower_bound), sorted(json.loads(row.C))

    E, Cstar = recover("canonical")
    S, Csep = recover("separated_opt")
    ar = ref[(ref.base_id == base) & (ref.property_id == prop)]
    pairs = ar.set_index("objective")
    assert (
        len(ar) == 2
        and int(pairs.at["effort", "exact"]) == E
        and int(pairs.at["effort", "separated"]) == S
    )
    r = price[(price.base_id == base) & (price.property_id == prop)]
    assert len(r) == 1
    r = r.iloc[0]
    assert int(r.effort_exact) == E and int(r.effort_sep) == S and 0 < E <= S
    sep_size = int(r.min_sep_k)
    assert sep_size == pairs.at["unit", "separated"]
    return E, Cstar, S, Csep, sep_size


def label(model, local):
    return ("F" if model == "facility" else "N") + str(local)


def rows_at_widths(A, good, w, expected, chosen, origin, label_id, deadline):
    base, prop = chosen.base_id, chosen.property_id
    E, Cstar, S, Csep, sep_size = expected
    p = np.flatnonzero(good)
    B = int(A[good].max(axis=1).min())
    Fminus = int(A[~good].max(axis=1).min())
    assert int(w[Csep].sum()) == S and int(w[Cstar].sum()) == E and Fminus > B
    assert int(A[~good][:, Csep].max(axis=1).min()) > B
    best_y = int(p[np.argmin(A[good].max(axis=1))])
    base_cert = assess(A, good, w, Csep, [best_y], 1, S, sep_size)
    full_cert = assess(A, good, w, Cstar, p.tolist(), len(p), S, sep_size)
    start = perf_counter()
    rows = covering_rows(A, good)
    preparation = perf_counter() - start
    widths = sorted(set(range(1, min(4, len(p)) + 1)) | {len(p)})
    previous = None
    prior_ub = S
    records = []
    for k in widths:
        run = None
        elapsed = perf_counter()
        if k == len(p):
            method = "ARCHIVED_ENDPOINT"
            checked = full_cert
            lb = E
        elif previous is not None and previous["weight"] == E:
            method = "MONOTONIC_ENDPOINT_EQUALITY"
            checked = assess(A, good, w, previous["C"], previous["Y"], k, S, sep_size)
            lb = E
        elif previous is None and S == E:
            method = "SINGLETON_MATCHING_BOUNDS"
            checked = base_cert
            lb = E
        else:
            warm = previous if previous is not None else base_cert
            remaining = max(0, min(CAP_S, deadline - perf_counter()))
            if remaining <= 0:
                method = "TIME_LIMIT"
                lb = E
                checked = assess(A, good, w, warm["C"], warm["Y"], k, S, sep_size)
            else:
                run = optimize(
                    rows,
                    good,
                    w,
                    k,
                    lower=E,
                    incumbent=(warm["C"], warm["Y"]),
                    seconds=remaining,
                    seed=SEED,
                )
                lb = int(run["lb"])
                method = "SCIP_" + run["status"]
                checked = assess(A, good, w, run["C"], run["Y"], k, S, sep_size)
                assert run["status"] != "INFEASIBLE"
        ub = checked["weight"]
        assert E <= lb <= ub <= prior_ub <= S
        if run is not None and run["status"] == "OPTIMAL":
            assert lb == ub
        ix = {int(x): j for j, x in enumerate(p)}
        hinted = previous if previous is not None else base_cert
        mask = bits(checked["C"]) | (bits(ix[y] for y in checked["Y"]) << len(w))
        assert all(support & mask for support in rows.supports)
        status = "OPTIMAL" if lb == ub else "BOUNDED"
        record = dict(
            label=label_id,
            model=chosen.model,
            source_id=chosen.source_id,
            base_id=base,
            property_id=prop,
            seed=int(chosen.seed),
            m=int(chosen.m),
            stratum=chosen.stratum,
            good_rows=len(p),
            bad_rows=int((~good).sum()),
            width=k,
            is_full_portfolio=k == len(p),
            W_P=E,
            W_sep=S,
            kappa_sep=sep_size,
            status=status,
            method=method,
            lower_bound=lb,
            upper_bound=ub,
            ratio_lb=lb / S,
            ratio_ub=ub / S,
            normalized_interval_exact=f"{lb}/{S}..{ub}/{S}",
            evidence_differs_from_preceding=(
                None if previous is None else checked["C"] != previous["C"]
            ),
            incumbent_weight_drops=(None if previous is None else ub < prior_ub),
            **checked,
            original_good_row_ids=p.tolist(),
            raw_threshold_rows=rows.raw_count,
            unique_supports=rows.unique_count,
            retained_supports=len(rows.supports),
            cover_construction_s=preparation,
            width_elapsed_s=perf_counter() - elapsed,
            solver_time_s=0.0 if run is None else run["wall_s"],
            lower_bound_evidence=(
                "Validated unrestricted optimum"
                if lb == E
                else "Complete binary covering MILP global objective bound"
            ),
            solver_details=(
                None if run is None else {key: v for key, v in run.items() if key not in ("C", "Y")}
            ),
            solver_hint=(
                None
                if run is None
                else {"C": hinted["C"], "Y": hinted["Y"], "weight": hinted["weight"]}
            ),
            endpoint_incumbent=Cstar,
            separated_incumbent=Csep,
            full_desirable_optimizer=best_y,
            **origin,
        )
        records.append(record)
        previous = checked
        prior_ub = ub
    for first, second in zip(records, records[1:]):
        assert first["upper_bound"] >= second["lower_bound"]
        if first["status"] == second["status"] == "OPTIMAL":
            assert first["upper_bound"] >= second["upper_bound"]
    assert records[-1]["upper_bound"] == records[-1]["lower_bound"] == E
    return records


SIMPLE = [
    "label",
    "model",
    "source_id",
    "base_id",
    "property_id",
    "seed",
    "m",
    "stratum",
    "good_rows",
    "bad_rows",
    "width",
    "is_full_portfolio",
    "W_P",
    "W_sep",
    "kappa_sep",
    "status",
    "method",
    "lower_bound",
    "upper_bound",
    "ratio_lb",
    "ratio_ub",
    "normalized_interval_exact",
    "actual_width",
    "gamma",
    "evidence_differs_from_preceding",
    "incumbent_weight_drops",
    "raw_threshold_rows",
    "unique_supports",
    "retained_supports",
    "cover_construction_s",
    "solver_time_s",
    "width_elapsed_s",
]


def write_results(root, records):
    out = root
    df = pd.DataFrame(records)
    df[[v for v in SIMPLE if v in df]].to_csv(out / "portfolio_frontiers.csv", index=False)
    with (out / "portfolio_certificates.jsonl").open("w", encoding="utf8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")


def reverse_check(A, g, C, Y):
    """All attainable thresholds at once per row, using prefix maxima at tie ends."""
    answer = None
    for costs in A[~g]:
        order = np.argsort(costs, kind="stable")
        ordered = costs[order]
        breaks = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
        maxima = np.maximum.accumulate(A[np.ix_(Y, order)], axis=1)
        valid = breaks[ordered[breaks] >= costs[C].max()]
        scores = ordered[valid] - maxima[:, valid].min(axis=0)
        val = int(scores.min())
        answer = val if answer is None else min(answer, val)
    return answer


def run(data, output):
    output.mkdir(parents=True, exist_ok=True)
    selection = candidates(data)
    selection.to_csv(output / "portfolio_selection.csv", index=False)
    chosen = selection.dropna(subset=["selection_order"]).sort_values("selection_order")
    observed = data / "observations"
    methods = pd.read_csv(observed / "methods.csv")
    optima = pd.read_csv(observed / "independent_optima.csv")
    prices = pd.read_csv(observed / "prices.csv")
    records = []
    counter = {}
    deadline = perf_counter() + MAX_S
    for q in chosen.itertuples():
        counter[q.model] = counter.get(q.model, 0) + 1
        tag = label(q.model, counter[q.model])
        A, g, w, origin = matrix(data, q.base_id, q.property_id)
        expected = archived(methods, optima, prices, q.base_id, q.property_id)
        records.extend(rows_at_widths(A, g, w, expected, q, origin, tag, deadline))
    write_results(output, records)
    verify(data, output)
    print(f"{len(chosen)} selected queries, {len(records)} width certificates.")


def verify(data, result_dir):
    selected = candidates(data).dropna(subset=["selection_order"]).sort_values("selection_order")
    records = [
        json.loads(line)
        for line in (result_dir / "portfolio_certificates.jsonl").read_text().splitlines()
    ]
    frame = pd.read_csv(result_dir / "portfolio_frontiers.csv").set_index(
        ["base_id", "property_id", "width"], verify_integrity=True
    )
    keys = ["base_id", "property_id"]
    assert set(map(tuple, selected[keys].values)) == {
        (r["base_id"], r["property_id"]) for r in records
    }
    assert set(frame.index) == {
        (r["base_id"], r["property_id"], r["width"]) for r in records
    } and len(frame) == len(records)
    groups = {}
    for r in records:
        key = r["base_id"], r["property_id"]
        if key not in groups:
            groups[key] = matrix(data, *key)
        A, g, w, origin = groups[key]
        assert all(r[k] == v for k, v in origin.items())
        C, Y, U = r["C"], r["Y"], r["worst_U"]
        checked = assess(A, g, w, C, Y, r["width"], r["W_sep"], r["kappa_sep"])
        assert checked["gamma"] == reverse_check(A, g, C, Y) == r["gamma"] > 0
        assert (
            set(C) <= set(U)
            and int(A[~g][:, U].max(1).min() - A[np.ix_(Y, U)].max(1).min()) == r["gamma"]
        )
        if r["is_full_portfolio"]:
            assert Y == np.flatnonzero(g).tolist() and r["upper_bound"] == r["W_P"]
        rec = frame.loc[(*key, r["width"])]
        assert (
            rec.status == r["status"] and checked["weight"] == r["upper_bound"] == rec.upper_bound
        )
        assert r["W_P"] <= rec.lower_bound == r["lower_bound"] <= rec.upper_bound <= r["W_sep"]
        if r["status"] == "OPTIMAL":
            assert rec.lower_bound == rec.upper_bound
    for _, group in frame.reset_index().groupby(keys):
        proven = group[group.status == "OPTIMAL"].sort_values("width")
        assert proven.upper_bound.is_monotonic_decreasing
    return len(records)
