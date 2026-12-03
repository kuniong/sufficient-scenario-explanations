"""Weighted evidence costs and the empirical distribution in Figure 2."""

import json
from fractions import Fraction

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

KEY = ["base_id", "property_id"]
META = ["model", "source_id", "family_id", "cluster_id", "seed", "m"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def strength(matrix, good, selected):
    """One pass over attainable thresholds, including all scenarios tied at each threshold."""
    best = None
    for bad in matrix[~good]:
        order = np.argsort(bad, kind="stable")
        row = bad[order]
        last = np.r_[row[1:] != row[:-1], True]
        possible = last & (row >= max(bad[selected]))
        positive = np.maximum.accumulate(matrix[good][:, order], axis=1).min(axis=0)
        score = int((row[possible] - positive[possible]).min())
        best = score if best is None else min(best, score)
    return best


def verified_queries(data):
    def frame(name):
        return pd.read_csv(data / "observations" / (name + ".csv"))

    q, p, methods, opt = map(frame, ["queries", "prices", "methods", "independent_optima"])
    check(len(q) == 240 and not q.duplicated(KEY).any(), "Expected 240 unique signed directions.")
    check(((q.delta > 0) == q.status.eq("ELIGIBLE")).all(), "Inconsistent sign or eligibility.")
    eligible = q[q.delta > 0].set_index(KEY).sort_index()
    prices = p.set_index(KEY).sort_index()
    check(
        len(eligible) == 98 and prices.index.is_unique and prices.index.equals(eligible.index),
        "Price/signed keys differ.",
    )
    pd.testing.assert_frame_equal(prices[META], eligible[META])
    check(
        not methods.duplicated(KEY + ["objective", "mode"]).any()
        and not opt.duplicated(KEY + ["objective"]).any(),
        "Nonunique reference optima.",
    )
    mat_cache = {}
    rows = []
    for key, price in prices.iterrows():
        base, prop = key
        if base not in mat_cache:
            prefix = data / "matrices" / base
            metadata = json.loads(prefix.with_suffix(".json").read_text())
            with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as z:
                mat_cache[base] = metadata, z["costs"], z["properties"], z["weights"]
        metadata, A, G, w = mat_cache[base]
        check(all(metadata[c] == price[c] for c in META), f"Metadata mismatch at {base}.")
        good = G[:, metadata["property_ids"].index(prop)]
        full = A.max(axis=1)
        plus = int(full[good].min())
        check(
            plus == eligible.loc[key, "plus_full"]
            and int(full[~good].min()) == eligible.loc[key, "minus_full"],
            f"Full signed class costs differ on {key}.",
        )
        sel = methods[(methods.base_id == base) & (methods.property_id == prop)]
        for col in META:
            check(sel[col].eq(price[col]).all(), f"Conflicting {col} in methods for {key}.")
        refs = opt[(opt.base_id == base) & (opt.property_id == prop)].set_index("objective")
        exp = {
            "unit": (int(price.min_k), int(price.min_sep_k)),
            "effort": (int(price.effort_exact), int(price.effort_sep)),
        }
        proof = {}
        for objective, (exact, separated) in exp.items():
            check(
                tuple(refs.loc[objective, ["exact", "separated"]]) == (exact, separated),
                "Independent optimum disagrees.",
            )
            for mode, target in [("canonical", exact), ("separated_opt", separated)]:
                candidate = sel[(sel.objective == objective) & (sel["mode"] == mode)].iloc[0]
                check(
                    candidate.status == "OPTIMAL"
                    and candidate.upper_bound == target == candidate.lower_bound,
                    "Unproved objective.",
                )
                C = json.loads(candidate.C)
                check(
                    C and len(C) == len(set(C)) and min(C) >= 0 and max(C) < A.shape[1],
                    "Invalid selected set.",
                )
                check(
                    (len(C) if objective == "unit" else int(w[C].sum())) == target,
                    "Incorrect selected evidence cost.",
                )
                gamma = strength(A, good, C)
                lsep = int(A[~good][:, C].max(axis=1).min()) - plus
                check(
                    gamma == candidate.gamma
                    and gamma > 0
                    and lsep == candidate.Lsep
                    and (mode != "separated_opt" or lsep > 0),
                    f"Invalid worst-case strength on {key}.",
                )
                if objective == "effort":
                    proof[mode] = (json.dumps(C, separators=(",", ":")), gamma)
        wp, ws = exp["effort"]
        k, ks = exp["unit"]
        check(0 < wp <= ws and 0 < k <= ks and min(w) > 0, "Invalid evidence minima.")
        r = Fraction(ws - wp, ws)
        check(
            abs(float(r) - price.effort_saving) < 1e-14,
            "Derived ratio disagrees with archived price.",
        )
        rows.append(
            dict(
                base_id=base,
                property_id=prop,
                **price[META].to_dict(),
                epsilon=0,
                W_P=wp,
                W_sep=ws,
                absolute_saving=ws - wp,
                r_exact=str(r),
                relative_saving=float(r),
                minimum_size=k,
                minimum_separated_size=ks,
                cheapest_min_k_effort=int(price.cheapest_min_k_effort),
                cheapest_min_sep_k_effort=int(price.cheapest_min_sep_k_effort),
                sse_weight_status="OPTIMAL",
                sep_weight_status="OPTIMAL",
                sse_weight_C=proof["canonical"][0],
                sse_weight_gamma=proof["canonical"][1],
                sep_weight_C=proof["separated_opt"][0],
                sep_weight_gamma=proof["separated_opt"][1],
                at_least_quarter_with_size_gap_le_one=int(4 * (ws - wp) >= ws and ks - k <= 1),
                at_least_quarter_with_equal_size=int(4 * (ws - wp) >= ws and ks == k),
            )
        )
    return pd.DataFrame(rows)


def quantile(sorted_values, probability):
    position = probability * (len(sorted_values) - 1)
    i, fraction = divmod(position, 1)
    i = int(i)
    return sorted_values[i] + fraction * (
        sorted_values[min(i + 1, len(sorted_values) - 1)] - sorted_values[i]
    )


def summarize(d):
    fractions = sorted(Fraction(int(a), int(b)) for a, b in zip(d.absolute_saving, d.W_sep))
    n = len(d)
    out = dict(
        eligible=n,
        sources=d.source_id.nunique(),
        matrices=d.base_id.nunique(),
        streams=d.seed.nunique(),
        zero=int((d.absolute_saving == 0).sum()),
        positive=int((d.absolute_saving > 0).sum()),
        sum_W_sep=int(d.W_sep.sum()),
        sum_W_P=int(d.W_P.sum()),
        sum_absolute_saving=int(d.absolute_saving.sum()),
        sum_min_k=int(d.minimum_size.sum()),
        sum_min_sep_k=int(d.minimum_separated_size.sum()),
        at_least_quarter_with_size_gap_le_one=int(d.at_least_quarter_with_size_gap_le_one.sum()),
        at_least_quarter_with_equal_size=int(d.at_least_quarter_with_equal_size.sum()),
        weighted_cheaper_than_cheapest_min_k=int((d.W_P < d.cheapest_min_k_effort).sum()),
    )
    stats = dict(
        mean=sum(fractions) / n,
        q1=quantile(fractions, Fraction(1, 4)),
        median=quantile(fractions, Fraction(1, 2)),
        q3=quantile(fractions, Fraction(3, 4)),
        maximum=max(fractions),
        aggregate=Fraction(out["sum_absolute_saving"], out["sum_W_sep"]),
    )
    for field, value in stats.items():
        out[field + "_relative_saving"] = float(value)
        out[field + "_fraction"] = str(value)
    return out


def figure(d, dest):
    plt.rcParams.update(
        {
            "font.size": 9,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, ax = plt.subplots(figsize=(5.2, 2.85))
    fig.subplots_adjust(left=0.13, right=0.955, bottom=0.22, top=0.96)
    for model, label, color, line, marker in [
        ("facility", "Facilities", "#0072B2", "-", "o"),
        ("network", "Networks", "#D55E00", "--", "D"),
    ]:
        g = d[d.model == model]
        vals, count = np.unique(100 * g.relative_saving, return_counts=True)
        check(vals[0] == 0, "Expected a visible mass at zero.")
        y = 100 * np.cumsum(count) / len(g)
        ax.step(
            np.r_[0, vals, 100],
            np.r_[0, y, 100],
            where="post",
            ls=line,
            color=color,
            lw=1.6,
            clip_on=False,
            label=f"{label} (n={len(g)}, {count[0]} at zero)",
        )
        ax.plot(0, y[0], marker=marker, ms=5, mec=color, mfc="white", clip_on=False, zorder=5)
    ax.set(
        xlim=(0, 100),
        ylim=(0, 101),
        xticks=range(0, 101, 20),
        yticks=range(0, 101, 25),
        xlabel="Relative reduction in minimum scenario-evidence cost (%)",
        ylabel="Cumulative share of queries (%)",
    )
    ax.spines["left"].set_position(("outward", 3))
    ax.grid(axis="y", alpha=0.18)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    dest.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest / "figure_2.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(dest / "figure_2.png", dpi=300)
    plt.close(fig)
