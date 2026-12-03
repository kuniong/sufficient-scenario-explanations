"""Reconstruct the manuscript's synthetic tables and figure from query records."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .inputs import OBSERVATIONS, writable_output


def rank_correlation(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    dx = rankdata(x)
    dy = rankdata(y)
    dx -= dx.mean()
    dy -= dy.mean()
    return float((dx @ dy) / np.sqrt((dx @ dx) * (dy @ dy)))


def margin_table(holdout):
    rows = []
    for model in ["path", "facility"]:
        group = holdout[holdout.model == model]
        # Sort by immutable seed; both directions of a sampled geometry travel together.
        group = group.sort_values("seed", kind="stable")
        ids = group.stream_id.unique()
        clusters = [np.flatnonzero(group.stream_id.to_numpy() == i) for i in ids]
        rng = np.random.default_rng(209193)
        samples = [
            np.concatenate([clusters[i] for i in chosen])
            for chosen in rng.integers(len(ids), size=(2000, len(ids)))
        ]
        x = group.rho.to_numpy()
        for endpoint in ["kappa", "sep_ratio", "fixed3_initial_failure_p"]:
            y = group[endpoint].to_numpy()
            coeffs = np.array([rank_correlation(x[ix], y[ix]) for ix in samples])
            finite = coeffs[np.isfinite(coeffs)]
            low, high = np.quantile(finite, [0.025, 0.975])
            rows.append(
                {
                    "model": model,
                    "endpoint": endpoint,
                    "queries": len(group),
                    "clusters": len(ids),
                    "spearman": rank_correlation(x, y),
                    "ci_low": low,
                    "ci_high": high,
                    "valid_bootstrap": len(finite),
                }
            )
    return pd.DataFrame(rows)


def reproduction_table(initial_methods, holdout):
    rows = []

    def add(cohort, model, method, success, bad, unit):
        rows.append(
            {
                "cohort": cohort,
                "model": model,
                "method": method,
                "initial_successes": int(success),
                "defeatable": int(bad),
                "failure_percent": 100 * bad / success,
                "unit": unit,
            }
        )

    for name in ["PROPERTY-DELETION", "VALUE-EXACT"]:
        g = initial_methods[(initial_methods.method == name) & (initial_methods.delta_C > 0)]
        add("initial", "all", name, len(g), (g.gamma <= 0).sum(), "query")
    for model in ["path", "facility"]:
        g = holdout[holdout.model == model]
        add(
            "holdout",
            model,
            "PROPERTY-DELETION",
            (g.del_initial_gap > 0).sum(),
            (g.del_gamma <= 0).sum(),
            "query",
        )
    for model in ["path", "facility"]:
        g = holdout[holdout.model == model]
        add(
            "holdout",
            model,
            "UNIFORM-TRIPLES",
            g.fixed3_initial_success.sum(),
            g.fixed3_bad_given_success.sum(),
            "draw",
        )
    return pd.DataFrame(rows)


def draw_figure(table, histogram, output):
    style = {
        "font.family": "DejaVu Serif",
        "font.size": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.titlepad": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
    with plt.rc_context(style):
        # Canvas and panel positions in points match the published two-panel figure.
        width, height = 476.4, 199.2
        fig = plt.figure(figsize=(width / 72, height / 72))
        ax, az = [
            fig.add_axes([left / width, 34.669 / height, 192.634 / width, 140.971 / height])
            for left in (42.2, 276.566)
        ]
        g = table[table.method == "PROPERTY-DELETION"]
        names = ["Initial", "Holdout paths", "Holdout facilities"]
        slate, ochre, teal = "#45576a", "#ba7942", "#1b807d"
        pos = np.arange(len(g))
        bars = ax.bar(pos, g.failure_percent, color=[slate, ochre, ochre], width=0.62)
        ax.set_xticks(pos, [f"{name}\n(n={n})" for name, n in zip(names, g.initial_successes)])
        ax.bar_label(bars, labels=[f"{v:.1f}%" for v in g.failure_percent], padding=3, fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Defeatable sets (%)")
        ax.set_title("(a) Property deletion")
        sizes = sorted(histogram.minimum_size.unique())
        for i, (m, label, color) in enumerate(
            [("path", "Paths", slate), ("facility", "Facilities", teal)]
        ):
            counts = (
                histogram[histogram.model == m]
                .set_index("minimum_size")
                .queries.reindex(sizes, fill_value=0)
            )
            az.bar(
                np.asarray(sizes) + (i - 0.5) * 0.36,
                counts,
                width=0.36,
                label=label,
                color=color,
            )
        az.set_xticks(sizes)
        az.legend(loc="upper right", frameon=False)
        az.set_xlabel("Minimum number of scenarios")
        az.set_ylabel("Eligible queries")
        az.set_title("(b) Exact explanation size")
        fig.savefig(output / "figure_1.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(output / "figure_1.png", dpi=300)
        plt.close(fig)


def report(output, observations=OBSERVATIONS, timing_file=None):
    output = writable_output(output)
    observations = Path(observations)
    queries = pd.read_csv(observations / "queries.csv.gz")
    methods = pd.read_csv(observations / "certificates.csv.gz")
    initial = queries[queries.cohort == "initial"]
    holdall = queries[queries.cohort == "holdout"]
    holdout = holdall[holdall.status == "ELIGIBLE"]
    natural = queries[queries.variant == "natural"]
    if (len(initial), len(holdall), len(holdout)) != (90, 400, 214):
        raise ValueError("Producing paper tables requires the complete initial cohort and holdout.")
    enrollment = (
        natural.assign(eligible=natural.status.eq("ELIGIBLE"))
        .groupby(["cohort", "model"])
        .agg(
            geometries=("stream_id", "nunique"),
            signed_queries=("query_id", "size"),
            eligible_queries=("eligible", "sum"),
        )
        .reset_index()
    )
    enrollment.to_csv(output / "enrollment.csv", index=False)
    first = methods[methods.query_id.isin(initial.query_id)]
    table = reproduction_table(first, holdout)
    exact = methods[methods.query_id.isin(holdout.query_id) & methods.method.eq("SSE-EXACT")]
    row = {
        "cohort": "holdout",
        "model": "all",
        "method": "SSE-EXACT",
        "initial_successes": int((exact.delta_C > 0).sum()),
        "defeatable": int((exact.gamma <= 0).sum()),
        "failure_percent": 100 * (exact.gamma <= 0).mean(),
        "unit": "query",
    }
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.to_csv(output / "table_4.csv", index=False)
    stats = margin_table(holdout)
    baseline = pd.read_csv(OBSERVATIONS / "margin_correlations.csv")
    key = ["model", "endpoint"]
    actual = stats.set_index(key).sort_index()
    expected = baseline.set_index(key).sort_index()
    if not actual.index.equals(expected.index) or not np.allclose(
        actual[expected.columns], expected, rtol=1e-12, atol=1e-14
    ):
        raise ValueError("The reconstructed geometry bootstrap differs from the published sample.")
    stats.to_csv(output / "table_8.csv", index=False)
    hist = (
        holdout.groupby(["model", "kappa"])
        .size()
        .rename("queries")
        .reset_index()
        .rename(columns={"kappa": "minimum_size"})
    )
    hist.minimum_size = hist.minimum_size.astype(int)
    hist.to_csv(output / "figure_1_cardinalities.csv", index=False)
    table.loc[table.method == "PROPERTY-DELETION"].to_csv(
        output / "figure_1_deletion.csv", index=False
    )
    draw_figure(table, hist, output)
    intervention = queries[(queries.cohort == "development") & (queries.variant != "natural")]
    intervention.groupby(["model", "variant"]).kappa.agg(
        ["count", "mean", "min", "max"]
    ).reset_index().to_csv(output / "controlled_margins.csv", index=False)
    comparison = first.pivot(index="query_id", columns="method", values="k")
    delta_k = comparison["VALUE-EXACT"] - comparison["SSE-EXACT"]
    snapshot = []
    for name, g in [("initial", initial), ("holdout", holdout)]:
        snapshot.append(
            {
                "cohort": name,
                "queries": len(g),
                "multiple_scenarios": int((g.kappa > 1).sum()),
                "strictly_larger_separated": int((g.sep_size > g.kappa).sum()),
                "maximum_separated_ratio": float(g.sep_ratio.max()),
                "total_minimum_sse": int(g.kappa.sum()),
                "total_minimum_separated": int(g.sep_size.sum()),
                "greedy_minimum": int((g.greedy_size == g.kappa).sum()),
                "strict_deletion_reversals": int((g.del_gamma < 0).sum()),
                "tie_only_deletion_failures": int((g.del_gamma == 0).sum()),
            }
        )
    pd.DataFrame(snapshot).to_csv(output / "cardinality_comparisons.csv", index=False)
    models = holdout.groupby("model").agg(
        eligible=("query_id", "size"),
        initial_success=("fixed3_initial_success", "sum"),
        triple_draws=("fixed3_draws", "sum"),
        failed_chains=("del_failed_chains", "sum"),
        chains=("del_chains", "sum"),
    )
    models.to_csv(output / "sampling_denominators.csv")
    example = methods[
        methods.query_id.eq("holdout_facility_832000/m100/include_site_0/natural")
        & methods.method.eq("PROPERTY-DELETION")
    ]
    example.to_csv(output / "facility_reversal.csv", index=False)
    first[first.query_id.str.startswith("path_medium_shock_13000/")].to_csv(
        output / "value_preservation_example.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "value_larger": int((delta_k > 0).sum()),
                "equal": int((delta_k == 0).sum()),
                "value_smaller": int((delta_k < 0).sum()),
                "exclusion_queries": int(initial.direction.eq("exclude").sum()),
            }
        ]
    ).to_csv(output / "initial_value_comparison.csv", index=False)
    if timing_file is None:
        timing_file = OBSERVATIONS / "canonical_timing.csv"
    times = pd.read_csv(timing_file)
    times.assign(exhaustive_to_canonical=times.exhaustive_s / times.canonical_cover_s).groupby(
        "m"
    ).agg(
        paired_matrices=("seed", "size"), median_ratio=("exhaustive_to_canonical", "median")
    ).to_csv(output / "canonical_timings.csv")
    return table, stats
