"""Reconstruct manuscript displays from recorded runs and signed queries."""

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd


def path_table(root, fresh=None):
    source = (fresh or root) / "records/paths"
    cohort = pd.read_csv(root / "records/paths/preliminary.csv")
    sep = pd.read_csv(source / "minimum_separated.csv").set_index(["seed", "property_id"])
    data = []
    for row in cohort[
        cohort.nested_status.eq("UNKNOWN") & cohort.classification.eq("ELIGIBLE")
    ].itertuples():
        j = 0 if row.property_id == "include_north_entrance" else 1
        conservative = sep.loc[row.seed, row.property_id]
        assert conservative.status == "OPTIMAL" and conservative.lb == conservative.ub
        item = dict(
            graph=row.seed,
            query=["Include", "Exclude"][j],
            scenarios=row.m,
            separated_minimum=int(conservative.ub),
        )
        for method, col in [
            ("NESTED_LONG", "cold"),
            ("WARM_CLASSICAL", "warm"),
            ("HYBRID", "hybrid"),
        ]:
            path = source / f"{row.seed}_{j}_{method}.json"
            r = json.loads(path.read_text())
            assert r["property_id"] == row.property_id and r["m"] == row.m
            item[col + "_seconds"] = r["wall_s"]
            item[col + "_status"] = r["status"]
            item[col + "_lb"], item[col + "_ub"] = r["lb"], r["ub"]
            if col == "hybrid":
                item["sse_minimum"] = int(r["ub"]) if r["status"] == "OPTIMAL" else None
        data.append(item)
    table = pd.DataFrame(data)
    return table[
        [
            "graph",
            "query",
            "scenarios",
            "separated_minimum",
            "sse_minimum",
            "cold_seconds",
            "warm_seconds",
            "hybrid_seconds",
            "cold_status",
            "warm_status",
            "hybrid_status",
            "cold_lb",
            "cold_ub",
            "warm_lb",
            "warm_ub",
            "hybrid_lb",
            "hybrid_ub",
        ]
    ]


def routing_results(root):
    folder = root / "records/routing"
    runs = pd.read_csv(folder / "reference_runs.csv")
    scopes = ["reference", "hard", "escalation"]
    phases = {p: pd.read_csv(folder / f"{p}_properties.csv") for p in scopes}
    truth = pd.read_csv(folder / "reference_truth.csv")
    keys = ["base_id", "property_id"]
    assert not truth.duplicated(keys).any()
    for arm, results in phases["reference"].groupby("arm"):
        merged = results.merge(truth, on=keys, validate="1:1")
        assert len(merged) == len(truth)
        assert np.array_equal(merged.status.eq("OPTIMAL"), merged.full_gap.gt(0))
        eligible = merged[merged.status == "OPTIMAL"]
        assert (eligible.kappa_ub == eligible.actual_minimum).all() and (
            eligible.kappa_lb == eligible.kappa_ub
        ).all()
    # Every call must appear exactly once per arm and batch, including prefix repeats.
    with gzip.open(folder / "reference_calls.jsonl.gz", "rt", encoding="utf8") as f:
        events = [json.loads(line) for line in f]
    counted = {}
    intervals = {}
    for r in events:
        assert r["solver_status"] == 0 and r["lb"] == r["ub"]
        k = (r["base_id"], r["arm"])
        seen = intervals.setdefault(k, set())
        key = (r["depot"], r["scenario"])
        assert key not in seen
        seen.add(key)
        counted[k] = counted.get(k, 0) + 1
        assert r["call"] == counted[k]
    for row in runs.itertuples():
        assert counted.get((row.base_id, row.arm), 0) == row.calls
    return runs, phases, truth


def enrollment(root, phases, truth):
    q = pd.read_csv(root / "records/paths/preliminary.csv")
    table = path_table(root)
    observed = pd.concat([phases["hard"], phases["escalation"]], ignore_index=True)
    keys = ["base_id", "property_id"]
    ranks = {"UNKNOWN_SIGN": 0, "INELIGIBLE": 1, "OPTIMAL": 2}
    unique = []
    for _, g in observed.groupby(keys):
        definite = set(g.status) - {"UNKNOWN_SIGN"}
        assert len(definite) <= 1
        unique.append(max(g.status, key=ranks.__getitem__))
    return pd.DataFrame(
        [
            (
                "Implicit paths",
                len(q),
                sum(q.classification == "ELIGIBLE"),
                sum(q.classification != "ELIGIBLE"),
                0,
                len(table),
            ),
            (
                "Routing reference",
                len(truth),
                sum(truth.full_gap > 0),
                sum(truth.full_gap <= 0),
                0,
                len(truth),
            ),
            (
                "Routing hard",
                len(unique),
                unique.count("OPTIMAL"),
                unique.count("INELIGIBLE"),
                unique.count("UNKNOWN_SIGN"),
                len(unique),
            ),
        ],
        columns=["cohort", "directed", "eligible", "ineligible", "unknown", "primary"],
    )


def write_report(root: Path, output: Path):
    from matplotlib import use

    use("Agg")
    from matplotlib import pyplot as plt

    table = path_table(root)
    runs, phases, truth = routing_results(root)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "table_9.csv", index=False)
    enrollment(root, phases, truth).to_csv(output / "enrollment.csv", index=False)
    totals = (
        runs.groupby("arm")
        .agg(calls=("calls", "sum"), charged_seconds=("total_s", "sum"))
        .reindex(["EAGER", "FIXED", "ADAPTIVE"])
    )
    totals.to_csv(output / "routing_reference.csv")
    # Set the manuscript's plotting defaults locally so other figures can use their own styles.
    with plt.rc_context():
        plt.rcdefaults()
        plt.rcParams.update(
            {
                "pdf.fonttype": 42,
                "font.family": "DejaVu Serif",
                "font.size": 9,
                "axes.titlepad": 8,
                "xtick.labelsize": 8,
                "ytick.labelsize": 8,
                "legend.fontsize": 8,
                "axes.spines.top": False,
                "axes.spines.right": False,
            }
        )
        fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.85), layout="constrained")
        x = np.arange(len(table))
        colors = ["#45576a", "#ba7942", "#1b807d"]
        for i, (arm, color) in enumerate(zip(["cold", "warm", "hybrid"], colors)):
            proved = table[arm + "_status"] == "OPTIMAL"
            times = table[arm + "_seconds"].round(2)
            positions = x + (i - 1) * 0.24
            left.bar(
                positions,
                times,
                width=0.23,
                color=color,
                label=f"{arm.title()} ({sum(proved)}/{len(proved)})",
            )
            if not proved.all():
                left.scatter(
                    positions[~proved], times[~proved] + 3, marker="x", s=16, color="black"
                )
        left.set(
            xticks=x,
            xticklabels=[f"{r.graph % 100:02d} {r.query[0]}" for r in table.itertuples()],
            ylabel="Observed seconds",
            xlabel="Graph suffix and property direction",
            ylim=(0, 143),
            title="(a) Implicit path proof",
        )
        left.legend(loc="upper left", frameon=False)
        bars = right.bar(
            ["Eager", "Fixed order", "Adaptive"], totals.calls, color=colors, width=0.58
        )
        right.bar_label(bars, fmt="%d", padding=3)
        right.set(
            ylabel="Recourse cells solved", ylim=(0, 2100), title="(b) Adaptive routing pricing"
        )
        fig.savefig(output / "figure_3.pdf", bbox_inches="tight", metadata={"CreationDate": None})
        fig.savefig(output / "figure_3.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
