"""Generate manuscript tables and the distribution of weighted evidence savings."""

import json

import pandas as pd

from . import facility_case, weighted


def table_six(evidence):
    scenarios = pd.read_csv(evidence / "facility_case_scenarios.csv")
    rivals = pd.read_csv(evidence / "facility_case_coverage.csv").set_index(
        "violating_row", verify_integrity=True
    )
    rows = []
    for r in scenarios[scenarios.pair == "exact"].itertuples():
        rows.append(
            dict(
                panel="evidence",
                scenario=r.scenario_id,
                service_region=r.region,
                affected_local_sites=r.affected_local_sites,
                available_capacities=r.realized_capacity_per_affected_site,
            )
        )
    for row_id in [50, 46]:
        r = rivals.loc[row_id]
        (scenario,) = json.loads(r.exclusion_scenarios_in_C)
        value = int(r[f"g{scenario}"])
        assert value == r.F_exact_C and value > r.tau_zero
        rows.append(
            dict(
                panel="rival",
                scenario=scenario,
                rival_open_sites=r.local_open_sites,
                tau_zero=int(r.tau_zero),
                scenario_cost=value,
            )
        )
    return pd.DataFrame(rows).convert_dtypes()


def table_ten(evidence):
    methods = pd.read_csv(evidence / "methods.csv")
    modes = ["cold", "warm_only", "hybrid", "hybrid_reuse"]
    labels = [
        "Cold exact separation",
        "Add greedy incumbent and bound stop",
        "Add separated candidate screen",
        "Add cross-property reuse",
    ]
    rows = []
    for mode, label in zip(modes, labels):
        arm = methods[methods["mode"] == mode]
        assert len(arm) == 196 and not arm.duplicated(["base_id", "property_id", "objective"]).any()
        assert arm.status.eq("OPTIMAL").all()
        rows.append(
            dict(
                method=label,
                objective_queries=len(arm),
                exact_calls=int(arm.adversary_calls.sum()),
                new_cuts=int(arm.new_cuts.sum()),
                reused_cuts=int(arm.transferred.sum()),
                rows_priced=int(arm.priced_negative_rows.sum()),
            )
        )
    return pd.DataFrame(rows)


def write(data, output):
    output.mkdir(parents=True, exist_ok=True)
    evidence = data / "observations"
    prices = weighted.verified_queries(data)
    rows = []
    for label, group in [
        ("Facility", prices[prices.model == "facility"]),
        ("Network", prices[prices.model == "network"]),
        ("Total", prices),
    ]:
        rows.append(
            dict(
                model=label,
                queries=len(group),
                cardinality_SSE=int(group.minimum_size.sum()),
                cardinality_separated=int(group.minimum_separated_size.sum()),
                effort_SSE=int(group.W_P.sum()),
                effort_separated=int(group.W_sep.sum()),
                strict_effort_savings=int(group.absolute_saving.gt(0).sum()),
            )
        )
    pd.DataFrame(rows).to_csv(output / "table_5.csv", index=False)
    table_six(evidence).to_csv(output / "table_6.csv", index=False)
    frontier = pd.read_csv(evidence / "portfolio_frontiers.csv")
    case = frontier[
        (frontier.base_id == facility_case.BASE) & (frontier.property_id == facility_case.PROPERTY)
    ].sort_values("width")
    assert (
        len(case) == 5
        and case.status.eq("OPTIMAL").all()
        and case.upper_bound.equals(case.lower_bound)
    )
    case[["width", "upper_bound", "W_sep", "is_full_portfolio"]].rename(
        columns={"upper_bound": "minimum_evidence_cost", "W_sep": "minimum_separated_cost"}
    ).to_csv(output / "table_7.csv", index=False)
    table_ten(evidence).to_csv(output / "table_10.csv", index=False)
    weighted.figure(prices, output)
