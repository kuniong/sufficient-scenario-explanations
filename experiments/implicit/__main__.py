"""Reproduce the implicit-path and depot-routing experiments, tables and audits."""

import argparse
import gzip
import json
import shutil
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .report import write_report

ROOT = Path(__file__).resolve().parent


def destination(path, empty=False):
    target = path.expanduser().resolve()
    if target.is_relative_to(ROOT) or ROOT.is_relative_to(target):
        raise ValueError("Choose a separate output folder outside the packaged experiment.")
    if empty and target.exists() and any(target.iterdir()):
        raise ValueError(f"Fresh runs require an empty output folder: {target}")
    target.mkdir(parents=True, exist_ok=True)
    return target


def workspace(target, include_records):
    for group in ["models", "settings"]:
        shutil.copytree(ROOT / group, target / group)
    if include_records:
        shutil.copytree(
            ROOT / "records",
            target / "records",
            ignore=shutil.ignore_patterns(
                "*_audit.csv", "*_audit.json", "escalation_cp_sat_checks.csv"
            ),
        )
    else:
        for group in ["paths", "routing"]:
            (target / "records" / group).mkdir(parents=True, exist_ok=True)


def run_audits(stage, output):
    from . import c101
    from .paths import audit as path_audit
    from .routing import audit as routing_audit
    from .routing import elementary_audit

    with (
        TemporaryDirectory() if output is None else nullcontext(destination(output, empty=True))
    ) as folder:
        work = Path(folder)
        workspace(work, True)
        if stage in ["paths", "all"]:
            path_audit.run(work)
            results = pd.read_csv(work / "records/paths/independent_audit.csv")
            assert len(results) == 22 and (results.status == "PASS").all()
        for p in ["reference", "hard"]:
            if stage in [p, "all"]:
                summary = routing_audit.audit(work, p, quick=False)
                if p == "reference":
                    assert (
                        summary["independent_cp_sat_optima"] == 1500
                        and summary["agreements_with_fully_exact_matrix"] == 60
                    )
                else:
                    assert (
                        summary["independent_qroute_dual_proofs"] == 229
                        and summary["independently_verified_terminal_queries"] == 40
                    )
        if stage in ["elementary", "all"]:
            elementary_audit.verify(work, quick=False)
            summary = json.loads((work / "records/routing/escalation_audit.json").read_text())
            assert (
                summary["resolved_verified_independently_with_integer_bounds"] == 7
                and summary["complete_catalog_call_records"] == 154
            )
        if stage in ["c101", "all"]:
            checked = c101.verify(work)
            (work / "records/c101/replay.json").write_text(
                json.dumps(checked, indent=2), encoding="utf8"
            )
        print(f"{stage} audit passed")


def rerun_path(args, target):
    from .paths.separated import solve as solve_separated
    from .paths.separation import solve
    from .paths.warm import run_one

    settings_path = target / "settings/paths.json"
    settings = json.loads(settings_path.read_text())
    settings["per_query_method_seconds"] = args.seconds
    settings["per_milp_max_seconds"] = min(args.seconds, args.milp_seconds)
    settings_path.write_text(json.dumps(settings, indent=2), encoding="utf8")
    methods = [args.method] if args.method != "all" else ["cold", "warm", "hybrid", "separated"]
    graphs = [args.graph] if args.graph is not None else settings["seeds"]
    directions = {"include": [0], "exclude": [1], "both": [0, 1]}[args.direction]
    separate = []
    witnesses = []
    for seed in graphs:
        for j in directions:
            for policy in methods:
                if policy == "warm":
                    if [seed, j] in settings["warm_queries"]:
                        run_one(target, seed, j)
                    elif len(methods) == 1 and len(graphs) == 1 and len(directions) == 1:
                        raise ValueError("This control was outside the warm classical ablation.")
                elif policy == "separated":
                    row, witness = solve_separated(target, seed, j, settings["directions"])
                    separate.append(row)
                    witnesses.append(witness)
                else:
                    solve(target, seed, j, {"cold": "NESTED_LONG", "hybrid": "HYBRID"}[policy])
    if separate:
        folder = target / "records/paths"
        pd.DataFrame(separate).to_csv(folder / "minimum_separated.csv", index=False)
        with gzip.open(folder / "minimum_separated_proofs.jsonl.gz", "wt", encoding="utf8") as f:
            for w in witnesses:
                f.write(json.dumps(w) + "\n")


def rerun_routing(args, target):
    if args.stage == "elementary":
        from .routing.elementary import run

        if args.source or args.customers or args.scenarios:
            raise ValueError(
                "Elementary escalation uses the configurations in its preceding walk run."
            )
        origin = (args.walk_run.resolve() if args.walk_run else ROOT) / "records/routing"
        for name in ["hard_runs.csv", "hard_calls.jsonl.gz"]:
            shutil.copy2(origin / name, target / "records/routing" / name)
        for p in origin.glob("*_n20_q80_m100_initial.npz"):
            shutil.copy2(p, target / "records/routing" / p.name)
        print("Starting from these preceding walk-refinement records:", origin)
        run(target)
    else:
        from .routing.policies import experiment

        if args.walk_run is not None:
            raise ValueError("--walk-run applies to the elementary stage.")
        if args.stage == "reference" and args.customers not in [None, 20]:
            raise ValueError("The exact reference uses 20 customers.")
        if args.stage == "hard" and args.scenarios not in [None, 100]:
            raise ValueError("The hard cohort uses 100 scenarios.")
        experiment(target, args.stage, args.source, args.customers, args.scenarios)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser(
        "verify",
        help="Check hashes, regenerate input arrays, verify reported counts and the C101 bounds.",
    )
    report = sub.add_parser(
        "report", help="Write manuscript Table 9 and Figure 3 from recorded observations."
    )
    report.add_argument("--output", required=True, type=Path)
    gen = sub.add_parser(
        "models",
        help="Regenerate scenario models from the original geometry inputs and fixed seeds.",
    )
    gen.add_argument("--output", type=Path, required=True)
    audit = sub.add_parser(
        "audit",
        help="Independently verify the frozen proofs, routing bounds, or sampled CP-SAT cross-checks.",
    )
    audit.add_argument("stage", choices=["paths", "reference", "hard", "elementary", "c101", "all"])
    audit.add_argument(
        "--output",
        type=Path,
        help="Save verification work in a new directory. Default uses temporary storage.",
    )
    sub.add_parser(
        "c101", help="Print the verified equal-margin case with its defeating completion bounds."
    )
    rerun = sub.add_parser(
        "rerun", help="Perform fresh optimization on raw inputs, writing separate records."
    )
    models = rerun.add_subparsers(dest="model", required=True)
    case = models.add_parser(
        "c101",
        help="Reprice the capacity-40, 100-customer example under its original prefix budgets.",
    )
    case.add_argument("--output", type=Path, required=True)
    paths = models.add_parser(
        "paths",
        help="Run nested, warm classical, hybrid and/or minimum-separated path optimization.",
    )
    paths.add_argument("--output", type=Path, required=True)
    paths.add_argument(
        "--method", choices=["cold", "warm", "hybrid", "separated", "all"], required=True
    )
    paths.add_argument("--graph", type=int, choices=range(42601, 42605))
    paths.add_argument("--direction", choices=["include", "exclude", "both"], default="both")
    paths.add_argument(
        "--seconds", type=float, default=120, help="Per query wall limit in seconds."
    )
    paths.add_argument(
        "--milp-seconds",
        type=float,
        default=120,
        help="Maximum per internal MILP, also limited by the remaining query budget.",
    )
    routing = models.add_parser(
        "routing", help="Run independent depot-pricing policies on capacity 40 or capacity 80."
    )
    routing.add_argument("--stage", choices=["reference", "hard", "elementary"], required=True)
    routing.add_argument("--source", choices=["R101", "C101", "syn73101", "syn73102", "syn73103"])
    routing.add_argument("--customers", type=int, choices=[20, 100])
    routing.add_argument("--scenarios", type=int, choices=[20, 100])
    routing.add_argument(
        "--walk-run",
        type=Path,
        help="Fresh preceding hard run. By default elementary escalation continues the frozen walk run.",
    )
    routing.add_argument("--output", type=Path, required=True)
    return p


def main():
    args = parser().parse_args()
    if not __debug__:
        raise RuntimeError(
            "This experiment uses assertion-based validation. Run Python without -O."
        )
    if args.action == "verify":
        from .verification import verify

        print(json.dumps(verify(ROOT), indent=2))
    elif args.action == "report":
        write_report(ROOT, destination(args.output))
    elif args.action == "models":
        from .verification import check_models

        print(check_models(ROOT, destination(args.output, empty=True)))
    elif args.action == "c101":
        from .c101 import verify

        print(json.dumps(verify(ROOT), indent=2))
    elif args.action == "audit":
        run_audits(args.stage, args.output)
    else:
        if args.model == "paths" and (args.seconds <= 0 or args.milp_seconds <= 0):
            raise ValueError("Both solve limits must be positive.")
        target = destination(args.output, empty=True)
        workspace(target, False)
        if args.model == "c101":
            from .c101 import rerun

            rerun(target)
        elif args.model == "paths":
            rerun_path(args, target)
        else:
            rerun_routing(args, target)


if __name__ == "__main__":
    main()
