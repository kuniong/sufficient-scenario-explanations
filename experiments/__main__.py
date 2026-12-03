"""Regenerate the paper's numerical exhibits or verify the underlying study records."""

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

STUDIES = ("synthetic", "public_benchmarks", "implicit")
HERE = Path(__file__).resolve().parent


def run_study(study, *args):
    print(f"{study.replace('_', ' ')}: {' '.join(map(str, args[:1]))}", flush=True)
    subprocess.run([sys.executable, "-m", f"experiments.{study}", *map(str, args)], check=True)


def enrollment(reports):
    """Combine signed query counts before filtering to positive full-model margins."""
    syn = pd.read_csv(reports / "synthetic/enrollment.csv")
    public = pd.read_csv(HERE / "public_benchmarks/observations/queries.csv")
    implicit = pd.read_csv(reports / "implicit/enrollment.csv")
    rows = []
    for prefix, name in [("initial", "Initial synthetic"), ("holdout", "Synthetic holdout")]:
        cohort = syn[syn.cohort.str.lower() == prefix]
        if cohort.empty:
            raise ValueError(f"No synthetic enrollment records for {prefix}.")
        rows.append(
            (name, int(cohort.signed_queries.sum()), int(cohort.eligible_queries.sum()), 0, None)
        )
    rows.append(
        ("Public-derived menus", len(public), int(public.status.eq("ELIGIBLE").sum()), 0, None)
    )
    rows.extend(
        (
            r.cohort,
            int(r.directed),
            int(r.eligible),
            int(r.unknown),
            int(r.primary) if r.cohort == "Implicit paths" else None,
        )
        for r in implicit.itertuples()
    )
    table = pd.DataFrame(
        rows,
        columns=[
            "cohort",
            "directed_queries",
            "known_eligible",
            "unknown_sign",
            "targeted_path_queries",
        ],
    ).astype({"targeted_path_queries": "Int64"})
    design = {
        "Initial synthetic": "40 path, 40 uncapacitated facility and 10 small routing instances; 8 or 20 scenarios; direction chosen after checking eligibility.",
        "Synthetic holdout": "100 path graphs and 100 capacitated facility layouts; 100 scenarios; two fixed directions per geometry.",
        "Public-derived menus": "Four road and four warehouse sources; 40 matrices; three streams per source, with 100-, 200- and 500-scenario prefixes on the first stream.",
        "Implicit paths": "Four staged graphs with 16 or 24 binary stages; 100 or 500 scenarios; six previously unresolved eligible directions in the primary comparison.",
        "Routing reference": "Five geometries; 20 customers, capacity 40; 20 and 100 scenarios; two fixed directions.",
        "Routing hard": "Same five geometries; 20 and 100 customers, capacity 80; 100 scenarios; two fixed directions.",
    }
    table.insert(1, "design", [design[cohort] for cohort in table.cohort])
    return table


def reproduce(destination):
    destination = destination.resolve()
    if destination.is_relative_to(HERE) or destination == HERE.parent:
        raise ValueError("Choose an output folder separate from the study inputs.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sse-exhibits-", dir=destination.parent) as temp:
        stages = Path(temp)
        for name in STUDIES:
            local = stages / name
            local.mkdir()
            run_study(name, "report", "--output", local)
        enrollment(stages).to_csv(stages / "table_3.csv", index=False)
        outputs = {"table_3.csv": stages / "table_3.csv"}
        for tag, numbers, figure in [
            ("synthetic", [4, 8], 1),
            ("public_benchmarks", [5, 6, 7, 10], 2),
            ("implicit", [9], 3),
        ]:
            filenames = [f"table_{i}.csv" for i in numbers] + [
                f"figure_{figure}.{ext}" for ext in ("pdf", "png")
            ]
            for file in filenames:
                source = stages / tag / file
                if not source.is_file() or not source.stat().st_size:
                    raise FileNotFoundError(f"The {tag} report did not produce {file}.")
                outputs[file] = source
        destination.mkdir(exist_ok=True)
        for name, source in outputs.items():
            shutil.copyfile(source, destination / name)
    print(f"Wrote Tables 3-10 and Figures 1-3 to {destination}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser(
        "reproduce", help="Render tables and figures from the recorded experiments."
    )
    report.add_argument("--output", type=Path, default=Path("build/paper"), metavar="DIR")
    verify = commands.add_parser("verify", help="Check recorded evidence and solver certificates.")
    verify.add_argument(
        "--study", choices=STUDIES, help="Check one study. The default checks all three."
    )
    args = parser.parse_args()
    if args.command == "reproduce":
        reproduce(args.output)
    else:
        for study in (args.study,) if args.study else STUDIES:
            run_study(study, "verify")


if __name__ == "__main__":
    main()
