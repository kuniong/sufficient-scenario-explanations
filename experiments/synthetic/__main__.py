"""Command-line entry point for the synthetic cohorts."""

import argparse
import json
from pathlib import Path

from .inputs import OBSERVATIONS, writable_output


def main():
    parser = argparse.ArgumentParser(
        description="Synthetic path, location and small-routing experiments"
    )
    subs = parser.add_subparsers(dest="command", required=True)
    for command, help_text in [
        ("verify", "Reprice every archived certificate and replay holdout samples."),
        ("report", "Construct Tables 4 and 8, Figure 1 and supporting data."),
        ("regenerate", "Regenerate models from seeds and verify matrix fingerprints."),
        ("run", "Resolve the enrollment, deletion sets, minima, samples and interventions."),
        ("timing", "Repeat the hardware-dependent exhaustive/canonical timing comparison."),
    ]:
        p = subs.add_parser(command, help=help_text)
        if command in ["run", "regenerate"]:
            p.add_argument("--cohort", choices=["initial", "development", "holdout"])
            p.add_argument("--seed", type=int, help="Limit a dry run to one enrolled seed.")
        if command != "verify":
            p.add_argument("--output", type=Path, required=True, help="Separate output directory.")
        if command in ["verify", "report"]:
            p.add_argument(
                "--observations",
                type=Path,
                default=OBSERVATIONS,
                help="Complete observation directory. Defaults to published measurements.",
            )
        if command in ["verify", "run"]:
            p.add_argument("--matrices", type=Path, help="Optional regenerated matrix directory.")
        if command == "report":
            p.add_argument(
                "--timing-file",
                type=Path,
                help="Use fresh timings in place of the original paired measurements.",
            )
    args = parser.parse_args()
    if args.command == "verify":
        from .verify import verify

        print(json.dumps(verify(args.observations, args.matrices), indent=2))
    elif args.command == "report":
        from .report import report

        report(args.output, args.observations, args.timing_file)
        print(f"Tables, figure and supporting data written to {args.output}.")
    elif args.command == "regenerate":
        from .inputs import regenerate

        print(f"Regenerated {regenerate(args.output, args.cohort, args.seed)} matrix streams.")
    elif args.command == "run":
        from .analysis import run

        print(
            f"Solved {run(args.output, args.cohort, args.seed, args.matrices)} directed query records."
        )
    else:
        import pandas as pd

        from .timing import scaling

        output = writable_output(args.output)
        times = [scaling(m, 94000 + 10 * m + j) for m in [4, 6, 8, 10, 12, 14] for j in range(5)]
        pd.DataFrame(times).to_csv(output / "canonical_timing.csv", index=False)
        print(f"Measured {len(times)} paired matrices.")


if __name__ == "__main__":
    main()
