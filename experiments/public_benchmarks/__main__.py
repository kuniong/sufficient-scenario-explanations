"""Public network and facility experiments for sufficient scenario explanations."""

import argparse
import json
import os
import shutil
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

DATA = Path(__file__).resolve().parent


def prepare(data, out, folders):
    """Assemble a writable analysis directory independently of the distribution."""
    for folder in folders:
        shutil.copytree(data / folder, out / folder, dirs_exist_ok=True)
    (out / "observations").mkdir(exist_ok=True, parents=True)
    (out / "analysis").mkdir(exist_ok=True, parents=True)


def verify(data):
    import pandas as pd

    from . import all_paths, audit, facility_case, margin_checks, portfolio

    def checksum(path):
        return sha256(path.read_bytes()).hexdigest()

    inputs = sorted((data / "matrices").glob("*.json"))
    for path in inputs:
        spec = json.loads(path.read_text())
        assert checksum(path.with_suffix(".npz")) == spec["dataset_sha256"]
    sources = json.loads((data / "sources/checksums.json").read_text())
    for rec in sources.values():
        raw = data / "sources" / rec["filename"]
        if raw.is_file():
            assert checksum(raw) == rec["sha256"]
    n = portfolio.verify(data, data / "observations")
    with TemporaryDirectory(prefix="sse_public_") as tmp:
        work = Path(tmp)
        prepare(
            data, work, ["sources", "protocols", "models", "matrices", "observations", "analysis"]
        )
        audit.main(work)
        fresh = pd.read_csv(work / "observations/independent_optima.csv")
        pd.testing.assert_frame_equal(
            fresh, pd.read_csv(data / "observations/independent_optima.csv")
        )
        margin_checks.verify(work)
        all_paths.main(work, False)
        for p in ("complete_network.csv",):
            recorded = pd.read_csv(data / "observations" / p)
            reproduced = pd.read_csv(work / "observations" / p)
            fields = [name for name in recorded if not name.endswith("_s")]
            pd.testing.assert_frame_equal(recorded[fields], reproduced[fields])
        case = facility_case.run(data, work / "case")
        for name in ("scenarios", "coverage", "minimality", "witnesses"):
            file = f"facility_case_{name}.csv"
            pd.testing.assert_frame_equal(
                pd.read_csv(work / "case" / file), pd.read_csv(data / "observations" / file)
            )
    print(
        f"Verified {len(inputs)} cost matrices, {len(fresh)} objective pairs, {n} portfolio certificates, "
        f"and {case['tested_thresholds']} facility thresholds."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DATA,
        help="experiment directory containing matrices, models and observations",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    actions = {
        "report": "reproduce Tables 5-7 and 10 and Figure 2",
        "verify": "check costs, optimum proofs and certificates",
        "generate": "generate nominal and disrupted cost matrices",
        "solve": "solve all prespecified directions and both objectives",
        "case": "derive all thresholds and opening witnesses for the capa example",
        "portfolios": "solve the eight bounded-width studies from the recorded eligible cohort",
        "complete-network": "compare all simple Sioux Falls paths with the route menu",
        "margins": "evaluate 256 uniform triples per eligible 100-scenario property",
        "reuse-order": "repeat the forward/reverse order experiment",
        "nominal": "solve original cap41 and cap131 warehouse instances",
    }
    for action, help_text in actions.items():
        cmd = sub.add_parser(action, help=help_text, description=help_text)
        if action != "verify":
            cmd.add_argument("--output", type=Path, required=True)
        if action == "complete-network":
            cmd.add_argument(
                "--download-network",
                action="store_true",
                help="re-enumerate every simple path from pinned upstream Sioux Falls arcs",
            )
        if action == "generate":
            cmd.add_argument(
                "--select",
                choices=[
                    "facility",
                    "network",
                    "cap41",
                    "cap131",
                    "capa",
                    "capb",
                    "SiouxFalls",
                    "Anaheim",
                    "Eastern-Massachusetts",
                    "Chicago-Sketch",
                ],
            )
            cmd.add_argument(
                "--download-networks",
                action="store_true",
                help="rebuild the four nominal route menus from checksum-pinned upstream TNTP inputs",
            )
    opts = parser.parse_args()
    if not __debug__:
        parser.error("Run Python without -O so numerical proof checks are active")
    data = opts.data.resolve()
    action = opts.action
    if action in {"solve", "reuse-order"}:
        # Set before NumPy/HiGHS are imported in the timed separation arms.
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[variable] = "1"
    if action == "verify":
        verify(data)
        return
    out = opts.output.resolve()
    protected = {data, DATA}
    for root in (data, DATA):
        protected.update(
            root / p
            for p in ("matrices", "models", "observations", "analysis", "protocols", "sources")
        )
    if out in protected or any(out.is_relative_to(p) for p in protected if p not in (data, DATA)):
        parser.error("Choose an output directory separate from the input data")
    if action not in ("report", "case", "portfolios", "nominal") and any(
        p.is_relative_to(out) for p in (DATA, data)
    ):
        parser.error("A working directory cannot enclose the input data")
    out.mkdir(parents=True, exist_ok=True)
    if action == "report":
        from .report import write

        write(data, out)
    elif action == "case":
        from .facility_case import run

        print(json.dumps(run(data, out)["evidence_cost_optima"]))
    elif action == "portfolios":
        from .portfolio import run

        run(data, out)
    elif action == "generate":
        from .generation import main as generate

        prepare(data, out, ["sources", "protocols"])
        (out / "models").mkdir(exist_ok=True)
        for p in (data / "models").glob("*_nominal.json"):
            shutil.copyfile(p, out / "models" / p.name)
        generate(out, opts.select, opts.download_networks)
    elif action == "solve":
        from . import audit, solve

        prepare(data, out, ["matrices", "protocols"])
        solve.main(out)
        audit.main(out)
    elif action == "complete-network":
        from .all_paths import main as complete

        prepare(data, out, ["models", "matrices", "sources"])
        complete(out, opts.download_network)
    elif action == "nominal":
        import pandas as pd

        from .nominal import test

        rows = [test(data, "cap41", 1040444.375), test(data, "cap131", 793439.562)]
        pd.DataFrame(rows).to_csv(out / "nominal_facilities.csv", index=False)
    elif action in {"margins", "reuse-order"}:
        prepare(data, out, ["matrices", "observations", "protocols"])
        if action == "margins":
            from . import margin_checks, margins

            margins.run(out)
            margin_checks.verify(out)
        else:
            from .reuse_order import main as orders

            orders(out)


if __name__ == "__main__":
    main()
