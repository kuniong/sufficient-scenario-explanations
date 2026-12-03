"""Lightweight reproducibility checks for the fixed inputs and published cohorts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .c101 import verify as c101
from .paths.instances import network_assets
from .report import enrollment, path_table, routing_results
from .routing.instances import geometry, scenario_data


def check_models(root: Path, export=None):
    settings = json.loads((root / "settings/geometry.json").read_text())
    public = json.loads((root / "models/routing/benchmark_coordinates.json").read_text())
    pub = {}
    for name, v in public["instances"].items():
        a = np.asarray(v["rows"])
        assert np.array_equal(a[:, 0], np.arange(101))
        pub[name] = a[1:, 1:3], a[1:, 3], a[0, 1:3]
    if export is not None:
        (export / "routing").mkdir(parents=True, exist_ok=True)
        (export / "paths").mkdir(parents=True, exist_ok=True)
    for c in settings["graphs"]:
        m = c["scenario_count"]
        seed = c["seed"]
        args = {**settings["paths"], "layers": c["layers"], "scenario_counts": [m]}
        spec, arcs = network_assets(args, seed, normalize_geometry=True)
        name = f"pathlarge_{seed}_m{m:03d}"
        assert json.loads(json.dumps(spec)) == json.loads(
            (root / "models/paths" / (name + ".json")).read_text()
        )
        with np.load(root / "models/paths" / (name + ".npz")) as saved:
            assert np.array_equal(arcs, saved["arc_costs"])
        if export is not None:
            (export / "paths" / (name + ".json")).write_text(
                json.dumps(spec, separators=(",", ":")) + "\n", encoding="utf8"
            )
            np.savez_compressed(export / "paths" / (name + ".npz"), arc_costs=arcs)
    n_models = 0
    for name, seed in settings["routing_seeds"].items():
        for n in [20, 100]:
            dist, strip, width, axis, wall, zones, orders, base = geometry(name, n, seed, pub)
            d, t, axes, sides = scenario_data(seed, n, base, zones)
            fields = dict(
                demand=d,
                tolls=t,
                axes=axes,
                sides=sides,
                base_distance=dist,
                strip_right=strip,
                strip_width=width,
                strip_axis=axis,
                strip_is_wall=wall,
                zones=zones,
                orders=orders,
            )
            filename = f"route_{name}_{n}_model.npz"
            with np.load(root / "models/routing" / filename) as ref:
                assert set(fields) == set(ref.files)
                for k, v in fields.items():
                    assert np.array_equal(v, ref[k]), (filename, k)
            if export is not None:
                np.savez_compressed(export / "routing" / filename, **fields)
            n_models += 1
    return dict(paths=len(settings["graphs"]), routing=n_models)


def verify(root: Path):
    checks = json.loads((root / "checksums.json").read_text())
    for member, h in checks.items():
        assert hashlib.sha256((root / member).read_bytes()).hexdigest() == h, member
    models = check_models(root)
    table = path_table(root)
    counts = {a: int((table[a + "_status"] == "OPTIMAL").sum()) for a in ["cold", "warm", "hybrid"]}
    assert counts == {"cold": 4, "warm": 4, "hybrid": 6}
    assert (table.sse_minimum < table.separated_minimum).sum() == 4
    proofs = pd.read_csv(root / "records/paths/independent_audit.csv")
    assert len(proofs) == 22 and (proofs.status == "PASS").all()
    for row in proofs.itertuples():
        if row.solver_status != "INELIGIBLE":
            assert row.gamma_lower > 0 and row.reproduced_master_lb >= row.recorded_lb
            if row.solver_status == "OPTIMAL":
                assert row.recorded_lb == row.verified_ub
    runs, phases, truth = routing_results(root)
    census = enrollment(root, phases, truth)
    calls = {k: int(v) for k, v in runs.groupby("arm").calls.sum().items()}
    assert calls == {"ADAPTIVE": 79, "EAGER": 1800, "FIXED": 1290}
    answers = truth.actual_minimum.value_counts().to_dict()
    assert answers == {1: 13, 2: 2} and truth.actual_minimum.isna().sum() == 5
    for phase, counts_by_arm in [
        (
            "hard",
            {
                "ADAPTIVE": {"INELIGIBLE": 2, "UNKNOWN_SIGN": 18},
                "FIXED": {"INELIGIBLE": 1, "UNKNOWN_SIGN": 19},
            },
        ),
        (
            "escalation",
            {
                "ADAPTIVE": {"OPTIMAL": 4, "INELIGIBLE": 2, "UNKNOWN_SIGN": 4},
                "FIXED": {"INELIGIBLE": 1, "UNKNOWN_SIGN": 9},
            },
        ),
    ]:
        p = phases[phase]
        for a, expected in counts_by_arm.items():
            assert p.loc[p.arm == a, "status"].value_counts().to_dict() == expected
    for phase in ["reference", "hard", "escalation"]:
        audit = json.loads((root / "records/routing" / (phase + "_audit.json")).read_text())
        assert audit["status"] == "PASS"
    assert np.array_equal(
        census[["directed", "eligible", "ineligible", "unknown"]].to_numpy(),
        [[8, 7, 1, 0], [20, 15, 5, 0], [20, 4, 2, 14]],
    )
    return dict(
        status="PASS",
        checked_files=len(checks),
        regenerated_inputs=models,
        path_minima=counts,
        routing_exact_calls=calls,
        enrollment=census.to_dict("records"),
        c101=c101(root),
    )
