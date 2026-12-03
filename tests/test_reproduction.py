"""Exercise the paper reproduction command and check the reported experimental units."""

import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_reproduce_manuscript(tmp_path):
    output = tmp_path / "paper"
    subprocess.run(
        [sys.executable, "-m", "experiments", "reproduce", "--output", str(output)],
        cwd=ROOT,
        check=True,
    )
    assert {p.name for p in output.iterdir()} == {p.name for p in (ROOT / "paper").iterdir()}
    for number in range(3, 11):
        filename = f"table_{number}.csv"
        pd.testing.assert_frame_equal(
            pd.read_csv(output / filename),
            pd.read_csv(ROOT / "paper" / filename),
            check_exact=False,
            atol=1e-9,
            rtol=1e-9,
        )

    cohorts = pd.read_csv(output / "table_3.csv").set_index("cohort")
    assert cohorts.directed_queries.tolist() == [90, 400, 240, 8, 20, 20]
    assert cohorts.known_eligible.tolist() == [90, 214, 98, 7, 15, 4]
    assert cohorts.at["Implicit paths", "targeted_path_queries"] == 6
    assert cohorts.at["Routing hard", "unknown_sign"] == 14
    reversal = pd.read_csv(output / "table_4.csv")
    assert reversal.defeatable.tolist() == [20, 0, 79, 81, 1402, 1437, 0]
    paths = pd.read_csv(output / "table_9.csv")
    assert paths.sse_minimum.tolist() == [1, 2, 3, 3, 2, 2]
    assert [paths[f"{arm}_status"].eq("OPTIMAL").sum() for arm in ("cold", "warm", "hybrid")] == [
        4,
        4,
        6,
    ]
    for number in range(1, 4):
        assert (output / f"figure_{number}.pdf").read_bytes().startswith(b"%PDF-")
        assert (output / f"figure_{number}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
