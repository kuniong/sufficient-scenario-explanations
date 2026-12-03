"""Regression checks for the holdout design and reported denominators."""

import numpy as np
import pandas as pd
import pytest

from .analysis import deletion
from .inputs import DATA, OBSERVATIONS, design, read_matrix, stream_catalog, writable_output
from .report import margin_table, reproduction_table
from .verify import MarginCheck


def test_reversal_on_layout_832000():
    streams = stream_catalog()
    stream = next(streams[streams.seed == 832000].itertuples())
    costs, features = read_matrix(stream)
    good = features[:, 0]
    selected = [94]
    reduced = costs[:, selected].max(axis=1)
    assert (reduced[good].min(), reduced[~good].min()) == (52235, 54699)
    assert MarginCheck(costs, good).strength(selected) == -1344
    assert len(list(design(stream, costs, features))) == 2


def test_table_denominators():
    q = pd.read_csv(OBSERVATIONS / "queries.csv.gz")
    certificates = pd.read_csv(OBSERVATIONS / "certificates.csv.gz")
    initial = certificates[certificates.query_id.isin(q[q.cohort == "initial"].query_id)]
    holdout = q[(q.cohort == "holdout") & (q.status == "ELIGIBLE")]
    table = reproduction_table(initial, holdout)
    assert list(zip(table.initial_successes, table.defeatable)) == [
        (90, 20),
        (87, 0),
        (108, 79),
        (106, 81),
        (1422, 1402),
        (1650, 1437),
    ]
    stats = margin_table(holdout).set_index(["model", "endpoint"]).sort_index()
    published = (
        pd.read_csv(OBSERVATIONS / "margin_correlations.csv")
        .set_index(["model", "endpoint"])
        .sort_index()
    )
    pd.testing.assert_frame_equal(stats[published.columns], published, atol=1e-14, rtol=1e-12)


def test_last_scenario_survives_deletion():
    costs = np.array([[0, 0], [1, 1]])
    assert deletion(costs, np.array([True, False]), [0, 1]) == [1]


def test_protect_distributed_data():
    with pytest.raises(ValueError):
        writable_output(DATA / "matrices")
