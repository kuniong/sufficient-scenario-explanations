"""Check both triple failure indicators by direct replay and independent bad-threshold rows."""

import gzip
import json
from collections import Counter

import numpy as np
import pandas as pd

from .audit import bits, cols, exclusion


def verify(root):
    out = root / "analysis"
    groups = {}
    with gzip.open(out / "margin_triples.jsonl.gz", "rt", encoding="utf8") as inp:
        for line in inp:
            row = json.loads(line)
            groups.setdefault((row["base_id"], row["property_id"]), []).append(row)
    reported = pd.read_csv(out / "margin_query_rates.csv").set_index(["base_id", "property_id"])
    assert len(groups) == len(reported)
    total = Counter()
    for (base, pid), trials in groups.items():
        path = root / "matrices" / base
        with np.load(path.with_suffix(".npz")) as data:
            A, G = data["costs"], data["properties"]
        ids = json.loads(path.with_suffix(".json").read_text())["property_ids"]
        good = G[:, ids.index(pid)]
        bad_rows = exclusion(A, good, 0)
        counts = Counter()
        for t in trials:
            C = t["C"]
            U = int(t["worst_U"], 16)
            c = bits(C)
            assert len(set(C)) == 3 and U & c == c

            def gap(S):
                robust = A[:, S].max(axis=1)
                return int(robust[~good].min()) - int(robust[good].min())

            assert gap(C) == t["delta"] and gap(cols(U)) == t["gamma"]
            fails = any(c & r == 0 for r in bad_rows)
            assert fails == (t["gamma"] <= 0)
            counts["draws"] += 1
            counts["initial_failures"] += int(t["delta"] <= 0)
            counts["defeated_after_success"] += int(t["delta"] > 0 and fails)
        for name, value in counts.items():
            assert int(reported.loc[(base, pid), name]) == value
        total.update(counts)
    audit = dict(status="PASS", query_rates=len(groups), **total)
    (out / "margin_audit.json").write_text(json.dumps(audit, indent=2))
    print(audit)
