"""Independent quadratic stage formulation, reverse path proof and exact cut-cover audit."""

import gzip
import itertools
import json
import warnings
from functools import lru_cache
from time import perf_counter

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from .separation import model as model_from_disk


def raw_arcs(L, labels, code):
    bits = [int(code) >> (L - 1 - i) & 1 for i in range(L)]
    names = [f"enter_{bits[0]}"]
    for i, b in enumerate(bits):
        names.append(f"segment_{i}_{b}")
        names.append(f"link_{i}_{b}_{bits[i + 1]}" if i + 1 < L else f"exit_{b}")
    return [labels[k] for k in names]


class CheckModel:
    def __init__(self, sp, j):
        self.raw = sp["arc_costs"]
        self.L = L = (len(sp["nodes"]) - 2) // 4
        self.labels = {label: k for k, label in enumerate(sp["arc_labels"])}
        self.m = self.raw.shape[1]
        self.j = j
        self.stage = 0 if j == 0 else L // 2
        self.base = self.cost(0)
        e = [1 << (L - 1 - i) for i in range(L)]
        self.lin = np.array([self.cost(bit) - self.base for bit in e])
        self.quad = np.array(
            [
                self.cost(e[i] + e[i + 1]) - self.base - self.lin[i] - self.lin[i + 1]
                for i in range(L - 1)
            ]
        )
        self.F = np.vstack([self.lin, self.quad]).astype(float)
        self.memo = {}
        # Reversed traversal charges edge (i,i+1) with its earlier endpoint.
        self.rev = np.empty((L, 2, 2, self.m), np.int32)
        for k in range(L):
            i = L - k - 1
            for nxt, b in itertools.product([0, 1], repeat=2):
                ar = [f"segment_{i}_{b}", f"exit_{b}" if k == 0 else f"link_{i}_{b}_{nxt}"]
                if i == 0:
                    ar.append(f"enter_{b}")
                self.rev[k, nxt, b] = self.raw[[self.labels[v] for v in ar]].sum(axis=0)
        self.bound = np.zeros((L + 1, 2, self.m), np.int32)
        for k in range(L - 1, -1, -1):
            for b in range(2):
                options = [1] if (L - k - 1) == self.stage else [0, 1]
                self.bound[k, b] = np.min(
                    [self.rev[k, b, v] + self.bound[k + 1, v] for v in options], axis=0
                )

    def cost(self, code):
        return self.raw[raw_arcs(self.L, self.labels, code)].sum(axis=0).astype(np.int64)

    def sign(self, code):
        return (int(code) >> (self.L - self.stage - 1)) & 1

    def solve(self, U, undesirable):
        ds = tuple(sorted(U))
        key = (ds, undesirable)
        if key in self.memo:
            return self.memo[key]
        L = self.L
        n = 2 * L
        eq = []
        rhs = []
        for i in range(L - 1):
            for v in (i, i + 1):
                a = np.zeros(n)
                a[v] = -1
                a[L + i] = 1
                eq.append(a)
                rhs.append(0.0)
            a = np.zeros(n)
            a[i] = a[i + 1] = 1
            a[L + i] = -1
            eq.append(a)
            rhs.append(1.0)
        s = np.array(ds, dtype=int)
        mat = np.vstack([eq, np.column_stack([self.F[:, s].T, -np.ones(len(s))])])
        upper = np.r_[rhs, -self.base[s]]
        lo = np.zeros(n)
        hi = np.ones(n)
        hi[-1] = np.inf
        lo[self.stage] = hi[self.stage] = undesirable
        obj = np.zeros(n)
        obj[-1] = 1
        integral = np.zeros(n)
        integral[:L] = 1
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
            res = milp(
                obj,
                integrality=integral,
                bounds=Bounds(lo, hi),
                constraints=LinearConstraint(csc_matrix(mat), -np.inf, upper),
                options={"time_limit": 90, "threads": 1, "mip_rel_gap": 0.0},
            )
        assert res.status == 0, (res.message, len(ds))
        bits = np.rint(res.x[:L]).astype(int)
        assert np.max(abs(res.x[:L] - bits)) < 1e-5
        code = sum(int(v) << (L - 1 - i) for i, v in enumerate(bits))
        v = int(self.cost(code)[s].max())
        assert (
            self.sign(code) == undesirable
            and abs(v - res.fun) < 1e-5
            and res.mip_dual_bound > v - 1 + 1e-5
        )
        self.memo[key] = (v, code)
        return v, code


@njit
def reverse_witness(rev, bound, stage, C, B, ys, orders):
    """For each feasible negative path, test overlap of intervals [lower_s,y_s].

    A common witness threshold must belong to the union of a path's intervals
    for every feasible desirable y. Reverse subtrees with empty intersection
    above the selected-set lower bound can be omitted.
    """
    L = rev.shape[0]
    m = rev.shape[-1]
    values = np.zeros((L + 1, m), np.int32)
    branches = np.zeros(L + 1, np.int32)
    lanes = np.zeros(L + 1, np.int32)
    costs = np.empty(m, np.int32)
    depth = 0
    nodes = 0
    while depth >= 0:
        if branches[depth] == 2:
            depth -= 1
            continue
        b = branches[depth]
        branches[depth] += 1
        if L - depth - 1 == stage and b != 1:
            continue
        nodes += 1
        tmin = 0
        prev = lanes[depth]
        for s in C:
            tmin = max(tmin, values[depth, s] + rev[depth, prev, b, s] + bound[depth + 1, b, s])
        if tmin > B:
            continue
        for s in range(m):
            values[depth + 1, s] = values[depth, s] + rev[depth, prev, b, s]
            costs[s] = values[depth + 1, s] + bound[depth + 1, b, s]
        H = B
        while H >= tmin:
            last = H
            for i in range(len(ys)):
                top = -1
                for rank in range(m):
                    s = orders[i, rank]
                    u = min(H, ys[i, s])
                    if u < tmin:
                        break
                    if costs[s] <= u:
                        top = u
                        break
                H = top
                if H < tmin:
                    break
            if last == H:
                break
        if H < tmin:
            continue
        lanes[depth + 1] = b
        if depth + 1 == L:
            code = 0
            for j in range(L):
                code += lanes[j + 1] << j
            return code, H, nodes
        depth += 1
        branches[depth] = 0
    return -1, 0, nodes


def independent_cover(masks):
    masks = list(map(int, masks))

    @lru_cache(None)
    def can(rows, left):
        if not rows:
            return True
        if left == 0:
            return False
        row = min(rows, key=int.bit_count)
        while row:
            bit = row & -row
            row ^= bit
            if can(tuple(v for v in rows if not (v & bit)), left - 1):
                return True
        return False

    for k in range(1, 8):
        if can(tuple(sorted(set(masks))), k):
            return k
    raise ValueError("unexpected audit cover depth")


def upper(model, C, B, known):
    v, neg = model.solve(C, 1)
    if v > B:
        return "separated", 0, 0
    pool = set(known) | {model.solve(C, 0)[1], model.solve(range(model.m), 0)[1]}
    total = 0
    new = 0
    while True:
        vec = np.asarray([model.cost(c) for c in sorted(pool)], np.int32)
        assert all(model.sign(c) == 0 for c in pool)
        order = np.ascontiguousarray(np.argsort(-vec, axis=1, kind="stable"), dtype=np.int32)
        code, t, n = reverse_witness(
            model.rev, model.bound, model.stage, np.array(C), B, vec, order
        )
        total += n
        if code == -1:
            return "reversed-corridor interval exclusion", total, new
        U = np.flatnonzero(model.cost(code) <= t).tolist()
        assert set(C) <= set(U)
        val, y = model.solve(U, 0)
        assert val < t and y not in pool, (
            "adversarial completion of a returned set",
            C,
            U,
            code,
            t,
            val,
        )
        pool.add(y)
        new += 1


def run(root):
    out = root / "records/paths"
    reports = []
    for seed in range(42601, 42605):
        iid, sp = model_from_disk(root, seed)
        for j in (0, 1):
            chk = CheckModel(sp, j)
            S = list(range(chk.m))
            vp, _ = chk.solve(S, 0)
            vn, _ = chk.solve(S, 1)
            # Certify the hybrid proof first; its pool can seed checks of a
            # different optimum returned by the classical algorithm.
            known = set()
            for method in ("HYBRID", "NESTED_LONG", "WARM_CLASSICAL"):
                f = out / f"{seed}_{j}_{method}.json"
                if not f.exists():
                    continue
                t0 = perf_counter()
                r = json.loads(f.read_text())
                assert (vp, vn) == (r["vplus"], r["vminus"])
                ev = [
                    json.loads(line)
                    for line in gzip.open(f.with_name(f.stem + "_trace.jsonl.gz"), "rt")
                ]
                masks = []
                for e in ev:
                    if e["event"] == "prefix_exhausted":
                        known.update(e["pool_codes"])
                    if e["event"] == "desirable_refinement":
                        # Arc IDs are taken from the recorded primal path.
                        ar = set(e["y"])
                        code = sum(
                            (chk.labels[f"segment_{i}_1"] in ar) << (chk.L - 1 - i)
                            for i in range(chk.L)
                        )
                        known.add(code)
                    if method == "HYBRID" and e["event"] == "bound_evidence":
                        for item in e["retained"]:
                            t = item["t"]
                            K = item["K"]
                            code = item["negative_code"]
                            m = int(item["mask"], 16)
                            assert chk.sign(code) == 1
                            x = chk.cost(code)
                            actual = sum(1 << int(s) for s in np.flatnonzero(x > t))
                            assert actual == m and int(x[K].max()) <= t and chk.solve(K, 0)[0] >= t
                            masks.append(m)
                    if (
                        method in ("NESTED_LONG", "WARM_CLASSICAL")
                        and e["event"] == "bad_completion"
                    ):
                        U = e["U"]
                        t = e["t"]
                        assert chk.solve(U, 0)[0] >= t
                        path = e["x"]
                        code = sum(
                            (chk.labels[f"segment_{i}_1"] in path) << (chk.L - 1 - i)
                            for i in range(chk.L)
                        )
                        assert chk.sign(code) == 1 and int(chk.cost(code)[U].max()) <= t
                        mask = sum(1 << int(s) for s in set(S) - set(U))
                        assert mask
                        masks.append(mask)
                proof = "ineligible"
                tested = 0
                new = 0
                cover = None
                cp = cn = gamma_lo = gamma_hi = None
                if vn > vp:
                    cover = independent_cover(masks)
                    assert r["lb"] <= cover <= r["ub"]
                    proof, tested, new = upper(chk, r["C"], vp, known)
                    cp = chk.solve(r["C"], 0)[0]
                    cn = chk.solve(r["C"], 1)[0]
                    gamma_lo = max(1, cn - vp)
                    gamma_hi = min(cn - cp, vn - vp)
                    assert gamma_lo <= gamma_hi
                    if r["status"] == "OPTIMAL":
                        assert cover == r["ub"]
                reports.append(
                    dict(
                        base_id=iid,
                        j=j,
                        method=method,
                        vplus=vp,
                        vminus=vn,
                        status="PASS",
                        solver_status=r["status"],
                        reproduced_master_lb=cover,
                        recorded_lb=r["lb"],
                        verified_ub=r["ub"],
                        cuts=len(masks),
                        vplus_C=cp,
                        vminus_C=cn,
                        L_sep=None if cn is None else cn - vp,
                        gamma_lower=gamma_lo,
                        gamma_upper=gamma_hi,
                        incumbent_proof=proof,
                        reverse_nodes=tested,
                        additional_desirable_witnesses=new,
                        incremental_audit_s=perf_counter() - t0,
                    )
                )
                pd.DataFrame(reports).to_csv(out / "independent_audit.csv", index=False)
                print(seed, j, method, proof, cover, r["ub"], flush=True)
    if (out / "minimum_separated.csv").exists():
        sr = pd.read_csv(out / "minimum_separated.csv")
        checked = []
        for line in gzip.open(out / "minimum_separated_proofs.jsonl.gz", "rt"):
            p = json.loads(line)
            j = p["j"]
            entry = sr[(sr.base_id == p["base_id"]) & (sr.j == j)].iloc[0]
            _, sp = model_from_disk(root, int(entry.seed))
            cm = CheckModel(sp, j)
            B, _ = cm.solve(range(cm.m), 0)
            vn, _ = cm.solve(range(cm.m), 1)
            assert B == entry.vplus and vn == entry.vminus
            rows = []
            if entry.status == "INELIGIBLE":
                assert vn <= B
            else:
                assert vn > B
                for row in p["retained_rows"]:
                    x = row["negative_code"]
                    mask = int(row["mask"], 16)
                    assert (
                        cm.sign(x) == 1
                        and sum(1 << int(s) for s in np.flatnonzero(cm.cost(x) > B)) == mask
                    )
                    rows.append(mask)
                lb = independent_cover(rows)
                assert lb >= entry.lb and cm.solve(json.loads(entry.C), 1)[0] > B
                if entry.status == "OPTIMAL":
                    assert lb == entry.ub
            checked.append(
                dict(
                    base_id=entry.base_id,
                    property_id=entry.property_id,
                    status="PASS",
                    separated_rows=len(rows),
                )
            )
        pd.DataFrame(checked).to_csv(out / "minimum_separated_audit.csv", index=False)
