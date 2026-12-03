"""Separated incumbents, proof-supported removal cuts, then exact prefix separation."""

from itertools import combinations
from time import perf_counter

import numpy as np

from .flow import Unresolved
from .pruning import LaneDAG, find_leaf
from .separation import common


def ids(mask):
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out


class Hierarchy:
    def __init__(self, run, a, d, B):
        self.run, self.a, self.d, self.B = run, a, d, B
        self.dag = LaneDAG(run, a, d)
        self.cuts = {}
        self.supports = []
        self.known_y = {}
        self.seen_codes = set()
        self.dfs_nodes = 0
        self.pool_version = 0
        self.arr_version = -1

    def timecheck(self):
        if perf_counter() - self.run.start >= self.run.cfg["per_case_limit_s"]:
            raise Unresolved("query wall limit")

    def add_y(self, x):
        code = self.dag.code(x)
        if code not in self.known_y:
            y = x @ self.run.costs
            self.known_y[code] = y.astype(np.int32)
            self.pool_version += 1

    def arrays(self):
        if self.arr_version != self.pool_version:
            self.ys = np.ascontiguousarray(list(self.known_y.values()), dtype=np.int32)
            self.orders = np.ascontiguousarray(
                np.argsort(-self.ys, axis=1, kind="stable"), dtype=np.int32
            )
            self.arr_version = self.pool_version
        return self.ys, self.orders

    def support(self, D, t):
        D = tuple(sorted(D))
        if not any(D == old for _, old in self.supports):
            self.supports.append((int(t), D))
            self.supports.sort(key=lambda x: -x[0])
            self.run.record("desirable_support", K=list(D), support_lb=int(t))

    def grow_support(self, start):
        K = [int(start)]
        while True:
            p = self.run.restricted(self.a, self.d, K)
            self.add_y(p[2])
            self.support(K, p[0])
            if p[0] >= self.B:
                return
            s = int(p[1].argmax())
            assert s not in K
            K.append(s)

    def insert(self, mask, t, code, K):
        if not mask:
            raise ValueError("empty removal cut")
        if any(v & mask == v for v in self.cuts):
            return
        for v in [v for v in self.cuts if v & mask == mask]:
            del self.cuts[v]
        self.cuts[mask] = dict(
            mask=hex(mask), t=int(t), negative_code=int(code), K=list(map(int, K))
        )

    def emit_fixed(self, vec, code, t, K):
        mask = int.from_bytes(np.packbits(vec > t, bitorder="little").tobytes(), "little")
        self.insert(mask, t, code, K)
        return mask

    def bank(self, seeds, radius):
        """Valid cuts for negative witnesses close in lane choices to queried paths."""
        L = self.dag.L
        positions = [1 << (L - 1 - j) for j in range(L) if j != self.dag.fixed_stage]
        deltas = [0, *positions]
        if radius >= 2:
            deltas += [u ^ v for u, v in combinations(positions, 2)]
        cand = sorted({s ^ flip for s in seeds for flip in deltas} - self.seen_codes)
        self.seen_codes.update(cand)
        if not cand:
            return
        for start in range(0, len(cand), 192):
            self.timecheck()
            codes = np.array(cand[start : start + 192], dtype=np.int64)
            cost = self.dag.costs(codes)
            assigned = np.zeros(len(codes), bool)
            for threshold, K in self.supports:
                active = (~assigned) & (cost[:, K].max(axis=1) <= threshold)
                for i in np.flatnonzero(active):
                    self.emit_fixed(cost[i], codes[i], threshold, K)
                assigned |= active

    def screen_fixed_path(self, code, C, threshold):
        vec = self.dag.costs([code])[0]
        lo = int(vec[C].max())
        h = int(threshold)
        while h >= lo:
            self.timecheck()
            U = np.flatnonzero(vec <= h)
            y, _ = self.arrays()
            upper = int(y[:, U].max(axis=1).min())
            if upper < h:
                h = upper
                continue
            # The full desirable value is a global upper bound. A previously
            # solved support can certify the contrary inequality immediately.
            for v, K in self.supports:
                if v >= h and int(vec[list(K)].max()) <= h:
                    mask = self.emit_fixed(vec, code, h, K)
                    self.run.record(
                        "bad_completion",
                        C=C,
                        t=h,
                        negative_code=int(code),
                        cut_mask=hex(mask),
                        proof="desirable support",
                    )
                    return True
            pos = self.run.restricted(self.a, self.d, U.tolist())
            self.add_y(pos[2])
            if pos[0] >= h:
                mask = self.emit_fixed(vec, code, h, U)
                self.run.record(
                    "bad_completion",
                    C=C,
                    t=h,
                    negative_code=int(code),
                    cut_mask=hex(mask),
                    proof="restricted desirable optimum",
                )
                return True
            h = pos[0]
        return False

    def exact(self, C):
        startcode = 0
        batch = 0
        end = 1 << self.dag.L
        count = 0
        old = self.dfs_nodes
        while startcode < end:
            self.timecheck()
            ys, orders = self.arrays()
            code, cursor, h, n, k = find_leaf(
                self.dag.steps,
                self.dag.suffix,
                self.dag.fixed_stage,
                self.dag.negative_lane,
                np.array(C, dtype=np.int64),
                self.B,
                ys,
                orders,
                startcode,
                100000,
            )
            self.dfs_nodes += n
            batch += 1
            if code == -1:
                self.run.record(
                    "prefix_exhausted",
                    C=C,
                    dfs_nodes=self.dfs_nodes - old,
                    leaf_checks=count,
                    pool_codes=list(self.known_y),
                    B=self.B,
                )
                return True
            if code == -2:
                if cursor <= startcode:
                    raise ValueError("prefix chunk did not advance")
                startcode = cursor
                continue
            count += 1
            if self.screen_fixed_path(code, C, h):
                return False
            startcode = code + 1
        self.run.record(
            "prefix_exhausted",
            C=C,
            dfs_nodes=self.dfs_nodes - old,
            leaf_checks=count,
            pool_codes=list(self.known_y),
            B=self.B,
        )
        return True


def hybrid(run, a, d, r):
    full = common(run, a, d, r)
    if not full:
        return
    good, bad = full
    B = good[0]
    hh = Hierarchy(run, a, d, B)
    hh.add_y(good[2])
    seeds = [hh.dag.code(bad[2])]
    C = [int(bad[1].argmax())]
    try:
        while True:
            b = run.restricted(a, 1 - d, C)
            seeds.append(hh.dag.code(b[2]))
            if b[0] > B:
                break
            s = int(b[1].argmax())
            assert s not in C
            C.append(s)
        incumbent = sorted(C)
        elapsed = perf_counter() - run.start
        r.update(
            ub=len(C), C=incumbent, first_compact_s=elapsed, warm_size=len(C), warm_seconds=elapsed
        )
        run.record("warm_separated", C=incumbent, B=B, vminus=b[0], UB=len(C), LB=1)
        if len(C) == 1:
            r.update(status="OPTIMAL")
            return
        # Different deterministic initial columns can yield different small
        # sets whose exact desirable value provides reusable lower bounds.
        for start in dict.fromkeys([int(good[1].argmax()), int(bad[1].argmax()), 0]):
            hh.grow_support(start)
        hh.bank(seeds, 2)
        while True:
            hh.timecheck()
            C = run.master([ids(m) for m in hh.cuts])
            lb = len(C)
            r["lb"] = lb
            run.record("master_candidate", C=C, LB=lb, UB=r["ub"], retained_cuts=len(hh.cuts))
            if lb == r["ub"]:
                r["status"] = "OPTIMAL"
                run.record(
                    "minimum_proven",
                    C=r["C"],
                    LB=lb,
                    UB=lb,
                    proof="warm incumbent meets lower bound",
                )
                return
            b = run.restricted(a, 1 - d, C)
            run.record("separated_screen", C=C, B=B, vminus=b[0], decisive=b[0] > B)
            if b[0] > B:
                r.update(status="OPTIMAL", C=C, ub=lb)
                run.record("minimum_proven", C=C, LB=lb, UB=lb, proof="separated bound")
                return
            code = hh.dag.code(b[2])
            hh.bank([code], 2)
            cmask = sum(1 << s for s in C)
            if any(not cmask & mask for mask in hh.cuts):
                continue
            if hh.screen_fixed_path(code, C, B):
                continue
            if hh.exact(C):
                r.update(status="OPTIMAL", C=C, ub=lb)
                run.record("minimum_proven", C=C, LB=lb, UB=lb, proof="exhausted partial paths")
                return
    finally:
        r.update(
            dfs_nodes=hh.dfs_nodes,
            witness_bank_paths=len(hh.seen_codes),
            cover_rows=len(hh.cuts),
            pool_good_paths=len(hh.known_y),
            support_count=len(hh.supports),
        )
        run.record("bound_evidence", retained=list(hh.cuts.values()), LB=r["lb"], UB=r["ub"])
