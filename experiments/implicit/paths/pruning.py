"""Implicit lane-prefix separation. Stages are bounded without materializing all paths."""

import numpy as np
from numba import njit


class LaneDAG:
    def __init__(self, run, arc, direction):
        labels = {s: i for i, s in enumerate(run.spec["arc_labels"])}
        self.L = (len(run.inc) - 2) // 4
        self.m = run.m
        if run.costs.min() < 0 or (2 * self.L + 1) * int(run.costs.max()) >= np.iinfo(np.int32).max:
            raise ValueError(
                "This bounded stage solver requires nonnegative path costs fitting signed 32-bit integers"
            )
        self.seg = np.array([[labels[f"segment_{j}_{k}"] for k in range(2)] for j in range(self.L)])
        self.enter = [labels[f"enter_{k}"] for k in range(2)]
        self.exit = [labels[f"exit_{k}"] for k in range(2)]
        self.links = [
            [[labels[f"link_{j}_{u}_{v}"] for v in range(2)] for u in range(2)]
            for j in range(self.L - 1)
        ]
        self.arc = arc
        if arc == self.enter[0]:
            self.fixed_stage = 0
            self.negative_lane = direction
        else:
            assert arc == self.seg[self.L // 2, 1]
            self.fixed_stage = self.L // 2
            self.negative_lane = 1 - direction
        self.steps = np.empty((self.L, 2, 2, run.m), np.int32)
        for j in range(self.L):
            for p in range(2):
                for k in range(2):
                    ids = [self.seg[j, k], self.enter[k] if j == 0 else self.links[j - 1][p][k]]
                    if j == self.L - 1:
                        ids.append(self.exit[k])
                    self.steps[j, p, k] = run.costs[ids].sum(axis=0)
        self.suffix = self.make_suffix(self.negative_lane)

    def make_suffix(self, fixed_lane):
        suffix = np.zeros((self.L + 1, 2, self.m), np.int32)
        for j in range(self.L - 1, -1, -1):
            choices = [fixed_lane] if j == self.fixed_stage else [0, 1]
            for p in range(2):
                suffix[j, p] = np.minimum.reduce(
                    [self.steps[j, p, k] + suffix[j + 1, k] for k in choices]
                )
        return suffix

    def code(self, x):
        b = np.argmax(x[self.seg], axis=1)
        return sum(int(k) << (self.L - 1 - j) for j, k in enumerate(b))

    def arcs(self, code):
        b = [int(code) >> (self.L - 1 - j) & 1 for j in range(self.L)]
        return [
            self.enter[b[0]],
            *[self.seg[j, k] for j, k in enumerate(b)],
            *[self.links[j][b[j]][b[j + 1]] for j in range(self.L - 1)],
            self.exit[b[-1]],
        ]

    def costs(self, codes):
        codes = np.asarray(codes, np.int64)
        out = np.zeros((len(codes), self.m), np.int32)
        last = np.zeros(len(codes), np.int32)
        for j in range(self.L):
            new = (codes >> (self.L - 1 - j)) & 1
            out += self.steps[j, last, new]
            last = new
        return out


@njit
def find_leaf(steps, suffix, dim, lane, C, B, ys, orders, startcode, limit_nodes):
    """Find next bad-possible leaf, or prove all examined prefix subtrees impossible.

    For a prefix, l_s is its partial cost plus the best attainable remaining cost
    separately in each scenario. Any completion witness has t>=max_C l_s.
    If t<=H, the chosen completion is contained in {s:l_s<=H}. Each feasible
    desirable path y therefore implies t<=max_{s:l_s<=H}g_s(y).
    Descending iteration provides a valid upper bound; a strict crossing prunes.
    """
    L = steps.shape[0]
    m = steps.shape[-1]
    maxcode = 1 << L
    acc = np.zeros((L + 1, m), np.int32)
    code = np.zeros(L + 1, np.int64)
    choice = np.zeros(L + 1, np.int64)
    prev = np.zeros(L + 1, np.int64)
    lb = np.empty(m, np.int32)
    depth = 0
    nodes = 0
    pruned = 0
    next_unseen = startcode
    while depth >= 0:
        if choice[depth] >= 2:
            depth -= 1
            continue
        b = choice[depth]
        choice[depth] += 1
        pref = 2 * code[depth] + b
        end = (pref + 1) << (L - depth - 1)
        if end <= startcode:
            continue
        if depth == dim and b != lane:
            next_unseen = end
            continue
        nodes += 1
        if nodes > limit_nodes:
            return -2, next_unseen, 0, nodes, pruned
        low = -1
        for i in C:
            v = acc[depth, i] + steps[depth, prev[depth], b, i] + suffix[depth + 1, b, i]
            if v > low:
                low = v
        if low > B:
            pruned += 1
            next_unseen = end
            continue
        for s in range(m):
            acc[depth + 1, s] = acc[depth, s] + steps[depth, prev[depth], b, s]
            lb[s] = acc[depth + 1, s] + suffix[depth + 1, b, s]
        h = B
        while h >= low:
            previous = h
            for y in range(len(ys) - 1, -1, -1):
                upper = -1
                for rank in range(m):
                    s = orders[y, rank]
                    if lb[s] <= h:
                        upper = ys[y, s]
                        break
                if upper < h:
                    h = upper
                if h < low:
                    break
            if h == previous:
                break
        if h < low:
            pruned += 1
            next_unseen = end
            continue
        if depth + 1 == L:
            return pref, pref, h, nodes, pruned
        depth += 1
        prev[depth] = b
        code[depth] = pref
        choice[depth] = 0
    return -1, maxcode, 0, nodes, pruned
