"""Min--max flow and separation on a directed acyclic graph.

Flow constraints enforce a feasible path. A longest-path dynamic program bounds
each scenario cost used by the disjunctive inner model.
"""

import json
import time
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


class Unresolved(Exception):
    pass


class Rows:
    def __init__(self, n):
        self.n = n
        self.ri, self.ci, self.val = [], [], []
        self.lo, self.hi = [], []

    def add(self, row, low=-np.inf, high=np.inf):
        for col, value in row:
            self.ri.append(len(self.lo))
            self.ci.append(col)
            self.val.append(value)
        self.lo.append(low)
        self.hi.append(high)

    def constraint(self):
        a = coo_matrix((self.val, (self.ri, self.ci)), shape=(len(self.lo), self.n))
        return LinearConstraint(a.tocsc(), self.lo, self.hi)


def binary(sol):
    rounded = np.rint(sol).astype(np.int64)
    if np.any(np.abs(sol - rounded) > 1e-5) or np.any((rounded < 0) | (rounded > 1)):
        raise Unresolved("binary reconstruction failed")
    return rounded


class Flow:
    def __init__(self, spec, cfg, trace, instance_id, study):
        self.start = time.perf_counter()
        self.spec, self.cfg, self.trace = spec, cfg, trace
        self.instance_id, self.study = instance_id, study
        self.costs = np.array(spec["arc_costs"], dtype=np.int64)
        self.n, self.m = self.costs.shape
        self.edges = list(map(tuple, spec["arcs"]))
        self.inc = [[] for _ in spec["nodes"]]
        self.balance = np.zeros(len(self.inc), dtype=int)
        self.balance[spec["source"]], self.balance[spec["sink"]] = 1, -1
        # Exact upper bounds on path cost by longest-path DP in this layered DAG.
        longest = np.zeros((len(self.inc), self.m), dtype=np.int64)
        for a, (u, v) in enumerate(self.edges):
            if not (0 <= u < v) or np.any(self.costs[a] < 0):
                raise ValueError("Expected a layered DAG with nonnegative costs")
            self.inc[u].append((a, 1))
            self.inc[v].append((a, -1))
        for u in spec["nodes"]:
            for a, sign in self.inc[u]:
                if sign == 1:
                    v = self.edges[a][1]
                    longest[v] = np.maximum(longest[v], longest[u] + self.costs[a])
        self.longest = longest[spec["sink"]]
        self.cache = {}

    def record(self, event, **kw):
        row = dict(
            study=self.study,
            instance_id=self.instance_id,
            event=event,
            elapsed_s=time.perf_counter() - self.start,
        )
        row.update(kw)
        self.trace.append(row)
        return row["elapsed_s"]

    def solve(self, obj, rows, lo, hi, event, **kw):
        remain = self.cfg["per_case_limit_s"] - (time.perf_counter() - self.start)
        if remain <= 0:
            raise Unresolved("case wall limit")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
            res = milp(
                obj,
                constraints=rows.constraint(),
                bounds=Bounds(lo, hi),
                integrality=np.ones(len(obj), dtype=int),
                options={
                    "threads": 1,
                    "mip_rel_gap": 0.0,
                    "time_limit": min(self.cfg["solve_limit_s"], remain),
                    "random_seed": 0,
                },
            )
        self.record(
            event,
            solver_status=int(res.status),
            solver_message=res.message,
            mip_nodes=getattr(res, "mip_node_count", None),
            solver_primal=res.fun,
            solver_dual=getattr(res, "mip_dual_bound", None),
            **kw,
        )
        if res.status not in (0, 2):
            raise Unresolved(f"{event} solver status {res.status}: {res.message}")
        return res

    def flow_rows(self, rows):
        for coeff, rhs in zip(self.inc, self.balance):
            rows.add(coeff, rhs, rhs)

    def check_path(self, x, arc, direction):
        if x[arc] != direction or any(
            sum(x[j] * sign for j, sign in terms) != rhs
            for terms, rhs in zip(self.inc, self.balance)
        ):
            raise Unresolved("rounded path violates the restricted flow")

    def restricted(self, arc, direction, U):
        U = tuple(sorted(U))
        key = arc, direction, U
        if key in self.cache:
            return self.cache[key]
        n = self.n
        rows = Rows(n + 1)
        self.flow_rows(rows)
        for s in U:
            rows.add([*enumerate(self.costs[:, s]), (n, -1)], high=0)
        lo, hi = np.zeros(n + 1), np.ones(n + 1)
        hi[-1] = self.longest[list(U)].max()
        lo[arc] = hi[arc] = direction
        res = self.solve(
            np.r_[np.zeros(n), 1],
            rows,
            lo,
            hi,
            "restricted",
            arc=arc,
            direction=direction,
            U=json.dumps(U),
        )
        if res.status == 2:
            return None
        x = binary(res.x[:n])
        self.check_path(x, arc, direction)
        vec = x @ self.costs
        value = int(vec[list(U)].max())
        if abs(value - res.fun) > 1e-5 or not (
            value - 1 + 1e-5 < res.mip_dual_bound <= value + 1e-5
        ):
            raise Unresolved("integer objective or optimal lower bound inconsistent")
        result = value, vec, x
        self.cache[key] = result
        return result

    def master(self, cuts):
        rows = Rows(self.m)
        rows.add(enumerate(np.ones(self.m)), low=1)
        for cut in cuts:
            rows.add(((j, 1) for j in cut), low=1)
        res = self.solve(
            np.ones(self.m), rows, np.zeros(self.m), np.ones(self.m), "master", cut_count=len(cuts)
        )
        if res.status == 2:
            raise Unresolved("master unexpectedly infeasible")
        C = np.flatnonzero(binary(res.x)).tolist()
        if (
            not C
            or any(not set(C).intersection(cut) for cut in cuts)
            or not (len(C) - 1 + 1e-5 < res.mip_dual_bound <= len(C) + 1e-5)
        ):
            raise Unresolved("invalid integer master primal or dual bound")
        return C

    def inner(self, C, arc, desirable, pool, eps):
        # Variables in order: path x, selected scenarios b, threshold t, d[y,s].
        n, m = self.n, self.m
        ti = n + m
        num = ti + 1 + len(pool) * m
        rows = Rows(num)
        self.flow_rows(rows)
        hi = np.ones(num)
        lo = np.zeros(num)
        lo[arc] = hi[arc] = 1 - desirable
        lo[n + np.array(C)] = 1
        hi[ti] = min(max(y) for y in pool) + eps
        for s in range(m):
            # b=0 deactivates the inequality through t>=0 and a valid longest path upper bound.
            M = int(self.longest[s])
            rows.add([*enumerate(self.costs[:, s]), (ti, -1), (n + s, M)], high=M)
        for i, y in enumerate(pool):
            first = ti + 1 + i * m
            rows.add([(first + s, 1) for s in range(m)], low=1)
            for s in range(m):
                d = first + s
                rows.add([(d, 1), (n + s, -1)], high=0)
                M = max(0, hi[ti] - y[s] - eps)
                rows.add([(ti, 1), (d, M)], high=y[s] + eps + M)
        res = self.solve(
            np.zeros(num), rows, lo, hi, "inner", pool_count=len(pool), C=json.dumps(C)
        )
        if res.status == 2:
            return None
        x = binary(res.x[:n])
        self.check_path(x, arc, 1 - desirable)
        U = np.flatnonzero(binary(res.x[n:ti])).tolist()
        # Tighten t to the actual cost and enlarge U for this x without invalidating a pool witness.
        cost = x @ self.costs
        t = int(cost[U].max())
        if not set(C) <= set(U) or any(max(y[s] for s in U) + eps < t for y in pool):
            raise Unresolved("invalid inner witness")
        return x, t, np.flatnonzero(cost <= t).tolist()
