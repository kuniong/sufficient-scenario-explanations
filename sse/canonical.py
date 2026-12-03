"""Exact worst-completion margins for finite integer cost matrices."""

from time import perf_counter

import numpy as np


def _scenarios(C, m):
    selected = list(C)
    if not selected or any(
        isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, np.integer)) or not 0 <= s < m
        for s in selected
    ):
        raise ValueError("Select one or more valid zero-based scenario indices.")
    return sorted({int(s) for s in selected})


class Canonical:
    """Canonical completion scores for a fixed integer matrix and decision property.

    Rows are feasible decisions, columns are scenarios, and the Boolean mask
    selects decisions satisfying the property. Tied costs enter a completion
    together. After preprocessing, strength() evaluates a candidate evidence set
    and rows() returns the constraints of the exact minimum evidence cover.
    """

    def __init__(self, costs, good):
        start = perf_counter()
        raw = np.asarray(costs)
        if raw.ndim != 2 or not raw.size or raw.dtype.kind not in "iu":
            raise ValueError("A nonempty two-dimensional integer cost matrix is required.")
        # Reserve headroom for signed subtraction, including inputs with unsigned dtypes.
        if int(raw.min()) < -(2**61) or int(raw.max()) >= 2**61:
            raise ValueError("Costs must fit the signed score arithmetic range.")
        self.costs = raw.astype(np.int64, copy=True)
        self.good = np.array(good, copy=True)
        if self.good.shape != (raw.shape[0],) or self.good.dtype != bool:
            raise ValueError("good must be a Boolean mask over decisions.")
        self.pos_ids = np.flatnonzero(self.good)
        self.neg_ids = np.flatnonzero(~self.good)
        if not self.pos_ids.size or not self.neg_ids.size:
            raise ValueError("Both restricted decision classes must be nonempty.")
        pos = self.costs[self.pos_ids]
        self.neg = self.costs[self.neg_ids]
        self.sorted_costs = np.empty_like(self.neg)
        self.scores = np.empty_like(self.neg)
        masks = set()
        count = 0
        for j, row in enumerate(self.neg):
            order = np.argsort(row, kind="stable")
            values = row[order]
            self.sorted_costs[j] = values
            # Cumulative maxima along sorted scenarios give all robust desirable costs
            # in a single pass. Ties enter the canonical completion simultaneously.
            vplus_prefix = np.maximum.accumulate(pos[:, order], axis=1).min(axis=0)
            ends = np.searchsorted(values, values, side="right") - 1
            self.scores[j] = values - vplus_prefix[ends]
            mask = 0
            for k, sid in enumerate(order):
                mask |= 1 << int(sid)
                if ends[k] == k:
                    masks.add(mask)
                    count += 1
        self.suffix = np.minimum.accumulate(self.scores[:, ::-1], axis=1)[:, ::-1]
        self.stats = dict(
            canonical_count=count,
            distinct_completions=len(masks),
            preprocess_s=perf_counter() - start,
        )

    def _thresholds(self, eps):
        if isinstance(eps, (bool, np.bool_)) or not isinstance(eps, (int, np.integer)) or eps < 0:
            raise ValueError("Use a nonnegative integer strength in cost units.")
        survives = self.scores <= eps
        last = survives.shape[1] - 1 - np.argmax(survives[:, ::-1], axis=1)
        return np.flatnonzero(survives.any(axis=1)), last

    def mapping(self, eps):
        """Return each violating decision's survival threshold and exclusion row."""
        active, last = self._thresholds(eps)
        mapping = {int(x): dict(x=int(x), tau=None, row=None) for x in self.neg_ids}
        for j in active:
            x = int(self.neg_ids[j])
            tau = int(self.sorted_costs[j, last[j]])
            mapping[x] = dict(x=x, tau=tau, row=np.flatnonzero(self.neg[j] > tau).tolist())
        return list(mapping.values())

    def rows(self, eps):
        """Return scenario-index lists; hitting every list ensures strength above eps."""
        active, last = self._thresholds(eps)
        return [
            np.flatnonzero(self.neg[j] > self.sorted_costs[j, last[j]]).tolist() for j in active
        ]

    def strength(self, C):
        """Return integer gamma and a minimizing completion U containing the selected scenarios."""
        selected = _scenarios(C, self.costs.shape[1])
        floor = self.neg[:, selected].max(axis=1)
        index = (self.sorted_costs < floor[:, None]).sum(axis=1)
        scores = self.suffix[np.arange(len(floor)), index]
        j = int(scores.argmin())
        gamma = int(scores[j])
        witness_index = np.flatnonzero(
            (self.sorted_costs[j] >= floor[j]) & (self.scores[j] == gamma)
        )[0]
        t = int(self.sorted_costs[j, witness_index])
        U = np.flatnonzero(self.neg[j] <= t)
        values = self.costs[:, U].max(axis=1)
        good_x = int(self.pos_ids[values[self.pos_ids].argmin()])
        bad_x = int(self.neg_ids[values[self.neg_ids].argmin()])
        vplus, vminus = int(values[good_x]), int(values[bad_x])
        if vminus - vplus != gamma:
            raise ArithmeticError("Actual witness margin differs from minimum canonical score.")
        return dict(
            gamma=gamma,
            x=int(self.neg_ids[j]),
            t=t,
            U=U.tolist(),
            good_x=good_x,
            bad_x=bad_x,
            vplus=vplus,
            vminus=vminus,
        )
