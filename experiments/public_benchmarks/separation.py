"""Exact finite SSE with a separated incumbent, a sufficient bound and reusable bad completions."""

from time import perf_counter

import numpy as np

from sse import cover, greedy


def encode(ids):
    return sum(1 << int(j) for j in ids)


def decode(mask):
    ids = []
    while mask:
        bit = mask & -mask
        ids.append(bit.bit_length() - 1)
        mask ^= bit
    return ids


def weight(C, w):
    return sum(int(w[j]) for j in C)


def separated_rows(A, good, B):
    return [np.flatnonzero(row > B).tolist() for row in A[~good]]


def optimal_decisions(A, U):
    scores = A[:, U].max(axis=1)
    opt = int(scores.min())
    return opt, encode(np.flatnonzero(scores == opt))


class LazyCanonical:
    """Price one negative row as needed. Its largest bad prefix suffices for any candidate."""

    def __init__(self, A, good, B):
        self.A = A
        self.pos = A[good]
        self.neg = np.flatnonzero(~good)
        self.B = B
        self.cache = {}
        self.priced = 0
        self.thresholds = 0
        self.screened = 0

    def prefix(self, x):
        if x in self.cache:
            return self.cache[x]
        row = self.A[x]
        order = np.argsort(row, kind="stable")
        order = order[row[order] <= self.B]
        u = 0
        if len(order):
            r = row[order]
            ends = np.flatnonzero(np.r_[r[:-1] != r[1:], True])
            p = np.maximum.accumulate(self.pos[:, order], axis=1)[:, ends].min(axis=0)
            bad = np.flatnonzero(r[ends] <= p)
            if len(bad):
                u = encode(order[: ends[bad[-1]] + 1])
            self.thresholds += len(ends)
        self.cache[x] = u
        self.priced += 1
        return u

    def violated(self, C, worst, limit):
        bits = encode(C)
        keep = self.neg[worst[self.neg] <= self.B]
        self.screened += len(self.neg) - len(keep)
        order = keep[np.argsort(worst[keep], kind="stable")]
        found = {}
        for x in order:
            u = self.prefix(int(x))
            if u and (u & bits) == bits:
                found[u] = int(x)
                if len(found) >= limit:
                    break
        return found


def solve(A, good, w, mode, config, shared=None, property_id=""):
    """Return bounded or optimal results. Shared records contain the globally optimal decision mask on U."""
    start = perf_counter()
    m = A.shape[1]
    S = list(range(m))
    full = (1 << m) - 1
    fullworst = A.max(axis=1)
    B = int(fullworst[good].min())
    minus = int(fullworst[~good].min())
    if minus <= B:
        raise ValueError("The full query must be eligible")
    cuts = {}
    trace = []
    pool = shared if shared is not None else {}
    st = dict(
        master_calls=0,
        adversary_calls=0,
        separated_tests=0,
        separated_accepts=0,
        cutoff_stops=0,
        new_cuts=0,
        transfer_tests=0,
        transferred=0,
        greedy_s=0.0,
        transfer_s=0.0,
        master_s=0.0,
        adversary_s=0.0,
    )
    good_bits = encode(np.flatnonzero(good))
    if mode == "hybrid_reuse":
        began = perf_counter()
        for u, (minimizers, origin, value) in pool.items():
            st["transfer_tests"] += 1
            if minimizers & ~good_bits:
                cuts[u] = decode(full ^ u)
                trace.append(
                    dict(
                        event="transfer",
                        U=hex(u),
                        argmins=hex(minimizers),
                        origin=origin,
                        global_value=value,
                    )
                )
        st["transferred"] = len(cuts)
        st["transfer_s"] = perf_counter() - began
    Cbest = S
    if mode != "cold":
        began = perf_counter()
        Cbest = greedy(separated_rows(A, good, B), m, w)
        assert Cbest and A[~good][:, Cbest].max(axis=1).min() > B
        st["greedy_s"] = perf_counter() - began
    ub = weight(Cbest, w)
    initial_ub = ub
    lb = int(w.min())
    trace.append(
        dict(event="incumbent", C=str(Cbest), lb=lb, ub=ub, elapsed_s=perf_counter() - start)
    )
    lazy = LazyCanonical(A, good, B)
    reason = "QUERY_LIMIT"
    status = "BOUNDED"
    while perf_counter() - start < config["query_limit_s"]:
        if lb == ub:
            reason = "MATCHED_BOUND"
            status = "OPTIMAL"
            st["cutoff_stops"] += 1
            break
        began = perf_counter()
        C, meta = cover(
            cuts.values(),
            m,
            w,
            time_limit=min(
                config["master_limit_s"], max(0.01, config["query_limit_s"] - (began - start))
            ),
        )
        st["master_calls"] += 1
        st["master_s"] += perf_counter() - began
        if meta["lb"] is not None:
            lb = max(lb, int(np.ceil(meta["lb"] - 1e-6)))
        if lb > ub:
            raise ArithmeticError("lower bound exceeds certified incumbent")
        if lb == ub:
            status = "OPTIMAL"
            reason = "MASTER_BOUND"
            st["cutoff_stops"] += 1
            break
        if not C or meta["status"] != "OPTIMAL":
            reason = "MASTER_" + meta["status"]
            break
        worst = A[:, C].max(axis=1)
        trace.append(dict(event="master", C=str(C), lb=lb, ub=ub, elapsed_s=perf_counter() - start))
        if mode in ("hybrid", "hybrid_reuse"):
            st["separated_tests"] += 1
            if int(worst[lazy.neg].min()) > B:
                Cbest = C
                ub = weight(C, w)
                st["separated_accepts"] += 1
                reason = "SEPARATED_SUFFICIENT"
                status = "OPTIMAL"
                break
        began = perf_counter()
        st["adversary_calls"] += 1
        violated = lazy.violated(C, worst, config["separation_batch"])
        if not violated:
            Cbest = C
            ub = weight(C, w)
            st["adversary_s"] += perf_counter() - began
            reason = "EXACT_SUFFICIENT"
            status = "OPTIMAL"
            break
        for u, neg_x in violated.items():
            if u in cuts:
                raise ArithmeticError("candidate violates an active master cut")
            members = decode(u)
            value, opt = optimal_decisions(A, members)
            if not (opt & ~good_bits):
                raise ArithmeticError("no true counterexample")
            cuts[u] = decode(full ^ u)
            st["new_cuts"] += 1
            if mode == "hybrid_reuse":
                pool.setdefault(u, (opt, property_id, value))
            trace.append(
                dict(
                    event="bad_completion",
                    U=hex(u),
                    argmins=hex(opt),
                    global_value=value,
                    negative_row=neg_x,
                    C=str(C),
                    lb=lb,
                    ub=ub,
                    elapsed_s=perf_counter() - start,
                )
            )
        st["adversary_s"] += perf_counter() - began
    if status == "OPTIMAL":
        assert lb == ub
    st.update(
        status=status,
        reason=reason,
        lower_bound=lb,
        upper_bound=ub,
        k=len(Cbest),
        initial_ub=initial_ub,
        priced_negative_rows=lazy.priced,
        distinct_thresholds=lazy.thresholds,
        screened_row_visits=lazy.screened,
        initial_certificate_s=next(x["elapsed_s"] for x in trace if x["event"] == "incumbent"),
        wall_s=perf_counter() - start,
    )
    trace.append(
        dict(event="stop", C=str(Cbest), lb=lb, ub=ub, reason=reason, elapsed_s=st["wall_s"])
    )
    return Cbest, st, trace
