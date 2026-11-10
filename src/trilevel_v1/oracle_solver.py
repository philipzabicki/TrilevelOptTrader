"""Oracle V1 solver: exact forward DP over the execution grid (docs/oracle_v1_contract.md, §Solver).

Model (one horizon, sides s = +1 long / -1 short, |q| = q > 0):
  a trade opened at the open of minute j (exe[j]) from cash E and closed at exit e (exe[e] open, or the
  terminal close e = L + 1) ends with
      E' = E + q * (X_s(e) - Y_s(j)),     q = floor_lot(E / (pe_s(j) * (1 + f_j)))
      Y_s(j) = s*pe + f_j*pe - s*G[j+1]          (entry price, entry fee, funding prefix)
      X_s(e) = s*px - f_e*px - s*G[e]            (exit price, exit fee, funding prefix)
  i.e. a line in x = X_s(e) with slope q and intercept E - q*Y_s(j).

Minimal sufficient state. Flat at minute k: only the cash and whether a side was just closed at k
(re-opening the same side at the same open would be a resize, which the contract forbids). Open position:
(entry j, side, q, intercept); it is NOT dominated by a scalar (higher q is better only if the price
moves the right way), so all open positions stay alive as lines in a Li Chao tree per side.

Dominance used (proof in docs/oracle_v1_contract.md): V_k(E) = best final equity from "flat at k with cash
E" is non-decreasing in E, because FLAT is always allowed, q(E) is non-decreasing, and any trade with a
negative per-unit result can be replaced by staying flat. Hence among all histories that are flat at k
with the same flag only the highest cash matters; no other pruning is done. Each step therefore takes
the best line at x = X_s(k) (exact maximum over every earlier entry), O(log M) per insert/query.

Constraints of the Oracle family, all exact in this formulation:
  * min_hold h : a line from entry j becomes queryable at k = j + h (exit index - entry index >= h);
  * min_edge e : per-unit net result >= e * pe  <=>  x >= Y_s(j) + e*pe: the line is inserted only on
                 that x-range (segment Li Chao, O(log^2 M));
  * virtual_fee kappa: optimisation-only turnover penalty, an extra rate on every fill notional inside the
                 solver (sizing reserve included). The economic result always comes from the replay with
                 the real fees; the penalty is reported separately.
Ties: higher value; then fewer trades; then (lines) earlier entry, (flat) carry before close-long before
close-short. Chunking is technical only: the forward pass runs over [k0, k1) with all state carried."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
from numba import njit

from .market import Horizon

NEG_INF = -np.inf


@dataclass(frozen=True)
class OracleParams:
    oracle_id: str = "O00_ref"
    min_hold: int = 1               # minutes between entry open and exit (exit index - entry index)
    min_edge: float = 0.0           # per-trade net result per BTC / entry price; used when edge_on
    edge_on: bool = False
    virtual_fee: float = 0.0        # optimisation-only extra rate per fill notional (turnover penalty)
    slippage_bps: float = 0.0       # execution contract (V1 default 0)
    sz_decimals: int = 5
    equity0: float = 10_000.0

    def __post_init__(self):
        if self.min_hold < 1:
            raise ValueError("min_hold >= 1 (exit at the next open at the earliest)")
        if self.min_edge < 0 or self.virtual_fee < 0 or self.slippage_bps < 0:
            raise ValueError("min_edge, virtual_fee, slippage_bps must be >= 0")

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- Li Chao tree over a sorted x grid
@njit(cache=True, inline="always")
def _better(a, b, x, slope, icpt, ntr, lj):
    if b < 0:
        return True
    va = icpt[a] + slope[a] * x
    vb = icpt[b] + slope[b] * x
    if va != vb:
        return va > vb
    if ntr[a] != ntr[b]:
        return ntr[a] < ntr[b]
    return lj[a] < lj[b]


@njit(cache=True)
def _lc_add(tree, node, lo, hi, line, xs, slope, icpt, ntr, lj):
    while True:
        cur = tree[node]
        if cur < 0:
            tree[node] = line
            return
        mid = (lo + hi) >> 1
        if _better(line, cur, xs[mid], slope, icpt, ntr, lj):
            tree[node] = line
            line, cur = cur, line
        if lo == hi:
            return
        if _better(line, cur, xs[lo], slope, icpt, ntr, lj):
            node, hi = 2 * node, mid
        elif _better(line, cur, xs[hi], slope, icpt, ntr, lj):
            node, lo = 2 * node + 1, mid + 1
        else:
            return


@njit(cache=True)
def _lc_add_from(tree, M, a, line, xs, slope, icpt, ntr, lj):
    """Insert `line` on the grid positions [a, M-1] only."""
    sn = np.empty(128, np.int64)
    sl = np.empty(128, np.int64)
    sh = np.empty(128, np.int64)
    top = 0
    sn[0], sl[0], sh[0] = 1, 0, M - 1
    top = 1
    while top > 0:
        top -= 1
        node, lo, hi = sn[top], sl[top], sh[top]
        if hi < a:
            continue
        if lo >= a:
            _lc_add(tree, node, lo, hi, line, xs, slope, icpt, ntr, lj)
            continue
        mid = (lo + hi) >> 1
        sn[top], sl[top], sh[top] = 2 * node, lo, mid
        sn[top + 1], sl[top + 1], sh[top + 1] = 2 * node + 1, mid + 1, hi
        top += 2


@njit(cache=True)
def _lc_query(tree, M, p, xs, slope, icpt, ntr, lj):
    node, lo, hi = 1, 0, M - 1
    best = -1
    x = xs[p]
    while True:
        cur = tree[node]
        if cur >= 0 and (best < 0 or _better(cur, best, x, slope, icpt, ntr, lj)):
            best = cur
        if lo == hi:
            return best
        mid = (lo + hi) >> 1
        if p <= mid:
            node, hi = 2 * node, mid
        else:
            node, lo = 2 * node + 1, mid + 1


@njit(cache=True, inline="always")
def _gt(v1, n1, v2, n2):
    return v1 > v2 or (v1 == v2 and n1 < n2)


@njit(cache=True)
def _forward(k0, k1, L, h, exe, qpos, xs_l, xs_s, X, Y, pe, fo, edge_on, eps, lotf,
             tree_l, tree_s, slope, icpt, ntr, lj, lside, lsrc, lcash, ctr,
             bf_val, bf_n, bf_type, cv, cn, pred, mtm):
    """Forward pass over k in [k0, k1). Side index 0 = long, 1 = short. X/Y/pe/qpos are [2, n+1].
    ctr[0] lines created, ctr[1] lines inserted, ctr[2] queries, ctr[3] segment inserts.
    mtm (terminal_semantics mtm_v2): the period end L + 1 is a valuation event, not a fill: every open line
    is valued there whatever its age (h_min binds real exits only) and an opening needs no exit before the
    end; X[:, L + 1] then holds the mark without a fee (_side_arrays)."""
    M_l = xs_l.shape[0]
    M_s = xs_s.shape[0]
    for k in range(k0, k1):
        # 1) lines whose entry j satisfies k - j >= h become queryable (mtm: all lines at the valuation L + 1)
        while ctr[1] < ctr[0] and (lj[ctr[1]] <= k - h or (mtm and k == L + 1)):
            li = ctr[1]
            sd = lside[li]
            j = lj[li]
            if sd == 0:
                tree, xs, M = tree_l, xs_l, M_l
            else:
                tree, xs, M = tree_s, xs_s, M_s
            if M > 0:
                if edge_on:
                    thr = Y[sd, j] + eps * pe[sd, j]
                    a = np.searchsorted(xs, thr)
                    if a < M:
                        _lc_add_from(tree, M, a, li, xs, slope, icpt, ntr, lj)
                        ctr[3] += 1
                else:
                    _lc_add(tree, 1, 0, M - 1, li, xs, slope, icpt, ntr, lj)
            ctr[1] += 1
        # 2) exits at k (open of k, or the terminal close when k == L + 1)
        for sd in range(2):
            cv[sd, k] = -np.inf
            cn[sd, k] = 0
            pred[sd, k] = -1
        if k == L + 1 or (k <= L and exe[k]):
            for sd in range(2):
                if sd == 0:
                    tree, xs, M = tree_l, xs_l, M_l
                else:
                    tree, xs, M = tree_s, xs_s, M_s
                if M == 0:
                    continue
                b = _lc_query(tree, M, qpos[sd, k], xs, slope, icpt, ntr, lj)
                ctr[2] += 1
                if b >= 0:
                    cv[sd, k] = icpt[b] + slope[b] * X[sd, k]
                    cn[sd, k] = ntr[b]
                    pred[sd, k] = b
        # 3) best flat state after the executions at k
        v, nn, ty = bf_val[k - 1], bf_n[k - 1], 0
        if _gt(cv[0, k], cn[0, k], v, nn):
            v, nn, ty = cv[0, k], cn[0, k], 1
        if _gt(cv[1, k], cn[1, k], v, nn):
            v, nn, ty = cv[1, k], cn[1, k], 2
        bf_val[k], bf_n[k], bf_type[k] = v, nn, ty
        # 4) entries at the open of k (an exit at e >= k + h <= L + 1 must exist)
        if k <= L and exe[k] and (mtm or k + h <= L + 1):
            for sd in range(2):
                e_v, e_n, src = bf_val[k - 1], bf_n[k - 1], 0
                o = 1 - sd                       # reversal: cash from closing the opposite side at k
                if _gt(cv[o, k], cn[o, k], e_v, e_n):
                    e_v, e_n, src = cv[o, k], cn[o, k], 1
                if not (e_v > 0.0):
                    continue
                x = e_v / (pe[sd, k] * (1.0 + fo[k]))
                # np.floor stays in float64 (math.floor -> int64 overflows above ~9.2e18 lots); for values
                # >= 2**53 both are the identity, so this equals sizing.floor_lot exactly
                q = np.floor(x * lotf + 1e-9) / lotf
                if q <= 0.0:
                    continue
                li = ctr[0]
                slope[li] = q
                icpt[li] = e_v - q * Y[sd, k]
                ntr[li] = e_n + 1
                lj[li] = k
                lside[li] = sd
                lsrc[li] = src
                lcash[li] = e_v
                ctr[0] += 1


@dataclass
class Solution:
    params: OracleParams
    trades: np.ndarray            # structured: entry, exit, side, terminal
    objective: float              # optimisation score (virtual wealth when virtual_fee > 0)
    n_trades: int
    status: str                   # EXACT (declared model) | TRIVIAL_FLAT
    stats: dict
    detail: dict | None = None    # per trade: solver q, cash before entry, cash after exit (optimisation model)


TERMINALS = ("close_v1", "mtm_v2")


def _side_arrays(hz: Horizon, p: OracleParams, terminal: str = "close_v1"):
    """X, Y, pe, fo (with the optimisation-only virtual fee) for both sides, index 0..L+1.
    terminal close_v1: X[:, L + 1] = forced close at close[L] with the dated fee (historical contract);
    mtm_v2: X[:, L + 1] = mark-to-market value at close[L] (the existing mark proxy) without any fee or
    slippage, funding up to the end of minute L (docs/simple_students_v2_contract.md)."""
    if terminal not in TERMINALS:
        raise ValueError(f"terminal {terminal!r} not in {TERMINALS}")
    n, L = hz.n, hz.L
    o, c = hz.m.open, hz.m.close
    k = p.slippage_bps / 1e4
    fo = hz.fee_open + p.virtual_fee
    fT = hz.fee_term + p.virtual_fee
    X = np.full((2, n + 1), np.nan)
    Y = np.full((2, n + 1), np.nan)
    pe = np.full((2, n + 1), np.nan)
    ex = np.flatnonzero(hz.exe)
    for sd, s in enumerate((1.0, -1.0)):
        pe[sd, ex] = o[ex] * (1 + k * s)
        Y[sd, ex] = s * pe[sd, ex] + fo[ex] * pe[sd, ex] - s * hz.G[ex + 1]
        px = o[ex] * (1 - k * s)
        X[sd, ex] = s * px - fo[ex] * px - s * hz.G[ex]
        if terminal == "mtm_v2":
            X[sd, L + 1] = s * c[L] - s * hz.G[L + 1]
        else:
            pxT = c[L] * (1 - k * s)
            X[sd, L + 1] = s * pxT - fT * pxT - s * hz.G[L + 1]
    return X, Y, pe, np.r_[fo, np.nan]


def solve(hz: Horizon, p: OracleParams, chunk: int | None = None) -> Solution:
    t0 = time.perf_counter()
    n, L = hz.n, hz.L
    if L < 1 or not hz.exe.any():
        return Solution(p, _trades([]), p.equity0, 0, "TRIVIAL_FLAT", {"reason": "no executable minute"})
    X, Y, pe, fo = _side_arrays(hz, p)
    qmask = np.zeros(n + 1, dtype=bool)
    qmask[:L + 1] = hz.exe[:L + 1]
    qmask[L + 1] = True
    xs, qpos = [], np.zeros((2, n + 1), dtype=np.int64)
    for sd in range(2):
        u = np.unique(X[sd, qmask])
        xs.append(u)
        qpos[sd, qmask] = np.searchsorted(u, X[sd, qmask])
    if not all(np.all(np.isfinite(u)) for u in xs):
        raise ValueError("non-finite exit values (prices / fees / funding) in the horizon")
    nl = 2 * int(hz.exe.sum()) + 2
    slope, icpt = np.zeros(nl), np.zeros(nl)
    ntr, lj = np.zeros(nl, np.int64), np.zeros(nl, np.int64)
    lside, lsrc = np.zeros(nl, np.int8), np.zeros(nl, np.int8)
    lcash = np.zeros(nl)
    tree_l = np.full(4 * max(len(xs[0]), 1), -1, np.int64)
    tree_s = np.full(4 * max(len(xs[1]), 1), -1, np.int64)
    ctr = np.zeros(4, np.int64)
    bf_val, bf_n, bf_type = np.full(n + 2, NEG_INF), np.zeros(n + 2, np.int64), np.zeros(n + 2, np.int8)
    bf_val[0] = p.equity0
    cv, cn, pred = np.full((2, n + 2), NEG_INF), np.zeros((2, n + 2), np.int64), np.full((2, n + 2), -1, np.int64)
    lotf = float(10 ** p.sz_decimals)
    end = L + 2
    step = chunk or end
    for k0 in range(1, end, step):
        _forward(k0, min(k0 + step, end), L, p.min_hold, hz.exe, qpos, xs[0], xs[1], X, Y, pe, fo, p.edge_on,
                 p.min_edge, lotf, tree_l, tree_s, slope, icpt, ntr, lj, lside, lsrc, lcash, ctr,
                 bf_val, bf_n, bf_type, cv, cn, pred, False)
    trades, lines = _reconstruct(L, bf_type, pred, lj, lside, lsrc)
    sd = (trades["side"] < 0).astype(np.int64)
    detail = {"qty": slope[lines], "cash_before": lcash[lines], "cash_after": cv[sd, trades["exit"]]}
    obj = float(bf_val[L + 1])
    stats = {"minutes": n, "terminal_minute": L, "executable_minutes": int(hz.exe.sum()),
             "lines_created": int(ctr[0]), "lines_inserted": int(ctr[1]), "queries": int(ctr[2]),
             "segment_inserts": int(ctr[3]), "grid_long": len(xs[0]), "grid_short": len(xs[1]),
             "state_bytes": int(sum(a.nbytes for a in (slope, icpt, ntr, lj, lside, lsrc, tree_l, tree_s, bf_val,
                                                        bf_n, bf_type, cv, cn, pred, X, Y, pe, qpos))),
             "seconds": time.perf_counter() - t0, "chunk": chunk}
    return Solution(p, trades, obj, int(bf_n[L + 1]), "EXACT", stats, detail)


TRADE_DTYPE = np.dtype([("entry", np.int64), ("exit", np.int64), ("side", np.int8), ("terminal", np.bool_)])


def _trades(rows) -> np.ndarray:
    return np.array(rows, dtype=TRADE_DTYPE)


def _reconstruct(L, bf_type, pred, lj, lside, lsrc) -> np.ndarray:
    """Walk the predecessors back from the terminal state; returns trades in time order."""
    out, lines = [], []
    k = L + 1
    while k > 0:
        ty = bf_type[k]
        if ty == 0:
            k -= 1
            continue
        sd = ty - 1
        e = k
        while True:
            li = pred[sd, e]
            j = int(lj[li])
            out.append((j, e, 1 if sd == 0 else -1, e == L + 1))
            lines.append(li)
            if lsrc[li] == 0:
                k = j - 1
                break
            sd, e = 1 - sd, j            # reversal: the opposite trade closed at the open of j
    return _trades(out[::-1]), np.array(lines[::-1], dtype=np.int64)
