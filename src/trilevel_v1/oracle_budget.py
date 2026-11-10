"""Oracle family solver: exact DP with a trade budget K and a minimum hold h_min, plus action values Q.

Builds on oracle_solver (same line algebra, same Li Chao tree, same sizing formula, same execution grid);
docs/oracle_family_contract.md §4-§7.

Budget K (number of openings; a reversal is one opening, a close is none). The unlimited problem keeps one
flat value per minute because V(E) is monotone in the cash E. With a budget the remaining openings are part
of the state: a flat history with more cash but fewer openings left does not dominate. The exact state is
therefore layered: layer k holds the best flat value / exit values over histories with AT MOST k openings
(after the query start). Within one layer the old dominance argument holds unchanged (same remaining budget
K - k or more), across layers nothing is pruned:

    bf_k[t]    = max(bf_{k-1}[t], bf_k[t-1], cv_k[long,t], cv_k[short,t])       (flat after the opens of t)
    cv_k[s,t]  = max(cv_{k-1}[s,t], max over lines of layer k at x = X_s(t))   (closing side s at t)
    a line of layer k opens at j from bf_{k-1}[j-1] (flat) or cv_{k-1}[-s, j] (reversal at the same open)

Cost O(K * N log N) time; memory O(N) per stored layer. The forward pass keeps checkpoints every C layers,
the reconstruction recomputes one segment of C layers at a time (exact recomputation, same arithmetic).
Stops early, still exact, when (a) a layer improves nothing (all later layers would be identical) or (b) the
layer value reaches the unlimited optimum of the same start and h_min (an upper bound that is attained).
If the unlimited optimum needs <= K openings it IS the budget optimum (feasible + upper bound).

h_min: exit fill time - entry fill time >= h_min minutes on the contiguous minute grid (gaps are rows), so
it is real time; the terminal close counts as time L + 1. An opening needs j + h_min <= L + 1. Under the
execution contract the earliest exit is the next open, so h_min = 0 and h_min = 1 are the same constraint.

Ties (bounded): higher value; then the lower layer (at most fewer openings); then carry (earlier); then
close long before close short; lines: earlier entry; entry source: flat before reversal."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit, prange

from .market import Horizon
from .oracle_solver import NEG_INF, OracleParams, TRADE_DTYPE, _forward, _lc_add, _lc_query, _side_arrays

ACTIONS = ("wait", "open_long", "open_short", "hold", "close", "reverse")


# ---------------------------------------------------------------- prepared horizon arrays (h-independent)
@dataclass
class Grid:
    hz: Horizon
    X: np.ndarray
    Y: np.ndarray
    pe: np.ndarray
    fo: np.ndarray
    xs_l: np.ndarray
    xs_s: np.ndarray
    qpos: np.ndarray
    lotf: float
    equity0: float
    terminal: str = "close_v1"     # terminal_semantics: close_v1 (forced close, fee) | mtm_v2 (valuation)

    @property
    def mtm(self) -> bool:
        return self.terminal == "mtm_v2"

    @property
    def L(self) -> int:
        return self.hz.L

    @property
    def n(self) -> int:
        return self.hz.n

    @property
    def exe(self) -> np.ndarray:
        return self.hz.exe


def prepare(hz: Horizon, equity0: float = 10_000.0, sz_decimals: int = 5, terminal: str = "close_v1") -> Grid:
    """terminal close_v1: historical forced close at the end (fee, an opening needs a legal exit before the end);
    mtm_v2: the end is a valuation of the open position (no fee, h_min binds real exits only)."""
    if hz.L < 1 or not hz.exe.any():
        raise ValueError("horizon without an executable minute")
    p = OracleParams(equity0=equity0, sz_decimals=sz_decimals)
    X, Y, pe, fo = _side_arrays(hz, p, terminal)
    n, L = hz.n, hz.L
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
    return Grid(hz, X, Y, pe, fo, xs[0], xs[1], qpos, float(10 ** sz_decimals), equity0, terminal)


def eff_hold(h_min: int) -> int:
    if h_min < 0:
        raise ValueError("h_min >= 0")
    return max(1, int(h_min))


def qty(g: Grid, cash: float, sd: int, j: int) -> float:
    """The solver's sizing (identical expression to the kernels)."""
    if not cash > 0.0:
        return 0.0
    x = cash / (g.pe[sd, j] * (1.0 + g.fo[j]))
    return float(np.floor(x * g.lotf + 1e-9) / g.lotf)


# ---------------------------------------------------------------- start states of a continuation
@dataclass(frozen=True)
class Start:
    """State before the fill at index t0 (the first fill the continuation may use).
    side 0: flat with `cash`. side +-1: open since `entry` with quantity q, `cash` = cash before that entry."""
    t0: int
    side: int = 0
    cash: float = 10_000.0
    q: float = 0.0
    entry: int = -1


# ---------------------------------------------------------------- unlimited budget from an arbitrary start
def _solve_unlimited(g: Grid, h: int, st: Start):
    n, L = g.n, g.L
    nl = 2 * int(g.exe.sum()) + 3
    slope, icpt = np.zeros(nl), np.zeros(nl)
    ntr, lj = np.zeros(nl, np.int64), np.zeros(nl, np.int64)
    lside, lsrc = np.zeros(nl, np.int8), np.zeros(nl, np.int8)
    lcash = np.zeros(nl)
    tree_l = np.full(4 * len(g.xs_l), -1, np.int64)
    tree_s = np.full(4 * len(g.xs_s), -1, np.int64)
    ctr = np.zeros(4, np.int64)
    bf_val, bf_n, bf_type = np.full(n + 2, NEG_INF), np.zeros(n + 2, np.int64), np.zeros(n + 2, np.int8)
    cv, cn, pred = np.full((2, n + 2), NEG_INF), np.zeros((2, n + 2), np.int64), np.full((2, n + 2), -1, np.int64)
    if st.side == 0:
        bf_val[st.t0 - 1] = st.cash
    else:
        sd = 0 if st.side > 0 else 1
        slope[0], icpt[0], lj[0], lside[0], lcash[0] = st.q, st.cash - st.q * g.Y[sd, st.entry], st.entry, sd, st.cash
        ctr[0] = 1
    _forward(st.t0, L + 2, L, h, g.exe, g.qpos, g.xs_l, g.xs_s, g.X, g.Y, g.pe, g.fo, False, 0.0, g.lotf,
             tree_l, tree_s, slope, icpt, ntr, lj, lside, lsrc, lcash, ctr, bf_val, bf_n, bf_type, cv, cn, pred, g.mtm)
    obj = float(bf_val[L + 1])
    if not np.isfinite(obj):
        return obj, _trades([]), None, {"lines_created": int(ctr[0]), "queries": int(ctr[2])}
    out, init_exit = [], None
    k = L + 1
    while k >= st.t0 and init_exit is None:
        ty = bf_type[k]
        if ty == 0:
            k -= 1
            continue
        sd, e = ty - 1, k
        while True:
            li = int(pred[sd, e])
            if st.side != 0 and li == 0:
                init_exit = e
                break
            j = int(lj[li])
            out.append((j, e, 1 if sd == 0 else -1, e == L + 1))
            if lsrc[li] == 0:
                k = j - 1
                break
            sd, e = 1 - sd, j
    return obj, _trades(out[::-1]), init_exit, {"lines_created": int(ctr[0]), "queries": int(ctr[2])}


# ---------------------------------------------------------------- budget layers (wavefront over layers)
@njit(cache=True)
def _block(tb0, tb1, first, t0, L, h, exe, qpos, xs_l, xs_s, X, Y, pe, fo, lotf, lo_bf, lo_cv, bf, cv, rec, rbf,
           rcv, tree_l, tree_s, slope, icpt, ntr, lj, lside, lsrc, st, mtm):
    """Minutes [tb0, tb1) of layer k from layer k-1 (lo_*); the layer state (trees, lines, st = [lines
    created, lines inserted, improved, queries]) persists between blocks. rec: predecessor codes rbf
    (0 lower, 1 carry, 2 close long, 3 close short) and rcv (-1 lower layer, else 2 * entry + source with
    source 0 flat / 1 reversal)."""
    M_l = xs_l.shape[0]
    M_s = xs_s.shape[0]
    if first:
        tree_l[:] = -1
        tree_s[:] = -1
        st[:] = 0
        for t in range(t0):
            bf[t] = lo_bf[t]
            cv[0, t] = lo_cv[0, t]
            cv[1, t] = lo_cv[1, t]
            if rec:
                rbf[t] = 0
                rcv[0, t] = -1
                rcv[1, t] = -1
    nl = st[0]
    ins = st[1]
    improved = st[2]
    nq = st[3]
    for t in range(tb0, tb1):
        while ins < nl and (lj[ins] <= t - h or (mtm and t == L + 1)):
            if lside[ins] == 0:
                _lc_add(tree_l, 1, 0, M_l - 1, ins, xs_l, slope, icpt, ntr, lj)
            else:
                _lc_add(tree_s, 1, 0, M_s - 1, ins, xs_s, slope, icpt, ntr, lj)
            ins += 1
        qok = t == L + 1 or exe[t]
        for sd in range(2):
            v = lo_cv[sd, t]
            code = -1
            if qok and ins > 0:
                if sd == 0:
                    b = _lc_query(tree_l, M_l, qpos[0, t], xs_l, slope, icpt, ntr, lj)
                else:
                    b = _lc_query(tree_s, M_s, qpos[1, t], xs_s, slope, icpt, ntr, lj)
                nq += 1
                if b >= 0:
                    w = icpt[b] + slope[b] * X[sd, t]
                    if w > v:
                        v = w
                        code = 2 * lj[b] + lsrc[b]
            cv[sd, t] = v
            if rec:
                rcv[sd, t] = code
            if code >= 0:
                improved = 1
        v = lo_bf[t]
        c = 0
        if bf[t - 1] > v:
            v = bf[t - 1]
            c = 1
        if cv[0, t] > v:
            v = cv[0, t]
            c = 2
        if cv[1, t] > v:
            v = cv[1, t]
            c = 3
        bf[t] = v
        if rec:
            rbf[t] = c
        if c != 0:
            improved = 1
        if t <= L and exe[t] and (mtm or t + h <= L + 1):
            for sd in range(2):
                e_v = lo_bf[t - 1]
                src = 0
                if lo_cv[1 - sd, t] > e_v:
                    e_v = lo_cv[1 - sd, t]
                    src = 1
                if not (e_v > 0.0):
                    continue
                x = e_v / (pe[sd, t] * (1.0 + fo[t]))
                q = np.floor(x * lotf + 1e-9) / lotf
                if q <= 0.0:
                    continue
                slope[nl] = q
                icpt[nl] = e_v - q * Y[sd, t]
                lj[nl] = t
                lside[nl] = sd
                lsrc[nl] = src
                nl += 1
    st[0] = nl
    st[1] = ins
    st[2] = improved
    st[3] = nq


@njit(cache=True, parallel=True)
def _wave(P, nblk, B, t0, L, h, exe, qpos, xs_l, xs_s, X, Y, pe, fo, lotf, BF, CV, rec, RBF, RCV,
          TL, TS, SL, IC, ntr, LJ, LSD, LSR, ST, mtm):
    """Layers 1..P of the stack (row 0 = the layer below, given). Layer i handles time block b at step
    i + b, after layer i - 1 finished block b in the previous step: the dependencies of the serial
    recursion are kept exactly (a layer reads only lower-layer values of minutes <= the current one)."""
    for step in range(nblk + P - 1):
        for i in prange(P):
            b = step - i
            if b >= 0 and b < nblk:
                tb0 = t0 + b * B
                tb1 = min(tb0 + B, L + 2)
                _block(tb0, tb1, b == 0, t0, L, h, exe, qpos, xs_l, xs_s, X, Y, pe, fo, lotf, BF[i], CV[i],
                       BF[i + 1], CV[i + 1], rec, RBF[i + 1], RCV[i + 1], TL[i], TS[i], SL[i], IC[i], ntr, LJ[i],
                       LSD[i], LSR[i], ST[i], mtm)


@njit(cache=True)
def _walk(k, t, kind, sd, a, SBF, SCV, SRBF, SRCV, out, nout):
    """Walk predecessors inside a segment stack (row r = layer a + r, row 0 = the checkpoint below).
    kind 0 flat, 1 exit. Appends (entry, exit, side_index, cash_before, cash_after, src) rows to out and
    returns the position once the walk leaves the segment (k <= a)."""
    while k > a:
        r = k - a
        if kind == 0:
            c = SRBF[r, t]
            if c == 0:
                k -= 1
            elif c == 1:
                t -= 1
            else:
                kind, sd = 1, c - 2
        else:
            code = SRCV[r, sd, t]
            if code < 0:
                k -= 1
                continue
            j = code >> 1
            src = code & 1
            cb = SCV[r - 1, 1 - sd, j] if src == 1 else SBF[r - 1, j - 1]
            out[nout, 0] = j
            out[nout, 1] = t
            out[nout, 2] = sd
            out[nout, 3] = cb
            out[nout, 4] = SCV[r, sd, t]
            out[nout, 5] = src
            nout += 1
            k -= 1
            if src == 0:
                kind, t = 0, j - 1
            else:
                kind, t, sd = 1, j, 1 - sd
    return k, t, kind, sd, nout


def _layer0(g: Grid, h: int, st: Start):
    n2 = g.n + 2
    L = g.L
    bf = np.full(n2, NEG_INF)
    cv = np.full((2, n2), NEG_INF)
    if st.side == 0:
        bf[st.t0 - 1:] = st.cash
        return bf, cv
    sd = 0 if st.side > 0 else 1
    icpt = st.cash - st.q * g.Y[sd, st.entry]
    e0 = max(st.t0, st.entry + h)
    idx = np.arange(e0, L + 2)
    ok = np.r_[g.exe[e0:L + 1], True] if e0 <= L + 1 else np.zeros(0, bool)
    idx = idx[ok]
    if g.mtm and (len(idx) == 0 or idx[-1] != L + 1):
        idx = np.r_[idx, L + 1]                 # valuation at the end whatever the remaining hold
    cv[sd, idx] = icpt + st.q * g.X[sd, idx]
    run = np.full(n2, NEG_INF)
    run[idx] = cv[sd, idx]
    bf[:] = np.maximum.accumulate(run)
    return bf, cv


@dataclass
class FamilySolution:
    K: int | None
    h_min: int
    objective: float
    trades: np.ndarray
    n_trades: int
    status: str                     # EXACT | TRIVIAL_FLAT | INFEASIBLE
    stats: dict
    detail: dict | None = None      # per trade: qty, cash_before, cash_after (solver arithmetic)
    init_exit: int | None = None    # exit index of the start position (open starts)
    meta: dict = field(default_factory=dict)


class _Bufs:
    """Per-slot layer state for P concurrent layers."""

    def __init__(self, g: Grid, P: int):
        nl = 2 * int(g.exe.sum()) + 3
        self.P = P
        self.SL, self.IC = np.zeros((P, nl)), np.zeros((P, nl))
        self.ntr = np.zeros(nl, np.int64)
        self.LJ = np.zeros((P, nl), np.int64)
        self.LSD, self.LSR = np.zeros((P, nl), np.int8), np.zeros((P, nl), np.int8)
        self.TL = np.full((P, 4 * len(g.xs_l)), -1, np.int64)
        self.TS = np.full((P, 4 * len(g.xs_s)), -1, np.int64)
        self.ST = np.zeros((P, 4), np.int64)
        self.queries = 0
        self.lines = 0


BLOCK = 8192


def _run_stack(g, h, t0, bufs, BF, CV, P, RBF=None, RCV=None):
    """Compute rows 1..P of the stacks BF/CV (row 0 given); returns the improved flag per layer."""
    nblk = max(1, -(-(g.L + 2 - t0) // BLOCK))
    rec = RBF is not None
    if not rec:
        RBF = np.zeros((P + 1, 1), np.int8)
        RCV = np.zeros((P + 1, 2, 1), np.int32)
    _wave(P, nblk, BLOCK, t0, g.L, h, g.exe, g.qpos, g.xs_l, g.xs_s, g.X, g.Y, g.pe, g.fo, g.lotf, BF, CV, rec,
          RBF, RCV, bufs.TL, bufs.TS, bufs.SL, bufs.IC, bufs.ntr, bufs.LJ, bufs.LSD, bufs.LSR, bufs.ST, g.mtm)
    bufs.queries += int(bufs.ST[:P, 3].sum())
    bufs.lines += int(bufs.ST[:P, 0].sum())
    return bufs.ST[:P, 2].copy()


class _Checkpoints:
    """Layer arrays every C layers; kept in RAM up to ram_mb, spilled to .npy files beyond (exact copies)."""

    def __init__(self, ram_mb: float, spill_dir=None):
        self.ram_mb, self.spill_dir, self.mem, self.files, self.used = ram_mb, spill_dir, {}, {}, 0.0

    def put(self, k, bf, cv):
        mb = (bf.nbytes + cv.nbytes) / 1e6
        if self.used + mb <= self.ram_mb or self.spill_dir is None:
            self.mem[k] = (bf.copy(), cv.copy())
            self.used += mb
        else:
            import tempfile
            from pathlib import Path
            Path(self.spill_dir).mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(suffix=f"_L{k}.npy", dir=self.spill_dir)
            import os
            os.close(fd)
            f = Path(name)
            np.save(f, np.vstack([bf[None, :], cv]))
            self.files[k] = f

    def get(self, k):
        if k in self.mem:
            return self.mem[k]
        a = np.load(self.files[k])
        return a[0].copy(), a[1:].copy()

    def close(self):
        for f in self.files.values():
            f.unlink(missing_ok=True)

    @property
    def n(self):
        return len(self.mem) + len(self.files)


def _solve_bounded(g: Grid, h: int, st: Start, r: int, stop_value: float | None, seg_mb: float,
                   progress=None, threads: int = 1, ckpt_ram_mb: float = 4000.0, spill_dir=None) -> FamilySolution:
    t_start = time.perf_counter()
    n2, L = g.n + 2, g.L
    P = max(1, min(threads, r))
    bufs = _Bufs(g, P)
    bf0, cv0 = _layer0(g, h, st)
    per_layer = n2 * (8 + 16 + 1 + 8)
    C = max(1, math.isqrt(max(r, 1)) + 1)
    C = int(max(1, min(C, seg_mb * 1e6 // per_layer)))
    ck = _Checkpoints(ckpt_ram_mb, spill_dir)
    ck.put(0, bf0, cv0)
    BF, CV = np.full((P + 1, n2), NEG_INF), np.full((P + 1, 2, n2), NEG_INF)
    BF[0], CV[0] = bf0, cv0
    kf, stop, k = 0, "budget", 0
    try:
        while k < r:
            pe = min(P, r - k)
            imp = _run_stack(g, h, st.t0, bufs, BF[:pe + 1], CV[:pe + 1], pe)
            last = 0
            for i in range(pe):
                kk = k + i + 1
                if not imp[i]:
                    stop = "saturated"
                    break
                last = i + 1
                if kk % C == 0:
                    ck.put(kk, BF[i + 1], CV[i + 1])
                if stop_value is not None and BF[i + 1, L + 1] >= stop_value:
                    stop = "unlimited_optimum_reached"
                    break
            kf = k + last
            BF[0], CV[0] = BF[last].copy(), CV[last].copy()
            if stop != "budget":
                break
            k += pe
            if progress:
                progress(k, r, time.perf_counter() - t_start)
        lo_bf = BF[0].copy()
        obj = float(lo_bf[L + 1])
        fwd_s = time.perf_counter() - t_start
        stats = {"layers": kf, "segment": C, "threads": P, "stop": stop, "forward_seconds": fwd_s,
                 "queries": bufs.queries, "lines_created": bufs.lines, "checkpoints": ck.n,
                 "checkpoint_spilled": len(ck.files), "segment_mb": (C + 1) * per_layer / 1e6}
        if not np.isfinite(obj):
            return FamilySolution(r, h, obj, _trades([]), 0, "INFEASIBLE", stats)
        del BF, CV
        # ---- reconstruction, one segment of layers at a time (top down), recomputed exactly
        rows = np.zeros((kf + 2, 6))
        nout = 0
        k, t, kind, sd = kf, L + 1, 0, 0
        while k > 0:
            a = C * ((k - 1) // C)
            b = min(a + C, kf)
            m = b - a
            SBF, SCV = np.full((m + 1, n2), NEG_INF), np.full((m + 1, 2, n2), NEG_INF)
            SRBF, SRCV = np.zeros((m + 1, n2), np.int8), np.full((m + 1, 2, n2), -1, np.int32)
            SBF[0], SCV[0] = ck.get(a)
            j = 0
            while j < m:
                pe = min(P, m - j)
                _run_stack(g, h, st.t0, bufs, SBF[j:j + pe + 1], SCV[j:j + pe + 1], pe, SRBF[j:j + pe + 1],
                           SRCV[j:j + pe + 1])
                j += pe
            if b == kf and not np.array_equal(SBF[m, :L + 2], lo_bf[:L + 2]):
                raise RuntimeError("segment recomputation differs from the forward pass")
            k, t, kind, sd, nout = _walk(k, t, kind, sd, a, SBF, SCV, SRBF, SRCV, rows, nout)
            del SBF, SCV, SRBF, SRCV
    finally:
        ck.close()
    init_exit = None
    if st.side != 0:
        sd0 = 0 if st.side > 0 else 1
        if kind == 1:
            init_exit = t
        else:                                   # flat in layer 0: the earliest best exit of the start position
            seg = cv0[sd0, :t + 1]
            init_exit = int(np.flatnonzero(seg == bf0[t])[0])
    rows = rows[:nout][::-1]
    tr = _trades([(int(j), int(e), 1 if int(s) == 0 else -1, int(e) == L + 1) for j, e, s, *_ in rows])
    detail = {"qty": np.array([qty(g, cb, int(s), int(j)) for j, e, s, cb, ca, src in rows]),
              "cash_before": rows[:, 3].copy(), "cash_after": rows[:, 4].copy()}
    stats["seconds"] = time.perf_counter() - t_start
    stats["reconstruct_seconds"] = stats["seconds"] - fwd_s
    return FamilySolution(r, h, obj, tr, len(tr), "EXACT", stats, detail, init_exit)


def solve_family(g: Grid, K: int | None, h_min: int, st: Start | None = None, seg_mb: float = 3000.0,
                 progress=None, threads: int = 1, ckpt_ram_mb: float = 4000.0, spill_dir=None) -> FamilySolution:
    """Exact optimum with at most K openings (None = unlimited) and the minimum hold h_min from `st`
    (default: flat with equity0 before the first possible fill)."""
    h = eff_hold(h_min)
    st = st or Start(t0=1, cash=g.equity0)
    t0 = time.perf_counter()
    if K is not None and K < 0:
        raise ValueError("K >= 0")
    if K == 0 and st.side == 0:
        return FamilySolution(0, h_min, st.cash, _trades([]), 0, "TRIVIAL_FLAT", {"seconds": 0.0, "layers": 0,
                                                                                 "stop": "K=0"},
                              {"qty": np.zeros(0), "cash_before": np.zeros(0), "cash_after": np.zeros(0)})
    obj_u, tr_u, ie_u, st_u = _solve_unlimited(g, h, st)
    t_u = time.perf_counter() - t0
    if K is None or (np.isfinite(obj_u) and len(tr_u) <= K):
        det = _detail_from_path(g, st, tr_u, ie_u)
        status = "EXACT" if np.isfinite(obj_u) else "INFEASIBLE"
        stats = dict(st_u, seconds=t_u, layers=None, stop="unlimited" if K is None else "unlimited_fits_budget",
                     unlimited_trades=len(tr_u), unlimited_objective=obj_u)
        return FamilySolution(K, h_min, obj_u, tr_u, len(tr_u), status, stats, det, ie_u)
    sol = _solve_bounded(g, h, st, K, obj_u, seg_mb, progress, threads, ckpt_ram_mb, spill_dir)
    sol.h_min = h_min
    sol.K = K
    sol.stats.update(unlimited_trades=len(tr_u), unlimited_objective=obj_u, unlimited_seconds=t_u)
    sol.stats["seconds"] = time.perf_counter() - t0
    return sol


TRADE_ROWS = TRADE_DTYPE


def _trades(rows) -> np.ndarray:
    return np.array(rows, dtype=TRADE_DTYPE)


def _detail_from_path(g: Grid, st: Start, trades: np.ndarray, init_exit: int | None) -> dict:
    """q / cash before / cash after of each trade of a continuation in the solver arithmetic."""
    cash = st.cash
    if st.side != 0:
        sd0 = 0 if st.side > 0 else 1
        cash = (st.cash - st.q * g.Y[sd0, st.entry]) + st.q * g.X[sd0, init_exit] if init_exit is not None             else np.nan
    qs, cbs, cas = [], [], []
    for tr in trades:
        sd = 0 if tr["side"] > 0 else 1
        q = qty(g, cash, sd, int(tr["entry"]))
        ca = (cash - q * g.Y[sd, tr["entry"]]) + q * g.X[sd, tr["exit"]]
        qs.append(q)
        cbs.append(cash)
        cas.append(ca)
        cash = ca
    return {"qty": np.array(qs), "cash_before": np.array(cbs), "cash_after": np.array(cas)}


# ---------------------------------------------------------------- decision states and action values
@dataclass(frozen=True)
class Decision:
    """Decision after the close of minute t (its fill would be the open of t + 1)."""
    t: int
    side: int            # 0 flat, +1 long, -1 short
    cash: float          # flat cash, or the cash before the entry of the open position
    q: float
    entry: int
    used: int            # openings used since the period start


def state_at(g: Grid, trades: np.ndarray, t: int, equity0: float | None = None) -> Decision:
    """State of a full path (from the period start) at the decision after the close of t, in the solver
    arithmetic: fills at opens <= t have happened."""
    cash = g.equity0 if equity0 is None else equity0
    used = 0
    for tr in trades:
        j, e, s = int(tr["entry"]), int(tr["exit"]), int(tr["side"])
        if j > t:
            break
        sd = 0 if s > 0 else 1
        q = qty(g, cash, sd, j)
        used += 1
        if e <= t:
            cash = (cash - q * g.Y[sd, j]) + q * g.X[sd, e]
        else:
            return Decision(t, s, cash, q, j, used)
    return Decision(t, 0, cash, 0.0, -1, used)


def legal_actions(g: Grid, d: Decision, K: int | None, h_min: int) -> list[dict]:
    """Legality of every action at decision d; post-action Start for the legal ones."""
    h = eff_hold(h_min)
    L = g.L
    f = d.t + 1
    left = None if K is None else K - d.used
    fill_ok = f <= L and bool(g.exe[f])
    out = []

    def row(a, ok, reason, start=None, used_after=d.used, pre=()):
        out.append({"action": a, "legal": ok, "reason": reason, "start": start, "used_after": used_after,
                    "pre": list(pre)})

    def open_ok(cash, sd, used):
        if not fill_ok:
            return "fill_not_executable", 0.0
        if K is not None and K - used <= 0:
            return "budget_exhausted", 0.0
        if f + h > L + 1 and not g.mtm:
            return "no_legal_exit_before_end", 0.0
        q = qty(g, cash, sd, f)
        if q <= 0:
            return "zero_qty", 0.0
        return "", q

    if d.side == 0:
        row("wait", True, "", Start(f + 1, 0, d.cash))
        for a, s in (("open_long", 1), ("open_short", -1)):
            sd = 0 if s > 0 else 1
            why, q = open_ok(d.cash, sd, d.used)
            row(a, not why, why, Start(f + 1, s, d.cash, q, f) if not why else None, d.used + 1)
    else:
        sd = 0 if d.side > 0 else 1
        row("hold", True, "", Start(f + 1, d.side, d.cash, d.q, d.entry))
        why = "" if fill_ok else "fill_not_executable"
        if not why and f - d.entry < h:
            why = "min_hold"
        c_after = (d.cash - d.q * g.Y[sd, d.entry]) + d.q * g.X[sd, f] if not why else np.nan
        row("close", not why, why, Start(f + 1, 0, c_after) if not why else None, d.used,
            pre=[(d.entry, f, d.side)] if not why else ())
        if why:
            row("reverse", False, why)
        else:
            why2, q2 = open_ok(c_after, 1 - sd, d.used)
            row("reverse", not why2, why2, Start(f + 1, -d.side, c_after, q2, f) if not why2 else None,
                d.used + 1, pre=[(d.entry, f, d.side)])
    return out


def action_values(g: Grid, d: Decision, K: int | None, h_min: int, seg_mb: float = 2000.0,
                  threads: int = 1) -> list[dict]:
    """Q_T(d, a) for every action: the best final equity after doing a now and continuing optimally
    (remaining budget, h_min, current q/entry/cash, the whole contract). Illegal actions carry a reason and
    no value. Each row also holds the continuation (for witnesses and the replay check)."""
    rows = legal_actions(g, d, K, h_min)
    ref = "wait" if d.side == 0 else "hold"
    for r_ in rows:
        r_["Q"], r_["log_Q"], r_["continuation"], r_["init_exit"], r_["seconds"] = np.nan, np.nan, None, None, 0.0
        if not r_["legal"]:
            continue
        st = r_["start"]
        left = None if K is None else K - r_["used_after"]
        sol = solve_family(g, left, h_min, st, seg_mb=seg_mb, threads=threads)
        r_["Q"] = sol.objective
        r_["log_Q"] = math.log(sol.objective / g.equity0) if sol.objective > 0 else -math.inf
        r_["continuation"] = sol.trades
        r_["init_exit"] = sol.init_exit
        r_["seconds"] = sol.stats.get("seconds", 0.0)
        r_["status"] = sol.status
    qref = next(x for x in rows if x["action"] == ref)
    for r_ in rows:
        if r_["legal"] and np.isfinite(r_["log_Q"]) and np.isfinite(qref["log_Q"]):
            r_["delta_log"] = r_["log_Q"] - qref["log_Q"]
            r_["rel_effect"] = math.expm1(r_["delta_log"])
        else:
            r_["delta_log"] = r_["rel_effect"] = np.nan
        r_["is_reference"] = r_["action"] == ref
    return rows


def full_path(prefix: np.ndarray, d: Decision, row: dict, L: int) -> np.ndarray:
    """Full path from the period start: closed trades of the prefix, the action at t + 1 and the optimal
    continuation of row (as returned by action_values)."""
    t = d.t
    out = [(int(x["entry"]), int(x["exit"]), int(x["side"]), bool(x["terminal"])) for x in prefix
           if int(x["exit"]) <= t]
    st = row["start"]
    a = row["action"]
    if a in ("close", "reverse"):
        out.append((d.entry, t + 1, d.side, False))
    if st.side != 0:
        ie = row["init_exit"]
        out.append((st.entry, ie, st.side, ie == L + 1))
    out += [(int(x["entry"]), int(x["exit"]), int(x["side"]), bool(x["terminal"])) for x in row["continuation"]]
    return _trades(out)


def global_admissible(Q: float, e_min: float) -> bool:
    """Global epsilon rule: an action is admissible iff an optimal continuation after it ends >= E_min
    (E_min = (1 - eps) * E_star fixed for the whole path; never renewed per decision)."""
    return bool(np.isfinite(Q) and Q >= e_min)
