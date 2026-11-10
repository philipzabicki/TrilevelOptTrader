"""Relaxed backward DP (no lot rounding): exact upper bounds and greedy pointers for the action-value search.

docs/oracle_action_targets_contract.md §4. Same execution grid, costs, funding, h_min, budget counting and
terminal close as oracle_budget; the only difference is the sizing: q = cash / (pe * (1 + fee)) without the
floor to the lot. Then every trade multiplies the cash by a constant and the value of a flat state is
linear in its cash: V_R(flat, t, c, r) = c * F_r(t). The rounded problem is a restriction of the relaxed
one (the solver's q never exceeds cash / (pe * (1 + fee)) + 1e-14 BTC, covered by the search margin), so
c * F_r(t) bounds the exact value from above.

Backward recursion per layer r (r = remaining openings; reversal = one opening, close = none; unlimited =
one self-referencing layer), fill index t, side s (0 long / 1 short), Z_s(j) = A_s(j) - Y_s(j),
A_s(j) = pe_s(j) * (1 + fee_j):

    F_r(t)   = max(F_r(t + 1), O_r(0, t), O_r(1, t))                   flat before the fills of t
    O_r(s,j) = max_{e >= j + h} (Z_s(j) + X_s(e)) * W_{r-1}(s, e) / A_s(j)  open s at j (needs j + h <= L + 1)
    W_r(s,e) = max(F_r(e + 1), O_r(1 - s, e))                          just closed s at e (reversal: same open)
    F_r(L+2) = F_r(L+1) = 1, W_r(s, L + 1) = 1                         terminal close at the end of minute L

The max over exits is a Li Chao tree over the sorted Z values (lines slope W(e), value (z + X(e)) * W(e)),
filled backwards with the exits e = t + h. Greedy pointers (best exit Oe, reversal flag Wr, next entry nxt)
and the summed relative gain G of the greedy path (bound of its rounding loss, §4) are kept per node.

Layers are computed bottom-up with a wavefront over time blocks (layer i handles block b at step i + b,
blocks counted from the end): a layer reads the layer below only at exits e >= t + h, which that layer
finished one step earlier, so the result is identical for any thread count. Only a band of layers around the
reference's remaining budget is stored (band.py layout below); out of band the search falls back to the
unlimited bound (valid, looser)."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

NEG = -np.inf


# ---------------------------------------------------------------- Li Chao tree over z (max of (z + X[e]) * W[e])
@njit(cache=True, inline="always")
def _val(e, z, sd, X, Ws):
    return (z + X[sd, e]) * Ws[sd, e]


@njit(cache=True)
def _add(tree, node, lo, hi, e, sd, zs, X, Ws):
    while True:
        cur = tree[node]
        if cur < 0:
            tree[node] = e
            return
        mid = (lo + hi) >> 1
        a = _val(e, zs[mid], sd, X, Ws)
        b = _val(cur, zs[mid], sd, X, Ws)
        if a > b or (a == b and e < cur):
            tree[node] = e
            e, cur = cur, e
        if lo == hi:
            return
        a = _val(e, zs[lo], sd, X, Ws)
        b = _val(cur, zs[lo], sd, X, Ws)
        if a > b or (a == b and e < cur):
            node, hi = 2 * node, mid
            continue
        a = _val(e, zs[hi], sd, X, Ws)
        b = _val(cur, zs[hi], sd, X, Ws)
        if a > b or (a == b and e < cur):
            node, lo = 2 * node + 1, mid + 1
            continue
        return


@njit(cache=True)
def _query(tree, M, p, sd, zs, X, Ws):
    node, lo, hi = 1, 0, M - 1
    best = -1
    bv = 0.0
    z = zs[p]
    while True:
        cur = tree[node]
        if cur >= 0:
            v = _val(cur, z, sd, X, Ws)
            if best < 0 or v > bv or (v == bv and cur < best):
                best, bv = cur, v
        if lo == hi:
            return best
        mid = (lo + hi) >> 1
        if p <= mid:
            node, hi = 2 * node, mid
        else:
            node, lo = 2 * node + 1, mid + 1


# ---------------------------------------------------------------- one time block of one layer (backwards)
@njit(cache=True)
def _rblock(t_hi, t_lo, first, L, h, exe, X, A, Z, zl, zsh, zpos, Ws, Gws, F, O, Oe, W, Wr, nxt, Gf, Gw, tl, ts,
            pen, mtm):
    """Fill indices t in [t_lo, t_hi) from the top down. Ws / Gws: W and G of the layer below (the arrays of
    this layer itself in the unlimited mode). pen: multiplier of every opening (Lagrangian bound, 1 otherwise).
    mtm (terminal mtm_v2): the valuation exit L + 1 is open to every opening whatever h (inserted once, at the
    top), and an opening needs no exit before the end.
    Tie order: wait before opening, long before short; close to
    flat before reversal; earlier exit."""
    Ml = zl.shape[0]
    Ms = zsh.shape[0]
    if first:
        tl[:] = -1
        ts[:] = -1
        F[L + 2] = 1.0
        Gf[L + 2] = 0.0
        nxt[L + 2] = -1
    for t in range(t_hi - 1, t_lo - 1, -1):
        e = t + h
        if e <= L + 1 and (e == L + 1 or exe[e]) and not (mtm and e == L + 1):
            if Ws[0, e] > 0.0:
                _add(tl, 1, 0, Ml - 1, e, 0, zl, X, Ws)
            if Ws[1, e] > 0.0:
                _add(ts, 1, 0, Ms - 1, e, 1, zsh, X, Ws)
        O[0, t] = NEG
        O[1, t] = NEG
        Oe[0, t] = -1
        Oe[1, t] = -1
        if t <= L and exe[t] and (mtm or t + h <= L + 1):
            b = _query(tl, Ml, zpos[0, t], 0, zl, X, Ws)
            if b >= 0:
                O[0, t] = pen * (_val(b, Z[0, t], 0, X, Ws) / A[0, t])
                Oe[0, t] = b
            b = _query(ts, Ms, zpos[1, t], 1, zsh, X, Ws)
            if b >= 0:
                O[1, t] = pen * (_val(b, Z[1, t], 1, X, Ws) / A[1, t])
                Oe[1, t] = b
        if t == L + 1:
            for sd in range(2):
                W[sd, t] = 1.0
                Wr[sd, t] = 0
                Gw[sd, t] = 0.0
        elif t <= L and exe[t]:
            for sd in range(2):
                o = 1 - sd
                if O[o, t] > F[t + 1]:
                    W[sd, t] = O[o, t]
                    Wr[sd, t] = 1
                    eb = Oe[o, t]
                    g = (Z[o, t] + X[o, eb]) / A[o, t] - 1.0
                    Gw[sd, t] = max(g, 0.0) + Gws[o, eb]
                else:
                    W[sd, t] = F[t + 1]
                    Wr[sd, t] = 0
                    Gw[sd, t] = Gf[t + 1]
        else:
            W[0, t] = NEG
            W[1, t] = NEG
            Wr[0, t] = 0
            Wr[1, t] = 0
            Gw[0, t] = 0.0
            Gw[1, t] = 0.0
        v = F[t + 1]
        c = -1
        if O[0, t] > v:
            v = O[0, t]
            c = 0
        if O[1, t] > v:
            v = O[1, t]
            c = 1
        F[t] = v
        if c < 0:
            nxt[t] = nxt[t + 1]
            Gf[t] = Gf[t + 1]
        else:
            nxt[t] = 2 * t + c
            eb = Oe[c, t]
            g = (Z[c, t] + X[c, eb]) / A[c, t] - 1.0
            Gf[t] = max(g, 0.0) + Gws[c, eb]
        if mtm and t == L + 1:
            # after W(L + 1) of this iteration is set (the unlimited mode reads its own layer): no opening is
            # queried at L + 1, so every later t sees the valuation exit
            if Ws[0, t] > 0.0:
                _add(tl, 1, 0, Ml - 1, t, 0, zl, X, Ws)
            if Ws[1, t] > 0.0:
                _add(ts, 1, 0, Ms - 1, t, 1, zsh, X, Ws)


@njit(cache=True, parallel=True)
def _rwave(P, nblk, B, L, h, exe, X, A, Z, zl, zsh, zpos, Ws0, Gws0, FF, OO, OE, WW, WR, NX, GF, GW, TL, TS, mtm):
    """Layers 1..P of a stack (Ws0/Gws0 = the layer below the stack). Layer i handles block b (from the end)
    at step i + b, after layer i - 1 finished block b one step earlier."""
    for step in range(nblk + P - 1):
        for i in prange(P):
            b = step - i
            if b >= 0 and b < nblk:
                t_hi = L + 2 - b * B
                t_lo = max(1, t_hi - B)
                if i == 0:
                    _rblock(t_hi, t_lo, b == 0, L, h, exe, X, A, Z, zl, zsh, zpos, Ws0, Gws0, FF[i], OO[i], OE[i],
                            WW[i], WR[i], NX[i], GF[i], GW[i], TL[i], TS[i], 1.0, mtm)
                else:
                    _rblock(t_hi, t_lo, b == 0, L, h, exe, X, A, Z, zl, zsh, zpos, WW[i - 1], GW[i - 1], FF[i],
                            OO[i], OE[i], WW[i], WR[i], NX[i], GF[i], GW[i], TL[i], TS[i], 1.0, mtm)


@njit(cache=True)
def _rsecond(L, h, exe, X, A, Z, zl, zsh, zpos, Ws, Oe, O2, Oe2, tl, ts):
    """Second exit bound of every opening (s, j): O2 = max over exits e > Oe[s, j] (the best exit) of
    (Z_s(j) + X_s(e)) * Ws(s, e) / A_s(j); a held position whose best exit has passed is bounded by it."""
    n2 = O2.shape[1]
    Ml = zl.shape[0]
    Ms = zsh.shape[0]
    tl[:] = -1
    ts[:] = -1
    head = np.full((2, n2 + 1), -1, np.int64)
    nxt = np.full((2, n2), -1, np.int64)
    for sd in range(2):
        for j in range(n2):
            O2[sd, j] = NEG
            Oe2[sd, j] = -1
            e1 = Oe[sd, j]
            if e1 >= 0 and e1 + 1 <= L + 1:
                key = e1 + 1
                nxt[sd, j] = head[sd, key]
                head[sd, key] = j
    for e in range(L + 1, 0, -1):
        if e == L + 1 or exe[e]:
            if Ws[0, e] > 0.0:
                _add(tl, 1, 0, Ml - 1, e, 0, zl, X, Ws)
            if Ws[1, e] > 0.0:
                _add(ts, 1, 0, Ms - 1, e, 1, zsh, X, Ws)
        for sd in range(2):
            j = head[sd, e]
            while j >= 0:
                if sd == 0:
                    b = _query(tl, Ml, zpos[0, j], 0, zl, X, Ws)
                else:
                    b = _query(ts, Ms, zpos[1, j], 1, zsh, X, Ws)
                if b >= 0:
                    O2[sd, j] = _val(b, Z[sd, j], sd, X, Ws) / A[sd, j]
                    Oe2[sd, j] = b
                j = nxt[sd, j]


@njit(cache=True, parallel=True)
def _rsecond_stack(P, L, h, exe, X, A, Z, zl, zsh, zpos, Ws0, WW, OE, O2, OE2, TL, TS):
    for i in prange(P):
        if i == 0:
            _rsecond(L, h, exe, X, A, Z, zl, zsh, zpos, Ws0, OE[i], O2[i], OE2[i], TL[i], TS[i])
        else:
            _rsecond(L, h, exe, X, A, Z, zl, zsh, zpos, WW[i - 1], OE[i], O2[i], OE2[i], TL[i], TS[i])


# ---------------------------------------------------------------- prepared arrays
@dataclass
class RGrid:
    L: int
    n: int
    h: int
    exe: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    A: np.ndarray
    Z: np.ndarray
    zl: np.ndarray
    zsh: np.ndarray
    zpos: np.ndarray
    Xmax: np.ndarray          # suffix max of X over exit-capable minutes (incl. L + 1), per side
    lotf: float
    lotAmax: float            # lot * max(A): bound of the cash left uninvested by the floor
    mtm: bool = False         # terminal_semantics mtm_v2 (valuation at L + 1, no exit needed before the end)


def rgrid(g, h: int) -> RGrid:
    """From an oracle_budget.Grid (same arrays as the exact solver)."""
    n, L = g.n, g.L
    A = g.pe * (1.0 + g.fo[None, :])
    Z = A - g.Y
    m = np.zeros(n + 1, bool)
    m[:L + 1] = g.exe[:L + 1]
    zs, zpos = [], np.zeros((2, n + 1), np.int64)
    for sd in range(2):
        u = np.unique(Z[sd, m])
        zs.append(u)
        zpos[sd, m] = np.searchsorted(u, Z[sd, m])
    exit_ok = np.zeros(n + 2, bool)
    exit_ok[:L + 1] = g.exe[:L + 1]
    exit_ok[L + 1] = True
    Xmax = np.full((2, n + 3), NEG)
    for sd in range(2):
        xv = np.full(n + 3, NEG)
        xv[:L + 2] = np.where(exit_ok[:L + 2], g.X[sd, :L + 2], NEG)
        Xmax[sd] = np.maximum.accumulate(xv[::-1])[::-1]
    Amax = float(np.nanmax(A[:, m]))
    X = np.where(np.isfinite(g.X), g.X, 0.0)
    return RGrid(L, n, ob_eff(h), g.exe.astype(np.bool_), X, np.where(np.isfinite(g.Y), g.Y, 0.0),
                 np.where(np.isfinite(A), A, 1.0), np.where(np.isfinite(Z), Z, 0.0), zs[0], zs[1], zpos, Xmax,
                 g.lotf, Amax / g.lotf, bool(getattr(g, "mtm", False)))


def ob_eff(h: int) -> int:
    return max(1, int(h))


def _alloc(n2: int, P: int):
    return (np.full((P, n2), NEG), np.full((P, 2, n2), NEG), np.full((P, 2, n2), -1, np.int64),
            np.full((P, 2, n2), NEG), np.zeros((P, 2, n2), np.int8), np.full((P, n2), -1, np.int64),
            np.zeros((P, n2)), np.zeros((P, 2, n2)))


# ---------------------------------------------------------------- band storage
def _up32(x: np.ndarray) -> np.ndarray:
    """float32 copy rounded up (a bound stays a bound); exact zeros stay zero."""
    f = x.astype(np.float32)
    return np.where(f < x, np.nextafter(f, np.float32(np.inf)), f).astype(np.float32)


@dataclass
class Band:
    """Relaxed values of layers r in [0, R] (R = K; unlimited: one layer 0 over the whole range). Layer r is
    stored on the fill indices [lo[r], hi[r]] at offset base[r] (a band around the reference's remaining budget
    r_ref(t): r_ref(t) - B <= r <= r_ref(t) + Bu). W_r(s, e) = max(F_r(e + 1), O_r(1 - s, e)) is not stored."""
    unl: bool
    K: int
    lo: np.ndarray
    hi: np.ndarray
    base: np.ndarray
    F: np.ndarray             # [nidx]
    O: np.ndarray             # [nidx, 2] (per unit of cash, like F)
    Oe: np.ndarray            # [nidx, 2] int32 best exit of the opening
    nxt: np.ndarray           # [nidx] int32 2 * j + side of the next greedy entry from flat, -1 none
    Gf: np.ndarray            # [nidx] float32 (rounded up) summed relative gain of the greedy path from flat
    Gw: np.ndarray            # [nidx, 2] float32 (rounded up) same from "just closed side s"
    O2: np.ndarray            # [nidx, 2] bound of the exits after the best one (per unit)
    rref: np.ndarray          # reference's remaining budget per fill index
    B: int                    # band below the reference
    Bu: int                   # band above the reference
    lam: np.ndarray           # Lagrangian multipliers: V_r <= exp(lam * r) * V^lam (bound out of band)
    LF: np.ndarray            # [k, n2]    log F^lam
    LO: np.ndarray            # [k, n2, 2] log O^lam
    LW: np.ndarray            # [k, n2, 2] log W^lam
    BS: int = 0               # block length of the maxima below (aligned to the absolute fill index)
    XmaxB: np.ndarray = None  # [2, nblocks] max X over the exit-capable minutes of a block
    blo: np.ndarray = None    # per layer: first / last full block inside [lo, hi], offset into WmaxB / OmaxB
    bhi: np.ndarray = None
    bbase: np.ndarray = None
    WmaxB: np.ndarray = None  # [nbidx, 2] max W over the block
    OmaxB: np.ndarray = None  # [nbidx]    max over sides of O over the block
    stats: dict = None

    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in (self.F, self.O, self.Oe, self.nxt, self.Gf, self.Gw, self.O2, self.LF,
                                          self.LO, self.LW, self.WmaxB, self.OmaxB, self.XmaxB, self.lo, self.hi,
                                          self.base, self.rref)))


def band_limits(r_ref: np.ndarray, K: int, Bd: int, Bu: int, n2: int, margin: int):
    """Per layer r the fill-index interval where r_ref(t) - Bd <= r <= r_ref(t) + Bu (r_ref = remaining budget
    of the reference, non-increasing in t), widened by `margin` minutes."""
    lo = np.zeros(K + 1, np.int64)
    hi = np.zeros(K + 1, np.int64)
    neg = -r_ref                               # non-decreasing
    for r in range(K + 1):
        a = int(np.searchsorted(neg, -(r + Bd), side="left"))       # first t with r_ref(t) <= r + Bd
        b = int(np.searchsorted(neg, -(r - Bu), side="right")) - 1  # last t with r_ref(t) >= r - Bu
        lo[r] = max(0, a - margin)
        hi[r] = min(n2 - 1, max(b, a) + margin)
    return lo, hi


def _block_max(v: np.ndarray, start: int, BS: int, nb: int) -> np.ndarray:
    """Max of v (time axis 0, starting at absolute index start) over the aligned blocks [b*BS, (b+1)*BS) for
    b in [ceil(start/BS), ceil(start/BS) + nb)."""
    b0 = -(-start // BS)
    off = b0 * BS - start
    seg = v[off:off + nb * BS]
    return seg.reshape((nb, BS) + v.shape[1:]).max(axis=1)


def _w_of(rg: "RGrid", F: np.ndarray, O: np.ndarray, start: int) -> np.ndarray:
    """W of one stored layer segment (F[i], O[i] at fill index start + i): W(s, t) = max(F(t + 1), O(1 - s, t))
    at exit-capable t, 1 at L + 1; at the last index F(t + 1) is bounded by F(t) (F non-increasing in t)."""
    m = len(F)
    t = start + np.arange(m)
    Fn = np.r_[F[1:], F[-1:]]
    W = np.empty((m, 2))
    W[:, 0] = np.maximum(Fn, O[:, 1])
    W[:, 1] = np.maximum(Fn, O[:, 0])
    ok = np.zeros(m, bool)
    inr = t <= rg.L
    ok[inr] = rg.exe[t[inr]]
    W[~ok] = NEG
    W[t == rg.L + 1] = 1.0
    return W


def block_maxima(rg: "RGrid", bnd: Band, BS: int = 64) -> None:
    """Block maxima used by the search to skip blocks in which no live state can reach theta."""
    n2 = rg.n + 3
    nb_all = n2 // BS
    exit_ok = np.zeros(n2, bool)
    exit_ok[:rg.L + 1] = rg.exe[:rg.L + 1]
    exit_ok[rg.L + 1] = True
    Xv = np.full((n2, 2), NEG)
    Xv[:rg.L + 2] = np.where(exit_ok[:rg.L + 2, None], rg.X[:, :rg.L + 2].T, NEG)
    XmaxB = _block_max(Xv, 0, BS, nb_all).T.copy()
    R = len(bnd.lo)
    blo = np.zeros(R, np.int64)
    bhi = np.full(R, -1, np.int64)
    bbase = np.zeros(R, np.int64)
    Wm, Om = [], []
    tot = 0
    for r in range(R):
        lo_, hi_ = int(bnd.lo[r]), int(bnd.hi[r])
        b0 = -(-lo_ // BS)
        b1 = (hi_ + 1) // BS - 1
        bbase[r] = tot
        blo[r] = b0
        bhi[r] = b1
        nb = b1 - b0 + 1
        if nb <= 0:
            bhi[r] = b0 - 1
            continue
        o = int(bnd.base[r])
        F = bnd.F[o:o + hi_ - lo_ + 1]
        O = bnd.O[o:o + hi_ - lo_ + 1]
        Wm.append(_block_max(_w_of(rg, F, O, lo_), lo_, BS, nb))
        Om.append(_block_max(np.maximum(O[:, 0], O[:, 1]), lo_, BS, nb))
        tot += nb
    bnd.BS = BS
    bnd.XmaxB = XmaxB
    bnd.blo, bnd.bhi, bnd.bbase = blo, bhi, bbase
    bnd.WmaxB = np.concatenate(Wm) if Wm else np.full((1, 2), NEG)
    bnd.OmaxB = np.concatenate(Om) if Om else np.full(1, NEG)


def lagrange(rg: "RGrid", lams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unlimited relaxed DP with the factor exp(-lam) on every opening, per lam: log F, log O, log W. For any
    path with n <= r openings, value = value * exp(-lam n) * exp(lam n) <= V^lam * exp(lam r)."""
    n2 = rg.n + 3
    L, h = rg.L, rg.h
    k = len(lams)
    LF, LO, LW = np.full((k, n2), NEG), np.full((k, n2, 2), NEG), np.full((k, n2, 2), NEG)
    FF, OO, OE, WW, WR, NX, GF, GW = _alloc(n2, 1)
    TL = np.full((1, 4 * len(rg.zl)), -1, np.int64)
    TS = np.full((1, 4 * len(rg.zsh)), -1, np.int64)
    with np.errstate(divide="ignore"):
        for i, lam in enumerate(lams):
            FF[0][:] = NEG
            WW[0][:] = NEG
            _rblock(L + 2, 1, True, L, h, rg.exe, rg.X, rg.A, rg.Z, rg.zl, rg.zsh, rg.zpos, WW[0], GW[0], FF[0],
                    OO[0], OE[0], WW[0], WR[0], NX[0], GF[0], GW[0], TL[0], TS[0], math.exp(-lam), rg.mtm)
            LF[i] = np.log(np.maximum(FF[0], 0.0))
            LO[i] = np.log(np.maximum(OO[0], 0.0)).T
            LW[i] = np.log(np.maximum(WW[0], 0.0)).T
    return LF, LO, LW


LAMS = tuple(1e-5 * 2.0 ** k for k in range(17))


class _Store:
    """Compact band arrays filled layer by layer."""

    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi
        ln = hi - lo + 1
        self.base = np.r_[0, np.cumsum(ln)[:-1]].astype(np.int64)
        n = int(ln.sum())
        self.F, self.O = np.full(n, NEG), np.full((n, 2), NEG)
        self.Oe, self.nxt = np.full((n, 2), -1, np.int32), np.full(n, -1, np.int32)
        self.Gf, self.Gw = np.zeros(n, np.float32), np.zeros((n, 2), np.float32)
        self.O2 = np.full((n, 2), NEG)

    def keep(self, r, F, O, Oe, nx, Gf, Gw, O2):
        a, b, o = self.lo[r], self.hi[r] + 1, self.base[r]
        m_ = b - a
        self.F[o:o + m_] = F[a:b]
        self.O[o:o + m_] = O[:, a:b].T
        self.Oe[o:o + m_] = Oe[:, a:b].T
        self.nxt[o:o + m_] = nx[a:b]
        self.Gf[o:o + m_] = _up32(Gf[a:b])
        self.Gw[o:o + m_] = _up32(Gw[:, a:b].T)
        self.O2[o:o + m_] = O2[:, a:b].T


def greedy_path(rg: "RGrid", bnd: Band) -> np.ndarray:
    """Trades (entry, exit, side index) of the relaxed greedy path of an unlimited band from the period start."""
    out = []
    t = 1
    F, O, Oe, nx = bnd.F, bnd.O, bnd.Oe, bnd.nxt
    while t <= rg.L:
        x = int(nx[t])
        if x < 0:
            break
        j, s = x >> 1, x & 1
        while True:
            e = int(Oe[j, s])
            out.append((j, e, s))
            if e >= rg.L + 1:
                return np.array(out, np.int64)
            if O[e, 1 - s] > F[e + 1]:
                j, s = e, 1 - s
                continue
            t = e + 1
            break
    return np.array(out, np.int64).reshape(-1, 3)


def solve_relaxed(rg: "RGrid", K: int | None, r_ref: np.ndarray | None = None, B: int = 8, Bu: int = 128,
                  margin: int = 64, threads: int = 1, progress=None, lams=LAMS, pen: float = 1.0) -> Band:
    """Relaxed DP of (K, h) on the grid. K None: unlimited (one layer; pen = factor of every opening, 1 for
    the true relaxed values). r_ref: remaining budget of the reference per fill index (length n + 3),
    required for K."""
    t0 = time.perf_counter()
    n2 = rg.n + 3
    L, h = rg.L, rg.h
    blk = 8192
    nblk = max(1, -(-(L + 1) // blk))
    if K is None:
        FF, OO, OE, WW, WR, NX, GF, GW = _alloc(n2, 1)
        TL = np.full((1, 4 * len(rg.zl)), -1, np.int64)
        TS = np.full((1, 4 * len(rg.zsh)), -1, np.int64)
        _rblock(L + 2, 1, True, L, h, rg.exe, rg.X, rg.A, rg.Z, rg.zl, rg.zsh, rg.zpos, WW[0], GW[0], FF[0], OO[0],
                OE[0], WW[0], WR[0], NX[0], GF[0], GW[0], TL[0], TS[0], pen, rg.mtm)
        O2, OE2 = np.full((2, n2), NEG), np.full((2, n2), -1, np.int64)
        _rsecond(L, h, rg.exe, rg.X, rg.A, rg.Z, rg.zl, rg.zsh, rg.zpos, WW[0], OE[0], O2, OE2, TL[0], TS[0])
        st = _Store(np.array([0]), np.array([n2 - 1]))
        st.keep(0, FF[0], OO[0], OE[0], NX[0], GF[0], GW[0], O2)
        z1, z2 = np.full((1, 1), NEG), np.full((1, 1, 2), NEG)
        bnd = Band(True, 0, st.lo, st.hi, st.base, st.F, st.O, st.Oe, st.nxt, st.Gf, st.Gw, st.O2,
                   np.zeros(n2, np.int64), 0, 0, np.zeros(1), z1, z2, z2.copy(),
                   stats={"layers": 1, "threads": 1})
    else:
        if r_ref is None:
            raise ValueError("r_ref required for a budget")
        lo, hi = band_limits(r_ref, K, B, Bu, n2, margin)
        st = _Store(lo, hi)
        F0 = np.ones(n2)
        W0 = np.full((2, n2), NEG)
        ok = np.zeros(n2, bool)
        ok[:L + 1] = rg.exe[:L + 1]
        ok[L + 1] = True
        W0[:, ok] = 1.0
        st.keep(0, F0, np.full((2, n2), NEG), np.full((2, n2), -1, np.int64), np.full(n2, -1, np.int64),
                np.zeros(n2), np.zeros((2, n2)), np.full((2, n2), NEG))
        P = max(1, min(threads, K))
        FF, OO, OE, WW, WR, NX, GF, GW = _alloc(n2, P)
        TL = np.full((P, 4 * len(rg.zl)), -1, np.int64)
        TS = np.full((P, 4 * len(rg.zsh)), -1, np.int64)
        O2s, OE2s = np.full((P, 2, n2), NEG), np.full((P, 2, n2), -1, np.int64)
        Wlo, Glo = W0, np.zeros((2, n2))
        r = 0
        while r < K:
            pe = min(P, K - r)
            _rwave(pe, nblk, blk, L, h, rg.exe, rg.X, rg.A, rg.Z, rg.zl, rg.zsh, rg.zpos, Wlo, Glo, FF, OO, OE, WW,
                   WR, NX, GF, GW, TL, TS, rg.mtm)
            _rsecond_stack(pe, L, h, rg.exe, rg.X, rg.A, rg.Z, rg.zl, rg.zsh, rg.zpos, Wlo, WW, OE, O2s, OE2s, TL, TS)
            for i in range(pe):
                st.keep(r + i + 1, FF[i], OO[i], OE[i], NX[i], GF[i], GW[i], O2s[i])
            Wlo, Glo = WW[pe - 1].copy(), GW[pe - 1].copy()
            r += pe
            if progress:
                progress(r, K, time.perf_counter() - t0)
        del FF, OO, OE, WW, WR, NX, GF, GW, O2s, OE2s
        lam = np.asarray(lams, float)
        LF, LO, LW = lagrange(rg, lam)
        bnd = Band(False, K, st.lo, st.hi, st.base, st.F, st.O, st.Oe, st.nxt, st.Gf, st.Gw, st.O2,
                   r_ref.astype(np.int64), B, Bu, lam, LF, LO, LW,
                   stats={"layers": K, "band_down": B, "band_up": Bu, "margin": margin, "threads": P})
    block_maxima(rg, bnd)
    bnd.stats["seconds"] = time.perf_counter() - t0
    bnd.stats["bytes"] = bnd.nbytes()
    return bnd
