"""Score v4 of one generator configuration (docs/feature_generators_contract.md §18-§20; instruction v4 §2-§5):

    score_v4(p) = s0 - max(0, s1, s2, s3)

s0 = the v3 set score (setgain-3.0 on the ranking schemes; loss adv-sq-minute-1.0, reference ref-hgb-3.0, corrections
corr-hist-3.0: unchanged) of the whole output set Z(p) on its own minutes; s1..s3 = the same score of the SAME columns
rolled jointly (circularly, NaN mask with the values) by three fixed distances o_1..o_3 over the development rows.
X = [BASE+, C], targets, masks, weights, block roles, F0 and the control corrections D_X stay in place and are shared
by the four evaluations (fitted once per stage); each shifted variant fits its own candidate correction D_XZ on its
shifted C rows (bin edges from its own C part) and is scored on its V rows. Negative values are kept; when every
shifted score is negative the penalty is 0 (never a bonus). Not a probability, not a p-value.

Fast correction (exact). The control D_X and a candidate D_XZ follow the same deterministic rules (columns X then Z,
strict improvement). As long as no Z column beats the control's best split at any node, the candidate tree IS the
control tree (same rows, same gradients, same leaves). `correction_fast` therefore replays the recorded control trees
and only builds Z histograms (same row order, same parent - left subtraction, same gain arithmetic) to test whether a
Z column would win; at the first tree where one does, that tree and all later trees are fitted by the unchanged v3
kernel `metric3._fit_tree`. Result: bitwise equal to `metric3.correction` (tested on synthetic and real data), cost
O(rows x |Z|) instead of O(rows x (|X| + |Z|)) for the trees replayed.
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
from numba import njit

from . import metric3

SCORE4_VERSION = "setgain-shift4-1.0"
METRIC4_VERSION = f"{SCORE4_VERSION}/{metric3.METRIC_VERSION}"
N_SHIFTS = 3
RANKING = ("ranking1", "ranking2")


# ------------------------------------------------------------------------------------------------ fixed shifts
def fixed_shifts(n: int, material: dict, k: int = N_SHIFTS, min_share: float = 0.1, exclude=()) -> list[int]:
    """k distinct circular shifts in [min_share n, (1 - min_share) n) (the v3 rule: at least 10% of the series, the
    mirror range at the other end excluded), drawn from a seed derived from `material` (Oracle, data, stage / BASE+,
    role); `exclude` = shifts already used (confirmation draws three OTHER distances). Raises if impossible."""
    lo, hi = max(1, int(min_share * n)), n - int(min_share * n)          # never the zero shift
    free = hi - lo - len([e for e in exclude if lo <= e < hi])
    if hi <= lo or free < k:
        raise ValueError(f"configuration error: cannot draw {k} distinct shifts in [{lo}, {hi}) of n={n} "
                         f"(excluded {len(exclude)})")
    h = hashlib.sha256(json.dumps(material, sort_keys=True).encode()).digest()
    rng = np.random.default_rng(np.random.SeedSequence([int.from_bytes(h[i:i + 4], "little") for i in range(0, 16, 4)]))
    out: list[int] = []
    ex = set(int(e) for e in exclude)
    while len(out) < k:
        o = int(rng.integers(lo, hi))
        if o in ex or o in out:
            continue
        out.append(o)
    return out


def combine(s: list) -> dict:
    """score_v4 from [s0, s1, s2, s3] (None = not defined -> no score)."""
    if any(v is None for v in s):
        return {"penalty": None, "score_v4": None}
    pen = max(0.0, *s[1:])
    return {"penalty": float(pen), "score_v4": float(s[0] - pen)}


# ------------------------------------------------------------------------------------------------ binning
@njit(cache=True, nogil=True)
def _codes_bl(x, e32, ne, miss, out, col):
    """= metric3._codes (code = number of edges < v, missing = `miss`) with a branchless search over the edges padded
    to 32 entries with +inf (ne <= 31 real edges)."""
    for i in range(x.shape[0]):
        v = x[i]
        if not np.isfinite(v):
            out[i, col] = miss
            continue
        lo = 0
        if v > e32[lo + 15]:
            lo += 16
        if v > e32[lo + 7]:
            lo += 8
        if v > e32[lo + 3]:
            lo += 4
        if v > e32[lo + 1]:
            lo += 2
        if v > e32[lo]:
            lo += 1
        out[i, col] = lo


def codes_matrix_fast(Xrows: np.ndarray, nc: int, bins: int) -> np.ndarray:
    """= metric3.codes_matrix(Xrows, arange(nc), bins) (edges = quantiles of rows 0..nc-1, numpy 'linear', unchanged;
    codes bitwise equal, tested)."""
    if bins > 32:
        return metric3.codes_matrix(Xrows, np.arange(nc), bins)
    n, k = Xrows.shape
    out = np.empty((n, k), np.uint8)
    e32 = np.empty(32)
    for j in range(k):
        col = np.ascontiguousarray(Xrows[:, j], dtype=np.float64)
        e = metric3.ref2.column_edges(col[:nc], bins)
        e32[:] = np.inf
        e32[:len(e)] = e
        _codes_bl(col, e32, len(e), bins, out, j)
    return out


# ------------------------------------------------------------------------------------------------ traced control
@njit(cache=True, nogil=True)
def _fit_tree_trace(Kx, nc, g, h, nb, depth, lam, lr, min_rows, max_delta, node_of, G, H, Cn, Gp, Hp, Cp,
                    s_col, s_thr, s_ml, t_best, t_par, t_GP, t_HP, t_CP):
    """metric3._fit_tree with Kz empty (identical arithmetic) that also records per node (heap order): best gain,
    parent score `par`, parent sums GP / HP (from column 0) and row count CP."""
    k = Kx.shape[1]
    A = g.shape[1]
    miss = nb - 1
    n_level = 1
    for t in range(nc):
        node_of[t] = 0
    GPa = np.zeros(A)
    HPa = np.zeros(A)
    GL = np.zeros(A)
    HL = np.zeros(A)
    for d in range(depth):
        base = n_level - 1
        for q in range(n_level):
            if d > 0 and q % 2 == 1:
                continue
            for j in range(k):
                for b in range(nb):
                    Cn[q, j, b] = 0
                    for a in range(A):
                        G[q, j, b, a] = 0.0
                        H[q, j, b, a] = 0.0
        for t in range(nc):
            q = node_of[t]
            if d > 0 and q % 2 == 1:
                continue
            for j in range(k):
                c = Kx[t, j]
                Cn[q, j, c] += 1
                for a in range(A):
                    G[q, j, c, a] += g[t, a]
                    H[q, j, c, a] += h[t, a]
        if d > 0:
            for q in range(1, n_level, 2):
                p = q // 2
                for j in range(k):
                    for b in range(nb):
                        Cn[q, j, b] = Cp[p, j, b] - Cn[q - 1, j, b]
                        for a in range(A):
                            G[q, j, b, a] = Gp[p, j, b, a] - G[q - 1, j, b, a]
                            H[q, j, b, a] = Hp[p, j, b, a] - H[q - 1, j, b, a]
        for q in range(n_level):
            for a in range(A):
                GPa[a] = 0.0
                HPa[a] = 0.0
            CP = 0
            for b in range(nb):
                CP += Cn[q, 0, b]
                for a in range(A):
                    GPa[a] += G[q, 0, b, a]
                    HPa[a] += H[q, 0, b, a]
            par = 0.0
            for a in range(A):
                if HPa[a] + lam > 0.0:
                    par += GPa[a] * GPa[a] / (HPa[a] + lam)
            best = 0.0
            bc, bt, bm = -1, -1, False
            for j in range(k):
                for a in range(A):
                    GL[a] = 0.0
                    HL[a] = 0.0
                CL = 0
                for t in range(nb - 2):
                    CL += Cn[q, j, t]
                    for a in range(A):
                        GL[a] += G[q, j, t, a]
                        HL[a] += H[q, j, t, a]
                    for ml in range(2):
                        cl = CL + (Cn[q, j, miss] if ml == 1 else 0)
                        cr = CP - cl
                        if cl < min_rows or cr < min_rows:
                            continue
                        tot = 0.0
                        for a in range(A):
                            gl = GL[a] + (G[q, j, miss, a] if ml == 1 else 0.0)
                            hl = HL[a] + (H[q, j, miss, a] if ml == 1 else 0.0)
                            gr = GPa[a] - gl
                            hr = HPa[a] - hl
                            if hl + lam > 0.0:
                                tot += gl * gl / (hl + lam)
                            if hr + lam > 0.0:
                                tot += gr * gr / (hr + lam)
                        gain = 0.5 * (tot - par)
                        if gain > best:
                            best = gain
                            bc, bt, bm = j, t, ml == 1
            s_col[base + q] = bc
            s_thr[base + q] = bt
            s_ml[base + q] = bm
            t_best[base + q] = best
            t_par[base + q] = par
            t_CP[base + q] = CP
            for a in range(A):
                t_GP[base + q, a] = GPa[a]
                t_HP[base + q, a] = HPa[a]
        for q in range(n_level):
            for j in range(k):
                for b in range(nb):
                    Cp[q, j, b] = Cn[q, j, b]
                    for a in range(A):
                        Gp[q, j, b, a] = G[q, j, b, a]
                        Hp[q, j, b, a] = H[q, j, b, a]
        for t in range(nc):
            q = node_of[t]
            c = s_col[base + q]
            if c < 0:
                node_of[t] = 2 * q
            else:
                code = Kx[t, c]
                left = s_ml[base + q] if code == miss else code <= s_thr[base + q]
                node_of[t] = 2 * q if left else 2 * q + 1
        n_level *= 2
    LG = np.zeros((n_level, A))
    LH = np.zeros((n_level, A))
    for t in range(nc):
        q = node_of[t]
        for a in range(A):
            LG[q, a] += g[t, a]
            LH[q, a] += h[t, a]
    leaf = np.zeros((n_level, A))
    for q in range(n_level):
        for a in range(A):
            v = -lr * LG[q, a] / (LH[q, a] + lam) if LH[q, a] + lam > 0.0 else 0.0
            if v > max_delta:
                v = max_delta
            elif v < -max_delta:
                v = -max_delta
            leaf[q, a] = v
    return leaf


@njit(cache=True, nogil=True)
def control_trace(Kx, nc, F0, y, m, w, trees, depth, nb, lam, lr, min_rows, max_delta):
    """Control correction D_X (= metric3.correction with Kz empty, bitwise) and its trace."""
    n = Kx.shape[0]
    A = F0.shape[1]
    k = Kx.shape[1]
    NI = 2 ** depth - 1
    D = np.zeros((n, A))
    g = np.zeros((nc, A))
    h = np.zeros((nc, A))
    nmax = 2 ** (depth - 1)
    G = np.zeros((nmax, k, nb, A))
    H = np.zeros((nmax, k, nb, A))
    Cn = np.zeros((nmax, k, nb), np.int64)
    Gp = np.zeros((nmax, k, nb, A))
    Hp = np.zeros((nmax, k, nb, A))
    Cp = np.zeros((nmax, k, nb), np.int64)
    node_of = np.zeros(nc, np.int64)
    T_col = np.full((trees, NI), -1, np.int64)
    T_thr = np.full((trees, NI), -1, np.int64)
    T_ml = np.zeros((trees, NI), np.bool_)
    T_leaf = np.zeros((trees, 2 ** depth, A))
    T_best = np.zeros((trees, NI))
    T_par = np.zeros((trees, NI))
    T_GP = np.zeros((trees, NI, A))
    T_HP = np.zeros((trees, NI, A))
    T_CP = np.zeros((trees, NI), np.int64)
    Kz0 = np.zeros((n, 0), np.uint8)
    for tr in range(trees):
        for i in range(nc):
            for a in range(A):
                if m[i, a]:
                    g[i, a] = 2.0 * w[i] * (F0[i, a] + D[i, a] - y[i, a])
                    h[i, a] = 2.0 * w[i]
                else:
                    g[i, a] = 0.0
                    h[i, a] = 0.0
        leaf = _fit_tree_trace(Kx, nc, g, h, nb, depth, lam, lr, min_rows, max_delta, node_of, G, H, Cn, Gp, Hp,
                               Cp, T_col[tr], T_thr[tr], T_ml[tr], T_best[tr], T_par[tr], T_GP[tr], T_HP[tr],
                               T_CP[tr])
        T_leaf[tr] = leaf
        metric3._apply_tree(Kx, Kz0, nb, depth, T_col[tr], T_thr[tr], T_ml[tr], leaf, D)
    return D, T_col, T_thr, T_ml, T_leaf, T_best, T_par, T_GP, T_HP, T_CP


# ------------------------------------------------------------------------------------------------ fast kernels
@njit(cache=True, nogil=True)
def _fit_tree8(Kx, Kz, nc, g, h, nb, depth, lam, lr, min_rows, max_delta, node_of, Hs, Hsp, s_col, s_thr, s_ml):
    """metric3._fit_tree, same arithmetic and order (bitwise equal, tested), with one interleaved histogram
    Hs[q, j, b, 8] = (G_0..2, H_0..2, row count, pad): one cache line per (node, column, bin) instead of three arrays;
    counts are exact integers in float64. A = 3 actions (unrolled)."""
    kx = Kx.shape[1]
    k = kx + Kz.shape[1]
    A = g.shape[1]
    miss = nb - 1
    n_level = 1
    for t in range(nc):
        node_of[t] = 0
    GPa = np.zeros(A)
    HPa = np.zeros(A)
    GL = np.zeros(A)
    HL = np.zeros(A)
    for d in range(depth):
        base = n_level - 1
        for q in range(n_level):
            if d > 0 and q % 2 == 1:
                continue
            for j in range(k):
                for b in range(nb):
                    for s in range(8):
                        Hs[q, j, b, s] = 0.0
        for t in range(nc):
            q = node_of[t]
            if d > 0 and q % 2 == 1:
                continue
            g0 = g[t, 0]; g1 = g[t, 1]; g2 = g[t, 2]
            h0 = h[t, 0]; h1 = h[t, 1]; h2 = h[t, 2]
            for j in range(kx):
                c = Kx[t, j]
                Hs[q, j, c, 0] += g0
                Hs[q, j, c, 1] += g1
                Hs[q, j, c, 2] += g2
                Hs[q, j, c, 3] += h0
                Hs[q, j, c, 4] += h1
                Hs[q, j, c, 5] += h2
                Hs[q, j, c, 6] += 1.0
            for j in range(kx, k):
                c = Kz[t, j - kx]
                Hs[q, j, c, 0] += g0
                Hs[q, j, c, 1] += g1
                Hs[q, j, c, 2] += g2
                Hs[q, j, c, 3] += h0
                Hs[q, j, c, 4] += h1
                Hs[q, j, c, 5] += h2
                Hs[q, j, c, 6] += 1.0
        if d > 0:
            for q in range(1, n_level, 2):
                p = q // 2
                for j in range(k):
                    for b in range(nb):
                        for s in range(7):
                            Hs[q, j, b, s] = Hsp[p, j, b, s] - Hs[q - 1, j, b, s]
        for q in range(n_level):
            for a in range(A):
                GPa[a] = 0.0
                HPa[a] = 0.0
            CP = 0.0
            for b in range(nb):
                CP += Hs[q, 0, b, 6]
                for a in range(A):
                    GPa[a] += Hs[q, 0, b, a]
                    HPa[a] += Hs[q, 0, b, 3 + a]
            par = 0.0
            for a in range(A):
                if HPa[a] + lam > 0.0:
                    par += GPa[a] * GPa[a] / (HPa[a] + lam)
            best = 0.0
            bc, bt, bm = -1, -1, False
            for j in range(k):
                for a in range(A):
                    GL[a] = 0.0
                    HL[a] = 0.0
                CL = 0.0
                for t in range(nb - 2):
                    CL += Hs[q, j, t, 6]
                    for a in range(A):
                        GL[a] += Hs[q, j, t, a]
                        HL[a] += Hs[q, j, t, 3 + a]
                    for ml in range(2):
                        cl = CL + (Hs[q, j, miss, 6] if ml == 1 else 0.0)
                        cr = CP - cl
                        if cl < min_rows or cr < min_rows:
                            continue
                        tot = 0.0
                        for a in range(A):
                            gl = GL[a] + (Hs[q, j, miss, a] if ml == 1 else 0.0)
                            hl = HL[a] + (Hs[q, j, miss, 3 + a] if ml == 1 else 0.0)
                            gr = GPa[a] - gl
                            hr = HPa[a] - hl
                            if hl + lam > 0.0:
                                tot += gl * gl / (hl + lam)
                            if hr + lam > 0.0:
                                tot += gr * gr / (hr + lam)
                        gain = 0.5 * (tot - par)
                        if gain > best:
                            best = gain
                            bc, bt, bm = j, t, ml == 1
            s_col[base + q] = bc
            s_thr[base + q] = bt
            s_ml[base + q] = bm
        for q in range(n_level):
            for j in range(k):
                for b in range(nb):
                    for s in range(7):
                        Hsp[q, j, b, s] = Hs[q, j, b, s]
        for t in range(nc):
            q = node_of[t]
            c = s_col[base + q]
            if c < 0:
                node_of[t] = 2 * q
            else:
                code = Kx[t, c] if c < kx else Kz[t, c - kx]
                left = s_ml[base + q] if code == miss else code <= s_thr[base + q]
                node_of[t] = 2 * q if left else 2 * q + 1
        n_level *= 2
    LG = np.zeros((n_level, A))
    LH = np.zeros((n_level, A))
    for t in range(nc):
        q = node_of[t]
        for a in range(A):
            LG[q, a] += g[t, a]
            LH[q, a] += h[t, a]
    leaf = np.zeros((n_level, A))
    for q in range(n_level):
        for a in range(A):
            v = -lr * LG[q, a] / (LH[q, a] + lam) if LH[q, a] + lam > 0.0 else 0.0
            if v > max_delta:
                v = max_delta
            elif v < -max_delta:
                v = -max_delta
            leaf[q, a] = v
    return leaf


@njit(cache=True, nogil=True)
def _apply_tree2(Kx, Kz, nb, depth, s_col, s_thr, s_ml, leaf, D):
    """metric3._apply_tree (same routing, same D += leaf order) without the per-row power."""
    kx = Kx.shape[1]
    miss = nb - 1
    for i in range(D.shape[0]):
        q = 0
        off = 0
        for d in range(depth):
            c = s_col[off + q]
            if c < 0:
                q = 2 * q
            else:
                code = Kx[i, c] if c < kx else Kz[i, c - kx]
                left = s_ml[off + q] if code == miss else code <= s_thr[off + q]
                q = 2 * q if left else 2 * q + 1
            off = 2 * off + 1
        for a in range(D.shape[1]):
            D[i, a] += leaf[q, a]


# ------------------------------------------------------------------------------------------------ Z pass + fast corr.
@njit(cache=True, nogil=True)
def _z_wins(Kx, Kz, nc, g, h, nb, depth, lam, min_rows, s_col, s_thr, s_ml, t_best, t_par, t_GP, t_HP, t_CP,
            node_of, HZ, HZp):
    """True if some Z column beats the recorded control split at some node of this (control) tree. Z histograms are
    built exactly as inside metric3._fit_tree (row order, right child = parent - left; interleaved layout of
    _fit_tree8), gains with the same arithmetic, the scan starting from the control's best gain of the node (Z
    columns follow X columns in the fixed order)."""
    kz = Kz.shape[1]
    A = g.shape[1]
    miss = nb - 1
    n_level = 1
    for t in range(nc):
        node_of[t] = 0
    GL = np.zeros(A)
    HL = np.zeros(A)
    for d in range(depth):
        base = n_level - 1
        for q in range(n_level):
            if d > 0 and q % 2 == 1:
                continue
            for j in range(kz):
                for b in range(nb):
                    for s in range(8):
                        HZ[q, j, b, s] = 0.0
        for t in range(nc):
            q = node_of[t]
            if d > 0 and q % 2 == 1:
                continue
            g0 = g[t, 0]
            g1 = g[t, 1]
            g2 = g[t, 2]
            h0 = h[t, 0]
            h1 = h[t, 1]
            h2 = h[t, 2]
            for j in range(kz):
                c = Kz[t, j]
                HZ[q, j, c, 0] += g0
                HZ[q, j, c, 1] += g1
                HZ[q, j, c, 2] += g2
                HZ[q, j, c, 3] += h0
                HZ[q, j, c, 4] += h1
                HZ[q, j, c, 5] += h2
                HZ[q, j, c, 6] += 1.0
        if d > 0:
            for q in range(1, n_level, 2):
                p = q // 2
                for j in range(kz):
                    for b in range(nb):
                        for s in range(7):
                            HZ[q, j, b, s] = HZp[p, j, b, s] - HZ[q - 1, j, b, s]
        for q in range(n_level):
            par = t_par[base + q]
            CP = float(t_CP[base + q])
            best = t_best[base + q]
            for j in range(kz):
                for a in range(A):
                    GL[a] = 0.0
                    HL[a] = 0.0
                CL = 0.0
                for t in range(nb - 2):
                    CL += HZ[q, j, t, 6]
                    for a in range(A):
                        GL[a] += HZ[q, j, t, a]
                        HL[a] += HZ[q, j, t, 3 + a]
                    for ml in range(2):
                        cl = CL + (HZ[q, j, miss, 6] if ml == 1 else 0.0)
                        cr = CP - cl
                        if cl < min_rows or cr < min_rows:
                            continue
                        tot = 0.0
                        for a in range(A):
                            gl = GL[a] + (HZ[q, j, miss, a] if ml == 1 else 0.0)
                            hl = HL[a] + (HZ[q, j, miss, 3 + a] if ml == 1 else 0.0)
                            gr = t_GP[base + q, a] - gl
                            hr = t_HP[base + q, a] - hl
                            if hl + lam > 0.0:
                                tot += gl * gl / (hl + lam)
                            if hr + lam > 0.0:
                                tot += gr * gr / (hr + lam)
                        gain = 0.5 * (tot - par)
                        if gain > best:
                            return True
        for q in range(n_level):
            for j in range(kz):
                for b in range(nb):
                    for s in range(7):
                        HZp[q, j, b, s] = HZ[q, j, b, s]
        for t in range(nc):
            q = node_of[t]
            c = s_col[base + q]
            if c < 0:
                node_of[t] = 2 * q
            else:
                code = Kx[t, c]
                left = s_ml[base + q] if code == miss else code <= s_thr[base + q]
                node_of[t] = 2 * q if left else 2 * q + 1
        n_level *= 2
    return False


@njit(cache=True, nogil=True)
def correction_fast(Kx, Kz, nc, F0, y, m, w, trees, depth, nb, lam, lr, min_rows, max_delta,
                    T_col, T_thr, T_ml, T_leaf, T_best, T_par, T_GP, T_HP, T_CP):
    """= metric3.correction(Kx, Kz, ...) bitwise: control trees are replayed while no Z column wins, later trees are
    fitted by _fit_tree8 (= metric3._fit_tree). Returns D, split columns [trees, 2**depth - 1] and the number of
    trees replayed from the control. A = 3."""
    n = Kx.shape[0]
    A = F0.shape[1]
    kz = Kz.shape[1]
    k = Kx.shape[1] + kz
    D = np.zeros((n, A))
    g = np.zeros((nc, A))
    h = np.zeros((nc, A))
    nmax = 2 ** (depth - 1)
    node_of = np.zeros(nc, np.int64)
    cols = np.full((trees, 2 ** depth - 1), -1, np.int64)
    HZ = np.zeros((nmax, kz, nb, 8))
    HZp = np.zeros((nmax, kz, nb, 8))
    on_path = True
    replayed = 0
    Hs = np.zeros((1, 1, 1, 8))
    Hsp = np.zeros((1, 1, 1, 8))
    for tr in range(trees):
        for i in range(nc):
            for a in range(A):
                if m[i, a]:
                    g[i, a] = 2.0 * w[i] * (F0[i, a] + D[i, a] - y[i, a])
                    h[i, a] = 2.0 * w[i]
                else:
                    g[i, a] = 0.0
                    h[i, a] = 0.0
        if on_path:
            win = False
            if kz > 0:
                win = _z_wins(Kx, Kz, nc, g, h, nb, depth, lam, min_rows, T_col[tr], T_thr[tr], T_ml[tr],
                              T_best[tr], T_par[tr], T_GP[tr], T_HP[tr], T_CP[tr], node_of, HZ, HZp)
            if not win:
                _apply_tree2(Kx, Kz, nb, depth, T_col[tr], T_thr[tr], T_ml[tr], T_leaf[tr], D)
                cols[tr] = T_col[tr]
                replayed += 1
                continue
            on_path = False
            Hs = np.zeros((nmax, k, nb, 8))
            Hsp = np.zeros((nmax, k, nb, 8))
        s_col = np.full(2 ** depth - 1, -1, np.int64)
        s_thr = np.full(2 ** depth - 1, -1, np.int64)
        s_ml = np.zeros(2 ** depth - 1, np.bool_)
        leaf = _fit_tree8(Kx, Kz, nc, g, h, nb, depth, lam, lr, min_rows, max_delta, node_of, Hs, Hsp, s_col, s_thr,
                          s_ml)
        _apply_tree2(Kx, Kz, nb, depth, s_col, s_thr, s_ml, leaf, D)
        cols[tr] = s_col
    return D, cols, replayed


# ------------------------------------------------------------------------------------------------ control states in RAM
@njit(cache=True, nogil=True)
def control_states(Kx, nc, F0, y, m, w, depth, nb, T_col, T_thr, T_ml, T_leaf):
    """Per control tree t: gradients g_t on C (as computed inside correction) and D before tree t (all rows);
    TD[trees] = final control D. Same arithmetic as correction_fast (kept in RAM once per stage)."""
    n = Kx.shape[0]
    A = F0.shape[1]
    trees = T_col.shape[0]
    Kz0 = np.zeros((n, 0), np.uint8)
    TG = np.zeros((trees, nc, A))
    TH = np.zeros((nc, A))
    TD = np.zeros((trees + 1, n, A))
    D = np.zeros((n, A))
    for i in range(nc):
        for a in range(A):
            TH[i, a] = 2.0 * w[i] if m[i, a] else 0.0
    for tr in range(trees):
        TD[tr] = D
        for i in range(nc):
            for a in range(A):
                if m[i, a]:
                    TG[tr, i, a] = 2.0 * w[i] * (F0[i, a] + D[i, a] - y[i, a])
        _apply_tree2(Kx, Kz0, nb, depth, T_col[tr], T_thr[tr], T_ml[tr], T_leaf[tr], D)
    TD[trees] = D
    return TG, TH, TD


@njit(cache=True, nogil=True)
def correction_fast2(Kx, Kz, nc, F0, y, m, w, trees, depth, nb, lam, lr, min_rows, max_delta,
                     T_col, T_thr, T_ml, T_leaf, T_best, T_par, T_GP, T_HP, T_CP, TG, TH, TD):
    """= correction_fast (= metric3.correction, bitwise) using the stored control gradients / states: replayed trees
    cost only the Z histogram test; at the first Z win the state D of the control before that tree is copied and the
    remaining trees are fitted by _fit_tree8. Returns D (None-equivalent empty array if every tree was replayed: the
    result is then the control itself), split columns, number of trees replayed."""
    n = Kx.shape[0]
    A = F0.shape[1]
    kz = Kz.shape[1]
    k = Kx.shape[1] + kz
    nmax = 2 ** (depth - 1)
    node_of = np.zeros(nc, np.int64)
    cols = np.full((trees, 2 ** depth - 1), -1, np.int64)
    HZ = np.zeros((nmax, kz, nb, 8))
    HZp = np.zeros((nmax, kz, nb, 8))
    start = trees
    for tr in range(trees):
        win = False
        if kz > 0:
            win = _z_wins(Kx, Kz, nc, TG[tr], TH, nb, depth, lam, min_rows, T_col[tr], T_thr[tr], T_ml[tr],
                          T_best[tr], T_par[tr], T_GP[tr], T_HP[tr], T_CP[tr], node_of, HZ, HZp)
        if win:
            start = tr
            break
        cols[tr] = T_col[tr]
    if start == trees:
        return np.zeros((0, A)), cols, trees
    D = TD[start].copy()
    g = TG[start].copy()
    h = TH
    Hs = np.zeros((nmax, k, nb, 8))
    Hsp = np.zeros((nmax, k, nb, 8))
    for tr in range(start, trees):
        if tr > start:
            for i in range(nc):
                for a in range(A):
                    if m[i, a]:
                        g[i, a] = 2.0 * w[i] * (F0[i, a] + D[i, a] - y[i, a])
                    else:
                        g[i, a] = 0.0
        s_col = np.full(2 ** depth - 1, -1, np.int64)
        s_thr = np.full(2 ** depth - 1, -1, np.int64)
        s_ml = np.zeros(2 ** depth - 1, np.bool_)
        leaf = _fit_tree8(Kx, Kz, nc, g, h, nb, depth, lam, lr, min_rows, max_delta, node_of, Hs, Hsp, s_col, s_thr,
                          s_ml)
        _apply_tree2(Kx, Kz, nb, depth, s_col, s_thr, s_ml, leaf, D)
        cols[tr] = s_col
    return D, cols, start


@njit(cache=True, nogil=True)
def correction_fast2p(Kx, Kz, nc, F0, y, m, w, trees, depth, nb, lam, lr, min_rows, max_delta,
                      T_col, T_thr, T_ml, T_leaf, T_best, T_par, T_GP, T_HP, T_CP, TG, TH, TD, HP):
    """Precision variant of correction_fast2 (instruction 2026-11-09 section 3; NOT the default): working gradients
    TG / TH in their own dtype (float32 copies of the control states) and Z / X histograms in the dtype of the
    prototype HP (float32 = 'hist-f32'; float64 sums of float32 gradients = 'mixed'). Split gains, leaves, D, loss and
    score stay float64 (same kernels _z_wins / _fit_tree8, compiled for these dtypes). Control flow = correction_fast2."""
    n = Kx.shape[0]
    A = F0.shape[1]
    kz = Kz.shape[1]
    k = Kx.shape[1] + kz
    nmax = 2 ** (depth - 1)
    node_of = np.zeros(nc, np.int64)
    cols = np.full((trees, 2 ** depth - 1), -1, np.int64)
    HZ = np.zeros((nmax, kz, nb, 8), HP.dtype)
    HZp = np.zeros((nmax, kz, nb, 8), HP.dtype)
    start = trees
    for tr in range(trees):
        win = False
        if kz > 0:
            win = _z_wins(Kx, Kz, nc, TG[tr], TH, nb, depth, lam, min_rows, T_col[tr], T_thr[tr], T_ml[tr],
                          T_best[tr], T_par[tr], T_GP[tr], T_HP[tr], T_CP[tr], node_of, HZ, HZp)
        if win:
            start = tr
            break
        cols[tr] = T_col[tr]
    if start == trees:
        return np.zeros((0, A)), cols, trees
    D = TD[start].copy()
    g = TG[start].copy()
    h = TH
    Hs = np.zeros((nmax, k, nb, 8), HP.dtype)
    Hsp = np.zeros((nmax, k, nb, 8), HP.dtype)
    for tr in range(start, trees):
        if tr > start:
            for i in range(nc):
                for a in range(A):
                    if m[i, a]:
                        g[i, a] = 2.0 * w[i] * (F0[i, a] + D[i, a] - y[i, a])
                    else:
                        g[i, a] = 0.0
        s_col = np.full(2 ** depth - 1, -1, np.int64)
        s_thr = np.full(2 ** depth - 1, -1, np.int64)
        s_ml = np.zeros(2 ** depth - 1, np.bool_)
        leaf = _fit_tree8(Kx, Kz, nc, g, h, nb, depth, lam, lr, min_rows, max_delta, node_of, Hs, Hsp, s_col, s_thr,
                          s_ml)
        _apply_tree2(Kx, Kz, nb, depth, s_col, s_thr, s_ml, leaf, D)
        cols[tr] = s_col
    return D, cols, start


# precision id -> (gradient dtype, histogram dtype); None = the default float64 path (correction_fast2)
PRECISIONS = {"cpu-f64": None, "hist-f32": ("float32", "float32"), "mixed": ("float32", "float64")}
FEATURE_DTYPES = ("float64", "float32")


# ------------------------------------------------------------------------------------------------ stage metric v4
class StageMetric4(metric3.StageMetric):
    """metric3.StageMetric (F0 per scheme, X codes, control corrections: unchanged) + control traces for the exact
    fast correction, the fixed shift sets and the v4 evaluation of one configuration (four variants)."""

    def __init__(self, *a, shift_material: dict | None = None, keep_states: bool = True, precision: str = "cpu-f64",
                 feature_dtype: str = "float64", **kw):
        """precision: 'cpu-f64' (default, bitwise v3) | 'hist-f32' | 'mixed' (correction_fast2p); feature_dtype:
        working dtype of the candidate columns Z (the evaluator casts Z once after generation; generator states stay
        float64). A non-default choice changes the scope (separate run keys / results)."""
        if precision not in PRECISIONS or feature_dtype not in FEATURE_DTYPES:
            raise ValueError(f"precision {precision!r} / feature_dtype {feature_dtype!r}")
        self.precision = "cpu-f64"
        self.feature_dtype = "float64"
        self.keep_states = bool(keep_states) or precision != "cpu-f64"
        super().__init__(*a, **kw)
        t0 = time.perf_counter()
        c = self.cc
        for r, s in self.schemes.items():
            CV = s["CV"]
            out = control_trace(s["Kx"], s["nc"], s["F0"], self.y[CV], self.m[CV], self.w[CV], int(c["trees"]),
                                int(c["depth"]), self.nb, float(c["lambda"]), float(c["learning_rate"]),
                                float(c["min_rows_leaf"]), float(c["max_delta"]))
            D = out[0]
            V0 = s["nc"]
            lc = metric3.loss_rows(s["F0"][V0:] + D[V0:], self.y[s["V"]], self.m[s["V"]], self.w[s["V"]])
            if not np.array_equal(lc, s["Lc_rows"]):                  # trace must be the v3 control, bitwise
                raise RuntimeError(f"control trace of {r} differs from the v3 control correction")
            s["trace"] = out[1:]
            if self.keep_states:                              # control gradients / states in RAM (exact replay)
                s["states"] = control_states(s["Kx"], s["nc"], s["F0"], self.y[CV], self.m[CV], self.w[CV],
                                             int(c["depth"]), self.nb, *out[1:5])
        self.timing["trace_s"] = time.perf_counter() - t0
        self.n_rows = self.y.shape[0]
        self.shifts = None
        self.confirm_shifts = None
        self.set_exec(precision, feature_dtype, material=shift_material)

    def set_exec(self, precision: str = "cpu-f64", feature_dtype: str = "float64", material: dict | None = None):
        """Switch the score arithmetic (precision measurement / runs with another execution id): rebuilds the working
        float32 control states and the scope. Not thread-safe (call between evaluations)."""
        if precision not in PRECISIONS or feature_dtype not in FEATURE_DTYPES:
            raise ValueError(f"precision {precision!r} / feature_dtype {feature_dtype!r}")
        if precision != "cpu-f64" and not all("states" in s for s in self.schemes.values()):
            raise ValueError("precision variants need the control states in RAM (keep_states)")
        self.precision = precision
        self.feature_dtype = feature_dtype
        for s in self.schemes.values():
            s.pop("states_p", None)
            if precision != "cpu-f64":
                gdt, hdt = PRECISIONS[precision]
                TG, TH, TD = s["states"]
                s["states_p"] = (TG.astype(gdt), TH.astype(gdt), TD, np.zeros(1, hdt))
        material = material if material is not None else getattr(self, "shift_material", None)
        if material is not None:
            self.set_shifts(material)

    def set_shifts(self, material: dict):
        self.shift_material = dict(material)
        self.shifts = fixed_shifts(self.n_rows, dict(material, role="ranking"))
        self.confirm_shifts = fixed_shifts(self.n_rows, dict(material, role="confirm"), exclude=self.shifts)
        sc = {"metric_key": self.key, "metric4": METRIC4_VERSION, "shifts": self.shifts,
              "confirm_shifts": self.confirm_shifts}
        if self.exec_id != "cpu-f64":                        # default scope unchanged (old results stay valid)
            sc["exec"] = self.exec_id
        self.scope = hashlib.sha1(json.dumps(sc, sort_keys=True).encode()).hexdigest()[:16]

    @property
    def exec_id(self) -> str:
        """Execution id of the score arithmetic: 'cpu-f64' = default v4 path; else e.g. 'hist-f32', 'mixed',
        'cpu-f64+zf32'."""
        e = self.precision
        return e if self.feature_dtype == "float64" else f"{e}+zf32"

    def _corr_fast(self, s, Kz, exact: bool = False):
        """exact=True: the float64 reference path (correction_fast2 on the float64 control states) whatever the
        working precision of this object - read-only, safe next to running working-precision evaluations."""
        c = self.cc
        CV = s["CV"]
        if "states_p" in s and not exact:
            D, cols, rep = correction_fast2p(s["Kx"], Kz, s["nc"], s["F0"], self.y[CV], self.m[CV], self.w[CV],
                                             int(c["trees"]), int(c["depth"]), self.nb, float(c["lambda"]),
                                             float(c["learning_rate"]), float(c["min_rows_leaf"]),
                                             float(c["max_delta"]), *s["trace"], *s["states_p"])
            if D.shape[0] == 0:
                D = s["states"][2][-1]
            return D, cols, rep
        if "states" in s:
            D, cols, rep = correction_fast2(s["Kx"], Kz, s["nc"], s["F0"], self.y[CV], self.m[CV], self.w[CV],
                                            int(c["trees"]), int(c["depth"]), self.nb, float(c["lambda"]),
                                            float(c["learning_rate"]), float(c["min_rows_leaf"]),
                                            float(c["max_delta"]), *s["trace"], *s["states"])
            if D.shape[0] == 0:                               # every tree replayed: the candidate IS the control
                D = s["states"][2][-1]
            return D, cols, rep
        return correction_fast(s["Kx"], Kz, s["nc"], s["F0"], self.y[CV], self.m[CV], self.w[CV], int(c["trees"]),
                               int(c["depth"]), self.nb, float(c["lambda"]), float(c["learning_rate"]),
                               float(c["min_rows_leaf"]), float(c["max_delta"]), *s["trace"])

    def evaluate_fast(self, Z: np.ndarray, z_names, roles=RANKING, shift: int = 0, fast: bool = True,
                      exact: bool = False) -> dict:
        """= metric3.StageMetric.evaluate (same fields, same values bitwise) with the exact fast correction."""
        t0 = time.perf_counter()
        res = {"schemes": {}, "z_columns": len(z_names), "shift": int(shift)}
        Lc = Lz = L0 = 0.0
        rep = 0
        for r in roles:
            s = self.schemes[r]
            CV = s["CV"]
            Zr = Z[(CV - shift) % Z.shape[0]] if shift else Z[CV]
            if fast:
                Kz_all = codes_matrix_fast(Zr, s["nc"], int(self.cc["bins"]))
            else:
                Kz_all = metric3.codes_matrix(np.ascontiguousarray(Zr), np.arange(s["nc"]), int(self.cc["bins"]))
            keep, dups, const = [], [], []
            seen = {}
            for j in range(Kz_all.shape[1]):
                col = np.ascontiguousarray(Kz_all[:, j])
                hsh = hashlib.sha1(col.tobytes()).hexdigest()
                if hsh in s["x_code_hash"]:
                    dups.append([z_names[j], "X:" + self.x_names[s["x_code_hash"][hsh]]])
                elif hsh in seen:
                    dups.append([z_names[j], "Z:" + z_names[seen[hsh]]])
                elif col.min() == col.max():
                    const.append(z_names[j])
                else:
                    seen[hsh] = j
                    keep.append(j)
            if keep:
                Kz = np.ascontiguousarray(Kz_all[:, keep])
                if fast:
                    D, cols, nrep = self._corr_fast(s, Kz, exact=exact)
                    rep += int(nrep)
                else:
                    D, cols = self._corr(s, Kz)
                V0 = s["nc"]
                yv, mv, wv = self.y[s["V"]], self.m[s["V"]], self.w[s["V"]]
                lz_rows = metric3.loss_rows(s["F0"][V0:] + D[V0:], yv, mv, wv)
                lz = float(lz_rows.sum())
                kx = s["Kx"].shape[1]
                z_used = sorted({z_names[keep[c - kx]] for c in cols.ravel() if c >= kx})
                splits = int((cols >= 0).sum())
                zsplits = int((cols >= kx).sum())
            else:
                lz, lz_rows, z_used, splits, zsplits = s["L_control"], s["Lc_rows"], [], s["control_splits"], 0
            res["schemes"][r] = {"V": s["sch"]["V"], "L_control": s["L_control"], "L_candidate": lz,
                                 "dL": s["L_control"] - lz,
                                 "score_block": (s["L_control"] - lz) / s["L_control"] if s["L_control"] > 0 else None,
                                 "z_kept": len(keep), "z_duplicates": dups, "z_constant": const,
                                 "splits": splits, "z_splits": zsplits, "z_used": z_used,
                                 "tail_share_top1pct": metric3.tail_share(lz_rows)}
            Lc += s["L_control"]
            Lz += lz
            L0 += s["L_zero"]
        tol = float(self.cfg["score"]["zero_control_rel_tol"])
        res["L_control"], res["L_candidate"], res["dL"] = Lc, Lz, Lc - Lz
        if Lc <= tol * L0 or Lc <= 0:
            res["status"] = "CONTROL_LOSS_ZERO"
            res["score"] = None
        else:
            res["status"] = "OK"
            res["score"] = (Lc - Lz) / Lc
        res["trees_replayed"] = rep
        res["seconds"] = time.perf_counter() - t0
        return res

    # ---- the four variants
    def variant_shift(self, v: int, confirm: bool = False) -> int:
        if v == 0:
            return 0
        return (self.confirm_shifts if confirm else self.shifts)[v - 1]

    def variant(self, Z, z_names, v: int, confirm: bool = False, exact: bool = False) -> dict:
        """exact=True: cpu-f64 reference arithmetic (verification of a winner of a working-precision run)."""
        roles = ("confirm",) if confirm else RANKING
        if exact and Z.dtype != np.float64:
            raise ValueError("float64 verification needs float64 feature columns")
        r = self.evaluate_fast(Z, z_names, roles=roles, shift=self.variant_shift(v, confirm), exact=exact)
        return {"v": v, "shift": r["shift"], "score": r["score"], "status": r["status"], "seconds": r["seconds"],
                "trees_replayed": r["trees_replayed"], "L_control": r["L_control"], "L_candidate": r["L_candidate"],
                "blocks": {k: x["score_block"] for k, x in r["schemes"].items()},
                "z_kept": {k: x["z_kept"] for k, x in r["schemes"].items()},
                "z_splits": {k: x["z_splits"] for k, x in r["schemes"].items()},
                "z_used": sorted({c for x in r["schemes"].values() for c in x["z_used"]}) if v == 0 else None}

    @staticmethod
    def assemble(variants: dict) -> dict:
        """variants {0..3: variant()} -> s0..s3, penalty, score_v4, status."""
        s = [variants[v]["score"] for v in range(N_SHIFTS + 1)]
        st = [variants[v]["status"] for v in range(N_SHIFTS + 1)]
        out = {"s": s, "shifts": [variants[v]["shift"] for v in range(N_SHIFTS + 1)],
               "variant_s": [variants[v]["seconds"] for v in range(N_SHIFTS + 1)]}
        out.update(combine(s))
        out["status"] = "OK" if all(x == "OK" for x in st) else next(x for x in st if x != "OK")
        return out

    def score_v4(self, Z, z_names, confirm: bool = False) -> dict:
        vs = {v: self.variant(Z, z_names, v, confirm) for v in range(N_SHIFTS + 1)}
        out = self.assemble(vs)
        out["variants"] = vs
        return out
