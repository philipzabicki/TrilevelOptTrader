"""Deterministic histogram gradient boosting for the soft 3-class cross-entropy of the v5 metric
(docs/feature_generators_soft_v5_contract.md §5; instruction 2026-11-14 section 8).

Model: two free logits u = (u_LONG, u_SHORT), logit FLAT = 0 (removes the non-identifiability of softmax). For one
minute with soft target q (float32 stored, used in float64, mass m = sum_c q_c, never renormalised):

    CE   = m * logsumexp(0, u_L, u_S) - q_L u_L - q_S u_S                      (= -sum_c q_c log softmax(z)_c)
    g    = [m p_L - q_L, m p_S - q_S]
    H    = m [[p_L (1 - p_L), -p_L p_S], [-p_L p_S, p_S (1 - p_S)]]           (exact, positive semi-definite)

Leaf / node step for sums (G, H) of its rows: A = H + lambda I (positive definite), Newton step d* = -A^-1 G. Cap rule
(stated, checked independently in the tests): if max(|d*_L|, |d*_S|) > cap, the step is scaled uniformly along the
Newton direction, d = d* cap / max|d*|; the regularised quadratic improvement of the CHOSEN step is

    imp(G, H) = -(G' d + 0.5 d' A d)  = (t - t^2 / 2) G' A^-1 G  with t = min(1, cap / max|d*|)  (>= 0: never worse
                                                                                                 than the zero step)
Split gain = imp(left) + imp(right) - imp(parent); a split is taken only if gain > best so far (strict; best starts
at 0 = no split) and both children have >= min_rows rows. Leaf value = learning_rate * d (cap applies before the
learning rate). No gamma. Missing values: their own code (nb - 1), tried right (ml = 0) then left (ml = 1).

Determinism: fixed row order, columns scanned in order (X then Z), thresholds ascending, strict improvement, no row /
column sampling, no seeds. F0 (the reference) builds its histograms in parallel over columns (no shared writes) and
reduces the per-column best splits serially in column order: identical for any thread count. The corrections run
single-threaded (nogil) and are parallelised over candidates / folds by the caller.

Exact fast correction (`candidate_fit`): the candidate D_XZ follows the control D_X while no Z column beats the
control's best split at any node of a tree (ties: X wins, strict improvement). The control trees are replayed with
only the Z histograms (same rows, same order, same parent sums, same arithmetic); at the first tree where a Z column
wins, that tree and all later ones are fitted in full on [X, Z]. Bitwise equal to the plain full fit (tested).
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange

GBDT5_VERSION = "gbdt-softce2-1.0"


# ------------------------------------------------------------------------------------------------ binning
def column_edges(v: np.ndarray, bins: int) -> np.ndarray:
    """Equal-frequency edges of the finite values (numpy quantile 'linear' at j / bins, j = 1..bins-1), unique."""
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.empty(0)
    return np.unique(np.quantile(v, np.linspace(0, 1, bins + 1)[1:-1], method="linear"))


@njit(cache=True, nogil=True)
def _codes_col(x, e, miss, out, col):
    ne = e.shape[0]
    for i in range(x.shape[0]):
        v = x[i]
        if not np.isfinite(v):
            out[i, col] = miss
            continue
        lo, hi = 0, ne
        while lo < hi:
            mid = (lo + hi) >> 1
            if v > e[mid]:
                lo = mid + 1
            else:
                hi = mid
        out[i, col] = lo


def codes(x: np.ndarray, edges: np.ndarray, bins: int, out: np.ndarray, col: int) -> None:
    """code = number of edges < v (0..len(edges) <= bins - 1); missing / non-finite = bins."""
    _codes_col(np.ascontiguousarray(x, dtype=np.float64), np.ascontiguousarray(edges, dtype=np.float64), bins, out,
               col)


# ------------------------------------------------------------------------------------------------ loss pieces
@njit(cache=True, nogil=True)
def _lse(uL, uS):
    mx = 0.0
    if uL > mx:
        mx = uL
    if uS > mx:
        mx = uS
    return mx + np.log(np.exp(-mx) + np.exp(uL - mx) + np.exp(uS - mx))


@njit(cache=True, nogil=True)
def ce_rows(F, q, out):
    """out[i] = CE of row i (float64): m * lse - q_L u_L - q_S u_S."""
    for i in range(F.shape[0]):
        uL = F[i, 0]
        uS = F[i, 1]
        m = q[i, 0] + q[i, 1] + q[i, 2]
        out[i] = m * _lse(uL, uS) - q[i, 1] * uL - q[i, 2] * uS


@njit(cache=True, nogil=True)
def ce_sum(F, q):
    s = 0.0
    for i in range(F.shape[0]):
        uL = F[i, 0]
        uS = F[i, 1]
        m = q[i, 0] + q[i, 1] + q[i, 2]
        s += m * _lse(uL, uS) - q[i, 1] * uL - q[i, 2] * uS
    return s


@njit(cache=True, nogil=True)
def ce_sum_off(F0, D, q):
    """sum_i CE(F0_i + D_i, q_i), sequential in row order."""
    s = 0.0
    for i in range(F0.shape[0]):
        uL = F0[i, 0] + D[i, 0]
        uS = F0[i, 1] + D[i, 1]
        m = q[i, 0] + q[i, 1] + q[i, 2]
        s += m * _lse(uL, uS) - q[i, 1] * uL - q[i, 2] * uS
    return s


@njit(cache=True, nogil=True)
def grad_hess(F0, D, q, g, h):
    """g[i] = (gL, gS), h[i] = (hLL, hLS, hSS) at F0 + D (D may have 0 rows = zero correction)."""
    useD = D.shape[0] > 0
    for i in range(F0.shape[0]):
        uL = F0[i, 0]
        uS = F0[i, 1]
        if useD:
            uL += D[i, 0]
            uS += D[i, 1]
        lse = _lse(uL, uS)
        pL = np.exp(uL - lse)
        pS = np.exp(uS - lse)
        m = q[i, 0] + q[i, 1] + q[i, 2]
        g[i, 0] = m * pL - q[i, 1]
        g[i, 1] = m * pS - q[i, 2]
        h[i, 0] = m * pL * (1.0 - pL)
        h[i, 1] = -m * pL * pS
        h[i, 2] = m * pS * (1.0 - pS)


@njit(cache=True, nogil=True)
def step(GL, GS, HLL, HLS, HSS, lam, cap):
    """(dL, dS, imp): regularised Newton step of the 2x2 system scaled to the cap, and its quadratic improvement."""
    a = HLL + lam
    b = HLS
    d = HSS + lam
    det = a * d - b * b
    if not det > 0.0:
        return 0.0, 0.0, 0.0
    dL = -(d * GL - b * GS) / det
    dS = -(a * GS - b * GL) / det
    mx = max(abs(dL), abs(dS))
    if mx > cap:
        t = cap / mx
        dL *= t
        dS *= t
    imp = -(GL * dL + GS * dS + 0.5 * (a * dL * dL + 2.0 * b * dL * dS + d * dS * dS))
    return dL, dS, imp


def init_logits(q: np.ndarray, pseudo: float = 0.5) -> np.ndarray:
    """F0 start: soft class frequencies of the train rows with pseudo count (initialisation only; q unchanged)."""
    s = q.astype(np.float64).sum(axis=0)
    p = (s + pseudo) / (s.sum() + 3 * pseudo)
    return np.array([np.log(p[1] / p[0]), np.log(p[2] / p[0])])


# ------------------------------------------------------------------------------------------------ tree (corrections)
@njit(cache=True, nogil=True)
def _split_search(Hs, q, k, nb, lam, cap, min_rows, GPa, best_in):
    """Best split over columns 0..k-1 of node q given parent sums GPa[0..5] (5 sums + count); returns
    (best, col, thr, ml). best_in = gain to beat (0 = no split)."""
    miss = nb - 1
    _, _, impP = step(GPa[0], GPa[1], GPa[2], GPa[3], GPa[4], lam, cap)
    CP = GPa[5]
    best = best_in
    bc, bt, bm = -1, -1, False
    for j in range(k):
        a0 = 0.0
        a1 = 0.0
        a2 = 0.0
        a3 = 0.0
        a4 = 0.0
        CL = 0.0
        for t in range(nb - 2):
            a0 += Hs[q, j, t, 0]
            a1 += Hs[q, j, t, 1]
            a2 += Hs[q, j, t, 2]
            a3 += Hs[q, j, t, 3]
            a4 += Hs[q, j, t, 4]
            CL += Hs[q, j, t, 5]
            for ml in range(2):
                if ml == 1:
                    l0 = a0 + Hs[q, j, miss, 0]
                    l1 = a1 + Hs[q, j, miss, 1]
                    l2 = a2 + Hs[q, j, miss, 2]
                    l3 = a3 + Hs[q, j, miss, 3]
                    l4 = a4 + Hs[q, j, miss, 4]
                    cl = CL + Hs[q, j, miss, 5]
                else:
                    l0 = a0
                    l1 = a1
                    l2 = a2
                    l3 = a3
                    l4 = a4
                    cl = CL
                cr = CP - cl
                if cl < min_rows or cr < min_rows:
                    continue
                _, _, il = step(l0, l1, l2, l3, l4, lam, cap)
                _, _, ir = step(GPa[0] - l0, GPa[1] - l1, GPa[2] - l2, GPa[3] - l3, GPa[4] - l4, lam, cap)
                gain = il + ir - impP
                if gain > best:
                    best = gain
                    bc, bt, bm = j, t, ml == 1
    return best, bc, bt, bm, impP


@njit(cache=True, nogil=True)
def _hist_level(Kx, Kz, nrows, g, h, node_of, Hs, Hsp, n_level, d, k, nb):
    kx = Kx.shape[1]
    for q in range(n_level):
        if d > 0 and q % 2 == 1:
            continue
        for j in range(k):
            for b in range(nb):
                for s in range(6):
                    Hs[q, j, b, s] = 0.0
    for t in range(nrows):
        q = node_of[t]
        if d > 0 and q % 2 == 1:
            continue
        g0 = g[t, 0]
        g1 = g[t, 1]
        h0 = h[t, 0]
        h1 = h[t, 1]
        h2 = h[t, 2]
        for j in range(k):
            c = Kx[t, j] if j < kx else Kz[t, j - kx]
            Hs[q, j, c, 0] += g0
            Hs[q, j, c, 1] += g1
            Hs[q, j, c, 2] += h0
            Hs[q, j, c, 3] += h1
            Hs[q, j, c, 4] += h2
            Hs[q, j, c, 5] += 1.0
    if d > 0:
        for q in range(1, n_level, 2):
            p = q // 2
            for j in range(k):
                for b in range(nb):
                    for s in range(6):
                        Hs[q, j, b, s] = Hsp[p, j, b, s] - Hs[q - 1, j, b, s]


@njit(cache=True, nogil=True)
def _route(Kx, Kz, nrows, node_of, s_col, s_thr, s_ml, base, nb):
    kx = Kx.shape[1]
    miss = nb - 1
    for t in range(nrows):
        q = node_of[t]
        c = s_col[base + q]
        if c < 0:
            node_of[t] = 2 * q
        else:
            code = Kx[t, c] if c < kx else Kz[t, c - kx]
            left = s_ml[base + q] if code == miss else code <= s_thr[base + q]
            node_of[t] = 2 * q if left else 2 * q + 1


@njit(cache=True, nogil=True)
def fit_tree(Kx, Kz, g, h, nb, depth, lam, lr, cap, min_rows, node_of, Hs, Hsp, s_col, s_thr, s_ml,
             t_best, t_GP, t_impP):
    """One correction tree on [Kx, Kz] (rows = all rows of the arrays). Records per node (heap order) the best gain,
    the parent sums (5 sums + count, from column 0) and the parent improvement. Returns the leaves (2^depth, 2)."""
    nrows = Kx.shape[0]
    k = Kx.shape[1] + Kz.shape[1]
    for t in range(nrows):
        node_of[t] = 0
    n_level = 1
    GPa = np.zeros(6)
    for d in range(depth):
        base = n_level - 1
        _hist_level(Kx, Kz, nrows, g, h, node_of, Hs, Hsp, n_level, d, k, nb)
        for q in range(n_level):
            for s in range(6):
                GPa[s] = 0.0
            for b in range(nb):
                for s in range(6):
                    GPa[s] += Hs[q, 0, b, s]
            best, bc, bt, bm, impP = _split_search(Hs, q, k, nb, lam, cap, min_rows, GPa, 0.0)
            s_col[base + q] = bc
            s_thr[base + q] = bt
            s_ml[base + q] = bm
            t_best[base + q] = best
            t_impP[base + q] = impP
            for s in range(6):
                t_GP[base + q, s] = GPa[s]
        for q in range(n_level):
            for j in range(k):
                for b in range(nb):
                    for s in range(6):
                        Hsp[q, j, b, s] = Hs[q, j, b, s]
        _route(Kx, Kz, nrows, node_of, s_col, s_thr, s_ml, base, nb)
        n_level *= 2
    LS = np.zeros((n_level, 5))
    for t in range(nrows):
        q = node_of[t]
        LS[q, 0] += g[t, 0]
        LS[q, 1] += g[t, 1]
        LS[q, 2] += h[t, 0]
        LS[q, 3] += h[t, 1]
        LS[q, 4] += h[t, 2]
    leaf = np.zeros((n_level, 2))
    for q in range(n_level):
        dL, dS, _ = step(LS[q, 0], LS[q, 1], LS[q, 2], LS[q, 3], LS[q, 4], lam, cap)
        leaf[q, 0] = lr * dL
        leaf[q, 1] = lr * dS
    return leaf


@njit(cache=True, nogil=True)
def apply_tree(Kx, Kz, zidx, nb, depth, s_col, s_thr, s_ml, leaf, D):
    """D[t] += leaf of row t. Z codes of row t are Kz[zidx[t]] (zidx empty -> Kz[t]): lets a shifted Z be applied
    without copying."""
    kx = Kx.shape[1]
    miss = nb - 1
    usez = zidx.shape[0] > 0
    for t in range(Kx.shape[0]):
        q = 0
        base = 0
        n_level = 1
        for d in range(depth):
            c = s_col[base + q]
            if c < 0:
                q = 2 * q
            else:
                if c < kx:
                    code = Kx[t, c]
                else:
                    code = Kz[zidx[t] if usez else t, c - kx]
                left = s_ml[base + q] if code == miss else code <= s_thr[base + q]
                q = 2 * q if left else 2 * q + 1
            base += n_level
            n_level *= 2
        D[t, 0] += leaf[q, 0]
        D[t, 1] += leaf[q, 1]


# ------------------------------------------------------------------------------------------------ control + candidate
@njit(cache=True, nogil=True)
def control_fit(Kx, F0, q, Kxv, trees, depth, nb, lam, lr, cap, min_rows):
    """Control correction D_X on the train rows (offset F0) and its trace / states:
    T_col / T_thr / T_ml / T_leaf (trees), T_best / T_GP / T_impP per node, TG / TH = gradients before each tree,
    TD = train correction before each tree (TD[trees] final), TDv = validation correction before each tree."""
    n = Kx.shape[0]
    nv = Kxv.shape[0]
    k = Kx.shape[1]
    NI = 2 ** depth - 1
    nmax = 2 ** (depth - 1)
    Kz0 = np.zeros((n, 0), np.uint8)
    Kz0v = np.zeros((nv, 0), np.uint8)
    noz = np.zeros(0, np.int64)
    T_col = np.full((trees, NI), -1, np.int64)
    T_thr = np.full((trees, NI), -1, np.int64)
    T_ml = np.zeros((trees, NI), np.bool_)
    T_leaf = np.zeros((trees, 2 ** depth, 2))
    T_best = np.zeros((trees, NI))
    T_GP = np.zeros((trees, NI, 6))
    T_impP = np.zeros((trees, NI))
    TG = np.zeros((trees, n, 2))
    TH = np.zeros((trees, n, 3))
    TD = np.zeros((trees + 1, n, 2))
    TDv = np.zeros((trees + 1, nv, 2))
    Hs = np.zeros((nmax, k, nb, 6))
    Hsp = np.zeros((nmax, k, nb, 6))
    node_of = np.zeros(n, np.int64)
    D = np.zeros((n, 2))
    Dv = np.zeros((nv, 2))
    for tr in range(trees):
        TD[tr] = D
        TDv[tr] = Dv
        grad_hess(F0, D, q, TG[tr], TH[tr])
        leaf = fit_tree(Kx, Kz0, TG[tr], TH[tr], nb, depth, lam, lr, cap, min_rows, node_of, Hs, Hsp, T_col[tr],
                        T_thr[tr], T_ml[tr], T_best[tr], T_GP[tr], T_impP[tr])
        T_leaf[tr] = leaf
        apply_tree(Kx, Kz0, noz, nb, depth, T_col[tr], T_thr[tr], T_ml[tr], leaf, D)
        apply_tree(Kxv, Kz0v, noz, nb, depth, T_col[tr], T_thr[tr], T_ml[tr], leaf, Dv)
    TD[trees] = D
    TDv[trees] = Dv
    return T_col, T_thr, T_ml, T_leaf, T_best, T_GP, T_impP, TG, TH, TD, TDv


@njit(cache=True, nogil=True)
def z_wins(Kx, Kz, g, h, nb, depth, lam, cap, min_rows, s_col, s_thr, s_ml, t_best, t_GP, node_of, HZ, HZp):
    """Does any Z column beat the control's best split at some node of this control tree (same rows, gradients,
    parent sums and arithmetic as the full fit)? Rows routed by the control splits."""
    nrows = Kx.shape[0]
    kz = Kz.shape[1]
    Kx0 = np.zeros((nrows, 0), np.uint8)
    for t in range(nrows):
        node_of[t] = 0
    n_level = 1
    GPa = np.zeros(6)
    for d in range(depth):
        base = n_level - 1
        _hist_level(Kx0, Kz, nrows, g, h, node_of, HZ, HZp, n_level, d, kz, nb)
        for q in range(n_level):
            for s in range(6):
                GPa[s] = t_GP[base + q, s]
            best, bc, bt, bm, impP = _split_search(HZ, q, kz, nb, lam, cap, min_rows, GPa, t_best[base + q])
            if bc >= 0:
                return True
        for q in range(n_level):
            for j in range(kz):
                for b in range(nb):
                    for s in range(6):
                        HZp[q, j, b, s] = HZ[q, j, b, s]
        _route(Kx, Kz, nrows, node_of, s_col, s_thr, s_ml, base, nb)
        n_level *= 2
    return False


@njit(cache=True, nogil=True)
def candidate_fit(Kx, Kz, F0, q, trees, depth, nb, lam, lr, cap, min_rows, T_col, T_thr, T_ml, T_best, T_GP, TG,
                  TH, TD):
    """Candidate correction D_XZ (exact fast path). Returns (start, C_col, C_thr, C_ml, C_leaf): trees < start are the
    control trees (start == trees: the candidate IS the control); trees >= start are stored in C_* (row tr)."""
    n = Kx.shape[0]
    k = Kx.shape[1] + Kz.shape[1]
    kz = Kz.shape[1]
    NI = 2 ** depth - 1
    nmax = 2 ** (depth - 1)
    node_of = np.zeros(n, np.int64)
    C_col = np.full((trees, NI), -1, np.int64)
    C_thr = np.full((trees, NI), -1, np.int64)
    C_ml = np.zeros((trees, NI), np.bool_)
    C_leaf = np.zeros((trees, 2 ** depth, 2))
    start = trees
    if kz > 0:
        HZ = np.zeros((nmax, kz, nb, 6))
        HZp = np.zeros((nmax, kz, nb, 6))
        for tr in range(trees):
            if z_wins(Kx, Kz, TG[tr], TH[tr], nb, depth, lam, cap, min_rows, T_col[tr], T_thr[tr], T_ml[tr],
                      T_best[tr], T_GP[tr], node_of, HZ, HZp):
                start = tr
                break
    if start == trees:
        return start, C_col, C_thr, C_ml, C_leaf
    D = TD[start].copy()
    g = TG[start].copy()
    h = TH[start].copy()
    Hs = np.zeros((nmax, k, nb, 6))
    Hsp = np.zeros((nmax, k, nb, 6))
    tb = np.zeros(NI)
    tg = np.zeros((NI, 6))
    ti = np.zeros(NI)
    noz = np.zeros(0, np.int64)
    for tr in range(start, trees):
        if tr > start:
            grad_hess(F0, D, q, g, h)
        leaf = fit_tree(Kx, Kz, g, h, nb, depth, lam, lr, cap, min_rows, node_of, Hs, Hsp, C_col[tr], C_thr[tr],
                        C_ml[tr], tb, tg, ti)
        C_leaf[tr] = leaf
        apply_tree(Kx, Kz, noz, nb, depth, C_col[tr], C_thr[tr], C_ml[tr], leaf, D)
    return start, C_col, C_thr, C_ml, C_leaf


@njit(cache=True, nogil=True)
def full_fit(Kx, Kz, F0, q, trees, depth, nb, lam, lr, cap, min_rows):
    """Plain correction on [Kx, Kz] without the replay (reference of the fast path; the control = Kz empty)."""
    n = Kx.shape[0]
    k = Kx.shape[1] + Kz.shape[1]
    NI = 2 ** depth - 1
    nmax = 2 ** (depth - 1)
    node_of = np.zeros(n, np.int64)
    C_col = np.full((trees, NI), -1, np.int64)
    C_thr = np.full((trees, NI), -1, np.int64)
    C_ml = np.zeros((trees, NI), np.bool_)
    C_leaf = np.zeros((trees, 2 ** depth, 2))
    D = np.zeros((n, 2))
    g = np.zeros((n, 2))
    h = np.zeros((n, 3))
    Hs = np.zeros((nmax, k, nb, 6))
    Hsp = np.zeros((nmax, k, nb, 6))
    tb = np.zeros(NI)
    tg = np.zeros((NI, 6))
    ti = np.zeros(NI)
    noz = np.zeros(0, np.int64)
    for tr in range(trees):
        grad_hess(F0, D, q, g, h)
        leaf = fit_tree(Kx, Kz, g, h, nb, depth, lam, lr, cap, min_rows, node_of, Hs, Hsp, C_col[tr], C_thr[tr],
                        C_ml[tr], tb, tg, ti)
        C_leaf[tr] = leaf
        apply_tree(Kx, Kz, noz, nb, depth, C_col[tr], C_thr[tr], C_ml[tr], leaf, D)
    return C_col, C_thr, C_ml, C_leaf, D


@njit(cache=True, nogil=True)
def predict_from(Kx, Kz, zidx, start, trees, depth, nb, C_col, C_thr, C_ml, C_leaf, D0, D):
    """D = D0 + trees start..trees-1 of the candidate (D0 = control state before `start`)."""
    for i in range(D.shape[0]):
        D[i, 0] = D0[i, 0]
        D[i, 1] = D0[i, 1]
    for tr in range(start, trees):
        apply_tree(Kx, Kz, zidx, nb, depth, C_col[tr], C_thr[tr], C_ml[tr], C_leaf[tr], D)


# ------------------------------------------------------------------------------------------------ F0 (parallel)
@njit(cache=True, parallel=True)
def _f0_hist(KT, rows, node_of, g, h, Hs, Hsp, n_level, d, nb):
    """Histograms of the (left / root) nodes over `rows`, parallel over columns; right siblings by subtraction."""
    k = KT.shape[0]
    for j in prange(k):
        for q in range(n_level):
            if d > 0 and q % 2 == 1:
                continue
            for b in range(nb):
                for s in range(6):
                    Hs[q, j, b, s] = 0.0
        for t in range(rows.shape[0]):
            i = rows[t]
            q = node_of[i]
            c = KT[j, i]
            Hs[q, j, c, 0] += g[i, 0]
            Hs[q, j, c, 1] += g[i, 1]
            Hs[q, j, c, 2] += h[i, 0]
            Hs[q, j, c, 3] += h[i, 1]
            Hs[q, j, c, 4] += h[i, 2]
            Hs[q, j, c, 5] += 1.0
        if d > 0:
            for q in range(1, n_level, 2):
                p = q // 2
                for b in range(nb):
                    for s in range(6):
                        Hs[q, j, b, s] = Hsp[p, j, b, s] - Hs[q - 1, j, b, s]
        for q in range(n_level):
            for b in range(nb):
                for s in range(6):
                    Hsp[q, j, b, s] = Hs[q, j, b, s]


@njit(cache=True, parallel=True)
def _f0_best(Hs, n_level, k, nb, lam, cap, min_rows, GP, BG, BT, BM):
    """Per (node, column) best split (same arithmetic as _split_search restricted to one column)."""
    miss = nb - 1
    for jj in prange(n_level * k):
        q = jj // k
        j = jj % k
        _, _, impP = step(GP[q, 0], GP[q, 1], GP[q, 2], GP[q, 3], GP[q, 4], lam, cap)
        CP = GP[q, 5]
        best = 0.0
        bt, bm = -1, False
        a0 = 0.0
        a1 = 0.0
        a2 = 0.0
        a3 = 0.0
        a4 = 0.0
        CL = 0.0
        for t in range(nb - 2):
            a0 += Hs[q, j, t, 0]
            a1 += Hs[q, j, t, 1]
            a2 += Hs[q, j, t, 2]
            a3 += Hs[q, j, t, 3]
            a4 += Hs[q, j, t, 4]
            CL += Hs[q, j, t, 5]
            for ml in range(2):
                if ml == 1:
                    l0 = a0 + Hs[q, j, miss, 0]
                    l1 = a1 + Hs[q, j, miss, 1]
                    l2 = a2 + Hs[q, j, miss, 2]
                    l3 = a3 + Hs[q, j, miss, 3]
                    l4 = a4 + Hs[q, j, miss, 4]
                    cl = CL + Hs[q, j, miss, 5]
                else:
                    l0 = a0
                    l1 = a1
                    l2 = a2
                    l3 = a3
                    l4 = a4
                    cl = CL
                cr = CP - cl
                if cl < min_rows or cr < min_rows:
                    continue
                _, _, il = step(l0, l1, l2, l3, l4, lam, cap)
                _, _, ir = step(GP[q, 0] - l0, GP[q, 1] - l1, GP[q, 2] - l2, GP[q, 3] - l3, GP[q, 4] - l4, lam, cap)
                gain = il + ir - impP
                if gain > best:
                    best = gain
                    bt, bm = t, ml == 1
        BG[q, j] = best
        BT[q, j] = bt
        BM[q, j] = bm


@njit(cache=True, parallel=True)
def _f0_gh(F, q, g, h):
    for i in prange(F.shape[0]):
        uL = F[i, 0]
        uS = F[i, 1]
        lse = _lse(uL, uS)
        pL = np.exp(uL - lse)
        pS = np.exp(uS - lse)
        m = q[i, 0] + q[i, 1] + q[i, 2]
        g[i, 0] = m * pL - q[i, 1]
        g[i, 1] = m * pS - q[i, 2]
        h[i, 0] = m * pL * (1.0 - pL)
        h[i, 1] = -m * pL * pS
        h[i, 2] = m * pS * (1.0 - pS)


@njit(cache=True, parallel=True)
def apply_tree_T(KT, depth, nb, s_col, s_thr, s_ml, leaf, F):
    """F[i] += leaf of row i; codes column-major KT[col, row]."""
    miss = nb - 1
    for i in prange(F.shape[0]):
        qn = 0
        base = 0
        n_level = 1
        for d in range(depth):
            c = s_col[base + qn]
            if c < 0:
                qn = 2 * qn
            else:
                code = KT[c, i]
                left = s_ml[base + qn] if code == miss else code <= s_thr[base + qn]
                qn = 2 * qn if left else 2 * qn + 1
            base += n_level
            n_level *= 2
        F[i, 0] += leaf[qn, 0]
        F[i, 1] += leaf[qn, 1]


def f0_fit(KT: np.ndarray, q: np.ndarray, init: np.ndarray, p: dict) -> dict:
    """Reference F0 on all rows of KT (column-major codes [k, n]); returns trees and the train logits F."""
    k, n = KT.shape
    depth, rounds, nb = int(p["depth"]), int(p["rounds"]), int(p["bins"]) + 1
    lam, lr, cap, min_rows = float(p["lambda"]), float(p["learning_rate"]), float(p["max_step"]), \
        float(p["min_rows_leaf"])
    NI = 2 ** depth - 1
    nmax = 2 ** (depth - 1)
    F = np.empty((n, 2))
    F[:, 0] = init[0]
    F[:, 1] = init[1]
    g = np.zeros((n, 2))
    h = np.zeros((n, 3))
    Hs = np.zeros((nmax, k, nb, 6))
    Hsp = np.zeros((nmax, k, nb, 6))
    T_col = np.full((rounds, NI), -1, np.int64)
    T_thr = np.full((rounds, NI), -1, np.int64)
    T_ml = np.zeros((rounds, NI), np.bool_)
    T_leaf = np.zeros((rounds, 2 ** depth, 2))
    all_rows = np.arange(n, dtype=np.int64)
    for r in range(rounds):
        _f0_gh(F, q, g, h)
        node_of = np.zeros(n, np.int64)
        n_level = 1
        for d in range(depth):
            base = n_level - 1
            rows = all_rows if d == 0 else all_rows[(node_of & 1) == 0]
            _f0_hist(KT, rows, node_of, g, h, Hs, Hsp, n_level, d, nb)
            GP = _col0_sums(Hs, n_level, nb)
            BG = np.zeros((n_level, k))
            BT = np.zeros((n_level, k), np.int64)
            BM = np.zeros((n_level, k), np.bool_)
            _f0_best(Hs, n_level, k, nb, lam, cap, min_rows, GP, BG, BT, BM)
            for qn in range(n_level):
                best, bc = 0.0, -1
                for j in range(k):                      # serial reduction in column order (strict improvement)
                    if BG[qn, j] > best:
                        best, bc = BG[qn, j], j
                T_col[r, base + qn] = bc
                T_thr[r, base + qn] = BT[qn, bc] if bc >= 0 else -1
                T_ml[r, base + qn] = BM[qn, bc] if bc >= 0 else False
            node_of = _f0_route(KT, node_of, T_col[r], T_thr[r], T_ml[r], base, nb)
            n_level *= 2
        T_leaf[r] = _f0_leaves(node_of, g, h, n_level, lam, lr, cap)
        apply_tree_T(KT, depth, nb, T_col[r], T_thr[r], T_ml[r], T_leaf[r], F)
    return {"T_col": T_col, "T_thr": T_thr, "T_ml": T_ml, "T_leaf": T_leaf, "init": np.asarray(init, np.float64),
            "depth": depth, "nb": nb, "F_train": F}


@njit(cache=True, nogil=True)
def _col0_sums(Hs, n_level, nb):
    GP = np.zeros((n_level, 6))
    for q in range(n_level):
        for b in range(nb):
            for s in range(6):
                GP[q, s] += Hs[q, 0, b, s]
    return GP


@njit(cache=True, parallel=True)
def _f0_route(KT, node_of, s_col, s_thr, s_ml, base, nb):
    miss = nb - 1
    out = np.empty_like(node_of)
    for i in prange(node_of.shape[0]):
        q = node_of[i]
        c = s_col[base + q]
        if c < 0:
            out[i] = 2 * q
        else:
            code = KT[c, i]
            left = s_ml[base + q] if code == miss else code <= s_thr[base + q]
            out[i] = 2 * q if left else 2 * q + 1
    return out


@njit(cache=True, nogil=True)
def _f0_leaves(node_of, g, h, n_leaf, lam, lr, cap):
    LS = np.zeros((n_leaf, 5))
    for i in range(node_of.shape[0]):
        q = node_of[i]
        LS[q, 0] += g[i, 0]
        LS[q, 1] += g[i, 1]
        LS[q, 2] += h[i, 0]
        LS[q, 3] += h[i, 1]
        LS[q, 4] += h[i, 2]
    leaf = np.zeros((n_leaf, 2))
    for q in range(n_leaf):
        dL, dS, _ = step(LS[q, 0], LS[q, 1], LS[q, 2], LS[q, 3], LS[q, 4], lam, cap)
        leaf[q, 0] = lr * dL
        leaf[q, 1] = lr * dS
    return leaf


def f0_predict(model: dict, KT: np.ndarray) -> np.ndarray:
    n = KT.shape[1]
    F = np.empty((n, 2))
    F[:, 0] = model["init"][0]
    F[:, 1] = model["init"][1]
    for r in range(model["T_col"].shape[0]):
        apply_tree_T(KT, model["depth"], model["nb"], model["T_col"][r], model["T_thr"][r], model["T_ml"][r],
                     model["T_leaf"][r], F)
    return F
