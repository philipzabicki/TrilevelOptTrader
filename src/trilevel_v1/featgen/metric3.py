"""Set metric v3 (docs/feature_generators_contract.md §6-§8): loss adv-sq-minute-1.0, reference F0 (ref-hgb-3.0),
control / candidate histogram corrections (corr-hist-3.0) and the score setgain-3.0.

Loss. y[i,a] = Q_log(i,a) - Q_log(i,KEEP) for the non-KEEP actions a (close, to_long, to_short); m[i,a] = legal with
an exact target; k_i = sum_a m[i,a]; rows with k_i = 0 are outside the fixed mask. Per minute
    L_i = (1/k_i) sum_a m[i,a] (F[i,a] - y[i,a])^2,     L = sum_i L_i     (equal weight per minute)
    g[i,a] = dL/dF[i,a] = 2 m[i,a] (F[i,a] - y[i,a]) / k_i,   h[i,a] = d2L/dF[i,a]^2 = 2 m[i,a] / k_i
(off-diagonal second derivatives are 0: the loss is separable over actions). Illegal actions have m = 0.

Reference F0. Deterministic histogram gradient boosting of featgen/reference.py (kernels reused unchanged: vector
leaves over the 3 actions, diagonal Newton gain, no sampling, ties by (column, threshold) order), here with the
minute weights above. For every evaluation scheme (R, C, V) one F0 is fitted on the R blocks (rows ending `embargo`
minutes before C, bin edges from R) and predicted on C and V; cached on disk by the actual inputs.

Corrections. With F0 frozen: D_X sees X = [BASE+, C] only, D_XZ sees [X, Z]; both are `trees` boosted trees of depth
`depth` on `bins` quantile bins (edges from C), fitted on C starting from correction 0, each tree on the gradients at
F0 + current correction (updated residuals), leaf -lr G/(H+lambda) clipped to +-max_delta. Identical budget and
rules; the only difference is the access to Z. Ties: strict improvement, columns in the fixed order X then Z,
thresholds ascending, missing right before missing left -> a Z column with the same codes as an X column can never
be chosen over it (and is removed beforehand anyway: dedup by codes incl. the missing mask).
Histograms: per level, left children are built from their rows and right children by subtraction from the parent
(exact zero when a parent did not split); float64 sums; one thread per correction (kernels release the GIL, no
nested parallelism inside the worker threads).

Score. score = (sum_V L_control - sum_V L_candidate) / sum_V L_control over the V blocks of the ranking schemes;
confirmation = same formula on the confirm scheme. CONTROL_LOSS_ZERO when sum_V L_control <= tol * sum_V L(F=0).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from numba import njit

from . import reference as ref2

LOSS_VERSION = "adv-sq-minute-1.0"
REFERENCE_VERSION = "ref-hgb-3.0"
CORRECTION_VERSION = "corr-hist-3.0"
SCORE_VERSION = "setgain-3.0"
METRIC_VERSION = f"{SCORE_VERSION}/{LOSS_VERSION}/{REFERENCE_VERSION}/{CORRECTION_VERSION}"


# ------------------------------------------------------------------------------------------------ loss
def minute_weights(m: np.ndarray) -> np.ndarray:
    k = m.sum(axis=1)
    return np.where(k > 0, 1.0 / np.maximum(k, 1), 0.0)


def loss_rows(F, y, m, w) -> np.ndarray:
    d = np.where(m, F - y, 0.0)
    return w * (d * d).sum(axis=1)


def loss(F, y, m, w) -> float:
    return float(loss_rows(F, y, m, w).sum())


def grad_hess(F, y, m, w):
    ww = np.broadcast_to(w[:, None], F.shape)
    g = np.where(m, 2.0 * ww * (F - y), 0.0)
    h = np.where(m, 2.0 * ww, 0.0)
    return g, h


def tail_share(lr: np.ndarray, q: float = 0.01) -> float | None:
    """Share of the summed loss carried by the top q fraction of minutes (heavy-tail diagnostic)."""
    if lr.size == 0 or lr.sum() <= 0:
        return None
    k = max(1, int(np.ceil(q * lr.size)))
    return float(np.sort(lr)[-k:].sum() / lr.sum())


# ------------------------------------------------------------------------------------------------ binning
@njit(cache=True, nogil=True)
def _codes(x, edges, miss, out, col):
    ne = edges.shape[0]
    for i in range(x.shape[0]):
        v = x[i]
        if not np.isfinite(v):
            out[i, col] = miss
            continue
        lo, hi = 0, ne
        while lo < hi:
            mid = (lo + hi) >> 1
            if v > edges[mid]:
                lo = mid + 1
            else:
                hi = mid
        out[i, col] = lo


def codes_matrix(Xrows: np.ndarray, fit_rows: np.ndarray, bins: int) -> np.ndarray:
    """uint8 codes of Xrows [n, k]; edges = quantiles of each column on Xrows[fit_rows]; finite 0..bins-1, missing =
    bins (serial: safe inside worker threads)."""
    n, k = Xrows.shape
    out = np.empty((n, k), np.uint8)
    for j in range(k):
        col = np.ascontiguousarray(Xrows[:, j], dtype=np.float64)
        e = ref2.column_edges(col[fit_rows], bins)
        _codes(col, np.ascontiguousarray(e, dtype=np.float64), bins, out, j)
    return out


# ------------------------------------------------------------------------------------------------ reference F0
def fit_reference(codes, nbin, y, m, w, p) -> dict:
    """Weighted version of reference.fit_gbdt on all rows of `codes` (training rows already selected)."""
    A = y.shape[1]
    lam, lr, depth, rounds, min_rows = (float(p["lambda"]), float(p["learning_rate"]), int(p["depth"]),
                                        int(p["rounds"]), float(p["min_rows_leaf"]))
    n, k = codes.shape
    rows = np.arange(n, dtype=np.int64)
    F = np.zeros((n, A))
    G = np.zeros((2 ** depth, k, ref2.NB, A))
    Hh = np.zeros((2 ** depth, k, ref2.NB, A))
    C = np.zeros((2 ** depth, k, ref2.NB))
    trees = []
    for _ in range(rounds):
        g, h = grad_hess(F, y, m, w)
        node_of = np.zeros(n, np.int64)
        splits = []
        n_level = 1
        for _d in range(depth):
            ref2._level_hist(codes, rows, node_of, n_level, g, h, G, Hh, C)
            lev = []
            for q in range(n_level):
                _gain, c, t, ml = ref2._best_split(G[q], Hh[q], C[q], nbin, lam, min_rows)
                lev.append((c, t, ml) if c >= 0 else (-1, -1, False))
            splits.append(lev)
            node_of = ref2._route(codes, rows, node_of, np.array([s[0] for s in lev], np.int64),
                                  np.array([s[1] for s in lev], np.int64), np.array([s[2] for s in lev], np.bool_))
            n_level *= 2
        leaf = ref2._leaf_values(rows, node_of, n_level, g, h, lam, lr)
        trees.append({"splits": splits, "leaf": leaf})
        ref2._apply_tree(codes, rows, splits, leaf, F)
    return {"trees": trees, "A": A}


def scheme_rows(block, block_edges, embargo, sch):
    idx = np.arange(block.shape[0])
    R = np.flatnonzero(np.isin(block, sch["R"]) & (idx < block_edges[sch["C"]] - embargo))
    C = np.flatnonzero((block == sch["C"]) & (idx < block_edges[sch["V"]] - embargo))
    V = np.flatnonzero(block == sch["V"])
    return R, C, V


def fit_offset(X, y, m, w, R, CV, p) -> tuple[np.ndarray, dict]:
    t0 = time.perf_counter()
    XR = np.ascontiguousarray(X[R], dtype=np.float64)
    edges = [ref2.column_edges(XR[:, j], int(p["bins"])) for j in range(X.shape[1])]
    cR = ref2.bin_matrix(XR, edges)
    nbin = np.array([len(e) + 1 for e in edges], np.int64)
    tr = np.arange(len(R))[::int(p.get("train_row_stride", 1))]
    mdl = fit_reference(np.ascontiguousarray(cR[tr]), nbin, y[R][tr], m[R][tr], w[R][tr], p)
    cCV = ref2.bin_matrix(np.ascontiguousarray(X[CV], dtype=np.float64), edges)
    F0 = ref2.predict(mdl, cCV, np.arange(len(CV)))
    return F0, {"train_rows": int(len(tr)), "R_rows": int(len(R)), "seconds": time.perf_counter() - t0}


# ------------------------------------------------------------------------------------------------ correction kernels
@njit(cache=True, nogil=True)
def _code(Kx, Kz, i, col):
    kx = Kx.shape[1]
    return Kx[i, col] if col < kx else Kz[i, col - kx]


@njit(cache=True, nogil=True)
def _fit_tree(Kx, Kz, nc, g, h, nb, depth, lam, lr, min_rows, max_delta, node_of, G, H, Cn, Gp, Hp, Cp,
              s_col, s_thr, s_ml):
    """One tree on rows 0..nc-1. node_of[t] = node id at the current level. Returns the leaf values [2**depth, A];
    splits in heap order s_col / s_thr / s_ml (col -1 = no split: all rows go left)."""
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
        # ---- histograms of this level (left children direct, right children = parent - left)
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
                c = Kx[t, j] if j < kx else Kz[t, j - kx]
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
        # ---- best split per node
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
                for t in range(nb - 2):                      # finite codes 0..nb-2, threshold: left <= t
                    CL += Cn[q, j, t]
                    for a in range(A):
                        GL[a] += G[q, j, t, a]
                        HL[a] += H[q, j, t, a]
                    for ml in range(2):                      # missing right first, then left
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
        # ---- keep this level's histograms as parents, route rows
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
def _apply_tree(Kx, Kz, nb, depth, s_col, s_thr, s_ml, leaf, D):
    kx = Kx.shape[1]
    miss = nb - 1
    for i in range(D.shape[0]):
        q = 0
        for d in range(depth):
            c = s_col[(2 ** d - 1) + q]
            if c < 0:
                q = 2 * q
            else:
                code = Kx[i, c] if c < kx else Kz[i, c - kx]
                left = s_ml[(2 ** d - 1) + q] if code == miss else code <= s_thr[(2 ** d - 1) + q]
                q = 2 * q if left else 2 * q + 1
        for a in range(D.shape[1]):
            D[i, a] += leaf[q, a]


@njit(cache=True, nogil=True)
def correction(Kx, Kz, nc, F0, y, m, w, trees, depth, nb, lam, lr, min_rows, max_delta):
    """Boosted correction with frozen offset F0 on rows 0..nc-1 (C), applied to every row (C then V).
    Returns D [n, A] and the split columns [trees, 2**depth - 1] (-1 = no split)."""
    n = Kx.shape[0]
    A = F0.shape[1]
    k = Kx.shape[1] + Kz.shape[1]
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
    cols = np.full((trees, 2 ** depth - 1), -1, np.int64)
    for tr in range(trees):
        for i in range(nc):
            for a in range(A):
                if m[i, a]:
                    g[i, a] = 2.0 * w[i] * (F0[i, a] + D[i, a] - y[i, a])
                    h[i, a] = 2.0 * w[i]
                else:
                    g[i, a] = 0.0
                    h[i, a] = 0.0
        s_col = np.full(2 ** depth - 1, -1, np.int64)
        s_thr = np.full(2 ** depth - 1, -1, np.int64)
        s_ml = np.zeros(2 ** depth - 1, np.bool_)
        leaf = _fit_tree(Kx, Kz, nc, g, h, nb, depth, lam, lr, min_rows, max_delta, node_of, G, H, Cn, Gp, Hp, Cp,
                         s_col, s_thr, s_ml)
        _apply_tree(Kx, Kz, nb, depth, s_col, s_thr, s_ml, leaf, D)
        cols[tr] = s_col
    return D, cols


# ------------------------------------------------------------------------------------------------ stage metric
def _hash(*arrs) -> str:
    h = hashlib.sha1()
    for a in arrs:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


class StageMetric:
    """Frozen X = [BASE+, C], targets, masks, schemes -> F0, X codes and the control correction per scheme (computed
    once, shared by every candidate of the stage). evaluate(Z) scores a candidate set (thread-safe, read-only)."""

    def __init__(self, X, x_names, y, m, block, block_edges, embargo, cfg, cache_dir=None, log=print,
                 x_hashes=None):
        t0 = time.perf_counter()
        self.cfg = cfg
        self.y = np.ascontiguousarray(y, dtype=np.float64)
        self.m = np.ascontiguousarray(m, dtype=np.bool_)
        self.w = minute_weights(self.m)
        blk = np.where(self.w > 0, block, -1)                 # rows with k_i = 0 leave the fixed mask
        self.block = blk
        self.x_names = list(x_names)
        self.cc = cfg["correction"]
        self.nb = int(self.cc["bins"]) + 1
        rp = cfg["reference"]["params"]
        self.mask_hash = _hash(blk, self.m)
        self.x_hash = _hash(*(np.ascontiguousarray(X[:, j]) for j in range(X.shape[1]))) if x_hashes is None \
            else hashlib.sha1(json.dumps(x_hashes).encode()).hexdigest()[:16]
        self.schemes = {}
        self.timing = {"reference_s": 0.0, "control_s": 0.0, "x_codes_s": 0.0, "reference_cached": []}
        for sch in cfg["evaluation"]["schemes"]:
            R, C, V = scheme_rows(blk, block_edges, embargo, sch)
            CV = np.concatenate([C, V])
            key = hashlib.sha1(json.dumps({"x": self.x_hash, "names": self.x_names, "mask": self.mask_hash,
                                           "y": _hash(self.y[CV]), "scheme": sch, "rows": _hash(R, C, V),
                                           "params": rp, "loss": LOSS_VERSION, "ref": REFERENCE_VERSION},
                                          sort_keys=True).encode()).hexdigest()[:20]
            f = Path(cache_dir) / f"F0_{key}.npz" if cache_dir else None
            if f is not None and f.exists():
                with np.load(f, allow_pickle=False) as z:
                    F0 = z["F0"]
                    rinfo = json.loads(str(z["info"]))
                self.timing["reference_cached"].append(sch["role"])
            else:
                log(f"  reference F0 {sch['role']}: R {sch['R']} ({len(R)} rows) -> C {sch['C']}, V {sch['V']}")
                F0, rinfo = fit_offset(X, self.y, self.m, self.w, R, CV, rp)
                self.timing["reference_s"] += rinfo["seconds"]
                if f is not None:
                    f.parent.mkdir(parents=True, exist_ok=True)
                    tmp = f.with_name(f.name + ".tmp.npz")
                    np.savez(tmp, F0=F0, info=np.array(json.dumps(rinfo)))
                    tmp.replace(f)
            t1 = time.perf_counter()
            Kx = codes_matrix(np.ascontiguousarray(X[CV]), np.arange(len(C)), int(self.cc["bins"]))
            self.timing["x_codes_s"] += time.perf_counter() - t1
            xh = {}
            for j in range(Kx.shape[1]):
                xh.setdefault(hashlib.sha1(np.ascontiguousarray(Kx[:, j]).tobytes()).hexdigest(), j)
            s = {"sch": sch, "R": R, "C": C, "V": V, "CV": CV, "nc": len(C), "F0": np.ascontiguousarray(F0),
                 "Kx": np.ascontiguousarray(Kx), "x_code_hash": xh, "ref_key": key, "ref_info": rinfo}
            yv, mv, wv = self.y[V], self.m[V], self.w[V]
            s["L_zero"] = loss(np.zeros_like(yv), yv, mv, wv)
            s["L_ref"] = loss(F0[len(C):], yv, mv, wv)
            t2 = time.perf_counter()
            D, cols = self._corr(s, np.zeros((len(CV), 0), np.uint8))
            self.timing["control_s"] += time.perf_counter() - t2
            Fc = F0[len(C):] + D[len(C):]
            s["Lc_rows"] = loss_rows(Fc, yv, mv, wv)
            s["L_control"] = float(s["Lc_rows"].sum())
            s["control_splits"] = int((cols >= 0).sum())
            self.schemes[sch["role"]] = s
        self.timing["init_s"] = time.perf_counter() - t0
        self.key = hashlib.sha1(json.dumps({r: s["ref_key"] for r, s in self.schemes.items()} | {
            "corr": self.cc, "metric": METRIC_VERSION}, sort_keys=True).encode()).hexdigest()[:16]

    def _corr(self, s, Kz):
        c = self.cc
        CV = s["CV"]
        return correction(s["Kx"], Kz, s["nc"], s["F0"], self.y[CV], self.m[CV], self.w[CV], int(c["trees"]),
                          int(c["depth"]), self.nb, float(c["lambda"]), float(c["learning_rate"]),
                          float(c["min_rows_leaf"]), float(c["max_delta"]))

    def summary(self) -> dict:
        out = {}
        for r, s in self.schemes.items():
            out[r] = {"R": s["sch"]["R"], "C": s["sch"]["C"], "V": s["sch"]["V"], "R_rows": int(len(s["R"])),
                      "C_rows": int(s["nc"]), "V_rows": int(len(s["V"])), "L_zero_V": s["L_zero"],
                      "L_ref_V": s["L_ref"], "L_control_V": s["L_control"], "control_splits": s["control_splits"],
                      "ref_key": s["ref_key"], "ref_info": s["ref_info"],
                      "tail_share_top1pct_control": tail_share(s["Lc_rows"])}
        return out

    def evaluate(self, Z: np.ndarray, z_names, roles=("ranking1", "ranking2"), shift: int = 0) -> dict:
        """Z [n_dev, kz] = every output of one configuration (full dev rows); shift != 0 rolls all Z columns jointly
        over the dev rows (shift control). Returns score, per-scheme losses, dedup mapping, timings."""
        t0 = time.perf_counter()
        res = {"schemes": {}, "z_columns": len(z_names)}
        Lc = Lz = L0 = 0.0
        for r in roles:
            s = self.schemes[r]
            CV = s["CV"]
            if shift:
                Zr = Z[(CV - shift) % Z.shape[0]]
            else:
                Zr = Z[CV]
            Kz_all = codes_matrix(np.ascontiguousarray(Zr), np.arange(s["nc"]), int(self.cc["bins"]))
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
            Kz = np.ascontiguousarray(Kz_all[:, keep]) if keep else np.zeros((len(CV), 0), np.uint8)
            if keep:
                D, cols = self._corr(s, Kz)
                V0 = s["nc"]
                yv, mv, wv = self.y[s["V"]], self.m[s["V"]], self.w[s["V"]]
                lz_rows = loss_rows(s["F0"][V0:] + D[V0:], yv, mv, wv)
                lz = float(lz_rows.sum())
                kx = s["Kx"].shape[1]
                z_used = sorted({z_names[keep[c - kx]] for c in cols.ravel() if c >= kx})
                splits = int((cols >= 0).sum())
                zsplits = int((cols >= kx).sum())
            else:                                            # nothing new: identical to the control by construction
                lz, lz_rows, z_used, splits, zsplits = s["L_control"], s["Lc_rows"], [], s["control_splits"], 0
            res["schemes"][r] = {"V": s["sch"]["V"], "L_control": s["L_control"], "L_candidate": lz,
                                 "dL": s["L_control"] - lz,
                                 "score_block": (s["L_control"] - lz) / s["L_control"] if s["L_control"] > 0 else None,
                                 "z_kept": len(keep), "z_duplicates": dups, "z_constant": const,
                                 "splits": splits, "z_splits": zsplits, "z_used": z_used,
                                 "tail_share_top1pct": tail_share(lz_rows)}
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
        res["seconds"] = time.perf_counter() - t0
        return res
