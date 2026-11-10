"""Reference predictions of BASE+ for the residual pseudo boost gain (contract §7) — pluggable, deterministic.

The metric needs, once per search stage, a reference prediction F of the current Oracle target from BASE+ (BASE +
reference-state columns + every feature accepted so far for this Oracle) and the residual gradients / curvatures
at F. HOW the reference is built is NOT a settled user decision (instruction 2026-11-09 §6): this module offers
explicit, versioned options and records which one produced a score; none of them is LightGBM.

  zero        F = 0 (no model): g, h are the raw target. Cheap, deterministic, but blind to BASE+ — a duplicate
              of a BASE+ column scores like new information (shown by the redundancy control). Diagnostic only.
  hist_gbdt   deterministic histogram gradient boosting of the SAME correction class as the probe (diagonal Newton
              steps on the loss of featgen/loss.py, vector leaves over the 3 non-KEEP actions, shared tree
              structure), depth-limited trees, no row / column sampling, no seed. Chronological OOF over the dev
              blocks: block b is predicted by a model fitted on decision rows of blocks < b that end
              `embargo` minutes before block b. Bin edges of every input column = quantiles on block 0 only (the
              earliest block, past for every fold). Determinism: fixed row order, per-column histograms built
              in parallel over columns (no shared reductions), ties broken by (column, threshold) order —
              identical for any thread count (tested).
  PROVISIONAL: hist_gbdt is the agent's proposal for technical trials, pending the user's decision on the
              reference (cost / limitations in docs/feature_generators_contract.md §7).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
from numba import njit, prange

from . import loss as lossmod

REFERENCE_VERSION = {"zero": "ref-zero-1.0", "hist_gbdt": "ref-hgb-1.0"}


# ------------------------------------------------------------------------------------------------ binning
def column_edges(x: np.ndarray, bins: int) -> np.ndarray:
    v = x[np.isfinite(x)]
    if v.size == 0:
        return np.empty(0)
    return np.unique(np.quantile(v, np.linspace(0, 1, bins + 1)[1:-1], method="linear"))


@njit(cache=True, parallel=True)
def _bin_matrix(X, edges_flat, offs, out):
    n, k = X.shape
    for j in prange(k):
        e = edges_flat[offs[j]:offs[j + 1]]
        ne = e.shape[0]
        for i in range(n):
            v = X[i, j]
            if not np.isfinite(v):
                out[i, j] = 255                 # missing code
                continue
            lo, hi = 0, ne
            while lo < hi:
                mid = (lo + hi) >> 1
                if v > e[mid]:
                    lo = mid + 1
                else:
                    hi = mid
            out[i, j] = lo


def bin_matrix(X: np.ndarray, edges: list[np.ndarray]) -> np.ndarray:
    """uint8 codes: finite bins 0..len(edges_j), missing = 255 (bins <= 254)."""
    offs = np.zeros(len(edges) + 1, np.int64)
    for j, e in enumerate(edges):
        offs[j + 1] = offs[j] + len(e)
    flat = np.concatenate(edges) if edges else np.empty(0)
    out = np.empty(X.shape, np.uint8)
    _bin_matrix(np.ascontiguousarray(X, dtype=np.float64), flat, offs, out)
    return out


# ------------------------------------------------------------------------------------------------ tree fit
NB = 256          # code space (255 = missing)


@njit(cache=True, parallel=True)
def _level_hist(codes, rows, node_of, n_nodes, g, h, G, Hh, C):
    """G/H [node, col, NB, A], C [node, col, NB] over `rows`; parallel over columns (no shared writes)."""
    k = codes.shape[1]
    na = g.shape[1]
    for j in prange(k):
        for q in range(n_nodes):
            for b in range(NB):
                C[q, j, b] = 0.0
                for a in range(na):
                    G[q, j, b, a] = 0.0
                    Hh[q, j, b, a] = 0.0
        for t in range(rows.shape[0]):
            i = rows[t]
            q = node_of[t]
            if q < 0:
                continue
            c = codes[i, j]
            C[q, j, c] += 1.0
            for a in range(na):
                G[q, j, c, a] += g[i, a]
                Hh[q, j, c, a] += h[i, a]


@njit(cache=True, nogil=True)
def _obj(G, H, lam):
    return G * G / (H + lam)


@njit(cache=True, nogil=True)
def _best_split(G, Hh, C, nbin_col, lam, min_rows):
    """Best (gain, col, thr, miss_left) over columns for one node; thr = last finite code on the left."""
    k = G.shape[0]
    na = G.shape[2]
    best = 0.0
    bc, bt, bm = -1, -1, False
    GP = np.zeros(na)
    HP = np.zeros(na)
    for b in range(NB):
        for a in range(na):
            GP[a] += G[0, b, a]
            HP[a] += Hh[0, b, a]
    CP = 0.0
    for b in range(NB):
        CP += C[0, b]
    par = 0.0
    for a in range(na):
        par += _obj(GP[a], HP[a], lam)
    GL = np.zeros(na)
    HL = np.zeros(na)
    for j in range(k):
        nb = nbin_col[j]
        for a in range(na):
            GL[a] = 0.0
            HL[a] = 0.0
        CL = 0.0
        for t in range(nb - 1):
            for a in range(na):
                GL[a] += G[j, t, a]
                HL[a] += Hh[j, t, a]
            CL += C[j, t]
            for ml in range(2):
                cl = CL + (C[j, 255] if ml == 1 else 0.0)
                cr = CP - cl
                if cl < min_rows or cr < min_rows:
                    continue
                tot = 0.0
                for a in range(na):
                    gl = GL[a] + (G[j, 255, a] if ml == 1 else 0.0)
                    hl = HL[a] + (Hh[j, 255, a] if ml == 1 else 0.0)
                    tot += _obj(gl, hl, lam) + _obj(GP[a] - gl, HP[a] - hl, lam)
                gain = 0.5 * (tot - par)
                if gain > best:
                    best = gain
                    bc, bt, bm = j, t, ml == 1
    return best, bc, bt, bm


@njit(cache=True, nogil=True)
def _goes_left(code, thr, miss_left):
    if code == 255:
        return miss_left
    return code <= thr


def fit_gbdt(codes, nbin_col, y, m, rows, p) -> dict:
    """Boosted vector-leaf trees on rows (int64, chronological). Returns the model (arrays)."""
    A = y.shape[1]
    lam, lr, depth, rounds, min_rows = float(p["lambda"]), float(p["learning_rate"]), int(p["depth"]), \
        int(p["rounds"]), float(p["min_rows_leaf"])
    n_nodes_max = 2 ** depth
    k = codes.shape[1]
    F = np.zeros((codes.shape[0], A))
    trees = []
    G = np.zeros((n_nodes_max, k, NB, A))
    Hh = np.zeros((n_nodes_max, k, NB, A))
    C = np.zeros((n_nodes_max, k, NB))
    for _ in range(rounds):
        g, h = lossmod.grad_hess(F, y, m)
        node_of = np.zeros(rows.shape[0], np.int64)
        splits = []                                   # per level: list of (col, thr, miss_left) or (-1,..) leaf
        n_level = 1
        for d in range(depth):
            _level_hist(codes, rows, node_of, n_level, g, h, G, Hh, C)
            lev = []
            for q in range(n_level):
                gain, c, t, ml = _best_split(G[q], Hh[q], C[q], nbin_col, lam, min_rows)
                lev.append((c, t, ml) if c >= 0 else (-1, -1, False))
            splits.append(lev)
            node_of = _route(codes, rows, node_of, np.array([s[0] for s in lev], np.int64),
                             np.array([s[1] for s in lev], np.int64), np.array([s[2] for s in lev], np.bool_))
            n_level *= 2
        leaf = _leaf_values(rows, node_of, n_level, g, h, lam, lr)
        tree = {"splits": splits, "leaf": leaf}
        trees.append(tree)
        _apply_tree(codes, rows, splits, leaf, F)      # only the training rows need F
    return {"trees": trees, "A": A}


@njit(cache=True, nogil=True)
def _route(codes, rows, node_of, col, thr, miss):
    out = np.empty_like(node_of)
    for t in range(rows.shape[0]):
        q = node_of[t]
        if q < 0:
            out[t] = -1
            continue
        c = col[q]
        if c < 0:                                     # no split: everything goes left (single child)
            out[t] = 2 * q
        else:
            out[t] = 2 * q if _goes_left(codes[rows[t], c], thr[q], miss[q]) else 2 * q + 1
    return out


@njit(cache=True, nogil=True)
def _leaf_values(rows, node_of, n_leaf, g, h, lam, lr):
    A = g.shape[1]
    G = np.zeros((n_leaf, A))
    H = np.zeros((n_leaf, A))
    for t in range(rows.shape[0]):
        q = node_of[t]
        if q < 0:
            continue
        i = rows[t]
        for a in range(A):
            G[q, a] += g[i, a]
            H[q, a] += h[i, a]
    out = np.zeros((n_leaf, A))
    for q in range(n_leaf):
        for a in range(A):
            out[q, a] = -lr * G[q, a] / (H[q, a] + lam)
    return out


def _apply_tree(codes, idx, splits, leaf, F):
    node = np.zeros(idx.shape[0], np.int64)
    for lev in splits:
        node = _route(codes, idx, node, np.array([s[0] for s in lev], np.int64),
                      np.array([s[1] for s in lev], np.int64), np.array([s[2] for s in lev], np.bool_))
    F[idx] += leaf[node]


def predict(model, codes, idx) -> np.ndarray:
    F = np.zeros((codes.shape[0], model["A"]))
    for t in model["trees"]:
        _apply_tree(codes, idx, t["splits"], t["leaf"], F)
    return F[idx]


# ------------------------------------------------------------------------------------------------ OOF driver
def oof_reference(kind: str, X: np.ndarray, prob: dict, block: np.ndarray, block_edges: np.ndarray, embargo: int,
                  p: dict) -> tuple[np.ndarray, dict]:
    """F [n, 3] for rows of blocks 1..B-1 (NaN elsewhere) + info (version, hash, costs)."""
    import time
    n = X.shape[0]
    B = int(block.max()) + 1
    F = np.full((n, prob["y"].shape[1]), np.nan)
    info = {"kind": kind, "version": REFERENCE_VERSION[kind], "params": p if kind != "zero" else {}}
    t0 = time.perf_counter()
    if kind == "zero":
        F[block >= 1] = 0.0
    elif kind == "hist_gbdt":
        fit0 = block == 0
        edges = [column_edges(X[fit0, j], int(p["bins"])) for j in range(X.shape[1])]
        codes = bin_matrix(X, edges)
        nbin = np.array([len(e) + 1 for e in edges], np.int64)
        rows_all = np.arange(n)
        stride = int(p.get("train_row_stride", 1))
        info["folds"] = []
        for b in range(1, B):
            tr = np.flatnonzero((block >= 0) & (block < b) & (rows_all < block_edges[b] - embargo))[::stride]
            mdl = fit_gbdt(codes, nbin, prob["y"], prob["m"], tr.astype(np.int64), p)
            pr = np.flatnonzero(block == b)
            F[pr] = predict(mdl, codes, pr)
            info["folds"].append({"block": b, "train_rows": int(len(tr)), "predict_rows": int(len(pr))})
    else:
        raise ValueError(f"unknown reference kind {kind}")
    info["seconds"] = time.perf_counter() - t0
    r = block >= 1
    info["loss_blocks"] = [float(lossmod.loss(np.nan_to_num(F[block == b]), prob["y"][block == b], prob["m"][block == b]))
                           for b in range(B)]
    info["loss_zero_blocks"] = [float(lossmod.loss(np.zeros_like(F[block == b]), prob["y"][block == b], prob["m"][block == b]))
                                for b in range(B)]
    info["hash"] = hashlib.sha1(np.ascontiguousarray(np.nan_to_num(F[r], nan=0.0)).tobytes()
                                + json.dumps(info["params"], sort_keys=True).encode()).hexdigest()[:16]
    return F, info
