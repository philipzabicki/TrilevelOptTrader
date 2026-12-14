"""Batched histogram gradient boosting for the soft 3-class CE of the v5 metric on the GPU (PyTorch).

Same model, loss, Newton step with cap, split rule (strict gain > 0, first best in the order column, threshold,
missing-right-then-left), min_rows rule, leaves and learning rate as `gbdt5` (see its docstring). What differs:

* many fits run at once: a batch of B independent problems (folds, candidates) with the same row count. Problems with
  fewer rows are padded with rows of weight 0 (they add nothing to gradients, hessians or row counts);
* histograms are built for every node of a level in one scatter pass (no sibling subtraction), split search is
  vectorised over (node, column, threshold, missing side);
* float32 by default (`dtype` argument; float64 is used by the tests to compare with gbdt5). With float32, and with
  the unordered scatter sums of the GPU, results are NOT bit-identical to gbdt5: a different engine (user decision
  2026-12-14: GPU trees in float32 accepted with different results);
* candidates are fitted in full on [X, Z] (no replay of the control trees); a candidate that uses no Z split gets the
  control's validation loss exactly (as `gbdt5.candidate_fit` with start == trees).

Code arrays are uint8 [B, n, k]; missing code = nb - 1 where nb = bins + 1.
"""
from __future__ import annotations

import math

import numpy as np
import torch

GBDT_GPU_VERSION = "gbdt-softce2-gpu-0.1"


def device_default() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------------------------------------ loss pieces
def _step(G: torch.Tensor, lam: float, cap: float):
    """G[..., 0:5] = (GL, GS, HLL, HLS, HSS) -> (dL, dS, imp); zero step where the system is not positive."""
    gl, gs, hll, hls, hss = G[..., 0], G[..., 1], G[..., 2], G[..., 3], G[..., 4]
    a, b, d = hll + lam, hls, hss + lam
    det = a * d - b * b
    ok = det > 0
    sdet = torch.where(ok, det, torch.ones_like(det))
    dL = -(d * gl - b * gs) / sdet
    dS = -(a * gs - b * gl) / sdet
    mx = torch.maximum(dL.abs(), dS.abs())
    t = torch.where(mx > cap, cap / torch.where(mx > 0, mx, torch.ones_like(mx)), torch.ones_like(mx))
    dL, dS = dL * t, dS * t
    imp = -(gl * dL + gs * dS + 0.5 * (a * dL * dL + 2.0 * b * dL * dS + d * dS * dS))
    z = torch.zeros_like(dL)
    return torch.where(ok, dL, z), torch.where(ok, dS, z), torch.where(ok, imp, z)


def _lse(uL, uS):
    mx = torch.clamp(torch.maximum(uL, uS), min=0.0)
    return mx + torch.log(torch.exp(-mx) + torch.exp(uL - mx) + torch.exp(uS - mx))


def stats(F: torch.Tensor, q: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """[B, n, 6] = (gL, gS, hLL, hLS, hSS, count) at logits F, zero on padded rows (w = 0)."""
    uL, uS = F[..., 0], F[..., 1]
    lse = _lse(uL, uS)
    pL, pS = torch.exp(uL - lse), torch.exp(uS - lse)
    m = q.sum(-1)
    s = torch.stack([m * pL - q[..., 1], m * pS - q[..., 2], m * pL * (1 - pL), -m * pL * pS, m * pS * (1 - pS),
                     torch.ones_like(m)], -1)
    return s * w[..., None]


def ce_sum(F: torch.Tensor, q: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """[B] sum of CE over rows with weight w (computed in float64)."""
    F, q, w = F.double(), q.double(), w.double()
    uL, uS = F[..., 0], F[..., 1]
    ce = q.sum(-1) * _lse(uL, uS) - q[..., 1] * uL - q[..., 2] * uS
    return (ce * w).sum(-1)


def init_logits(q: np.ndarray, pseudo: float = 0.5) -> np.ndarray:
    s = q.astype(np.float64).sum(axis=0)
    p = (s + pseudo) / (s.sum() + 3 * pseudo)
    return np.array([np.log(p[1] / p[0]), np.log(p[2] / p[0])])


# ------------------------------------------------------------------------------------------------ one level
def _hist(K: torch.Tensor, node: torch.Tensor, S: torch.Tensor, n_level: int, nb: int,
          chunk_elems: int) -> torch.Tensor:
    """[B, n_level, k, nb, 6] histograms of all nodes of a level in one scatter pass (column chunks bound memory)."""
    B, n, k = K.shape
    H = torch.zeros(B * n_level * k * nb, 6, dtype=S.dtype, device=K.device)
    base = (torch.arange(B, device=K.device)[:, None] * n_level + node) * k        # [B, n]
    kc = max(1, min(k, chunk_elems // max(1, B * n)))
    for j0 in range(0, k, kc):
        j1 = min(k, j0 + kc)
        jj = torch.arange(j0, j1, device=K.device)
        idx = ((base[:, :, None] + jj[None, None, :]) * nb + K[:, :, j0:j1].long()).reshape(-1)
        src = S[:, :, None, :].expand(B, n, j1 - j0, 6).reshape(-1, 6)
        H.index_add_(0, idx, src)
    return H.view(B, n_level, k, nb, 6)


def _gains(H: torch.Tensor, GP: torch.Tensor, lam: float, cap: float, min_rows: float) -> torch.Tensor:
    """[B, L, k * (nb-2) * 2] split gains in the order (column, threshold, missing side) for parent sums GP [B, L, 6]
    (-inf where a child has fewer than min_rows rows)."""
    B, L, k, nb, _ = H.shape
    cum = H[..., : nb - 2, :].cumsum(-2)
    miss = H[..., nb - 1 : nb, :]
    left = torch.stack([cum, cum + miss], -2)
    right = GP[:, :, None, None, None, :] - left
    _, _, il = _step(left, lam, cap)
    _, _, ir = _step(right, lam, cap)
    _, _, ip = _step(GP, lam, cap)
    gain = il + ir - ip[:, :, None, None, None]
    ok = (left[..., 5] >= min_rows) & (right[..., 5] >= min_rows)
    return torch.where(ok, gain, torch.full_like(gain, -math.inf)).reshape(B, L, -1)


def _search(H: torch.Tensor, lam: float, cap: float, min_rows: float, full: bool = False):
    """Best split per node: (col, thr, ml) [B, L] (col -1 = no split), same order and strict rule as gbdt5."""
    B, L, k, nb, _ = H.shape
    GP = H[:, :, 0].sum(-2)                                                       # [B, L, 6] from column 0
    gain = _gains(H, GP, lam, cap, min_rows)
    best, arg = gain.max(-1)                                                      # first maximum in (col, thr, ml)
    split = best > 0
    per_col = (nb - 2) * 2
    col = torch.where(split, arg // per_col, torch.full_like(arg, -1))
    thr = torch.where(split, (arg % per_col) // 2, torch.full_like(arg, -1))
    ml = split & (arg % 2 == 1)
    if full:
        return col, thr, ml, torch.where(split, best, torch.zeros_like(best)), GP
    return col, thr, ml


def _route(K: torch.Tensor, node: torch.Tensor, col, thr, ml, nb: int) -> torch.Tensor:
    """node -> 2 node (left) or 2 node + 1; no split at a node sends all its rows left."""
    c = torch.gather(col, 1, node)                                                # [B, n]
    t = torch.gather(thr, 1, node)
    m = torch.gather(ml, 1, node)
    code = torch.gather(K, 2, c.clamp(min=0)[:, :, None]).squeeze(-1).long()
    left = torch.where(code == nb - 1, m, code <= t)
    left = left | (c < 0)
    return 2 * node + (~left).long()


# ------------------------------------------------------------------------------------------------ boosting
def fit(K: torch.Tensor, F0: torch.Tensor, q: torch.Tensor, w: torch.Tensor, trees: int, depth: int, nb: int,
        lam: float, lr: float, cap: float, min_rows: float, chunk_elems: int = 1 << 24, record: bool = False) -> dict:
    """B boosted fits at once on codes K [B, n, k] with offset F0 [B, n, 2], targets q [B, n, 3], row weights w
    [B, n] (1 real row, 0 padding). Returns trees (col/thr/ml [B, trees, 2^depth - 1], leaf [B, trees, 2^depth, 2])
    and the final train correction D [B, n, 2]. record=True also keeps, per tree, the row statistics before the tree
    (S [B, trees, n, 6]), the node of every row at every level (nodes [B, trees, depth, n]), and per node the best
    gain (best [B, trees, NI]) and parent sums (GP [B, trees, NI, 6]): what `z_wins` needs (gbdt5.control_fit)."""
    B, n, k = K.shape
    dev, dt = K.device, F0.dtype
    NI, NL = 2 ** depth - 1, 2 ** depth
    T_col = torch.full((B, trees, NI), -1, dtype=torch.long, device=dev)
    T_thr = torch.full((B, trees, NI), -1, dtype=torch.long, device=dev)
    T_ml = torch.zeros((B, trees, NI), dtype=torch.bool, device=dev)
    T_leaf = torch.zeros((B, trees, NL, 2), dtype=dt, device=dev)
    D = torch.zeros((B, n, 2), dtype=dt, device=dev)
    bidx = torch.arange(B, device=dev)[:, None]
    if record:
        R_S = torch.empty((B, trees, n, 6), dtype=dt, device=dev)
        R_node = torch.empty((B, trees, depth, n), dtype=torch.long, device=dev)
        R_best = torch.zeros((B, trees, NI), dtype=dt, device=dev)
        R_GP = torch.zeros((B, trees, NI, 6), dtype=dt, device=dev)
    for tr in range(trees):
        S = stats(F0 + D, q, w)
        node = torch.zeros((B, n), dtype=torch.long, device=dev)
        if record:
            R_S[:, tr] = S
        for d in range(depth):
            L = 2 ** d
            base = L - 1
            H = _hist(K, node, S, L, nb, chunk_elems)
            if record:
                R_node[:, tr, d] = node
                col, thr, ml, best, GP = _search(H, lam, cap, min_rows, full=True)
                R_best[:, tr, base:base + L], R_GP[:, tr, base:base + L] = best, GP
            else:
                col, thr, ml = _search(H, lam, cap, min_rows)
            T_col[:, tr, base:base + L], T_thr[:, tr, base:base + L], T_ml[:, tr, base:base + L] = col, thr, ml
            node = _route(K, node, col, thr, ml, nb)
        LS = torch.zeros((B * NL, 6), dtype=dt, device=dev)
        LS.index_add_(0, (bidx * NL + node).reshape(-1), S.reshape(-1, 6))
        dL, dS, _ = _step(LS.view(B, NL, 6), lam, cap)
        leaf = torch.stack([dL, dS], -1) * lr
        T_leaf[:, tr] = leaf
        D = D + leaf[bidx, node]
    out = {"col": T_col, "thr": T_thr, "ml": T_ml, "leaf": T_leaf, "D": D, "depth": depth, "nb": nb}
    if record:
        out.update(S=R_S, nodes=R_node, best=R_best, GP=R_GP)
    return out


def predict(K: torch.Tensor, model: dict, trees: int | None = None) -> torch.Tensor:
    """Correction [B, n, 2] of the fitted trees on codes K [B, n, k] (columns in the order of the fit)."""
    B, n, _ = K.shape
    depth, nb = model["depth"], model["nb"]
    T = model["col"].shape[1] if trees is None else trees
    D = torch.zeros((B, n, 2), dtype=model["leaf"].dtype, device=K.device)
    bidx = torch.arange(B, device=K.device)[:, None]
    for tr in range(T):
        node = torch.zeros((B, n), dtype=torch.long, device=K.device)
        for d in range(depth):
            L = 2 ** d
            base = L - 1
            node = _route(K, node, model["col"][:, tr, base:base + L], model["thr"][:, tr, base:base + L],
                          model["ml"][:, tr, base:base + L], nb)
        D = D + model["leaf"][:, tr][bidx, node]
    return D


# ------------------------------------------------------------------------------------------------ helpers
def pad_stack(arrays: list[np.ndarray], fill=0) -> tuple[np.ndarray, np.ndarray]:
    """Stack arrays of shape [n_i, ...] into [B, max n, ...] and the row weights [B, max n]."""
    n = max(a.shape[0] for a in arrays)
    out = np.full((len(arrays), n, *arrays[0].shape[1:]), fill, dtype=arrays[0].dtype)
    w = np.zeros((len(arrays), n))
    for i, a in enumerate(arrays):
        out[i, : a.shape[0]] = a
        w[i, : a.shape[0]] = 1.0
    return out, w


# ------------------------------------------------------------------------------------------------ candidates (fast)
def z_wins(Kz: torch.Tensor, ctrl: dict, b: int, nb: int, lam: float, cap: float, min_rows: float,
           chunk_elems: int = 1 << 24) -> torch.Tensor:
    """gbdt5.z_wins for C candidates and every control tree at once: does some Z column beat the control's best split
    at some node of tree tr (rows routed by the control splits, control gradients and parent sums, strict >)?
    Kz [C, n, kz] codes of the candidates' Z columns (padding columns constant 0 never split); ctrl = fit(...,
    record=True) of the control, problem index b. Returns the first winning tree per candidate [C] (trees = none),
    i.e. gbdt5.candidate_fit's `start`."""
    C, n, kz = Kz.shape
    trees, depth = ctrl["S"].shape[1], ctrl["nodes"].shape[2]
    win = torch.zeros((C, trees), dtype=torch.bool, device=Kz.device)
    for tr in range(trees):
        S = ctrl["S"][b, tr].expand(C, -1, -1)
        for d in range(depth):
            L = 2 ** d
            base = L - 1
            node = ctrl["nodes"][b, tr, d].expand(C, -1)
            H = _hist(Kz, node, S, L, nb, chunk_elems)
            GP = ctrl["GP"][b, tr, base:base + L].expand(C, -1, -1)
            g = _gains(H, GP, lam, cap, min_rows).amax(-1)                       # [C, L]
            win[:, tr] |= (g > ctrl["best"][b, tr, base:base + L][None, :]).any(-1)
    first = torch.where(win.any(1), win.float().argmax(1), torch.full((C,), trees, device=Kz.device))
    return first
