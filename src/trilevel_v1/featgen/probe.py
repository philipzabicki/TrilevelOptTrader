"""Histogram stump proxy (pseudo boost gain, `stump-hist-1.0`) and chronological evaluation of the frozen correction
(docs/feature_generators_contract.md §7).

Round inputs (frozen baseline, computed once, shared by all candidates): per decision row i and action a the
gradient g[i, a] and Hessian h[i, a] of the loss at the OOF baseline prediction (0 where a is not legal), the dev
block id of the row (-1 = not scored) and the state stratum (Oracle-reference side -1/0/+1).

Per candidate column x:
  1. bin edges = quantiles of x on the FIRST fit window only (allowed past for every later evaluation); NaN -> own bin;
  2. one pass builds G, H [block, stratum, bin, action] and row counts C [block, stratum, bin];
  3. for each evaluation (fit blocks -> next block): the stump (shared threshold, vector leaf over actions, missing bin
     direction learned) maximises the diagonal Newton gain
       1/2 sum_a [G_La^2/(H_La+lam) + G_Ra^2/(H_Ra+lam) - G_Pa^2/(H_Pa+lam)]
     with min rows per side, leaf values delta = -G/(H+lam) clipped to |delta| <= max_delta (gain then uses the
     clipped value: -(G delta + (H+lam) delta^2 / 2)); the correction is frozen and applied to the next block, where
     the change of the squared loss is exact from that block's histogram: dL = sum_side,a (G delta + H delta^2 / 2);
     the score is dL(stump) - dL(constant shift fitted on the same window), i.e. the information beyond a bias shift;
  4. a second, side-stratified variant (one stump per Oracle-reference side) probes the most obvious conditional
     interaction; it is NOT a full interaction search.
The fit-window gain is a local in-sample proxy; only the next-block dL is used for ranking.
"""
from __future__ import annotations

import numpy as np
from numba import njit

NS = 3  # strata: side -1, 0, +1


def make_edges(x_fit: np.ndarray, bins: int) -> np.ndarray:
    v = x_fit[np.isfinite(x_fit)]
    if v.size == 0:
        return np.empty(0)
    e = np.unique(np.quantile(v, np.linspace(0, 1, bins + 1)[1:-1], method="linear"))
    return e


@njit(cache=True, nogil=True)
def bin_codes(x, edges, out):
    nb = edges.shape[0] + 1          # finite bins; code nb = missing
    for i in range(x.shape[0]):
        v = x[i]
        if not np.isfinite(v):
            out[i] = nb
            continue
        lo, hi = 0, edges.shape[0]
        while lo < hi:
            mid = (lo + hi) >> 1
            if v > edges[mid]:
                lo = mid + 1
            else:
                hi = mid
        out[i] = lo


@njit(cache=True, nogil=True)
def build_hist(codes, g, h, block, stratum, nblocks, nb):
    na = g.shape[1]
    G = np.zeros((nblocks, NS, nb + 1, na))
    Hh = np.zeros((nblocks, NS, nb + 1, na))
    C = np.zeros((nblocks, NS, nb + 1))
    for i in range(codes.shape[0]):
        b = block[i]
        if b < 0:
            continue
        s = stratum[i]
        c = codes[i]
        C[b, s, c] += 1.0
        for a in range(na):
            G[b, s, c, a] += g[i, a]
            Hh[b, s, c, a] += h[i, a]
    return G, Hh, C


@njit(cache=True)
def _leaf(G, H, lam, max_delta):
    d = -G / (H + lam)
    if d > max_delta:
        d = max_delta
    elif d < -max_delta:
        d = -max_delta
    return d, -(G * d + 0.5 * (H + lam) * d * d)       # objective reduction of the regularised quadratic


@njit(cache=True, nogil=True)
def fit_stump(G, H, C, lam, min_rows, max_delta):
    """G, H [bins+1, A], C [bins+1] (last bin = missing). Returns (gain, thr, miss_left, dL[A], dR[A], dP[A]).
    thr = last finite bin of the left side; gain <= 0 / thr = -1 when no admissible split."""
    nbm = G.shape[0]
    nb = nbm - 1
    na = G.shape[1]
    GP = np.zeros(na)
    HP = np.zeros(na)
    for c in range(nbm):
        for a in range(na):
            GP[a] += G[c, a]
            HP[a] += H[c, a]
    CP = C.sum()
    dP = np.zeros(na)
    parent = 0.0
    for a in range(na):
        d, o = _leaf(GP[a], HP[a], lam, max_delta)
        dP[a] = d
        parent += o
    best = 0.0
    bthr = -1
    bmiss = True
    dLb = np.zeros(na)
    dRb = np.zeros(na)
    GL = np.zeros(na)
    HL = np.zeros(na)
    CL = 0.0
    for t in range(nb - 1):
        for a in range(na):
            GL[a] += G[t, a]
            HL[a] += H[t, a]
        CL += C[t]
        for ml in range(2):
            cl = CL + (C[nb] if ml == 1 else 0.0)
            cr = CP - cl
            if cl < min_rows or cr < min_rows:
                continue
            tot = 0.0
            for a in range(na):
                gl = GL[a] + (G[nb, a] if ml == 1 else 0.0)
                hl = HL[a] + (H[nb, a] if ml == 1 else 0.0)
                _, ol = _leaf(gl, hl, lam, max_delta)
                _, orr = _leaf(GP[a] - gl, HP[a] - hl, lam, max_delta)
                tot += ol + orr
            gain = tot - parent
            if gain > best:
                best = gain
                bthr = t
                bmiss = ml == 1
    if bthr >= 0:
        gl = np.zeros(na)
        hl = np.zeros(na)
        for c in range(bthr + 1):
            for a in range(na):
                gl[a] += G[c, a]
                hl[a] += H[c, a]
        if bmiss:
            for a in range(na):
                gl[a] += G[nb, a]
                hl[a] += H[nb, a]
        for a in range(na):
            dLb[a], _ = _leaf(gl[a], hl[a], lam, max_delta)
            dRb[a], _ = _leaf(GP[a] - gl[a], HP[a] - hl[a], lam, max_delta)
    return best, bthr, bmiss, dLb, dRb, dP


@njit(cache=True, nogil=True)
def eval_correction(G, H, thr, miss_left, dL, dR, dP):
    """Exact change of the squared loss on a block (its histogram) for the stump and for the constant shift."""
    nbm = G.shape[0]
    nb = nbm - 1
    na = G.shape[1]
    ds = 0.0
    dc = 0.0
    for c in range(nbm):
        left = (c <= thr) if c < nb else miss_left
        for a in range(na):
            d = dL[a] if left else dR[a]
            ds += G[c, a] * d + 0.5 * H[c, a] * d * d
            dc += G[c, a] * dP[a] + 0.5 * H[c, a] * dP[a] * dP[a]
    return ds, dc


def score_column(x, g, h, block, stratum, base_loss_blocks, pcfg) -> dict:
    """Chronological probe score of one candidate column (see module doc).

    pcfg["evaluations"]: (fit blocks, eval block) pairs used for RANKING (selection score);
    pcfg.get("confirm"): optional (fit blocks, eval block) pairs evaluated the same way but never used for ranking
    (acceptance check of the chosen candidate); pcfg.get("score_variant", "max"): "global" = global stump only,
    "max" = the larger of global / side-stratified (pilot behaviour, a selection over two variants).
    Bin edges come from the first fit window of the RANKING evaluations (allowed past for every later block)."""
    evals = [(list(f), int(e), "select") for f, e in pcfg["evaluations"]] +             [(list(f), int(e), "confirm") for f, e in pcfg.get("confirm", [])]
    variant = pcfg.get("score_variant", "max")
    nblocks = int(block.max()) + 1
    fit0 = np.isin(block, evals[0][0])
    edges = make_edges(x[fit0], int(pcfg["bins"]))
    nb = edges.shape[0] + 1
    codes = np.empty(x.shape[0], dtype=np.int32)
    bin_codes(np.ascontiguousarray(x, dtype=np.float64), edges, codes)
    Gb, Hb, Cb = build_hist(codes, g, h, block, stratum, nblocks, nb)
    lam, mr, md = float(pcfg["lambda"]), float(pcfg["min_rows_leaf"]), float(pcfg["max_delta"])
    res = {"edges": int(edges.shape[0]), "missing_share_fit": float(np.mean(codes[fit0] == nb)) if fit0.any() else None,
           "evals": []}
    acc = {r: {"global": 0.0, "strat": 0.0, "base": 0.0, "ig": 0, "is": 0} for r in ("select", "confirm")}
    for fit_blocks, ev, role in evals:
        fb = np.array(fit_blocks)
        Gf = Gb[fb].sum(axis=0)
        Hf = Hb[fb].sum(axis=0)
        Cf = Cb[fb].sum(axis=0)
        gain, thr, ml, dL, dR, dP = fit_stump(Gf.sum(axis=0), Hf.sum(axis=0), Cf.sum(axis=0), lam, mr, md)
        if thr >= 0:
            ds, dc = eval_correction(Gb[ev].sum(axis=0), Hb[ev].sum(axis=0), thr, ml, dL, dR, dP)
            sg = ds - dc
        else:
            sg = 0.0
        gs = 0.0
        ss = 0.0
        for s_ in range(NS):
            g2, t2, m2, l2, r2, p2 = fit_stump(Gf[s_], Hf[s_], Cf[s_], lam, mr, md)
            if t2 >= 0:
                gs += g2
                d2, c2 = eval_correction(Gb[ev, s_], Hb[ev, s_], t2, m2, l2, r2, p2)
                ss += d2 - c2
        a = acc[role]
        a["base"] += base_loss_blocks[ev]
        a["global"] += sg
        a["strat"] += ss
        a["ig"] += int(sg < 0)
        a["is"] += int(ss < 0)
        res["evals"].append({"role": role, "fit": list(fit_blocks), "eval": ev, "fit_gain": float(gain),
                             "thr_bin": int(thr), "miss_left": bool(ml), "dloss": float(sg),
                             "fit_gain_strat": float(gs), "dloss_strat": float(ss)})
    for role, pre in (("select", ""), ("confirm", "confirm_")):
        a = acc[role]
        if a["base"] <= 0:
            continue
        res[pre + "score_global"] = float(-a["global"] / a["base"])
        res[pre + "score_strat"] = float(-a["strat"] / a["base"])
        res[pre + "improved_global"] = a["ig"]
        res[pre + "improved_strat"] = a["is"]
        if variant == "global":
            res[pre + "score"] = res[pre + "score_global"]
            res[pre + "variant"] = "global"
        else:
            res[pre + "score"] = max(res[pre + "score_global"], res[pre + "score_strat"])
            res[pre + "variant"] = "global" if res[pre + "score_global"] >= res[pre + "score_strat"] else "strat"
    return res
