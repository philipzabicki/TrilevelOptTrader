"""Target / prediction contract and loss `adv-sq-1.0` (docs/feature_generators_contract.md §6).

Target of a decision row i (row_status 0, KEEP legal): y[i, a] = Q_log(t, a) - Q_log(t, KEEP) for the non-KEEP
actions a in (close, to_long, to_short) that are legal and exact at the Oracle-reference state; KEEP is the
reference with advantage 0 by definition (always legal on decision rows). Illegal actions have no target (mask).

Prediction: f[i, a] = predicted advantage over KEEP at the same state. Decision: a_hat = argmax over the legal set
of {KEEP: 0, a: f[i, a]} (ties -> KEEP, then action order).

Loss: L = sum_i sum_{a legal} w (f[i, a] - y[i, a])^2, w = 1. Separable over actions -> the Hessian is exactly
diagonal: g = 2 w (f - y), h = 2 w; a scalar Newton step per action is exact (no approximation of a coupled
curvature). Relation to the decision: with e = max_a |f[i, a] - y[i, a]| over the legal set (KEEP error 0),
regret(i) = max_a y - y[a_hat] <= 2 e, so driving the squared advantage error down bounds the regret of the
argmax policy; the economic scale is kept (log of terminal equity, no normalisation), large mistakes weigh
quadratically. The regret itself (piecewise constant in f) is reported, never optimised directly.
Comparability: Q values of different states / periods are never compared — only advantages within one state.
"""
from __future__ import annotations

import numpy as np

ACTIONS = ("keep", "close", "to_long", "to_short")


def problem(t: dict) -> dict:
    """Arrays of one (period, Oracle) table restricted to decision rows: y [n,3], m legal mask [n,3]."""
    dec = t["decision"]
    m = t["legal"] & dec[:, None]
    y = np.where(m, t["y"], 0.0)
    return {"y": y, "m": m, "dec": dec, "eps_req": t["eps_req"], "w": np.ones(len(dec))}


def loss_rows(f, y, m, w=None):
    d = np.where(m, f - y, 0.0)
    r = (d * d).sum(axis=1)
    return r if w is None else r * w


def loss(f, y, m, w=None) -> float:
    return float(loss_rows(f, y, m, w).sum())


def grad_hess(f, y, m, w=None):
    ww = 1.0 if w is None else w[:, None]
    g = np.where(m, 2.0 * ww * (f - y), 0.0)
    h = np.where(m, 2.0 * ww * np.ones_like(f), 0.0)
    return g, h


def decide(f, m) -> np.ndarray:
    """0 = KEEP, 1..3 = ACTIONS[1:]; argmax of {0, f[legal]}, ties to KEEP then action order."""
    s = np.where(m, f, -np.inf)
    best = np.argmax(s, axis=1)
    top = s[np.arange(len(s)), best]
    return np.where(top > 0.0, best + 1, 0)


def decision_metrics(f, y, m, dec, eps_req, eps_grid) -> dict:
    a = decide(f, m)
    rows = dec
    yy = np.where(m, y, -np.inf)
    best = np.maximum(yy.max(axis=1), 0.0)
    chosen = np.where(a == 0, 0.0, np.take_along_axis(np.where(m, y, np.nan), np.maximum(a - 1, 0)[:, None], 1)[:, 0])
    reg = (best - chosen)[rows]
    er = np.take_along_axis(eps_req, a[:, None], 1)[:, 0][rows]
    out = {"decisions": int(rows.sum()), "mean_regret": float(reg.mean()) if reg.size else None,
           "zero_regret_share": float((reg <= 1e-15).mean()) if reg.size else None,
           "non_keep_share": float((a[rows] != 0).mean()) if reg.size else None}
    for e in eps_grid:
        out[f"eps_accept_{e:g}"] = float((er <= e + 1e-15).mean()) if reg.size else None
    out.update(ranking_diagnostics(f[rows], y[rows], m[rows]))
    return out


def _auc(score, label):
    """Mann-Whitney AUC with average ranks for ties."""
    pos = int(label.sum())
    neg = label.size - pos
    if pos == 0 or neg == 0:
        return None
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    upper = np.cumsum(cnt)
    avg_rank = upper - (cnt - 1) / 2.0              # average 1-based rank of each tie group
    ranks = avg_rank[inv]
    return float((ranks[label].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def ranking_diagnostics(f, y, m) -> dict:
    """Diagnostics independent of the KEEP threshold (reported, not used for acceptance):
    switch_auc  AUC of max_a f[legal] for the rows where some non-KEEP action beats KEEP (max_a y > 0);
    pair_order_acc  share of rows with >= 2 legal non-KEEP actions of different value where the better one has the
                    higher prediction; regret_switch_rows = mean regret on the switch rows."""
    fm = np.where(m, f, -np.inf).max(axis=1)
    ym = np.where(m, y, -np.inf).max(axis=1)
    sw = ym > 0
    ok = np.isfinite(fm)
    out = {"switch_rows": int(sw.sum()), "switch_auc": _auc(fm[ok], sw[ok]) if ok.any() else None}
    a = decide(f, m)
    chosen = np.where(a == 0, 0.0, np.take_along_axis(np.where(m, y, np.nan), np.maximum(a - 1, 0)[:, None], 1)[:, 0])
    out["regret_switch_rows"] = float((np.maximum(ym, 0) - chosen)[sw].mean()) if sw.any() else None
    two = m.sum(axis=1) >= 2
    corr = 0
    tot = 0
    for i, j in ((0, 1), (0, 2), (1, 2)):
        r = two & m[:, i] & m[:, j] & (y[:, i] != y[:, j])
        tot += int(r.sum())
        corr += int(((f[r, i] - f[r, j]) * (y[r, i] - y[r, j]) > 0).sum())
    out["pair_order_acc"] = corr / tot if tot else None
    return out
