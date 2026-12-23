"""Principled Early-Stopping `(checkpoint, theta)` selection rules (zero arbitrary overtrading cutoffs).

Shared by Stage 2 (`nets2`) and offline benchmarks (`scripts/bench_es_rules.py`). Does not modify any frozen
`meta5/6/7/8/9` code. Supported rule specification dict:
  {
    "checkpoint_rule": "all" | "min_ce" | "no_patience" | "ce_1se" | "ce_1se_pre" | "top2_ce",
    "metric": "es_sqn" | "closed_sqn" | "z_exact" | "closed_z_exact" | "log_growth" | "sharpe_h"
              | "sortino_h" | "calmar_h" | "nw_sharpe_h" | "daily_sharpe" | "lcb_sharpe_h"
              | "no_best_trade" | "trade_sharpe",
    "min_es_closes": int (1 or 2; 2 = minimum degrees of freedom for sample variance of closed trades),
    "smooth_theta": bool (if True, 3-point moving average across adjacent theta values on the same checkpoint)
  }
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm, t as student_t

from ..extopt import meta5_pnl_measures as PM

VERSION = "nets2_es_select-1.0"

LEGACY_RULE = {
    "checkpoint_rule": "all",
    "metric": "es_sqn",
    "min_es_closes": 1,
    "smooth_theta": False,
}


def block_se(ce: np.ndarray, block: int = 60) -> float:
    """Hourly block standard error of minute cross-entropy (accounts for intraday serial correlation)."""
    n = len(ce) // block
    if n < 2:
        return float(ce.std(ddof=1) / math.sqrt(max(len(ce), 1))) if len(ce) > 1 else 0.0
    means = ce[: n * block].reshape(n, block).mean(axis=1)
    return float(means.std(ddof=1) / math.sqrt(n))


def allowed_checkpoints(ckpt_rule: str, es_ce: np.ndarray, es_ce_se: np.ndarray | None = None) -> set[int]:
    """Return the set of eligible checkpoint indices under `ckpt_rule`."""
    ces = np.asarray(es_ce, dtype=np.float64)
    n = len(ces)
    if n == 0:
        return set()
    best = int(np.argmin(ces))
    if ckpt_rule == "all":
        return set(range(n))
    if ckpt_rule == "min_ce":
        return {best}
    if ckpt_rule == "no_patience":
        return set(range(best + 1))
    if ckpt_rule == "top2_ce":
        return set(int(x) for x in np.argsort(ces)[:2])
    if ckpt_rule in ("ce_1se", "ce_1se_pre"):
        if es_ce_se is None:
            raise ValueError(f"checkpoint_rule={ckpt_rule!r} requires per-checkpoint es_ce_se")
        ses = np.asarray(es_ce_se, dtype=np.float64)
        thresh = ces[best] + ses[best]
        hi = best + 1 if ckpt_rule == "ce_1se_pre" else n
        return {i for i in range(hi) if ces[i] <= thresh}
    raise ValueError(f"unknown checkpoint_rule: {ckpt_rule!r}")


def _hourly_logret(eq: np.ndarray) -> np.ndarray:
    return np.diff(np.log(np.maximum(eq.astype(np.float64), 1e-6)))


def _z_from_trades(tr: np.ndarray) -> float:
    if len(tr) < 2:
        return float("nan")
    r = np.log1p(np.maximum(tr, -0.999999))
    s = r.std(ddof=1)
    if s <= 0.0:
        return float("nan")
    tstat = float(r.mean() / s * math.sqrt(len(r)))
    p_one = float(student_t.sf(tstat, df=len(r) - 1))
    return float(norm.isf(max(min(p_one, 1.0 - 1e-15), 1e-15)))


def score_pair(metric: str, i: int, es_trades: np.ndarray, es_eq: np.ndarray) -> float:
    """Compute one principled ES score for pair index `i`."""
    tr = PM.trades_of_pair(es_trades, i)
    h = _hourly_logret(es_eq[i])
    if metric == "es_sqn":
        return PM.m_trade_t(tr)
    if metric == "closed_sqn":
        ctr = es_trades[(es_trades[:, 0] == i) & (es_trades[:, 5] > 0.5), 4] if len(es_trades) else np.zeros(0)
        return PM.m_trade_t(ctr)
    if metric == "z_exact":
        return _z_from_trades(tr)
    if metric == "closed_z_exact":
        ctr = es_trades[(es_trades[:, 0] == i) & (es_trades[:, 5] > 0.5), 4] if len(es_trades) else np.zeros(0)
        return _z_from_trades(ctr)
    if metric == "log_growth":
        return PM.m_logret(h, tr)
    if metric == "sharpe_h":
        return PM.m_sharpe(h, tr)
    if metric == "sortino_h":
        return PM.m_sortino(h, tr)
    if metric == "calmar_h":
        eq = np.maximum(es_eq[i].astype(np.float64), 1e-6)
        ret = float(math.log(eq[-1] / eq[0]))
        peak = np.maximum.accumulate(eq)
        dd = float(np.max(1.0 - eq / peak))
        return ret / max(dd, 0.005)
    if metric == "no_best_trade":
        return PM.m_no_best(tr)
    if metric == "trade_sharpe":
        return PM.m_trade_sharpe(tr)
    if metric == "daily_sharpe":
        eq = np.maximum(es_eq[i].astype(np.float64), 1e-6)
        d = eq[::24]
        if len(d) < 3:
            return float("nan")
        r = np.diff(np.log(d))
        s = r.std(ddof=1)
        return float(r.mean() / s * math.sqrt(365.0)) if s > 0.0 else float("nan")
    if metric == "nw_sharpe_h":
        n = len(h)
        if n < 24:
            return float("nan")
        mu = float(h.mean())
        x = h - mu
        g0 = float(np.dot(x, x) / n)
        L = 6
        var = g0
        for lag in range(1, L + 1):
            w = 1.0 - lag / (L + 1.0)
            gl = float(np.dot(x[lag:], x[:-lag]) / n)
            var += 2.0 * w * gl
        return float(mu / math.sqrt(var) * math.sqrt(24 * 365)) if var > 0.0 else float("nan")
    if metric == "lcb_sharpe_h":
        s = h.std(ddof=1)
        if s <= 0.0 or len(h) < 24:
            return float("nan")
        sr = float(h.mean() / s)
        se = math.sqrt((1.0 + 0.5 * sr * sr) / len(h))
        return (sr - se) * math.sqrt(24 * 365)
    raise ValueError(f"unknown ES metric: {metric!r}")


def choose_pair(
    pairs: np.ndarray,
    es_closes: np.ndarray,
    es_trades: np.ndarray,
    es_eq: np.ndarray,
    es_ce: np.ndarray,
    rule: dict,
    es_ce_se: np.ndarray | None = None,
) -> tuple[int | None, float | None]:
    """Select one `(checkpoint, theta)` pair index under `rule`.

    Ties break identically to `meta6.choose_pair`: earlier checkpoint, then smaller theta.
    Notice: when `checkpoint_rule == 'min_ce'`, callers may pass only the single selected checkpoint's rows
    to `replay_many` (7-10x faster ES replay) and pass `es_ce=[0.0]` with `pairs[:, 0] == 0`.
    """
    ckpt_rule = str(rule["checkpoint_rule"])
    metric = str(rule["metric"])
    min_cl = int(rule.get("min_es_closes", 1))
    smooth_th = bool(rule.get("smooth_theta", False))

    allowed = allowed_checkpoints(ckpt_rule, es_ce, es_ce_se)
    n_pairs = len(pairs)
    raw = np.full(n_pairs, np.nan, np.float64)
    valid = np.zeros(n_pairs, bool)
    for i in range(n_pairs):
        ci = int(pairs[i, 0])
        if ci not in allowed or int(es_closes[i]) < min_cl:
            continue
        v = score_pair(metric, i, es_trades, es_eq)
        if np.isfinite(v):
            raw[i] = v
            valid[i] = True
    if not valid.any():
        return None, None

    scores = raw.copy()
    if smooth_th:
        n_th = len(np.unique(pairs[:, 1]))
        for i in range(n_pairs):
            if not valid[i]:
                continue
            ci, ti = divmod(i, n_th)
            nbrs = [ci * n_th + k for k in (ti - 1, ti, ti + 1) if 0 <= k < n_th]
            vals = [raw[j] for j in nbrs if np.isfinite(raw[j])]
            scores[i] = float(np.mean(vals))

    best, bkey = None, None
    for i in range(n_pairs):
        if not valid[i] or not np.isfinite(scores[i]):
            continue
        key = (float(scores[i]), -float(pairs[i, 0]), -float(pairs[i, 1]))
        if bkey is None or key > bkey:
            best, bkey = i, key
    return (None, None) if best is None else (best, float(bkey[0]))
