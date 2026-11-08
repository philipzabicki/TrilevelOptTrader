"""Loss adv-sq-1.0 (finite-difference gradient / Hessian, decision, regret bound) and the histogram stump probe
(brute force split search, exact chronological dL, no use of later blocks)."""
from __future__ import annotations

import numpy as np
import pytest

from trilevel_v1.featgen import loss, probe


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(-0.01, 0.01, (n, 3))
    m = rng.random((n, 3)) < 0.7
    f = rng.normal(-0.01, 0.01, (n, 3))
    return f, y, m


def test_gradient_hessian_finite_differences():
    f, y, m = _toy()
    g, h = loss.grad_hess(f, y, m)
    eps = 1e-6
    for i, a in [(0, 0), (5, 1), (17, 2), (100, 0)]:
        fp, fm = f.copy(), f.copy()
        fp[i, a] += eps
        fm[i, a] -= eps
        num_g = (loss.loss(fp, y, m) - loss.loss(fm, y, m)) / (2 * eps)
        num_h = (loss.loss(fp, y, m) - 2 * loss.loss(f, y, m) + loss.loss(fm, y, m)) / eps ** 2
        assert num_g == pytest.approx(g[i, a], abs=1e-8)
        assert num_h == pytest.approx(h[i, a], rel=1e-3, abs=1e-6)
    # separable: mixed second derivatives vanish
    fpp = f.copy(); fpp[3, 0] += eps; fpp[3, 1] += eps
    fpm = f.copy(); fpm[3, 0] += eps; fpm[3, 1] -= eps
    fmp = f.copy(); fmp[3, 0] -= eps; fmp[3, 1] += eps
    fmm = f.copy(); fmm[3, 0] -= eps; fmm[3, 1] -= eps
    mixed = (loss.loss(fpp, y, m) - loss.loss(fpm, y, m) - loss.loss(fmp, y, m) + loss.loss(fmm, y, m)) / (4 * eps ** 2)
    assert abs(mixed) < 1e-4


def test_decision_and_regret_bound():
    f, y, m = _toy(2000, 1)
    a = loss.decide(f, m)
    assert ((a == 0) | m[np.arange(len(a)), np.maximum(a - 1, 0)]).all()   # never an illegal action
    dec = np.ones(len(a), bool)
    eps_req = np.abs(np.random.default_rng(2).normal(0, 1e-3, (len(a), 4)))
    met = loss.decision_metrics(f, y, m, dec, eps_req, [0.0, 0.01])
    assert met["mean_regret"] >= 0
    yy = np.where(m, y, -np.inf)
    best = np.maximum(yy.max(1), 0)
    chosen = np.where(a == 0, 0, np.take_along_axis(np.where(m, y, np.nan), np.maximum(a - 1, 0)[:, None], 1)[:, 0])
    err = np.where(m, np.abs(f - y), 0).max(1)
    assert (best - chosen <= 2 * err + 1e-15).all()
    perfect = loss.decision_metrics(np.where(m, y, 0), y, m, dec, eps_req, [0.0])
    assert perfect["mean_regret"] == pytest.approx(0, abs=1e-15)
    # ties -> KEEP
    assert loss.decide(np.zeros((1, 3)), np.ones((1, 3), bool))[0] == 0


def _brute(x, g, h, lam, min_rows, md, bins_edges):
    """Brute force over all thresholds / missing directions on raw rows."""
    na = g.shape[1]
    codes = np.empty(len(x), np.int32)
    probe.bin_codes(x, bins_edges, codes)
    nb = len(bins_edges) + 1

    def obj(sel):
        tot = 0.0
        for a in range(na):
            G, H = g[sel, a].sum(), h[sel, a].sum()
            d = np.clip(-G / (H + lam), -md, md)
            tot += -(G * d + 0.5 * (H + lam) * d * d)
        return tot
    parent = obj(np.ones(len(x), bool))
    best = 0.0
    for t in range(nb - 1):
        for ml in (False, True):
            left = np.where(codes == nb, ml, codes <= t)
            if left.sum() < min_rows or (~left).sum() < min_rows:
                continue
            best = max(best, obj(left) + obj(~left) - parent)
    return best


@pytest.mark.parametrize("md", [1e9, 0.002])
def test_stump_matches_brute_force_and_exact_dloss(md):
    rng = np.random.default_rng(4)
    n = 3000
    x = rng.normal(size=n)
    x[rng.random(n) < 0.05] = np.nan
    f, y, m = _toy(n, 5)
    y[:, 0] += 0.01 * (np.nan_to_num(x) > 0.5)
    g, h = loss.grad_hess(f, y, m)
    edges = probe.make_edges(x, 16)
    codes = np.empty(n, np.int32)
    probe.bin_codes(x, edges, codes)
    G, H, C = probe.build_hist(codes, g, h, np.zeros(n, np.int64), np.zeros(n, np.int64), 1, len(edges) + 1)
    gain, thr, ml, dL, dR, dP = probe.fit_stump(G[0, 0], H[0, 0], C[0, 0], 1.0, 100, md)
    assert gain == pytest.approx(_brute(x, g, h, 1.0, 100, md, edges), rel=1e-10)
    assert thr >= 0
    # exact dL from the histogram equals the direct loss change of the corrected prediction
    nb = len(edges) + 1
    left = np.where(codes == nb, ml, codes <= thr)
    f2 = f + np.where(left[:, None], dL, dR)
    f3 = f + dP
    ds, dc = probe.eval_correction(G[0, 0], H[0, 0], thr, ml, dL, dR, dP)
    assert ds == pytest.approx(loss.loss(f2, y, m) - loss.loss(f, y, m), rel=1e-9, abs=1e-15)
    assert dc == pytest.approx(loss.loss(f3, y, m) - loss.loss(f, y, m), rel=1e-9, abs=1e-15)
    if md < 1:
        assert np.all(np.abs(np.r_[dL, dR, dP]) <= md + 1e-15)


def test_score_uses_only_allowed_past():
    rng = np.random.default_rng(7)
    n = 6000
    x = rng.normal(size=n)
    f, y, m = _toy(n, 8)
    y[:, 1] += 0.01 * (x > 0)
    g, h = loss.grad_hess(f, y, m)
    block = np.repeat(np.arange(6), n // 6).astype(np.int64)
    strat = rng.integers(0, 3, n).astype(np.int64)
    base = np.array([loss.loss(f[block == b], y[block == b], m[block == b]) for b in range(6)])
    cfg = {"bins": 32, "lambda": 1.0, "min_rows_leaf": 50, "max_delta": 0.05,
           "evaluations": [[[1, 2], 3], [[1, 2, 3], 4], [[1, 2, 3, 4], 5]]}
    r1 = probe.score_column(x, g, h, block, strat, base, cfg)
    assert r1["score_global"] > 0 and r1["improved_global"] == 3
    # perturb the last block (features and gradients): evaluations that end before it are unchanged
    x2, g2 = x.copy(), g.copy()
    last = block == 5
    x2[last] = rng.normal(size=last.sum()) * 10
    g2[last] *= -3
    r2 = probe.score_column(x2, g2, h, block, strat, base, cfg)
    assert r1["evals"][:2] == r2["evals"][:2]
    # block 0 (no OOF baseline) and unscored rows never enter
    g3 = g.copy()
    g3[block == 0] = 99.0
    r3 = probe.score_column(x, g3, h, block, strat, base, cfg)
    assert r3["evals"] == r1["evals"]


def test_auc_and_ranking_diagnostics():
    rng = np.random.default_rng(9)
    s = np.round(rng.normal(size=300), 1)          # ties
    lab = rng.random(300) < 0.3
    pairs = [(a > b) + 0.5 * (a == b) for a in s[lab] for b in s[~lab]]
    assert loss._auc(s, lab) == pytest.approx(np.mean(pairs), rel=1e-12)
    f, y, m = _toy(500, 3)
    d = loss.ranking_diagnostics(np.where(m, y, 0.0), y, m)      # perfect predictor
    assert d["pair_order_acc"] == 1.0 and d["regret_switch_rows"] == pytest.approx(0.0, abs=1e-15)
