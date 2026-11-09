"""v3 set metric, TPE batching and four-horizon VP / RP on synthetic data (fast; no local data needed except the
optional source-compatibility test, skipped without the source repository)."""
from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from trilevel_v1.featgen import data, gen3, metric3, search3, tpe3


def _cfg(**corr):
    c = copy.deepcopy(gen3.config_v3())
    c["reference"]["params"].update(rounds=10, min_rows_leaf=100)
    c["correction"].update(min_rows_leaf=200, **corr)
    return c


def _problem(n=24000, seed=1, k_zero_share=0.05):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    s = rng.normal(size=n)
    y = np.column_stack([0.3 * X[:, 0] + 0.6 * s, -0.2 * X[:, 1] + 0.5 * s, 0.1 * X[:, 2] - 0.3 * s]) * 0.004 \
        + 0.002 * rng.normal(size=(n, 3))
    m = rng.random((n, 3)) < 0.7
    m[rng.random(n) < k_zero_share] = False                   # rows without any legal non-KEEP action
    B = 6
    edges = np.linspace(0, n, B + 1).astype(np.int64)
    block = np.repeat(np.arange(B), n // B)
    return X, s, np.where(m, y, 0.0), m, block, edges, rng


def _sm(cfg=None, **kw):
    X, s, y, m, block, edges, rng = _problem(**kw)
    sm = metric3.StageMetric(X, [f"x{j}" for j in range(X.shape[1])], y, m, block, edges, 50, cfg or _cfg(),
                             log=lambda *a: None)
    return sm, X, s, y, m, rng


# ------------------------------------------------------------------------------------------------ loss
def test_minute_weights_and_illegal_actions():
    rng = np.random.default_rng(0)
    m = rng.random((500, 3)) < 0.5
    w = metric3.minute_weights(m)
    k = m.sum(1)
    assert np.all(w[k == 0] == 0)
    assert np.allclose((w[:, None] * m).sum(1)[k > 0], 1.0)            # equal weight per minute
    F = rng.normal(size=(500, 3))
    y = rng.normal(size=(500, 3))
    y2 = np.where(m, y, 1e6 * rng.normal(size=y.shape))                # garbage targets of illegal actions
    assert metric3.loss(F, y, m, w) == metric3.loss(F, y2, m, w)
    g, h = metric3.grad_hess(F, y2, m, w)
    assert np.all(g[~m] == 0) and np.all(h[~m] == 0)
    one = np.zeros((1, 3), bool)
    one[0, 1] = True                                                   # k = 1: plain squared error
    assert metric3.loss(np.array([[0, 2.0, 0]]), np.zeros((1, 3)), one, metric3.minute_weights(one)) == 4.0


def test_gradient_hessian_finite_differences():
    rng = np.random.default_rng(2)
    F = rng.normal(size=(40, 3))
    y = rng.normal(size=(40, 3))
    m = rng.random((40, 3)) < 0.6
    w = metric3.minute_weights(m)
    g, h = metric3.grad_hess(F, y, m, w)
    e = 1e-6
    for i in range(40):
        for a in range(3):
            Fp, Fm = F.copy(), F.copy()
            Fp[i, a] += e
            Fm[i, a] -= e
            lp, lm = metric3.loss(Fp, y, m, w), metric3.loss(Fm, y, m, w)
            assert abs((lp - lm) / (2 * e) - g[i, a]) < 1e-6
            r = slice(i, i + 1)                                    # curvature from the row alone (no cancellation)
            Fp[i, a] += 1e-3 - e
            Fm[i, a] -= 1e-3 - e
            lp, l0, lm = (metric3.loss(Fp[r], y[r], m[r], w[r]), metric3.loss(F[r], y[r], m[r], w[r]),
                          metric3.loss(Fm[r], y[r], m[r], w[r]))
            assert abs((lp - 2 * l0 + lm) / 1e-6 - h[i, a]) < 1e-6
    # cross derivative is 0 (separable over actions)
    i = int(np.flatnonzero(m.sum(1) >= 2)[0])
    a, b = np.flatnonzero(m[i])[:2]
    r = slice(i, i + 1)

    def L(da, db):
        Fx = F[r].copy()
        Fx[0, a] += da
        Fx[0, b] += db
        return metric3.loss(Fx, y[r], m[r], w[r])
    e = 1e-3
    assert abs((L(e, e) - L(e, -e) - L(-e, e) + L(-e, -e)) / (4 * e * e)) < 1e-6


# ------------------------------------------------------------------------------------------------ correction kernels
def _naive(Kx, Kz, nc, F0, y, m, w, trees, depth, nb, lam, lr, min_rows, max_delta):
    K = np.hstack([Kx, Kz]).astype(np.int64)
    n = K.shape[0]
    miss = nb - 1
    D = np.zeros((n, 3))
    for _ in range(trees):
        r = F0[:nc] + D[:nc] - y[:nc]
        g = np.where(m[:nc], 2 * w[:nc, None] * r, 0.0)
        h = np.where(m[:nc], 2 * w[:nc, None], 0.0)
        node = np.zeros(nc, np.int64)
        splits = {}
        for d in range(depth):
            for q in range(2 ** d):
                idx = node == q
                GP, HP, CP = g[idx].sum(0), h[idx].sum(0), idx.sum()
                par = np.sum(GP ** 2 / (HP + lam))
                best, ch = 0.0, None
                for j in range(K.shape[1]):
                    c = K[:nc][idx, j]
                    for t in range(nb - 2):
                        for ml in (0, 1):
                            left = ((c <= t) & (c != miss)) | ((c == miss) & bool(ml))
                            cl = left.sum()
                            if cl < min_rows or CP - cl < min_rows:
                                continue
                            GL, HL = g[idx][left].sum(0), h[idx][left].sum(0)
                            gain = 0.5 * (np.sum(GL ** 2 / (HL + lam) + (GP - GL) ** 2 / (HP - HL + lam)) - par)
                            if gain > best + 1e-15:
                                best, ch = gain, (j, t, ml)
                splits[(d, q)] = ch
            new = node.copy()
            for q in range(2 ** d):
                idx = node == q
                ch = splits[(d, q)]
                if ch is None:
                    new[idx] = 2 * q
                    continue
                j, t, ml = ch
                c = K[:nc, j]
                left = ((c <= t) & (c != miss)) | ((c == miss) & bool(ml))
                new[idx & left] = 2 * q
                new[idx & ~left] = 2 * q + 1
            node = new
        leaf = np.zeros((2 ** depth, 3))
        for q in range(2 ** depth):
            idx = node == q
            leaf[q] = np.clip(-lr * g[idx].sum(0) / (h[idx].sum(0) + lam), -max_delta, max_delta)
        nd = np.zeros(n, np.int64)
        for d in range(depth):
            new = nd.copy()
            for q in range(2 ** d):
                idx = nd == q
                ch = splits[(d, q)]
                if ch is None:
                    new[idx] = 2 * q
                    continue
                j, t, ml = ch
                left = ((K[:, j] <= t) & (K[:, j] != miss)) | ((K[:, j] == miss) & bool(ml))
                new[idx & left] = 2 * q
                new[idx & ~left] = 2 * q + 1
            nd = new
        D += leaf[nd]
    return D


def test_correction_matches_naive_reference_with_offset_and_updated_residuals():
    rng = np.random.default_rng(3)
    n, nc, nb = 1500, 1000, 9
    Kx = rng.integers(0, nb, size=(n, 2)).astype(np.uint8)
    Kz = rng.integers(0, nb, size=(n, 2)).astype(np.uint8)
    F0 = 0.01 * rng.normal(size=(n, 3))
    y = F0 + 0.004 * (Kz[:, [0]] > 4) - 0.003 * (Kx[:, [1]] < 3) + 0.002 * rng.normal(size=(n, 3))
    m = rng.random((n, 3)) < 0.7
    w = metric3.minute_weights(m)
    args = (nc, F0, y, m, w, 5, 3, nb, 1.0, 0.3, 60.0, 0.01)
    D, cols = metric3.correction(Kx, Kz, *args)
    Dn = _naive(Kx, Kz, *args)
    assert np.allclose(D, Dn, atol=1e-13, rtol=0)
    assert (cols >= 2).any()                                          # Z columns were used


def test_sequential_residuals_not_independent_trees():
    n, nc = 4000, 3000
    Kx = np.zeros((n, 1), np.uint8)
    F0 = np.zeros((n, 3))
    c = 0.004
    y = np.full((n, 3), c)
    m = np.ones((n, 3), bool)
    w = metric3.minute_weights(m)
    lr, T = 0.1, 8
    D, _ = metric3.correction(Kx, np.zeros((n, 0), np.uint8), nc, F0, y, m, w, T, 3, 33, 1e-300, lr, 10.0, 1.0)
    assert np.allclose(D, c * (1 - (1 - lr) ** T), rtol=1e-12)        # boosting on updated residuals
    assert not np.allclose(D, T * lr * c)                             # not 8 trees on the same residual
    D0, _ = metric3.correction(Kx, np.zeros((n, 0), np.uint8), nc, y.copy(), y, m, w, T, 3, 33, 1.0, lr, 10.0, 1.0)
    assert np.all(D0 == 0)                                            # offset F0 = y: nothing left to correct


# ------------------------------------------------------------------------------------------------ stage metric
def test_fixed_mask_identical_budget_and_copies_score_zero():
    sm, X, s, y, m, rng = _sm()
    assert np.all(sm.block[sm.w == 0] == -1)                          # k_i = 0 rows outside the fixed mask
    r_noise = sm.evaluate(rng.normal(size=(X.shape[0], 1)), ["noise"])
    zn = rng.normal(size=X.shape[0])
    zn[rng.random(X.shape[0]) < 0.3] = np.nan                         # candidate NaNs never drop rows
    r_nan = sm.evaluate(zn[:, None], ["nan"])
    for r in ("ranking1", "ranking2"):
        assert r_noise["schemes"][r]["L_control"] == r_nan["schemes"][r]["L_control"] == sm.schemes[r]["L_control"]
    r_empty = sm.evaluate(np.zeros((X.shape[0], 0)), [])
    assert r_empty["score"] == 0.0 and r_empty["dL"] == 0.0           # same budget, no Z -> the control
    copy_ = sm.evaluate(np.column_stack([X[:, 0], 3 * X[:, 1] + 1, np.exp(X[:, 2])]), ["c0", "c1", "c2"])
    assert copy_["score"] == 0.0                                       # exact copies / monotone maps of X
    assert all(len(v["z_duplicates"]) == 3 for v in copy_["schemes"].values())
    # many ties (time-of-day-like column): the exact copy is removed; 2x + 3 merges values 1 ulp apart (sin(a) vs
    # sin(pi - a)) -> genuinely different codes in a few rows, NOT removed; its effect is measured, not assumed 0
    tod = np.sin(2 * np.pi * (np.arange(X.shape[0]) % 1440) / 1440)
    sm_t = metric3.StageMetric(np.column_stack([X, tod]), [f"x{j}" for j in range(5)], y, m, sm.block,
                               np.linspace(0, X.shape[0], 7).astype(np.int64), 50, _cfg(), log=lambda *a: None)
    ex = sm_t.evaluate(tod[:, None].copy(), ["t0"])
    assert ex["score"] == 0.0 and all(v["z_kept"] == 0 for v in ex["schemes"].values())
    aff = sm_t.evaluate((2 * tod + 3)[:, None], ["t1"])
    assert abs(aff["score"]) < 1e-4
    sig = sm.evaluate(s[:, None], ["s"])
    sig2 = sm.evaluate(np.column_stack([s, s, X[:, 0]]), ["s", "s_copy", "x0_copy"])
    assert sig["score"] > 0.05
    assert sig2["score"] == sig["score"]                              # an added copy changes nothing
    assert sm.evaluate(s[:, None], ["s"])["score"] == sig["score"]    # repetition identical


def test_known_dependence_noise_and_autocorrelation():
    sm, X, s, y, m, rng = _sm()
    n = X.shape[0]
    sc = [sm.evaluate((s + k * rng.normal(size=n))[:, None], ["z"])["score"] for k in (0.0, 0.5, 2.0, 8.0)]
    assert sc[0] > sc[1] > sc[2] > sc[3]
    noise = [sm.evaluate(rng.normal(size=(n, 3)), ["a", "b", "c"])["score"] for _ in range(5)]
    walks = [sm.evaluate(np.cumsum(rng.normal(size=(n, 2)), axis=0), ["a", "b"])["score"] for _ in range(5)]
    assert max(noise) < 0.1 * sc[0] and max(walks) < 0.1 * sc[0]


def test_interaction_limit_is_measured():
    sm, X, s, y, m, rng = _sm()
    n = X.shape[0]
    u = rng.random(n) > 0.5
    v = (s > 0) ^ u                                                   # each of (u, v) alone ~ independent of s
    pair = sm.evaluate(np.column_stack([u.astype(float), v.astype(float)]), ["u", "v"])["score"]
    alone = sm.evaluate(v.astype(float)[:, None], ["v"])["score"]
    oracle = sm.evaluate((s > 0).astype(float)[:, None], ["sign"])["score"]
    assert alone < 0.2 * oracle                                       # marginal column carries ~ nothing
    assert pair <= oracle + 1e-12                                     # depth-3 greedy trees: at most the oracle
    # recorded, not asserted: greedy trees may miss pure XOR (first split has ~ no gain)


def test_zero_control_status():
    X, s, y, m, block, edges, rng = _problem()
    sm = metric3.StageMetric(X, ["a", "b", "c", "d"], np.zeros_like(y), m, block, edges, 50, _cfg(),
                             log=lambda *a: None)
    r = sm.evaluate(s[:, None], ["s"])
    assert r["status"] == "CONTROL_LOSS_ZERO" and r["score"] is None


# ------------------------------------------------------------------------------------------------ VP / RP packages
def _ohlcv(n=6000, seed=4):
    rng = np.random.default_rng(seed)
    c = 60000 + np.cumsum(rng.normal(0, 20, n))
    o = c + rng.normal(0, 5, n)
    hi = np.maximum(o, c) + np.abs(rng.normal(0, 15, n))
    lo = np.minimum(o, c) - np.abs(rng.normal(0, 15, n))
    v = np.abs(rng.normal(3, 1, n))
    gap = rng.random(n) < 0.01
    cols = {"open": o, "high": hi, "low": lo, "close": c, "volume": v}
    for k in cols:
        cols[k] = np.where(gap, np.nan, cols[k])
    return cols


def test_vp_rp_full_sets_and_state():
    cols = _ohlcv()
    for fam in ("VP", "RP"):
        p = gen3.source_default(fam)
        names = gen3.column_names(fam, p)
        assert len(names) == 28 and len(set(names)) == 28
        assert all(any(f"_{h}_" in nm for h in gen3.HORIZONS) for nm in names)
        g = gen3.make(fam, p)
        x = g.run(cols)
        assert x.shape == (6000, 28)
        # chunks with save / load == uninterrupted, and after-candle update order kept
        tmp = Path(tempfile.mkdtemp())
        g2 = gen3.make(fam, p)
        parts = []
        for i, (a, b) in enumerate(((0, 1000), (1000, 1001), (1001, 3500), (3500, 6000))):
            parts.append(g2.run({k: v[a:b] for k, v in cols.items()}))
            f = gen3.save_state(g2, fam, p, tmp / f"s{i}.npz")
            g2, _ = gen3.load_state(f, fam, p)
        assert np.array_equal(np.vstack(parts), x, equal_nan=True)
        shutil.rmtree(tmp, ignore_errors=True)
    vp = dict(gen3.source_default("VP"), neighbor_bins=3)
    assert len(gen3.outputs("VP", vp)) == 4 * (2 * 3 + 3)


def _src(name, fname):
    root = Path(gen3.config_v3()["source"]["local_path"])
    f = root / "features" / fname
    if not f.exists():
        pytest.skip("source repository 5min_up_down_pred not available")
    tmp = Path(tempfile.mkdtemp())
    shutil.copy(f, tmp / f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, tmp / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vp_rp_package_equals_source_all_horizons():
    pytest.importorskip("pandas")
    cols = _ohlcv(8000)
    ok = np.all(np.isfinite(np.column_stack(list(cols.values()))), axis=1)
    vps = _src("vp_src3", "volume_profile_fixed_range.py")
    rps = _src("rp_src3", "reaction_profile_fixed_grid.py")
    vp_alt = dict(gen3.source_default("VP"), neighbor_bins=1, short_step=3, medium_step=7, long_step=11, all_step=2,
                  short_half_life=500, medium_local_window=4, long_sigma_divisor=6.0, all_min_sigma=1.5)
    rp_alt = dict(gen3.source_default("RP"), bin_size=3, neighbor_bins=1.5, short_local_window=8,
                  medium_half_life=900, long_local_window=100)
    for fam, p in (("VP", gen3.source_default("VP")), ("VP", vp_alt), ("RP", gen3.source_default("RP")),
                   ("RP", rp_alt)):
        ours = gen3.make(fam, p).run(cols)
        sc = gen3.to_source_config(fam, p)
        if fam == "VP":
            src, st = vps.build_volume_profile_feature_matrix_from_arrays(cols["high"], cols["low"], cols["volume"], sc)
            src_names = list(st["feature_columns"])
        else:
            src, st = rps.build_reaction_profile_feature_matrix_from_arrays(cols["open"], cols["high"], cols["low"],
                                                                            cols["close"], sc)
            src_names = list(st["feature_columns"])
        assert [f"{fam.lower()}_{o}" for o in gen3.outputs(fam, p)] == src_names
        assert np.array_equal(ours[ok], src[ok], equal_nan=True)


# ------------------------------------------------------------------------------------------------ TPE batching
class _Ctx:
    def __init__(self, cols, block):
        self.cols = cols
        self.block = block
        self.n = cols["close"].shape[0]


def _synthetic_study_env(tmp_path, n=24000):
    cols = _ohlcv(n, seed=9)
    X, s, y, m, block, edges, rng = _problem(n)
    cfg = _cfg()
    cfg["search"]["per_generator"].update(unique_valid=14, n_startup=6, batch=4, max_asks=60)
    ret = np.nan_to_num(np.diff(np.log(cols["close"]), prepend=np.nan))
    y = np.where(m, y + 0.003 * np.sign(np.convolve(ret, np.ones(30), "same"))[:, None], 0.0)
    sm = metric3.StageMetric(X, [f"x{j}" for j in range(4)], y, m, block, edges, 50, cfg, log=lambda *a: None)
    return cfg, sm, _Ctx(cols, sm.block)


def test_study_resume_mid_batch_and_workers(tmp_path, monkeypatch):
    cfg, sm, ctx = _synthetic_study_env(tmp_path)
    a = search3.Search3("syn", cfg, root=tmp_path / "a", log=lambda *x: None, workers=4)
    pa = tmp_path / "a.json"
    ra, done = a.run_study(ctx, sm, 0, "MA", pa, "k1")
    assert done and search3.Search3.study_counts(ra)["unique_valid"] == 14
    b = search3.Search3("syn", cfg, root=tmp_path / "b", log=lambda *x: None, workers=1)
    pb = tmp_path / "b.json"
    rb1, done = b.run_study(ctx, sm, 0, "MA", pb, "k1", stop_after=6)      # stops inside the 2nd batch
    assert not done and json.loads(pb.read_text())["pending"] is not None
    first = set(json.loads(pb.read_text())["evals"]) | set(json.loads(pb.read_text())["pending"]["results"])
    calls = []
    orig = search3.Search3.evaluate

    def spy(self, ctx_, sm_, fam, params, shift=0):
        calls.append(gen3.key(fam, params))
        return orig(self, ctx_, sm_, fam, params, shift)
    monkeypatch.setattr(search3.Search3, "evaluate", spy)
    b2 = search3.Search3("syn", cfg, root=tmp_path / "b", log=lambda *x: None, workers=3)
    rb, done = b2.run_study(ctx, sm, 0, "MA", pb, "k1")
    assert done and not set(calls) & first                             # nothing evaluated twice
    strip = lambda r: [(t["number"], t["key"], t["state"], t["value"], t["mode"]) for t in r["trials"]]  # noqa: E731
    assert strip(ra) == strip(rb)
    assert any(t["mode"] == "tpe" for t in ra["trials"])
    with pytest.raises(RuntimeError, match="refusing to mix"):
        b2.run_study(ctx, sm, 0, "MA", pb, "other-study-key")


def test_invalid_proposals_are_rejections_and_duplicates_counted():
    cfg = gen3.config_v3()
    can, why = gen3.canonicalize("MACD", {"fast_source": "close", "slow_source": "close", "fast_period": 10,
                                          "slow_period": 10, "signal_period": 9, "fast_ma_type": "EMA",
                                          "slow_ma_type": "EMA", "signal_ma_type": "EMA"}, cfg)
    assert can is None and "identical" in why
    a, _ = gen3.canonicalize("STOCH", {"fastK_period": 5, "slowK_period": 1, "slowD_period": 3,
                                       "slowD_ma_type": "SMA"}, cfg)
    b, _ = gen3.canonicalize("STOCH", {"fastK_period": 5, "slowK_period": 1, "slowD_period": 3,
                                       "slowD_ma_type": "SMA", "slowK_ma_type": "EMA"}, cfg)
    assert a == b                                                      # unused smoothing kind -> one canonical form
    h, _ = gen3.canonicalize("MA", {"ma_type": "HMA", "ma_period": 2, "source": "close"}, cfg)
    assert h["ma_period"] == 4
    p1 = tpe3.plan_batch("RP", cfg, [], 3, 0, 8)
    p2 = tpe3.plan_batch("RP", cfg, [], 3, 0, 8)
    assert p1 == p2 and all(x["mode"] == "startup_random" for x in p1)
    for x in p1:
        hl = [x["params"][f"{h}_half_life"] for h in gen3.HORIZONS[:3]]
        assert hl[0] < hl[1] < hl[2]


def test_holdout_is_refused():
    with pytest.raises(RuntimeError, match="holdout"):
        data.load_targets("full", "f4_h0")
