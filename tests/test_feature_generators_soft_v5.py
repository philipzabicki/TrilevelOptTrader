"""Soft feature selection v5 (instruction 2026-11-14 §14.5-§14.12): CE / gradient / curvature vs independent references
and finite differences, the 2x2 leaf step and its cap, the split gain vs a brute-force search, the exact fast
correction, train-only fitting, validation-only shifts, score from sums, duplicates, a known dependency, two
generations / new studies / restart, and the boundaries of the legacy v4 path."""
from __future__ import annotations

import copy
import json
import math
import threading

import numpy as np
import pytest

from trilevel_v1.featgen import gbdt5, metric5, select5

CFG = select5.load_config()


# ------------------------------------------------------------------------------------------------ helpers
def ref_ce(F, q):
    """Independent: -sum_c q_c log softmax(z)_c with z = (0, uL, uS), float64 log-sum-exp by numpy."""
    z = np.column_stack([np.zeros(len(F)), F])
    mx = z.max(axis=1, keepdims=True)
    lsm = z - (mx + np.log(np.exp(z - mx).sum(axis=1, keepdims=True)))
    return -(q * lsm).sum(axis=1)


def rand_q(rng, n):
    """Dirichlet rows, 30% exact one-hot (zeros in q), stored as float32 (mass != 1 by rounding)."""
    q = rng.dirichlet([0.3, 0.3, 0.3], size=n)
    z = rng.random(n) < 0.3
    q[z] = np.eye(3)[rng.integers(0, 3, z.sum())]
    q = q.astype(np.float32).astype(np.float64)
    assert np.abs(q.sum(1) - 1).max() < 1e-6
    return q


def small_cfg(warm=200, block=1500, min_ref=50, min_corr=80, rounds=20):
    c = copy.deepcopy(CFG)
    c["cv"]["warmup_minutes"] = warm
    c["reference"].update(rounds=rounds, min_rows_leaf=min_ref)
    c["correction"].update(min_rows_leaf=min_corr)
    return c, warm + 6 * block


def synth_teacher(n, cfg, seed=0, hidden=None, strength=2.0):
    """q from a hidden signal (soft), X = 3 columns of noise + 1 weak column; mask all rows from warm-up."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    X[rng.random((n, 4)) < 0.02] = np.nan
    h = hidden if hidden is not None else np.zeros(n)
    uL = 0.3 * np.nan_to_num(X[:, 0]) + strength * h
    uS = -0.2 * np.nan_to_num(X[:, 1]) - strength * h
    z = np.column_stack([np.zeros(n), uL, uS])
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    q = (0.8 * p + 0.2 * np.eye(3)[np.argmax(p + rng.gumbel(size=p.shape) * 0.3, axis=1)])
    q = q.astype(np.float32).astype(np.float64)
    mask = np.ones(n, bool)
    return metric5.Teacher.from_arrays("synthetic", q, mask, cfg), X


# ------------------------------------------------------------------------------------------------ 14.6 loss pieces
def test_ce_matches_independent_and_soft_ce_module():
    rng = np.random.default_rng(0)
    n = 2000
    F = rng.normal(0, 3, (n, 2))
    F[:5] = [[700, -700], [-700, 700], [0, 0], [50, 49.9], [-1e3, -1e3]]   # extreme logits
    q = rand_q(rng, n)
    out = np.empty(n)
    gbdt5.ce_rows(F, q, out)
    assert np.allclose(out, ref_ce(F, q), rtol=1e-12, atol=1e-12)
    assert np.isclose(gbdt5.ce_sum(F, q), ref_ce(F, q).sum(), rtol=1e-12)
    torch = pytest.importorskip("torch")
    from trilevel_v1.target_eng import soft_ce
    z = torch.tensor(np.column_stack([np.zeros(n), F])[5:], dtype=torch.float64)
    t = soft_ce.torch_ce_prob_targets(z.double(), torch.tensor(q[5:])).double()
    assert np.allclose(out[5:], ref_ce(F[5:], q[5:]), rtol=1e-12)
    assert np.allclose(out[5:], t.numpy(), rtol=1e-5, atol=1e-5)          # torch path is float32 by design


def test_gradient_and_full_curvature_finite_differences():
    rng = np.random.default_rng(1)
    n = 300
    F = rng.normal(0, 2, (n, 2))
    q = rand_q(rng, n)
    q[0] = [1.0, 0.0, 0.0]
    q[1] = [0.0, 0.0, 1.0]
    q[2] = np.array([0.2, 0.3, 0.5], np.float32).astype(np.float64) * (1 + 3e-7)   # mass off by float32 error
    g = np.empty((n, 2))
    h = np.empty((n, 3))
    gbdt5.grad_hess(F, np.zeros((0, 2)), q, g, h)
    eps = 1e-5
    for a in range(2):
        dp, dm = F.copy(), F.copy()
        dp[:, a] += eps
        dm[:, a] -= eps
        fd = (ref_ce(dp, q) - ref_ce(dm, q)) / (2 * eps)
        assert np.allclose(g[:, a], fd, rtol=1e-6, atol=1e-8)
        gp, gm, hh = np.empty((n, 2)), np.empty((n, 2)), np.empty((n, 3))
        gbdt5.grad_hess(dp, np.zeros((0, 2)), q, gp, hh)
        gbdt5.grad_hess(dm, np.zeros((0, 2)), q, gm, hh)
        col = (gp - gm) / (2 * eps)
        if a == 0:
            assert np.allclose(h[:, 0], col[:, 0], rtol=1e-5, atol=1e-8)
            assert np.allclose(h[:, 1], col[:, 1], rtol=1e-5, atol=1e-8)
        else:
            assert np.allclose(h[:, 1], col[:, 0], rtol=1e-5, atol=1e-8)
            assert np.allclose(h[:, 2], col[:, 1], rtol=1e-5, atol=1e-8)
    # positive semi-definite curvature, exact gradient includes the mass m (no renormalisation)
    det = h[:, 0] * h[:, 2] - h[:, 1] ** 2
    assert np.all(h[:, 0] >= 0) and np.all(det >= -1e-15)


def test_leaf_step_cap_rule_and_improvement():
    rng = np.random.default_rng(2)
    for _ in range(2000):
        G = rng.normal(0, rng.choice([0.01, 1, 100, 1e4]), 2)
        M = rng.normal(size=(2, 2))
        H = M @ M.T * rng.choice([1e-3, 1, 1e3])
        lam, cap = 1.0, 1.0
        dL, dS, imp = gbdt5.step(G[0], G[1], H[0, 0], H[0, 1], H[1, 1], lam, cap)
        A = H + lam * np.eye(2)
        dstar = -np.linalg.solve(A, G)
        t = min(1.0, cap / np.abs(dstar).max())
        d = dstar * t
        assert np.allclose([dL, dS], d, rtol=1e-9, atol=1e-12)
        assert max(abs(dL), abs(dS)) <= cap * (1 + 1e-12)
        qimp = -(G @ d + 0.5 * d @ A @ d)
        assert np.isclose(imp, qimp, rtol=1e-9, atol=1e-12)
        assert imp >= -1e-12                                           # never worse than the zero step
        if t == 1.0:
            assert np.isclose(imp, 0.5 * G @ np.linalg.solve(A, G), rtol=1e-9, atol=1e-12)
        else:
            assert imp <= 0.5 * G @ np.linalg.solve(A, G) + 1e-9


def test_tree_split_matches_brute_force_depth1():
    rng = np.random.default_rng(3)
    n, k, bins = 3000, 3, 8
    X = rng.normal(size=(n, k))
    X[rng.random((n, k)) < 0.05] = np.nan
    q = rand_q(rng, n)
    F0 = rng.normal(0, 0.5, (n, 2))
    K = np.empty((n, k), np.uint8)
    for j in range(k):
        gbdt5.codes(X[:, j], gbdt5.column_edges(X[:, j], bins), bins, K, j)
    g = np.empty((n, 2))
    h = np.empty((n, 3))
    gbdt5.grad_hess(F0, np.zeros((0, 2)), q, g, h)
    lam, cap, min_rows, nb = 1.0, 1.0, 100.0, bins + 1
    node_of = np.zeros(n, np.int64)
    Hs = np.zeros((1, k, nb, 6))
    Hsp = np.zeros((1, k, nb, 6))
    sc, st, sm = np.full(1, -1, np.int64), np.full(1, -1, np.int64), np.zeros(1, np.bool_)
    tb, tg, ti = np.zeros(1), np.zeros((1, 6)), np.zeros(1)
    leaf = gbdt5.fit_tree(K, np.zeros((n, 0), np.uint8), g, h, nb, 1, lam, 0.1, cap, min_rows, node_of, Hs, Hsp,
                          sc, st, sm, tb, tg, ti)

    def imp(rows):
        G = g[rows].sum(0)
        Hm = h[rows].sum(0)
        A = np.array([[Hm[0] + lam, Hm[1]], [Hm[1], Hm[2] + lam]])
        d = -np.linalg.solve(A, G)
        d *= min(1.0, cap / np.abs(d).max())
        return -(G @ d + 0.5 * d @ A @ d), d
    ip, _ = imp(np.arange(n))
    best = (0.0, -1, -1, False)
    for j in range(k):
        for t in range(nb - 2):
            for ml in (False, True):
                left = (K[:, j] <= t) & (K[:, j] != bins) | ((K[:, j] == bins) & ml)
                if left.sum() < min_rows or (~left).sum() < min_rows:
                    continue
                gain = imp(np.flatnonzero(left))[0] + imp(np.flatnonzero(~left))[0] - ip
                if gain > best[0] + 1e-12:
                    best = (gain, j, t, ml)
    assert (sc[0], st[0], bool(sm[0])) == best[1:]
    assert np.isclose(tb[0], best[0], rtol=1e-9)
    left = (K[:, best[1]] <= best[2]) & (K[:, best[1]] != bins) | ((K[:, best[1]] == bins) & best[3])
    assert np.allclose(leaf[0], 0.1 * imp(np.flatnonzero(left))[1], rtol=1e-9)
    assert np.allclose(leaf[1], 0.1 * imp(np.flatnonzero(~left))[1], rtol=1e-9)


def test_fast_correction_bitwise_equal_full_fit_with_late_start():
    """Candidates that never win (start 8), win at once (start 0) and win only in a later tree (0 < start < 8):
    the replayed control + fitted rest equals the plain full fit on [X, Z] bitwise."""
    rng = np.random.default_rng(4)
    n, nb = 6000, 33
    q = rng.dirichlet([0.3] * 3, size=n).astype(np.float32).astype(np.float64)
    X = np.column_stack([(q[:, 1] - q[:, 2]) + 0.5 * rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)])
    F0 = np.zeros((n, 2))
    Kx = np.empty((n, 3), np.uint8)
    for j in range(3):
        gbdt5.codes(X[:, j], gbdt5.column_edges(X[:, j], 32), 32, Kx, j)
    ctrl = gbdt5.control_fit(Kx, F0, q, Kx[:10], 8, 3, nb, 1.0, 0.1, 1.0, 200.0)
    starts = set()
    for w, s in [(0.0, 0), (0.05, 1), (0.07, 2), (0.075, 3), (0.085, 2), (0.09, 1), (0.3, 0), (2.0, 1)]:
        r = np.random.default_rng(s)
        Z = np.column_stack([w * (q[:, 0] - 0.33) + 0.3 * r.normal(size=n), X[:, 1]])   # + an exact duplicate of X
        Kz = np.empty((n, 2), np.uint8)
        for j in range(2):
            gbdt5.codes(Z[:, j], gbdt5.column_edges(Z[:, j], 32), 32, Kz, j)
        start, C_col, C_thr, C_ml, C_leaf = gbdt5.candidate_fit(Kx, Kz, F0, q, 8, 3, nb, 1.0, 0.1, 1.0, 200.0,
                                                                 ctrl[0], ctrl[1], ctrl[2], ctrl[4], ctrl[5],
                                                                 ctrl[7], ctrl[8], ctrl[9])
        F_col, F_thr, F_ml, F_leaf, D = gbdt5.full_fit(Kx, Kz, F0, q, 8, 3, nb, 1.0, 0.1, 1.0, 200.0)
        tr = np.arange(8)[:, None]
        assert np.array_equal(np.where(tr < start, ctrl[0], C_col), F_col)
        assert np.array_equal(np.where(tr < start, ctrl[1], C_thr), F_thr)
        assert np.array_equal(np.where(tr < start, ctrl[2], C_ml), F_ml)
        assert np.array_equal(np.where(tr[:, :, None] < start, ctrl[3], C_leaf), F_leaf)
        assert not np.any(F_col == 4)                                  # the duplicate of X1 never splits (X first)
        starts.add(int(start))
    assert 8 in starts and 0 in starts and any(0 < s < 8 for s in starts)


# ------------------------------------------------------------------------------------------------ stage level
@pytest.fixture(scope="module")
def stage_env():
    cfg, n = small_cfg()
    rng = np.random.default_rng(7)
    hidden = rng.normal(size=n)
    t, X = synth_teacher(n, cfg, seed=7, hidden=hidden, strength=1.5)
    st = metric5.Stage(t, X, ["x0", "x1", "x2", "x3"], cfg, log=lambda *a: None)
    st.set_shifts({"base_seed": 37, "generation": 1, "generator": "TEST"})
    return cfg, n, t, X, st, hidden


def test_train_only_fit_validation_q_does_not_change_parameters(stage_env):
    cfg, n, t, X, st, hidden = stage_env
    q2 = t.q.copy()
    for f in t.folds:
        q2[f["val"]] = q2[f["val"]][:, [2, 0, 1]]
    # rows of fold-1 validation are train rows of later folds: change only the last validation block
    a, b = t.folds[-1]["val_block"]
    q3 = t.q.copy()
    q3[a:b] = q2[a:b]
    t3 = metric5.Teacher.from_arrays("synthetic", q3, t.mask, cfg)
    st3 = metric5.Stage(t3, X, st.names, cfg, log=lambda *a: None)
    f, f3 = st.folds[-1], st3.folds[-1]
    assert np.array_equal(f["F0_tr"], f3["F0_tr"]) and np.array_equal(f["F0_v"], f3["F0_v"])
    for i in (0, 1, 2, 3):
        assert np.array_equal(f["ctrl"][i], f3["ctrl"][i])
    assert f["L_control"] != f3["L_control"]


def test_shifts_rule():
    m = {"base_seed": 37, "teacher": "t", "generation": 1, "generator": "MA", "fold": 1}
    a = metric5.fold_shifts(111972, m)
    assert a == metric5.fold_shifts(111972, dict(m)) and len(set(a)) == 3
    assert all(math.ceil(0.1 * 111972) <= d <= math.floor(0.9 * 111972) for d in a)
    assert a != metric5.fold_shifts(111972, dict(m, fold=2))
    with pytest.raises(ValueError):
        metric5.fold_shifts(3, m)
    assert len(metric5.fold_shifts(30, m)) == 3


def test_validation_only_shift_matches_explicit_roll_and_one_fit_per_fold(stage_env, monkeypatch):
    cfg, n, t, X, st, hidden = stage_env
    rng = np.random.default_rng(8)
    Z = np.column_stack([hidden + 0.3 * rng.normal(size=n), rng.normal(size=n)])
    Z[rng.random(n) < 0.03, 0] = np.nan
    calls = []
    orig = gbdt5.candidate_fit

    def counting(*a, **k):
        calls.append(1)
        return orig(*a, **k)
    monkeypatch.setattr(gbdt5, "candidate_fit", counting)
    r = st.evaluate(Z)
    assert len(calls) == len(st.folds)                                    # one D_XZ fit per fold, none for shifts
    monkeypatch.setattr(gbdt5, "candidate_fit", orig)
    for fi, f in enumerate(st.folds):
        for j, d in enumerate([0] + st.shifts[f["fold"]]):
            Zs = Z.copy()
            Zs[f["a"]:f["b"]] = np.roll(Z[f["a"]:f["b"]], d, axis=0)       # all columns and NaN masks jointly
            rr = st.evaluate_fold(fi, Zs)
            assert rr["L"][0] == r["folds"][fi]["L"][j]                     # bitwise: same fit, same arithmetic
    # BASE+ and the mask are unchanged by construction: the control sum does not depend on Z
    assert r["L_control"] == st.L_control


def test_score_from_sums_equals_concatenation_and_combine_rules(stage_env):
    cfg, n, t, X, st, hidden = stage_env
    Z = np.column_stack([hidden + 0.5 * np.random.default_rng(9).normal(size=n)])
    r = st.evaluate(Z)
    assert r["status"] == "OK" and r["score"] is not None
    Lc = sum(f["L_control"] for f in r["folds"])
    assert Lc == r["L_control"]
    s = [(r["L_control"] - x) / r["L_control"] for x in r["L"]]
    assert np.allclose(r["s"], s, rtol=0, atol=0)
    assert r["score"] == s[0] - max(0.0, *s[1:])
    # control sum vs independent concatenation of all validation rows
    ce = []
    for f in st.folds:
        ce.append(ref_ce(f["F0_v"] + f["ctrl"][10][-1], f["qv"]))
    assert np.isclose(np.concatenate(ce).sum(), st.L_control, rtol=1e-12)
    c = metric5.combine(100.0, [90.0, 101.0, 102.0, 105.0], 10, 1e-12)
    assert c["penalty"] == 0.0 and np.isclose(c["score"], 0.1)                # negative shifts: no bonus
    c = metric5.combine(100.0, [99.0, 98.0, 101.0, 100.0], 10, 1e-12)
    assert np.isclose(c["score"], 0.01 - 0.02) and c["score"] < 0             # negatives kept
    c = metric5.combine(1e-14, [1e-14] * 4, 10, 1e-12)
    assert c["status"] == "CONTROL_LOSS_ZERO" and c["score"] is None and c["dL"] == [0.0] * 4


def test_duplicate_zero_and_known_dependency_detected(stage_env):
    cfg, n, t, X, st, hidden = stage_env
    dup = st.evaluate(X[:, [0, 2]].copy())
    assert dup["score"] == 0.0 and dup["s"] == [0.0] * 4
    assert all(f["start_tree"] == 8 for f in dup["folds"])
    sig = st.evaluate(hidden[:, None].copy())
    assert sig["s"][0] > 0.05 and sig["score"] > 0.05
    noise = st.evaluate(np.random.default_rng(10).normal(size=(n, 1)))
    assert noise["score"] < sig["score"]
    rec = {"evals": {"a": {"score": 0.0, "order": 0, "params": {}, "s": [0] * 4},
                     "b": {"score": -0.1, "order": 1, "params": {}, "s": [0] * 4}}}
    assert select5.decide(rec)["choice"] == "EMPTY_ADD"
    rec["evals"]["c"] = {"score": 1e-9, "order": 2, "params": {"p": 1}, "s": [0] * 4}
    assert select5.decide(rec)["key"] == "c"


# ------------------------------------------------------------------------------------------------ sequence
def synth_dev(n, seed=11):
    rng = np.random.default_rng(seed)
    c = 80000 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * 1.0003
    lo = np.minimum(o, c) * 0.9997
    v = rng.gamma(2.0, 1.0, n)
    valid = np.ones(n, bool)
    valid[rng.random(n) < 0.002] = False
    for a in (o, h, lo, c, v):
        a[~valid] = np.nan
    ohlcv = {"minute_start_ns": np.arange(n, dtype=np.int64) * 60_000_000_000, "valid": valid, "open": o, "high": h,
             "low": lo, "close": c, "volume": v}
    base = np.column_stack([np.r_[np.nan, np.diff(np.log(c))], np.log1p(v)])
    return metric5.SoftDev.from_arrays(ohlcv, base, ["r1", "lv"]), c


def seq_cfg(tmp_path):
    cfg, n = small_cfg(warm=300, block=1200, min_ref=40, min_corr=60, rounds=10)
    cfg["flow"]["order"] = ["MA", "ADX"]
    cfg["flow"]["optimizer"].update(n_startup=4, batch=4)
    cfg["output"]["cache"] = str(tmp_path / "cache")
    cfg["output"]["features"] = str(tmp_path / "features")
    return cfg, n


def make_seq(tmp_path, out, workers):
    cfg, n = seq_cfg(tmp_path)
    dev, c = synth_dev(n)
    cc = np.where(np.isfinite(c), c, np.nanmean(c))                     # synthetic target only
    ma = np.r_[np.full(30, np.nan), np.convolve(cc, np.ones(31) / 31, "valid")]
    sig = np.nan_to_num(np.log(cc / ma))
    q = np.column_stack([np.full(n, 0.2), 0.4 + 0.4 * np.tanh(50 * sig), 0.4 - 0.4 * np.tanh(50 * sig)])
    q = (q / q.sum(1, keepdims=True)).astype(np.float32).astype(np.float64)
    t = metric5.Teacher.from_arrays("synthetic_seq", q, dev.ohlcv["valid"], cfg)
    return select5.Sequence("synthetic_seq", dev, cfg, out, workers=workers, budget=8, n_generations=2, teacher=t,
                            log=lambda *a: None)


def test_column_blocks_preserve_matrix_studies_and_scores(tmp_path, monkeypatch):
    blocked = make_seq(tmp_path, tmp_path / "blocks", 3)
    actual = blocked.run()
    original = metric5.Stage

    def matrix_stage(teacher, blocks, names, cfg, **kwargs):
        kwargs.pop("x_hashes", None)
        matrix = np.ascontiguousarray(np.column_stack(blocks.columns))
        return original(teacher, matrix, names, cfg, **kwargs)

    monkeypatch.setattr(metric5, "Stage", matrix_stage)
    matrix = make_seq(tmp_path, tmp_path / "matrix", 3)
    expected = matrix.run()
    assert actual["accepted"] == expected["accepted"]
    for a, b in zip(actual["steps"], expected["steps"], strict=True):
        assert {k: a[k] for k in ("step", "study_key", "base_plus_hash_before", "decision", "best_score")} == {
            k: b[k] for k in ("step", "study_key", "base_plus_hash_before", "decision", "best_score")}
        logs = [json.loads((seq.out / "studies" / f"{a['step']}.json").read_text()) for seq in (blocked, matrix)]
        actual_scores, expected_scores = [{k: v.get("score") for k, v in rec["evals"].items()} for rec in logs]
        assert actual_scores == expected_scores


def test_two_generations_new_studies_and_restart_mid_batch(tmp_path):
    out1 = tmp_path / "a"
    r1 = make_seq(tmp_path, out1, 4).run()
    assert r1["status"] == "COMPLETE" and [s["step"] for s in r1["steps"]] == ["g1_MA", "g1_ADX", "g2_MA", "g2_ADX"]
    st = {s["step"]: s for s in r1["steps"]}
    keys = [s["study_key"] for s in r1["steps"]]
    assert len(set(keys)) == 4                                             # every occurrence = a new study
    # generation 2 starts from S after generation 1 (hash before g2_MA = hash after g1_ADX)
    acc1 = [a for a in r1["accepted"] if a["generation"] == 1]
    assert acc1                                                            # the synthetic target makes MA useful
    assert st["g2_MA"]["base_plus_hash_before"] != st["g1_MA"]["base_plus_hash_before"]
    assert st["g2_MA"]["x_columns_before"] == 2 + sum(len(a["columns"]) for a in acc1)
    # restart: copy, cut the third study in the middle of its second batch, resume with another worker count
    import shutil
    out2 = tmp_path / "b"
    shutil.copytree(out1, out2)
    p = out2 / "studies" / "g2_MA.json"
    rec = json.loads(p.read_text())
    b1 = rec["batches"][1]
    keep_keys = [x["key"] for x in b1["proposals"]][:2]
    rec["batches"] = rec["batches"][:2]
    b1["status"] = "PENDING"
    for k in ("values", "duplicates", "rejected"):
        b1.pop(k, None)
    rec["evals"] = {k: e for k, e in rec["evals"].items() if e["batch"] == 0 or k in keep_keys}
    rec["status"] = "RUNNING"
    rec.pop("decision", None)
    p.write_text(json.dumps(rec))
    seq = json.loads((out2 / "sequence.json").read_text())
    seq["steps"] = seq["steps"][:2]
    seq["accepted"] = [a for a in seq["accepted"] if a["generation"] == 1]
    seq["status"] = "RUNNING"
    (out2 / "sequence.json").write_text(json.dumps(seq))
    (out2 / "studies" / "g2_ADX.json").unlink()
    r2 = make_seq(tmp_path, out2, 2).run()
    assert r2["status"] == "COMPLETE"
    for a, b in zip(r1["steps"], r2["steps"]):
        assert (a["step"], a["study_key"], a["decision"], a["best_score"]) == \
            (b["step"], b["study_key"], b["decision"], b["best_score"])
    assert r1["accepted"] == r2["accepted"]
    for sk in ("g2_MA", "g2_ADX"):
        e1 = json.loads((out1 / "studies" / f"{sk}.json").read_text())["evals"]
        e2 = json.loads((out2 / "studies" / f"{sk}.json").read_text())["evals"]
        assert {k: v["score"] for k, v in e1.items()} == {k: v["score"] for k, v in e2.items()}


# ------------------------------------------------------------------------------------------------ 14.12 boundaries
def test_legacy_v4_path_refuses_soft_and_hashes_unchanged():
    from trilevel_v1.featgen import common, data, soft_guard
    with pytest.raises(soft_guard.UnsupportedTargetSemantics):
        data.load_targets("calibration", "f0.25_h0__tau0.001__W15__tev2")
    with pytest.raises(soft_guard.UnsupportedTargetSemantics):
        data.load_targets("calibration", "f4_h0", target_kind="soft_position_probabilities")
    assert common.module_hash(common.V4_SCORE_MODULES) == "f3738623d486952d"     # value at ed42456 (before v5)
    assert data.BASE_ROOT.name == "base-1.0"                                     # the v4 loader keeps base-1.0


@pytest.mark.skipif(not (metric5.Path(select5.ROOT) / "data/results/target_engineering/soft_oracle_family_v1/"
                         "family_20261113/registry.json").exists(), reason="soft family not present")
def test_soft_loader_alignment_real():
    import polars as pl
    from trilevel_v1.target_eng import soft_targets as stg
    sid = "f0.25_h0__tau0.001__W15__tev2"
    s = stg.load(sid, label_dependency_end=CFG["teacher"]["label_dependency_end"])
    lab = pl.read_parquet(stg.entry_dir(s.entry) / "labels.parquet")
    assert np.array_equal(s.q, np.column_stack([lab[c].to_numpy() for c in stg.Q_COLUMNS]))
    assert s.q.dtype == np.float32 and stg.CLASSES == ("FLAT", "LONG", "SHORT")
    assert np.array_equal(s.label_minute_ns, s.decision_ns + 60_000_000_000)
    with pytest.raises(stg.UnsupportedTargetKind):
        stg.load(sid, label_dependency_end=CFG["teacher"]["label_dependency_end"], target_kind="oracle_action_delta_log_v1")
    sig = stg.signature(s)
    assert sig["label_dependency_end"] == "2026-08-01T00:00:00Z" and sig["target_kind"] == "soft_position_probabilities"
