"""v4: score_v4 (three fixed joint shifts), exact fast correction, evaluation engine, three optimizers (random_refine,
tpe, ga), checkpoint / resume, cache scopes, development-only reads. Synthetic tests are fast; the real-data tests use
the local development data (skipped without it) with small budgets."""
from __future__ import annotations

import copy
import json

import numpy as np
import importlib.util
import pytest

from trilevel_v1.featgen import data, eval4, gen3, metric3, metric4, opt4, study4

HAVE_DATA = data.TARGETS_MANIFEST.exists() and (data.BASE_ROOT / "manifest.json").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="local Oracle targets / BASE not available")
needs_pymoo = pytest.mark.skipif(importlib.util.find_spec("pymoo") is None, reason="pymoo not installed")


def _cfg(**corr):
    c = copy.deepcopy(gen3.config())
    c["reference"]["params"].update(rounds=10, min_rows_leaf=100)
    c["correction"].update(min_rows_leaf=200, **corr)
    return c


def _problem(n=24000, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    s = rng.normal(size=n)
    y = np.column_stack([0.3 * X[:, 0] + 0.6 * s, -0.2 * X[:, 1] + 0.5 * s, 0.1 * X[:, 2] - 0.3 * s]) * 0.004 \
        + 0.002 * rng.normal(size=(n, 3))
    m = rng.random((n, 3)) < 0.7
    m[rng.random(n) < 0.05] = False
    B = 6
    edges = np.linspace(0, n, B + 1).astype(np.int64)
    block = np.repeat(np.arange(B), n // B)
    return X, s, np.where(m, y, 0.0), m, block, edges, rng


def _sm4(material=None, seed=1):
    X, s, y, m, block, edges, rng = _problem(seed=seed)
    sm = metric4.StageMetric4(X, [f"x{j}" for j in range(X.shape[1])], y, m, block, edges, 50, _cfg(),
                              log=lambda *a: None, shift_material=material or {"case": "synthetic"})
    return sm, X, s, y, m, rng


# ------------------------------------------------------------------------------------------------ formula / sign
def test_score_v4_formula_negative_kept_no_bonus():
    assert metric4.combine([0.0018, 0.0020, 0.0, -0.1]) == pytest.approx({"penalty": 0.0020, "score_v4": -0.0002})
    assert metric4.combine([0.0015, 0.0001, -0.2, 0.0])["score_v4"] == pytest.approx(0.0014)
    assert metric4.combine([0.0040, 0.0010, 0.0005, 0.0])["score_v4"] == pytest.approx(0.0030)
    r = metric4.combine([0.001, -0.002, -0.001, -0.003])                 # all shifted < 0: penalty 0, no bonus
    assert r == {"penalty": 0.0, "score_v4": 0.001}
    assert metric4.combine([-0.004, -0.001, -0.002, -0.003])["score_v4"] == -0.004   # negative s0 kept
    assert metric4.combine([0.001, None, 0.0, 0.0])["score_v4"] is None


@needs_pymoo
def test_ga_minimises_negative_score():
    cfg = gen3.config()
    ga = opt4.GA("MA", cfg, 37)
    props = ga.propose()
    vals = [float(i) for i in range(len(props))]                       # proposal i has score i
    ga.tell(props, vals)
    best = ga.alg.opt[0]
    assert -float(best.F[0]) == max(vals)                              # pymoo optimum = the highest score_v4
    assert opt4.ga_pop_size("MA", cfg) == len(props) == 10


# ------------------------------------------------------------------------------------------------ shifts
def test_fixed_shifts_rule_distinct_confirm_other_and_error():
    n = 1000
    a = metric4.fixed_shifts(n, {"o": 1})
    assert a == metric4.fixed_shifts(n, {"o": 1}) and len(set(a)) == 3
    assert all(100 <= o < 900 for o in a)
    c = metric4.fixed_shifts(n, {"o": 1, "role": "confirm"}, exclude=a)
    assert not set(a) & set(c)
    assert metric4.fixed_shifts(n, {"o": 2}) != a                       # other case material -> other shifts
    with pytest.raises(ValueError, match="configuration error"):
        metric4.fixed_shifts(3, {"o": 1})                               # only shifts 1, 2 are admissible
    with pytest.raises(ValueError, match="configuration error"):
        metric4.fixed_shifts(1000, {"o": 1}, exclude=range(100, 898))
    assert 0 not in metric4.fixed_shifts(9, {"o": 1})


def test_shift_moves_the_whole_group_only():
    sm, X, s, y, m, rng = _sm4()
    n = X.shape[0]
    y0, m0, w0 = sm.y.copy(), sm.m.copy(), sm.w.copy()
    kx0 = {r: x["Kx"].copy() for r, x in sm.schemes.items()}
    Z = np.column_stack([s, rng.normal(size=n), np.where(rng.random(n) < 0.2, np.nan, s)])
    o = sm.shifts[0]
    a = sm.evaluate_fast(Z, ["a", "b", "c"], shift=o)
    b = sm.evaluate_fast(np.roll(Z, o, axis=0), ["a", "b", "c"], shift=0)  # = all columns (and NaNs) rolled jointly
    assert a["score"] == b["score"] and a["L_candidate"] == b["L_candidate"]
    assert np.array_equal(sm.y, y0) and np.array_equal(sm.m, m0) and np.array_equal(sm.w, w0)
    assert all(np.array_equal(sm.schemes[r]["Kx"], kx0[r]) for r in kx0)
    assert a["schemes"]["ranking1"]["L_control"] == sm.schemes["ranking1"]["L_control"]


def test_score_v4_on_signal_and_noise():
    sm, X, s, y, m, rng = _sm4()
    sig = sm.score_v4(s[:, None], ["s"])
    assert sig["s"][0] > 0.05 and sig["score_v4"] == sig["s"][0] - max(0.0, *sig["s"][1:])
    assert sig["shifts"] == [0] + sm.shifts
    again = sm.score_v4(s[:, None], ["s"])
    assert again["s"] == sig["s"]                                       # repeatable
    cp = sm.score_v4(X[:, :1].copy(), ["copy"])
    assert cp["s"][0] == 0.0 and cp["score_v4"] <= 0.0                  # copy of X: s0 exactly 0, penalty >= 0
    conf = sm.score_v4(s[:, None], ["s"], confirm=True)
    assert conf["shifts"] == [0] + sm.confirm_shifts


# ------------------------------------------------------------------------------------------------ exact fast path
def test_fast_correction_bitwise_equal_v3_kernel():
    rng = np.random.default_rng(0)
    for it in range(60):
        n = int(rng.integers(500, 2500))
        nc = int(n * 0.6)
        nb = int(rng.integers(4, 12))
        kx, kz = int(rng.integers(1, 4)), int(rng.integers(0, 4))
        Kx = rng.integers(0, nb, size=(n, kx)).astype(np.uint8)
        Kz = rng.integers(0, nb, size=(n, kz)).astype(np.uint8)
        F0 = 0.01 * rng.normal(size=(n, 3))
        sig = float(rng.choice([0, 0.001, 0.004]))
        y = F0 - 0.003 * (Kx[:, [0]] < 3) + (sig * (Kz[:, [0]] > nb // 2) if kz else 0) + 0.002 * rng.normal(size=(n, 3))
        m = rng.random((n, 3)) < 0.7
        w = metric3.minute_weights(m)
        args = (nc, F0, y, m, w, int(rng.integers(1, 9)), int(rng.integers(1, 4)), nb, 1.0, 0.3,
                float(rng.choice([5., 30., 60.])), 0.01)
        D, c = metric3.correction(Kx, Kz, *args)
        tr = metric4.control_trace(Kx, *args)
        assert np.array_equal(tr[0], metric3.correction(Kx, np.zeros((n, 0), np.uint8), *args)[0])
        Df, cf, _ = metric4.correction_fast(Kx, Kz, *args, *tr[1:])
        assert np.array_equal(D, Df) and np.array_equal(c, cf)
        st = metric4.control_states(Kx, nc_ := args[0], F0, y, m, w, args[6], nb, *tr[1:5])
        D2, c2, _ = metric4.correction_fast2(Kx, Kz, *args, *tr[1:], *st)
        D2 = st[2][-1] if D2.shape[0] == 0 else D2                     # all trees replayed = the control
        assert nc_ == nc and np.array_equal(D, D2) and np.array_equal(c, c2)


def test_fast_binning_equal_v3():
    rng = np.random.default_rng(2)
    for it in range(30):
        n = int(rng.integers(100, 4000))
        nc = int(rng.integers(1, n))
        X = rng.normal(size=(n, 3))
        if it % 3 == 0:
            X = np.round(X, 1)
        if it % 4 == 0:
            X[rng.random((n, 3)) < 0.2] = np.nan
        X[rng.random((n, 3)) < 0.01] = -np.inf
        for b in (32, 8, 2):
            assert np.array_equal(metric3.codes_matrix(X, np.arange(nc), b), metric4.codes_matrix_fast(X, nc, b))


def test_evaluate_fast_equals_v3_evaluate():
    sm, X, s, y, m, rng = _sm4()
    n = X.shape[0]
    for Z in (s[:, None], rng.normal(size=(n, 5)), np.column_stack([X[:, 0], s, np.cumsum(rng.normal(size=n))])):
        for o in (0, sm.shifts[1]):
            a = sm.evaluate(Z, [f"z{j}" for j in range(Z.shape[1])], shift=o)
            b = sm.evaluate_fast(Z, [f"z{j}" for j in range(Z.shape[1])], shift=o)
            for k in ("score", "L_candidate", "L_control", "dL", "status"):
                assert a[k] == b[k]
            assert a["schemes"] == b["schemes"]


# ------------------------------------------------------------------------------------------------ optimizers
@needs_pymoo
def test_methods_deterministic_and_shared_start():
    cfg = gen3.config()
    for fam in ("MA", "STOCH", "VP"):
        st = opt4.shared_start(fam, cfg, 37, 32)
        rr, tp = opt4.RandomRefine(fam, cfg, 37), opt4.TPE(fam, cfg, 37)
        a = rr.propose()
        b = []
        for _ in range(4):
            bb = tp.propose()
            b += bb
            tp.tell(bb, [0.0] * len(bb))
        assert [p["key"] for p in a[:32]] == [p["key"] for p in st] == [p["key"] for p in b]
        assert len({p["key"] for p in st}) == 32
        g1, g2 = opt4.GA(fam, cfg, 37), opt4.GA(fam, cfg, 37)
        assert [p["key"] for p in g1.propose()] == [p["key"] for p in g2.propose()]
        assert [p["key"] for p in opt4.GA(fam, cfg, 38).propose()] != [p["key"] for p in g2.propose()]


# ------------------------------------------------------------------------------------------------ real data
@needs_data
def test_real_case_scopes_shifts_dev_only_and_engine(monkeypatch, tmp_path):
    periods = []
    orig = data.load_targets

    def spy(period, oracle, *a, **k):
        periods.append(period)
        return orig(period, oracle, *a, **k)
    monkeypatch.setattr(data, "load_targets", spy)
    cfg = gen3.config()
    ca = eval4.Case("f4_h0", cfg, [], log=lambda *a: None, label="BASE")
    assert set(periods) == {"calibration"}
    assert ca.ctx.n == data.dev_end_index() and len(ca.ctx.ohlcv["close"]) == data.dev_end_index()
    cb = eval4.Case("f4_h0", cfg, [], ctx=ca.ctx, log=lambda *a: None, label="BASE")
    assert cb.sm.shifts == ca.sm.shifts and cb.scope == ca.scope         # fixed per case, not re-drawn
    acc = eval4.base_plus_spec("f4_h0", "BASEPLUS_V3")
    cp = eval4.Case("f4_h0", cfg, acc[:1], ctx=ca.ctx, log=lambda *a: None, label="BP1")
    assert cp.scope != ca.scope and cp.bp_hash != ca.bp_hash and cp.sm.shifts != ca.sm.shifts
    ch = eval4.Case("f4_h120", cfg, [], log=lambda *a: None, label="BASE")
    assert ch.scope != ca.scope
    assert not set(ca.sm.shifts) & set(ca.sm.confirm_shifts)
    # generator runs once per configuration, four variants of the same set
    calls = []
    orig_make = gen3.make

    def make_spy(f, p):
        calls.append(gen3.key(f, p))
        return orig_make(f, p)
    monkeypatch.setattr(gen3, "make", make_spy)
    items = [{"key": gen3.key("RP", gen3.source_default("RP")), "family": "RP", "params": gen3.source_default("RP")},
             {"key": gen3.key("MA", {"ma_period": 212, "ma_type": "KAMA", "source": "close"}), "family": "MA",
              "params": {"ma_period": 212, "ma_type": "KAMA", "source": "close"}}]
    r = eval4.Evaluator(ca, 4).run(items)
    assert sorted(calls) == sorted(x["key"] for x in items)
    rp = r["records"][items[0]["key"]]
    assert rp["z_columns"] == 28 and len(rp["variants"]) == 4 and rp["shifts"] == [0] + ca.sm.shifts
    Z = orig_make("RP", items[0]["params"]).run(ca.ctx.cols)
    ref = [ca.sm.evaluate(Z, gen3.column_names("RP", items[0]["params"]), shift=o)["score"] for o in rp["shifts"]]
    assert rp["s"] == ref                                              # = the v3 score on the four variants


@needs_data
@needs_pymoo
def test_real_study_resume_mid_batch_three_methods(tmp_path):
    cfg = gen3.config()
    case = eval4.Case("f4_h0", cfg, [], log=lambda *a: None, label="BASE")
    for meth in opt4.METHODS:
        a = study4.run_study(case, eval4.Evaluator(case, 4), "MA", meth, 37, 20, tmp_path / f"a_{meth}.json", cfg,
                             confirm_at=(20,))
        b = study4.run_study(case, eval4.Evaluator(case, 1), "MA", meth, 37, 20, tmp_path / f"b_{meth}.json", cfg,
                             stop_after_variants=27)
        assert b["status"] == "PARTIAL"
        mid = json.loads((tmp_path / f"b_{meth}.json").read_text())
        assert len(mid["evals"]) < 20 and sum(len(v) for v in mid["partial"].values()) + 4 * len(mid["evals"]) >= 27
        b = study4.run_study(case, eval4.Evaluator(case, 3), "MA", meth, 37, 20, tmp_path / f"b_{meth}.json", cfg,
                             confirm_at=(20,))
        assert {k: (e["score_v4"], e["order"], e["s"]) for k, e in a["evals"].items()} == \
            {k: (e["score_v4"], e["order"], e["s"]) for k, e in b["evals"].items()}
        assert [x["proposals"] for x in a["batches"]] == [x["proposals"] for x in b["batches"]]
        assert a["winners"] == b["winners"] and a["confirm"].keys() == b["confirm"].keys()
        with pytest.raises(RuntimeError, match="refusing"):
            other = eval4.Case("f4_h120", cfg, [], log=lambda *a: None, label="BASE")
            study4.run_study(other, eval4.Evaluator(other, 2), "MA", meth, 37, 20, tmp_path / f"a_{meth}.json", cfg)
