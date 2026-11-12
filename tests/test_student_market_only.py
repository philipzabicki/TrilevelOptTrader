"""Separation tests of the market-only Student (docs/student_market_only_contract.md §12; instruction §12).
Run in the PyTorch environment: .venv-nn\\Scripts\\python.exe -m pytest tests/test_student_market_only.py

They check the real separation teacher -> Student (signatures, inputs, support, loss, prediction, execution), not only
column names. The 26 tests of the historical neural campaign stay for the historical path."""
from __future__ import annotations

import inspect
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from trilevel_v1 import oracle_budget as ob  # noqa: E402
from trilevel_v1.market import horizon  # noqa: E402
from trilevel_v1.replay import replay  # noqa: E402
from trilevel_v1.students import tp_exec as TE  # noqa: E402
from trilevel_v1.students.market_only import evaluate as EV  # noqa: E402
from trilevel_v1.students.market_only import labels as LB  # noqa: E402
from trilevel_v1.students.market_only import nets as N  # noqa: E402
from trilevel_v1.students.market_only import predict as PR  # noqa: E402
from trilevel_v1.students.market_only import prep as PP  # noqa: E402
from trilevel_v1.students.market_only import train as TR  # noqa: E402

from test_oracle_family import random_market  # noqa: E402

FORBIDDEN_ARGS = {"ctx", "context", "K", "k", "h", "h_min", "h_eff", "oracle", "oracle_id", "epsilon", "eps", "f",
                  "legal", "reach", "reachable", "forced_keep", "account", "budget", "teacher", "used", "entry"}
TCFG = {"optimizer": {"lr": 3e-3, "weight_decay": 1e-4, "betas": [0.9, 0.999], "eps": 1e-8}, "lr_min": 3e-5,
        "epochs": 3, "checkpoints": [1, 3], "batch": 32, "clip_grad_norm": 1.0, "seed": 37, "amp": "none"}
SIG = {"protocol_version": "market_only_position_v1", "inputs": "test"}


def _grid(seed, n=600, gaps=True):
    rng = np.random.default_rng(seed)
    m = random_market(rng, n, gaps=gaps, funding=True)
    hz = horizon(m)
    return rng, m, hz, ob.prepare(hz, terminal="mtm_v2")


def _ref(g, K, h):
    return ob.solve_family(g, K, h).trades


def _data(seed=0, n=400, F=6, L_max=16):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, F))
    X[rng.random(X.shape) < 0.02] = np.nan
    rows = np.arange(L_max, n - 1, dtype=np.int64)
    y = rng.integers(0, 3, len(rows)).astype(np.int8)
    return X, rows, y


def _recipe(fam="TCN", L=8, width=16):
    return {"id": f"t_{fam}", "family": fam, "L": L, "size": "S", "width": width}


# 1 -------------------------------------------------------------------------------------------- interface
def test_interfaces_take_market_only_and_reject_teacher_arguments():
    m = N.MarketStudent("TCN", 8, 16, 6)
    x = torch.zeros(2, 8, 6)
    assert m(x).shape == (2, 3)
    with pytest.raises(TypeError):
        m(x, torch.zeros(2, 8))                         # a context tensor is an error, not ignored
    with pytest.raises(ValueError):
        m(torch.zeros(2, 8, 6 + 8))                     # account columns appended to X are refused by shape
    Xt = torch.zeros(20, 6)
    with pytest.raises(TypeError):
        PR.predict_scores(m, Xt, np.arange(8, 12), context=np.zeros((4, 8)))
    with pytest.raises(TypeError):
        PR.predict_scores(m, Xt, np.arange(8, 12), K=5)
    _, _, hz, g = _grid(1, 100)
    with pytest.raises(TypeError):
        EV.execute(g, np.zeros(g.n, np.int8), 0, K=5)
    with pytest.raises(TypeError):
        EV.execute(g, np.zeros(g.n, np.int8), 0, h_min=120)
    for fn in (N.MarketStudent.__init__, N.MarketStudent.forward, PR.predict_scores, PR.target_sides,
               TR.fit, TR.TrainData.__init__, TR.build, TR.loss_rows, EV.execute, EV.raw_positions, EV.compare,
               LB.support_rows, LB.position_labels, PP.fit, PP.apply):
        assert not (set(inspect.signature(fn).parameters) & FORBIDDEN_ARGS), fn.__qualname__


# 2 -------------------------------------------------------------------------------------------- inputs / samples
def test_support_and_inputs_do_not_depend_on_teacher_metadata():
    from trilevel_v1.oracle_action_targets import legality, reference_states
    _, _, hz, g = _grid(2)
    warm = 50
    tr = _ref(g, 6, 40)
    st = reference_states(g, tr)
    side = LB.reference_side(g, tr)
    rows = LB.support_rows(g.n, g.L, warm)
    y = LB.position_labels(side, rows)
    X = np.random.default_rng(3).normal(size=(g.n, 5))
    pp = PP.fit(X, rows)
    # the same side series under different teacher metadata (K / h / account / legality) -> identical training data
    reasons_a, _ = legality(g, st, 6, 40)
    reasons_b, _ = legality(g, st, 1000, 1)
    assert not np.array_equal(reasons_a, reasons_b)          # the teacher masks differ ...
    for _meta in ({"K": 6, "h": 40, "eps": 0.1, "f": 4.0, "id": "a"}, {"K": 1000, "h": 1, "eps": 0.9, "id": "b"}):
        rows2 = LB.support_rows(g.n, g.L, warm)
        y2 = LB.position_labels(side.copy(), rows2)
        pp2 = PP.fit(X, rows2)
        assert np.array_equal(rows, rows2) and np.array_equal(y, y2)       # ... the support / labels do not
        assert PP.sha(pp) == PP.sha(pp2)
        assert np.array_equal(np.random.default_rng([37, 1]).permutation(len(rows2)),
                              np.random.default_rng([37, 1]).permutation(len(rows)))
    # forced-KEEP minutes of the teacher (minimum hold / exhausted K) are part of the support
    alt = (reasons_a[:, 1:] == 0).any(axis=1)
    forced = np.flatnonzero(~alt[: g.L] & (np.arange(g.L) >= warm))
    assert len(forced) > 0 and np.isin(forced, rows).all()
    assert np.array_equal(rows, np.arange(warm, g.L))          # every decision minute, unit weight (no weights)


# 3 -------------------------------------------------------------------------------------------- training
def test_training_is_a_function_of_x_y_and_recipe_only(tmp_path):
    X, rows, y = _data()
    pp = PP.fit(X, rows)
    Xn = PP.apply(X, pp)
    states = []
    for i, _meta in enumerate(({"K": 5, "h": 120, "oracle": "f4_h120"}, {"K": 99, "h": 0, "oracle": "funl_h0"})):
        d = TR.TrainData(Xn, rows, y, "cpu")
        TR.fit(_recipe(), d, TCFG, tmp_path / f"a{i}", 3, SIG, log=lambda *_: None)
        states.append(torch.load(tmp_path / f"a{i}" / "ckpt_ep3.pt", weights_only=False)["model"])
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])
    y2 = y.copy()
    y2[:50] = (y2[:50] + 1) % 3                                # labels are the allowed channel
    TR.fit(_recipe(), TR.TrainData(Xn, rows, y2, "cpu"), TCFG, tmp_path / "b", 3, SIG, log=lambda *_: None)
    sb = torch.load(tmp_path / "b" / "ckpt_ep3.pt", weights_only=False)["model"]
    assert any(not torch.equal(states[0][k], sb[k]) for k in sb)


# 4 -------------------------------------------------------------------------------------------- loss
def test_cross_entropy_uses_all_three_classes_for_every_row():
    logits = torch.randn(64, 3, requires_grad=True)
    y = torch.randint(0, 3, (64,))
    lr = TR.loss_rows(logits, y)
    ref = -torch.log_softmax(logits.float(), dim=1).gather(1, y[:, None])[:, 0]
    assert torch.allclose(lr, ref, atol=1e-6)
    lr.sum().backward()
    assert (logits.grad.abs() > 0).all()                       # every class of every row receives a gradient
    assert set(inspect.signature(TR.loss_rows).parameters) == {"logits", "y"}


# 5 -------------------------------------------------------------------------------------------- prediction
def test_prediction_needs_no_teacher_file_or_parameter(tmp_path, monkeypatch):
    X, rows, y = _data()
    Xn = PP.apply(X, PP.fit(X, rows))
    d = TR.TrainData(Xn, rows, y, "cpu")
    TR.fit(_recipe("GRU", 8, 16), d, TCFG, tmp_path, 1, SIG, log=lambda *_: None)
    for mod in ("trilevel_v1.students.teacher", "trilevel_v1.oracle_action_targets", "trilevel_v1.oracle_bnb",
                "trilevel_v1.students.neural.data", "trilevel_v1.students.market_only.references"):
        monkeypatch.setitem(sys.modules, mod, None)              # importing any of them now fails
    m = TR.load_ckpt(tmp_path / "ckpt_ep1.pt", "cpu", SIG)
    sc = PR.predict_scores(m, torch.as_tensor(Xn), rows)
    assert sc.shape == (len(rows), 3) and np.isfinite(sc).all()


# 6 -------------------------------------------------------------------------------------------- account
def test_account_state_does_not_change_the_saved_prediction(tmp_path):
    _, _, hz, g = _grid(6, 300, gaps=False)
    m = N.MarketStudent("MLP", 1, 16, 4)
    Xn = torch.randn(g.n, 4)
    rows = np.arange(0, g.L)
    sc = PR.predict_scores(m, Xn, rows)
    sides = PR.target_sides(sc)
    info = PR.write(tmp_path / "p.parquet", rows, sc, sides, "holdout")
    pred = EV.full_targets(g.n, rows, sides)
    before = pred.copy()
    for eq0 in (10_000.0, 1e9, 50.0):
        g.equity0 = eq0                                           # another cash / balance of the executor
        EV.execute(g, pred, 0)
    assert np.array_equal(pred, before)
    r2, s2, d2 = PR.read(tmp_path / "p.parquet")
    assert PR.pred_sha(r2, s2, d2) == info["sha256"]
    assert np.array_equal(PR.predict_scores(m, Xn, rows), sc)    # recomputation without any account is identical


# 7 -------------------------------------------------------------------------------------------- execution
def test_executor_follows_consecutive_changes_without_teacher_limits():
    _, _, hz, g = _grid(7, 200, gaps=False)
    pred = np.zeros(g.n, np.int8)
    t0 = 50
    pred[t0 + 1], pred[t0 + 2], pred[t0 + 3] = 1, -1, 0     # FLAT -> LONG -> SHORT -> FLAT, fills at t0+2 .. t0+4
    ex = EV.execute(g, pred, 0)
    tr = ex["trades"]
    assert [(int(a), int(b), int(c)) for a, b, c in zip(tr["entry"], tr["exit"], tr["side"])] == \
        [(t0 + 2, t0 + 3, 1), (t0 + 3, t0 + 4, -1)]
    assert ex["refused_rows"] == 0
    assert not (set(inspect.signature(EV.execute).parameters) & FORBIDDEN_ARGS)
    # the historical executor with the teacher's h = 120 / K = 1 refuses the same series
    req = np.full(g.n, TE.REQ_KEEP, np.int8)
    req[:g.L] = pred[:g.L]
    old = TE.execute(g, req, 1, 120)
    assert len(old["trades"]) < len(tr) or int(old["log"]["outcome"].tolist().count(TE.O_REFUSED)) > 0


# 8 -------------------------------------------------------------------------------------------- chronology
@pytest.mark.parametrize("fam,L", [("MLP", 1), ("TCN", 64), ("GRU", 32), ("PATCH_TRANSFORMER", 64)])
def test_prediction_at_t_ignores_market_after_t(fam, L):
    torch.manual_seed(0)
    w = 16 if fam != "PATCH_TRANSFORMER" else 16
    m = N.MarketStudent(fam, L, w, 5).double()
    X = torch.randn(300, 5, dtype=torch.float64)
    rows = np.arange(L - 1, 300)
    sc = PR.predict_scores(m, X, rows)
    t = 150
    X2 = X.clone()
    X2[t + 1:] = torch.randn(300 - t - 1, 5, dtype=torch.float64) * 7
    sc2 = PR.predict_scores(m, X2, rows)
    k = int(np.flatnonzero(rows == t)[0])
    assert np.array_equal(sc[:k + 1], sc2[:k + 1]) and not np.array_equal(sc[k + 1:], sc2[k + 1:])
    if fam == "TCN":
        x = X[100 - L + 1:101][None]
        assert torch.allclose(m.enc(x), m.enc.forward_full(x), atol=1e-12, rtol=1e-12)


# 9 -------------------------------------------------------------------------------------------- label timing
def test_close_t_label_prediction_and_fill_alignment():
    _, _, hz, g = _grid(9, 200, gaps=False)
    ok = np.flatnonzero(g.exe)
    a = int(ok[ok > 60][0])                      # executable entry open
    b = int(ok[ok > a + 20][0])                  # executable exit open
    side = np.zeros(g.n, np.int8)
    side[a:b] = 1                                # reference long after the fill at the open of a (decision at a - 1)
    rows = LB.support_rows(g.n, g.L, 10)
    y = LB.position_labels(side, rows)
    assert y[np.flatnonzero(rows == a - 1)[0]] == 1 and y[np.flatnonzero(rows == a - 2)[0]] == 0
    pred = np.zeros(g.n, np.int8)
    pred[a - 1:b - 1] = 1                        # the model predicts exactly the label at the decision rows
    pos = EV.raw_positions(pred, g.exe, 0, g.L)
    assert np.array_equal(pos, side)             # the raw series is aligned to the open of t + 1
    met = EV.compare(side, pos, np.arange(g.n), 0, g.L)
    assert met["J"] == 0.0
    ex = EV.execute(g, pred, 0)
    assert int(ex["trades"]["entry"][0]) == a and int(ex["trades"]["exit"][0]) == b
    # a non-executable open carries the previous position (market rule, never the Oracle position)
    exe = g.exe.copy()
    exe[a] = False
    exe[a + 1] = True
    pos2 = EV.raw_positions(pred, exe, 0, g.L)
    assert pos2[a] == 0 and pos2[a + 1] == 1


# 10 ------------------------------------------------------------------------------------------- teacher boundary
def test_training_labels_end_before_the_holdout():
    minutes = np.arange(1000, dtype=np.int64)
    end_ns = 900 * 60_000_000_000
    assert LB.check_label_end(minutes, np.arange(10, 899), end_ns)
    assert not LB.check_label_end(minutes, np.arange(10, 900), end_ns)
    with pytest.raises(ValueError):
        LB.position_labels(np.zeros(100, np.int8), np.arange(0, 100))      # t + 1 outside the reference


# 11 ------------------------------------------------------------------------------------------- accounting
@pytest.mark.parametrize("seed", [11, 12])
def test_booking_matches_the_audited_executor_and_replay(seed):
    rng, _, hz, g = _grid(seed, 500, gaps=True)
    pred = rng.choice(np.array([0, 1, -1], np.int8), g.n, p=[0.5, 0.25, 0.25])
    pred = np.repeat(pred[::7], 7)[:g.n]                  # runs of 7 minutes with reversals
    ex = EV.execute(g, pred, 0)
    req = np.full(g.n, TE.REQ_KEEP, np.int8)
    req[:g.L] = pred[:g.L]
    ref = TE.execute(g, req, None, 0)                      # audited executor: unlimited K, h_eff = 1
    for k in ("entry", "exit", "side", "terminal"):
        assert np.array_equal(ex["trades"][k], ref["trades"][k])
    ec = EV.economics(hz, g, ex, 0, "t")
    assert ec["checks"]["ok"], ec["checks"]
    rep = replay(hz, ex["trades"], g.equity0, terminal="mtm_v2")
    assert abs(rep.summary["equity_final"] - ec["economics"]["equity_final"]) <= 1e-9 * abs(ec["economics"]["equity_final"])
    assert ec["economics"]["reversals"] > 0
    if len(ex["trades"]) and ex["trades"]["terminal"][-1]:
        assert ec["economics"]["open_at_end"]                # mtm_v2: valued, never closed at the end


# 12 ------------------------------------------------------------------------------------------- save / resume
def test_checkpoint_roundtrip_and_resume_refuses_another_protocol(tmp_path):
    X, rows, y = _data()
    Xn = PP.apply(X, PP.fit(X, rows))
    d = TR.TrainData(Xn, rows, y, "cpu")
    TR.fit(_recipe("PATCH_TRANSFORMER", 16, 16), d, TCFG, tmp_path, 1, SIG, log=lambda *_: None)
    m1 = TR.load_ckpt(tmp_path / "ckpt_ep1.pt", "cpu", SIG)
    s1 = PR.predict_scores(m1, torch.as_tensor(Xn), rows)
    m2 = TR.load_ckpt(tmp_path / "ckpt_ep1.pt", "cpu", SIG)
    assert np.array_equal(s1, PR.predict_scores(m2, torch.as_tensor(Xn), rows))
    with pytest.raises(RuntimeError):
        TR.load_ckpt(tmp_path / "ckpt_ep1.pt", "cpu", dict(SIG, protocol_version="neural_students_v1"))
    with pytest.raises(RuntimeError):
        TR.fit(_recipe("PATCH_TRANSFORMER", 16, 16), d, TCFG, tmp_path, 3, dict(SIG, inputs="other"),
               log=lambda *_: None)
    # resume to pass 3 with the same signature equals an uninterrupted fit to pass 3
    TR.fit(_recipe("PATCH_TRANSFORMER", 16, 16), d, TCFG, tmp_path, 3, SIG, log=lambda *_: None)
    TR.fit(_recipe("PATCH_TRANSFORMER", 16, 16), d, TCFG, tmp_path / "u", 3, SIG, log=lambda *_: None)
    a = torch.load(tmp_path / "ckpt_ep3.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "u" / "ckpt_ep3.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_preprocessing_uses_training_rows_only():
    X, rows, _ = _data()
    pp = PP.fit(X, rows[:100])
    X2 = X.copy()
    X2[rows[100]:] += 1000.0                                 # later (holdout) rows do not change the fit
    assert PP.sha(PP.fit(X2, rows[:100])) == PP.sha(pp)
    Z = PP.apply(X, pp)
    assert Z.dtype == np.float32 and np.isfinite(Z).all()


def test_size_configs_are_within_tolerance_for_57_features():
    for fam in N.FAMILIES:
        for L in N.WINDOWS[fam]:
            for s in ("S", "L"):
                sc = N.size_config(fam, L, s, 57)
                assert sc["within_tolerance"], sc
