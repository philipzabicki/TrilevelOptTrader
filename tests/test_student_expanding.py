"""Tests of the expanding-window market-only Student (protocol student_expanding_v1,
docs/student_expanding_performance_contract.md §9; instruction version 4 §12).
Run in the PyTorch environment: .venv-nn\\Scripts\\python.exe -m pytest tests/test_student_expanding.py

The 18 separation tests of tests/test_student_market_only.py stay (same trainer data / predictor / labels / executor
path); these cover the new risks: folds, fold labels / preprocessing, early stopping, validation isolation, short
windows / minute tokens, the device-side step and the holdout boundary."""
from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from trilevel_v1 import oracle_budget as ob  # noqa: E402
from trilevel_v1.students.market_only import es as ES  # noqa: E402
from trilevel_v1.students.market_only import evaluate as EV  # noqa: E402
from trilevel_v1.students.market_only import folds as FO  # noqa: E402
from trilevel_v1.students.market_only import labels as LB  # noqa: E402
from trilevel_v1.students.market_only import nets as N  # noqa: E402
from trilevel_v1.students.market_only import predict as PR  # noqa: E402
from trilevel_v1.students.market_only import prep as PP  # noqa: E402
from trilevel_v1.students.market_only import train as TR  # noqa: E402

from test_student_market_only import FORBIDDEN_ARGS, _data, _grid, _recipe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NS = 60_000_000_000
DAY = 1440
CUDA = torch.cuda.is_available()
TCFG = {"optimizer": {"lr": 3e-3, "weight_decay": 1e-4, "betas": [0.9, 0.999], "eps": 1e-8}, "lr_min": 3e-5,
        "batch": 32, "clip_grad_norm": 1.0, "seed": 37, "amp": "none"}
ES_CFG = {"monitor": "validation_J", "mode": "min", "patience": 2, "min_delta": 0.0, "max_epochs": 5}
SIG = {"protocol_version": "student_expanding_v1", "fold": 0, "inputs": "test"}


def _val_ce(d, rows_v, y_v, L):
    """Deterministic monitor of the weights (validation CE of fixed rows), standing in for J in unit tests."""
    rows_t = torch.as_tensor(rows_v, device=d.dev)
    y_t = torch.as_tensor(y_v, device=d.dev, dtype=torch.int64)

    def validate(model):
        assert not model.training and torch.is_inference_mode_enabled()
        o = model(d.windows(rows_t, L))
        return {"J": float(TR.loss_rows(o, y_t).mean())}
    return validate


def _fit(tmp, d, L=8, fam="TCN", es=ES_CFG, sig=SIG, validate=None, mode="sync_foreach", **kw):
    X_rows = np.arange(300, 380)
    y_v = (X_rows % 3).astype(np.int64)
    val = validate or _val_ce(d, X_rows, y_v, L)
    return ES.fit_es(_recipe(fam, L, 16), d, TCFG, es, tmp, sig, val, step_mode=mode, log=lambda *_: None, **kw)


# 1 -------------------------------------------------------------------------------------------- Oracle metadata
def test_oracle_metadata_does_not_change_samples_loss_model_or_prediction(tmp_path):
    X, rows, y = _data(n=400)
    Xn = PP.apply(X, PP.fit(X, rows))
    outs = []
    for i, meta in enumerate(({"oracle": "f4_h120", "K": 1986, "h": 120, "f": 4.0},
                              {"oracle": "funl_h0", "K": None, "h": 0, "f": None, "eps": 0.3})):
        d = TR.TrainData(Xn, rows, y, "cpu")
        m, rec = _fit(tmp_path / f"m{i}", d, sig=dict(SIG, train_reference=meta))
        outs.append((m.state_dict(), [c["loss"] for c in rec["curve"]],
                     PR.predict_scores(m, torch.as_tensor(Xn, dtype=torch.float32), rows)))
    a, b = outs
    assert all(torch.equal(a[0][k], b[0][k]) for k in a[0])
    assert a[1] == b[1] and np.array_equal(a[2], b[2])


# 2 -------------------------------------------------------------------------------------------- interfaces
def test_no_account_or_teacher_arguments_in_the_new_interfaces():
    from trilevel_v1.students.market_only import expanding as EX
    for fn in (ES.fit_es, ES.Stepper.__init__, ES.Stepper.step, ES.run_pass, ES.EarlyStopping.__init__,
               ES.run_validation, ES.diag_ce, ES.make_optimizer, N.TokenTransformerEncoder.__init__,
               N.TokenTransformerEncoder.forward, FO.expanding_folds):
        assert not (set(inspect.signature(fn).parameters) & FORBIDDEN_ARGS), fn.__qualname__
    m = N.MarketStudent("TRANSFORMER", 16, 16, 5)
    with pytest.raises(TypeError):
        m(torch.zeros(2, 16, 5), torch.zeros(2, 8))
    # the Oracle's f / h_min are read only by the teacher-side functions of the driver
    src = inspect.getsource(EX)
    teacher_side = {"oracle_meta", "fold_reference", "workload_side"}
    for name, obj in inspect.getmembers(EX, inspect.isfunction):
        if obj.__module__ == EX.__name__ and name not in teacher_side:
            body = inspect.getsource(obj)
            assert 'om["f"]' not in body and "h_eff" not in body or name in teacher_side, name
    assert "def fit_es(" not in src                     # the driver does not re-implement the trainer


# 3 -------------------------------------------------------------------------------------------- forced KEEP
def test_fold_support_contains_teacher_forced_keep_minutes():
    from trilevel_v1.oracle_action_targets import legality, reference_states
    _, m, hz, g = _grid(21, 700)
    te = 500
    from trilevel_v1.market import horizon
    hz_p = horizon(m.slice(0, te))
    g_p = ob.prepare(hz_p, terminal="mtm_v2")
    tr = ob.solve_family(g_p, 5, 60).trades
    st = reference_states(g_p, tr)
    reasons, _ = legality(g_p, st, 5, 60)
    rows = LB.support_rows(g_p.n, g_p.L, 40)
    alt = (reasons[:, 1:] == 0).any(axis=1)
    forced = np.flatnonzero(~alt[:g_p.L] & (np.arange(g_p.L) >= 40))
    assert len(forced) > 0 and np.isin(forced, rows).all()
    assert np.array_equal(rows, np.arange(40, g_p.L))


# 4 -------------------------------------------------------------------------------------------- folds
@pytest.mark.parametrize("ini,val,stp,rem", [("180d", "30d", "30d", "end_anchored"), ("180d", "30d", "30d", "start_anchored"),
                                             ("240d", "60d", "60d", "end_anchored"), ("100d", "45d", "20d", "end_anchored")])
def test_expanding_folds_follow_the_rule(ini, val, stp, rem):
    s = 1745232480 * 10 ** 9                         # 2025-04-21T10:48Z
    h = 1785542400 * 10 ** 9                         # 2026-08-01T00:00Z
    overlap = FO.minutes_of(stp) < FO.minutes_of(val)
    if overlap:
        with pytest.raises(ValueError):
            FO.expanding_folds(s, h, ini, val, stp, rem)
    f = FO.expanding_folds(s, h, ini, val, stp, rem, allow_overlap=overlap)
    T = (h - s) // NS
    n = (T - FO.minutes_of(ini) - FO.minutes_of(val)) // FO.minutes_of(stp) + 1
    assert len(f) == n and FO.check(f, s, h)["ok"]
    assert all(x["valid"][1] <= h for x in f)                                   # no holdout timestamp
    assert all(b["train"][1] - a["train"][1] == FO.minutes_of(stp) * NS for a, b in zip(f, f[1:]))
    if rem == "end_anchored":
        assert f[-1]["valid"][1] == h and f[0]["train_minutes"] >= FO.minutes_of(ini)
    else:
        assert f[0]["train_minutes"] == FO.minutes_of(ini) and f[-1]["valid"][1] <= h
    with pytest.raises(ValueError):
        FO.expanding_folds(s, s + 10 * DAY * NS, ini, val, stp, rem, allow_overlap=True)   # no full fold


def test_fold_counts_are_a_result_of_the_rule():
    assert FO.n_folds(466 * DAY, 180 * DAY, 30 * DAY, 30 * DAY) == 9
    assert FO.n_folds(100, 60, 40, 10) == 1 and FO.n_folds(99, 60, 40, 10) == 0


# 5 -------------------------------------------------------------------------------------------- no data after the boundary
def test_fold_labels_and_preprocessing_ignore_data_after_the_training_end():
    from trilevel_v1.market import horizon
    rng, m, hz, g = _grid(31, 700)
    te = 450
    side_a = LB.reference_side(ob.prepare(horizon(m.slice(0, te)), terminal="mtm_v2"),
                               ob.solve_family(ob.prepare(horizon(m.slice(0, te)), terminal="mtm_v2"), 6, 30).trades)
    g_full = ob.prepare(hz, terminal="mtm_v2")
    side_full = LB.reference_side(g_full, ob.solve_family(g_full, 6, 30).trades)
    rows = LB.support_rows(te, ob.prepare(horizon(m.slice(0, te)), terminal="mtm_v2").L, 40)
    assert LB.check_label_end(np.arange(700), rows, te * NS)
    y = LB.position_labels(side_a, rows)
    assert y.shape == rows.shape
    # a prefix of the full-period path is NOT the fold's labels in general (its decisions know the later future)
    X = rng.normal(size=(700, 4))
    pp = PP.fit(X, rows)
    X2 = X.copy()
    X2[te:] = rng.normal(size=(700 - te, 4)) * 100 + 50
    assert PP.sha(pp) == PP.sha(PP.fit(X2, rows))
    assert int(rows.max()) + 1 < te
    _ = side_full


# 6 / 7 ---------------------------------------------------------------------------------------- windows, causality
@pytest.mark.parametrize("fam", ["MLP", "TCN", "GRU", "TRANSFORMER"])
@pytest.mark.parametrize("W", [16, 32, 64])
def test_short_windows_causality_and_order(fam, W):
    if fam == "MLP" and W != 16:
        pytest.skip("MLP has one row")
    L = 1 if fam == "MLP" else W
    torch.manual_seed(0)
    m = N.MarketStudent(fam, L, 16, 5).double().eval()
    X = torch.randn(300, 5, dtype=torch.float64)
    rows = np.arange(L - 1, 300)
    sc = PR.predict_scores(m, X, rows)
    t = 150
    X2 = X.clone()
    X2[t + 1:] = torch.randn(300 - t - 1, 5, dtype=torch.float64) * 7
    k = int(np.flatnonzero(rows == t)[0])
    sc2 = PR.predict_scores(m, X2, rows)
    assert np.array_equal(sc[:k + 1], sc2[:k + 1])
    if L > 1:
        x = X[t - L + 1:t + 1][None]
        out = m(x)
        xr = x.flip(1)
        assert not torch.equal(out, m(xr))                                   # order inside W matters
        x3 = x.clone()
        x3[:, 0] += 5.0                                                          # the oldest row of W is seen
        assert not torch.equal(out, m(x3))
        X4 = X.clone()
        X4[:t - L + 1] = 99.0                                                    # nothing before W is seen
        assert np.array_equal(PR.predict_scores(m, X4, np.array([t])), sc[k:k + 1])
    if fam == "TCN":
        assert N.tcn_receptive_field(W) >= W
        x = X[t - W + 1:t + 1][None]
        assert torch.allclose(m.enc(x), m.enc.forward_full(x), atol=1e-12, rtol=1e-12)
    if fam == "TRANSFORMER":
        assert m.enc.P == W and m.enc.proj.in_features == 5                      # one minute = one token


def test_gru_has_no_state_across_windows():
    torch.manual_seed(1)
    m = N.MarketStudent("GRU", 16, 16, 5).double().eval()
    X = torch.randn(200, 5, dtype=torch.float64)
    rows = np.arange(15, 200)
    a = PR.predict_scores(m, X, rows, batch=4096)
    b = np.concatenate([PR.predict_scores(m, X, rows[i:i + 1]) for i in range(len(rows))])
    assert np.allclose(a, b, atol=1e-12, rtol=0)


# 8 -------------------------------------------------------------------------------------------- batched == simple
@pytest.mark.parametrize("fam,L", [("TCN", 32), ("TRANSFORMER", 16), ("GRU", 64)])
def test_batched_windows_and_chunks_equal_a_simple_reference(fam, L):
    X, rows, y = _data(n=300, L_max=64)
    Xn = PP.apply(X, PP.fit(X, rows))
    d = TR.TrainData(Xn, rows, y, "cpu")
    g = d.rows[torch.arange(0, 50)]
    w = d.windows(g, L).numpy()
    exp = np.stack([Xn[r - L + 1:r + 1] for r in rows[:50]])
    assert np.array_equal(w, exp)
    torch.manual_seed(2)
    m = N.MarketStudent(fam, L, 16, Xn.shape[1]).eval()
    Xt = torch.as_tensor(Xn)
    a, b = PR.predict_scores(m, Xt, rows, batch=4096), PR.predict_scores(m, Xt, rows, batch=7)
    assert np.allclose(a, b, rtol=0, atol=1e-6)            # float32 BLAS blocking: tolerance fixed in advance
    assert np.array_equal(PR.target_sides(a), PR.target_sides(b))
    md = m.double()
    Xd = torch.as_tensor(Xn, dtype=torch.float64)
    a, b = PR.predict_scores(md, Xd, rows, batch=4096), PR.predict_scores(md, Xd, rows, batch=7)
    assert np.allclose(a, b, rtol=0, atol=1e-6)


def test_validation_J_of_a_series_equals_the_audited_metric():
    from trilevel_v1.students import tp_metrics as MT
    from trilevel_v1.students.market_only.expanding import metrics_summary
    _, _, hz, g = _grid(41, 400)
    ref = LB.reference_side(g, ob.solve_family(g, 8, 10).trades)
    pred = np.random.default_rng(4).choice(np.array([0, 1, -1], np.int8), g.n)
    rows = np.arange(0, g.L)
    pos = EV.raw_positions(EV.full_targets(g.n, rows, pred[rows]), g.exe, 0, g.L)
    met = EV.compare(ref, pos, np.arange(g.n), 0, g.L)
    ms = metrics_summary(met, pred[rows])
    assert ms["J"] == MT.imitation(ref[:g.L + 1], pos[:g.L + 1], np.arange(g.L + 1), 0)["J"]
    assert ms["error_rows"] == int((ref[:g.L + 1] != pos[:g.L + 1]).sum()) and ms["rows"] == g.L + 1


# 9 -------------------------------------------------------------------------------------------- early stopping
def test_early_stopping_on_a_known_curve():
    es = ES.EarlyStopping(patience=3, min_delta=0.005, max_epochs=20)
    curve = [0.5, 0.4, 0.41, 0.39, 0.395, 0.396, 0.397, 0.1]
    stopped_at = None
    for e, v in enumerate(curve, 1):
        es.update(e, v)
        if es.s["stopped"]:
            stopped_at = e
            break
    assert stopped_at == 7 and es.s["best_epoch"] == 4 and es.s["best"] == 0.39
    assert "patience" in es.s["stop_reason"]
    es2 = ES.EarlyStopping(patience=5, min_delta=0.0, max_epochs=3)
    for e, v in enumerate([0.3, 0.2, 0.1], 1):
        es2.update(e, v)
    assert es2.s["stopped"] and "max_epochs" in es2.s["stop_reason"] and es2.s["best_epoch"] == 3
    with pytest.raises(FloatingPointError):
        ES.EarlyStopping(2, 0.0, 5).update(1, float("nan"))


def test_fit_restores_the_best_weights_and_resumes_patience(tmp_path):
    X, rows, y = _data(n=400)
    Xn = PP.apply(X, PP.fit(X, rows))
    d = TR.TrainData(Xn, rows, y, "cpu")
    script = iter([0.9, 0.5, 0.6, 0.7, 0.4])

    def scripted(model):
        return {"J": next(script)}
    m, rec = _fit(tmp_path / "s", d, validate=scripted)
    assert rec["best_epoch"] == 2 and rec["epochs_done"] == 4 and "patience" in rec["stopping"]["stop_reason"]
    best = torch.load(tmp_path / "s" / "best.pt", weights_only=False)
    assert best["epoch"] == 2 and all(torch.equal(m.state_dict()[k], best["model"][k]) for k in best["model"])
    last = torch.load(tmp_path / "s" / "last.pt", weights_only=False)["model"]
    assert any(not torch.equal(last[k], best["model"][k]) for k in last)          # best, not last

    # interrupted after epoch 2 and resumed == uninterrupted (weights, history, wait counter)
    mu, ru = _fit(tmp_path / "u", d)
    calls = {"n": 0}
    base_val = _val_ce(d, np.arange(300, 380), (np.arange(300, 380) % 3).astype(np.int64), 8)

    def breaking(model):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return base_val(model)
    with pytest.raises(KeyboardInterrupt):
        _fit(tmp_path / "r", d, validate=breaking)
    mr, rr = _fit(tmp_path / "r", d)
    assert [h["value"] for h in rr["stopping"]["history"]] == [h["value"] for h in ru["stopping"]["history"]]
    assert rr["best_epoch"] == ru["best_epoch"] and rr["stopping"]["wait"] == ru["stopping"]["wait"]
    assert all(torch.equal(mr.state_dict()[k], mu.state_dict()[k]) for k in mu.state_dict())


# 10 ------------------------------------------------------------------------------------------- validation isolation
def test_validation_does_not_touch_gradients_rng_or_train_state(tmp_path):
    X, rows, y = _data(n=400)
    Xn = PP.apply(X, PP.fit(X, rows))
    d = TR.TrainData(Xn, rows, y, "cpu")
    base = _val_ce(d, np.arange(300, 380), (np.arange(300, 380) % 3).astype(np.int64), 8)
    seen = []

    def noisy(model):
        seen.append((model.training, torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
        torch.rand(1000)                                   # consumes the CPU RNG
        for mod in model.modules():
            if isinstance(mod, torch.nn.Dropout):
                assert not mod.training                    # dropout off in evaluation
        return base(model)
    ma, ra = _fit(tmp_path / "a", d, fam="TCN", validate=base)
    mb, rb = _fit(tmp_path / "b", d, fam="TCN", validate=noisy)
    assert all(s == (False, False, True) for s in seen)
    assert all(torch.equal(ma.state_dict()[k], mb.state_dict()[k]) for k in ma.state_dict())
    assert [c["loss"] for c in ra["curve"]] == [c["loss"] for c in rb["curve"]]


# 11 ------------------------------------------------------------------------------------------- holdout boundary
def test_no_holdout_path_in_the_expanding_protocol():
    from trilevel_v1.students.market_only import expanding as EX
    src = inspect.getsource(EX)
    for bad in ("eval_grid", "Xev", "market_matrices", "dev_only=False", "load_state", "holdout_eval"):
        assert bad not in src, bad
    assert "load_base(dev_only=True)" in src
    cfg = EX.load_config()
    assert cfg["periods"]["holdout_start"] == "2026-08-01T00:00:00Z"
    fs = EX.folds_of(cfg)
    h = 1785542400 * 10 ** 9
    assert FO.check(fs, fs[0]["train"][0], h)["ok"] and max(f["valid"][1] for f in fs) <= h
    ap = EX.main.__code__.co_consts
    assert not any(isinstance(c, str) and c.startswith("--holdout") for c in ap)
    ok, miss = EX.approved(cfg)
    assert not ok and miss                                 # comparison not approved yet
    with pytest.raises(SystemExit):
        EX.run_compare(cfg, 1)                             # refused before any data is read


def test_withdrawn_v1_stages_are_refused():
    from trilevel_v1.students.market_only import campaign as CA
    for st in CA.WITHDRAWN_STAGES:
        with pytest.raises(SystemExit):
            CA.main([f"--{st}"])


# 12 / 13 -------------------------------------------------------------------------------------- step modes, NaN
@pytest.mark.skipif(not CUDA, reason="device step needs CUDA")
def test_device_step_equals_the_host_step_and_skips_non_finite_steps():
    X, rows, y = _data(n=600, F=6, L_max=16)
    Xn = PP.apply(X, PP.fit(X, rows))
    Xn[rows[40] - 3] = np.nan                              # a non-finite input inside the window of one row
    d = TR.TrainData(Xn, rows, y, "cuda")
    tcfg = dict(TCFG, amp="bf16")
    perm = torch.as_tensor(np.random.default_rng([37, 1]).permutation(d.n), device="cuda")
    nan_row = rows[40] - 3
    hit = np.flatnonzero((rows >= nan_row) & (rows <= nan_row + 8 - 1))       # rows whose W = 8 window has the NaN
    pos = np.argsort(perm.cpu().numpy())[hit] // tcfg["batch"]
    n_bad = len(np.unique(pos))
    out = {}
    for mode in ("sync_fused", "device_fused"):
        torch.manual_seed(5)
        torch.cuda.manual_seed(5)
        model = TR.build(_recipe("TCN", 8, 16), d.n_feat, 37, "cuda")
        st = ES.Stepper(model, d, 8, tcfg, mode, 100, 5, tcfg["batch"])
        curve = []
        ps = ES.run_pass(st, perm, 0, 1, curve)
        out[mode] = (torch.cat([p.detach().flatten() for p in model.parameters()]).cpu(), ps,
                     int(st.opt.state[next(iter(model.parameters()))]["step"]))
    a, b = out["sync_fused"], out["device_fused"]
    assert torch.equal(a[0], b[0])                         # identical work, bitwise identical parameters
    assert a[1]["steps"] == b[1]["steps"] == math.ceil(d.n / tcfg["batch"])
    assert a[1]["skipped"] == b[1]["skipped"] == n_bad >= 1                    # NaN detected, not ignored
    assert a[2] == b[2] == a[1]["steps"] - n_bad               # the skipped step did not advance Adam's counter


def test_all_non_finite_pass_raises_on_the_host_path():
    X, rows, y = _data(n=200)
    Xn = np.full_like(PP.apply(X, PP.fit(X, rows)), np.nan)
    d = TR.TrainData(Xn, rows, y, "cpu")
    st = ES.Stepper(TR.build(_recipe("MLP", 1, 16), d.n_feat, 37, "cpu"), d, 1, TCFG, "sync_foreach", 50, 2, 32)
    with pytest.raises(FloatingPointError):
        ES.run_pass(st, torch.arange(d.n), 0, 1, [])


# 14 ------------------------------------------------------------------------------------------- signatures
def test_resume_refuses_another_fold_backend_or_recipe(tmp_path):
    X, rows, y = _data(n=400)
    Xn = PP.apply(X, PP.fit(X, rows))
    d = TR.TrainData(Xn, rows, y, "cpu")
    es1 = dict(ES_CFG, max_epochs=1)
    _fit(tmp_path, d, es=es1)
    for kw in ({"sig": dict(SIG, fold=1)}, {"sig": dict(SIG, preprocessing_sha="x")}, {"mode": "sync_fused"},
               {"es": dict(es1, patience=3)}, {"fam": "GRU"}):
        args = dict(es=es1)
        args.update(kw)
        with pytest.raises(RuntimeError):
            _fit(tmp_path, d, **args)
    rec = json.loads((tmp_path / "train.json").read_text())
    assert rec["signature"]["step_mode"] == "sync_foreach" and rec["signature"]["fold"] == 0


# 15 ------------------------------------------------------------------------------------------- stage 1 scope
def _n_feat(cfg):
    from trilevel_v1.students.market_only import expanding as EX
    from trilevel_v1.students import common as C
    po = json.loads((C.ROOT / cfg["inputs"]["v1_run"] / "plan.json").read_text())["oracles"][cfg["features"]["feature_set"]]
    return len(json.loads((C.ROOT / po["features_spec"]).read_text())["columns"])


def test_stage1_plan_has_exactly_four_configs_and_36_fits():
    from trilevel_v1.students.market_only import expanding as EX
    cfg = EX.load_config()
    p = EX.stage_plan(cfg, "stage1", _n_feat(cfg))
    keys = [(s["family"], s["L"], s["size"]) for s in p["specs"]]
    assert keys == [("MLP", 1, "L"), ("TCN", 16, "L"), ("GRU", 16, "L"), ("TRANSFORMER", 16, "L")]
    assert all(s["L"] not in (32, 64) and s["size"] == "L" and s["within_tolerance"] for s in p["specs"])
    assert len(p["folds"]) == 9 and p["n_fits"] == 36 == len(p["specs"]) * len(p["folds"])
    assert [f["valid_utc"][0][:10] for f in p["folds"]] == [
        "2025-11-04", "2025-12-04", "2026-01-03", "2026-02-02", "2026-03-04", "2026-04-03", "2026-05-03",
        "2026-06-02", "2026-07-02"] and p["folds"][-1]["valid_utc"][1] == "2026-08-01T00:00:00Z"
    assert p["early_stopping"] == {"monitor": "validation_J", "mode": "min", "patience": 3, "min_delta": 0.0,
                                   "max_epochs": 15}
    assert p["next_stage_approved"] is False


def test_stage1_approval_does_not_open_the_general_compare_or_a_wider_scope():
    import copy
    from trilevel_v1.students.market_only import expanding as EX
    cfg = EX.load_config()
    nf = _n_feat(cfg)
    ok, miss = EX.approved(cfg)
    assert not ok and miss                                   # stage-1 approval never fills the general one
    with pytest.raises(SystemExit):
        EX.run_compare(cfg, 1)
    assert EX.stage_plan(cfg, "stage1", nf)["requires"] is None   # stage 1 never involves (or starts) stage 2
    with pytest.raises(SystemExit):
        EX.stage_plan(cfg, "stage5", nf)                     # no automatic continuation
    cfg2 = copy.deepcopy(cfg)
    cfg2["stages"]["stage5"] = dict(cfg2["stages"]["stage1"], run_label="x")
    with pytest.raises(SystemExit):
        EX.stage_plan(cfg2, "stage5", nf)                    # even an "approved" config entry cannot add a stage
    cfg3 = copy.deepcopy(cfg)
    cfg3["stages"]["stage2"] = dict(cfg3["stages"]["stage1"], run_label="x", n_fits=36)
    with pytest.raises(SystemExit):
        EX.stage_plan(cfg3, "stage2", nf)                    # stage 2 cannot be given the stage-1 list

    def bad(mut):
        c = copy.deepcopy(cfg)
        mut(c["stages"]["stage1"], c)
        with pytest.raises(SystemExit):
            EX.stage_plan(c, "stage1", nf)
    bad(lambda s, c: s["configs"].append({"family": "TCN", "W": 32, "size": "L"}))
    bad(lambda s, c: s["configs"].__setitem__(1, {"family": "TCN", "W": 64, "size": "L"}))
    bad(lambda s, c: s["configs"].__setitem__(0, {"family": "MLP", "W": 1, "size": "S"}))
    bad(lambda s, c: s["configs"].pop())
    bad(lambda s, c: s.__setitem__("sizes", ["S", "L"]))
    bad(lambda s, c: s.__setitem__("approved", False))
    bad(lambda s, c: s.__setitem__("n_fits", 90))
    bad(lambda s, c: s["folds"].__setitem__("n_folds", 3))
    bad(lambda s, c: c["folds"].__setitem__("validation", "60d"))
    bad(lambda s, c: c["early_stopping"].__setitem__("min_delta", 0.001))
    bad(lambda s, c: c.pop("stages"))
    with pytest.raises(SystemExit):
        EX.main(["--stage", "stage1", "--compare"])


def test_min_delta_zero_records_small_improvements():
    es = ES.EarlyStopping(patience=3, min_delta=0.0, max_epochs=15)
    stopped = None
    for e, v in enumerate([0.8000, 0.7995, 0.7995, 0.7996, 0.7995], 1):
        es.update(e, v)
        if es.s["stopped"]:
            stopped = e
            break
    assert es.s["best_epoch"] == 2 and es.s["best"] == 0.7995 and stopped == 5
    assert [h["improved"] for h in es.s["history"]] == [True, True, False, False, False]
    assert "patience" in es.s["stop_reason"]


def test_finished_fit_of_another_signature_is_not_reused(tmp_path):
    X, rows, y = _data(n=400)
    Xn = PP.apply(X, PP.fit(X, rows))
    d = TR.TrainData(Xn, rows, y, "cpu")
    es1 = dict(ES_CFG, max_epochs=1)
    _, rec = _fit(tmp_path, d, es=es1)
    rcp = _recipe("TCN", 8, 16)
    sig = ES.fit_signature(rcp, SIG, TCFG, es1, "sync_foreach")
    got = ES.completed_record(tmp_path, sig)
    assert got is not None and got["complete"] and got["best_epoch"] == rec["best_epoch"]
    for other in (ES.fit_signature(rcp, dict(SIG, fold=3), TCFG, es1, "sync_foreach"),
                  ES.fit_signature(rcp, SIG, TCFG, dict(es1, min_delta=0.001), "sync_foreach"),
                  ES.fit_signature(_recipe("GRU", 8, 16), SIG, TCFG, es1, "sync_foreach")):
        with pytest.raises(RuntimeError):
            ES.completed_record(tmp_path, other)
    assert ES.completed_record(tmp_path / "none", sig) is None

# 16 ------------------------------------------------------------------------------------------- stage 2 scope
def test_stage2_plan_has_exactly_three_w32_configs_on_the_stage1_folds():
    from trilevel_v1.students.market_only import expanding as EX
    cfg = EX.load_config()
    nf = _n_feat(cfg)
    p2, p1 = EX.stage_plan(cfg, "stage2", nf), EX.stage_plan(cfg, "stage1", nf)
    keys = [(s["family"], s["L"], s["size"]) for s in p2["specs"]]
    assert keys == [("TCN", 32, "L"), ("GRU", 32, "L"), ("TRANSFORMER", 32, "L")]
    assert all(s["within_tolerance"] for s in p2["specs"])
    assert "MLP" not in {s["family"] for s in p2["specs"]} and all(s["L"] == 32 for s in p2["specs"])
    assert len(p2["folds"]) == 9 and p2["n_fits"] == 27 == len(p2["specs"]) * len(p2["folds"])
    assert [(f["train_utc"], f["valid_utc"]) for f in p2["folds"]] == \
        [(f["train_utc"], f["valid_utc"]) for f in p1["folds"]]
    assert p2["early_stopping"] == p1["early_stopping"] and p2["requires"] == "stage1"
    assert p2["next_stage_approved"] is False and p2["run_label"] != p1["run_label"]


def test_stage2_refuses_without_its_approval_or_with_another_scope(tmp_path, monkeypatch):
    import copy
    from trilevel_v1.students.market_only import expanding as EX
    cfg = EX.load_config()
    nf = _n_feat(cfg)
    assert not EX.approved(cfg)[0]                           # the general approval stays empty
    with pytest.raises(SystemExit):
        EX.run_compare(cfg, 1)

    def bad(mut):
        c = copy.deepcopy(cfg)
        mut(c["stages"]["stage2"], c)
        with pytest.raises(SystemExit):
            EX.stage_plan(c, "stage2", nf)
    bad(lambda s, c: c["stages"].pop("stage2"))
    bad(lambda s, c: s.__setitem__("approved", False))
    bad(lambda s, c: s["configs"].append({"family": "MLP", "W": 1, "size": "L"}))
    bad(lambda s, c: s["configs"].append({"family": "GRU", "W": 16, "size": "L"}))
    bad(lambda s, c: s["configs"].__setitem__(0, {"family": "TCN", "W": 64, "size": "L"}))
    bad(lambda s, c: s["configs"].__setitem__(1, {"family": "GRU", "W": 32, "size": "S"}))
    bad(lambda s, c: s["configs"].pop())
    bad(lambda s, c: s.__setitem__("sizes", ["S", "L"]))
    bad(lambda s, c: s.__setitem__("n_fits", 54))
    bad(lambda s, c: s["folds"].__setitem__("n_folds", 3))
    bad(lambda s, c: s["early_stopping"].__setitem__("patience", 5))
    bad(lambda s, c: c["stages"].pop("stage1"))              # the joint table needs the stage-1 approval
    # an incomplete stage 1 refuses stage 2 before any data, reference or fit
    monkeypatch.setattr(EX, "run_dir", lambda c, kind: tmp_path / kind)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(SystemExit, match="not COMPLETE"):
        EX.run_stage(cfg, "stage2", 1)
    assert not (tmp_path / "compare" / "stage2_20261112").exists()


def _fake_stage(root, cfg, stage, fold_sig, es, training, mutate=None):
    """Saved artefacts of a finished stage (plan / inputs / train.json) without any training."""
    from trilevel_v1.students.market_only import expanding as EX
    p = EX.stage_plan(cfg, stage, _n_feat(cfg))
    rd = root / "compare" / p["run_label"]
    plan = {"specs": p["specs"], "folds": p["folds"], "early_stopping": es, "training": training,
            "labels_oracle": "f4_h120", "git_first": {"head": stage}, "config_sha256_first": stage,
            "n_fits": p["n_fits"]}
    rd.mkdir(parents=True)
    (rd / "plan.json").write_text(json.dumps(plan))
    for f in p["folds"]:
        (rd / f"fold{f['fold']}").mkdir()
        (rd / f"fold{f['fold']}" / "inputs.json").write_text(json.dumps({"signature": fold_sig(f["fold"])}))
        for s in p["specs"]:
            d = rd / f"fold{f['fold']}" / s["id"]
            d.mkdir()
            J = 0.77 + 0.001 * f["fold"] + 0.0001 * s["L"]
            r = {"complete": True, "best_epoch": 1, "epochs_done": 4, "stopping": {"stop_reason": "patience 3"},
                 "params": s["params"],
                 "signature": dict(fold_sig(f["fold"]), step_mode=training["step_mode"], early_stopping=es,
                                   recipe={"family": s["family"], "L": s["L"], "width": s["width"]}),
                 "best_validation": {"J": J, "L_position": 2 * J - 1, "F1_TOL5": 0.01, "precision_TOL5": 0.005,
                                     "recall_TOL5": 0.2, "events_ref": 100 + f["fold"], "events_pred": 4000,
                                     "matched_TOL5": 20, "missed_TOL5": 80 + f["fold"], "extra_TOL5": 3980,
                                     "error_rows": 20000, "rows": 43200}}
            if mutate:
                mutate(f["fold"], s, r)
            (d / "train.json").write_text(json.dumps(r))
    return rd


def test_joint_comparison_reads_both_stages_without_training(tmp_path, monkeypatch):
    import hashlib
    import shutil
    from trilevel_v1.students.market_only import expanding as EX
    cfg = EX.load_config()
    es = {k: cfg["early_stopping"][k] for k in ("monitor", "mode", "patience", "min_delta", "max_epochs")}
    tr = cfg["training"]

    def sig(k):
        return {"protocol_version": "student_expanding_v1", "fold": k, "rows_labels_sha": f"r{k}"}

    def no_train(*a, **k):
        raise AssertionError("trainer called")
    monkeypatch.setattr(EX, "run_dir", lambda c, kind: tmp_path / kind)
    monkeypatch.setattr(ES, "fit_es", no_train)
    rd1 = _fake_stage(tmp_path, cfg, "stage1", sig, es, tr)
    rd2 = _fake_stage(tmp_path, cfg, "stage2", sig, es, tr)
    h1 = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in rd1.rglob("*") if p.is_file()}
    out = EX.joint_comparison(cfg, "stage2")
    assert out["stages"] == ["stage1", "stage2"] and out["n_configs"] == 7 and out["n_pairs"] == 63
    assert {r["id"]: r["stage"] for r in out["ranking"]}["GRU__W16__L"] == "stage1"
    assert sorted(r["id"] for r in out["ranking"] if r["stage"] == "stage2") == \
        ["GRU__W32__L", "TCN__W32__L", "TRANSFORMER__W32__L"]
    assert all(len(r["folds"]) == 9 and all(x["source"].endswith("train.json") for x in r["folds"])
               for r in out["ranking"])
    assert (rd2 / "comparison_joint.json").exists()
    assert h1 == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in rd1.rglob("*") if p.is_file()}
    # incompatibilities refuse the joint table
    for kw in (dict(fold_sig=lambda k: dict(sig(k), rows_labels_sha="other")),
               dict(es=dict(es, patience=4)),
               dict(training=dict(tr, batch=int(tr.get("batch", 1)) * 2)),
               dict(mutate=lambda k, s, r: r.__setitem__("complete", k != 4)),
               dict(mutate=lambda k, s, r: r["signature"].__setitem__("fold", 99))):
        shutil.rmtree(rd2)
        a = dict(fold_sig=sig, es=es, training=tr)
        a.update(kw)
        _fake_stage(tmp_path, cfg, "stage2", a.pop("fold_sig"), a.pop("es"), a.pop("training"), **a)
        with pytest.raises(RuntimeError):
            EX.joint_comparison(cfg, "stage2")


def test_fold_references_are_shared_by_stages():
    """The reference cache key is (kind, rows, Oracle, teacher code hash, K, h): no stage, window or run label,
    and every stage reads the same references directory."""
    from trilevel_v1.students.market_only import expanding as EX
    prm = set(inspect.signature(EX.fold_reference).parameters)
    assert not prm & {"stage", "run_label", "W", "L", "spec", "recipe"}
    src = inspect.getsource(EX.run_stage)
    assert 'refdir = run_dir(cfg, "references")' in src


# 17 ------------------------------------------------------------------------------------------- stage 3 scope
def test_stage3_plan_has_exactly_tcn_and_gru_w64_on_the_stage1_folds():
    from trilevel_v1.students.market_only import expanding as EX
    cfg = EX.load_config()
    nf = _n_feat(cfg)
    p3, p1 = EX.stage_plan(cfg, "stage3", nf), EX.stage_plan(cfg, "stage1", nf)
    keys = [(s["family"], s["L"], s["size"]) for s in p3["specs"]]
    assert keys == [("TCN", 64, "L"), ("GRU", 64, "L")]
    assert all(s["within_tolerance"] and 1.5e6 <= s["params"] <= 2.5e6 for s in p3["specs"])
    assert len(p3["folds"]) == 9 and p3["n_fits"] == 18 == len(p3["specs"]) * len(p3["folds"])
    assert [(f["train_utc"], f["valid_utc"]) for f in p3["folds"]] == \
        [(f["train_utc"], f["valid_utc"]) for f in p1["folds"]]
    assert p3["early_stopping"] == p1["early_stopping"]
    assert p3["prerequisites"] == ["stage1", "stage2"] and p3["requires"] is None and p3["joint"] is False
    assert p3["next_stage_approved"] is False and len({p3["run_label"], p1["run_label"]}) == 2
    # W64 in stage 3 does not widen stages 1 / 2 and does not open TRANSFORMER W64
    assert ("TRANSFORMER", 64, "L") not in EX.STAGE_ALLOWED["stage3"]
    assert all(L != 64 for nm in ("stage1", "stage2") for _, L, _ in EX.STAGE_ALLOWED[nm])
    assert EX.STAGE_ALLOWED["stage4"] == (("TRANSFORMER", 64, "L"),)   # a separate stage (stage 4)


def test_stage3_refuses_without_its_approval_or_with_another_scope():
    import copy
    from trilevel_v1.students.market_only import expanding as EX
    cfg = EX.load_config()
    nf = _n_feat(cfg)
    assert not EX.approved(cfg)[0]
    with pytest.raises(SystemExit):
        EX.run_compare(cfg, 1)

    def bad(mut, stage="stage3"):
        c = copy.deepcopy(cfg)
        mut(c["stages"][stage], c)
        with pytest.raises(SystemExit):
            EX.stage_plan(c, stage, nf)
    bad(lambda s, c: c["stages"].pop("stage3"))
    bad(lambda s, c: s.__setitem__("approved", False))
    bad(lambda s, c: s["configs"].append({"family": "TRANSFORMER", "W": 64, "size": "L"}))
    bad(lambda s, c: s["configs"].__setitem__(1, {"family": "TRANSFORMER", "W": 64, "size": "L"}))
    bad(lambda s, c: s["configs"].__setitem__(0, {"family": "TCN", "W": 64, "size": "S"}))
    bad(lambda s, c: s["configs"].__setitem__(0, {"family": "TCN", "W": 32, "size": "L"}))
    bad(lambda s, c: s["configs"].__setitem__(1, {"family": "GRU", "W": 16, "size": "L"}))
    bad(lambda s, c: s["configs"].append({"family": "MLP", "W": 1, "size": "L"}))
    bad(lambda s, c: s["configs"].pop())
    bad(lambda s, c: s.__setitem__("sizes", ["S", "L"]))
    bad(lambda s, c: s.__setitem__("n_fits", 27))
    bad(lambda s, c: s["folds"].__setitem__("n_folds", 8))
    bad(lambda s, c: s["folds"].__setitem__("step", "15d"))
    bad(lambda s, c: s["early_stopping"].__setitem__("patience", 5))
    bad(lambda s, c: s["early_stopping"].__setitem__("max_epochs", 30))
    bad(lambda s, c: c["stages"].pop("stage2"))              # needs the approved earlier stages
    bad(lambda s, c: c["stages"]["stage1"].__setitem__("approved", False))
    # stages 1 / 2 keep their old limits (W64 refused there)
    bad(lambda s, c: s["configs"].__setitem__(1, {"family": "GRU", "W": 64, "size": "L"}), "stage2")
    bad(lambda s, c: s["configs"].__setitem__(1, {"family": "TCN", "W": 64, "size": "L"}), "stage1")
    for st in ("stage5",):
        c = copy.deepcopy(cfg)
        c["stages"][st] = dict(c["stages"]["stage3"], run_label="x",
                               configs=[{"family": "TRANSFORMER", "W": 64, "size": "L"}], n_fits=9)
        with pytest.raises(SystemExit):
            EX.stage_plan(c, st, nf)


def _complete_stage_dir(root, cfg, stage, phase="complete", n_fits=None):
    rd = root / "compare" / cfg["stages"][stage]["run_label"]
    rd.mkdir(parents=True)
    (rd / "status.json").write_text(json.dumps({"phase": phase}))
    (rd / "plan.json").write_text(json.dumps({"n_fits": n_fits or cfg["stages"][stage]["n_fits"]}))
    (rd / "comparison.json").write_text("{}")
    return rd


def test_stage3_checks_earlier_stages_but_never_builds_the_joint_comparison(tmp_path, monkeypatch):
    import hashlib
    import shutil
    from trilevel_v1.students.market_only import expanding as EX
    cfg = EX.load_config()

    class Reached(Exception):
        pass

    def stop(*a, **k):
        raise Reached
    monkeypatch.setattr(EX, "run_dir", lambda c, kind: tmp_path / kind)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ES, "fit_es", lambda *a, **k: (_ for _ in ()).throw(AssertionError("trainer called")))
    monkeypatch.setattr(EX, "joint_comparison", lambda *a, **k: (_ for _ in ()).throw(AssertionError("joint")))
    # stage 2 missing / incomplete / of another size -> refused before any data, reference or fit
    rd1 = _complete_stage_dir(tmp_path, cfg, "stage1")
    with pytest.raises(SystemExit, match="stage2 is not COMPLETE"):
        EX.run_stage(cfg, "stage3", 1)
    rd2 = _complete_stage_dir(tmp_path, cfg, "stage2", phase="fits")
    with pytest.raises(SystemExit, match="stage2 is not COMPLETE"):
        EX.run_stage(cfg, "stage3", 1)
    shutil.rmtree(rd2)
    rd2 = _complete_stage_dir(tmp_path, cfg, "stage2", n_fits=26)
    with pytest.raises(SystemExit, match="stage2 is not COMPLETE"):
        EX.run_stage(cfg, "stage3", 1)
    shutil.rmtree(rd2)
    rd2 = _complete_stage_dir(tmp_path, cfg, "stage2")
    assert not (tmp_path / "compare" / "stage3_20261112").exists()
    # both earlier stages COMPLETE -> stage 3 passes the check (stopped right after it, at the cost estimate)
    h = {q: hashlib.sha256(q.read_bytes()).hexdigest() for r in (rd1, rd2) for q in r.rglob("*") if q.is_file()}
    monkeypatch.setattr(EX, "stage_estimate", stop)
    with pytest.raises(Reached):
        EX.run_stage(cfg, "stage3", 1)
    assert h == {q: hashlib.sha256(q.read_bytes()).hexdigest() for r in (rd1, rd2) for q in r.rglob("*") if q.is_file()}
    # the joint table exists for stage 2 only; run_stage builds it only for a plan with joint=True
    src = inspect.getsource(EX.run_stage)
    assert 'if plan["joint"]:\n        jo = joint_comparison(cfg, stage)' in src
    assert src.count("joint_comparison(") == 1


def test_joint_comparison_refuses_stage3():
    from trilevel_v1.students.market_only import expanding as EX
    with pytest.raises(RuntimeError, match="no joint comparison"):
        EX.joint_comparison(EX.load_config(), "stage3")


# 18 ------------------------------------------------------------------------------------------- stage 4 + final summary
def test_stage4_plan_has_exactly_transformer_w64_on_the_stage1_folds():
    from trilevel_v1.students.market_only import expanding as EX
    cfg = EX.load_config()
    nf = _n_feat(cfg)
    p4, p1 = EX.stage_plan(cfg, "stage4", nf), EX.stage_plan(cfg, "stage1", nf)
    assert [(s["family"], s["L"], s["size"]) for s in p4["specs"]] == [("TRANSFORMER", 64, "L")]
    sp = p4["specs"][0]
    assert sp["within_tolerance"] and 1.5e6 <= sp["params"] <= 2.5e6
    ms = cfg["stages"]["stage4"]["model_spec"]
    assert (ms["width"], ms["depth"], ms["params"], ms["tokens"]) == (sp["width"], sp["depth"], sp["params"], 64)
    assert len(p4["folds"]) == 9 and p4["n_fits"] == 9
    assert [(f["train_utc"], f["valid_utc"]) for f in p4["folds"]] == \
        [(f["train_utc"], f["valid_utc"]) for f in p1["folds"]]
    assert p4["early_stopping"] == p1["early_stopping"]
    assert p4["prerequisites"] == ["stage1", "stage2", "stage3"] and p4["joint"] is False
    assert p4["final"] is True and p4["final_sources"] == ["stage1", "stage2", "stage3", "stage4"]
    assert p4["next_stage_approved"] is False
    # the stage-4 approval does not widen earlier stages and gives stage 3 no summary
    assert EX.stage_plan(cfg, "stage3", nf)["final"] is False and EX.stage_plan(cfg, "stage3", nf)["joint"] is False
    assert {k for nm in EX.STAGE_FINAL["stage4"] for k in EX.STAGE_ALLOWED[nm]} == \
        {(s["family"], s["L"], s["size"]) for s in EX.specs(cfg, nf) if s["size"] == "L"}


def test_stage4_refuses_without_its_approval_or_with_another_scope():
    import copy
    from trilevel_v1.students.market_only import expanding as EX
    cfg = EX.load_config()
    nf = _n_feat(cfg)
    assert not EX.approved(cfg)[0]                           # the general approval stays empty
    with pytest.raises(SystemExit):
        EX.run_compare(cfg, 1)

    def bad(mut, stage="stage4"):
        c = copy.deepcopy(cfg)
        mut(c["stages"][stage], c)
        with pytest.raises(SystemExit):
            EX.stage_plan(c, stage, nf)
    bad(lambda s, c: c["stages"].pop("stage4"))
    bad(lambda s, c: s.__setitem__("approved", False))
    bad(lambda s, c: s["configs"].__setitem__(0, {"family": "TRANSFORMER", "W": 64, "size": "S"}))
    bad(lambda s, c: s["configs"].__setitem__(0, {"family": "TRANSFORMER", "W": 32, "size": "L"}))
    bad(lambda s, c: s["configs"].__setitem__(0, {"family": "GRU", "W": 64, "size": "L"}))
    bad(lambda s, c: s["configs"].append({"family": "TCN", "W": 64, "size": "L"}))
    bad(lambda s, c: s["configs"].append({"family": "TRANSFORMER", "W": 64, "size": "L"}))
    bad(lambda s, c: s.__setitem__("sizes", ["S", "L"]))
    bad(lambda s, c: s.__setitem__("n_fits", 18))
    bad(lambda s, c: s["folds"].__setitem__("n_folds", 8))
    bad(lambda s, c: s["folds"].__setitem__("validation", "15d"))
    bad(lambda s, c: s["folds"]["valid_starts_utc"].__setitem__(0, "2025-11-05T00:00:00Z"))
    bad(lambda s, c: s["early_stopping"].__setitem__("patience", 2))
    bad(lambda s, c: s["early_stopping"].__setitem__("min_delta", 1e-4))
    bad(lambda s, c: s["model_spec"].__setitem__("width", 256))
    bad(lambda s, c: s["model_spec"].__setitem__("params", 2_000_000))
    bad(lambda s, c: c["stages"].pop("stage3"))              # needs the approved earlier stages
    bad(lambda s, c: c["stages"]["stage2"].__setitem__("approved", False))
    # earlier stages keep their scopes
    bad(lambda s, c: s["configs"].append({"family": "TRANSFORMER", "W": 64, "size": "L"}), "stage3")
    bad(lambda s, c: s["configs"].__setitem__(2, {"family": "TRANSFORMER", "W": 64, "size": "L"}), "stage2")


def test_stage4_checks_stages_1_to_3_before_any_data(tmp_path, monkeypatch):
    import hashlib
    import shutil
    from trilevel_v1.students.market_only import expanding as EX
    cfg = EX.load_config()

    class Reached(Exception):
        pass

    def stop(*a, **k):
        raise Reached
    monkeypatch.setattr(EX, "run_dir", lambda c, kind: tmp_path / kind)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(ES, "fit_es", lambda *a, **k: (_ for _ in ()).throw(AssertionError("trainer called")))
    rds = [_complete_stage_dir(tmp_path, cfg, "stage1"), _complete_stage_dir(tmp_path, cfg, "stage2")]
    with pytest.raises(SystemExit, match="stage3 is not COMPLETE"):
        EX.run_stage(cfg, "stage4", 1)
    rd3 = _complete_stage_dir(tmp_path, cfg, "stage3", phase="fits")
    with pytest.raises(SystemExit, match="stage3 is not COMPLETE"):
        EX.run_stage(cfg, "stage4", 1)
    shutil.rmtree(rd3)
    rd3 = _complete_stage_dir(tmp_path, cfg, "stage3", n_fits=17)
    with pytest.raises(SystemExit, match="stage3 is not COMPLETE"):
        EX.run_stage(cfg, "stage4", 1)
    shutil.rmtree(rd3)
    rds.append(_complete_stage_dir(tmp_path, cfg, "stage3"))
    assert not (tmp_path / "compare" / "stage4_20261112").exists()
    h = {q: hashlib.sha256(q.read_bytes()).hexdigest() for r in rds for q in r.rglob("*") if q.is_file()}
    monkeypatch.setattr(EX, "stage_estimate", stop)
    with pytest.raises(Reached):
        EX.run_stage(cfg, "stage4", 1)
    assert h == {q: hashlib.sha256(q.read_bytes()).hexdigest() for r in rds for q in r.rglob("*") if q.is_file()}
    src = inspect.getsource(EX.run_stage)
    assert 'if plan["final"]:' in src and "final_comparison(cfg, stage, in_run=True)" in src
    assert src.count("final_comparison(") == 1 and src.count("joint_comparison(") == 1


def _fake_final(root, cfg, sig=None, es=None, training=None, mutate=None):
    """Saved artefacts of the four finished stages (plan / inputs / train.json / status / comparison / snapshot)."""
    import shutil
    from trilevel_v1.students.market_only import expanding as EX
    es = es or {k: cfg["early_stopping"][k] for k in ("monitor", "mode", "patience", "min_delta", "max_epochs")}
    training = training or cfg["training"]
    sig = sig or (lambda k: {"protocol_version": "student_expanding_v1", "fold": k, "rows_labels_sha": f"r{k}"})
    rds = {}
    for nm in ("stage1", "stage2", "stage3", "stage4"):
        rd = _fake_stage(root, cfg, nm, sig, es, training, mutate=(mutate or {}).get(nm))
        (rd / "status.json").write_text(json.dumps({"phase": "complete"}))
        (rd / "comparison.json").write_text("{}")
        shutil.copyfile(EX.CONFIG, rd / "config_snapshot.json")
        rds[nm] = rd
    return rds


def _hashes(rds, skip=()):
    import hashlib
    return {q: hashlib.sha256(q.read_bytes()).hexdigest() for nm, r in rds.items() if nm not in skip
            for q in r.rglob("*") if q.is_file()}


def test_final_summary_reads_four_sources_10_configs_90_pairs_without_training(tmp_path, monkeypatch):
    from trilevel_v1.students.market_only import expanding as EX
    cfg = EX.load_config()
    monkeypatch.setattr(EX, "run_dir", lambda c, kind: tmp_path / kind)
    monkeypatch.setattr(ES, "fit_es", lambda *a, **k: (_ for _ in ()).throw(AssertionError("trainer called")))
    monkeypatch.setattr(EX, "run_stage", lambda *a, **k: (_ for _ in ()).throw(AssertionError("run_stage")))
    rds = _fake_final(tmp_path, cfg)
    h = _hashes(rds, skip=("stage4",))
    out = EX.final_comparison(cfg, "stage4")
    assert out["stages"] == ["stage1", "stage2", "stage3", "stage4"]
    assert out["n_configs"] == 10 and out["n_pairs"] == 90
    by = {r["id"]: r for r in out["ranking"]}
    assert len(by) == 10 and {by["TCN__W64__L"]["stage"], by["GRU__W64__L"]["stage"]} == {"stage3"}
    assert by["TRANSFORMER__W64__L"]["stage"] == "stage4" and by["MLP__W1__L"]["stage"] == "stage1"
    keys = [(r["family"], r["W"], r["size"], x["fold"]) for r in out["ranking"] for x in r["folds"]]
    assert len(keys) == len(set(keys)) == 90
    assert all(x["source"].endswith("train.json") for r in out["ranking"] for x in r["folds"])
    # reference changes once per fold, not once per model
    assert out["reference_events_total"] == sum(100 + k for k in range(9))
    srt = sorted(out["ranking"], key=lambda r: (r["J_mean"], r["L_position_mean"], -r["F1_TOL5_mean"], r["params"],
                                                r["W"], r["id"]))
    assert [r["id"] for r in srt] == [r["id"] for r in out["ranking"]] and out["winner"]["id"] == srt[0]["id"]
    sel = json.loads((rds["stage4"] / "selected_recipe.json").read_text())
    assert (sel["family"], sel["W"], sel["size"]) == (srt[0]["family"], srt[0]["W"], srt[0]["size"])
    assert "NOT a final model" in sel["note"] and len(sel["folds"]) == 9
    assert (rds["stage4"] / "comparison_final.json").exists()
    assert h == _hashes(rds, skip=("stage4",))                # stages 1-3 untouched
    # rebuilding only the report (CLI --final) never trains and gives the same ranking
    assert EX.main(["--final", "stage4"]) == 0
    again = json.loads((rds["stage4"] / "comparison_final.json").read_text())
    assert [r["id"] for r in again["ranking"]] == [r["id"] for r in out["ranking"]]
    assert h == _hashes(rds, skip=("stage4",))
    with pytest.raises(RuntimeError, match="no final summary"):
        EX.final_comparison(cfg, "stage3")


@pytest.mark.parametrize("case", ["missing_pair", "incomplete_fit", "other_inputs", "other_recipe", "other_params",
                                  "duplicate_pair", "stage_not_complete", "snapshot", "other_stopping",
                                  "other_training"])
def test_final_summary_refuses_inconsistent_sources(tmp_path, monkeypatch, case):
    import copy
    from trilevel_v1.students.market_only import expanding as EX
    cfg = EX.load_config()
    monkeypatch.setattr(EX, "run_dir", lambda c, kind: tmp_path / kind)
    monkeypatch.setattr(ES, "fit_es", lambda *a, **k: (_ for _ in ()).throw(AssertionError("trainer called")))
    base_sig = lambda k: {"protocol_version": "student_expanding_v1", "fold": k, "rows_labels_sha": f"r{k}"}  # noqa
    kw = {}
    if case == "incomplete_fit":
        kw["mutate"] = {"stage3": lambda k, s, r: r.__setitem__("complete", k != 5)}
    elif case == "other_recipe":
        kw["mutate"] = {"stage4": lambda k, s, r: r["signature"]["recipe"].__setitem__("width", 256)}
    elif case == "other_params":
        kw["mutate"] = {"stage2": lambda k, s, r: r.__setitem__("params", r["params"] + 1)}
    rds = _fake_final(tmp_path, cfg, **kw)
    if case == "missing_pair":
        (rds["stage3"] / "fold7" / "GRU__W64__L" / "train.json").unlink()
    elif case == "other_inputs":
        (rds["stage4"] / "fold2" / "inputs.json").write_text(json.dumps({"signature": dict(base_sig(2),
                                                                                        rows_labels_sha="x")}))
    elif case == "duplicate_pair":
        pl = json.loads((rds["stage4"] / "plan.json").read_text())
        p3 = json.loads((rds["stage3"] / "plan.json").read_text())
        pl["specs"].append(p3["specs"][0])
        (rds["stage4"] / "plan.json").write_text(json.dumps(pl))
        for k in range(9):
            d = rds["stage4"] / f"fold{k}" / p3["specs"][0]["id"]
            d.mkdir()
            (d / "train.json").write_bytes((rds["stage3"] / f"fold{k}" / p3["specs"][0]["id"] / "train.json")
                                           .read_bytes())
    elif case == "stage_not_complete":
        (rds["stage2"] / "status.json").write_text(json.dumps({"phase": "fits"}))
    elif case == "snapshot":
        sn = json.loads((rds["stage1"] / "config_snapshot.json").read_text())
        sn["training"] = dict(sn["training"], seed=38)
        (rds["stage1"] / "config_snapshot.json").write_text(json.dumps(sn))
    elif case in ("other_stopping", "other_training"):
        pl = json.loads((rds["stage4"] / "plan.json").read_text())
        if case == "other_stopping":
            pl["early_stopping"] = dict(pl["early_stopping"], patience=4)
        else:
            pl["training"] = dict(copy.deepcopy(pl["training"]), batch=int(pl["training"].get("batch", 1)) * 2)
        (rds["stage4"] / "plan.json").write_text(json.dumps(pl))
    h = _hashes(rds, skip=("stage4",))
    with pytest.raises((RuntimeError, FileNotFoundError)):
        EX.final_comparison(cfg, "stage4")
    assert not (rds["stage4"] / "comparison_final.json").exists()
    assert not (rds["stage4"] / "selected_recipe.json").exists()
    assert h == _hashes(rds, skip=("stage4",))
