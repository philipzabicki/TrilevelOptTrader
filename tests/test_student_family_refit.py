"""Tests of the per-Oracle refit (protocol student_family_refit_v1, docs/student_family_refit_contract.md §11).
Run in the PyTorch environment: .venv-nn\\Scripts\\python.exe -m pytest tests/test_student_family_refit.py

The separation / metric tests of tests/test_student_market_only.py and tests/test_student_expanding.py stay; these
cover the new procedure: the common 9-fold stopping, interleaved fold models (own RNG / optimizer / schedule),
resume, the stage-1 reuse gate, the final fit horizon, the phase A / B boundary and the prediction sha."""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from trilevel_v1.students.market_only import es as ES  # noqa: E402
from trilevel_v1.students.market_only import evaluate as EV  # noqa: E402
from trilevel_v1.students.market_only import family_eval as FE  # noqa: E402
from trilevel_v1.students.market_only import family_refit as FR  # noqa: E402
from trilevel_v1.students.market_only import nets as N  # noqa: E402
from trilevel_v1.students.market_only import prep as PP  # noqa: E402
from trilevel_v1.students.market_only import train as TR  # noqa: E402

# Helpers formerly imported from tests/test_student_market_only.py (removed from main in 3442b5e).
FORBIDDEN_ARGS = {"ctx", "context", "K", "k", "h", "h_min", "h_eff", "oracle", "oracle_id", "epsilon", "eps", "f",
                  "legal", "reach", "reachable", "forced_keep", "account", "budget", "teacher", "used", "entry"}


def _data(seed=0, n=400, F=6, L_max=16):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, F))
    X[rng.random(X.shape) < 0.02] = np.nan
    rows = np.arange(L_max, n - 1, dtype=np.int64)
    y = rng.integers(0, 3, len(rows)).astype(np.int8)
    return X, rows, y


def _recipe(fam="TCN", L=8, width=16):
    return {"id": f"t_{fam}", "family": fam, "L": L, "size": "S", "width": width}


TCFG = {"optimizer": {"lr": 3e-3, "weight_decay": 1e-4, "betas": [0.9, 0.999], "eps": 1e-8}, "lr_min": 3e-5,
        "warmup_share": 0.05, "batch": 32, "clip_grad_norm": 1.0, "seed": 37, "amp": "none"}
HZ = {"monitor": "validation_J", "mode": "min", "patience": 3, "min_delta": 0.0, "max_epochs": 6}
SIG = {"protocol_version": "student_family_refit_v1", "inputs": "test"}


def _fold_data(k, n=300 + 0, F=5):
    X, rows, y = _data(seed=k, n=n + 40 * k, F=F)
    Xn = PP.apply(X, PP.fit(X, rows))
    return Xn, rows, y


def _val_ce(d, L):
    rows_v = np.arange(20, 80)
    rt = torch.as_tensor(rows_v)
    yt = torch.as_tensor(rows_v % 3, dtype=torch.int64)

    def validate(model):
        assert not model.training and torch.is_inference_mode_enabled()
        return {"J": float(TR.loss_rows(model(d.windows(rt, L)), yt).mean())}
    return validate


def _fms(tmp, n_folds=3, sig=SIG, fam="TCN", L=8):
    out, data = {}, {}
    for k in range(n_folds):
        Xn, rows, y = _fold_data(k)
        data[k] = (Xn, rows, y)
        out[k] = FR.FoldModel(_recipe(fam, L, 16), len(rows), Xn.shape[1], TCFG, HZ, Path(tmp) / f"fold{k}",
                              dict(sig, fold=k), "sync_foreach", "cpu", log=lambda *_: None)
    return out, data


def _data_of(data, L=8, scripted=None):
    def data_of(k):
        d = TR.TrainData(*data[k], "cpu")
        if scripted is not None:
            it = scripted[k]
            return d, lambda model: {"J": next(it)}
        return d, _val_ce(d, L)
    return data_of


# 1 -------------------------------------------------------------------------------------------- common stopping rule
def test_common_stopping_uses_all_folds_of_the_same_epoch():
    # per-fold best epochs differ (1, 3, 5); mean of best-epoch NUMBERS would be 3, median 3: not the rule
    curves = [[0.50, 0.60, 0.70, 0.80, 0.40, 0.9],
              [0.70, 0.65, 0.55, 0.60, 0.62, 0.9],
              [0.80, 0.75, 0.74, 0.73, 0.50, 0.9]]
    cs = FR.common_stopping(curves, patience=3, min_delta=0.0, max_epochs=15)
    means = [float(np.mean([c[e] for c in curves])) for e in range(6)]
    assert cs["means"][:len(cs["means"])] == means[:len(cs["means"])]
    best = int(np.argmin(means[:cs["epochs_common"]])) + 1
    assert cs["best_epoch"] == best and cs["best"] == means[best - 1]
    # a fold with fewer recorded epochs limits the common epochs (no mean over a shrinking group)
    cs2 = FR.common_stopping([c[:4] for c in curves[:2]] + [curves[2][:2]], 3, 0.0, 15)
    assert cs2["epochs_common"] == 2 and len(cs2["means"]) == 2 and not cs2["stopped"]
    # ties keep the earlier epoch; cap stops
    cs3 = FR.common_stopping([[0.5, 0.5, 0.5, 0.5]], 3, 0.0, 15)
    assert cs3["best_epoch"] == 1 and cs3["stopped"]
    cs4 = FR.common_stopping([[0.5, 0.4, 0.3]], 5, 0.0, 3)
    assert cs4["stopped"] and "max_epochs" in cs4["stop_reason"] and cs4["best_epoch"] == 3


def test_f4_h120_stage1_curves_select_one_epoch_at_full_precision():
    root = FR.C.ROOT / "data/results/students/expanding/compare/stage1_20261112"
    if not (root / "fold0" / "GRU__W16__L" / "train.json").exists():
        pytest.skip("stage-1 results not present")
    curves = [[ep["validation"]["J"] for ep in json.loads((root / f"fold{k}" / "GRU__W16__L" / "train.json")
                                                           .read_text())["epochs"]] for k in range(9)]
    cs = FR.common_stopping(curves, 3, 0.0, 15)
    assert cs["epochs_common"] == 4 and cs["stopped"] and cs["best_epoch"] == 1
    assert abs(cs["best"] - 0.7738385722077594) < 1e-12
    assert abs(np.mean([min(c) for c in curves]) - 0.7724665316649278) < 1e-12   # per-fold best: other statistic


# 2 -------------------------------------------------------------------------------------------- local deterioration
def test_a_fold_that_gets_worse_keeps_training_until_the_common_decision(tmp_path):
    fms, data = _fms(tmp_path)
    scripted = {0: iter([0.5, 0.9, 0.95, 0.99, 1.0, 1.0]),          # fold 0 worse after epoch 1
                1: iter([0.9, 0.7, 0.6, 0.65, 0.7, 0.8]),
                2: iter([0.9, 0.8, 0.7, 0.75, 0.8, 0.85])}
    cs = FR.common_loop(fms, _data_of(data, scripted=scripted), 3, 0.0, HZ["max_epochs"])
    eps = [fms[k].epochs_done for k in range(3)]
    assert eps == [cs["epochs_common"]] * 3                           # every fold trained the same epochs
    assert cs["epochs_common"] == 6 and cs["best_epoch"] == 3          # means .767 .8 .75 .797 .833 .883


# 3 -------------------------------------------------------------------------------------------- RNG / state / resume
def test_interleaved_fold_models_equal_separate_sequential_fits(tmp_path):
    """Two fold models advanced alternately (other models consume the global RNG in between) == each trained alone
    by es.fit_es (dropout RNG, permutation, optimizer, LR schedule)."""
    fms, data = _fms(tmp_path / "inter", n_folds=2)
    for e in range(3):
        for k in (0, 1):
            d = TR.TrainData(*data[k], "cpu")
            fms[k].epoch(d, _val_ce(d, 8))
            torch.rand(777)                                           # foreign RNG use between folds
    for k in (0, 1):
        d = TR.TrainData(*data[k], "cpu")
        # fit_es runs to its horizon; compare the first 3 epochs through its last.pt after 3 epochs
        _, rec = _fit_es_epochs(tmp_path / f"seq{k}", d, k, 3)
        assert [ep["validation"]["J"] for ep in rec["epochs"]] == [ep["validation"]["J"] for ep in fms[k].rec["epochs"]]
        sd = torch.load(tmp_path / f"seq{k}" / "last.pt", weights_only=False)["model"]
        assert all(torch.equal(sd[n], fms[k].model.state_dict()[n]) for n in sd)


def _fit_es_epochs(out, d, k, E):
    """es.fit_es interrupted after E epochs (progress hook), i.e. its state after epoch E on the same horizon."""
    class Stop(Exception):
        pass

    def prog(rec, s):
        if rec["epochs_done"] == E:
            raise Stop
    try:
        ES.fit_es(_recipe("TCN", 8, 16), d, TCFG, dict(HZ, patience=99), out, dict(SIG, fold=k), _val_ce(d, 8),
                  step_mode="sync_foreach", log=lambda *_: None, progress=prog)
    except Stop:
        pass
    ck = torch.load(Path(out) / "last.pt", weights_only=False)
    return ck["model"], ck["rec"]


def test_resume_mid_epoch_restores_fold_states_and_common_stopping(tmp_path):
    fms_u, data = _fms(tmp_path / "u")
    cs_u = FR.common_loop(fms_u, _data_of(data), 3, 0.0, HZ["max_epochs"])
    fms_r, _ = _fms(tmp_path / "r")
    calls = {"n": 0}
    base = _data_of(data)

    def breaking(k):
        calls["n"] += 1
        if calls["n"] == 5:                                          # inside common epoch 2 (after fold 0 of it)
            raise KeyboardInterrupt
        return base(k)
    with pytest.raises(KeyboardInterrupt):
        FR.common_loop(fms_r, breaking, 3, 0.0, HZ["max_epochs"])
    assert [fms_r[k].epochs_done for k in range(3)] == [2, 1, 1]
    fms_r2, _ = _fms(tmp_path / "r")                                  # a new process: everything from last.pt
    assert [fms_r2[k].epochs_done for k in range(3)] == [2, 1, 1]
    cs_r = FR.common_loop(fms_r2, _data_of(data), 3, 0.0, HZ["max_epochs"])
    assert cs_r["means"] == cs_u["means"] and cs_r["best_epoch"] == cs_u["best_epoch"] and cs_r["wait"] == cs_u["wait"]
    for k in range(3):
        a, b = fms_u[k].model.state_dict(), fms_r2[k].model.state_dict()
        assert all(torch.equal(a[n], b[n]) for n in a)


def test_resume_refuses_a_checkpoint_of_another_signature(tmp_path):
    fms, data = _fms(tmp_path, n_folds=1)
    d = TR.TrainData(*data[0], "cpu")
    fms[0].epoch(d, None)
    with pytest.raises(RuntimeError):
        FR.FoldModel(_recipe("TCN", 8, 16), len(data[0][1]), 5, TCFG, HZ, tmp_path / "fold0",
                     dict(SIG, fold=0, rows_labels_sha="other"), "sync_foreach", "cpu")


# 4 -------------------------------------------------------------------------------------------- stage-1 reuse gate
class _FI:
    def __init__(self, k, sig):
        self.fold, self.signature = {"fold": k}, sig


def _fake_stage1(root: Path, curves, sigs, tcfg, es, rcp, step_mode="device_fused", complete=True):
    for k, (c, s) in enumerate(zip(curves, sigs)):
        d = root / f"fold{k}" / "GRU__W16__L"
        d.mkdir(parents=True, exist_ok=True)
        (root / f"fold{k}" / "inputs.json").write_text(json.dumps({"signature": s}))
        rec = {"complete": complete, "recipe": rcp, "signature": ES.fit_signature(rcp, s, tcfg, es, step_mode),
               "steps_per_epoch": 10, "max_steps": 10 * es["max_epochs"],
               "epochs": [{"epoch": e + 1, "validation": {"J": j}} for e, j in enumerate(c)]}
        (d / "train.json").write_text(json.dumps(rec))


def test_stage1_reuse_only_with_full_compatibility(tmp_path):
    cfg = FR.load_config()
    ecfg = FR.exp_config(cfg)
    rcp = FR.recipe(cfg, ecfg)
    es = FR.es_horizon(cfg)
    sigs = [{"fold": k, "features_sha": f"x{k}", "rows_labels_sha": f"y{k}"} for k in range(9)]
    curves = [[0.77 + 0.001 * k, 0.78, 0.785, 0.79, 0.70][:4 + (k < 2)] for k in range(9)]
    cfg2 = copy.deepcopy(cfg)
    cfg2["calibration"]["reuse"]["f4_h120"]["source"] = str(tmp_path / "s")
    _fake_stage1(tmp_path / "s", curves, sigs, ecfg["training"], es, rcp)
    fis = [_FI(k, sigs[k]) for k in range(9)]
    ok = FR.stage1_reuse(cfg2, ecfg, "f4_h120", fis, rcp, es)
    assert ok["ok"] and ok["stopping"]["best_epoch"] == 1 and ok["stopping"]["epochs_common"] == 4
    # the later epoch recorded by only two folds (0.70) is not part of the mean
    assert all(len(m) for m in [ok["stopping"]["means"]]) and len(ok["stopping"]["means"]) == 4
    # another fold input signature (data / labels / preprocessing) -> refused
    bad = [dict(s) for s in sigs]
    bad[3]["rows_labels_sha"] = "changed"
    assert not FR.stage1_reuse(cfg2, ecfg, "f4_h120", [_FI(k, bad[k]) for k in range(9)], rcp, es)["ok"]
    # another stopping horizon / step mode -> refused
    _fake_stage1(tmp_path / "s2", curves, sigs, ecfg["training"], dict(es, max_epochs=12), rcp)
    cfg2["calibration"]["reuse"]["f4_h120"]["source"] = str(tmp_path / "s2")
    assert not FR.stage1_reuse(cfg2, ecfg, "f4_h120", fis, rcp, es)["ok"]
    _fake_stage1(tmp_path / "s3", curves, sigs, ecfg["training"], es, rcp, step_mode="sync_foreach")
    cfg2["calibration"]["reuse"]["f4_h120"]["source"] = str(tmp_path / "s3")
    assert not FR.stage1_reuse(cfg2, ecfg, "f4_h120", fis, rcp, es)["ok"]
    # curves too short for the common rule to stop -> refused (would need new epochs)
    _fake_stage1(tmp_path / "s4", [c[:2] for c in curves], sigs, ecfg["training"], es, rcp)
    cfg2["calibration"]["reuse"]["f4_h120"]["source"] = str(tmp_path / "s4")
    assert not FR.stage1_reuse(cfg2, ecfg, "f4_h120", fis, rcp, es)["ok"]
    # an Oracle without a configured source is never reused
    assert not FR.stage1_reuse(cfg2, ecfg, "f8_h0", fis, rcp, es)["ok"]


# 5 -------------------------------------------------------------------------------------------- final fit
def test_final_fit_keeps_the_15_epoch_horizon_and_stops_after_the_selected_epochs(tmp_path):
    Xn, rows, y = _fold_data(0)
    hz15 = dict(HZ, max_epochs=15)
    fm = FR.FoldModel(_recipe("TCN", 8, 16), len(rows), Xn.shape[1], TCFG, hz15, tmp_path / "final", SIG,
                      "sync_foreach", "cpu")
    assert fm.epochs_done == 0                                       # new weights (no fold checkpoint in this dir)
    d = TR.TrainData(Xn, rows, y, "cpu")
    fm.epoch(d, None)
    spe = fm.spe
    assert fm.rec["max_steps"] == 15 * spe and fm.rec["step"] == spe
    lr15 = TR.lr_at(spe - 1, 15 * spe, fm.warm, TCFG["optimizer"]["lr"], TCFG["lr_min"])
    lr1 = TR.lr_at(spe - 1, spe, int(np.ceil(0.05 * spe)), TCFG["optimizer"]["lr"], TCFG["lr_min"])
    assert fm.rec["epochs"][-1]["lr_last"] == lr15 and lr15 != lr1     # not the compressed 1-epoch schedule
    assert fm.warm == int(np.ceil(0.05 * 15 * spe))
    # the selected count is a hard stop: the horizon is never exceeded
    fm2 = FR.FoldModel(_recipe("TCN", 8, 16), len(rows), Xn.shape[1], TCFG, dict(HZ, max_epochs=1),
                       tmp_path / "f2", SIG, "sync_foreach", "cpu")
    fm2.epoch(d, None)
    with pytest.raises(RuntimeError):
        fm2.epoch(d, None)


def test_final_fit_ignores_rows_after_the_development_and_teacher_metadata(tmp_path):
    """Rows appended after the development (a 'holdout') and the teacher metadata of the signature change neither the
    preprocessing nor the samples, RNG, loss or weights."""
    X, rows, y = _data(n=400, F=5)
    pp = PP.fit(X, rows)
    Xh = np.vstack([X, np.random.default_rng(9).normal(50, 9, size=(120, 5))])
    pp_h = PP.fit(Xh, rows)
    assert PP.sha(pp) == PP.sha(pp_h)
    outs = []
    for i, (XX, meta) in enumerate(((X, {"K": 1986, "h_eff": 120, "oracle": "f4_h120"}),
                                    (Xh, {"K": None, "h_eff": 1, "oracle": "funl_h0"}))):
        Xn = PP.apply(XX, pp)
        fm = FR.FoldModel(_recipe("GRU", 8, 16), len(rows), 5, TCFG, HZ, tmp_path / f"m{i}",
                          dict(SIG, train_reference=meta), "sync_foreach", "cpu")
        d = TR.TrainData(Xn, rows, y, "cpu")
        for _ in range(2):
            fm.epoch(d, None)
        outs.append((fm.model.state_dict(), [c["loss"] for c in fm.rec["curve"]]))
    a, b = outs
    assert all(torch.equal(a[0][k], b[0][k]) for k in a[0]) and a[1] == b[1]


def test_recipe_is_gru_w16_width_456_two_layers_for_every_feature_count():
    cfg = FR.load_config()
    rcp = FR.recipe(cfg, FR.exp_config(cfg))
    assert (rcp["family"], rcp["L"], rcp["width"]) == ("GRU", 16, 456)
    assert N.count("GRU", 16, 456, 57) == 2031179
    m = N.MarketStudent("GRU", 16, 456, 87)
    assert m.enc is not None and m.width == 456 and N.n_params(m) == N.count("GRU", 16, 456, 87)
    with pytest.raises(TypeError):
        m(torch.zeros(2, 16, 87), torch.zeros(2, 3))


def test_each_oracle_uses_its_own_feature_set_and_labels():
    cfg = FR.load_config()
    ecfg = FR.exp_config(cfg)
    reg = FR.registry(cfg)
    assert len(reg) == 25 and sum(r["role"] == FR.CONTROL_ROLE for r in reg.values()) == 1
    assert reg["f0_h0"]["role"] == FR.CONTROL_ROLE
    specs = {o: r["features_spec"] for o, r in reg.items()}
    assert len(set(specs.values())) == 25
    for o in ("f8_h0", "funl_h5"):
        oc = FR.oracle_cfg(ecfg, o)
        assert oc["features"]["feature_set"] == o and oc["labels"]["oracle"] == o
        assert ecfg["features"]["feature_set"] == "f4_h120"                     # the base config is untouched


# 6 / 7 ---------------------------------------------------------------------------------------- phase A / B boundary
def test_phase_A_has_no_holdout_path():
    src = inspect.getsource(FR)
    for bad in ("eval_grid", "market_matrices", "Grids(", "IN.Features", "inputs import Features", "load_base(",
                "ref_eval_", "reference_side(grids"):
        assert bad not in src, bad
    # only the plan reads the existence / K of the holdout reference files (metadata, never loaded as labels)
    for name, obj in inspect.getmembers(FR, inspect.isfunction):
        if obj.__module__ == FR.__name__ and name not in ("build_plan", "plan_markdown"):
            body = inspect.getsource(obj)
            assert '["holdout"]' not in body and "holdout_reference" not in body, name
    for name, obj in inspect.getmembers(FR, inspect.isfunction):
        if obj.__module__ == FR.__name__ and name != "main":
            assert "family_eval" not in inspect.getsource(obj), name
    # teacher quantities are read only by the teacher-side functions
    teacher = {"teacher_meta", "_K", "_reused_reference", "dev_reference", "fold_refs", "build_plan", "control_check",
               "registry"}
    for name, obj in inspect.getmembers(FR, inspect.isfunction):
        if obj.__module__ == FR.__name__ and name not in teacher:
            body = inspect.getsource(obj)
            assert '["f"]' not in body and '["h_min"]' not in body, name


def test_phase_B_refuses_without_a_frozen_manifest(tmp_path, monkeypatch):
    cfg = copy.deepcopy(FR.load_config())
    cfg["run"]["root"] = str(tmp_path)
    with pytest.raises(SystemExit):
        FE.run_evaluate(cfg, 1)


def test_frozen_manifest_detects_a_changed_model(tmp_path):
    cfg = copy.deepcopy(FR.load_config())
    cfg["run"]["root"] = str(tmp_path)
    rd = FR.run_dir(cfg)
    f = rd / "model.pt"
    f.write_bytes(b"a")
    for name in ("pp.npz", "final.json", "cal.json"):
        (rd / name).write_bytes(b"b")
    man = {"models": [{"oracle": "x", "role": "ORACLE",
                       "model": {"file": str(f), "sha256": FR.C.sha(f)},
                       "preprocessing": {"file": str(rd / "pp.npz"), "sha256": FR.C.sha(rd / "pp.npz")},
                       "final": str(rd / "final.json"), "final_sha256": FR.C.sha(rd / "final.json"),
                       "calibration": {"file": str(rd / "cal.json"), "sha256": FR.C.sha(rd / "cal.json")}}]}
    (rd / "frozen_manifest.json").write_text(json.dumps(man))
    assert FE.check_manifest(cfg)["models"][0]["oracle"] == "x"
    f.write_bytes(b"changed")
    with pytest.raises(RuntimeError):
        FE.check_manifest(cfg)


# 9 -------------------------------------------------------------------------------------------- prediction sha / executor
def test_prediction_sha_survives_write_read_and_executor_takes_no_oracle_constraint(tmp_path):
    rows = np.arange(0, 50, dtype=np.int64)
    sc = np.random.default_rng(1).normal(size=(50, 3)).astype(np.float32)
    from trilevel_v1.students.market_only.predict import pred_sha, target_sides
    sides = target_sides(sc)
    info = FE.write_prediction(tmp_path / "p.parquet", rows, np.arange(29_000_000, 29_000_050), sc, sides)
    r2, s2, d2 = FE.read_prediction(tmp_path / "p.parquet")
    assert pred_sha(r2, s2, d2) == info["sha256"] and np.array_equal(d2, sides)
    for fn in (EV.execute, EV.evaluate_prediction, FE.evaluate_one, FE.write_prediction, FR.FoldModel.__init__,
               FR.FoldModel.epoch, FR.common_loop):
        params = set(inspect.signature(fn).parameters)
        assert not (params & (FORBIDDEN_ARGS - {"f"})), (fn.__qualname__, params & FORBIDDEN_ARGS)
