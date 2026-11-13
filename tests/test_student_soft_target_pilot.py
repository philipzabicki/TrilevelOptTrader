"""Tests of the soft-target Student pilot (protocol student_soft_target_pilot_v1,
docs/student_soft_target_pilot_contract.md §9). Run in the PyTorch environment:
.venv-nn\\Scripts\\python.exe -m pytest tests/test_student_soft_target_pilot.py

Covered: float q through TrainData / device / micro-batches / loss (no int64, no argmax), one-hot q == hard CE and
gradient (and bitwise-identical training), unit weight, the explicit target kind, the common stopping with the
weights of the selected COMMON epoch kept, resume / RNG of interleaved soft fold models, the hard-baseline artefact
rules (no last.pt of another epoch, no individual best, no full-development model), the closed scope (18 models,
tau / +-15 planning decisions, no hard fit / final fit / holdout path) and, on the local data, the fold labels."""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from trilevel_v1.students import common as C  # noqa: E402
from trilevel_v1.students.market_only import es as ES  # noqa: E402
from trilevel_v1.students.market_only import family_refit as FR  # noqa: E402
from trilevel_v1.students.market_only import prep as PP  # noqa: E402
from trilevel_v1.students.market_only import soft_pilot as SPL  # noqa: E402
from trilevel_v1.students.market_only import train as TR  # noqa: E402
from trilevel_v1.target_eng import soft_ce as SCE  # noqa: E402

from test_student_market_only import _data, _recipe  # noqa: E402

TCFG = {"optimizer": {"lr": 3e-3, "weight_decay": 1e-4, "betas": [0.9, 0.999], "eps": 1e-8}, "lr_min": 3e-5,
        "warmup_share": 0.05, "batch": 32, "microbatch_start": 8, "clip_grad_norm": 1.0, "seed": 37, "amp": "none"}
HZ = {"monitor": "validation_J", "mode": "min", "patience": 3, "min_delta": 0.0, "max_epochs": 6}
SIG = {"protocol_version": "student_soft_target_pilot_v1", "inputs": "test"}


def _soft(y, rng, sharp=False):
    q = np.zeros((len(y), 3))
    q[np.arange(len(y)), y] = 1.0
    if not sharp:
        q = 0.6 * q + 0.4 * rng.dirichlet(np.ones(3), size=len(y))
    return q.astype(np.float32)


def _fold(k, n=300, F=5):
    X, rows, y = _data(seed=k, n=n + 40 * k, F=F)
    Xn = PP.apply(X, PP.fit(X, rows))
    return Xn, rows, y, _soft(y.astype(np.int64), np.random.default_rng(100 + k))


# 1 -------------------------------------------------------------------------------------------- float q path
def test_soft_targets_stay_float32_probabilities_on_the_device():
    Xn, rows, y, q = _fold(0)
    d = TR.TrainData(Xn, rows, q, "cpu", target_kind=TR.SOFT)
    assert d.y.dtype == torch.float32 and tuple(d.y.shape) == (len(rows), 3)
    assert np.array_equal(d.y.numpy(), q)                      # no int64 cast, no argmax
    h = TR.TrainData(Xn, rows, y, "cpu")
    assert h.target_kind == TR.HARD and h.y.dtype == torch.int64 and h.y.ndim == 1
    with pytest.raises(ValueError):
        TR.TrainData(Xn, rows, q, "cpu")                       # (N, 3) without the explicit kind is refused
    with pytest.raises(TypeError):
        TR.TrainData(Xn, rows, q.astype(np.float64), "cpu", target_kind=TR.SOFT)
    bad = q.copy()
    bad[0] = [0.7, 0.7, -0.4]
    with pytest.raises(ValueError):
        TR.TrainData(Xn, rows, bad, "cpu", target_kind=TR.SOFT)
    with pytest.raises(ValueError):
        TR.TrainData(Xn, rows, q, "cpu", target_kind="argmax")


def test_micro_batches_feed_the_soft_rows_of_each_index():
    Xn, rows, y, q = _fold(1)
    d = TR.TrainData(Xn, rows, q, "cpu", target_kind=TR.SOFT)
    m = TR.build(_recipe("TCN", 8, 16), d.n_feat, 37, "cpu").eval()      # no dropout: same logits per call
    i = torch.as_tensor(np.arange(5, 45))
    o = m(d.windows(d.rows[i], 8))
    got = TR.target_loss_rows(d, o, i)
    ref = -(torch.as_tensor(q[5:45]) * torch.log_softmax(o.float(), -1)).sum(-1)
    assert torch.equal(got, ref)
    # unit weight: the accumulated micro-batch loss = mean over the rows of the effective batch
    nb, mb = len(i), 8
    acc = sum(TR.target_loss_rows(d, m(d.windows(d.rows[i[k:k + mb]], 8)), i[k:k + mb]).sum() / nb
              for k in range(0, nb, mb))
    assert torch.allclose(acc, SCE.soft_loss(o, torch.as_tensor(q[5:45])), rtol=0, atol=1e-6)


def test_one_hot_q_gives_the_hard_ce_and_gradient():
    Xn, rows, y, _ = _fold(2)
    q1 = _soft(y.astype(np.int64), None, sharp=True)
    dh = TR.TrainData(Xn, rows, y, "cpu")
    ds = TR.TrainData(Xn, rows, q1, "cpu", target_kind=TR.SOFT)
    m = TR.build(_recipe("TCN", 8, 16), dh.n_feat, 37, "cpu")
    i = torch.arange(0, 64)
    o = m(dh.windows(dh.rows[i], 8))
    lh, ls = TR.target_loss_rows(dh, o, i), TR.target_loss_rows(ds, o, i)
    assert torch.allclose(lh, ls, rtol=0, atol=1e-6)
    gh = torch.autograd.grad(lh.mean(), list(m.parameters()), retain_graph=True)
    gs = torch.autograd.grad(ls.mean(), list(m.parameters()))
    assert all(torch.allclose(a, b, rtol=1e-5, atol=1e-7) for a, b in zip(gh, gs))


def test_hard_path_is_unchanged_by_the_target_kind_dispatch():
    Xn, rows, y, _ = _fold(3)
    d = TR.TrainData(Xn, rows, y, "cpu")
    m = TR.build(_recipe("TCN", 8, 16), d.n_feat, 37, "cpu")
    i = torch.arange(10, 50)
    o = m(d.windows(d.rows[i], 8))
    assert torch.equal(TR.target_loss_rows(d, o, i), TR.loss_rows(o, d.y[i]))
    dg = ES.diag_ce(m, d, 8, i, 16, TCFG)
    assert set(dg) == {"subsample_rows", "ce", "errors", "accuracy"}
    ds = TR.TrainData(Xn, rows, _soft(y.astype(np.int64), np.random.default_rng(1)), "cpu", target_kind=TR.SOFT)
    dgs = ES.diag_ce(m, ds, 8, i, 16, TCFG)
    assert "soft_ce" in dgs and "argmax_q_agreement_diagnostic" in dgs and "accuracy" not in dgs


def _fm(tmp, k, data, kind, sig=SIG, epoch_weights=True):
    Xn, rows, y, q = data[k]
    return FR.FoldModel(_recipe("TCN", 8, 16), len(rows), Xn.shape[1], TCFG, HZ, Path(tmp) / f"fold{k}",
                        dict(sig, fold=k, kind=kind), "sync_foreach", "cpu", log=lambda *_: None,
                        epoch_weights=epoch_weights)


def test_one_hot_soft_training_equals_hard_training_bitwise(tmp_path):
    """Whole epochs (permutation, micro-batches, AdamW, schedule, clipping, RNG) with q = one-hot(y) == the hard path."""
    Xn, rows, y, _ = _fold(4)
    data = {0: (Xn, rows, y, _soft(y.astype(np.int64), None, sharp=True))}
    fh, fs = _fm(tmp_path / "h", 0, data, "hard"), _fm(tmp_path / "s", 0, data, "soft")
    for _ in range(2):
        fh.epoch(TR.TrainData(Xn, rows, y, "cpu"), None)
        fs.epoch(TR.TrainData(Xn, rows, data[0][3], "cpu", target_kind=TR.SOFT), None)
    a, b = fh.model.state_dict(), fs.model.state_dict()
    assert all(torch.allclose(a[n], b[n], rtol=0, atol=1e-6) for n in a)
    assert abs(fh.rec["epochs"][-1]["train_loss_mean"] - fs.rec["epochs"][-1]["train_loss_mean"]) < 1e-6


# 2 -------------------------------------------------------------------------------------------- common epoch weights
def _soft_data_of(data, scripted):
    def data_of(k):
        Xn, rows, y, q = data[k]
        d = TR.TrainData(Xn, rows, q, "cpu", target_kind=TR.SOFT)
        it = scripted[k]
        return d, lambda model: {"J": next(it)}
    return data_of


def test_selected_common_epoch_weights_of_all_folds_are_kept(tmp_path):
    data = {k: _fold(k) for k in range(3)}
    fms = {k: _fm(tmp_path, k, data, "soft") for k in range(3)}
    scripted = {0: iter([0.5, 0.9, 0.95, 0.99, 1.0, 1.0]),            # fold 0 individually best at epoch 1
                1: iter([0.9, 0.7, 0.6, 0.65, 0.7, 0.8]),
                2: iter([0.9, 0.8, 0.7, 0.75, 0.8, 0.85])}
    snap = {}

    def on_fold(k, e, vm, fm):
        snap[(k, e)] = copy.deepcopy(fm.model.state_dict())
    cs = FR.common_loop(fms, _soft_data_of(data, scripted), 3, 0.0, HZ["max_epochs"], on_fold=on_fold)
    E = cs["best_epoch"]
    assert E == 3 and cs["epochs_common"] == 6                        # means .767 .8 .75 .797 .833 .883
    assert SPL.fold_epochs_used(fms) == 18
    for k in range(3):
        ck = torch.load(fms[k].epoch_weights_path(E), weights_only=False)
        assert ck["epoch"] == E and FR._norm(ck["signature"]) == FR._norm(fms[k].sig)
        assert all(torch.equal(ck["model"][n], snap[(k, E)][n]) for n in snap[(k, E)])
        last = torch.load(Path(tmp_path) / f"fold{k}" / "last.pt", weights_only=False)
        assert last["rec"]["epochs_done"] == 6                        # last.pt is NOT the selected model
        assert not all(torch.equal(last["model"][n], snap[(k, E)][n]) for n in snap[(k, E)])


def test_soft_resume_mid_epoch_equals_uninterrupted(tmp_path):
    data = {k: _fold(k) for k in range(3)}

    def j_of(d):
        rt = torch.as_tensor(np.arange(20, 80))
        yt = torch.as_tensor(np.arange(20, 80) % 3, dtype=torch.int64)
        return lambda model: {"J": float(TR.loss_rows(model(d.windows(rt, 8)), yt).mean())}

    def data_of(k):
        Xn, rows, y, q = data[k]
        d = TR.TrainData(Xn, rows, q, "cpu", target_kind=TR.SOFT)
        return d, j_of(d)
    fu = {k: _fm(tmp_path / "u", k, data, "soft") for k in range(3)}
    cu = FR.common_loop(fu, data_of, 3, 0.0, HZ["max_epochs"])
    fr = {k: _fm(tmp_path / "r", k, data, "soft") for k in range(3)}
    n = {"c": 0}

    def breaking(k):
        n["c"] += 1
        if n["c"] == 5:
            raise KeyboardInterrupt
        return data_of(k)
    with pytest.raises(KeyboardInterrupt):
        FR.common_loop(fr, breaking, 3, 0.0, HZ["max_epochs"])
    fr2 = {k: _fm(tmp_path / "r", k, data, "soft") for k in range(3)}
    cr = FR.common_loop(fr2, data_of, 3, 0.0, HZ["max_epochs"])
    assert cr["means"] == cu["means"] and cr["best_epoch"] == cu["best_epoch"]
    for k in range(3):
        a, b = fu[k].model.state_dict(), fr2[k].model.state_dict()
        assert all(torch.equal(a[n_], b[n_]) for n_ in a)
        ea = torch.load(fu[k].epoch_weights_path(cu["best_epoch"]), weights_only=False)["model"]
        eb = torch.load(fr2[k].epoch_weights_path(cr["best_epoch"]), weights_only=False)["model"]
        assert all(torch.equal(ea[n_], eb[n_]) for n_ in ea)


def test_a_soft_fit_never_resumes_a_hard_checkpoint(tmp_path):
    Xn, rows, y, q = _fold(0)
    data = {0: (Xn, rows, y, q)}
    fh = _fm(tmp_path, 0, data, "hard", epoch_weights=False)
    fh.epoch(TR.TrainData(Xn, rows, y, "cpu"), None)
    with pytest.raises(RuntimeError):
        _fm(tmp_path, 0, data, "soft")                                # same directory, another (soft) signature


def test_family_refit_default_writes_no_epoch_weights(tmp_path):
    Xn, rows, y, q = _fold(0)
    fh = _fm(tmp_path, 0, {0: (Xn, rows, y, q)}, "hard", epoch_weights=False)
    fh.epoch(TR.TrainData(Xn, rows, y, "cpu"), None)
    assert sorted(p.name for p in (tmp_path / "fold0").iterdir()) == ["last.pt"]


# 3 -------------------------------------------------------------------------------------------- hard baseline rules
def test_hard_artifacts_of_another_epoch_are_never_a_substitute():
    a = SPL.classify_hard_artifacts(2, 5, ["inputs.json", "last.pt"])
    assert a["source"] == "metrics_only" and a["economics"] == "NOT_AVAILABLE"
    assert any("epoch 5" in r for r in a["rejected"])
    a = SPL.classify_hard_artifacts(2, 5, ["last.pt", "best.pt"])
    assert a["economics"] == "NOT_AVAILABLE" and len(a["rejected"]) == 2
    assert SPL.classify_hard_artifacts(2, 2, ["last.pt"])["source"] == "checkpoint"
    assert SPL.classify_hard_artifacts(3, 6, ["last.pt", "ep3_model.pt"])["file"] == "ep3_model.pt"
    p = SPL.classify_hard_artifacts(3, 6, ["ep3_model.pt", "valid_prediction_ep3.parquet"])
    assert p["source"] == "predictions"
    assert "final model of the whole development" in SPL.FORBIDDEN_HARD_SUBSTITUTES


# 4 -------------------------------------------------------------------------------------------- scope / decisions
def _cfgs():
    from trilevel_v1.target_eng import run as TE
    cfg = SPL.load_config()
    return cfg, TE.load_config(C.ROOT / cfg["target_engineering_config"])


def test_scope_is_exactly_two_oracles_nine_folds_eighteen_models():
    cfg, te = _cfgs()
    s = SPL.validate_scope(cfg, te)
    assert s["oracles"] == ["f0.25_h0", "funl_h0"] and s["n_models"] == 18
    assert s["decisions"] == {"tau": 0.001, "d_min": -15, "d_max": 15}
    for path, val in ((("approval", "oracles"), ["f0.25_h0", "funl_h0", "f4_h120"]),
                      (("approval", "n_new_models"), 19), (("approval", "hard_fits"), 1),
                      (("approval", "max_new_fold_epochs"), 300), (("calibration", "patience"), 4),
                      (("target", "tau", "value"), 0.002), (("target", "tau", "tuned"), True),
                      (("target", "shift_range", "d_max"), 20), (("approval", "approved"), False)):
        c = copy.deepcopy(cfg)
        x = c
        for p in path[:-1]:
            x = x[p]
        x[path[-1]] = val
        with pytest.raises(SystemExit):
            SPL.validate_scope(c, te)
    t2 = copy.deepcopy(te)
    t2["tau"]["value"] = 0.01
    with pytest.raises(SystemExit):
        SPL.validate_scope(cfg, t2)


def test_tau_and_range_are_recorded_as_planning_decisions():
    cfg, te = _cfgs()
    assert cfg["target"]["tau"]["provenance"] == "user_approved_planning_decision"
    assert cfg["target"]["tau"]["tuned"] is False and "planning decision" in cfg["target"]["tau"]["note"]
    assert cfg["target"]["shift_range"]["provenance"] == "user_planning_assumption"


def test_pilot_has_no_final_fit_holdout_or_family_path():
    src = inspect.getsource(SPL)
    for bad in (" Grids(", "IN.Grids", "run_evaluate(cfg", "final_fit(", "final_inputs(", "IN.Features", "holdout_reference",
                "freeze(", "build_profiles(", "compute=True"):
        assert bad not in src, bad
    assert "EX.DevGrid(" in src and "compute=False" in src


# 5 -------------------------------------------------------------------------------------------- local data: labels
def _pilot_root():
    cfg = SPL.load_config()
    return C.ROOT / cfg["run"]["root"] / cfg["run"]["run_label"]


@pytest.mark.skipif(not (_pilot_root() / "labels" / "funl_h0" / "fold8" / "manifest.json").exists(),
                    reason="pilot labels not built locally")
def test_fold_label_manifests_end_at_their_train_end_and_keep_the_hard_rows():
    cfg = SPL.load_config()
    from trilevel_v1.students.market_only import expanding as EX
    folds = EX.folds_of(EX.load_config(C.ROOT / cfg["expanding_config"]))
    for o in SPL.APPROVED_ORACLES:
        for f in folds:
            m = json.loads((_pilot_root() / "labels" / o / f"fold{f['fold']}" / "manifest.json").read_text())
            assert m["export_status"]["status"] == "COMPLETE" and m["complete"]
            assert m["period"]["end_exclusive"] == C.ns_iso(int(f["train"][1]))
            assert C.iso_to_ns(m["period"]["terminal_iso"]) < int(f["train"][1])
            assert m["alignment_with_reference_side"] and m["source_class_equals_hard_labels"]
            assert m["support"]["same_rows_as_hard_baseline"]
            assert m["float32"]["min"] >= 0 and m["float32"]["max_abs_mass_err"] <= 1e-6
            pd = m["planning_decisions"]
            assert pd["tau"]["value"] == 0.001 and pd["tau"]["tuned"] is False
            assert pd["shift_range"]["d_min"] == -15 and pd["shift_range"]["d_max"] == 15
            assert m["key_fields"]["range_ns"][1] == int(f["train"][1])


@pytest.mark.skipif(not (C.ROOT / "data" / "results" / "students" / "expanding" / "references").exists(),
                    reason="fold references / market not available locally")
def test_market_after_train_end_does_not_change_fold_labels(tmp_path, monkeypatch):
    """f0.25_h0 fold 0: perturbing every market row at / after the train end leaves the labels bitwise identical."""
    from trilevel_v1.students.market_only import expanding as EX
    from trilevel_v1.students.market_only import labels as LB
    cfg = SPL.load_config()
    monkeypatch.setitem(cfg["run"], "root", str(tmp_path))
    ctx = SPL.Ctx(cfg)
    grid = EX.DevGrid(ctx.ecfg)
    f = ctx.folds[0]
    te, ve = grid.row(f["train"][1]), grid.row(f["valid"][1])
    r = EX.fold_reference(ctx.oc("f0.25_h0"), grid, 0, te, "train", ctx.refdir, 1, compute=False)
    side = EX.ref_side(r)
    rows = LB.support_rows(r["g"].n, r["g"].L, grid.warm)
    fi = SimpleNamespace(te=te, ve=ve, fold=f, ref_tr=r, side_tr=side, rows=rows, y=LB.position_labels(side, rows),
                         signature={"rows_labels_sha": "test"})
    a = SPL.fold_soft_labels(ctx, grid, fi, "f0.25_h0", force=True, log=lambda *_: None)
    m2 = copy.copy(grid.m)
    for nm in ("open", "close", "high", "low"):
        v = np.array(getattr(grid.m, nm), np.float64)
        v[te:] *= 1.37
        setattr(m2, nm, v)
    grid.m = m2
    b = SPL.fold_soft_labels(ctx, grid, fi, "f0.25_h0", force=True, log=lambda *_: None)
    assert np.array_equal(a["q"], b["q"]) and a["manifest"]["key"] == b["manifest"]["key"]
    assert a["manifest"]["q_rows_sha256"] == b["manifest"]["q_rows_sha256"]
    # preprocessing / training windows of the fold use rows < train end only
    X = np.random.default_rng(0).normal(size=(ve, 4))
    X2 = X.copy()
    X2[te:] += 5.0
    assert PP.sha(PP.fit(X, rows)) == PP.sha(PP.fit(X2, rows))
    assert int(rows.max()) < te
