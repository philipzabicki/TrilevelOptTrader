"""Stage 2 of the redesigned pipeline: search of the signal-network architecture (configs/netsearch5_v1.json).

User decisions 2026-12-09: the feature set of the richer fit 2 x 10240 on t77 (meta5_leader_fit_v1); objective as in
the meta-study (relative CE drop vs the constant label distribution, mean over Aug / Sep / Oct, same folds, early
stopping weeks and checkpoint rule); families GRU / TCN / TRANSFORMER / MLP; architecture + lr, batch, dropout,
weight decay searched (activations and dropouts per kind of place, TCN kernel 2 / 3 / 5); first grant 200 trials,
30 random then TPE (seed 37).

The source run is only read: its Oracle path, soft labels and selected generator configurations. The assembled
feature matrix of these configurations is written once to <run>/inputs/X.npz (read by every trial; recomputing it
in each worker would give the same bytes) together with the availability rows of the data.

    python -m trilevel_v1.extopt.netsearch5 --plan | --status | --prepare | --parity | --run [--total-evaluations N]
                                          | --worker NAME
--prepare  (GPU env) builds inputs/X.npz;
--parity   (GPU env) trains the stage-1 recipe GRU W16 L through this module and compares it with the source run's
           Student (best checkpoint, early-stopping CE history, validation scores, Y) - must be identical;
--run      (coordinator env with Optuna) proposes / executes / tells trials up to the granted budget; one GPU worker
           process per trial trains the 3 folds.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import common as C

PROTOCOL = "netsearch5_v1"
CONFIG = C.ROOT / "configs" / "netsearch5_v1.json"
MODULE = "trilevel_v1.extopt.netsearch5"
VERSION = "ns5-1.0"


# ------------------------------------------------------------------------------------------------ config / paths
def own() -> dict:
    return C.jread(CONFIG)


def source():
    """(source cfg of the leader fit, study trial record) - read only."""
    from . import leaderfit5 as LF
    o = own()
    LF.use(str(C.ROOT / o["source"]["leader_config"]))
    trial = LF.leader(o["source"]["trial"])
    return LF.config(trial), trial


def run_dir() -> Path:
    d = C.ROOT / "data" / "results" / "trilevel" / PROTOCOL
    d.mkdir(parents=True, exist_ok=True)
    return d


def trial_path(name: str) -> Path:
    return run_dir() / "trials" / name


def spec() -> dict:
    from . import meta5 as M
    o = own()
    nets = Path(__file__).with_name("netsearch_nets.py")
    scfg, trial = source()
    src = C.jread(C.ROOT / "data" / "results" / "trilevel" / "meta5_leader_fit_v1" / trial["name"] / "result.json")
    return {"protocol_version": PROTOCOL, "config_sha": C.sha_file(CONFIG),
            "source": {"leader_config": o["source"]["leader_config"], "trial": trial["name"],
                       "teacher_id": trial["teacher_id"], "params": trial["params"],
                       "source_result_plan": src["plan"] if src else None, "source_Y": src["Y"] if src else None},
            "calendar": M.calendar(scfg), "checkpoints": M.checkpoint_rule(scfg),
            "training_base": C.expanding_config(scfg)["training"], "sampler": o["sampler"], "space": o["space"],
            "code": {"driver": C.sha_file(Path(__file__)), "nets": C.sha_file(nets)}}


def plan_key(sp: dict) -> str:
    return C.sha_obj(sp)


# ------------------------------------------------------------------------------------------------ space
def suggest(t, space: dict) -> dict:
    """Define-by-run sampling of one proposal; parameter names carry the family prefix (conditional space)."""
    def num(name, d):
        if "step" in d:
            return t.suggest_int(name, d["low"], d["high"], step=d["step"])
        if isinstance(d["low"], int) and isinstance(d["high"], int):
            return t.suggest_int(name, d["low"], d["high"], log=bool(d.get("log", False)))
        return t.suggest_float(name, float(d["low"]), float(d["high"]), log=bool(d.get("log", False)))

    def any_(name, d):
        return t.suggest_categorical(name, list(d)) if isinstance(d, list) else num(name, d)
    p = {"family": t.suggest_categorical("family", list(space["family"]))}
    for k, d in space["common"].items():
        p[k] = any_(k, d)
    fam = p["family"]
    for k, d in space[fam].items():
        if isinstance(d, dict) and d.get("only_if") == "layers > 1" and p[f"{fam.lower()}_layers"] <= 1:
            continue
        p[f"{fam.lower()}_{k}"] = any_(f"{fam.lower()}_{k}", {kk: vv for kk, vv in d.items() if kk != "only_if"}
                                       if isinstance(d, dict) else d)
    return p


def arch_of(p: dict) -> tuple[dict, dict]:
    """(architecture of netsearch_nets, training overrides) of one proposal."""
    fam = p["family"]
    pre = fam.lower() + "_"
    a = {"family": fam, "head_act": p["head_act"], "head_dropout": float(p["head_dropout"])}
    a.update({k[len(pre):]: v for k, v in p.items() if k.startswith(pre)})
    tr = {"lr": float(p["lr"]), "batch": int(p["batch"]), "weight_decay": float(p["weight_decay"])}
    return a, tr


def parity_arch(scfg: dict) -> tuple[dict, dict]:
    """The stage-1 recipe GRU W16 L expressed in this module's terms."""
    from . import student as ST
    r = ST.recipe_of(scfg)
    t = C.expanding_config(scfg)["training"]
    if r["family"] != "GRU":
        raise RuntimeError("parity is defined for the GRU recipe")
    from ..students.neural.nets import DROPOUT, GRU_LAYERS
    a = {"family": "GRU", "window": int(r["L"]), "width": int(r["width"]), "layers": GRU_LAYERS,
         "dropout_between": DROPOUT, "dropout_out": 0.0, "head_act": "GELU", "head_dropout": DROPOUT}
    return a, {"lr": float(t["optimizer"]["lr"]), "batch": int(t["batch"]),
               "weight_decay": float(t["optimizer"]["weight_decay"])}


def tcfg_of(base: dict, tr: dict, seed: int | None = None) -> dict:
    t = json.loads(json.dumps(base))
    if seed is not None:
        t["seed"] = int(seed)
    t["optimizer"] = dict(t["optimizer"], lr=tr["lr"], weight_decay=tr["weight_decay"])
    t["batch"] = int(tr["batch"])
    t["microbatch_start"] = int(tr["batch"])
    t["lr_min"] = float(own()["training"]["lr_min_ratio"]) * tr["lr"]
    return t


# ------------------------------------------------------------------------------------------------ inputs (GPU env)
def inputs_path() -> Path:
    return run_dir() / "inputs" / "X.npz"


def prepare():
    """Assemble the selected columns of the source run once (same call as the meta-study Student)."""
    from hlhist.array_cache import write_npz
    from . import features as F, meta5 as M, market5, teacher as T
    scfg, trial = source()
    tid = trial["teacher_id"]
    grid = market5.Grid()
    rt = M.oracle_reference(scfg, grid, M.S.from_record(trial["params"]), compute=False)
    selected = F.load_selected(scfg, tid, M.SLOT)
    labels = T.load_labels(scfg, tid, M.SLOT)
    if not (rt and selected and labels and selected["labels_key"] == labels["manifest"]["key"] and
            labels["manifest"]["source"]["source_sha256"] == rt["source_sha256"]):
        raise RuntimeError("source run: feature selection / labels / Oracle path do not belong together")
    data = M.ExtDev5(scfg)
    rows = int(selected["generation_rows"])
    if rows != labels["q"].shape[0]:
        raise RuntimeError("selection rows differ from the labelled rows")
    X, names, _ = F.assemble(scfg, selected, data.base_names, data.base_x, rows, return_sources=True,
                             market_data=data)
    meta = {"teacher_id": tid, "source_sha256": rt["source_sha256"], "labels_key": labels["manifest"]["key"],
            "feature_set": selected["unit_key"], "names": list(names), "rows": int(X.shape[0])}
    p = inputs_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    if not write_npz(p, {"X": X, "available": np.asarray(data.available[:rows], bool),
                         "available_at": np.asarray(data.available_at[:rows], np.int64)}, log=C.log):
        raise RuntimeError("inputs/X.npz could not be written")
    meta["sha256"] = C.sha_file(p)
    C.jwrite(meta, p.with_suffix(".json"))
    C.log(f"inputs: {X.shape[0]} rows x {X.shape[1]} columns ({len(selected['accepted'])} configurations) -> {C.rel(p)}")
    return meta


def load_inputs():
    from . import meta5 as M, teacher as T
    scfg, trial = source()
    meta = C.jread(inputs_path().with_suffix(".json"))
    if meta is None or C.sha_file(inputs_path()) != meta["sha256"]:
        raise RuntimeError("inputs/X.npz missing or changed: run --prepare")
    labels = T.load_labels(scfg, trial["teacher_id"], M.SLOT)
    if labels["manifest"]["key"] != meta["labels_key"]:
        raise RuntimeError("labels of the source run changed")
    z = np.load(inputs_path())
    data = SimpleNamespace(available=z["available"], available_at=z["available_at"])
    return scfg, trial, z["X"], meta["names"], labels["q"], data, meta


# ------------------------------------------------------------------------------------------------ one fold (GPU)
def train_fold(scfg, grid, data, X, names, q, fold, arch, tr, signature, out: Path, device="cuda", seed=None):
    """meta5.train_fold with the network and the training settings of one proposal: same rows rule, scaler, LR
    schedule over the 15-epoch horizon, dense checkpoints in epoch 1, patience 3 checkpoints on the soft CE of the
    2 early-stopping weeks; the best checkpoint scores the validation month."""
    import torch
    from ..students.market_only import prep
    from ..students.market_only.es import Stepper, make_optimizer, run_pass, run_validation, _sync
    from ..students.market_only.predict import predict_scores
    from ..students.market_only.train import SOFT, TrainData, _atomic_save
    from . import meta5 as M, netsearch_nets as NN
    from .next_student import training_rows
    saved = C.jread(out / "student.json")
    if saved is not None:
        if saved["inputs"] != signature:
            raise RuntimeError(f"{out}: fold result belongs to different inputs")
        return saved
    out.mkdir(parents=True, exist_ok=True)
    rule = M.checkpoint_rule(scfg)
    tcfg = tcfg_of(C.expanding_config(scfg)["training"], tr, seed)
    L, Lw, seed, B = int(q.shape[0]), int(arch["window"]), int(tcfg["seed"]), int(tcfg["batch"])
    e0, v0, v1 = (grid.row(M.ns(fold["es_utc"][0])), grid.row(M.ns(fold["valid_utc"][0])),
                  grid.row(M.ns(fold["valid_utc"][1])))
    rows = training_rows(grid, data, e0, Lw)
    pp = prep.fit(X[:e0], rows)
    sc = prep.to_json(pp, names)
    C.jwrite(sc, out / "scaler.json")
    cuda = str(device).startswith("cuda")
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    d = TrainData(prep.apply(X[:v1], pp), rows, q[rows], device, target_kind=SOFT)
    es_rows = M._score_rows(grid, data, e0, v0, L)
    va_rows = M._score_rows(grid, data, v0, v1, L)
    if es_rows.min() < Lw - 1:
        raise RuntimeError("an early-stopping window starts before the first row")
    spe = math.ceil(d.n / B)
    total = rule["max_epochs"] * spe
    warm = math.ceil(float(tcfg.get("warmup_share", 0.05)) * total)
    model = NN.build(arch, d.n_feat, seed, device)
    mode = tcfg["step_mode"] if (cuda or tcfg["step_mode"] != "device_fused") else "sync_foreach"
    st = Stepper(model, d, Lw, tcfg, mode, total, warm, int(tcfg.get("microbatch_start", B)),
                 opt=make_optimizer(model, tcfg["optimizer"], mode, cuda), log=C.log)
    model.train(True)
    hist, curve, best, bad, step, reason, perm_t = [], [], None, 0, 0, "max_epochs", None
    t0 = time.perf_counter()
    for e, at, label in M.checkpoint_steps(rule, spe):
        while step < at:
            ep = step // spe + 1
            if perm_t is None or perm_t[0] != ep:
                perm_t = (ep, torch.as_tensor(np.random.default_rng([seed, ep]).permutation(d.n), device=device))
            off = step - (ep - 1) * spe
            n = min(at, ep * spe) - step
            step += run_pass(st, perm_t[1][off * B:], step, ep, curve, n_steps=n)["steps"]
        _sync(cuda)
        s = run_validation(model, lambda m: predict_scores(m, d.X, es_rows), cuda)
        model.train(True)
        ce = float(M._soft_ce(s, q[es_rows]).mean())
        if not math.isfinite(ce):
            raise FloatingPointError(f"early-stopping CE at checkpoint {label} is not finite")
        improved = best is None or ce < best["ce"]
        hist.append({"checkpoint": label, "epoch": e, "step": step, "early_stopping_ce": ce, "improved": improved})
        C.log(f"  fold {fold['fold']} checkpoint {label} (step {step}): early-stopping CE {ce:.6f}")
        if improved:
            buf = io.BytesIO()
            torch.save(model.state_dict(), buf)
            best, bad = {"ce": ce, "checkpoint": label, "epoch": e, "step": step, "state": buf.getvalue()}, 0
        else:
            bad += 1
            if bad >= rule["patience_checkpoints"]:
                reason = "patience"
                break
    train_s = time.perf_counter() - t0
    model.load_state_dict(torch.load(io.BytesIO(best["state"]), map_location=device, weights_only=True))
    wpath = out / "best.pt"
    _atomic_save({"model": model.state_dict(), "arch": arch, "training": tr, "checkpoint": best["checkpoint"],
                  "step": best["step"], "n_feat": d.n_feat, "params": NN.n_params(model), "signature": signature},
                 wpath)
    pred_rows = np.arange(v0, min(v1, L), dtype=np.int64)
    scores = predict_scores(model, d.X, pred_rows)
    np.savez_compressed(out / "prediction.npz", rows=pred_rows, scores=scores)
    q_const = q[rows].astype(np.float64).mean(axis=0)
    s_va = predict_scores(model, d.X, va_rows)
    ce_s = float(M._soft_ce(s_va, q[va_rows]).mean())
    ce_c = float(-(q[va_rows].astype(np.float64) * np.log(q_const)[None, :]).sum(axis=1).mean())
    peak = torch.cuda.max_memory_allocated() / 1e9 if cuda else None
    res = {"inputs": signature, "fold": fold, "arch": arch, "training": tr, "best_checkpoint": best["checkpoint"],
           "best_epoch": best["epoch"], "best_step": best["step"], "steps_per_epoch": spe, "steps_trained": step,
           "stop": reason, "checkpoint_rule": rule, "history": hist, "train_seconds": train_s,
           "scaler_sha": sc["sha"], "training_rows": [int(rows[0]), int(rows[-1]), len(rows)],
           "n_training_rows": int(len(rows)), "early_stopping_rows": int(len(es_rows)),
           "validation_rows": int(len(va_rows)), "q_const": q_const.tolist(), "ce_student": ce_s, "ce_const": ce_c,
           "relative_ce_drop": (ce_c - ce_s) / ce_c, "weights": C.rel(wpath), "weights_sha256": C.sha_file(wpath),
           "prediction_sha256": C.sha_file(out / "prediction.npz"), "params": NN.n_params(model),
           "oom_events": st.oom_events, "microbatch_final": st.mb, "peak_vram_allocated_gb": peak}
    C.jwrite(res, out / "student.json")
    C.log(f"  fold {fold['fold']}: best checkpoint {best['checkpoint']}, CE {ce_s:.5f} vs const {ce_c:.5f} -> "
          f"drop {res['relative_ce_drop']:.5f} ({train_s:.0f} s, {res['params']} parameters)")
    return res


def train_all(name: str, arch: dict, tr: dict, base_out: Path, device="cuda", seed=None, loaded=None):
    from . import market5
    import torch
    scfg, trial, X, names, q, data, meta = loaded or load_inputs()
    sp = C.jread(run_dir() / "plan.json") or spec()
    grid = market5.Grid()
    sig = {"plan": plan_key(sp), "trial": name, "teacher_id": trial["teacher_id"],
           "inputs_sha256": meta["sha256"], "feature_set": meta["feature_set"], "labels_key": meta["labels_key"]}
    if seed is not None:
        sig["seed"] = int(seed)
    out = []
    for f in sp["calendar"]["folds"]:
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        out.append(train_fold(scfg, grid, data, X, names, q, f, arch, tr, sig, base_out / f"fold{f['fold']}", device,
                              seed))
    return out


# ------------------------------------------------------------------------------------------------ parity (GPU)
def parity():
    """The stage-1 recipe through this module vs the source run's Student (bit-for-bit)."""
    from . import meta5 as M
    scfg, trial = source()
    a, tr = parity_arch(scfg)
    out = run_dir() / "parity"
    res = train_all("parity", a, tr, out)
    rep = {"arch": a, "training": tr, "folds": []}
    ok = True
    for r in res:
        k = r["fold"]["fold"]
        src = M.fold_path(scfg, trial["teacher_id"], k)
        s = C.jread(src / "student.json")
        z0, z1 = np.load(src / "prediction.npz"), np.load(out / f"fold{k}" / "prediction.npz")
        same = {"best_checkpoint": s["best_checkpoint"] == r["best_checkpoint"],
                "history_ce": [h["early_stopping_ce"] for h in s["history"]] ==
                              [h["early_stopping_ce"] for h in r["history"]],
                "training_rows": s["training_rows"] == r["training_rows"],
                "scaler": s["scaler_sha"] == r["scaler_sha"],
                "prediction_rows": bool(np.array_equal(z0["rows"], z1["rows"])),
                "prediction_scores": bool(np.array_equal(z0["scores"], z1["scores"])),
                "relative_ce_drop": s["relative_ce_drop"] == r["relative_ce_drop"],
                "params": s["params"] == r["params"]}
        ok &= all(same.values())
        rep["folds"].append({"fold": k, "same": same, "source_drop": s["relative_ce_drop"],
                             "this_drop": r["relative_ce_drop"],
                             "max_abs_score_diff": float(np.abs(z0["scores"].astype(np.float64)
                                                               - z1["scores"]).max())
                             if z0["scores"].shape == z1["scores"].shape else None})
    rep["identical"] = bool(ok)
    rep["Y_source"] = float(np.mean([f["source_drop"] for f in rep["folds"]]))
    rep["Y_this"] = float(np.mean([f["this_drop"] for f in rep["folds"]]))
    C.jwrite(rep, out / "parity.json")
    C.log(f"parity: identical {ok}; Y source {rep['Y_source']:.6f}, this module {rep['Y_this']:.6f}")
    return rep


# ------------------------------------------------------------------------------------------------ coordinator
def evaluate_months(scfg, grid, tid, cal, rt, folds_res, fold_dir):
    """meta5.evaluate_months with the fold directories of one trial: own account log return per month."""
    import polars as pl
    from ..students.market_only import evaluate as EV
    from ..students.market_only.labels import CLASS_SIDE, reference_side
    from . import meta5 as M, student as ST
    side_all = reference_side(grid.g, rt["trades"])
    eq = None
    ep = C.shared_dir(scfg, "references") / f"ref_eval_{rt['tag']}_equity.parquet"
    if ep.exists():
        eq = pl.read_parquet(ep)["equity"].to_numpy()
    out = []
    for f, r in zip(cal["folds"], folds_res):
        v0, v1 = grid.row(M.ns(f["valid_utc"][0])), grid.row(M.ns(f["valid_utc"][1]))
        hz, g = grid.sub(v0, v1)
        fd = fold_dir / f"fold{f['fold']}"
        z = np.load(fd / "prediction.npz")
        rows = z["rows"] - v0
        keep = rows < g.L
        rows, scores = rows[keep], z["scores"][keep]
        sides = CLASS_SIDE[np.argmax(np.asarray(scores), axis=1)]
        bg = ST.BlockGrids(grid, {"hz": hz, "g": g}, v0, v1)
        res = EV.evaluate_prediction(bg, "valid", rows, sides, side_all[v0:v1], f"{tid}_ns_m{f['fold']}")
        ev = EV.write_eval(fd, "month_replay", res, {"teacher_id": tid, "fold": f["fold"]})
        acc = ST.account(ev["economics"], g.equity0, allow_nonpositive=True)
        orc = None
        if eq is not None and v0 > 0 and eq[v0 - 1] > 0 and eq[v1 - 1] > 0:
            orc = math.log(eq[v1 - 1] / eq[v0 - 1])
        out.append({"fold": f["fold"], "month": f["valid_utc"], "relative_ce_drop": r["relative_ce_drop"],
                    "ce_student": r["ce_student"], "ce_const": r["ce_const"], "best_checkpoint": r["best_checkpoint"],
                    "student_log_return": acc.get("log_equity_ratio"),
                    "student_equity_final": acc.get("equity_final"), "student_J": ev["metrics"]["J"],
                    "oracle_log_return": orc})
    return out


def sampler(number: int):
    import optuna
    s = own()["sampler"]
    seed = int(np.random.SeedSequence([int(s["seed"]), 9501, int(number)]).generate_state(1)[0])
    return optuna.samplers.TPESampler(seed=seed, n_startup_trials=int(s["n_startup_trials"]))


def ledger_path() -> Path:
    return run_dir() / "trials.json"


def load_ledger() -> dict | None:
    return C.jread(ledger_path())


def ranked(led: dict) -> list[dict]:
    done = [t for t in led["trials"] if t["state"] == "COMPLETE"]
    return sorted(done, key=lambda t: (-t["Y"], t["number"]))


def run(total: int | None):
    import optuna
    from . import meta5 as M, market5
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with C.file_lock(run_dir() / "coordinator.lock"):
        sp = spec()
        old = C.jread(run_dir() / "plan.json")
        if old is not None and old != sp:
            raise RuntimeError("the saved plan differs from the current code / config (new protocol version needed)")
        C.jwrite(sp, run_dir() / "plan.json")
        key = plan_key(sp)
        if not (C.jread(run_dir() / "parity" / "parity.json") or {}).get("identical"):
            raise RuntimeError("parity check missing or failed: run --parity first")
        led = load_ledger() or {"protocol_version": PROTOCOL, "plan_key": key, "total_evaluations": None,
                                "trials": []}
        if led["plan_key"] != key:
            raise RuntimeError("ledger belongs to another plan")
        if total is not None:
            led["total_evaluations"] = int(total)
        if led["total_evaluations"] is None:
            led["total_evaluations"] = int(own()["first_grant"])
        C.jwrite(led, ledger_path())
        storage = f"sqlite:///{(run_dir() / 'optuna.db').as_posix()}"
        scfg, trial = source()
        grid = market5.Grid()
        rt = M.oracle_reference(scfg, grid, M.S.from_record(trial["params"]), compute=False)
        cal = sp["calendar"]
        space = own()["space"]
        exe = M.main_root() / ".venv-nn" / "Scripts" / "python.exe"
        while True:
            pending = [t for t in led["trials"] if t["state"] == "RUNNING"]
            if pending:
                rec = pending[0]
                study = optuna.load_study(study_name=PROTOCOL, storage=storage, sampler=sampler(rec["number"]))
            else:
                if len(led["trials"]) >= led["total_evaluations"]:
                    C.log(f"budget reached: {len(led['trials'])} / {led['total_evaluations']} trials")
                    break
                number = len(led["trials"])
                study = optuna.create_study(study_name=PROTOCOL, storage=storage, direction="maximize",
                                            sampler=sampler(number), load_if_exists=True)
                if len(study.trials) != number:
                    raise RuntimeError("Optuna storage and ledger disagree")
                t = study.ask()
                p = suggest(t, space)
                a, tr = arch_of(p)
                rec = {"name": f"n{number:03d}", "number": number, "optuna_number": t.number, "state": "RUNNING",
                       "params": p, "arch": a, "training": tr,
                       "origin": "random" if number < int(own()["sampler"]["n_startup_trials"]) else "TPE",
                       "t_start": C.now()}
                led["trials"].append(rec)
                C.jwrite(rec, trial_path(rec["name"]) / "proposal.json")
                C.jwrite(led, ledger_path())
            C.log(f"{rec['name']} ({rec['origin']}): {rec['arch']} | {rec['training']}")
            t0 = time.perf_counter()
            (trial_path(rec["name"]) / "failure.json").unlink(missing_ok=True)
            env = dict(os.environ, PYTHONPATH="src", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            r = subprocess.run([str(exe), "-m", MODULE, "--worker", rec["name"]], env=env, cwd=C.ROOT)
            fr = C.jread(trial_path(rec["name"]) / "failure.json")
            if r.returncode != 0:
                if fr and fr.get("kind") == "nonfinite":
                    if own().get("failed_trial_rule") is None:
                        raise RuntimeError(f"{rec['name']}: non-finite training ({fr['error']}); "
                                           "failed_trial_rule is not decided (user decision)")
                    study.tell(rec["optuna_number"], state=optuna.trial.TrialState.FAIL)
                    rec.update(state="FAILED_NONFINITE", Y=None, error=fr["error"],
                               seconds=time.perf_counter() - t0, t_end=C.now())
                    C.jwrite({"plan": key, **rec}, trial_path(rec["name"]) / "result.json")
                    C.jwrite(led, ledger_path())
                    C.log(f"{rec['name']}: FAILED_NONFINITE ({fr['error']}) -> FAIL told to Optuna, study continues")
                    continue
                raise RuntimeError(f"{rec['name']}: worker failed (exit {r.returncode})")
            folds_res = [C.jread(trial_path(rec["name"]) / f"fold{f['fold']}" / "student.json") for f in cal["folds"]]
            months = evaluate_months(scfg, grid, trial["teacher_id"], cal, rt, folds_res, trial_path(rec["name"]))
            y = float(np.mean([m["relative_ce_drop"] for m in months]))
            study.tell(rec["optuna_number"], y)
            rec.update(state="COMPLETE", Y=y, months=months, n_params=folds_res[0]["params"], seconds=time.perf_counter() - t0, t_end=C.now())
            C.jwrite({"plan": key, "objective": own()["objective"], **rec}, trial_path(rec["name"]) / "result.json")
            C.jwrite(led, ledger_path())
            best = ranked(led)[0]
            C.log(f"{rec['name']}: Y {y:.5f} | months " + ", ".join(f"{m['relative_ce_drop']:.4f}" for m in months)
                  + f" | {rec['seconds']:.0f} s | leader {best['name']} {best['Y']:.5f}")


def worker(name: str):
    rec = C.jread(trial_path(name) / "proposal.json")
    try:
        train_all(name, rec["arch"], rec["training"], trial_path(name))
    except FloatingPointError as e:
        C.jwrite({"kind": "nonfinite", "error": str(e), "t": C.now()}, trial_path(name) / "failure.json")
        C.log(f"{name}: {e}")
        C.exit_worker(3)
    C.exit_worker(0)


def seed_noise():
    """Top trials retrained with other training seeds (configs/netsearch5_seed_noise_v1.json, user 2026-12-10)."""
    sn = C.jread(C.ROOT / "configs" / "netsearch5_seed_noise_v1.json")
    led = load_ledger()
    by = {t["name"]: t for t in led["trials"]}
    loaded = load_inputs()
    rows = []
    for name in sn["names"]:
        t = by[name]
        ys = {37: t["Y"]}
        months = {37: [m["relative_ce_drop"] for m in t["months"]]}
        for s in sn["seeds"]:
            C.log(f"{name} seed {s}: {t['arch']} | {t['training']}")
            res = train_all(name, t["arch"], t["training"], trial_path(name) / f"s{s}", seed=s, loaded=loaded)
            months[s] = [r["relative_ce_drop"] for r in res]
            ys[s] = float(np.mean(months[s]))
            C.log(f"{name} seed {s}: Y {ys[s]:.5f} | months " + ", ".join(f"{v:.4f}" for v in months[s]))
        v = np.array(list(ys.values()))
        rows.append({"name": name, "study_Y": t["Y"], "Y_by_seed": {str(k): x for k, x in ys.items()},
                     "months_by_seed": {str(k): x for k, x in months.items()}, "mean": float(v.mean()),
                     "sd": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max()),
                     "arch": t["arch"], "training": t["training"]})
        out = {"protocol_version": sn["protocol_version"], "config_sha": C.sha_file(C.ROOT / "configs" /
               "netsearch5_seed_noise_v1.json"), "leader_rule": sn["leader_rule"],
               "rows": sorted(rows, key=lambda r: (-r["mean"], sn["names"].index(r["name"]))), "t": C.now()}
        out["leader"] = out["rows"][0]["name"]
        C.jwrite(out, run_dir() / "seed_noise" / "summary.json")
    for r in out["rows"]:
        C.log(f"{r['name']}: mean Y {r['mean']:.5f} sd {r['sd']:.5f} [{r['min']:.5f}, {r['max']:.5f}] (study {r['study_Y']:.5f})")
    C.log(f"seed-noise leader: {out['leader']}")
    return out


def status() -> dict:
    led = load_ledger()
    if led is None:
        return {"state": "not started"}
    rk = ranked(led)
    return {"trials": len(led["trials"]), "complete": len(rk), "budget": led["total_evaluations"],
            "running": [t["name"] for t in led["trials"] if t["state"] == "RUNNING"],
            "top": [{"name": t["name"], "Y": t["Y"], "family": t["arch"]["family"], "arch": t["arch"],
                     "training": t["training"]} for t in rk[:10]]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    for f in ("plan", "status", "prepare", "parity", "run", "seed-noise"):
        g.add_argument(f"--{f}", action="store_true")
    g.add_argument("--worker")
    ap.add_argument("--total-evaluations", type=int)
    a = ap.parse_args(argv)
    if a.plan:
        print(json.dumps(spec(), indent=1))
    elif a.status:
        print(json.dumps(status(), indent=1))
    elif a.prepare:
        prepare()
    elif a.parity:
        parity()
    elif a.seed_noise:
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        seed_noise()
    elif a.worker:
        worker(a.worker)
    else:
        C.high_qos()
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        run(a.total_evaluations)
    return 0


if __name__ == "__main__":
    sys.exit(main())
