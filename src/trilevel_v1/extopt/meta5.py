"""Meta-study of the redesigned pipeline (protocol trilevel_meta_v5; configs/pipeline_redesign_v1.json).

User decisions 2026-12-07:
  * data to 2026-11-30, every gap modelled; holdout = the last month (2026-11), never read here;
  * one common warm-up = the first month (43 200 minutes); VP / RP need none; VIDYA removed from the search space;
  * three common expanding folds, validations Aug / Sep / Oct 2026, early stopping on the 2 weeks before each;
  * proposal: Oracle parameters (f mode, f, h_min, tau, W; the v4 space) -> one exact Oracle path over the whole data
    range without the holdout -> soft labels -> ONE v5 feature selection whose metric uses the 3 folds as
    cross-validation -> the Student (GRU W16 L, the fixed proxy model) trained on each fold with early stopping on its
    2 weeks (user 2026-12-08: dense checkpoints in epoch 1, patience counted in checkpoints) -> objective = mean
    over the 3 validation months of the relative CE drop vs the constant label
    distribution of the fold's training rows, (CE_const - CE_student) / CE_const; Student log return after costs per
    month is reported beside it;
  * start: top 2 trials of every previous study with the same searched parameters (by their own old score), then
    20 Latin-hypercube proposals, then TPE; first grant 100 evaluations in total, resumed later.

    python -m trilevel_v1.extopt.meta5 --plan | --status | --start | --run | --total-evaluations N
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import common as C, run as R, space as S
from . import next_study as V4

PROTOCOL = "trilevel_meta_v5"
OBJECTIVE = "student_relative_ce_drop_mean_3_months"
MODULE = "trilevel_v1.extopt.meta5"
PIPELINE = C.ROOT / "configs/pipeline_redesign_v1.json"
SPACE_CONFIG = V4.CONFIG
BASE_CONFIG = V4.BASE_CONFIG
TARGET_CONFIG = V4.TARGET_CONFIG
SLOT = 0
EXCLUDED_KINDS = ("VIDYA",)
# seed trials (user 2026-12-07: top 2 of every previous study with the same searched parameters, by the old score)
SEED_SOURCES = (
    {"study": "trilevel_full_oracle_v4", "ledger": "data/results/trilevel/trilevel_full_oracle_v4/trials.json",
     "score": "objective_Y (Student July log return, zero-July penalty applied)"},
    {"study": "trilevel_ninefold_student_v3", "ledger": "data/results/trilevel/trilevel_ninefold_student_v3/trials.json",
     "score": "Y (Student)"},
    {"study": "trilevel_single_selection_v2", "ledger": "data/results/trilevel/trilevel_single_selection_v2/trials.json",
     "score": "objective_Y / Y (Student)"},
    {"study": "oracle_external_opt_v1_1", "ledger": "data/results/extopt/run_20261115_causal/trials.json",
     "score": "Y (Student mean log ratio over nine folds; the study's own choice was the Pareto knee t06)"},
)
N_SEED_PER_STUDY = 2


def ns(utc: str) -> int:
    return int(datetime.fromisoformat(utc.replace("Z", "+00:00")).timestamp()) * 10**9


def main_root() -> Path:
    """Ledgers of the previous studies live in the main checkout's data (shared junction or TRILEVEL_MAIN_ROOT)."""
    import os
    return Path(os.environ.get("TRILEVEL_MAIN_ROOT", str(C.ROOT.parent / "TrilevelOptTrader")))


# ------------------------------------------------------------------------------------------------ config
def config() -> dict:
    own, pc = C.jread(SPACE_CONFIG), C.jread(PIPELINE)
    cfg = C.jread(BASE_CONFIG)
    cal = pc["calendar"]
    md = pc["stages"]["1_meta_study_details"]
    cfg.update(protocol_version=PROTOCOL, seed=own["seed"], space=own["space"], feature_domains=own["feature_domains"])
    cfg["calendar"] = {"expanding_config": cfg["calendar"]["expanding_config"], "pipeline": cal,
                       "history_start": pc["data"]["range"][0], "supervised_start": cal["warmup"]["usable_from"],
                       "holdout_start": cal["holdout"]["start"]}
    cfg["startup"] = {"seed_sources": list(SEED_SOURCES), "n_per_study": N_SEED_PER_STUDY,
                      "random": {"method": "latin_hypercube_v1", "n": int(md["random_count"]), "unlimited_rows": 1},
                      "first_grant": int(md["total_evaluations_first_grant"]),
                      "feature_budget_per_pass": int(md["feature_budget_per_pass"])}
    cfg["run"] = {"root": "data/results/trilevel", "run_label": PROTOCOL, "shared_subdir": PROTOCOL}
    cfg["sampler"].update(kind="single-objective TPE", n_startup_trials=0, allow_nonpositive_equity=True)
    fs = own["feature_selection"]
    sample = fs["sample"]
    width = sample["sequence_minutes"]
    if type(width) is not int or width < 2 or any(sample[k] % width for k in ("train", "val")):
        raise ValueError("v5 sequence length must be at least two minutes and divide both sample budgets")
    cfg["features"].update(
        n_generations=int(md["feature_generations"]), budget_per_study=dict(md["feature_budget_per_generator"]),
        mode="pipeline_v1_teacher_v5",
        teacher={"kind": "soft_position_probabilities", "source": "one Oracle path over the data range without the "
                 "holdout", "label_dependency_end": cal["holdout"]["start"]},
        inner_cv={"folds": len(cal["folds"]["items"]), "blocks": len(cal["folds"]["items"]) + 1, "sample": sample},
        base={"schema_version": "base-2.3-mc", "repair_seed": 37, "loader": "trilevel_v1.base25mc3.load"})
    cfg["labels_refused_rule"] = dict(md["labels_refused_rule"])
    cfg["student"].pop("epochs", None)
    cfg["execution"]["feature_workers_per_process"] = fs["workers"]
    apply_resources(cfg)
    return cfg


def apply_resources(cfg: dict) -> dict:
    """Execution resources (never part of the plan, never change a result): selector threads per selection process
    (TRILEVEL_META5_SELECTOR_THREADS) and the number of startup trials whose Oracle path, labels and feature selection
    run at the same time (TRILEVEL_META5_PARALLEL_TRIALS; the Student / objective stay sequential in ledger order)."""
    import os
    w = os.environ.get("TRILEVEL_META5_SELECTOR_THREADS")
    if w:
        cfg["execution"]["feature_workers_per_process"] = int(w)
    cfg["execution"]["parallel_trials"] = int(os.environ.get("TRILEVEL_META5_PARALLEL_TRIALS", "1"))
    st = os.environ.get("TRILEVEL_META5_SOLVER_THREADS")          # threads of the separate Oracle-solve process
    cfg["execution"]["oracle_process_threads"] = int(st) if st else None
    if cfg["execution"]["feature_workers_per_process"] < 1 or cfg["execution"]["parallel_trials"] < 1:
        raise ValueError("selector threads and parallel trials must be >= 1")
    return cfg


def generator_config(cfg: dict) -> dict:
    gc = V4.generator_config(cfg)
    dom = gc["domains"]
    for k, v in list(dom.items()):
        if k.startswith("ma_kinds") and isinstance(v, list):
            dom[k] = [x for x in v if x not in EXCLUDED_KINDS]
    gc["excluded_ma_kinds"] = list(EXCLUDED_KINDS)
    return gc


def calendar(cfg: dict) -> dict:
    cal = cfg["calendar"]["pipeline"]
    folds = [{"fold": f["id"], "train_utc": f["train"], "es_utc": f["early_stopping"], "valid_utc": f["validation"]}
             for f in cal["folds"]["items"]]
    for a, b in zip(folds, folds[1:]):
        if a["valid_utc"][1] != b["valid_utc"][0]:
            raise ValueError("validation months must be consecutive")
    for f in folds:
        if not (f["train_utc"][1] == f["es_utc"][0] and f["es_utc"][1] == f["valid_utc"][0]):
            raise ValueError("train | early stopping | validation must be adjacent")
    if folds[-1]["valid_utc"][1] != cal["holdout"]["start"]:
        raise ValueError("the last validation must end at the holdout start")
    return {"folds": folds, "oracle_utc": [cal["oracle_range"]["start"], cal["oracle_range"]["end"]], "supervised_start": cal["warmup"]["usable_from"],
            "feature_edges_utc": [cal["warmup"]["usable_from"], *(f["valid_utc"][0] for f in folds),
                                  cal["holdout"]["start"]]}


# ------------------------------------------------------------------------------------------------ startup
def _ranked(trials: list[dict]) -> list[dict]:
    complete = [t for t in trials if t["state"] == R.COMPLETE and t.get("Y") is not None]
    return sorted(complete, key=lambda t: (-float(t.get("objective_Y", t["Y"])), t["number"]))


def seed_trials(cfg: dict) -> list[dict]:
    out, seen = [], set()
    for src in cfg["startup"]["seed_sources"]:
        led = C.jread(main_root() / src["ledger"])
        if led is None:
            raise FileNotFoundError(src["ledger"])
        for t in _ranked(led["trials"])[:cfg["startup"]["n_per_study"]]:
            p = S.from_record(t["params"])
            S.validate(cfg, p)
            tid = S.teacher_id(p)
            if tid in seen:
                continue
            seen.add(tid)
            out.append({"origin": "seed", "source_study": src["study"], "source_trial": t["name"],
                        "source_score": float(t.get("objective_Y", t["Y"])), "params": S.record(p)})
    return out


def startup(cfg: dict) -> list[dict]:
    cands = seed_trials(cfg)
    rnd = cfg["startup"]["random"]
    lhs_cfg = dict(cfg, startup={"n": rnd["n"]})
    lhs = S.lhs_plan(lhs_cfg)
    if not S.lhs_coverage(lhs_cfg, lhs)["ok"]:
        raise RuntimeError("incomplete Latin hypercube")
    seen = {S.teacher_id(S.from_record(c["params"])) for c in cands}
    for p in lhs:
        S.validate(cfg, p)
        if S.teacher_id(p) in seen:
            raise ValueError("a Latin-hypercube proposal repeats a seed configuration")
        cands.append({"origin": "lhs", "params": S.record(p)})
    return cands


# ------------------------------------------------------------------------------------------------ plan / ledger
def plan(cfg: dict, saved_startup=None) -> dict:
    from ..featgen import mcmp, select5
    from ..students import v2common
    from ..target_eng import run as target
    from . import student as ST, market5
    order = C.jread(C.ROOT / cfg["features"]["v5_config"])["flow"]["order"]
    budget = cfg["features"]["budget_per_study"]
    if sum(budget.values()) != cfg["startup"]["feature_budget_per_pass"]:
        raise ValueError("generator budgets must sum to the agreed budget per pass")
    if set(order) != set(budget) or len(order) != len(budget):
        raise ValueError("feature budgets must name every generator once")
    ecfg = C.expanding_config(cfg)
    st = startup(cfg) if saved_startup is None else saved_startup
    return {"protocol_version": PROTOCOL, "objective": OBJECTIVE, "calendar": calendar(cfg),
            "startup": st, "startup_evaluations": len(st), "first_grant": cfg["startup"]["first_grant"],
            "oracle_space": cfg["space"], "oracle_terminal": cfg["replay"]["terminal"],
            "feature_order": order, "generations": cfg["features"]["n_generations"],
            "feature_budget_per_generator": budget, "feature_sample": cfg["features"]["inner_cv"]["sample"],
            "generator_config_hash": C.sha_obj(generator_config(cfg)), "excluded_ma_kinds": list(EXCLUDED_KINDS),
            "student": ST.recipe_of(cfg), "student_checkpoints": checkpoint_rule(cfg),
            "labels_refused_rule": cfg["labels_refused_rule"],
            "student_training": ecfg["training"], "seed": cfg["seed"], "equity0": cfg["replay"]["equity0"],
            "inputs": {C.rel(p): C.sha_file(p) for p in (SPACE_CONFIG, BASE_CONFIG, TARGET_CONFIG, PIPELINE,
                                                         C.ROOT / cfg["features"]["v5_config"])},
            "code": {"engine": C.code_hash(), "selector": select5.module_hash(),
                     "feature_sampling": C.sha_file(Path(mcmp.__file__)),
                     "oracle": v2common.code_hash(v2common.MOD_TEACHER),
                     "targets": target.code_key(target.CODE_FILES_JOINT),
                     "student_engine": v2common.code_hash(tuple(f"students/market_only/{n}.py" for n in (
                         "family_refit", "es", "train", "nets", "predict", "prep", "evaluate", "labels"))),
                     "market": C.sha_file(Path(market5.__file__)), "driver": C.sha_file(Path(__file__))}}


def directory(cfg: dict) -> Path:
    return C.ROOT / cfg["run"]["root"] / cfg["run"]["run_label"]


def require_plan(cfg: dict, start: bool = False) -> dict:
    path = directory(cfg) / "plan.json"
    old = C.jread(path)
    if old is None:
        if not start:
            raise RuntimeError("use --start to authorise the new study")
        old = plan(cfg)
        C.jwrite(old, path)
        return old
    if old != plan(cfg, old["startup"]):
        raise RuntimeError("the current code or config differs from the saved study plan")
    return old


def initial_ledger(spec: dict) -> dict:
    trials = []
    for n, c in enumerate(spec["startup"]):
        extra = {k: c[k] for k in ("source_study", "source_trial", "source_score") if k in c}
        trials.append(R.new_trial(n, S.from_record(c["params"]), c["origin"], extra or None))
    return {"protocol_version": PROTOCOL, "objective": OBJECTIVE, "plan_key": C.sha_obj(spec), "trials": trials,
            "budget": {"grants": [{"n": int(spec["first_grant"]), "reason": "first grant (user 2026-12-07)"}]}}


def ranked(ledger: dict) -> list[dict]:
    complete = [t for t in ledger["trials"] if t["state"] == R.COMPLETE]
    return sorted(complete, key=lambda t: (-t["Y"], t["number"]))


# ------------------------------------------------------------------------------------------------ data
class ExtDev5:
    """The ExtDev interface of extopt.features on the redesigned inputs (base-2.3-mc + repaired candles of the
    range-extended repair), rows [data start, holdout start)."""

    def __init__(self, cfg: dict):
        import polars as pl
        from .. import base25mc3, repair_mc2r
        from . import features as F
        end = cfg["calendar"]["holdout_start"]
        self.repair_seed = int(cfg["features"]["base"]["repair_seed"])
        self.base_names, self.base_x, self.bmeta = base25mc3.load(self.repair_seed, end=end)
        if self.bmeta["schema_version"] != cfg["features"]["base"]["schema_version"]:
            raise RuntimeError("BASE25 schema of the store differs from the config")
        rcfg = repair_mc2r.load_config(C.ROOT / C.jread(PIPELINE)["data"]["candle_repair"]["config"])
        v, man = repair_mc2r.load_view(rcfg, self.repair_seed, end=end)
        v = v.filter(pl.col("minute_start") >= datetime.fromisoformat(cfg["calendar"]["history_start"]
                                                                     .replace("Z", "+00:00")))
        ok = ((pl.col("status") == "trades") & (pl.col("quality") == "valid") & (pl.col("origin") == "observed")
              & (pl.col("low") > 0) & (pl.col("low") <= pl.min_horizontal("open", "close"))
              & (pl.max_horizontal("open", "close") <= pl.col("high"))
              & (pl.col("volume_btc") >= 0))
        v = v.with_columns(_ok=ok.fill_null(False), _syn=(pl.col("origin") == "synthetic"))
        self.ohlcv = {"minute_start_ns": v["minute_start"].dt.epoch("ns").to_numpy(), "valid": v["_ok"].to_numpy(),
                      "synthetic": v["_syn"].to_numpy(), "repair_view_key": man["view_key"],
                      "seed": self.repair_seed}
        if not (v["_ok"] | v["_syn"]).all():
            raise RuntimeError("a minute is neither a valid observed candle nor repaired (gaps are never dropped)")
        for src, dst in (("open", "open"), ("high", "high"), ("low", "low"), ("close", "close"),
                         ("volume_btc", "volume")):
            self.ohlcv[dst] = v[src].cast(pl.Float64).to_numpy().copy()
        if not np.array_equal(self.bmeta["minute_start_ns"], self.ohlcv["minute_start_ns"]):
            raise RuntimeError("BASE25 grid != repaired OHLCV grid")
        self.n = int(self.base_x.shape[0])
        self.cols = {k: self.ohlcv[k] for k in ("open", "high", "low", "close", "volume")}
        self.available = np.asarray(self.bmeta["features_available"], bool)
        self.available_at = np.asarray(self.bmeta["row_available_at_ns"], np.int64)
        for a in list(self.cols.values()) + [self.base_x]:
            a.setflags(write=False)
        self.data_key = C.sha_obj({"repair_view": man["view_key"], "base": self.bmeta["base_key"], "rows": self.n,
                                   "v": F.VERSION + "+meta5"})

    def prefix(self, rows: int, end_ns: int):
        from . import features as F
        return F.ExtDev.prefix(self, rows, end_ns)


def oracle_reference(cfg, grid, p, compute=True):
    from . import teacher as T
    K = T.fold_K(p, grid.history_ns, grid.holdout_ns)
    return T.reference(cfg, grid, 0, grid.n, "full_range", K, p["h_min"], cfg["execution"]["solver_threads"],
                       compute=compute, equity_row=grid.n - 1)


def build_inputs(cfg, grid, data, tr, cal, gc):
    from . import features as F, teacher as T
    p, tid = S.from_record(tr["params"]), tr["teacher_id"]
    if not np.array_equal(data.bmeta["minute_start_ns"], grid.t_ns):
        raise RuntimeError("feature input grid differs from the Oracle market")
    rt = oracle_reference(cfg, grid, p, compute=False)
    if rt is None and cfg["execution"].get("oracle_process_threads"):
        solve_in_process(cfg, tr)            # exact path in a process with its own Numba pool (bit-identical files)
    rt = oracle_reference(cfg, grid, p)
    period = {"fold": SLOT, "train": [grid.history_ns, grid.holdout_ns], "train_utc": cal["oracle_utc"],
              "valid_utc": []}
    labels = T.fold_labels(cfg, grid, p, tid, period, rt, C.jread(TARGET_CONFIG))
    L = int(labels["q"].shape[0])
    edges = [grid.warm, *(grid.row(ns(f["valid_utc"][0])) for f in cal["folds"]), L]
    if edges[-2] >= L:
        raise RuntimeError("the last validation month must lie inside the labelled range")
    return F.run_fold(cfg, data, tid, period, labels, grid.warm, cfg["execution"]["feature_workers_per_process"],
                      edges=edges, generator_cfg=gc), rt


# ------------------------------------------------------------------------------------------------ Student
def _soft_ce(scores: np.ndarray, q: np.ndarray) -> np.ndarray:
    z = scores.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -(q.astype(np.float64) * logp).sum(axis=1)


def _score_rows(grid, data, a: int, b: int, L: int) -> np.ndarray:
    rows = np.arange(a, min(b, L), dtype=np.int64)
    return rows[data.available[rows]]         # repaired minutes are scored like any other (gaps are never dropped)


def fold_path(cfg, tid, k) -> Path:
    return C.trial_dir(cfg, tid) / f"student_fold{int(k)}"


def checkpoint_rule(cfg: dict) -> dict:
    """Dense-checkpoint rule of the Student (user 2026-12-08)."""
    r = C.jread(PIPELINE)["stages"]["1_meta_study_details"]["student_checkpoints"]
    fr = [tuple(int(v) for v in x) for x in r["epoch1_fractions"]]
    if any(not 0 < a <= b for a, b in fr) or [a / b for a, b in fr] != sorted({a / b for a, b in fr}) or \
            fr[-1][0] != fr[-1][1]:
        raise ValueError("epoch-1 checkpoints must be increasing fractions ending at the full epoch")
    if int(r["patience_checkpoints"]) < 1 or int(r["max_epochs"]) < 1:
        raise ValueError("patience and max_epochs must be >= 1")
    return {"epoch1_fractions": [list(x) for x in fr], "patience_checkpoints": int(r["patience_checkpoints"]),
            "max_epochs": int(r["max_epochs"]), "after_epoch1": r["after_epoch1"], "monitor": r["monitor"]}


def checkpoint_steps(rule: dict, spe: int) -> list[tuple[int, int, str]]:
    """[(epoch, global step after which to check, label)] of the whole schedule (epoch 1 dense, then every epoch)."""
    out, seen = [], set()
    for a, b in rule["epoch1_fractions"]:
        s = max(1, round(spe * a / b))
        if s not in seen:
            seen.add(s)
            out.append((1, s, f"{a}/{b}"))
    out += [(e, e * spe, f"epoch {e}") for e in range(2, rule["max_epochs"] + 1)]
    return out


def train_fold(cfg, grid, data, X, names, q, fold, signature, device):
    """Student of one fold: GRU W16 L recipe trained on [warm, es start) with the LR schedule of max_epochs epochs;
    checkpoints inside epoch 1 at the agreed fractions, then after every epoch; patience counted in checkpoints on the
    soft CE of the 2 early-stopping weeks; scores of the best checkpoint on the validation month. Writes student.json
    + prediction.npz + best.pt (a fold takes ~15 s, so an interrupted fold restarts from scratch, same result)."""
    import io
    import math
    import time
    import torch
    from ..students.market_only import nets as N, prep
    from ..students.market_only.es import Stepper, make_optimizer, run_pass, run_validation, _sync
    from ..students.market_only.predict import predict_scores
    from ..students.market_only.train import SOFT, TrainData, _atomic_save, build
    from . import student as ST
    from .next_student import training_rows
    out = fold_path(cfg, signature["teacher_id"], fold["fold"])
    saved = C.jread(out / "student.json")
    if saved is not None:
        if saved["inputs"] != signature:
            raise RuntimeError("Student fold result belongs to different inputs")
        return saved
    out.mkdir(parents=True, exist_ok=True)
    rule = checkpoint_rule(cfg)
    recipe, tcfg = ST.recipe_of(cfg), C.expanding_config(cfg)["training"]
    L, Lw, seed, B = int(q.shape[0]), int(recipe["L"]), int(tcfg["seed"]), int(tcfg["batch"])
    e0, v0, v1 = grid.row(ns(fold["es_utc"][0])), grid.row(ns(fold["valid_utc"][0])), grid.row(ns(fold["valid_utc"][1]))
    rows = training_rows(grid, data, e0, Lw)
    pp = prep.fit(X[:e0], rows)
    sc = prep.to_json(pp, names)
    C.jwrite(sc, out / "scaler.json")
    cuda = str(device).startswith("cuda")
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    d = TrainData(prep.apply(X[:v1], pp), rows, q[rows], device, target_kind=SOFT)
    es_rows = _score_rows(grid, data, e0, v0, L)
    va_rows = _score_rows(grid, data, v0, v1, L)
    spe = math.ceil(d.n / B)
    total = rule["max_epochs"] * spe
    warm = math.ceil(float(tcfg.get("warmup_share", 0.05)) * total)
    model = build(recipe, d.n_feat, seed, device)
    mode = tcfg["step_mode"] if (cuda or tcfg["step_mode"] != "device_fused") else "sync_foreach"
    st = Stepper(model, d, Lw, tcfg, mode, total, warm, int(tcfg.get("microbatch_start", B)),
                 opt=make_optimizer(model, tcfg["optimizer"], mode, cuda), log=C.log)
    model.train(True)
    hist, curve, best, bad, step, reason, perm_t = [], [], None, 0, 0, "max_epochs", None
    t0 = time.perf_counter()
    for e, at, label in checkpoint_steps(rule, spe):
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
        ce = float(_soft_ce(s, q[es_rows]).mean())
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
    _atomic_save({"model": model.state_dict(), "recipe": recipe, "checkpoint": best["checkpoint"],
                  "step": best["step"], "n_feat": d.n_feat, "params": N.n_params(model), "signature": signature},
                 wpath)
    pred_rows = np.arange(v0, min(v1, L), dtype=np.int64)
    scores = predict_scores(model, d.X, pred_rows)
    np.savez_compressed(out / "prediction.npz", rows=pred_rows, scores=scores)
    q_const = q[rows].astype(np.float64).mean(axis=0)
    s_va = predict_scores(model, d.X, va_rows)
    ce_s = float(_soft_ce(s_va, q[va_rows]).mean())
    ce_c = float(-(q[va_rows].astype(np.float64) * np.log(q_const)[None, :]).sum(axis=1).mean())
    res = {"inputs": signature, "fold": fold, "best_checkpoint": best["checkpoint"], "best_epoch": best["epoch"],
           "best_step": best["step"], "steps_per_epoch": spe, "steps_trained": step, "stop": reason,
           "checkpoint_rule": rule, "history": hist, "train_seconds": train_s,
           "scaler_sha": sc["sha"], "training_rows": [int(rows[0]), int(rows[-1]), len(rows)],
           "n_training_rows": int(len(rows)), "early_stopping_rows": int(len(es_rows)),
           "validation_rows": int(len(va_rows)), "q_const": q_const.tolist(), "ce_student": ce_s, "ce_const": ce_c,
           "relative_ce_drop": (ce_c - ce_s) / ce_c, "weights": C.rel(wpath), "weights_sha256": C.sha_file(wpath),
           "prediction_sha256": C.sha_file(out / "prediction.npz"), "params": N.n_params(model)}
    C.jwrite(res, out / "student.json")
    C.log(f"  fold {fold['fold']}: best checkpoint {best['checkpoint']}, CE {ce_s:.5f} vs const {ce_c:.5f} -> "
          f"drop {res['relative_ce_drop']:.5f} ({train_s:.0f} s)")
    return res


def train(cfg, tid, p, cal, plan_key, device="cuda"):
    from . import features as F, market5, teacher as T
    grid = market5.Grid()
    rt = oracle_reference(cfg, grid, p, compute=False)
    selected = F.load_selected(cfg, tid, SLOT)
    labels = T.load_labels(cfg, tid, SLOT)
    if not (rt and selected and labels and selected["labels_key"] == labels["manifest"]["key"] and
            labels["manifest"]["source"]["source_sha256"] == rt["source_sha256"]):
        raise RuntimeError("Student must use the feature selection and labels of the Oracle path")
    signature = {"plan": plan_key, "teacher_id": tid, "source_sha256": rt["source_sha256"],
                 "labels_key": labels["manifest"]["key"], "feature_set": selected["unit_key"]}
    data = ExtDev5(cfg)
    rows = int(selected["generation_rows"])          # = labelled rows; no causal extension, no evaluation store
    if rows != labels["q"].shape[0]:
        raise RuntimeError("selection rows differ from the labelled rows")
    X, names, _ = F.assemble(cfg, selected, data.base_names, data.base_x, rows, return_sources=True,
                             market_data=data)
    return [train_fold(cfg, grid, data, X, names, labels["q"], f, signature, device) for f in cal["folds"]]


def evaluate_months(cfg, grid, tid, cal, rt, folds_res):
    """Side metrics: Student log return after costs per validation month (own account from FLAT, equity0 of the
    config) and the Oracle's log return over the same month (continuous path)."""
    import polars as pl
    from ..students.market_only import evaluate as EV
    from ..students.market_only.labels import reference_side
    from ..students.market_only.labels import CLASS_SIDE
    from . import student as ST

    def target_sides(scores):                 # = predict.target_sides without importing torch in the coordinator
        return CLASS_SIDE[np.argmax(np.asarray(scores), axis=1)]
    side_all = reference_side(grid.g, rt["trades"])
    eq = None
    ep = C.shared_dir(cfg, "references") / f"ref_eval_{rt['tag']}_equity.parquet"
    if ep.exists():
        eq = pl.read_parquet(ep)["equity"].to_numpy()
    out = []
    for f, r in zip(cal["folds"], folds_res):
        v0, v1 = grid.row(ns(f["valid_utc"][0])), grid.row(ns(f["valid_utc"][1]))
        hz, g = grid.sub(v0, v1)
        z = np.load(fold_path(cfg, tid, f["fold"]) / "prediction.npz")
        rows_abs, scores = z["rows"], z["scores"]
        rows = rows_abs - v0
        rows, scores = rows[rows < g.L], scores[rows < g.L]
        sides = target_sides(scores)
        bg = ST.BlockGrids(grid, {"hz": hz, "g": g}, v0, v1)
        res = EV.evaluate_prediction(bg, "valid", rows, sides, side_all[v0:v1], f"{tid}_m{f['fold']}")
        ev = EV.write_eval(fold_path(cfg, tid, f["fold"]), "month_replay", res, {"teacher_id": tid,
                                                                                 "fold": f["fold"]})
        acc = ST.account(ev["economics"], g.equity0, allow_nonpositive=True)
        orc = None
        if eq is not None and v0 > 0:
            orc = math.log(eq[v1 - 1] / eq[v0 - 1]) if eq[v0 - 1] > 0 and eq[v1 - 1] > 0 else None
        out.append({"fold": f["fold"], "month": f["valid_utc"], "relative_ce_drop": r["relative_ce_drop"],
                    "ce_student": r["ce_student"], "ce_const": r["ce_const"], "best_epoch": r["best_epoch"],
                    "student_log_return": acc.get("log_equity_ratio"), "student_equity_final": acc.get("equity_final"),
                    "student_J": ev["metrics"]["J"], "oracle_log_return": orc})
    return out


def evaluate(cfg, grid, data, tr, cal, gc, plan_key):
    tid = tr["teacher_id"]
    path = C.trial_dir(cfg, tid) / "result.json"
    old = C.jread(path)
    if old and old.get("complete") and old["inputs"]["plan"] == plan_key:
        return old
    try:
        with C.file_lock(C.trial_dir(cfg, tid) / "prepare.lock", wait=True):     # waits for a running prefetch
            _, rt = build_inputs(cfg, grid, data, tr, cal, gc)
    except RuntimeError as e:
        if ": labels refused (" not in str(e):
            raise
        rule = cfg["labels_refused_rule"]
        res = {"inputs": {"plan": plan_key}, "objective": OBJECTIVE, "Y": float(rule["Y"]), "Y_rule": rule,
               "labels_refused": str(e), "months": None, "complete": True, "t": C.now()}
        C.jwrite(res, path)
        C.log(f"{tr['name']}: labels refused -> Y {rule['Y']} told to the optimizer ({e})")
        return res
    C.log(f"{tr['name']}: Student on {len(cal['folds'])} folds")
    exe = main_root() / cfg["execution"]["python"]["gpu"]
    subprocess.run([str(exe), "-m", MODULE, "--worker", str(tr["number"])], env=R.worker_env(cfg, "student"),
                   cwd=C.ROOT, check=True)
    folds_res = [C.jread(fold_path(cfg, tid, f["fold"]) / "student.json") for f in cal["folds"]]
    months = evaluate_months(cfg, grid, tid, cal, rt, folds_res)
    y = float(np.mean([m["relative_ce_drop"] for m in months]))
    res = {"inputs": folds_res[0]["inputs"], "objective": OBJECTIVE, "Y": y, "months": months,
           "oracle": {"K": rt.get("K"), "n_trades": rt.get("n_trades"), "status": rt.get("status"),
                      "log_equity_ratio_range": math.log(rt["replay_equity_final"] / grid.g.equity0)
                      if rt.get("replay_equity_final") else None},
           "complete": True, "t": C.now()}
    C.jwrite(res, path)
    C.log(f"{tr['name']}: Y {y:.5f} | months " + ", ".join(f"{m['relative_ce_drop']:.4f}" for m in months))
    return res


def publish(cfg, ledger):
    rows = []
    for t in ledger["trials"]:
        row = {k: t.get(k) for k in ("name", "origin", "teacher_id", "params", "state", "Y", "source_study",
                                       "source_trial", "source_score")}
        r = C.jread(C.trial_dir(cfg, t["teacher_id"]) / "result.json")
        if r:
            row["months"] = r["months"]
            if r.get("labels_refused"):
                row["labels_refused"] = r["labels_refused"]
        rows.append(row)
    best = ranked(ledger)
    C.jwrite({"meta_study": PROTOCOL, "objective": OBJECTIVE, "selected": best[0]["name"] if best else None,
              "n_complete": len(best), "trials": rows}, directory(cfg) / "configurations.json")


def propose(cfg, ledger):
    from . import student_objective as SO
    used = {t["teacher_id"] for t in ledger["trials"]}
    t = SO.next_trial(cfg, ledger, exclude=used)
    t["sampler"]["objective"] = OBJECTIVE
    ledger["trials"].append(t)
    R.save_ledger(cfg, ledger)


def run(cfg, start=False, total=None, until=None):
    """Execute / resume up to the authorised budget. until (aware datetime): no trial is started at or after it; the
    trial running at that moment finishes and is told (user 2026-12-08: never cut a running trial)."""
    from datetime import datetime, timezone
    from . import market5
    if until is not None and until.tzinfo is None:
        raise ValueError("--until needs an explicit time zone")
    with C.coordinator_lock(cfg):
        spec = require_plan(cfg, start)
        ledger = R.load_ledger(cfg)
        if ledger is None:
            ledger = initial_ledger(spec)
            R.save_ledger(cfg, ledger)
        if ledger["plan_key"] != C.sha_obj(spec):
            raise RuntimeError("ledger belongs to another plan")
        if total is not None:
            if total < R.authorised(ledger):
                raise ValueError("the total cannot shrink")
            if total > R.authorised(ledger):
                ledger["budget"]["grants"].append({"n": total - R.authorised(ledger), "reason": "user grant",
                                                   "t": C.now()})
                R.save_ledger(cfg, ledger)
        publish(cfg, ledger)
        grid = data = gc = None
        cal = spec["calendar"]
        pre: dict = {}
        if until is not None:
            C.log(f"no new trial starts at or after {until.isoformat()}")
        while R.n_evaluated(ledger) < R.authorised(ledger):
            if until is not None and datetime.now(timezone.utc) >= until:
                C.log(f"time limit {until.isoformat()} reached: stopping before the next trial")
                break
            if all(t["state"] == R.COMPLETE for t in ledger["trials"]):
                propose(cfg, ledger)
            trial = next(t for t in ledger["trials"] if t["state"] != R.COMPLETE)
            trial["state"] = R.RUNNING
            R.save_ledger(cfg, ledger)
            prefetch(cfg, ledger, trial, pre)
            C.log(f"{trial['name']}: {trial['origin']} | {R.n_evaluated(ledger)}/{R.authorised(ledger)} complete")
            if grid is None:
                grid, data, gc = market5.Grid(), ExtDev5(cfg), generator_config(cfg)
            r = evaluate(cfg, grid, data, trial, cal, gc, ledger["plan_key"])
            if not math.isfinite(r["Y"]):
                raise RuntimeError(f"{trial['name']}: invalid objective")
            trial.update(state=R.COMPLETE, Y=r["Y"], X=None, told_at=C.now())
            R.save_ledger(cfg, ledger)
            publish(cfg, ledger)
        for pr in pre.values():           # time limit / budget reached: stop prefetches (their work is resumable)
            if pr.poll() is None:
                pr.terminate()
        if all(t["state"] == R.COMPLETE for t in ledger["trials"]):
            propose(cfg, ledger)
            publish(cfg, ledger)


def prefetch(cfg, ledger, current, pre: dict):
    """Keep up to parallel_trials - 1 selection processes busy on the next untold trials whose parameters are already
    fixed (startup trials; TPE proposals exist only after the previous result, so they are never prefetched)."""
    k = int(cfg["execution"]["parallel_trials"]) - 1
    for n in [n for n, pr in pre.items() if pr.poll() is not None]:
        if pre.pop(n).returncode != 0:
            C.log(f"prefetch of trial {n} ended with an error; the coordinator will redo it in order")
    if k <= 0:
        return
    # ledger order, untold, not the current one, no complete result yet
    todo = [t for t in ledger["trials"] if t["state"] != R.COMPLETE and t["number"] != current["number"]
            and t["number"] not in pre]
    exe = main_root() / ".venv" / "Scripts" / "python.exe"
    logd = directory(cfg) / "prefetch_logs"
    logd.mkdir(parents=True, exist_ok=True)
    for t in todo:
        if len(pre) >= k:
            break
        if (C.trial_dir(cfg, t["teacher_id"]) / "fold0" / "features" / "selected_features.json").exists():
            continue
        f = open(logd / f"{t['name']}.log", "ab")
        pre[t["number"]] = subprocess.Popen([str(exe), "-m", MODULE, "--prepare", str(t["number"])], cwd=C.ROOT,
                                            stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ))   # same threads as here
        C.log(f"prefetch {t['name']}: Oracle path, labels and feature selection in a separate process")


def solve_in_process(cfg, tr):
    """Exact Oracle path of a trial in a child process whose Numba pool has oracle_process_threads threads (the
    solver's wavefront uses that many layers at once). Measured 2026-12-08 on t29 (K 4824, h 75): 547 s with 4
    threads, 307 s with 14, trade and equity files bit-identical. The selector's own Numba pool is not touched."""
    n = int(cfg["execution"]["oracle_process_threads"])
    env = dict(os.environ, NUMBA_NUM_THREADS=str(n), TRILEVEL_META5_SOLVER_THREADS=str(n))
    exe = main_root() / ".venv" / "Scripts" / "python.exe"
    C.log(f"{tr['name']}: exact Oracle path in a separate process with {n} threads")
    subprocess.run([str(exe), "-m", MODULE, "--solve", str(tr["number"])], cwd=C.ROOT, env=env, check=True)


def solve(cfg, number):
    from . import market5
    ledger = R.load_ledger(cfg)
    t = ledger["trials"][number]
    if t["number"] != number:
        raise ValueError("solve requires a trial of the ledger")
    cfg["execution"]["solver_threads"] = int(cfg["execution"]["oracle_process_threads"])
    with C.file_lock(C.trial_dir(cfg, t["teacher_id"]) / "solve.lock", wait=True):
        oracle_reference(cfg, market5.Grid(), S.from_record(t["params"]))
    C.exit_worker(0)


def prepare(cfg, number):
    from . import market5
    spec = require_plan(cfg)
    ledger = R.load_ledger(cfg)
    t = ledger["trials"][number]
    if t["number"] != number or t["state"] == R.COMPLETE:
        raise ValueError("prepare requires an untold trial of the ledger")
    with C.file_lock(C.trial_dir(cfg, t["teacher_id"]) / "prepare.lock", wait=True):
        build_inputs(cfg, market5.Grid(), ExtDev5(cfg), t, spec["calendar"], generator_config(cfg))
    C.log(f"prepared {t['name']}")
    C.exit_worker(0)


def worker(cfg, number):
    spec = require_plan(cfg)
    ledger = R.load_ledger(cfg)
    t = ledger["trials"][number]
    if t["number"] != number or t["state"] != R.RUNNING:
        raise ValueError("worker requires the authorised running trial")
    with C.file_lock(C.trial_dir(cfg, t["teacher_id"]) / "student.lock", wait=True):
        train(cfg, t["teacher_id"], S.from_record(t["params"]), spec["calendar"], ledger["plan_key"])
    C.exit_worker(0)


def status(cfg) -> dict:
    led = R.load_ledger(cfg)
    if led is None:
        return {"protocol": PROTOCOL, "state": "NOT_STARTED"}
    best = ranked(led)
    return {"protocol": PROTOCOL, "authorised": R.authorised(led), "complete": R.n_evaluated(led),
            "running": [t["name"] for t in led["trials"] if t["state"] == R.RUNNING],
            "best": [{"name": t["name"], "Y": t["Y"], "origin": t["origin"]} for t in best[:5]]}


def _aware(text: str):
    from datetime import datetime
    t = datetime.fromisoformat(text)
    if t.tzinfo is None:
        raise argparse.ArgumentTypeError("the time must name its zone, e.g. 2026-12-08T09:00+01:00")
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    for n in ("plan", "status", "start", "run"):
        g.add_argument(f"--{n}", action="store_true")
    g.add_argument("--total-evaluations", type=int)
    g.add_argument("--worker", type=int)
    g.add_argument("--prepare", type=int)
    g.add_argument("--solve", type=int)
    ap.add_argument("--until", type=_aware, help="ISO-8601 time with zone; no trial starts at or after it")
    a = ap.parse_args(argv)
    if a.until is not None and (a.plan or a.status or a.worker is not None or a.prepare is not None
                                                 or a.solve is not None):
        ap.error("--until applies to --run / --start / --total-evaluations")
    cfg = config()
    if a.plan:
        old = C.jread(directory(cfg) / "plan.json")
        print(json.dumps(plan(cfg, old["startup"] if old else None), indent=1))
    elif a.status:
        print(json.dumps(status(cfg), indent=1))
    elif a.worker is not None:
        worker(cfg, a.worker)
    elif a.solve is not None:
        C.high_qos()
        solve(cfg, a.solve)
    elif a.prepare is not None:
        C.high_qos()
        prepare(cfg, a.prepare)
    else:
        C.high_qos()                                   # no EcoQoS throttling of a long background run
        if sys.platform == "win32":                    # keep the machine awake while the coordinator lives
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        run(cfg, start=a.start, total=a.total_evaluations, until=a.until)
    return 0


if __name__ == "__main__":
    sys.exit(main())
