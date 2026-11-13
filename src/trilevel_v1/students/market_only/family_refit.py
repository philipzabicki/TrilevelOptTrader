"""Students per Oracle: epoch calibration, refit on the whole development and (separately) holdout evaluation
(protocol student_family_refit_v1, docs/student_family_refit_contract.md, configs/student_family_refit_v1.json).

    python -m trilevel_v1.students.market_only.family_refit             # status (nothing is computed)
    ... --plan        registry, own feature sets, reference cache / reuse, calibration reuse, cost estimate
    ... --fit         PHASE A (development only): missing references (CPU) -> common 9-fold epoch calibration of
                      GRU W16 L (GPU) -> one new fit on the whole development -> frozen model manifest
    ... --evaluate    PHASE B (family_eval.py): refused until the manifest of phase A is frozen; holdout features,
                      references, saved predictions (sha256 before execution), J and PnL
    ... --run         --fit then --evaluate (the approved chain)

Phase A exposes the development grid [2025-03-22 10:48, 2026-08-01) only (expanding.DevGrid / DevFeatures): no
holdout row, feature or reference is read here. Teacher side: the Oracle's f / h_min / K are read only by
`teacher_meta`, `dev_reference`, `_reused_reference` and the fold-reference functions of expanding.py; the trainer
receives TrainData(X, rows, y), the predictor (model, X).

Common calibration rule (contract §5): the 9 fold models of one Oracle (each its own model, optimizer, LR schedule,
RNG and checkpoint) advance one epoch at a time; after epoch e the validation J of the ACTUAL weights of all 9 folds
is averaged; early stopping watches this mean (min, patience 3, min_delta 0, cap 15); the selected epoch count is the
epoch of the lowest mean (ties: the earlier). The final fit trains a new model on the whole development for exactly
that many epochs on the 15-epoch warm-up / cosine horizon."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json

from .. import common as C
from .. import v2common as V
from . import expanding as EX

CONFIG = Path(os.environ.get("TRILEVEL_FR_CONFIG", C.ROOT / "configs" / "student_family_refit_v1.json"))
NS_MIN = EX.NS_MIN
CONTROL_ROLE = "CONST_FLAT"
REF_C_DEFAULT = 7.5e-8          # seconds per (layer x row) of solve_family, measured on the f4_h120 fold references


def load_config(path: Path | None = None) -> dict:
    return json.loads(Path(path or CONFIG).read_text(encoding="utf-8"))


def exp_config(cfg: dict) -> dict:
    return EX.load_config(C.ROOT / cfg["expanding_config"])


def oracle_cfg(ecfg: dict, o: str) -> dict:
    """The expanding config addressed to Oracle o: its labels and its own frozen BASE+ (paths only)."""
    c = copy.deepcopy(ecfg)
    c["labels"]["oracle"] = o
    c["features"]["feature_set"] = o
    return c


def run_dir(cfg: dict) -> Path:
    d = C.ROOT / cfg["run"]["root"] / cfg["run"]["run_label"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def _j(p: Path):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _rel(p: Path) -> str:
    p = Path(p)
    return p.relative_to(C.ROOT).as_posix() if p.is_relative_to(C.ROOT) else p.as_posix()


def _norm(x):
    return json.loads(json.dumps(x, default=float))


# ------------------------------------------------------------------------------------------------ registry / recipe
def registry(cfg: dict) -> dict:
    """Oracles of the frozen v1 manifest (order kept) with their role; the control is the CONST_FLAT member."""
    plan1 = _j(C.ROOT / cfg["inputs"]["v1_run"] / "plan.json")
    out = {}
    for o, po in plan1["oracles"].items():
        role = CONTROL_ROLE if po.get("role") == "control" else "ORACLE"
        if role == CONTROL_ROLE and o not in cfg.get("control", {}):
            raise RuntimeError(f"{o}: control in the manifest but not in the config")
        out[o] = {"oracle": o, "role": role, "manifest_role": po.get("role"), "f": po["f"], "h_min": int(po["h_min"]),
                  "feature_status": po.get("feature_status"), "features_spec": po["features_spec"],
                  "features_spec_sha256": po["features_spec_sha256"], "n_base": po.get("n_base"),
                  "n_added": po.get("n_added"), "K_calibration": po.get("K_calibration"), "K_eval": po.get("K_eval")}
    return out


def recipe(cfg: dict, ecfg: dict) -> dict:
    """The frozen recipe GRU W16 width 456 depth 2, checked against selected_recipe.json (+ its report copy) and the
    expanding config (training / stopping horizon). The width is NOT re-derived from a feature count."""
    r = cfg["recipe"]
    for src in (cfg["recipe_source"], cfg["recipe_copy"]):
        sr = _j(C.ROOT / src)
        s = sr["spec"]
        if (sr["family"], sr["W"], sr["size"]) != (r["family"], r["L"], r["size"]) or s["width"] != r["width"] or \
                s["depth"] != r["depth"] or s["id"] != r["id"]:
            raise RuntimeError(f"recipe {r} != {src}")
        if _norm(sr["training"]) != _norm(ecfg["training"]):
            raise RuntimeError(f"training of {src} != the expanding config")
        if int(sr["early_stopping"]["max_epochs"]) != int(cfg["calibration"]["lr_horizon_epochs"]):
            raise RuntimeError("LR horizon != the validated max_epochs")
    ca = cfg["calibration"]
    es = ecfg["early_stopping"]
    if (ca["mode"], ca["patience"], ca["min_delta"], ca["max_epochs"]) != (es["mode"], es["patience"],
                                                                           es["min_delta"], es["max_epochs"]):
        raise RuntimeError("calibration stopping != the validated stopping")
    if int(cfg["final_fit"]["lr_horizon_epochs"]) != int(ca["lr_horizon_epochs"]):
        raise RuntimeError("final-fit LR horizon != calibration LR horizon")
    return {"id": r["id"], "family": r["family"], "L": int(r["L"]), "size": r["size"], "width": int(r["width"])}


def es_horizon(cfg: dict) -> dict:
    """Stopping block of the fit signature (= the validated one: identical to the stage-1 fits)."""
    ca = cfg["calibration"]
    return {"monitor": "validation_J", "mode": ca["mode"], "patience": int(ca["patience"]),
            "min_delta": float(ca["min_delta"]), "max_epochs": int(ca["lr_horizon_epochs"])}


# ------------------------------------------------------------------------------------------------ teacher side
def teacher_meta(reg: dict, o: str) -> dict:
    po = reg[o]
    return {"oracle": o, "f": po["f"], "h_eff": max(1, int(po["h_min"]))}


def _K(f, a_ns: int, b_ns: int):
    from ...oracle_family import K_of
    return K_of(f, Fraction(int(b_ns) - int(a_ns), 86_400 * 10 ** 9))


def _reused_reference(cfg: dict, o: str, name: str, g, hz, K, h_eff: int) -> dict | None:
    """An existing exact mtm_v2 reference of the same range from a reuse source, accepted only with the same teacher
    code key, complete, EXACT / TRIVIAL_FLAT, mtm_v2, K, h_eff and a replay of its trades on the grid of the range
    equal to its objective (rel <= 1e-9)."""
    import polars as pl
    from ...replay import replay
    from ..teacher import _trades_of
    key = V.code_hash(V.MOD_TEACHER)
    for src in cfg["references"]["reuse_sources"]:
        fj, fp = C.ROOT / src / f"ref_{name}_{o}.json", C.ROOT / src / f"ref_{name}_{o}.parquet"
        if not (fj.exists() and fp.exists()):
            continue
        r = _j(fj)
        why = []
        if r.get("key") != key:
            why.append("key")
        if not r.get("complete") or r.get("status") not in ("EXACT", "TRIVIAL_FLAT"):
            why.append("status")
        if r.get("terminal_semantics") != "mtm_v2":
            why.append("terminal")
        if r.get("K") != K or int(r.get("h_eff")) != int(h_eff):
            why.append("K / h")
        if why:
            raise RuntimeError(f"reference {fj}: incompatible ({why})")
        tr = _trades_of(pl.read_parquet(fp))
        rep = replay(hz, tr, g.equity0, run_id=f"check_{name}_{o}", terminal="mtm_v2")
        rel = abs(rep.summary["equity_final"] / float(r["objective"]) - 1)
        if not rel <= 1e-9:
            raise RuntimeError(f"reference {fj}: replay on this grid differs (rel {rel:.2e})")
        return dict(r, trades=tr, g=g, hz=hz, reused=True, source=_rel(fp), replay_rel_check=rel)
    return None


def dev_reference(cfg: dict, ecfg: dict, reg: dict, grid, o: str, threads: int, compute: bool = True) -> dict | None:
    """Reference of the whole development [history start, 2026-08-01): own cache name (train_<start>_<end>) ->
    reuse source (calibration name, checked) -> computed (expanding.fold_reference)."""
    oc = oracle_cfg(ecfg, o)
    refdir = C.ROOT / cfg["references"]["cache_dir"]
    r = EX.fold_reference(oc, grid, 0, grid.n, "train", refdir, threads, compute=False)
    if r is not None:
        return dict(r, source="cache")
    tm = teacher_meta(reg, o)
    K = _K(tm["f"], grid.history_ns, grid.holdout_ns)
    if K != reg[o]["K_calibration"]:
        raise RuntimeError(f"{o}: K of the development {K} != manifest K_calibration {reg[o]['K_calibration']}")
    r = _reused_reference(cfg, o, cfg["references"]["reuse_names"]["development"], grid.g, grid.hz, K, tm["h_eff"])
    if r is not None:
        return dict(r, rows=[0, grid.n])
    if not compute:
        return None
    r = EX.fold_reference(oc, grid, 0, grid.n, "train", refdir, threads, compute=True)
    return dict(r, source="computed")


def fold_refs(cfg: dict, ecfg: dict, grid, o: str, folds: list[dict], threads: int, compute: bool = True,
              log=V.log) -> list[dict]:
    """All 18 fold references of Oracle o (train prefix / validation block), computed when missing (CPU)."""
    oc = oracle_cfg(ecfg, o)
    refdir = C.ROOT / cfg["references"]["cache_dir"]
    out = []
    for f in folds:
        te, ve = grid.row(f["train"][1]), grid.row(f["valid"][1])
        for kind, a, b in (("train", 0, te), ("valid", te, ve)):
            ts = time.perf_counter()
            r = EX.fold_reference(oc, grid, a, b, kind, refdir, threads, compute=compute)
            if r is None:
                out.append({"fold": f["fold"], "kind": kind, "rows": [a, b], "status": "MISSING"})
                continue
            if r["status"] not in ("EXACT", "TRIVIAL_FLAT"):
                raise RuntimeError(f"{o} fold {f['fold']} {kind}: status {r['status']}")
            out.append({"fold": f["fold"], "kind": kind, "rows": [a, b], "K": r["K"], "status": r["status"],
                        "n_trades": r["n_trades"], "reused": r["reused"], "seconds": time.perf_counter() - ts,
                        "solver_seconds": r.get("seconds")})
            if log and not r["reused"]:
                log(f"  {o} reference fold {f['fold']} {kind}: K {r['K']} computed {time.perf_counter() - ts:.1f}s")
            del r
    return out


# ------------------------------------------------------------------------------------------------ fold trainer
class FoldModel:
    """One model with its own optimizer, LR schedule (horizon H epochs of its own data), RNG (CPU + CUDA state
    swapped in / out around every epoch) and last.pt, advanced one epoch at a time. Epoch e: permutation
    default_rng([seed, e]); the validation J (optional) is of the actual weights after the epoch. Equivalent to the
    first epochs of es.fit_es of the same recipe / data / horizon (same build, permutation, Stepper, run_pass and
    validation isolation), but stops only when the driver says so. epoch_weights=True (soft-target pilot) also writes
    the model weights after every epoch (ep{e}_model.pt) so that the weights of the selected COMMON epoch exist; the
    default (family refit) writes last.pt only."""

    def __init__(self, rec_recipe: dict, n_rows: int, n_feat: int, tcfg: dict, es: dict, out_dir: Path,
                 signature: dict, step_mode: str, device: str, log=print, epoch_weights: bool = False):
        import torch
        from . import nets as N
        from .es import fit_signature, make_optimizer
        from .train import build
        self.recipe, self.tcfg, self.es, self.mode, self.dev, self.log = rec_recipe, tcfg, es, step_mode, device, log
        self.epoch_weights = bool(epoch_weights)
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.cuda = str(device).startswith("cuda")
        self.seed, self.L, self.n, self.n_feat = int(tcfg["seed"]), int(rec_recipe["L"]), int(n_rows), int(n_feat)
        B = int(tcfg["batch"])
        self.spe = math.ceil(self.n / B)
        self.total = int(es["max_epochs"]) * self.spe
        self.warm = math.ceil(float(tcfg.get("warmup_share", 0.05)) * self.total)
        self.sig = fit_signature(rec_recipe, signature, tcfg, es, step_mode)
        self.model = build(rec_recipe, self.n_feat, self.seed, device)
        self.rng = (torch.get_rng_state(), torch.cuda.get_rng_state() if self.cuda else None)
        mode = step_mode if (self.cuda or step_mode != "device_fused") else "sync_foreach"
        self.opt = make_optimizer(self.model, tcfg["optimizer"], mode, self.cuda)
        self.rec = {"recipe": rec_recipe, "signature": self.sig, "params": N.n_params(self.model),
                    "steps_per_epoch": self.spe, "max_steps": self.total, "warmup_steps": self.warm,
                    "support_rows": self.n, "n_feat": self.n_feat, "epochs_done": 0, "step": 0, "curve": [],
                    "epochs": [], "skipped_steps": 0, "oom_events": 0,
                    "microbatch": int(tcfg.get("microbatch_start", B)), "seed": self.seed, "step_mode": step_mode,
                    "device": torch.cuda.get_device_name(0) if self.cuda else "cpu", "torch": torch.__version__}
        lastp = self.out / "last.pt"
        if lastp.exists():
            ck = torch.load(lastp, map_location=device, weights_only=False)
            if _norm(ck["rec"].get("signature")) != _norm(self.sig):
                raise RuntimeError(f"checkpoint {lastp} has another signature: refusing to resume")
            self.model.load_state_dict(ck["model"])
            self.opt.load_state_dict(ck["opt"])
            self.rec = ck["rec"]
            self.rng = (ck["rng_cpu"].cpu(), ck["rng_cuda"].cpu() if ck.get("rng_cuda") is not None else None)

    def epoch_weights_path(self, e: int) -> Path:
        return self.out / f"ep{int(e)}_model.pt"

    @property
    def epochs_done(self) -> int:
        return int(self.rec["epochs_done"])

    def epoch(self, d, validate=None) -> dict | None:
        """One full pass over d (TrainData of this model's rows), then validate(model) of the actual weights."""
        import torch
        from .es import Stepper, _rng_get, _rng_set, _sync, run_pass, run_validation
        from .train import _atomic_save
        if d.n != self.n or d.n_feat != self.n_feat:
            raise RuntimeError("training data of another shape")
        if int(d.rows.min()) < self.L - 1:
            raise RuntimeError("a training window starts before the first row of the matrix")
        if self.cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        e = self.epochs_done + 1
        if e > int(self.es["max_epochs"]):
            raise RuntimeError(f"epoch {e} beyond the LR horizon {self.es['max_epochs']}")
        _rng_set(self.rng, self.cuda)
        self.model.train(True)
        t0 = time.perf_counter()
        st = Stepper(self.model, d, self.L, self.tcfg, self.mode, self.total, self.warm, int(self.rec["microbatch"]),
                     opt=self.opt, log=self.log)
        st.oom_events = int(self.rec["oom_events"])
        perm_t = torch.as_tensor(np.random.default_rng([self.seed, e]).permutation(d.n), device=self.dev)
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()
        ps = run_pass(st, perm_t, self.rec["step"], e, self.rec["curve"])
        _sync(self.cuda)
        t1 = time.perf_counter()
        vm = run_validation(self.model, validate, self.cuda) if validate is not None else None
        _sync(self.cuda)
        t2 = time.perf_counter()
        self.rng = _rng_get(self.cuda)
        self.rec["step"] += ps["steps"]
        self.rec["skipped_steps"] += ps["skipped"]
        self.rec["oom_events"] = st.oom_events
        self.rec["microbatch"] = st.mb
        self.rec["epochs_done"] = e
        self.rec["epochs"].append({"epoch": e, "train_seconds": t1 - t0, "validation_seconds": t2 - t1,
                                   "samples_per_s": d.n / (t1 - t0),
                                   "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if self.cuda else None,
                                   "train_loss_mean": ps["loss_mean"], "skipped_steps": ps["skipped"],
                                   "lr_last": ps["lr_last"], "validation": vm})
        if self.epoch_weights:          # weights of every epoch (written before last.pt: last.pt at e => ep{e} exists)
            _atomic_save({"model": self.model.state_dict(), "recipe": self.recipe, "epoch": e, "n_feat": self.n_feat,
                          "params": self.rec["params"], "signature": self.sig}, self.epoch_weights_path(e))
        _atomic_save({"model": self.model.state_dict(), "opt": self.opt.state_dict(), "rec": self.rec,
                      "rng_cpu": self.rng[0], "rng_cuda": self.rng[1]}, self.out / "last.pt")
        self.rec["epochs"][-1]["epoch_seconds_total"] = time.perf_counter() - t0
        return vm


def common_stopping(curves: list[list[float]], patience: int, min_delta: float, max_epochs: int) -> dict:
    """Common stopping state from the per-fold validation J of epochs 1..e (only epochs that ALL folds reached).
    The mean of epoch e uses all folds' J of that same epoch; ES state replayed from epoch 1 (deterministic on
    resume). Returns the EarlyStopping state + per-epoch means."""
    from .es import EarlyStopping
    if not curves:
        raise ValueError("no fold")
    e_all = min(len(c) for c in curves)
    st = EarlyStopping(patience, min_delta, max_epochs)
    means = []
    for e in range(1, e_all + 1):
        m = float(np.mean([c[e - 1] for c in curves]))
        means.append(m)
        st.update(e, m)
        if st.s["stopped"]:
            break
    return dict(st.s, means=means, epochs_common=len(means), n_folds=len(curves))


def fold_curves(fms: dict) -> list[list[float]]:
    return [[ep["validation"]["J"] for ep in fms[k].rec["epochs"]] for k in sorted(fms)]


def common_loop(fms: dict, data_of, patience: int, min_delta: float, max_epochs: int, before=None, on_fold=None,
                on_epoch=None, log=None) -> dict:
    """Advance every fold model one epoch at a time (folds in a stable order) until the common stopping on the mean
    validation J of ALL folds at the same epoch stops. A fold whose own J got worse keeps training until the common
    decision. Resume: fold models already at epoch e (an interrupted common epoch) are not advanced again; the common
    state is replayed from the per-fold records. data_of(k) -> (TrainData, validate) of fold k (built per epoch)."""
    cs = common_stopping(fold_curves(fms), patience, min_delta, max_epochs)
    if log and max(fm.epochs_done for fm in fms.values()):
        log(f"resume after common epoch {cs['epochs_common']} (best {cs['best_epoch']}, wait {cs['wait']}; fold "
            f"epochs {[fms[k].epochs_done for k in sorted(fms)]})")
    while not cs["stopped"]:
        e = min(fm.epochs_done for fm in fms.values()) + 1
        for k in sorted(fms):
            fm = fms[k]
            if fm.epochs_done >= e:
                continue
            if before:
                before(k, e)
            d, validate = data_of(k)
            vm = fm.epoch(d, validate)
            del d, validate
            if on_fold:
                on_fold(k, e, vm, fm)
        cs = common_stopping(fold_curves(fms), patience, min_delta, max_epochs)
        if on_epoch:
            on_epoch(e, cs)
    return cs


# ------------------------------------------------------------------------------------------------ calibration
def stage1_reuse(cfg: dict, ecfg: dict, o: str, fold_inputs: list, rcp: dict, es: dict) -> dict:
    """Calibration of Oracle o from the saved stage-1 curves, accepted only when every fold's saved fit has the same
    fold input signature as recomputed now, the same recipe / training / stopping horizon / step mode, is complete,
    and all 9 folds recorded the epochs needed by the common rule. Nothing is retrained."""
    from .es import fit_signature
    ru = cfg["calibration"]["reuse"].get(o)
    if ru is None:
        return {"ok": False, "reason": "no reuse source configured"}
    src = C.ROOT / ru["source"]
    curves, srcs, why = [], [], []
    for fi in fold_inputs:
        k = fi.fold["fold"]
        p = src / f"fold{k}" / ru["spec"] / "train.json"
        inp = _j(src / f"fold{k}" / "inputs.json")
        r = _j(p)
        if r is None or inp is None or not r.get("complete"):
            why.append(f"fold {k}: no complete fit")
            continue
        if _norm(inp["signature"]) != _norm(fi.signature):
            why.append(f"fold {k}: fold input signature differs")
        want = fit_signature(rcp, fi.signature, ecfg["training"], es, ecfg["training"]["step_mode"])
        got = dict(r["signature"])
        if _norm(got) != _norm(want):
            why.append(f"fold {k}: fit signature differs (recipe / training / stopping horizon / torch / amp)")
        if r["recipe"]["width"] != rcp["width"] or r["recipe"]["family"] != rcp["family"] or \
                int(r["recipe"]["L"]) != rcp["L"]:
            why.append(f"fold {k}: recipe")
        if int(r["max_steps"]) != int(es["max_epochs"]) * int(r["steps_per_epoch"]):
            why.append(f"fold {k}: LR horizon")
        curves.append([float(ep["validation"]["J"]) for ep in r["epochs"]])
        srcs.append({"fold": k, "train_json": _rel(p), "sha256": C.sha(p), "epochs_recorded": len(r["epochs"]),
                     "torch": got.get("torch")})
    if why:
        return {"ok": False, "reason": why}
    cs = common_stopping(curves, int(es["patience"]), float(es["min_delta"]), int(es["max_epochs"]))
    if not cs["stopped"]:
        return {"ok": False, "reason": f"only {cs['epochs_common']} epochs recorded by all folds: the common rule "
                                       f"has not stopped (would need new fold epochs)"}
    return {"ok": True, "curves": curves, "stopping": cs, "sources": srcs}


def _curve_rows(fms: dict) -> dict:
    return {str(k): [{"epoch": ep["epoch"], **{m: ep["validation"][m] for m in ("J", "L_position", "F1_TOL5",
                                                                                  "error_rows", "events_pred")},
                      "train_loss_mean": ep["train_loss_mean"], "seconds": ep.get("epoch_seconds_total")}
                     for ep in fm.rec["epochs"]] for k, fm in fms.items()}


def calibrate(cfg: dict, ecfg: dict, grid, feat, o: str, folds: list[dict], rcp: dict, es: dict, od: Path,
              status, threads: int) -> dict:
    """Common 9-fold epoch calibration of Oracle o (or the checked stage-1 reuse). Writes calibration.json."""
    import torch
    from .train import TrainData
    cj = od / "calibration.json"
    old = _j(cj)
    if old and old.get("complete"):
        return old
    t0 = time.perf_counter()
    oc = oracle_cfg(ecfg, o)
    refdir = C.ROOT / cfg["references"]["cache_dir"]
    fis = []
    for f in folds:
        fi = EX.FoldInputs(oc, grid, feat, f, refdir, threads, compute=False)
        atomic_write_json(dict(fi.counts, signature=fi.signature), od / "calibration" / f"fold{f['fold']}" / "inputs.json")
        fis.append(fi)
    prep_s = time.perf_counter() - t0
    reuse = stage1_reuse(cfg, ecfg, o, fis, rcp, es) if o in cfg["calibration"]["reuse"] else None
    if reuse is not None and reuse["ok"]:
        cs = reuse["stopping"]
        out = {"oracle": o, "complete": True, "source": "reused_stage1", "reuse": {k: reuse[k] for k in ("sources",)},
               "reuse_source": cfg["calibration"]["reuse"][o]["source"], "stopping": cs,
               "selected_epochs": int(cs["best_epoch"]), "mean_J_selected": float(cs["best"]),
               "fold_J_selected": [c[cs["best_epoch"] - 1] for c in reuse["curves"]],
               "curves_J": reuse["curves"],
               "mean_of_per_fold_best_J": float(np.mean([min(c[:]) for c in reuse["curves"]])),
               "per_fold_best_note": "mean of each fold's own best epoch over ALL its recorded epochs (the stage-1 "
                                     "comparison statistic, individual stopping): not the common-epoch rule",
               "fold_signatures": {str(fi.fold["fold"]): fi.signature for fi in fis}, "new_fold_epochs": 0,
               "seconds": {"prep": prep_s, "train": 0.0}, "t": V.now()}
        atomic_write_json(out, cj)
        V.log(f"{o}: calibration reused from stage 1: mean J per epoch {[round(m, 5) for m in cs['means']]} -> "
              f"{out['selected_epochs']} epoch(s)")
        return out
    if reuse is not None:
        V.log(f"{o}: stage-1 reuse refused: {reuse['reason']}")
    fms = {}
    for fi in fis:
        k = fi.fold["fold"]
        fms[k] = FoldModel(rcp, len(fi.rows), fi.Xn.shape[1], ecfg["training"], es,
                           od / "calibration" / f"fold{k}", fi.signature, ecfg["training"]["step_mode"], "cuda",
                           log=V.log)
    pat, md, E_cap = (int(cfg["calibration"]["patience"]), float(cfg["calibration"]["min_delta"]),
                      int(cfg["calibration"]["max_epochs"]))
    t_tr = time.perf_counter()
    by = {fi.fold["fold"]: fi for fi in fis}

    def data_of(k):
        d = TrainData(by[k].Xn, by[k].rows, by[k].y, "cuda")
        return d, by[k].validate_fn(grid, d.X)

    def on_fold(k, e, vm, fm):
        V.log(f"  {o} fold {k} epoch {e}: val J {vm['J']:.5f} ({fm.rec['epochs'][-1]['epoch_seconds_total']:.1f}s)")
        torch.cuda.empty_cache()

    def on_epoch(e, cs):
        atomic_write_json({"oracle": o, "complete": False, "stopping": cs, "curves": _curve_rows(fms), "t": V.now()},
                          od / "calibration_state.json")
        status.update(oracle=o, step="calibration", epoch=e, mean_J=cs["means"], best_epoch=cs["best_epoch"],
                      wait=cs["wait"])
        V.log(f"{o}: common epoch {e}: mean J {cs['means'][-1]:.6f} best {cs['best']:.6f}@{cs['best_epoch']} "
              f"wait {cs['wait']}/{pat}")

    def before(k, e):
        status.update(oracle=o, step="calibration", fold=k, epoch=e)
    cs = common_loop(fms, data_of, pat, md, E_cap, before=before, on_fold=on_fold, on_epoch=on_epoch,
                     log=lambda m: V.log(f"{o}: {m}"))
    cv = fold_curves(fms)
    out = {"oracle": o, "complete": True, "source": "computed", "stopping": cs,
           "selected_epochs": int(cs["best_epoch"]), "mean_J_selected": float(cs["best"]),
           "fold_J_selected": [c[cs["best_epoch"] - 1] for c in cv], "curves_J": cv, "curves": _curve_rows(fms),
           "mean_of_per_fold_best_J": float(np.mean([min(c) for c in cv])),
           "per_fold_best_note": "mean of each fold's own best epoch within the common run (individual-stopping "
                                 "statistic, for comparison only): not the common-epoch rule",
           "params": next(iter(fms.values())).rec["params"],
           "fold_signatures": {str(fi.fold["fold"]): fi.signature for fi in fis},
           "new_fold_epochs": int(sum(fm.epochs_done for fm in fms.values())),
           "seconds": {"prep": prep_s, "train": time.perf_counter() - t_tr,
                       "fold_epochs": {str(k): [ep.get("epoch_seconds_total") for ep in fm.rec["epochs"]]
                                       for k, fm in fms.items()}},
           "t": V.now()}
    atomic_write_json(out, cj)
    del fms, fis
    torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------------------------------------ final fit
def final_inputs(cfg: dict, ecfg: dict, reg: dict, grid, feat, o: str, threads: int) -> dict:
    """Labels / support / preprocessing of the whole development (reference ending 2026-08-01)."""
    from . import labels as LB
    from . import prep as PP
    r = dev_reference(cfg, ecfg, reg, grid, o, threads, compute=False)
    if r is None:
        raise RuntimeError(f"{o}: development reference missing")
    side = LB.reference_side(grid.g, r["trades"])
    rows = LB.support_rows(grid.g.n, grid.g.L, grid.warm)
    y = LB.position_labels(side, rows)
    if not LB.check_label_end(grid.minutes, rows, grid.holdout_ns):
        raise RuntimeError("a training label reaches the holdout")
    pp = PP.fit(feat.X, rows)
    Xn = PP.apply(feat.X, pp)
    ysha = hashlib.sha256(np.ascontiguousarray(rows).tobytes() + np.ascontiguousarray(y).tobytes()).hexdigest()[:16]
    sig = {"protocol_version": cfg["protocol_version"], "kind": "final_fit", "oracle_files": o,
           "range": [C.ns_iso(grid.history_ns), C.ns_iso(grid.holdout_ns)], "features_sha": feat.sha(grid.n),
           "feature_columns_sha": hashlib.sha256("|".join(feat.names).encode()).hexdigest()[:16],
           "preprocessing_sha": PP.sha(pp), "rows_labels_sha": ysha,
           "train_reference": {k: r.get(k) for k in ("K", "h_eff", "key", "objective")}}
    cnt = {"support_rows": int(len(rows)), "first_row": int(rows[0]), "last_row": int(rows[-1]),
           "first_decision_utc": C.ns_iso(int(grid.minutes[rows[0]]) * NS_MIN),
           "last_label_minute_utc": C.ns_iso(int(grid.minutes[rows[-1] + 1]) * NS_MIN),
           "class_rows": {nm: int((y == c).sum()) for c, nm in enumerate(LB.CLASS_NAMES)},
           "label_changes": int((np.diff(side[rows[0]:rows[-1] + 2].astype(np.int64)) != 0).sum()),
           "reference": {"source": r.get("source"), "K": r["K"], "h_eff": r["h_eff"], "status": r["status"],
                         "n_trades": r["n_trades"], "objective": r["objective"], "log_opt": r.get("log_opt"),
                         "key": r["key"]}}
    return {"rows": rows, "y": y, "side": side, "pp": pp, "Xn": Xn, "signature": sig, "counts": cnt}


def final_fit(cfg: dict, ecfg: dict, rcp: dict, es: dict, fi: dict, E: int, od: Path, status, o: str) -> dict:
    """A new GRU W16 on the whole development for exactly E epochs (horizon es['max_epochs']); model.pt = the
    weights after epoch E (no checkpoint selection), with preprocessing and column spec."""
    import torch
    from . import prep as PP
    from .train import TrainData, _atomic_save
    fd = od / "final"
    fj = fd / "final.json"
    from .es import fit_signature
    old = _j(fj)
    if old and old.get("complete"):
        want = fit_signature(rcp, dict(fi["signature"], epochs=E), ecfg["training"], es, ecfg["training"]["step_mode"])
        if _norm(old["signature"]) != _norm(want):
            raise RuntimeError(f"{fj}: finished final fit of another signature")
        return old
    t0 = time.perf_counter()
    d = TrainData(fi["Xn"], fi["rows"], fi["y"], "cuda")
    fm = FoldModel(rcp, d.n, d.n_feat, ecfg["training"], es, fd, dict(fi["signature"], epochs=E),
                   ecfg["training"]["step_mode"], "cuda", log=V.log)
    if fm.epochs_done > E:
        raise RuntimeError(f"{fd}: checkpoint beyond the selected {E} epochs")
    while fm.epochs_done < E:
        status.update(oracle=o, step="final_fit", epoch=fm.epochs_done + 1, epochs_selected=E)
        fm.epoch(d, None)
        ep = fm.rec["epochs"][-1]
        V.log(f"  {o} final fit epoch {ep['epoch']}/{E} (horizon {es['max_epochs']}): loss {ep['train_loss_mean']:.5f} "
              f"lr_last {ep['lr_last']:.2e} {ep['epoch_seconds_total']:.1f}s")
    fm.model.eval()
    mp = fd / "model.pt"
    _atomic_save({"model": fm.model.state_dict(), "recipe": rcp, "n_feat": d.n_feat, "params": fm.rec["params"],
                  "epochs": E, "lr_horizon_epochs": int(es["max_epochs"]), "signature": fm.sig}, mp)
    np.savez(fd / "preprocessing.npz", median=fi["pp"]["median"], mean=fi["pp"]["mean"], scale=fi["pp"]["scale"])
    atomic_write_json(PP.to_json(fi["pp"], fi["names"]), fd / "preprocessing.json")
    # diagnostic only (never a selection criterion): J of the final weights on the training range
    from . import evaluate as EVA
    from .predict import predict_scores, target_sides
    t1 = time.perf_counter()
    sides = target_sides(predict_scores(fm.model, d.X, fi["rows"]))
    r0 = int(fi["rows"][0])
    pos = EVA.raw_positions(EVA.full_targets(fi["g"].n, fi["rows"], sides), fi["g"].exe, r0, fi["g"].L)
    tm = EX.metrics_summary(EVA.compare(fi["side"], pos, fi["minutes"], r0, fi["g"].L), sides)
    rec = {k: v for k, v in fm.rec.items() if k != "curve"}
    out = {"oracle": o, "complete": True, "signature": fm.sig, "epochs": E, "lr_horizon_epochs": int(es["max_epochs"]),
           "warmup_steps": fm.warm, "max_steps_horizon": fm.total, "steps_done": fm.rec["step"],
           "params": fm.rec["params"], "n_feat": d.n_feat, "columns": fi["names"], "counts": fi["counts"],
           "model": {"file": _rel(mp), "sha256": C.sha(mp)},
           "preprocessing": {"file": _rel(fd / "preprocessing.npz"), "sha256": C.sha(fd / "preprocessing.npz"),
                             "json": _rel(fd / "preprocessing.json"), "sha": PP.sha(fi["pp"])},
           "record": rec, "train_range_metrics_diagnostic": tm, "seconds": {"fit": t1 - t0,
                                                                             "diagnostic": time.perf_counter() - t1},
           "t": V.now()}
    atomic_write_json(out, fj)
    del d, fm
    torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------------------------------------ control
def control_check(cfg: dict, ecfg: dict, reg: dict, grid, o: str, folds: list[dict], threads: int) -> dict:
    """CONST_FLAT control: K = 0 on every range -> every reference (folds, development) is trivially FLAT; verified
    from the references themselves (side series all FLAT). No network."""
    from . import labels as LB
    fr = fold_refs(cfg, ecfg, grid, o, folds, threads, compute=True, log=None)
    if any(x["status"] != "TRIVIAL_FLAT" or x["n_trades"] != 0 or x["K"] != 0 for x in fr):
        raise RuntimeError(f"{o}: a fold reference of the control is not trivially FLAT")
    r = dev_reference(cfg, ecfg, reg, grid, o, threads, compute=True)
    side = LB.reference_side(grid.g, r["trades"])
    if r["n_trades"] != 0 or np.any(side != 0):
        raise RuntimeError(f"{o}: development labels of the control are not constant FLAT")
    return {"oracle": o, "role": CONTROL_ROLE, "fold_references": fr, "development_reference": r.get("source"),
            "labels_constant_flat": True, "label_rows_checked": int(grid.g.L + 1) + sum(
                x["rows"][1] - x["rows"][0] for x in fr), "network": None}


# ------------------------------------------------------------------------------------------------ plan / cost
def ref_cost_constant(cfg: dict) -> float:
    """Seconds per (layer x row) of the exact solver from the cached f4_h120 fold references (else the default)."""
    refdir = C.ROOT / cfg["references"]["cache_dir"]
    xs = []
    for fj in refdir.glob("ref_train_*_f4_h120.json"):
        r = _j(fj)
        a, b = fj.stem.split("_")[2:4]
        n = (C.iso_to_ns(_iso_compact(b)) - C.iso_to_ns(_iso_compact(a))) // NS_MIN
        if r.get("K"):
            xs.append(r["seconds"] / (r["K"] * n))
    return float(np.median(xs)) if xs else REF_C_DEFAULT


def _iso_compact(s: str) -> str:
    return f"{s[0:4]}-{s[4:6]}-{s[6:8]}T{s[9:11]}:{s[11:13]}:{s[13:15]}Z"


def gpu_rate(ecfg: dict) -> dict:
    """Measured seconds per (support row x epoch) of GRU W16 L in stage 1 (training + validation + checkpoint)."""
    src = C.ROOT / ecfg["run"]["root"] / "compare" / "stage1_20261112"
    xs, vs = [], []
    for k in range(9):
        r = _j(src / f"fold{k}" / "GRU__W16__L" / "train.json")
        if r:
            for ep in r["epochs"]:
                xs.append(ep["epoch_seconds_total"] / r["support_rows"])
                vs.append(ep["validation_seconds"])
    return {"s_per_row_epoch": float(np.median(xs)), "validation_s_median": float(np.median(vs)),
            "source": _rel(src), "n_feat": 57}


def build_plan(cfg: dict) -> dict:
    """Registry -> per-Oracle plan with references (cache / reuse / missing), calibration reuse, cost estimate.
    Reads development-side metadata only (holdout reference files are checked for existence + K, never loaded)."""
    ecfg = exp_config(cfg)
    reg = registry(cfg)
    rcp = recipe(cfg, ecfg)
    folds = EX.folds_of(ecfg)
    n_f = len(folds)
    if n_f != int(cfg["calibration"]["n_folds"]):
        raise RuntimeError(f"{n_f} folds != {cfg['calibration']['n_folds']}")
    P = ecfg["periods"]
    hist_ns, dev_ns, hold_ns = (C.iso_to_ns(P[k]) for k in ("history_start", "development_start", "holdout_start"))
    hold_end = C.iso_to_ns(cfg["periods"]["holdout"][1])
    warm = int(P["warmup_minutes"])
    refdir = C.ROOT / cfg["references"]["cache_dir"]
    key = V.code_hash(V.MOD_TEACHER)
    cref = ref_cost_constant(cfg)
    gr = gpu_rate(ecfg)
    from . import nets as N
    oracles = []
    n_dev = (hold_ns - hist_ns) // NS_MIN
    for o, po in reg.items():
        spec = _j(C.ROOT / po["features_spec"])
        if C.sha(C.ROOT / po["features_spec"]) != po["features_spec_sha256"]:
            raise RuntimeError(f"{o}: feature spec sha256")
        nf = len(spec["columns"])
        tm = teacher_meta(reg, o)
        refs = []
        for f in folds:
            for kind, a, b in (("train", hist_ns, f["train"][1]), ("valid", f["valid"][0], f["valid"][1])):
                K = _K(tm["f"], a, b)
                nm = f"{kind}_{C.ns_iso(a).replace(':', '').replace('-', '')}_{C.ns_iso(b).replace(':', '').replace('-', '')}"
                fj = refdir / f"ref_{nm}_{o}.json"
                r = _j(fj) if fj.exists() and (refdir / f"ref_{nm}_{o}.parquet").exists() else None
                ok = bool(r and r.get("key") == key and r.get("complete") and r.get("K") == K and
                          int(r.get("h_eff")) == tm["h_eff"])
                n = (b - a) // NS_MIN
                est = 0.0 if ok else (cref * K * n if K else (2.0 if K is None else 0.0))
                refs.append({"fold": f["fold"], "kind": kind, "K": K, "rows": int(n), "cached": ok,
                             "est_seconds": est})
        Kd = _K(tm["f"], hist_ns, hold_ns)
        dev_src = None
        nm_dev = f"train_{C.ns_iso(hist_ns).replace(':', '').replace('-', '')}_{C.ns_iso(hold_ns).replace(':', '').replace('-', '')}"
        if (refdir / f"ref_{nm_dev}_{o}.json").exists():
            dev_src = _rel(refdir / f"ref_{nm_dev}_{o}.json")
        else:
            for src in cfg["references"]["reuse_sources"]:
                fj = C.ROOT / src / f"ref_{cfg['references']['reuse_names']['development']}_{o}.json"
                if fj.exists():
                    r = _j(fj)
                    if r.get("key") == key and r.get("complete") and r.get("K") == Kd and \
                            int(r.get("h_eff")) == tm["h_eff"] and r.get("status") in ("EXACT", "TRIVIAL_FLAT"):
                        dev_src = _rel(fj)
                        break
        Kh = _K(tm["f"], hold_ns, hold_end)
        hold_src = None
        for src in cfg["references"]["reuse_sources"]:
            fj = C.ROOT / src / f"ref_{cfg['references']['reuse_names']['holdout']}_{o}.json"
            if fj.exists():
                r = _j(fj)
                if r.get("key") == key and r.get("complete") and r.get("K") == Kh and int(r.get("h_eff")) == tm["h_eff"]:
                    hold_src = _rel(fj)
                    break
        n_hold = (hold_end - hold_ns) // NS_MIN
        dev_est = 0.0 if dev_src else (cref * Kd * n_dev if Kd else 2.0)
        hold_est = 0.0 if hold_src else (cref * Kh * n_hold if Kh else 1.0)
        is_ctrl = po["role"] == CONTROL_ROLE
        params = None if is_ctrl else N.count(rcp["family"], rcp["L"], rcp["width"], nf)
        reuse = o in cfg["calibration"]["reuse"]
        rows_f = [(f["train"][1] - dev_ns) // NS_MIN for f in folds]
        rows_full = int(n_dev - warm)
        sc = {}
        if not is_ctrl:
            for nm, Ec, Ef in (("stop_after_4_select_1", 4, 1), ("stop_after_6_select_3", 6, 3), ("cap_15", 15, 15)):
                cal = 0.0 if reuse else gr["s_per_row_epoch"] * sum(rows_f) * Ec
                sc[nm] = {"calibration_s": cal, "final_s": gr["s_per_row_epoch"] * rows_full * Ef,
                          "new_fold_models": 0 if reuse else n_f, "new_fold_epochs": 0 if reuse else n_f * Ec}
        oracles.append({"oracle": o, "role": po["role"], "f": po["f"], "h_min": po["h_min"], "h_eff": tm["h_eff"],
                        "features_spec": po["features_spec"], "features_spec_sha256": po["features_spec_sha256"],
                        "feature_status": po["feature_status"], "n_features": nf, "n_base": po["n_base"],
                        "n_added": po["n_added"], "params": params,
                        "fold_references": refs, "fold_refs_cached": sum(r["cached"] for r in refs),
                        "fold_refs_missing": sum(not r["cached"] for r in refs),
                        "fold_refs_est_s": float(sum(r["est_seconds"] for r in refs)),
                        "development_reference": {"K": Kd, "source": dev_src, "est_s": dev_est},
                        "holdout_reference": {"K": Kh, "source": hold_src, "est_s": hold_est},
                        "calibration": "CONST_FLAT (no network)" if is_ctrl else (
                            "reuse stage-1 curves if fully compatible" if reuse else "new 9-fold common calibration"),
                        "train_rows_folds": [int(x) for x in rows_f], "train_rows_full": rows_full,
                        "gpu_scenarios": sc})
    ctrl = [x for x in oracles if x["role"] == CONTROL_ROLE]
    prop = [x for x in oracles if x["role"] != CONTROL_ROLE]
    # order: reused calibration first (pipeline check), then ascending reference cost
    order = [x["oracle"] for x in ctrl] + [x["oracle"] for x in sorted(
        prop, key=lambda x: (0 if x["oracle"] in cfg["calibration"]["reuse"] else 1,
                             x["fold_refs_est_s"] + x["development_reference"]["est_s"], x["oracle"]))]
    tot = {nm: {"gpu_s": sum(x["gpu_scenarios"][nm]["calibration_s"] + x["gpu_scenarios"][nm]["final_s"] for x in prop),
                "new_fold_models": sum(x["gpu_scenarios"][nm]["new_fold_models"] for x in prop),
                "new_fold_epochs": sum(x["gpu_scenarios"][nm]["new_fold_epochs"] for x in prop)}
           for nm in ("stop_after_4_select_1", "stop_after_6_select_3", "cap_15")}
    return {"protocol_version": cfg["protocol_version"], "recipe": rcp, "n_oracles": len(prop), "n_controls": len(ctrl),
            "controls": [x["oracle"] for x in ctrl], "order": order, "folds": [[f["fold"], f["train_utc"],
                                                                                f["valid_utc"]] for f in folds],
            "n_final_fits": len(prop), "teacher_key": key, "ref_cost_s_per_layer_row": cref, "gpu_rate": gr,
            "cpu_reference_s": {"folds": sum(x["fold_refs_est_s"] for x in oracles),
                                "development": sum(x["development_reference"]["est_s"] for x in oracles),
                                "holdout_phase_B": sum(x["holdout_reference"]["est_s"] for x in oracles)},
            "gpu_totals": tot, "oracles": oracles}


def plan_markdown(p: dict) -> str:
    L = ["# Studenci per Oracle — plan i kosztorys (protokół student_family_refit_v1)", "",
         f"Receptura: {p['recipe']['id']} (szerokość {p['recipe']['width']}, 2 warstwy). Właściwe Oracle'e: "
         f"{p['n_oracles']}, kontrola CONST_FLAT: {', '.join(p['controls'])}. Końcowe fity: {p['n_final_fits']}.",
         f"Foldy: {len(p['folds'])} (pierwsza walidacja {p['folds'][0][2][0]}, ostatnia {p['folds'][-1][2]}).",
         f"Koszt solvera: {p['ref_cost_s_per_layer_row']:.2e} s / (warstwa × wiersz) (mediana referencji foldów f4_h120); "
         f"GPU: {p['gpu_rate']['s_per_row_epoch'] * 1e6:.1f} µs / (wiersz × epoka) GRU W16 L etapu 1 (57 cech).", "",
         "| Oracle | rola | cechy | parametry | ref. foldów brak / 18 | szac. CPU foldów | ref. developmentu | ref. holdoutu | kalibracja |",
         "|---|---|---:|---:|---:|---:|---|---|---|"]
    for o in p["order"]:
        x = next(y for y in p["oracles"] if y["oracle"] == o)
        dr = x["development_reference"]
        hr = x["holdout_reference"]
        L.append(f"| {o} | {x['role']} | {x['n_features']} | {x['params'] or '—'} | {x['fold_refs_missing']} | "
                 f"{x['fold_refs_est_s'] / 60:.1f} min | {'cache/reuse' if dr['source'] else 'LICZYĆ (%.0f min)' % (dr['est_s'] / 60)} | "
                 f"{'reuse' if hr['source'] else 'LICZYĆ w fazie B (%.1f min)' % (hr['est_s'] / 60)} | {x['calibration']} |")
    c = p["cpu_reference_s"]
    L += ["", f"CPU (przed treningiem GPU danego Oracle'a, nigdy równolegle): referencje foldów ≈ {c['folds'] / 3600:.2f} h, "
          f"development ≈ {c['development'] / 3600:.2f} h; faza B (holdout) ≈ {c['holdout_phase_B'] / 60:.1f} min.", "",
          "| scenariusz GPU | nowe modele foldów | nowe epoki foldów | czas GPU |", "|---|---:|---:|---:|"]
    for nm, t in p["gpu_totals"].items():
        L.append(f"| {nm} | {t['new_fold_models']} | {t['new_fold_epochs']} | {t['gpu_s'] / 3600:.2f} h |")
    L += ["", "Scenariusze: wspólny stopping po 4 epokach z wyborem 1 (jak f4_h120), po 6 z wyborem 3, pułap 15 "
          "(15 epok kalibracji i 15 epok końcowego fitu). Liczba cech zmienia głównie projekcję wejścia GRU — koszt "
          "przeskalowany tylko liczbą wierszy. Szacunek, nie limit czasu."]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ status
class Status:
    def __init__(self, path: Path, plan: dict):
        self.path, self.plan, self.t0 = path, plan, time.time()
        old = _j(path) or {}
        self.done = old.get("done_oracles", {})
        self.cur = {}
        self.phase = "start"

    def update(self, **kw):
        self.cur.update(kw)
        self.write()

    def write(self):
        n_tot = len(self.plan["order"])
        atomic_write_json({"t": V.now(), "pid": os.getpid(), "phase": self.phase, "elapsed_s": time.time() - self.t0,
                           "active": self.cur, "done": len(self.done), "total": n_tot,
                           "done_oracles": self.done}, self.path)


# ------------------------------------------------------------------------------------------------ phase A driver
def _git() -> dict:
    return EX._git()


def manifest_path(cfg: dict) -> Path:
    return run_dir(cfg) / "frozen_manifest.json"


def run_fit(cfg: dict, threads: int) -> dict:
    """PHASE A: development only. Per Oracle (plan order): references on the CPU (all 18 fold paths + the
    development path) -> calibration on the GPU (or checked reuse) -> final fit; then the frozen manifest."""
    import torch
    from .inputs import audit
    if cfg.get("approval", {}).get("approved") is not True:
        raise SystemExit("refit refused: not approved in the config")
    if not torch.cuda.is_available():
        raise SystemExit("refit refused: CUDA not available (approved backend device_fused on the GPU)")
    rd = run_dir(cfg)
    if manifest_path(cfg).exists():
        V.log(f"phase A already frozen: {manifest_path(cfg)}")
        return _j(manifest_path(cfg))
    ecfg = exp_config(cfg)
    reg = registry(cfg)
    rcp = recipe(cfg, ecfg)
    es = es_horizon(cfg)
    plan = build_plan(cfg)
    cfg_sha = C.sha(CONFIG)
    gi = _git()
    old = _j(rd / "plan.json")
    if old is not None and (old["order"] != plan["order"] or _norm(old["recipe"]) != _norm(plan["recipe"]) or
                            old["config_sha256"] != cfg_sha):
        raise SystemExit(f"{rd / 'plan.json'}: an existing plan of another scope / config: refusing")
    starts = _j(rd / "starts.json") or []
    starts.append({"t": V.now(), "pid": os.getpid(), "git": gi, "config_sha256": cfg_sha, "phase": "A"})
    atomic_write_json(starts, rd / "starts.json")
    if old is None:
        atomic_write_json(dict(plan, config=_rel(CONFIG), config_sha256=cfg_sha, git_first=gi,
                               expanding_config_sha256=C.sha(C.ROOT / cfg["expanding_config"]), t=V.now()),
                          rd / "plan.json")
    elif old.get("expanding_config_sha256") != C.sha(C.ROOT / cfg["expanding_config"]):
        raise SystemExit("the expanding config changed after the plan was written")
    st = Status(rd / "status.json", plan)
    st.phase = "A_data"
    st.write()
    t0 = time.perf_counter()
    grid = EX.DevGrid(ecfg)
    folds = EX.folds_of(ecfg)
    V.log(f"phase A: development grid {grid.n} rows ({grid.seconds:.1f}s); {plan['n_oracles']} Oracles + "
          f"{plan['n_controls']} control; order {plan['order']}")
    times = _j(rd / "times_A.json") or {"oracles": {}}
    times.setdefault("t_start", V.now())
    for o in plan["order"]:
        od = rd / "oracles" / o
        od.mkdir(parents=True, exist_ok=True)
        to = times["oracles"].setdefault(o, {})
        if reg[o]["role"] == CONTROL_ROLE:
            if not (od / "control.json").exists():
                st.phase = "A_control"
                st.update(oracle=o, step="references")
                atomic_write_json(dict(control_check(cfg, ecfg, reg, grid, o, folds, threads), t=V.now()),
                                  od / "control.json")
            st.done[o] = {"role": CONTROL_ROLE, "labels_constant_flat": True}
            st.write()
            continue
        if (od / "final" / "final.json").exists() and (_j(od / "final" / "final.json") or {}).get("complete"):
            fj = _j(od / "final" / "final.json")
            st.done[o] = {"selected_epochs": fj["epochs"], "params": fj["params"]}
            continue
        # --- references (CPU) before any GPU work of this Oracle
        st.phase = "A_references"
        st.update(oracle=o, step="references")
        ts = time.perf_counter()
        fr = fold_refs(cfg, ecfg, grid, o, folds, threads, compute=True)
        dr = dev_reference(cfg, ecfg, reg, grid, o, threads, compute=True)
        to["references_s"] = to.get("references_s", 0.0) + time.perf_counter() - ts
        atomic_write_json({"oracle": o, "fold_references": fr,
                           "development_reference": {k: dr.get(k) for k in ("source", "K", "h_eff", "status", "n_trades",
                                                                             "objective", "log_opt", "key", "seconds",
                                                                             "replay_rel_check")},
                           "t": V.now()}, od / "references.json")
        del dr
        # --- data of this Oracle (its own frozen BASE+, development table only)
        feat = EX.DevFeatures(oracle_cfg(ecfg, o), grid)
        au = audit(feat)
        if len(feat.names) != next(x for x in plan["oracles"] if x["oracle"] == o)["n_features"]:
            raise RuntimeError(f"{o}: feature count")
        # --- calibration (GPU)
        st.phase = "A_calibration"
        ts = time.perf_counter()
        cal = calibrate(cfg, ecfg, grid, feat, o, folds, rcp, es, od, st, threads)
        to["calibration_s"] = to.get("calibration_s", 0.0) + time.perf_counter() - ts
        E = int(cal["selected_epochs"])
        # --- final fit (GPU)
        st.phase = "A_final_fit"
        ts = time.perf_counter()
        fi = final_inputs(cfg, ecfg, reg, grid, feat, o, threads)
        fi.update(names=feat.names, g=grid.g, minutes=grid.minutes)
        ff = final_fit(cfg, ecfg, rcp, es, fi, E, od, st, o)
        to["final_fit_s"] = to.get("final_fit_s", 0.0) + time.perf_counter() - ts
        atomic_write_json({"oracle": o, "audit": au, "provenance": feat.provenance(),
                           "features_spec": feat.spec_path, "features_spec_sha256": feat.spec_sha256,
                           "features_sha_development": feat.sha(grid.n), "n_features": len(feat.names)},
                          od / "inputs.json")
        st.done[o] = {"selected_epochs": E, "mean_J_selected": cal["mean_J_selected"], "params": ff["params"],
                      "calibration_source": cal["source"], "new_fold_epochs": cal["new_fold_epochs"]}
        st.cur = {}
        st.write()
        atomic_write_json(times, rd / "times_A.json")
        V.log(f"{o}: done (calibration {cal['source']}, {E} epoch(s), mean J {cal['mean_J_selected']:.6f}, "
              f"params {ff['params']})")
        del feat, fi
        torch.cuda.empty_cache()
    times["t_end"] = V.now()
    times["wall_s_this_start"] = time.perf_counter() - t0
    atomic_write_json(times, rd / "times_A.json")
    man = freeze(cfg, plan, reg)
    st.phase = "A_frozen"
    st.write()
    return man


def freeze(cfg: dict, plan: dict, reg: dict) -> dict:
    """Frozen manifest of every model (written once; phase B refuses without it and checks every file sha256)."""
    rd = run_dir(cfg)
    rows = []
    for o in plan["order"]:
        od = rd / "oracles" / o
        if reg[o]["role"] == CONTROL_ROLE:
            c = _j(od / "control.json")
            if not c or not c.get("labels_constant_flat"):
                raise RuntimeError(f"{o}: control not verified")
            rows.append({"oracle": o, "role": CONTROL_ROLE, "model": "CONST_FLAT", "control": _rel(od / "control.json"),
                         "control_sha256": C.sha(od / "control.json")})
            continue
        ff, cal, inp = _j(od / "final" / "final.json"), _j(od / "calibration.json"), _j(od / "inputs.json")
        if not (ff and ff.get("complete") and cal and cal.get("complete") and inp):
            raise RuntimeError(f"{o}: not finished: cannot freeze")
        if C.sha(C.ROOT / ff["model"]["file"]) != ff["model"]["sha256"]:
            raise RuntimeError(f"{o}: model file changed")
        rows.append({"oracle": o, "role": "ORACLE", "features_spec": inp["features_spec"],
                     "features_spec_sha256": inp["features_spec_sha256"], "n_features": inp["n_features"],
                     "features_sha_development": inp["features_sha_development"], "columns": ff["columns"],
                     "params": ff["params"], "epochs": ff["epochs"], "lr_horizon_epochs": ff["lr_horizon_epochs"],
                     "calibration": {"source": cal["source"], "selected_epochs": cal["selected_epochs"],
                                     "mean_J_selected": cal["mean_J_selected"],
                                     "mean_of_per_fold_best_J": cal["mean_of_per_fold_best_J"],
                                     "means": cal["stopping"]["means"], "stop_reason": cal["stopping"]["stop_reason"],
                                     "file": _rel(od / "calibration.json"), "sha256": C.sha(od / "calibration.json")},
                     "model": ff["model"], "preprocessing": ff["preprocessing"], "signature": ff["signature"],
                     "final": _rel(od / "final" / "final.json"), "final_sha256": C.sha(od / "final" / "final.json")})
    man = {"t": V.now(), "kind": "frozen_model_manifest", "protocol_version": cfg["protocol_version"],
           "git": _git(), "config_sha256": C.sha(CONFIG), "recipe": plan["recipe"], "n_models": sum(
               r["role"] == "ORACLE" for r in rows), "n_controls": sum(r["role"] == CONTROL_ROLE for r in rows),
           "models": rows, "note": "frozen after phase A (development only); the holdout was not read; phase B may "
                                   "not change a model, an epoch count or a parameter"}
    mp = manifest_path(cfg)
    if mp.exists():
        raise RuntimeError(f"{mp} exists: the manifest is written once")
    atomic_write_json(man, mp)
    V.log(f"frozen manifest: {man['n_models']} models + {man['n_controls']} control -> {mp}")
    return man


def status(cfg: dict) -> dict:
    rd = C.ROOT / cfg["run"]["root"] / cfg["run"]["run_label"]
    out = {"protocol_version": cfg["protocol_version"], "run_dir": _rel(rd), "approved": cfg["approval"]["approved"],
           "plan": (rd / "plan.json").exists(), "frozen": (rd / "frozen_manifest.json").exists(),
           "evaluated": (rd / "evaluation" / "holdout_table.json").exists()}
    s = _j(rd / "status.json")
    if s:
        out.update({k: s.get(k) for k in ("t", "pid", "phase", "active", "done", "total", "elapsed_s")})
    sb = _j(rd / "status_B.json")
    if sb:
        out["phase_B"] = sb
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for a in ("plan", "fit", "evaluate", "run"):
        ap.add_argument(f"--{a}", action="store_true")
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = load_config()
    threads = a.threads or int(cfg["references"]["threads"])
    if a.plan:
        p = build_plan(cfg)
        md = plan_markdown(p)
        rp = C.ROOT / "reports" / "students_per_oracle_refit_plan_20261112.md"
        rp.write_text(md, encoding="utf-8")
        atomic_write_json(dict(p, t=V.now(), config_sha256=C.sha(CONFIG)), run_dir(cfg) / "plan_estimate.json")
        print(md)
        return 0
    if not (a.fit or a.evaluate or a.run):
        print(json.dumps(status(cfg), indent=1))
        return 0
    from ...featgen.campaign4 import high_qos
    high_qos()
    if a.fit or a.run:
        run_fit(cfg, threads)
    if a.evaluate or a.run:
        from .family_eval import run_evaluate
        run_evaluate(cfg, threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
