"""Hard reconstruction and paired hard vs soft comparison (protocol student_soft_target_paired_v2,
docs/student_soft_target_pilot_contract.md §10-§16, configs/student_soft_target_paired_v2.json).

    python -m trilevel_v1.students.market_only.soft_paired                 # status (nothing is computed)
    ... --plan          frozen plan + analysis spec: 18 hard models, expected old records (full precision), hashes (CPU)
    ... --reconstruct   the 18 hard fold models from scratch to epoch 2 / 3 (GPU, LR horizon 15, resumable) + audit
    ... --predict       predictions of every needed (arm, epoch) with sha256 before execution; execution; manifest
    ... --qval          evaluation-only q_val of the 18 validation blocks (after the predictions are frozen; CPU)
    ... --compare       paired diagnostics A / B from saved artefacts only
    ... --report        tables, figures, report (reads saved artefacts only)

Approved scope (user, 2026-11-13, instruction v2): f0.25_h0 x 9 folds to epoch 2 and funl_h0 x 9 folds to epoch 3 =
18 hard models / 45 fold epochs, from scratch, with the old hard y / inputs / recipe / seed and the 15-epoch LR
horizon; 0 soft fits (saved soft checkpoints are only inferred); no final refit, no holdout (only expanding.DevGrid /
DevFeatures: development rows [2025-03-22 10:48, 2026-08-01)), no solver / Q tables, no new epoch selection."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json

from .. import common as C
from .. import v2common as V
from . import expanding as EX
from . import family_refit as FR
from . import paired_metrics as PM
from . import soft_pilot as SPL

CONFIG = Path(os.environ.get("TRILEVEL_SPP_CONFIG", C.ROOT / "configs" / "student_soft_target_paired_v2.json"))
NS_MIN = EX.NS_MIN
APPROVED_ORACLES = SPL.APPROVED_ORACLES
N_FOLDS = 9
HARD_EPOCHS = {"f0.25_h0": 2, "funl_h0": 3}
SOFT_SELECTED = {"f0.25_h0": 5, "funl_h0": 2}
MAX_HARD_FOLD_EPOCHS = 45
LR_HORIZON = 15
TIMING_KEYS = ("train_seconds", "validation_seconds", "samples_per_s", "peak_vram_gb", "epoch_seconds_total")
ScopeError = SPL.ScopeError


def load_config(path: Path | None = None) -> dict:
    return json.loads(Path(path or CONFIG).read_text(encoding="utf-8"))


_j, _rel, _norm = SPL._j, SPL._rel, SPL._norm


# ------------------------------------------------------------------------------------------------ scope
def validate_scope(cfg: dict) -> dict:
    """Exactly the approved continuation: 2 Oracles x 9 folds = 18 hard models to the old selected epochs 2 / 3
    (45 fold epochs), LR horizon 15, 0 soft fits, comparisons A / B as approved, q_val with the approved tau / range."""
    from ...target_eng import run as TE
    a = cfg.get("approval", {})
    if a.get("approved") is not True:
        raise ScopeError("paired comparison refused: not approved in the config")
    if tuple(a.get("oracles", ())) != APPROVED_ORACLES or int(a.get("n_folds", -1)) != N_FOLDS:
        raise ScopeError("refused: the approved scope is f0.25_h0 and funl_h0 x 9 folds")
    if dict(a.get("hard_epochs", {})) != HARD_EPOCHS or int(a.get("hard_models", -1)) != 18:
        raise ScopeError(f"refused: hard epochs {a.get('hard_epochs')} != the approved {HARD_EPOCHS} (18 models)")
    if sum(N_FOLDS * e for e in HARD_EPOCHS.values()) != MAX_HARD_FOLD_EPOCHS or \
            int(a.get("max_new_hard_fold_epochs", -1)) != MAX_HARD_FOLD_EPOCHS:
        raise ScopeError("refused: 9 x 2 + 9 x 3 = 45 new hard fold epochs")
    if int(a.get("soft_fits", -1)) != 0 or int(a.get("lr_horizon_epochs", -1)) != LR_HORIZON:
        raise ScopeError("refused: 0 soft fits and the LR horizon 15")
    cp = cfg["comparisons"]
    for o in APPROVED_ORACLES:
        if (cp["A_selection_rule"][o]["hard"], cp["A_selection_rule"][o]["soft"]) != (HARD_EPOCHS[o], SOFT_SELECTED[o]):
            raise ScopeError(f"refused: comparison A of {o}")
        if cp["B_same_epoch"][o]["mandatory"] != HARD_EPOCHS[o] or \
                cp["B_same_epoch"][o]["curve"] != list(range(1, HARD_EPOCHS[o] + 1)):
            raise ScopeError(f"refused: comparison B of {o}")
    qv = cfg["q_val"]
    if qv["role"] != "evaluation_only":
        raise ScopeError("refused: q_val must be evaluation_only")
    if (qv["tau"]["value"], qv["tau"]["provenance"], qv["tau"]["tuned"]) != \
            (TE.APPROVED_TAU["value"], TE.APPROVED_TAU["provenance"], False) or \
            (qv["shift_range"]["d_min"], qv["shift_range"]["d_max"]) != (TE.APPROVED_SHIFT["d_min"], TE.APPROVED_SHIFT["d_max"]):
        raise ScopeError("refused: q_val tau / shift range must be the approved planning decisions")
    for k, v in (("method", TE.APPROVED_METHODS["collision"]), ("scoring_policy", TE.APPROVED_METHODS["scoring_policy"]),
                 ("funding_policy", TE.APPROVED_METHODS["funding_policy"])):
        if qv[k] != v:
            raise ScopeError(f"refused: q_val.{k}")
    if list(cfg["diagnostics"]["event_tolerances"]) != list(PM.TOLERANCES):
        raise ScopeError("refused: tolerances 0..15")
    return {"oracles": list(APPROVED_ORACLES), "hard_epochs": dict(HARD_EPOCHS), "soft_selected": dict(SOFT_SELECTED),
            "hard_fold_epochs": MAX_HARD_FOLD_EPOCHS}


class PCtx:
    """The pilot context (recipe / folds / stopping horizon, checked by soft_pilot.Ctx) + the v2 directories."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.scope = validate_scope(cfg)
        self.pcfg = SPL.load_config(C.ROOT / cfg["pilot_config"])
        self.ctx = SPL.Ctx(self.pcfg)
        if int(self.ctx.es["max_epochs"]) != LR_HORIZON:
            raise ScopeError("refused: LR horizon of the recipe != 15")
        self.rd = SPL.run_dir(self.pcfg)
        if _rel(self.rd) != f"{cfg['run']['root']}/{cfg['run']['run_label']}":
            raise ScopeError("refused: run directory")
        self.hd = self.rd / cfg["run"]["hard_subdir"]
        self.pd = self.rd / cfg["run"]["paired_subdir"]
        for o in APPROVED_ORACLES:
            hc = _j(self.hard_base(o) / "calibration.json")
            sc = _j(self.rd / "oracles" / o / "calibration.json")
            if int(hc["selected_epochs"]) != HARD_EPOCHS[o] or int(sc["selected_epoch"]) != SOFT_SELECTED[o]:
                raise ScopeError(f"refused: selected epochs of {o} in the files differ from the approved ones")

    def hard_base(self, o: str) -> Path:
        return C.ROOT / self.pcfg["hard_baseline"]["run"] / "oracles" / o

    def hard_dir(self, o: str, k: int) -> Path:
        return self.hd / o / f"fold{k}"

    def weights(self, arm: str, o: str, k: int, e: int) -> Path:
        if arm == "hard":
            return self.hard_dir(o, k) / f"ep{e}_model.pt"
        return self.rd / "oracles" / o / "folds" / f"fold{k}" / f"ep{e}_model.pt"


# ------------------------------------------------------------------------------------------------ variants
def variants(o: str) -> list[dict]:
    """(arm, epoch) needed for Oracle o with their roles; 'ledger' = full replay diagnostics (A and mandatory B)."""
    Eh, Es = HARD_EPOCHS[o], SOFT_SELECTED[o]
    out = {}
    for arm in ("hard", "soft"):
        for e in range(1, Eh + 1):
            out[(arm, e)] = {"arm": arm, "epoch": e, "roles": ["B_curve"]}
    out[("hard", Eh)]["roles"] += ["A", "B"]
    out[("soft", Eh)]["roles"] += ["B"]
    out.setdefault(("soft", Es), {"arm": "soft", "epoch": Es, "roles": []})["roles"] += ["A"]
    for v in out.values():
        v["ledger"] = bool({"A", "B"} & set(v["roles"]))
        v["id"] = f"{v['arm']}_ep{v['epoch']}"
    return sorted(out.values(), key=lambda v: (v["arm"], v["epoch"]))


def pairs(o: str) -> dict:
    Eh, Es = HARD_EPOCHS[o], SOFT_SELECTED[o]
    return {"A": (f"hard_ep{Eh}", f"soft_ep{Es}"), "B": (f"hard_ep{Eh}", f"soft_ep{Eh}"),
            **{f"B_curve_ep{e}": (f"hard_ep{e}", f"soft_ep{e}") for e in range(1, Eh + 1)}}


# ------------------------------------------------------------------------------------------------ old hard records
def expected_hard(pc: PCtx, o: str, k: int, E: int) -> dict:
    """Records of the old hard calibration run of fold k up to epoch E (full precision, timing excluded), read from
    its last.pt record (state after a later epoch; its weights are not used)."""
    import torch
    p = pc.hard_base(o) / "calibration" / f"fold{k}" / "last.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False)
    rec = ck["rec"]
    del ck
    if int(rec["epochs_done"]) < E:
        raise RuntimeError(f"{p}: old run has fewer than {E} epochs")
    return {"last_pt": _rel(p), "last_pt_sha256": C.sha(p), "last_pt_epochs_done": int(rec["epochs_done"]),
            "signature": rec["signature"], **{f: rec[f] for f in ("seed", "steps_per_epoch", "max_steps", "warmup_steps",
                                                                  "support_rows", "n_feat", "params", "step_mode",
                                                                  "device", "torch")},
            "epochs": [{kk: v for kk, v in ep.items() if kk not in TIMING_KEYS} for ep in rec["epochs"][:E]],
            "curve": [c for c in rec["curve"] if int(c["epoch"]) <= E], "steps_after_E": int(E * rec["steps_per_epoch"]),
            "old_weights_of_epoch_E": "NOT_AVAILABLE (the old calibration kept only last.pt)"}


def _diff_dict(a: dict, b: dict, path: str = "") -> list:
    """Exact differences of two JSON-like values (floats compared exactly)."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append({"field": f"{path}{k}", "old": a.get(k, "<missing>"), "new": b.get(k, "<missing>")})
            else:
                out += _diff_dict(a[k], b[k], f"{path}{k}.")
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append({"field": path.rstrip("."), "old": f"len {len(a)}", "new": f"len {len(b)}"})
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out += _diff_dict(x, y, f"{path}{i}.")
    elif _norm(a) != _norm(b):
        out.append({"field": path.rstrip("."), "old": a, "new": b})
    return out


def audit_reconstruction(exp: dict, rec: dict, E: int) -> dict:
    """Three separate facts: (1) inputs / recipe / schedule, (2) the kept metrics of the old run (exact), (3) weights /
    predictions vs an old artefact (only when one exists). Plus the training trace (loss / grad-norm curve)."""
    spe = int(rec["steps_per_epoch"])
    inp = {"signature": _norm(rec["signature"]) == _norm(exp["signature"]),
           **{f: rec[f] == exp[f] for f in ("seed", "steps_per_epoch", "max_steps", "warmup_steps", "support_rows",
                                            "n_feat", "params", "step_mode")},
           "max_steps_is_the_15_epoch_horizon": int(rec["max_steps"]) == LR_HORIZON * spe,
           "epochs_done": int(rec["epochs_done"]) == E, "steps_done": int(rec["step"]) == E * spe == exp["steps_after_E"],
           "lr_last_epoch_E": rec["epochs"][E - 1]["lr_last"] == exp["epochs"][E - 1]["lr_last"],
           "skipped_steps_zero": int(rec["skipped_steps"]) == 0}
    met, trace = [], []
    for e in range(1, E + 1):
        old, new = exp["epochs"][e - 1], rec["epochs"][e - 1]
        d = _diff_dict(old["validation"], new["validation"])
        met.append({"epoch": e, "J_old": old["validation"]["J"], "J_new": new["validation"]["J"],
                    "J_equal": old["validation"]["J"] == new["validation"]["J"], "differences": d, "identical": not d})
        trace.append({"epoch": e, "train_loss_mean_old": old["train_loss_mean"], "train_loss_mean_new": new["train_loss_mean"],
                      "train_loss_equal": old["train_loss_mean"] == new["train_loss_mean"],
                      "lr_last_equal": old["lr_last"] == new["lr_last"]})
    oc = exp["curve"]
    nc = [c for c in rec["curve"] if int(c["epoch"]) <= E]
    cd = _diff_dict(oc, nc)
    loss_abs = [abs(a["loss"] - b["loss"]) for a, b in zip(oc, nc)] if len(oc) == len(nc) else []
    inputs_ok = all(inp.values())
    metrics_ok = all(m["identical"] for m in met)
    return {"inputs_recipe_schedule": {"checks": inp, "ok": inputs_ok},
            "old_metrics": {"per_epoch": met, "ok": metrics_ok},
            "training_trace": {"per_epoch": trace, "curve_points": len(oc), "curve_differences": len(cd),
                               "curve_loss_max_abs_diff": max(loss_abs) if loss_abs else None,
                               "status": "IDENTICAL" if not cd and all(t["train_loss_equal"] for t in trace) else "DIFFERENT"},
            "weights_vs_old_artifact": "NOT_AVAILABLE (no old weights / predictions of the epoch)",
            "status": "REPRODUCED" if inputs_ok and metrics_ok else "REPRODUCTION_MISMATCH"}


# ------------------------------------------------------------------------------------------------ plan
def soft_artifacts(pc: PCtx, o: str, k: int) -> dict:
    import torch
    cal = _j(pc.rd / "oracles" / o / "calibration.json")
    out = {"calibration": _rel(pc.rd / "oracles" / o / "calibration.json"),
           "calibration_sha256": C.sha(pc.rd / "oracles" / o / "calibration.json"), "weights": {}}
    for v in variants(o):
        if v["arm"] != "soft":
            continue
        p = pc.weights("soft", o, k, v["epoch"])
        ok = p.exists()
        if ok:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            ok = int(ck["epoch"]) == v["epoch"] and _norm(ck["signature"]) == _norm(cal["fold_signatures"][str(k)])
            del ck
        out["weights"][str(v["epoch"])] = {"file": _rel(p), "exists": p.exists(), "epoch_ok": bool(ok),
                                           "sha256": C.sha(p) if p.exists() else None,
                                           "recorded_validation": cal["validation_full"][str(k)][v["epoch"] - 1]}
    ev = _j(pc.rd / "oracles" / o / "evaluation" / f"fold{k}" / "valid.json")
    pp = pc.rd / "oracles" / o / "evaluation" / f"fold{k}" / "valid_prediction.parquet"
    out["selected_epoch_prediction"] = {"epoch": SOFT_SELECTED[o], "file": _rel(pp), "file_sha256": C.sha(pp),
                                        "pred_sha256": ev["prediction"]["sha256"],
                                        "weights_sha256": cal["selected_weights"][str(k)]["sha256"],
                                        "economics": ev["economics"], "J": ev["metrics_summary"]["J"]}
    return out


def analysis_spec(cfg: dict) -> dict:
    return {"comparisons": cfg["comparisons"], "q_val": cfg["q_val"], "diagnostics": cfg["diagnostics"],
            "alignment": {"decision_row": "t in [0, L_v) of the validation block (close of minute t)",
                          "position_row": "p = t + 1 (position after the open of t + 1)",
                          "y": "class of the reference side at p = t + 1", "q_val": "q[t] <-> p = t + 1 (never shifted again)",
                          "position_series": "pos[0] = FLAT; pos[p] = side(argmax[p - 1]) if exe[p] else pos[p - 1] (the J series); executed series of the account reported separately"},
            "probabilities": "log_softmax float64 of the logits, temperature 1, no calibration, no epsilon, 0 log 0 = 0",
            "valuation": {"replay": "evaluate.evaluate_prediction + BlockGrids (unchanged executor, FLAT / 10 000 USDC per block, lots, hold 1 min, mtm_v2)",
                          "continuous": "continuous_shift_score_v2 of the executed schedules (no lots, adverse boundary funding, worse fee, mtm_v2), G = sum log m"},
            "aggregation": cfg["diagnostics"]["aggregation"],
            "not": ["a selection criterion", "a success threshold", "a weighted score", "p-values over minutes",
                    "independent replications (one seed, 9 correlated expanding folds)"]}


def build_plan(pc: PCtx, grid) -> dict:
    """Frozen plan + analysis spec before the first fit (CPU; no weight is used)."""
    from . import nets as N
    ctx = pc.ctx
    models, oracles = [], {}
    for o in APPROVED_ORACLES:
        E = HARD_EPOCHS[o]
        feat, fis = SPL.load_oracle(ctx, grid, o)
        hcal = _j(pc.hard_base(o) / "calibration.json")
        nf = len(feat.names)
        for fi in fis:
            k = int(fi.fold["fold"])
            exp = expected_hard(pc, o, k, E)
            inp = _j(pc.hard_base(o) / "calibration" / f"fold{k}" / "inputs.json")
            if _norm(inp["signature"]) != _norm(fi.signature):
                raise ScopeError(f"{o} fold {k}: fold inputs recomputed now differ from the old hard calibration")
            from .es import fit_signature
            want = fit_signature(ctx.rcp, fi.signature, ctx.tcfg, ctx.es, ctx.step_mode)
            if _norm(want) != _norm(exp["signature"]):
                raise ScopeError(f"{o} fold {k}: fit signature (recipe / training / horizon / torch / amp) differs")
            models.append({"oracle": o, "fold": k, "model_id": f"hard_reconstruction/{o}/fold{k}", "epochs": E,
                           "train_utc": fi.fold["train_utc"], "valid_utc": fi.fold["valid_utc"],
                           "support_rows": int(len(fi.rows)), "validation_rows": int(len(fi.rows_va)),
                           "hard_y": {"source": "class of the fold's own training reference side at t + 1 (labels.position_labels)",
                                      "rows_labels_sha": fi.signature["rows_labels_sha"],
                                      "class_rows": fi.counts["class_rows"]},
                           "features": {"n": nf, "spec": feat.spec_path, "spec_sha256": feat.spec_sha256,
                                        "features_sha": fi.signature["features_sha"],
                                        "feature_columns_sha": fi.signature["feature_columns_sha"]},
                           "preprocessing_sha": fi.signature["preprocessing_sha"], "fold_signature": fi.signature,
                           "old_inputs_json_sha256": C.sha(pc.hard_base(o) / "calibration" / f"fold{k}" / "inputs.json"),
                           "expected_old": exp, "soft": soft_artifacts(pc, o, k),
                           "old_fold_epoch_seconds": hcal["seconds"]["fold_epochs"][str(k)][:E]})
        oracles[o] = {"hard_epoch": E, "soft_selected_epoch": SOFT_SELECTED[o], "n_features": nf,
                      "params": N.count(ctx.rcp["family"], ctx.rcp["L"], ctx.rcp["width"], nf),
                      "old_calibration": _rel(pc.hard_base(o) / "calibration.json"),
                      "old_calibration_sha256": C.sha(pc.hard_base(o) / "calibration.json"),
                      "old_selected_epoch": hcal["selected_epochs"], "variants": variants(o), "pairs": pairs(o)}
        del feat, fis
    if len(models) != 18 or sum(m["epochs"] for m in models) != MAX_HARD_FOLD_EPOCHS:
        raise ScopeError("plan: 18 models / 45 fold epochs")
    gpu = sum(sum(m["old_fold_epoch_seconds"]) for m in models)
    plan = {"t": V.now(), "kind": "soft_target_paired_plan", "protocol_version": pc.cfg["protocol_version"],
            "scope": pc.scope, "approval": pc.cfg["approval"], "recipe": pc.ctx.rcp, "training": pc.ctx.tcfg,
            "lr_schedule": {"horizon_epochs": LR_HORIZON, "executed_epochs": dict(HARD_EPOCHS),
                            "warmup_share": pc.ctx.tcfg.get("warmup_share"), "lr_min": pc.ctx.tcfg.get("lr_min"),
                            "note": "total_steps = 15 x steps_per_epoch (FoldModel uses es.max_epochs = 15); stopping after 2 / 3 epochs does not change it"},
            "stopping": pc.ctx.es, "new_early_stopping": False, "models": models, "n_models": len(models),
            "hard_fold_epochs": MAX_HARD_FOLD_EPOCHS, "oracles": oracles, "analysis_spec": analysis_spec(pc.cfg),
            "cost": {"gpu_training_s_estimate": gpu, "source": "measured fold-epoch seconds of the old run (same recipe / rows)",
                     "note": "estimate, not a limit; inference (~99 predictions), execution (~1.6 s / block), q_val (<= 1.3 s / funl block) and analyses separately"},
            "config": _rel(CONFIG), "config_sha256": C.sha(CONFIG), "pilot_config_sha256": C.sha(C.ROOT / pc.cfg["pilot_config"]),
            "git": EX._git()}
    pc.pd.mkdir(parents=True, exist_ok=True)
    atomic_write_json(plan, pc.pd / "plan.json")
    atomic_write_json(plan["analysis_spec"], pc.pd / "analysis_spec.json")
    return plan


def _check_plan(pc: PCtx) -> dict:
    plan = _j(pc.pd / "plan.json")
    if plan is None:
        raise ScopeError("refused: no plan.json (run --plan first)")
    if plan["config_sha256"] != C.sha(CONFIG):
        raise ScopeError("refused: the config changed after the plan was written")
    return plan


# ------------------------------------------------------------------------------------------------ reconstruction
def hard_used(pc: PCtx) -> int:
    import torch
    n = 0
    for o in APPROVED_ORACLES:
        for k in range(N_FOLDS):
            p = pc.hard_dir(o, k) / "last.pt"
            if p.exists():
                n += int(torch.load(p, map_location="cpu", weights_only=False)["rec"]["epochs_done"])
    return n


def reconstruct_oracle(pc: PCtx, grid, o: str, plan: dict, status=None) -> dict:
    """Hard fold models of Oracle o from scratch to the frozen old epoch E (epochs interleaved over the folds as in
    family_refit.common_loop, but without any stopping decision); validation J after every epoch for control only."""
    import torch
    from .train import TrainData
    ctx = pc.ctx
    E = HARD_EPOCHS[o]
    exp = {m["fold"]: m for m in plan["models"] if m["oracle"] == o}
    feat, fis = SPL.load_oracle(ctx, grid, o)
    fms, by = {}, {}
    for fi in fis:
        k = int(fi.fold["fold"])
        if _norm(fi.signature) != _norm(exp[k]["fold_signature"]):
            raise ScopeError(f"{o} fold {k}: fold inputs differ from the plan")
        od = pc.hard_dir(o, k)
        od.mkdir(parents=True, exist_ok=True)
        prov = od / "reconstruction_provenance.json"
        if not prov.exists():
            atomic_write_json({"t": V.now(), "protocol_version": pc.cfg["protocol_version"], "oracle_id": o, "fold": k,
                               "kind": "hard reconstruction of the old common-epoch calibration (refit_20261112)",
                               "target_epoch": E, "lr_horizon_epochs": LR_HORIZON, "init": "from scratch (seed 37)",
                               "old_run_last_pt": exp[k]["expected_old"]["last_pt"],
                               "old_run_last_pt_sha256": exp[k]["expected_old"]["last_pt_sha256"],
                               "note": "provenance only; the fit signature is the old merits signature (no directory name)",
                               "git": EX._git()}, prov)
        fm = FR.FoldModel(ctx.rcp, len(fi.rows), fi.Xn.shape[1], ctx.tcfg, ctx.es, od, fi.signature, ctx.step_mode,
                          "cuda", log=V.log, epoch_weights=True)
        if _norm(fm.sig) != _norm(exp[k]["expected_old"]["signature"]):
            raise ScopeError(f"{o} fold {k}: fit signature != the old hard fit signature")
        if fm.total != LR_HORIZON * fm.spe or fm.epochs_done > E:
            raise ScopeError(f"{o} fold {k}: LR horizon / epochs beyond {E}")
        fms[k], by[k] = fm, fi
    t0 = time.perf_counter()
    used = hard_used(pc)                 # every executed hard fold epoch of both Oracles (from the last.pt records)
    for e in range(1, E + 1):
        for k in sorted(fms):
            fm = fms[k]
            if fm.epochs_done >= e:
                continue
            if used + 1 > MAX_HARD_FOLD_EPOCHS:
                raise ScopeError("cap of 45 new hard fold epochs reached")
            used += 1
            if status:
                status.update(oracle=o, step="reconstruct", fold=k, epoch=e)
            d = TrainData(by[k].Xn, by[k].rows, by[k].y, "cuda")
            vm = fm.epoch(d, by[k].validate_fn(grid, d.X))
            del d
            torch.cuda.empty_cache()
            old = exp[k]["expected_old"]["epochs"][e - 1]["validation"]["J"]
            V.log(f"  {o} fold {k} epoch {e}: val J {vm['J']!r} (old {old!r}; equal {vm['J'] == old}) "
                  f"{fm.rec['epochs'][-1]['epoch_seconds_total']:.1f}s")
    train_s = time.perf_counter() - t0
    out = {"oracle": o, "target_epoch": E, "t": V.now(), "folds": {}}
    for k, fm in fms.items():
        au = audit_reconstruction(exp[k]["expected_old"], fm.rec, E)
        w = {}
        for e in range(1, E + 1):
            p = fm.epoch_weights_path(e)
            ck = torch.load(p, map_location="cpu", weights_only=False)
            if int(ck["epoch"]) != e or _norm(ck["signature"]) != _norm(fm.sig):
                raise RuntimeError(f"{p}: not the weights of epoch {e}")
            w[str(e)] = {"file": _rel(p), "sha256": C.sha(p), "epoch": e}
        out["folds"][str(k)] = {"audit": au, "weights": w, "last_pt": _rel(fm.out / "last.pt"),
                                "record": {kk: v for kk, v in fm.rec.items()}}
    out["status_counts"] = {s: sum(f["audit"]["status"] == s for f in out["folds"].values())
                            for s in ("REPRODUCED", "REPRODUCTION_MISMATCH")}
    out["seconds_train_this_call"] = train_s
    out["complete"] = all(fm.epochs_done == E for fm in fms.values())
    atomic_write_json(out, pc.hd / o / "reconstruction.json")
    del fms, fis, feat
    torch.cuda.empty_cache()
    return out


def run_reconstruct(pc: PCtx, grid) -> dict:
    import torch
    if not torch.cuda.is_available():
        raise ScopeError("refused: CUDA not available (old backend device_fused on the GPU)")
    plan = _check_plan(pc)
    starts = _j(pc.hd / "starts.json") or []
    starts.append({"t": V.now(), "pid": os.getpid(), "git": EX._git(), "config_sha256": C.sha(CONFIG)})
    pc.hd.mkdir(parents=True, exist_ok=True)
    atomic_write_json(starts, pc.hd / "starts.json")
    st = SPL.Status(pc.hd / "status.json")
    st.phase = "reconstruct"
    res = {}
    for o in APPROVED_ORACLES:
        r = reconstruct_oracle(pc, grid, o, plan, st)
        res[o] = r["status_counts"]
        V.log(f"{o}: reconstruction {r['status_counts']}")
    st.phase = "reconstruct_complete"
    st.write()
    return res


# ------------------------------------------------------------------------------------------------ predictions
def write_prediction(path: Path, rows: np.ndarray, minutes_block: np.ndarray, scores: np.ndarray, sides: np.ndarray) -> dict:
    """Atomic Parquet with the explicit index mapping: decision row t (minute start of t, decision at its close =
    open of t + 1), position row t + 1 and its open timestamp, three raw logits FLAT / LONG / SHORT, argmax side."""
    import polars as pl
    from hlhist.io import atomic_write_parquet
    from .predict import pred_sha
    m = np.asarray(minutes_block, np.int64)[rows]
    dt = pl.Datetime("ns", "UTC")
    df = pl.DataFrame({"decision_row": np.asarray(rows, np.int64),
                       "decision_minute_start": pl.Series(m * NS_MIN).cast(dt),
                       "decision_time": pl.Series((m + 1) * NS_MIN).cast(dt),
                       "position_row": np.asarray(rows, np.int64) + 1,
                       "position_open_time": pl.Series((m + 1) * NS_MIN).cast(dt),
                       "logit_flat": scores[:, 0], "logit_long": scores[:, 1], "logit_short": scores[:, 2],
                       "target_side": np.asarray(sides, np.int8)})
    atomic_write_parquet(df, path)
    return {"file": _rel(path), "rows": int(len(rows)), "sha256": pred_sha(rows, scores, sides), "file_sha256": C.sha(path)}


def read_prediction(path: Path):
    import polars as pl
    df = pl.read_parquet(path)
    sc = np.column_stack([df[c].to_numpy() for c in ("logit_flat", "logit_long", "logit_short")]).astype(np.float32)
    return df["decision_row"].to_numpy(), sc, df["target_side"].to_numpy().astype(np.int8)


def recorded_validation(pc: PCtx, arm: str, o: str, k: int, e: int) -> dict:
    if arm == "hard":
        r = _j(pc.hd / o / "reconstruction.json")
        return r["folds"][str(k)]["record"]["epochs"][e - 1]["validation"]
    return _j(pc.rd / "oracles" / o / "calibration.json")["validation_full"][str(k)][e - 1]


def execute_variant(grid, fi, rows, sides, label: str, ledger: bool) -> dict:
    """The existing executor / ledger of the pilot (evaluate.evaluate_prediction on BlockGrids); for ledger variants
    also the minute equity path of the same booking (replay.py, mtm_v2)."""
    from . import evaluate as EV
    from ...replay import replay
    bg = SPL.BlockGrids(grid, fi)
    res = EV.evaluate_prediction(bg, "valid", rows, sides, fi.side_va, label)
    eq = None
    if ledger:
        g, hz = bg.g["valid"], bg.hz["valid"]
        rep = replay(hz, res["trades"], g.equity0, run_id=label, terminal="mtm_v2")
        eq = np.asarray(rep.path["equity"], np.float64)
        if abs(eq[g.L] - res["economics"]["equity_final"]) > 1e-9 * max(1.0, abs(eq[g.L])):
            raise RuntimeError(f"{label}: minute equity path != booked final equity")
    return res, eq


def predict_oracle(pc: PCtx, grid, o: str, status=None) -> dict:
    import polars as pl
    import torch
    from hlhist.io import atomic_write_parquet
    from . import family_eval as FE
    from .predict import pred_sha, predict_scores, target_sides
    ctx = pc.ctx
    rec = _j(pc.hd / o / "reconstruction.json")
    if not rec or not rec.get("complete"):
        raise ScopeError(f"predict refused: hard reconstruction of {o} not complete")
    scal = _j(pc.rd / "oracles" / o / "calibration.json")
    pm = {(m["oracle"], m["fold"]): m for m in _check_plan(pc)["models"]}
    feat, fis = SPL.load_oracle(ctx, grid, o)
    out = {}
    for fi in fis:
        k = int(fi.fold["fold"])
        if status:
            status.update(oracle=o, step="predict", fold=k)
        fd = pc.pd / "predictions" / o / f"fold{k}"
        fd.mkdir(parents=True, exist_ok=True)
        rows = np.asarray(fi.rows_va, np.int64)
        mins = grid.minutes[fi.te:fi.ve]
        Xt = None
        for v in variants(o):
            vid = v["id"]
            ej = fd / f"{vid}.json"
            old = _j(ej)
            if old and old.get("status") == "COMPLETE":
                out[f"{o}/fold{k}/{vid}"] = old["prediction"]
                continue
            t0 = time.perf_counter()
            wp = pc.weights(v["arm"], o, k, v["epoch"])
            wsha = C.sha(wp)
            if v["arm"] == "hard":
                want = rec["folds"][str(k)]["weights"][str(v["epoch"])]["sha256"]
            else:
                want = pm[(o, k)]["soft"]["weights"][str(v["epoch"])]["sha256"]
            if wsha != want:
                raise RuntimeError(f"{wp}: weights sha differs from the reconstruction / plan")
            reuse = v["arm"] == "soft" and v["epoch"] == SOFT_SELECTED[o]
            if reuse:
                pp = pc.rd / "oracles" / o / "evaluation" / f"fold{k}" / "valid_prediction.parquet"
                pev = _j(pc.rd / "oracles" / o / "evaluation" / f"fold{k}" / "valid.json")
                r1, sc, sides = FE.read_prediction(pp)
                if pred_sha(r1, sc, sides) != pev["prediction"]["sha256"] or C.sha(pp) != pev["prediction"]["file_sha256"] \
                        or wsha != scal["selected_weights"][str(k)]["sha256"] or not np.array_equal(r1, rows):
                    raise RuntimeError(f"{pp}: saved soft prediction does not match its record / weights")
                source = {"kind": "saved_pilot_prediction (no new inference)", "file": _rel(pp),
                          "file_sha256": C.sha(pp)}
            else:
                if Xt is None:
                    Xt = torch.as_tensor(fi.Xn, device="cuda")
                model, ck = SPL.load_weights(wp, fi.Xn.shape[1])
                if int(ck["epoch"]) != v["epoch"]:
                    raise RuntimeError(f"{wp}: epoch {ck['epoch']} != {v['epoch']}")
                sc = predict_scores(model, Xt, rows + fi.te)
                sides = target_sides(sc)
                del model, ck
                source = {"kind": "inference (eval, inference_mode, float32, TF32 off)"}
            pinfo = write_prediction(fd / f"{vid}.parquet", rows, mins, sc, sides)
            r2, s2, d2 = read_prediction(fd / f"{vid}.parquet")
            if pred_sha(r2, s2, d2) != pinfo["sha256"]:
                raise RuntimeError(f"{vid}: written prediction differs")
            t_pred = time.perf_counter() - t0
            res, eq = execute_variant(grid, fi, r2, d2, f"{vid}_{o}_fold{k}", v["ledger"])
            r3, s3, d3 = read_prediction(fd / f"{vid}.parquet")
            if pred_sha(r3, s3, d3) != pinfo["sha256"] or C.sha(fd / f"{vid}.parquet") != pinfo["file_sha256"]:
                raise RuntimeError(f"{vid}: prediction changed after execution")
            ms = EX.metrics_summary(res["metrics"], d2)
            recd = recorded_validation(pc, v["arm"], o, k, v["epoch"])
            tr = res.pop("trades")
            pr, pe = res.pop("positions_raw"), res.pop("positions_executed")
            res.pop("equity_hourly")
            atomic_write_parquet(pl.DataFrame({"entry_idx": tr["entry"].astype(np.int64), "exit_idx": tr["exit"].astype(np.int64),
                                               "side": tr["side"].astype(np.int8), "terminal": tr["terminal"]}),
                                 fd / f"{vid}_trades.parquet")
            atomic_write_parquet(pl.DataFrame({"position_row": np.arange(len(pr), dtype=np.int64), "position_raw": pr,
                                               "position_executed": pe}), fd / f"{vid}_positions.parquet")
            if eq is not None:
                atomic_write_parquet(pl.DataFrame({"row": np.arange(len(eq), dtype=np.int64), "equity": eq}),
                                     fd / f"{vid}_equity.parquet")
            r = {"oracle": o, "fold": k, "variant": v, "weights": {"file": _rel(wp), "sha256": wsha, "epoch": v["epoch"]},
                 "prediction": dict(pinfo, source=source, seconds=t_pred, sha_rechecked_after_execution=True),
                 "metrics_summary": ms, "recorded_validation": recd,
                 "J_from_predictions_equals_recorded": ms["J"] == recd["J"],
                 "metrics_summary_equals_recorded": not _diff_dict(recd, ms),
                 "metrics_executed": res["metrics_executed"], "raw_vs_executed_rows_differ": res["raw_vs_executed_rows_differ"],
                 "economics": res["economics"], "checks": res["checks"],
                 "files": {"trades": _rel(fd / f"{vid}_trades.parquet"), "trades_sha256": C.sha(fd / f"{vid}_trades.parquet"),
                           "positions": _rel(fd / f"{vid}_positions.parquet"),
                           "positions_sha256": C.sha(fd / f"{vid}_positions.parquet"),
                           "equity": _rel(fd / f"{vid}_equity.parquet") if eq is not None else None},
                 "seconds_total": time.perf_counter() - t0}
            if reuse:
                pev = _j(pc.rd / "oracles" / o / "evaluation" / f"fold{k}" / "valid.json")
                r["pilot_economics_equal"] = not _diff_dict(
                    {kk: vv for kk, vv in pev["economics"].items() if kk != "months"},
                    {kk: vv for kk, vv in res["economics"].items() if kk != "months"})
            r["status"] = "COMPLETE" if res["checks"]["ok"] else "INVALID"
            atomic_write_json(r, ej)
            out[f"{o}/fold{k}/{vid}"] = r["prediction"]
            V.log(f"  {o} fold {k} {vid}: J {ms['J']:.6f} (recorded equal {r['J_from_predictions_equals_recorded']}) "
                  f"PnL {res['economics']['pnl_usdc']:.2f} ({r['status']})")
            torch.cuda.empty_cache()
        del Xt
    del feat, fis
    return out


def run_predict(pc: PCtx, grid) -> dict:
    _check_plan(pc)
    if (pc.pd / "predictions_manifest.json").exists() and _j(pc.pd / "predictions_manifest.json").get("frozen"):
        raise ScopeError("predict refused: the predictions are frozen (manifest exists)")
    st = SPL.Status(pc.pd / "status.json")
    st.phase = "predict"
    allp = {}
    for o in APPROVED_ORACLES:
        allp.update(predict_oracle(pc, grid, o, st))
    man = {"t": V.now(), "frozen": True, "kind": "paired_predictions_manifest", "n": len(allp), "predictions": {}}
    for key, p in allp.items():
        o, f, vid = key.split("/")
        ej = pc.pd / "predictions" / o / f / f"{vid}.json"
        r = _j(ej)
        man["predictions"][key] = {"prediction": r["prediction"], "weights": r["weights"], "eval_json": _rel(ej),
                                   "eval_json_sha256": C.sha(ej), "files": r["files"], "status": r["status"],
                                   "J_from_predictions_equals_recorded": r["J_from_predictions_equals_recorded"]}
    atomic_write_json(man, pc.pd / "predictions_manifest.json")
    st.phase = "predict_complete"
    st.write()
    return {"n": len(allp), "all_complete": all(v["status"] == "COMPLETE" for v in man["predictions"].values())}


# ------------------------------------------------------------------------------------------------ q_val
def qval_dir(pc: PCtx, o: str, k: int) -> Path:
    return pc.pd / "q_val" / o / f"fold{k}"


def block_reference(pc: PCtx, grid, o: str, f: dict) -> dict:
    """The stored validation reference of a block (the J reference), its side series and the block rows."""
    te, ve = grid.row(f["train"][1]), grid.row(f["valid"][1])
    r = EX.fold_reference(pc.ctx.oc(o), grid, te, ve, "valid", pc.ctx.refdir, 1, compute=False)
    if r is None:
        raise RuntimeError(f"{o} fold {f['fold']}: validation reference not cached")
    return {"te": te, "ve": ve, "ref": r, "side": EX.ref_side(r), "L": int(r["g"].L)}


def build_qval(pc: PCtx, grid, o: str, f: dict, force: bool = False, log=V.log) -> dict:
    """Evaluation-only q_val of one validation block: approved joint v2 builder on the stored validation reference
    (from FLAT) and the market of the block only (rows [train end, valid end)); q[t] <-> position after the open of
    t + 1 (not shifted again). Same checks as the v2 export; never a training label."""
    import polars as pl
    from hlhist.io import atomic_write_parquet
    from ...target_eng import costs_v1 as CV
    from ...target_eng import joint_shift as JS
    from ...target_eng import run as TE
    from ...target_eng import shift_profiles as SP
    from ...target_eng import sources as SRC
    ctx = pc.ctx
    k = int(f["fold"])
    br = block_reference(pc, grid, o, f)
    te, ve, L = br["te"], br["ve"], br["L"]
    te_ns, ve_ns = grid.history_ns + te * NS_MIN, grid.history_ns + ve * NS_MIN
    if te_ns != int(f["train"][1]) or ve_ns != int(f["valid"][1]):
        raise RuntimeError("block bounds")
    src = SRC.fold_source(ctx.te_cfg, o, "valid", te_ns, ve_ns)
    if src is None:
        raise RuntimeError(f"{o} fold {k}: validation source not in the fold cache (not regenerated)")
    if not SPL._trades_equal(src["trades"], br["ref"]["trades"]):
        raise RuntimeError(f"{o} fold {k}: validation source trades != the J reference")
    m = grid.m.slice(te, ve)               # market of the validation block only (nothing at / after valid end)
    ca = CV.build_cost_arrays(m, L)
    if ca.n != ve - te or ca.L != L:
        raise RuntimeError("cost arrays of the block")
    key, kd = TE.joint_key(src, ca, ctx.dec, ctx.te_cfg)
    od = qval_dir(pc, o, k)
    mf = od / "manifest.json"
    old = _j(mf)
    if old and old.get("complete") and old.get("key") == key and not force:
        return old
    t = time.perf_counter()
    r = JS.joint_inference(ca, src["trades"], ctx.dec["d_min"], ctx.dec["d_max"], ctx.dec["tau"],
                           chunk_layers=ctx.te_cfg["joint"]["chunk_layers"])
    t_joint = time.perf_counter() - t
    summ = JS.pair_count_summary(r)
    q32, f32 = TE.to_float32(r["q"])
    gate = TE.export_gate(ctx.te_cfg, r, summ, f32)
    sa = SP.side_after(src["trades"], ca.n)
    align = bool(np.array_equal(sa, br["side"]))
    q = np.asarray(r["q"], np.float64)
    ok_len = q.shape == (L, 3)
    src_cls = PM.side_class(sa[1:L + 1])
    od.mkdir(parents=True, exist_ok=True)
    trow = np.arange(L, dtype=np.int64)
    lab = pl.DataFrame({"decision_row": trow, "decision_minute_start_ns": ca.t_ns[:L], "position_row": trow + 1,
                        "position_open_ns": ca.t_ns[1:L + 1], "q_flat": q[:, 0], "q_long": q[:, 1], "q_short": q[:, 2],
                        "source_class": src_cls})
    atomic_write_parquet(lab, od / "q_val.parquet")
    h = hashlib.sha256(np.ascontiguousarray(q).tobytes()).hexdigest()
    man = {"t": V.now(), "kind": "evaluation_only_soft_position_reference", "role": "evaluation_only",
           "never_used_for": pc.cfg["q_val"]["never"], "protocol_version": pc.cfg["protocol_version"], "key": key,
           "key_fields": kd, "oracle_id": o, "fold": k, "valid_utc": f["valid_utc"],
           "planning_decisions": TE.planning_decisions(ctx.te_cfg),
           "source": {kk: v for kk, v in src.items() if kk != "trades"},
           "period": {"rows_dev": [te, ve], "start": C.ns_iso(int(ca.t_ns[0])), "end_exclusive": C.ns_iso(ve_ns),
                      "terminal_minute": L, "last_market_minute_read": C.ns_iso(int(ca.t_ns[-1])),
                      "dependency_end": "market rows of the block only; nothing at / after valid_end", "holdout": "not read"},
           "alignment": {"q_row_t": "position after the open of t + 1", "rows": [0, L], "with_reference_side": align,
                         "shape_ok": ok_len},
           "cost_arrays": ca.meta, "method": JS.METHOD, "labels_version": JS.LABELS, "n_trades": src["n_trades"],
           "n_events": int(r["M"]), "pair_counts": summ, "checks": r["checks"], "float32_check": f32,
           "export_gate": gate, "G_source_v2": JS.source_log_growth(r) if r["M"] else 0.0,
           "q_float64_sha256": h, "file": _rel(od / "q_val.parquet"), "file_sha256": C.sha(od / "q_val.parquet"),
           "soft_share": float((q.max(axis=1) < 1 - 1e-6).mean()), "seconds_joint": t_joint,
           "complete": bool(align and ok_len and gate["status"] == "COMPLETE")}
    if not man["complete"]:
        man["missing_reason"] = f"alignment {align}, shape {ok_len}, gate {gate}"
    atomic_write_json(man, mf)
    log(f"  q_val {o} fold {k}: {r['M']} changes, gate {gate['status']}, soft share {man['soft_share']:.3f}, "
        f"joint {t_joint:.2f}s")
    return man


def run_qval(pc: PCtx, grid) -> dict:
    man = _j(pc.pd / "predictions_manifest.json")
    if not man or not man.get("frozen"):
        raise ScopeError("q_val refused: predictions not frozen yet (q_val is computed only after the predictions)")
    out = {}
    for o in APPROVED_ORACLES:
        for f in pc.ctx.folds:
            m = build_qval(pc, grid, o, f)
            out[f"{o}/fold{f['fold']}"] = m["export_gate"]["status"] if m["complete"] else "MISSING"
    return out


# ------------------------------------------------------------------------------------------------ comparison
def _load_q(pc: PCtx, o: str, k: int):
    import polars as pl
    man = _j(qval_dir(pc, o, k) / "manifest.json")
    if not man or not man.get("complete"):
        return None, man
    p = C.ROOT / man["file"]
    if C.sha(p) != man["file_sha256"]:
        raise RuntimeError(f"{p}: q_val changed")
    df = pl.read_parquet(p)
    q = np.column_stack([df[c].to_numpy() for c in ("q_flat", "q_long", "q_short")]).astype(np.float64)
    if hashlib.sha256(np.ascontiguousarray(q).tobytes()).hexdigest() != man["q_float64_sha256"]:
        raise RuntimeError(f"{p}: q_val array hash")
    return q, man


def compare_fold(pc: PCtx, grid, o: str, f: dict, man: dict) -> dict:
    import polars as pl
    from ...target_eng import costs_v1 as CV
    from hlhist.io import atomic_write_parquet
    k = int(f["fold"])
    br = block_reference(pc, grid, o, f)
    L, side = br["L"], br["side"]
    mins = grid.minutes[br["te"]:br["ve"]]
    ca = CV.build_cost_arrays(grid.m.slice(br["te"], br["ve"]), L)
    q, qman = _load_q(pc, o, k)
    rows = np.arange(L, dtype=np.int64)
    y = PM.side_class(side[rows + 1]).astype(np.int64)
    ch = PM.change_rows(side, L)
    near = PM.distance_to_change(rows + 1, ch) <= PM.NEAR_MINUTES
    ref_g, ref_logm = PM.schedule_log_growth(ca, br["ref"]["trades"])
    out = {"oracle": o, "fold": k, "valid_utc": f["valid_utc"], "L": L, "reference_changes": int(len(ch)),
           "near_minutes": int(near.sum()), "q_val": {"available": q is not None,
                                                      "status": "COMPLETE" if q is not None else "MISSING",
                                                      "key": qman.get("key") if qman else None},
           "reference_G": ref_g, "variants": {}, "pairs": {}}
    if q is not None:
        out["reference_G_vs_builder_G_source_abs_diff"] = (abs(ref_g["G"] - qman["G_source_v2"])
                                                           if ref_g["G"] is not None else None)
    pev = _j(pc.rd / "oracles" / o / "evaluation" / f"fold{k}" / "valid.json")
    out["reference_economics"] = pev["reference_economics"]
    days = (L + 1) / 1440.0
    out["block_days"] = days
    arm_data = {}
    for v in variants(o):
        vid = v["id"]
        key = f"{o}/fold{k}/{vid}"
        mp = man["predictions"][key]
        fp = C.ROOT / mp["prediction"]["file"]
        from .predict import pred_sha
        r1, sc, sides = read_prediction(fp)
        if pred_sha(r1, sc, sides) != mp["prediction"]["sha256"] or C.sha(fp) != mp["prediction"]["file_sha256"]:
            raise RuntimeError(f"{fp}: prediction differs from the frozen manifest")
        ev = _j(C.ROOT / mp["eval_json"])
        pos = pl.read_parquet(C.ROOT / ev["files"]["positions"])
        praw = pos["position_raw"].to_numpy().astype(np.int64)
        pexe = pos["position_executed"].to_numpy().astype(np.int64)
        tdf = pl.read_parquet(C.ROOT / ev["files"]["trades"])
        from ...oracle_solver import TRADE_DTYPE
        tr = np.zeros(tdf.height, dtype=TRADE_DTYPE)
        tr["entry"], tr["exit"] = tdf["entry_idx"].to_numpy(), tdf["exit_idx"].to_numpy()
        tr["side"], tr["terminal"] = tdf["side"].to_numpy(), tdf["terminal"].to_numpy()
        a = PM.side_class(sides).astype(np.int64)
        logp = PM.log_softmax64(sc)
        rec = {"variant": v, "J": ev["metrics_summary"]["J"], "metrics_summary": ev["metrics_summary"],
               "J_executed": ev["metrics_executed"]["J"], "raw_vs_executed_rows_differ": ev["raw_vs_executed_rows_differ"],
               "J_from_predictions_equals_recorded": ev["J_from_predictions_equals_recorded"]}
        if q is not None:
            pr = PM.prob_rows(logp, y, q)
            rec["prob"] = PM.prob_sections(pr, y, near)
        else:
            pr = PM.prob_rows(logp, y, np.eye(3)[y])
            rec["prob"] = {"all": {kk: (vv if kk in ("minutes", "nll", "brier") else None)
                                   for kk, vv in PM._mean_of(pr, np.ones(L, bool)).items()},
                           "q_val_status": "MISSING (no q_val diagnostics; not replaced by one-hot)"}
        rec["event_curves_raw"] = PM.event_curves(side, praw, mins, 0, L)
        g, logm = PM.schedule_log_growth(ca, tr)
        rec["G"] = g
        rec["G_per_day"] = g["G"] / days if g["G"] is not None else None
        if v["ledger"]:
            rec["lags_raw"] = {str(t): PM.lag_breakdown(side, praw, mins, 0, L, t) for t in (5, 15)}
            seg = PM.segments(side, praw, 0, L)
            rec["segments_raw"] = PM.segment_summary(seg)
            sd = pc.pd / "compare" / o / f"fold{k}"
            sd.mkdir(parents=True, exist_ok=True)
            atomic_write_parquet(pl.DataFrame({c: np.asarray(vv) for c, vv in seg.items()}), sd / f"{vid}_segments.parquet")
            rec["economics"] = ev["economics"]
            rec["checks_ok"] = ev["checks"]["ok"]
            eq = pl.read_parquet(C.ROOT / ev["files"]["equity"])["equity"].to_numpy()
            rec["drawdown_times"] = PM.drawdown_times(eq, 0)
            rec["executed_equals_raw"] = bool(np.array_equal(praw[:L + 1], pexe[:L + 1]))
        out["variants"][vid] = rec
        arm_data[vid] = {"a": a, "logp": logp}
    for pn, (h, s) in pairs(o).items():
        ph = {"hard": h, "soft": s}
        if pn in ("A", "B") and q is not None:
            ph["decisions"] = PM.decision_breakdown(y, arm_data[h]["a"], arm_data[s]["a"], q)
            ph["event_profile"] = PM.event_profile(ch, L, y, arm_data[h]["a"], arm_data[s]["a"], q)
            ph["identical_predictions"] = bool(np.array_equal(arm_data[h]["a"], arm_data[s]["a"]))
        elif pn in ("A", "B"):
            ph["decisions"] = None
            ph["q_val_status"] = "MISSING"
        out["pairs"][pn] = ph
    return out


def verify_sources(pc: PCtx, man: dict) -> dict:
    """Training labels, soft calibration, selected epochs, frozen predictions, executor outputs: hashes unchanged."""
    out = {"predictions": True, "eval_outputs": True, "training_labels": True, "soft_calibration": True}
    for key, m in man["predictions"].items():
        if C.sha(C.ROOT / m["prediction"]["file"]) != m["prediction"]["file_sha256"]:
            out["predictions"] = False
        if C.sha(C.ROOT / m["eval_json"]) != m["eval_json_sha256"] or \
                C.sha(C.ROOT / m["files"]["trades"]) != m["files"]["trades_sha256"] or \
                C.sha(C.ROOT / m["files"]["positions"]) != m["files"]["positions_sha256"]:
            out["eval_outputs"] = False
    plan = _j(pc.pd / "plan.json")
    for o in APPROVED_ORACLES:
        for k in range(N_FOLDS):
            lm = _j(pc.rd / "labels" / o / f"fold{k}" / "manifest.json")
            if C.sha(C.ROOT / lm["file"]) != lm["file_sha256"]:
                out["training_labels"] = False
        cs = next(m for m in plan["models"] if m["oracle"] == o)["soft"]["calibration_sha256"]
        if C.sha(pc.rd / "oracles" / o / "calibration.json") != cs:
            out["soft_calibration"] = False
    out["ok"] = all(out.values())
    return out


def run_compare(pc: PCtx, grid) -> dict:
    man = _j(pc.pd / "predictions_manifest.json")
    if not man or not man.get("frozen"):
        raise ScopeError("compare refused: predictions not frozen")
    vs = verify_sources(pc, man)
    if not vs["ok"]:
        raise RuntimeError(f"compare refused: source hashes changed {vs}")
    res = {"t": V.now(), "hashes_unchanged_before": vs, "folds": {}}
    for o in APPROVED_ORACLES:
        for f in pc.ctx.folds:
            t = time.perf_counter()
            r = compare_fold(pc, grid, o, f, man)
            atomic_write_json(r, pc.pd / "compare" / o / f"fold{f['fold']}.json")
            res["folds"][f"{o}/fold{f['fold']}"] = _rel(pc.pd / "compare" / o / f"fold{f['fold']}.json")
            V.log(f"  compare {o} fold {f['fold']}: {time.perf_counter() - t:.1f}s")
    res["hashes_unchanged_after"] = verify_sources(pc, man)
    atomic_write_json(res, pc.pd / "compare_index.json")
    return {"n": len(res["folds"]), "hashes_ok": res["hashes_unchanged_after"]["ok"]}


# ------------------------------------------------------------------------------------------------ status / main
def status(cfg: dict) -> dict:
    rd = C.ROOT / cfg["run"]["root"] / cfg["run"]["run_label"]
    hd, pd = rd / cfg["run"]["hard_subdir"], rd / cfg["run"]["paired_subdir"]
    out = {"protocol_version": cfg["protocol_version"], "plan": (pd / "plan.json").exists()}
    for o in APPROVED_ORACLES:
        r = _j(hd / o / "reconstruction.json")
        out[o] = {"reconstruction": None if not r else {"complete": r["complete"], "status": r["status_counts"]},
                  "q_val": sum((pd / "q_val" / o / f"fold{k}" / "manifest.json").exists() for k in range(N_FOLDS)),
                  "compared": sum((pd / "compare" / o / f"fold{k}.json").exists() for k in range(N_FOLDS))}
    out["predictions_frozen"] = bool((_j(pd / "predictions_manifest.json") or {}).get("frozen"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("plan", "reconstruct", "predict", "qval", "compare", "report"):
        ap.add_argument(f"--{a}", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config()
    if not any((a.plan, a.reconstruct, a.predict, a.qval, a.compare, a.report)):
        print(json.dumps(status(cfg), indent=1))
        return 0
    from ...featgen.campaign4 import high_qos
    high_qos()
    pc = PCtx(cfg)
    if a.report and not (a.plan or a.reconstruct or a.predict or a.qval or a.compare):
        from .soft_paired_report import build_report
        build_report(pc)
        return 0
    t = time.perf_counter()
    grid = EX.DevGrid(pc.ctx.ecfg)
    V.log(f"development grid {grid.n} rows ({time.perf_counter() - t:.1f}s); holdout not read")
    if a.plan:
        p = build_plan(pc, grid)
        V.log(f"plan: {p['n_models']} hard models, {p['hard_fold_epochs']} fold epochs, GPU estimate "
              f"{p['cost']['gpu_training_s_estimate'] / 60:.1f} min")
    if a.reconstruct:
        V.log(json.dumps(run_reconstruct(pc, grid)))
    if a.predict:
        V.log(json.dumps(run_predict(pc, grid)))
    if a.qval:
        V.log(json.dumps(run_qval(pc, grid)))
    if a.compare:
        V.log(json.dumps(run_compare(pc, grid)))
    if a.report:
        from .soft_paired_report import build_report
        build_report(pc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
