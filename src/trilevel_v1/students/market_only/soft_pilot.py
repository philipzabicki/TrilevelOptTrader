"""Soft-target Student pilot: hard vs soft position target (protocol student_soft_target_pilot_v1,
docs/student_soft_target_pilot_contract.md, configs/student_soft_target_pilot_v1.json).

    python -m trilevel_v1.students.market_only.soft_pilot              # status (nothing is computed)
    ... --plan       inputs / fold rows / features, hard-baseline audit (cache inventory), label status, cost (CPU only)
    ... --labels     the 18 fold soft-label sets (joint v2 builder on each fold's OWN training reference; CPU)
    ... --fit        the 18 soft fold models (GPU): per Oracle the common 9-fold epoch calibration
    ... --evaluate   predictions of the selected common epoch (sha256 before execution), validation J and economics
    ... --report     machine table, figures and the report
    ... --run        --labels -> --fit -> --evaluate -> --report

Approved scope (user, 2026-11-13): Oracles f0.25_h0 and funl_h0 x the nine existing expanding folds = 18 new models;
no hard fit, no final refit on the whole development, no holdout (only expanding.DevGrid / DevFeatures are read:
development rows [2025-03-22 10:48, 2026-08-01)). The hard baseline is read from refit_20261112.

Separation: the Oracle id addresses files; f / K / h_min are read only by the teacher side of expanding.py
(fold_reference via FoldInputs). Target engineering receives the stored trade list and the fold's market slice; the
trainer receives TrainData(X, rows, q, target_kind=SOFT); the predictor (model, X). tau = 0.001 and the +-15 minute
range are our explicit planning decisions (not tuned, not a proven optimum)."""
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

CONFIG = Path(os.environ.get("TRILEVEL_SP_CONFIG", C.ROOT / "configs" / "student_soft_target_pilot_v1.json"))
NS_MIN = EX.NS_MIN
APPROVED_ORACLES = ("f0.25_h0", "funl_h0")
N_FOLDS = 9
N_MODELS = 18
MAX_FOLD_EPOCHS = 270
FORBIDDEN_HARD_SUBSTITUTES = ("last.pt of another epoch", "individually best epoch of a fold",
                              "final model of the whole development")


class ScopeError(SystemExit):
    pass


def load_config(path: Path | None = None) -> dict:
    return json.loads(Path(path or CONFIG).read_text(encoding="utf-8"))


def _j(p: Path):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _rel(p: Path) -> str:
    return FR._rel(p)


def _norm(x):
    return FR._norm(x)


# ------------------------------------------------------------------------------------------------ scope / decisions
def validate_scope(cfg: dict, te_cfg: dict) -> dict:
    """The approved scope exactly (2 Oracles x 9 folds = 18 models, cap 270 fold epochs, no hard fit) and the
    approved target decisions (tau 0.001 common_fixed untuned, +-15, joint v2, policies); ScopeError otherwise."""
    from ...target_eng import run as TE
    a = cfg.get("approval", {})
    if a.get("approved") is not True:
        raise ScopeError("pilot refused: not approved in the config")
    if tuple(a.get("oracles", ())) != APPROVED_ORACLES:
        raise ScopeError(f"pilot refused: Oracles {a.get('oracles')} != the approved {list(APPROVED_ORACLES)}")
    if int(a.get("n_folds", -1)) != N_FOLDS or int(a.get("n_new_models", -1)) != N_MODELS or \
            len(APPROVED_ORACLES) * N_FOLDS != N_MODELS:
        raise ScopeError("pilot refused: the approved scope is 2 Oracles x 9 folds = 18 new models")
    if int(a.get("max_new_fold_epochs", -1)) != MAX_FOLD_EPOCHS or int(a.get("hard_fits", -1)) != 0:
        raise ScopeError("pilot refused: cap 270 new fold epochs, 0 hard fits")
    ca = cfg["calibration"]
    if (ca["mode"], ca["patience"], ca["min_delta"], ca["max_epochs"], ca["lr_horizon_epochs"], ca["n_folds"]) != \
            ("min", 3, 0.0, 15, 15, N_FOLDS):
        raise ScopeError("pilot refused: the common stopping must be min / patience 3 / min_delta 0 / cap 15 / 9 folds")
    try:
        dec = TE.validate_decisions(te_cfg)
    except TE.DecisionError as e:
        raise ScopeError(f"pilot refused: target engineering decisions: {e}")
    t = cfg["target"]
    if t["kind"] != "soft_probabilities":
        raise ScopeError("pilot refused: target kind")
    tt = t["tau"]
    if (tt.get("value"), tt.get("scope"), tt.get("provenance"), tt.get("tuned")) != \
            (TE.APPROVED_TAU["value"], TE.APPROVED_TAU["scope"], TE.APPROVED_TAU["provenance"], False) or \
            type(tt.get("value")) is not float:
        raise ScopeError("pilot refused: tau must be the approved common untuned 0.001 (planning decision)")
    sr = t["shift_range"]
    if (sr.get("d_min"), sr.get("d_max"), sr.get("provenance")) != \
            (TE.APPROVED_SHIFT["d_min"], TE.APPROVED_SHIFT["d_max"], TE.APPROVED_SHIFT["provenance"]):
        raise ScopeError("pilot refused: shift range must be the approved +-15 (planning decision)")
    for k, v in (("method", TE.APPROVED_METHODS["collision"]), ("labels", TE.APPROVED_METHODS["labels"]),
                 ("scoring_policy", TE.APPROVED_METHODS["scoring_policy"]),
                 ("funding_policy", TE.APPROVED_METHODS["funding_policy"])):
        if t.get(k) != v:
            raise ScopeError(f"pilot refused: target.{k} = {t.get(k)!r} != {v!r}")
    return {"oracles": list(APPROVED_ORACLES), "n_folds": N_FOLDS, "n_models": N_MODELS, "decisions": dec}


def run_dir(cfg: dict) -> Path:
    d = C.ROOT / cfg["run"]["root"] / cfg["run"]["run_label"]
    d.mkdir(parents=True, exist_ok=True)
    return d


class Ctx:
    """Configs, recipe (checked against selected_recipe via family_refit.recipe), stopping horizon, folds."""

    def __init__(self, cfg: dict):
        from ...target_eng import run as TE
        self.cfg = cfg
        self.frcfg = FR.load_config(C.ROOT / cfg["family_refit_config"])
        self.ecfg = EX.load_config(C.ROOT / cfg["expanding_config"])
        self.te_cfg = TE.load_config(C.ROOT / cfg["target_engineering_config"])
        self.scope = validate_scope(cfg, self.te_cfg)
        self.dec = self.scope["decisions"]
        self.rcp = FR.recipe(self.frcfg, self.ecfg)
        r = cfg["recipe"]
        if (self.rcp["family"], self.rcp["L"], self.rcp["width"], self.rcp["size"], self.rcp["id"]) != \
                (r["family"], r["L"], r["width"], r["size"], r["id"]) or int(r["depth"]) != 2:
            raise ScopeError(f"pilot refused: recipe {r} != the frozen recipe {self.rcp}")
        self.es = FR.es_horizon(self.frcfg)
        ca = cfg["calibration"]
        if (self.es["patience"], self.es["min_delta"], self.es["max_epochs"]) != \
                (ca["patience"], ca["min_delta"], ca["lr_horizon_epochs"]):
            raise ScopeError("pilot refused: stopping horizon != family refit")
        self.folds = EX.folds_of(self.ecfg)
        if len(self.folds) != N_FOLDS:
            raise ScopeError(f"{len(self.folds)} folds from the rule != 9")
        self.refdir = C.ROOT / self.frcfg["references"]["cache_dir"]
        self.tcfg = self.ecfg["training"]
        self.step_mode = self.tcfg["step_mode"]

    def oc(self, o: str) -> dict:
        return FR.oracle_cfg(self.ecfg, o)


def fold_inputs(ctx: Ctx, grid, feat, o: str) -> list:
    """The nine FoldInputs of Oracle o exactly as the hard baseline (cached references only: compute=False)."""
    return [EX.FoldInputs(ctx.oc(o), grid, feat, f, ctx.refdir, int(ctx.frcfg["references"]["threads"]),
                          compute=False) for f in ctx.folds]


# ------------------------------------------------------------------------------------------------ soft fold labels
def _trades_equal(a, b) -> bool:
    return len(a) == len(b) and all(np.array_equal(np.asarray(a[k]), np.asarray(b[k]))
                                    for k in ("entry", "exit", "side", "terminal"))


def q_rows_sha(rows: np.ndarray, q: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(rows, np.int64).tobytes())
    h.update(np.ascontiguousarray(q, np.float32).tobytes())
    return h.hexdigest()


def label_dir(ctx: Ctx, o: str, k: int) -> Path:
    return run_dir(ctx.cfg) / "labels" / o / f"fold{k}"


def fold_soft_labels(ctx: Ctx, grid, fi, o: str, force: bool = False, log=V.log) -> dict:
    """Soft labels of the training rows of one fold from the approved joint v2 builder on that fold's OWN training
    reference (future ends at the fold's train end) and the market slice [history start, train end). The full
    development export is never used. Returns {'q': (N, 3) float32 of fi.rows, 'manifest': ...}."""
    import polars as pl
    from hlhist.io import atomic_write_parquet
    from ...target_eng import costs_v1 as CV
    from ...target_eng import joint_shift as JS
    from ...target_eng import run as TE
    from ...target_eng import shift_profiles as SP
    from ...target_eng import soft_labels as SL
    from ...target_eng import sources as SRC
    from ...target_eng.soft_ce import validate_targets
    from . import labels as LB
    T = {}
    t = time.perf_counter()
    te, k = int(fi.te), int(fi.fold["fold"])
    g_tr = fi.ref_tr["g"]
    L = int(g_tr.L)
    te_ns = grid.history_ns + te * NS_MIN
    if te_ns != int(fi.fold["train"][1]):
        raise RuntimeError("train end row / timestamp")
    src = SRC.fold_source(ctx.te_cfg, o, "train", grid.history_ns, te_ns)
    if src is None:
        raise RuntimeError(f"{o} fold {k}: training reference not in the fold cache (not regenerated here)")
    if not _trades_equal(src["trades"], fi.ref_tr["trades"]):
        raise RuntimeError(f"{o} fold {k}: trades of the fold source != the FoldInputs training reference")
    T["source_s"] = time.perf_counter() - t
    t = time.perf_counter()
    m = grid.m.slice(0, te)                 # market of the fold's training range ONLY (nothing at / after train end)
    ca = CV.build_cost_arrays(m, L)
    T["cost_arrays_s"] = time.perf_counter() - t
    if ca.n != te or ca.L != L or L > te - 1:
        raise RuntimeError(f"{o} fold {k}: cost arrays n {ca.n} / L {ca.L} vs train end row {te} / L {L}")
    key, kd = TE.joint_key(src, ca, ctx.dec, ctx.te_cfg)
    od = label_dir(ctx, o, k)
    mf = od / "manifest.json"
    old = _j(mf)
    if old and old.get("complete") and old.get("key") == key and not force:
        df = pl.read_parquet(od / "labels.parquet")
        q_all = np.column_stack([df[c].to_numpy() for c in ("q_flat", "q_long", "q_short")]).astype(np.float32)
        q = np.ascontiguousarray(q_all[fi.rows])
        if q_rows_sha(fi.rows, q) != old["q_rows_sha256"] or C.sha(od / "labels.parquet") != old["file_sha256"]:
            raise RuntimeError(f"{od}: cached labels differ from their manifest")
        return {"q": q, "manifest": old, "cached": True}
    log(f"  {o} fold {k}: {src['n_trades']} trades, joint inference on rows [0, {te}) (L {L}) ...")
    t = time.perf_counter()
    r = JS.joint_inference(ca, src["trades"], ctx.dec["d_min"], ctx.dec["d_max"], ctx.dec["tau"],
                           chunk_layers=ctx.te_cfg["joint"]["chunk_layers"])
    T["joint_s"] = time.perf_counter() - t
    T["joint_phases"] = r["timing"]
    t = time.perf_counter()
    summ = JS.pair_count_summary(r)
    q32_all, f32 = TE.to_float32(r["q"])
    gate = TE.export_gate(ctx.te_cfg, r, summ, f32)
    sa = SP.side_after(src["trades"], ca.n)
    align = bool(np.array_equal(sa, fi.side_tr))
    hard_cls = LB.side_class(sa[fi.rows + 1])
    same_y = bool(np.array_equal(hard_cls, fi.y))
    q = np.ascontiguousarray(q32_all[fi.rows])
    validate_targets(q)
    rows_ok = bool(len(fi.rows) and int(fi.rows[0]) == grid.warm and int(fi.rows[-1]) == L - 1 and
                   len(q32_all) == L)
    if not (align and same_y and rows_ok and gate["status"] == "COMPLETE"):
        raise RuntimeError(f"{o} fold {k}: labels refused (alignment {align}, hard labels {same_y}, rows {rows_ok}, "
                           f"gate {gate})")
    argmax_agree = float((q.argmax(axis=1) == fi.y).mean())
    mx = q.max(axis=1)
    T["checks_s"] = time.perf_counter() - t
    t = time.perf_counter()
    trow = np.arange(L, dtype=np.int64)
    lab = pl.DataFrame({"row": trow.astype(np.int32), "decision_ns": ca.t_ns[:L], "label_minute_ns": ca.t_ns[1:L + 1],
                        "in_support": trow >= grid.warm, "q_flat": q32_all[:, 0], "q_long": q32_all[:, 1],
                        "q_short": q32_all[:, 2], "source_class": SL.side_class(sa[1:L + 1])})
    od.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(lab, od / "labels.parquet")
    T["write_s"] = time.perf_counter() - t
    man = {"t": V.now(), "kind": "fold_soft_position_labels", "protocol_version": ctx.cfg["protocol_version"],
           "key": key, "key_fields": kd, "oracle_id": o, "oracle_id_role": "provenance / file addressing only",
           "fold": k, "train_utc": fi.fold["train_utc"], "valid_utc": fi.fold["valid_utc"],
           "planning_decisions": TE.planning_decisions(ctx.te_cfg),
           "source": {kk: v for kk, v in src.items() if kk not in ("trades",)},
           "period": {"rows": [0, te], "start": C.ns_iso(int(ca.t_ns[0])), "end_exclusive": C.ns_iso(te_ns),
                      "terminal_minute": L, "terminal_iso": C.ns_iso(int(ca.t_ns[L])),
                      "last_market_minute_read": C.ns_iso(int(ca.t_ns[te - 1])),
                      "label_dependency_end": "market rows [0, train end) only (cost arrays of the slice); the last "
                                              "label minute is the terminal minute L <= train end - 1",
                      "holdout": "not read", "validation_block": "not read"},
           "support": {"rows": [int(fi.rows[0]), int(fi.rows[-1]) + 1], "count": int(len(fi.rows)),
                       "same_rows_as_hard_baseline": True, "rows_labels_sha_hard": fi.signature["rows_labels_sha"]},
           "alignment_with_reference_side": align, "source_class_equals_hard_labels": same_y,
           "cost_arrays": ca.meta, "scoring_policy": CV.POLICY_V2, "scoring_policy_hash": CV.policy_hash(CV.POLICY_V2),
           "method": JS.METHOD, "labels_version": JS.LABELS, "code_key": kd["code_key"],
           "n_trades": src["n_trades"], "n_events": int(r["M"]), "pair_counts": summ, "logZ_rel_to_source": r["logZ"],
           "checks": r["checks"], "float32": f32, "export_status": gate,
           "support_stats": {"soft_rows": int((mx < 1 - 1e-6).sum()), "soft_share": float((mx < 1 - 1e-6).mean()),
                             "argmax_q_equals_hard_label_share_diagnostic": argmax_agree,
                             "class_mass_mean": {nm: float(q[:, c].mean()) for c, nm in enumerate(SL.CLASS_NAMES)}},
           "q_rows_sha256": q_rows_sha(fi.rows, q), "file": _rel(od / "labels.parquet"),
           "file_sha256": C.sha(od / "labels.parquet"), "timing": T, "complete": True}
    atomic_write_json(man, mf)
    log(f"  {o} fold {k}: {r['M']} changes, gate {gate['status']}, soft rows {man['support_stats']['soft_share']:.3f}, "
        f"joint {T['joint_s']:.2f}s")
    return {"q": q, "manifest": man, "cached": False}


def soft_signature(ctx: Ctx, fi, lab: dict) -> dict:
    """Fold signature of a soft fit: every hard input component (data / features / preprocessing / rows / references)
    + the target block (kind, hash, source / horizon, policies, method, tau, range). A soft fit never resumes a hard
    last.pt (another signature and another directory)."""
    man = lab["manifest"]
    return dict(fi.signature, pilot_protocol=ctx.cfg["protocol_version"],
                target={"kind": "soft_probabilities", "label_key": man["key"], "q_rows_sha256": man["q_rows_sha256"],
                        "source_sha256": man["source"]["source_sha256"], "source": man["source"]["source"],
                        "range": [man["period"]["start"], man["period"]["end_exclusive"]],
                        "terminal_minute": man["period"]["terminal_minute"], "method": man["method"],
                        "labels": man["labels_version"], "scoring_policy_hash": man["scoring_policy_hash"],
                        "funding_policy": man["key_fields"]["funding_policy"],
                        "fee_policy": man["key_fields"]["fee_policy"], "code_key": man["code_key"],
                        "tau": ctx.dec["tau"], "shift_range": [ctx.dec["d_min"], ctx.dec["d_max"]]})


# ------------------------------------------------------------------------------------------------ hard baseline audit
def classify_hard_artifacts(selected_epoch: int, last_epoch: int | None, files: list[str]) -> dict:
    """Usable hard artefacts of the SELECTED common epoch of one fold (priority: saved predictions -> checkpoint of
    that epoch -> metrics only). last.pt of another epoch, an individually best epoch and the final model of the whole
    development are never accepted."""
    E = int(selected_epoch)
    names = set(files)
    pred = [f for f in (f"valid_prediction_ep{E}.parquet", f"validation_prediction_ep{E}.parquet") if f in names]
    ck = [f for f in (f"ep{E}_model.pt", f"ckpt_ep{E}.pt") if f in names]
    rej = []
    if "last.pt" in names:
        if last_epoch == E:
            ck.append("last.pt")
        else:
            rej.append(f"last.pt is the state after epoch {last_epoch}, not the selected epoch {E}")
    if "best.pt" in names:
        rej.append("best.pt = individually best epoch of the fold (not the common epoch)")
    if pred:
        return {"source": "predictions", "file": pred[0], "economics": "AVAILABLE", "rejected": rej}
    if ck:
        return {"source": "checkpoint", "file": ck[0], "economics": "AVAILABLE (inference of that checkpoint)",
                "rejected": rej}
    return {"source": "metrics_only", "file": None, "economics": "NOT_AVAILABLE", "rejected": rej}


def hard_audit(ctx: Ctx, o: str, fis: list) -> dict:
    """Comparability of the finished hard calibration of Oracle o with the inputs recomputed now, and the inventory of
    its artefacts (nothing is trained, no weight is loaded: last.pt is read for its record only)."""
    import torch
    from .es import fit_signature
    base = C.ROOT / ctx.cfg["hard_baseline"]["run"] / "oracles" / o
    cal = _j(base / "calibration.json")
    out = {"oracle": o, "run": _rel(base), "folds": [], "reasons": []}
    if not cal or not cal.get("complete"):
        out.update(J_status="NOT_COMPARABLE", economics_status="NOT_AVAILABLE", reasons=["no complete calibration"])
        return out
    E = int(cal["selected_epochs"])
    cs = FR.common_stopping(cal["curves_J"], int(ctx.es["patience"]), float(ctx.es["min_delta"]),
                            int(ctx.cfg["calibration"]["max_epochs"]))
    if cs["best_epoch"] != E or not cs["stopped"]:
        out["reasons"].append(f"common stopping recomputed from the curves selects {cs['best_epoch']} != {E}")
    folds_ok_J, econ = True, []
    for fi in fis:
        k = int(fi.fold["fold"])
        fd = base / "calibration" / f"fold{k}"
        why = []
        inp = _j(fd / "inputs.json")
        if inp is None or _norm(inp["signature"]) != _norm(fi.signature):
            why.append("fold input signature (dates / data / features / preprocessing / rows / labels / references)")
        if _norm(cal["fold_signatures"].get(str(k))) != _norm(fi.signature):
            why.append("calibration.json fold signature")
        last_epoch, val, rec_sig_ok, lr_ok = None, None, False, False
        if (fd / "last.pt").exists():
            ck = torch.load(fd / "last.pt", map_location="cpu", weights_only=False)
            rec = ck["rec"]
            del ck
            last_epoch = int(rec["epochs_done"])
            want = fit_signature(ctx.rcp, fi.signature, ctx.tcfg, ctx.es, ctx.step_mode)
            rec_sig_ok = _norm(rec["signature"]) == _norm(want)
            lr_ok = int(rec["max_steps"]) == int(ctx.es["max_epochs"]) * int(rec["steps_per_epoch"]) and \
                int(rec["seed"]) == int(ctx.tcfg["seed"])
            if len(rec["epochs"]) >= E:
                val = rec["epochs"][E - 1]["validation"]
        if not rec_sig_ok:
            why.append("fit signature (recipe / training / stopping horizon / step mode / torch / amp)")
        if not lr_ok:
            why.append("LR horizon / seed")
        if val is None:
            why.append(f"no validation record of epoch {E}")
        elif val["J"] != cal["curves_J"][k][E - 1]:
            why.append("validation J of the record != calibration curve")
        files = sorted(p.name for p in fd.iterdir()) if fd.exists() else []
        art = classify_hard_artifacts(E, last_epoch, files)
        econ.append(art["economics"])
        if why:
            folds_ok_J = False
        out["folds"].append({"fold": k, "selected_epoch": E, "last_pt_epoch": last_epoch, "files": files,
                             "artifacts": art, "comparable_J": not why, "reasons": why,
                             "validation_selected_epoch": val})
    out["selected_epoch"] = E
    out["stopping"] = {kk: cs[kk] for kk in ("means", "best", "best_epoch", "stop_reason", "epochs_common")}
    out["calibration_file"] = _rel(base / "calibration.json")
    out["calibration_sha256"] = C.sha(base / "calibration.json")
    out["J_status"] = "COMPARABLE" if folds_ok_J and not out["reasons"] else "NOT_COMPARABLE"
    if all(e.startswith("AVAILABLE") for e in econ):
        out["economics_status"] = "AVAILABLE"
    else:
        out["economics_status"] = "NOT_AVAILABLE"
        out["economics_reason"] = (
            f"the hard calibration kept only last.pt per fold (state after epoch(s) "
            f"{sorted({f['last_pt_epoch'] for f in out['folds']})}), no checkpoint and no saved predictions of the "
            f"selected common epoch {E}; the final model of refit_20261112 was trained on the whole development "
            "(it knows data after each validation block) and is not a substitute; recovering the hard economics would "
            "need new hard fold fits (or a continuation of the old training) - a separate decision of the user")
    out["J_source"] = f"validation metrics of epoch {E} recorded in each fold's last.pt record (curves of calibration.json)"
    return out


# ------------------------------------------------------------------------------------------------ calibration (GPU)
def fold_epochs_used(fms: dict) -> int:
    return int(sum(fm.epochs_done for fm in fms.values()))


def make_fold_models(ctx: Ctx, fis: list, sigs: dict, od: Path, device: str = "cuda") -> dict:
    return {int(fi.fold["fold"]): FR.FoldModel(ctx.rcp, len(fi.rows), fi.Xn.shape[1], ctx.tcfg, ctx.es,
                                               od / "folds" / f"fold{int(fi.fold['fold'])}", sigs[int(fi.fold["fold"])],
                                               ctx.step_mode, device, log=V.log, epoch_weights=True)
            for fi in fis}


def calibrate_soft(ctx: Ctx, grid, o: str, fis: list, qs: dict, sigs: dict, od: Path, status=None) -> dict:
    """Common 9-fold epoch calibration of the soft models of Oracle o (family_refit.common_loop: the mean validation J
    of all nine ACTUAL fold weights of the same epoch; min / patience 3 / min_delta 0 / cap 15; ties -> earlier)."""
    import torch
    from .train import SOFT, TrainData
    cj = od / "calibration.json"
    old = _j(cj)
    if old and old.get("complete"):
        return old
    fms = make_fold_models(ctx, fis, sigs, od)
    by = {int(fi.fold["fold"]): fi for fi in fis}
    pat, md, cap = (int(ctx.cfg["calibration"]["patience"]), float(ctx.cfg["calibration"]["min_delta"]),
                    int(ctx.cfg["calibration"]["max_epochs"]))
    t0 = time.perf_counter()
    times = {"epoch_wall": []}

    def data_of(k):
        d = TrainData(by[k].Xn, by[k].rows, qs[k], "cuda", target_kind=SOFT)
        return d, by[k].validate_fn(grid, d.X)

    def before(k, e):
        if fold_epochs_used(fms) >= MAX_FOLD_EPOCHS:
            raise RuntimeError("cap of 270 new fold epochs reached")
        if status:
            status.update(oracle=o, step="calibration", fold=k, epoch=e)

    def on_fold(k, e, vm, fm):
        V.log(f"  {o} fold {k} epoch {e}: val J {vm['J']:.5f} soft CE {fm.rec['epochs'][-1]['train_loss_mean']:.5f} "
              f"({fm.rec['epochs'][-1]['epoch_seconds_total']:.1f}s)")
        torch.cuda.empty_cache()

    def on_epoch(e, cs):
        times["epoch_wall"].append(time.perf_counter() - t0)
        done = fold_epochs_used(fms)
        per = times["epoch_wall"][-1] / max(1, len(times["epoch_wall"]))
        eta_max = per * (cap - e)
        atomic_write_json({"oracle": o, "complete": False, "stopping": cs, "curves": FR._curve_rows(fms),
                           "fold_epochs_done": done, "t": V.now()}, od / "calibration_state.json")
        if status:
            status.update(oracle=o, step="calibration", epoch=e, mean_J=cs["means"], best_epoch=cs["best_epoch"],
                          wait=cs["wait"], fold_epochs_done=done, eta_upper_s_this_oracle=eta_max)
        V.log(f"{o}: common epoch {e}: mean J {cs['means'][-1]:.6f} best {cs['best']:.6f}@{cs['best_epoch']} wait "
              f"{cs['wait']}/{pat}; fold epochs {done}; ETA <= {eta_max / 60:.1f} min (cap)")
    cs = FR.common_loop(fms, data_of, pat, md, cap, before=before, on_fold=on_fold, on_epoch=on_epoch,
                        log=lambda m: V.log(f"{o}: {m}"))
    E = int(cs["best_epoch"])
    sel = {}
    for k, fm in fms.items():
        p = fm.epoch_weights_path(E)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if int(ck["epoch"]) != E or _norm(ck["signature"]) != _norm(fm.sig):
            raise RuntimeError(f"{p}: not the weights of the selected common epoch {E}")
        sel[str(k)] = {"file": _rel(p), "sha256": C.sha(p), "epoch": E}
    cv = FR.fold_curves(fms)
    full = {str(k): [ep["validation"] for ep in fm.rec["epochs"]] for k, fm in fms.items()}
    out = {"oracle": o, "complete": True, "source": "computed", "target_kind": "soft_probabilities", "stopping": cs,
           "selected_epoch": E, "mean_J_selected": float(cs["best"]), "fold_J_selected": [c[E - 1] for c in cv],
           "curves_J": cv, "curves": FR._curve_rows(fms), "validation_full": full,
           "train_soft_ce_mean": {str(k): [ep["train_loss_mean"] for ep in fm.rec["epochs"]] for k, fm in fms.items()},
           "train_soft_ce_note": "mean soft CE of the training pass (dropout active): not comparable with a hard CE",
           "selected_weights": sel, "last_pt_note": "last.pt = resume state after the last executed epoch; the model "
                                                    "of the selected epoch is epN_model.pt",
           "params": next(iter(fms.values())).rec["params"],
           "fold_signatures": {str(k): fm.sig for k, fm in fms.items()},
           "new_fold_epochs": fold_epochs_used(fms), "per_fold_records": {str(k): {
               kk: v for kk, v in fm.rec.items() if kk not in ("curve", "signature")} for k, fm in fms.items()},
           "seconds": {"train_wall": time.perf_counter() - t0,
                       "fold_epochs": {str(k): [ep.get("epoch_seconds_total") for ep in fm.rec["epochs"]]
                                       for k, fm in fms.items()}},
           "t": V.now()}
    atomic_write_json(out, cj)
    del fms
    torch.cuda.empty_cache()
    return out


# ------------------------------------------------------------------------------------------------ evaluation
class BlockGrids:
    """evaluate.evaluate_prediction adapter of ONE validation block (period 'valid', rows [0, L_v], start FLAT)."""

    def __init__(self, grid, fi):
        self.g = {"valid": fi.ref_va["g"]}
        self.hz = {"valid": fi.ref_va["hz"]}
        self.minutes = {"valid": grid.minutes[fi.te:fi.ve]}

    def period_rows(self, p: str):
        return 0, int(self.g[p].L)


def reference_economics(fi) -> dict:
    from . import evaluate as EV
    g, hz = fi.ref_va["g"], fi.ref_va["hz"]
    ex = {"trades": fi.ref_va["trades"], "cash_final_solver": float(fi.ref_va["objective"]), "side_before": fi.side_va,
          "refused_rows": 0, "refused_by_reason": {}}
    ec = EV.economics(hz, g, ex, 0, f"ref_valid_fold{fi.fold['fold']}")
    e = ec["economics"]
    e.pop("months", None)
    return {"economics": e, "booking_vs_objective_rel": ec["checks"]["booking_vs_kernel_rel"]}


def evaluate_fold(grid, fi, model, ed: Path, label: str, recorded: dict | None) -> dict:
    """Saved prediction of the validation block (scores, sides, timestamps, sha256 BEFORE execution) -> J of the raw
    series and the economics of the same saved prediction; sha re-checked after execution."""
    import torch
    from . import evaluate as EV
    from . import family_eval as FE
    from .predict import pred_sha, predict_scores, target_sides
    t0 = time.perf_counter()
    Xt = torch.as_tensor(fi.Xn, device="cuda")
    rows = np.asarray(fi.rows_va, np.int64)
    sc = predict_scores(model, Xt, rows + fi.te)
    sides = target_sides(sc)
    del Xt
    ed.mkdir(parents=True, exist_ok=True)
    fp = ed / "valid_prediction.parquet"
    pinfo = FE.write_prediction(fp, rows, grid.minutes[fi.te:fi.ve][rows], sc, sides)
    r1, s1, d1 = FE.read_prediction(fp)
    if pred_sha(r1, s1, d1) != pinfo["sha256"]:
        raise RuntimeError(f"{fp}: written prediction differs")
    t_pred = time.perf_counter() - t0
    bg = BlockGrids(grid, fi)
    res = EV.evaluate_prediction(bg, "valid", r1, d1, fi.side_va, label)
    r2, s2, d2 = FE.read_prediction(fp)
    if pred_sha(r2, s2, d2) != pinfo["sha256"] or C.sha(fp) != pinfo["file_sha256"]:
        raise RuntimeError(f"{fp}: prediction changed after execution")
    res["prediction"] = dict(pinfo, seconds=t_pred, sha_rechecked_after_execution=True)
    res["metrics_summary"] = EX.metrics_summary(res["metrics"], d1)
    if recorded is not None:
        res["recorded_J_selected_epoch"] = recorded["J"]
        res["J_recomputed_equals_recorded"] = bool(res["metrics_summary"]["J"] == recorded["J"])
        res["J_recomputed_minus_recorded"] = float(res["metrics_summary"]["J"] - recorded["J"])
    extra = {"fold": int(fi.fold["fold"]), "train_utc": fi.fold["train_utc"], "valid_utc": fi.fold["valid_utc"],
             "decision_rows": [int(rows[0]), int(rows[-1])],
             "reference": {k: fi.ref_va.get(k) for k in ("K", "h_eff", "status", "n_trades", "objective", "key")},
             "reference_economics": reference_economics(fi), "seconds_total": time.perf_counter() - t0}
    return EV.write_eval(ed, "valid", res, extra)


def load_weights(path: Path, n_feat: int, device: str = "cuda"):
    import torch
    from . import nets as N
    ck = torch.load(path, map_location=device, weights_only=False)
    rc = ck["recipe"]
    if int(ck["n_feat"]) != int(n_feat):
        raise RuntimeError(f"{path}: n_feat")
    m = N.MarketStudent(rc["family"], rc["L"], rc["width"], ck["n_feat"]).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck


# ------------------------------------------------------------------------------------------------ status
class Status:
    def __init__(self, path: Path):
        self.path, self.t0, self.cur, self.phase = path, time.time(), {}, "start"

    def update(self, **kw):
        self.cur.update(kw)
        self.write()

    def write(self):
        atomic_write_json({"t": V.now(), "pid": os.getpid(), "phase": self.phase, "elapsed_s": time.time() - self.t0,
                           "active": self.cur}, self.path)


def _git() -> dict:
    return EX._git()


# ------------------------------------------------------------------------------------------------ plan
def load_oracle(ctx: Ctx, grid, o: str):
    feat = EX.DevFeatures(ctx.oc(o), grid)
    return feat, fold_inputs(ctx, grid, feat, o)


def build_plan(ctx: Ctx, grid) -> dict:
    """Plan before the first fit: 18 models, inputs, hard audit / cache, rows / features, label status, cost."""
    from . import nets as N
    from ...target_eng import run as TE
    rd = run_dir(ctx.cfg)
    models, oracles = [], {}
    for o in APPROVED_ORACLES:
        feat, fis = load_oracle(ctx, grid, o)
        au = hard_audit(ctx, o, fis)
        hcal = _j(C.ROOT / ctx.cfg["hard_baseline"]["run"] / "oracles" / o / "calibration.json")
        fe_s = hcal["seconds"]["fold_epochs"]
        per_fold_s = {int(k): float(np.median(v)) for k, v in fe_s.items()}
        nf = len(feat.names)
        params = N.count(ctx.rcp["family"], ctx.rcp["L"], ctx.rcp["width"], nf)
        for fi in fis:
            k = int(fi.fold["fold"])
            lm = _j(label_dir(ctx, o, k) / "manifest.json")
            models.append({"oracle": o, "fold": k, "train_utc": fi.fold["train_utc"], "valid_utc": fi.fold["valid_utc"],
                           "support_rows": int(len(fi.rows)), "validation_rows": int(len(fi.rows_va)),
                           "n_features": nf, "params": params,
                           "train_reference": {kk: fi.ref_tr.get(kk) for kk in ("K", "h_eff", "status", "n_trades",
                                                                                 "key")},
                           "valid_reference": {kk: fi.ref_va.get(kk) for kk in ("K", "h_eff", "status", "n_trades",
                                                                                 "key")},
                           "references_cached": True, "fold_signature": fi.signature,
                           "soft_labels": {"status": "COMPLETE" if lm and lm.get("complete") else "TO_BUILD",
                                           "key": lm.get("key") if lm else None},
                           "hard_epoch_seconds_median": per_fold_s[k]})
        dm = _j(next((C.ROOT / ctx.te_cfg["run"]["root"] / "joint_labels").glob(f"{o}__development__*")) /
                "manifest.json")
        oracles[o] = {"n_features": nf, "features_spec": feat.spec_path, "features_spec_sha256": feat.spec_sha256,
                      "params": params, "hard_audit": au,
                      "hard_calibration": {"selected_epoch": hcal["selected_epochs"],
                                           "new_fold_epochs": hcal["new_fold_epochs"],
                                           "train_seconds": hcal["seconds"]["train"]},
                      "builder_dev_joint_s": dm["timing"]["joint_first_s"] if dm else None,
                      "epoch_s_all_folds": float(sum(per_fold_s.values()))}
        del feat, fis
    sc = {}
    for nm, ep in (("stop_after_4_select_1", 4), ("stop_after_6_select_3", 6), ("cap_15", 15)):
        sc[nm] = {"fold_epochs": ep * N_MODELS, "gpu_s": sum(x["epoch_s_all_folds"] * ep for x in oracles.values())}
    plan = {"t": V.now(), "kind": "soft_target_pilot_plan", "protocol_version": ctx.cfg["protocol_version"],
            "scope": {k: v for k, v in ctx.scope.items() if k != "decisions"}, "decisions": ctx.dec,
            "planning_decisions": TE.planning_decisions(ctx.te_cfg), "recipe": ctx.rcp, "stopping": ctx.es,
            "training": ctx.tcfg, "folds": [[f["fold"], f["train_utc"], f["valid_utc"]] for f in ctx.folds],
            "models": models, "n_models": len(models), "max_new_fold_epochs": MAX_FOLD_EPOCHS, "oracles": oracles,
            "missing_inputs": [], "reference_regeneration": "none needed (all 36 fold references cached and checked)",
            "cost": {"labels_cpu_s_estimate": "about the full-development joint inference per fold (<= 1.3 s funl_h0, "
                                              "0.02 s f0.25_h0) + cost arrays / checks / writes; measured per fold in "
                                              "the label manifests",
                     "gpu_scenarios": sc, "gpu_rate_source": "median fold-epoch seconds (training + validation) of "
                                                             "the hard calibration refit_20261112, same recipe / rows",
                     "note": "estimate, not a time limit; updated after the first common epoch in status.json"},
            "config": _rel(CONFIG), "config_sha256": C.sha(CONFIG), "git": _git()}
    if len(models) != N_MODELS:
        raise ScopeError(f"{len(models)} models != 18")
    atomic_write_json(plan, rd / "plan.json")
    return plan


# ------------------------------------------------------------------------------------------------ drivers
def run_labels(ctx: Ctx, grid, force: bool = False) -> dict:
    out = {}
    for o in APPROVED_ORACLES:
        feat, fis = load_oracle(ctx, grid, o)
        for fi in fis:
            lab = fold_soft_labels(ctx, grid, fi, o, force=force)
            out[f"{o}/fold{fi.fold['fold']}"] = {"key": lab["manifest"]["key"], "cached": lab["cached"],
                                                 "status": lab["manifest"]["export_status"]["status"]}
        del feat, fis
    return out


def _check_plan(ctx: Ctx) -> dict:
    rd = run_dir(ctx.cfg)
    plan = _j(rd / "plan.json")
    if plan is None:
        raise ScopeError("fit refused: no plan.json (run --plan first)")
    if plan["config_sha256"] != C.sha(CONFIG):
        raise ScopeError("fit refused: the config changed after the plan was written")
    return plan


def run_fit(ctx: Ctx, grid) -> dict:
    import torch
    if not torch.cuda.is_available():
        raise ScopeError("fit refused: CUDA not available (approved backend device_fused on the GPU)")
    _check_plan(ctx)
    rd = run_dir(ctx.cfg)
    starts = _j(rd / "starts.json") or []
    starts.append({"t": V.now(), "pid": os.getpid(), "git": _git(), "config_sha256": C.sha(CONFIG), "phase": "fit"})
    atomic_write_json(starts, rd / "starts.json")
    st = Status(rd / "status.json")
    res = {}
    for o in APPROVED_ORACLES:
        od = rd / "oracles" / o
        st.phase = "labels_check"
        st.update(oracle=o)
        feat, fis = load_oracle(ctx, grid, o)
        qs, sigs = {}, {}
        for fi in fis:
            lab = fold_soft_labels(ctx, grid, fi, o)
            if not lab["cached"]:
                raise ScopeError(f"fit refused: labels of {o} fold {fi.fold['fold']} were not prepared before the fit")
            k = int(fi.fold["fold"])
            qs[k] = lab["q"]
            sigs[k] = soft_signature(ctx, fi, lab)
            atomic_write_json(dict(fi.counts, signature=sigs[k], labels=_rel(label_dir(ctx, o, k) / "manifest.json")),
                              od / "folds" / f"fold{k}" / "inputs.json")
        st.phase = "calibration"
        cal = calibrate_soft(ctx, grid, o, fis, qs, sigs, od, st)
        res[o] = {"selected_epoch": cal["selected_epoch"], "mean_J_selected": cal["mean_J_selected"],
                  "new_fold_epochs": cal["new_fold_epochs"]}
        V.log(f"{o}: soft calibration done: epoch {cal['selected_epoch']} mean J {cal['mean_J_selected']:.6f} "
              f"({cal['new_fold_epochs']} fold epochs)")
        del feat, fis, qs
        torch.cuda.empty_cache()
    st.phase = "fit_complete"
    st.write()
    return res


def run_evaluate(ctx: Ctx, grid) -> dict:
    import torch
    rd = run_dir(ctx.cfg)
    out = {}
    for o in APPROVED_ORACLES:
        od = rd / "oracles" / o
        cal = _j(od / "calibration.json")
        if not cal or not cal.get("complete"):
            raise ScopeError(f"evaluate refused: soft calibration of {o} not complete")
        feat, fis = load_oracle(ctx, grid, o)
        E = int(cal["selected_epoch"])
        for fi in fis:
            k = int(fi.fold["fold"])
            ed = od / "evaluation" / f"fold{k}"
            if (_j(ed / "valid.json") or {}).get("status") == "COMPLETE":
                continue
            sw = cal["selected_weights"][str(k)]
            p = C.ROOT / sw["file"]
            if C.sha(p) != sw["sha256"]:
                raise RuntimeError(f"{p}: weights changed after the calibration")
            model, ck = load_weights(p, fi.Xn.shape[1])
            if int(ck["epoch"]) != E:
                raise RuntimeError(f"{p}: epoch {ck['epoch']} != selected {E}")
            rec = cal["validation_full"][str(k)][E - 1]
            r = evaluate_fold(grid, fi, model, ed, f"soft_{o}_fold{k}", rec)
            V.log(f"  {o} fold {k}: soft J {r['metrics_summary']['J']:.5f} (recorded {rec['J']:.5f}) PnL "
                  f"{r['economics']['pnl_usdc']:.2f} USDC fees {r['economics']['fees']:.2f} ({r['status']})")
            del model
            torch.cuda.empty_cache()
        hb = hard_audit(ctx, o, fis)
        atomic_write_json(hb, od / "hard_baseline_audit.json")
        out[o] = {"hard_J": hb["J_status"], "hard_economics": hb["economics_status"]}
        del feat, fis
    return out


def status(cfg: dict) -> dict:
    rd = C.ROOT / cfg["run"]["root"] / cfg["run"]["run_label"]
    out = {"protocol_version": cfg["protocol_version"], "run_dir": _rel(rd), "plan": (rd / "plan.json").exists()}
    for o in APPROVED_ORACLES:
        od = rd / "oracles" / o
        cal = _j(od / "calibration.json")
        out[o] = {"labels": sum((rd / "labels" / o / f"fold{k}" / "manifest.json").exists() for k in range(N_FOLDS)),
                  "calibration": None if not cal else {"selected_epoch": cal["selected_epoch"],
                                                       "mean_J_selected": cal["mean_J_selected"]},
                  "evaluated": sum((od / "evaluation" / f"fold{k}" / "valid.json").exists() for k in range(N_FOLDS))}
    s = _j(rd / "status.json")
    if s:
        out["status"] = s
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("plan", "labels", "fit", "evaluate", "report", "run"):
        ap.add_argument(f"--{a}", action="store_true")
    ap.add_argument("--force-labels", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config()
    if not any((a.plan, a.labels, a.fit, a.evaluate, a.report, a.run)):
        print(json.dumps(status(cfg), indent=1))
        return 0
    from ...featgen.campaign4 import high_qos
    high_qos()
    ctx = Ctx(cfg)
    if a.report and not (a.plan or a.labels or a.fit or a.evaluate or a.run):
        from .soft_pilot_report import build_report
        build_report(ctx)
        return 0
    t = time.perf_counter()
    grid = EX.DevGrid(ctx.ecfg)
    V.log(f"development grid {grid.n} rows ({time.perf_counter() - t:.1f}s); holdout not read")
    if a.plan:
        p = build_plan(ctx, grid)
        V.log(f"plan: {p['n_models']} models; hard J {[p['oracles'][o]['hard_audit']['J_status'] for o in APPROVED_ORACLES]}; "
              f"hard economics {[p['oracles'][o]['hard_audit']['economics_status'] for o in APPROVED_ORACLES]}")
    if a.labels or a.run:
        V.log(json.dumps(run_labels(ctx, grid, force=a.force_labels)))
    if a.fit or a.run:
        run_fit(ctx, grid)
    if a.evaluate or a.run:
        V.log(json.dumps(run_evaluate(ctx, grid)))
    if a.report or a.run:
        from .soft_pilot_report import build_report
        build_report(ctx)
    return 0


if __name__ == "__main__":
    sys.exit(main())
