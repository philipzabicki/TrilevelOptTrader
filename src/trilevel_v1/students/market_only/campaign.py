"""Market-only Student — campaign driver (docs/student_market_only_contract.md,
configs/student_market_only_20261112.json, protocol market_only_position_v1).

    python -m trilevel_v1.students.market_only.campaign             # status (nothing is computed)
    ... --prepare      inputs of the comparison (f4_h120 feature set / references / support / preprocessing, audit)
    ... --first        the first proper fit (TCN__L64__L) with its 3 holdout evaluations (part of the 20)
    ... --compare      all 20 fits x 3 checkpoints, the controls and the frozen selection (complete parts skipped)
    ... --refs         mtm_v2 reference paths of the family (CPU; may run next to --compare)
    ... --family       the frozen recipe for every Oracle of the manifest, the family table and the Pareto front
    ... --report       rebuild reports/student_market_only_repair_20261112.md

Run in .venv-nn. No global time limit; fits resume from last.pt; every result is an atomic file, never recomputed.

WITHDRAWN 2026-11-12 (instruction version 4): holdout selection, checkpoints 3 / 6 / 12, windows 256 / 1024, the
fixed fit plan and the automatic family stage are withdrawn. --first / --compare / --refs / --family are refused
(WITHDRAWN_STAGES); status / --prepare / --report stay for the historical run 8edf60dd31d5. The successor protocol
is student_expanding_v1 (students/market_only/expanding.py)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json

from .. import common as C
from .. import v2common as V

CONFIG = Path(os.environ.get("TRILEVEL_MO_CONFIG", C.ROOT / "configs" / "student_market_only_20261112.json"))
CMP_ORACLE = "f4_h120"
CODE_MODULES = V.MOD_SHARED + V.MOD_TEACHER + (
    "students/tp_exec.py", "students/tp_metrics.py", "students/policy.py", "students/pilot.py",
    "students/pipeline.py", "students/teacher.py", "students/revalue.py", "students/neural/nets.py",
    "students/market_only/inputs.py", "students/market_only/labels.py", "students/market_only/prep.py",
    "students/market_only/nets.py", "students/market_only/train.py", "students/market_only/predict.py",
    "students/market_only/evaluate.py", "students/market_only/lgbm.py", "students/market_only/references.py")
FAM_ORDER = ("MLP", "TCN", "GRU", "PATCH_TRANSFORMER")
WITHDRAWN_STAGES = ("first", "compare", "refs", "family")
STOP_MARKER = "STOPPED.json"


def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def run_id(cfg: dict) -> str:
    key = {k: cfg[k] for k in ("name", "protocol_version", "version", "inputs", "periods")}
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


def run_dir(cfg: dict) -> Path:
    d = C.ROOT / cfg["run"]["root"] / run_id(cfg)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _j(p: Path):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def code_key() -> str:
    return V.code_hash(CODE_MODULES)


def tcfg(cfg: dict) -> dict:
    t = dict(cfg["training"])
    return t


def _setup(threads: int):
    import numba
    from ...featgen.campaign4 import high_qos
    high_qos()
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))


# ------------------------------------------------------------------------------------------------ inputs per Oracle
class OracleInputs:
    """Features of one feature set, references, support, labels, preprocessing (written under <run>/inputs/<o>)."""

    def __init__(self, cfg: dict, rd: Path, grids, o: str, threads: int, compute_refs: bool = True):
        from . import inputs as IN
        from . import labels as LB
        from . import prep as PP
        from . import references as RF
        self.o = o
        d = rd / "inputs" / o
        d.mkdir(parents=True, exist_ok=True)
        self.dir = d
        t0 = time.perf_counter()
        self.feat = IN.Features(cfg, grids, o)
        self.audit = IN.audit(self.feat)
        refdir = rd / "references"
        self.ref = {p: RF.get(cfg, grids, o, p, refdir, threads, compute=compute_refs) for p in ("train", "holdout")}
        if any(v is None for v in self.ref.values()):
            raise RuntimeError(f"{o}: reference missing (run --refs)")
        self.side = {p: RF.side_series(grids, p, r) for p, r in self.ref.items()}
        g = grids.g["train"]
        self.rows = LB.support_rows(g.n, g.L, grids.warm)
        self.y = LB.position_labels(self.side["train"], self.rows)
        end_ns = C.iso_to_ns(cfg["periods"]["train"][1])
        if not LB.check_label_end(grids.minutes["train"], self.rows, end_ns):
            raise RuntimeError("a training label reaches the holdout")
        self.pp = PP.fit(self.feat.X, self.rows)
        self.Xn = PP.apply(self.feat.X, self.pp)
        ysha = hashlib.sha256(np.ascontiguousarray(self.rows).tobytes() + np.ascontiguousarray(self.y).tobytes())
        self.signature = {"protocol_version": cfg["protocol_version"], "features_sha": self.feat.sha(),
                          "feature_columns_sha": hashlib.sha256("|".join(self.feat.names).encode()).hexdigest()[:16],
                          "preprocessing_sha": PP.sha(self.pp), "rows_labels_sha": ysha.hexdigest()[:16]}
        exe_next = grids.g["train"].exe[self.rows + 1]
        cnt = {"oracle": o, "rows_period": int(g.n), "L": int(g.L), "warm": grids.warm,
               "support_rows": int(len(self.rows)), "first_row": int(self.rows[0]), "last_row": int(self.rows[-1]),
               "first_minute_utc": _iso(grids.minutes["train"][self.rows[0]]),
               "last_label_minute_utc": _iso(grids.minutes["train"][self.rows[-1] + 1]),
               "excluded_rows": 0, "exclusion_rule": "none: every decision row [warm, L - 1] (t + 1 <= L)",
               "rows_next_open_not_executable": int((~exe_next).sum()),
               "class_rows": {nm: int((self.y == c).sum()) for c, nm in enumerate(LB.CLASS_NAMES)},
               "label_changes": int((np.diff(self.side["train"][self.rows[0]:self.rows[-1] + 2].astype(np.int64)) != 0).sum()),
               "n_features": len(self.feat.names), "seconds": time.perf_counter() - t0}
        self.counts = cnt
        if not (d / "inputs.json").exists():
            atomic_write_json({"counts": cnt, "signature": self.signature, "audit": self.audit,
                               "provenance": self.feat.provenance(),
                               "references": {p: RF.summary(r) for p, r in self.ref.items()},
                               "preprocessing": PP.to_json(self.pp, self.feat.names),
                               "features_spec": self.feat.spec_path, "features_spec_sha256": self.feat.spec_sha256,
                               "t": V.now()}, d / "inputs.json")
        else:
            old = _j(d / "inputs.json")
            if old["signature"] != self.signature:
                raise RuntimeError(f"{o}: inputs changed since {d / 'inputs.json'} was written")


def _iso(minute) -> str:
    import datetime as dt
    return dt.datetime.fromtimestamp(int(minute) * 60, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def legacy_support(cfg: dict) -> dict:
    """Rows removed by the historical protocol (only reported; never used for a fit)."""
    p = _j(C.ROOT / cfg["inputs"]["historical_neural_campaign"] / "prep" / "prepare.json") or {}
    t = p.get("trainset_full", {})
    return {"source": cfg["inputs"]["historical_neural_campaign"] + "/prep/prepare.json",
            "support_rows": t.get("support_rows"), "forced_keep_rows_removed": t.get("forced_keep_rows"),
            "rows_warm_to_L_minus_1": t.get("rows_warm_to_L_minus_1"),
            "note": "historical support: rows with >= 1 legal non-KEEP action of the teacher state (forced KEEP rows "
                    "removed), masked CE over reachable sides, 8 account columns in the head"}


# ------------------------------------------------------------------------------------------------ plan
def specs(cfg: dict, n_feat: int) -> list[dict]:
    from . import nets as N
    out = []
    for fam in FAM_ORDER:
        for L in cfg["architectures"]["windows"][fam]:
            for size in ("S", "L"):
                sc = N.size_config(fam, L, size, n_feat)
                out.append(dict(sc, id=f"{fam}__L{L}__{size}"))
    return out


def est_rate(sp: dict) -> float:
    """Seconds per sample-pass measured in the historical campaign (same GPU, same encoders; ordering / ETA only)."""
    hist = {("GRU", 1024, "L"): 322, ("GRU", 1024, "S"): 162, ("GRU", 256, "L"): 72, ("GRU", 256, "S"): 44,
            ("GRU", 64, "L"): 20, ("GRU", 64, "S"): 15, ("MLP", 1, "L"): 6, ("MLP", 1, "S"): 6,
            ("PATCH_TRANSFORMER", 1024, "L"): 41, ("PATCH_TRANSFORMER", 1024, "S"): 43,
            ("PATCH_TRANSFORMER", 256, "L"): 15, ("PATCH_TRANSFORMER", 256, "S"): 16,
            ("PATCH_TRANSFORMER", 64, "L"): 15, ("PATCH_TRANSFORMER", 64, "S"): 16, ("TCN", 1024, "L"): 399,
            ("TCN", 1024, "S"): 171, ("TCN", 256, "L"): 107, ("TCN", 256, "S"): 42, ("TCN", 64, "L"): 26,
            ("TCN", 64, "S"): 19}
    return hist[(sp["family"], sp["L"], sp["size"])] / 386392.0


def freeze_plan(cfg: dict, rd: Path, oi: OracleInputs) -> dict:
    f = rd / "plan.json"
    key = code_key()
    if f.exists():
        p = _j(f)
        am = _j(rd / "plan_amendments.json") or {"amendments": []}
        k = p["code_key"]
        for a in am["amendments"]:
            if a["from_key"] == k:
                k = a["to_key"]
        if k != key or p["config_sha256"] != C.sha(CONFIG):
            raise RuntimeError(f"code or config changed after the plan was frozen (plan {p['code_key']} -> {k}, now "
                               f"{key}): document an amendment that cannot change a result, or use a new run id")
        return p
    import torch
    sp = specs(cfg, len(oi.feat.names))
    bad = [s["id"] for s in sp if not s["within_tolerance"]]
    if bad:
        raise RuntimeError(f"sizes outside the tolerance: {bad}")
    first = cfg["architectures"]["first_fit"]
    rest = sorted([s for s in sp if s["id"] != first], key=lambda s: (est_rate(s), s["id"]))
    order = [first] + [s["id"] for s in rest]
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=C.ROOT).stdout.strip()
    except OSError:
        head = None
    p = {"run_id": rd.name, "protocol_version": cfg["protocol_version"], "config": "configs/" + CONFIG.name,
         "config_sha256": C.sha(CONFIG), "code_key": key, "code_modules": list(CODE_MODULES), "git_head": head,
         "frozen_at": V.now(), "terminal_semantics": "mtm_v2", "comparison_oracle": CMP_ORACLE,
         "comparison_signature": oi.signature, "feature_columns": oi.feat.names, "specs": sp, "order": order,
         "n_fits": {"comparison_nn": len(sp), "evaluations": 3 * len(sp), "lgbm": 1},
         "training": cfg["training"], "selection_rule": cfg["metric"]["selection"],
         "environment": {"torch": torch.__version__, "cuda": torch.version.cuda,
                         "cudnn": torch.backends.cudnn.version(),
                         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                         "lock": "requirements-nn.lock.txt", "lock_sha256": C.sha(C.ROOT / "requirements-nn.lock.txt")}}
    atomic_write_json(p, f)
    return p


# ------------------------------------------------------------------------------------------------ fits / evaluations
def predict_period(model, d, grids, p: str, rows_period: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from .predict import predict_scores, target_sides
    sc = predict_scores(model, d.X, rows_period + grids.offset[p])
    return sc, target_sides(sc)


def eval_ckpt(cfg, grids, fd: Path, tag: str, model, d, side_ref: np.ndarray, p: str, label: str, extra: dict) -> dict:
    """Prediction of period p (saved with its sha BEFORE the executor), then J and the separate execution."""
    from . import evaluate as EV
    from . import predict as PR
    r = _j(fd / f"{tag}.json")
    if r:
        return r
    r0, L = grids.period_rows(p)
    rows = np.arange(r0, L, dtype=np.int64)
    fpred = fd / f"{tag}_prediction.parquet"
    t0 = time.perf_counter()
    if fpred.exists():
        rows_s, sc, sides = PR.read(fpred)
        pinfo = {"file": str(fpred), "sha256": PR.pred_sha(rows_s, sc, sides), "rows": int(len(rows_s)), "reused": True}
        if not np.array_equal(rows_s, rows):
            raise RuntimeError(f"{fpred}: rows")
    else:
        sc, sides = predict_period(model, d, grids, p, rows)
        pinfo = PR.write(fpred, rows, sc, sides, p)
    t_pred = time.perf_counter() - t0
    res = EV.evaluate_prediction(grids, p, rows, sides, side_ref, label)
    rows_s, sc2, sides2 = PR.read(fpred)                      # the ledger did not touch the saved prediction
    if PR.pred_sha(rows_s, sc2, sides2) != pinfo["sha256"]:
        raise RuntimeError("prediction changed after execution")
    res["prediction"] = dict(pinfo, file=str(Path(pinfo["file"]).relative_to(C.ROOT)).replace("\\", "/"),
                             seconds=t_pred, predicted_class_rows={nm: int((sides == s).sum())
                                                                    for nm, s in (("FLAT", 0), ("LONG", 1), ("SHORT", -1))})
    return EV.write_eval(fd, tag, res, dict(extra, period=p))


def _short(r: dict) -> str:
    m, e = r["metrics"], r["economics"]
    return (f"J {m['J']:.4f} Lpos {m['L_position']:.4f} F1_5 {m['tol5']['f1']:.4f} ev {m['events_student']}/"
            f"{m['events_ref']} match5 {m['tol5']['matched']} trades {e['trades']} PnL {e['pnl_usdc']:+.1f}")


def first_batch_debug(cfg, rd: Path, oi: OracleInputs, d, sp: dict) -> dict:
    f = rd / "compare" / "first_batch_debug.json"
    if f.exists():
        return _j(f)
    import torch
    B, seed, L = cfg["training"]["batch"], cfg["training"]["seed"], sp["L"]
    perm = np.random.default_rng([seed, 1]).permutation(d.n)[:B]
    g = d.rows[torch.as_tensor(perm, device=d.dev)]
    xb = d.windows(g, L)
    rows = oi.rows[perm]
    exp = np.stack([oi.Xn[r - L + 1:r + 1] for r in rows])
    out = {"spec": sp["id"], "batch_shape": list(xb.shape), "dtype": str(xb.dtype), "device": str(xb.device),
           "window_rows_equal_matrix": bool(np.array_equal(xb.cpu().numpy(), exp)),
           "first_rows": rows[:8].tolist(), "labels_first": oi.y[perm][:8].tolist(),
           "label_counts_batch": {nm: int((oi.y[perm] == c).sum()) for c, nm in enumerate(("FLAT", "LONG", "SHORT"))},
           "columns": len(oi.feat.names), "column_sources": _source_counts(oi.feat.provenance()),
           "support_rows": d.n, "excluded_rows": 0, "exclusion_reason": "none",
           "model_inputs": "market window only (B, L, F); forward(x) has no context argument", "t": V.now()}
    atomic_write_json(out, f)
    V.log(f"first batch: {out['batch_shape']} windows==matrix {out['window_rows_equal_matrix']} "
          f"labels {out['label_counts_batch']} sources {out['column_sources']}")
    if not out["window_rows_equal_matrix"]:
        raise RuntimeError("first batch windows != matrix rows")
    return out


def _source_counts(prov: list[dict]) -> dict:
    out = {}
    for p in prov:
        k = p["source"] if p["source"] == "BASE" else f"generator:{p['family']}"
        out[k] = out.get(k, 0) + 1
    return out


def fit_compare(cfg, rd: Path, grids, oi: OracleInputs, d, sp: dict) -> dict:
    import torch
    from .train import fit, load_ckpt
    fd = rd / "compare" / "fits" / sp["id"]
    done = fd / "evals.json"
    if done.exists():
        return _j(done)
    recipe = {k: sp[k] for k in ("id", "family", "L", "size", "width")}
    rec = _j(fd / "train.json")
    if not (rec and rec.get("complete")):
        t0 = time.perf_counter()
        rec = fit(recipe, d, tcfg(cfg), fd, cfg["training"]["epochs"], oi.signature, log=V.log)
        V.log(f"fit {sp['id']}: {time.perf_counter() - t0:.0f}s")
    out = {"id": sp["id"], "spec": sp, "evals": {}}
    for e in cfg["training"]["checkpoints"]:
        model = load_ckpt(fd / f"ckpt_ep{e}.pt", d.dev, oi.signature)
        r = eval_ckpt(cfg, grids, fd, f"holdout_ep{e}", model, d, oi.side["holdout"], "holdout",
                      f"mo_{sp['id']}_ep{e}", {"id": sp["id"], "epoch": e, "spec": sp})
        del model
        torch.cuda.empty_cache()
        out["evals"][str(e)] = {k: r[k] for k in ("status", "metrics", "metrics_executed", "economics", "checks",
                                                  "prediction", "raw_vs_executed_rows_differ")}
        V.log(f"eval {sp['id']} ep{e}: {r['status']} {_short(r)}")
    out["train"] = {k: rec[k] for k in ("params", "steps_per_epoch", "total_steps_planned", "skipped_steps",
                                        "oom_events", "microbatch", "seconds_total", "diag", "epochs", "support_rows")}
    atomic_write_json(out, done)
    return out


def controls(cfg, rd: Path, grids, oi: OracleInputs) -> dict:
    from . import evaluate as EV
    from . import lgbm as LG
    from . import predict as PR
    out = {}
    r0, L = grids.period_rows("holdout")
    rows = np.arange(r0, L, dtype=np.int64)
    for nm, s in (("FLAT", 0), ("LONG", 1), ("SHORT", -1)):
        cd = rd / "compare" / "controls" / f"CONST_{nm}"
        r = _j(cd / "holdout.json")
        if not r:
            sides = np.full(len(rows), s, np.int8)
            sc = np.zeros((len(rows), 3), np.float32)
            sc[:, {0: 0, 1: 1, -1: 2}[s]] = 1.0
            cd.mkdir(parents=True, exist_ok=True)
            pinfo = PR.write(cd / "holdout_prediction.parquet", rows, sc, sides, "holdout")
            res = EV.evaluate_prediction(grids, "holdout", rows, sides, oi.side["holdout"], f"mo_const_{nm}")
            res["prediction"] = dict(pinfo, file=str(Path(pinfo["file"]).relative_to(C.ROOT)).replace("\\", "/"))
            r = EV.write_eval(cd, "holdout", res, {"id": f"CONST_{nm}", "period": "holdout"})
        out[f"CONST_{nm}"] = r
        V.log(f"control CONST_{nm}: {r['status']} {_short(r)}")
    cd = rd / "compare" / "controls" / "LGBM15_POSITION"
    r = _j(cd / "holdout.json")
    if not r:
        if not (cd / "fit.json").exists():
            LG.fit(oi.feat.X, oi.rows, oi.y, cfg["controls"]["lgbm15"], cd)
        sc = LG.predict(cd, oi.feat.X, rows + grids.offset["holdout"])
        sides = PR.target_sides(sc)
        pinfo = PR.write(cd / "holdout_prediction.parquet", rows, sc, sides, "holdout")
        res = EV.evaluate_prediction(grids, "holdout", rows, sides, oi.side["holdout"], "mo_lgbm15")
        res["prediction"] = dict(pinfo, file=str(Path(pinfo["file"]).relative_to(C.ROOT)).replace("\\", "/"))
        r = EV.write_eval(cd, "holdout", res, {"id": "LGBM15_POSITION", "period": "holdout", "fit": _j(cd / "fit.json")})
    out["LGBM15_POSITION"] = r
    V.log(f"control LGBM15_POSITION: {r['status']} {_short(r)}")
    return out


def sel_key(m: dict, sp: dict, e: int) -> tuple:
    return (m["J"], m["L_position"], -m["tol5"]["f1"], sp["params"], sp["L"], e, sp["id"])


def select(cfg, rd: Path, plan: dict) -> dict:
    f = rd / "selection.json"
    if f.exists():
        return _j(f)
    rows = []
    for sp in plan["specs"]:
        ev = _j(rd / "compare" / "fits" / sp["id"] / "evals.json")
        if not ev:
            raise RuntimeError(f"comparison incomplete: {sp['id']}")
        for e, r in ev["evals"].items():
            if r["status"] != "COMPLETE":
                raise RuntimeError(f"invalid evaluation {sp['id']} ep{e}")
            m = r["metrics"]
            rows.append({"key": sel_key(m, sp, int(e)), "id": sp["id"], "epoch": int(e), "J": m["J"],
                         "L_position": m["L_position"], "F1_TOL5": m["tol5"]["f1"], "params": sp["params"],
                         "L": sp["L"], "prediction_sha256": r["prediction"]["sha256"]})
    rows.sort(key=lambda x: x["key"])
    w = rows[0]
    sp = next(s for s in plan["specs"] if s["id"] == w["id"])
    fam_present = sorted(str(p.relative_to(rd)) for p in (rd / "family").rglob("*.json")) if (rd / "family").exists() else []
    out = {"frozen_at": V.now(), "rule": cfg["metric"]["selection"], "n_evaluations": len(rows),
           "ranking": [{k: v for k, v in r.items() if k != "key"} for r in rows],
           "winner": {"id": w["id"], "epoch": w["epoch"], "J": w["J"], "L_position": w["L_position"],
                      "F1_TOL5": w["F1_TOL5"], "spec": sp},
           "recipe": {"family": sp["family"], "L": sp["L"], "size": sp["size"], "width": sp["width"],
                      "depth": sp["depth"], "receptive_field": sp["receptive_field"], "checkpoint_pass": w["epoch"],
                      "training": cfg["training"], "preprocessing": cfg["features"]["preprocessing"],
                      "prediction": cfg["prediction"]["rule"], "seed": cfg["training"]["seed"]},
           "status_note": "exploratory selection on a previously viewed holdout (the user's decision): not an "
                          "independent / blind confirmation; PnL did not take part",
           "family_files_present_at_freeze": fam_present}
    out["sha256"] = hashlib.sha256(json.dumps({k: out[k] for k in ("winner", "recipe")}, sort_keys=True)
                                   .encode()).hexdigest()
    if fam_present:
        raise RuntimeError("a family result exists before the selection was frozen")
    atomic_write_json(out, f)
    V.log(f"selection frozen: {w['id']} ep{w['epoch']} J {w['J']:.4f}")
    return out


def progress(rd: Path, plan: dict, n_support: int, current: str | None, t0: float) -> dict:
    import psutil
    done, rem = 0, 0.0
    for sp in plan["specs"]:
        fd = rd / "compare" / "fits" / sp["id"]
        if (fd / "evals.json").exists():
            done += 1
            continue
        rem += est_rate(sp) * n_support * 12
    meas = []
    for sp in plan["specs"]:
        tr = _j(rd / "compare" / "fits" / sp["id"] / "train.json")
        if tr and tr.get("complete"):
            meas.append(tr["seconds_total"] / (tr["support_rows"] * len(tr["epochs"])) / est_rate(sp))
    factor = float(np.median(meas)) if meas else 1.0
    out = {"t": V.now(), "comparison_fits_done": done, "comparison_fits": len(plan["specs"]), "current": current,
           "estimated_remaining_training_hours": rem * factor / 3600.0,
           "estimate_basis": f"historical seconds per sample-pass x measured/historical factor {factor:.3f} "
                             f"({len(meas)} finished fits)",
           "ram_used_gb": (psutil.virtual_memory().total - psutil.virtual_memory().available) / 1e9,
           "process_rss_gb": psutil.Process().memory_info().rss / 1e9, "session_seconds": time.perf_counter() - t0}
    atomic_write_json(out, rd / "progress.json")
    return out


def run_compare(cfg, rd: Path, grids, threads: int, only_first: bool) -> None:
    from .train import TrainData
    t0 = time.perf_counter()
    oi = OracleInputs(cfg, rd, grids, CMP_ORACLE, threads, compute_refs=False)
    plan = freeze_plan(cfg, rd, oi)
    d = TrainData(oi.Xn, oi.rows, oi.y, "cuda")
    by = {s["id"]: s for s in plan["specs"]}
    first_batch_debug(cfg, rd, oi, d, by[plan["order"][0]])
    for sid in plan["order"][:1] if only_first else plan["order"]:
        progress(rd, plan, d.n, sid, t0)
        fit_compare(cfg, rd, grids, oi, d, by[sid])
    progress(rd, plan, d.n, None, t0)
    if only_first:
        return
    controls(cfg, rd, grids, oi)
    select(cfg, rd, plan)


# ------------------------------------------------------------------------------------------------ family
def run_refs(cfg, rd: Path, grids, threads: int) -> dict:
    from . import references as RF
    man = RF.manifest(cfg)
    out = {}
    order = sorted(man, key=lambda o: (man[o]["K_calibration"] is not None, man[o]["K_calibration"] or 0, o))
    for o in order:
        for p in ("train", "holdout"):
            t0 = time.perf_counter()
            r = RF.get(cfg, grids, o, p, rd / "references", threads)
            out[f"{o}/{p}"] = RF.summary(r)
            V.log(f"reference {o}/{p}: {r['status']} trades {r['n_trades']} log_opt {r['log_opt']:.3f} "
                  f"({time.perf_counter() - t0:.0f}s)")
    atomic_write_json({"t": V.now(), "references": out}, rd / "references" / "references.json")
    return out


def family_member(cfg, rd: Path, grids, o: str, sel: dict, plan: dict, threads: int) -> dict:
    import torch
    from . import references as RF
    from .train import TrainData, fit, load_ckpt
    fd = rd / "family" / o
    done = fd / "result.json"
    if done.exists():
        return _j(done)
    po = RF.manifest(cfg)[o]
    rec = sel["recipe"]
    e = int(rec["checkpoint_pass"])
    oi = OracleInputs(cfg, rd, grids, o, threads, compute_refs=False)
    out = {"oracle": o, "role": po["role"], "f": po["f"], "h_min": po["h_min"], "K_train": po["K_calibration"],
           "K_holdout": po["K_eval"], "n_features": len(oi.feat.names), "counts": oi.counts,
           "references": {p: RF.summary(r) for p, r in oi.ref.items()},
           "reference_net_return_holdout": RF.net_return(oi.ref["holdout"], grids.g["holdout"].equity0),
           "selection_sha256": sel["sha256"], "evals": {}}
    if po["role"] == "control":
        if (oi.y != 0).any():
            raise RuntimeError("f0_h0 labels are not constant FLAT")
        out["model"] = "CONST_FLAT (label constant FLAT; no network fit)"
        from . import evaluate as EV
        from . import predict as PR
        for p in ("train", "holdout"):
            r0, L = grids.period_rows(p)
            rows = np.arange(r0, L, dtype=np.int64)
            sides = np.zeros(len(rows), np.int8)
            sc = np.zeros((len(rows), 3), np.float32)
            sc[:, 0] = 1.0
            fd.mkdir(parents=True, exist_ok=True)
            pinfo = PR.write(fd / f"{p}_prediction.parquet", rows, sc, sides, p)
            res = EV.evaluate_prediction(grids, p, rows, sides, oi.side[p], f"mo_fam_{o}_{p}")
            res["prediction"] = dict(pinfo, file=str(Path(pinfo["file"]).relative_to(C.ROOT)).replace("\\", "/"))
            r = EV.write_eval(fd, p, res, {"oracle": o, "period": p})
            out["evals"][p] = {k: r[k] for k in ("status", "metrics", "metrics_executed", "economics", "checks",
                                                 "prediction")}
        atomic_write_json(out, done)
        return out
    d = TrainData(oi.Xn, oi.rows, oi.y, "cuda")
    if o == CMP_ORACLE:
        cdir = rd / "compare" / "fits" / sel["winner"]["id"]
        ck = cdir / f"ckpt_ep{e}.pt"
        if plan["comparison_signature"] != oi.signature:
            raise RuntimeError("f4_h120 inputs differ from the comparison inputs")
        out["model"] = f"reused comparison fit {sel['winner']['id']} pass {e}"
        tr = _j(cdir / "train.json")
    else:
        recipe = {"id": f"family__{rec['family']}__L{rec['L']}__{rec['size']}", "family": rec["family"], "L": rec["L"],
                  "size": rec["size"], "width": rec["width"]}
        tr = _j(fd / "train.json")
        if not (tr and tr.get("complete")):
            t0 = time.perf_counter()
            tr = fit(recipe, d, tcfg(cfg), fd, e, oi.signature, log=V.log)
            V.log(f"family fit {o}: {time.perf_counter() - t0:.0f}s")
        ck = fd / f"ckpt_ep{e}.pt"
        out["model"] = f"{recipe['id']} pass {e} (frozen recipe, own features F = {len(oi.feat.names)})"
    model = load_ckpt(ck, "cuda", oi.signature)
    from .nets import n_params
    out["params"] = n_params(model)
    out["train"] = {k: tr.get(k) for k in ("params", "steps_per_epoch", "total_steps_planned", "skipped_steps",
                                           "oom_events", "microbatch", "seconds_total", "diag", "support_rows")}
    for p in ("train", "holdout"):
        tag = p
        if o == CMP_ORACLE and p == "holdout":
            src = rd / "compare" / "fits" / sel["winner"]["id"] / f"holdout_ep{e}.json"
            r = _j(src)
            out["evals"][p] = {k: r[k] for k in ("status", "metrics", "metrics_executed", "economics", "checks",
                                                 "prediction")}
            out["evals"][p]["source"] = str(src.relative_to(C.ROOT)).replace("\\", "/")
            continue
        r = eval_ckpt(cfg, grids, fd, tag, model, d, oi.side[p], p, f"mo_fam_{o}_{p}", {"oracle": o, "epoch": e})
        out["evals"][p] = {k: r[k] for k in ("status", "metrics", "metrics_executed", "economics", "checks",
                                             "prediction")}
        V.log(f"family {o} {p}: {r['status']} {_short(r)}")
    del model, d
    torch.cuda.empty_cache()
    atomic_write_json(out, done)
    return out


def family_table(cfg, rd: Path, sel: dict) -> dict:
    from .. import pareto as PA
    from . import references as RF
    man = RF.manifest(cfg)
    rows = []
    for o in man:
        r = _j(rd / "family" / o / "result.json")
        if not r:
            rows.append({"oracle": o, "status": "NOT_RUN"})
            continue
        h, t = r["evals"]["holdout"], r["evals"]["train"]
        rows.append({"oracle": o, "role": r["role"], "model": r["model"], "n_features": r["n_features"],
                     "params": r.get("params"), "J_train": t["metrics"]["J"], "J_holdout": h["metrics"]["J"],
                     "L_position_holdout": h["metrics"]["L_position"], "F1_TOL5_holdout": h["metrics"]["tol5"]["f1"],
                     "matched_tol5_holdout": h["metrics"]["tol5"]["matched"], "events_ref_holdout": h["metrics"]["events_ref"],
                     "events_pred_holdout": h["metrics"]["events_student"], "trades_holdout": h["economics"]["trades"],
                     "pnl_usdc_holdout": h["economics"]["pnl_usdc"], "net_return_holdout": h["economics"]["net_return"],
                     "mdd_holdout": h["economics"]["max_drawdown_close"], "fees_holdout": h["economics"]["fees"],
                     "funding_holdout": h["economics"]["funding"], "reference_net_return_holdout":
                     r["reference_net_return_holdout"], "reference_trades_holdout": r["references"]["holdout"]["n_trades"],
                     "status": "COMPLETE" if h["status"] == t["status"] == "COMPLETE" else "INVALID"})
    ok = [x for x in rows if x.get("status") == "COMPLETE"]
    ids = [("FLAT(f0_h0)" if x["role"] == "control" else x["oracle"]) for x in ok]
    X = [x["reference_net_return_holdout"] for x in ok]
    Y = [x["net_return_holdout"] for x in ok]
    kn = PA.knee(ids, X, Y, 0.05) if ok else {"status": "no points"}
    out = {"t": V.now(), "selection_sha256": sel["sha256"], "rows": rows, "pareto": kn,
           "pareto_note": "X = Oracle's own holdout reference (keeps its K / h_min), Y = its Student's executed "
                          "predictions without teacher constraints (asymmetry recorded, not repaired)",
           "complete": all(x.get("status") == "COMPLETE" for x in rows)}
    atomic_write_json(out, rd / "family_table.json")
    return out


def run_family(cfg, rd: Path, grids, threads: int) -> None:
    from . import references as RF
    plan = _j(rd / "plan.json")
    sel = _j(rd / "selection.json")
    if not (plan and sel):
        raise RuntimeError("the family stage needs the frozen plan and selection")
    for o in RF.manifest(cfg):
        V.log(f"family {o}")
        family_member(cfg, rd, grids, o, sel, plan, threads)
    t = family_table(cfg, rd, sel)
    V.log(f"family table complete={t['complete']} knee {t['pareto'].get('knee')} {t['pareto'].get('status')}")
    atomic_write_json({"t": V.now(), "complete": t["complete"]}, rd / "campaign_complete.json")


def status(cfg, rd: Path) -> dict:
    return {"run_id": rd.name, "protocol_version": cfg["protocol_version"], "plan_frozen": (rd / "plan.json").exists(),
            "selection_frozen": (rd / "selection.json").exists(), "progress": _j(rd / "progress.json"),
            "family_done": sorted(p.parent.name for p in (rd / "family").glob("*/result.json")) if (rd / "family").exists() else [],
            "complete": (rd / "campaign_complete.json").exists(), "stopped": _j(rd / STOP_MARKER),
            "withdrawn_stages": list(WITHDRAWN_STAGES)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for a in ("prepare", "first", "compare", "refs", "family", "report"):
        ap.add_argument(f"--{a}", action="store_true")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(argv)
    cfg = load_config()
    rd = run_dir(cfg)
    if a.report:
        from .report import build
        print(build(cfg, rd))
        return 0
    if not (a.prepare or a.first or a.compare or a.refs or a.family):
        print(json.dumps(status(cfg, rd), indent=1))
        return 0
    asked = [s for s in WITHDRAWN_STAGES if getattr(a, s)]
    if asked:
        raise SystemExit(f"market_only_position_v1 stages {asked} are withdrawn (instruction version 4, "
                         f"{rd / STOP_MARKER}); use students/market_only/expanding.py (student_expanding_v1)")
    _setup(a.threads)
    from .inputs import Grids
    grids = Grids(cfg)
    if a.prepare:
        oi = OracleInputs(cfg, rd, grids, CMP_ORACLE, a.threads, compute_refs=False)
        atomic_write_json({"t": V.now(), "oracle": CMP_ORACLE, "counts": oi.counts, "signature": oi.signature,
                           "legacy_support": legacy_support(cfg), "audit_ok": oi.audit["ok"]},
                          rd / "inputs" / "prepare.json")
        V.log(f"prepare: {json.dumps(oi.counts)}")
    if a.refs:
        run_refs(cfg, rd, grids, a.threads)
    if a.first or a.compare:
        run_compare(cfg, rd, grids, a.threads, only_first=a.first and not a.compare)
    if a.family:
        run_family(cfg, rd, grids, a.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
