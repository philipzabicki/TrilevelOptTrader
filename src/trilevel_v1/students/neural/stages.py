"""Stages of the neural f4_h120 campaign (docs/neural_students_contract.md Â§7â€“Â§9).

  plan       frozen before the first fit: config / code hashes, the 60 selection specs with their sizes, the order
  A          60 fits on the selection horizon (seed 37), checkpoints 3 / 6 / 12, each checkpoint replayed on the
             validation period (FLAT / 10 000, K_val) -> 180 evaluations; LightGBM T1 / T2 and constants on validation
  select     per (family, target) the lowest validation J (ties: L_position, F1_TOL5, params, window, checkpoint,
             id); main candidate; L = 1 control; written with its sha before any benchmark replay
  B          the 12 selections x seeds 37, 38, 39 trained from scratch on the full development (preprocessing and s
             refitted) to the selected pass; own replays of the development after the warm-up (K_cal) and of the
             benchmark (K_eval); LightGBM full, constants, saved models
Every result is an atomic file; complete files are never recomputed."""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json

from .. import common as C
from .. import v2common as V

CODE_MODULES = V.MOD_SHARED + V.MOD_TEACHER + (
    "students/tp_exec.py", "students/tp_metrics.py", "students/tp_labels.py", "students/pb_final.py",
    "students/revalue.py", "students/soft.py", "students/pilot.py",
    "students/neural/nets.py", "students/neural/data.py", "students/neural/prep.py", "students/neural/train.py",
    "students/neural/exec.py", "students/neural/evaluate.py", "students/neural/controls.py",
    "students/neural/stages.py")
TARGETS = ("T1_POSITION", "T2_ADVANTAGE", "T3_SOFT_PREFERENCE")
FAM_ORDER = ("MLP", "TCN", "GRU", "PATCH_TRANSFORMER")
SEL_KEYS = ("J", "L_position", "neg_F1", "params", "L", "epoch", "id")


def code_key() -> str:
    return V.code_hash(CODE_MODULES)


def _j(p: Path):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def spec_id(target, family, L, size, seed, hor) -> str:
    return f"{hor}__{target}__{family}__L{L}__{size}__s{seed}"


def selection_specs(cfg: dict, n_feat: int) -> list[dict]:
    from . import nets as N
    out = []
    for target in TARGETS:
        for fam in FAM_ORDER:
            for L in cfg["architectures"]["windows"][fam]:
                for size in ("S", "L"):
                    sc = N.size_config(fam, L, size, n_feat)
                    p = N._count(fam, L, sc["width"], n_feat, target)
                    out.append({"id": spec_id(target, fam, L, size, 37, "sel"), "target": target, "family": fam,
                                "L": L, "size": size, "width": sc["width"], "params": p, "seed": 37,
                                "horizon": "selection", "depth": sc["depth"], "receptive_field": sc["receptive_field"],
                                "within_tolerance": abs(p / sc["target_params"] - 1) <= cfg["architectures"]["sizes"]["tolerance"],
                                "flops_per_window": N.flops_per_window(fam, L, sc["width"], n_feat)})
    return out


def est_cost(sp: dict) -> float:
    """Relative training cost for the order / ETA before measurement (seconds per sample, from the GPU benchmark
    of the plan: GRU ~ 2.4e-7 s / MFLOP-ish; refined from the measured throughput of finished fits)."""
    base = {"MLP": 2e-5, "PATCH_TRANSFORMER": 1.4e-4, "GRU": 9.4e-4, "TCN": 1.05e-3}[sp["family"]]
    if sp.get("flops_per_window") is None:
        return base
    scale = sp["flops_per_window"] / {"MLP": 4e6, "PATCH_TRANSFORMER": 2.6e8, "GRU": 4.0e9, "TCN": 4.1e9}[sp["family"]]
    return base * max(scale, 0.02)


def _amended_key(rd: Path, key: str) -> str:
    """Follow the documented code amendments of the frozen plan (plan_amendments.json: from_key -> to_key, files,
    reason). An amendment is written only for a fix that cannot change a computed result (execution order, a
    crash before any result of the affected stage); the plan itself is never rewritten."""
    am = _j(rd / "plan_amendments.json") or {"amendments": []}
    for a in am["amendments"]:
        if a["from_key"] == key:
            key = a["to_key"]
    return key


def freeze_plan(cfg: dict, rd: Path, inp, prep: dict) -> dict:
    import subprocess
    import torch
    f = rd / "plan.json"
    from .campaign import CONFIG
    key = code_key()
    if f.exists():
        p = json.loads(f.read_text())
        if p["code_key"] != key and _amended_key(rd, p["code_key"]) == key:
            p = dict(p, code_key_amended=key)
        if p.get("code_key_amended", p["code_key"]) != key or p["config_sha256"] != C.sha(CONFIG):
            raise RuntimeError("code or config changed after the plan was frozen: a new campaign id is needed "
                               f"(plan {p['code_key']} / now {key})")
        return p
    specs = selection_specs(cfg, len(inp.names))
    bad = [s["id"] for s in specs if not s["within_tolerance"]]
    if bad:
        raise RuntimeError(f"sizes outside the tolerance: {bad}")
    order = sorted(range(len(specs)), key=lambda i: (est_cost(specs[i]), i))
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=C.ROOT).stdout.strip()
    except OSError:
        head = None
    p = {"campaign_id": rd.name, "config": "configs/" + CONFIG.name, "config_sha256": C.sha(CONFIG),
         "code_key": key, "code_modules": list(CODE_MODULES), "git_head": head, "frozen_at": V.now(),
         "terminal_semantics": V.TERMINAL, "prepare_sha256": C.sha(rd / "prep" / "prepare.json"),
         "feature_columns": inp.names, "context_columns": list(cfg["context"]["columns"]),
         "periods": prep["periods"], "K": cfg["oracle"]["K_expected"],
         "selection_specs": specs, "selection_order": [specs[i]["id"] for i in order],
         "n_fits_planned": {"selection": len(specs), "final": 36, "total_nn": len(specs) + 36, "lgbm": 4},
         "environment": {"torch": torch.__version__, "cuda": torch.version.cuda,
                         "cudnn": torch.backends.cudnn.version(),
                         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                         "lock": "requirements-nn.lock.txt", "lock_sha256": C.sha(C.ROOT / "requirements-nn.lock.txt")},
         "rule": {k: cfg["evaluation"][k] for k in ("selection", "main_candidate", "control_L1", "signal_rule")}}
    atomic_write_json(p, f)
    return p


# ------------------------------------------------------------------------------------------------ shared state
class State:
    """Per-process caches: GPU data per horizon, references, sides."""

    def __init__(self, cfg, rd, inp):
        from .prep import load_trainset
        self.cfg, self.rd, self.inp = cfg, rd, inp
        self.prep = _j(rd / "prep" / "prepare.json")
        self.ts = {h: load_trainset(rd / "prep", h) for h in ("selection", "full")}
        for h in self.ts:
            ts = self.ts[h]
            lg = ts["legal"]
            k = lg[:, 1:].sum(axis=1)
            msq = np.where(lg[:, 1:], ts["A"][:, 1:] ** 2, 0.0).sum(axis=1) / k
            s = math.sqrt(float(msq.mean()))
            if s != self.prep[f"trainset_{h}"]["A_scale_s"]:
                raise RuntimeError(f"{h}: recomputed s {s} != prepared {self.prep[f'trainset_{h}']['A_scale_s']}")
            ts["s"] = s
        self.refs = {p: inp.reference(p) for p in ("selection", "validation", "calibration", "benchmark")}
        from .evaluate import ref_side
        self.rside = {p: ref_side(inp, p, r) for p, r in self.refs.items()}
        for p, a in self.rside.items():                               # for the report figures
            f = rd / "prep" / f"reference_side_{p}.npy"
            if not f.exists():
                np.save(f, a)
        self._gpu = {}
        self._xn = {}

    def xn(self, hor: str) -> np.ndarray:
        if hor not in self._xn:
            from . import data as D
            ts = self.ts[hor]
            pp = {"median": ts["median"], "mean": ts["mean"], "scale": ts["scale"]}
            self._xn[hor] = D.apply_preprocessing(self.inp.X, pp)
        return self._xn[hor]

    def gpu(self, hor: str):
        if hor not in self._gpu:
            from .train import GpuData
            self._gpu.clear()
            import torch
            torch.cuda.empty_cache()
            self._gpu[hor] = GpuData(self.xn(hor), self.ts[hor], self.ts[hor]["s"])
        return self._gpu[hor]


def _tcfg(cfg):
    t = dict(cfg["training"])
    t["lr_min"] = 3e-6
    return t


# ------------------------------------------------------------------------------------------------ evaluation helpers
def eval_neural(S: State, model, spec: dict, p: str, K: int, warm_keep: int, label: str) -> dict:
    from . import evaluate as EV
    from . import exec as EX
    from . import nets as N
    from .train import encode
    inp = S.inp
    g = inp.grids[p][1]
    hor = spec["horizon"]
    d = S.gpu(hor)
    rows = np.arange(warm_keep, g.L, dtype=np.int64)                 # decision rows of the replay
    t0 = time.perf_counter()
    Z = np.zeros((g.n, N.D_Z), np.float32)
    Z[rows] = encode(model, d.X, rows + inp.offset[p], spec["L"])
    t_enc = time.perf_counter() - t0
    head = EX.Head(spec["target"], Z=Z, W=N.head_arrays(model))
    res = EV.run(inp, p, head, K, warm_keep, S.rside[p], lambda ev, ctx: EV.native_scores_nn(model, Z[ev], ctx), label)
    res["seconds_encode"] = t_enc
    res["encode_rows"] = int(len(rows))
    return res


def eval_tree(S: State, target: str, lib, flat, p: str, K: int, warm_keep: int, label: str) -> dict:
    from . import evaluate as EV
    from . import exec as EX
    Xm = S.inp.period_X(p)
    head = EX.Head(target, flat=flat, Xm=Xm)
    return EV.run(S.inp, p, head, K, warm_keep, S.rside[p],
                  lambda ev, ctx: EV.native_scores_tree(lib, Xm[ev], ctx, target), label)


def eval_constant(S: State, side: int, p: str, K: int, warm_keep: int, label: str) -> dict:
    from . import controls as CT
    from . import evaluate as EV
    sim = CT.constant_trades(S.inp, p, side, K, warm_keep)
    res = EV.score(S.inp, p, sim["trades"], sim["cash_final_solver"], warm_keep, K, S.rside[p], label,
                   {"side_before": sim["log"]["side_before"]})
    res["trades_arr"] = sim["trades"]
    res["actions"] = sim["log"]["action"]
    res["native_check"] = {"constant_request": True}
    return res


def _short(rec: dict) -> str:
    m, e = rec["metrics"], rec["economics"]
    return (f"J {m['J']:.4f} Lpos {m['L_position']:.4f} F1_5 {m['tol5']['f1']:.4f} ev {m['events_student']}/"
            f"{m['events_ref']} match5 {m['tol5']['matched']} open {e['openings']} PnL {e['pnl_usdc']:+.1f}")


# ------------------------------------------------------------------------------------------------ stage A
def fit_and_eval_A(S: State, spec: dict) -> dict:
    import torch
    from . import evaluate as EV
    from .train import fit, load_ckpt
    cfg, rd = S.cfg, S.rd
    fd = rd / "A" / "fits" / spec["id"]
    done = fd / "evals.json"
    if done.exists():
        return _j(done)
    d = S.gpu("selection")
    rec = _j(fd / "train.json")
    if not (rec and rec.get("complete")):
        t0 = time.perf_counter()
        rec = fit(spec, d, len(S.inp.names), _tcfg(cfg), fd, cfg["training"]["epochs"], log=V.log)
        V.log(f"A fit {spec['id']}: {time.perf_counter() - t0:.0f}s")
    K = cfg["oracle"]["K_expected"]["validation"]
    out = {"id": spec["id"], "spec": spec, "evals": {}}
    for e in cfg["training"]["checkpoints"]:
        tag = f"val_ep{e}"
        r = _j(fd / f"{tag}.json")
        if not r:
            model = load_ckpt(fd / f"ckpt_ep{e}.pt", len(S.inp.names))
            res = eval_neural(S, model, spec, "validation", K, 0, f"nn_{spec['id']}_{tag}")
            r = EV.write(fd, tag, res, {"id": spec["id"], "epoch": e, "period": "validation", "K": K, "spec": spec})
            del model
            torch.cuda.empty_cache()
        out["evals"][str(e)] = {k: r[k] for k in ("status", "metrics", "economics", "budget", "native_check")}
        V.log(f"A eval {spec['id']} ep{e}: {r['status']} {_short(r)}")
    out["train"] = {k: rec[k] for k in ("params", "steps_per_epoch", "total_steps_planned", "skipped_steps",
                                        "oom_events", "microbatch", "seconds_total", "diag", "epochs")}
    atomic_write_json(out, done)
    return out


def controls_A(S: State) -> dict:
    from . import controls as CT
    from . import evaluate as EV
    cfg, rd = S.cfg, S.rd
    K = cfg["oracle"]["K_expected"]["validation"]
    out = {}
    for target in ("T1_POSITION", "T2_ADVANTAGE"):
        cd = rd / "A" / "controls" / f"LGBM15_{target}"
        r = _j(cd / "val.json")
        if not r:
            if not (cd / "fit.json").exists():
                CT.fit_lgbm(target, S.inp.X, S.ts["selection"], cfg["controls"]["lgbm15"], cd)
            lib, flat = CT.load_lgbm(target, cd)
            res = eval_tree(S, target, lib, flat, "validation", K, 0, f"lgbm_{target}_val")
            r = EV.write(cd, "val", res, {"id": f"LGBM15_{target}", "period": "validation", "K": K,
                                          "fit": _j(cd / "fit.json")})
        out[f"LGBM15_{target}"] = r
        V.log(f"A control LGBM15_{target}: {r['status']} {_short(r)}")
    for nm, sd in (("FLAT", 0), ("LONG", 1), ("SHORT", -1)):
        cd = rd / "A" / "controls" / f"CONST_{nm}"
        r = _j(cd / "val.json")
        if not r:
            res = eval_constant(S, sd, "validation", K, 0, f"const_{nm}_val")
            r = EV.write(cd, "val", res, {"id": f"CONST_{nm}", "period": "validation", "K": K})
        out[f"CONST_{nm}"] = r
        V.log(f"A control CONST_{nm}: {r['status']} {_short(r)}")
    return out


def sel_key(r: dict, spec: dict, e: int) -> tuple:
    m = r["metrics"]
    return (m["J"], m["L_position"], -m["tol5"]["f1"], spec["params"], spec["L"], e, spec["id"])


def select(S: State, plan: dict) -> dict:
    """The frozen stage-A selection (written once, before any benchmark replay)."""
    rd = S.rd
    f = rd / "selection.json"
    if f.exists():
        return _j(f)
    rows = []
    for sp in plan["selection_specs"]:
        ev = _j(rd / "A" / "fits" / sp["id"] / "evals.json")
        if not ev:
            raise RuntimeError(f"stage A incomplete: {sp['id']}")
        for e, r in ev["evals"].items():
            if r["status"] != "COMPLETE":
                raise RuntimeError(f"invalid evaluation {sp['id']} ep{e}")
            rows.append((sel_key(r, sp, int(e)), sp, int(e), r))
    pairs = {}
    for k, sp, e, r in rows:
        pk = (sp["target"], sp["family"])
        if pk not in pairs or k < pairs[pk][0]:
            pairs[pk] = (k, sp, e, r)
    sel = []
    for (t, fam), (k, sp, e, r) in sorted(pairs.items(), key=lambda kv: (TARGETS.index(kv[0][0]),
                                                                          FAM_ORDER.index(kv[0][1]))):
        sel.append({"target": t, "family": fam, "size": sp["size"], "L": sp["L"], "width": sp["width"],
                    "params": sp["params"], "epoch": e, "selection_spec": sp["id"],
                    "validation": {"J": r["metrics"]["J"], "L_position": r["metrics"]["L_position"],
                                   "F1_TOL5": r["metrics"]["tol5"]["f1"]}})
    main = min(sel, key=lambda s: (s["validation"]["J"], s["validation"]["L_position"], -s["validation"]["F1_TOL5"],
                                   s["params"], s["L"], s["epoch"], s["selection_spec"]))
    ctrl = []
    for cid in ("LGBM15_T1_POSITION", "LGBM15_T2_ADVANTAGE", "CONST_FLAT", "CONST_LONG", "CONST_SHORT"):
        r = _j(rd / "A" / "controls" / cid / "val.json")
        ctrl.append({"id": cid, "J": r["metrics"]["J"], "L_position": r["metrics"]["L_position"],
                     "F1_TOL5": r["metrics"]["tol5"]["f1"]})
    control = min(ctrl, key=lambda c: (c["J"], c["L_position"], -c["F1_TOL5"], c["id"]))
    out = {"frozen_at": V.now(), "before_benchmark": True, "selected": sel, "main_candidate": main,
           "control_L1": control, "controls_validation": ctrl,
           "benchmark_files_present_at_freeze": sorted(str(p.relative_to(rd)) for p in rd.rglob("bench*.json"))}
    out["sha256"] = hashlib.sha256(json.dumps({k: out[k] for k in ("selected", "main_candidate", "control_L1")},
                                              sort_keys=True).encode()).hexdigest()
    if out["benchmark_files_present_at_freeze"]:
        raise RuntimeError("a benchmark result exists before the selection was frozen")
    atomic_write_json(out, f)
    V.log(f"selection frozen: main {main['selection_spec']} ep{main['epoch']} J {main['validation']['J']:.4f}; "
          f"control {control['id']} J {control['J']:.4f}")
    return out


# ------------------------------------------------------------------------------------------------ stage B
def final_specs(sel: dict, plan: dict | None = None) -> list[dict]:
    """The 36 final fits. flops_per_window (only the execution order / ETA uses it, never a result) is copied from
    the plan's selection spec; amendment A1 (plan_amendments.json): before it the key was missing and run_all
    stopped with KeyError at the start of stage B."""
    flops = {sp["id"]: sp["flops_per_window"] for sp in (plan or {}).get("selection_specs", [])}
    out = []
    for s in sel["selected"]:
        for seed in (37, 38, 39):
            out.append({"id": spec_id(s["target"], s["family"], s["L"], s["size"], seed, "full"), "target": s["target"],
                        "family": s["family"], "L": s["L"], "size": s["size"], "width": s["width"],
                        "params": s["params"], "seed": seed, "horizon": "full", "epoch": s["epoch"],
                        "selection_spec": s["selection_spec"], "flops_per_window": flops.get(s["selection_spec"])})
    return out


def b_file_tag(tag: str) -> str:
    """File stem of a stage-B fit replay. Amendment A2 (plan_amendments.json): the development replay ("train")
    is stored as dev.json because train.json of the fit directory is the training record."""
    return {"train": "dev", "bench": "bench"}[tag]


def fit_and_eval_B(S: State, spec: dict) -> dict:
    import torch
    from . import evaluate as EV
    from .train import fit, load_ckpt
    cfg, rd = S.cfg, S.rd
    fd = rd / "B" / "fits" / spec["id"]
    done = fd / "evals.json"
    if done.exists():
        return _j(done)
    if not (rd / "selection.json").exists():
        raise RuntimeError("stage B before the frozen selection")
    d = S.gpu("full")
    rec = _j(fd / "train.json")
    if not (rec and rec.get("complete")):
        t0 = time.perf_counter()
        rec = fit(spec, d, len(S.inp.names), _tcfg(cfg), fd, int(spec["epoch"]), log=V.log)
        V.log(f"B fit {spec['id']}: {time.perf_counter() - t0:.0f}s")
    e = int(spec["epoch"])
    model = load_ckpt(fd / f"ckpt_ep{e}.pt", len(S.inp.names))
    out = {"id": spec["id"], "spec": spec, "evals": {}}
    for p, tag, K, wk in (("calibration", "train", cfg["oracle"]["K_expected"]["calibration"], S.inp.warm),
                          ("benchmark", "bench", cfg["oracle"]["K_expected"]["benchmark"], 0)):
        ft = b_file_tag(tag)
        r = _j(fd / f"{ft}.json")
        if not r:
            res = eval_neural(S, model, spec, p, K, wk, f"nn_{spec['id']}_{tag}")
            r = EV.write(fd, ft, res, {"id": spec["id"], "epoch": e, "period": p, "K": K, "spec": spec})
        out["evals"][tag] = {k: r[k] for k in ("status", "metrics", "economics", "budget", "native_check")}
        V.log(f"B eval {spec['id']} {tag}: {r['status']} {_short(r)}")
    del model
    torch.cuda.empty_cache()
    out["train"] = {k: rec[k] for k in ("params", "steps_per_epoch", "total_steps_planned", "skipped_steps",
                                        "oom_events", "microbatch", "seconds_total", "diag", "epochs")}
    atomic_write_json(out, done)
    return out


def controls_B(S: State) -> dict:
    from . import controls as CT
    from . import evaluate as EV
    cfg, rd = S.cfg, S.rd
    out = {}
    for target in ("T1_POSITION", "T2_ADVANTAGE"):
        cd = rd / "B" / "controls" / f"LGBM15_{target}"
        if not (cd / "fit.json").exists():
            CT.fit_lgbm(target, S.inp.X, S.ts["full"], cfg["controls"]["lgbm15"], cd)
        lib, flat = CT.load_lgbm(target, cd)
        for p, tag, K, wk in (("calibration", "train", cfg["oracle"]["K_expected"]["calibration"], S.inp.warm),
                              ("benchmark", "bench", cfg["oracle"]["K_expected"]["benchmark"], 0)):
            r = _j(cd / f"{tag}.json")
            if not r:
                res = eval_tree(S, target, lib, flat, p, K, wk, f"lgbm_{target}_{tag}")
                r = EV.write(cd, tag, res, {"id": f"LGBM15_{target}", "period": p, "K": K, "fit": _j(cd / "fit.json")})
            out[f"LGBM15_{target}/{tag}"] = r
            V.log(f"B control LGBM15_{target} {tag}: {r['status']} {_short(r)}")
    for nm, sd in (("FLAT", 0), ("LONG", 1), ("SHORT", -1)):
        cd = rd / "B" / "controls" / f"CONST_{nm}"
        for p, tag, K, wk in (("calibration", "train", cfg["oracle"]["K_expected"]["calibration"], S.inp.warm),
                              ("benchmark", "bench", cfg["oracle"]["K_expected"]["benchmark"], 0)):
            r = _j(cd / f"{tag}.json")
            if not r:
                res = eval_constant(S, sd, p, K, wk, f"const_{nm}_{tag}")
                r = EV.write(cd, tag, res, {"id": f"CONST_{nm}", "period": p, "K": K})
            out[f"CONST_{nm}/{tag}"] = r
            V.log(f"B control CONST_{nm} {tag}: {r['status']} {_short(r)}")
    return out


def saved_models(S: State) -> dict:
    """M1_POSITION, M1_POSITION_BUDGET, L2_SAVED of the closed final M1 test (b804298894fa): benchmark / training
    results of the same metric module and mtm_v2, reported only."""
    src = C.ROOT / S.cfg["inputs"]["position_budget_final_run"] / "oracles" / "f4_h120"
    out = {}
    for v in ("M1_POSITION", "M1_POSITION_BUDGET", "L2_SAVED"):
        for tag, fn in (("bench", "eval.json"), ("train", "train.json")):
            r = _j(src / v / fn)
            if r:
                out[f"{v}/{tag}"] = {"status": r.get("status"), "metrics": r["metrics"], "economics": r["economics"],
                                     "budget": r.get("budget"), "source": str((src / v / fn).relative_to(C.ROOT)),
                                     "note": "trained on the old target protocol (different support / weights); "
                                             "the training replay is on the full calibration (contaminated for "
                                             "validation)"}
    atomic_write_json(out, S.rd / "B" / "saved_models.json")
    return out


# ------------------------------------------------------------------------------------------------ progress
def progress(S: State, plan: dict, current: str | None = None, t_start: float | None = None) -> dict:
    import psutil
    rd = S.rd
    a_done = sum(1 for sp in plan["selection_specs"] if (rd / "A" / "fits" / sp["id"] / "evals.json").exists())
    sel = _j(rd / "selection.json")
    b_specs = final_specs(sel, plan) if sel else []
    b_done = sum(1 for sp in b_specs if (rd / "B" / "fits" / sp["id"] / "evals.json").exists())
    # measured seconds per sample-pass of finished fits -> remaining estimate
    rates = {}
    for sp in plan["selection_specs"]:
        tr = _j(rd / "A" / "fits" / sp["id"] / "train.json")
        if tr and tr.get("complete"):
            rates[(sp["family"], sp["L"], sp["size"])] = tr["seconds_total"] / (tr["support_rows"] * len(tr["epochs"]))
    rem = 0.0
    n_sel = S.ts["selection"]["grow"].shape[0]
    n_full = S.ts["full"]["grow"].shape[0]
    for sp in plan["selection_specs"]:
        if not (rd / "A" / "fits" / sp["id"] / "evals.json").exists():
            r = rates.get((sp["family"], sp["L"], sp["size"]), est_cost(sp))
            rem += r * n_sel * 12
    for sp in b_specs:
        if not (rd / "B" / "fits" / sp["id"] / "evals.json").exists():
            r = rates.get((sp["family"], sp["L"], sp["size"]), est_cost(sp))
            rem += r * n_full * sp["epoch"]
    vm = psutil.virtual_memory()
    out = {"t": V.now(), "selection_fits_done": a_done, "selection_fits": len(plan["selection_specs"]),
           "final_fits_done": b_done, "final_fits": 36, "nn_fits_done": a_done + b_done, "nn_fits_total": 96,
           "current": current, "estimated_remaining_training_hours": rem / 3600.0,
           "estimate_basis": "measured seconds per sample-pass of finished fits of the same (family, L, size); "
                             "the GPU benchmark otherwise; stage B assumes the selected passes",
           "ram_used_gb": (vm.total - vm.available) / 1e9, "process_rss_gb": psutil.Process().memory_info().rss / 1e9}
    try:
        import torch
        out["vram_reserved_gb"] = torch.cuda.memory_reserved() / 1e9
    except Exception:
        pass
    if t_start:
        out["session_seconds"] = time.perf_counter() - t_start
    atomic_write_json(out, rd / "progress.json")
    return out


def run_all(cfg: dict, rd: Path, inp, threads: int) -> None:
    t_start = time.perf_counter()
    prep = _j(rd / "prep" / "prepare.json")
    plan = freeze_plan(cfg, rd, inp, prep)
    S = State(cfg, rd, inp)
    by_id = {s["id"]: s for s in plan["selection_specs"]}
    for sid in plan["selection_order"]:
        progress(S, plan, sid, t_start)
        fit_and_eval_A(S, by_id[sid])
    controls_A(S)
    sel = select(S, plan)
    specs = final_specs(sel, plan)
    order = sorted(specs, key=lambda s: (est_cost(s) * s["epoch"], s["id"]))
    for sp in order:
        progress(S, plan, sp["id"], t_start)
        fit_and_eval_B(S, sp)
    controls_B(S)
    saved_models(S)
    progress(S, plan, None, t_start)
    atomic_write_json({"t": V.now(), "complete": True}, rd / "campaign_complete.json")
    V.log("campaign complete")


def status(cfg: dict, rd: Path) -> dict:
    out = {"campaign_id": rd.name, "prepare": (_j(rd / "prep" / "prepare.json") or {}).get("status"),
           "plan_frozen": (rd / "plan.json").exists(), "selection_frozen": (rd / "selection.json").exists(),
           "complete": (rd / "campaign_complete.json").exists(), "progress": _j(rd / "progress.json")}
    return out


# ------------------------------------------------------------------------------------------------ technical smoke
def smoke(cfg: dict, rd: Path, inp) -> dict:
    """Technical test before the campaign (instruction §11), never a result: on a frozen 2048-row subset of the
    selection support, every family (window 1024 / 1 for MLP, size S) x target: gradient reaches every parameter,
    no non-finite value, 150 optimizer steps (lr 1e-3 constant) lower the eval-mode loss of the subset; one MLP per
    target and one TCN-1024 are replayed on the validation period end to end (encode, replay, native check)."""
    import torch
    from . import evaluate as EV
    from .train import build_model, loss_fn
    S = State(cfg, rd, inp)
    d = S.gpu("selection")
    sub = torch.as_tensor(np.sort(np.random.default_rng(2026).choice(d.n, 2048, replace=False)), device=d.dev)
    out = {"t": V.now(), "subset_rows": 2048, "note": "technical smoke on a frozen subset; not a campaign result",
           "cases": []}
    for target in TARGETS:
        for fam, L in (("MLP", 1), ("TCN", 1024), ("GRU", 1024), ("PATCH_TRANSFORMER", 1024)):
            from . import nets as N
            w = N.size_config(fam, L, "S", len(inp.names))["width"]
            spec = {"id": f"smoke_{target}_{fam}_{L}", "target": target, "family": fam, "L": L, "size": "S",
                    "width": w, "seed": 37, "horizon": "selection"}
            m = build_model(spec, len(inp.names), 37)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)

            def sub_loss():
                m.eval()
                tot = 0.0
                with torch.no_grad():
                    for k in range(0, len(sub), 256):
                        i = sub[k:k + 256]
                        tot += float(loss_fn(target, m(d.windows(d.grow[i], L), d.ctx[i]), d, i).sum())
                m.train()
                return tot / len(sub)
            l0 = sub_loss()
            t0 = time.perf_counter()
            g = torch.Generator(device="cpu").manual_seed(1)
            nograd, nonfinite = [], False
            for step in range(150):
                i = sub[torch.randint(0, len(sub), (256,), generator=g).to(d.dev)]
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = m(d.windows(d.grow[i], L), d.ctx[i])
                lv = loss_fn(target, o, d, i).mean()
                lv.backward()
                if step == 0:
                    nograd = [n for n, p_ in m.named_parameters() if p_.grad is None or float(p_.grad.abs().sum()) == 0]
                gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                nonfinite |= not bool(torch.isfinite(gn)) or not bool(torch.isfinite(lv))
                opt.step()
            l1 = sub_loss()
            case = {"id": spec["id"], "loss_before": l0, "loss_after": l1, "decreased": l1 < l0,
                    "params_without_gradient": nograd, "non_finite": nonfinite, "seconds": time.perf_counter() - t0}
            if fam == "MLP" or (fam == "TCN" and target == "T3_SOFT_PREFERENCE"):
                res = eval_neural(S, m, spec, "validation", cfg["oracle"]["K_expected"]["validation"], 0,
                                  f"smoke_{spec['id']}")
                case["validation_replay"] = {"checks_ok": res["checks"]["ok"], "native": res["native_check"],
                                             "J": res["metrics"]["J"], "openings": res["economics"]["openings"],
                                             "seconds_encode": res["seconds_encode"],
                                             "seconds_replay": res["seconds_replay"]}
            out["cases"].append(case)
            V.log(f"smoke {spec['id']}: loss {l0:.4f} -> {l1:.4f} nograd {len(nograd)} nonfinite {nonfinite}"
                  + (f" replay ok {case['validation_replay']['checks_ok']}" if "validation_replay" in case else ""))
            del m, opt
            torch.cuda.empty_cache()
    # every other evaluation path of the campaign on the real periods (outputs only under <run>/smoke)
    import copy
    from . import controls as CT
    sd = rd / "smoke"
    paths = {}
    m = build_model({"family": "MLP", "L": 1, "width": 64, "target": "T2_ADVANTAGE"}, len(inp.names), 37)
    spec = {"id": "smoke_paths", "target": "T2_ADVANTAGE", "family": "MLP", "L": 1, "horizon": "full"}
    for p_, K, wk in (("calibration", cfg["oracle"]["K_expected"]["calibration"], inp.warm),
                      ("benchmark", cfg["oracle"]["K_expected"]["benchmark"], 0)):
        r = eval_neural(S, m, spec, p_, K, wk, f"smoke_paths_{p_}")
        r2 = EV.write(sd / "paths", f"nn_{p_}", r, {"id": "smoke_paths"})
        paths[f"nn_{p_}"] = {"status": r2["status"], "native": r2["native_check"]["evaluated_rows"],
                             "seconds_encode": r2["seconds_encode"], "seconds_replay": r2["seconds_replay"]}
    del m
    torch.cuda.empty_cache()
    cc = copy.deepcopy(cfg["controls"]["lgbm15"])
    cc["num_iterations"] = 10
    for target in ("T1_POSITION", "T2_ADVANTAGE"):
        cd = sd / "paths" / f"lgbm_{target}"
        CT.fit_lgbm(target, inp.X, S.ts["selection"], cc, cd)
        lib, flat = CT.load_lgbm(target, cd)
        r = eval_tree(S, target, lib, flat, "validation", cfg["oracle"]["K_expected"]["validation"], 0,
                      f"smoke_lgbm_{target}")
        r2 = EV.write(cd, "val", r, {"id": f"smoke_lgbm_{target}"})
        paths[f"lgbm_{target}"] = {"status": r2["status"], "native": r2["native_check"]}
    r = eval_constant(S, 1, "calibration", cfg["oracle"]["K_expected"]["calibration"], inp.warm, "smoke_const")
    r2 = EV.write(sd / "paths", "const_long_train", r, {"id": "smoke_const"})
    paths["const_long_train"] = {"status": r2["status"], "openings": r2["economics"]["openings"]}
    out["paths"] = paths
    out["ok"] = all(c["decreased"] and not c["params_without_gradient"] and not c["non_finite"] and
                    c.get("validation_replay", {}).get("checks_ok", True) for c in out["cases"]) and         all(v["status"] == "COMPLETE" for v in paths.values())
    atomic_write_json(out, rd / "smoke" / "smoke.json")
    V.log(f"smoke ok {out['ok']}: {json.dumps(paths)}")
    return out
