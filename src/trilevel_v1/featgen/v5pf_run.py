"""Driver of the trial "v5 with the correction learned on forecasts of earlier minutes" (instruction
TRILEVELOPTTRADER_V5_PROGNOZY_Z_WCZESNIEJSZYCH_MINUT.md; config configs/v5_prefix_forecast_v1.json;
docs/v5_prefix_forecast_contract.md; script scripts/run_v5_prefix_forecast.ps1).

    --plan     freeze the plan (config sha, code version, realisation ids, seed derivation, check of no repeated
               feature paths, gate rule) before the first result
    --checks   before the new draws: reproduction of stored v5 records of fdf62d6 (path full), leak check of the
               prefix forecasts on an example fold, CE of the base model on the original targets
    --stage1   96 paired realisations on f0.25_h0 (three paths, four cases, two features)
    --gate     the frozen rule on Ps of f0.25_h0 -> gate.json (decides whether stage 2 runs)
    --stage2   96 paired realisations on funl_h0, only if gate.json says so (otherwise a no-op with a message)
    --costs    measured preparation (full / prefix base fits, corrections) and evaluation times on one fixed target
    --summary  tables (reports/v5_prefix_forecast) from the banks
    --status   status (nothing computed)
Without a switch: plan, checks, stage1, gate, stage2 (if the gate opens), costs, summary. A finished unit (teacher x
realisation) is written at once and never recomputed; base forecasts are cached on disk (cache/)."""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import mch, mcmp, metric5, rwg_real, v5pf

ROOT = mcmp.ROOT
CONFIG = ROOT / "configs" / "v5_prefix_forecast_v1.json"
FEATS = ("sig", "ctl")


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def out_root(cfg=None) -> Path:
    cfg = cfg or load_config()
    return ROOT / cfg["output"]["root"]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def process_material(rule: str, sid: str, r: int, role: str) -> dict:
    if rule == "mchoice-proc-1.0":                    # the previous trial (no teacher in the material)
        return {"rule": rule, "real": int(r), "role": role}
    return {"rule": rule, "teacher": sid, "real": int(r), "role": role}


# ------------------------------------------------------------------------------------------------ inputs
class Exp:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.root = out_root(self.cfg)
        self.m = rwg_real.Market(rwg_real.load_config())
        self.n = self.m.n
        self.v5cfg = self.m.v5cfg
        self.ref, self.cc = self.v5cfg["reference"], self.v5cfg["correction"]
        self.zero_tol = float(self.v5cfg["score"]["control_loss_zero_mean_ce"])
        self.w = float(self.cfg["known_answer"]["mix_weight"])
        self.scen = self.cfg["known_answer"]["scenarios"]
        self.cache = self.root / "cache"
        self._blk = {}
        self._null = {}

    def block(self, sid: str) -> dict:
        if sid not in self._blk:
            cx = self.cfg["context"]
            X, names = self.m.X(sid, cx)
            sm = self.cfg["sample"]
            folds = self.m.folds(sid, sm["seed"], sm["size"])
            for f in folds:
                if len(f["train"]) != sm["train"] or len(f["val"]) != sm["val"]:
                    raise RuntimeError("stored sample sizes differ from the config")
            sh = self.m.shifts(sid, cx)
            q = self.m.q(sid)
            t = self.m.teacher(sid)
            self._blk[sid] = {"X": X, "names": names, "xh": [metric5.col_hash(X[:, j]) for j in range(X.shape[1])],
                              "folds": folds, "shifts": [sh[f["fold"]] for f in folds], "q": q,
                              "q0": mch.q_mix(q, self.w), "tkey": metric5.sha(t.signature)}
        return self._blk[sid]

    def processes(self, rule: str, sid: str, r: int) -> tuple:
        return tuple(mch.ar_sign(process_material(rule, sid, r, role), self.n) for role in FEATS)

    def base(self, sid: str, tid: str, q_tr: np.ndarray, fi: int, cache: bool = True) -> v5pf.BaseFold:
        b = self.block(sid)
        return v5pf.BaseFold(b["X"], b["xh"], q_tr, b["folds"][fi], self.ref, tid, b["tkey"],
                             self.cache if cache else None)


def unit_key(sid: str, rule: str, r: int) -> str:
    return f"{sid}|{rule}|r{r}"


def run_unit(ex: Exp, sid: str, r: int, rule: str) -> dict:
    """All cases, both features and the three paths of one realisation on one teacher."""
    t_unit = time.perf_counter()
    b = ex.block(sid)
    zs, zc = ex.processes(rule, sid, r)
    feats = {"sig": zs[:, None], "ctl": zc[:, None]}
    classes = {}
    for sc in ex.scen:
        classes.setdefault(float(sc["train"]), []).append(sc)
    acc = {}
    diag = []
    tm = {"base_s": 0.0, "base_cached": 0, "base_folds": 0, "path_s": 0.0, "eval_s": 0.0, "evals": 0}
    for A, scs in classes.items():
        q_tr = mch.q_shift(b["q0"], A, zs) if A else b["q0"]
        tid = f"v5pf|w{ex.w:g}|A{A:g}|" + (f"{rule}|{sid}|r{r}" if A else "null")
        for fi, f in enumerate(b["folds"]):
            ve = np.asarray(f["val"], np.int64)
            memo = ex._null.get((sid, fi)) if not A else None
            if memo is None:
                base = ex.base(sid, tid, q_tr, fi)
                pfs = {p: v5pf.PathFold(b["X"], base, p, q_tr, b["q0"][ve], f, b["shifts"][fi], ex.cc)
                       for p in v5pf.PATHS}
                tm["base_s"] += base.prep_s
                tm["base_cached"] += int(base.cached)
                tm["base_folds"] += 1
                tm["path_s"] += sum(p.prep_s for p in pfs.values())
                if not A:
                    ex._null[(sid, fi)] = (base, pfs)
            else:
                base, pfs = memo
            qvs = [mch.q_shift(b["q0"][ve], float(sc["val"]), zs[ve]) for sc in scs]
            vh = {p: v5pf._hb(pf.f["F0_v"]) for p, pf in pfs.items()}
            if len(set(vh.values())) != 1:
                raise RuntimeError("validation base forecast differs between the paths")
            diag.append({"class": A, "fold": f["fold"], "base": base.diag, "base_key": base.key,
                         "val_base_hash": vh["full"],
                         "ce_val_base": {sc["id"]: v5pf.mean_ce(base.F0_v, qv) for sc, qv in zip(scs, qvs)},
                         "paths": {p: {"rows_hash": pf.rows_hash, "input_hash": pf.input_hash, "rows": int(pf.f["train"].size),
                                       "control_splits": pf.control_splits, "ce_train_base": pf.ce_train_base,
                                       "ce_train_control": pf.ce_train_control} for p, pf in pfs.items()}})
            for p, pf in pfs.items():
                for fn, Z in feats.items():
                    t0 = time.perf_counter()
                    r5 = pf.eval(Z, qvs)
                    tm["eval_s"] += time.perf_counter() - t0
                    tm["evals"] += 1
                    for si, sc in enumerate(scs):
                        rs = r5["res"][si]
                        a = acc.setdefault((sc["id"], fn, p), [])
                        a.append({"fold": f["fold"], "n": r5["n"], "L_control": rs["L_control"], "L": rs["L"],
                                  "start_tree": r5["start_tree"], "z_splits": r5["z_splits"],
                                  "rows_hash": pf.rows_hash, "input_hash": pf.input_hash})
    recs = []
    for (scid, fn, p), pf in acc.items():
        nat = mch.combine_v5(pf, ex.zero_tol)
        recs.append({"scenario": scid, "feature": fn, "path": p,
                     "native": {k: nat.get(k) for k in ("s", "raw", "penalty", "score", "status", "L_control", "L",
                                                        "n_eval")},
                     "folds": pf})
    tm["unit_s"] = time.perf_counter() - t_unit
    return {"key": unit_key(sid, rule, r), "teacher": sid, "rule": rule, "real": int(r),
            "z_hash": {"sig": metric5.col_hash(zs), "ctl": metric5.col_hash(zc)},
            "records": recs, "diag": diag, "timing": tm, "written_at": _now()}


# ------------------------------------------------------------------------------------------------ bank
def bank_path(root: Path, name: str) -> Path:
    return root / "bank" / f"{name}.jsonl"


def bank_read(root: Path, name: str) -> dict:
    p = bank_path(root, name)
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                u = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[u["key"]] = u
    return out


def bank_append(root: Path, name: str, unit: dict) -> None:
    p = bank_path(root, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    cut = p.exists() and p.stat().st_size > 0 and not p.read_bytes().endswith(b"\n")
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(("\n" if cut else "") + json.dumps(unit) + "\n")
        fh.flush()


# ------------------------------------------------------------------------------------------------ plan
def git_head() -> str:
    return rwg_real.git_head()


def git_dirty() -> bool:
    import subprocess
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                             text=True).stdout
        return bool(out.strip())
    except Exception:
        return True


def code_hash() -> str:
    import hashlib
    h = hashlib.sha256()
    for f in ("v5pf.py", "v5pf_run.py", "mch.py", "metric5.py", "gbdt5.py"):
        h.update((Path(__file__).parent / f).read_bytes())
    return h.hexdigest()[:16]


def make_plan(log=print) -> dict:
    cfg = load_config()
    root = out_root(cfg)
    pf = root / "plan.json"
    if pf.exists():
        return json.loads(pf.read_text())
    ex = Exp(cfg)
    ka = cfg["known_answer"]
    pr = ka["process"]
    R = int(pr["realizations"])
    teachers = [cfg["teachers"]["stage1"], cfg["teachers"]["stage2"]]
    hashes = {}
    for sid in teachers:
        for r in range(R):
            for role in FEATS:
                hashes[f"{sid}|r{r}|{role}"] = metric5.col_hash(
                    mch.ar_sign(process_material(pr["rule"], sid, r, role), ex.n))
    old = {}
    for r in range(24):                                   # the 24 realisations of the previous trial
        for role in FEATS:
            old[f"old|r{r}|{role}"] = metric5.col_hash(
                mch.ar_sign(process_material("mchoice-proc-1.0", "", r, role), ex.n))
    allh = list(hashes.values()) + list(old.values())
    dup = len(allh) - len(set(allh))
    lay = {}
    for sid in teachers:
        b = ex.block(sid)
        lay[sid] = [{"fold": f["fold"], "a": f["a"], "b": f["b"], "n_val": f["n_val"],
                     "groups": [[int(g.min()), int(g.max()), int(g.size)] for g in v5pf.groups(f["train"])],
                     "shifts": b["shifts"][i], "train_hash": v5pf._hb(f["train"]), "val_hash": v5pf._hb(f["val"])}
                    for i, f in enumerate(b["folds"])]
    plan = {"version": v5pf.VERSION, "config": "configs/v5_prefix_forecast_v1.json", "config_sha": mcmp.sha(cfg),
            "code": {"head": git_head(), "dirty_tracked": git_dirty(), "code_hash": code_hash(),
                     "metric": metric5.METRIC5_VERSION, "gbdt": "gbdt-softce2-1.0"},
            "source": {"comparison_plan_key": ex.m.old["plan_key"], "samples_sha": ex.m.old["samples_sha"],
                       "data_key": ex.m.data.data_key, "v5_config_sha": mcmp.sha(ex.v5cfg)},
            "teachers": cfg["teachers"], "layout": lay,
            "realisations": {"per_teacher": R, "ids": {sid: [unit_key(sid, pr["rule"], r) for r in range(R)]
                                                       for sid in teachers},
                             "seed_derivation": pr["seed"], "feature_path_hashes": hashes,
                             "previous_trial_hashes": old, "duplicate_paths": dup},
            "counts": {"units_per_teacher": R, "records_per_unit": len(ka["scenarios"]) * 2 * len(cfg["paths"]),
                       "fold_evaluations_per_unit": 3 * 5 * 2 * len(cfg["paths"])},
            "gate": cfg["gate"], "bootstrap": cfg["bootstrap"],
            "created_at": _now(), "written_before_results": True}
    if dup:
        raise RuntimeError(f"{dup} repeated feature paths: the plan is not written")
    plan["plan_key"] = mcmp.sha({k: plan[k] for k in ("config_sha", "source", "layout", "realisations")})
    atomic_json(plan, pf)
    log(f"plan {plan['plan_key']} written: {R} realisations x 2 teachers, duplicate feature paths {dup}, "
        f"code {plan['code']['head'][:8]} dirty={plan['code']['dirty_tracked']}")
    return plan


def require_plan(root: Path) -> dict:
    p = root / "plan.json"
    if not p.exists():
        raise RuntimeError("run --plan first (the plan is frozen before the first result)")
    plan = json.loads(p.read_text())
    if plan["config_sha"] != mcmp.sha(load_config()):
        raise RuntimeError("the config changed after the plan was frozen")
    return plan


# ------------------------------------------------------------------------------------------------ checks
def run_checks(log=print) -> dict:
    cfg = load_config()
    ex = Exp(cfg)
    root = ex.root
    require_plan(root)
    out = {"created_at": _now()}
    # 1. reproduction of stored v5 records (path full)
    from . import mch_real
    old = mch_real.bank_read(mch_real.out_root(), "controls")
    rp = cfg["reproduction"]
    rows, bad = [], 0
    for sid in (cfg["teachers"]["stage1"], cfg["teachers"]["stage2"]):
        for r in rp["realizations"]:
            u = run_unit(ex, sid, r, rp["process_rule"])
            for rec in u["records"]:
                if rec["path"] != "full":
                    continue
                o = old[f"{sid}|{cfg['context']}|r{r}|{rec['scenario']}|{rec['feature']}|v5"]["native"]
                n = rec["native"]
                eq = bool(o["s"] == n["s"] and o["penalty"] == n["penalty"] and o["score"] == n["score"])
                bad += int(not eq)
                rows.append({"teacher": sid, "real": r, "scenario": rec["scenario"], "feature": rec["feature"],
                             "equal": eq, "old": {k: o[k] for k in ("raw", "penalty", "score")},
                             "new": {k: n[k] for k in ("raw", "penalty", "score")},
                             "max_abs_diff_s": float(max(abs(a - b) for a, b in zip(o["s"], n["s"])))})
            # index / identity checks of the same units
            for d in u["diag"]:
                for pr_ in d["base"]["prefix"]:
                    if not pr_["first_predicted_row"] > pr_["last_fit_row"]:
                        bad += 1
                hs = {p: v["rows_hash"] for p, v in d["paths"].items()}
                if hs["ctl6144"] != hs["prefix"]:
                    bad += 1
    out["reproduction"] = {"records": len(rows), "equal": sum(r["equal"] for r in rows), "rows": rows}
    log(f"checks: reproduction {out['reproduction']['equal']}/{len(rows)} records exactly equal")
    # 2. leak check: targets of later groups must not change forecasts of earlier groups
    lc = cfg["leak_check"]
    sid = lc["teacher"]
    b = ex.block(sid)
    fi = int(lc["fold"]) - 1
    zs, _ = ex.processes(lc["process_rule"], sid, lc["realization"])
    q_tr = mch.q_shift(b["q0"], float(lc["train"]), zs)
    ref = ex.base(sid, "leak|ref", q_tr, fi, cache=False)
    G = ref.G
    res = {}
    for name, rows_ in (("T2+T3 -> uniform", np.concatenate(G[2:])), ("T3 -> uniform", G[3])):
        q2 = q_tr.copy()
        q2[rows_] = 1.0 / 3.0
        alt = ex.base(sid, f"leak|{name}", q2, fi, cache=False)
        res[name] = {"T1_equal": bool(np.array_equal(ref.P[0], alt.P[0])),
                     "T2_equal": bool(np.array_equal(ref.P[1], alt.P[1])),
                     "T3_changed": bool(not np.array_equal(ref.P[2], alt.P[2])),
                     "full_changed": bool(not np.array_equal(ref.F0_v, alt.F0_v))}
    ok_leak = res["T2+T3 -> uniform"]["T1_equal"] and res["T3 -> uniform"]["T1_equal"] and \
        res["T3 -> uniform"]["T2_equal"]
    out["leak_check"] = {"teacher": sid, "fold": lc["fold"], "results": res, "ok": bool(ok_leak),
                         "index_order": ref.diag["prefix"]}
    log(f"checks: leak check ok={ok_leak} {json.dumps(res)}")
    # 3. CE of the base model on the original targets (train in-sample vs validation), per fold, both teachers
    ce = {}
    for sid in (cfg["teachers"]["stage1"], cfg["teachers"]["stage2"]):
        b = ex.block(sid)
        rows_ = []
        for fi, f in enumerate(b["folds"]):
            bf = ex.base(sid, "orig", b["q"], fi)
            ve = np.asarray(f["val"], np.int64)
            rows_.append({"fold": f["fold"], "ce_train_full": bf.diag["full"]["ce_train"],
                          "ce_val_full": v5pf.mean_ce(bf.F0_v, b["q"][ve]),
                          "ce_groups_full_in_sample": bf.diag["full"]["ce_groups_in_sample"],
                          "prefix": [{k: p[k] for k in ("group", "fit_rows", "splits", "ce_fit_in_sample",
                                                        "ce_predicted")} for p in bf.diag["prefix"]]})
        ce[sid] = rows_
    out["base_ce_original"] = ce
    out["ok"] = bool(bad == 0 and ok_leak)
    out["failures"] = bad
    atomic_json(out, root / "checks.json")
    log(f"checks ok={out['ok']} (failures {bad})")
    return out


# ------------------------------------------------------------------------------------------------ stages
def run_stage(stage: str, log=print) -> int:
    from . import common
    cfg = load_config()
    root = out_root(cfg)
    plan = require_plan(root)
    ck = root / "checks.json"
    if not ck.exists() or not json.loads(ck.read_text())["ok"]:
        raise RuntimeError("checks missing or failed: the new realisations are not run")
    if stage == "stage2":
        g = root / "gate.json"
        if not g.exists():
            raise RuntimeError("gate.json missing (run --gate after stage 1)")
        if not json.loads(g.read_text())["open"]:
            log("stage 2 not run: the gate rule of the plan is not met (stop after f0.25_h0)")
            return 0
    sid = cfg["teachers"][stage]
    ex = Exp(cfg)
    rule = cfg["known_answer"]["process"]["rule"]
    done = set(bank_read(root, stage))
    meter = common.PeakRSS()
    t0 = time.perf_counter()
    n = 0
    for key in plan["realisations"]["ids"][sid]:
        if key in done:
            continue
        r = int(key.rsplit("|r", 1)[1])
        u = run_unit(ex, sid, r, rule)
        if u["z_hash"]["sig"] != plan["realisations"]["feature_path_hashes"][f"{sid}|r{r}|sig"]:
            raise RuntimeError("feature path differs from the plan")
        bank_append(root, stage, u)
        n += 1
        log(f"  {stage} r{r}: {u['timing']['unit_s']:.1f}s (base cached {u['timing']['base_cached']})")
    meta_p = root / f"{stage}_runs.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else []
    meta.append({"finished_at": _now(), "new_units": n, "wall_s": time.perf_counter() - t0,
                 "peak_rss_gb": meter.gb(), "head": git_head(), "logical_cpus": os.cpu_count(),
                 "numba_threads": os.environ.get("NUMBA_NUM_THREADS")})
    meter.stop()
    atomic_json(meta, meta_p)
    return n


# ------------------------------------------------------------------------------------------------ analysis
def unit_table(units: list) -> list:
    """One row per realisation x scenario x path."""
    rows = []
    for u in sorted(units, key=lambda u: u["real"]):
        by = {(r["scenario"], r["feature"], r["path"]): r for r in u["records"]}
        for sc in sorted({r["scenario"] for r in u["records"]}):
            for p in v5pf.PATHS:
                s, c = by[(sc, "sig", p)], by[(sc, "ctl", p)]
                ss, cs = s["native"]["score"], c["native"]["score"]
                w = 1.0 if ss > cs else 0.5 if ss == cs else 0.0
                rows.append({"real": u["real"], "scenario": sc, "path": p,
                             "sig_score": ss, "ctl_score": cs, "sig_raw": s["native"]["raw"],
                             "ctl_raw": c["native"]["raw"], "sig_penalty": s["native"]["penalty"],
                             "ctl_penalty": c["native"]["penalty"],
                             "sig_used": int(any(f["z_splits"] > 0 for f in s["folds"])),
                             "ctl_used": int(any(f["z_splits"] > 0 for f in c["folds"])),
                             "sig_used_folds": int(sum(f["z_splits"] > 0 for f in s["folds"])),
                             "ctl_used_folds": int(sum(f["z_splits"] > 0 for f in c["folds"])),
                             "w": w, "sig_pos_beats": int(ss > 0 and ss > cs), "ctl_pos": int(cs > 0),
                             "sig_pos": int(ss > 0), "sig_neg": int(ss < 0),
                             "best_noise_pos": int(max(ss, cs) > 0), "best_noise": max(ss, cs)})
    return rows


class PairBoot:
    def __init__(self, n: int, reps: int, material: dict, level: float = 0.95):
        self.draws = mcmp.rng_from(material).integers(0, n, (reps, n))
        self.lo, self.hi = 50.0 * (1 - level), 100.0 - 50.0 * (1 - level)

    def ci(self, v) -> list:
        v = np.asarray(v, float)
        m = v[self.draws].mean(axis=1)
        return [float(np.percentile(m, self.lo)), float(np.percentile(m, self.hi))]


def summarize_stage(units: list, cfg: dict, sid: str) -> dict:
    rows = unit_table(units)
    R = len(units)
    bs = cfg["bootstrap"]
    pb = PairBoot(R, int(bs["replicates"]), {"rule": bs["rule"], "teacher": sid}, float(bs["level"]))
    out = {"teacher": sid, "realisations": R, "scenarios": {}}
    get = {}
    for r in rows:
        get.setdefault((r["scenario"], r["path"]), []).append(r)
    for sc in sorted({r["scenario"] for r in rows}):
        o = {}
        for p in v5pf.PATHS:
            rr = sorted(get[(sc, p)], key=lambda r: r["real"])
            w = np.array([r["w"] for r in rr])

            def col(k):
                return np.array([r[k] for r in rr], float)
            o[p] = {"wins": int((w == 1).sum()), "ties": int((w == 0.5).sum()), "losses": int((w == 0).sum()),
                    "acc": float(w.mean()), "acc_ci": pb.ci(w),
                    "sig_pos_beats": int(col("sig_pos_beats").sum()), "sig_pos_beats_ci": pb.ci(col("sig_pos_beats")),
                    "sig_pos": int(col("sig_pos").sum()), "sig_neg": int(col("sig_neg").sum()),
                    "sig_neg_ci": pb.ci(col("sig_neg")),
                    "ctl_pos": int(col("ctl_pos").sum()), "ctl_pos_ci": pb.ci(col("ctl_pos")),
                    "best_noise_pos": int(col("best_noise_pos").sum()), "best_noise_pos_ci": pb.ci(col("best_noise_pos")),
                    "best_noise_pos_values": {"median": float(np.median([x for x in col("best_noise") if x > 0]))
                                              if col("best_noise_pos").sum() else None,
                                              "max": float(col("best_noise").max())},
                    "stages_sig": {"used_in_split": int(col("sig_used").sum()),
                                   "used_folds_mean": float(col("sig_used_folds").mean()),
                                   "raw_positive": int((col("sig_raw") > 0).sum()),
                                   "raw_above_ctl_raw": int((col("sig_raw") > col("ctl_raw")).sum()),
                                   "score_positive": int(col("sig_pos").sum()),
                                   "score_above_ctl": int((w == 1).sum()),
                                   "penalty_positive": int((col("sig_penalty") > 0).sum())},
                    "stages_ctl": {"used_in_split": int(col("ctl_used").sum()),
                                   "raw_positive": int((col("ctl_raw") > 0).sum()),
                                   "score_positive": int(col("ctl_pos").sum())},
                    "sig_score_median": float(np.median(col("sig_score"))),
                    "ctl_score_median": float(np.median(col("ctl_score"))),
                    "sig_raw_median": float(np.median(col("sig_raw"))),
                    "margin_median": float(np.median(col("sig_score") - col("ctl_score")))}
        pair = {}
        W = {p: np.array([r["w"] for r in sorted(get[(sc, p)], key=lambda r: r["real"])]) for p in v5pf.PATHS}
        X = {p: {k: np.array([r[k] for r in sorted(get[(sc, p)], key=lambda r: r["real"])], float)
                 for k in ("ctl_pos", "best_noise_pos", "sig_pos_beats", "sig_neg", "sig_score", "ctl_score")}
             for p in v5pf.PATHS}
        for a, b in (("prefix", "full"), ("prefix", "ctl6144"), ("ctl6144", "full")):
            d = W[a] - W[b]
            pair[f"{a}-{b}"] = {"acc_diff": float(d.mean()), "acc_diff_ci": pb.ci(d),
                                "both_win": int(((W[a] == 1) & (W[b] == 1)).sum()),
                                "only_a": int(((W[a] == 1) & (W[b] != 1)).sum()),
                                "only_b": int(((W[a] != 1) & (W[b] == 1)).sum()),
                                "ctl_pos_diff": float((X[a]["ctl_pos"] - X[b]["ctl_pos"]).mean()),
                                "ctl_pos_diff_ci": pb.ci(X[a]["ctl_pos"] - X[b]["ctl_pos"]),
                                "best_noise_pos_diff": float((X[a]["best_noise_pos"] - X[b]["best_noise_pos"]).mean()),
                                "best_noise_pos_diff_ci": pb.ci(X[a]["best_noise_pos"] - X[b]["best_noise_pos"]),
                                "both_best_noise_pos": int(((X[a]["best_noise_pos"] == 1) &
                                                            (X[b]["best_noise_pos"] == 1)).sum()),
                                "both_ctl_pos": int(((X[a]["ctl_pos"] == 1) & (X[b]["ctl_pos"] == 1)).sum()),
                                "sig_pos_beats_diff_ci": pb.ci(X[a]["sig_pos_beats"] - X[b]["sig_pos_beats"]),
                                "sig_neg_diff_ci": pb.ci(X[a]["sig_neg"] - X[b]["sig_neg"]),
                                "margin_diff_median": float(np.median((X[a]["sig_score"] - X[a]["ctl_score"]) -
                                                                      (X[b]["sig_score"] - X[b]["ctl_score"])))}
        o["paired"] = pair
        out["scenarios"][sc] = o
    # base-model diagnostics (prefix models, CE) over the units
    pre = {}
    for u in units:
        for d in u["diag"]:
            for p in d["base"]["prefix"]:
                k = (d["class"], p["group"])
                pre.setdefault(k, []).append(p)
    out["prefix_models"] = [{"class": k[0], "group": k[1], "n": len(v),
                             "splits_median": float(np.median([p["splits"] for p in v])),
                             "splits_min": int(min(p["splits"] for p in v)),
                             "ce_fit_in_sample_mean": float(np.mean([p["ce_fit_in_sample"] for p in v])),
                             "ce_predicted_mean": float(np.mean([p["ce_predicted"] for p in v])),
                             "ce_full_in_sample_same_rows_mean": float(np.mean([p["ce_predicted_by_full_in_sample"]
                                                                                for p in v])),
                             "spread_mean": [float(np.mean([p["pred_spread"][i] for p in v])) for i in (0, 1)]}
                            for k, v in sorted(pre.items())]
    ctl = {}
    for u in units:
        for d in u["diag"]:
            for p, v in d["paths"].items():
                ctl.setdefault((d["class"], p), []).append(v)
    out["corrections"] = [{"class": k[0], "path": k[1], "control_splits_mean": float(np.mean([x["control_splits"]
                                                                                              for x in v])),
                           "ce_train_base_mean": float(np.mean([x["ce_train_base"] for x in v])),
                           "ce_train_control_mean": float(np.mean([x["ce_train_control"] for x in v]))}
                          for k, v in sorted(ctl.items())]
    tms = [u["timing"] for u in units]
    out["timing"] = {k: float(sum(t[k] for t in tms)) for k in ("base_s", "path_s", "eval_s", "unit_s")}
    out["timing"]["evals"] = int(sum(t["evals"] for t in tms))
    out["timing"]["base_folds_fitted"] = int(sum(t["base_folds"] - t["base_cached"] for t in tms))
    out["checks"] = {"val_base_identical": True,
                     "prefix_rows_later": all(p["first_predicted_row"] > p["last_fit_row"]
                                              for u in units for d in u["diag"] for p in d["base"]["prefix"]),
                     "rows_6144_identical": all(d["paths"]["ctl6144"]["rows_hash"] == d["paths"]["prefix"]["rows_hash"]
                                                for u in units for d in u["diag"])}
    return out, rows


def gate(log=print) -> dict:
    cfg = load_config()
    root = out_root(cfg)
    plan = require_plan(root)
    g = cfg["gate"]
    sid = g["teacher"]
    units = list(bank_read(root, "stage1").values())
    if len(units) != plan["realisations"]["per_teacher"]:
        raise RuntimeError(f"stage 1 incomplete ({len(units)} units)")
    s, _ = summarize_stage(units, cfg, sid)
    sc = s["scenarios"][g["scenario"]]
    lo_acc = sc["prefix"]["acc_ci"][0]
    lo_diff = sc["paired"]["prefix-full"]["acc_diff_ci"][0]
    out = {"rule": g["rule"], "teacher": sid, "scenario": g["scenario"], "acc_prefix": sc["prefix"]["acc"],
           "acc_prefix_ci": sc["prefix"]["acc_ci"], "acc_full": sc["full"]["acc"],
           "diff_prefix_full": sc["paired"]["prefix-full"]["acc_diff"],
           "diff_prefix_full_ci": sc["paired"]["prefix-full"]["acc_diff_ci"],
           "cond_acc": bool(lo_acc > 0.5), "cond_diff": bool(lo_diff > 0.0), "decided_at": _now()}
    out["open"] = bool(out["cond_acc"] and out["cond_diff"])
    atomic_json(out, root / "gate.json")
    log(f"gate: open={out['open']} acc prefix {out['acc_prefix']:.3f} CI {out['acc_prefix_ci']}, diff vs full "
        f"{out['diff_prefix_full']:.3f} CI {out['diff_prefix_full_ci']}")
    return out


def run_costs(log=print) -> dict:
    """One fixed target (the original soft target of the stage-1 teacher): preparation of the base forecasts (full
    and the three prefixes, no cache) and of the corrections of each path, then the evaluation of one candidate
    (the stage-1 realisation-0 embedded feature as a one-column block) on five folds, median of 5 repeats."""
    from . import common
    cfg = load_config()
    root = out_root(cfg)
    require_plan(root)
    ex = Exp(cfg)
    meter = common.PeakRSS()
    sid = cfg["teachers"]["stage1"]
    b = ex.block(sid)
    zs, _ = ex.processes(cfg["known_answer"]["process"]["rule"], sid, 0)
    Z = zs[:, None]
    rows = []
    for rep in range(3):
        tb = {"full_fit_s": 0.0, "prefix_fit_s": 0.0, "path_s": {p: 0.0 for p in v5pf.PATHS}}
        pfs = []
        for fi, f in enumerate(b["folds"]):
            base = ex.base(sid, f"costs|rep{rep}", b["q"], fi, cache=False)
            tb["full_fit_s"] += base.diag["full_fit_s"]
            tb["prefix_fit_s"] += base.diag["prefix_fit_s"]
            ve = np.asarray(f["val"], np.int64)
            for p in v5pf.PATHS:
                pf = v5pf.PathFold(b["X"], base, p, b["q"], b["q"][ve], f, b["shifts"][fi], ex.cc)
                tb["path_s"][p] += pf.prep_s
                pfs.append(pf)
        ev = {p: [] for p in v5pf.PATHS}
        for _ in range(5):
            for p in v5pf.PATHS:
                t0 = time.perf_counter()
                for pf in pfs:
                    if pf.path == p:
                        pf.eval(Z)
                ev[p].append(time.perf_counter() - t0)
        rows.append({"rep": rep, "prep": tb, "eval_5folds_median_s": {p: float(np.median(v)) for p, v in ev.items()}})
        log(f"  costs rep{rep}: {json.dumps(rows[-1])}")
    out = {"teacher": sid, "target": "original soft target", "rows": rows,
           "note": "rep 0 includes numba compilation if the process had not compiled the kernels yet",
           "machine": {"logical_cpus": os.cpu_count(), "processor": platform.processor(),
                       "platform": platform.platform(), "python": platform.python_version(),
                       "threads_env": {k: os.environ.get(k) for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS",
                                                                      "OPENBLAS_NUM_THREADS")}},
           "peak_rss_gb": meter.gb(), "head": git_head(), "created_at": _now()}
    meter.stop()
    atomic_json(out, root / "costs.json")
    return out


def write_summary(log=print) -> dict:
    import csv
    cfg = load_config()
    root = out_root(cfg)
    plan = require_plan(root)
    rep = ROOT / cfg["output"]["reports"]
    rep.mkdir(parents=True, exist_ok=True)
    out = {"plan_key": plan["plan_key"], "created_at": _now()}
    for stage in ("stage1", "stage2"):
        units = list(bank_read(root, stage).values())
        if not units:
            continue
        sid = cfg["teachers"][stage]
        s, rows = summarize_stage(units, cfg, sid)
        out[stage] = s
        with open(rep / f"realisations_{stage}.csv", "w", newline="", encoding="utf-8") as fh:
            keys = ["real", "scenario", "path", "sig_score", "ctl_score", "sig_raw", "ctl_raw", "sig_penalty",
                    "ctl_penalty", "sig_used_folds", "ctl_used_folds", "w"]
            wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (f"{r[k]:.9g}" if isinstance(r[k], float) else r[k]) for k in keys})
    for f in ("checks.json", "gate.json", "costs.json"):
        p = root / f
        if p.exists():
            d = json.loads(p.read_text())
            if f == "checks.json":
                d["reproduction"] = {k: v for k, v in d["reproduction"].items() if k != "rows"} | {
                    "examples": d["reproduction"]["rows"][:4]}
            out[f.split(".")[0]] = d
    for stage in ("stage1", "stage2"):
        p = root / f"{stage}_runs.json"
        if p.exists():
            out[f"{stage}_runs"] = json.loads(p.read_text())
    out["example"] = example(root, cfg)
    atomic_json(out, rep / "summary.json")
    log(f"summary written to {rep}")
    return out


def example(root: Path, cfg: dict) -> dict | None:
    """One realisation of Ps on stage 1 traced from the per-fold sums to the final comparison (the first realisation
    in id order; chosen by position, not by result)."""
    units = bank_read(root, "stage1")
    if not units:
        return None
    u = units[sorted(units, key=lambda k: units[k]["real"])[0]]
    out = {"unit": u["key"], "scenario": "Ps", "paths": {}}
    for p in v5pf.PATHS:
        o = {}
        for fn in FEATS:
            r = next(x for x in u["records"] if x["scenario"] == "Ps" and x["feature"] == fn and x["path"] == p)
            o[fn] = {"folds": [{k: f[k] for k in ("fold", "n", "L_control", "L", "start_tree", "z_splits")}
                               for f in r["folds"]], **r["native"]}
        out["paths"][p] = o
    return out


# ------------------------------------------------------------------------------------------------ cli
ORDER = ("plan", "checks", "stage1", "gate", "stage2", "costs", "summary")


def log_to(name):
    path = out_root() / "logs" / f"{name}.log"
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(*a):
        msg = f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} " + " ".join(str(x) for x in a)
        print(msg, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    return log


def status() -> dict:
    cfg = load_config()
    root = out_root(cfg)
    st = {"plan": (root / "plan.json").exists()}
    if st["plan"]:
        plan = json.loads((root / "plan.json").read_text())
        st["plan_key"] = plan["plan_key"]
        st["checks"] = json.loads((root / "checks.json").read_text())["ok"] if (root / "checks.json").exists() else None
        for s in ("stage1", "stage2"):
            st[s] = f"{len(bank_read(root, s))}/{plan['realisations']['per_teacher']}"
        st["gate"] = json.loads((root / "gate.json").read_text())["open"] if (root / "gate.json").exists() else None
    return st


def main(argv=None):
    ap = argparse.ArgumentParser()
    for s in (*ORDER, "status"):
        ap.add_argument(f"--{s}", action="store_true")
    a = ap.parse_args(argv)
    if a.status:
        print(json.dumps(status(), indent=1))
        return 0
    from . import select5
    select5.high_qos()
    steps = [s for s in ORDER if getattr(a, s)] or list(ORDER)
    for s in steps:
        log = log_to(s)
        log(f"step {s} start")
        if s == "plan":
            make_plan(log)
        elif s == "checks":
            if not run_checks(log)["ok"]:
                raise RuntimeError("checks failed")
        elif s in ("stage1", "stage2"):
            log(f"{s}: {run_stage(s, log)} new units")
        elif s == "gate":
            gate(log)
        elif s == "costs":
            run_costs(log)
        elif s == "summary":
            write_summary(log)
        log(f"step {s} done")
        gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
