"""Driver of the trial "a small correction to the frozen BASE+ forecast" (instruction
TRILEVELOPTTRADER_TEST_ZAMROZONEJ_PROGNOZY_BASE.md; config configs/v5_frozen_forecast_v1.json;
docs/v5_frozen_forecast_contract.md; script scripts/run_v5_frozen_forecast.ps1).

    --plan      freeze the plan (config sha, code, realisation ids, seed derivation, no repeated feature paths,
                solver parameters, transfer rule) before the first result
    --checks    before the new draws: reproduction of stored `full` / v5 records on old realisations, the frozen
                reference (control sums on train and validation), validation-target swap leaves the coefficients
                identical, a changed Z leaves F_ctrl unchanged
    --stage1    192 paired realisations on f0.25_h0 (two methods, four cases, two features)
    --verify    selected stage-1 units recomputed from the cache and without any cache, compared with the bank
    --transfer  the frozen rule on f0.25_h0 -> transfer.json (decides whether stage 2 runs)
    --stage2    192 paired realisations on funl_h0, only if transfer.json says so (otherwise a no-op with a message)
    --real      one stored MA, ADX and 28-column RP block on the original target: function and cost
    --costs     measured common preparation and evaluation after preparation
    --summary   tables (reports/v5_frozen_forecast) from the banks
    --status    status (nothing computed)
    --one R     one evaluation: realisation R of stage 1 printed and compared with the bank (nothing written)
Without a switch: all steps in this order. A finished unit (teacher x realisation) is written at once and never
recomputed; the base model F0 of a (training target, fold) is cached on disk (cache/)."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import gbdt5, mch, mcmp, metric5, rwg_real, v5fz
from .v5pf_run import PairBoot, atomic_json, bank_append, bank_read, git_dirty, git_head, process_material

ROOT = mcmp.ROOT
CONFIG = ROOT / "configs" / "v5_frozen_forecast_v1.json"
FEATS = ("sig", "ctl")
M = v5fz.METHODS


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def out_root(cfg=None) -> Path:
    cfg = cfg or load_config()
    return ROOT / cfg["output"]["root"]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------------------------------------ inputs
class Exp:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.root = out_root(self.cfg)
        self.m = rwg_real.Market(rwg_real.load_config())
        self.n = self.m.n
        self.v5cfg = self.m.v5cfg
        self.zero_tol = float(self.v5cfg["score"]["control_loss_zero_mean_ce"])
        self.w = float(self.cfg["known_answer"]["mix_weight"])
        self.scen = self.cfg["known_answer"]["scenarios"]
        self.pp = self.cfg["small_correction"]
        self.cache = self.root / "cache"
        self.pool = ThreadPoolExecutor(max_workers=8)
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
            self._blk[sid] = {"X": X, "names": names, "xh": [metric5.col_hash(X[:, j]) for j in range(X.shape[1])],
                              "folds": folds, "shifts": [sh[f["fold"]] for f in folds], "q": q,
                              "q0": mch.q_mix(q, self.w)}
        return self._blk[sid]

    def processes(self, rule: str, sid: str, r: int) -> tuple:
        return tuple(mch.ar_sign(process_material(rule, sid, r, role), self.n) for role in FEATS)

    def pair(self, sid: str, tid: str, q_tr: np.ndarray, fi: int, cache: bool = True) -> tuple:
        """(the unchanged v5 fold, the frozen-forecast fold) on one training target; they share F0 and D_X."""
        b = self.block(sid)
        vf = mch.V5Fold(b["X"], b["names"], b["xh"], q_tr, b["folds"][fi], b["shifts"][fi], self.v5cfg,
                        f"{sid}|{tid}", self.cache if cache else None, pool=self.pool)
        return vf, v5fz.FrozenFold.of(vf, self.pp)


def unit_key(sid: str, rule: str, r: int) -> str:
    return f"{sid}|{rule}|r{r}"


def _fold_rec(method: str, r: dict, rs: dict) -> dict:
    o = {"fold": r["fold"], "n": r["n"], "L_control": rs["L_control"], "L": rs["L"]}
    if method == "v5":
        o.update(start_tree=r["start_tree"], z_splits=r["z_splits"])
    else:
        o.update({k: r.get(k) for k in ("status", "components", "W", "l1", "at_bound", "iters",
                                        "max_abs_delta_train", "ce_train")})
    return o


def eval_block(vf, ff, Z: np.ndarray, qvs: list | None = None) -> tuple:
    """Both methods on one block Z of one fold -> ({method: per-target fold records}, seconds per method)."""
    t0 = time.perf_counter()
    r5 = vf.eval(Z, qvs)
    t1 = time.perf_counter()
    rz = ff.eval(Z, qvs)
    t2 = time.perf_counter()
    out = {"v5": [_fold_rec("v5", r5, rs) for rs in r5["res"]], "fz": [_fold_rec("fz", rz, rs) for rs in rz["res"]]}
    for a, b in zip(out["v5"], out["fz"]):
        if a["L_control"] != b["L_control"]:
            raise RuntimeError("the two methods do not share the control sum")
    return out, {"v5": t1 - t0, "fz": t2 - t1}


def run_unit(ex: Exp, sid: str, r: int, rule: str, cache: bool = True, memo: bool = True) -> dict:
    """All cases, both features and both methods of one realisation on one teacher."""
    t_unit = time.perf_counter()
    b = ex.block(sid)
    zs, zc = ex.processes(rule, sid, r)
    feats = {"sig": zs[:, None], "ctl": zc[:, None]}
    classes = {}
    for sc in ex.scen:
        classes.setdefault(float(sc["train"]), []).append(sc)
    acc, diag = {}, []
    tm = {"prep_s": 0.0, "f0_cached": 0, "folds_prepared": 0, "frozen_prep_s": 0.0, "eval_s": {m: 0.0 for m in M},
          "evals": 0}
    for A, scs in classes.items():
        q_tr = mch.q_shift(b["q0"], A, zs) if A else b["q0"]
        tid = f"v5fz|w{ex.w:g}|A{A:g}|" + (f"{rule}|r{r}" if A else "null")
        for fi, f in enumerate(b["folds"]):
            ve = np.asarray(f["val"], np.int64)
            got = ex._null.get((sid, fi)) if (not A and memo) else None
            if got is None:
                vf, ff = ex.pair(sid, tid, q_tr, fi, cache)
                tm["prep_s"] += vf.prep_s
                tm["frozen_prep_s"] += ff.prep_s
                tm["f0_cached"] += int(vf.f0_cached)
                tm["folds_prepared"] += 1
                if not A and memo:
                    ex._null[(sid, fi)] = (vf, ff)
            else:
                vf, ff = got
            qvs = [mch.q_shift(b["q0"][ve], float(sc["val"]), zs[ve]) for sc in scs]
            h0 = ff.ctrl_hash()
            for fn, Z in feats.items():
                res, sec = eval_block(vf, ff, Z, qvs)
                tm["evals"] += 1
                for m in M:
                    tm["eval_s"][m] += sec[m]
                    for si, sc in enumerate(scs):
                        acc.setdefault((sc["id"], fn, m), []).append(res[m][si])
            if ff.ctrl_hash() != h0:
                raise RuntimeError("F_ctrl changed while candidates were evaluated")
            diag.append({"class": A, "fold": f["fold"], "ctrl_hash": h0, "ref_check": ff.ref_check,
                         "control_splits": int(vf.f["control_splits"]),
                         "ce_train_control": ff.L_train_control / len(vf.f["train"])})
    recs = []
    for (scid, fn, m), pf in acc.items():
        nat = mch.combine_v5(pf, ex.zero_tol)
        recs.append({"scenario": scid, "feature": fn, "method": m,
                     "native": {k: nat.get(k) for k in ("s", "raw", "penalty", "score", "status", "L_control", "L",
                                                        "n_eval")},
                     "folds": pf})
    tm["unit_s"] = time.perf_counter() - t_unit
    return {"key": unit_key(sid, rule, r), "teacher": sid, "rule": rule, "real": int(r),
            "z_hash": {"sig": metric5.col_hash(zs), "ctl": metric5.col_hash(zc)},
            "records": recs, "diag": diag, "timing": tm, "written_at": _now()}


def same_results(u: dict, v: dict) -> bool:
    a = {(x["scenario"], x["feature"], x["method"]): x for x in u["records"]}
    b = {(x["scenario"], x["feature"], x["method"]): x for x in v["records"]}
    if set(a) != set(b):
        return False
    for k in a:
        if a[k]["native"]["s"] != b[k]["native"]["s"] or a[k]["native"]["score"] != b[k]["native"]["score"]:
            return False
        for fa, fb in zip(a[k]["folds"], b[k]["folds"]):
            if fa["L"] != fb["L"] or fa["L_control"] != fb["L_control"] or fa.get("W") != fb.get("W"):
                return False
    return True


# ------------------------------------------------------------------------------------------------ plan
def code_hash() -> str:
    import hashlib
    h = hashlib.sha256()
    for f in ("v5fz.py", "v5fz_run.py", "mch.py", "metric5.py", "gbdt5.py"):
        h.update((Path(__file__).parent / f).read_bytes())
    return h.hexdigest()[:16]


def real_keys(ex: Exp) -> dict:
    out = {}
    for k in ex.m.old["pool"]["subset"]:
        out.setdefault(ex.m.cmap[k]["family"], k)
    return {fam: out[fam] for fam in ex.cfg["real_blocks"]["families"]}


def make_plan(log=print) -> dict:
    cfg = load_config()
    root = out_root(cfg)
    pf = root / "plan.json"
    if pf.exists():
        return json.loads(pf.read_text())
    ex = Exp(cfg)
    pr = cfg["known_answer"]["process"]
    R = int(pr["realizations"])
    teachers = [cfg["teachers"]["stage1"], cfg["teachers"]["stage2"]]
    hashes, old = {}, {}
    for sid in teachers:
        for r in range(R):
            for role in FEATS:
                hashes[f"{sid}|r{r}|{role}"] = metric5.col_hash(
                    mch.ar_sign(process_material(pr["rule"], sid, r, role), ex.n))
        for r in range(96):                                   # the 96 realisations per teacher of the prefix trial
            for role in FEATS:
                old[f"v5pf|{sid}|r{r}|{role}"] = metric5.col_hash(
                    mch.ar_sign(process_material("v5pf-proc-1.0", sid, r, role), ex.n))
    for r in range(24):                                       # the 24 realisations of the metric-choice trial
        for role in FEATS:
            old[f"mchoice|r{r}|{role}"] = metric5.col_hash(
                mch.ar_sign(process_material("mchoice-proc-1.0", "", r, role), ex.n))
    allh = list(hashes.values()) + list(old.values())
    dup = len(allh) - len(set(allh))
    if dup:
        raise RuntimeError(f"{dup} repeated feature paths: the plan is not written")
    lay = {}
    for sid in teachers:
        b = ex.block(sid)
        lay[sid] = [{"fold": f["fold"], "a": f["a"], "b": f["b"], "n_val": f["n_val"], "shifts": b["shifts"][i],
                     "train_hash": mch._hb(np.asarray(f["train"], np.int64)),
                     "val_hash": mch._hb(np.asarray(f["val"], np.int64))} for i, f in enumerate(b["folds"])]
    plan = {"version": v5fz.VERSION, "config": "configs/v5_frozen_forecast_v1.json", "config_sha": mcmp.sha(cfg),
            "code": {"head": git_head(), "dirty_tracked": git_dirty(), "code_hash": code_hash(),
                     "metric": metric5.METRIC5_VERSION, "gbdt": gbdt5.GBDT5_VERSION},
            "source": {"comparison_plan_key": ex.m.old["plan_key"], "samples_sha": ex.m.old["samples_sha"],
                       "data_key": ex.m.data.data_key, "v5_config_sha": mcmp.sha(ex.v5cfg),
                       "development_end": "2026-08-01"},
            "teachers": cfg["teachers"], "layout": lay, "small_correction": cfg["small_correction"],
            "realisations": {"per_teacher": R, "ids": {sid: [unit_key(sid, pr["rule"], r) for r in range(R)]
                                                       for sid in teachers},
                             "seed_derivation": pr["seed"], "feature_path_hashes": hashes,
                             "previous_trials_hashes": old, "duplicate_paths": dup},
            "counts": {"units_per_teacher": R, "records_per_unit": len(cfg["known_answer"]["scenarios"]) * 2 * len(M),
                       "fits_per_unit": {"F0_and_control": 2 * 5, "small_correction": 3 * 5 * 2,
                                         "tree_correction": 3 * 5 * 2}},
            "real_blocks": real_keys(ex), "transfer_rule": cfg["transfer_rule"], "bootstrap": cfg["bootstrap"],
            "created_at": _now(), "written_before_results": True}
    plan["plan_key"] = mcmp.sha({k: plan[k] for k in ("config_sha", "source", "layout", "realisations")})
    atomic_json(plan, pf)
    log(f"plan {plan['plan_key']} written: {R} realisations x 2 teachers, duplicate feature paths {dup} among "
        f"{len(allh)}, code {plan['code']['head'][:8]} dirty={plan['code']['dirty_tracked']}")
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
    bad = 0
    rp = cfg["reproduction"]
    # 1a. path `full` of the previous trial (per-fold sums, raw, three shifts, final score)
    p1 = rp["previous_trial"]
    oldb = bank_read(ROOT / "data/results/featgen/v5_prefix_forecast", "stage1")
    rows = []
    for r in p1["realizations"]:
        u = run_unit(ex, p1["teacher"], r, p1["process_rule"])
        o = {(x["scenario"], x["feature"]): x for x in oldb[unit_key(p1["teacher"], p1["process_rule"], r)]["records"]
             if x["path"] == p1["path"]}
        for rec in u["records"]:
            if rec["method"] != "v5":
                continue
            ob = o[(rec["scenario"], rec["feature"])]
            eq = bool(ob["native"]["s"] == rec["native"]["s"] and ob["native"]["penalty"] == rec["native"]["penalty"]
                      and ob["native"]["score"] == rec["native"]["score"]
                      and all(a["L"] == b["L"] and a["L_control"] == b["L_control"]
                              for a, b in zip(ob["folds"], rec["folds"])))
            bad += int(not eq)
            rows.append({"source": "v5pf full", "teacher": p1["teacher"], "real": r, "scenario": rec["scenario"],
                         "feature": rec["feature"], "equal": eq, "old": ob["native"], "new": rec["native"]})
    # 1b. stored v5 records of the metric-choice trial (fdf62d6), both teachers
    from . import mch_real
    p2 = rp["metric_choice"]
    old2 = mch_real.bank_read(mch_real.out_root(), "controls")
    for sid in (cfg["teachers"]["stage1"], cfg["teachers"]["stage2"]):
        for r in p2["realizations"]:
            u = run_unit(ex, sid, r, p2["process_rule"])
            for rec in u["records"]:
                if rec["method"] != "v5":
                    continue
                o = old2[f"{sid}|{cfg['context']}|r{r}|{rec['scenario']}|{rec['feature']}|v5"]["native"]
                n = rec["native"]
                eq = bool(o["s"] == n["s"] and o["penalty"] == n["penalty"] and o["score"] == n["score"])
                bad += int(not eq)
                rows.append({"source": "metric choice v5", "teacher": sid, "real": r, "scenario": rec["scenario"],
                             "feature": rec["feature"], "equal": eq,
                             "old": {k: o[k] for k in ("s", "penalty", "score")},
                             "new": {k: n[k] for k in ("s", "penalty", "score")}})
            for d in u["diag"]:
                bad += int(not d["ref_check"]["equal"])
    out["reproduction"] = {"records": len(rows), "equal": sum(x["equal"] for x in rows), "rows": rows}
    log(f"checks: reproduction {out['reproduction']['equal']}/{len(rows)} records exactly equal")
    # 2. only the validation target replaced -> identical coefficients; changed Z -> identical F_ctrl
    ts = cfg["target_swap_check"]
    sid = ts["teacher"]
    b = ex.block(sid)
    fi = int(ts["fold"]) - 1
    f = b["folds"][fi]
    ve = np.asarray(f["val"], np.int64)
    zs, zc = ex.processes(ts["process_rule"], sid, ts["realization"])
    q_tr = mch.q_shift(b["q0"], float(ts["train"]), zs)
    vf, ff = ex.pair(sid, "swap|ref", q_tr, fi, cache=False)
    q2 = q_tr.copy()
    q2[ve] = 1.0 / 3.0
    vf2, ff2 = ex.pair(sid, "swap|val-uniform", q2, fi, cache=False)
    h0 = ff.ctrl_hash()
    ra, rb = ff.eval(zs[:, None]), ff2.eval(zs[:, None])
    rc = ff.eval(zc[:, None])
    swap = {"teacher": sid, "fold": ts["fold"], "coefficients_equal": bool(ra["W"] == rb["W"]),
            "train_forecast_equal": bool(np.array_equal(ff.Ftr, ff2.Ftr)),
            "validation_sums_differ": bool(ra["res"][0]["L"] != rb["res"][0]["L"]),
            "ctrl_unchanged_by_z": bool(ff.ctrl_hash() == h0 and ra["res"][0]["L_control"] == rc["res"][0]["L_control"]),
            "W_sig": ra["W"], "W_ctl": rc["W"], "ref_check": ff.ref_check}
    ok_swap = swap["coefficients_equal"] and swap["train_forecast_equal"] and swap["ctrl_unchanged_by_z"] and \
        swap["validation_sums_differ"]
    out["target_swap"] = swap
    log(f"checks: validation-target swap ok={ok_swap} {json.dumps({k: v for k, v in swap.items() if isinstance(v, bool)})}")
    # 3. empty / constant block on the real fold: exactly the control forecast and score 0
    e1, e2 = ff.eval(np.zeros((ex.n, 0))), ff.eval(np.full((ex.n, 2), 3.0))
    ok_empty = all(e["res"][0]["L"] == [e["res"][0]["L_control"]] * 4 for e in (e1, e2))
    out["empty_constant"] = {"ok": bool(ok_empty), "status": [e1["status"], e2["status"]]}
    out["ok"] = bool(bad == 0 and ok_swap and ok_empty)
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
    if stage == "stage2" and not transfer_open(root, log):
        return 0
    sid = cfg["teachers"][stage]
    rule = cfg["known_answer"]["process"]["rule"]
    done = set(bank_read(root, stage))
    todo = [k for k in plan["realisations"]["ids"][sid] if k not in done]
    if not todo:
        return 0
    ex = Exp(cfg)
    meter = common.PeakRSS()
    t0 = time.perf_counter()
    for key in todo:
        r = int(key.rsplit("|r", 1)[1])
        u = run_unit(ex, sid, r, rule)
        if u["z_hash"]["sig"] != plan["realisations"]["feature_path_hashes"][f"{sid}|r{r}|sig"]:
            raise RuntimeError("feature path differs from the plan")
        bank_append(root, stage, u)
        log(f"  {stage} r{r}: {u['timing']['unit_s']:.1f}s (F0 cached {u['timing']['f0_cached']})")
    meta_p = root / f"{stage}_runs.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else []
    meta.append({"finished_at": _now(), "new_units": len(todo), "wall_s": time.perf_counter() - t0,
                 "peak_rss_gb": meter.gb(), "head": git_head(), "logical_cpus": os.cpu_count(),
                 "numba_threads": os.environ.get("NUMBA_NUM_THREADS")})
    meter.stop()
    atomic_json(meta, meta_p)
    return len(todo)


def transfer_open(root: Path, log=print) -> bool:
    g = root / "transfer.json"
    if not g.exists():
        raise RuntimeError("transfer.json missing (run --transfer after stage 1)")
    if not json.loads(g.read_text())["open"]:
        log("stage 2 not run: the transfer rule of the plan is not met (stop after f0.25_h0)")
        return False
    return True


def run_verify(log=print) -> dict:
    cfg = load_config()
    root = out_root(cfg)
    require_plan(root)
    p = root / "verify.json"
    if p.exists():
        return json.loads(p.read_text())
    sid = cfg["teachers"]["stage1"]
    rule = cfg["known_answer"]["process"]["rule"]
    bank = bank_read(root, "stage1")
    ex = Exp(cfg)
    rows = []
    for mode, reals in (("from_cache", cfg["verify"]["from_cache"]), ("without_cache", cfg["verify"]["without_cache"])):
        for r in reals:
            u = run_unit(ex, sid, r, rule, cache=(mode == "from_cache"), memo=False)
            rows.append({"mode": mode, "real": r, "f0_cached_folds": u["timing"]["f0_cached"],
                         "folds_prepared": u["timing"]["folds_prepared"], "records": len(u["records"]),
                         "equal": same_results(u, bank[u["key"]])})
    out = {"rows": rows, "ok": all(x["equal"] for x in rows), "created_at": _now()}
    atomic_json(out, p)
    log(f"verify ok={out['ok']} {json.dumps(rows)}")
    if not out["ok"]:
        raise RuntimeError("a recomputed unit differs from the bank")
    return out


# ------------------------------------------------------------------------------------------------ analysis
def unit_table(units: list) -> list:
    """One row per realisation x scenario x method."""
    rows = []
    for u in sorted(units, key=lambda u: u["real"]):
        by = {(r["scenario"], r["feature"], r["method"]): r for r in u["records"]}
        for sc in sorted({r["scenario"] for r in u["records"]}):
            for m in M:
                s, c = by[(sc, "sig", m)], by[(sc, "ctl", m)]
                ss, cs = s["native"]["score"], c["native"]["score"]
                row = {"real": u["real"], "scenario": sc, "method": m, "sig_score": ss, "ctl_score": cs,
                       "sig_raw": s["native"]["raw"], "ctl_raw": c["native"]["raw"],
                       "sig_penalty": s["native"]["penalty"], "ctl_penalty": c["native"]["penalty"],
                       "pick": int(ss > cs and ss > 0), "pos_tie": int(ss == cs and ss > 0),
                       "beats_nonpos": int(ss > cs and ss <= 0), "beats": int(ss > cs),
                       "noise_pick": int(cs > 0 and cs > ss), "empty": int(max(ss, cs) <= 0),
                       "any_pos": int(max(ss, cs) > 0), "sig_pos": int(ss > 0), "sig_neg": int(ss < 0),
                       "ctl_pos": int(cs > 0), "sig_raw_pos": int(s["native"]["raw"] > 0),
                       "ctl_raw_pos": int(c["native"]["raw"] > 0), "best": max(ss, cs)}
                if m == "v5":
                    row["sig_used_folds"] = int(sum(f["z_splits"] > 0 for f in s["folds"]))
                    row["ctl_used_folds"] = int(sum(f["z_splits"] > 0 for f in c["folds"]))
                else:
                    for fn, x in (("sig", s), ("ctl", c)):
                        l1 = np.array([f["l1"] for f in x["folds"]])
                        row[f"{fn}_l1_long"], row[f"{fn}_l1_short"] = float(l1[:, 0].mean()), float(l1[:, 1].mean())
                        row[f"{fn}_bound_folds"] = int(sum(any(f.get("at_bound") or ()) for f in x["folds"]))
                rows.append(row)
    return rows


COUNTS = ("pick", "pos_tie", "beats_nonpos", "beats", "noise_pick", "empty", "any_pos", "sig_pos", "sig_neg",
          "ctl_pos", "sig_raw_pos", "ctl_raw_pos")


def _q(v) -> dict:
    v = np.asarray(v, float)
    return {"q10": float(np.quantile(v, 0.1)), "median": float(np.median(v)), "q90": float(np.quantile(v, 0.9)),
            "max": float(v.max()), "mean": float(v.mean())}


def summarize_stage(units: list, cfg: dict, sid: str) -> tuple:
    rows = unit_table(units)
    R = len(units)
    bs = cfg["bootstrap"]
    pb = PairBoot(R, int(bs["replicates"]), {"rule": bs["rule"], "teacher": sid}, float(bs["level"]))
    out = {"teacher": sid, "realisations": R, "scenarios": {}}
    get = {}
    for r in rows:
        get.setdefault((r["scenario"], r["method"]), []).append(r)
    for sc in sorted({r["scenario"] for r in rows}):
        o = {}
        col = {}
        for m in M:
            rr = sorted(get[(sc, m)], key=lambda r: r["real"])
            col[m] = {k: np.array([r[k] for r in rr], float) for k in rr[0] if k not in ("scenario", "method")}
            c = col[m]
            o[m] = {"n": R, **{k: int(c[k].sum()) for k in COUNTS},
                    **{f"{k}_ci": pb.ci(c[k]) for k in ("pick", "any_pos", "sig_neg", "beats")},
                    "positive_best": {"count": int((c["best"] > 0).sum()),
                                      "median": float(np.median(c["best"][c["best"] > 0])) if (c["best"] > 0).any()
                                      else None, "max": float(c["best"].max())},
                    "sig_score": _q(c["sig_score"]), "ctl_score": _q(c["ctl_score"]), "sig_raw": _q(c["sig_raw"]),
                    "ctl_raw": _q(c["ctl_raw"]), "sig_penalty_pos": int((c["sig_penalty"] > 0).sum()),
                    "ctl_penalty_pos": int((c["ctl_penalty"] > 0).sum())}
            if m == "v5":
                o[m]["sig_used_any_fold"] = int((c["sig_used_folds"] > 0).sum())
                o[m]["sig_used_folds_mean"] = float(c["sig_used_folds"].mean())
                o[m]["ctl_used_any_fold"] = int((c["ctl_used_folds"] > 0).sum())
        a, b = col["fz"], col["v5"]
        pair = {}
        for k in ("pick", "any_pos", "sig_neg", "beats", "noise_pick", "sig_pos", "ctl_pos"):
            d = a[k] - b[k]
            pair[k] = {"diff_pp": 100.0 * float(d.mean()), "ci_pp": [100.0 * x for x in pb.ci(d)],
                       "both": int(((a[k] == 1) & (b[k] == 1)).sum()), "neither": int(((a[k] == 0) & (b[k] == 0)).sum()),
                       "only_fz": int(((a[k] == 1) & (b[k] == 0)).sum()),
                       "only_v5": int(((a[k] == 0) & (b[k] == 1)).sum())}
        pair["score_diff_sig_median"] = float(np.median(a["sig_score"] - b["sig_score"]))
        o["paired_fz_minus_v5"] = pair
        out["scenarios"][sc] = o
    # sizes of the fitted small corrections, per training class and feature (all folds of all realisations)
    size = {}
    for u in units:
        for rec in u["records"]:
            if rec["method"] != "fz" or rec["scenario"] not in ("N", "Pw", "Ps"):
                continue
            for f in rec["folds"]:
                if f["status"] == "OK":
                    size.setdefault((rec["scenario"], rec["feature"]), []).append(f)
    out["correction_sizes"] = []
    for (sc, fn), fs in sorted(size.items()):
        W = np.array([f["W"] for f in fs])                         # (fits, inputs, logits)
        l1 = np.array([f["l1"] for f in fs])
        out["correction_sizes"].append({
            "train_class": sc, "feature": fn, "fits": len(fs), "l1_long": _q(l1[:, 0]), "l1_short": _q(l1[:, 1]),
            "at_bound_share": float(np.mean([any(f["at_bound"]) for f in fs])),
            "max_abs_delta_train": _q([f["max_abs_delta_train"] for f in fs]),
            "iters": _q([f["iters"] for f in fs]),
            "coef_median": {"z_long": float(np.median(W[:, 0, 0])), "z_short": float(np.median(W[:, 0, 1])),
                            "zd_long": float(np.median(W[:, 1, 0])), "zd_short": float(np.median(W[:, 1, 1]))},
            "ce_train_gain_median": float(np.median([f["ce_train"][0] - f["ce_train"][1] for f in fs]))})
    tms = [u["timing"] for u in units]
    out["timing"] = {"prep_s": float(sum(t["prep_s"] for t in tms)),
                     "frozen_prep_s": float(sum(t["frozen_prep_s"] for t in tms)),
                     "eval_s": {m: float(sum(t["eval_s"][m] for t in tms)) for m in M},
                     "evals": int(sum(t["evals"] for t in tms)), "unit_s": float(sum(t["unit_s"] for t in tms)),
                     "folds_prepared": int(sum(t["folds_prepared"] for t in tms)),
                     "f0_fitted": int(sum(t["folds_prepared"] - t["f0_cached"] for t in tms))}
    out["checks"] = {"reference_sums_equal": all(d["ref_check"]["equal"] for u in units for d in u["diag"])}
    return out, rows


def transfer(log=print) -> dict:
    cfg = load_config()
    root = out_root(cfg)
    plan = require_plan(root)
    p = root / "transfer.json"
    if p.exists():
        return json.loads(p.read_text())
    g = cfg["transfer_rule"]
    sid = g["teacher"]
    units = list(bank_read(root, "stage1").values())
    if len(units) != plan["realisations"]["per_teacher"]:
        raise RuntimeError(f"stage 1 incomplete ({len(units)} units)")
    if not (root / "verify.json").exists():
        raise RuntimeError("run --verify before the transfer decision")
    s, _ = summarize_stage(units, cfg, sid)
    ps, n = s["scenarios"]["Ps"], s["scenarios"]["N"]
    d = ps["paired_fz_minus_v5"]["pick"]
    dn = n["paired_fz_minus_v5"]["any_pos"]
    out = {"rule": g["rule"], "teacher": sid,
           "Ps_pick": {"fz": ps["fz"]["pick"], "v5": ps["v5"]["pick"], "n": s["realisations"],
                       "diff_pp": d["diff_pp"], "ci_pp": d["ci_pp"]},
           "N_any_pos": {"fz": n["fz"]["any_pos"], "v5": n["v5"]["any_pos"], "n": s["realisations"],
                         "diff_pp": dn["diff_pp"], "ci_pp": dn["ci_pp"]},
           "cond_ps": bool(d["ci_pp"][0] > 0.0), "cond_n": bool(n["fz"]["any_pos"] <= n["v5"]["any_pos"]),
           "decided_at": _now()}
    out["open"] = bool(out["cond_ps"] and out["cond_n"])
    why = []
    if not out["cond_ps"]:
        why.append("signal recognition: the new method did not choose the embedded feature more often"
                   if d["diff_pp"] <= 0 else
                   "precision: the point difference in Ps is positive but its 95% interval includes zero")
    if not out["cond_n"]:
        why.append("noise: the new method chose pure noise more often in N")
    out["reason_closed"] = why
    atomic_json(out, p)
    log(f"transfer: open={out['open']} Ps pick fz {out['Ps_pick']['fz']} v5 {out['Ps_pick']['v5']} diff "
        f"{d['diff_pp']:.1f} pp CI {d['ci_pp']}; N any>0 fz {out['N_any_pos']['fz']} v5 {out['N_any_pos']['v5']}; {why}")
    return out


# ------------------------------------------------------------------------------------------------ real blocks, costs
def _machine() -> dict:
    import numba
    return {"logical_cpus": os.cpu_count(), "processor": platform.processor(), "platform": platform.platform(),
            "python": platform.python_version(), "numpy": np.__version__, "numba": numba.__version__,
            "numba_threads": numba.get_num_threads(), "gpu": "not used",
            "threads_env": {k: os.environ.get(k) for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS",
                                                           "OPENBLAS_NUM_THREADS")}}


def run_real(log=print) -> dict:
    """One stored MA, ADX and RP block on the original soft target: both methods, v5 against the stored v5_base
    record, times after preparation (median of repeats). A check of function and cost, not a selection."""
    from . import common, mcmp_real
    cfg = load_config()
    root = out_root(cfg)
    plan = require_plan(root)
    ex = Exp(cfg)
    meter = common.PeakRSS()
    tr = root / "transfer.json"
    teachers = [cfg["teachers"]["stage1"]]
    if tr.exists() and json.loads(tr.read_text())["open"]:
        teachers.append(cfg["teachers"]["stage2"])
    stored = {(r["teacher"], r["context"], r["config"]): r for r in mcmp_real.bank_read(ex.m.old_root, "v5_base")}
    reps = int(cfg["real_blocks"]["repeats"])
    rows = []
    for sid in teachers:
        b = ex.block(sid)
        t0 = time.perf_counter()
        pairs = [ex.pair(sid, "orig", b["q"], fi) for fi in range(len(b["folds"]))]
        prep = time.perf_counter() - t0
        for fam, key in plan["real_blocks"].items():
            c = ex.m.cmap[key]
            tg = time.perf_counter()
            Z, names = ex.m.Z(c["family"], c["params"])
            gen_s = time.perf_counter() - tg
            acc = {m: [] for m in M}
            tt = {m: [] for m in M}
            for rep in range(reps):
                sec = {m: 0.0 for m in M}
                per = {m: [] for m in M}
                for vf, ff in pairs:
                    res, s_ = eval_block(vf, ff, Z)
                    for m in M:
                        per[m].append(res[m][0])
                        sec[m] += s_[m]
                for m in M:
                    tt[m].append(sec[m])
                    acc[m] = per[m]
            nat = {m: mch.combine_v5(acc[m], ex.zero_tol) for m in M}
            o = stored[(sid, cfg["context"], key)]
            eq = bool(o["s"] == nat["v5"]["s"] and o["score"] == nat["v5"]["score"])
            fz = acc["fz"]
            rows.append({"teacher": sid, "family": fam, "config": key, "columns": int(Z.shape[1]),
                         "missing_share": float(np.mean(~np.isfinite(Z))), "generate_s": gen_s,
                         "v5_equals_stored": eq, "stored_v5": {k: o[k] for k in ("s", "penalty", "score")},
                         "v5": {k: nat["v5"][k] for k in ("s", "penalty", "score")},
                         "fz": {k: nat["fz"][k] for k in ("s", "penalty", "score")},
                         "fz_fit": {"components": [f["components"] for f in fz], "iters": [f["iters"] for f in fz],
                                    "l1": [f["l1"] for f in fz], "at_bound": [f["at_bound"] for f in fz],
                                    "max_abs_delta_train": [f["max_abs_delta_train"] for f in fz],
                                    "ce_train": [f["ce_train"] for f in fz]},
                         "v5_z_splits": [f["z_splits"] for f in acc["v5"]],
                         "eval_5folds_s": {m: {"median": float(np.median(tt[m])), "min": float(min(tt[m])),
                                               "max": float(max(tt[m])), "first": float(tt[m][0])} for m in M},
                         "common_prep_5folds_s": prep})
            log(f"  real {sid.split('__')[0]} {fam} {key}: v5 {nat['v5']['score']:+.6f} (stored equal {eq}) "
                f"fz {nat['fz']['score']:+.6f}; eval v5 {np.median(tt['v5']):.3f}s fz {np.median(tt['fz']):.3f}s")
    out = {"rows": rows, "ok": all(r["v5_equals_stored"] for r in rows), "repeats": reps, "machine": _machine(),
           "peak_rss_gb": meter.gb(), "head": git_head(), "created_at": _now(),
           "note": "the first repeat may include numba compilation; a check of function and cost, no selection"}
    meter.stop()
    atomic_json(out, root / "real.json")
    if not out["ok"]:
        raise RuntimeError("v5 on a real block differs from the stored v5_base record")
    return out


def run_costs(log=print) -> dict:
    """One fixed target (the original soft target of the stage-1 teacher): common preparation of the five folds
    without cache (F0 + control D_X in the unchanged v5 stage; the frozen arrays) and from the cache, then the
    evaluation of a one-column candidate by each method (median of 5 repeats)."""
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
        t0 = time.perf_counter()
        pairs = [ex.pair(sid, f"costs|rep{rep}", b["q"], fi, cache=False) for fi in range(len(b["folds"]))]
        prep = time.perf_counter() - t0
        st = {k: float(sum(vf.st.timing[k] for vf, _ in pairs)) for k in ("f0_s", "control_s", "binning_s")}
        ev = {m: [] for m in M}
        for _ in range(5):
            sec = {m: 0.0 for m in M}
            for vf, ff in pairs:
                _, s_ = eval_block(vf, ff, Z)
                for m in M:
                    sec[m] += s_[m]
            for m in M:
                ev[m].append(sec[m])
        rows.append({"rep": rep, "prep_5folds_s": prep, "stage_parts_s": st,
                     "frozen_arrays_s": float(sum(ff.prep_s for _, ff in pairs)),
                     "eval_5folds_median_s": {m: float(np.median(v)) for m, v in ev.items()}})
        log(f"  costs rep{rep}: {json.dumps(rows[-1])}")
    t0 = time.perf_counter()
    [ex.pair(sid, "orig", b["q"], fi) for fi in range(len(b["folds"]))]
    cached = time.perf_counter() - t0
    out = {"teacher": sid, "target": "original soft target", "rows": rows, "prep_5folds_from_cache_s": cached,
           "note": "rep 0 includes numba compilation if the process had not compiled the kernels yet",
           "machine": _machine(), "peak_rss_gb": meter.gb(), "head": git_head(), "created_at": _now()}
    meter.stop()
    atomic_json(out, root / "costs.json")
    return out


# ------------------------------------------------------------------------------------------------ summary
CSV_KEYS = ["real", "scenario", "method", "sig_score", "ctl_score", "sig_raw", "ctl_raw", "sig_penalty", "ctl_penalty",
            "pick", "pos_tie", "beats_nonpos", "noise_pick", "any_pos", "sig_neg", "sig_used_folds", "ctl_used_folds",
            "sig_l1_long", "sig_l1_short", "ctl_l1_long", "ctl_l1_short"]


def example(root: Path) -> dict | None:
    """Realisation 0 of stage 1, case Ps, traced from the per-fold sums to the decision (chosen by position)."""
    units = bank_read(root, "stage1")
    if not units:
        return None
    u = units[sorted(units, key=lambda k: units[k]["real"])[0]]
    out = {"unit": u["key"], "scenario": "Ps", "methods": {}}
    for m in M:
        o = {}
        for fn in FEATS:
            r = next(x for x in u["records"] if x["scenario"] == "Ps" and x["feature"] == fn and x["method"] == m)
            o[fn] = {"folds": [{k: f.get(k) for k in ("fold", "n", "L_control", "L", "z_splits", "W", "l1")}
                               for f in r["folds"]], **r["native"]}
        out["methods"][m] = o
    return out


def write_summary(log=print) -> dict:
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
        s, rows = summarize_stage(units, cfg, cfg["teachers"][stage])
        out[stage] = s
        with open(rep / f"realisations_{stage}.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=CSV_KEYS, extrasaction="ignore", restval="")
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (f"{r[k]:.9g}" if isinstance(r.get(k), float) else r.get(k, "")) for k in CSV_KEYS})
    for f in ("checks.json", "verify.json", "transfer.json", "real.json", "costs.json"):
        p = root / f
        if p.exists():
            d = json.loads(p.read_text())
            if f == "checks.json":
                d["reproduction"] = {k: v for k, v in d["reproduction"].items() if k != "rows"} | {
                    "examples": d["reproduction"]["rows"][:2]}
            out[f.split(".")[0]] = d
    for stage in ("stage1", "stage2"):
        p = root / f"{stage}_runs.json"
        if p.exists():
            out[f"{stage}_runs"] = json.loads(p.read_text())
    out["example"] = example(root)
    atomic_json(out, rep / "summary.json")
    atomic_json(plan, rep / "plan.json")
    log(f"summary written to {rep}")
    return out


def one(r: int, log=print) -> dict:
    """One evaluation: realisation r of stage 1 recomputed, printed and compared with the bank (nothing written)."""
    cfg = load_config()
    ex = Exp(cfg)
    sid = cfg["teachers"]["stage1"]
    u = run_unit(ex, sid, r, cfg["known_answer"]["process"]["rule"])
    for rec in sorted(u["records"], key=lambda x: (x["scenario"], x["method"], x["feature"])):
        n = rec["native"]
        log(f"{rec['scenario']:3s} {rec['method']:3s} {rec['feature']:3s} raw {n['raw']:+.6f} shifts "
            f"{[round(x, 6) for x in n['s'][1:]]} penalty {n['penalty']:.6f} score {n['score']:+.6f}")
    bank = bank_read(ex.root, "stage1")
    if u["key"] in bank:
        log(f"equal to the bank: {same_results(u, bank[u['key']])}")
    return u


# ------------------------------------------------------------------------------------------------ cli
ORDER = ("plan", "checks", "stage1", "verify", "transfer", "stage2", "real", "costs", "summary")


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
        for f in ("checks", "verify", "real"):
            st[f] = json.loads((root / f"{f}.json").read_text())["ok"] if (root / f"{f}.json").exists() else None
        for s in ("stage1", "stage2"):
            st[s] = f"{len(bank_read(root, s))}/{plan['realisations']['per_teacher']}"
        t = root / "transfer.json"
        st["transfer_open"] = json.loads(t.read_text())["open"] if t.exists() else None
    return st


def main(argv=None):
    ap = argparse.ArgumentParser()
    for s in (*ORDER, "status"):
        ap.add_argument(f"--{s}", action="store_true")
    ap.add_argument("--one", type=int, default=None)
    a = ap.parse_args(argv)
    if a.status:
        print(json.dumps(status(), indent=1))
        return 0
    from . import select5
    select5.high_qos()
    if a.one is not None:
        one(a.one)
        return 0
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
        elif s == "verify":
            run_verify(log)
        elif s == "transfer":
            transfer(log)
        elif s == "real":
            run_real(log)
        elif s == "costs":
            run_costs(log)
        elif s == "summary":
            write_summary(log)
        log(f"step {s} done")
        gc.collect()
    return 0


if __name__ == "__main__":
    sys.exit(main())
