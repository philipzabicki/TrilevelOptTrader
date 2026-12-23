"""Richer Stage-1 v2 feature fit for leader Oracle `t105` + objective verification against cheap `meta9` seeds.

Avoids small-sample overfitting when scaling the search budget 4x (1024 -> 4096) by ALSO scaling:
  - Phase-1 & Phase-2 strictly disjoint validation samples 4x (4096 -> 16384 each, out of >43k valid mins/fold, overlap=0)
  - Phase-1 & Phase-2 training samples 2x (8192 -> 16384 and 24576 -> 49152)
  - Per-family pilot 2x (40 -> 80) with same `startup=32, batch=8, top=8, diverse_alpha=1.0, threshold=0.0002, rp-2.2`

Then objectively compares `t105_rich_s59` against ALL 7 cheap `meta9` seeds (`s49..s55`) via:
  1. Independent full-validation GBDT probe (`seed=46`, all ~130k validation rows across Folds 1-3, zero overlap).
  2. Fresh-seed RTX 4060 GPU `ref_gru_w16` evaluation on seeds `[56, 57, 58]` (disjoint from both `meta9` `49..55`
     and Stage-2 `[60..65]`) under the approved `ce_1se + sharpe_h + es_closes >= 2` ES rule.

Usage:
    python scripts/fit_t105_rich_features.py --fit          # Step 1: CPU richer selection (in .venv or .venv-rl)
    python scripts/fit_t105_rich_features.py --probe        # Step 2a: CPU independent full-val GBDT probe (all 8 sets)
    python scripts/fit_t105_rich_features.py --gpu-verify   # Step 2b: RTX 4060 GPU check on fresh seeds [56,57,58]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("POLARS_MAX_THREADS", "2")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

TRIAL = "t105"
RICH_SEED = 59
CHEAP_SEEDS = [49, 50, 51, 52, 53, 54, 55]
PROBE_SEED = 46
GPU_CHECK_SEEDS = [56, 57, 58]
OUT_DIR = ROOT / "data" / "results" / "trilevel" / "t105_rich_features_v1"
REPORT_PATH = ROOT / "reports" / "t105_rich_features_check.json"

RICH_EXP = {
    "name": "t105_rich_features_v1",
    "engine": "stage1_v2_rp22-1.0",
    "budget": 4096,
    "pilot": 80,
    "startup": 32,
    "batch": 8,
    "top": 8,
    "diverse_alpha": 1.0,
    "train_small": 16384,
    "train_large": 49152,
    "validation": 16384,
    "split_validation": True,
    "full_pool_rounds": True,
    "rp_semantics": "rp4-3.1(rp-2.2)",
    "threshold": 0.0002,
}


def _load_t105():
    from trilevel_v1.extopt import common as C, market5, meta5 as M, meta6 as B, meta9, run as R, teacher as T

    meta9.configure()
    cfg = B.config()
    led = R.load_ledger(cfg)
    tr = next(t for t in led["trials"] if t["name"] == TRIAL)
    tid = tr["teacher_id"]
    grid = market5.Grid()
    data = M.ExtDev5(cfg)
    gc = M.generator_config(cfg)
    lab = T.load_labels(cfg, tid, M.SLOT)
    if not lab or lab["manifest"]["key"] != B.prepared(cfg, tid)["labels_key"]:
        raise RuntimeError(f"{TRIAL}: label manifest mismatch")
    return C, M, B, cfg, tr, tid, grid, data, gc, lab


def run_fit(workers: int) -> None:
    from trilevel_v1.featgen import stage1_v2

    sel_dir = OUT_DIR / "selection"
    rounds_path = sel_dir / "rounds.json"
    if rounds_path.exists():
        rec = json.loads(rounds_path.read_text(encoding="utf-8"))
        if rec.get("complete"):
            print(f"[fit] already complete: {rounds_path} ({len(rec['accepted'])} sets)", flush=True)
            return
        raise RuntimeError(f"incomplete selection directory exists at {sel_dir}; remove before retrying")

    C, M, B, cfg, tr, tid, grid, data, gc, lab = _load_t105()
    C.high_qos()
    B.keep_awake()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx = B.SelectionContext(cfg, grid, data, tid, lab["q"], lab["manifest"]["key"], workers, gc)
    sel = B.selector_settings()
    C.log(f"[fit] starting {RICH_EXP['name']} for {TRIAL} ({tid}) seed={RICH_SEED} workers={workers} "
          f"budget={RICH_EXP['budget']} train={RICH_EXP['train_small']}/{RICH_EXP['train_large']} "
          f"val={RICH_EXP['validation']}x2 disjoint")
    t0 = time.perf_counter()
    rec = stage1_v2.run(ctx, sel, RICH_SEED, sel_dir, RICH_EXP)
    elapsed = time.perf_counter() - t0
    n_cols = 25 + sum(len(a["columns"]) for a in rec["accepted"])
    C.log(f"[fit] COMPLETE in {elapsed:.1f}s: accepted={len(rec['accepted'])} sets, total_cols={n_cols}, stop={rec.get('stop')}")


def _eval_bp_probe_v2(probe_teacher, dev, probe_spec, pool, accepted: list[dict], matrices: dict) -> dict:
    from trilevel_v1.featgen import metric5, rp_norm, select5

    bp = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
    for item in accepted:
        k = item["key"]
        if k not in matrices:
            z = np.ascontiguousarray(rp_norm.make_v2(item["family"], item["params"]).run(dev.cols), dtype=np.float64)
            cols = rp_norm.column_names_v2(item["family"], item["params"])
            matrices[k] = (z, cols)
        z, cols = matrices[k]
        bp.append(z, cols)
    st = metric5.Stage(probe_teacher, bp, bp.names, probe_spec, pool=pool, x_hashes=list(bp.hashes), log=lambda *a: None)
    st.set_shifts(dict(base_seed=PROBE_SEED, generation=1, generator="final_bp_check"))
    ce = float(st.L_control / st.n_eval)
    return {"mean_ce": ce, "n_sets": len(accepted), "n_cols": int(len(bp.names))}


def run_probe(workers: int) -> dict:
    from scripts.bench_selector_sampling import sampled_teacher
    from trilevel_v1.featgen import metric5, select5

    C, M, B, cfg, tr, tid, grid, data, gc, lab = _load_t105()
    C.high_qos()
    ctx = B.SelectionContext(cfg, grid, data, tid, lab["q"], lab["manifest"]["key"], workers, gc, log=lambda *a: None)
    dev = ctx.selection_dev()
    sel = B.selector_settings()
    probe_spec = ctx.v5(sel, PROBE_SEED)
    probe_teacher = sampled_teacher(ctx, dev, "spread_full", PROBE_SEED)

    candidates: list[tuple[str, Path]] = [("rich_s59", OUT_DIR / "selection" / "rounds.json")]
    for s in CHEAP_SEEDS:
        candidates.append((f"cheap_s{s}", B.seed_dir(cfg, tid, s) / "selection" / "rounds.json"))

    matrices: dict = {}
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        bp0 = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
        st0 = metric5.Stage(probe_teacher, bp0, bp0.names, probe_spec, pool=pool, x_hashes=list(bp0.hashes), log=lambda *a: None)
        st0.set_shifts(dict(base_seed=PROBE_SEED, generation=1, generator="final_bp_check"))
        base_ce = float(st0.L_control / st0.n_eval)
        print(f"[probe] independent GBDT seed={PROBE_SEED} (spread_full, n_eval={st0.n_eval}) BASE25 CE = {base_ce:.6f}", flush=True)

        for label, rpath in candidates:
            rec = C.jread(rpath)
            if not rec or not rec.get("complete"):
                print(f"  {label:<10} | MISSING", flush=True)
                continue
            t0 = time.perf_counter()
            r = _eval_bp_probe_v2(probe_teacher, dev, probe_spec, pool, rec["accepted"], matrices)
            drop_pct = 100.0 * (base_ce - r["mean_ce"]) / base_ce
            row = {
                "label": label,
                "rounds_path": C.rel(rpath),
                "n_sets": r["n_sets"],
                "n_cols": r["n_cols"],
                "probe_ce": round(r["mean_ce"], 6),
                "probe_drop_pct": round(drop_pct, 3),
                "probe_s": round(time.perf_counter() - t0, 1),
            }
            rows.append(row)
            print(f"  {label:<10} | sets={row['n_sets']:2d} cols={row['n_cols']:3d} | GBDT CE={row['probe_ce']:.6f} | drop={row['probe_drop_pct']:+6.3f}% ({row['probe_s']}s)", flush=True)

    rows_sorted = sorted(rows, key=lambda x: x["probe_ce"])
    rep = C.jread(REPORT_PATH) or {}
    rep.update({
        "trial": TRIAL,
        "teacher_id": tid,
        "oracle_params": tr["params"],
        "rich_exp": RICH_EXP,
        "rich_seed": RICH_SEED,
        "probe_seed": PROBE_SEED,
        "base25_probe_ce": round(base_ce, 6),
        "probe_ranking": rows_sorted,
        "t_probe": C.now(),
    })
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    C.jwrite(rep, REPORT_PATH)
    print(f"Saved probe results -> {C.rel(REPORT_PATH)}", flush=True)
    return rep


def run_gpu_verify() -> dict:
    from trilevel_v1.extopt import common as C
    from trilevel_v1.nets2 import inputs as INP, search as S, space as SP

    S.setup_off_c_caches()
    C.high_qos()
    rep = C.jread(REPORT_PATH)
    if not rep or not rep.get("probe_ranking"):
        raise RuntimeError("run --probe first")

    # Select: rich_s59 + top-2 cheap seeds by unbiased GBDT probe
    ranked = rep["probe_ranking"]
    rich_row = next(r for r in ranked if r["label"] == "rich_s59")
    cheap_top2 = [r for r in ranked if r["label"].startswith("cheap_")][:2]
    to_check = [rich_row] + cheap_top2

    es_rule = {"checkpoint_rule": "ce_1se", "metric": "sharpe_h", "min_es_closes": 2, "smooth_theta": False}
    gru_cand = next(b for b in SP.reference_baselines() if b["tag"] == "ref_gru_w16")
    smoke_cfg = {
        "es_rule": es_rule,
        "training": {"lr_min_ratio": 0.01},
        "execution": {"replay_threads": 12},
    }

    gpu_rows = []
    for item in to_check:
        src = {
            "driver": "meta9",
            "study_config": "configs/meta9_v1.json",
            "trial": TRIAL,
            "selection_rounds_path": item["rounds_path"],
            "rp_semantics": "rp-2.2",
        }
        inp = INP.load_stage2_inputs(src, load_hlsim=True)
        res = S.evaluate_rung2(gru_cand, inp, GPU_CHECK_SEEDS, smoke_cfg, device="cuda", compile_=False)
        gr = {
            "label": item["label"],
            "rounds_path": item["rounds_path"],
            "n_cols": item["n_cols"],
            "probe_ce": item["probe_ce"],
            "probe_drop_pct": item["probe_drop_pct"],
            "check_seeds": GPU_CHECK_SEEDS,
            "ce_drop_3f": round(float(res["rung2_ce_drop"]), 5),
            "sqn_mean": round(float(res["sqn_mean_strict"]), 4),
            "sqn_by_seed": {k: round(float(v), 4) if v is not None else None for k, v in res["sqn_by_seed"].items()},
            "pnl_mean": round(float(res["pnl_mean_admissible"]), 2) if res["pnl_mean_admissible"] is not None else None,
            "ensemble_sqn": round(float(res["ensemble_sqn"]), 4) if res["ensemble_sqn"] is not None else None,
            "ensemble_pnl": round(float(res["ensemble_pnl_mean"]), 2) if res["ensemble_pnl_mean"] is not None else None,
            "wall_s": res["wall_s"],
        }
        gpu_rows.append(gr)
        print(f"[gpu] {gr['label']:<10} (cols={gr['n_cols']:3d}) | GBDT={gr['probe_drop_pct']:+6.3f}% | "
              f"GRU CEdrop={100*gr['ce_drop_3f']:+6.2f}% | SQN(3s)={gr['sqn_mean']:+.3f} (PnL {gr['pnl_mean']:+.1f}) | "
              f"EnsSQN={gr['ensemble_sqn']:+.3f} (PnL {gr['ensemble_pnl']:+.1f}) | {gr['wall_s']}s", flush=True)

    rep["gpu_verify_gru_fresh_56_58"] = gpu_rows
    rep["t_gpu"] = C.now()
    C.jwrite(rep, REPORT_PATH)
    print(f"Updated -> {C.rel(REPORT_PATH)}", flush=True)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--gpu-verify", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if args.fit:
        run_fit(args.workers)
    if args.probe:
        run_probe(args.workers)
    if args.gpu_verify:
        run_gpu_verify()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
