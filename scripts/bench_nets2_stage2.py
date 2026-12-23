"""Real-data GPU smoke & throughput benchmark for Stage-2 (`nets2`) on RTX 4060.

Measures wall time, peak VRAM, microbatch behavior, relative validation CE drop, and Rung-2 SQN / ensemble SQN
on real `meta9` (`rp-2.2`) features for representative Stage-2 reference architectures (`E=3` Rung-1 Fold-1
screening + full `E=6` Rung-2 end-to-end verification on one reference genome). Does NOT start a Stage-2 study
or write to `data/results/trilevel/`.

    python scripts/bench_nets2_stage2.py --trial t60 --feature-seed 49 [--out reports/nets2_stage2_gpu_smoke.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from trilevel_v1.extopt import common as C, meta5 as M
from trilevel_v1.extopt.next_student import training_rows
from trilevel_v1.nets2 import inputs as INP, search as S, space as SP, train as TR
from trilevel_v1.students.market_only.prep import apply as prep_apply, fit as prep_fit


def main(argv=None) -> int:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--study-config", default="configs/meta9_v1.json")
    ap.add_argument("--trial", default="t60")
    ap.add_argument("--feature-seed", type=int, default=49)
    ap.add_argument("--es-rule-json", default=None, help="JSON string for es_rule to verify in Rung-2 smoke")
    ap.add_argument("--out", default="reports/nets2_stage2_gpu_smoke.json")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--only-rung2", default=None, help="Skip Fold-1 sweep and run only Rung-2 E=6 on named baseline tag")
    a = ap.parse_args(argv)

    S.setup_off_c_caches()
    C.high_qos()
    source_cfg = {
        "driver": "meta9",
        "study_config": a.study_config,
        "trial": a.trial,
        "feature_seed": a.feature_seed,
        "rp_semantics": "rp-2.2",
    }
    t0 = time.perf_counter()
    inp = INP.load_stage2_inputs(source_cfg, load_hlsim=True)
    t_load = time.perf_counter() - t0
    print(f"Loaded Stage-2 inputs ({a.trial} s{a.feature_seed}, F={inp.source_meta['n_features']}) in {t_load:.1f}s", flush=True)

    # 1. Benchmark Fold-1 E=3 Rung-1 CE screening across canonical architectures on real GPU data
    f1 = inp.calendar_folds[0]
    e0 = inp.grid.row(M.ns(f1["es_utc"][0]))
    v0 = inp.grid.row(M.ns(f1["valid_utc"][0]))
    v1 = inp.grid.row(M.ns(f1["valid_utc"][1]))
    L = int(inp.q.shape[0])
    es_rows = M._score_rows(inp.grid, inp.data, e0, v0, L)
    val_rows = M._score_rows(inp.grid, inp.data, v0, v1, L)
    ce_c1 = inp.ce_const[1]

    bases = SP.reference_baselines()
    f1_rows = []
    seeds3 = [60, 61, 62]
    if a.only_rung2 is None:
        for b in bases:
            gm, tr = b["genome"], b["training"]
            Lw = int(gm["window"])
            rows = training_rows(inp.grid, inp.data, e0, Lw)
            pp = prep_fit(inp.X[:e0], rows)
            Xn = prep_apply(inp.X[:v1], pp)
            tc = S.make_tcfg(tr, inp.training_base)
            spe = math.ceil(len(rows) / tc["batch"])
            use_compile = (not a.no_compile) and not any(m["type"] == "gru" for blk in gm["blocks"] for m in blk["mixers"])
            try:
                res = TR.train_fold(
                    gm, seeds3, Xn, rows, inp.q, es_rows, np.empty(0, np.int64), inp.checkpoint_rule,
                    M.checkpoint_steps(inp.checkpoint_rule, spe), tc, device="cuda", compile_=use_compile,
                    log=lambda *_: None, val_rows=val_rows, keep_scores=False,
                )
                drops = [INP.relative_ce_drop(v, ce_c1) for v in res["best_val_ce"]]
                rec = {
                    "tag": b["tag"],
                    "arch": SP.describe(gm),
                    "compile": use_compile,
                    "n_params": res["n_params"],
                    "steps_trained": res["steps_trained"],
                    "train_s": round(res["train_seconds"], 1),
                    "microbatch_used": res["microbatch_used"],
                    "peak_vram_gb": round(res["peak_vram_gb"], 3) if res["peak_vram_gb"] is not None else None,
                    "f1_ce_drop_mean": round(float(np.mean(drops)), 5),
                    "f1_ce_drop_by_seed": [round(x, 5) for x in drops],
                    "best_checkpoint": res["best_checkpoint"],
                }
                print(f"  F1 E=3 {b['tag']:<28} | {rec['train_s']:5.1f}s | {rec['peak_vram_gb']:4.2f}G (mb={rec['microbatch_used']}) | CEdrop={100*rec['f1_ce_drop_mean']:+6.2f}% | params={rec['n_params']}", flush=True)
            except Exception as e:
                rec = {"tag": b["tag"], "arch": SP.describe(gm), "error": f"{type(e).__name__}: {e}"}
                print(f"  F1 E=3 {b['tag']:<28} | ERROR: {rec['error']}", flush=True)
            finally:
                S._cleanup_gpu()
            f1_rows.append(rec)

    # 2. Full 3-fold E=6 Rung-2 end-to-end verification (CE + SQN + ensemble SQN)
    es_rule = json.loads(a.es_rule_json) if a.es_rule_json else {
        "checkpoint_rule": "ce_1se", "metric": "sharpe_h", "min_es_closes": 2, "smooth_theta": False
    }
    if a.only_rung2 is not None:
        best_tag = a.only_rung2
    else:
        ok_rows = [r for r in f1_rows if "f1_ce_drop_mean" in r]
        best_tag = max(ok_rows, key=lambda r: r["f1_ce_drop_mean"])["tag"]
    best_cand = next(b for b in bases if b["tag"] == best_tag)
    use_compile_r2 = (not a.no_compile) and not any(
        m["type"] == "gru" for blk in best_cand["genome"]["blocks"] for m in blk["mixers"]
    )
    smoke_cfg = {
        "es_rule": es_rule,
        "training": {"lr_min_ratio": 0.01},
        "execution": {"replay_threads": 12},
    }
    print(f"\nRunning full 3-fold E=6 Rung-2 smoke on {best_tag} ({SP.describe(best_cand['genome'])})...", flush=True)
    r2 = S.evaluate_rung2(best_cand, inp, [60, 61, 62, 63, 64, 65], smoke_cfg, device="cuda", compile_=use_compile_r2)
    print(
        f"Rung-2 E=6 {best_tag}: state={r2['state']} | wall={r2['wall_s']}s | VRAM={r2.get('peak_vram_gb')}G | "
        f"CEdrop={100*(r2.get('rung2_ce_drop') or 0):+5.2f}% | SQN(6s)={r2.get('sqn_mean_strict')} | "
        f"EnsSQN={r2.get('ensemble_sqn')} | EnsPnL={r2.get('ensemble_pnl_mean')}",
        flush=True,
    )

    out_obj = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "source": inp.source_meta,
        "load_s": round(t_load, 1),
        "es_rule_tested": es_rule,
        "fold1_e3_baselines": f1_rows,
        "rung2_e6_smoke": {
            "tag": best_tag,
            "arch": SP.describe(best_cand["genome"]),
            **{k: v for k, v in r2.items() if k != "folds"},
            "fold_timings": [{"fold": f["fold"], "train_s": f["train_s"], "replay_s": f["replay_s"],
                              "ce_drop_mean": f["ce_drop_mean"]} for f in r2.get("folds", [])],
        },
        "t": C.now(),
    }
    out_p = C.ROOT / a.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=1, ensure_ascii=False), encoding="utf-8")
    print("Saved ->", C.rel(out_p), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
