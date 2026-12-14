"""Rounds selector with the round scoring on the GPU (prototype 2026-12-14; user decision: GPU trees in float32,
results need not be bit-identical to rounds6).

Same flow as `rounds6.run_rounds`: phase 1 unchanged on the CPU (9 generator studies at once, metric5.Stage of
BASE25), pool codes generated once (rounds6.PoolCodes). Each round builds a `stage_gpu.GpuStage` on the grown BASE+
instead of metric5.Stage (F0 + control on the GPU) and scores every remaining pool candidate in batches.
Same record format as rounds6 (`"engine"` = VERSION, `"round_timing"` per round).
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import gen3, metric5, rounds6, select5, stage_gpu

VERSION = "rounds-gpu-0.1"


def run_rounds(ctx, sel: dict, seed: int, out: Path, device=None, dtype=torch.float32, f0: str = "gpu") -> dict:
    top_k, thr = sel.get("top_k"), sel.get("threshold")
    if top_k is None or thr is None:
        raise ValueError("rounds selector: top_k and threshold must be agreed (config)")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "rounds.json"
    if path.exists():
        raise RuntimeError(f"{path} exists: use a new directory")
    dev = ctx.selection_dev()
    teacher = ctx.teacher(dev, seed)
    c5 = ctx.v5(sel, seed)
    rec = {"phase1": {}, "rounds": [], "accepted": [], "engine": VERSION, "timing": {},
           "gpu": {"device": str(device or stage_gpu.GG.device_default()), "dtype": str(dtype), "f0": f0}}
    pool_ex = ThreadPoolExecutor(max_workers=ctx.workers)
    t_all = time.perf_counter()
    try:
        t0 = time.perf_counter()
        stage0 = metric5.Stage(teacher, dev.base_x, list(dev.base_names), c5, cache_dir=None, log=ctx.log,
                               pool=pool_ex)
        rec["timing"]["stage0_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        rec["phase1"] = rounds6.phase1_parallel(ctx, stage0, dev, pool_ex, seed, out, list(ctx.order), c5, top_k)
        rec["timing"]["phase1_s"] = time.perf_counter() - t0
        select5.atomic_json(rec, path)
        pool = [c for fam in ctx.order for c in rec["phase1"][fam]["top"]]
        pc = rounds6.PoolCodes(stage0, dev.cols, pool_ex, ctx.workers, log=ctx.log)
        rec["timing"]["pool_codes_s"] = pc.build(pool)
        taken: set = set()
        bp = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
        keys = [c["key"] for c in pool if c["key"] in pc.codes]
        row_of = {k: i for i, k in enumerate(keys)}
        dev_codes = None                                   # pool codes uploaded once, on the first round's Stage
        while not rec.get("complete"):
            cands = [c for c in pool if c["key"] not in taken and c["key"] in pc.codes]
            if not cands:
                rec["stop"] = "pool empty"
                rec["complete"] = True
                break
            r = len(rec["rounds"]) + 1
            t0 = time.perf_counter()
            stage = stage_gpu.GpuStage(teacher, bp, bp.names, c5, device=device, dtype=dtype, pool=pool_ex,
                                       x_hashes=list(bp.hashes), log=ctx.log, f0=f0)
            if dev_codes is None:
                tu = time.perf_counter()
                dev_codes = stage.upload([pc.codes[k] for k in keys])
                rec["timing"]["upload_s"] = time.perf_counter() - tu
            stage.set_shifts({"base_seed": int(seed), "generation": 1, "generator": f"round{r}"})
            t1 = time.perf_counter()
            sel_idx = torch.as_tensor([row_of[c["key"]] for c in cands], device=stage.dev)
            res = stage.score_gpu(dev_codes, sel_idx)
            stage._sync()
            scores = {c["key"]: x.get("score") for c, x in zip(cands, res)}
            valid = [c for c in cands if scores[c["key"]] is not None]
            best = max(valid, key=lambda c: (scores[c["key"]], -cands.index(c))) if valid else None
            rnd = {"round": r, "context_columns": stage.kx, "scores": scores,
                   "families": {c["key"]: c["family"] for c in cands},
                   "best": None if best is None else best["key"],
                   "best_family": None if best is None else best["family"],
                   "best_score": None if best is None else scores[best["key"]], "wall_s": time.perf_counter() - t0,
                   "round_timing": dict(stage.timing, score_s=time.perf_counter() - t1)}
            rec["rounds"].append(rnd)
            if best is None or scores[best["key"]] <= float(thr):
                rec["stop"] = f"best score {rnd['best_score']} not above the threshold {thr}"
                rec["complete"] = True
            else:
                cols = gen3.column_names(best["family"], best["params"])
                Z = np.ascontiguousarray(gen3.make(best["family"], best["params"]).run(dev.cols), dtype=np.float64)
                bp.append(Z, cols)
                rec["accepted"].append({"family": best["family"], "key": best["key"], "params": best["params"],
                                        "columns": cols, "score": scores[best["key"]], "round": r})
                taken.add(best["key"])
            select5.atomic_json(rec, path)
            ctx.log(f"round {r} (gpu): best {rnd['best_family']} {rnd['best_score']} of {len(cands)} candidates "
                    f"({rnd['wall_s']:.1f}s)")
            del stage
    finally:
        pool_ex.shutdown()
    rec["timing"]["rounds_s"] = sum(r["wall_s"] for r in rec["rounds"])
    rec["wall_s_session"] = time.perf_counter() - t_all
    if torch.cuda.is_available():
        rec["gpu"]["max_memory_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
    select5.atomic_json(rec, path)
    return rec
