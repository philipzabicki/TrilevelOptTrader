"""Benchmark: rounds selection of a stored meta-study v6 trial with the CPU trees (rounds6) or the GPU trees
(featgen.rounds_gpu), alone on the machine, into a scratch directory. Reads the v6 run directory (labels, prepared
records, stored rounds.json), writes only under --out. Run after the meta6 study has stopped.

    python -m trilevel_v1.extopt.meta6_gpu_bench --trial t57 --seed 37 --engine gpu --out data/scratch/gpu_bench/t57_s37_gpu

Report: timing per phase, rounds, accepted configurations, and (with the stored run) the accepted list and best
candidate per round compared with the stored v6 selection.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def context(name: str, seed: int, workers: int):
    from . import market5, meta5 as M, meta6 as M6, teacher as T
    cfg = M6.config()
    tr = next(t for t in M6.R.load_ledger(cfg)["trials"] if t["name"] == name)
    tid = tr["teacher_id"]
    pr = M6.prepared(cfg, tid)
    if not pr or pr.get("labels_refused"):
        raise RuntimeError(f"{name}: not prepared or labels refused")
    grid, data, gc = market5.Grid(), M.ExtDev5(cfg), M.generator_config(cfg)
    lab = T.load_labels(cfg, tid, M.SLOT)
    if lab is None or lab["manifest"]["key"] != pr["labels_key"]:
        raise RuntimeError(f"{name}: labels differ from the prepared record")
    ctx = M6.SelectionContext(cfg, grid, data, tid, lab["q"], lab["manifest"]["key"], int(workers), gc,
                              log=lambda *a: print(*a, flush=True))
    return cfg, tid, ctx, M6.selector_settings(), M6.seed_dir(cfg, tid, seed) / "selection" / "rounds.json"


def compare(new: dict, old: dict) -> dict:
    """New selection vs the stored v6 one: accepted lists, first round whose best differs, and the largest score
    difference over the rounds before it (same BASE+ context in both runs)."""
    acc_n = [a["key"] for a in new["accepted"]]
    acc_o = [a["key"] for a in old["accepted"]]
    first = None
    diffs = []
    for i, (rn, ro) in enumerate(zip(new["rounds"], old["rounds"])):
        diffs += [abs(v - ro["scores"][k]) for k, v in rn["scores"].items()
                  if v is not None and ro["scores"].get(k) is not None]
        if rn["best"] != ro["best"]:
            first = i + 1
            break
    return {"accepted_equal": acc_n == acc_o, "accepted_new": len(acc_n), "accepted_stored": len(acc_o),
            "accepted_overlap": len(set(acc_n) & set(acc_o)), "rounds_new": len(new["rounds"]),
            "rounds_stored": len(old["rounds"]), "first_round_best_differs": first,
            "max_abs_score_diff_same_context": max(diffs, default=None)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--engine", choices=("cpu", "gpu"), required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    ap.add_argument("--f0", choices=("cpu", "gpu"), default="gpu", help="engine of the per-round F0 (gpu engine only)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from . import common as C, meta6 as M6
    from ..featgen import rounds6
    C.high_qos()
    with M6.fee_crlf():
        cfg, tid, ctx, sel, stored = context(a.trial, a.seed, a.workers)
        t0 = time.perf_counter()
        if a.engine == "cpu":
            rec = rounds6.run_rounds(ctx, sel, a.seed, Path(a.out))
        else:
            import torch
            from ..featgen import rounds_gpu
            if not torch.cuda.is_available():
                raise SystemExit("--engine gpu: CUDA is not available (no CPU fallback in a GPU benchmark)")
            rec = rounds_gpu.run_rounds(ctx, sel, a.seed, Path(a.out), device="cuda",
                                        dtype=getattr(torch, a.dtype), f0=a.f0)
        wall = time.perf_counter() - t0
    rep = {"trial": a.trial, "seed": a.seed, "engine": a.engine, "dtype": a.dtype, "f0": a.f0, "workers": a.workers,
           "wall_s": wall, "timing": rec.get("timing"), "rounds": len(rec["rounds"]),
           "accepted": len(rec["accepted"]), "gpu": rec.get("gpu")}
    if stored.exists():
        rep["vs_stored_v6"] = compare(rec, json.loads(stored.read_text()))
    Path(a.out, "bench.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
