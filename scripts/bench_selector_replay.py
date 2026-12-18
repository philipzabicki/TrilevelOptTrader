"""Replay each reference prefix independently. No TPE, Student or writes to the source run."""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import psutil


def load_source(args):
    from trilevel_v1.extopt import common as C
    root = C.ROOT / "data/results/trilevel" / args.experiment
    fc = C.jread(root / "experiment.json")
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = fc["source"]
    from trilevel_v1.extopt import meta6 as B, meta_ladder as ML, run as R
    ML.configure()
    from trilevel_v1.extopt import market5, meta5 as M, teacher as T
    cfg = B.config()
    with C.coordinator_lock(cfg), B.fee_crlf():
        B.require_plan(cfg)
        tid = next(t["teacher_id"] for t in R.load_ledger(cfg)["trials"] if t["name"] == fc["trial"])
        lab = T.load_labels(cfg, tid, M.SLOT)
        if lab["manifest"]["key"] != B.prepared(cfg, tid)["labels_key"]:
            raise ValueError("labels mismatch")
        ctx = B.SelectionContext(cfg, market5.Grid(), M.ExtDev5(cfg), tid, lab["q"], lab["manifest"]["key"],
                                 args.workers, M.generator_config(cfg))
    return root, fc["seed"], ctx, B.selector_settings()


def replay(ctx, sel, seed, rec, args, ex, mode, sample_seed):
    from trilevel_v1.extopt.selector_coverage import full_teacher, with_full_validation
    from trilevel_v1.featgen import gen3, metric5, rounds6, select5
    dev = ctx.selection_dev()
    c5 = ctx.v5(sel, seed)
    teacher = full_teacher(ctx, dev, seed)
    if sample_seed is not None:
        teacher = with_full_validation(ctx.teacher(dev, sample_seed), teacher)
    candidates = {c["key"]: c for fam in ctx.order for c in rec["phase1"][fam]["top"]}
    bp = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
    start = time.perf_counter()
    pc = None
    stage = None
    rows = []
    for i, ref in enumerate(rec["rounds"]):
        keys = list(candidates)
        if keys != list(ref["scores"]) or len(bp.names) != ref["context_columns"]:
            raise ValueError("pool or prefix mismatch")
        t0 = time.perf_counter()
        if stage is None or args.method == "screen":
            stage = metric5.Stage(teacher, bp, bp.names, c5, cache_dir=None, x_hashes=list(bp.hashes),
                                  pool=ex, log=lambda *a: None)
        else:
            from trilevel_v1.featgen.incremental import advance
            stage = advance(stage, pc.codes[rec["accepted"][i-1]["key"]], bp, ex)
        stage.set_shifts({"base_seed": seed, "generation": 1, "generator": f"round{i+1}"})
        prepared = time.perf_counter() - t0
        if pc is None:
            pc = rounds6.PoolCodes(stage, dev.cols, ex, args.workers)
            build = pc.build(list(candidates.values()))
            if pc.errors:
                raise RuntimeError(pc.errors)
            print("built", mode, sample_seed, build, "stage", prepared, flush=True)
        ts = time.perf_counter()
        scores = pc.score(stage, keys)
        elapsed = time.perf_counter() - ts
        if not all(v is not None and np.isfinite(v) for v in scores.values()):
            raise ValueError("invalid scores")
        if i == 0 and sample_seed is None and scores != ref["scores"]:
            raise ValueError("first full round does not match reference")
        rank = sorted(keys, key=scores.get, reverse=True).index(ref["best"]) + 1
        print(mode, sample_seed, i+1, "rank", rank, "prep", round(prepared, 2),
              "score", round(elapsed, 2), "best", max(scores.values()), flush=True)
        rows.append(dict(scores=scores, prep_s=prepared, score_s=elapsed))
        if i < len(rec["accepted"]):
            winner = candidates.pop(ref["best"])
            if winner["key"] != rec["accepted"][i]["key"]:
                raise ValueError("invalid reference")
            z = gen3.make(winner["family"], winner["params"]).run(dev.cols)
            bp.append(z, rec["accepted"][i]["columns"])
    return dict(rows=rows, pool_s=build, seconds=time.perf_counter()-start,
                rss=psutil.Process().memory_info().peak_wset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--modes", nargs="+", required=True, choices=["full", "sample"])
    parser.add_argument("--method", required=True, choices=["screen", "incremental"])
    parser.add_argument("--sample-seeds", type=int, nargs="+")
    parser.add_argument("--workers", required=True, type=int)
    args = parser.parse_args()
    if (args.method == "screen") != bool(args.sample_seeds):
        parser.error("sample seeds required only for screen")
    root, seed, ctx, sel = load_source(args)
    from trilevel_v1.extopt import common as C
    out = C.ROOT / ".cache/selector_replay" / args.experiment
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for mode in args.modes:
            rec = C.jread(root / mode / f"s{seed}/selection/rounds.json")
            if not rec["complete"]:
                raise ValueError("incomplete reference")
            for sample_seed in args.sample_seeds or [None]:
                result = replay(ctx, sel, seed, rec, args, ex, mode, sample_seed)
                result.update(seed=seed, mode=mode, method=args.method, sample_seed=sample_seed,
                              threshold=sel["threshold"], workers=args.workers, reference=C.sha_obj(rec))
                C.jwrite(result, out / f"{mode}-{args.method}-{sample_seed}.json")
                print("done", mode, sample_seed, result["seconds"], result["rss"], flush=True)


if __name__ == "__main__":
    main()
