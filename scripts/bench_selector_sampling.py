"""Replay a common initial generator batch, with independent per-target fits and rankings."""
import argparse
import copy
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import psutil


def sampling_config(cfg, mode, seed, n):
    out = copy.deepcopy(cfg)
    sample = out["features"]["inner_cv"]["sample"]
    sample["seed"] = seed
    if mode == "blocks":
        return out
    if mode not in ("spread", "spread_full", "full", "third"):
        raise ValueError(mode)
    sample.pop("sequence_minutes")
    if mode == "third":
        sample["train"] //= 3
    if mode in ("spread_full", "full"):
        sample["val"] = n
    if mode == "full":
        sample["train"] = n
    return out


def same_rows(ref, other):
    for a, b in zip(ref.folds, other.folds, strict=True):
        if (a["fold"], a["val_block"]) != (b["fold"], b["val_block"]):
            raise ValueError("different calendars")
        if any(not np.array_equal(a[k], b[k]) for k in ("train", "val")):
            raise ValueError("different fold rows")


def sampled_teacher(ctx, dev, mode, seed):
    from trilevel_v1.extopt import features, common as C
    from trilevel_v1.featgen import metric5

    def build(kind):
        cfg = sampling_config(ctx.cfg, kind, seed, ctx.L)
        return features.fold_teacher(cfg, dev, ctx.tid, 0, ctx.q, ctx.warm, ctx.labels_key, edges=ctx.edges)

    if mode not in ("spread_train", "spread_val"):
        return build(mode)
    teacher, other = (build("spread"), build("blocks")) if mode == "spread_train" else (build("blocks"), build("spread"))
    for f, target, info in zip(teacher.folds, other.folds, teacher.inner, strict=True):
        if f["val_block"] != target["val_block"]:
            raise ValueError("calendar mismatch")
        f["val"] = target["val"]
        info.update(first_val_row=int(f["val"][0]), last_val_row=int(f["val"][-1]))
        for key in ("sequence_minutes", "train_sequences", "val_sequences"):
            info.pop(key, None)
    teacher.signature["sample"] = C.sha_obj([[metric5.col_hash(f[k].astype(np.float64))
                                              for k in ("train", "val")] for f in teacher.folds])
    return teacher


def first_batch(folder, families):
    from trilevel_v1.extopt import common as C
    from trilevel_v1.featgen import gen3
    result = []
    for family in families:
        study = C.jread(folder / f"{family}.json")
        for key, e in sorted(study["evals"].items(), key=lambda p: p[1]["order"]):
            if e["batch"] != 0:
                continue
            if e["score"] is None or key != gen3.key(family, e["params"]):
                raise ValueError("invalid initial batch")
            result.append(dict(family=family, params=e["params"], key=key, archived=e["score"]))
    if len(set(c["key"] for c in result)) != len(result):
        raise ValueError("duplicate candidate")
    return result


def replay_rounds(ctx, saved, spec, args, pool, out, name):
    """Keep earlier choices fixed so the two samplings see the same candidates and residual task."""
    from trilevel_v1.extopt import features, common as C
    from trilevel_v1.featgen import metric5, profile_batch, rounds6, select5
    dev = ctx.selection_dev()
    items = [c for fam in ctx.order for c in saved["phase1"][fam]["top"]]
    later = len(saved["rounds"])
    checks = {1, 1 + (later - 1) // 2, later}

    def generate(c):
        x = profile_batch.make(c["family"], c["params"]).run(dev.cols)
        return c["key"], np.ascontiguousarray(x, dtype=np.float64)

    start = time.perf_counter()
    matrices = dict(pool.map(generate, items))
    result = dict(args=vars(args), teacher=ctx.tid, generation_s=time.perf_counter()-start,
                  matrix_bytes=sum(x.nbytes for x in matrices.values()), runs=[])
    prefix = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
    contexts = {}
    for r in saved["rounds"]:
        k = r["round"]
        if k in checks:
            if prefix.shape[1] != r["context_columns"]:
                raise ValueError("unexpected context")
            contexts[k] = copy.copy(prefix)
            for key in ("names", "columns", "hashes"):
                setattr(contexts[k], key, list(getattr(prefix, key)))
        if k < later:
            winner = saved["accepted"][k-1]
            if winner["key"] != r["best"]:
                raise ValueError("unexpected winner")
            prefix.append(matrices[r["best"]], winner["columns"])

    for mode in (("third",) if args.replicas else ("blocks", "spread", "third")):
        for seed in args.replicas or args.seeds:
            cfg = sampling_config(ctx.cfg, mode, seed, ctx.L)
            teacher = features.fold_teacher(cfg, dev, ctx.tid, 0, ctx.q, ctx.warm, ctx.labels_key, edges=ctx.edges)
            run = dict(seed=seed, mode=mode, rounds=[], sample=teacher.signature["sample"])
            result["runs"].append(run)
            for k, bp in contexts.items():
                r = saved["rounds"][k-1]
                stage = metric5.Stage(teacher, bp, bp.names, spec, x_hashes=bp.hashes, pool=pool, log=lambda *a: None)
                stage.set_shifts(dict(base_seed=args.seeds[0], generation=1, generator=f"round{k}"))
                if k == 1:
                    codes = rounds6.PoolCodes(stage, dev.cols, pool, args.workers)
                    t = time.perf_counter()
                    codes.codes = dict(zip(matrices, pool.map(lambda z: rounds6.fold_codes(stage, z),
                                                             matrices.values()), strict=True))
                    run["bin_s"] = time.perf_counter() - t
                t = time.perf_counter()
                scores = codes.score(stage, list(r["scores"]))
                score_s = time.perf_counter()-t
                if not all(x is not None and np.isfinite(x) for x in scores.values()):
                    raise ValueError("invalid score")
                if mode == "blocks" and seed == args.seeds[0] and scores != r["scores"]:
                    raise ValueError(f"{name} round {k} differs from archive")
                run["rounds"].append(dict(k=k, scores=scores, prep=stage.timing, score_s=score_s))
                print(name, mode, seed, k, stage.timing["prepare_s"], score_s, max(scores, key=scores.get))
                result.update(seconds=time.perf_counter()-start, peak_rss=psutil.Process().memory_info().peak_wset)
                C.jwrite(result, out / f"{name}.json")
            del codes


def measure_batch(contexts, dev, spec, args, out, items):
    """Same archived candidates. Control generates and bins them independently for each Oracle."""
    from trilevel_v1.extopt import common as C
    from trilevel_v1.featgen import metric5, shared_codes
    from hashlib import sha256

    start = time.perf_counter()
    result = dict(args=vars(args), runs=[])
    seed = args.seeds[0]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name, ctx in contexts.items():
            teacher = sampled_teacher(ctx, dev, "spread", seed)
            stage = metric5.Stage(teacher, dev.base_x, list(dev.base_names), spec, pool=pool, log=lambda *a: None)
            stages = {}
            for fam in ctx.order:
                st = copy.copy(stage)
                st.set_shifts(dict(base_seed=seed, generation=1, generator=fam))
                stages[fam] = st
            row = dict(name=name, prep_s=stage.timing["prepare_s"])
            if name == args.trials[0] or args.batch == "separate":
                t = time.perf_counter()
                batch = shared_codes.SharedCodes(stage, dev.cols, items, pool, optimized=args.batch == "fast")
                row["build_s"] = time.perf_counter()-t
                row["bytes"] = sum(x.nbytes for parts in batch.codes for pair in parts for x in pair)
                row["fingerprints"] = [[sha256(x).hexdigest() for pair in parts for x in pair]
                                       for parts in batch.codes]
            t = time.perf_counter()
            row["scores"] = batch.score(stages, pool)
            row["score_s"] = time.perf_counter()-t
            result["runs"].append(row)
            print(args.batch, name, row.get("build_s", 0), row["score_s"])
            if args.batch == "separate":
                del batch
            del stage, stages, st
    result.update(seconds=time.perf_counter()-start, peak_rss=psutil.Process().memory_info().peak_wset)
    C.jwrite(result, out / "batch.json")
    print(result["seconds"], result["peak_rss"])


def replay_search(ctx, dev, spec, args, folder, out):
    """Time every archived proposal in batch order. No sampler, no new proposals or checkpoint I/O."""
    from collections import defaultdict
    from trilevel_v1.extopt import common as C
    from trilevel_v1.featgen import metric5, shared_codes
    seed = args.seeds[0]
    batches = {}
    for family in ctx.order:
        study = C.jread(folder / f"{family}.json")
        grouped = defaultdict(list)
        for key, e in sorted(study["evals"].items(), key=lambda p: p[1]["order"]):
            grouped[e["batch"]].append(dict(key=key, params=e["params"], family=family, archived=e["score"]))
        batches[family] = list(grouped.values())

    def replay(family):
        begin = time.perf_counter()
        st = copy.copy(stage)
        st.set_shifts(dict(base_seed=seed, generation=1, generator=family))
        count = 0
        for items in batches[family]:
            batch = shared_codes.SharedCodes(st, dev.cols, items, pool, optimized=args.phase == "fast")
            values = batch.score({family: st}, pool)
            if values != [c["archived"] for c in items]:
                raise ValueError(f"{family}: different scores")
            count += len(values)
        return dict(family=family, count=count, seconds=time.perf_counter()-begin)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        stage = metric5.Stage(ctx.teacher(dev, seed), dev.base_x, list(dev.base_names), spec, pool=pool)
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=len(ctx.order)) as coordinators:
            results = list(coordinators.map(replay, ctx.order))
    report = dict(args=vars(args), runs=results, seconds=time.perf_counter()-start,
                  peak_rss=psutil.Process().memory_info().peak_wset)
    print(report)
    C.jwrite(report, out / "search.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--trials", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--output", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rounds", action="store_true")
    mode.add_argument("--replicas", type=int, nargs=2)
    mode.add_argument("--isolate", action="store_true")
    mode.add_argument("--batch", choices=("separate", "shared", "fast"))
    mode.add_argument("--phase", choices=("original", "fast"))
    args = parser.parse_args()
    if args.phase and len(args.trials) != 1:
        parser.error("--phase takes one archived Oracle")
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = args.config
    from trilevel_v1.extopt import common as C, meta6 as B, meta_ladder as ML, run as R
    ML.configure()
    from trilevel_v1.extopt import market5, meta5 as M, teacher as T
    from trilevel_v1.featgen import gen3, metric5, profile_batch, rounds6
    C.high_qos()
    cfg = B.config()
    start = time.perf_counter()
    out = C.ROOT / ".cache" / "selector_replay" / args.output
    out.mkdir(parents=True, exist_ok=False)
    contexts = {}
    with C.coordinator_lock(cfg), B.fee_crlf():
        B.require_plan(cfg)
        grid, data = market5.Grid(), M.ExtDev5(cfg)
        ids = {t["name"]: t["teacher_id"] for t in R.load_ledger(cfg)["trials"]}
        for name in args.trials:
            tid = ids[name]
            lab = T.load_labels(cfg, tid, M.SLOT)
            if not lab or lab["manifest"]["key"] != B.prepared(cfg, tid)["labels_key"]:
                raise ValueError("label mismatch")
            contexts[name] = B.SelectionContext(cfg, grid, data, tid, lab["q"], lab["manifest"]["key"],
                                                args.workers, M.generator_config(cfg))
    origin = contexts[args.trials[0]]
    dev = origin.selection_dev()
    if any(ctx.L != dev.n or ctx.edges != origin.edges for ctx in contexts.values()):
        raise ValueError("cannot share market rows")
    seed0 = args.seeds[0]
    spec = origin.v5(B.selector_settings(), seed0)
    if args.rounds or args.replicas:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for name, ctx in contexts.items():
                folder = B.seed_dir(cfg, ctx.tid, seed0) / "selection"
                replay_rounds(ctx, C.jread(folder / "rounds.json"), spec, args, pool, out, name)
        return
    folder = B.seed_dir(cfg, origin.tid, seed0) / "selection" / "studies"
    if args.phase:
        return replay_search(origin, dev, spec, args, folder, out)
    items = first_batch(folder, origin.order)
    if args.batch:
        return measure_batch(contexts, dev, spec, args, out, items)
    keys = [c["key"] for c in items]
    result = dict(args=vars(args), candidates=items, targets={n: c.tid for n, c in contexts.items()}, runs=[])
    path = out / "scores.json"

    def generate(c):
        factory = profile_batch.make if args.isolate else gen3.make
        return np.ascontiguousarray(factory(c["family"], c["params"]).run(dev.cols), dtype=np.float64)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        t = time.perf_counter()
        matrices = list(pool.map(generate, items))
        result.update(generation_s=time.perf_counter()-t, matrix_bytes=sum(x.nbytes for x in matrices))
        print("generation", len(items), result["generation_s"], result["matrix_bytes"])
        modes = ("spread_train", "spread_val", "third") if args.isolate else ("blocks", "spread", "spread_full", "full")
        for mode in modes:
            for seed in args.seeds[:1] if mode == "full" else args.seeds:
                run = dict(mode=mode, seed=seed, targets={})
                result["runs"].append(run)
                for name, ctx in contexts.items():
                    teacher = sampled_teacher(ctx, dev, mode, seed)
                    if name == args.trials[0]:
                        anchor = teacher
                        run["folds"] = teacher.inner
                    same_rows(anchor, teacher)
                    stage = metric5.Stage(teacher, dev.base_x, list(dev.base_names), spec,
                                          log=lambda *a: None, pool=pool)
                    if name == args.trials[0]:
                        t = time.perf_counter()
                        codes = list(pool.map(lambda x: rounds6.fold_codes(stage, x), matrices))
                        run["bin_s"] = time.perf_counter() - t
                    t = time.perf_counter()
                    stages = {}
                    for fam in ctx.order:
                        st = copy.copy(stage)
                        st.set_shifts(dict(base_seed=seed0, generation=1, generator=fam))
                        stages[fam] = st
                    jobs = [[pool.submit(rounds6.fold_from_codes, stages[c["family"]], i, *pair)
                             for i, pair in enumerate(parts)] for c, parts in zip(items, codes, strict=True)]
                    recs = [stage.assemble([j.result() for j in job]) for job in jobs]
                    elapsed = time.perf_counter() - t
                    scores = [r["score"] for r in recs]
                    if not np.all(np.isfinite(scores)):
                        raise ValueError("invalid scores")
                    if mode == "blocks" and seed == seed0 and ctx is origin:
                        if scores != [c["archived"] for c in items]:
                            raise ValueError("replay does not match archived batch")
                    run["targets"][name] = dict(scores=scores, prep=stage.timing, score_s=elapsed,
                                                sample=teacher.signature["sample"])
                    print(mode, seed, name, stage.timing["prepare_s"], elapsed, keys[np.argmax(scores)])
                    result.update(seconds=time.perf_counter()-start, peak_rss=psutil.Process().memory_info().peak_wset)
                    C.jwrite(result, path)
                    del stage, stages, st, jobs
                del codes
    print("complete", result["seconds"], result["peak_rss"])


if __name__ == "__main__":
    main()
