"""Replay fixed decision points on fresh samples, without proposing new trials."""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil


def similarity(stage, keys, codes):
    """Multiple correlation of each ordinal feature with the current context on first training only."""
    f = stage.folds[0]
    missing = stage.cc["bins"]

    def normalize(x):
        x = x.astype(np.float64)
        mask = x != missing
        x[~mask] = 0
        x -= x.sum(0) / np.maximum(1, mask.sum(0))
        x[~mask] = 0
        return x / np.maximum(1.e-12, np.linalg.norm(x, axis=0))

    x = normalize(f["Kx_tr"])
    z = [codes[k][0][0] for k in keys]
    widths = [v.shape[1] for v in z]
    a = normalize(np.column_stack(z))
    cross = x.T @ a
    proj = np.linalg.pinv(x.T @ x, hermitian=True) @ cross
    r2 = np.sum(cross * proj, axis=0)
    r2[np.sum(a*a, axis=0) == 0] = 1.
    # Also compare competing blocks with one another, independently of target labels.
    bounds = np.cumsum([0]+widths)
    m = (a.T @ a)**2
    maxima = np.maximum.reduceat(m, bounds[:-1], axis=1)
    pairs = np.add.reduceat(maxima, bounds[:-1], axis=0)/np.array(widths)[:, None]
    return np.add.reduceat(r2, bounds[:-1])/widths, (pairs+pairs.T)/2


def day_losses(stage, index, train, block):
    """Preserve v5 arithmetic. Group each of the five loss series by UTC day for resampling."""
    from trilevel_v1.featgen import gbdt5 as g
    f, c = stage.folds[index], stage.cc
    ct = f["ctrl"]
    trees, depth, nb = int(c["trees"]), int(c["depth"]), int(c["bins"]) + 1
    start, col, thr, ml, leaf = g.candidate_fit(
        f["Kx_tr"], train, f["F0_tr"], f["qtr"], trees, depth, nb, float(c["lambda"]),
        float(c["learning_rate"]), float(c["max_step"]), float(c["min_rows_leaf"]),
        ct[0], ct[1], ct[2], ct[4], ct[5], ct[7], ct[8], ct[9])
    d = np.empty_like(f["F0_v"])
    ce = np.empty(len(d))
    days = f["val_local"] // 1440
    daily = []
    for offset in [None, 0, *stage.shifts[f["fold"]]]:
        if offset is None or start == trees:
            d[:] = ct[10][-1]
        else:
            zidx = (f["val_local"] - offset) % f["n_val"]
            g.predict_from(f["Kx_v"], block, zidx, start, trees, depth, nb, col, thr, ml, leaf, ct[10][start], d)
        g.ce_rows(f["F0_v"] + d, f["qv"], ce)
        daily.append(np.bincount(days, weights=ce, minlength=(f["n_val"]+1439)//1440))
    return np.array(daily)


def run(ctx, name, saved, spec, pool, out, seed, probes):
    from trilevel_v1.extopt import common as C
    from trilevel_v1.featgen import metric5, profile_batch, rounds6, select5
    from bench_selector_sampling import sampled_teacher
    from hlhist.array_cache import write_npz
    dev = ctx.selection_dev()
    start = time.perf_counter()
    items = [c for fam in ctx.order for c in saved["phase1"][fam]["top"]]

    def generate(c):
        x = profile_batch.make(c["family"], c["params"]).run(dev.cols)
        return c["key"], np.ascontiguousarray(x, dtype=np.float64)

    matrices = dict(pool.map(generate, items))
    n = len(saved["rounds"])
    checks = [1, (n+1)//2, n]
    if len(set(checks)) != 3:
        raise ValueError("need three distinct decision points")
    meta = dict(name=name, teacher=ctx.tid, seed=seed, checks=checks, probes=probes, runs=[])
    arrays = {}
    for label, mode, sample in probes:
        teacher = sampled_teacher(ctx, dev, mode, sample)
        bp = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
        for i, k in enumerate(checks):
            for entry in saved["accepted"][0 if i == 0 else checks[i-1]-1:k-1]:
                bp.append(matrices[entry["key"]], entry["columns"])
            r = saved["rounds"][k-1]
            keys = list(r["scores"])
            if bp.shape[1] != r["context_columns"]:
                raise ValueError("prefix mismatch")
            stage = metric5.Stage(teacher, bp, bp.names, spec, x_hashes=bp.hashes, pool=pool, log=lambda *a: None)
            stage.set_shifts(dict(base_seed=seed, generation=1, generator=f"round{k}"))
            if i == 0:
                codes = dict(zip(matrices, pool.map(lambda z: rounds6.fold_codes(stage, z), matrices.values()),
                                 strict=True))
            t = time.perf_counter()
            jobs = [[pool.submit(rounds6.fold_from_codes, stage, j, *pair)
                     for j, pair in enumerate(codes[key])] for key in keys]
            records = [stage.assemble([a.result() for a in job]) for job in jobs]
            score_s = time.perf_counter() - t
            scores = np.array([a["score"] for a in records])
            if not np.all(np.isfinite(scores)):
                raise ValueError("nonfinite score")
            arrays[f"{label}_{i}"] = scores
            arrays[f"{label}_folds_{i}"] = np.array([[[f["L_control"], *f["L"]] for f in a["folds"]]
                                                      for a in records])
            arrays[f"keys_{i}"] = np.array(keys)
            arrays[f"original_{i}"] = np.array([r["scores"][key] for key in keys])
            if label == "pilot":
                arrays[f"r2_{i}"], arrays[f"pairs_{i}"] = similarity(stage, keys, codes)
                jobs = [[pool.submit(day_losses, stage, j, *pair) for j, pair in enumerate(codes[key])]
                        for key in keys]
                daily = np.array([np.concatenate([a.result() for a in job], axis=1) for job in jobs])
                np.testing.assert_allclose(daily.sum(2), arrays[f"{label}_folds_{i}"].sum(1),
                                           rtol=1.e-12, atol=1.e-10)
                arrays[f"daily_{i}"] = daily
            meta["runs"].append(dict(label=label, k=k, count=len(keys), sample=teacher.signature["sample"],
                                     prep_s=stage.timing["prepare_s"], score_s=score_s))
            print(name, label, k, len(keys), round(scores.max(), 7), round(time.perf_counter()-start, 1))
        del codes
    meta.update(seconds=time.perf_counter()-start, peak_rss=psutil.Process().memory_info().peak_wset)
    if not write_npz(out / f"{name}.npz", arrays):
        raise OSError("missing diagnostic arrays")
    C.jwrite(meta, out / f"{name}.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--trials", required=True, nargs="+")
    p.add_argument("--seeds", required=True, type=int, nargs=4)
    p.add_argument("--workers", required=True, type=int)
    p.add_argument("--replicate", action="store_true", help="Collect a second independent set of decisions")
    args = p.parse_args()
    seed, repeat, a, b = args.seeds
    if len(set(args.seeds)) != 4 or Path(args.output).name != args.output or args.output == "..":
        p.error("expected four distinct seeds and a fresh output directory name")
    probes = [("pilot", "third", seed), ("repeat", "third", repeat), ("large", "spread", seed),
              ("check1", "spread_full", a), ("check2", "spread_full", b)]
    if args.replicate:
        probes = [("blocks", "blocks", repeat), ("large", "spread", repeat),
                  ("third_a", "third", a), ("third_b", "third", b)]
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = args.config
    from trilevel_v1.extopt import common as C, meta6 as B, meta_ladder as ML, run as R
    ML.configure()
    from trilevel_v1.extopt import market5, meta5 as M, teacher as T
    C.high_qos()
    cfg = B.config()
    out = C.ROOT / ".cache/selector_replay" / args.output
    out.mkdir(parents=True, exist_ok=False)
    C.jwrite(vars(args), out / "config.json")
    if B.oracle_hash() == B.own()["oracle_code_hash"]:
        B.require_plan(cfg)
    else:
        with C.coordinator_lock(cfg), B.fee_crlf():
            B.require_plan(cfg)
    grid, data = market5.Grid(), M.ExtDev5(cfg)
    ids = {t["name"]: t["teacher_id"] for t in R.load_ledger(cfg)["trials"]}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name in args.trials:
            tid = ids[name]
            lab = T.load_labels(cfg, tid, M.SLOT)
            if not lab or lab["manifest"]["key"] != B.prepared(cfg, tid)["labels_key"]:
                raise ValueError("label mismatch")
            ctx = B.SelectionContext(cfg, grid, data, tid, lab["q"], lab["manifest"]["key"],
                                     args.workers, M.generator_config(cfg))
            saved = C.jread(B.seed_dir(cfg, tid, seed) / "selection/rounds.json")
            if not saved["complete"] or any(r["best"] != winner["key"]
                                            for r, winner in zip(saved["rounds"], saved["accepted"])):
                raise ValueError("incomplete or inconsistent archive")
            run(ctx, name, saved, ctx.v5(B.selector_settings(), seed), pool, out, seed, probes)


if __name__ == "__main__":
    main()
