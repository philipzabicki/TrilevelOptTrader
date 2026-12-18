"""Compare saved first-round scores with screening and exhaustive full-data replay.

Run in a separate process with the source study's environment (docs/PERFORMANCE.md).
The isolated GPU histogram probe is optional and never contributes to a score.
"""
import argparse
import copy
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import psutil
from scipy.stats import spearmanr


def bench_root(teacher, x, ref):
    """First full training block, root of the first reference tree. No model changes."""
    import cupy as cp
    from trilevel_v1.featgen import gbdt5 as g

    rows = teacher.folds[0]["train"]
    q = np.ascontiguousarray(teacher.q[rows])
    n, k = len(q), x.shape[1]
    nb = int(ref["bins"]) + 1
    codes = np.empty((n, k), np.uint8)
    for j in range(k):
        v = x[rows, j]
        g.codes(v, g.column_edges(v, nb - 1), nb - 1, codes, j)
    kt = np.ascontiguousarray(codes.T)
    grad, hess = np.empty((n, 2)), np.empty((n, 3))
    f = np.tile(g.init_logits(q, float(ref["init_pseudocount"])), (n, 1))
    g._f0_gh(f, q, grad, hess)
    ids, nodes = np.arange(n, dtype=np.int64), np.zeros(n, np.int64)
    hist = np.empty((1, k, nb, 6))
    parent = np.empty_like(hist)

    def cpu():
        g._f0_hist(kt, ids, nodes, grad, hess, hist, parent, 1, 0, nb)
        return hist[0]

    kernel = cp.RawKernel(r'''
    extern "C" __global__ void root(const unsigned char* codes, const double* g,
        const double* h, double* out, int n, int nb) {
        extern __shared__ double sums[];
        int tid = threadIdx.x, j = blockIdx.y;
        for(int i=tid; i<nb*6; i+=blockDim.x) sums[i]=0.;
        __syncthreads();
        for(int i=tid + blockIdx.x * blockDim.x; i<n; i+=gridDim.x * blockDim.x) {
            double* bin = sums + 6*codes[j*n+i];
            atomicAdd(bin, g[2*i]);
            atomicAdd(bin+1, g[2*i+1]);
            atomicAdd(bin+2, h[3*i]);
            atomicAdd(bin+3, h[3*i+1]);
            atomicAdd(bin+4, h[3*i+2]);
            atomicAdd(bin+5, 1.);
        }
        __syncthreads();
        for(int i=tid; i<nb*6; i+=blockDim.x)
            atomicAdd(out+j*nb*6+i, sums[i]);
    }''', 'root')

    def gpu(a, b, c):
        out = cp.zeros((k, nb, 6), dtype=cp.float64)
        kernel((64, k), (256,), (a, b, c, out, np.int32(n), np.int32(nb)), shared_mem=nb*48)
        return out.get()

    def measure(name, fn):
        times = []
        err = 0.
        for _ in range(8):
            start = time.perf_counter()
            result = fn()
            times.append(1000 * (time.perf_counter() - start))
            err = max(err, np.max(np.abs(result - hist[0])))
            np.testing.assert_array_equal(result[:, :, 5], hist[0, :, :, 5])
            np.testing.assert_allclose(result, hist[0], rtol=0, atol=1e-5)
        print(name, "first ms", times[0], "warm min/median/max", np.percentile(times[1:], [0, 50, 100]),
              "max abs", err)

    print(n, k, nb, cp.cuda.runtime.getDeviceProperties(0)["name"])
    measure("CPU", cpu)
    measure("GPU transfers", lambda: gpu(cp.asarray(kt), cp.asarray(grad), cp.asarray(hess)))
    device = tuple(map(cp.asarray, (kt, grad, hess)))
    cp.cuda.Stream.null.synchronize()
    measure("GPU resident inputs", lambda: gpu(*device))
    print("CuPy pool bytes", cp.get_default_memory_pool().total_bytes())


def screen_pool(screen, full, cols, executor, workers, candidates, limit):
    """Keep raw columns only for the current leaders and at most one task per worker."""
    import heapq
    from concurrent.futures import FIRST_COMPLETED, wait
    from trilevel_v1.featgen import gen3, rounds6

    if not 0 < limit <= len(candidates) or workers < 1:
        raise ValueError("invalid pool, worker count or shortlist")
    if len({c["key"] for c in candidates}) != len(candidates):
        raise ValueError("duplicate candidate")

    def evaluate(c):
        z = np.ascontiguousarray(gen3.make(c["family"], c["params"]).run(cols), dtype=np.float64)
        parts = [rounds6.fold_from_codes(screen, i, *pair)
                 for i, pair in enumerate(rounds6.fold_codes(screen, z))]
        value = screen.assemble(parts)["score"]
        if value is None or not np.isfinite(value):
            raise ValueError(f"invalid score for {c['key']}")
        return value, z

    leaders, approx = [], {}
    pending = {}
    todo = iter(enumerate(candidates))
    for _ in range(min(workers, len(candidates))):
        i, c = next(todo)
        pending[executor.submit(evaluate, c)] = (i, c["key"])
    while pending:
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            i, key = pending.pop(future)
            score, z = future.result()
            approx[key] = score
            heapq.heappush(leaders, (score, -i, key, z))
            if len(leaders) > limit:
                heapq.heappop(leaders)
            item = next(todo, None)
            if item is not None:
                j, c = item
                pending[executor.submit(evaluate, c)] = (j, c["key"])
    pc = rounds6.PoolCodes(full, cols, executor, workers)
    shortlist = [entry[2] for entry in sorted(leaders, reverse=True)]
    jobs = {key: executor.submit(rounds6.fold_codes, full, z) for _, _, key, z in leaders}
    pc.codes = {key: job.result() for key, job in jobs.items()}
    return approx, shortlist, pc.score(full, shortlist)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--seeds", required=True, nargs="+", type=int)
    parser.add_argument("--shortlist", required=True, type=int)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--gpu-root-only", action="store_true")
    args = parser.parse_args()
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = args.config
    from trilevel_v1.extopt import common as C, meta6 as B, meta_ladder as ML, run as R
    ML.configure()
    from trilevel_v1.extopt import market5, meta5 as M, teacher as T
    from trilevel_v1.featgen import metric5, rounds6

    cfg = B.config()
    with C.coordinator_lock(cfg), B.fee_crlf():
        B.require_plan(cfg)
        tid = next(t["teacher_id"] for t in R.load_ledger(cfg)["trials"] if t["name"] == args.trial)
        lab = T.load_labels(cfg, tid, M.SLOT)
        if lab["manifest"]["key"] != B.prepared(cfg, tid)["labels_key"]:
            raise ValueError("labels mismatch")
        ctx = B.SelectionContext(cfg, market5.Grid(), M.ExtDev5(cfg), tid, lab["q"], lab["manifest"]["key"],
                                 args.workers, M.generator_config(cfg))
    dev = ctx.selection_dev()
    full = None
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for seed in args.seeds:
            saved = C.jread(B.seed_dir(cfg, tid, seed) / "selection" / "rounds.json")
            candidates = [c for fam in ctx.order for c in saved["phase1"][fam]["top"]]
            keys = [c["key"] for c in candidates]
            c5 = ctx.v5(B.selector_settings(), seed)
            shifts = {"base_seed": seed, "generation": 1, "generator": "round1"}
            t0 = time.perf_counter()
            if full is None:
                from trilevel_v1.extopt import features
                alt = copy.deepcopy(cfg)
                n = len(ctx.q)
                alt["features"]["inner_cv"]["sample"] = dict(seed=seed, train=n, val=n)
                teacher = features.fold_teacher(alt, dev, tid, 0, ctx.q, ctx.warm, ctx.labels_key, edges=ctx.edges)
                print("full folds", [(len(f["train"]), len(f["val"])) for f in teacher.folds])
                if args.gpu_root_only:
                    return bench_root(teacher, dev.base_x, c5["reference"])
                full = metric5.Stage(teacher, dev.base_x, list(dev.base_names), c5, cache_dir=None,
                                     log=print, pool=executor)
            elif full.ref != c5["reference"] or full.cc != c5["correction"]:
                raise ValueError("incompatible reference or correction")
            full.set_shifts(shifts)
            prep = time.perf_counter() - t0
            print("seed", seed, "full preparation", prep)
            sample = ctx.teacher(dev, seed)
            for f, target in zip(sample.folds, teacher.folds, strict=True):
                if f["val_block"] != target["val_block"]:
                    raise ValueError("fold mismatch")
                f["val"] = target["val"]
            for meta, full_meta in zip(sample.inner, teacher.inner, strict=True):
                for field in ("val_rows", "first_val_row", "last_val_row"):
                    meta[field] = full_meta[field]
                meta.pop("val_sequences", None)
            sample.signature["sample"] = C.sha_obj([[metric5.col_hash(f[k].astype(np.float64))
                                                     for k in ("train", "val")] for f in sample.folds])
            screen = metric5.Stage(sample, dev.base_x, list(dev.base_names), c5, cache_dir=None,
                                   log=print, pool=executor)
            screen.set_shifts(shifts)
            if screen.shifts != full.shifts:
                raise ValueError("shift mismatch")
            approx, shortlist, limited = screen_pool(screen, full, dev.cols, executor, args.workers,
                                                     candidates, args.shortlist)
            elapsed = time.perf_counter() - t0
            print("shortlist total", elapsed)
            t = time.perf_counter()
            pc = rounds6.PoolCodes(full, dev.cols, executor, args.workers)
            build = pc.build(candidates)
            if pc.errors:
                raise RuntimeError(pc.errors)
            scores = pc.score(full, keys)
            total = time.perf_counter() - t + prep
            if not all(v is not None and np.isfinite(v) for v in scores.values()):
                raise ValueError("invalid full scores")
            if any(limited[k] != scores[k] for k in shortlist):
                raise ValueError("shortlist scores differ")
            print("full total", total, "pool", build, "peak RSS", psutil.Process().memory_info().peak_wset)
            del pc, screen
            best = max(keys, key=scores.get)
            print("params", candidates[keys.index(best)])
            order = sorted(keys, key=approx.get, reverse=True)
            print("full best", best, scores[best], "screen rank", 1 + order.index(best))
            for name, result in (("original", saved["rounds"][0]["scores"]), ("screen", approx),
                                 ("shortlist", limited)):
                winner = max((k for k in keys if k in result), key=result.get)
                rank = 1 + sum(v > scores[winner] for v in scores.values())
                rho = None
                if name != "shortlist":
                    rho = spearmanr([result[k] for k in keys], [scores[k] for k in keys]).statistic
                print(seed, name, "winner", winner, "full rank", rank, "score", scores[winner], "rho", rho)


if __name__ == "__main__":
    main()
