"""Paired, fixed-design Student benchmark on archived Oracle labels. Never updates the source study."""
import argparse
import os
import subprocess
import time
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from . import common as C
from .shared_features import FoldCache, materialize, recipe


def mean_checkpoint(st):
    """Equal weights for all checkpoints produced before validation, no access to labels."""
    checkpoints = st["checkpoints"]
    z = np.zeros_like(checkpoints[0]["scores"], dtype=np.float64)
    for c in checkpoints:
        z += c["scores"]
    z /= len(checkpoints)
    return dict(st, checkpoints=[dict(checkpoint="mean_logits", scores=z)])


def worker(fc, root, seed, trials, B):
    import psutil
    import torch
    from hlhist.array_cache import write_npz
    from ..students.market_only import prep
    from . import market5, meta5 as M, teacher as T
    B.require_oracle_hash()
    C.high_qos()
    cfg, ex = B.config(), B.own()["execution"]
    grid, data = market5.Grid(), M.ExtDev5(cfg)
    mp, rules = B.pnl_engine(), B.pnl_rules()
    items = recipe(fc)
    x = None

    for t in trials:
        tid, name = t["teacher_id"], t["name"]
        d = root / name / f"s{seed}"
        d.mkdir(parents=True, exist_ok=False)
        lab = T.load_labels(cfg, tid, M.SLOT)
        if not lab or lab["manifest"]["key"] != B.prepared(cfg, tid)["labels_key"]:
            raise ValueError("label mismatch")
        q = lab["q"]
        if x is None:
            start = time.perf_counter()
            dev = data.prefix(len(q), grid.holdout_ns)
            x, names = materialize(dev, items, ex["selector_workers"])
            cache = FoldCache(x, prep.fit, prep.apply)
            build_s = time.perf_counter() - start
            C.log(f"shared {x.shape}, {build_s:.2f} s, {torch.cuda.get_device_name()}")
        if len(q) != len(x):
            raise ValueError("label length changed")
        start = time.perf_counter()
        folds, trades = [], []
        extra, extra_trades, extra_s = [], [], 0.0
        primary_active = True
        diagnostic_active = fc.get("diagnostic") == "mean_logits"
        for f in B.calendar(cfg)["folds"]:
            k = f["fold"]
            ts = time.perf_counter()
            with patch.object(prep, "fit", cache.fit), patch.object(prep, "apply", cache.apply):
                st = B.train_fold_all(cfg, grid, data, x, names, q, f, seed, torch.device("cuda"))
            train_s = time.perf_counter() - ts
            t_extra = ts
            if primary_active:
                sf = B.score_fold(mp, st, k, rules, ex["replay_threads"])
                if not write_npz(d / f"fold{k}.npz", sf["arrays"]):
                    raise OSError("fold output missing")
                r = sf["rec"]
                r["train_s"] = train_s
                if r["chosen"] is not None:
                    rows = M._score_rows(grid, data, st["v0"], st["v1"], len(q))
                    sc = st["checkpoints"][r["chosen"]["ci"]]["scores"]
                    r["validation_ce"] = float(M._soft_ce(sc[rows-st["rows0"]], q[rows]).mean())
                folds.append(r)
                primary_active = r["admissible"]
                if primary_active:
                    trades.append(sf["val_trades"])
                t_extra = time.perf_counter()
            if diagnostic_active:
                averaged = mean_checkpoint(st)
                probe = B.score_fold(mp, averaged, k, rules, ex["replay_threads"])
                if not write_npz(d / f"mean_fold{k}.npz", probe["arrays"]):
                    raise OSError("diagnostic output missing")
                diagnostic_active = probe["rec"]["admissible"]
                if diagnostic_active:
                    extra_trades.append(probe["val_trades"])
                ix = M._score_rows(grid, data, st["v0"], st["v1"], len(q))
                logits = averaged["checkpoints"][0]["scores"][ix-st["rows0"]]
                probe["rec"]["validation_ce"] = float(M._soft_ce(logits, q[ix]).mean())
                extra.append(probe["rec"])
                extra_s += time.perf_counter() - t_extra
            C.log(f"{name} seed {seed} fold {k}: {primary_active}, train {train_s:.1f} s")
            if not (primary_active or diagnostic_active):
                break
        value = B.pooled_sqn(trades) if len(trades) == len(B.calendar(cfg)["folds"]) else None
        result = dict(name=name, seed=seed, teacher_id=tid, params=t["params"], value=value, folds=folds,
                      admissible=value is not None, complete=True, columns=len(names), shared_build_s=build_s,
                      elapsed_s=time.perf_counter()-start-extra_s, peak_rss=psutil.Process().memory_info().peak_wset,
                      peak_gpu=torch.cuda.max_memory_reserved())
        if extra:
            score = B.pooled_sqn(extra_trades) if len(extra_trades) == len(B.calendar(cfg)["folds"]) else None
            result["mean_logits"] = dict(value=score, admissible=score is not None, extra_s=extra_s, folds=extra)
        C.jwrite(result, d / "result.json")
        C.log(f"{name} seed {seed} SQN {value}, {result['elapsed_s']:.1f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--worker", type=int)
    args = parser.parse_args()
    fc = C.jread(C.ROOT / args.config)
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = fc["source"]
    from . import meta6 as B, meta_ladder as ML, run as R
    ML.configure()
    cfg = B.config()
    root = C.ROOT / "data/results/trilevel" / fc["name"]
    trials = [t for t in R.load_ledger(cfg)["trials"] if t["name"] in fc["trials"]]
    if [t["name"] for t in trials] != fc["trials"]:
        raise ValueError("unexpected benchmark")
    if args.worker is not None:
        if args.worker not in fc["seeds"]:
            raise ValueError("unexpected seed")
        worker(fc, root, args.worker, trials, B)
        C.exit_worker(0)
        return
    ex = B.own()["execution"]
    if len(fc["seeds"]) > ex["seed_runs"]:
        raise ValueError("too many simultaneous workers")
    C.high_qos()
    B.keep_awake()
    with C.coordinator_lock(cfg), B.fee_crlf(), ExitStack() as stack:
        B.require_plan(cfg)
        for t in trials:
            for s in fc["seeds"]:
                if not B.seed_result(cfg, t["teacher_id"], s):
                    raise ValueError("missing paired reference")
        root.mkdir(parents=True, exist_ok=False)
        C.jwrite(fc, root / "experiment.json")
        C.jwrite(recipe(fc), root / "features.json")
        runs = {}
        for s in fc["seeds"]:
            log = stack.enter_context((root / f"s{s}.log").open("w", encoding="utf-8"))
            cmd = [str(C.ROOT / ex["python_seed_run"]), "-m", "trilevel_v1.extopt.shared_bench",
                   args.config, "--worker", str(s)]
            runs[s] = stack.enter_context(subprocess.Popen(cmd, cwd=C.ROOT, env=B.child_env("seed"),
                                                          stdout=log, stderr=subprocess.STDOUT))
        codes = {s: proc.wait() for s, proc in runs.items()}
        if any(codes.values()):
            raise RuntimeError(codes)
        C.log(f"complete {fc['name']}")


if __name__ == "__main__":
    main()
