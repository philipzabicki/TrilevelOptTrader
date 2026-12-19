"""Student ablation on the first half of each archived sequence, without another search."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def evaluate(cfg, args, trials, root, B, C):
    import psutil
    import torch
    from hlhist.array_cache import write_npz
    from trilevel_v1.extopt import market5, meta5 as M, teacher as T
    from trilevel_v1.featgen import profile_batch
    B.require_oracle_hash()
    grid, data = market5.Grid(), M.ExtDev5(cfg)
    engine, rules = B.pnl_engine(), B.pnl_rules()
    device = torch.device("cuda")
    print(torch.cuda.get_device_name())
    for t in trials:
        start = time.perf_counter()
        tid, name = t["teacher_id"], t["name"]
        src = B.seed_dir(cfg, tid, args.seed)
        old = B.seed_result(cfg, tid, args.seed)
        sel = C.jread(src / "selection/rounds.json")
        lab = T.load_labels(cfg, tid, M.SLOT)
        if not old or not sel["complete"] or lab["manifest"]["key"] != B.prepared(cfg, tid)["labels_key"]:
            raise ValueError(f"{name}: source mismatch")
        q = lab["q"]
        ctx = B.SelectionContext(cfg, grid, data, tid, q, lab["manifest"]["key"], 1, M.generator_config(cfg))
        dev = ctx.selection_dev()
        accepted = sel["accepted"]
        keep = len(accepted)//2
        prefix = accepted[:keep]
        names = list(dev.base_names) + [n for c in prefix for n in c["columns"]]
        x = np.empty((len(q), len(names)), dtype=np.float64)
        j = dev.base_x.shape[1]
        x[:, :j] = dev.base_x
        for c in prefix:
            z = profile_batch.make(c["family"], c["params"]).run(dev.cols)
            x[:, j:j+z.shape[1]] = z
            j += z.shape[1]
            del z
        if j != len(names) or sel["rounds"][keep]["context_columns"] != j:
            raise ValueError("unmatched prefix")
        folds, trades = [], []
        dest = root / name
        dest.mkdir()
        for f in B.calendar(cfg)["folds"]:
            st = B.train_fold_all(cfg, grid, data, x, names, q, f, args.seed, device)
            sf = B.score_fold(engine, st, f["fold"], rules, B.own()["execution"]["replay_threads"])
            if not write_npz(dest / f"fold{f['fold']}.npz", sf["arrays"]):
                raise OSError("missing replay")
            r = sf["rec"]
            folds.append(r)
            print(name, f["fold"], r["admissible"], round(time.perf_counter()-start, 1))
            if not r["admissible"]:
                break
            trades.append(sf["val_trades"])
        value = B.pooled_sqn(trades) if len(trades) == len(B.calendar(cfg)["folds"]) else None
        record = dict(name=name, teacher_id=tid, seed=args.seed, folds=folds, params=t["params"],
                      keys=[c["key"] for c in prefix], accepted=len(accepted), columns=j,
                      old_columns=old["selection"]["columns"], value=value, old=old["value"],
                      old_admissible=old["admissible"], elapsed_s=time.perf_counter()-start,
                      peak_rss=psutil.Process().memory_info().peak_wset, gpu=torch.cuda.max_memory_reserved())
        C.jwrite(record, dest / "result.json")
        print(name, "midpoint", value, "full", old["value"])
        del x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trials", nargs="+", required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if Path(args.output).name != args.output or args.output == "..":
        parser.error("expected a fresh directory name")
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = args.config
    from trilevel_v1.extopt import common as C, meta6 as B, meta_ladder as ML, run as R
    ML.configure()
    C.high_qos()
    cfg = B.config()
    root = C.ROOT / "data/results/trilevel" / args.output
    trials = [t for t in R.load_ledger(cfg)["trials"] if t["name"] in args.trials]
    if [t["name"] for t in trials] != args.trials:
        raise ValueError("unexpected ledger order")
    if args.worker:
        evaluate(cfg, args, trials, root, B, C)
        C.exit_worker(0)
        return
    with C.coordinator_lock(cfg), B.fee_crlf():
        B.require_plan(cfg)
        B.keep_awake()
        root.mkdir(exist_ok=False)
        C.jwrite(vars(args), root / "experiment.json")
        exe = C.ROOT / B.own()["execution"]["python_seed_run"]
        with (root / "worker.log").open("w", encoding="utf-8") as log:
            subprocess.run([str(exe), __file__, *sys.argv[1:], "--worker"], env=B.child_env("seed"),
                           cwd=C.ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
