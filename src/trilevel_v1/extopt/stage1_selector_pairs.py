"""Paired experiment on prepared meta8 targets. No ledger writes or new Oracle trials."""
import argparse
import os
import subprocess
import time
from contextlib import ExitStack

import numpy as np

from . import common as C

CONFIG = C.ROOT / "configs/stage1_selector_pairs_1.json"


def schedule(exp):
    controls = {tuple(p) for p in exp["missing_controls"]}
    jobs = []
    for name in exp["trials"]:
        for seed in exp["seeds"]:
            if (name, seed) in controls:
                jobs.append(("control", name, seed))
            jobs.append(("new", name, seed))
    if (len(jobs) != 27 or len(set(jobs)) != 27 or len(controls) != 3 or exp["budget"] != 1024
            or exp["trials"] != [f"t{i}" for i in range(34, 46)] or exp["seeds"] != [42, 43]):
        raise ValueError("outside approved experiment")
    return jobs


def output(root, job):
    kind, name, seed = job
    return root / kind / name / f"s{seed}"


def source(exp, cfg, B):
    from . import run as R
    trials = {t["name"]: t for t in R.load_ledger(cfg)["trials"]}
    refs = {}
    if sum(cfg["features"]["budget_per_study"].values()) != exp["budget"]:
        raise ValueError("reference budget changed")
    for name in exp["trials"]:
        tid = trials[name]["teacher_id"]
        if not B.prepared(cfg, tid)["labels_key"]:
            raise ValueError("missing target")
        for seed in exp["seeds"]:
            r = B.seed_result(cfg, tid, seed)
            if (r is None) != ([name, seed] in exp["missing_controls"]):
                raise ValueError("unexpected control coverage")
            if r:
                if (r["name"], r["teacher_id"], r["seed"]) != (name, tid, seed):
                    raise ValueError("wrong reference")
                refs[f"{name}_{seed}"] = C.rel(B.seed_dir(cfg, tid, seed) / "result.json")
    return refs


def worker(exp, root, job, B):
    import psutil
    import torch
    from . import meta5 as M
    from ..featgen import adaptive_rounds, rounds6
    if job not in schedule(exp) or C.jread(root / "plan.json")["experiment"] != exp:
        raise ValueError("unapproved worker")
    kind, name, seed = job
    dest = output(root, job)
    dest.mkdir(parents=True, exist_ok=False)
    C.high_qos()
    B.seed_dir = lambda cfg, tid, s: dest
    if kind == "new":
        rounds6.run_rounds = lambda ctx, sel, s, path: adaptive_rounds.run(ctx, sel, s, path, exp)

    # Attach the chosen checkpoint's validation metric only after selection on the earlier period.
    train, score = B.train_fold_all, B.score_fold
    gpu_wait = None

    def training(cfg, grid, data, X, names, q, fold, s, device):
        nonlocal gpu_wait
        if gpu_wait is None:
            t = time.perf_counter()
            locks.enter_context(C.file_lock(root / "gpu.lock", wait=True))
            gpu_wait = time.perf_counter() - t
        state = train(cfg, grid, data, X, names, q, fold, s, device)
        rows = M._score_rows(grid, data, state["v0"], state["v1"], len(q))
        state["validation"] = (rows - state["rows0"], q[rows])
        return state

    def scoring(engine, state, k, rules, threads):
        result = score(engine, state, k, rules, threads)
        rec = result["rec"]
        if rec["chosen"]:
            rows, labels = state["validation"]
            logits = state["checkpoints"][rec["chosen"]["ci"]]["scores"][rows]
            ce = M._soft_ce(logits, labels)
            if not len(ce) or not np.isfinite(ce).all():
                raise ValueError("invalid validation loss")
            rec.update(validation_ce=float(ce.mean()), validation_rows=len(ce))
        return result

    B.train_fold_all, B.score_fold = training, scoring
    with ExitStack() as locks:
        r = B.seed_run(name, seed)
        C.jwrite(dict(peak_rss=psutil.Process().memory_info().peak_wset, gpu_wait_s=gpu_wait,
                      cuda_reserved=torch.cuda.max_memory_reserved(), device=torch.cuda.get_device_name(),
                      complete=r["complete"]), dest / "resources.json")


def coordinator(exp, root, B):
    cfg = B.config()
    ex = B.own()["execution"]
    py = C.ROOT / ex["python_seed_run"]
    queue = schedule(exp)
    C.high_qos()
    B.keep_awake()
    with C.coordinator_lock(cfg), B.fee_crlf():
        B.require_plan(cfg)
        refs = source(exp, cfg, B)
        root.mkdir(exist_ok=False)
        (root / "logs").mkdir()
        C.jwrite(dict(experiment=exp, controls=refs, started=C.now(), jobs=queue,
                      revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=C.ROOT, text=True).strip()),
                 root / "plan.json")
        running, done, failed = {}, [], []
        while running or (queue and not failed):
            for job, (proc, stream) in list(running.items()):
                if proc.poll() is None:
                    continue
                stream.close()
                del running[job]
                result = C.jread(output(root, job) / "result.json")
                if proc.returncode or not result or not result["complete"]:
                    failed.append(job)
                    C.log(f"failed {job} status {proc.returncode}")
                else:
                    done.append(job)
                    C.log(f"{len(done)}/27 {job} SQN={result['value']} params={result['params']} "
                          f"selection={result['timing']['selection_s']}s")
            while queue and not failed and len(running) < ex["seed_runs"]:
                job = queue.pop(0)
                stream = (root / "logs" / ("_".join(map(str, job)) + ".log")).open("xb")
                proc = subprocess.Popen([str(py), "-u", "-m", "trilevel_v1.extopt.stage1_selector_pairs", "--worker", *map(str, job)],
                                        cwd=C.ROOT, env=B.child_env("seed"), stdout=stream, stderr=subprocess.STDOUT)
                running[job] = proc, stream
                C.log(f"started {job}, pid={proc.pid}")
            C.jwrite(dict(done=done, running=list(running), failed=failed, pending=queue, updated=C.now()),
                     root / "status.json")
            if running:
                time.sleep(5)
        if failed:
            raise RuntimeError(f"failed jobs: {failed}")
        C.log("27/27 complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--start", action="store_true")
    mode.add_argument("--worker", nargs=3)
    args = parser.parse_args()
    exp = C.jread(CONFIG)
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = exp["source"]
    from . import meta6 as B, meta_ladder as ML
    ML.configure()
    root = C.ROOT / "data/results/trilevel" / exp["name"]
    if args.worker:
        kind, name, seed = args.worker
        worker(exp, root, (kind, name, int(seed)), B)
        C.exit_worker(0)
    elif args.check:
        cfg = B.config()
        with C.coordinator_lock(cfg), B.fee_crlf():
            B.require_plan(cfg)
            print(len(source(exp, cfg, B)), "archived controls,", len(schedule(exp)), "scheduled jobs")
    else:
        coordinator(exp, root, B)


if __name__ == "__main__":
    main()
