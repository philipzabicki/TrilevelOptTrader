"""Coordinator & worker runner for integrated Stage-1 v2 (rp-2.2 + dynamic budget + diverse top-8 + split val + full-pool rounds).

Runs 24 pairs (`t34-t45`, seeds 42 & 43) on the exact prepared meta8 targets and Student GPU protocol
with zero ledger writes, zero edits to frozen v5/v8 modules, off-C: temp/cache dirs, and atomic resume.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from contextlib import ExitStack

import numpy as np

from . import common as C

CONFIG = C.ROOT / "configs/stage1_v2_rp22_1.json"


def schedule(exp: dict) -> list[tuple[str, int]]:
    jobs = [(name, int(seed)) for name in exp["trials"] for seed in exp["seeds"]]
    if (len(jobs) != 24 or len(set(jobs)) != 24 or exp["budget"] != 1024
            or exp["trials"] != [f"t{i}" for i in range(34, 46)] or exp["seeds"] != [42, 43]):
        raise ValueError("outside approved Stage-1 v2 experiment")
    return jobs


def output(root, job):
    name, seed = job
    return root / name / f"s{seed}"


def saved_selection(dest, job, exp):
    from ..featgen import stage1_v2
    rec = C.jread(dest / "selection/rounds.json")
    if not rec or not rec.get("complete") or rec.get("engine") != stage1_v2.VERSION or not rec.get("wall_s_session"):
        raise ValueError(f"cannot reuse unfinished or incompatible selection for {job}")
    if rec.get("rp_semantics") != exp["rp_semantics"]:
        raise ValueError(f"rp_semantics mismatch in saved selection for {job}")
    if [r["best"] for r in rec["rounds"][:len(rec["accepted"])]] != [r["key"] for r in rec["accepted"]]:
        raise ValueError("selection does not match its rounds")
    return rec


def recovery(exp, root):
    plan = C.jread(root / "plan.json")
    jobs = schedule(exp)
    if not plan or plan["experiment"] != exp or plan["jobs"] != [list(j) for j in jobs]:
        raise ValueError("experiment plan mismatch on resume")
    done, queue = [], []
    for job in jobs:
        dest = output(root, job)
        result = C.jread(dest / "result.json")
        if result:
            if not result.get("complete") or (result["name"], result["seed"]) != job:
                raise ValueError(f"invalid result for {job}")
            done.append(job)
            continue
        if (dest / "selection/rounds.json").exists():
            rec = C.jread(dest / "selection/rounds.json")
            if rec and rec.get("complete"):
                saved_selection(dest, job, exp)
        queue.append(job)
    return done, queue


def child_env(B):
    env = B.child_env("seed")
    env["TEMP"] = str(C.ROOT / ".cache/tmp")
    env["TMP"] = str(C.ROOT / ".cache/tmp")
    env["CUDA_CACHE_PATH"] = str(C.ROOT / ".cache/cuda")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(C.ROOT / ".cache/torchinductor")
    env["TRITON_CACHE_DIR"] = str(C.ROOT / ".cache/triton")
    return env


def worker(exp, root, job, B, resume=False):
    import psutil
    import torch
    from . import meta5 as M
    from ..featgen import rounds6, rp_norm, stage1_v2

    if job not in schedule(exp) or C.jread(root / "plan.json")["experiment"] != exp:
        raise ValueError("unapproved worker")
    name, seed = job
    dest = output(root, job)
    dest.mkdir(parents=True, exist_ok=True)

    restored = None
    sel_rounds = dest / "selection/rounds.json"
    if resume and sel_rounds.exists():
        rec = C.jread(sel_rounds)
        if rec and rec.get("complete"):
            restored = saved_selection(dest, job, exp)
            C.log(f"reusing {len(restored['accepted'])} selected sets from {job}")

    C.high_qos()
    B.seed_dir = lambda cfg, tid, s: dest
    rounds6.run_rounds = lambda ctx, sel, s, path: stage1_v2.run(ctx, sel, s, path, exp)
    B.base_plus = rp_norm.base_plus_v2

    train, score = B.train_fold_all, B.score_fold
    gpu_wait = None

    def training(cfg, grid, data, X, names, q, fold, s, device):
        nonlocal gpu_wait
        k = fold["fold"]
        record = C.jread(dest / f"fold{k}.json")
        if record and (dest / f"fold{k}.npz").exists() and record.get("admissible") is not None:
            return {"saved": record}
        if gpu_wait is None:
            t = time.perf_counter()
            locks.enter_context(C.file_lock(root / "gpu.lock", wait=True))
            gpu_wait = time.perf_counter() - t
        state = train(cfg, grid, data, X, names, q, fold, s, device)
        rows = M._score_rows(grid, data, state["v0"], state["v1"], len(q))
        state["validation"] = (rows - state["rows0"], q[rows])
        return state

    def scoring(engine, state, k, rules, threads):
        if "saved" in state:
            with np.load(dest / f"fold{k}.npz", allow_pickle=False) as data:
                arrays = dict(data)
            rec = state["saved"]
            trades = arrays["val_trades"] if rec["admissible"] else None
            return dict(rec=rec, arrays=arrays, val_trades=trades[trades[:, 0] == 0, 4] if trades is not None else None)
        result = score(engine, state, k, rules, threads)
        rec = result["rec"]
        if rec["chosen"]:
            rows, labels = state["validation"]
            logits = state["checkpoints"][rec["chosen"]["ci"]]["scores"][rows]
            ce = M._soft_ce(logits, labels)
            if not len(ce) or not np.isfinite(ce).all():
                raise ValueError("invalid validation loss")
            rec.update(validation_ce=float(ce.mean()), validation_rows=len(ce))
        fold_records[k] = rec
        return result

    from hlhist import array_cache
    fold_records = {}
    write_npz = array_cache.write_npz

    def save_arrays(path, arrays, *args, **kwargs):
        ok = write_npz(path, arrays, *args, **kwargs)
        if ok and path.parent == dest and path.stem.startswith("fold"):
            k = int(path.stem[4:])
            if k in fold_records:
                C.jwrite(fold_records.pop(k), path.with_suffix(".json"))
        return ok

    array_cache.write_npz = save_arrays
    B.train_fold_all, B.score_fold = training, scoring

    with ExitStack() as locks:
        r = B.seed_run(name, seed)
        r["rp_semantics"] = exp["rp_semantics"]
        r["stage1_v2"] = stage1_v2.VERSION
        if restored:
            timing = r["timing"]
            timing["selection_s"] = round(restored["wall_s_session"], 1)
            timing["resumed_session_s"] = timing["total_s"]
            timing["total_s"] = round(timing["total_s"] + timing["selection_s"], 1)
            r["reused_selection"] = True
        C.jwrite(r, dest / "result.json")
        C.jwrite(
            dict(
                peak_rss=psutil.Process().memory_info().peak_wset,
                gpu_wait_s=gpu_wait,
                cuda_reserved=torch.cuda.max_memory_reserved(),
                device=torch.cuda.get_device_name(),
                complete=r["complete"],
            ),
            dest / "resources.json",
        )


def coordinator(exp, root, B, resume=False):
    cfg = B.config()
    ex = B.own()["execution"]
    py = C.ROOT / ex["python_seed_run"]
    queue = schedule(exp)
    C.high_qos()
    B.keep_awake()
    with C.coordinator_lock(cfg), B.fee_crlf():
        B.require_plan(cfg)
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=C.ROOT, text=True).strip()
        done = []
        if resume:
            done, queue = recovery(exp, root)
            C.jwrite(
                dict(revision=revision, started=C.now(), pending=queue, done=done),
                root / f"resume-{time.time_ns()}.json",
            )
        else:
            root.mkdir(exist_ok=False)
            (root / "logs").mkdir()
            C.jwrite(
                dict(experiment=exp, started=C.now(), jobs=queue, revision=revision),
                root / "plan.json",
            )

        running, failed = {}, []
        env = child_env(B)
        while running or (queue and not failed):
            for job, (proc, stream) in list(running.items()):
                if proc.poll() is None:
                    continue
                stream.close()
                del running[job]
                result = C.jread(output(root, job) / "result.json")
                if proc.returncode or not result or not result.get("complete"):
                    failed.append(job)
                    C.log(f"failed {job} status {proc.returncode}")
                else:
                    done.append(job)
                    vces = [round(f.get("validation_ce", -1.0), 4) for f in result.get("folds", [])]
                    C.log(
                        f"{len(done)}/24 {job} SQN={result['value']} valCE={vces} "
                        f"sets={result['selection']['accepted']} cols={result['selection']['columns']} "
                        f"selection={result['timing']['selection_s']}s params={result['params']}"
                    )
            while queue and not failed and len(running) < int(ex["seed_runs"]):
                job = queue.pop(0)
                log_file = root / "logs" / f"{job[0]}_s{job[1]}.log"
                stream = log_file.open("ab" if resume else "wb")
                mode = "--continue-worker" if resume and output(root, job).exists() else "--worker"
                proc = subprocess.Popen(
                    [str(py), "-u", "-m", "trilevel_v1.extopt.stage1_v2_runner", mode, job[0], str(job[1])],
                    cwd=C.ROOT,
                    env=env,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
                running[job] = proc, stream
                C.log(f"started {job}, pid={proc.pid}")
            C.jwrite(
                dict(
                    done=done,
                    running=list(running),
                    failed=failed,
                    pending=queue,
                    updated=C.now(),
                    coordinator=os.getpid(),
                    workers=[p.pid for p, _ in running.values()],
                ),
                root / "status.json",
            )
            if running:
                time.sleep(5)
        if failed:
            raise RuntimeError(f"failed jobs: {failed}")
        C.log("24/24 complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--start", action="store_true")
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--worker", nargs=2)
    mode.add_argument("--continue-worker", nargs=2)
    args = parser.parse_args()
    exp = C.jread(CONFIG)
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = exp["source"]
    from . import meta6 as B, meta_ladder as ML
    ML.configure()
    root = C.ROOT / "data/results/trilevel" / exp["name"]
    if args.worker or args.continue_worker:
        name, seed = args.worker or args.continue_worker
        worker(exp, root, (name, int(seed)), B, resume=bool(args.continue_worker))
        C.exit_worker(0)
    elif args.check:
        cfg = B.config()
        with C.coordinator_lock(cfg), B.fee_crlf():
            B.require_plan(cfg)
            print("meta8 plan verified,", len(schedule(exp)), "scheduled jobs for", exp["name"])
    else:
        coordinator(exp, root, B, resume=args.resume)


if __name__ == "__main__":
    main()
