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


def recovery(exp, root, refs):
    """Reconcile the approved plan with durable outputs, never a stale running list."""
    plan = C.jread(root / "plan.json")
    jobs = schedule(exp)
    if not plan or plan["experiment"] != exp or plan["controls"] != refs or plan["jobs"] != list(map(list, jobs)):
        raise ValueError("experiment or controls changed")
    done, queue = [], []
    for job in jobs:
        dest = output(root, job)
        result = C.jread(dest / "result.json")
        if result:
            if not result["complete"] or (result["name"], result["seed"]) != job[1:]:
                raise ValueError(f"invalid result for {job}")
            done.append(job)
            continue
        if (dest / "selection").exists():
            saved_selection(dest, job, exp)
        queue.append(job)
    return done, queue


def saved_selection(dest, job, exp):
    rec = C.jread(dest / "selection/rounds.json")
    expected = exp["name"] if job[0] == "new" else "rounds6-1.0"
    if not rec or not rec.get("complete") or rec["engine"] != expected or not rec.get("wall_s_session"):
        raise ValueError(f"cannot reuse unfinished or incompatible selection for {job}")
    if [r["best"] for r in rec["rounds"][:len(rec["accepted"])]] != [r["key"] for r in rec["accepted"]]:
        raise ValueError("selection does not match its rounds")
    return rec


def worker(exp, root, job, B, resume=False):
    import psutil
    import torch
    from . import meta5 as M
    from ..featgen import adaptive_rounds, rounds6
    if job not in schedule(exp) or C.jread(root / "plan.json")["experiment"] != exp:
        raise ValueError("unapproved worker")
    kind, name, seed = job
    dest = output(root, job)
    dest.mkdir(parents=True, exist_ok=resume)
    restored = None
    if resume and (dest / "selection").exists():
        restored = saved_selection(dest, job, exp)
        C.log(f"reusing {len(restored['accepted'])} selected sets from {job}")
        for path in dest.glob("fold*.npz"):
            archive = dest / "before_resume" / path.name
            archive.parent.mkdir(exist_ok=True)
            if not archive.exists():
                os.link(path, archive)
    C.high_qos()
    B.seed_dir = lambda cfg, tid, s: dest
    if kind == "new":
        rounds6.run_rounds = lambda ctx, sel, s, path: adaptive_rounds.run(ctx, sel, s, path, exp)

    # Attach the chosen checkpoint's validation metric only after selection on the earlier period.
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
        # Publish the fold metadata only after the driver has committed its matching arrays.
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
        if restored:
            timing = r["timing"]
            timing["selection_s"] = round(restored["wall_s_session"], 1)
            timing["resumed_session_s"] = timing["total_s"]
            timing["total_s"] = round(timing["total_s"] + timing["selection_s"], 1)
            r["reused_selection"] = True
            C.jwrite(r, dest / "result.json")
        C.jwrite(dict(peak_rss=psutil.Process().memory_info().peak_wset, gpu_wait_s=gpu_wait,
                      cuda_reserved=torch.cuda.max_memory_reserved(), device=torch.cuda.get_device_name(),
                      complete=r["complete"]), dest / "resources.json")


def coordinator(exp, root, B, resume=False):
    cfg = B.config()
    ex = B.own()["execution"]
    py = C.ROOT / ex["python_seed_run"]
    queue = schedule(exp)
    C.high_qos()
    B.keep_awake()
    with C.coordinator_lock(cfg), B.fee_crlf():
        B.require_plan(cfg)
        refs = source(exp, cfg, B)
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=C.ROOT, text=True).strip()
        done = []
        if resume:
            done, queue = recovery(exp, root, refs)
            C.jwrite(dict(revision=revision, started=C.now(), pending=queue, done=done),
                     root / f"resume-{time.time_ns()}.json")
        else:
            root.mkdir(exist_ok=False)
            (root / "logs").mkdir()
            C.jwrite(dict(experiment=exp, controls=refs, started=C.now(), jobs=queue, revision=revision),
                     root / "plan.json")
        running, failed = {}, []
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
                stream = (root / "logs" / ("_".join(map(str, job)) + ".log")).open("ab" if resume else "xb")
                mode = "--continue-worker" if resume and output(root, job).exists() else "--worker"
                proc = subprocess.Popen([str(py), "-u", "-m", "trilevel_v1.extopt.stage1_selector_pairs", mode, *map(str, job)],
                                        cwd=C.ROOT, env=B.child_env("seed"), stdout=stream, stderr=subprocess.STDOUT)
                running[job] = proc, stream
                C.log(f"started {job}, pid={proc.pid}")
            C.jwrite(dict(done=done, running=list(running), failed=failed, pending=queue, updated=C.now(),
                          coordinator=os.getpid(), workers=[p.pid for p, _ in running.values()]),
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
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--worker", nargs=3)
    mode.add_argument("--continue-worker", nargs=3)
    args = parser.parse_args()
    exp = C.jread(CONFIG)
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = exp["source"]
    from . import meta6 as B, meta_ladder as ML
    ML.configure()
    root = C.ROOT / "data/results/trilevel" / exp["name"]
    if args.worker or args.continue_worker:
        kind, name, seed = args.worker or args.continue_worker
        worker(exp, root, (kind, name, int(seed)), B, resume=bool(args.continue_worker))
        C.exit_worker(0)
    elif args.check:
        cfg = B.config()
        with C.coordinator_lock(cfg), B.fee_crlf():
            B.require_plan(cfg)
            print(len(source(exp, cfg, B)), "archived controls,", len(schedule(exp)), "scheduled jobs")
    else:
        coordinator(exp, root, B, resume=args.resume)


if __name__ == "__main__":
    main()
