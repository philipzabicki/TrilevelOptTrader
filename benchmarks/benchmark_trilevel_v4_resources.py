"""Replay saved v4 candidates without changing the production ledger or sampler."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

import numba
import numpy as np

from benchmark_trilevel_v5 import ArchivedStore, measure
from trilevel_v1.extopt import common as C, features as F, next_study as N, teacher as T
from trilevel_v1.featgen import metric5, select5, opt4


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def emit(**record):
    print(json.dumps(record), flush=True)


def setup(name):
    cfg = N.config()
    run = N.directory(cfg)
    trial = next(t for t in read(run / "trials.json")["trials"] if t["name"] == name)
    if trial["state"] != "COMPLETE":
        raise ValueError("Only completed trials may be replayed")
    out = run / "teachers" / trial["teacher_id"] / "fold0/features"
    record = read(out / "sequence.json")
    selected = read(out / "selected_features.json")
    cal = N.calendar(cfg)
    cutoff = N.ns(cal["calibration"]["train_utc"][1])
    full = F.ExtDev(cfg)
    end = int(np.searchsorted(full.bmeta["minute_start_ns"], cutoff))
    labels = T.load_labels(cfg, trial["teacher_id"], 0)
    q = labels["q"][:end - 1]
    dev = full.prefix(len(q), cutoff)
    edges = selected["teacher_signature"]["fold_edges"]
    warm = edges[0]
    teacher = F.fold_teacher(cfg, dev, trial["teacher_id"], 0, q, warm,
                             labels["manifest"]["key"], edges=edges)
    if teacher.signature != selected["teacher_signature"]:
        raise ValueError("Archived sampling or teacher identity differs")
    c5 = F.v5_config(cfg)
    c5["output"]["cache"] = c5["output"]["features"]
    seq = select5.Sequence(trial["teacher_id"], dev, c5, out, 12,
                           cfg["features"]["budget_per_study"], teacher=teacher,
                           generator_cfg=N.generator_config(cfg))
    seq.store = ArchivedStore(seq.store.root, dev.data_key)
    return seq, record


def stage_for(seq, record, step, threads=4):
    archived = read(seq.out / f"studies/{step}.json")
    before = (archived["identity"]["generation"], seq.cfg["flow"]["order"].index(archived["family"]))
    accepted = [a for a in record["accepted"]
                if (a["generation"], seq.cfg["flow"]["order"].index(a["family"])) < before]
    x = seq.base_plus(accepted)
    numba.set_num_threads(threads)
    with ThreadPoolExecutor(max_workers=12) as pool:
        stage = metric5.Stage(seq.teacher, x, x.names, seq.cfg,
                              x_hashes=list(x.hashes), pool=pool, log=lambda _: None)
    stage.set_shifts(archived["shift_material"])
    if (stage.bp_hash, stage.key, stage.scope) != (
            archived["base_plus_hash"], archived["metric_key"], archived["scope"]):
        raise ValueError(f"Archived Stage identity differs: {step}")
    return stage, archived


def compare(actual, expected, step):
    fields = ("status", "score", "s", "penalty", "L", "L_control", "dL", "mean_ce",
              "mean_ce_control", "n_eval", "folds", "z_cols_used", "z_columns", "z_inf_values")
    for key, row in actual.items():
        for field in fields:
            if row.get(field) != expected[key].get(field):
                raise ValueError(f"Exact mismatch: {step}/{key}/{field}")


def power_policy(explicit):
    """Change only this benchmark process; never the OS plan or study processes."""
    if os.name != "nt":
        raise RuntimeError("QoS comparison requires Windows")
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                             ctypes.c_void_p, wintypes.DWORD]
    kernel.SetProcessInformation.restype = wintypes.BOOL
    state = State(1, 5 if explicit else 0, 0)
    if not kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, ctypes.byref(state),
                                         ctypes.sizeof(state)):
        raise ctypes.WinError(ctypes.get_last_error())


def batches(seq, record, steps, repeat, all_batches, qos=False, variants=None, warmup=True):
    stages = []
    for step in steps:
        start = time.perf_counter()
        stage, archived = stage_for(seq, record, step)
        batches = archived["batches"] if all_batches else archived["batches"][:1]
        items, seen = [], set()
        for batch in batches:
            pending = []
            for p in batch["proposals"]:
                key = p["key"]
                if key in archived["evals"] and key not in seen:
                    seen.add(key)
                    pending.append({"key": key, "family": archived["family"], "params": p["params"]})
            items.append(pending)
        stages.append((step, stage, items, archived))
        emit(kind="prepare", step=step, wall_s=time.perf_counter() - start,
             columns=stage.kx, batches=len(items), candidates=sum(map(len, items)))
    variants = variants or [(12, 6, False), (12, 8, False), (16, 8, False), (20, 8, False)]
    if qos:
        variants = [(12, 6, False), (12, 6, True)]
    for repetition in range(-1 if warmup else 0, repeat):
        order = variants[repetition % len(variants):] + variants[:repetition % len(variants)]
        for workers, inflight, explicit in order:
            if qos:
                power_policy(explicit)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for step, stage, batches, archived in stages:
                    evaluator = select5.Evaluator(stage, seq.dev.cols, pool, workers)
                    evaluator.inflight = inflight

                    def action():
                        results = {}
                        sampler = None
                        if all_batches:
                            opt = seq.cfg["flow"]["optimizer"]
                            tcfg = dict(seq.gcfg)
                            tcfg["optimizers"] = dict(tcfg["optimizers"], shared_start=int(opt["n_startup"]),
                                                      tpe=dict(tcfg["optimizers"]["tpe"],
                                                               n_startup=int(opt["n_startup"]), batch=int(opt["batch"])))
                            sampler = opt4.make("tpe", archived["family"], tcfg, archived["seed"])
                        for index, items in enumerate(batches):
                            if sampler is not None:
                                saved_batch = archived["batches"][index]
                                proposals = sampler.propose()
                                for actual, saved in zip(proposals, saved_batch["proposals"], strict=True):
                                    if {k: actual[k] for k in saved} != saved:
                                        raise ValueError(f"Changed TPE proposal: {step}/{index}")
                            result = evaluator.run(items)
                            if len(result["records"]) != len(items):
                                raise ValueError("Missing candidate results")
                            compare(result["records"], archived["evals"], step)
                            results.update(result["records"])
                            if sampler is not None:
                                values = [None if p["reject"] else results.get(p["key"], {}).get("score")
                                          for p in proposals]
                                if saved_batch["status"] == "TOLD":
                                    if values != saved_batch["values"]:
                                        raise ValueError(f"Changed TPE feedback: {step}/{index}")
                                    sampler.tell(proposals, values)
                                elif saved_batch["status"] != "CLOSED_BUDGET" or index != len(batches) - 1:
                                    raise ValueError(f"Unexpected archived batch state: {step}/{index}")
                        if all_batches:
                            if set(results) != set(archived["evals"]):
                                raise ValueError(f"Changed evaluated candidate set: {step}")
                            got = {"evals": {k: dict(v, order=archived["evals"][k]["order"],
                                                    params=archived["evals"][k]["params"])
                                             for k, v in results.items()}}
                            if select5.decide(got) != archived["decision"]:
                                raise ValueError(f"Different accepted configuration: {step}")
                        return results

                    results, stats = measure(action)
                    emit(kind="batch", trial=seq.sid, step=step, workers=workers, inflight=inflight,
                         repeat=repetition, candidates=len(results), exact=True, explicit_qos=explicit, **stats)


def f0(seq, record, step, repeat):
    reference = None
    for repetition in range(-1, repeat):
        counts = [1, 2, 4, 8, 12]
        order = counts[repetition % len(counts):] + counts[:repetition % len(counts)]
        for threads in order:
            pair, stats = measure(lambda: stage_for(seq, record, step, threads))
            stage, _ = pair
            arrays = [[fd[k] for k in ("F0_tr", "F0_v", "Kx_tr", "Kx_v")] for fd in stage.folds]
            if reference is None:
                reference = arrays
            elif any(a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes()
                     for aa, bb in zip(reference, arrays) for a, b in zip(aa, bb)):
                raise ValueError("F0 arrays changed with thread count")
            emit(kind="f0", step=step, threads=threads, repeat=repetition, exact=True,
                 f0_s=stage.timing["f0_s"], **stats)


def accepted_blocks(seq, record):
    """Check actual float bits, including NaNs, against the stored Student feature blocks."""
    import hashlib
    from trilevel_v1.featgen import gen3

    references = {}
    for item in record["accepted"]:
        expected = np.ascontiguousarray(seq.store.get(item["family"], item["params"], seq.dev.cols))
        references[(item["family"], item["key"])] = (expected.dtype.str, expected.shape,
                                                   hashlib.sha256(expected.tobytes()).hexdigest())
    for concurrent in (6, 8):
        def action():
            def generate(item):
                z = np.ascontiguousarray(gen3.make(item["family"], item["params"]).run(seq.dev.cols),
                                         dtype=np.float64)
                digest = (z.dtype.str, z.shape, hashlib.sha256(z.tobytes()).hexdigest())
                if digest != references[(item["family"], item["key"])]:
                    raise ValueError(f"Accepted feature bytes changed: {item['family']}/{item['key']}")
                return {"family": item["family"], "key": item["key"], "columns": z.shape[1],
                        "sha256": digest[-1]}

            with ThreadPoolExecutor(max_workers=concurrent) as pool:
                return list(pool.map(generate, record["accepted"]))
        results, stats = measure(action)
        emit(kind="accepted_blocks", concurrent=concurrent, exact_bits=True, blocks=results, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["batches", "f0", "accepted"])
    parser.add_argument("--trial", default="t83")
    parser.add_argument("--steps", nargs="+", default=["g1_RP", "g1_VP", "g2_MACD", "g2_KC", "g2_STOCH", "g2_MA"])
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--all-batches", action="store_true")
    parser.add_argument("--qos", action="store_true", help="compare Windows automatic and explicit high QoS")
    parser.add_argument("--variants", nargs="+", help="worker:inflight pairs; does not change proposal batches")
    parser.add_argument("--no-warmup", action="store_true", help="for long replays after a separate warmup")
    args = parser.parse_args()
    emit(kind="environment", numba=numba.__version__, numpy=np.__version__, cpu_count=os.cpu_count(),
         numba_threads=numba.get_num_threads(), mode=args.mode, trial=args.trial)
    seq, record = setup(args.trial)
    if args.mode == "batches":
        variants = [(*map(int, v.split(":")), False) for v in args.variants] if args.variants else None
        batches(seq, record, args.steps, args.repeat, args.all_batches, args.qos, variants, not args.no_warmup)
    elif args.mode == "f0":
        f0(seq, record, args.steps[-1], args.repeat)
    else:
        accepted_blocks(seq, record)


if __name__ == "__main__":
    main()
