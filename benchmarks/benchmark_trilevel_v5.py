"""Replay archived v5 inputs to measure BASE+ assembly and candidate worker counts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import json
from threading import Event, Thread
from time import perf_counter

import psutil

from profile_trilevel_trials import RUN_V3, read
from trilevel_v1.extopt import features as F, meta, teacher as T
from trilevel_v1.featgen import metric5, select5


class ArchivedStore(select5.FeatureStore5):
    def get(self, family, params, cols):
        if not self.path(family, params).is_file():
            raise FileNotFoundError(self.path(family, params))
        return super().get(family, params, cols)


def setup(trial):
    trial = next(t for t in read(RUN_V3 / "trials.json")["trials"] if t["name"] == trial)
    outer = read(RUN_V3 / "plan.json")["fixed"]["selection_horizon"]
    tid, k = trial["teacher_id"], outer["fold"]
    path = RUN_V3 / "teachers" / tid / f"fold{k}/features"
    cfg = meta.config()
    cfg["run"]["run_label"] = RUN_V3.name
    record = read(path / "sequence.json")
    if record["status"] != "COMPLETE":
        raise ValueError("Expected a completed archived sequence")
    budgets = record["identity"]["budget"]
    lab = T.load_labels(cfg, tid, k)
    dev = F.ExtDev(cfg).prefix(len(lab["q"]), outer["train"][1])
    teacher = F.fold_teacher(cfg, dev, tid, k, lab["q"], lab["manifest"]["key_fields"]["warm"],
                             lab["manifest"]["key"])
    c5 = F.v5_config(cfg)
    c5["flow"]["budget_extopt"] = budgets
    c5["output"]["cache"] = c5["output"]["features"]  # Construct Sequence; Stage below has no disk cache.
    seq = select5.Sequence(tid, dev, c5, path, 12, budgets, teacher=teacher)
    seq.store = ArchivedStore(seq.store.root, dev.data_key)
    return seq, record


def emit(**data):
    print(json.dumps(data), flush=True)


def measure(action):
    proc = psutil.Process()
    peak = [proc.memory_info().rss]
    start_rss = peak[0]
    done = Event()

    def sample():
        while not done.wait(0.025):
            peak[0] = max(peak[0], proc.memory_info().rss)

    thread = Thread(target=sample)
    thread.start()
    start = perf_counter()
    try:
        result = action()
        wall_s = perf_counter() - start
    finally:
        done.set()
        thread.join()
    return result, dict(wall_s=wall_s, start_rss_gib=start_rss / 2**30, peak_rss_gib=peak[0] / 2**30)


def traversal(seq, record, use_blocks):
    accepted = record["accepted"]
    selected = read(seq.out / "selected_features.json")
    targets = [(s["x_columns_before"], s["base_plus_hash_before"]) for s in record["steps"]]
    targets.append((selected["n_columns"], selected["final_base_plus_hash"]))
    if use_blocks:
        seq = copy(seq)  # Each repetition starts with an empty in-process cache.
    names = list(seq.dev.base_names)
    n_accepted = 0
    last_width = None
    for index, (width, fingerprint) in enumerate(targets):
        while len(names) < width:
            item = accepted[n_accepted]
            names.extend(item["columns"])
            n_accepted += 1
        if use_blocks:
            blocks = seq.base_plus(accepted[:n_accepted])
            if blocks.names != names:
                raise ValueError("Column names differ")
            hashes = blocks.hashes
        else:
            x, actual_names = seq._x(accepted[:n_accepted])
            if actual_names != names:
                raise ValueError("Column names differ")
            if width != last_width or index == len(targets) - 1:
                hashes = [metric5.col_hash(x[:, j]) for j in range(x.shape[1])]
            del x
        if len(names) != width or metric5.sha([names, hashes]) != fingerprint:
            raise ValueError(f"BASE+ differs at width {width}")
        last_width = width


def assembly(seq, record, repeat, variant):
    for i in range(-1, repeat):
        for use_blocks in ((False, True) if i % 2 else (True, False)):
            name = "blocks" if use_blocks else "baseline"
            if variant != "both" and variant != name:
                continue
            _, stats = measure(lambda: traversal(seq, record, use_blocks))
            emit(benchmark="assembly", variant=name, repeat=i, **stats)


def workers(seq, record, steps, counts, repeat):
    stages = []
    for step in steps:
        archived = read(seq.out / f"studies/{step}.json")
        prefix = [a for a in record["accepted"] if (a["generation"], seq.cfg["flow"]["order"].index(a["family"])) <
                  (archived["identity"]["generation"], seq.cfg["flow"]["order"].index(archived["family"]))]
        x = seq.base_plus(prefix)
        with ThreadPoolExecutor(max_workers=12) as pool:
            stage = metric5.Stage(seq.teacher, x, x.names, seq.cfg, x_hashes=list(x.hashes), pool=pool, log=lambda _: None)
        del x
        stage.set_shifts(archived["shift_material"])
        if (stage.bp_hash, stage.key, stage.scope) != (archived["base_plus_hash"], archived["metric_key"], archived["scope"]):
            raise ValueError(f"Stage identity differs for {step}")
        batch = archived["batches"][0]
        items = [{"key": p["key"], "family": archived["family"], "params": p["params"]}
                 for p in batch["proposals"] if p["key"] in archived["evals"]]
        stages.append((step, stage, items, archived["evals"]))
    for i in range(-1, repeat):
        order = counts[i % len(counts):] + counts[:i % len(counts)]
        for n in order:
            with ThreadPoolExecutor(max_workers=n) as pool:
                for name, stage, items, expected in stages:
                    evaluator = select5.Evaluator(stage, seq.dev.cols, pool, n)
                    result, stats = measure(lambda: evaluator.run(items))
                    if len(result["records"]) != len(items):
                        raise ValueError(f"Incomplete batch for {name}")
                    for key, row in result["records"].items():
                        if any(row.get(k) != expected[key][k] for k in ("status", "L", "L_control", "s", "score")):
                            raise ValueError(f"Archived score differs for {name}/{key}: {row}")
                    emit(benchmark="workers", step=name, batch_size=len(items), workers=n, repeat=i, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("assembly", "workers"))
    parser.add_argument("--trial", default="t57")
    parser.add_argument("--steps", nargs="+", default=["g1_STOCH", "g1_MACD", "g1_KC"])
    parser.add_argument("--counts", nargs="+", type=int, default=[8, 12, 16])
    parser.add_argument("--variant", choices=("both", "baseline", "blocks"), default="both")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    seq, record = setup(args.trial)
    emit(trial=args.trial, teacher=seq.sid, rows=seq.dev.n, stages=len(record["steps"]))
    if args.mode == "assembly":
        assembly(seq, record, args.repeat, args.variant)
    else:
        workers(seq, record, args.steps, args.counts, args.repeat)


if __name__ == "__main__":
    main()
