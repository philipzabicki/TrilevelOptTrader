"""Replay archived family budgets. Only the family leaders are rescored on a new sample."""
import argparse
import copy
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil

from trilevel_v1.featgen.budget_replay import allocate, distinct_top


def load_records(folder, families):
    from trilevel_v1.extopt import common as C
    records = {}
    for family in families:
        study = C.jread(folder / "studies" / f"{family}.json")
        rows = []
        for key, e in sorted(study["evals"].items(), key=lambda p: p[1]["order"]):
            if e["score"] is None:
                continue
            batch = study["batches"][e["batch"]]
            mode = next(p["mode"] for p in batch["proposals"] if p["key"] == key)
            rows.append(dict(family=family, params=e["params"], key=key, score=e["score"], mode=mode))
        if len(rows) != study["budget"]:
            raise ValueError(f"{family}: incomplete archive")
        records[family] = rows
    return records


def plan(records, selected, families, total, pilot, batch, top):
    caps = [len(records[f]) for f in families]
    histories = [[r["score"] for r in records[f]] for f in families]
    results = {}
    for policy in ("time", "equal", "level", "progress", "rolling"):
        counts = allocate(policy, total, caps, histories, pilot, batch, top)
        if sum(counts) != total or any(c > limit or c < top for c, limit in zip(counts, caps, strict=True)):
            raise ValueError(f"{policy}: unsupported budget {counts} in {caps}")
        leaders, overlap = {}, 0
        for f, n in zip(families, counts, strict=True):
            best = distinct_top(records[f][:n], top)
            leaders[f] = best[0]
            overlap += len(set(best) & selected)
        results[policy] = dict(counts=counts, leaders=leaders, retained=overlap)
    return results


def run(ctx, name, folder, seed, args, pool, out, rich):
    from bench_selector_sampling import sampled_teacher
    from trilevel_v1.extopt import common as C, meta6 as B
    from trilevel_v1.featgen import metric5, shared_codes
    started = time.perf_counter()
    saved = C.jread(folder / "rounds.json")
    records = load_records(folder, ctx.order)
    selected = {c["key"] for c in saved["accepted"]}
    top = B.selector_settings()["top_k"]
    summary = {}
    for f, rows in records.items():
        if distinct_top(rows, top) != [x["key"] for x in saved["phase1"][f]["top"]]:
            raise ValueError(f"unmatched source {name} {f}")
        picked = [i+1 for i, row in enumerate(rows) if row["key"] in selected]
        summary[f] = dict(n=len(rows), tpe=sum(r["mode"] == "tpe" for r in rows),
                          accepted=picked, leader=1+int(np.argmax([r["score"] for r in rows])))
    families = [f for f in ctx.order if len(records[f]) >= args.per_family + 2*args.batch]
    if len(families) != (9 if rich else 7):
        raise ValueError("unexpected archive depths")
    policies = plan(records, selected, families, len(families)*args.per_family, args.pilot, args.batch, top)
    wanted = {k for policy in policies.values() for k in policy["leaders"].values()}
    items = [r for f in families for r in records[f] if r["key"] in wanted]
    if len(items) != len(wanted):
        raise ValueError("unmatched leaders")
    dev = ctx.selection_dev()
    teacher = sampled_teacher(ctx, dev, "spread_full", args.check)
    spec = ctx.v5(B.selector_settings(), seed)
    stage = metric5.Stage(teacher, dev.base_x, list(dev.base_names), spec, pool=pool, log=lambda *a: None)
    stages = {}
    for fam in families:
        st = copy.copy(stage)
        st.set_shifts(dict(base_seed=seed, generation=1, generator=fam))
        stages[fam] = st
    batch = shared_codes.SharedCodes(stage, dev.cols, items, pool, optimized=True)
    scores = batch.score(stages, pool)
    if not np.all(np.isfinite(scores)):
        raise ValueError("invalid score")
    checks = dict(zip([r["key"] for r in items], scores, strict=True))
    for policy in policies.values():
        policy["check"] = [checks[k] for k in policy["leaders"].values()]
    result = dict(name=name, teacher=ctx.tid, seed=seed, families=families, policies=policies,
                  available=sum(len(summary[f]["accepted"]) for f in families), summary=summary,
                  seconds=time.perf_counter()-started, peak_rss=psutil.Process().memory_info().peak_wset)
    C.jwrite(result, out / f"{name}_{seed}.json")
    print(name, seed, len(wanted), round(result["seconds"], 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--rich", required=True)
    parser.add_argument("--output", required=True)
    for field in ("pilot", "batch", "per_family", "seed", "check", "workers"):
        parser.add_argument("--"+field.replace("_", "-"), required=True, type=int)
    args = parser.parse_args()
    if Path(args.output).name != args.output or args.output == "..":
        parser.error("expected a fresh directory name")
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = args.config
    from trilevel_v1.extopt import common as C, meta6 as B, meta_ladder as ML, run as R
    ML.configure()
    from trilevel_v1.extopt import market5, meta5 as M, teacher as T
    C.high_qos()
    cfg = B.config()
    out = C.ROOT / ".cache/selector_replay" / args.output
    out.mkdir(exist_ok=False)
    C.jwrite(vars(args), out / "config.json")
    rich = C.jread(C.ROOT / args.rich)
    if B.oracle_hash() == B.own()["oracle_code_hash"]:
        # Study-compatible bytes already present. No need to rewrite any project file.
        B.require_plan(cfg)
    else:
        with C.coordinator_lock(cfg), B.fee_crlf():
            B.require_plan(cfg)
    grid, data = market5.Grid(), M.ExtDev5(cfg)
    trials = R.load_ledger(cfg)["trials"]
    cases = [(t, args.seed, False) for t in trials if t["origin"] == "random"]
    base = C.ROOT / "data/results/trilevel" / rich["name"] / "runs"
    cases.extend((next(t for t in trials if t["name"] == rich["trial"]), s, True) for s in rich["seeds"])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for t, seed, extra in cases:
            tid = t["teacher_id"]
            lab = T.load_labels(cfg, tid, M.SLOT)
            if not lab or lab["manifest"]["key"] != B.prepared(cfg, tid)["labels_key"]:
                raise ValueError("label mismatch")
            ctx = B.SelectionContext(cfg, grid, data, tid, lab["q"], lab["manifest"]["key"],
                                     args.workers, M.generator_config(cfg))
            root = base / tid / f"s{seed}" if extra else B.seed_dir(cfg, tid, seed)
            run(ctx, t["name"], root / "selection", seed, args, pool, out, extra)


if __name__ == "__main__":
    main()
