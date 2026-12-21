"""CPU ablation for diverse Phase-1 pool selection on archived `search.json` histories.

Without running any new TPE searches, re-selects top-8 per family from the archived
1024-evaluation `search.json` of `stage1_selector_pairs_1/new` under two rules:
  - d1_diverse_mult: parameter-space diverse top-8 (`q(c) * min_dist(c, chosen)`, alpha=1.0)
  - d2_rand_start:   top-8 from the 32 random `shared_start` evaluations only (zero TPE)
Then runs the identical full-pool Phase 2 (24 576 scattered train / 4096 scattered val)
and independent full-validation probe (seed 46) as `bench_stage1_selector_ablation.py`.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scripts import bench_stage1_selector_ablation as ab


def build_pools_from_search(search_rec: dict, order: list[str], domains: dict, limit: int = 8) -> dict[str, list[dict]]:
    from trilevel_v1.featgen import pool_diversity as pd

    d1_items, d2_items = [], []
    d1_div, d2_div = {}, {}
    for fam in order:
        evals = search_rec["evaluations"][fam]
        top_d1 = pd.diverse_top(fam, evals, domains, limit=limit, alpha=1.0)
        top_d2 = pd.random_start_top(evals, limit=limit)
        d1_items.extend(top_d1)
        d2_items.extend(top_d2)
        for lbl, grp, store in (("d1", top_d1, d1_div), ("d2", top_d2, d2_div)):
            dm = pd.pairwise_distance(fam, grp, domains)
            tri = dm[np.triu_indices(len(grp), 1)] if len(grp) > 1 else np.zeros(1)
            store[fam] = dict(count=len(grp), mean_dist=float(tri.mean()), min_dist=float(tri.min()),
                              tpe_share=float(sum(1 for r in grp if r.get("mode") != "shared_start") / max(1, len(grp))))
    for items in (d1_items, d2_items):
        keys = [c["key"] for c in items]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate key in re-selected pool")
    return dict(d1_diverse_mult=d1_items, d2_rand_start=d2_items,
                diversity=dict(d1_diverse_mult=d1_div, d2_rand_start=d2_div))


def run_trial(trial_name: str, seeds: list[int], plan: dict, exp: dict, cfg: dict, grid, data, ids: dict,
              workers: int, out_dir: Path, ref_ab_dir: Path, probe_seed: int):
    from scripts.bench_selector_sampling import sampled_teacher
    from trilevel_v1.extopt import common as C, meta5 as M, meta6 as B, teacher as T
    from trilevel_v1.featgen import adaptive_rounds as ar, metric5, select5

    run_dir = ROOT / "data/results/trilevel" / exp["name"]
    tid = ids[trial_name]
    lab = T.load_labels(cfg, tid, M.SLOT)
    if not lab or lab["manifest"]["key"] != B.prepared(cfg, tid)["labels_key"]:
        raise ValueError(f"{trial_name}: label mismatch")
    gc = M.generator_config(cfg)
    domains = gc["domains"]["families"]
    ctx = B.SelectionContext(cfg, grid, data, tid, lab["q"], lab["manifest"]["key"], workers, gc)
    dev = ctx.selection_dev()
    sel = B.selector_settings()
    threshold = float(exp["threshold"])
    order = list(ctx.order)

    # Load archived search.json + prior ablation reference for bit-identity cross-checks
    pools_by_seed = {}
    ref_by_seed = {}
    for seed in seeds:
        new_dir = run_dir / "new" / trial_name / f"s{seed}"
        search_rec = C.jread(new_dir / "selection/search.json")
        if not search_rec:
            raise FileNotFoundError(f"missing search.json in {new_dir}")
        pools_by_seed[seed] = build_pools_from_search(search_rec, order, domains, limit=int(exp["top"]))
        ref_by_seed[seed] = C.jread(ref_ab_dir / f"{trial_name}_s{seed}.json")

    matrices: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        t_p = time.perf_counter()
        probe_spec = ctx.v5(sel, probe_seed)
        probe_teacher = sampled_teacher(ctx, dev, "spread_full", probe_seed)
        bp0 = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
        probe_stage0 = metric5.Stage(probe_teacher, bp0, bp0.names, probe_spec,
                                     pool=pool, x_hashes=list(bp0.hashes), log=lambda *a: None)
        probe_stage0.set_shifts(dict(base_seed=probe_seed, generation=1, generator="pool_check"))
        base_probe_ce = float(probe_stage0.L_control / probe_stage0.n_eval)

        # Bit-identity verification against prior ablation's base_mean_ce_control
        ref0 = ref_by_seed[seeds[0]]
        if ref0 and ref0.get("probe"):
            diff = abs(base_probe_ce - float(ref0["probe"]["base_mean_ce_control"]))
            if diff > 1e-12:
                raise ValueError(f"{trial_name}: probe base CE mismatch {diff}")

        union_map = {}
        for seed in seeds:
            for k_var in ("d1_diverse_mult", "d2_rand_start"):
                for c in pools_by_seed[seed][k_var]:
                    union_map.setdefault(c["key"], c)
        union_items = list(union_map.values())
        pc_probe, enc_s = ab.encode_pool(probe_stage0, dev, union_items, pool, workers)
        probe_pool_scores = {k: float(v) for k, v in pc_probe.score(probe_stage0, list(union_map)).items()}
        del pc_probe
        print(f"[{trial_name}] probe(s{probe_seed}, spread_full) base CE={base_probe_ce:.6f}, "
              f"scored {len(union_items)} unique items in {time.perf_counter()-t_p:.1f}s (enc {enc_s:.1f}s)", flush=True)

        for seed in seeds:
            out_path = out_dir / f"{trial_name}_s{seed}.json"
            if out_path.exists():
                print(f"[{trial_name} s{seed}] already exists, skipping", flush=True)
                continue
            t_pair = time.perf_counter()
            spec = ctx.v5(sel, seed)
            large = ar.sample(ctx, dev, seed, exp["train_large"], exp["validation"])
            first = metric5.Stage(large, bp0, bp0.names, spec, pool=pool, x_hashes=list(bp0.hashes), log=lambda *a: None)
            base_large_ce = float(first.L_control / first.n_eval)

            ref = ref_by_seed[seed]
            if ref:
                diff = abs(base_large_ce - float(ref["base_large_mean_ce_control"]))
                if diff > 1e-12:
                    raise ValueError(f"{trial_name} s{seed}: large base CE mismatch {diff}")

            p_seed = pools_by_seed[seed]
            d1_items = p_seed["d1_diverse_mult"]
            d2_items = p_seed["d2_rand_start"]

            # Deduplicate encoding across d1 and d2 on `first`
            seed_union = {}
            for c in d1_items + d2_items:
                seed_union.setdefault(c["key"], c)
            pc_all, enc_seed_s = ab.encode_pool(first, dev, list(seed_union.values()), pool, workers)

            d1_res = ab.run_full_pool_rounds(large, first, dev, spec, pool, d1_items, pc_all, seed, threshold, matrices)
            d2_res = ab.run_full_pool_rounds(large, first, dev, spec, pool, d2_items, pc_all, seed, threshold, matrices)
            del pc_all

            # Evaluate both final BASE+ sets on independent probe (seed 46)
            p_d1 = ab.evaluate_final_bp_probe(probe_teacher, dev, probe_spec, pool, d1_res["accepted"], matrices)
            p_d2 = ab.evaluate_final_bp_probe(probe_teacher, dev, probe_spec, pool, d2_res["accepted"], matrices)

            def summarize_pool(items_list):
                by_fam = {}
                for c in items_list:
                    by_fam.setdefault(c["family"], []).append(probe_pool_scores[c["key"]])
                all_sc = [probe_pool_scores[c["key"]] for c in items_list]
                return dict(
                    max_score=float(max(all_sc)),
                    top5_mean=float(np.mean(sorted(all_sc, reverse=True)[:5])),
                    top10_mean=float(np.mean(sorted(all_sc, reverse=True)[:10])),
                    n_above_thr=int(sum(1 for x in all_sc if x > threshold)),
                    family_max={f: float(max(v)) for f, v in by_fam.items()},
                    family_mean={f: float(np.mean(v)) for f, v in by_fam.items()},
                    scores={c["key"]: float(probe_pool_scores[c["key"]]) for c in items_list},
                )

            d1_keys = [a["key"] for a in d1_res["accepted"]]
            exp2_keys = [a["key"] for a in ref["exp2_new_full"]["accepted"]] if ref else []
            record = dict(
                trial=trial_name,
                teacher_id=tid,
                seed=seed,
                base_large_mean_ce_control=base_large_ce,
                encode_s=enc_seed_s,
                pool_diversity=p_seed["diversity"],
                d1_diverse_mult=d1_res,
                d2_rand_start=d2_res,
                d1_same_as_exp2=(d1_keys == exp2_keys),
                probe=dict(
                    probe_seed=probe_seed,
                    base_mean_ce_control=base_probe_ce,
                    pool_d1=summarize_pool(d1_items),
                    pool_d2=summarize_pool(d2_items),
                    final_bp=dict(d1_diverse_mult=p_d1, d2_rand_start=p_d2),
                ),
                elapsed_s=time.perf_counter() - t_pair,
                peak_rss=psutil.Process().memory_info().peak_wset,
            )
            C.jwrite(record, out_path)
            ref_e2_ce = ref["probe"]["final_bp"]["exp2_new_full"]["mean_ce_control"] if ref else float("nan")
            ref_e3_ce = ref["probe"]["final_bp"]["exp3_old_pool"]["mean_ce_control"] if ref else float("nan")
            print(
                f"[{trial_name} s{seed}] DONE in {record['elapsed_s']:.1f}s | "
                f"sets d1={len(d1_res['accepted'])}({d1_res['columns']}c) d2={len(d2_res['accepted'])}({d2_res['columns']}c) | "
                f"probeCE base={base_probe_ce:.5f} e2={ref_e2_ce:.5f} e3={ref_e3_ce:.5f} "
                f"d1={p_d1['mean_ce_control']:.5f} d2={p_d2['mean_ce_control']:.5f}",
                flush=True,
            )
    matrices.clear()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="stage1_diverse_pool_1")
    p.add_argument("--ref-ablation", default="stage1_ablation_1")
    p.add_argument("--trials", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--workers", type=int, default=9)
    p.add_argument("--probe-seed", type=int, default=46)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    if Path(args.output).name != args.output or args.output == "..":
        p.error("expected a plain folder name for --output")

    from trilevel_v1.extopt import common as C
    plan_path = ROOT / "data/results/trilevel/stage1_selector_pairs_1/plan.json"
    plan = C.jread(plan_path)
    exp = plan["experiment"]
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = exp["source"]

    from trilevel_v1.extopt import market5, meta5 as M, meta6 as B, meta_ladder as ML, run as R
    ML.configure()
    C.high_qos()
    B.keep_awake()
    cfg = B.config()

    out_dir = ROOT / ".cache/selector_replay" / args.output
    out_dir.mkdir(parents=True, exist_ok=args.resume)
    meta_name = f"meta_{os.getpid()}.json" if (args.resume and (out_dir / "meta.json").exists()) else "meta.json"
    C.jwrite(dict(args=vars(args), started=C.now(), plan=C.rel(plan_path)), out_dir / meta_name)

    with C.file_lock(out_dir / "plan_check.lock", wait=True):
        if B.oracle_hash() == B.own()["oracle_code_hash"]:
            B.require_plan(cfg)
        else:
            with C.coordinator_lock(cfg), B.fee_crlf():
                B.require_plan(cfg)

    ref_ab_dir = ROOT / ".cache/selector_replay" / args.ref_ablation
    grid, data = market5.Grid(), M.ExtDev5(cfg)
    ids = {t["name"]: t["teacher_id"] for t in R.load_ledger(cfg)["trials"]}
    trials = args.trials or list(exp["trials"])
    seeds = args.seeds or list(exp["seeds"])

    t0 = time.perf_counter()
    for trial_name in trials:
        run_trial(trial_name, seeds, plan, exp, cfg, grid, data, ids,
                  args.workers, out_dir, ref_ab_dir, args.probe_seed)
    print(f"ALL DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
