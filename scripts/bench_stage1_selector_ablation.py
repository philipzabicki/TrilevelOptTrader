"""CPU ablations for stage1_selector_pairs_1 (Experiments 1, 2, 3 + independent pool/final-set check).

Without running any new TPE generator searches, reuses the archived Phase 1 pools and
Phase 2 histories from `stage1_selector_pairs_1` and `trilevel_meta_v8` to isolate:
  1. Missed candidates at the stopping round of `new` (two-stage 16-finalist cutoff).
  2. Full-pool Phase 2 on `new` Phase 1 pools (24 576 scattered train / 4096 scattered val).
  3. Full-pool Phase 2 on `old` Phase 1 pools (identical Phase 2 to #2).
  4. Independent full-validation (seed 46) probe of both Phase 1 pools and all four final BASE+ sets.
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


def pool_items(saved_rounds: dict, order: list[str]) -> list[dict]:
    """Flatten saved phase-1 top configurations in canonical family order without duplicates."""
    items = [c for fam in order for c in saved_rounds["phase1"][fam]["top"]]
    keys = [c["key"] for c in items]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate candidate key in saved phase1 pool")
    return items


def build_bp(dev, accepted: list[dict], matrices: dict | None = None):
    """Build BasePlusColumns from BASE25 plus an ordered list of accepted feature blocks."""
    from trilevel_v1.featgen import gen3, profile_batch, select5

    bp = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
    for item in accepted:
        cols = list(item["columns"]) if "columns" in item else gen3.column_names(item["family"], item["params"])
        if matrices is not None and item["key"] in matrices:
            z = matrices[item["key"]]
        else:
            z = np.ascontiguousarray(profile_batch.make(item["family"], item["params"]).run(dev.cols), dtype=np.float64)
            if matrices is not None:
                matrices[item["key"]] = z
        bp.append(z, cols)
    return bp


def encode_pool(stage, dev, items: list[dict], pool: ThreadPoolExecutor, workers: int):
    """Precompute uint8 fold codes once using the optimized SharedCodes path."""
    from trilevel_v1.featgen import rounds6, shared_codes

    t0 = time.perf_counter()
    sc = shared_codes.SharedCodes(stage, dev.cols, items, pool, optimized=True)
    pc = rounds6.PoolCodes(stage, dev.cols, pool, workers)
    pc.codes = dict(zip((c["key"] for c in items), sc.codes, strict=True))
    return pc, time.perf_counter() - t0


def audit_stopping_round(large, dev, spec, pool, pc_new, new_rounds: dict, seed: int, threshold: float,
                         matrices: dict) -> dict:
    """Experiment 1: score ALL remaining candidates on `large` at the exact stopping round of `new`."""
    from trilevel_v1.featgen import adaptive_rounds as ar, metric5

    last = new_rounds["rounds"][-1]
    r_stop = int(last["round"])
    accepted = new_rounds["accepted"]
    if r_stop != len(accepted) + 1:
        raise ValueError(f"unexpected stop round {r_stop} for {len(accepted)} accepted sets")
    t0 = time.perf_counter()
    bp = build_bp(dev, accepted, matrices)
    if bp.shape[1] != int(last["context_columns"]):
        raise ValueError(f"context column mismatch at stop round: {bp.shape[1]} != {last['context_columns']}")
    st = metric5.Stage(large, bp, bp.names, spec, pool=pool, x_hashes=list(bp.hashes), log=lambda *a: None)
    st.set_shifts(dict(base_seed=seed, generation=1, generator=f"round{r_stop}"))

    accepted_keys = {a["key"] for a in accepted}
    remaining = [k for k in pc_new.codes if k not in accepted_keys]
    if last["initial"] is not None and set(remaining) != set(last["initial"]):
        raise ValueError("remaining keys do not match archived initial keys")
    all_scores = pc_new.score(st, remaining)

    # Bit-exact verification against archived finalist scores
    max_abs_diff = 0.0
    for k, archived_val in last["scores"].items():
        diff = abs(float(all_scores[k]) - float(archived_val))
        max_abs_diff = max(max_abs_diff, diff)
        if diff > 1e-12:
            raise ValueError(f"stop-round finalist mismatch for {k}: {all_scores[k]} vs {archived_val}")

    finalist_keys = set(last["scores"])
    missed_keys = [k for k in remaining if k not in finalist_keys]
    ranked_all = ar.rank(all_scores)
    best_all_key = ranked_all[0] if ranked_all else None
    missed_scores = {k: all_scores[k] for k in missed_keys}
    ranked_missed = ar.rank(missed_scores) if missed_scores else []
    best_missed_key = ranked_missed[0] if ranked_missed else None

    init_rank_map = {}
    if last["initial"] is not None:
        init_rank_map = {k: i + 1 for i, k in enumerate(ar.rank(last["initial"]))}

    return dict(
        round=r_stop,
        context_columns=int(st.kx),
        mean_ce_control=float(st.L_control / st.n_eval),
        n_remaining=len(remaining),
        n_finalists=len(finalist_keys),
        n_missed=len(missed_keys),
        max_finalist_abs_diff=float(max_abs_diff),
        best_finalist_key=last["best"],
        best_finalist_score=float(last["best_score"]),
        best_all_key=best_all_key,
        best_all_score=float(all_scores[best_all_key]) if best_all_key is not None else None,
        best_all_in_finalists=(best_all_key in finalist_keys) if best_all_key is not None else None,
        best_missed_key=best_missed_key,
        best_missed_score=float(all_scores[best_missed_key]) if best_missed_key is not None else None,
        best_missed_initial_rank=init_rank_map.get(best_missed_key),
        best_missed_initial_score=float(last["initial"][best_missed_key]) if (last["initial"] and best_missed_key) else None,
        n_missed_above_threshold=sum(1 for v in missed_scores.values() if v > threshold),
        missed_above_threshold=[
            dict(key=k, large_score=float(all_scores[k]),
                 initial_rank=init_rank_map.get(k),
                 initial_score=float(last["initial"][k]) if last["initial"] else None)
            for k in ranked_missed if all_scores[k] > threshold
        ],
        all_scores={k: float(v) for k, v in all_scores.items()},
        wall_s=time.perf_counter() - t0,
    )


def run_full_pool_rounds(large, first_stage, dev, spec, pool, items: list[dict], pc, seed: int, threshold: float,
                         matrices: dict, verify_r1_scores: dict | None = None) -> dict:
    """Run full-pool Phase 2 rounds on `large` (no small stage, no 16-finalist cutoff)."""
    from trilevel_v1.featgen import adaptive_rounds as ar, gen3, metric5, profile_batch, select5

    t_all = time.perf_counter()
    candidates = {c["key"]: dict(c) for c in items}
    bp = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
    rounds, accepted = [], []
    r1_max_abs_diff = None
    while candidates:
        r = len(rounds) + 1
        t0 = time.perf_counter()
        st = first_stage if r == 1 else metric5.Stage(
            large, bp, bp.names, spec, pool=pool, x_hashes=list(bp.hashes), log=lambda *a: None)
        st.set_shifts(dict(base_seed=seed, generation=1, generator=f"round{r}"))
        keys = list(candidates)
        scores = pc.score(st, keys)
        if r == 1 and verify_r1_scores is not None:
            if set(scores) != set(verify_r1_scores):
                raise ValueError("Round 1 candidate keys mismatch")
            r1_max_abs_diff = max(abs(float(scores[k]) - float(verify_r1_scores[k])) for k in scores)
            if r1_max_abs_diff > 1e-12:
                raise ValueError(f"Round 1 bit-identity check failed: max diff {r1_max_abs_diff}")
        best = ar.rank(scores)[0]
        item = candidates.pop(best)
        rounds.append(dict(
            round=r,
            context_columns=int(st.kx),
            mean_ce_control=float(st.L_control / st.n_eval),
            scores={k: float(v) for k, v in scores.items()},
            best=best,
            best_family=item["family"],
            best_score=float(scores[best]),
            wall_s=time.perf_counter() - t0,
        ))
        if scores[best] <= threshold:
            stop = "threshold"
            break
        cols = gen3.column_names(item["family"], item["params"])
        if best not in matrices:
            matrices[best] = np.ascontiguousarray(
                profile_batch.make(item["family"], item["params"]).run(dev.cols), dtype=np.float64)
        bp.append(matrices[best], cols)
        accepted.append(dict(item, columns=cols, score=float(scores[best]), round=r))
    else:
        stop = "pool empty"

    return dict(
        engine="full_pool_spread_large_1.0",
        rounds=rounds,
        accepted=accepted,
        columns=int(bp.shape[1]),
        stop=stop,
        final_mean_ce_control=float(rounds[-1]["mean_ce_control"]),
        r1_max_abs_diff=r1_max_abs_diff,
        wall_s=time.perf_counter() - t_all,
        complete=True,
    )


def evaluate_final_bp_probe(probe_teacher, dev, spec, pool, accepted: list[dict], matrices: dict) -> dict:
    """Measure out-of-sample GBDT control cross-entropy of a final selected BASE+ set on the probe."""
    from trilevel_v1.featgen import metric5

    t0 = time.perf_counter()
    bp = build_bp(dev, accepted, matrices)
    st = metric5.Stage(probe_teacher, bp, bp.names, spec, pool=pool, x_hashes=list(bp.hashes), log=lambda *a: None)
    return dict(
        columns=int(st.kx),
        accepted=len(accepted),
        mean_ce_control=float(st.L_control / st.n_eval),
        mean_ce_f0=float(sum(f["L_f0"] for f in st.folds) / st.n_eval),
        L_control=float(st.L_control),
        n_eval=int(st.n_eval),
        wall_s=time.perf_counter() - t0,
    )


def run_trial(trial_name: str, seeds: list[int], plan: dict, exp: dict, cfg: dict, grid, data, ids: dict,
              workers: int, out_dir: Path, probe_seed: int, skip_probe: bool = False):
    from scripts.bench_selector_sampling import sampled_teacher
    from trilevel_v1.extopt import common as C, meta5 as M, meta6 as B, teacher as T
    from trilevel_v1.featgen import adaptive_rounds as ar, metric5, select5

    run_dir = ROOT / "data/results/trilevel" / exp["name"]
    tid = ids[trial_name]
    lab = T.load_labels(cfg, tid, M.SLOT)
    if not lab or lab["manifest"]["key"] != B.prepared(cfg, tid)["labels_key"]:
        raise ValueError(f"{trial_name}: label mismatch")
    ctx = B.SelectionContext(cfg, grid, data, tid, lab["q"], lab["manifest"]["key"],
                             workers, M.generator_config(cfg))
    dev = ctx.selection_dev()
    sel = B.selector_settings()
    threshold = float(exp["threshold"])

    # Load archived old/new rounds for requested seeds
    archived = {}
    for seed in seeds:
        key = f"{trial_name}_{seed}"
        old_res = ROOT / plan["controls"][key] if key in plan["controls"] else run_dir / "control" / trial_name / f"s{seed}/result.json"
        new_res = run_dir / "new" / trial_name / f"s{seed}/result.json"
        old_r = C.jread(old_res.parent / "selection/rounds.json")
        new_r = C.jread(new_res.parent / "selection/rounds.json")
        if not old_r or not old_r.get("complete") or not new_r or not new_r.get("complete"):
            raise ValueError(f"{key}: missing or incomplete archived rounds.json")
        archived[seed] = (old_r, new_r, C.rel(old_res), C.rel(new_res))

    matrices: dict[str, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Prepare independent full-validation probe once per trial (shared across seeds)
        probe_teacher = None
        probe_stage0 = None
        probe_pool_scores = {}
        if not skip_probe:
            t_p = time.perf_counter()
            probe_spec = ctx.v5(sel, probe_seed)
            probe_teacher = sampled_teacher(ctx, dev, "spread_full", probe_seed)
            bp0 = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
            probe_stage0 = metric5.Stage(probe_teacher, bp0, bp0.names, probe_spec,
                                         pool=pool, x_hashes=list(bp0.hashes), log=lambda *a: None)
            probe_stage0.set_shifts(dict(base_seed=probe_seed, generation=1, generator="pool_check"))
            # Union of all phase1 pool candidates across seeds & old/new
            union_map = {}
            for seed in seeds:
                old_r, new_r, _, _ = archived[seed]
                for c in pool_items(old_r, list(ctx.order)) + pool_items(new_r, list(ctx.order)):
                    union_map.setdefault(c["key"], c)
            union_items = list(union_map.values())
            pc_probe, enc_s = encode_pool(probe_stage0, dev, union_items, pool, workers)
            probe_pool_scores = {k: float(v) for k, v in pc_probe.score(probe_stage0, list(union_map)).items()}
            del pc_probe
            print(f"[{trial_name}] probe(s{probe_seed}, spread_full) base CE={probe_stage0.L_control/probe_stage0.n_eval:.6f}, "
                  f"scored {len(union_items)} unique pool items in {time.perf_counter()-t_p:.1f}s (enc {enc_s:.1f}s)", flush=True)

        for seed in seeds:
            out_path = out_dir / f"{trial_name}_s{seed}.json"
            if out_path.exists():
                print(f"[{trial_name} s{seed}] already exists, skipping", flush=True)
                continue
            t_pair = time.perf_counter()
            old_r, new_r, old_res_rel, new_res_rel = archived[seed]
            spec = ctx.v5(sel, seed)
            large = ar.sample(ctx, dev, seed, exp["train_large"], exp["validation"])
            bp0 = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
            first = metric5.Stage(large, bp0, bp0.names, spec, pool=pool, x_hashes=list(bp0.hashes), log=lambda *a: None)

            new_items = pool_items(new_r, list(ctx.order))
            old_items = pool_items(old_r, list(ctx.order))

            pc_new, enc_new_s = encode_pool(first, dev, new_items, pool, workers)
            pc_old, enc_old_s = encode_pool(first, dev, old_items, pool, workers)

            # Experiment 1: Missed candidates at stopping round of `new`
            exp1 = audit_stopping_round(large, dev, spec, pool, pc_new, new_r, seed, threshold, matrices)

            # Experiment 2: Full-pool Phase 2 on `new` Phase 1 pool
            exp2 = run_full_pool_rounds(large, first, dev, spec, pool, new_items, pc_new, seed, threshold,
                                        matrices, verify_r1_scores=new_r["rounds"][0]["scores"])

            # Experiment 3: Full-pool Phase 2 on `old` Phase 1 pool (identical Phase 2)
            exp3 = run_full_pool_rounds(large, first, dev, spec, pool, old_items, pc_old, seed, threshold, matrices)

            del pc_new, pc_old

            # Check whether Exp 2 accepted exact same sequence as `new` (two-stage)
            new_keys = [a["key"] for a in new_r["accepted"]]
            exp2_keys = [a["key"] for a in exp2["accepted"]]
            exp3_keys = [a["key"] for a in exp3["accepted"]]
            old_keys = [a["key"] for a in old_r["accepted"]]

            # Independent probe evaluation of pools and all 4 final BASE+ sets
            probe_rec = None
            if not skip_probe:
                probe_spec = ctx.v5(sel, probe_seed)
                # Evaluate final BASE+ for old, new_2stage, exp2 (reuse if identical!), exp3
                p_old = evaluate_final_bp_probe(probe_teacher, dev, probe_spec, pool, old_r["accepted"], matrices)
                p_new2 = evaluate_final_bp_probe(probe_teacher, dev, probe_spec, pool, new_r["accepted"], matrices)
                p_exp2 = dict(p_new2, reused_from="new_2stage") if exp2_keys == new_keys else evaluate_final_bp_probe(
                    probe_teacher, dev, probe_spec, pool, exp2["accepted"], matrices)
                p_exp3 = dict(p_old, reused_from="old") if exp3_keys == old_keys else evaluate_final_bp_probe(
                    probe_teacher, dev, probe_spec, pool, exp3["accepted"], matrices)

                def summarize_pool(items_list):
                    by_fam = {}
                    for c in items_list:
                        by_fam.setdefault(c["family"], []).append(probe_pool_scores[c["key"]])
                    all_sc = [probe_pool_scores[c["key"]] for c in items_list]
                    return dict(
                        max_score=float(max(all_sc)),
                        top5_mean=float(np.mean(sorted(all_sc, reverse=True)[:5])),
                        top10_mean=float(np.mean(sorted(all_sc, reverse=True)[:10])),
                        mean_positive=float(np.mean([x for x in all_sc if x > 0])) if any(x > 0 for x in all_sc) else 0.0,
                        n_above_thr=int(sum(1 for x in all_sc if x > threshold)),
                        family_max={f: float(max(v)) for f, v in by_fam.items()},
                        family_mean={f: float(np.mean(v)) for f, v in by_fam.items()},
                        scores={c["key"]: float(probe_pool_scores[c["key"]]) for c in items_list},
                    )

                probe_rec = dict(
                    probe_seed=probe_seed,
                    base_mean_ce_control=float(probe_stage0.L_control / probe_stage0.n_eval),
                    base_mean_ce_f0=float(sum(f["L_f0"] for f in probe_stage0.folds) / probe_stage0.n_eval),
                    pool_old=summarize_pool(old_items),
                    pool_new=summarize_pool(new_items),
                    final_bp=dict(old=p_old, new_2stage=p_new2, exp2_new_full=p_exp2, exp3_old_pool=p_exp3),
                )

            record = dict(
                trial=trial_name,
                teacher_id=tid,
                seed=seed,
                old_result=old_res_rel,
                new_result=new_res_rel,
                base_large_mean_ce_control=float(first.L_control / first.n_eval),
                encode_new_s=enc_new_s,
                encode_old_s=enc_old_s,
                exp1_stop_audit=exp1,
                exp2_new_full=exp2,
                exp3_old_pool_new_phase2=exp3,
                exp2_same_as_new2=(exp2_keys == new_keys),
                exp3_same_as_old=(exp3_keys == old_keys),
                archived_counts=dict(old_sets=len(old_keys), new_2stage_sets=len(new_keys),
                                     exp2_sets=len(exp2_keys), exp3_sets=len(exp3_keys)),
                probe=probe_rec,
                elapsed_s=time.perf_counter() - t_pair,
                peak_rss=psutil.Process().memory_info().peak_wset,
            )
            C.jwrite(record, out_path)
            print(
                f"[{trial_name} s{seed}] DONE in {record['elapsed_s']:.1f}s | "
                f"Exp1 missed>thr={exp1['n_missed_above_threshold']} (best_missed={exp1['best_missed_score']:+.5f}, max_diff={exp1['max_finalist_abs_diff']:.1e}) | "
                f"sets old={len(old_keys)} new2={len(new_keys)} exp2={len(exp2_keys)}(same={exp2_keys==new_keys}) exp3={len(exp3_keys)} | "
                + (f"probeCE base={probe_rec['base_mean_ce_control']:.5f} old={probe_rec['final_bp']['old']['mean_ce_control']:.5f} "
                   f"new2={probe_rec['final_bp']['new_2stage']['mean_ce_control']:.5f} "
                   f"exp2={probe_rec['final_bp']['exp2_new_full']['mean_ce_control']:.5f} "
                   f"exp3={probe_rec['final_bp']['exp3_old_pool']['mean_ce_control']:.5f}" if probe_rec else ""),
                flush=True,
            )
    matrices.clear()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, help="Output folder name under .cache/selector_replay/")
    p.add_argument("--trials", nargs="+", help="Subset of trials (default: all 12 from plan.json)")
    p.add_argument("--seeds", nargs="+", type=int, help="Subset of seeds (default: [42, 43])")
    p.add_argument("--workers", type=int, default=9)
    p.add_argument("--probe-seed", type=int, default=46)
    p.add_argument("--skip-probe", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    if Path(args.output).name != args.output or args.output == "..":
        p.error("expected a plain folder name for --output")

    plan_path = ROOT / "data/results/trilevel/stage1_selector_pairs_1/plan.json"
    from trilevel_v1.extopt import common as C
    plan = C.jread(plan_path)
    exp = plan["experiment"]
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = exp["source"]

    from trilevel_v1.extopt import meta6 as B, meta_ladder as ML, run as R
    ML.configure()
    from trilevel_v1.extopt import market5, meta5 as M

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

    grid, data = market5.Grid(), M.ExtDev5(cfg)
    ids = {t["name"]: t["teacher_id"] for t in R.load_ledger(cfg)["trials"]}
    trials = args.trials or list(exp["trials"])
    seeds = args.seeds or list(exp["seeds"])

    t0 = time.perf_counter()
    for trial_name in trials:
        run_trial(trial_name, seeds, plan, exp, cfg, grid, data, ids,
                  args.workers, out_dir, args.probe_seed, skip_probe=args.skip_probe)
    print(f"ALL DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
