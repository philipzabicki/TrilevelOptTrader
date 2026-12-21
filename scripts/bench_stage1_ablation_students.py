"""Student GPU evaluation for the CPU selector ablations (Exp 2 & Exp 3), without new TPE searches.

Reads accepted feature sets from `.cache/selector_replay/<ablation-dir>/<trial>_s<seed>.json`,
reuses archived results when a variant selects the exact same sequence of feature blocks,
and trains/replays the identical meta6/stage1_selector_pairs Student on GPU for every changed set.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def evaluate_worker(args):
    import psutil
    import torch
    from hlhist.array_cache import write_npz
    from trilevel_v1.extopt import common as C, market5, meta5 as M, meta6 as B, meta_ladder as ML, run as R, teacher as T

    plan = C.jread(ROOT / "data/results/trilevel/stage1_selector_pairs_1/plan.json")
    exp = plan["experiment"]
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = exp["source"]
    ML.configure()
    C.high_qos()
    B.require_oracle_hash()
    cfg = B.config()
    ex = B.own()["execution"]
    ab_dir = ROOT / ".cache/selector_replay" / args.ablation_dir
    out_root = ROOT / "data/results/trilevel" / args.output
    out_root.mkdir(parents=True, exist_ok=True)

    grid, data = market5.Grid(), M.ExtDev5(cfg)
    engine, rules = B.pnl_engine(), B.pnl_rules()
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(), flush=True)

    trials_map = {t["name"]: t for t in R.load_ledger(cfg)["trials"]}
    trial_names = args.trials or list(exp["trials"])
    seeds = args.seeds or list(exp["seeds"])
    cal_folds = B.calendar(cfg)["folds"]

    for name in trial_names:
        tr = trials_map[name]
        tid = tr["teacher_id"]
        lab = T.load_labels(cfg, tid, M.SLOT)
        if not lab or lab["manifest"]["key"] != B.prepared(cfg, tid)["labels_key"]:
            raise ValueError(f"{name}: label mismatch")
        q = lab["q"]
        ctx = B.SelectionContext(cfg, grid, data, tid, q, lab["manifest"]["key"], 1, M.generator_config(cfg))

        for seed in seeds:
            ab = C.jread(ab_dir / f"{name}_s{seed}.json")
            if not ab:
                raise FileNotFoundError(f"missing CPU ablation record: {ab_dir / f'{name}_s{seed}.json'}")

            for variant in args.variants:
                dest = out_root / variant / name / f"s{seed}"
                if (dest / "result.json").exists():
                    existing = C.jread(dest / "result.json")
                    if existing and existing.get("complete"):
                        print(f"[{variant} {name} s{seed}] already done (SQN={existing['value']})", flush=True)
                        continue
                dest.mkdir(parents=True, exist_ok=True)

                # Short-circuit if exact same accepted sequence as archived run
                if variant == "exp2_new_full" and ab.get("exp2_same_as_new2"):
                    arch = C.jread(ROOT / ab["new_result"])
                    res = dict(arch, reused_from=ab["new_result"], ablation_variant=variant)
                    C.jwrite(res, dest / "result.json")
                    print(f"[{variant} {name} s{seed}] IDENTICAL to new_2stage -> reused SQN={res['value']}", flush=True)
                    continue
                if variant == "exp3_old_pool_new_phase2" and ab.get("exp3_same_as_old"):
                    arch = C.jread(ROOT / ab["old_result"])
                    res = dict(arch, reused_from=ab["old_result"], ablation_variant=variant)
                    C.jwrite(res, dest / "result.json")
                    print(f"[{variant} {name} s{seed}] IDENTICAL to old -> reused SQN={res['value']}", flush=True)
                    continue

                sel_rec = ab[variant]
                accepted = sel_rec["accepted"]
                t0 = time.perf_counter()
                X, names = B.base_plus(ctx, accepted)
                if len(names) != int(sel_rec["columns"]):
                    raise ValueError(f"{variant} {name} s{seed}: column count mismatch {len(names)} != {sel_rec['columns']}")

                folds, vts = [], []
                timing = {"selection_phase2_s": round(sel_rec["wall_s"], 1), "train_s": 0.0, "replay_s": 0.0}
                for f in cal_folds:
                    k = int(f["fold"])
                    fold_json = dest / f"fold{k}.json"
                    fold_npz = dest / f"fold{k}.npz"
                    saved_fold = C.jread(fold_json)
                    if saved_fold and fold_npz.exists() and saved_fold.get("admissible") is not None:
                        with np.load(fold_npz, allow_pickle=False) as arr:
                            trades = arr["val_trades"] if saved_fold["admissible"] else None
                        vt = trades[trades[:, 0] == 0, 4] if trades is not None else None
                        rec = saved_fold
                    else:
                        t1 = time.perf_counter()
                        st = B.train_fold_all(cfg, grid, data, X, names, q, f, int(seed), device)
                        t_tr = time.perf_counter() - t1
                        rows = M._score_rows(grid, data, st["v0"], st["v1"], len(q))
                        val_rows_local, val_labels = rows - st["rows0"], q[rows]
                        t2 = time.perf_counter()
                        sf = B.score_fold(engine, st, k, rules, int(ex["replay_threads"]))
                        t_rep = time.perf_counter() - t2
                        rec = sf["rec"]
                        rec["train_s"] = round(t_tr, 1)
                        if rec["chosen"]:
                            logits = st["checkpoints"][rec["chosen"]["ci"]]["scores"][val_rows_local]
                            ce = M._soft_ce(logits, val_labels)
                            if not len(ce) or not np.isfinite(ce).all():
                                raise ValueError("invalid validation loss")
                            rec.update(validation_ce=float(ce.mean()), validation_rows=len(ce))
                        if not write_npz(fold_npz, sf["arrays"]):
                            raise RuntimeError("disk full writing fold arrays")
                        C.jwrite(rec, fold_json)
                        vt = sf["val_trades"]
                        timing["train_s"] += round(t_tr, 1)
                        timing["replay_s"] += round(t_rep, 1)

                    folds.append(rec)
                    if not rec["admissible"]:
                        break
                    vts.append(vt)

                adm = len(folds) == len(cal_folds) and all(x["admissible"] for x in folds)
                value = B.pooled_sqn(vts) if adm else None
                adm = adm and value is not None
                res = dict(
                    name=name,
                    teacher_id=tid,
                    seed=int(seed),
                    params=tr["params"],
                    ablation_variant=variant,
                    value=value,
                    admissible=adm,
                    folds=folds,
                    selection=dict(accepted=len(accepted), columns=len(names), rounds=len(sel_rec["rounds"]),
                                   stop=sel_rec.get("stop"), keys=[c["key"] for c in accepted]),
                    timing={**timing, "total_s": round(time.perf_counter() - t0, 1)},
                    resources=dict(peak_rss=psutil.Process().memory_info().peak_wset,
                                   cuda_reserved=torch.cuda.max_memory_reserved(),
                                   device=torch.cuda.get_device_name()),
                    complete=True,
                    t=C.now(),
                )
                C.jwrite(res, dest / "result.json")
                print(
                    f"[{variant} {name} s{seed}] DONE in {res['timing']['total_s']:.1f}s | "
                    f"SQN={f'{value:+.3f}' if adm else 'inadm'} | sets={len(accepted)} cols={len(names)}",
                    flush=True,
                )
                del X


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ablation-dir", default="stage1_ablation_1")
    p.add_argument("--output", default="stage1_selector_ablation_1")
    p.add_argument("--variants", nargs="+", default=["exp2_new_full", "exp3_old_pool_new_phase2"],
                   choices=["exp2_new_full", "exp3_old_pool_new_phase2", "d1_diverse_mult", "d2_rand_start"])
    p.add_argument("--trials", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()

    if Path(args.output).name != args.output or args.output == "..":
        p.error("expected a plain folder name for --output")

    if args.worker:
        evaluate_worker(args)
        from trilevel_v1.extopt import common as C
        C.exit_worker(0)
        return

    from trilevel_v1.extopt import common as C
    plan = C.jread(ROOT / "data/results/trilevel/stage1_selector_pairs_1/plan.json")
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = plan["experiment"]["source"]
    from trilevel_v1.extopt import meta6 as B, meta_ladder as ML
    ML.configure()
    C.high_qos()
    cfg = B.config()
    out_root = ROOT / "data/results/trilevel" / args.output
    out_root.mkdir(parents=True, exist_ok=True)
    with C.coordinator_lock(cfg), B.fee_crlf():
        B.require_plan(cfg)
        B.keep_awake()
        C.jwrite(dict(args=vars(args), started=C.now()), out_root / f"run_{os.getpid()}.json")
        exe = ROOT / B.own()["execution"]["python_seed_run"]
        env = B.child_env("seed")
        env["TEMP"] = str(ROOT / ".cache/tmp")
        env["TMP"] = str(ROOT / ".cache/tmp")
        env["CUDA_CACHE_PATH"] = str(ROOT / ".cache/cuda")
        env["TORCHINDUCTOR_CACHE_DIR"] = str(ROOT / ".cache/torchinductor")
        env["TRITON_CACHE_DIR"] = str(ROOT / ".cache/triton")
        log_path = out_root / f"worker_{os.getpid()}.log"
        print(f"Launching GPU worker -> {log_path}", flush=True)
        with log_path.open("w", encoding="utf-8") as log:
            subprocess.run([str(exe), "-u", __file__, *sys.argv[1:], "--worker"],
                           env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        print("GPU worker finished cleanly.", flush=True)


if __name__ == "__main__":
    main()
