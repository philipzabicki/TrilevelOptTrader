"""GPU Student evaluation of normalized RP `all` horizon vs `no_all` on the archived D1 feature sets.

For runs in `D1` (`stage1_diverse_pool_1`) that do NOT contain any `RP` feature block,
the feature matrix is bit-identical to `D1` and the archived Student result is reused directly.
For runs containing `RP`, replaces only the `RP` `all` horizon according to `--modes`
(`global_plus_local_imb`, `global_share`, `local_share`, `no_all`) and evaluates the exact
same meta6/stage1_selector_pairs Student on GPU.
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
    from trilevel_v1.featgen import rp_norm

    plan = C.jread(ROOT / "data/results/trilevel/stage1_selector_pairs_1/plan.json")
    exp = plan["experiment"]
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = exp["source"]
    ML.configure()
    C.high_qos()
    B.require_oracle_hash()
    cfg = B.config()
    ex = B.own()["execution"]

    div_cpu = ROOT / ".cache/selector_replay" / args.ablation_dir
    d1_stu = ROOT / "data/results/trilevel" / args.d1_student_dir / "d1_diverse_mult"
    out_root = ROOT / "data/results/trilevel" / args.output
    out_root.mkdir(parents=True, exist_ok=True)

    grid, data = market5.Grid(), M.ExtDev5(cfg)
    engine, rules = B.pnl_engine(), B.pnl_rules()
    device = torch.device("cuda")
    print("GPU:", torch.cuda.get_device_name(), flush=True)

    trials_map = {t["name"]: t for t in R.load_ledger(cfg)["trials"]}
    cal_folds = B.calendar(cfg)["folds"]

    if args.pairs:
        pairs = [(p.split("_")[0], int(p.split("_")[1])) for p in args.pairs]
    else:
        trial_names = args.trials or list(exp["trials"])
        seeds = args.seeds or list(exp["seeds"])
        pairs = [(t, s) for t in trial_names for s in seeds]

    ctx_cache = {}
    for name, seed in pairs:
        tr = trials_map[name]
        tid = tr["teacher_id"]
        if name not in ctx_cache:
            lab = T.load_labels(cfg, tid, M.SLOT)
            if not lab or lab["manifest"]["key"] != B.prepared(cfg, tid)["labels_key"]:
                raise ValueError(f"{name}: label mismatch")
            ctx_cache[name] = (lab["q"], B.SelectionContext(cfg, grid, data, tid, lab["q"],
                                                            lab["manifest"]["key"], 1, M.generator_config(cfg)))
        q, ctx = ctx_cache[name]
        ab = C.jread(div_cpu / f"{name}_s{seed}.json")
        if not ab:
            raise FileNotFoundError(f"missing {div_cpu / f'{name}_s{seed}.json'}")
        sel_rec = ab["d1_diverse_mult"]
        accepted = sel_rec["accepted"]
        has_rp = any(a["family"] == "RP" for a in accepted)

        for mode in args.modes:
            dest = out_root / mode / name / f"s{seed}"
            existing = C.jread(dest / "result.json")
            if existing and existing.get("complete"):
                print(f"[{mode} {name} s{seed}] already done (SQN={existing['value']})", flush=True)
                continue
            dest.mkdir(parents=True, exist_ok=True)

            if not has_rp:
                arch_path = d1_stu / name / f"s{seed}/result.json"
                arch = C.jread(arch_path)
                if not arch or not arch.get("complete"):
                    raise FileNotFoundError(f"missing D1 reference {arch_path}")
                res = dict(arch, reused_from=C.rel(arch_path), rp_mode=mode)
                C.jwrite(res, dest / "result.json")
                print(f"[{mode} {name} s{seed}] NO RP -> reused D1 SQN={res['value']}", flush=True)
                continue

            t0 = time.perf_counter()
            X, names = rp_norm.base_plus_rp_mode(ctx, accepted, mode)
            folds, vts = [], []
            timing = {"train_s": 0.0, "replay_s": 0.0}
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
            vces = [round(f.get("validation_ce", -1.0), 4) for f in folds]
            res = dict(
                name=name,
                teacher_id=tid,
                seed=int(seed),
                params=tr["params"],
                rp_mode=mode,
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
                f"[{mode} {name} s{seed}] DONE in {res['timing']['total_s']:.1f}s | "
                f"SQN={f'{value:+.3f}' if adm else 'inadm'} | cols={len(names)} | fold_valCE={vces}",
                flush=True,
            )
            del X


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ablation-dir", default="stage1_diverse_pool_1")
    p.add_argument("--d1-student-dir", default="stage1_diverse_pool_students_1")
    p.add_argument("--output", default="stage1_rp_norm_students_1")
    p.add_argument("--modes", nargs="+", default=["global_plus_local_imb"],
                   choices=["global_plus_local_imb", "global_share", "local_share", "no_all"])
    p.add_argument("--trials", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--pairs", nargs="+", help="Explicit pairs like t35_42 t38_43")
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
