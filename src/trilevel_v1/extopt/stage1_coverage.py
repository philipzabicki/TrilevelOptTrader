"""Paired selector fits. Each variant runs in a dedicated process, outside the source ledger."""
import argparse
import os
import subprocess
from contextlib import ExitStack
from unittest.mock import patch

from . import common as C
from .selector_coverage import full_teacher, with_full_validation


def paired_seeds(folder, families, seed_fn, seed):
    """Keep the original family RNGs: the usual seed derivation includes the sample hash."""
    seeds = {}
    for family in families:
        study = C.jread(folder / f"{family}.json")
        if not study or study["status"] != "COMPLETE" or study["family"] != family:
            raise ValueError(f"missing original study for {family}")
        if seed_fn(seed, study["identity"]) != study["seed"]:
            raise ValueError(f"original seed mismatch for {family}")
        seeds[family] = study["seed"]
    return seeds


def child(fc, mode, root, tid, B):
    from ..featgen import metric5, rounds6, select5
    from . import meta_ladder as ML

    seed = fc["seed"]
    cfg = B.config()
    budgets = cfg["features"]["budget_per_study"]
    original = B.seed_dir(cfg, tid, seed) / "selection" / "studies"
    seeds = paired_seeds(original, budgets, select5.study_seed, seed)
    original_teacher = B.SelectionContext.teacher
    original_phase = rounds6.phase1_parallel
    dest = root / mode / f"s{seed}"

    def phase(ctx, stage0, dev, pool_ex, seed, out, families, c5, top_k):
        stage = stage0
        if mode == "sample":
            teacher = with_full_validation(original_teacher(ctx, dev, seed), stage0.t)
            stage = metric5.Stage(teacher, dev.base_x, list(dev.base_names), c5, cache_dir=None,
                                  log=ctx.log, pool=pool_ex)
        coverage = {"tpe_training": mode, "tpe": stage.t.inner, "rounds": stage0.t.inner,
                    "seeds": seeds, "budget": budgets, "trial": fc["trial"], "seed": seed}
        C.jwrite(coverage, out / "coverage.json")
        C.log(f"{mode} TPE {stage.t.inner}, rounds {stage0.t.inner}")
        return original_phase(ctx, stage, dev, pool_ex, seed, out, families, c5, top_k)

    def family_seed(base, identity):
        if base != seed or identity["teacher"] != tid:
            raise ValueError("unexpected study")
        return seeds[identity["generator"]]

    def output(cfg, teacher_id, run_seed):
        if teacher_id != tid or run_seed != seed:
            raise ValueError("unexpected seed run")
        return dest

    with ExitStack() as stack:
        for owner, name, value in (
            (ML.M7, "reuse_v6", ML.reuse_none),
            (B, "seed_dir", output),
            (B.SelectionContext, "teacher", full_teacher),
            (rounds6, "phase1_parallel", phase),
            (select5, "study_seed", family_seed),
        ):
            stack.enter_context(patch.object(owner, name, value))
        B.seed_run(fc["trial"], seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--child", choices=["full", "sample"])
    args = parser.parse_args()
    fc = C.jread(C.ROOT / args.config)
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = fc["source"]
    from . import meta6 as B, meta_ladder as ML, run as R
    ML.configure()
    cfg = B.config()
    if (fc["tpe_training"] != ["full", "sample"] or fc["parallel"] != 2 or
            fc["validation"] != "full" or fc["rounds"] != "full" or
            sum(cfg["features"]["budget_per_study"].values()) != fc["budget_per_variant"]):
        raise ValueError("unexpected coverage experiment")
    root = C.ROOT / "data/results/trilevel" / fc["name"]
    tid = next(t["teacher_id"] for t in R.load_ledger(cfg)["trials"] if t["name"] == fc["trial"])
    if args.child:
        child(fc, args.child, root, tid, B)
        C.exit_worker(0)
        return
    C.high_qos()
    B.keep_awake()
    with C.coordinator_lock(cfg), B.fee_crlf(), ExitStack() as stack:
        B.require_plan(cfg)
        root.mkdir(parents=True, exist_ok=True)
        manifest = root / "experiment.json"
        if manifest.exists() and C.jread(manifest) != fc:
            raise ValueError("experiment changed")
        C.jwrite(fc, manifest)
        runs = {}
        rows = {}
        for mode in fc["tpe_training"]:
            result = root / mode / f"s{fc['seed']}" / "result.json"
            if (C.jread(result) or {}).get("complete"):
                continue
            log = stack.enter_context((root / f"{mode}.log").open("a", encoding="utf-8"))
            cmd = [str(C.ROOT / B.own()["execution"]["python_seed_run"]), "-m",
                   "trilevel_v1.extopt.stage1_coverage", args.config, "--child", mode]
            runs[mode] = stack.enter_context(subprocess.Popen(cmd, cwd=C.ROOT, env=B.child_env("seed"),
                                                             stdout=log, stderr=subprocess.STDOUT))
            C.log(f"{mode} started, pid {runs[mode].pid}")
        codes = {mode: p.wait() for mode, p in runs.items()}
        if any(codes.values()):
            raise RuntimeError(f"child exit codes {codes}")
        for mode in fc["tpe_training"]:
            r = C.jread(root / mode / f"s{fc['seed']}" / "result.json")
            if not r or not r["complete"]:
                raise RuntimeError(f"missing result for {mode}")
            rows[mode] = {k: r[k] for k in ("value", "admissible", "selection", "timing")}
        C.jwrite({"experiment": fc, "teacher_id": tid, "results": rows}, root / "result.json")
        C.log(f"done {rows}")


if __name__ == "__main__":
    main()
