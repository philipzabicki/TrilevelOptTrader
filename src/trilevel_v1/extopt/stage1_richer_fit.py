"""Richer feature fit of the chosen stage-1 Oracle (user 2026-12-17): the source study's seed run with a larger
phase-1 budget of the rounds selector, paired against the normal fit on the same seeds.

Scale each generator's budget by budget_factor. For the sample experiment, keep budget_factor at 1 and
scale only train and validation sample counts by sample_factor. The source
study's files are only read; seed runs are written to data/results/trilevel/<name>/runs/<teacher>/s<seed>.

    python -m trilevel_v1.extopt.stage1_richer_fit configs/stage1_richer_fit_1.json
    python -m trilevel_v1.extopt.stage1_richer_fit configs/stage1_richer_fit_1.json --seed-run 46     (child)
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

from . import common as C


def _load(path: str) -> dict:
    fc = C.jread(C.ROOT / path)
    if fc is None:
        raise SystemExit(f"missing {path}")
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = fc["source_study"]["config"]     # before meta_ladder is imported
    return fc


def out_dir(fc: dict):
    return C.ROOT / "data" / "results" / "trilevel" / fc["name"]


def patch(fc: dict):
    """Apply the experiment settings and isolate seed outputs in the child process."""
    from . import meta6 as B, meta_ladder as ML
    ML.configure()
    ML.M7.reuse_v6 = ML.reuse_none
    k = int(fc["budget_factor"])
    base_config = B.config

    def config() -> dict:
        cfg = base_config()
        cfg["features"]["budget_per_study"] = {g: int(v) * k for g, v in cfg["features"]["budget_per_study"].items()}
        if "sample_factor" in fc:
            sample = cfg["features"]["inner_cv"]["sample"].copy()
            for split in ("train", "val"):
                sample[split] *= fc["sample_factor"]
            cfg["features"]["inner_cv"] = dict(cfg["features"]["inner_cv"], sample=sample)
        return cfg

    def seed_dir(cfg, tid, seed):
        return out_dir(fc) / "runs" / tid / f"s{int(seed)}"

    B.config, B.seed_dir = config, seed_dir
    return B


def child(fc: dict, seed: int) -> None:
    B = patch(fc)
    cfg = B.config()
    C.log(f"{fc['name']}: {fc['trial']} s{seed}, phase-1 budget {cfg['features']['budget_per_study']} "
          f"(total {sum(cfg['features']['budget_per_study'].values())}), "
          f"sample {cfg['features']['inner_cv']['sample']} with seed {seed}")
    B.seed_run(fc["trial"], int(seed))


def coordinator(path: str, fc: dict) -> None:
    from . import meta6 as B, meta_ladder as ML, run as R
    ML.configure()
    cfg = B.config()                                    # the source study's own config: plan key and lock
    out = out_dir(fc)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    C.high_qos()
    B.keep_awake()
    ex = B.own()["execution"]
    py = C.ROOT / ex["python_seed_run"]
    with C.coordinator_lock(cfg), B.fee_crlf():
        B.require_plan(cfg)
        tr = next(t for t in R.load_ledger(cfg)["trials"] if t["name"] == fc["trial"])
        tid = tr["teacher_id"]

        def result(s):
            r = C.jread(out / "runs" / tid / f"s{int(s)}" / "result.json")
            return r if r and r.get("complete") else None

        todo = [int(s) for s in fc["seeds"] if result(s) is None]
        runs: dict = {}
        while todo or runs:
            for s, (p, fh) in list(runs.items()):
                if p.poll() is not None:
                    fh.close()
                    del runs[s]
                    if p.returncode != 0:
                        raise RuntimeError(f"seed {s} ended with exit code {p.returncode}")
                    r = result(s)
                    base = B.seed_result(cfg, tid, s)
                    C.log(f"{fc['name']}: {fc['trial']} s{s} richer "
                          + ("inadmissible" if not r["admissible"] else f"{r['value']:+.3f}")
                          + " vs normal " + ("inadmissible" if not base["admissible"] else f"{base['value']:+.3f}")
                          + f" | columns {r['selection']['columns']} vs {base['selection']['columns']}"
                          + f" | selection {r['timing']['selection_s']:.0f} s, total {r['timing']['total_s']:.0f} s")
            while todo and len(runs) < int(fc["parallel_seed_runs"]):
                s = todo.pop(0)
                fh = open(out / "logs" / f"s{s}.log", "a", encoding="utf-8")
                p = subprocess.Popen([str(py), "-m", "trilevel_v1.extopt.stage1_richer_fit", path, "--seed-run", str(s)],
                                     cwd=C.ROOT, env=B.child_env("seed"), stdout=fh, stderr=subprocess.STDOUT)
                runs[s] = (p, fh)
                C.log(f"{fc['name']}: {fc['trial']} s{s} started")
            time.sleep(5)
        rows = []
        for s in fc["seeds"]:
            r, b = result(s), B.seed_result(cfg, tid, s)
            rows.append({"seed": int(s), "richer": r["value"], "richer_admissible": r["admissible"],
                         "normal": b["value"], "normal_admissible": b["admissible"],
                         "richer_columns": r["selection"]["columns"], "normal_columns": b["selection"]["columns"],
                         "richer_timing": r["timing"]})
        C.jwrite({"name": fc["name"], "trial": fc["trial"], "teacher_id": tid, "budget_factor": fc["budget_factor"],
                  **({"sample_factor": fc["sample_factor"]} if "sample_factor" in fc else {}),
                  "seeds": rows, "t": C.now()}, out / "result.json")
        C.log(f"{fc['name']}: done " + " | ".join(
            f"s{x['seed']} {x['richer']} vs {x['normal']}" for x in rows))


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) == 3 and argv[1] == "--seed-run":
        child(_load(argv[0]), int(argv[2]))
        C.exit_worker(0)
    if len(argv) != 1:
        raise SystemExit(__doc__)
    coordinator(argv[0], _load(argv[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
