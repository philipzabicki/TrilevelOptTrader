"""Seed split of one stage-1 trial (user 2026-12-17): the selector's sample seed apart from the rest of the seed.

The source study's seed run with one change: SelectionContext.teacher draws the selector sample with `sample` instead
of the run seed; the run seed (`rest`) still seeds the phase-1 TPE studies, the v5 validation shifts and the Student.
Results in data/results/trilevel/<name>/runs/<teacher>/r<rest>_p<sample>.

    python -m trilevel_v1.extopt.stage1_seed_split configs/stage1_seed_split_1.json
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
    os.environ["TRILEVEL_META_LADDER_CONFIG"] = fc["source_study"]["config"]
    return fc


def run_dir(fc: dict, tid: str, rest: int, sample: int):
    return C.ROOT / "data" / "results" / "trilevel" / fc["name"] / "runs" / tid / f"r{int(rest)}_p{int(sample)}"


def child(fc: dict, rest: int, sample: int) -> None:
    from . import meta6 as B, meta_ladder as ML
    ML.configure()
    ML.M7.reuse_v6 = ML.reuse_none
    base_teacher = B.SelectionContext.teacher

    def teacher(self, dev, sample_seed):
        if int(sample_seed) != int(rest):
            raise RuntimeError("unexpected sample seed request")
        return base_teacher(self, dev, int(sample))

    B.SelectionContext.teacher = teacher
    B.seed_dir = lambda cfg, tid, seed: run_dir(fc, tid, seed, sample)
    C.log(f"{fc['name']}: {fc['trial']} rest seed {rest}, sample seed {sample}")
    B.seed_run(fc["trial"], int(rest))


def coordinator(path: str, fc: dict) -> None:
    from . import meta6 as B, meta_ladder as ML, run as R
    ML.configure()
    cfg = B.config()
    out = C.ROOT / "data" / "results" / "trilevel" / fc["name"]
    (out / "logs").mkdir(parents=True, exist_ok=True)
    C.high_qos()
    B.keep_awake()
    py = C.ROOT / B.own()["execution"]["python_seed_run"]
    with C.coordinator_lock(cfg), B.fee_crlf():
        B.require_plan(cfg)
        tid = next(t for t in R.load_ledger(cfg)["trials"] if t["name"] == fc["trial"])["teacher_id"]

        def result(r, p):
            x = C.jread(run_dir(fc, tid, r, p) / "result.json")
            return x if x and x.get("complete") else None

        def show(x):
            return "inadmissible" if not x["admissible"] else f"{x['value']:+.3f}"

        todo = [(int(x["rest"]), int(x["sample"])) for x in fc["runs"] if result(x["rest"], x["sample"]) is None]
        runs: dict = {}
        while todo or runs:
            for key, (p, fh) in list(runs.items()):
                if p.poll() is not None:
                    fh.close()
                    del runs[key]
                    if p.returncode != 0:
                        raise RuntimeError(f"run {key} ended with exit code {p.returncode}")
                    x = result(*key)
                    C.log(f"{fc['name']}: rest {key[0]} sample {key[1]} -> {show(x)} | columns "
                          f"{x['selection']['columns']} | total {x['timing']['total_s']:.0f} s")
            while todo and len(runs) < int(fc["parallel_seed_runs"]):
                r, s = todo.pop(0)
                fh = open(out / "logs" / f"r{r}_p{s}.log", "a", encoding="utf-8")
                p = subprocess.Popen([str(py), "-m", "trilevel_v1.extopt.stage1_seed_split", path, "--run",
                                      str(r), str(s)], cwd=C.ROOT, env=B.child_env("seed"), stdout=fh,
                                     stderr=subprocess.STDOUT)
                runs[(r, s)] = (p, fh)
                C.log(f"{fc['name']}: rest {r} sample {s} started")
            time.sleep(5)
        rows = []
        for x in fc["runs"]:
            v = result(x["rest"], x["sample"])
            rows.append({"rest": x["rest"], "sample": x["sample"], "value": v["value"], "admissible": v["admissible"],
                         "columns": v["selection"]["columns"]})
        for s in sorted({x["rest"] for x in fc["runs"]} | {x["sample"] for x in fc["runs"]}):
            v = B.seed_result(cfg, tid, s)
            rows.append({"rest": s, "sample": s, "value": v["value"], "admissible": v["admissible"],
                         "columns": v["selection"]["columns"], "source": "normal fit"})
        C.jwrite({"name": fc["name"], "trial": fc["trial"], "teacher_id": tid, "rows": rows, "t": C.now()},
                 out / "result.json")
        C.log(f"{fc['name']}: done " + " | ".join(
            f"r{x['rest']}/p{x['sample']} {x['value']}" for x in rows))


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) == 4 and argv[1] == "--run":
        child(_load(argv[0]), int(argv[2]), int(argv[3]))
        C.exit_worker(0)
    if len(argv) != 1:
        raise SystemExit(__doc__)
    coordinator(argv[0], _load(argv[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
