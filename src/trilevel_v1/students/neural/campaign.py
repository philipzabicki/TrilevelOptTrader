"""Neural Students of f4_h120 — campaign driver (docs/neural_students_contract.md,
configs/neural_students_f4_h120_20261111.json).

    python -m trilevel_v1.students.neural.campaign             # status only (nothing is computed)
    python -m trilevel_v1.students.neural.campaign --prepare   # references, selection table, training sets
    python -m trilevel_v1.students.neural.campaign --smoke     # technical test on a frozen small subset (not a result)
    python -m trilevel_v1.students.neural.campaign --run       # the whole campaign; complete parts are skipped
    python -m trilevel_v1.students.neural.campaign --report    # rebuild the report from the artefacts

Run with the separate environment (.venv-nn, PyTorch CUDA). No global time limit (instruction §12); finished fits,
checkpoints and replays are atomic files and are never recomputed; a fit interrupted mid-way resumes from its last
completed pass."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from hlhist.io import atomic_write_json

from .. import common as C
from .. import v2common as V

CONFIG = Path(os.environ.get("TRILEVEL_NN_CONFIG", C.ROOT / "configs" / "neural_students_f4_h120_20261111.json"))


def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def run_id(cfg: dict) -> str:
    """Stable id of the campaign (name, version, oracle, inputs, periods); the frozen plan inside records the
    config / code hashes and refuses a change after it is frozen."""
    key = {k: cfg[k] for k in ("name", "version", "oracle", "inputs", "periods")}
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]


def run_dir(cfg: dict) -> Path:
    d = C.ROOT / cfg["run"]["root"] / run_id(cfg)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _setup(threads: int):
    import numba
    from ...featgen.campaign4 import high_qos
    high_qos()
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args(argv)
    cfg = load_config()
    rd = run_dir(cfg)
    if a.prepare or a.run or a.smoke:
        _setup(a.threads)
        from .prep import Inputs, prepare
        inp = Inputs(cfg, rd, a.threads)
        p = prepare(inp, a.threads)
        V.log(f"prepare: {p['status']}")
        if p["status"] != "COMPLETE":
            return 2
        if a.smoke:
            from .stages import smoke
            smoke(cfg, rd, inp)
        if a.run:
            from .stages import run_all
            run_all(cfg, rd, inp, a.threads)
        return 0
    if a.report:
        from .report import build
        print(build(cfg, rd))
        return 0
    from .stages import status
    print(json.dumps(status(cfg, rd), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
