"""Meta-study v9: Stage-1 seed ladder + integrated Stage-1 v2 selector (`rp-2.2`, diverse top-8, split val, full-pool Phase 2).

Built cleanly on top of `meta_ladder` / `meta7` / `meta6` without modifying any frozen v5–v8 modules,
so historical plan hashes stay 100% intact. Adds:
  - Stage-1 v2 selector (`featgen.stage1_v2.run`) and `rp-2.2` Student `BASE+` (`featgen.rp_norm.base_plus_v2`),
  - `gpu.lock` serialization around GPU fold training across concurrent seed runs,
  - per-fold `validation_ce` + atomic `fold{k}.json` persistence + `resources.json` logging,
  - off-C: temp / CUDA / Triton cache paths in child environments.

    python -m trilevel_v1.extopt.meta9 --plan | --status
    python -m trilevel_v1.extopt.meta9 --run --start --total N
    python -m trilevel_v1.extopt.meta9 --run [--total N]
    python -m trilevel_v1.extopt.meta9 --final
"""
from __future__ import annotations

import os
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from . import common as C, meta6 as B, meta7 as M7, meta_ladder as ML, run as R

CONFIG = C.ROOT / os.environ.get("TRILEVEL_META9_CONFIG", "configs/meta9_v1.json")
MODULE = "trilevel_v1.extopt.meta9"
VERSION = "meta9-1.0"

_ML_CODE_FILES = ML.code_files
_ML_PLAN = ML.plan
_ORIG_CHILD_ENV = B.child_env
_ORIG_SEED_RUN = B.seed_run
_ORIG_TRAIN = B.train_fold_all
_ORIG_SCORE = B.score_fold
_ORIG_BASE_PLUS = B.base_plus


def own() -> dict:
    o = C.jread(CONFIG)
    if o is None:
        raise FileNotFoundError(CONFIG)
    return o


def stage1_v2_exp() -> dict:
    exp = dict(own()["selector"]["stage1_v2"])
    if exp.get("engine") != "stage1_v2_rp22-1.0":
        raise ValueError(f"unexpected stage1_v2 engine: {exp.get('engine')!r}")
    return exp


def code_files() -> list[Path]:
    fg = C.ROOT / "src" / "trilevel_v1" / "featgen"
    extra = [
        Path(__file__),
        fg / "stage1_v2.py",
        fg / "rp_norm.py",
        fg / "pool_diversity.py",
        fg / "adaptive_rounds.py",
        fg / "budget_replay.py",
        fg / "shared_codes.py",
    ]
    seen = set()
    out = []
    for p in _ML_CODE_FILES() + extra:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def plan(cfg: dict, saved_startup=None) -> dict:
    p = _ML_PLAN(cfg, saved_startup)
    p["driver_version"] = VERSION
    p["stage1_v2"] = stage1_v2_exp()
    return p


def child_env(kind: str) -> dict:
    env = _ORIG_CHILD_ENV(kind)
    env["TEMP"] = str(C.ROOT / ".cache/tmp")
    env["TMP"] = str(C.ROOT / ".cache/tmp")
    env["CUDA_CACHE_PATH"] = str(C.ROOT / ".cache/cuda")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(C.ROOT / ".cache/torchinductor")
    env["TRITON_CACHE_DIR"] = str(C.ROOT / ".cache/triton")
    return env


def seed_run_v2(name: str, seed: int, device: str = "cuda") -> dict:
    """Drop-in replacement for meta6.seed_run using Stage-1 v2 (`rp-2.2`), gpu.lock, and Val CE logging."""
    import psutil
    import torch
    from hlhist import array_cache
    from . import meta5 as M
    from ..featgen import rounds6, rp_norm, stage1_v2

    cfg = B.config()
    exp = stage1_v2_exp()
    tr = next(t for t in R.load_ledger(cfg)["trials"] if t["name"] == name)
    tid = tr["teacher_id"]
    dest = B.seed_dir(cfg, tid, int(seed))
    old = B.seed_result(cfg, tid, int(seed))
    if old:
        return old

    restored = None
    sel_rounds = dest / "selection/rounds.json"
    if sel_rounds.exists():
        rec = C.jread(sel_rounds)
        if rec and rec.get("complete") and rec.get("engine") == stage1_v2.VERSION:
            restored = rec

    orig_run_rounds = rounds6.run_rounds
    orig_write_npz = array_cache.write_npz
    gpu_lock_path = C.run_dir(cfg) / "gpu.lock"
    gpu_wait = None
    fold_records: dict[int, dict] = {}

    def training(cfg_, grid, data, X, names, q, fold, s, dev_):
        nonlocal gpu_wait
        k = int(fold["fold"])
        record = C.jread(dest / f"fold{k}.json")
        if record and (dest / f"fold{k}.npz").exists() and record.get("admissible") is not None:
            return {"saved": record}
        if gpu_wait is None:
            t0 = time.perf_counter()
            locks.enter_context(C.file_lock(gpu_lock_path, wait=True))
            gpu_wait = time.perf_counter() - t0
        st = _ORIG_TRAIN(cfg_, grid, data, X, names, q, fold, s, dev_)
        rows = M._score_rows(grid, data, st["v0"], st["v1"], len(q))
        st["validation"] = (rows - st["rows0"], q[rows])
        return st

    def scoring(engine, st, k, rules, threads):
        if "saved" in st:
            with np.load(dest / f"fold{k}.npz", allow_pickle=False) as arr:
                arrays = dict(arr)
            rec = st["saved"]
            trades = arrays["val_trades"] if rec["admissible"] else None
            return dict(rec=rec, arrays=arrays, val_trades=trades[trades[:, 0] == 0, 4] if trades is not None else None)
        res = _ORIG_SCORE(engine, st, k, rules, threads)
        rec = res["rec"]
        if rec["chosen"]:
            rows, labels = st["validation"]
            logits = st["checkpoints"][rec["chosen"]["ci"]]["scores"][rows]
            ce = M._soft_ce(logits, labels)
            if not len(ce) or not np.isfinite(ce).all():
                raise ValueError("invalid validation loss")
            rec.update(validation_ce=float(ce.mean()), validation_rows=len(ce))
        fold_records[int(k)] = rec
        return res

    def save_arrays(path, arrays, *args, **kwargs):
        ok = orig_write_npz(path, arrays, *args, **kwargs)
        if ok and path.parent == dest and path.stem.startswith("fold"):
            k = int(path.stem[4:])
            if k in fold_records:
                C.jwrite(fold_records.pop(k), path.with_suffix(".json"))
        return ok

    rounds6.run_rounds = lambda ctx, sel, s, path: stage1_v2.run(ctx, sel, s, path, exp)
    B.base_plus = rp_norm.base_plus_v2
    B.train_fold_all = training
    B.score_fold = scoring
    array_cache.write_npz = save_arrays
    try:
        with ExitStack() as locks:
            r = _ORIG_SEED_RUN(name, int(seed), device=device)
            r["rp_semantics"] = exp["rp_semantics"]
            r["stage1_v2"] = stage1_v2.VERSION
            if restored:
                timing = r["timing"]
                timing["selection_s"] = round(restored["wall_s_session"], 1)
                timing["resumed_session_s"] = timing["total_s"]
                timing["total_s"] = round(timing["total_s"] + timing["selection_s"], 1)
                r["reused_selection"] = True
            C.jwrite(r, dest / "result.json")
            C.jwrite(
                dict(
                    peak_rss=psutil.Process().memory_info().peak_wset,
                    gpu_wait_s=gpu_wait,
                    cuda_reserved=torch.cuda.max_memory_reserved(),
                    device=torch.cuda.get_device_name(),
                    complete=r["complete"],
                ),
                dest / "resources.json",
            )
            return r
    finally:
        rounds6.run_rounds = orig_run_rounds
        B.base_plus = _ORIG_BASE_PLUS
        B.train_fold_all = _ORIG_TRAIN
        B.score_fold = _ORIG_SCORE
        array_cache.write_npz = orig_write_npz


def configure() -> None:
    ML.CONFIG = CONFIG
    ML.configure()
    B.CONFIG = CONFIG
    B.MODULE = MODULE
    B.VERSION = VERSION
    B.own = own
    M7.own = own
    ML.own = own
    M7.CONFIG = CONFIG
    B.code_files = code_files
    M7.code_files = code_files
    ML.code_files = code_files
    B.plan = plan
    B.child_env = child_env
    B.seed_run = seed_run_v2
    M7.reuse_v6 = ML.reuse_none
    B.run = ML.run
    B.final = ML.final


def main(argv=None) -> int:
    import sys
    configure()
    argv = sys.argv[1:] if argv is None else list(argv)
    return B.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
