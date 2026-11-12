"""Reference paths of the Oracles (labels / evaluation only; docs/student_market_only_contract.md §6, §11).

    train    mtm_v2 exact optimum of (K_calibration, h_eff) on the calibration period from FLAT / 10 000
    holdout  mtm_v2 exact optimum of (K_eval, h_eff) on [2026-08-01, 2026-11-03) from FLAT / 10 000
h_eff = max(1, h_min); K = None: unlimited. Reused from the v2 teacher (key checked) where it exists, otherwise
computed by students/teacher.reference (oracle_budget.solve_family, replay-checked) — a path, no Q table. The
reference is read only to build labels / to compare; the Student's trainer / predictor never receives it."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from .. import common as C
from .. import v2common as V

NAMES = {"train": "calibration", "holdout": "eval"}


def manifest(cfg: dict) -> dict:
    plan1 = json.loads((C.ROOT / cfg["inputs"]["v1_run"] / "plan.json").read_text())
    return plan1["oracles"]


def k_of(po: dict, p: str):
    return po["K_calibration"] if p == "train" else po["K_eval"]


def get(cfg: dict, grids, o: str, p: str, out: Path, threads: int, compute: bool = True) -> dict | None:
    """Reference of Oracle o on period p ('train' / 'holdout'): dict with trades, status, objective, source."""
    from ..teacher import _trades_of, reference
    po = manifest(cfg)[o]
    K, h = k_of(po, p), max(1, int(po["h_min"]))
    nm = NAMES[p]
    v2 = C.ROOT / cfg["inputs"]["v2_run"] / "B" / "teacher"
    fj, fp = v2 / f"ref_{nm}_{o}.json", v2 / f"ref_{nm}_{o}.parquet"
    if fj.exists() and fp.exists():
        r = json.loads(fj.read_text())
        if r["key"] != cfg["inputs"]["v2_teacher_key"] or not r["complete"] or r["K"] != K or r["h_eff"] != h:
            raise RuntimeError(f"v2 reference {nm}/{o}: key / K / h")
        return dict(r, trades=_trades_of(pl.read_parquet(fp)), source=str(fp.relative_to(C.ROOT)).replace("\\", "/"))
    out.mkdir(parents=True, exist_ok=True)
    key = V.code_hash(V.MOD_TEACHER)
    fj2 = out / f"ref_{nm}_{o}.json"
    if not compute:
        if not fj2.exists():
            return None
        r = json.loads(fj2.read_text())
        if r.get("key") != key or not r.get("complete"):
            return None
    g, hz = grids.g[p], grids.hz[p]
    r = reference(nm, o, g, hz, K, h, out, threads, key)
    if r["K"] != K or r["h_eff"] != h or r["terminal_semantics"] != "mtm_v2":
        raise RuntimeError(f"reference {nm}/{o}: K / h / terminal")
    return dict(r, source=str((out / f"ref_{nm}_{o}.parquet").relative_to(C.ROOT)).replace("\\", "/"))


def summary(r: dict) -> dict:
    return {k: r.get(k) for k in ("status", "K", "h_eff", "objective", "log_opt", "n_trades", "open_at_end",
                                  "terminal_semantics", "source", "seconds", "key")}


def net_return(r: dict, equity0: float) -> float:
    return float(r["objective"]) / float(equity0) - 1.0


def side_series(grids, p: str, r: dict) -> np.ndarray:
    from .labels import reference_side
    return reference_side(grids.g[p], r["trades"])
