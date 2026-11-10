"""Paths, frozen plan, version keys and the cached evaluation market of the simple-Student run."""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json, sha256_file

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "simple_students_v1.json"
STUDENTS_DIR = Path(__file__).resolve().parent
# modules that determine models, decisions and booked results (report / orchestration excluded)
COMPUTE_MODULES = ("students/common.py", "students/models.py", "students/policy.py", "students/pipeline.py",
                   "replay.py", "oracle_budget.py", "oracle_solver.py", "market.py", "sizing.py", "costs.py",
                   "sim.py", "config.py", "oracle_action_targets.py", "featgen/gen3.py", "featgen/indicators.py",
                   "featgen/profiles.py", "featgen/ma.py", "featgen/registry.py", "featgen/state.py",
                   "featgen/data.py")
ARMS = ("BASE", "BASEPLUS")
MODELS = ("ridge", "lgbm7", "lgbm15")
CONTROL = "f0_h0"
MARKET_FIELDS = ("t_ns", "open", "high", "low", "close", "valid", "volume_btc", "taker_buy_volume_btc", "trade_count",
                 "settle_ns", "rate", "ref_px", "ref_src", "ref_after_gap")


def load_config() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def iso_to_ns(s: str) -> int:
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1e9)


def ns_iso(ns: int) -> str:
    return datetime.fromtimestamp(int(ns) / 1e9, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def code_hash() -> str:
    h = hashlib.sha1()
    base = STUDENTS_DIR.parent
    for m in COMPUTE_MODULES:
        h.update(m.encode())
        h.update((base / m).read_bytes().replace(b"\r\n", b"\n"))
    from hlhist.fees import SCHEDULE_PATH
    h.update(SCHEDULE_PATH.read_bytes())
    return h.hexdigest()[:16]


def variant_id(oracle: str, arm: str, model: str) -> str:
    return f"{oracle}__{arm}__{model}"


def campaign_dir(cfg: dict) -> Path:
    return ROOT / cfg["inputs"]["feature_campaign_root"] / cfg["inputs"]["feature_campaign_id"]


def K_eval(f, D_days) -> int | None:
    from fractions import Fraction
    if f is None:
        return None
    return int(math.floor(Fraction(str(f)) * Fraction(D_days)))


def eval_bounds(cfg: dict) -> tuple[int, int, int]:
    """(grid index of eval start, grid index of eval end, warmup end index) on the frozen minute grid."""
    t = cfg["time"]
    g0 = iso_to_ns(t["grid_start"])
    i0 = (iso_to_ns(t["eval_start"]) - g0) // 60_000_000_000
    i1 = (iso_to_ns(t["eval_end_exclusive"]) - g0) // 60_000_000_000
    w = int(t["warmup_minutes"])
    if g0 + w * 60_000_000_000 != iso_to_ns(t["train_start"]):
        raise RuntimeError("train_start != grid_start + warmup")
    if t["train_end_exclusive"] != t["eval_start"]:
        raise RuntimeError("train end != eval start")
    return int(i0), int(i1), w


# ------------------------------------------------------------------------------------------------ eval market cache
def save_eval_market(m, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **{k: getattr(m, k) for k in MARKET_FIELDS},
             meta=np.frombuffer(json.dumps(m.meta, default=str, sort_keys=True).encode(), dtype=np.uint8))
    os.replace(tmp, path)


def load_eval_market(path: Path):
    from ..market import Market
    with np.load(path, allow_pickle=False) as z:
        kw = {k: z[k].copy() for k in MARKET_FIELDS}
        meta = json.loads(bytes(z["meta"]).decode())
    return Market(**kw, meta=meta)


_GRID = {}


def eval_grid(run_dir: Path):
    """(Market, Horizon, Grid) of the evaluation period from the run cache (one per process)."""
    key = str(run_dir)
    if key not in _GRID:
        from .. import oracle_budget as ob
        from ..market import horizon
        m = load_eval_market(run_dir / "eval_market.npz")
        hz = horizon(m)
        _GRID[key] = (m, hz, ob.prepare(hz))
    return _GRID[key]


def write_status(run_dir: Path, **kw) -> None:
    p = run_dir / "status.json"
    st = json.loads(p.read_text()) if p.exists() else {}
    st.update(kw, updated=datetime.now(timezone.utc).isoformat())
    atomic_write_json(st, p)


def sha(p: Path) -> str:
    return sha256_file(p)
