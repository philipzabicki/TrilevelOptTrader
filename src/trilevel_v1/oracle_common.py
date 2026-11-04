"""Shared helpers of the Oracle V1 stages: paths, hashes for manifests/cache keys, config files."""
from __future__ import annotations

import hashlib
import json
import platform
from importlib import metadata
from pathlib import Path

import numpy as np

from hlhist import config
from hlhist.fees import SCHEDULE_PATH
from hlhist.io import sha256_file

from .market import Market

CONFIG_DIR = config.REPO_ROOT / "configs"
CODE_FILES = ("market.py", "oracle_solver.py", "oracle_targets.py", "replay.py", "sizing.py", "costs.py", "sim.py",
              "config.py", "benchmark.py", "features_v1.py", "student.py", "population.py", "pareto.py")
DEPS = ("numpy", "polars", "numba", "lightgbm", "pandas", "pyarrow", "scipy", "matplotlib")


def results_root() -> Path:
    return config.DATA_ROOT.parent / "results" / "oracle_v1"


def report_dirs(name: str) -> tuple[Path, Path, Path]:
    rep = config.REPO_ROOT / "reports"
    fig, tab = rep / "figures" / name, rep / "tables" / name
    fig.mkdir(parents=True, exist_ok=True)
    tab.mkdir(parents=True, exist_ok=True)
    return rep, fig, tab


def load_config(name: str) -> dict:
    return json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))


def config_hash(name: str) -> str:
    return sha256_file(CONFIG_DIR / name)[:16]


def code_hash() -> str:
    h = hashlib.sha256()
    base = Path(__file__).parent
    for f in CODE_FILES:
        p = base / f
        if p.exists():
            h.update(f.encode())
            h.update(p.read_bytes())
    h.update(SCHEDULE_PATH.read_bytes())
    return h.hexdigest()[:16]


def data_hash(m: Market) -> str:
    """Content hash of the frozen arrays (bars + settlements + funding reference prices)."""
    h = hashlib.sha256()
    for a in (m.t_ns, m.open, m.high, m.low, m.close, m.valid, m.volume_btc, m.taker_buy_volume_btc,
              m.settle_ns, m.rate, m.ref_px, m.ref_src):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def deps() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for d in DEPS:
        try:
            out[d] = metadata.version(d)
        except metadata.PackageNotFoundError:
            out[d] = None
    return out


def deps_hash() -> str:
    return hashlib.sha256(json.dumps(deps(), sort_keys=True).encode()).hexdigest()[:16]


def git_commit() -> str:
    from hlhist.ohlcv_profile import git_commit as gc
    return gc()


def ns_to_iso(ns: int) -> str:
    return str(np.datetime64(int(ns), "ns").astype("datetime64[s]")) + "Z"


def iso_to_ns(s: str) -> int:
    return int(np.datetime64(s.replace("Z", "").replace("+00:00", "")).astype("datetime64[ns]").astype(np.int64))
