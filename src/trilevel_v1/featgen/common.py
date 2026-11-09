"""Shared pieces of the feature-generator stage: versions / hashes, resource meters, development context, feature
store (contract §6-§9). Development data only: OHLCV / BASE rows before 2026-08-01 and the calibration target table
(data.dev_end_index); the registered holdout is never loaded here."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_parquet

from . import data, loss, registry

FEATGEN_DIR = Path(__file__).resolve().parent
# modules that compute features, targets, references, scores and decisions (reports / audits excluded)
COMPUTE_MODULES = ("common.py", "data.py", "indicators.py", "loss.py", "ma.py", "probe.py", "profiles.py",
                   "reference.py", "registry.py", "seqsearch.py", "state.py")


# v4 campaign: modules that determine proposals, generated columns, scores and decisions ("score" part) and modules that
# only schedule / checkpoint / export ("execution" part; a change there never changes a score or a proposal)
V4_SCORE_MODULES = ("common.py", "data.py", "indicators.py", "loss.py", "ma.py", "profiles.py", "reference.py",
                    "registry.py", "state.py", "gen3.py", "metric3.py", "metric4.py", "opt4.py", "tpe3.py",
                    "study4.py", "search4.py")
V4_EXEC_MODULES = ("eval4.py", "campaign4.py")


def module_hash(modules) -> str:
    h = hashlib.sha1()
    for p in sorted(FEATGEN_DIR / m for m in modules):
        h.update(p.name.encode())
        h.update(p.read_bytes().replace(bytes([13, 10]), bytes([10])))
    return h.hexdigest()[:16]


def code_hash() -> str:
    h = hashlib.sha1()
    for p in sorted(FEATGEN_DIR / m for m in COMPUTE_MODULES):
        h.update(p.name.encode())
        h.update(p.read_bytes().replace(bytes([13, 10]), bytes([10])))   # independent of the git EOL checkout
    return h.hexdigest()[:16]


def config_hash(cfg) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def array_hash(*arrs) -> str:
    h = hashlib.sha1()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


class PeakRSS:
    def __init__(self, every=0.25):
        import psutil
        self.p = psutil.Process()
        self.peak = self.p.memory_info().rss
        self._stop = False
        self.t = threading.Thread(target=self._run, daemon=True, args=(every,))
        self.t.start()

    def _run(self, every):
        while not self._stop:
            self.peak = max(self.peak, self.p.memory_info().rss)
            time.sleep(every)

    def gb(self):
        self.peak = max(self.peak, self.p.memory_info().rss)
        return self.peak / 1e9

    def stop(self):
        self._stop = True


class Timers(dict):
    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()

    def add(self, k, dt):
        with self._lock:
            self[k] = self.get(k, 0.0) + dt


class SharedDev:
    """Development OHLCV and BASE (rows before 2026-08-01 only), read once; arrays are made read-only so that the
    Oracles / generators sharing them cannot modify them."""

    def __init__(self):
        self.ohlcv = data.load_ohlcv(dev_only=True)
        self.base_names, self.base_x, self.bmeta = data.load_base(dev_only=True)
        for a in list(self.ohlcv.values()) + [self.base_x]:
            a.setflags(write=False)


class DevContext:
    """Development arrays of one Oracle: OHLCV / BASE (dev rows), calibration targets, fixed blocks and mask."""

    def __init__(self, oracle: str, cfg: dict, shared: "SharedDev | None" = None):
        """shared: development OHLCV / BASE loaded once per process (campaign: one read-only copy for every Oracle)."""
        self.cfg = cfg
        self.oracle = oracle
        d = cfg["data"]
        if shared is None:
            shared = SharedDev()
        self.ohlcv = shared.ohlcv
        self.base_names, self.base_x, bmeta = shared.base_names, shared.base_x, shared.bmeta
        if not np.array_equal(bmeta["minute_start_ns"], self.ohlcv["minute_start_ns"]):
            raise RuntimeError("BASE grid != OHLCV grid")
        self.base_meta = {k: v for k, v in bmeta.items() if k != "minute_start_ns"}
        self.dev = data.load_targets(d["dev_period"], oracle)
        self.n = self.dev["n"]
        if self.n != len(self.ohlcv["close"]):
            raise RuntimeError(f"calibration rows {self.n} != dev grid rows {len(self.ohlcv['close'])}")
        self.burn = int(cfg["warmup"]["burn_in_minutes"])
        self.B = int(d["blocks"])
        self.embargo = int(d["embargo_minutes"])
        self.block_edges = np.linspace(self.burn, self.n, self.B + 1).astype(np.int64)
        blk = np.full(self.n, -1, np.int64)
        for b in range(self.B):
            blk[self.block_edges[b]:self.block_edges[b + 1]] = b
        blk[~self.dev["decision"]] = -1
        self.block = blk                       # FIXED evaluation mask: identical for every candidate
        self.prob = loss.problem(self.dev)
        rem_days = np.maximum((self.n - np.arange(self.n)) / 1440.0, 1.0 / 1440.0)
        self.state_x = np.column_stack([self.dev["state_side"], self.dev["state_hold_left"],
                                        self.dev["state_left"] / rem_days])
        self.state_names = ["state_side", "state_hold_left", "budget_rate"]
        self.stratum = np.clip(self.dev["state_side"].astype(np.int64) + 1, 0, 2)
        self.cols = {k: self.ohlcv[k] for k in ("open", "high", "low", "close", "volume")}
        self.mask_hash = array_hash(self.block, self.prob["m"])
        self.versions = {
            "targets_dev_sha256": self.dev["targets_sha256"], "targets_schema": self.dev["schema_version"],
            "epsilon_semantics": self.dev["epsilon_semantics"], "base": self.base_meta["schema_version"],
            "base_code_id": self.base_meta["code_id"],
            "bars": json.loads((data.ROOT / "configs/base_features.json").read_text())["input"]["bar_version"],
            "featgen_code": code_hash(), "config": config_hash(cfg), "semantics": cfg["semantics"],
            "K_dev": self.dev["K"], "h_min": self.dev["h_min"], "dev_rows": self.n, "mask_hash": self.mask_hash}


class FeatureStore:
    """Target-independent materialised feature columns on the dev rows (shared by Oracles; scores stay per Oracle).
    Key = registry key (family, canonical params, semantics); the meta file records rows and the anchor."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def get(self, family, params, cols: dict) -> np.ndarray:
        k = registry.key(family, params)
        f = self.root / f"{k}.parquet"
        n = cols["close"].shape[0]
        if f.exists():
            meta = json.loads((self.root / f"{k}.json").read_text())
            df = pl.read_parquet(f)
            if meta["canonical"] != registry.canonical(family, params) or df.height != n:
                raise RuntimeError(f"feature store entry {k} does not match its spec")
            return df.to_numpy()
        x = registry.make(family, params).run(cols)
        names = registry.column_names(family, params)
        atomic_write_parquet(pl.DataFrame({nm: x[:, j] for j, nm in enumerate(names)}), f)
        atomic_write_json({"canonical": registry.canonical(family, params), "columns": names, "rows": n,
                           "anchor_row": 0, "sha1": array_hash(x)}, self.root / f"{k}.json")
        return x
