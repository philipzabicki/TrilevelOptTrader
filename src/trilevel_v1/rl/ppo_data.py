"""Inputs of the PPO study (configs/rl_ppo_study_v1.json): environment config, training fragments of the whole
development, July replay segments, light row mapper and the standardised t136 signal table per seed."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from . import data as rldata
from . import hpo_data as HD
from . import hpo_v2 as V2

CFG = Path("configs/rl_ppo_study_v1.json")
T136_PILOT = rldata.RL_ROOT / "runs" / "t136_ppo_pilot_v1"
CONT_CFG = Path("configs/rl_t136_ppo_cont_v1.json")
HOLDOUT = "2026-08-01T00:00:00+00:00"
TRAIN_START = "2025-05-06T00:00:00+00:00"


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def scfg() -> dict:
    return _j(CFG)


def base_cfg() -> dict:
    """Window-study v2 config (fragments, segments, env base) + the continuous action domain of the t136 pilot."""
    c = copy.deepcopy(V2.cfg())
    c["research_parameters"]["continuous_actions"] = dict(_j(CONT_CFG)["user_decisions"]["engine_domain"])
    return c


def env_cfg() -> dict:
    env = dict(HD.env_config(base_cfg(), "central")["env"])
    env["liquidation_model"] = scfg()["user_decisions"]["engine"]["liquidation_model"]
    return env


def train_fragments() -> list[str]:
    c = base_cfg()
    return HD.block_fragments(c, HD.train_fragments(c), "final")


def segments() -> list[dict]:
    return HD.segments(base_cfg(), "jul")


class Rows:
    """Row mapper of features2 without its 354-column table: last row available at an observation time."""

    def __init__(self):
        root = rldata.RL_ROOT / "features2"
        self.meta = _j(root / "meta.json")
        with np.load(root / "features.npz") as z:
            self.minute = z["minute_start_ns"]
            self.avail = z["avail_ns"]
        self.n_dev = int(self.meta["dev_rows"])

    def rows(self, t_obs):
        r = np.searchsorted(self.avail, np.asarray(t_obs, np.int64), side="right") - 1
        if (r < 0).any():
            raise ValueError("observation before the first available feature row")
        return r


def load_vectors(seed: int) -> np.ndarray:
    """t136 vectors of the first pilot (read only, sha-checked against its vectors.json): [dev_rows, 87], row 0 NaN."""
    rec = _j(T136_PILOT / "vectors.json")["seeds"][str(seed)]
    with np.load(T136_PILOT / "t136_vectors" / f"s{seed}.npz") as z:
        V = z["V"]
    if hashlib.sha256(np.ascontiguousarray(V).tobytes()).hexdigest() != rec["V_sha256"]:
        raise RuntimeError(f"t136 vectors s{seed}: sha differs from the first pilot's vectors.json")
    return V, rec


def signal_table(seed: int, rows: Rows) -> tuple[np.ndarray, dict]:
    """Standardised 87 t136 signals: mean / std per column over the rows of the training range [2025-05-06,
    2026-08-01) available before its end (the vectors of those rows use features rows r-1 and r only)."""
    V, rec = load_vectors(seed)
    if V.shape[0] != rows.n_dev:
        raise RuntimeError("vector rows != development rows")
    lo = int(HD.utc(TRAIN_START).timestamp()) * rldata.NS
    hi = int(HD.utc(HOLDOUT).timestamp()) * rldata.NS
    sel = np.flatnonzero((rows.minute[:rows.n_dev] >= lo) & (rows.avail[:rows.n_dev] <= hi))
    sel = sel[sel >= 1]
    X = V[sel].astype(np.float64)
    if not np.isfinite(X).all():
        raise RuntimeError("non-finite t136 values inside the training range")
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = ((V.astype(np.float64) - mu) / sd).astype(np.float32)
    info = {"seed": seed, "vectors_sha256": rec["V_sha256"], "t136_checkpoint": rec.get("checkpoint"),
            "t136_checkpoint_sha256": rec.get("checkpoint_sha256"), "scaler_rows": [int(sel[0]), int(sel[-1])],
            "scaler_n": int(sel.size), "mean_sha256": hashlib.sha256(mu.tobytes()).hexdigest()[:16],
            "std_sha256": hashlib.sha256(sd.tobytes()).hexdigest()[:16],
            "table_sha256": hashlib.sha256(np.ascontiguousarray(Z).tobytes()).hexdigest()}
    return Z, info
