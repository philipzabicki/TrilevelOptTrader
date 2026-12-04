"""Data plan of the window study (rl_window_hpo_v1): training fragments per block, common evaluation segments, the
continuous evaluation fragments and the per-block standardised feature table.

Training fragments: 7-day blocks of rl.taker.blocks between the cuts of the config (so that no fragment crosses a
block start), from the training start; days with more than 1 h without mark / oracle are left out (rl.taker
.mark_gap_days) and fragments without any S3 snapshot are dropped (rl.taker._has_snapshots). A block trains on the
fragments that end at or before its start.

Evaluation segments: the block's UTC days minus the same mark-gap days, as runs of consecutive days. Each segment is one
continuous evaluation fragment (`eval_<block>_<k>`) from one hour before its start (book initialisation, history only)
to its end; the fragment carries `t_end_ns` = the segment end so the account runs to the last minute.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from . import data as rldata
from . import taker

NS = rldata.NS
NS_MIN = 60 * NS
CFG = Path("configs/rl_window_hpo_v1.json")
ACCOUNT_DROP = "episode_progress"


def load_cfg(path: Path = CFG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def utc(s: str) -> dt.datetime:
    return rldata._utc(s)


def train_fragments(cfg: dict) -> list[dict]:
    rp = cfg["research_parameters"]
    cuts = [rp["train_start"]] + rp["fragment_cuts"]
    gaps = set(taker.mark_gap_days(cuts[0], cuts[-1]))
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        out += taker.blocks(a, b, int(rp["fragment_days"]), gaps)
    keep = [f for f in out if taker._has_snapshots(f)]
    return keep


def block_fragments(cfg: dict, frags: list[dict], block: str) -> list[str]:
    """Training fragments of an evaluation block (end <= block start) or of the final training ("final": all)."""
    if block == "final":
        end = utc(cfg["blocks"]["holdout"]["start"])
    else:
        end = utc(cfg["blocks"][block]["start"])
    return [f["name"] for f in frags if utc(f["end"]) <= end]


def mark_edge_gap_days(start: str, end: str, max_gap_s: float = taker.MARK_GAP_MIN_S) -> list[str]:
    """UTC days whose first mark snapshot comes more than `max_gap_s` after 00:00 or whose last one more than
    `max_gap_s` before 24:00 (truncated asset_ctxs files at the end of the source range are not gaps between two
    snapshots, so taker.mark_gap_days does not see them)."""
    import polars as pl
    out = []
    d = utc(start).date()
    while d < utc(end).date():
        p = rldata.MARKET_ROOT / "BTC" / "oracle" / f"asset_ctxs_{d:%Y%m%d}.parquet"
        s = int(dt.datetime.combine(d, dt.time(), dt.timezone.utc).timestamp()) * NS
        if not p.exists():
            out.append(d.isoformat())
        else:
            t = pl.read_parquet(p, columns=["time"])["time"].dt.epoch("ns").sort().to_numpy()
            t = t[(t >= s) & (t < s + 86400 * NS)]
            if t.size == 0 or t[0] - s > max_gap_s * NS or s + 86400 * NS - t[-1] > max_gap_s * NS:
                out.append(d.isoformat())
        d += dt.timedelta(days=1)
    return out


def excluded_days(start: str, end: str) -> dict:
    a = set(taker.mark_gap_days(start, end))
    b = set(mark_edge_gap_days(start, end))
    return {"mark_gap_inside_day": sorted(a), "mark_missing_at_day_edge": sorted(b - a), "all": sorted(a | b)}


def segments(cfg: dict, block: str) -> list[dict]:
    b = cfg["blocks"][block]
    gaps = set(excluded_days(b["start"], b["end"])["all"])
    runs = taker.blocks(b["start"], b["end"], 10_000, gaps)
    return [{"name": f"eval_{block}_{k}", "start": r["start"], "end": r["end"],
             "days": (utc(r["end"]) - utc(r["start"])).total_seconds() / 86400.0} for k, r in enumerate(runs)]


def build_eval_fragment(seg: dict, holdout: bool = False) -> Path:
    s, e = utc(seg["start"]), utc(seg["end"])
    d = rldata.RL_ROOT / "fragments" / seg["name"]
    if (d / "meta.json").exists():
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if m.get("segment") == [seg["start"], seg["end"]] and m.get("seed_book_days") == 30:
            return d
    p = rldata.build_fragment(s - dt.timedelta(hours=1), e, seg["name"], daily=True, allow_holdout=holdout,
                              fund_start=s, seed_book_days=30)
    m = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    m["t_end_ns"] = int(e.timestamp()) * NS
    m["segment"] = [seg["start"], seg["end"]]
    m["seed_book_days"] = 30
    (p / "meta.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    return p


def account_columns(names: list[str]) -> list[int]:
    """Indices of the engine account block kept as policy input (everything except episode_progress)."""
    return [i for i, n in enumerate(names) if n != ACCOUNT_DROP]


def engine_account_names(env_cfg: dict) -> list[str]:
    from . import env as E
    return E.obs_names(env_cfg["obs_levels"], None, env_cfg.get("exec_model") == "cal",
                       env_cfg.get("policy_input"), env_cfg.get("action_set"))


def env_config(cfg: dict, exec_variant: str = "central") -> dict:
    """Environment config of the study: the base taker / SL-TP config with the USD reward."""
    from . import env as E
    base = E.load_config(cfg["base_config"], exec_variant=exec_variant)
    base["reward"] = {"module": "trilevel_v1.rl.reward", "name": "equity_delta_v1", "scale": 1.0}
    base.pop("features", None)
    a = cfg.get("research_parameters", {}).get("action_set")
    if a is not None:          # e.g. "taker_target" (rl_s00_budget_v1 action comparison); absent = base config's
        if base["env"].get("action_set") != "taker_tpsl" or a not in ("taker_tpsl", "taker_target"):
            raise ValueError(f"action_set override {a!r} on {base['env'].get('action_set')!r}")
        base["env"]["action_set"] = a
    ca = cfg.get("research_parameters", {}).get("continuous_actions")
    if ca is not None:         # continuous action space (cont_action); the grid keys are removed
        env = base["env"]
        if env.get("action_set") != "taker_tpsl":
            raise ValueError("continuous_actions needs action_set taker_tpsl")
        for k in ("size_fracs", "leverages", "sl_bps", "tp_bps"):
            env.pop(k, None)
        env["action_mode"] = "continuous"
        for k in ("lev_max", "size_frac_min", "sl_bps_min", "sl_bps_max", "tp_bps_min", "tp_bps_max"):
            env[k] = ca[k]
    return base


def scaler_range(cfg: dict, block: str) -> tuple[dt.datetime, dt.datetime]:
    s = utc(cfg["research_parameters"]["train_start"])
    e = utc(cfg["blocks"]["holdout" if block == "final" else block]["start"])
    return s, e


def window_ok(fs, t_obs: np.ndarray, W: int) -> np.ndarray:
    r = fs.rows(t_obs)
    return r - W + 1 >= 0
