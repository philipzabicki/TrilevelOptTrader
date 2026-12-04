"""Continuous evaluation of frozen policies (rl_window_hpo_v1).

One account from 100 USDC per common segment of a block: capital, position, leverage and active SL / TP carry over
every hour, day and data-file boundary inside the segment (one evaluation fragment per segment, nominal end = segment
end). The policy is deterministic (mode of every action element). The segment ends with mtm_v2: an open position is
valued at the mark, never force-closed. data_limit_continue = true: an order the data cannot execute is not executed,
counted per reason, and the account goes on. Several policies run in lockstep on one engine batch (same market, one
slot per policy); each slot is driven only by its own policy.

Block result = sum over segments of ln(E_end / 100) / total segment days (FLAT = 0); an exhausted account (equity
< min_equity_terminate_usd) gives the worst result ln(min_equity / 100) / total days for that block.
"""
from __future__ import annotations

import datetime as dt
import math

import numpy as np
import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type

import hlsim

from . import cont_action as CA
from . import env as E
from . import hpo_data as HD
from .hpo_train import Obs

DEPTH_NO_DATA = 4
FIELDS = ("equity_after", "pos_after", "fees", "funding", "turnover", "liquidated", "sl_n", "tp_n", "data_limited",
          "data_limit_reason", "data_limit_lots", "act_reason", "depth_missing_lots", "fees_tpsl", "turnover_tpsl",
          "fees_liq", "act_fill_lots", "lev_after", "terminated", "bad_debt", "last_reject", "lev_reject",
          "sl_reject", "tp_reject", "act_status", "n_rejects", "sl_set", "tp_set", "sl_px_set", "tp_px_set",
          "mark_before", "act_req_lots", "lev_changed", "pos_act_after")


def segment_env_cfg(cfg: dict, seg: dict, exec_variant: str) -> dict:
    env = dict(HD.env_config(cfg, exec_variant)["env"])
    ms = (HD.utc(seg["end"]) - HD.utc(seg["start"])).total_seconds() * 1000.0
    env["episode_len_ms"] = ms
    env["data_limit_continue"] = True
    return env


@torch.no_grad()
def run_segment(cfg: dict, seg: dict, actors: list, fs, exec_variant: str, threads: int, device,
                market=None, record_actions: bool = False) -> dict:
    """actors: list of actor modules (None = FLAT: always no order, keep leverage / SL / TP)."""
    env_cfg = segment_env_cfg(cfg, seg, exec_variant)
    if market is None:
        market, _ = E.make_market(seg["name"])
    P = len(actors)
    core = hlsim.HlEnv(market, env_cfg, P, threads)
    obs = Obs(env_cfg, fs, device)
    t0 = int(HD.utc(seg["start"]).timestamp()) * HD.NS
    out = core.reset_at([t0] * P)
    n_steps = int(round(env_cfg["episode_len_ms"] / env_cfg["decision_interval_ms"]))
    rec = {k: np.zeros((P, n_steps), np.float64) for k in FIELDS}
    cont = CA.is_continuous(env_cfg)
    lev0 = 0 if cont else env_cfg["leverages"].index(env_cfg["leverages"][0])
    acts_log = [] if record_actions else None
    for k in range(n_steps):
        td = obs.td(out)
        acts = CA.flat_action(P) if cont else np.zeros((P, 4), np.int64)
        for i, a in enumerate(actors):
            if a is None:      # FLAT: no order, leverage stays at its reset value (index 0), no SL / TP
                if not cont:
                    acts[i] = [0, lev0, 0, 0]
                continue
            with set_exploration_type(ExplorationType.DETERMINISTIC):
                acts[i] = a(td[i:i + 1].clone(False))["action"].float().cpu().numpy()[0] if cont else \
                    a(td[i:i + 1].clone(False))["action"].cpu().numpy()[0]
        if acts_log is not None:
            acts_log.append(acts.copy())
        out = CA.engine_step(core, acts, env_cfg)
        for f in FIELDS:
            rec[f][:, k] = np.asarray(out[f], np.float64)
        if np.asarray(out["truncated"]).all() or (np.asarray(out["terminated"]) | np.asarray(out["truncated"])).all():
            rec = {f: v[:, :k + 1] for f, v in rec.items()}
            break
    res = summarise_segment(rec, env_cfg, seg)
    if acts_log is not None:
        res["actions"] = np.stack(acts_log, 1)          # [P, steps, K] as sent to the engine (before rounding)
        res["records"] = rec
    return res


def summarise_segment(rec: dict, env_cfg: dict, seg: dict) -> dict:
    e0 = float(env_cfg["equity0_usd"])
    eq = rec["equity_after"]
    P = eq.shape[0]
    term = rec["terminated"].astype(bool).any(1)
    # after the terminating step the engine returns empty step records (equity 0): keep the account up to that step
    last = np.where(term, rec["terminated"].astype(bool).argmax(1), eq.shape[1] - 1)
    eq = eq.copy()
    for i in range(P):
        eq[i, last[i] + 1:] = eq[i, last[i]]
        for f in FIELDS:
            if f not in ("equity_after", "terminated"):
                rec[f][i, last[i] + 1:] = 0.0
    e_end = eq[np.arange(P), last]
    peak = np.maximum.accumulate(np.concatenate([np.full((P, 1), e0), eq], 1), axis=1)[:, 1:]
    dd = 1.0 - eq / peak
    res = []
    for i in range(P):
        r = {"segment": seg["name"], "start": seg["start"], "end": seg["end"], "days": seg["days"],
             "equity_end": float(e_end[i]), "pnl_usd": float(e_end[i] - e0),
             "log_growth": float(math.log(max(e_end[i], 1e-12) / e0)), "exhausted": bool(term[i]),
             "max_drawdown": float(dd[i].max()), "turnover_usd": float(rec["turnover"][i].sum()),
             "fees_usd": float(rec["fees"][i].sum()), "funding_usd": float(rec["funding"][i].sum()),
             "liquidations": int(rec["liquidated"][i].sum()), "sl_exits": int(rec["sl_n"][i].sum()),
             "tp_exits": int(rec["tp_n"][i].sum()), "fees_tpsl_usd": float(rec["fees_tpsl"][i].sum()),
             "turnover_tpsl_usd": float(rec["turnover_tpsl"][i].sum()), "fees_liq_usd": float(rec["fees_liq"][i].sum()),
             "bad_debt_usd": float(rec["bad_debt"][i].sum()),
             "minutes_in_position": int((rec["pos_after"][i] != 0).sum()),
             # position sign changes from one step to the next (long <-> short within one decision; flat -> short
             # after long is not counted)
             "reversals": int((np.sign(rec["pos_after"][i][1:]) * np.sign(rec["pos_after"][i][:-1]) < 0).sum()),
             "position_changes": int((np.diff(np.concatenate([[0.0], rec["pos_after"][i]])) != 0).sum()),
             "data_limited_steps": int(rec["data_limited"][i].sum()),
             "data_limited_by_reason": {str(int(c)): int(((rec["data_limited"][i] > 0) & (rec["data_limit_reason"][i] == c)).sum())
                                        for c in np.unique(rec["data_limit_reason"][i][rec["data_limited"][i] > 0])},
             "data_limited_lots": float(rec["data_limit_lots"][i].sum()),
             "depth_no_data_orders": int((rec["act_reason"][i] == DEPTH_NO_DATA).sum()),
             "depth_missing_lots": float(rec["depth_missing_lots"][i].sum()),
             "steps": int(eq.shape[1]), "equity_curve": eq[i].astype(np.float32)}
        res.append(r)
    return {"per_policy": res}


def block_score(segs: list[dict], min_equity: float, e0: float) -> float:
    days = sum(s["days"] for s in segs)
    if any(s["exhausted"] for s in segs):
        return math.log(min_equity / e0) / days
    return sum(s["log_growth"] for s in segs) / days


def evaluate_block(cfg: dict, block: str, actors: list, fs, exec_variant: str = "central", threads: int = 14,
                   device=None) -> list[dict]:
    """Per actor: {"segments": [...], "score": block result}."""
    env = HD.env_config(cfg, exec_variant)["env"]
    out = [{"segments": []} for _ in actors]
    for seg in HD.segments(cfg, block):
        r = run_segment(cfg, seg, actors, fs, exec_variant, threads, device)
        for i, x in enumerate(r["per_policy"]):
            out[i]["segments"].append(x)
    for o in out:
        o["score"] = block_score(o["segments"], float(env["min_equity_terminate_usd"]), float(env["equity0_usd"]))
        o["pnl_usd"] = sum(s["pnl_usd"] for s in o["segments"])
    return out


def strip_curves(r: dict) -> dict:
    return {**r, "segments": [{k: v for k, v in s.items() if k != "equity_curve"} for s in r["segments"]]}
