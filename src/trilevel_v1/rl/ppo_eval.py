"""Deterministic replay of a frozen PPO actor on the common development segments (configs/rl_ppo_study_v1.json).

One account from 100 USDC per segment (the July segments of the earlier pilots), the same engine, costs, execution
model and liquidation model as the training; episode = the whole segment, data_limit_continue = true (as hpo_eval),
mtm_v2 end: an open position is valued at the mark, never force-closed. The segments of one actor run in lockstep: one
engine per segment, one batched forward per minute. The action is the mode of every element (masked argmax of the
categoricals, Beta modes) - ppo_nets.deterministic_action, checked against HybridActionDist.mode.

Closes (the zero-close rule): a step counts one close when the agent's order element takes a non-zero position to
zero or reverses it (old side closed), or when its SL / TP trigger closes the whole position; liquidations are counted
apart (market fill / vault takeover / gap settlement) and are not closes; the end of a segment is a valuation.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

import hlsim

from . import cont_action as CA
from . import env as E
from . import hpo_data as HD
from . import ppo_nets as PN
from .hpo_train import Obs

FIELDS = ("equity_before", "equity_after", "pos_before", "pos_after", "pos_act_before", "pos_act_after", "fees",
          "funding", "turnover", "liquidated", "liq_attempts", "liq_market_fills", "liq_market_lots", "liq_vault",
          "liq_vault_collateral", "liq_gap", "bad_debt", "liq_transfer", "fees_liq", "sl_n", "tp_n", "sl_fill_lots",
          "sl_req_lots", "tp_fill_lots", "tp_req_lots", "act_status", "act_fill_lots", "data_limited", "terminated",
          "lev_after", "realized", "exec_vs_mark", "pnl_move", "upnl_after")


def seg_env(env_cfg: dict, seg: dict) -> dict:
    env = dict(env_cfg)
    env["episode_len_ms"] = (HD.utc(seg["end"]) - HD.utc(seg["start"])).total_seconds() * 1000.0
    env["data_limit_continue"] = True
    return env


@torch.no_grad()
def replay(actor_net, segments: list[dict], env_cfg: dict, fs, device, threads: int = 4,
           record_actions: bool = False) -> list[dict]:
    """actor_net: ppo_nets.Net of the actor (eval mode) or None (FLAT). Returns per-segment record dicts."""
    envs = [seg_env(env_cfg, s) for s in segments]
    cores = [hlsim.HlEnv(E.make_market(s["name"])[0], e, 1, threads) for s, e in zip(segments, envs)]
    obs = Obs(envs[0], fs, device)
    n_steps = [int(round(e["episode_len_ms"] / e["decision_interval_ms"])) for e in envs]
    outs = [c.reset_at([int(HD.utc(s["start"]).timestamp()) * HD.NS]) for c, s in zip(cores, segments)]
    rec = [{f: np.zeros(n, np.float64) for f in FIELDS} for n in n_steps]
    acts = [np.zeros((n, 7), np.float32) for n in n_steps] if record_actions else None
    done = [False] * len(cores)
    last = list(n_steps)
    flat = CA.flat_action(1)
    for k in range(max(n_steps)):
        live = [i for i in range(len(cores)) if not done[i] and k < n_steps[i]]
        if not live:
            break
        if actor_net is None:
            a = np.repeat(flat, len(live), 0)
        else:
            tds = [obs.td(outs[i]) for i in live]
            fi = torch.cat([t["feat_idx"] for t in tds])
            ac = torch.cat([t["account"] for t in tds])
            mk = {m: torch.cat([t[m] for t in tds]) for m in ("action_mask", "lev_mask", "sl_mask", "tp_mask")}
            a = PN.deterministic_action(actor_net, fi, ac, mk).float().cpu().numpy()
        for j, i in enumerate(live):
            o = CA.step(cores[i], a[j:j + 1], CA.spec(envs[i]))
            outs[i] = o
            for f in FIELDS:
                rec[i][f][k] = float(np.asarray(o[f])[0])
            if acts is not None:
                acts[i][k] = a[j]
            if bool(np.asarray(o["terminated"])[0]) or bool(np.asarray(o["truncated"])[0]):
                done[i] = True
                last[i] = k + 1
    res = []
    for i, s in enumerate(segments):
        r = {f: v[:last[i]] for f, v in rec[i].items()}
        x = summarise(r, envs[i], s)
        if acts is not None:
            x["actions"] = acts[i][:last[i]]
            x["records"] = r
        res.append(x)
    return res


def closes(r: dict) -> dict:
    pb, pa = r["pos_act_before"], r["pos_act_after"]
    agent = (pb != 0) & ((pa == 0) | (np.sign(pa) * np.sign(pb) < 0))
    trig = ((r["sl_n"] > 0) & (r["sl_fill_lots"] > 0) & (r["sl_fill_lots"] >= r["sl_req_lots"])) | \
           ((r["tp_n"] > 0) & (r["tp_fill_lots"] > 0) & (r["tp_fill_lots"] >= r["tp_req_lots"]))
    trig = trig & (r["pos_after"] == 0) & ~agent
    return {"closes": int(agent.sum() + trig.sum()), "closes_agent": int(agent.sum()), "closes_trigger": int(trig.sum()),
            "reversals": int(((pb != 0) & (np.sign(pa) * np.sign(pb) < 0)).sum())}


def summarise(r: dict, env: dict, seg: dict) -> dict:
    e0 = float(env["equity0_usd"])
    eq = r["equity_after"]
    n = len(eq)
    e_end = float(eq[-1]) if n else e0
    out = {"segment": seg["name"], "start": seg["start"], "end": seg["end"], "days": seg["days"], "steps": n,
           "equity_end": e_end, "pnl_usd": e_end - e0, "exhausted": bool(r["terminated"][-1]) if n else False,
           "fees_usd": float(r["fees"].sum()), "funding_usd": float(r["funding"].sum()),
           "turnover_usd": float(r["turnover"].sum()), "minutes_in_position": int((r["pos_after"] != 0).sum()),
           "liquidations": int(r["liquidated"].sum()), "liq_attempts": int(r["liq_attempts"].sum()),
           "liq_market_fills": int(r["liq_market_fills"].sum()), "liq_vault": int(r["liq_vault"].sum()),
           "liq_gap": int(r["liq_gap"].sum()), "bad_debt_usd": float(r["bad_debt"].sum()),
           "sl_exits": int(r["sl_n"].sum()), "tp_exits": int(r["tp_n"].sum()),
           "data_limited_steps": int(r["data_limited"].sum()),
           "reward_sum_usd": float((r["equity_after"] - r["equity_before"]).sum()), **closes(r)}
    peak = np.maximum.accumulate(np.concatenate([[e0], eq]))[1:] if n else np.array([e0])
    out["max_drawdown"] = float((1.0 - (eq / peak)).max()) if n else 0.0
    # daily equity at the end of every whole UTC day of the segment (start at 00:00): returns for Sharpe / Sortino
    d_end = np.arange(1440, n + 1, 1440) - 1
    days_eq = np.concatenate([[e0], eq[d_end]]) if n else np.array([e0])
    out["daily_returns"] = (days_eq[1:] / days_eq[:-1] - 1.0).tolist()
    return out


def ratios(daily: list[float]) -> dict:
    x = np.asarray(daily, np.float64)
    if x.size < 2:
        return {"sharpe": None, "sortino": None}
    sd = x.std(ddof=1)
    dn = math.sqrt(float(np.mean(np.minimum(x, 0.0) ** 2)))
    return {"sharpe": float(x.mean() / sd * math.sqrt(365)) if sd > 0 else None,
            "sortino": float(x.mean() / dn * math.sqrt(365)) if dn > 0 else None}


def aggregate(segs: list[dict]) -> dict:
    d = [x for s in segs for x in s["daily_returns"]]
    keys = ("pnl_usd", "fees_usd", "funding_usd", "turnover_usd", "minutes_in_position", "liquidations",
            "liq_market_fills", "liq_vault", "liq_gap", "bad_debt_usd", "closes", "closes_agent", "closes_trigger",
            "reversals", "sl_exits", "tp_exits", "data_limited_steps", "steps")
    out = {k: sum(s[k] for s in segs) for k in keys}
    out["exhausted_segments"] = sum(s["exhausted"] for s in segs)
    out["time_in_position"] = out["minutes_in_position"] / max(1, out["steps"])
    out.update(ratios(d))
    out["segments"] = [{k: v for k, v in s.items() if k != "daily_returns"} for s in segs]
    out["daily_returns"] = d
    return out


def evaluate_ckpt(path, tab: PN.SignalTable, segments, env_cfg, fs, device, threads=4) -> dict:
    st = torch.load(path, map_location="cpu", weights_only=False)
    holder = PN._Holder(tab)
    net = PN.Net(st["P"]["actor"], tab.F, CA.sizes(st["cont_spec"]), holder).to(device)
    net.load_state_dict(_actor_net_state(st["actor"]))
    net.eval()
    t0 = time.perf_counter()
    segs = replay(net, segments, env_cfg, fs, device, threads)
    out = aggregate(segs)
    out["eval_s"] = round(time.perf_counter() - t0, 1)
    return out


def _actor_net_state(actor_sd: dict) -> dict:
    """State dict of the inner ppo_nets.Net from a ProbabilisticActor state dict (keys ...module.<net key>)."""
    out = {}
    for k, v in actor_sd.items():
        parts = k.split(".")
        # ProbabilisticActor -> module[0] = TensorDictModule -> .module = Net
        i = parts.index("module", 1) if parts[0] == "module" else 0
        out[".".join(parts[i + 1:])] = v
    return out
