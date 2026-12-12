"""Checks before the PPO study (configs/rl_ppo_study_v1.json) -> data/rl/runs/ppo_study_v1/checks.json.

    python -m trilevel_v1.rl.ppo_checks [--only name,name]

liquidation      engine: the earlier report's synthetic -20 USDC case (40x, 100 -> 97) in the old and new model, the
                 reward sum of every episode = equity change, free balance kept; the Rust unit tests cover full / partial
                 fill, retry, vault, recovery and the gap (cargo test, listed in the result)
replay_vs_train  the same event sequence and actions in the training environment (hour episode) and in the replay
                 environment give identical step records
time_shift       rollout and replay map a decision time to the same signal row; that row is available at the
                 observation time and the next one is not; a network output at row r does not change when every row
                 after r is replaced by NaN (window r-W+1 .. r only); t136 vector causality: first pilot checks.json
networks         transformer shortcut = full causal computation; deterministic_action = HybridActionDist.mode
schedule         decisions per visit at the three thresholds equal for every B (analytic) and counted from real
                 engine steps for two (B, H) on a short budget; distribution by fragment for the short and the long
                 configuration
resume           checkpoint inside a round, resumed run = uninterrupted run (weights, optimizer, metrics)
wiring           every sampled parameter changes the training (one-at-a-time against a base configuration) and is
                 found in the built objects
smoke            actor / critic of different families and windows, checkpoint, actor rebuilt in the replay gives the
                 same actions as the training actor; reward sum per episode = equity change
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import cont_action as CA
from . import data as rldata
from . import env as E
from . import hpo_data as HD
from . import ppo_data as D
from . import ppo_eval as EV
from . import ppo_nets as PN
from . import ppo_space as S
from . import ppo_train as T

OUT = rldata.RL_ROOT / "runs" / "ppo_study_v1"
THR = (2007040, 4014080, 6021120)


def _jw(obj, p: Path):
    from hlhist.io import atomic_write_json
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(obj, p)


class Ctx:
    def __init__(self):
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.rows = D.Rows()
        Z, self.info = D.signal_table(37, self.rows)
        self.tab = PN.SignalTable(torch.from_numpy(Z).to(self.dev))
        self.env = D.env_cfg()
        self.frags = D.train_fragments()


def base_config() -> dict:
    return {"actor": {"family": "mlp", "window": 3, "units": [64, 32], "act": "tanh"},
            "critic": {"family": "gru", "window": 5, "layers": 1, "hidden": 32, "head_layers": 1, "head_units": 32,
                       "head_act": "relu"},
            "ppo": {"lr_actor": 3e-4, "lr_critic": 3e-4, "gamma": 0.999, "gae_lambda": 0.95, "entropy_coef": 0.01,
                    "clip_epsilon": 0.2, "critic_loss": "smooth_l1", "critic_coef": 1.0, "value_clip": None,
                    "num_envs": 128, "rollout_len": 16, "ppo_epochs": 2, "minibatch": 512, "adv_norm": "both",
                    "grad_clip": None, "weight_decay": 0.0, "optimizer": "adam", "beta1": 0.9, "beta2": 0.999,
                    "adam_eps": 1e-8}}


def trainer(c: Ctx, P: dict, d: Path, seed: int = 37) -> T.Trainer:
    return T.Trainer(P, seed, d, c.tab, c.rows, c.env, c.frags, threads=8, device=c.dev, n_dev=c.rows.n_dev)


def flat_params(tr: T.Trainer) -> torch.Tensor:
    return torch.cat([p.detach().float().reshape(-1).cpu() for p in list(tr.actor.parameters()) + list(tr.critic.parameters())])


# ------------------------------------------------------------------------------------------- liquidation
def _synth_market(path, fees=(0.0, 0.0)):
    """Market of the earlier report's synthetic cases (rl_t136_ppo_realized_v1): one price path, deep book."""
    import hlsim
    pts = sorted(path)
    T_s = 7200
    sec = np.arange(T_s, dtype=np.int64)
    p = np.empty(T_s)
    for (t0, v0), (t1, _) in zip(pts, pts[1:] + [(T_s, None)]):
        p[t0:t1] = v0
    L, NSs = 10, 1_000_000_000
    tk = np.rint(p * 10).astype(np.int64)
    off = np.arange(1, L + 1, dtype=np.int64)
    a = {"snap_t": sec * NSs, "bid_px": np.ascontiguousarray(tk[:, None] - off[None]),
         "ask_px": np.ascontiguousarray(tk[:, None] + off[None]),
         "bid_sz": np.full((T_s, L), 10**9, np.int64), "ask_sz": np.full((T_s, L), 10**9, np.int64),
         "tr_t": sec * NSs + NSs // 2, "tr_px": np.concatenate([tk[1:], tk[-1:]]), "tr_sz": np.full(T_s, 1000, np.int64),
         "tr_side": np.ones(T_s, np.int8), "tr_tid": np.arange(T_s, dtype=np.int64) + 1,
         "mk_t": sec * NSs, "mark_px": p.astype(np.float64), "oracle_px": p.astype(np.float64),
         "ctx_funding": np.zeros(T_s), "fund_t": np.zeros(0, np.int64), "fund_rate": np.zeros(0),
         "fund_ref_px": np.zeros(0)}
    meta = {"levels": L, "taker_rate": fees[0], "maker_rate": fees[1], "maintenance_margin_rate": 0.0125,
            "max_leverage": 40, "min_order_notional_usd": 10.0, "t_end_ns": int(T_s * NSs)}
    return hlsim.HlMarket(a, meta)


def _run_script(market, env, n_steps, script, t0_s=600):
    import hlsim
    core = hlsim.HlEnv(market, env, 1, 1)
    o = core.reset_at([t0_s * HD.NS])
    recs = []
    for k in range(n_steps):
        kind, frac, lev = script.get(k, (0, 0.5, 0))
        if lev == 0:
            lev = int(np.asarray(o["lev"])[0])
        c = lambda x, dt_: np.ascontiguousarray(np.asarray([x], dt_))  # noqa: E731
        o = core.step_cont(c(kind, np.int64), c(frac, np.float64), c(lev, np.int64), c(0, np.int64), c(1.0, np.float64),
                           c(0, np.int64), c(1.0, np.float64))
        recs.append({f: np.asarray(v)[0].item() for f, v in o.items() if np.ndim(v) == 1 and len(v) == 1})
        if recs[-1]["terminated"] or recs[-1]["truncated"]:
            break
    return recs


def check_liquidation(c: Ctx, log=print) -> dict:
    base = dict(c.env)
    base.update(exec_model="simple", exec_simple={"half_spread_bps": 0.0, "slip_bps": 0.0}, data_limit_continue=True,
                ioc_protection=1e-9)
    base.pop("exec_cal", None)
    out = {}
    cases = {"gap_40x_100_to_97_all_in": ([(0, 100.0), (630, 97.0)], {0: (CA.BUY, 1.0, 40)}, (0.0, 0.0)),
             "gap_40x_100_to_97_half_size": ([(0, 100.0), (630, 97.0)], {0: (CA.BUY, 0.5, 40)}, (0.0, 0.0)),
             "gap_with_fees_all_in": ([(0, 100.0), (630, 97.0)], {0: (CA.BUY, 1.0, 40)}, (0.00045, 0.00015)),
             "no_liquidation_2pct_5x": ([(0, 100.0), (630, 98.0)], {0: (CA.BUY, 1.0, 5)}, (0.00045, 0.00015))}
    ok = True
    for name, (path, script, fees) in cases.items():
        row = {}
        for model in ("mark_v1", "taker_backstop_v1"):
            env = dict(base, liquidation_model=model, episode_len_ms=5 * 60000.0)
            r = _run_script(_synth_market(path, fees), env, 5, script)
            eq0 = r[0]["equity_before"]
            free_after_open = r[0]["balance_after"]
            rew = sum(x["equity_after"] - x["equity_before"] for x in r)
            row[model] = {"equity_end": r[-1]["equity_after"], "equity_min": min(x["equity_after"] for x in r),
                          "bad_debt": sum(x["bad_debt"] for x in r), "liquidated_steps": sum(bool(x["liquidated"]) for x in r),
                          "liq_market_fills": sum(x["liq_market_fills"] for x in r), "liq_vault": sum(x["liq_vault"] for x in r),
                          "liq_gap": sum(x["liq_gap"] for x in r), "free_balance_after_open": free_after_open,
                          "reward_sum": rew, "equity_change": r[-1]["equity_after"] - eq0,
                          "reward_sum_equals_equity_change": abs(rew - (r[-1]["equity_after"] - eq0)) < 1e-9,
                          "decomposition_max_abs": max(abs((x["equity_after"] - x["equity_before"]) -
                                                           (x["pnl_move"] + x["exec_vs_mark"] - x["fees"] + x["funding"]
                                                            + x["bad_debt"] + x["liq_transfer"])) for x in r)}
        n = row["taker_backstop_v1"]
        good = n["reward_sum_equals_equity_change"] and n["decomposition_max_abs"] < 1e-9 and n["equity_min"] >= -1e-9
        if name.startswith("gap"):
            good = good and n["liq_gap"] >= 1 and n["bad_debt"] > 0 and abs(n["equity_end"] - n["free_balance_after_open"]) < 1e-9
        else:
            good = good and n["liquidated_steps"] == 0 and row["mark_v1"]["equity_end"] == n["equity_end"]
        row["passed"] = bool(good)
        ok &= good
        out[name] = row
        log(json.dumps({"liquidation": name, "old_equity_end": row["mark_v1"]["equity_end"],
                        "new_equity_end": n["equity_end"], "bad_debt": n["bad_debt"], "passed": good}))
    out["rust_unit_tests"] = ["liq_v1_full_book_fill_returns_the_rest_of_the_collateral",
                              "liq_v1_partial_fill_waits_for_a_new_market_event_then_retries",
                              "liq_v1_partial_fill_below_backstop_goes_to_the_vault_and_keeps_the_free_balance",
                              "liq_v1_recovery_while_pending_stops_the_liquidation",
                              "liq_gap_old_model_goes_negative_new_model_settles_at_the_free_balance",
                              "liq_gap_keeps_the_free_balance_outside_the_position",
                              "liq_v1_no_liquidation_above_maintenance_is_identical_to_the_old_model"]
    out["passed"] = bool(ok)
    return out


# ------------------------------------------------------------------------------------- replay vs training
def check_replay_vs_train(c: Ctx, log=print) -> dict:
    import hlsim
    seg = D.segments()[0]
    m = E.make_market(seg["name"])[0]
    env_tr = dict(c.env)
    env_ev = EV.seg_env(c.env, seg)
    env_ev["episode_len_ms"] = env_tr["episode_len_ms"]
    rng = np.random.default_rng(37)
    res, ok = [], True
    for start in ("2026-07-02T10:00:00+00:00", "2026-07-05T03:00:00+00:00"):
        t0 = int(HD.utc(start).timestamp()) * HD.NS
        a, b = hlsim.HlEnv(m, env_tr, 1, 1), hlsim.HlEnv(m, env_ev, 1, 1)
        oa, ob = a.reset_at([t0]), b.reset_at([t0])
        same = np.array_equal(oa["obs"], ob["obs"])
        n = 0
        for k in range(60):
            act = np.zeros((1, 7), np.float32)
            act[0, 0] = rng.choice([0, 1, 2, 3], p=[0.6, 0.1, 0.15, 0.15]) if oa["mask"][0, 1] else rng.choice([0, 2, 3], p=[0.6, 0.2, 0.2])
            act[0, 1] = rng.integers(0, 40)
            act[0, 2] = rng.choice([0, 2]); act[0, 3] = rng.choice([0, 2])
            act[0, 4:] = rng.uniform(0.01, 0.99, 3)
            oa, ob = CA.step(a, act, CA.spec(env_tr)), CA.step(b, act, CA.spec(env_ev))
            for f, v in oa.items():
                if f in ("truncated",):
                    continue
                if not np.array_equal(np.asarray(v), np.asarray(ob[f]), equal_nan=True):
                    same = False
            n += 1
            if oa["terminated"][0] or oa["truncated"][0]:
                break
        res.append({"start": start, "steps": n, "identical_records": bool(same)})
        ok &= same
    log(json.dumps({"replay_vs_train": res}))
    return {"runs": res, "passed": bool(ok),
            "note": "same engine and config except episode length / data_limit_continue (no data limit in these hours); "
                    "the truncation flag differs only at the hour (replay episode = whole segment)"}


# ------------------------------------------------------------------------------------------- time shift
def check_time_shift(c: Ctx, log=print) -> dict:
    import hlsim
    seg = D.segments()[1]
    env_ev = EV.seg_env(c.env, seg)
    env_ev["episode_len_ms"] = c.env["episode_len_ms"]
    obs_tr = T.HT.Obs(c.env, c.rows, c.dev)
    obs_ev = T.HT.Obs(env_ev, c.rows, c.dev)
    m = E.make_market(seg["name"])[0]
    t0 = int(HD.utc("2026-07-15T12:00:00+00:00").timestamp()) * HD.NS
    a, b = hlsim.HlEnv(m, c.env, 1, 1), hlsim.HlEnv(m, env_ev, 1, 1)
    oa, ob = a.reset_at([t0]), b.reset_at([t0])
    rows_same, avail_ok = True, True
    for k in range(30):
        ra = obs_tr.td(oa)["feat_idx"].item()
        rb = obs_ev.td(ob)["feat_idx"].item()
        t_obs = int(oa["t"][0]) - int(round(c.env["obs_delay_ms"] * 1e6))
        rows_same &= ra == rb
        avail_ok &= bool(c.rows.avail[ra] <= t_obs < c.rows.avail[ra + 1])
        z = CA.flat_action(1)
        oa, ob = CA.step(a, z, CA.spec(c.env)), CA.step(b, z, CA.spec(env_ev))
    # network causality: rows after r replaced by NaN -> outputs at r unchanged (both families with long windows)
    r = int(c.rows.rows(np.array([t0]))[0])
    X2 = c.tab.X.clone()
    X2[r + 1:] = float("nan")
    tab2 = PN.SignalTable(X2)
    res_net = {}
    for fam, spec in (("transformer", {"family": "transformer", "window": 120, "blocks": 2, "width": 64, "heads": 4,
                                        "ffn": 2, "head_layers": 0}),
                      ("tcn", {"family": "tcn", "window": 120, "blocks": 3, "channels": 16, "kernel": 7, "head_layers": 0}),
                      ("gru", {"family": "gru", "window": 120, "layers": 2, "hidden": 32, "head_layers": 0}),
                      ("mlp", {"family": "mlp", "window": 120, "units": [32], "act": "gelu"})):
        torch.manual_seed(0)
        net = PN.Net(spec, 87, [5], PN._Holder(c.tab)).to(c.dev).eval()
        idx = torch.tensor([r - 2, r - 1, r], device=c.dev)
        acc = torch.zeros(3, 24, device=c.dev)
        with torch.no_grad():
            y1 = net(idx, acc)
            net.holder.tab = tab2
            y2 = net(idx, acc)
        res_net[fam] = {"bitwise_equal": bool(torch.equal(y1, y2)), "finite": bool(torch.isfinite(y2).all())}
    ok = rows_same and avail_ok and all(v["bitwise_equal"] and v["finite"] for v in res_net.values())
    first = json.loads((D.T136_PILOT / "checks.json").read_text(encoding="utf-8"))["causality"]
    out = {"rollout_row_equals_replay_row": bool(rows_same), "row_available_at_observation_next_not": bool(avail_ok),
           "network_rows_after_r_nan": res_net,
           "t136_vector_causality_first_pilot": {k: first[k] for k in ("row", "plus1000", "nan")},
           "vectors_used": "the same stored vectors (sha256 checked against the first pilot's vectors.json)",
           "passed": bool(ok)}
    log(json.dumps({"time_shift": {k: v for k, v in out.items() if k != "t136_vector_causality_first_pilot"}}))
    return out


# --------------------------------------------------------------------------------------------- networks
def check_networks(c: Ctx, log=print) -> dict:
    torch.manual_seed(1)
    out = {}
    spec = {"family": "transformer", "window": 37, "blocks": 2, "width": 96, "heads": 8, "ffn": 4, "head_layers": 0}
    net = PN.Net(spec, 87, [3], PN._Holder(c.tab)).to(c.dev).eval()
    x = torch.randn(64, 37, 87, device=c.dev)
    with torch.no_grad():
        out["transformer_shortcut_max_abs_gpu_fp32"] = (net.encode(x) - net.encode_full(x)).abs().max().item()
        n64, x64 = net.double().cpu(), x.double().cpu()
        d = (n64.encode(x64) - n64.encode_full(x64)).abs().max().item()
    out["transformer_shortcut_max_abs_cpu_fp64"] = d
    sp = CA.spec(c.env)
    P = base_config()
    P["actor"] = {"family": "tcn", "window": 20, "blocks": 2, "channels": 32, "kernel": 3, "head_layers": 1,
                  "head_units": 64, "head_act": "silu"}
    actor, critic, holder = PN.build(P["actor"], P["critic"], 87, sp, c.tab, c.dev)
    actor.eval()
    from tensordict import TensorDict
    from torchrl.envs.utils import ExplorationType, set_exploration_type
    N = 256
    idx = torch.randint(200, c.rows.n_dev - 10, (N,), device=c.dev)
    acc = torch.randn(N, 24, device=c.dev)
    masks = {"action_mask": torch.rand(N, 4, device=c.dev) > 0.3, "lev_mask": torch.rand(N, 40, device=c.dev) > 0.2,
             "sl_mask": torch.rand(N, 3, device=c.dev) > 0.3, "tp_mask": torch.rand(N, 3, device=c.dev) > 0.3}
    for m in masks.values():
        m[:, 0] = True
    td = TensorDict({"feat_idx": idx, "account": acc, **masks}, batch_size=[N], device=c.dev)
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        a1 = actor(td)["action"].float()
    a2 = PN.deterministic_action(actor.module[0].module, idx, acc, masks)
    out["deterministic_action_equal"] = bool(torch.equal(a1, a2))
    out["passed"] = d < 1e-9 and out["deterministic_action_equal"]
    log(json.dumps({"networks": out}))
    return out


# --------------------------------------------------------------------------------------------- schedule
def check_schedule(c: Ctx, log=print) -> dict:
    sch = T.Schedule(c.frags, 37)
    per_B, ok = {}, True
    for Tt in THR:
        ref = None
        for B in S.NUM_ENVS:
            d = sch.decisions_by_visit(B, Tt)
            if ref is None:
                ref = d
            ok &= d == ref
        per_B[str(Tt)] = {"visits_touched": len(ref), "decisions": sum(ref.values()),
                          "fragments_touched": len({sch.frag(v) for v in ref})}
    # minute-level coverage of the partial pair at the first threshold, short vs long configuration
    s_short, s_long = sch.slot_steps(128, THR[0]), sch.slot_steps(2048, THR[0])
    differ = sum(abs(s_short.get(k, 0) - s_long.get(k, 0)) for k in set(s_short) | set(s_long)) // 2
    # distribution by fragment for the short (B 128, H 16) and the long (B 2048, H 240) configuration
    dist = {}
    for Tt in THR:
        for B in (128, 2048):
            fr: dict[str, int] = {}
            for v, n in sch.decisions_by_visit(B, Tt).items():
                fr[sch.frag(v)] = fr.get(sch.frag(v), 0) + n
            dist[f"B{B}_{Tt}"] = dict(sorted(fr.items()))
    same_dist = all(dist[f"B128_{t}"] == dist[f"B2048_{t}"] for t in THR)
    # counted from real engine steps: two (B, H) on 30 720 decisions (crosses rounds and a pair boundary for B 256)
    counts = {}
    for B, H in ((128, 16), (256, 60)):
        P = base_config()
        P["ppo"].update(num_envs=B, rollout_len=H)
        tr = trainer(c, P, OUT / "tmp" / "sched")
        seen: dict[int, int] = {}
        orig = tr._advance

        def adv(act, stats, tr=tr, seen=seen, orig=orig):
            r = tr.g // T.EP
            for v, _, n in T.Schedule.groups(r, tr.B):
                seen[v] = seen.get(v, 0) + n
            return orig(act, stats)
        tr._advance = adv
        tr.train_to(30720, {})
        counts[f"B{B}_H{H}"] = seen
    counted_equal = counts["B128_H16"] == counts["B256_H60"] == sch.decisions_by_visit(256, 30720)
    ok = ok and same_dist and counted_equal
    out = {"thresholds": per_B, "equal_for_every_B": bool(ok), "distribution_by_fragment": dist,
           "distribution_short_equals_long": bool(same_dist),
           "minute_level_differences_at_2M_short_vs_long": int(differ),
           "minute_level_note": "decisions inside the partially served pair at the threshold fall on different "
                                "episode slots of the same two fragments (slot = hour episode with a fixed seed)",
           "counted_from_engine_steps": {k: {str(v): n for v, n in d.items()} for k, d in counts.items()},
           "counted_equal": bool(counted_equal), "passed": bool(ok)}
    log(json.dumps({"schedule": {k: v for k, v in out.items() if k not in ("distribution_by_fragment",
                                                                         "counted_from_engine_steps")}}))
    return out


# ----------------------------------------------------------------------------------------------- resume
def check_resume(c: Ctx, log=print) -> dict:
    P = base_config()
    P["ppo"].update(num_envs=256, rollout_len=32, ppo_epochs=2, minibatch=1024)
    d = OUT / "tmp" / "resume"
    d.mkdir(parents=True, exist_ok=True)
    T1, T2 = 256 * 100, 256 * 230          # 100 steps: inside round 1; 230: inside round 3
    a = trainer(c, P, d)
    a.train_to(T1, {T1: d / "a1.pt"})
    a.train_to(T2, {T2: d / "a2.pt"})
    b = trainer(c, P, d)
    b.load(d / "a1.pt")
    b.train_to(T2, {T2: d / "b2.pt"})
    pa, pb = flat_params(a), flat_params(b)
    sa, sb = torch.load(d / "a2.pt", weights_only=False), torch.load(d / "b2.pt", weights_only=False)
    ma = [m["mean_reward"] for m in a.metrics if m["decisions"] > T1]
    mb = [m["mean_reward"] for m in b.metrics]
    out = {"T1": T1, "T2": T2, "weights_bitwise_equal": bool(torch.equal(pa, pb)),
           "weights_max_abs": float((pa - pb).abs().max()), "metrics_equal": ma == mb,
           "obs_sha_equal": sa["obs_sha"] == sb["obs_sha"], "g": [sa["g"], sb["g"]],
           "rng_cuda_equal": bool(torch.equal(sa["rng_cuda"], sb["rng_cuda"])) if sa["rng_cuda"] is not None else None}
    out["passed"] = out["weights_bitwise_equal"] and out["metrics_equal"] and out["obs_sha_equal"]
    log(json.dumps({"resume": out}))
    return out


# ----------------------------------------------------------------------------------------------- wiring
ALTS = {
    "lr_actor": 1e-4, "lr_critic": 1e-4, "gamma": 0.99, "gae_lambda": 0.85, "entropy_coef": 0.0, "clip_epsilon": 0.05,
    "critic_loss": "l2", "critic_coef": 0.1, "value_clip": 0.05, "num_envs": 256, "rollout_len": 32, "ppo_epochs": 3,
    "minibatch": 1024, "adv_norm": "none", "grad_clip": 0.25, "weight_decay": 1e-2, "beta1": 0.8, "beta2": 0.95,
    "adam_eps": 1e-5}
NET_ALTS = {"actor.window": 7, "actor.units": [64, 64], "actor.act": "relu", "actor.family": "gru",
            "critic.window": 9, "critic.hidden": 64, "critic.layers": 2, "critic.head_layers": 0,
            "critic.head_units": 48, "critic.head_act": "gelu", "critic.family": "transformer"}


def check_wiring(c: Ctx, log=print) -> dict:
    d = OUT / "tmp" / "wiring"
    N = 128 * 16 * 3

    def run(P):
        tr = trainer(c, P, d)
        tr.train_to(N * max(1, P["ppo"]["num_envs"] * P["ppo"]["rollout_len"] // (128 * 16)), {})
        return tr

    base = run(base_config())
    pb = flat_params(base)
    res = {}
    cases = dict(ALTS)
    cases.update({"optimizer": "adamw", "adv_norm=rollout": "rollout", "adv_norm=minibatch": "minibatch",
                  "critic_loss=l1": "l1"})
    for k, v in cases.items():
        P = base_config()
        key = k.split("=")[0]
        P["ppo"][key] = v
        if key == "optimizer":
            P["ppo"]["weight_decay"] = 1e-2
            ref = base_config()
            ref["ppo"]["weight_decay"] = 1e-2
            pr = flat_params(run(ref))
        else:
            pr = pb
        tr = run(P)
        p = flat_params(tr)
        same_shape = p.shape == pr.shape
        res[k] = {"value": v, "changed": bool((not same_shape) or not torch.equal(p, pr))}
        if key in ("lr_actor", "lr_critic"):
            res[k]["in_optimizer"] = [g["lr"] for g in tr.opt.param_groups]
        elif key in ("beta1", "beta2"):
            res[k]["in_optimizer"] = list(tr.opt.param_groups[0]["betas"])
        elif key in ("adam_eps", "weight_decay"):
            res[k]["in_optimizer"] = tr.opt.param_groups[0]["eps" if key == "adam_eps" else "weight_decay"]
        elif key == "optimizer":
            res[k]["in_optimizer"] = type(tr.opt).__name__
        elif key in ("gamma", "gae_lambda"):
            res[k]["in_gae"] = float(getattr(tr.adv, "gamma" if key == "gamma" else "lmbda"))
        elif key == "clip_epsilon":
            res[k]["in_loss"] = float(tr.loss.clip_epsilon)
        elif key == "critic_coef":
            res[k]["in_loss"] = float(tr.loss.critic_coeff)
        elif key == "value_clip":
            res[k]["in_loss"] = float(tr.loss.clip_value)
        elif key == "minibatch":
            res[k]["effective"] = tr.metrics[-1]["minibatch_effective"]
        log(json.dumps({"wiring": k, **res[k]}))
    for k, v in NET_ALTS.items():
        role, key = k.split(".")
        P = base_config()
        if key == "family":
            P[role] = ({"family": "gru", "window": 3, "layers": 1, "hidden": 32, "head_layers": 0} if v == "gru" else
                       {"family": "transformer", "window": 5, "blocks": 1, "width": 32, "heads": 2, "ffn": 2,
                        "head_layers": 1, "head_units": 32, "head_act": "relu"})
        else:
            P[role][key] = v
            if key == "head_layers":
                P[role].pop("head_units"); P[role].pop("head_act")
        tr = run(P)
        p = flat_params(tr)
        res[k] = {"value": v, "changed": bool(p.shape != pb.shape or not torch.equal(p, pb))}
        log(json.dumps({"wiring": k, **res[k]}))
    # the TCN / transformer specific values on their own base
    for fam_base, alts in (({"family": "tcn", "window": 9, "blocks": 1, "channels": 16, "kernel": 3, "head_layers": 0},
                            {"blocks": 2, "channels": 32, "kernel": 5}),
                           ({"family": "transformer", "window": 6, "blocks": 1, "width": 32, "heads": 2, "ffn": 2,
                             "head_layers": 0}, {"blocks": 2, "width": 64, "heads": 4, "ffn": 4})):
        P0 = base_config()
        P0["actor"] = dict(fam_base)
        p0 = flat_params(run(P0))
        for key, v in alts.items():
            P = copy.deepcopy(P0)
            P["actor"][key] = v
            p = flat_params(run(P))
            k = f"actor.{fam_base['family']}.{key}"
            res[k] = {"value": v, "changed": bool(p.shape != p0.shape or not torch.equal(p, p0))}
            log(json.dumps({"wiring": k, **res[k]}))
    ok = all(v["changed"] for v in res.values())
    return {"base": base_config(), "decisions_per_case": N, "cases": res, "passed": bool(ok),
            "note": "optimizer adam vs adamw compared at weight decay 1e-2 (identical at 0 by construction, then Adam "
                    "only); minibatch is effective only up to the rollout size"}


# ------------------------------------------------------------------------------------------------ smoke
def check_smoke(c: Ctx, log=print) -> dict:
    P = base_config()
    P["actor"] = {"family": "transformer", "window": 30, "blocks": 2, "width": 64, "heads": 4, "ffn": 2,
                  "head_layers": 1, "head_units": 48, "head_act": "gelu"}
    P["critic"] = {"family": "tcn", "window": 90, "blocks": 3, "channels": 32, "kernel": 5, "head_layers": 0}
    P["ppo"].update(num_envs=256, rollout_len=60, minibatch=4096, ppo_epochs=2)
    d = OUT / "tmp" / "smoke"
    d.mkdir(parents=True, exist_ok=True)
    tr = trainer(c, P, d)
    # reward sum per finished episode = equity change of that episode (from the rollout's own records)
    ep_ok, n_ep = True, 0
    orig = tr._advance
    acc = np.zeros(256)
    e0 = float(c.env["equity0_usd"])

    def adv(act, stats):
        nonlocal ep_ok, n_ep
        out, nxt, cur, term, done = orig(act, stats)
        acc[:] += np.asarray(out["equity_after"], np.float64) - np.asarray(out["equity_before"], np.float64)
        for i in np.flatnonzero(done):
            ep_ok &= abs(acc[i] - (float(out["equity_after"][i]) - e0)) < 1e-6
            n_ep += 1
        acc[done] = 0.0
        return out, nxt, cur, term, done
    tr._advance = adv
    t0 = time.perf_counter()
    tr.train_to(256 * 60 * 3, {256 * 60 * 3: d / "s.pt"})
    wall = time.perf_counter() - t0
    # actor rebuilt from the checkpoint (as the replay does) == the training actor
    st = torch.load(d / "s.pt", weights_only=False)
    net = PN.Net(st["P"]["actor"], 87, CA.sizes(st["cont_spec"]), PN._Holder(c.tab)).to(c.dev)
    net.load_state_dict(EV._actor_net_state(st["actor"]))
    net.eval()
    tr.actor.eval()
    N = 128
    idx = torch.randint(200, c.rows.n_dev - 10, (N,), device=c.dev)
    accs = torch.randn(N, 24, device=c.dev)
    masks = {"action_mask": torch.ones(N, 4, dtype=torch.bool, device=c.dev),
             "lev_mask": torch.ones(N, 40, dtype=torch.bool, device=c.dev),
             "sl_mask": torch.ones(N, 3, dtype=torch.bool, device=c.dev), "tp_mask": torch.ones(N, 3, dtype=torch.bool, device=c.dev)}
    a1 = PN.deterministic_action(tr.actor.module[0].module, idx, accs, masks)
    a2 = PN.deterministic_action(net, idx, accs, masks)
    seg = EV.replay(net, D.segments()[:1], c.env, c.rows, c.dev)[0]
    out = {"actor": P["actor"], "critic": P["critic"], "decisions": tr.decisions, "wall_s": round(wall, 1),
           "episodes_checked": n_ep, "reward_sum_equals_equity_change_per_episode": bool(ep_ok),
           "replay_actor_equals_training_actor": bool(torch.equal(a1, a2)),
           "replay_jul0": {k: seg[k] for k in ("pnl_usd", "fees_usd", "closes", "liquidations", "steps")},
           "replay_reward_sum_equals_pnl": abs(seg["reward_sum_usd"] - seg["pnl_usd"]) < 1e-6}
    out["passed"] = out["reward_sum_equals_equity_change_per_episode"] and out["replay_actor_equals_training_actor"] \
        and out["replay_reward_sum_equals_pnl"] and n_ep > 0
    log(json.dumps({"smoke": out}))
    return out


CHECKS = {"liquidation": check_liquidation, "replay_vs_train": check_replay_vs_train, "time_shift": check_time_shift,
          "networks": check_networks, "schedule": check_schedule, "resume": check_resume, "wiring": check_wiring,
          "smoke": check_smoke}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.ppo_checks")
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    log = lambda m: print(m, flush=True)  # noqa: E731
    c = Ctx()
    p = OUT / "checks.json"
    res = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    names = [x for x in a.only.split(",") if x] or list(CHECKS)
    for n in names:
        t0 = time.perf_counter()
        res[n] = CHECKS[n](c, log=log)
        res[n]["check_s"] = round(time.perf_counter() - t0, 1)
        res["all_passed"] = all(res.get(k, {}).get("passed") for k in CHECKS)
        _jw(res, p)
    log(json.dumps({k: res.get(k, {}).get("passed") for k in CHECKS} | {"all_passed": res["all_passed"]}))
    return 0 if res["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
