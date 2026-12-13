"""Batched TorchRL wrapper around the Rust engine (hlsim.HlEnv).

One ``HlEnvTorch`` = B independent episodes sharing one read-only market (Arc in Rust); clocks, accounts,
orders and book state are per episode. Each TorchRL step is one call to ``HlEnv.step`` (Rayon over episodes,
GIL released) with arrays crossing the Rust/Python boundary, no per-event callbacks.

Specs
  observation   float32 [B, D]  (D = OBS_FIXED + 4 * obs_levels [+ feature columns + 1]; names in ``obs_names``)
  action_mask   bool    [B, A]  order element (A = order catalogue size; masks follow the observed, delayed state,
                                evaluated at the current leverage)
  lev_mask      bool    [B, L]  leverage element (L = len(config leverages); false = change would be refused)
  action        int64   [B, 2]  (order catalogue index, leverage index): leverage and order size are separate
                                elements; the leverage element is the target leverage (updateLeverage) applied
                                before the order. action_set "taker_tpsl": [B, 4] with the stop-loss and
                                take-profit elements (keep / cancel / set at a distance), masks sl_mask / tp_mask
  reward        float32 [B, 1]  from the configured Python reward function
  terminated    economic end (equity below ``min_equity_terminate_usd``)
  truncated     end of the episode window (episode_len) - data truncation, not an economic event
The transition used by the reward is returned under ("transition", <field>) and reward components under
("reward_components", <name>).
Seeds: episode e of env slot i uses splitmix(base_seed, i, e), i.e. tied to a durable id, not to run order.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.data import Binary, Composite, MultiCategorical, Unbounded
from torchrl.envs import EnvBase

import hlsim

from . import data as rldata
from . import reward as rw

STEP_FIELDS = ("t_before", "t_after", "equity_before", "equity_after", "balance_before", "balance_after",
               "margin_before", "margin_after", "upnl_before", "upnl_after", "mark_before", "mark_after",
               "pos_before", "pos_after", "realized", "fees", "funding", "turnover", "n_fills", "n_maker_fills",
               "n_taker_fills", "n_rejects", "last_reject", "liquidated", "bad_debt", "terminated", "truncated",
               "snapshot_age_s", "lev_changed", "lev_reject", "act_req_lots", "act_fill_lots",
               "act_fill_notional", "act_status", "act_reason", "data_limited", "data_limit_reason",
               "data_limit_lots", "est_px", "est_sz", "est_wide", "unverified_lots", "curve_lots", "depth_missing_lots", "est_source",
               "arrival_snapshot_age_s", "depth_stale", "exec_vs_mark", "exec_vs_mark_maker", "fees_maker",
               "pnl_move", "act_req_notional", "act_reversal")
# action_set "taker_tpsl": stop-loss / take-profit elements and triggers (prices in engine ticks, money USD)
STEP_FIELDS_TPSL = ("sl_set", "sl_cancel", "sl_reject", "tp_set", "tp_cancel", "tp_reject", "sl_n", "sl_trig_px",
                    "sl_trig_mark", "sl_req_lots", "sl_fill_lots", "sl_fill_notional", "sl_status", "tp_n",
                    "tp_trig_px", "tp_trig_mark", "tp_req_lots", "tp_fill_lots", "tp_fill_notional", "tp_status",
                    "tpsl_auto_cancel", "sl_active", "tp_active", "sl_pos_side", "tp_pos_side", "sl_trig_t", "tp_trig_t",
                    # fees / turnover (USD) of SL / TP fills and of liquidations (agent part = total - both),
                    # account leverage at the end of the step
                    "fees_tpsl", "turnover_tpsl", "fees_liq", "turnover_liq", "lev_after")

OBS_NAMES_FIXED = ["log_mid_rel_pct", "spread_bps", "flow_buy_log1p_btc", "flow_sell_log1p_btc",
                   "flow_n_log1p", "flow_vwap_bps", "mark_bps", "oracle_bps", "ctx_funding_bp",
                   "time_to_funding_h", "snapshot_age_s", "pos_notional_rel", "entry_bps", "margin_rel",
                   "upnl_rel", "equity_ret", "leverage_rel", "free_rel", "liq_px_bps", "n_orders",
                   "bid_order_on", "bid_order_bps", "bid_order_ahead_log1p", "bid_order_rem_log1p",
                   "ask_order_on", "ask_order_bps", "ask_order_ahead_log1p", "ask_order_rem_log1p",
                   "episode_progress", "liquidated_this_step", "last_reject_code", "n_fills_this_step"]


OBS_NAMES_EXEC = [f"est_{side}_{k}" for side in ("bid", "ask")
                  for k in ("bps_vs_last_trade", "log1p_btc", "available", "src_snapshot", "src_trade", "wide_group")]


# policy_input "account": the observable state of the own account, position and orders (prices in bps vs the
# exchange mark price); no simulated bid / ask, snapshot age, estimate source or calibration flag
OBS_NAMES_ACCOUNT = ["pos_notional_rel", "entry_bps_vs_mark", "margin_rel", "upnl_rel", "equity_ret", "leverage_rel",
                     "free_rel", "liq_px_bps_vs_mark", "n_orders", "bid_order_on", "bid_order_bps_vs_mark",
                     "bid_order_rem_log1p", "ask_order_on", "ask_order_bps_vs_mark", "ask_order_rem_log1p",
                     "episode_progress", "liquidated_this_step", "last_reject_code", "n_fills_this_step"]


# action_set "taker_tpsl": own active stop loss / take profit (bps vs the mark) and triggers fired since the last
# observation (all observable on the exchange)
OBS_NAMES_TPSL = ["sl_on", "sl_bps_vs_mark", "tp_on", "tp_bps_vs_mark", "sl_fired_since_obs", "tp_fired_since_obs"]


def obs_names(obs_levels: int, features=None, exec_obs: bool = False, policy_input: str = "engine_obs",
              action_set: str = "limit") -> list[str]:
    """exec_obs: the engine's calibrated-execution block (exec_model "cal"), estimated at the observation time; the
    snapshot age is the fixed field `snapshot_age_s`. policy_input "account": only the account block (then
    obs_levels / exec_obs do not apply); action_set "taker_tpsl" / "taker_target" adds the stop-loss / take-profit
    block."""
    if policy_input == "account":
        tp = list(OBS_NAMES_TPSL) if action_set in ("taker_tpsl", "taker_target") else []
        return list(OBS_NAMES_ACCOUNT) + tp + (list(features.names) if features is not None else [])
    names = list(OBS_NAMES_FIXED)
    for side in ("bid", "ask"):
        for j in range(obs_levels):
            names += [f"{side}{j}_bps", f"{side}{j}_log1p_btc"]
    if exec_obs:
        names += OBS_NAMES_EXEC
    return names + (list(features.names) if features is not None else [])


def feature_variant(cfg: dict) -> str | None:
    """Observation feature variant of a config (``features`` key: e.g. "t221", "base25"; absent / null = none)."""
    f = cfg.get("features")
    return f.get("variant") if isinstance(f, dict) else f


def load_config(path: str | Path, exec_variant: str | None = None) -> dict:
    """exec_variant overrides the config's calibration (e.g. "adverse" to evaluate a policy trained on "central"), or
    "simple" for the spread + slippage IOC baseline (`exec_simple` in the config)."""
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if exec_variant is not None:
        cfg["env"]["exec_variant"] = exec_variant
    missing = [k for k, v in cfg["env"].items() if v is None]
    if missing:
        raise ValueError(f"config {path}: undecided keys (null): {missing}. These need a user decision.")
    cfg["env"] = resolve_exec(cfg["env"])
    return cfg


def resolve_exec(env: dict) -> dict:
    """`exec_model: "cal"` with `exec_cal` given as a table file (configs/rl_exec_table_*.json),
    `exec_variant` ("central" | "adverse") and `exec_beyond_best` ("truncate": the part of an order beyond the
    calibrated best level is a data limit that truncates the episode; "replay_depth": it walks the replay levels
    beyond the estimated best and is counted as unverified): replace the path by that table."""
    if env.get("exec_model") == "curve":
        # default since 2026-12-13 (user): fill-price curves from real l2Book minutes, no order book replay
        if isinstance(env.get("exec_curve"), dict):
            return env
        from . import fillcurve
        return {**env, "exec_curve": fillcurve.curve_source()}
    if env.get("exec_variant") == "simple":
        sp = env.get("exec_simple")
        if not isinstance(sp, dict) or sp.get("half_spread_bps") is None or sp.get("slip_bps") is None:
            raise ValueError("exec_variant simple needs exec_simple {half_spread_bps, slip_bps}")
        return {**env, "exec_model": "simple",
                "exec_cal_source": {"variant": "simple", "half_spread_bps": sp["half_spread_bps"],
                                    "slip_bps": sp["slip_bps"]}}
    if env.get("exec_model") != "cal" or isinstance(env.get("exec_cal"), dict):
        return env
    tab = json.loads(Path(env["exec_cal"]).read_text(encoding="utf-8"))
    var = env.get("exec_variant")
    if var not in tab.get("variants", {}):
        raise ValueError(f"exec_variant must be one of {sorted(tab.get('variants', {}))}")
    bb = env.get("exec_beyond_best")
    if bb not in ("truncate", "replay_depth", "curve"):
        raise ValueError("exec_beyond_best must be truncate | replay_depth | curve")
    cal = {**tab["variants"][var], "beyond_best": bb}
    src = {"file": env["exec_cal"], "variant": var, "beyond_best": bb, "sha256": tab.get("sha256_of_variants")}
    if bb == "curve":
        # depth curve (trilevel_v1.rl.execdepth fit): central = median, worse = 90th percentile of the marginal distance
        cf = env.get("exec_depth_curve", "configs/rl_exec_depth_curve_v1.json")
        dv = env.get("exec_depth_variant", "central")
        cur = json.loads(Path(cf).read_text(encoding="utf-8"))["curves"]
        if dv not in ("central", "worse"):
            raise ValueError("exec_depth_variant must be central | worse")
        for side in ("buy", "sell"):
            c = cur[side][dv]
            cal[f"depth_curve_{side}"] = [(float(q), float(b)) for q, b in zip(c["q_usd"], c["bp"])]
        src.update({"depth_curve": cf, "depth_variant": dv,
                    "depth_curve_sha256": hashlib.sha256(Path(cf).read_bytes()).hexdigest()})
    return {**env, "exec_cal": cal, "exec_cal_source": src}


def splitmix(*xs: int) -> int:
    s = 0
    for x in xs:
        s = (s + 0x9E3779B97F4A7C15 + (x & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        z = s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        s = z ^ (z >> 31)
    return s


def make_market(fragment: str, book: bool = True) -> tuple["hlsim.HlMarket", dict]:
    """book=False only for exec_model "curve" (the engine never reads the order book there)."""
    arrays, meta = rldata.load_fragment(fragment, book)
    return hlsim.HlMarket(arrays, meta), meta


def make_features(cfg: dict, fragment: str, variant: str | None = None):
    """FeatureTable of the config's (or the given) feature variant for a fragment, or None."""
    v = variant if variant is not None else feature_variant(cfg)
    if not v or v == "none":
        return None
    from .features import FeatureTable
    return FeatureTable(v, fragment)


def keep_leverage(env_out: dict, leverages: list[int]) -> np.ndarray:
    """Leverage element that leaves each episode's current leverage unchanged."""
    lev = np.asarray(env_out["lev"])
    return np.array([leverages.index(int(x)) for x in lev], np.int64)


class HlEnvTorch(EnvBase):
    batch_locked = True

    def __init__(self, market, cfg: dict, batch: int, n_threads: int, base_seed: int,
                 trace_envs: list[int] | None = None, device: str | torch.device = "cpu", features=None):
        super().__init__(device=device, batch_size=torch.Size([batch]))
        self.cfg = cfg
        self.core = hlsim.HlEnv(market, cfg["env"], batch, n_threads, list(trace_envs or []))
        self.features = features
        self.obs_delay_ns = int(round(cfg["env"]["obs_delay_ms"] * 1e6))
        self.B, self.A, self.L = batch, self.core.n_actions, self.core.n_leverages
        self.S, self.T = self.core.n_sl, self.core.n_tp
        self.K = 4 if self.S else 2           # action elements: order, leverage [, stop loss, take profit]
        self.step_fields = STEP_FIELDS + (STEP_FIELDS_TPSL if self.S else ())
        self.D = self.core.obs_dim + (features.dim if features is not None else 0)
        self.base_seed = int(base_seed)
        self.episode_no = np.zeros(batch, np.int64)
        self.reward_fn, self.reward_hash = rw.resolve(cfg["reward"])
        self.reward_state: dict[str, torch.Tensor] = {}
        self.last: dict[str, np.ndarray] = {}
        self.acc = {"equity_delta_usd": 0.0, "fees_usd": 0.0, "funding_usd": 0.0, "fills": 0, "liquidations": 0,
                    "rejects": 0, "steps": 0}
        B, D, A, L = self.B, self.D, self.A, self.L
        specs = dict(observation=Unbounded(shape=(B, D), dtype=torch.float32, device=self.device),
                     action_mask=Binary(n=A, shape=(B, A), dtype=torch.bool, device=self.device),
                     lev_mask=Binary(n=L, shape=(B, L), dtype=torch.bool, device=self.device))
        if self.S:
            specs["sl_mask"] = Binary(n=self.S, shape=(B, self.S), dtype=torch.bool, device=self.device)
            specs["tp_mask"] = Binary(n=self.T, shape=(B, self.T), dtype=torch.bool, device=self.device)
        self.observation_spec = Composite(**specs, shape=(B,), device=self.device)
        nvec = [A, L] + ([self.S, self.T] if self.S else [])
        self.action_spec = MultiCategorical(nvec=nvec, shape=(B, self.K), dtype=torch.int64, device=self.device)
        self.reward_spec = Unbounded(shape=(B, 1), dtype=torch.float32, device=self.device)
        self.done_spec = Composite(
            done=Binary(n=1, shape=(B, 1), dtype=torch.bool, device=self.device),
            terminated=Binary(n=1, shape=(B, 1), dtype=torch.bool, device=self.device),
            truncated=Binary(n=1, shape=(B, 1), dtype=torch.bool, device=self.device),
            shape=(B,), device=self.device)

    # --------------------------------------------------------------------------------------------------
    def seeds(self, which: np.ndarray) -> list[int]:
        return [splitmix(self.base_seed, i, int(self.episode_no[i])) if which[i] else 0 for i in range(self.B)]

    def observation(self, out: dict) -> np.ndarray:
        """Engine observation (taken at t_decision - obs_delay) plus the feature row known at that time."""
        if self.features is None:
            return out["obs"]
        t_obs = np.asarray(out["t"], np.int64) - self.obs_delay_ns
        return np.concatenate([out["obs"], self.features.lookup(t_obs)], axis=1).astype(np.float32)

    def _obs_td(self, out: dict) -> TensorDict:
        self.cur_lev = np.asarray(out["lev"])
        d = {"observation": torch.from_numpy(self.observation(out)).to(self.device),
             "action_mask": torch.from_numpy(out["mask"]).to(self.device),
             "lev_mask": torch.from_numpy(out["lev_mask"]).to(self.device)}
        if self.S:
            d["sl_mask"] = torch.from_numpy(out["sl_mask"]).to(self.device)
            d["tp_mask"] = torch.from_numpy(out["tp_mask"]).to(self.device)
        return TensorDict(d, batch_size=self.batch_size, device=self.device)

    def _reset(self, tensordict: TensorDict | None = None, **kw) -> TensorDict:
        if tensordict is not None and "_reset" in tensordict.keys():
            which = tensordict["_reset"].reshape(self.B).cpu().numpy().astype(bool)
        else:
            which = np.ones(self.B, bool)
        seeds = self.seeds(which)
        self.episode_no[which] += 1
        out = self.core.reset_masked(seeds, which.tolist())
        self.reward_state = rw.reset_state(self.reward_state, torch.from_numpy(which))
        td = self._obs_td(out)
        z = torch.zeros(self.B, 1, dtype=torch.bool, device=self.device)
        td.set("done", z.clone())
        td.set("terminated", z.clone())
        td.set("truncated", z.clone())
        return td

    def _step(self, tensordict: TensorDict) -> TensorDict:
        act = np.ascontiguousarray(tensordict["action"].reshape(self.B, self.K).to(torch.int64).cpu().numpy())
        out = self.core.step(act)
        self.last = {k: out[k] for k in self.step_fields}
        self.acc["equity_delta_usd"] += float((out["equity_after"] - out["equity_before"]).sum())
        self.acc["fees_usd"] += float(out["fees"].sum())
        self.acc["funding_usd"] += float(out["funding"].sum())
        self.acc["fills"] += int(out["n_fills"].sum())
        self.acc["liquidations"] += int(out["liquidated"].sum())
        self.acc["rejects"] += int(out["n_rejects"].sum())
        self.acc["steps"] += self.B
        tr = {k: torch.from_numpy(np.asarray(out[k])) for k in self.step_fields}
        tr["action"] = torch.from_numpy(act[:, 0].copy())
        tr["lev_action"] = torch.from_numpy(act[:, 1].copy())
        if self.S:
            tr["sl_action"] = torch.from_numpy(act[:, 2].copy())
            tr["tp_action"] = torch.from_numpy(act[:, 3].copy())
        tr["reward_state"] = self.reward_state
        ro = self.reward_fn(tr, self.cfg["reward"])
        self.reward_state = ro.state
        term = torch.from_numpy(out["terminated"]).reshape(self.B, 1)
        trunc = torch.from_numpy(out["truncated"]).reshape(self.B, 1)
        td = self._obs_td(out)
        td.set("reward", ro.reward.reshape(self.B, 1).to(self.device))
        td.set("terminated", term.to(self.device))
        td.set("truncated", trunc.to(self.device))
        td.set("done", (term | trunc).to(self.device))
        td.set("transition", TensorDict({k: v for k, v in tr.items() if k != "reward_state"},
                                        batch_size=self.batch_size).to(self.device))
        td.set("reward_components", TensorDict({k: v.to(torch.float64) for k, v in ro.components.items()},
                                               batch_size=self.batch_size).to(self.device))
        return td

    def _set_seed(self, seed: int | None):
        if seed is not None:
            self.base_seed = int(seed)
        return seed

    def run_record(self) -> dict:
        return {"config": self.cfg, "reward_source_sha256": self.reward_hash, "base_seed": self.base_seed,
                "batch": self.B, "obs_dim": self.D, "n_actions": self.A, "n_leverages": self.L,
                "policy_input": self.cfg["env"].get("policy_input", "engine_obs"),
                "action_set": self.cfg["env"].get("action_set", "limit"), "n_sl": self.S, "n_tp": self.T,
                "features": None if self.features is None else {k: self.features.meta[k] for k in
                                                                ("variant", "trial", "n_columns", "sha256")},
                "config_sha256": hashlib.sha256(json.dumps(self.cfg, sort_keys=True).encode()).hexdigest(),
                "totals": dict(self.acc)}
