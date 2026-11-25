"""Editable reward functions (the single place where reward code lives).

Signature: ``reward_fn(transition, config) -> RewardOut``.
``transition`` is a dict of torch tensors with batch shape [B] produced by the engine for one step:
  t_before, t_after (ns), equity_before/after, balance_*, margin_*, upnl_*, mark_*, pos_before/after (lots),
  realized, fees, funding, turnover (USD), n_fills, n_maker_fills, n_taker_fills, n_rejects, liquidated,
  bad_debt, terminated, truncated, snapshot_age_s, action, plus ``reward_state`` (dict of tensors [B] or empty).
Accounting convention: equity_after - equity_before already contains realised and unrealised price PnL,
funding and the fees paid in the step. Fees and funding are reported as components only; the reward counts
them exactly once, through the equity change.

Reward functions are chosen by name in the run config ({"module": ..., "name": ..., ...}); a new function can
be added here (or in any importable module) without rebuilding the engine. State that accumulates along an
episode (e.g. a running peak) is returned in ``RewardOut.state`` and fed back on the next step; it is reset
where ``reset_mask`` is true (new episode).
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
from dataclasses import dataclass, field

import torch


@dataclass
class RewardOut:
    reward: torch.Tensor                     # [B] float32
    components: dict[str, torch.Tensor]      # each [B]
    state: dict[str, torch.Tensor] = field(default_factory=dict)


def _f(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float64)


def equity_components(tr: dict) -> dict[str, torch.Tensor]:
    net = _f(tr["equity_after"]) - _f(tr["equity_before"])
    fees, funding = _f(tr["fees"]), _f(tr["funding"])
    return {"equity_delta": net, "price_pnl": net + fees - funding, "fees": fees, "funding": funding}


def equity_delta_v1(tr: dict, config: dict) -> RewardOut:
    """Net equity change in USD times ``scale`` (first reward of the instruction)."""
    c = equity_components(tr)
    scale = float(config["scale"])
    return RewardOut((c["equity_delta"] * scale).to(torch.float32), c, {})


def drawdown_penalty_v1(tr: dict, config: dict) -> RewardOut:
    """Stateful example: net equity change minus ``penalty`` times the increase of the drawdown from the
    running equity peak of the episode (state key ``peak``)."""
    c = equity_components(tr)
    scale, lam = float(config["scale"]), float(config["penalty"])
    st = tr.get("reward_state") or {}
    e0, e1 = _f(tr["equity_before"]), _f(tr["equity_after"])
    peak0 = st.get("peak", e0)
    peak0 = torch.fmax(_f(peak0), e0)  # NaN (= reset) -> start from the current equity
    dd0 = peak0 - e0
    peak1 = torch.maximum(peak0, e1)
    dd1 = peak1 - e1
    dd_inc = torch.clamp(dd1 - dd0, min=0.0)
    c = {**c, "drawdown_increase": dd_inc}
    r = (c["equity_delta"] - lam * dd_inc) * scale
    return RewardOut(r.to(torch.float32), c, {"peak": peak1})


def fee_bonus_v1(tr: dict, config: dict) -> RewardOut:
    """Net equity change minus ``fee_penalty`` times the fees paid in the step (an extra training penalty on top of
    the fees already inside the equity change; rebates, fees < 0, are not penalised), times ``scale``."""
    c = equity_components(tr)
    scale, lam = float(config["scale"]), float(config["fee_penalty"])
    extra = lam * torch.clamp(c["fees"], min=0.0)
    c = {**c, "fee_penalty": extra}
    return RewardOut(((c["equity_delta"] - extra) * scale).to(torch.float32), c, {})


def log_growth_v1(tr: dict, config: dict) -> RewardOut:
    """``multiplier`` x [ln(max(E_after, floor)) - ln(max(E_before, floor))] times ``scale`` (equity in USD)."""
    c = equity_components(tr)
    scale, mult, floor = float(config["scale"]), float(config["multiplier"]), float(config["floor_usd"])
    lg = torch.log(torch.clamp(_f(tr["equity_after"]), min=floor)) - torch.log(torch.clamp(_f(tr["equity_before"]), min=floor))
    c = {**c, "log_growth": lg}
    return RewardOut((mult * lg * scale).to(torch.float32), c, {})


def resolve(config: dict):
    mod = importlib.import_module(config["module"])
    fn = getattr(mod, config["name"])
    src = inspect.getsource(fn)
    return fn, hashlib.sha256(src.encode()).hexdigest()


def reset_state(state: dict, reset_mask: torch.Tensor) -> dict:
    """Drop accumulated state for episodes that restart (functions re-seed missing state from the step)."""
    if not state:
        return state
    keep = ~reset_mask.to(torch.bool)
    out = {}
    for k, v in state.items():
        out[k] = torch.where(keep, v, torch.full_like(v, float("nan")))
    return out
