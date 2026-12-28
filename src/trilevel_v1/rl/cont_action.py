"""Continuous taker action space (engine action_mode = "continuous") for the PPO actor.

Action elements, in the engine's execution order (leverage, order, SL, TP):
  order kind  categorical, masked: 0 NOOP, 1 CLOSE (only with a position), 2 BUY, 3 SELL
  leverage    categorical over every integer 1x .. lev_max (masked by the engine's leverage rule, as on the grid)
  SL kind     categorical, masked: 0 KEEP, 1 CANCEL (only with an active stop), 2 SET
  TP kind     categorical, masked: 0 KEEP, 1 CANCEL (only with an active take profit), 2 SET
  size        Beta on (0, 1) -> fraction size_frac_min + u * (1 - size_frac_min) of the available order size
              (linear; the engine floors the lots to the instrument precision and checks the order at arrival)
  SL distance Beta on (0, 1) -> bps = exp(ln min + u * (ln max - ln min))   (log scale of the distance from the mark)
  TP distance Beta on (0, 1) -> bps, same mapping over the TP range

The stored action is float32 [..., 7] = (order, leverage index, SL kind, TP kind, u_size, u_sl, u_tp): the values
before the engine rounds anything. log_prob = the four categorical terms + the size term only for BUY / SELL + the
SL (TP) distance term only for SL (TP) SET; inactive values never enter (exact zero via where), so changing them
leaves log_prob bitwise unchanged. Entropy = sum of the categorical entropies + P(active) x Beta entropy per value
(the exact entropy of this hierarchical factorisation). Deterministic use: mode of every categorical and the mode
of every Beta (alpha, beta = 1 + softplus(.) > 1, so the mode exists).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.distributions import Beta
from torchrl.modules import MaskedCategorical

ORDER = ("NOOP", "CLOSE", "BUY", "SELL")
TARGET_SIDES = ("FLAT", "LONG", "SHORT")
TPSL = ("KEEP", "CANCEL", "SET")
BUY, SELL, SET = 2, 3, 2
TGT_FLAT, TGT_LONG, TGT_SHORT = 0, 1, 2
EPS = 1e-6                      # Beta samples are kept in [EPS, 1 - EPS] (stored value = the clamped one)
HEADS = ("logits", "lev_logits", "sl_logits", "tp_logits", "size_ab", "slv_ab", "tpv_ab")
MASKS = {"mask": "action_mask", "lev_mask": "lev_mask", "sl_mask": "sl_mask", "tp_mask": "tp_mask"}
SPEC_KEYS = ("lev_max", "size_frac_min", "sl_bps_min", "sl_bps_max", "tp_bps_min", "tp_bps_max")


def is_continuous(env_cfg: dict) -> bool:
    return env_cfg.get("action_mode", "discrete") == "continuous"


def spec(env_cfg: dict) -> dict:
    return {k: env_cfg[k] for k in SPEC_KEYS}


def sizes(sp: dict, action_style: str = "impulse") -> list[int]:
    """Output sizes of the actor network: order/target logits + lev_max + 3 + 3 logits, then 3 x (alpha, beta)."""
    n_ord = len(TARGET_SIDES) if action_style == "target_side" else len(ORDER)
    return [n_ord, int(sp["lev_max"]), len(TPSL), len(TPSL), 2, 2, 2]


def pos_side_from_account(account: torch.Tensor) -> torch.Tensor:
    """Exact current position side `0=FLAT, 1=LONG, 2=SHORT` from `account[..., 0]` (`pos_notional_rel`)."""
    p = account[..., 0]
    return torch.where(p > 0.0, torch.ones_like(p, dtype=torch.long),
                       torch.where(p < 0.0, torch.full_like(p, 2, dtype=torch.long),
                                   torch.zeros_like(p, dtype=torch.long)))


def pos_side_from_account_np(account: np.ndarray) -> np.ndarray:
    p = np.asarray(account)[..., 0]
    return np.where(p > 0.0, 1, np.where(p < 0.0, 2, 0)).astype(np.int64)


def target_mask_from_order_mask(order_mask: torch.Tensor, pos_side: torch.Tensor) -> torch.Tensor:
    """Map engine 4-action mask `[NOOP, CLOSE, BUY, SELL]` + `pos_side` -> legal 3-state `[FLAT, LONG, SHORT]` mask."""
    is_flat = pos_side == TGT_FLAT
    is_long = pos_side == TGT_LONG
    is_short = pos_side == TGT_SHORT
    m_noop = order_mask[..., 0]
    m_close = order_mask[..., 1]
    m_buy = order_mask[..., 2]
    m_sell = order_mask[..., 3]
    ok_flat = torch.where(is_flat, m_noop, m_close)
    ok_long = torch.where(is_long, m_noop, torch.where(is_flat, m_buy, m_close))
    ok_short = torch.where(is_short, m_noop, torch.where(is_flat, m_sell, m_close))
    return torch.stack((ok_flat, ok_long, ok_short), dim=-1)


def _beta(ab: torch.Tensor) -> Beta:
    ab = ab.float()
    a = 1.0 + torch.nn.functional.softplus(ab[..., 0])
    b = 1.0 + torch.nn.functional.softplus(ab[..., 1])
    return Beta(a, b, validate_args=False)


def beta_params(ab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    d = _beta(ab)
    return d.concentration1, d.concentration0


def beta_mode(d: Beta) -> torch.Tensor:
    a, b = d.concentration1, d.concentration0
    den = a + b - 2.0
    m = torch.where(den > 1e-6, (a - 1.0) / den.clamp_min(1e-6), a / (a + b))
    return m.clamp(EPS, 1.0 - EPS)


class HybridActionDist(torch.distributions.Distribution):
    """Joint distribution of the continuous action (see the module docstring)."""
    arg_constraints: dict = {}

    def __init__(self, logits, mask, lev_logits, lev_mask, sl_logits, sl_mask, tp_logits, tp_mask, size_ab, slv_ab,
                 tpv_ab):
        self.cats = [MaskedCategorical(logits=logits, mask=mask), MaskedCategorical(logits=lev_logits, mask=lev_mask),
                     MaskedCategorical(logits=sl_logits, mask=sl_mask), MaskedCategorical(logits=tp_logits, mask=tp_mask)]
        self.betas = [_beta(size_ab), _beta(slv_ab), _beta(tpv_ab)]
        super().__init__(batch_shape=logits.shape[:-1], validate_args=False)

    def sample(self, sample_shape=torch.Size()):
        c = [p.sample(sample_shape).float() for p in self.cats]
        u = [b.sample(sample_shape).clamp(EPS, 1.0 - EPS) for b in self.betas]
        return torch.stack(c + u, -1)

    @staticmethod
    def active(value: torch.Tensor) -> list[torch.Tensor]:
        o, s, t = value[..., 0], value[..., 2], value[..., 3]
        return [(o == BUY) | (o == SELL), s == SET, t == SET]

    def log_prob(self, value):
        lp = sum(p.log_prob(value[..., k].long()) for k, p in enumerate(self.cats))
        for j, (b, on) in enumerate(zip(self.betas, self.active(value))):
            u = value[..., 4 + j].clamp(EPS, 1.0 - EPS)
            lp = lp + torch.where(on, b.log_prob(u), torch.zeros_like(u))
        return lp

    def parts_log_prob(self, value) -> dict:
        """Per-element terms (inactive continuous terms = 0), for the replay view and tests."""
        out = {n: p.log_prob(value[..., k].long()) for n, (k, p) in zip(("order", "lev", "sl", "tp"),
                                                                         enumerate(self.cats))}
        for n, j, b, on in zip(("size", "sl_dist", "tp_dist"), range(3), self.betas, self.active(value)):
            u = value[..., 4 + j].clamp(EPS, 1.0 - EPS)
            out[n] = torch.where(on, b.log_prob(u), torch.zeros_like(u))
        return out

    def entropy(self):
        h = sum(p.entropy() for p in self.cats)
        po, ps, pt = self.cats[0].probs, self.cats[2].probs, self.cats[3].probs
        w = [po[..., BUY] + po[..., SELL], ps[..., SET], pt[..., SET]]
        return h + sum(wi * b.entropy() for wi, b in zip(w, self.betas))

    def entropy_normalized(self):
        """Balanced exploration entropy for continuous taker actions:
          * each of the 4 categorical heads (order, leverage, SL, TP) is divided by its constant max entropy ln(K)
            so all four sit on [0, 1] and 40-way leverage (ln 40 = 3.69) cannot drown out order choice (ln 4 = 1.39);
          * the activation weights P(BUY|SELL), P(SL SET), P(TP SET) multiplying the 3 Beta differential entropies
            are detached so strictly-negative Beta entropy (a, b = 1 + softplus > 1 => H(Beta) < 0) never penalizes
            opening positions or setting SL/TP relative to NOOP/KEEP.
        """
        h = sum(p.entropy() / math.log(p.logits.shape[-1]) for p in self.cats)
        po, ps, pt = self.cats[0].probs, self.cats[2].probs, self.cats[3].probs
        w = [(po[..., BUY] + po[..., SELL]).detach(), ps[..., SET].detach(), pt[..., SET].detach()]
        return h + sum(wi * b.entropy() for wi, b in zip(w, self.betas))

    def entropy_normalized_active_lev(self):
        """Same as `entropy_normalized`, except the leverage head's normalized entropy is weighted by detached
        `P(BUY) + P(SELL)`: leverage is explored when trading, never pushed upward toward 20.5x while sitting flat."""
        po, ps, pt = self.cats[0].probs, self.cats[2].probs, self.cats[3].probs
        p_trade = (po[..., BUY] + po[..., SELL]).detach()
        h = (
            self.cats[0].entropy() / math.log(self.cats[0].logits.shape[-1])
            + p_trade * (self.cats[1].entropy() / math.log(self.cats[1].logits.shape[-1]))
            + self.cats[2].entropy() / math.log(self.cats[2].logits.shape[-1])
            + self.cats[3].entropy() / math.log(self.cats[3].logits.shape[-1])
        )
        w = [p_trade, ps[..., SET].detach(), pt[..., SET].detach()]
        return h + sum(wi * b.entropy() for wi, b in zip(w, self.betas))

    @property
    def mode(self):
        c = [p.mode.float() for p in self.cats]
        return torch.stack(c + [beta_mode(b) for b in self.betas], -1)

    @property
    def deterministic_sample(self):
        return self.mode


class TargetActionDist(HybridActionDist):
    """State-based continuous action distribution: head 0 chooses target side `[0=FLAT, 1=LONG, 2=SHORT]`.

    Eliminates the 99.9% NOOP vs 0.05% CLOSE impulse asymmetry on 1-minute bars:
      * holding the current side (`tgt == pos_side`) sends engine `NOOP` ($0 order fees),
      * opening from FLAT (`pos_side == 0 & tgt in (1, 2)`) sends `BUY`/`SELL` with `(lev, size, SL, TP)`,
      * exiting or reversing (`pos_side != 0 & tgt != pos_side`) sends `CLOSE` cleanly (freeing 100% margin so
        an opposite-side target opens cleanly 1 minute later at the actor's exact leverage & size).
    `size Beta` enters `log_prob` strictly when opening from FLAT; leverage entropy in `entropy_normalized_active_lev`
    is weighted strictly by detached `P(open from FLAT)`.
    """

    def __init__(self, logits, order_mask, pos_side, lev_logits, lev_mask, sl_logits, sl_mask, tp_logits, tp_mask,
                 size_ab, slv_ab, tpv_ab):
        self.pos_side = pos_side.long()
        tgt_mask = target_mask_from_order_mask(order_mask, self.pos_side)
        super().__init__(logits, tgt_mask, lev_logits, lev_mask, sl_logits, sl_mask, tp_logits, tp_mask,
                         size_ab, slv_ab, tpv_ab)

    def active(self, value: torch.Tensor) -> list[torch.Tensor]:
        tgt, s, t = value[..., 0].long(), value[..., 2].long(), value[..., 3].long()
        is_open = (self.pos_side == TGT_FLAT) & ((tgt == TGT_LONG) | (tgt == TGT_SHORT))
        return [is_open, s == SET, t == SET]

    def entropy(self):
        h = sum(p.entropy() for p in self.cats)
        po, ps, pt = self.cats[0].probs, self.cats[2].probs, self.cats[3].probs
        is_flat = (self.pos_side == TGT_FLAT).to(po.dtype)
        w = [is_flat * (po[..., TGT_LONG] + po[..., TGT_SHORT]), ps[..., SET], pt[..., SET]]
        return h + sum(wi * b.entropy() for wi, b in zip(w, self.betas))

    def entropy_normalized(self):
        h = sum(p.entropy() / math.log(p.logits.shape[-1]) for p in self.cats)
        po, ps, pt = self.cats[0].probs, self.cats[2].probs, self.cats[3].probs
        is_flat = (self.pos_side == TGT_FLAT).to(po.dtype)
        w = [(is_flat * (po[..., TGT_LONG] + po[..., TGT_SHORT])).detach(), ps[..., SET].detach(), pt[..., SET].detach()]
        return h + sum(wi * b.entropy() for wi, b in zip(w, self.betas))

    def entropy_normalized_active_lev(self):
        po, ps, pt = self.cats[0].probs, self.cats[2].probs, self.cats[3].probs
        is_flat = (self.pos_side == TGT_FLAT).to(po.dtype)
        p_open = (is_flat * (po[..., TGT_LONG] + po[..., TGT_SHORT])).detach()
        h = (
            self.cats[0].entropy() / math.log(self.cats[0].logits.shape[-1])
            + p_open * (self.cats[1].entropy() / math.log(self.cats[1].logits.shape[-1]))
            + self.cats[2].entropy() / math.log(self.cats[2].logits.shape[-1])
            + self.cats[3].entropy() / math.log(self.cats[3].logits.shape[-1])
        )
        w = [p_open, ps[..., SET].detach(), pt[..., SET].detach()]
        return h + sum(wi * b.entropy() for wi, b in zip(w, self.betas))


def target_to_engine_action(action: np.ndarray, pos_side: np.ndarray) -> np.ndarray:
    """Translate `[N, 7]` target-side actions (`0=FLAT, 1=LONG, 2=SHORT`) + `pos_side [N]` into engine
    `cont_action` `[N, 7]` (`0=NOOP, 1=CLOSE, 2=BUY, 3=SELL`) without mutating `action`."""
    a = np.asarray(action, dtype=np.float32).copy()
    tgt = np.rint(a[..., 0]).astype(np.int64)
    ps = np.asarray(pos_side, dtype=np.int64)
    eng = np.zeros_like(tgt)                                      # default: 0 = NOOP (hold current side)
    eng[(ps == TGT_FLAT) & (tgt == TGT_LONG)] = BUY               # 2 = BUY
    eng[(ps == TGT_FLAT) & (tgt == TGT_SHORT)] = SELL             # 3 = SELL
    eng[(ps != TGT_FLAT) & (tgt != ps)] = 1                       # 1 = CLOSE (exit or step-1 of clean reversal)
    a[..., 0] = eng.astype(np.float32)
    return a


def step_target(core, action: np.ndarray, pos_side: np.ndarray, sp: dict) -> dict:
    return step(core, target_to_engine_action(action, pos_side), sp)


# ------------------------------------------------------------------------------------------- engine values
def values(action: np.ndarray, sp: dict) -> dict:
    """float32 [N, 7] actions -> engine arrays (int64 kinds, integer leverage, float64 values)."""
    a = np.asarray(action)
    u = a[:, 4:7].astype(np.float64)
    fmin = float(sp["size_frac_min"])
    lsl = (math.log(sp["sl_bps_min"]), math.log(sp["sl_bps_max"]))
    ltp = (math.log(sp["tp_bps_min"]), math.log(sp["tp_bps_max"]))
    return {"kind": np.rint(a[:, 0]).astype(np.int64), "lev": np.rint(a[:, 1]).astype(np.int64) + 1,
            "sl_kind": np.rint(a[:, 2]).astype(np.int64), "tp_kind": np.rint(a[:, 3]).astype(np.int64),
            "frac": fmin + u[:, 0] * (1.0 - fmin),
            "sl_bps": np.exp(lsl[0] + u[:, 1] * (lsl[1] - lsl[0])),
            "tp_bps": np.exp(ltp[0] + u[:, 2] * (ltp[1] - ltp[0]))}


def step(core, action: np.ndarray, sp: dict) -> dict:
    v = values(action, sp)
    c = np.ascontiguousarray
    return core.step_cont(c(v["kind"]), c(v["frac"]), c(v["lev"]), c(v["sl_kind"]), c(v["sl_bps"]), c(v["tp_kind"]),
                          c(v["tp_bps"]))


def flat_action(n: int, lev_idx: int = 0) -> np.ndarray:
    """FLAT: no order, leverage option 0 (= the reset leverage), keep SL / TP."""
    a = np.zeros((n, 7), np.float32)
    a[:, 1] = lev_idx
    a[:, 4:] = 0.5
    return a


def engine_step(core, action: np.ndarray, env_cfg: dict) -> dict:
    """One engine step for an action array of either mode (discrete int64 [N, 4] / continuous float32 [N, 7])."""
    if is_continuous(env_cfg):
        return step(core, np.asarray(action, np.float32), spec(env_cfg))
    return core.step(np.ascontiguousarray(np.asarray(action).astype(np.int64)))


def describe(v: dict, i: int) -> str:
    k = int(v["kind"][i])
    s = ORDER[k] + (f" {v['frac'][i]:.2%}" if k in (BUY, SELL) else "") + f", lev {int(v['lev'][i])}x"
    for name, kk, d in (("SL", "sl_kind", "sl_bps"), ("TP", "tp_kind", "tp_bps")):
        s += f", {name} " + (f"SET {v[d][i]:.1f} bps" if v[kk][i] == SET else TPSL[int(v[kk][i])])
    return s
