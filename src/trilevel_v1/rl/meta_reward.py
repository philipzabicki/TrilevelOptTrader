"""Meta-learned reward for PPO s00 (configs/rl_meta_reward_v1.json, user instruction 2026-11-25).

A small MLP (2 x 32, tanh, one output) returns the WHOLE reward PPO receives. Its input is one transition:
  market   the standardised feature row available at the decision (same row the policy sees), scaled with the reward
           network's own frozen scaler (internal meta-training period), so the function does not change with the
           scaler of the agent that later uses it;
  account  the 24 own account / position / SL-TP fields before the step and after it (engine observation after the
           step, before any episode reset) + equity before / after (USD relative to 100 and floored log);
  action   one-hot of the four s00 action elements (order, leverage, SL, TP);
  exec     what the engine actually executed in the step: fees, funding, turnover, realised PnL, bad debt, signed
           position change, positions before / after (notional / equity before), fill ratio, fills / rejects,
           liquidation, leverage change / reject, data limit, SL / TP exits and their fees, liquidation fees,
           status / reason codes (one-hot), termination.
No component (turnover, drawdown, exposure penalty) is defined in advance: the network is the whole function.

Meta step (one per PPO iteration and run, the two runs' meta-gradients averaged into one reward-network update):
  1. the inner batch (B x H transitions) is collected by the current actor theta (no_grad, as s00);
  2. rewards r_phi of every transition -> GAE with the critic's (detached) values -> whole-batch standardised
     advantages A(phi), all differentiable w.r.t. phi (hpo_train runs GAE under no_grad: replaced here by `gae`);
  3. trial actor step theta' = theta - alpha * grad_theta L(theta; A(phi)), L = the PPO actor loss of s00 (clipped
     ratio objective + entropy bonus) at the rollout policy, same heads, masks and log-probabilities, graph kept
     (create_graph); theta' lives in a separate dict, the real actor and its Adam are untouched;
  4. fresh stochastic trajectories of theta' on the outer period (continuous 4 h accounts from 100 USDC, simulator
     accounting, data limits continue as in the s00 evaluation); outer result per account = ln(max(E_end, 1) / 100)
     (an exhausted account gives ln(1 / 100), as the s00 evaluation);
  5. g = policy-gradient estimate of the mean outer result w.r.t. theta' (reward-to-go of the per-minute floored
     log-equity changes, which sum to the outer result; per-minute baseline = mean over live accounts);
  6. d(outer)/d(phi) = (d theta'/d phi)^T g by autograd through the trial step; reward network updated (Adam,
     ascent). The simulator stays outside the graph.
  7. the real PPO update of actor and critic (hpo_train._update, unchanged) on the same inner batch with rewards of
     the updated reward network (no_grad).
Optional initialisation (separate stage): supervised regression of the network on equity_after - equity_before on
inner-period transitions; it is never used after the stage ends (no reconstruction term in the meta path).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from tensordict import TensorDict
from torch import nn
from torch.func import functional_call
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.objectives.ppo import _standardize

from . import env as E
from . import hpo_models as HM
from .hpo_train import Trainer
from .train import FactoredMaskedCategorical

N_CODES = 8
EXEC_NAMES = ["fees_rel", "funding_rel", "turnover_rel", "realized_rel", "bad_debt_rel", "dpos_notional_rel",
              "pos_before_notional_rel", "pos_after_notional_rel", "fill_ratio", "n_fills", "n_rejects", "liquidated",
              "lev_changed", "lev_reject", "data_limited", "sl_n", "tp_n", "fees_tpsl_rel", "fees_liq_rel",
              "terminated", "equity_before_rel", "equity_after_rel", "log_equity_before", "log_equity_after"] + \
             [f"act_status_{k}" for k in range(N_CODES)] + [f"act_reason_{k}" for k in range(N_CODES)]


def exec_block(out: dict, e0: float = 100.0, floor: float = 1.0) -> np.ndarray:
    """[B, len(EXEC_NAMES)] float32 from one engine step record."""
    g = lambda k: np.asarray(out[k], np.float64)  # noqa: E731
    eb, ea = g("equity_before"), g("equity_after")
    den = np.maximum(eb, 1e-9)
    pb, pa, mb, ma = g("pos_before"), g("pos_after"), g("mark_before"), g("mark_after")
    req, fill = np.abs(g("act_req_lots")), np.abs(g("act_fill_lots"))
    cols = [g("fees") / den, g("funding") / den, g("turnover") / den, g("realized") / den, g("bad_debt") / den,
            (pa - pb) * ma / den, pb * mb / den, pa * ma / den, np.where(req > 0, fill / np.maximum(req, 1e-12), 0.0),
            g("n_fills"), g("n_rejects"), g("liquidated"), g("lev_changed"), g("lev_reject"), g("data_limited"),
            g("sl_n"), g("tp_n"), g("fees_tpsl") / den, g("fees_liq") / den, g("terminated"),
            (eb - e0) / e0, (ea - e0) / e0, np.log(np.maximum(eb, floor) / e0), np.log(np.maximum(ea, floor) / e0)]
    x = np.stack(cols, 1)
    oh = []
    for k in ("act_status", "act_reason"):
        c = np.clip(g(k).astype(np.int64), 0, N_CODES - 1)
        oh.append(np.eye(N_CODES)[c])
    return np.ascontiguousarray(np.concatenate([x] + oh, 1), np.float32)


def onehot_actions(action: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
    return torch.cat([nn.functional.one_hot(action[..., k], d).float() for k, d in enumerate(dims)], -1)


def aux_vector(acc_before: torch.Tensor, acc_after: torch.Tensor, action: torch.Tensor, ex: torch.Tensor,
               dims) -> torch.Tensor:
    return torch.cat([acc_before.float(), acc_after.float(), onehot_actions(action, dims), ex.float()], -1)


class RewardNet(nn.Module):
    """r = MLP([market row, aux]) with input standardisation statistics (buffers, set once from the initialisation
    transitions; not weights). Two hidden layers of 32, tanh, one linear output = the reward."""

    def __init__(self, n_market: int, n_aux: int, hidden: int = 32):
        super().__init__()
        d = n_market + n_aux
        self.n_market, self.n_aux = n_market, n_aux
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 1))

    def set_stats(self, x: torch.Tensor, sd_floor: float = 1e-2) -> None:
        self.mu.copy_(x.mean(0))
        self.sd.copy_(x.std(0).clamp_min(sd_floor))

    def forward(self, market: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        x = torch.cat([market.float(), aux.float()], -1)
        return self.net((x - self.mu) / self.sd).squeeze(-1)


# ------------------------------------------------------------------------------------------------- GAE
def gae(r, v, nv, done, term, gamma: float, lmbda: float):
    """Differentiable GAE over [B, H] (TorchRL semantics: bootstrap unless terminated, trace cut at done).
    Returns (advantage, value_target)."""
    nt, nd = 1.0 - term.float(), 1.0 - done.float()
    delta = r + gamma * nv * nt - v
    H = r.shape[1]
    out = [None] * H
    a = torch.zeros_like(r[:, 0])
    for t in range(H - 1, -1, -1):
        a = delta[:, t] + gamma * lmbda * nd[:, t] * a
        out[t] = a
    adv = torch.stack(out, 1)
    return adv, adv + v


# ------------------------------------------------------------------------------------- actor function
def actor_net(actor) -> HM.Net:
    return next(m for m in actor.modules() if isinstance(m, HM.Net))


def dist_of(net: HM.Net, params: dict, td: TensorDict, dims) -> FactoredMaskedCategorical:
    logits = functional_call(net, params, (td["feat_idx"], td["account"]))
    kw = {"logits": logits[0], "mask": td["action_mask"], "lev_logits": logits[1], "lev_mask": td["lev_mask"]}
    if len(dims) == 4:
        kw.update(sl_logits=logits[2], sl_mask=td["sl_mask"], tp_logits=logits[3], tp_mask=td["tp_mask"])
    return FactoredMaskedCategorical(**kw)


def trial_step(net: HM.Net, flat: TensorDict, adv_std: torch.Tensor, alpha: float, ent_coef: float, dims,
               create_graph: bool = True) -> tuple[dict, dict]:
    """theta' = theta - alpha * grad L, L = -(mean(A * ratio)) - ent_coef * mean(entropy) at the rollout policy
    (ratio = exp(logp - logp.detach()) = 1, so the clip of s00 does not bind). Full batch, fp32. Returns (theta'
    dict of tensors carrying the graph to phi, diagnostics)."""
    params = {k: p for k, p in net.named_parameters()}
    d = dist_of(net, params, flat, dims)
    lp = d.log_prob(flat["action"])
    ratio = torch.exp(lp - lp.detach())
    ent = d.entropy()
    loss = -(adv_std * ratio).mean() - ent_coef * ent.mean()
    grads = torch.autograd.grad(loss, list(params.values()), create_graph=create_graph)
    new = {k: p.detach() - alpha * g for (k, p), g in zip(params.items(), grads)}
    gn = float(torch.sqrt(sum((g.detach() ** 2).sum() for g in grads)))
    return new, {"trial_grad_norm": gn, "trial_step_norm": alpha * gn}


def detached_copy(theta: dict) -> dict:
    return {k: v.detach().clone() for k, v in theta.items()}


# ------------------------------------------------------------------------------------- outer rollout
class OuterSampler:
    """Fresh stochastic 4 h accounts of a parameter set theta' on the outer period (one engine batch, reset_at to
    seeded uniform minute starts with the whole account inside a segment)."""

    def __init__(self, market, env_cfg: dict, segments: list[tuple[int, int]], n_accounts: int, threads: int, obs,
                 device):
        self.env_cfg = dict(env_cfg)
        self.core = None
        self.market = market
        self.segments = segments
        self.B = int(n_accounts)
        self.threads = threads
        self.obs = obs
        self.device = device
        self.n_steps = int(round(self.env_cfg["episode_len_ms"] / self.env_cfg["decision_interval_ms"]))
        import hlsim
        self.core = hlsim.HlEnv(market, self.env_cfg, self.B, threads)
        step = int(self.env_cfg["decision_interval_ms"]) * 1_000_000
        ep = int(round(self.env_cfg["episode_len_ms"] * 1e6))
        self.starts = np.concatenate([np.arange(a, b - ep + 1, step, dtype=np.int64) for a, b in segments])

    def sample_starts(self, rng: np.random.Generator) -> np.ndarray:
        return self.starts[rng.integers(0, self.starts.size, self.B)]

    @torch.no_grad()
    def run(self, net: HM.Net, theta: dict, dims, t0: np.ndarray, ac, floor: float, e0: float) -> dict:
        out = self.core.reset_at([int(x) for x in t0])
        B, T = self.B, self.n_steps
        keep = {"feat_idx": [], "account": [], "action_mask": [], "lev_mask": [], "sl_mask": [], "tp_mask": [],
                "action": []}
        alive = np.ones((B, T), bool)
        dlog = np.zeros((B, T), np.float64)
        prev = np.full(B, math.log(e0))
        live = np.ones(B, bool)
        fees = np.zeros(B)
        turn = np.zeros(B)
        eq = np.full(B, e0)
        for t in range(T):
            td = self.obs.td(out)
            with ac():
                d = dist_of(net, theta, td, dims)
            a = d.sample()
            for k in keep:
                keep[k].append(a if k == "action" else td[k])
            alive[:, t] = live
            out = self.core.step(np.ascontiguousarray(a.cpu().numpy().astype(np.int64)))
            ea = np.asarray(out["equity_after"], np.float64)
            le = np.log(np.maximum(ea, floor))
            dlog[:, t] = np.where(live, le - prev, 0.0)
            fees += np.where(live, np.asarray(out["fees"], np.float64), 0.0)
            turn += np.where(live, np.asarray(out["turnover"], np.float64), 0.0)
            eq = np.where(live, ea, eq)
            prev = np.where(live, le, prev)
            term = np.asarray(out["terminated"], bool)
            live = live & ~term
        G = dlog.sum(1)
        return {"store": {k: torch.stack(v, 1) for k, v in keep.items()}, "alive": alive, "dlog": dlog,
                "result": G, "exhausted": ~live, "fees": fees, "turnover": turn, "equity_end": eq}


def outer_gradient(net: HM.Net, theta: dict, roll: dict, dims, chunk: int) -> tuple[dict, dict]:
    """Policy-gradient estimate of mean_i G_i w.r.t. theta (the values in `theta` as leaves): reward-to-go of the
    per-minute log-equity changes, baseline = per-minute mean of the reward-to-go over live accounts."""
    dev = roll["store"]["action"].device
    dlog = torch.from_numpy(roll["dlog"]).to(dev)
    alive = torch.from_numpy(roll["alive"]).to(dev)
    rtg = torch.flip(torch.cumsum(torch.flip(dlog, [1]), 1), [1])
    af = alive.double()
    base = (rtg * af).sum(0) / af.sum(0).clamp_min(1.0)
    w = ((rtg - base) * af).float()                          # [B, T]
    B = w.shape[0]
    leaves = {k: v.detach().clone().requires_grad_(True) for k, v in theta.items()}
    st = roll["store"]
    flat = TensorDict({k: v.reshape(-1, *v.shape[2:]) for k, v in st.items()}, batch_size=[w.numel()], device=dev)
    wf = w.reshape(-1)
    idx = torch.nonzero(alive.reshape(-1), as_tuple=True)[0]
    for s in range(0, idx.numel(), chunk):
        j = idx[s:s + chunk]
        part = flat[j]
        lp = dist_of(net, leaves, part, dims).log_prob(part["action"])
        ((lp * wf[j]).sum() / B).backward()
    g = {k: v.grad.detach() for k, v in leaves.items()}
    return g, {"outer_grad_norm": float(torch.sqrt(sum((x ** 2).sum() for x in g.values())))}


def meta_gradient(reward_net: RewardNet, market: torch.Tensor, aux: torch.Tensor, b_shape, v, nv, done, term,
                  gamma: float, lmbda: float, anet: HM.Net, flat: TensorDict, alpha: float, ent_coef: float, dims,
                  outer_fn, chunk: int = 16384):
    """The whole meta path of one inner batch: network rewards -> differentiable GAE -> standardised advantages ->
    trial step (graph kept) -> outer_fn(theta') = fresh stochastic trajectories (outside the graph) -> policy
    gradient g -> (d theta'/d phi)^T g. Only these terms enter: no DeltaE target, no reconstruction loss.
    Returns (meta-gradient list aligned with reward_net.parameters(), rewards (detached), outer rollout, info)."""
    phi = list(reward_net.parameters())
    r = reward_net(market, aux).reshape(b_shape)
    adv, _ = gae(r, v, nv, done, term, gamma, lmbda)
    a = _standardize(adv.reshape(-1))
    theta_new, ti = trial_step(anet, flat, a, alpha, ent_coef, dims)
    roll = outer_fn(detached_copy(theta_new))
    g, oi = outer_gradient(anet, theta_new, roll, dims, chunk)
    mg = meta_grad(theta_new, g, phi)
    return mg, r.detach(), roll, {**ti, **oi}


def meta_grad(theta_new: dict, g_outer: dict, phi: list[torch.Tensor]) -> list[torch.Tensor]:
    """d(outer)/d(phi) = (d theta'/d phi)^T g (ascent direction)."""
    ks = list(theta_new)
    gs = torch.autograd.grad([theta_new[k] for k in ks], phi, grad_outputs=[g_outer[k] for k in ks],
                             allow_unused=True)
    return [torch.zeros_like(p) if x is None else x for p, x in zip(phi, gs)]


# --------------------------------------------------------------------------------------- PPO trainer
class RewardTrainer(Trainer):
    """hpo_train.Trainer with a selectable reward and the extra per-transition record the reward network needs.

    reward_mode: "delta_usd" (s00: equity_after - equity_before), "log_return" (ln(max(E_after, floor)) -
    ln(max(E_before, floor)), floor = min_equity_terminate_usd of the evaluation), "net" (frozen reward network),
    "meta" (rewards set after the rollout by the meta loop; the rollout stores the network input)."""

    def __init__(self, *a, reward_mode: str = "delta_usd", reward_net: RewardNet | None = None,
                 reward_table: torch.Tensor | None = None, **k):
        super().__init__(*a, **k)
        if reward_mode not in ("delta_usd", "log_return", "net", "meta"):
            raise ValueError(reward_mode)
        self.reward_mode = reward_mode
        self.reward_net = reward_net
        self.reward_table = reward_table
        self.floor = float(self.env_cfg["min_equity_terminate_usd"])
        self.e0 = float(self.env_cfg["equity0_usd"])

    def _rollout(self, core, state: dict) -> TensorDict:
        B, H = self.B, self.H
        cur = state["td"]
        steps = []
        need_aux = self.reward_mode in ("net", "meta")
        for _ in range(H):
            with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM), self._ac():
                a = self.actor(cur.clone(False))
                v = self.critic(cur.select("feat_idx", "account"))["state_value"]
            act = a["action"].cpu().numpy().astype(np.int64)
            out = core.step(np.ascontiguousarray(act))
            eb = np.asarray(out["equity_before"], np.float64)
            ea = np.asarray(out["equity_after"], np.float64)
            de = ea - eb
            term = np.asarray(out["terminated"], bool)
            done = term | np.asarray(out["truncated"], bool)
            nxt = self.obs.td(out)
            rec = {"feat_idx": cur["feat_idx"], "account": cur["account"], "action_mask": cur["action_mask"],
                   "lev_mask": cur["lev_mask"], "sl_mask": cur["sl_mask"], "tp_mask": cur["tp_mask"],
                   "action": a["action"], self.lp_key: a[self.lp_key], "state_value": v,
                   "next_feat_idx": nxt["feat_idx"], "next_account": nxt["account"],
                   "delta_usd": torch.from_numpy(de.astype(np.float32)).to(self.device),
                   "done": torch.from_numpy(done).to(self.device).unsqueeze(-1),
                   "terminated": torch.from_numpy(term).to(self.device).unsqueeze(-1)}
            if need_aux:
                ex = torch.from_numpy(exec_block(out, self.e0, self.floor)).to(self.device)
                rec["aux"] = aux_vector(cur["account"], nxt["account"], a["action"], ex, self.dims)
            if self.reward_mode == "delta_usd":
                rew = de
            elif self.reward_mode == "log_return":
                rew = np.log(np.maximum(ea, self.floor)) - np.log(np.maximum(eb, self.floor))
            elif self.reward_mode == "net":
                with torch.no_grad():
                    rew = self.reward_net(self.reward_table[cur["feat_idx"]], rec["aux"]).double().cpu().numpy()
            else:
                rew = np.zeros(B)
            rec["reward"] = torch.from_numpy(np.asarray(rew, np.float32)).to(self.device).unsqueeze(-1)
            steps.append(TensorDict(rec, batch_size=[B], device=self.device))
            state["acc"]["equity_delta_usd"] += float(de.sum())
            state["acc"]["fees_usd"] += float(np.asarray(out["fees"]).sum())
            state["acc"]["liquidations"] += int(np.asarray(out["liquidated"]).sum())
            state["acc"]["episodes_done"] += int(done.sum())
            if done.any():
                seeds = [E.splitmix(state["base"], i, int(state["ep"][i])) if done[i] else 0 for i in range(B)]
                state["ep"][done] += 1
                out = core.reset_masked(seeds, done.tolist())
                cur = self.obs.td(out)
            else:
                cur = nxt
        state["td"] = cur
        batch = torch.stack(steps, dim=1)
        nv = torch.empty_like(batch["state_value"])
        nv[:, :-1] = batch["state_value"][:, 1:]
        need = batch["done"].squeeze(-1).clone()
        need[:, -1] = True
        sel = need.nonzero(as_tuple=True)
        if sel[0].numel():
            with torch.no_grad():
                sub = TensorDict({"feat_idx": batch["next_feat_idx"][sel], "account": batch["next_account"][sel]},
                                 batch_size=[sel[0].numel()], device=self.device)
                nv[sel] = self._value_chunks(sub)
        batch.set(("next", "state_value"), nv)
        batch.set(("next", "reward"), batch["reward"])
        batch.set(("next", "done"), batch["done"])
        batch.set(("next", "terminated"), batch["terminated"])
        return batch

    # -------------------------------------------------------------------------------- meta helpers
    def set_rewards(self, batch: TensorDict, r: torch.Tensor) -> None:
        r = r.detach().float().reshape(batch["reward"].shape)
        batch.set("reward", r)
        batch.set(("next", "reward"), r)

    def advantages(self, batch: TensorDict) -> None:
        with torch.no_grad():
            self.adv(batch, time_dim=1)
