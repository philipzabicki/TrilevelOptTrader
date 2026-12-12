"""PPO training of one (configuration, seed) of the PPO study (configs/rl_ppo_study_v1.json).

Data schedule (common to every configuration of a seed, independent of the number of accounts B and of the rollout
length H):
  * fragment visits: the low-discrepancy visit sequence of the earlier pilots (hpo_train.pass_order, one pass after
    another over the 67 training fragments of the whole development before the holdout);
  * a visit = 1024 episode slots of one fragment; a slot = one hour-long episode of 60 decisions (seed
    splitmix(env_base_seed(seed, visit), slot, ep), ep = 0, then +1 after an early termination inside the slot - the
    episode seeds of the earlier pilots);
  * the visits are taken in pairs (2p, 2p+1); a round = 60 consecutive decisions of every account; in a round half of
    the accounts serve slots of visit 2p and half the same slots of visit 2p+1 (one engine per fragment, the rollout
    is assembled from both groups). Round r covers slots [o/2, o/2 + B/2) of both visits, o = (r B) mod 2048, pair
    p = (r B) div 2048. Every B in {128, ..., 2048} divides 2048, so up to any decision count that is a multiple of
    B every visit has received the same number of decisions for every B (fragment quotas identical); B and H only
    change how the PPO batches are cut.
  * an episode ends with the engine's hour (truncation), an early termination (reset into the next seed of the same
    slot) or the end of the round (truncation of an episode restarted inside the round). A rollout boundary inside a
    round is technical: the account state carries over and the last step bootstraps from V(next observation).
Budget: in environment decisions. A threshold T (multiple of B) is reached exactly: the last rollout before it is
shortened to (T - decisions) / B steps. Checkpoints at the thresholds are resumable: actor, critic, optimizer, torch
CPU / CUDA RNG, decision counter, schedule position (global step) and the actions of the current round; on resume
the engines of the round are rebuilt and the stored actions replayed (the engine is deterministic), then the account
observation is compared with its stored sha256.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from tensordict import TensorDict
from torch import nn
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.ppo import _standardize
from torchrl.objectives.value import GAE

import hlsim

from . import cont_action as CA
from . import env as E
from . import hpo_train as HT
from . import ppo_nets as PN
from .train import explained_variance, grad_norm

EP = 60
VISIT_SLOTS = 1024
SU_SLOTS = 2 * VISIT_SLOTS
STEP_FIELDS_SUM = ("fees", "turnover", "liquidated", "liq_attempts", "liq_market_fills", "liq_vault", "liq_gap",
                   "bad_debt", "liq_vault_collateral", "fees_liq", "data_limited")


class Schedule:
    def __init__(self, frags: list[str], seed: int):
        self.frags, self.seed = list(frags), int(seed)
        self._seq: list[int] = []
        self._p = 0

    def frag(self, v: int) -> str:
        while len(self._seq) <= v:
            self._seq += [int(k) for k in HT.pass_order(len(self.frags), self.seed, self._p, "lowdisc")]
            self._p += 1
        return self.frags[self._seq[v]]

    @staticmethod
    def groups(r: int, B: int) -> list[tuple[int, int, int]]:
        """(visit, first slot, accounts) of the two groups of round r."""
        if SU_SLOTS % B or B % 2:
            raise ValueError("B must divide 2048 and be even")
        p, o = divmod(r * B, SU_SLOTS)
        half = B // 2
        return [(2 * p, o // 2, half), (2 * p + 1, o // 2, half)]

    def decisions_by_visit(self, B: int, T: int) -> dict[int, int]:
        """Decisions per visit up to T decisions (T multiple of B)."""
        if T % B:
            raise ValueError("T must be a multiple of B")
        steps = T // B
        out: dict[int, int] = {}
        for r in range((steps + EP - 1) // EP):
            k = min(EP, steps - r * EP)
            for v, _, n in self.groups(r, B):
                out[v] = out.get(v, 0) + n * k
        return out

    def slot_steps(self, B: int, T: int) -> dict[tuple[int, int], int]:
        """Decisions per (visit, slot) up to T (the minute-level coverage)."""
        steps = T // B
        out: dict[tuple[int, int], int] = {}
        for r in range((steps + EP - 1) // EP):
            k = min(EP, steps - r * EP)
            for v, s0, n in self.groups(r, B):
                for s in range(s0, s0 + n):
                    out[(v, s)] = out.get((v, s), 0) + k
        return out


def merge(parts: list[dict]) -> dict:
    if len(parts) == 1:
        return parts[0]
    out = {}
    for k in parts[0]:
        v = [np.asarray(p[k]) for p in parts]
        out[k] = np.concatenate(v, 0) if v[0].ndim >= 1 else v[0]
    return out


def obs_sha(out: dict) -> str:
    h = hashlib.sha256()
    for k in ("obs", "mask", "lev_mask", "sl_mask", "tp_mask", "t"):
        h.update(np.ascontiguousarray(out[k]).tobytes())
    return h.hexdigest()


class Trainer:
    """One run. P = {"actor": spec, "critic": spec, "ppo": {...}} (ppo_space.suggest)."""

    def __init__(self, P: dict, seed: int, out: Path, tab: PN.SignalTable, fs, env_cfg: dict, frags: list[str],
                 threads: int, device, log=print, micro: int | None = None, n_dev: int | None = None):
        self.P, self.pp, self.seed, self.out = P, P["ppo"], int(seed), Path(out)
        self.B, self.H = int(self.pp["num_envs"]), int(self.pp["rollout_len"])
        self.env_cfg, self.fs, self.threads, self.device, self.log = env_cfg, fs, int(threads), device, log
        self.n_dev = n_dev
        self.sched = Schedule(frags, seed)
        self.obs = HT.Obs(env_cfg, fs, device)
        self.sp = CA.spec(env_cfg)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(self.seed)
        self.actor, self.critic, self.holder = PN.build(P["actor"], P["critic"], tab.F, self.sp, tab, device)
        self.Wmax = PN.max_window(P["actor"], P["critic"])
        ent = float(self.pp["entropy_coef"])
        self.loss = ClipPPOLoss(self.actor, self.critic, clip_epsilon=float(self.pp["clip_epsilon"]),
                                entropy_bonus=ent > 0, entropy_coeff=ent if ent > 0 else None,
                                normalize_advantage=False, loss_critic_type=self.pp["critic_loss"],
                                critic_coeff=float(self.pp["critic_coef"]),
                                clip_value=None if self.pp["value_clip"] is None else float(self.pp["value_clip"]))
        self.adv = GAE(gamma=float(self.pp["gamma"]), lmbda=float(self.pp["gae_lambda"]), value_network=None,
                       average_gae=self.pp["adv_norm"] in ("rollout", "both"))
        self.lp_key = self.loss.tensor_keys.sample_log_prob
        self.opt = self._optimizer()
        self.micro = int(micro) if micro else self._micro_start()
        self.g = 0                 # global step (decisions per account so far)
        self.decisions = 0
        self.updates = 0
        self.metrics: list[dict] = []
        self.proc = psutil.Process()
        self._cores: list = []
        self._core_visits: list[int] = []
        self._markets: dict[str, object] = {}
        self._prefetch: threading.Thread | None = None
        self.ep = np.zeros(self.B, np.int64)
        self.round_actions: list[np.ndarray] = []
        self.cur: TensorDict | None = None
        self.cur_out: dict | None = None
        self.timing = {"collect_s": 0.0, "update_s": 0.0, "gae_s": 0.0, "market_s": 0.0}

    # --------------------------------------------------------------------------------------- optimizer
    def _optimizer(self):
        a_ids = {id(p) for p in self.actor.parameters()}
        c_ids = {id(p) for p in self.critic.parameters()}
        ga, gc = [], []
        for p in self.loss.parameters():
            if id(p) in a_ids:
                ga.append(p)
            elif id(p) in c_ids:
                gc.append(p)
            else:
                raise RuntimeError("loss parameter that is neither the actor's nor the critic's")
        if len(ga) != len(a_ids) or len(gc) != len(c_ids):
            raise RuntimeError("optimizer groups do not cover the actor and critic parameters")
        pp = self.pp
        kw = {"betas": (float(pp["beta1"]), float(pp["beta2"])), "eps": float(pp["adam_eps"]),
              "weight_decay": float(pp["weight_decay"])}
        cls = torch.optim.AdamW if pp["optimizer"] == "adamw" else torch.optim.Adam
        if pp["optimizer"] == "adamw" and float(pp["weight_decay"]) == 0.0:
            raise ValueError("adamw without weight decay is not part of the space")
        return cls([{"params": ga, "lr": float(pp["lr_actor"])}, {"params": gc, "lr": float(pp["lr_critic"])}], **kw)

    def _micro_start(self) -> int:
        """Starting micro-batch from the windows and widths (halved on CUDA out-of-memory; the gradient of a
        minibatch does not depend on it)."""
        cost = 0
        for s in (self.P["actor"], self.P["critic"]):
            W = int(s["window"])
            if s["family"] == "n155":
                a = s["arch"]
                cost += W * int(a["dim"]) * (2 + int(a["ff_mult"])) * int(a["layers"])
                continue
            w = {"mlp": max(s.get("units", [64])), "gru": s.get("hidden", 64), "tcn": s.get("channels", 32),
                 "transformer": s.get("width", 64) * (2 + s.get("ffn", 2))}[s["family"]]
            cost += W * w * (int(s.get("layers", s.get("blocks", 1))))
        m = 8192
        while m > 256 and m * cost > 5e8:
            m //= 2
        return m

    # ----------------------------------------------------------------------------------------- engines
    def _market(self, name: str):
        if name not in self._markets:
            t0 = time.perf_counter()
            self._markets[name] = E.make_market(name)[0]
            self.timing["market_s"] += time.perf_counter() - t0
        return self._markets[name]

    def _prefetch_pair(self, r: int):
        """Load the markets of the next round's pair in the background."""
        names = [self.sched.frag(v) for v, _, _ in Schedule.groups(r, self.B)]
        need = [n for n in names if n not in self._markets]
        if not need:
            return

        def go():
            for n in need:
                m = E.make_market(n)[0]
                self._markets.setdefault(n, m)
        self._prefetch = threading.Thread(target=go, daemon=True)
        self._prefetch.start()

    def _start_round(self) -> dict:
        r = self.g // EP
        if self._prefetch is not None:
            self._prefetch.join()
            self._prefetch = None
        groups = Schedule.groups(r, self.B)
        visits = [v for v, _, _ in groups]
        keep = {self.sched.frag(v) for v in visits} | {self.sched.frag(v) for v, _, _ in Schedule.groups(r + 1, self.B)}
        for n in list(self._markets):
            if n not in keep:
                del self._markets[n]
        if visits != self._core_visits:
            self._cores = [hlsim.HlEnv(self._market(self.sched.frag(v)), self.env_cfg, n, self.threads)
                           for v, _, n in groups]
            self._core_visits = visits
        parts = []
        self.ep[:] = 0
        for (v, s0, n), core in zip(groups, self._cores):
            base = HT.env_base_seed(self.seed, v)
            parts.append(core.reset_masked([E.splitmix(base, s0 + i, 0) for i in range(n)], [True] * n))
        self.round_actions = []
        self._prefetch_pair(r + 1)
        return merge(parts)

    def _step(self, act: np.ndarray) -> dict:
        parts, j = [], 0
        for core in self._cores:
            n = core.batch
            parts.append(CA.step(core, act[j:j + n], self.sp))
            j += n
        return merge(parts)

    def _reset_done(self, done: np.ndarray) -> dict:
        r = self.g // EP
        parts, j = [], 0
        for (v, s0, n), core in zip(Schedule.groups(r, self.B), self._cores):
            d = done[j:j + n]
            base = HT.env_base_seed(self.seed, v)
            seeds = [E.splitmix(base, s0 + i, int(self.ep[j + i]) + 1) if d[i] else 0 for i in range(n)]
            self.ep[j:j + n][d] += 1
            parts.append(core.reset_masked(seeds, d.tolist()))
            j += n
        return merge(parts)

    def _check_rows(self, idx: np.ndarray) -> None:
        if idx.min() - self.Wmax + 1 < 1 or (self.n_dev is not None and idx.max() >= self.n_dev):
            raise RuntimeError(f"signal window outside the development rows: {idx.min()} .. {idx.max()}")

    def _td(self, out: dict) -> TensorDict:
        td = self.obs.td(out)
        self._check_rows(td["feat_idx"].cpu().numpy() if td["feat_idx"].is_cuda else td["feat_idx"].numpy())
        return td

    # --------------------------------------------------------------------------------------- rollout
    def _ac(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def _advance(self, act: np.ndarray, stats: dict | None):
        """One environment step of every account with the given actions (also used to replay a round on resume)."""
        out = self._step(act)
        self.round_actions.append(act)
        term = np.asarray(out["terminated"], bool)
        trunc = np.asarray(out["truncated"], bool)
        round_end = self.g % EP == EP - 1
        done = term | trunc | round_end
        if stats is not None:
            for f in STEP_FIELDS_SUM:
                stats[f] = stats.get(f, 0.0) + float(np.asarray(out[f], np.float64).sum())
            stats["episodes_done"] = stats.get("episodes_done", 0) + int(done.sum())
        self.g += 1
        self.decisions += self.B
        nxt_out = out
        if round_end:
            cur_out = None          # the next step starts a new round
        elif (term | trunc).any():
            cur_out = self._reset_done(term | trunc)
        else:
            cur_out = out
        return out, nxt_out, cur_out, term, done

    def _rollout(self, h: int) -> TensorDict:
        steps, stats = [], {}
        for _ in range(h):
            if self.g % EP == 0:
                self.cur_out = self._start_round()
                self.cur = self._td(self.cur_out)
            cur = self.cur
            with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM), self._ac():
                a = self.actor(cur.clone(False))
                v = self.critic(cur.select("feat_idx", "account"))["state_value"]
            act = a["action"].float().cpu().numpy()
            out, nxt_out, cur_out, term, done = self._advance(act, stats)
            ea, eb = np.asarray(out["equity_after"], np.float64), np.asarray(out["equity_before"], np.float64)
            if self.pp.get("reward", "equity_delta_usd") == "log_growth":
                # log(E_after / E_before); an account at or below zero is floored at 1e-6 USDC (counted)
                stats["log_floor"] = stats.get("log_floor", 0) + int((ea <= 1e-6).sum())
                rew = np.log(np.maximum(ea, 1e-6) / eb)
            elif self.pp.get("reward", "equity_delta_usd") == "log_growth_open_free_no_funding":
                # n155 study v2 (user 2026-12-11): log growth of capital without funding; a step that opens a
                # position from flat does not pay its entry costs (fee + execution price vs mark). A step that
                # also closes in the same minute (SL / TP / liquidation) keeps its full costs (fees of the open
                # and the close are not separated by the engine) - counted in stats["open_same_step_close"].
                fund = np.asarray(out["funding"], np.float64)
                fees = np.asarray(out["fees"], np.float64)
                evm = np.asarray(out["exec_vs_mark"], np.float64)
                pb, pa = np.asarray(out["pos_before"]), np.asarray(out["pos_after"])
                closed = (np.asarray(out["sl_n"]) > 0) | (np.asarray(out["tp_n"]) > 0)                     | np.asarray(out["liquidated"], bool)
                fl = pb == 0
                opn = fl & (pa != 0) & ~closed
                stats["open_from_flat"] = stats.get("open_from_flat", 0) + int(opn.sum())
                stats["open_same_step_close"] = stats.get("open_same_step_close", 0) +                     int((fl & closed).sum())
                err = np.abs(ea - eb - (np.asarray(out["pnl_move"], np.float64) + evm - fees + fund
                                        + np.asarray(out["bad_debt"], np.float64)))
                stats["identity_max_err"] = max(stats.get("identity_max_err", 0.0), float(err.max()))
                adj = ea - eb - fund + np.where(opn, fees - evm, 0.0)
                ea2 = eb + adj
                stats["log_floor"] = stats.get("log_floor", 0) + int((ea2 <= 1e-6).sum())
                rew = np.log(np.maximum(ea2, 1e-6) / eb)
            elif self.pp.get("reward", "equity_delta_usd") == "equity_delta_usd":
                rew = ea - eb
            else:
                raise ValueError(f"reward {self.pp['reward']!r}")
            nxt = self._td(nxt_out)
            rec = TensorDict({"feat_idx": cur["feat_idx"], "account": cur["account"],
                              "action_mask": cur["action_mask"], "lev_mask": cur["lev_mask"],
                              "sl_mask": cur["sl_mask"], "tp_mask": cur["tp_mask"], "action": a["action"],
                              self.lp_key: a[self.lp_key], "state_value": v,
                              "next_feat_idx": nxt["feat_idx"], "next_account": nxt["account"],
                              "reward": torch.from_numpy(rew.astype(np.float32)).to(self.device).unsqueeze(-1),
                              "done": torch.from_numpy(done).to(self.device).unsqueeze(-1),
                              "terminated": torch.from_numpy(term).to(self.device).unsqueeze(-1)},
                             batch_size=[self.B], device=self.device)
            steps.append(rec)
            stats["reward_sum"] = stats.get("reward_sum", 0.0) + float(rew.sum())
            if cur_out is not None:
                self.cur_out = cur_out
                self.cur = nxt if cur_out is nxt_out else self._td(cur_out)
            else:
                self.cur_out, self.cur = None, None
        batch = torch.stack(steps, dim=1)                       # [B, h]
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
        self._last_stats = stats
        return batch

    def _value_chunks(self, td: TensorDict) -> torch.Tensor:
        while True:
            try:
                outs = []
                for s in range(0, td.shape[0], self.micro):
                    with self._ac():
                        outs.append(self.critic(td[s:s + self.micro].clone(False))["state_value"])
                return torch.cat(outs)
            except torch.OutOfMemoryError:
                outs = None
                torch.cuda.empty_cache()
                if self.micro <= 32:
                    raise
                self.micro //= 2
                self.log(json.dumps({"micro_batch_reduced_to": self.micro, "where": "value bootstrap"}))

    # ---------------------------------------------------------------------------------------- update
    def _accumulate(self, m: TensorDict, k: int) -> dict:
        self.opt.zero_grad(set_to_none=True)
        acc = {}
        for u in range(0, k, self.micro):
            part = m[u:u + self.micro]
            w = part.shape[0] / k
            with self._ac():
                ld = self.loss(part)
            tot = sum(v for key, v in ld.items() if key.startswith("loss_")) * w
            tot.backward()
            for key, val in ld.items():
                if val.numel() == 1:
                    acc[key] = acc.get(key, 0.0) + float(val.detach()) * w
        return acc

    def _update(self, flat: TensorDict) -> dict:
        n = flat.shape[0]
        mb = min(int(self.pp["minibatch"]), n)
        keys = ["feat_idx", "account", "action_mask", "lev_mask", "sl_mask", "tp_mask", "action", self.lp_key,
                "advantage", "value_target", "state_value"]
        flat = flat.select(*keys)
        per_mb = self.pp["adv_norm"] in ("minibatch", "both")
        clip = self.pp["grad_clip"]
        last, gn = {}, []
        params = [p for g in self.opt.param_groups for p in g["params"]]
        for _ in range(int(self.pp["ppo_epochs"])):
            perm = torch.randperm(n, device=self.device)
            for s in range(0, n, mb):
                m = flat[perm[s:s + mb]]
                if per_mb:
                    m.set("advantage", _standardize(m["advantage"]))
                k = m.shape[0]
                while True:
                    try:
                        acc = self._accumulate(m, k)
                        break
                    except torch.OutOfMemoryError:
                        self.opt.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        if self.micro <= 32:
                            raise
                        self.micro //= 2
                        self.log(json.dumps({"micro_batch_reduced_to": self.micro}))
                if clip is not None:
                    gn.append(float(nn.utils.clip_grad_norm_(params, float(clip))))
                else:
                    gn.append(grad_norm(params))
                self.opt.step()
                last = acc
        return {**last, "grad_norm": float(np.mean(gn)), "minibatch_effective": mb}

    # ------------------------------------------------------------------------------------------ state
    def state(self) -> dict:
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(), "opt": self.opt.state_dict(),
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
                "g": self.g, "decisions": self.decisions, "updates": self.updates, "ep": self.ep.copy(),
                "round_actions": np.stack(self.round_actions) if self.g % EP and self.round_actions
                else np.zeros((0, self.B, 7), np.float32),
                "obs_sha": obs_sha(self.cur_out) if self.g % EP and self.cur_out is not None else None,
                "micro": self.micro, "P": self.P, "seed": self.seed, "cont_spec": self.sp,
                "account_names": self.obs.names, "F": self.holder.tab.F}

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save(self.state(), tmp)
        tmp.replace(path)

    def load(self, path: Path) -> None:
        st = torch.load(path, map_location="cpu", weights_only=False)
        if st["P"] != self.P or st["seed"] != self.seed:
            raise ValueError(f"{path}: different run")
        self.actor.load_state_dict(st["actor"])
        self.critic.load_state_dict(st["critic"])
        self.opt.load_state_dict(st["opt"])
        self.g, self.decisions, self.updates, self.micro = st["g"], st["decisions"], st["updates"], st["micro"]
        # rebuild the engines of the current round and replay its actions (deterministic engine)
        ra = st["round_actions"]
        if self.g % EP != 0:
            if len(ra) != self.g % EP:
                raise RuntimeError("resume: stored round actions do not match the schedule position")
            self.g -= len(ra)
            self.decisions -= len(ra) * self.B
            self.cur_out = self._start_round()
            for a in ra:
                _, _, cur_out, _, _ = self._advance(np.asarray(a, np.float32), None)
                self.cur_out = cur_out
            if not np.array_equal(self.ep, st["ep"]):
                raise RuntimeError("resume: episode counters differ after the replay of the round")
            if obs_sha(self.cur_out) != st["obs_sha"]:
                raise RuntimeError("resume: account observation differs after the replay of the round")
            self.cur = self._td(self.cur_out)
        torch.set_rng_state(st["rng_cpu"])
        if st["rng_cuda"] is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state(st["rng_cuda"])

    # -------------------------------------------------------------------------------------------- run
    def train_to(self, T: int, ckpt: dict[int, Path]) -> list[dict]:
        """Train until T decisions; save a resumable checkpoint when the decision count equals a key of ckpt."""
        if (T - self.decisions) % self.B:
            raise ValueError("threshold not reachable in whole steps of B accounts")
        recs = []
        while self.decisions < T:
            h = min(self.H, (T - self.decisions) // self.B)
            t0 = time.perf_counter()
            batch = self._rollout(h)
            t1 = time.perf_counter()
            with torch.no_grad():
                self.adv(batch, time_dim=1)
            flat = batch.reshape(-1)
            ev = explained_variance(flat["value_target"], flat["state_value"])
            t2 = time.perf_counter()
            upd = self._update(flat)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t3 = time.perf_counter()
            self.updates += 1
            self.timing["collect_s"] += t1 - t0
            self.timing["gae_s"] += t2 - t1
            self.timing["update_s"] += t3 - t2
            st = self._last_stats
            row = {"update": self.updates, "decisions": self.decisions, "g": self.g, "steps": h,
                   "collect_s": t1 - t0, "update_s": t3 - t2, "steps_per_s": flat.shape[0] / (t3 - t0),
                   "mean_reward": float(flat["reward"].mean()), "explained_variance_pre": ev,
                   "value_target_std": float(flat["value_target"].std()),
                   **{f"env_{k}": v for k, v in st.items()},
                   "rss_gb": self.proc.memory_info().rss / 2**30,
                   "cuda_max_alloc_gb": torch.cuda.max_memory_allocated() / 2**30 if self.device.type == "cuda" else 0.0,
                   "micro": self.micro, **upd}
            self.metrics.append(row)
            if self.updates % 20 == 0 or self.decisions in ckpt:
                self.log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                                     if k in ("update", "decisions", "steps_per_s", "mean_reward",
                                              "explained_variance_pre", "cuda_max_alloc_gb", "micro")}))
            if self.decisions in ckpt:
                self.save(ckpt[self.decisions])
                recs.append({"path": ckpt[self.decisions].name, "decisions": self.decisions, "updates": self.updates,
                             "g": self.g, "saved_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
        return recs
