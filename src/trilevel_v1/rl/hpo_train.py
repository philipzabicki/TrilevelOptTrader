"""PPO training of one (configuration, block, seed) run of the window study (rl_window_hpo_v1).

TorchRL pieces: ProbabilisticActor / ValueOperator (hpo_models), GAE (value_network=None: values computed here once per
iteration) and ClipPPOLoss. The rollout is a lean loop over the Rust engine (hlsim.HlEnv): it stores only the feature
row index of every observation, the 24 account fields and the masks; the window is gathered on the GPU when the networks
run (one standardised copy of the feature table).

Micro-batching: a PPO minibatch of 4096 samples is split into micro-batches that fit the GPU; losses are weighted by
their share of the minibatch and gradients accumulated, so the update equals the 4096-sample step (advantages are
standardised over the whole minibatch first, the same statistic ClipPPOLoss(normalize_advantage=True) would use).

State saved at a checkpoint: actor, critic, Adam, torch CPU / CUDA RNG, iteration, decisions, schedule position. Runs
are resumable only at visit boundaries (a checkpoint inside a visit is for evaluation only); the visit sequence of a
seed is infinite and cut at the budget, so a longer run extends a shorter one with the same first iterations.
"""
from __future__ import annotations

import datetime as dt
import json
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from tensordict import TensorDict
from torch import nn
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.ppo import _standardize
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.objectives.value import GAE

import hlsim

from . import env as E
from . import hpo_data as HD
from . import cont_action as CA
from . import hpo_models as HM
from .train import explained_variance, grad_norm

NS = HD.NS


PHI = 0.6180339887498949


def pass_order(n: int, seed: int, p: int, order: str) -> np.ndarray:
    """perm (v1): rng([seed, p]).permutation(n). lowdisc (v2): chronological fragment j gets key frac(u + j * phi),
    u = rng([seed, p]).random(); sorted by key, so consecutive visits jump across the whole period."""
    rng = np.random.default_rng([seed, p])
    if order == "perm":
        return rng.permutation(n)
    if order == "lowdisc":
        u = rng.random()
        return np.argsort((u + np.arange(n) * PHI) % 1.0, kind="stable")
    raise ValueError(order)


def visit_sequence(frags: list[str], seed: int, iters_per_fragment: int, total_iters: int,
                   order: str = "perm") -> list[tuple[int, str, int]]:
    """(visit, fragment, iterations) until total_iters, one pass after another (pass_order)."""
    out, it, p = [], 0, 0
    while it < total_iters:
        perm = pass_order(len(frags), seed, p, order)
        for k in perm:
            if it >= total_iters:
                break
            n = min(iters_per_fragment, total_iters - it)
            out.append((len(out), frags[int(k)], n))
            it += n
        p += 1
    return out


def env_base_seed(seed: int, visit: int) -> int:
    return E.splitmix(seed, 7_919, visit) & 0x7FFFFFFF


class Obs:
    """Engine pack -> policy input (account without episode_progress, feature row index, masks)."""

    def __init__(self, env_cfg: dict, fs, device):
        names = HD.engine_account_names(env_cfg)
        self.cols = np.asarray(HD.account_columns(names))
        self.names = [names[i] for i in self.cols]
        if len(self.cols) != HM.ACCOUNT_DIM:
            raise ValueError(f"account block has {len(self.cols)} fields, expected {HM.ACCOUNT_DIM}")
        self.delay = int(round(env_cfg["obs_delay_ms"] * 1e6))
        self.fs, self.device = fs, device

    def td(self, out: dict) -> TensorDict:
        dev = self.device
        acc = np.ascontiguousarray(out["obs"][:, self.cols], np.float32)
        idx = self.fs.rows(np.asarray(out["t"], np.int64) - self.delay)
        d = {"feat_idx": torch.from_numpy(idx).to(dev), "account": torch.from_numpy(acc).to(dev),
             "action_mask": torch.from_numpy(out["mask"]).to(dev), "lev_mask": torch.from_numpy(out["lev_mask"]).to(dev)}
        if "sl_mask" in out:
            d["sl_mask"] = torch.from_numpy(out["sl_mask"]).to(dev)
            d["tp_mask"] = torch.from_numpy(out["tp_mask"]).to(dev)
        return TensorDict(d, batch_size=[acc.shape[0]], device=dev)


class Trainer:
    def __init__(self, cfg: dict, params: dict, block: str, seed: int, out: Path, fs, X: torch.Tensor,
                 threads: int, micro: int, device, log=print, precision: str = "fp32"):
        rp = cfg["research_parameters"]
        self.cfg, self.p, self.block, self.seed, self.out = cfg, dict(params), block, int(seed), Path(out)
        self.ppo = rp["ppo"]
        self.B, self.H = int(self.ppo["batch"]), int(self.ppo["horizon"])
        self.ipf = int(rp["iters_per_fragment"])
        self.order = rp.get("schedule_order", "perm")
        self.threads, self.micro, self.device, self.log = threads, int(micro), device, log
        if precision not in ("fp32", "tf32", "bf16"):
            raise ValueError("precision must be fp32 | tf32 | bf16")
        self.precision = precision
        torch.backends.cuda.matmul.allow_tf32 = precision in ("tf32", "bf16")
        torch.backends.cudnn.allow_tf32 = precision in ("tf32", "bf16")
        torch.backends.cudnn.benchmark = True      # fixed shapes per run: fastest kernels (values unchanged in law)
        self.envcfg_full = HD.env_config(cfg, "central")
        self.env_cfg = self.envcfg_full["env"]
        self.fs = fs
        self.frags = HD.block_fragments(cfg, HD.train_fragments(cfg), block)
        self.obs = Obs(self.env_cfg, fs, device)
        torch.manual_seed(self.seed)
        self.cont = CA.spec(self.env_cfg) if CA.is_continuous(self.env_cfg) else None
        if self.cont is not None:
            self.dims = tuple(CA.sizes(self.cont)[:4])
            self.actor, self.critic, self.holder = HM.build_cont(self.p, fs.F, self.cont, HM.FeatureWindow(X), device)
        else:
            A = 2 + 2 * len(self.env_cfg["size_fracs"])
            self.dims = (A, len(self.env_cfg["leverages"]), 2 + len(self.env_cfg["sl_bps"]), 2 + len(self.env_cfg["tp_bps"]))
            self.actor, self.critic, self.holder = HM.build(self.p, fs.F, *self.dims, HM.FeatureWindow(X), device)
        self.loss = ClipPPOLoss(self.actor, self.critic, clip_epsilon=self.ppo["clip_epsilon"],
                                entropy_coeff=float(self.p["entropy_coeff"]), normalize_advantage=False,
                                loss_critic_type=self.ppo["loss_critic_type"], critic_coeff=self.ppo["critic_coeff"])
        self.adv = GAE(gamma=float(self.p["gamma"]), lmbda=self.ppo["lmbda"], value_network=None,
                       average_gae=bool(self.ppo["average_gae"]))
        self.opt = torch.optim.Adam(self.loss.parameters(), lr=float(self.p["lr"]))
        self.lp_key = self.loss.tensor_keys.sample_log_prob
        self.it = 0
        self.decisions = 0
        self.visit = 0
        self.metrics: list[dict] = []
        self.proc = psutil.Process()

    # ------------------------------------------------------------------------------------------- state
    def state(self) -> dict:
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict(), "opt": self.opt.state_dict(),
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state() if self.device.type == "cuda" else None,
                "it": self.it, "decisions": self.decisions, "visit": self.visit, "params": self.p,
                "block": self.block, "seed": self.seed, "dims": self.dims, "F": self.fs.F,
                **({"action_mode": "continuous", "cont_spec": self.cont} if self.cont is not None else {}),
                "account_names": self.obs.names, "features_sha256": self.fs.meta["sha256"]}

    def save(self, path: Path, resumable: bool) -> None:
        st = self.state()
        st["resumable"] = resumable
        tmp = path.with_suffix(".tmp")
        torch.save(st, tmp)
        tmp.replace(path)

    def load(self, path: Path) -> None:
        st = torch.load(path, map_location="cpu", weights_only=False)
        if not st.get("resumable"):
            raise ValueError(f"{path}: not a resumable checkpoint")
        if st["params"] != self.p or st["seed"] != self.seed or st["block"] != self.block:
            raise ValueError(f"{path}: different run")
        self.actor.load_state_dict(st["actor"])
        self.critic.load_state_dict(st["critic"])
        self.opt.load_state_dict(st["opt"])
        torch.set_rng_state(st["rng_cpu"])
        if st["rng_cuda"] is not None and self.device.type == "cuda":
            torch.cuda.set_rng_state(st["rng_cuda"])
        self.it, self.decisions, self.visit = st["it"], st["decisions"], st["visit"]

    # --------------------------------------------------------------------------------------- rollout
    def _rollout(self, core, state: dict) -> TensorDict:
        B, H = self.B, self.H
        cur = state["td"]
        steps = []
        for _ in range(H):
            with torch.no_grad(), set_exploration_type(ExplorationType.RANDOM), self._ac():
                a = self.actor(cur.clone(False))
                v = self.critic(cur.select("feat_idx", "account"))["state_value"]
            if self.cont is not None:      # continuous: the action before any engine rounding is stored
                out = CA.step(core, a["action"].float().cpu().numpy(), self.cont)
            else:
                act = a["action"].cpu().numpy().astype(np.int64)
                out = core.step(np.ascontiguousarray(act))
            rew = (np.asarray(out["equity_after"], np.float64) - np.asarray(out["equity_before"], np.float64))
            term = np.asarray(out["terminated"], bool)
            done = term | np.asarray(out["truncated"], bool)
            nxt = self.obs.td(out)
            rec = TensorDict({"feat_idx": cur["feat_idx"], "account": cur["account"],
                              "action_mask": cur["action_mask"], "lev_mask": cur["lev_mask"],
                              "sl_mask": cur["sl_mask"], "tp_mask": cur["tp_mask"], "action": a["action"],
                              self.lp_key: a[self.lp_key], "state_value": v,
                              "next_feat_idx": nxt["feat_idx"], "next_account": nxt["account"],
                              "reward": torch.from_numpy(rew.astype(np.float32)).to(self.device).unsqueeze(-1),
                              "done": torch.from_numpy(done).to(self.device).unsqueeze(-1),
                              "terminated": torch.from_numpy(term).to(self.device).unsqueeze(-1)},
                             batch_size=[B], device=self.device)
            steps.append(rec)
            state["acc"]["equity_delta_usd"] += float(rew.sum())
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
        batch = torch.stack(steps, dim=1)                       # [B, H]
        # value of the observation after each step: V(obs[t+1]) unless the episode ended (then its own final obs)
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

    def _accumulate(self, m: TensorDict, k: int) -> dict:
        self.opt.zero_grad(set_to_none=True)
        acc = {}
        for u in range(0, k, self.micro):
            part = m[u:u + self.micro]
            w = part.shape[0] / k
            with self._ac():
                ld = self.loss(part)
            tot = (ld["loss_objective"] + ld["loss_critic"] + ld["loss_entropy"]) * w
            tot.backward()
            for key, val in ld.items():
                if val.numel() == 1:
                    acc[key] = acc.get(key, 0.0) + float(val.detach()) * w
        return acc

    def _ac(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.precision == "bf16")

    def _value_chunks(self, td: TensorDict) -> torch.Tensor:
        outs = []
        for s in range(0, td.shape[0], self.micro):
            with self._ac():
                outs.append(self.critic(td[s:s + self.micro].clone(False))["state_value"])
        return torch.cat(outs)

    # ---------------------------------------------------------------------------------------- update
    def _update(self, flat: TensorDict) -> dict:
        n = flat.shape[0]
        mb = int(self.ppo["minibatch"])
        keys = ["feat_idx", "account", "action_mask", "lev_mask", "sl_mask", "tp_mask", "action", self.lp_key,
                "advantage", "value_target", "state_value"]
        flat = flat.select(*keys)
        last, gn_c, gn_a = {}, [], []
        for _ in range(int(self.ppo["epochs"])):
            perm = torch.randperm(n, device=self.device)
            for s in range(0, n, mb):
                m = flat[perm[s:s + mb]]
                m.set("advantage", _standardize(m["advantage"]))
                k = m.shape[0]
                while True:
                    try:
                        acc = self._accumulate(m, k)
                        break
                    except torch.OutOfMemoryError:
                        # the same minibatch again in smaller micro-batches (same gradient, only memory differs)
                        self.opt.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        if self.micro <= 64:
                            raise
                        self.micro //= 2
                        self.log(json.dumps({"micro_batch_reduced_to": self.micro}))
                gn_c.append(grad_norm(self.critic.parameters()))
                gn_a.append(grad_norm(self.actor.parameters()))
                nn.utils.clip_grad_norm_(self.loss.parameters(), float(self.ppo["max_grad_norm"]))
                self.opt.step()
                last = acc
        return {**last, "critic_grad_norm": float(np.mean(gn_c)), "actor_grad_norm": float(np.mean(gn_a))}

    # ------------------------------------------------------------------------------------------- run
    def train(self, target_iters: int, ckpt_iters: list[int], ckpt_name=lambda it: f"ckpt_{it:04d}.pt",
              stop_after_s: float | None = None) -> list[dict]:
        """Train until `target_iters` iterations in total; save a checkpoint (full state) after each listed iteration
        count. Returns the checkpoint records."""
        seq = visit_sequence(self.frags, self.seed, self.ipf, target_iters, self.order)
        done_it = sum(n for v, _, n in seq if v < self.visit)
        if done_it != self.it:
            raise RuntimeError(f"resume at iteration {self.it} is not a visit boundary of the schedule ({done_it})")
        recs = []
        pool_res = {}

        def prefetch(name):
            pool_res[name] = E.make_market(name)

        t_start = time.perf_counter()
        th = None
        for v, frag, n_it in seq[self.visit:]:
            if th is not None:
                th.join()
            if frag not in pool_res:
                prefetch(frag)
            market, meta = pool_res.pop(frag)
            nxt = next((f for vv, f, _ in seq if vv == v + 1), None)
            th = None
            if nxt is not None and nxt != frag:
                th = threading.Thread(target=prefetch, args=(nxt,), daemon=True)
                th.start()
            core = hlsim.HlEnv(market, self.env_cfg, self.B, self.threads)
            base = env_base_seed(self.seed, v)
            st = {"base": base, "ep": np.zeros(self.B, np.int64),
                  "acc": {"equity_delta_usd": 0.0, "fees_usd": 0.0, "liquidations": 0, "episodes_done": 0}}
            out = core.reset_masked([E.splitmix(base, i, 0) for i in range(self.B)], [True] * self.B)
            st["ep"][:] = 1
            st["td"] = self.obs.td(out)
            for k in range(n_it):
                t0 = time.perf_counter()
                batch = self._rollout(core, st)
                t1 = time.perf_counter()
                with torch.no_grad():
                    self.adv(batch, time_dim=1)
                flat = batch.reshape(-1)
                ev = explained_variance(flat["value_target"], flat["state_value"])
                upd = self._update(flat)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                t2 = time.perf_counter()
                self.it += 1
                self.decisions += flat.shape[0]
                row = {"iteration": self.it, "visit": v, "fragment": frag, "decisions": self.decisions,
                       "collect_s": t1 - t0, "update_s": t2 - t1, "steps_per_s": flat.shape[0] / (t2 - t0),
                       "mean_reward": float(flat["reward"].mean()), "explained_variance_pre": ev,
                       "value_target_std": float(flat["value_target"].std()),
                       **{f"env_{a}": b for a, b in st["acc"].items()},
                       "rss_gb": self.proc.memory_info().rss / 2**30,
                       "cuda_max_alloc_gb": torch.cuda.max_memory_allocated() / 2**30 if self.device.type == "cuda" else 0.0,
                       **upd}
                st["acc"] = {a: 0 if isinstance(b, int) else 0.0 for a, b in st["acc"].items()}
                self.metrics.append(row)
                if self.it % 10 == 0 or self.it == target_iters:
                    self.log(json.dumps({x: (round(y, 4) if isinstance(y, float) else y) for x, y in row.items()
                                         if x in ("iteration", "decisions", "steps_per_s", "mean_reward",
                                                  "explained_variance_pre", "cuda_max_alloc_gb", "rss_gb")}))
                if self.it in ckpt_iters:
                    resumable = k == n_it - 1
                    if resumable:
                        self.visit = v + 1
                    p = self.out / ckpt_name(self.it)
                    self.save(p, resumable)
                    recs.append({"path": p.name, "iteration": self.it, "decisions": self.decisions,
                                 "resumable": resumable, "saved_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
                if stop_after_s is not None and time.perf_counter() - t_start > stop_after_s:
                    del core
                    return recs
            self.visit = v + 1
            del core, market
        return recs


def load_eval_actor(path: Path, fw: HM.FeatureWindow, device):
    """Actor of a checkpoint for evaluation (deterministic use: mode of every element)."""
    st = torch.load(path, map_location="cpu", weights_only=False)
    actor, critic, holder = HM.build_any(st["params"], st["F"], st["dims"], fw, device, st.get("cont_spec"))
    actor.load_state_dict(st["actor"])
    actor.eval()
    return actor, st
