"""PPO of E seeds at once: E independent (actor, critic, accounts, data schedule) trained in one process, the networks
stacked on the member axis (nets2.ens) so one forward / backward serves every member.

Member e with seed s_e is the run rl.ppo_train.Trainer(P, s_e) would make, apart from the random streams noted below:
  * its own data schedule (Schedule(frags, s_e): fragment visits, episode seeds) and its own B accounts in its own
    hlsim engines; members never share an account, a reward or a gradient;
  * per-member GAE (gamma, lambda; 'done' cuts the trace, 'terminated' drops the bootstrap) and per-member advantage
    standardisation ('rollout' over the member's rollout, 'minibatch' over the member's minibatch);
  * the clipped PPO loss of torchrl.objectives.ClipPPOLoss (ratio clip, entropy bonus, critic loss l2 / smooth_l1,
    optional value clip as max(loss, clipped loss)), averaged over the member's minibatch; the total backpropagated
    loss is the sum over members, so member e's gradient is its own;
  * minibatches are cut per member (the same number of samples from every member per update step);
  * AdamW / Adam with per-member clipping of the joint actor + critic gradient norm, per-member step counters and
    per-member skipping of non-finite steps (ens.EnsAdamW, groups lr_actor / lr_critic).
Random streams: initial weights from the member's seed (actor seed s_e, critic seed derived from (s_e, 1)); action
sampling and minibatch permutations come from one torch generator of the process, so with E > 1 a member's samples
depend on the set of members (as dropout masks do in ens.py) - a member is reproducible within the same seed set.

Deterministic evaluation of every member at once: replay() (the lockstep replay of rl.ppo_eval, one forward of the
ensemble per minute for all members x segments).
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import hlsim

from ..rl import cont_action as CA
from ..rl import env as ENV
from ..rl import hpo_train as HT
from ..rl import ppo_eval as EV
from ..rl.ppo_train import EP, STEP_FIELDS_SUM, Schedule, merge
from . import ens as EN, model as M

ACCOUNT_DIM = 24
MASK_KEYS = ("action_mask", "lev_mask", "sl_mask", "tp_mask")


def critic_seed(s: int) -> int:
    return int(np.random.SeedSequence([int(s), 1]).generate_state(1, np.uint64)[0] % (2 ** 63))


def _should_compile_policy(spec: dict) -> bool:
    """cuDNN GRU runs faster and cleaner in eager mode; all other nets2 policy families compile with Triton."""
    gm = spec.get("genome")
    if isinstance(gm, dict):
        for blk in gm.get("blocks", []):
            for mx in blk.get("mixers", []):
                if mx.get("type") == "gru":
                    return False
    return True


def _build_one_policy(spec: dict, F_: int, seeds, out_dim: int, device, target_side: bool = False,
                      split_direction: bool = False):
    kind = spec.get("kind")
    if kind == "frozen_head":
        return M.build_frozen_policy(
            F_, seeds, ACCOUNT_DIM, int(spec["head_hidden"]), int(out_dim),
            spec["head_act"], device, layers=int(spec.get("head_layers", 2)),
            target_side=target_side, split_direction=split_direction,
        )
    if kind == "flat_mlp":
        return M.build_flat_window_policy(
            F_, int(spec["window"]), seeds, ACCOUNT_DIM, int(spec["head_hidden"]), int(out_dim),
            spec["head_act"], device, layers=int(spec.get("head_layers", 2)),
            target_side=target_side, split_direction=split_direction,
        )
    return M.build_policy(
        spec["genome"], F_, seeds, ACCOUNT_DIM, int(spec["head_hidden"]),
        int(out_dim), spec["head_act"], device, target_side=target_side, split_direction=split_direction,
    )


def build(P: dict, F_: int, seeds, sp: dict, device):
    """P["actor"] / P["critic"] = {"genome": ..., "head_hidden": H, "head_act": a} or {"kind": "frozen_head", ...}."""
    a, c = P["actor"], P["critic"]
    action_style = str(P.get("ppo", {}).get("action_style", P.get("action_style", "impulse")))
    is_tgt = action_style == "target_side"
    split_dir = bool(a.get("split_direction", False))
    actor = _build_one_policy(a, F_, seeds, sum(CA.sizes(sp, action_style=action_style)), device,
                              target_side=is_tgt, split_direction=split_dir)
    if a.get("init_prior"):
        M.apply_actor_init_prior(actor, sp, a["init_prior"], action_style=action_style)
    critic = _build_one_policy(c, F_, [critic_seed(s) for s in seeds], 1, device,
                               target_side=False, split_direction=False)
    return actor, critic


def dist(out: torch.Tensor, masks: dict, sp: dict, action_style: str = "impulse",
         pos_side: torch.Tensor | None = None) -> CA.HybridActionDist:
    h = torch.split(out.float(), CA.sizes(sp, action_style=action_style), dim=-1)
    if action_style == "target_side":
        if pos_side is None:
            raise ValueError("pos_side is required for action_style='target_side'")
        return CA.TargetActionDist(h[0], masks["action_mask"], pos_side, h[1], masks["lev_mask"],
                                   h[2], masks["sl_mask"], h[3], masks["tp_mask"], h[4], h[5], h[6])
    return CA.HybridActionDist(h[0], masks["action_mask"], h[1], masks["lev_mask"], h[2], masks["sl_mask"], h[3],
                               masks["tp_mask"], h[4], h[5], h[6])


def windows(X: torch.Tensor, idx: torch.Tensor, W: int) -> torch.Tensor:
    """idx (E, N) rows -> (E, N, W, F), oldest -> newest."""
    return X[idx[..., None] + torch.arange(-W + 1, 1, device=idx.device)]


def needs_book(env_cfg: dict) -> bool:
    """Every execution model but "curve" reads the order book."""
    return env_cfg.get("exec_model") != "curve"


class MarketStore:
    """Markets by fragment name, each loaded once in a thread pool (loading is mostly zlib decompression, which
    releases the GIL); get() returns a future."""

    def __init__(self, workers: int, book: bool = True):
        self.pool = cf.ThreadPoolExecutor(max_workers=int(workers))
        self.futs: dict[str, cf.Future] = {}
        self.book = bool(book)

    def get(self, name: str) -> cf.Future:
        f = self.futs.get(name)
        if f is None:
            f = self.futs[name] = self.pool.submit(lambda: ENV.make_market(name, self.book)[0])
        return f

    def keep(self, names: set) -> None:
        for n in list(self.futs):
            if n not in names:
                del self.futs[n]


class MemberEnv:
    """The account / schedule side of rl.ppo_train.Trainer for one member (B accounts, its own Schedule)."""

    def __init__(self, seed: int, B: int, frags, env_cfg: dict, threads: int, store: "MarketStore"):
        self.seed, self.B, self.env_cfg, self.threads = int(seed), int(B), env_cfg, int(threads)
        self.sched = Schedule(frags, seed)
        self.store = store
        self.cores, self.core_visits = [], []
        self.ep = np.zeros(self.B, np.int64)
        self.sp = CA.spec(env_cfg)

    def names(self, r: int) -> set:
        return {self.sched.frag(v) for v, _, _ in Schedule.groups(r, self.B)}

    def prepare(self, r: int):
        """Engines of round r with every account reset to its first episode seed. Touches no state of the member,
        so the next round is prepared in the background while the current one runs (same result)."""
        groups = Schedule.groups(r, self.B)
        cores = [hlsim.HlEnv(self.store.get(self.sched.frag(v)).result(), self.env_cfg, n, self.threads)
                 for v, _, n in groups]
        parts = []
        for (v, s0, n), core in zip(groups, cores):
            base = HT.env_base_seed(self.seed, v)
            parts.append(core.reset_masked([ENV.splitmix(base, s0 + i, 0) for i in range(n)], [True] * n))
        return r, [v for v, _, _ in groups], cores, merge(parts)

    def start_round(self, r: int, prepared=None) -> dict:
        rr, visits, cores, out = prepared if prepared is not None else self.prepare(r)
        if rr != r:
            raise RuntimeError("prepared engines belong to another round")
        self.cores, self.core_visits = cores, visits
        self.ep[:] = 0
        return out

    def step(self, act: np.ndarray) -> dict:
        parts, j = [], 0
        for core in self.cores:
            n = core.batch
            parts.append(CA.step(core, act[j:j + n], self.sp))
            j += n
        return merge(parts)

    def reset_done(self, r: int, done: np.ndarray) -> dict:
        parts, j = [], 0
        for (v, s0, n), core in zip(Schedule.groups(r, self.B), self.cores):
            d = done[j:j + n]
            base = HT.env_base_seed(self.seed, v)
            seeds = [ENV.splitmix(base, s0 + i, int(self.ep[j + i]) + 1) if d[i] else 0 for i in range(n)]
            self.ep[j:j + n][d] += 1
            parts.append(core.reset_masked(seeds, d.tolist()))
            j += n
        return merge(parts)


class ContinuousMemberEnv:
    """Long-horizon continuous-market member env: holds fixed `hlsim.HlEnv` engines over prebuilt market groups
    (e.g. pre-fee-cut + continuous main training span) with NO artificial 60-min round resets. Each account resets
    independently via deterministic `splitmix` only on `terminated` or natural `episode_len_ms` `truncated`."""

    def __init__(self, seed: int, markets: list[tuple[object, dict, int]], threads: int):
        self.seed = int(seed)
        self.threads = int(threads)
        self.markets = markets
        self.B = sum(int(n) for _, _, n in markets)
        self.sp = CA.spec(markets[0][1])
        self.taker_rates = np.concatenate([
            np.full(int(n), float(ec.get("taker_rate", 0.00045)), dtype=np.float64)
            for _, ec, n in markets
        ])
        self.cores = [hlsim.HlEnv(mkt, ecfg, int(n), self.threads) for mkt, ecfg, n in markets]
        self.ep = np.zeros(self.B, np.int64)

    def reset_all(self) -> dict:
        self.ep[:] = 0
        parts = []
        for gi, ((_, _, n), core) in enumerate(zip(self.markets, self.cores)):
            base = HT.env_base_seed(self.seed, gi)
            parts.append(core.reset_masked([ENV.splitmix(base, i, 0) for i in range(n)], [True] * n))
        return merge(parts)

    def step(self, act: np.ndarray) -> dict:
        parts, j = [], 0
        for core in self.cores:
            n = core.batch
            parts.append(CA.step(core, act[j:j + n], self.sp))
            j += n
        return merge(parts)

    def reset_done(self, _r: int, done: np.ndarray) -> dict:
        parts, j = [], 0
        for gi, ((_, _, n), core) in enumerate(zip(self.markets, self.cores)):
            d = done[j:j + n]
            base = HT.env_base_seed(self.seed, gi)
            seeds = [ENV.splitmix(base, i, int(self.ep[j + i]) + 1) if d[i] else 0 for i in range(n)]
            self.ep[j:j + n][d] += 1
            parts.append(core.reset_masked(seeds, d.tolist()))
            j += n
        return merge(parts)


def digest(out: dict) -> str:
    """sha256 over every field of an engine output (name, dtype, shape, bytes), in name order."""
    h = hashlib.sha256()
    for k in sorted(out):
        a = np.ascontiguousarray(np.asarray(out[k]))
        h.update(k.encode()); h.update(a.dtype.str.encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def reward(kind: str, out: dict, stats: dict, taker_rate: float | np.ndarray = 0.00045) -> np.ndarray:
    """The reward modes of rl.ppo_train.Trainer._rollout plus symmetric & mark-to-close log-growth."""
    ea, eb = np.asarray(out["equity_after"], np.float64), np.asarray(out["equity_before"], np.float64)
    if kind == "log_growth":
        stats["log_floor"] = stats.get("log_floor", 0) + int((ea <= 1e-6).sum())
        return np.log(np.maximum(ea, 1e-6) / eb)
    if kind == "log_growth_no_funding":
        fund = np.asarray(out["funding"], np.float64)
        ea2 = ea - fund
        stats["log_floor"] = stats.get("log_floor", 0) + int((ea2 <= 1e-6).sum())
        return np.log(np.maximum(ea2, 1e-6) / eb)
    if kind == "log_growth_mtc_no_funding":
        # Mark-to-close (liquidation-value) log-growth without funding:
        # V_t = equity_t - |pos_t| * mark_t * taker_rate (pos is in 1e-5 BTC lots, mark in USD).
        # Full round-trip taker fee is booked at open; closing has zero extra fee shock; open positions are never
        # forcibly closed at truncation; telescopes exactly to log(equity_end / equity_0) across closed trades.
        fund = np.asarray(out["funding"], np.float64)
        pb = np.abs(np.asarray(out["pos_before"], np.float64)) * 1e-5
        pa = np.abs(np.asarray(out["pos_after"], np.float64)) * 1e-5
        mb = np.asarray(out["mark_before"], np.float64)
        ma = np.asarray(out["mark_after"], np.float64)
        rate = np.asarray(taker_rate, np.float64)
        vb = np.maximum(eb - pb * mb * rate, 1e-6)
        va = (ea - fund) - pa * ma * rate
        stats["log_floor"] = stats.get("log_floor", 0) + int((va <= 1e-6).sum())
        return np.log(np.maximum(va, 1e-6) / vb)
    if kind == "log_growth_open_free_no_funding":
        fund = np.asarray(out["funding"], np.float64)
        fees = np.asarray(out["fees"], np.float64)
        evm = np.asarray(out["exec_vs_mark"], np.float64)
        pb, pa = np.asarray(out["pos_before"]), np.asarray(out["pos_after"])
        closed = (np.asarray(out["sl_n"]) > 0) | (np.asarray(out["tp_n"]) > 0) | np.asarray(out["liquidated"], bool)
        opn = (pb == 0) & (pa != 0) & ~closed
        stats["open_from_flat"] = stats.get("open_from_flat", 0) + int(opn.sum())
        stats["open_same_step_close"] = stats.get("open_same_step_close", 0) + int(((pb == 0) & closed).sum())
        ea2 = eb + (ea - eb - fund + np.where(opn, fees - evm, 0.0))
        stats["log_floor"] = stats.get("log_floor", 0) + int((ea2 <= 1e-6).sum())
        return np.log(np.maximum(ea2, 1e-6) / eb)
    if kind == "equity_delta_usd":
        return ea - eb
    raise ValueError(f"reward {kind!r}")


def pad(x: torch.Tensor, n: int) -> torch.Tensor:
    """x (E, k, ...) -> (E, n, ...), k <= n, padded by repeating the first sample (a valid input; masked out)."""
    k = x.shape[1]
    if k == n:
        return x
    return torch.cat([x, x[:, :1].expand(-1, n - k, *x.shape[2:])], 1)


def standardize(x: torch.Tensor, dims, eps: float) -> torch.Tensor:
    m = x.mean(dim=dims, keepdim=True)
    s = x.std(dim=dims, keepdim=True)
    return (x - m) / s.clamp_min(eps)


class EnsTrainer:
    """E members of one PPO configuration P (ppo keys as rl.ppo_train.Trainer)."""

    def __init__(self, P: dict, seeds, X: torch.Tensor, fs, env_cfg: dict, frags, threads: int, device,
                 log=print, n_dev: int | None = None, compile_: bool = True, micro: int | None = None,
                 vram_margin_gb: float | None = 0.6, step_threads: int | None = None,
                 stepper: bool | None = None, stepper_threads: int | None = None,
                 markets: list[tuple[object, dict, int]] | None = None):
        self.P, self.pp = P, P["ppo"]
        self.action_style = str(self.pp.get("action_style", P.get("action_style", "impulse")))
        if self.action_style not in ("impulse", "target_side"):
            raise ValueError(f"unknown action_style {self.action_style!r}")
        self.seeds = [int(s) for s in seeds]
        self.E = len(self.seeds)
        self.B, self.H = int(self.pp["num_envs"]), int(self.pp["rollout_len"])
        self.X, self.fs, self.env_cfg, self.device, self.log = X, fs, env_cfg, device, log
        self.n_dev = n_dev
        self.sp = CA.spec(env_cfg)
        self.obs = HT.Obs(env_cfg, fs, device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # action sampling and minibatch permutations: one torch stream for the member set (see the module docstring)
        torch.manual_seed(int(np.random.SeedSequence(self.seeds).generate_state(1, np.uint64)[0] % (2 ** 63)))
        self.actor, self.critic = build(P, int(X.shape[1]), self.seeds, self.sp, device)
        self.Wa, self.Wc = self.actor.L, self.critic.L
        self.Wmax = max(self.Wa, self.Wc)
        pp = self.pp
        if pp["optimizer"] == "adamw" and float(pp["weight_decay"]) == 0.0:
            raise ValueError("adamw without weight decay is not part of the space")
        self.opt = EN.EnsAdamW([{"params": list(self.actor.parameters()), "lr": float(pp["lr_actor"])},
                                {"params": list(self.critic.parameters()), "lr": float(pp["lr_critic"])}], lr=1.0,
                               betas=(float(pp["beta1"]), float(pp["beta2"])), eps=float(pp["adam_eps"]),
                               weight_decay=float(pp["weight_decay"]), clip=pp["grad_clip"],
                               decoupled=pp["optimizer"] == "adamw")
        # static shapes: every call has one of a few fixed sizes (B accounts, the chunk, 4 x the chunk; partial chunks
        # are padded). Dynamic-shape kernels of the installed Triton build fail with misaligned addresses at some sizes
        # and were slower where they ran.
        self.fa = torch.compile(self.actor, dynamic=False) if (compile_ and _should_compile_policy(P["actor"])) else self.actor
        self.fc = torch.compile(self.critic, dynamic=False) if (compile_ and _should_compile_policy(P["critic"])) else self.critic
        self.continuous = markets is not None
        if self.continuous:
            if sum(int(n) for _, _, n in markets) != self.B:
                raise ValueError(f"continuous market account counts sum != num_envs ({self.B})")
            self.store = None
            self.envs = [ContinuousMemberEnv(s, markets, threads) for s in self.seeds]
        else:
            self.store = MarketStore(min(8, 2 * self.E), book=needs_book(env_cfg))
            self.envs = [MemberEnv(s, self.B, frags, env_cfg, threads, self.store) for s in self.seeds]
        self.pool = cf.ThreadPoolExecutor(max_workers=self.E if step_threads is None else int(step_threads))
        # one hlsim call steps the engines of all members on one shared pool (hlsim.HlStepper); None = when the
        # installed hlsim has it, False = per-member calls, True = required
        has = hasattr(hlsim, "HlStepper")
        if stepper and not has:
            raise RuntimeError("stepper=True but the installed hlsim has no HlStepper")
        if stepper is None and not has:
            log("hlsim has no HlStepper: engines stepped per member")
        self.stepper = (hlsim.HlStepper(int(stepper_threads or os.cpu_count() or 1))
                        if (stepper if stepper is not None else has) else None)
        self.trace = None            # list: sha256 of every member's step / reset output (bit-identity checks)
        self._prep = None if self.continuous else cf.ThreadPoolExecutor(max_workers=self.E)
        self._next = None                                   # (round, futures of MemberEnv.prepare)
        self.prof = collections.defaultdict(float)          # wall seconds by rollout section (diagnostics)
        self.g, self.decisions, self.updates = 0, 0, 0
        self.cur, self.cur_out = None, None
        self.cur_ent = float(self.pp["entropy_coef"])
        self._target_T: int | None = None
        self.metrics: list[dict] = []
        self.timing = {"collect_s": 0.0, "update_s": 0.0}
        # samples per member in one chunk: the whole minibatch unless given (or pre-capped for large windows so we
        # avoid cold OOM Triton recompilations on W=64..128), still halved on CUDA out-of-memory if needed.
        if micro:
            self.micro = int(micro)
        else:
            mb0 = int(self.pp["minibatch"])
            in_bytes = max(1, self.E * self.Wmax * int(X.shape[1]) * 4)
            cap_samples = max(64, (200 * 1024 * 1024) // in_bytes)
            m_cap = mb0
            while m_cap > 64 and m_cap > cap_samples:
                m_cap //= 2
            self.micro = m_cap
        if device.type == "cuda" and vram_margin_gb is not None:
            # an allocation past the cap raises out-of-memory (the chunk is halved) instead of spilling into shared
            # system memory, which the Windows driver does silently and at a fraction of the speed. The cap is the
            # memory free at start (other processes, the desktop) minus a margin, not a share of the card.
            free, total = torch.cuda.mem_get_info(device.index or 0)
            cap = (free + torch.cuda.memory_reserved(device.index or 0) - vram_margin_gb * 2 ** 30) / total
            torch.cuda.set_per_process_memory_fraction(max(0.1, min(0.95, cap)), device.index or 0)

    # ------------------------------------------------------------------------------------------ rounds
    def _start_round(self, r: int) -> list[dict]:
        """Engines of round r (prepared in the background during round r - 1 when possible); then the markets of
        rounds r, r + 1 are kept, the others dropped, and round r + 1 is prepared in the background."""
        if self._next is not None and self._next[0] == r:
            prepared = [f.result() for f in self._next[1]]
        else:
            prepared = list(self._prep.map(lambda e: e.prepare(r), self.envs))
        self._next = None
        outs = [e.start_round(r, p) for e, p in zip(self.envs, prepared)]
        if self.trace is not None:
            self.trace.extend(("start", r, e, digest(o)) for e, o in enumerate(outs))
        self.store.keep(set().union(*(e.names(r) | e.names(r + 1) for e in self.envs)))
        for n in sorted(set().union(*(e.names(r + 1) for e in self.envs))):
            self.store.get(n)
        self._next = (r + 1, [self._prep.submit(e.prepare, r + 1) for e in self.envs])
        return outs
    # ------------------------------------------------------------------------------------------ observations
    def _td(self, outs: list[dict]) -> dict:
        tds = [self.obs.td(o) for o in outs]
        idx = torch.stack([t["feat_idx"] for t in tds])
        lo, hi = int(idx.min()), int(idx.max())
        if lo - self.Wmax + 1 < 1 or (self.n_dev is not None and hi >= self.n_dev):
            raise RuntimeError(f"signal window outside the development rows: {lo} .. {hi}")
        return {"feat_idx": idx, "account": torch.stack([t["account"] for t in tds]),
                **{k: torch.stack([t[k] for t in tds]) for k in MASK_KEYS}}

    def _ac(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda")

    def _policy(self, td: dict):
        with self._ac():
            out = self.fa(windows(self.X, td["feat_idx"], self.Wa), td["account"])
        astyle = getattr(self, "action_style", "impulse")
        ps = CA.pos_side_from_account(td["account"]) if astyle == "target_side" else None
        return dist(out, {k: td[k] for k in MASK_KEYS}, self.sp, action_style=astyle, pos_side=ps)

    def _value(self, idx: torch.Tensor, acc: torch.Tensor) -> torch.Tensor:
        with self._ac():
            return self.fc(windows(self.X, idx, self.Wc), acc).float()[..., 0]

    def _step_all(self, act: np.ndarray) -> list[dict]:
        """Every member's engines in one HlStepper call; the same outputs as MemberEnv.step per member."""
        cores = [c for env in self.envs for c in env.cores]
        v = CA.values(np.asarray(act, np.float32).reshape(-1, act.shape[-1]), self.envs[0].sp)
        c = np.ascontiguousarray
        outs = self.stepper.step_cont(cores, c(v["kind"]), c(v["frac"]), c(v["lev"]), c(v["sl_kind"]),
                                      c(v["sl_bps"]), c(v["tp_kind"]), c(v["tp_bps"]))
        res, j = [], 0
        for env in self.envs:
            n = len(env.cores)
            res.append(merge(outs[j:j + n]))
            j += n
        return res

    # ------------------------------------------------------------------------------------------ rollout
    def _rollout(self, h: int) -> dict:
        E, B = self.E, self.B
        keep = {k: [] for k in ("feat_idx", "account", *MASK_KEYS, "action", "lp", "value", "reward", "done",
                                "terminated", "next_feat_idx", "next_account")}
        stats = [dict() for _ in range(E)]
        kind = self.pp.get("reward", "equity_delta_usd")
        for _ in range(h):
            if self.continuous:
                r = 0
                if self.cur is None:
                    ts = time.perf_counter()
                    self.cur_out = list(self.pool.map(lambda e: e.reset_all(), self.envs))
                    if self.trace is not None:
                        self.trace.extend(("start", 0, e, digest(o)) for e, o in enumerate(self.cur_out))
                    self.cur = self._td(self.cur_out)
                    self.prof["round start (wait)"] += time.perf_counter() - ts
                round_end = False
            else:
                r = self.g // EP
                if self.g % EP == 0:
                    ts = time.perf_counter()
                    self.cur_out = self._start_round(r)
                    self.cur = self._td(self.cur_out)
                    self.prof["round start (wait)"] += time.perf_counter() - ts
                round_end = self.g % EP == EP - 1
            P_ = self.prof; t0 = time.perf_counter()
            cur = self.cur
            with torch.no_grad():
                d = self._policy(cur)
                a = d.sample()
                lp = d.log_prob(a)
                v = self._value(cur["feat_idx"], cur["account"])
            act = a.float().cpu().numpy()
            if self.action_style == "target_side":
                ps_np = CA.pos_side_from_account_np(cur["account"].float().cpu().numpy())
                act_eng = CA.target_to_engine_action(act, ps_np)
            else:
                act_eng = act
            t1 = time.perf_counter(); P_["policy+value+sync"] += t1 - t0
            outs, nxt_outs, rews, dones, terms = [], [], [], [], []
            # the engines release the GIL: members step in parallel threads (independent accounts, same results)
            if self.stepper is not None:
                stepped = self._step_all(act_eng)
            else:
                stepped = list(self.pool.map(lambda e: self.envs[e].step(act_eng[e]), range(E)))
            P_["engine step"] += time.perf_counter() - t1
            resets = {}
            if not round_end:
                ended = [e for e, o in enumerate(stepped)
                         if (np.asarray(o["terminated"], bool) | np.asarray(o["truncated"], bool)).any()]
                resets = dict(zip(ended, self.pool.map(
                    lambda e: self.envs[e].reset_done(r, np.asarray(stepped[e]["terminated"], bool)
                                                      | np.asarray(stepped[e]["truncated"], bool)), ended)))
            if self.trace is not None:
                self.trace.extend(("step", self.g, e, digest(o)) for e, o in enumerate(stepped))
                self.trace.extend(("reset", self.g, e, digest(resets[e])) for e in sorted(resets))
            t2 = time.perf_counter(); P_["engine step+reset"] += t2 - t1
            for e, env in enumerate(self.envs):
                o = stepped[e]
                term = np.asarray(o["terminated"], bool)
                trunc = np.asarray(o["truncated"], bool)
                done = term | trunc | round_end
                for f in STEP_FIELDS_SUM:
                    stats[e][f] = stats[e].get(f, 0.0) + float(np.asarray(o[f], np.float64).sum())
                stats[e]["episodes_done"] = stats[e].get("episodes_done", 0) + int(done.sum())
                stats[e]["pos_active_steps"] = stats[e].get("pos_active_steps", 0) + int((np.asarray(o["pos_after"]) != 0).sum())
                if "lev_after" in o:
                    stats[e]["lev_sum"] = stats[e].get("lev_sum", 0.0) + float(np.asarray(o["lev_after"], np.float64).sum())
                stats[e]["steps_total"] = stats[e].get("steps_total", 0) + int(self.B)
                rw = reward(kind, o, stats[e], taker_rate=getattr(env, "taker_rates", 0.00045))
                stats[e]["reward_sum"] = stats[e].get("reward_sum", 0.0) + float(rw.sum())
                rscale = float(self.pp.get("reward_scale", 1.0))
                rews.append(rw * rscale if rscale != 1.0 else rw)
                dones.append(done)
                terms.append(term)
                nxt_outs.append(o)
                if round_end:
                    outs.append(None)
                elif e in resets:
                    outs.append(resets[e])
                else:
                    outs.append(o)
            self.g += 1
            self.decisions += B * E
            t3 = time.perf_counter(); P_["stats+reward (python)"] += t3 - t2
            nxt = self._td(nxt_outs)
            t4 = time.perf_counter(); P_["obs->tensors"] += t4 - t3
            for k in ("feat_idx", "account", *MASK_KEYS):
                keep[k].append(cur[k])
            keep["action"].append(a)
            keep["lp"].append(lp)
            keep["value"].append(v)
            keep["next_feat_idx"].append(nxt["feat_idx"])
            keep["next_account"].append(nxt["account"])
            dev = self.device
            keep["reward"].append(torch.as_tensor(np.stack(rews), dtype=torch.float32, device=dev))
            keep["done"].append(torch.as_tensor(np.stack(dones), device=dev))
            keep["terminated"].append(torch.as_tensor(np.stack(terms), device=dev))
            if round_end:
                self.cur_out, self.cur = None, None
            else:
                self.cur_out = outs
                self.cur = nxt if all(o is n for o, n in zip(outs, nxt_outs)) else self._td(outs)
            P_["store+reset obs"] += time.perf_counter() - t4
        b = {k: torch.stack(v, 2) for k, v in keep.items()}              # (E, B, h, ...)
        nv = torch.empty_like(b["value"])
        nv[:, :, :-1] = b["value"][:, :, 1:]
        with torch.no_grad():
            # Final step t = h - 1 always uses the already-compiled (E, B) rollout shape.
            nv[:, :, -1] = self._value(b["next_feat_idx"][:, :, -1], b["next_account"][:, :, -1])
            early_done = b["done"][:, :, :-1]
            if early_done.any():
                # Only evaluate sparse mid-rollout resets (typically 0 on 14-day continuous episodes),
                # avoiding both redundant 61k-state inference and an extra Triton compile shape.
                e_coords = [early_done[e].nonzero(as_tuple=False) for e in range(E)]
                k_max = max(int(c.shape[0]) for c in e_coords)
                if k_max > 0:
                    fi_d = torch.empty((E, k_max), dtype=b["next_feat_idx"].dtype, device=self.device)
                    ac_d = torch.empty((E, k_max, ACCOUNT_DIM), dtype=b["next_account"].dtype, device=self.device)
                    for e, co in enumerate(e_coords):
                        ke = int(co.shape[0])
                        if ke > 0:
                            fi_d[e, :ke] = b["next_feat_idx"][e, co[:, 0], co[:, 1]]
                            ac_d[e, :ke] = b["next_account"][e, co[:, 0], co[:, 1]]
                        if ke < k_max:
                            fi_d[e, ke:] = b["next_feat_idx"][e, 0, -1]
                            ac_d[e, ke:] = b["next_account"][e, 0, -1]
                    if k_max <= self.B:
                        vb_d = self._value(pad(fi_d, self.B), pad(ac_d, self.B))[:, :k_max]
                    else:
                        vb_d = self._values(fi_d, ac_d)
                    for e, co in enumerate(e_coords):
                        ke = int(co.shape[0])
                        if ke > 0:
                            nv[e, co[:, 0], co[:, 1]] = vb_d[e, :ke]
        b["next_value"] = nv
        self._last_stats = stats
        return b

    @torch.no_grad()
    def _values(self, fi: torch.Tensor, ac: torch.Tensor) -> torch.Tensor:
        """Critic values of (E, n) states in chunks of self.micro per member (reuses update shape, no extra compile)."""
        while True:
            try:
                c, n = self.micro, fi.shape[1]
                out = []
                for s in range(0, n, c):
                    k = min(c, n - s)
                    out.append(self._value(pad(fi[:, s:s + k], c), pad(ac[:, s:s + k], c))[:, :k])
                return torch.cat(out, 1)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if self.micro <= 32:
                    raise
                self.micro //= 2
                self.log(json.dumps({"micro_batch_reduced_to": self.micro, "where": "value bootstrap"}))

    def _gae(self, b: dict):
        g, lam = float(self.pp["gamma"]), float(self.pp["gae_lambda"])
        r, v, nv = b["reward"], b["value"], b["next_value"]
        notterm, notdone = (~b["terminated"]).float(), (~b["done"]).float()
        delta = r + g * nv * notterm - v
        adv = torch.zeros_like(delta)
        last = torch.zeros_like(delta[:, :, 0])
        for t in range(delta.shape[2] - 1, -1, -1):
            last = delta[:, :, t] + g * lam * notdone[:, :, t] * last
            adv[:, :, t] = last
        b["value_target"] = adv + v
        if self.pp["adv_norm"] in ("rollout", "both"):
            adv = standardize(adv, (1, 2), 1e-8)                         # small eps safe for log_growth scale
        b["advantage"] = adv

    # ------------------------------------------------------------------------------------------ update
    def _norm_adv(self, m: dict) -> dict:
        if self.pp["adv_norm"] in ("minibatch", "both"):
            m = {**m, "advantage": standardize(m["advantage"], (1,), torch.finfo(torch.float).resolution)}
        return m

    def _terms(self, m: dict) -> torch.Tensor:
        """(E, n) per-sample PPO loss terms of the samples in m (advantage already standardised); the member loss of
        a minibatch is their mean, so a minibatch can be processed in micro-chunks with the same gradient."""
        pp = self.pp
        d = self._policy(m)
        lp = d.log_prob(m["action"])
        adv = m["advantage"]
        ratio = torch.exp(lp - m["lp"])
        eps = float(pp["clip_epsilon"])
        loss = -torch.minimum(ratio * adv, ratio.clamp(1.0 - eps, 1.0 + eps) * adv)
        ent = float(getattr(self, "cur_ent", pp["entropy_coef"]))
        if ent > 0:
            emode = pp.get("entropy_mode", "legacy")
            if emode == "legacy":
                ent_val = d.entropy()
            elif emode == "normalized_detached":
                ent_val = d.entropy_normalized()
            elif emode == "normalized_active_lev":
                ent_val = d.entropy_normalized_active_lev()
            else:
                raise ValueError(f"unknown entropy_mode {emode!r}")
            loss = loss - ent * ent_val
        v = self._value(m["feat_idx"], m["account"])
        tgt = m["value_target"]
        dist_ = (lambda a, b: (a - b) ** 2) if pp["critic_loss"] == "l2" else \
            (lambda a, b: F.smooth_l1_loss(a, b, reduction="none"))
        lv = dist_(tgt, v)
        if pp["value_clip"] is not None:
            c = float(pp["value_clip"])
            lv = torch.maximum(lv, dist_(tgt, m["value"] + (v - m["value"]).clamp(-c, c)))
        return loss + float(pp["critic_coef"]) * lv

    def _loss(self, m: dict) -> torch.Tensor:
        """(E,) per-member PPO loss of minibatch m (fields (E, mb, ...)) - the loss of torchrl ClipPPOLoss."""
        return self._terms(self._norm_adv(m)).mean(1)

    def _update(self, b: dict) -> dict:
        E = self.E
        flat = {k: b[k].reshape(E, -1, *b[k].shape[3:]) for k in
                ("feat_idx", "account", *MASK_KEYS, "action", "lp", "advantage", "value_target", "value")}
        n = flat["lp"].shape[1]
        mb = min(int(self.pp["minibatch"]), n)
        gn, okc, losses = [], [], []
        for _ in range(int(self.pp["ppo_epochs"])):
            perm = torch.argsort(torch.rand(E, n, device=self.device), dim=1)
            for s in range(0, n, mb):
                idx = perm[:, s:s + mb]
                m = {k: torch.gather(x, 1, idx.view(E, -1, *([1] * (x.dim() - 2))).expand(-1, -1, *x.shape[2:]))
                     for k, x in flat.items()}
                m = self._norm_adv(m)
                lm = self._accumulate(m, idx.shape[1])
                r = self.opt.step(lm)
                gn.append(r["grad_norm"])
                okc.append(r["ok"])
                losses.append(lm.detach())
        return {"grad_norm": torch.stack(gn).mean(0).tolist(), "skipped": (~torch.stack(okc)).sum(0).tolist(),
                "loss": torch.stack(losses).mean(0).tolist(), "minibatch_effective": mb}

    def _accumulate(self, m: dict, k: int) -> torch.Tensor:
        """Gradient of the summed member losses of minibatch m in micro-chunks of self.micro samples per member
        (halved on CUDA out-of-memory; the gradient does not depend on it). Returns the (E,) member losses."""
        while True:
            try:
                self.opt.zero_grad()
                tot = torch.zeros(self.E, device=self.device)
                c = self.micro
                for u in range(0, k, c):
                    j = min(c, k - u)
                    part = {key: pad(x[:, u:u + j], c) for key, x in m.items()}
                    w = (torch.arange(c, device=self.device) < j).float()            # padded samples weigh 0
                    s = (self._terms(part) * w).sum(1) / k
                    s.sum().backward()
                    tot += s.detach()
                return tot
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if self.micro <= 32:
                    raise
                self.micro //= 2
                self.log(json.dumps({"micro_batch_reduced_to": self.micro}))

    def _current_entropy_coef(self) -> float:
        e0 = float(self.pp["entropy_coef"])
        e1 = self.pp.get("entropy_coef_end")
        if e1 is None or not self._target_T:
            return e0
        frac = min(1.0, max(0.0, (self.decisions // self.E) / float(self._target_T)))
        return e0 + (float(e1) - e0) * frac

    def _current_lr_mult(self) -> float:
        end_f = self.pp.get("lr_end_frac")
        if end_f is None or not self._target_T:
            return 1.0
        frac = min(1.0, max(0.0, (self.decisions // self.E) / float(self._target_T)))
        return 1.0 + (float(end_f) - 1.0) * frac

    # ------------------------------------------------------------------------------------------ run
    def train_to(self, T: int, on_checkpoint=None, checkpoints=()) -> None:
        """Train until T decisions PER MEMBER; on_checkpoint(self) when the per-member count hits a checkpoint."""
        self._target_T = int(T)
        ck = set(int(c) for c in checkpoints)
        rscale = float(self.pp.get("reward_scale", 1.0))
        while self.decisions // self.E < T:
            per = self.decisions // self.E
            if (T - per) % self.B:
                raise ValueError("threshold not reachable in whole steps of B accounts")
            nxt = min([c for c in ck if c > per] + [T])
            h = min(self.H, (nxt - per) // self.B)
            t0 = time.perf_counter()
            b = self._rollout(h)
            with torch.no_grad():
                self._gae(b)
            t1 = time.perf_counter()
            self.cur_ent = self._current_entropy_coef()
            self.opt.lr = self._current_lr_mult()
            upd = self._update(b)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            self.updates += 1
            self.timing["collect_s"] += t1 - t0
            self.timing["update_s"] += t2 - t1
            vt, val = b["value_target"].reshape(self.E, -1), b["value"].reshape(self.E, -1)
            ev = (1.0 - (vt - val).var(1) / vt.var(1).clamp_min(1e-12)).tolist()
            row = {"update": self.updates, "decisions_per_member": self.decisions // self.E, "steps": h,
                   "entropy_coef": self.cur_ent, "lr_mult": self.opt.lr, "collect_s": t1 - t0, "update_s": t2 - t1,
                   "mean_reward": (b["reward"].mean(dim=(1, 2)) / rscale).tolist(), "explained_variance_pre": ev,
                   "env": self._last_stats, **upd,
                   "cuda_max_alloc_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if self.device.type == "cuda"
                   else 0.0}
            self.metrics.append(row)
            if self.updates % 20 == 0:
                self.log(json.dumps({"update": self.updates, "decisions": row["decisions_per_member"],
                                     "collect_s": round(t1 - t0, 2), "update_s": round(t2 - t1, 2),
                                     "mean_reward": [round(x, 6) for x in row["mean_reward"]]}))
            if on_checkpoint is not None and self.decisions // self.E in ck:
                on_checkpoint(self)

    def member_weights(self, e: int) -> dict:
        return {"actor": EN.member_state(self.actor, e), "critic": EN.member_state(self.critic, e)}

    def close(self) -> None:
        self.pool.shutdown(wait=False)
        if self._prep is not None:
            self._prep.shutdown(wait=False)
        if self.store is not None:
            self.store.pool.shutdown(wait=False)


# ---------------------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def replay_reference(actor: M.PolicyNet, X: torch.Tensor, segments: list[dict], env_cfg: dict, fs, device,
                     threads: int = 4) -> list[list[dict]]:
    """Reference for replay(): the loop of rl.ppo_eval.replay (one single-account engine per member x segment, one
    engine step and one scalar copy per field per account-minute). Used by the tests only."""
    E = actor.E
    was = actor.training
    actor.eval()
    envs = [EV.seg_env(env_cfg, s) for s in segments]
    S = len(segments)
    cores = [[hlsim.HlEnv(ENV.make_market(s["name"], needs_book(env_cfg))[0], en, 1, threads) for s, en in zip(segments, envs)]
             for _ in range(E)]
    obs = HT.Obs(envs[0], fs, device)
    sp = CA.spec(envs[0])
    n_steps = [int(round(en["episode_len_ms"] / en["decision_interval_ms"])) for en in envs]
    t0s = [int(EV.HD.utc(s["start"]).timestamp()) * EV.HD.NS for s in segments]
    outs = [[cores[e][i].reset_at([t0s[i]]) for i in range(S)] for e in range(E)]
    rec = [[{f: np.zeros(n, np.float64) for f in EV.FIELDS} for n in n_steps] for _ in range(E)]
    done = np.zeros((E, S), bool)
    last = np.tile(np.asarray(n_steps), (E, 1))
    for k in range(max(n_steps)):
        live = [i for i in range(S) if k < n_steps[i]]
        if done[:, live].all():
            break
        tds = [[obs.td(outs[e][i]) for i in live] for e in range(E)]
        idx = torch.stack([torch.cat([t["feat_idx"] for t in row]) for row in tds])
        acc = torch.stack([torch.cat([t["account"] for t in row]) for row in tds])
        mk = {m: torch.stack([torch.cat([t[m] for t in row]) for row in tds]) for m in MASK_KEYS}
        out = actor(windows(X, idx, actor.L), acc)
        a = dist(out, mk, sp).mode.float().cpu().numpy()                 # (E, live, 7)
        for e in range(E):
            for j, i in enumerate(live):
                if done[e, i]:
                    continue
                o = CA.step(cores[e][i], a[e, j:j + 1], sp)
                outs[e][i] = o
                for f in EV.FIELDS:
                    rec[e][i][f][k] = float(np.asarray(o[f])[0])
                if bool(np.asarray(o["terminated"])[0]) or bool(np.asarray(o["truncated"])[0]):
                    done[e, i] = True
                    last[e, i] = k + 1
    actor.train(was)
    out = []
    for e in range(E):
        row = []
        for i in range(S):
            r = {f: v[:last[e, i]] for f, v in rec[e][i].items()}
            row.append({**EV.summarise(r, envs[i], segments[i]), "records": r})
        out.append(row)
    return out


@torch.no_grad()
def replay(actor: M.PolicyNet, X: torch.Tensor, segments: list[dict], env_cfg: dict, fs, device,
           threads: int = 4, records: bool = False) -> list[list[dict]]:
    """Deterministic replay (the rules of rl.ppo_eval.replay: one account from equity0 per policy and segment, the
    whole segment, data_limit_continue, mtm_v2 end, action = mode of every element) of all E members of the ensemble
    actor (members = seeds and / or checkpoints) at once: per segment one engine holding E accounts, per minute one
    observation pack, one forward of the ensemble, one batched engine step and one vector copy per field. An account
    that terminates is stepped with the FLAT action afterwards (accounts are independent) and its records end at its
    termination, as in the reference. Returns [member][segment] summaries (ppo_eval.summarise)."""
    E = actor.E
    was = actor.training
    actor.eval()
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    envs = [EV.seg_env(env_cfg, s) for s in segments]
    S = len(segments)
    cores = [hlsim.HlEnv(ENV.make_market(s["name"], needs_book(env_cfg))[0], en, E, threads) for s, en in zip(segments, envs)]
    obs = HT.Obs(envs[0], fs, device)
    sp = CA.spec(envs[0])
    n_steps = [int(round(en["episode_len_ms"] / en["decision_interval_ms"])) for en in envs]
    outs = [cores[i].reset_at([int(EV.HD.utc(s["start"]).timestamp()) * EV.HD.NS] * E)
            for i, s in enumerate(segments)]
    rec = [{f: np.zeros((n, E), np.float64) for f in EV.FIELDS} for n in n_steps]
    done = np.zeros((S, E), bool)
    last = np.tile(np.asarray(n_steps)[:, None], (1, E))
    flat = CA.flat_action(E)
    # For PolicyNet (enc.embed depends only on X, independent of account), precompute enc.embed in 2048-row
    # GPU chunks per segment instead of 20k-45k tiny B=1 launches (exact eval parity, 4-8x faster replay).
    use_embed_cache = isinstance(actor, M.PolicyNet)
    is_target = bool(getattr(actor, "target_side", False))
    action_style = "target_side" if is_target else "impulse"
    seg_cache: list[tuple[int, int, torch.Tensor] | None] = [None] * S
    ar_w = torch.arange(-actor.L + 1, 1, device=device) if use_embed_cache else None
    cache_chunk = 2048
    embed_sub = max(32, min(256, 4096 // max(1, E)))

    def _actor_out_cached(idx_t: torch.Tensor, acc_t: torch.Tensor, live_segs: list[int]) -> torch.Tensor:
        zs = []
        for j, seg_i in enumerate(live_segs):
            col = idx_t[:, j]                                          # (E,)
            lo, hi = int(col.min()), int(col.max())
            if hi - lo >= cache_chunk:
                zs.append(actor.enc.embed(windows(X, col[:, None], actor.L))[:, 0])
                continue
            sc = seg_cache[seg_i]
            if sc is None or lo < sc[0] or hi >= sc[1]:
                c_lo = lo
                c_hi = min(int(X.shape[0]), c_lo + cache_chunk)
                rows_c = torch.arange(c_lo, c_hi, device=device)
                parts = []
                for u in range(0, len(rows_c), embed_sub):
                    rc = rows_c[u:u + embed_sub]
                    parts.append(actor.enc.embed(X[rc[:, None] + ar_w]))
                z_buf = torch.cat(parts, dim=1)                        # (E, c_hi - c_lo, d_z)
                seg_cache[seg_i] = (c_lo, c_hi, z_buf)
                sc = seg_cache[seg_i]
            c_lo, _, z_buf = sc
            rel = (col - c_lo).view(E, 1, 1).expand(E, 1, z_buf.shape[-1])
            zs.append(torch.gather(z_buf, 1, rel)[:, 0])
        z_all = torch.stack(zs, dim=1)                                 # (E, live, d_z)
        return actor.head_from_z(z_all, acc_t)

    for k in range(max(n_steps)):
        live = [i for i in range(S) if k < n_steps[i] and not done[i].all()]
        if not live:
            break
        tds = [obs.td(outs[i]) for i in live]
        idx = torch.stack([t["feat_idx"] for t in tds], 1)                # (E, live)
        acc = torch.stack([t["account"] for t in tds], 1)
        mk = {m: torch.stack([t[m] for t in tds], 1) for m in MASK_KEYS}
        raw_out = _actor_out_cached(idx, acc, live) if use_embed_cache else actor(windows(X, idx, actor.L), acc)
        ps = CA.pos_side_from_account(acc) if is_target else None
        a = dist(raw_out, mk, sp, action_style=action_style, pos_side=ps).mode.float().cpu().numpy()   # (E, live, 7)
        if is_target:
            ps_np = ps.cpu().numpy()
            a = CA.target_to_engine_action(a, ps_np)
        for j, i in enumerate(live):
            act = np.where(done[i][:, None], flat, a[:, j])
            o = CA.step(cores[i], np.ascontiguousarray(act, np.float32), sp)
            outs[i] = o
            for f in EV.FIELDS:
                rec[i][f][k] = np.asarray(o[f])
            ended = (np.asarray(o["terminated"], bool) | np.asarray(o["truncated"], bool)) & ~done[i]
            last[i][ended] = k + 1
            done[i] |= ended
    actor.train(was)
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    res = []
    for e in range(E):
        row = []
        for i in range(S):
            r = {f: v[:last[i, e], e].copy() for f, v in rec[i].items()}
            x = EV.summarise(r, envs[i], segments[i])
            if records:
                x["records"] = r
            row.append(x)
        res.append(row)
    return res


def stack_members(states: list[dict], P_actor: dict, F_: int, sp: dict, device, action_style: str = "impulse"):
    """Ensemble actor whose member j holds states[j] (ens.member_state of any trained ensemble): all checkpoints of
    all seeds replayed in one pass."""
    st0 = states[0]
    split_dir = ("dir_h1.weight" in st0) or bool(P_actor.get("split_direction", False))
    out_w = st0["out.weight"] if "out.weight" in st0 else st0["h2.weight"]
    tgt_out_dim = sum(CA.sizes(sp, action_style="target_side"))
    is_tgt = (action_style == "target_side") or split_dir or (int(out_w.shape[-1]) == tgt_out_dim)
    astyle = "target_side" if is_tgt else "impulse"
    net = _build_one_policy(P_actor, F_, list(range(len(states))), sum(CA.sizes(sp, action_style=astyle)), device,
                            target_side=is_tgt, split_direction=split_dir)
    for j, st in enumerate(states):
        EN.load_member(net, j, st)
    return net