"""Short PPO training run (TorchRL): simulator on CPU (Rust/Rayon), policy and value model on GPU.

    python -m trilevel_v1.rl.train --config configs/rl_env_smoke_v1.json --fragment btc_20260701 \
        --batch 256 --threads 12 --seed 37 --horizon 60 --iterations 20 --out data/rl/runs/train_smoke

Hyperparameters on the command line are technical values for a smoke run, not tuned and not agreed.
Writes run.json (config, reward hash, hyperparameters, timings, RAM/VRAM), metrics.parquet per iteration and
policy.pt (state dict + shapes) usable by rollout.py --policy ckpt:<path>.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import psutil
import torch
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl.collectors import Collector
from torchrl.modules import MaskedCategorical, ProbabilisticActor, ValueOperator
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE

from hlhist.io import atomic_write_json, atomic_write_parquet

from . import env as E


HEADS = ("", "lev_", "sl_", "tp_")      # key prefixes of the action elements: order, leverage, stop loss, take profit


class PolicyNet(nn.Module):
    """Shared torso, one head per action element: order (A logits), leverage (L) [, stop loss (S), take profit (T)]."""

    def __init__(self, d: int, a: int, n_lev: int, hidden: int, n_sl: int = 0, n_tp: int = 0):
        super().__init__()
        self.sizes = [a, n_lev] + ([n_sl, n_tp] if n_sl else [])
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden),
                                 nn.Tanh(), nn.Linear(hidden, sum(self.sizes)))

    def forward(self, obs):
        return tuple(torch.split(self.net(obs), self.sizes, dim=-1))


class FactoredMaskedCategorical(torch.distributions.Distribution):
    """Joint distribution of the action elements (order, leverage [, stop loss, take profit]): independent masked
    categoricals given the observation; action [..., K], log_prob and entropy are sums over the elements."""
    arg_constraints: dict = {}

    def __init__(self, logits, mask, lev_logits, lev_mask, sl_logits=None, sl_mask=None, tp_logits=None,
                 tp_mask=None):
        self.parts = [MaskedCategorical(logits=logits, mask=mask), MaskedCategorical(logits=lev_logits, mask=lev_mask)]
        if sl_logits is not None:
            self.parts += [MaskedCategorical(logits=sl_logits, mask=sl_mask),
                           MaskedCategorical(logits=tp_logits, mask=tp_mask)]
        super().__init__(batch_shape=logits.shape[:-1], validate_args=False)

    def sample(self, sample_shape=torch.Size()):
        return torch.stack([p.sample(sample_shape) for p in self.parts], -1)

    def log_prob(self, value):
        return sum(p.log_prob(value[..., k]) for k, p in enumerate(self.parts))

    def entropy(self):
        return sum(p.entropy() for p in self.parts)

    @property
    def mode(self):
        return torch.stack([p.mode for p in self.parts], -1)

    @property
    def deterministic_sample(self):
        return self.mode


class ValueNet(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden),
                                 nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, obs):
        return self.net(obs)


def head_keys(n_sl: int) -> list[str]:
    return list(HEADS if n_sl else HEADS[:2])


def mask_keys(n_sl: int) -> list[str]:
    return ["action_mask"] + [f"{h}mask" for h in head_keys(n_sl)[1:]]


def make_actor(d: int, a: int, n_lev: int, hidden: int, device, n_sl: int = 0, n_tp: int = 0) -> ProbabilisticActor:
    heads = head_keys(n_sl)
    mod = TensorDictModule(PolicyNet(d, a, n_lev, hidden, n_sl, n_tp), in_keys=["observation"],
                           out_keys=[f"{h}logits" for h in heads])
    in_keys = {}
    for h, mk in zip(heads, mask_keys(n_sl)):
        in_keys[f"{h}logits"] = f"{h}logits"
        in_keys[f"{h}mask" if h else "mask"] = mk
    return ProbabilisticActor(mod, in_keys=in_keys, out_keys=["action"],
                              distribution_class=FactoredMaskedCategorical, return_log_prob=True).to(device)


class LoadedPolicy:
    def __init__(self, actor, device, meta=None):
        self.actor, self.device, self.name, self.meta = actor, device, "ckpt", meta or {}

    @torch.no_grad()
    def __call__(self, td):
        t = td.select("observation", *mask_keys(self.meta.get("n_sl") or 0)).to(self.device)
        return self.actor(t)["action"].cpu().numpy()


def load_policy(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = make_actor(ck["obs_dim"], ck["n_actions"], ck["n_leverages"], ck["hidden"], dev,
                       ck.get("n_sl", 0), ck.get("n_tp", 0))
    actor.features = ck.get("features")
    actor.load_state_dict(ck["actor"])
    actor.eval()
    return LoadedPolicy(actor, dev, {k: ck.get(k) for k in ("obs_dim", "policy_input", "obs_names", "features",
                                                            "action_set", "n_sl", "n_tp")})


def schedule(fragments: list[str], passes: int, iters_per_fragment: int, seed: int) -> list[tuple[int, str, int]]:
    """Training blocks (pass, fragment, iterations): every fragment once per pass, in a seeded random order per pass
    (fixed before training: depends only on the fragment list, the pass count and the seed)."""
    rng = np.random.default_rng(seed)
    out = []
    for p in range(passes):
        for k in rng.permutation(len(fragments)):
            out.append((p, fragments[int(k)], iters_per_fragment))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.train")
    ap.add_argument("--config", required=True)
    ap.add_argument("--fragment", default=None, help="one fragment, --iterations iterations")
    ap.add_argument("--fragments", default=None,
                    help="comma list (or @file with one name per line): blocks of --iters-per-fragment iterations, "
                         "every fragment once per pass in a seeded order")
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--iters-per-fragment", type=int, default=None)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--horizon", type=int, required=True, help="env steps per env per iteration")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--features", default=None, help="observation feature variant (overrides the config)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if (a.fragment is None) == (a.fragments is None):
        ap.error("give exactly one of --fragment / --fragments")
    if a.fragment is not None:
        if a.iterations is None:
            ap.error("--fragment needs --iterations")
        blocks = [(0, a.fragment, a.iterations)]
    else:
        if a.iters_per_fragment is None:
            ap.error("--fragments needs --iters-per-fragment")
        names = (Path(a.fragments[1:]).read_text(encoding="utf-8").split() if a.fragments.startswith("@")
                 else [x for x in a.fragments.split(",") if x])
        blocks = schedule(names, a.passes, a.iters_per_fragment, a.seed)
    torch.manual_seed(a.seed)
    from trilevel_v1.featgen.campaign4 import high_qos
    qos = high_qos()  # Windows EcoQoS would confine the simulator threads to the E-cores (execution only)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = E.load_config(a.config)
    env_cfg = cfg["env"]
    actor = critic = loss = opt = adv = None
    proc = psutil.Process()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    metrics = []
    frag_meta = {}
    t_all = time.perf_counter()
    it = 0
    feats = None
    env = None
    for bi, (pss, frag, n_it) in enumerate(blocks):
        t_load = time.perf_counter()
        market, meta = E.make_market(frag)
        feats = E.make_features(cfg, frag, a.features)
        env = E.HlEnvTorch(market, cfg, a.batch, a.threads, splitmix_seed(a.seed, bi), features=feats)
        frag_meta[frag] = meta["sha256"]
        reward_hash = env.reward_hash
        if actor is None:
            actor = make_actor(env.D, env.A, env.L, a.hidden, dev, env.S, env.T)
            critic = ValueOperator(ValueNet(env.D, a.hidden), in_keys=["observation"]).to(dev)
            adv = GAE(gamma=0.999, lmbda=0.95, value_network=critic, average_gae=True)
            loss = ClipPPOLoss(actor, critic, clip_epsilon=0.2, entropy_coeff=0.01, normalize_advantage=True)
            opt = torch.optim.Adam(loss.parameters(), lr=a.lr)
            dims = (env.D, env.A, env.L, env.S, env.T)
        elif (env.D, env.A, env.L, env.S, env.T) != dims:
            raise ValueError(f"fragment {frag}: environment shape differs from the first block")
        load_s = time.perf_counter() - t_load
        frames = a.batch * a.horizon
        collector = Collector(env, actor, frames_per_batch=frames, total_frames=frames * n_it,
                              env_device="cpu", policy_device=dev, storing_device=dev,
                              auto_register_policy_transforms=False)
        t_collect0 = time.perf_counter()
        for batch in collector:
            t_collect = time.perf_counter() - t_collect0
            t0 = time.perf_counter()
            with torch.no_grad():
                adv(batch)
            flat = batch.reshape(-1)
            n = flat.shape[0]
            last = {}
            for _ in range(a.epochs):
                perm = torch.randperm(n, device=dev)
                for s in range(0, n, a.minibatch):
                    mb = flat[perm[s:s + a.minibatch]]
                    ld = loss(mb)
                    tot = ld["loss_objective"] + ld["loss_critic"] + ld["loss_entropy"]
                    opt.zero_grad(set_to_none=True)
                    tot.backward()
                    nn.utils.clip_grad_norm_(loss.parameters(), 1.0)
                    opt.step()
                    last = {k: float(v.detach()) for k, v in ld.items() if v.numel() == 1}
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t_update = time.perf_counter() - t0
            rew = batch["next", "reward"]
            done = batch["next", "done"]
            acc = dict(env.acc)
            env.acc = {k: 0 for k in env.acc}
            row = {"iteration": it, "block": bi, "pass": pss, "fragment": frag, "frames": n, "load_s": load_s,
                   "collect_s": t_collect, "update_s": t_update,
                   "env_steps_per_s_collect": n / t_collect, "iter_steps_per_s": n / (t_collect + t_update),
                   "mean_reward": float(rew.mean()), **{f"env_{k}": v for k, v in acc.items()},
                   "episodes_done": int(done.sum()), "rss_gb": proc.memory_info().rss / 2**30,
                   "cuda_max_alloc_gb": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0,
                   "cuda_max_reserved_gb": torch.cuda.max_memory_reserved() / 2**30 if dev.type == "cuda" else 0.0,
                   **last}
            load_s = 0.0
            metrics.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            collector.update_policy_weights_()
            it += 1
            t_collect0 = time.perf_counter()
        collector.shutdown()
        del collector, env, market
    total_s = time.perf_counter() - t_all
    D, A, L, S_, T_ = dims
    torch.save({"actor": actor.state_dict(), "obs_dim": D, "n_actions": A, "n_leverages": L, "n_sl": S_, "n_tp": T_,
                "hidden": a.hidden, "features": None if feats is None else feats.meta["variant"],
                "policy_input": env_cfg.get("policy_input", "engine_obs"),
                "action_set": env_cfg.get("action_set", "limit"),
                "obs_names": E.obs_names(env_cfg["obs_levels"], feats, env_cfg.get("exec_model") == "cal",
                                         env_cfg.get("policy_input", "engine_obs"),
                                         env_cfg.get("action_set", "limit"))},
               out / "policy.pt")
    atomic_write_parquet(pl.DataFrame(metrics), out / "metrics.parquet")
    info = {"config": cfg, "reward_source_sha256": reward_hash, "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
            "obs_dim": D, "n_actions": A, "n_leverages": L, "n_sl": S_, "n_tp": T_,
            "policy_input": env_cfg.get("policy_input", "engine_obs"), "action_set": env_cfg.get("action_set", "limit"),
            "blocks": [{"pass": p, "fragment": f, "iterations": n} for p, f, n in blocks],
            "fragment_meta_sha256": frag_meta, "iterations": it,
            "hyperparameters": {k: v for k, v in vars(a).items() if k not in ("config", "out")},
            "hyperparameter_status": "technical values, not tuned, not agreed",
            "qos": qos, "device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            "torch": torch.__version__, "python": sys.version, "total_s": total_s,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "command": " ".join(sys.argv)}
    atomic_write_json(info, out / "run.json")
    return 0


def splitmix_seed(seed: int, block: int) -> int:
    """Environment base seed of training block `block` (episode starts differ between blocks and passes)."""
    return E.splitmix(seed, 7_919, block) & 0x7FFFFFFF


if __name__ == "__main__":
    raise SystemExit(main())
