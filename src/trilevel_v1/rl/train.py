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


class PolicyNet(nn.Module):
    """Shared torso, two heads: order element (A logits) and leverage element (L logits)."""

    def __init__(self, d: int, a: int, n_lev: int, hidden: int):
        super().__init__()
        self.a = a
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.Tanh(), nn.Linear(hidden, hidden),
                                 nn.Tanh(), nn.Linear(hidden, a + n_lev))

    def forward(self, obs):
        z = self.net(obs)
        return z[..., :self.a], z[..., self.a:]


class FactoredMaskedCategorical(torch.distributions.Distribution):
    """Joint distribution of the two action elements (order, leverage): independent masked categoricals given
    the observation; action [..., 2], log_prob and entropy are sums over the elements."""
    arg_constraints: dict = {}

    def __init__(self, logits, mask, lev_logits, lev_mask):
        self.order = MaskedCategorical(logits=logits, mask=mask)
        self.lev = MaskedCategorical(logits=lev_logits, mask=lev_mask)
        super().__init__(batch_shape=logits.shape[:-1], validate_args=False)

    def sample(self, sample_shape=torch.Size()):
        return torch.stack([self.order.sample(sample_shape), self.lev.sample(sample_shape)], -1)

    def log_prob(self, value):
        return self.order.log_prob(value[..., 0]) + self.lev.log_prob(value[..., 1])

    def entropy(self):
        return self.order.entropy() + self.lev.entropy()

    @property
    def mode(self):
        return torch.stack([self.order.mode, self.lev.mode], -1)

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


def make_actor(d: int, a: int, n_lev: int, hidden: int, device) -> ProbabilisticActor:
    mod = TensorDictModule(PolicyNet(d, a, n_lev, hidden), in_keys=["observation"], out_keys=["logits", "lev_logits"])
    return ProbabilisticActor(mod, in_keys={"logits": "logits", "mask": "action_mask", "lev_logits": "lev_logits",
                                            "lev_mask": "lev_mask"}, out_keys=["action"],
                              distribution_class=FactoredMaskedCategorical, return_log_prob=True).to(device)


class LoadedPolicy:
    def __init__(self, actor, device, meta=None):
        self.actor, self.device, self.name, self.meta = actor, device, "ckpt", meta or {}

    @torch.no_grad()
    def __call__(self, td):
        t = td.select("observation", "action_mask", "lev_mask").to(self.device)
        return self.actor(t)["action"].cpu().numpy()


def load_policy(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = make_actor(ck["obs_dim"], ck["n_actions"], ck["n_leverages"], ck["hidden"], dev)
    actor.features = ck.get("features")
    actor.load_state_dict(ck["actor"])
    actor.eval()
    return LoadedPolicy(actor, dev, {k: ck.get(k) for k in ("obs_dim", "policy_input", "obs_names", "features")})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.train")
    ap.add_argument("--config", required=True)
    ap.add_argument("--fragment", required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--horizon", type=int, required=True, help="env steps per env per iteration")
    ap.add_argument("--iterations", type=int, required=True)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--features", default=None, help="observation feature variant (overrides the config)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    from trilevel_v1.featgen.campaign4 import high_qos
    qos = high_qos()  # Windows EcoQoS would confine the simulator threads to the E-cores (execution only)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = E.load_config(a.config)
    market, meta = E.make_market(a.fragment)
    feats = E.make_features(cfg, a.fragment, a.features)
    env = E.HlEnvTorch(market, cfg, a.batch, a.threads, a.seed, features=feats)
    actor = make_actor(env.D, env.A, env.L, a.hidden, dev)
    critic = ValueOperator(ValueNet(env.D, a.hidden), in_keys=["observation"]).to(dev)
    frames = a.batch * a.horizon
    collector = Collector(env, actor, frames_per_batch=frames, total_frames=frames * a.iterations,
                                  env_device="cpu", policy_device=dev, storing_device=dev,
                          auto_register_policy_transforms=False)
    adv = GAE(gamma=0.999, lmbda=0.95, value_network=critic, average_gae=True)
    loss = ClipPPOLoss(actor, critic, clip_epsilon=0.2, entropy_coeff=0.01, normalize_advantage=True)
    opt = torch.optim.Adam(loss.parameters(), lr=a.lr)
    proc = psutil.Process()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    metrics = []
    t_all = time.perf_counter()
    t_collect0 = time.perf_counter()
    for it, batch in enumerate(collector):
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
        row = {"iteration": it, "frames": n, "collect_s": t_collect, "update_s": t_update,
               "env_steps_per_s_collect": n / t_collect, "iter_steps_per_s": n / (t_collect + t_update),
               "mean_reward": float(rew.mean()), **{f"env_{k}": v for k, v in acc.items()},
               "episodes_done": int(done.sum()), "rss_gb": proc.memory_info().rss / 2**30,
               "cuda_max_alloc_gb": torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0,
               "cuda_max_reserved_gb": torch.cuda.max_memory_reserved() / 2**30 if dev.type == "cuda" else 0.0,
               **last}
        metrics.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))
        collector.update_policy_weights_()
        t_collect0 = time.perf_counter()
    total_s = time.perf_counter() - t_all
    collector.shutdown()
    torch.save({"actor": actor.state_dict(), "obs_dim": env.D, "n_actions": env.A, "n_leverages": env.L,
                "hidden": a.hidden, "features": None if feats is None else feats.meta["variant"],
                "policy_input": cfg["env"].get("policy_input", "engine_obs"),
                "obs_names": E.obs_names(cfg["env"]["obs_levels"], feats, cfg["env"].get("exec_model") == "cal",
                                         cfg["env"].get("policy_input", "engine_obs"))},
               out / "policy.pt")
    atomic_write_parquet(pl.DataFrame(metrics), out / "metrics.parquet")
    info = {**env.run_record(), "fragment": a.fragment, "fragment_meta_sha256": meta["sha256"],
            "hyperparameters": {k: v for k, v in vars(a).items() if k not in ("config", "fragment", "out")},
            "hyperparameter_status": "technical smoke values, not tuned, not agreed",
            "qos": qos, "device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
            "torch": torch.__version__, "python": sys.version, "total_s": total_s,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "command": " ".join(sys.argv)}
    atomic_write_json(info, out / "run.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
