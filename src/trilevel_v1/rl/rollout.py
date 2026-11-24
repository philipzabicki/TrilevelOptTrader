"""Batched rollout with transition recording and full engine traces for selected episodes.

    python -m trilevel_v1.rl.rollout --config configs/rl_env_smoke_v1.json --fragment btc_20260701 \
        --batch 64 --threads 8 --seed 37 --episodes-per-env 1 --record 0,1 --policy random --out <dir>

Writes into <out>: run.json (config, reward source hash, engine/build info, command), transitions.parquet
(every recorded step: engine transition, action, reward, reward components, ids), and per recorded episode
trace_<env>_<episode>/{events,book,decisions}.parquet straight from the engine trace.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch

from hlhist.io import atomic_write_json, atomic_write_parquet

from . import env as E


def masked_random(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    u = rng.random(mask.shape)
    u[~mask] = -1.0
    return u.argmax(axis=1)


def random_action(td, rng: np.random.Generator) -> np.ndarray:
    """Uniform over the valid choices of every action element independently (order, leverage [, SL, TP])."""
    keys = ["action_mask", "lev_mask"] + (["sl_mask", "tp_mask"] if "sl_mask" in td.keys() else [])
    return np.stack([masked_random(td[k].numpy(), rng) for k in keys], 1)


def trace_frames(tr: dict) -> dict[str, pl.DataFrame]:
    ev = pl.DataFrame({k[2:]: np.asarray(tr[k]) for k in tr if k.startswith("e_")})
    L = np.asarray(tr["b_bid_px"]).shape[1]
    book = {"t": np.asarray(tr["b_t"]), "is_decision": np.asarray(tr["b_is_decision"])}
    for k in ("b_kind", "b_mark", "b_pos", "b_entry", "b_equity", "b_balance", "b_margin", "b_lev"):
        book[k[2:]] = np.asarray(tr[k])
    for k in ("b_bid_px", "b_bid_sz", "b_ask_px", "b_ask_sz"):
        a = np.asarray(tr[k])
        for j in range(L):
            book[f"{k[2:]}_{j}"] = a[:, j]
    dec = pl.DataFrame({k[2:]: np.asarray(tr[k]) for k in ("d_t", "d_action", "d_lev", "d_obs_t")})
    orders = pl.DataFrame({k[2:]: np.asarray(tr[k]) for k in tr if k.startswith("o_")})
    return {"events": ev, "book": pl.DataFrame(book), "decisions": dec, "orders": orders}


def run(cfg_path: str, fragment: str, batch: int, threads: int, seed: int, episodes_per_env: int,
        record: list[int], policy, out: Path, command: str = "", features: str | None = None,
        exec_variant: str | None = None, trace: list[int] | None = None) -> dict:
    """trace: envs whose engine trace is written (default: the recorded envs)."""
    cfg = E.load_config(cfg_path, exec_variant)
    trace = record if trace is None else trace
    market, meta = E.make_market(fragment)
    if features is None and getattr(policy, "actor", None) is not None:
        features = getattr(policy.actor, "features", None) or "none"
    feats = E.make_features(cfg, fragment, features)
    env = E.HlEnvTorch(market, cfg, batch, threads, seed, trace_envs=trace, features=feats)
    pm = getattr(policy, "meta", None) or {}
    if pm.get("obs_dim") is not None and pm["obs_dim"] != env.D:
        raise ValueError(f"policy expects {pm['obs_dim']} inputs, environment gives {env.D}")
    if pm.get("policy_input") is not None and pm["policy_input"] != cfg["env"].get("policy_input", "engine_obs"):
        raise ValueError("policy was trained with a different policy_input")
    if pm and (pm.get("action_set") or "limit") != cfg["env"].get("action_set", "limit"):
        raise ValueError("policy was trained with a different action_set")
    tr_on = np.zeros(batch, bool)
    tr_on[trace] = True
    levs = list(env.core.leverages)
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    traces = 0
    done_count = np.zeros(batch, np.int64)
    td = env.reset()
    step_in_ep = np.zeros(batch, np.int64)
    rec = np.zeros(batch, bool)
    rec[record] = True
    while (done_count < episodes_per_env).any():
        if policy == "random":
            act = random_action(td, rng)
        elif policy == "noop":
            act = np.stack([np.zeros(batch, np.int64), E.keep_leverage({"lev": env.cur_lev}, levs)]
                           + [np.zeros(batch, np.int64)] * (env.K - 2), 1)
        else:
            act = policy(td)
        td.set("action", torch.from_numpy(np.asarray(act, np.int64)))
        nxt = env.step(td)["next"]
        tr, rc = nxt["transition"], nxt["reward_components"]
        active = done_count < episodes_per_env
        for i in np.flatnonzero(rec & active):
            r = {"env": int(i), "episode": int(env.episode_no[i]), "step": int(step_in_ep[i]),
                 "reward": float(nxt["reward"][i, 0])}
            r.update({k: tr[k][i].item() for k in tr.keys()})
            r.update({f"rc_{k}": rc[k][i].item() for k in rc.keys()})
            rows.append(r)
        step_in_ep += 1
        done = nxt["done"].reshape(-1).numpy()
        for i in np.flatnonzero(done & tr_on & active):
            fr = trace_frames(env.core.trace(int(i)))
            d = out / f"trace_{i}_{int(env.episode_no[i])}"
            for name, df in fr.items():
                atomic_write_parquet(df, d / f"{name}.parquet")
            traces += 1
        done_count += done & active
        step_in_ep[done] = 0
        if done.any():
            r = torch.from_numpy(done).reshape(batch, 1)
            td = env.reset(nxt.set("_reset", r))
        else:
            td = nxt
    trans = pl.DataFrame(rows)
    atomic_write_parquet(trans, out / "transitions.parquet")
    import hlsim
    info = {**env.run_record(), "fragment": fragment, "fragment_meta": meta, "threads": threads,
            "episodes_per_env": episodes_per_env, "recorded_envs": record,
            "policy": policy if isinstance(policy, str) else getattr(policy, "name", "callable"),
            "engine_module": getattr(hlsim, "__file__", ""), "python": sys.version, "torch": torch.__version__,
            "platform": platform.platform(), "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "command": command, "n_transitions": len(trans), "n_traces": traces}
    atomic_write_json(info, out / "run.json")
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.rollout")
    ap.add_argument("--config", required=True)
    ap.add_argument("--fragment", required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--episodes-per-env", type=int, default=1)
    ap.add_argument("--record", default="0", help="envs whose transitions are recorded: list or 'all'")
    ap.add_argument("--trace", default=None, help="envs whose engine trace is written (default: --record)")
    ap.add_argument("--policy", default="random", help="random | noop | ckpt:<path to train.py checkpoint>")
    ap.add_argument("--features", default=None, help="observation feature variant (overrides the config)")
    ap.add_argument("--exec-variant", default=None,
                    help="override the execution calibration, e.g. adverse to evaluate a policy trained on central")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    record = list(range(a.batch)) if a.record == "all" else [int(x) for x in a.record.split(",") if x != ""]
    trace = None if a.trace is None else [int(x) for x in a.trace.split(",") if x != ""]
    policy = a.policy
    if policy.startswith("ckpt:"):
        from .train import load_policy
        policy = load_policy(policy[5:])
    info = run(a.config, a.fragment, a.batch, a.threads, a.seed, a.episodes_per_env, record, policy,
               Path(a.out), " ".join(sys.argv), a.features, a.exec_variant, trace)
    print(json.dumps({k: info[k] for k in ("n_transitions", "n_traces", "config_sha256", "reward_source_sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
