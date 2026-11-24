"""Controlled reward-scale comparison (configs/rl_reward_scale_v1.json): old scale 1e-4 vs net equity change in USDC
per step, both trained from scratch on the same seeds, checkpoints every 5 M decisions selected by net PnL on a
chronological validation block, periods A / B / C only for diagnostics afterwards.

    python -m trilevel_v1.rl.reward_scale plan                  # split (no I/O beyond the fragment index)
    python -m trilevel_v1.rl.reward_scale freeze   --out <dir>  # write plan.json (split, selection rule) before training
    python -m trilevel_v1.rl.reward_scale train    --out <dir> [--variant v --seed s]
    python -m trilevel_v1.rl.reward_scale validate --out <dir>  # every checkpoint on the validation block
    python -m trilevel_v1.rl.reward_scale select   --out <dir>  # selection.json by the frozen rule
    python -m trilevel_v1.rl.reward_scale diag     --out <dir>  # selected checkpoints on A / B / C
    python -m trilevel_v1.rl.reward_scale report   --out <dir>
    python -m trilevel_v1.rl.reward_scale all      --out <dir>  # every step above in order (resumable)

Every period end is exclusive; nothing at or after 2026-08-01 (holdout) is built or read.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from hlhist.io import atomic_write_json, atomic_write_parquet

from . import data as rldata
from . import env as E
from . import taker

CFG = Path("configs/rl_reward_scale_v1.json")


def _cfg(path=CFG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def plan_split(cfg: dict) -> dict:
    """Fragments of train / validation (weekly grid of the earlier training period) and of A / B / C (as in the base
    study's plan); the same exclusions (mark gaps > 1 h, weeks without S3 snapshots)."""
    base = taker._cfg(cfg["base_config"])
    sp = cfg["split"]
    if rldata._utc(sp["validation"]["end"]) > rldata._utc(sp["holdout_start"]):
        raise ValueError("validation reaches the holdout")
    if sp["train"]["end"] != sp["validation"]["start"] or sp["train"]["start"] != base["study"]["train"]["start"]:
        raise ValueError("train / validation must split the earlier training period chronologically")
    st = base["study"]
    gaps = set(taker.mark_gap_days(st["train"]["start"], st["eval_periods"][-1]["end"]))
    out = {"train": taker.blocks(sp["train"]["start"], sp["train"]["end"], st["block_days"], gaps),
           "validation": taker.blocks(sp["validation"]["start"], sp["validation"]["end"], st["block_days"], gaps)}
    bp = taker.plan(base)
    for k in sp["diagnostics"]:
        out[k] = bp[k]
    for k in ("train", "validation"):
        for b in out[k]:
            rldata._guard(rldata._utc(b["start"]), rldata._utc(b["end"]))
        out[k] = [b for b in out[k] if taker._has_snapshots(b)]
    # the split must reuse the fragments of the earlier training period exactly
    old = {b["name"] for b in bp["train"]}
    new = {b["name"] for b in out["train"]} | {b["name"] for b in out["validation"]}
    if old != new:
        raise ValueError(f"split does not partition the earlier training fragments: {sorted(old ^ new)}")
    return out


def variant_config(cfg: dict, variant: dict) -> dict:
    base = taker._cfg(cfg["base_config"])
    c = copy.deepcopy(base)
    c["reward"] = dict(variant["reward"])
    c["_comment"] = f"derived from {cfg['base_config']} for {cfg['schema']} variant {variant['name']} (only reward differs)"
    return c


def frozen_plan(cfg: dict) -> dict:
    sp = plan_split(cfg)
    return {"schema": cfg["schema"], "config_sha256": _sha(cfg), "base_config_sha256": _sha(taker._cfg(cfg["base_config"])),
            "config": cfg, "fragments": {k: [b["name"] for b in v] for k, v in sp.items()},
            "selection": cfg["selection"], "budget": cfg["budget"], "seeds": cfg["seeds"],
            "variants": [v["name"] for v in cfg["variants"]]}


def cmd_freeze(a) -> int:
    cfg = _cfg(a.config)
    p = frozen_plan(cfg)
    out = Path(a.out)
    f = out / "plan.json"
    if f.exists():
        old = json.loads(f.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "frozen_utc"} != p:
            raise SystemExit(f"{f} exists with different content: the plan was frozen before training, not changed")
        print("plan already frozen", old["frozen_utc"])
        return 0
    if any(out.glob("*/s*/metrics.parquet")):
        raise SystemExit("training output exists without a frozen plan")
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json({**p, "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat()}, f)
    print(json.dumps({k: len(v) for k, v in p["fragments"].items()}))
    return 0


def _plan(out: Path, cfg: dict) -> dict:
    f = out / "plan.json"
    if not f.exists():
        raise SystemExit("freeze the plan first")
    p = json.loads(f.read_text(encoding="utf-8"))
    if p["config_sha256"] != _sha(cfg):
        raise SystemExit("config changed after the plan was frozen")
    return p


def run_dir(out: Path, variant: str, seed: int) -> Path:
    return out / variant / f"s{seed}"


# ------------------------------------------------------------------------------------------ training
def train_one(out: Path, cfg: dict, plan: dict, variant: dict, seed: int) -> None:
    from . import train
    d = run_dir(out, variant["name"], seed)
    if (d / "run.json").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    vc = variant_config(cfg, variant)
    cpath = d / "config.json"
    atomic_write_json(vc, cpath)
    lst = d / "train_fragments.txt"
    lst.write_text("\n".join(plan["fragments"]["train"]) + "\n", encoding="utf-8")
    b, h = cfg["budget"], cfg["train_hyper"]
    if b["batch"] * b["horizon"] != b["decisions_per_iteration"] or \
            b["max_iterations"] != b["max_decisions"] // b["decisions_per_iteration"]:
        raise ValueError("budget fields inconsistent")
    if b["passes"] * len(plan["fragments"]["train"]) * b["iters_per_fragment"] < b["max_iterations"]:
        raise ValueError("schedule shorter than the budget")
    argv = ["--config", str(cpath), "--fragments", f"@{lst}", "--passes", str(b["passes"]),
            "--iters-per-fragment", str(b["iters_per_fragment"]), "--batch", str(b["batch"]),
            "--threads", str(h["threads"]), "--seed", str(seed), "--horizon", str(b["horizon"]),
            "--hidden", str(h["hidden"]), "--lr", str(h["lr"]), "--epochs", str(h["epochs"]),
            "--minibatch", str(h["minibatch"]), "--max-iterations", str(b["max_iterations"]),
            "--ckpt-every", str(cfg["checkpoints"]["every_decisions"]), "--out", str(d)]
    t0 = time.perf_counter()
    rc = train.main(argv)
    if rc:
        raise RuntimeError(f"training {variant['name']} s{seed} failed ({rc})")
    print(json.dumps({"trained": variant["name"], "seed": seed, "s": round(time.perf_counter() - t0, 1)}), flush=True)


def cmd_train(a) -> int:
    cfg = _cfg(a.config)
    out = Path(a.out)
    plan = _plan(out, cfg)
    for seed in cfg["seeds"]:
        for v in cfg["variants"]:
            if (a.variant and v["name"] != a.variant) or (a.seed and seed != a.seed):
                continue
            train_one(out, cfg, plan, v, seed)
    return 0


# ------------------------------------------------------------------------------------------ fast evaluation
def fast_rollout(env: "E.HlEnvTorch", policy, episodes_per_env: int, critic=None, gamma: float = 0.999,
                 lmbda: float = 0.95) -> pl.DataFrame:
    """Deterministic rollout until every env slot finished `episodes_per_env` episodes; one row per recorded step
    (env, episode, step, reward, every engine transition field, the action elements). With a critic also the value
    of the observation, of the next observation and the lambda-return target computed exactly as in training
    (bootstrap on truncation, none on termination, trace cut at every episode end)."""
    from tensordict.nn import InteractionType, set_interaction_type
    B = env.B
    done_count = np.zeros(B, np.int64)
    step_in_ep = np.zeros(B, np.int64)
    cols: dict[str, list[np.ndarray]] = {}
    seq = {k: [] for k in ("r", "v", "nv", "done", "term", "active")}
    td = env.reset()
    dev = getattr(policy, "device", None)
    with set_interaction_type(InteractionType.DETERMINISTIC), torch.no_grad():
        while (done_count < episodes_per_env).any():
            act = policy(td)
            td.set("action", torch.from_numpy(np.asarray(act, np.int64)))
            v = critic(td.select("observation").to(dev))["state_value"].reshape(-1).double().cpu().numpy() \
                if critic is not None else None
            nxt = env.step(td)["next"]
            active = done_count < episodes_per_env
            idx = np.flatnonzero(active)
            tr = nxt["transition"]
            rew = nxt["reward"].reshape(-1).numpy()
            done = nxt["done"].reshape(-1).numpy()
            term = nxt["terminated"].reshape(-1).numpy()
            row = {"env": idx, "episode": env.episode_no[idx].copy(), "step": step_in_ep[idx].copy(),
                   "reward": rew[idx].astype(np.float64)}
            for k in tr.keys():
                row[k] = tr[k].numpy()[idx]
            if critic is not None:
                nv = critic(nxt.select("observation").to(dev))["state_value"].reshape(-1).double().cpu().numpy()
                row["value"], row["next_value"] = v[idx], nv[idx]
                for k, x in (("r", rew.astype(np.float64)), ("v", v), ("nv", nv), ("done", done), ("term", term),
                             ("active", active)):
                    seq[k].append(x)
            for k, x in row.items():
                cols.setdefault(k, []).append(np.asarray(x))
            step_in_ep += 1
            done_count += done & active
            step_in_ep[done] = 0
            if done.any():
                td = env.reset(nxt.set("_reset", torch.from_numpy(done).reshape(B, 1)))
            else:
                td = nxt
    df = pl.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
    if critic is not None:
        r, v, nv = (np.stack(seq[k]) for k in ("r", "v", "nv"))
        dn, tm, ac = (np.stack(seq[k]).astype(bool) for k in ("done", "term", "active"))
        delta = r + gamma * (~tm) * nv - v
        adv = np.zeros_like(delta)
        run = np.zeros(B)
        for t in range(delta.shape[0] - 1, -1, -1):
            run = delta[t] + gamma * lmbda * (~dn[t]) * run
            adv[t] = run
        df = df.with_columns(pl.Series("value_target", (adv + v)[ac]))
    return df


def episodes(t: pl.DataFrame) -> pl.DataFrame:
    """Per-episode PnL and its parts (the decomposition of taker.episode_table, from an in-memory frame)."""
    return t.group_by("env", "episode").agg(
        pl.len().alias("steps"), pl.col("t_before").min().alias("t0"),
        pl.col("equity_before").sort_by("step").first().alias("equity0"),
        pl.col("equity_after").sort_by("step").last().alias("equity_end"),
        pl.col("pnl_move").sum().alias("move"), pl.col("exec_vs_mark").sum().alias("exec"),
        pl.col("fees").sum().alias("fees"), pl.col("funding").sum().alias("funding"),
        pl.col("bad_debt").sum().alias("bad_debt"), pl.col("turnover").sum().alias("turnover"),
        pl.col("liquidated").sum().alias("liquidations"),
    ).with_columns((pl.col("equity_end") - pl.col("equity0")).alias("pnl")).sort("env", "episode")


class _Policy:
    """Checkpoint actor; the tensordict is moved to the policy device."""

    def __init__(self, path: Path):
        from .train import load_policy
        self.p = load_policy(str(path))
        self.device, self.meta = self.p.device, self.p.meta

    def __call__(self, td):
        return self.p(td)


def checkpoints(d: Path) -> list[dict]:
    r = json.loads((d / "run.json").read_text(encoding="utf-8"))
    return r["checkpoints"]


def cmd_validate(a) -> int:
    from .train import load_critic
    cfg = _cfg(a.config)
    out = Path(a.out)
    plan = _plan(out, cfg)
    ve = cfg["validation_eval"]
    h = cfg["train_hyper"]
    todo = []
    for v in cfg["variants"]:
        for seed in cfg["seeds"]:
            d = run_dir(out, v["name"], seed)
            if not (d / "run.json").exists():
                continue
            for ck in checkpoints(d):
                todo.append((v, seed, d, ck))
    for frag in plan["fragments"]["validation"]:
        pend = [x for x in todo if not (x[2] / "val" / Path(x[3]["path"]).stem / f"{frag}.parquet").exists()]
        if not pend:
            continue
        t0 = time.perf_counter()
        market, meta = E.make_market(frag)
        feats = E.make_features(taker._cfg(cfg["base_config"]), frag)
        for v, seed, d, ck in pend:
            ecfg = E.load_config(d / "config.json", ve["exec_variant"])
            pol = _Policy(d / ck["path"])
            crit = load_critic(str(d / ck["path"]), pol.device)
            env = E.HlEnvTorch(market, ecfg, ve["batch"], ve["threads"], ve["seed"],
                               features=feats)
            t = fast_rollout(env, pol, ve["episodes_per_env"], crit, h["gamma"], h["lmbda"])
            ep = episodes(t)
            # critic out of sample: explained variance of V against the lambda-return targets of these episodes
            res = ep.with_columns(pl.lit(frag).alias("fragment"))
            f = d / "val" / Path(ck["path"]).stem / f"{frag}.parquet"
            atomic_write_parquet(res, f)
            atomic_write_parquet(t.select("env", "episode", "step", "reward", "value", "value_target"),
                                 f.with_name(f"{frag}.critic.parquet"))
            del env
        print(json.dumps({"validated": frag, "checkpoints": len(pend), "s": round(time.perf_counter() - t0, 1)}),
              flush=True)
        del market, feats
    return 0


def validation_table(out: Path, cfg: dict, plan: dict) -> pl.DataFrame:
    from .train import explained_variance
    rows = []
    frags = plan["fragments"]["validation"]
    for v in cfg["variants"]:
        for seed in cfg["seeds"]:
            d = run_dir(out, v["name"], seed)
            if not (d / "run.json").exists():
                continue
            for ck in checkpoints(d):
                vd = d / "val" / Path(ck["path"]).stem
                fs = [vd / f"{x}.parquet" for x in frags]
                if not all(f.exists() for f in fs):
                    continue
                ep = pl.concat([pl.read_parquet(f) for f in fs])
                cr = pl.concat([pl.read_parquet(f.with_name(f"{f.stem}.critic.parquet")) for f in fs])
                pnl = ep["pnl"].to_numpy()
                rows.append({"variant": v["name"], "seed": seed, "checkpoint": ck["path"],
                             "decisions": ck["decisions"], "final": bool(ck.get("final", False)),
                             "episodes": ep.height, "mean_pnl": float(pnl.mean()),
                             "se_pnl": float(pnl.std(ddof=1) / np.sqrt(len(pnl))),
                             "move": float(ep["move"].mean()), "exec": float(ep["exec"].mean()),
                             "fees": float(ep["fees"].mean()), "funding": float(ep["funding"].mean()),
                             "turnover": float(ep["turnover"].mean()), "liquidations": int(ep["liquidations"].sum()),
                             "critic_ev_val": explained_variance(torch.from_numpy(cr["value_target"].to_numpy()),
                                                                 torch.from_numpy(cr["value"].to_numpy())),
                             "value_target_std_val": float(cr["value_target"].std())})
    return pl.DataFrame(rows).sort("variant", "seed", "decisions")


def cmd_select(a) -> int:
    cfg = _cfg(a.config)
    out = Path(a.out)
    plan = _plan(out, cfg)
    vt = validation_table(out, cfg, plan)
    sel = []
    for v in cfg["variants"]:
        for seed in cfg["seeds"]:
            g = vt.filter((pl.col("variant") == v["name"]) & (pl.col("seed") == seed))
            d = run_dir(out, v["name"], seed)
            if g.height == 0 or g.height != len(checkpoints(d)):
                raise SystemExit(f"{v['name']} s{seed}: validation incomplete")
            # highest mean net PnL; tie -> earlier checkpoint (rows sorted by decisions, max keeps the first)
            pn = g["mean_pnl"].to_numpy()
            k = int(np.flatnonzero(pn == pn.max())[0])
            sel.append(g.row(k, named=True))
    atomic_write_parquet(vt, out / "validation.parquet")
    atomic_write_json({"rule": plan["selection"], "selected": sel,
                       "created_utc": dt.datetime.now(dt.timezone.utc).isoformat()}, out / "selection.json")
    print(json.dumps([{k: s[k] for k in ("variant", "seed", "checkpoint", "decisions", "mean_pnl")} for s in sel],
                     indent=1))
    return 0


def cmd_diag(a) -> int:
    cfg = _cfg(a.config)
    out = Path(a.out)
    plan = _plan(out, cfg)
    de = cfg["diagnostics_eval"]
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))["selected"]
    for per in cfg["split"]["diagnostics"]:
        for frag in plan["fragments"][per]:
            pend = [(s, ev) for s in sel for ev in de["exec_variants"]
                    if not (out / "diag" / per / f"{s['variant']}_s{s['seed']}" / f"{frag}__{ev}" /
                            "transitions.parquet").exists()]
            if not pend:
                continue
            t0 = time.perf_counter()
            market, meta = E.make_market(frag)
            feats = E.make_features(taker._cfg(cfg["base_config"]), frag)
            for s, ev in pend:
                d = run_dir(out, s["variant"], s["seed"])
                ecfg = E.load_config(d / "config.json", ev)
                pol = _Policy(d / s["checkpoint"])
                env = E.HlEnvTorch(market, ecfg, de["batch"], de["threads"], de["seed"], features=feats)
                t = fast_rollout(env, pol, de["episodes_per_env"])
                o = out / "diag" / per / f"{s['variant']}_s{s['seed']}" / f"{frag}__{ev}"
                atomic_write_parquet(t, o / "transitions.parquet")
                atomic_write_json({"fragment": frag, "fragment_meta_sha256": meta["sha256"], "exec_variant": ev,
                                   "checkpoint": s["checkpoint"], "seed": de["seed"], "batch": de["batch"],
                                   "episodes_per_env": de["episodes_per_env"], **env.run_record()}, o / "run.json")
                del env
            print(json.dumps({"diag": per, "fragment": frag, "runs": len(pend), "s": round(time.perf_counter() - t0, 1)}),
                  flush=True)
            del market, feats
    return 0


# ------------------------------------------------------------------------------------------ report
def exposure_and_sources(t: pl.DataFrame) -> dict:
    """Actual exposure |position value| / equity at the end of every step with a position (separately from the
    leverage setting), and turnover / fees by source: agent order element, SL / TP, liquidation, episode-end close."""
    pos = t.filter(pl.col("pos_after") != 0).with_columns(
        (pl.col("pos_after").abs() / 1e5 * pl.col("mark_after") / pl.col("equity_after")).alias("exposure"),
        pl.col("lev_after").cast(pl.Float64).alias("lev_set"))
    x = pos["exposure"].to_numpy()
    lv = pos["lev_set"].to_numpy()
    tot = {k: float(t[k].sum()) for k in ("turnover", "fees", "turnover_tpsl", "fees_tpsl", "turnover_liq", "fees_liq")}
    src = {"agent": {"turnover": tot["turnover"] - tot["turnover_tpsl"] - tot["turnover_liq"],
                     "fees": tot["fees"] - tot["fees_tpsl"] - tot["fees_liq"]},
           "sl_tp": {"turnover": tot["turnover_tpsl"], "fees": tot["fees_tpsl"]},
           "liquidation": {"turnover": tot["turnover_liq"], "fees": tot["fees_liq"]},
           "episode_end_close": {"turnover": 0.0, "fees": 0.0,
                                 "note": "does not occur: mtm_v2 values an open position at the mark, no forced close"}}
    q = (lambda v, p: float(np.percentile(v, p))) if x.size else (lambda v, p: float("nan"))
    return {"steps": t.height, "steps_in_position": int(pos.height),
            "exposure": {"mean": float(x.mean()) if x.size else float("nan"), "median": q(x, 50), "p95": q(x, 95),
                         "max": float(x.max()) if x.size else float("nan"),
                         "share_gt_10": float((x > 10).mean()) if x.size else 0.0,
                         "share_gt_20": float((x > 20).mean()) if x.size else 0.0,
                         "share_gt_40": float((x > 40).mean()) if x.size else 0.0},
            "leverage_set_in_position": {str(int(k)): float((lv == k).mean()) for k in sorted(set(lv.tolist()))},
            "leverage_set_mean": float(lv.mean()) if lv.size else float("nan"),
            "exposure_over_leverage_median": q(x / np.maximum(lv, 1), 50) if x.size else float("nan"),
            "sources": src}


def diag_summary(out: Path, cfg: dict, plan: dict, sel: list[dict]) -> tuple[list[dict], pl.DataFrame]:
    rows, eps = [], []
    for per in cfg["split"]["diagnostics"]:
        for s in sel:
            for ev in cfg["diagnostics_eval"]["exec_variants"]:
                runs = [out / "diag" / per / f"{s['variant']}_s{s['seed']}" / f"{f}__{ev}" for f in plan["fragments"][per]]
                t = pl.concat([pl.read_parquet(r / "transitions.parquet").with_columns(pl.lit(r.name).alias("frag"))
                               for r in runs], how="vertical_relaxed")
                ep = (t.group_by("frag", "env", "episode").agg(
                    pl.col("t_before").min().alias("t0"),
                    pl.col("equity_before").sort_by("step").first().alias("equity0"),
                    pl.col("equity_after").sort_by("step").last().alias("equity_end"),
                    pl.col("pnl_move").sum().alias("move"), pl.col("exec_vs_mark").sum().alias("exec"),
                    pl.col("fees").sum().alias("fees"), pl.col("funding").sum().alias("funding"),
                    pl.col("bad_debt").sum().alias("bad_debt"), pl.col("turnover").sum().alias("turnover"),
                    pl.col("sl_n").sum().alias("sl_exits"), pl.col("tp_n").sum().alias("tp_exits"),
                    pl.col("liquidated").sum().alias("liquidations"))
                      .with_columns((pl.col("equity_end") - pl.col("equity0")).alias("pnl"))
                      .sort("frag", "env", "episode"))
                n = ep.height
                xs = exposure_and_sources(t)
                pnl = ep["pnl"].to_numpy()
                rows.append({"period": per, "variant": s["variant"], "seed": s["seed"], "exec_variant": ev,
                             "checkpoint": s["checkpoint"], "episodes": n, "mean_pnl": float(pnl.mean()),
                             "share_positive": float((pnl > 0).mean()),
                             **{k: float(ep[k].mean()) for k in ("move", "exec", "fees", "funding", "bad_debt",
                                                                  "turnover")},
                             "after_costs_ex_move": float((ep["pnl"] - ep["move"]).mean()),
                             "sl_exits": int(ep["sl_exits"].sum()), "tp_exits": int(ep["tp_exits"].sum()),
                             "liquidations": int(ep["liquidations"].sum()),
                             "taker_fills": int(t["n_taker_fills"].sum()), "maker_fills": int(t["n_maker_fills"].sum()),
                             **{f"x_{k}": v for k, v in xs.items()}})
                eps.append(ep.with_columns(pl.lit(per).alias("period"), pl.lit(s["variant"]).alias("variant"),
                                           pl.lit(s["seed"]).alias("seed"), pl.lit(ev).alias("exec_variant")))
    return rows, pl.concat(eps)


def _records(df: pl.DataFrame) -> list[dict]:
    """Small report tables as a list of dicts (column-wise conversion)."""
    d = df.to_dict(as_series=False)
    return [dict(zip(d, vals)) for vals in zip(*d.values())]


def critic_summary(out: Path, cfg: dict) -> list[dict]:
    """Training-time critic diagnostics in windows of the checkpoint spacing (median over iterations)."""
    rows = []
    every = cfg["checkpoints"]["every_decisions"]
    for v in cfg["variants"]:
        for seed in cfg["seeds"]:
            f = run_dir(out, v["name"], seed) / "metrics.parquet"
            if not f.exists():
                continue
            m = pl.read_parquet(f).with_columns(((pl.col("decisions") - 1) // every).alias("w"))
            g = m.group_by("w").agg(
                pl.col("decisions").max(), pl.col("explained_variance_pre").median(),
                pl.col("explained_variance_post").median(), pl.col("value_target_std").median(),
                pl.col("value_target_abs_mean").median(), pl.col("value_pred_std").median(),
                pl.col("critic_grad_norm").median(), pl.col("actor_grad_norm").median(),
                pl.col("reward_std").median(), pl.col("loss_critic").median(),
                (pl.col("env_equity_delta_usd") / pl.col("frames")).mean().alias("train_pnl_per_decision"),
                (pl.col("env_fees_usd") / pl.col("frames")).mean().alias("train_fees_per_decision")).sort("w")
            rows += _records(g.with_columns(pl.lit(v["name"]).alias("variant"), pl.lit(seed).alias("seed")))
    return rows


def paired_diff(eps: pl.DataFrame, per: str, a: str, b: str, ev: str = "central") -> dict:
    """Mean PnL difference b - a per episode, paired by (seed, fragment, env, episode) (same starts), bootstrap CI."""
    x = eps.filter((pl.col("period") == per) & (pl.col("exec_variant") == ev))
    j = x.filter(pl.col("variant") == a).join(x.filter(pl.col("variant") == b), on=["seed", "frag", "env", "episode"],
                                               suffix="_b")
    if not (j["t0"] == j["t0_b"]).all():
        raise ValueError("episodes not paired")
    d = (j["pnl_b"] - j["pnl"]).to_numpy()
    return {"period": per, "pairs": int(d.size), "mean_diff": float(d.mean()), "ci95": taker.boot_ci(d),
            "move_diff": float((j["move_b"] - j["move"]).mean()), "fees_diff": float((j["fees_b"] - j["fees"]).mean())}


def cmd_report(a) -> int:
    cfg = _cfg(a.config)
    out = Path(a.out)
    plan = _plan(out, cfg)
    sel = json.loads((out / "selection.json").read_text(encoding="utf-8"))["selected"]
    vt = pl.read_parquet(out / "validation.parquet")
    rows, eps = diag_summary(out, cfg, plan, sel)
    crit = critic_summary(out, cfg)
    names = [v["name"] for v in cfg["variants"]]
    pairs = [paired_diff(eps, per, names[0], names[1]) for per in cfg["split"]["diagnostics"]]
    val_pairs = []
    for seed in cfg["seeds"]:
        s0 = next(s for s in sel if s["variant"] == names[0] and s["seed"] == seed)
        s1 = next(s for s in sel if s["variant"] == names[1] and s["seed"] == seed)
        val_pairs.append({"seed": seed, names[0]: s0["mean_pnl"], names[1]: s1["mean_pnl"],
                          "diff": s1["mean_pnl"] - s0["mean_pnl"]})
    runs = {}
    for v in names:
        for seed in cfg["seeds"]:
            r = json.loads((run_dir(out, v, seed) / "run.json").read_text(encoding="utf-8"))
            runs[f"{v}_s{seed}"] = {"decisions": r["decisions"], "iterations": r["iterations"], "total_s": r["total_s"],
                                    "reward_source_sha256": r["reward_source_sha256"], "config_sha256": r["config_sha256"]}
    res = {"plan_frozen_utc": json.loads((out / "plan.json").read_text(encoding="utf-8"))["frozen_utc"],
           "selected": sel, "validation_pairs": val_pairs, "diagnostics": rows, "paired_diagnostics": pairs,
           "critic_windows": crit, "runs": runs}
    atomic_write_json(res, out / "report.json")
    atomic_write_parquet(eps, out / "diag_episodes.parquet")
    atomic_write_parquet(pl.DataFrame(crit), out / "critic_windows.parquet")
    (out / "tables.md").write_text(tables(res, vt), encoding="utf-8")
    print((out / "tables.md").read_text(encoding="utf-8")[:6000])
    return 0


def tables(res: dict, vt: pl.DataFrame) -> str:
    md = taker.md_table
    sel = [{k: s[k] for k in ("variant", "seed", "checkpoint", "decisions", "mean_pnl", "se_pnl", "move", "fees",
                              "turnover", "critic_ev_val")} for s in res["selected"]]
    val = [{k: r[k] for k in ("variant", "seed", "decisions", "mean_pnl", "se_pnl", "move", "fees", "turnover",
                              "liquidations", "critic_ev_val", "value_target_std_val")} for r in _records(vt)]
    d1, d2, d3 = [], [], []
    for r in res["diagnostics"]:
        d1.append({k: r[k] for k in ("period", "variant", "seed", "episodes", "mean_pnl", "move", "exec", "fees",
                                     "funding", "bad_debt", "after_costs_ex_move", "turnover", "share_positive")})
        x = r["x_exposure"]
        d2.append({"period": r["period"], "variant": r["variant"], "seed": r["seed"],
                   "in position": r["x_steps_in_position"] / max(r["x_steps"], 1), "exposure mean": x["mean"],
                   "median": x["median"], "p95": x["p95"], "max": x["max"], "> 20": x["share_gt_20"],
                   "> 40": x["share_gt_40"], "set lev mean": r["x_leverage_set_mean"],
                   "exp / set lev median": r["x_exposure_over_leverage_median"]})
        s = r["x_sources"]
        n = r["episodes"]
        d3.append({"period": r["period"], "variant": r["variant"], "seed": r["seed"],
                   "turnover agent": s["agent"]["turnover"] / n, "turnover SL/TP": s["sl_tp"]["turnover"] / n,
                   "turnover liq": s["liquidation"]["turnover"] / n, "turnover end close": 0.0,
                   "fees agent": s["agent"]["fees"] / n, "fees SL/TP": s["sl_tp"]["fees"] / n,
                   "fees liq": s["liquidation"]["fees"] / n, "SL exits": r["sl_exits"], "TP exits": r["tp_exits"],
                   "liquidations": r["liquidations"], "maker fills": r["maker_fills"]})
    cw = [{k: r[k] for k in ("variant", "seed", "decisions", "explained_variance_pre", "explained_variance_post",
                             "value_target_std", "value_pred_std", "critic_grad_norm", "actor_grad_norm",
                             "train_pnl_per_decision")} for r in res["critic_windows"]]
    out = ["## Selected checkpoints (validation, central; USD per 1 h episode from 100 USDC)", md(sel),
           "## Validation pairs (selected checkpoint per seed)", md(res["validation_pairs"]),
           "## Diagnostics A / B / C: PnL per episode (USD)", md(d1),
           "## Diagnostics: actual exposure |position value| / equity (steps in position) vs leverage setting", md(d2),
           "## Diagnostics: turnover and fees per episode by source (USD)", md(d3),
           "## Paired usd - scale_1e-4 (A / B / C, central)", md(res["paired_diagnostics"]),
           "## Critic during training (median per 5 M window)", md(cw),
           "## All checkpoints on validation", md(val)]
    return "\n\n".join(out) + "\n"


def cmd_all(a) -> int:
    for f in (cmd_freeze, cmd_train, cmd_validate, cmd_select, cmd_diag, cmd_report):
        rc = f(a)
        if rc:
            return rc
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.reward_scale")
    ap.add_argument("--config", default=str(CFG))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    for c in ("freeze", "train", "validate", "select", "diag", "report", "all"):
        s = sub.add_parser(c)
        s.add_argument("--out", required=True)
        if c in ("train", "all"):
            s.add_argument("--variant", default=None)
            s.add_argument("--seed", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        p = plan_split(_cfg(a.config))
        print(json.dumps({k: [b["name"] for b in v] for k, v in p.items()}, indent=1))
        return 0
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    return {"freeze": cmd_freeze, "train": cmd_train, "validate": cmd_validate, "select": cmd_select,
            "diag": cmd_diag, "report": cmd_report, "all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
