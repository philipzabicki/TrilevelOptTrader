"""Recompute rewards on a recorded trajectory and compare reward versions.

The trajectory (engine transitions + actions) is fixed; each reward spec is evaluated step by step along every
recorded episode, carrying its state (e.g. running peak), so stateful rewards are recomputed exactly. The
spec equal to the one used during the rollout must reproduce the stored rewards (checked, max |diff| reported).
Changing the reward here does not say how a policy would react: that needs a separate training run.

    python -m trilevel_v1.rl.recompute --run <rollout dir> --spec '{"module": "trilevel_v1.rl.reward",
        "name": "drawdown_penalty_v1", "scale": 0.0001, "penalty": 0.5}'
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from hlhist.io import atomic_write_json, atomic_write_parquet

from . import reward as rw
from .env import STEP_FIELDS


def recompute(trans: pl.DataFrame, spec: dict) -> pl.DataFrame:
    fn, src_hash = rw.resolve(spec)
    eps = trans.select("env", "episode").unique(maintain_order=True).sort(["env", "episode"])
    E = len(eps)
    T = int(trans["step"].max()) + 1
    cols = list(STEP_FIELDS) + [c for c in ("action", "lev_action") if c in trans.columns]
    grid = {c: np.zeros((E, T), np.float64) for c in cols}
    valid = np.zeros((E, T), bool)
    ei = (trans.select("env", "episode").join(eps.with_row_index("ei"), on=["env", "episode"], how="left",
                                              maintain_order="left")["ei"].to_numpy().astype(np.int64))
    st = trans["step"].to_numpy()
    for c in cols:
        grid[c][ei, st] = trans[c].cast(pl.Float64).to_numpy()
    valid[ei, st] = True
    state: dict = {}
    out_r = np.full((E, T), np.nan)
    comps: dict[str, np.ndarray] = {}
    for t in range(T):
        tr = {c: torch.from_numpy(grid[c][:, t].copy()) for c in cols}
        tr["reward_state"] = state
        ro = fn(tr, spec)
        v = torch.from_numpy(valid[:, t])
        # keep the previous state where the episode has no step t (ended earlier)
        state = {k: torch.where(v, s, state.get(k, s)) for k, s in ro.state.items()}
        out_r[:, t] = np.where(valid[:, t], ro.reward.double().numpy(), np.nan)
        for k, x in ro.components.items():
            comps.setdefault(k, np.full((E, T), np.nan))[:, t] = np.where(valid[:, t], x.double().numpy(), np.nan)
    res = {"env": trans["env"].to_numpy(), "episode": trans["episode"].to_numpy(), "step": st,
           "reward": out_r[ei, st]}
    for k, x in comps.items():
        res[f"rc_{k}"] = x[ei, st]
    df = pl.DataFrame(res)
    return df.with_columns(pl.lit(spec["name"]).alias("spec"), pl.lit(src_hash).alias("reward_source_sha256"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.recompute")
    ap.add_argument("--run", required=True)
    ap.add_argument("--spec", action="append", default=[], help="JSON reward spec or @file.json; repeatable")
    a = ap.parse_args(argv)
    run = Path(a.run)
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    trans = pl.read_parquet(run / "transitions.parquet").sort(["env", "episode", "step"])
    stored_spec = info["config"]["reward"]
    specs = [stored_spec] + [json.loads(Path(s[1:]).read_text(encoding="utf-8")) if s.startswith("@") else json.loads(s)
                             for s in a.spec]
    specs = [{k: v for k, v in s.items() if not k.startswith("_")} for s in specs]
    report = {"run": str(run), "stored_spec": stored_spec, "specs": []}
    frames = []
    for i, spec in enumerate(specs):
        df = recompute(trans, spec).sort(["env", "episode", "step"])
        frames.append(df.with_columns(pl.lit(i).alias("spec_idx")))
        per_ep = df.group_by("env", "episode").agg(pl.col("reward").sum().alias("return")).sort("env", "episode")
        entry = {"spec": spec, "reward_source_sha256": df["reward_source_sha256"][0],
                 "returns": {c: per_ep[c].to_list() for c in per_ep.columns}, "mean_return": float(per_ep["return"].mean())}
        if i == 0:
            d = np.abs(df["reward"].to_numpy() - trans["reward"].to_numpy())
            entry["max_abs_diff_vs_stored"] = float(d.max()) if len(d) else 0.0
            entry["reproduces_stored"] = bool(entry["max_abs_diff_vs_stored"] == 0.0)
        report["specs"].append(entry)
    if len(specs) > 1:
        r0, r1 = frames[0]["reward"].to_numpy(), frames[1]["reward"].to_numpy()
        report["step_corr_spec0_spec1"] = float(np.corrcoef(r0, r1)[0, 1]) if r0.std() and r1.std() else None
        report["steps_where_differs"] = int((r0 != r1).sum())
    atomic_write_parquet(pl.concat(frames, how="diagonal"), run / "recomputed_rewards.parquet")
    atomic_write_json(report, run / "recompute_report.json")
    print(json.dumps(report, indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
