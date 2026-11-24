"""The same trained policy under two execution calibrations (trained on central, evaluated also on adverse).

    python -m trilevel_v1.rl.execeval --runs <rollout central> <rollout adverse> --out <json>

Both rollouts use the same checkpoint, seeds (same episode starts) and fragment; every env is recorded. Paired per
episode: final equity, fees, fills, data limits, unverified depth and cancelled rest for missing depth data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json


def episode_table(run: Path) -> pl.DataFrame:
    t = pl.read_parquet(run / "transitions.parquet").sort("env", "episode", "step")
    return t.group_by("env", "episode").agg(
        pl.len().alias("steps"), pl.col("t_before").first().alias("t0"),
        pl.col("equity_before").first().alias("equity0"), pl.col("equity_after").last().alias("equity_end"),
        pl.col("fees").sum().alias("fees"), pl.col("funding").sum().alias("funding"),
        pl.col("act_fill_lots").filter(pl.col("act_fill_lots") > 0).len().alias("fill_steps"),
        pl.col("unverified_lots").sum().alias("unverified_lots"),
        pl.col("depth_missing_lots").sum().alias("depth_missing_lots"),
        pl.col("data_limited").sum().alias("data_limits"), pl.col("terminated").any().alias("terminated"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.execeval")
    ap.add_argument("--runs", nargs=2, required=True, help="rollout dirs: central, adverse")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    runs = [Path(x) for x in a.runs]
    info = [json.loads((r / "run.json").read_text(encoding="utf-8")) for r in runs]
    if info[0]["command"].split("--policy")[1].split()[0] != info[1]["command"].split("--policy")[1].split()[0]:
        raise ValueError("the two rollouts do not use the same policy")
    a0, a1 = (episode_table(r) for r in runs)
    j = a0.join(a1, on=["env", "episode"], suffix="_adv", validate="1:1")
    if not (j["t0"] == j["t0_adv"]).all():
        raise ValueError("episode starts differ: rollouts are not paired")
    d = (j["equity_end_adv"] - j["equity_end"]).to_numpy()
    rng = np.random.default_rng(37)
    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    res = {"runs": [str(r) for r in runs], "variants": [i["config"]["env"].get("exec_cal_source", {}).get("variant")
                                                        for i in info],
           "episodes": j.height,
           "mean_equity_end": {"central": float(j["equity_end"].mean()), "adverse": float(j["equity_end_adv"].mean())},
           "mean_diff_adverse_minus_central": float(d.mean()),
           "diff_ci95_bootstrap_episodes": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
           "share_episodes_adverse_lower": float((d < 0).mean()),
           "fees": {"central": float(j["fees"].sum()), "adverse": float(j["fees_adv"].sum())},
           "fill_steps": {"central": int(j["fill_steps"].sum()), "adverse": int(j["fill_steps_adv"].sum())},
           "unverified_lots": {"central": int(j["unverified_lots"].sum()), "adverse": int(j["unverified_lots_adv"].sum())},
           "depth_missing_lots": {"central": int(j["depth_missing_lots"].sum()),
                                  "adverse": int(j["depth_missing_lots_adv"].sum())},
           "data_limits": {"central": int(j["data_limits"].sum()), "adverse": int(j["data_limits_adv"].sum())},
           "totals": {"central": info[0].get("totals"), "adverse": info[1].get("totals")}}
    atomic_write_json(res, Path(a.out))
    print(json.dumps({k: res[k] for k in ("episodes", "mean_equity_end", "mean_diff_adverse_minus_central",
                                          "diff_ci95_bootstrap_episodes", "fees")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
