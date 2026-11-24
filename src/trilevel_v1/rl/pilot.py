"""RL pilot: the frozen trained policy evaluated outside its training period under three execution variants.

    python -m trilevel_v1.rl.pilot eval   --config configs/rl_env_pilot_v1.json --policy <policy.pt> --out <dir>
    python -m trilevel_v1.rl.pilot report --config configs/rl_env_pilot_v1.json --out <dir>

eval: for every evaluation fragment of the config's `pilot` block and every variant (central, adverse calibration;
simple spread + slippage IOC) one rollout of the same checkpoint with the same seeds (paired episode starts), every
env recorded, no engine traces. The policy input (t221 + own account) does not depend on the variant
(tests/test_rl_env.py::test_policy_input_does_not_depend_on_the_execution_variant); only execution differs.

report: per fragment x variant
  * PnL split (USD, summed over episodes and per episode): BTC move of the held position at the mark, execution
    price vs the mark at the fill (taker / maker), fees (taker / maker), funding, bad debt; the residual of
    equity change minus these parts is reported (engine identity, ~0);
  * orders above `large_order_usd` (requested notional at the limit), separately;
  * fills that depend on the unverified queue model (maker fills of resting orders: L2 + fills, no L4) and on
    unverified replay depth beyond the calibrated best, separately;
  * reversals under the assumed margin rule (new side vs free balance before the close; sizing pos + free x lev);
  * paired differences of final equity vs central (bootstrap over episodes).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_parquet

MARGIN = 4  # engine reject::MARGIN
NS = 10**9


def episode_table(run: Path) -> pl.DataFrame:
    t = pl.read_parquet(run / "transitions.parquet")
    taker_exec = pl.col("exec_vs_mark") - pl.col("exec_vs_mark_maker")
    return t.group_by("env", "episode").agg(
        pl.len().alias("steps"), pl.col("t_before").min().alias("t0"),
        pl.col("equity_before").sort_by("step").first().alias("equity0"),
        pl.col("equity_after").sort_by("step").last().alias("equity_end"),
        pl.col("pnl_move").sum().alias("move"), pl.col("exec_vs_mark").sum().alias("exec"),
        taker_exec.sum().alias("exec_taker"), pl.col("exec_vs_mark_maker").sum().alias("exec_maker"),
        pl.col("fees").sum().alias("fees"), pl.col("fees_maker").sum().alias("fees_maker"),
        pl.col("funding").sum().alias("funding"), pl.col("bad_debt").sum().alias("bad_debt"),
        pl.col("terminated").any().alias("terminated"), pl.col("liquidated").sum().alias("liquidations"),
    ).with_columns((pl.col("equity_end") - pl.col("equity0")).alias("pnl")).with_columns(
        (pl.col("pnl") - (pl.col("move") + pl.col("exec") - pl.col("fees") + pl.col("funding")
                          + pl.col("bad_debt"))).alias("residual")).sort("env", "episode")


def _sum(df: pl.DataFrame, exprs: dict) -> dict:
    if df.height == 0:
        return {k: 0.0 for k in exprs} | {"steps": 0}
    r = df.select(pl.len().alias("steps"), **exprs).to_dict(as_series=False)
    return {k: (v[0] if v[0] is None else float(v[0])) for k, v in r.items()} | {"steps": int(r["steps"][0])}


OPS = ["noop", "cancel_all", "close", "gtc", "alo", "ioc"]


def action_mix(t: pl.DataFrame, catalog: dict, leverages: list[int]) -> dict:
    """Share of decisions per order type and per target leverage."""
    op = np.asarray(catalog["op"])[t["action"].to_numpy()]
    lev = np.asarray(leverages)[t["lev_action"].to_numpy()]
    n = len(op)
    return {"op": {OPS[k]: float((op == k).sum() / n) for k in range(len(OPS))},
            "leverage": {str(int(l)): float((lev == l).sum() / n) for l in leverages}}


def run_summary(run: Path, large_usd: float, maker_rate: float, catalog: dict | None = None,
                leverages: list[int] | None = None) -> dict:
    t = pl.read_parquet(run / "transitions.parquet")
    ep = episode_table(run)
    n = ep.height
    split = {k: float(ep[k].sum()) for k in ("pnl", "move", "exec", "exec_taker", "exec_maker", "fees",
                                              "fees_maker", "funding", "bad_debt", "residual")}
    split["fees_taker"] = split["fees"] - split["fees_maker"]
    taker_exec = pl.col("exec_vs_mark") - pl.col("exec_vs_mark_maker")
    taker_fees = pl.col("fees") - pl.col("fees_maker")
    order = pl.col("act_req_lots") > 0
    common = {"fill_steps": (pl.col("act_fill_lots") > 0).sum(), "fill_btc": pl.col("act_fill_lots").sum() / 1e5,
              "fill_notional_usd": pl.col("act_fill_notional").sum(), "exec_taker_usd": taker_exec.sum(),
              "fees_taker_usd": taker_fees.sum(), "req_notional_usd": pl.col("act_req_notional").sum(),
              "unverified_depth_btc": pl.col("unverified_lots").sum() / 1e5,
              "depth_missing_btc": pl.col("depth_missing_lots").sum() / 1e5,
              "data_limited_steps": pl.col("data_limited").sum(), "margin_rejects": (pl.col("last_reject") == MARGIN).sum()}
    orders = _sum(t.filter(order), common)
    large = _sum(t.filter(order & (pl.col("act_req_notional") > large_usd)), common)
    small = _sum(t.filter(order & (pl.col("act_req_notional") <= large_usd)), common)
    rev = _sum(t.filter(pl.col("act_reversal")), common)
    maker = _sum(t.filter(pl.col("n_maker_fills") > 0), {
        "maker_fills": pl.col("n_maker_fills").sum(), "exec_maker_usd": pl.col("exec_vs_mark_maker").sum(),
        "fees_maker_usd": pl.col("fees_maker").sum(),
        "maker_notional_usd": pl.col("fees_maker").sum() / maker_rate})
    maker["share_of_turnover"] = maker["maker_notional_usd"] / max(float(t["turnover"].sum()), 1e-12)
    pnl = ep["pnl"].to_numpy()
    return {"run": str(run), "episodes": n, "decisions": t.height,
            "mean_equity_end": float(ep["equity_end"].mean()), "mean_pnl": float(pnl.mean()),
            "median_pnl": float(np.median(pnl)), "share_episodes_positive": float((pnl > 0).mean()),
            "terminated_episodes": int(ep["terminated"].sum()), "liquidations": int(ep["liquidations"].sum()),
            "pnl_split_total": split, "pnl_split_per_episode": {k: v / n for k, v in split.items()},
            "max_abs_residual_episode": float(ep["residual"].abs().max()),
            "orders": orders, "orders_le_large": small, "orders_gt_large": large, "reversals": rev,
            "maker_unverified_queue": maker, "turnover_usd": float(t["turnover"].sum()),
            "action_mix": action_mix(t, catalog, leverages) if catalog is not None else None}


def boot_ci(d: np.ndarray, n: int = 2000, seed: int = 37) -> list[float]:
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def paired(runs: dict[str, Path]) -> dict:
    tabs = {v: episode_table(r).select("env", "episode", "t0", "pnl", "move", "exec", "fees", "funding")
            for v, r in runs.items()}
    out = {}
    base = tabs["central"]
    for v, tb in tabs.items():
        if v == "central":
            continue
        j = base.join(tb, on=["env", "episode"], suffix="_v", validate="1:1")
        if not (j["t0"] == j["t0_v"]).all():
            raise ValueError(f"{v}: episode starts differ from central (not paired)")
        d = (j["pnl_v"] - j["pnl"]).to_numpy()
        out[f"{v}_minus_central"] = {
            "episodes": j.height, "mean_pnl_diff": float(d.mean()), "ci95": boot_ci(d),
            "share_episodes_lower": float((d < 0).mean()),
            "parts_mean_diff": {k: float((j[f"{k}_v"] - j[k]).mean()) for k in ("move", "exec", "fees", "funding")}}
    return out


def cmd_eval(a) -> int:
    from . import rollout
    from .train import load_policy
    pc = json.loads(Path(a.config).read_text(encoding="utf-8"))
    ev = pc["pilot"]["eval"]
    pol = load_policy(a.policy)
    out = Path(a.out)
    for fr in pc["pilot"]["eval_fragments"]:
        for v in pc["pilot"]["eval_variants"]:
            d = out / f"{fr['name']}__{v}"
            if (d / "run.json").exists() and not a.force:
                print("exists", d)
                continue
            info = rollout.run(a.config, fr["name"], ev["batch"], ev["threads"], ev["seed"], ev["episodes_per_env"],
                               list(range(ev["batch"])), pol, d, " ".join(sys.argv) + f" --policy {a.policy}",
                               None, v, [])
            print(d, info["n_transitions"])
    return 0


def md_table(rows: list[dict], cols: list[str]) -> str:
    def f(x):
        if isinstance(x, float):
            return f"{x:,.4f}" if abs(x) < 10 else f"{x:,.2f}"
        return str(x)
    head = "| " + " | ".join(cols) + " |\n| " + " | ".join("---" if i == 0 else "---:" for i in range(len(cols))) + " |\n"
    return head + "".join("| " + " | ".join(f(r.get(c, "")) for c in cols) + " |\n" for r in rows)


def cmd_report(a) -> int:
    pc = json.loads(Path(a.config).read_text(encoding="utf-8"))
    out = Path(a.out)
    large = float(pc["pilot"]["large_order_usd"])
    res = {"config": a.config, "large_order_usd": large, "fragments": {}}
    from . import data as rldata
    from . import env as E
    import hlsim
    cfg = E.load_config(a.config)
    for fr in pc["pilot"]["eval_fragments"]:
        _, meta = rldata.load_fragment(fr["name"])
        core = hlsim.HlEnv(E.make_market(fr["name"])[0], cfg["env"], 1, 1, [])
        cat, levs = core.catalog(), list(core.leverages)
        runs = {v: out / f"{fr['name']}__{v}" for v in pc["pilot"]["eval_variants"]}
        res["fragments"][fr["name"]] = {
            "role": fr["role"], "range": [fr["start"], fr["end"]],
            "variants": {v: run_summary(r, large, float(meta["maker_rate"]), cat, levs) for v, r in runs.items()},
            "paired": paired(runs)}
        eps = pl.concat([episode_table(r).with_columns(pl.lit(v).alias("variant"), pl.lit(fr["name"]).alias("fragment"))
                         for v, r in runs.items()])
        atomic_write_parquet(eps, out / f"episodes_{fr['name']}.parquet")
    atomic_write_json(res, out / "pilot_report.json")
    lines = []
    for fn, f in res["fragments"].items():
        rows, big, mk, rv, mix = [], [], [], [], []
        for v, s in f["variants"].items():
            p = s["pnl_split_per_episode"]
            rows.append({"variant": v, "episodes": s["episodes"], "PnL / ep.": s["mean_pnl"], "BTC move": p["move"],
                         "exec vs mark": p["exec"], "fees": -p["fees"], "funding": p["funding"],
                         "bad debt": p["bad_debt"], "residual": p["residual"]})
            for name, g in (("<= large", s["orders_le_large"]), ("> large", s["orders_gt_large"])):
                big.append({"variant": v, "orders": name, "steps": g["steps"], "fill steps": int(g["fill_steps"]),
                            "fill USD": g["fill_notional_usd"], "taker exec USD": g["exec_taker_usd"],
                            "taker fees USD": g["fees_taker_usd"], "unverified depth BTC": g["unverified_depth_btc"],
                            "missing depth BTC": g["depth_missing_btc"]})
            m = s["maker_unverified_queue"]
            mk.append({"variant": v, "maker fills": int(m.get("maker_fills") or 0), "maker USD": m["maker_notional_usd"],
                       "share of turnover": m["share_of_turnover"], "maker exec USD": m["exec_maker_usd"],
                       "maker fees USD": m["fees_maker_usd"]})
            mix.append({"variant": v, **{k: x for k, x in s["action_mix"]["op"].items()},
                        **{f"lev {k}": x for k, x in s["action_mix"]["leverage"].items()}})
            r = s["reversals"]
            rv.append({"variant": v, "reversal orders": r["steps"], "filled": int(r["fill_steps"]),
                       "MARGIN rejects": int(r["margin_rejects"]), "fill USD": r["fill_notional_usd"],
                       "taker exec USD": r["exec_taker_usd"], "taker fees USD": r["fees_taker_usd"]})
        lines += [f"### {fn} ({f['role']})", "", md_table(rows, list(rows[0])), "", md_table(big, list(big[0])), "",
                  md_table(mk, list(mk[0])), "", md_table(rv, list(rv[0])), "", md_table(mix, list(mix[0])), ""]
        pr = [{"comparison": k, "mean PnL diff": d["mean_pnl_diff"], "ci95 lo": d["ci95"][0], "ci95 hi": d["ci95"][1],
               "exec diff": d["parts_mean_diff"]["exec"], "fees diff": d["parts_mean_diff"]["fees"],
               "move diff": d["parts_mean_diff"]["move"]} for k, d in f["paired"].items()]
        lines += [md_table(pr, list(pr[0])), ""]
    (out / "pilot_tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


def cmd_half_spread(a) -> int:
    """Median half spread (bps) of the Tardis BBO calibration days at minute + 300 ms (exec_simple.half_spread_bps)."""
    import datetime as dt
    from . import execmodel as X
    days = json.loads(Path("configs/rl_exec_model_v1.json").read_text(encoding="utf-8"))["bbo_days"]["calibration"]
    per, allv = {}, []
    for d in days:
        day = dt.date.fromisoformat(d)
        s = X.bbo_at(X.load_bbo(day), int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc)
                                          .timestamp() * NS) + np.arange(1440, dtype=np.int64) * 60 * NS + 300_000_000)
        ok = s["ok"]
        hs = (s["ap"][ok] - s["bp"][ok]) / (s["ap"][ok] + s["bp"][ok]) * 1e4
        per[d] = {"n": int(ok.sum()), "median_half_spread_bps": float(np.median(hs))}
        allv.append(hs)
    v = np.concatenate(allv)
    res = {"days": per, "n": int(v.size), "median": float(np.median(v)), "mean": float(v.mean()),
           "p90": float(np.percentile(v, 90))}
    atomic_write_json(res, Path(a.out))
    print(json.dumps(res, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.pilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--config", required=True)
    e.add_argument("--policy", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--force", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--config", required=True)
    r.add_argument("--out", required=True)
    h = sub.add_parser("half-spread")
    h.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"eval": cmd_eval, "report": cmd_report, "half-spread": cmd_half_spread}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
