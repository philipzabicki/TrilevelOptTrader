"""Diagnostics of the stored condition-B evaluation of the DeltaE policies of the hand-made reward pilot
(rl_handmade_reward_pilot_v1, commit c87154a). Development only; nothing is trained, no stored artefact is changed.

    python -m trilevel_v1.rl.b_diag run [--only feb_s37]    # trace + paired branches per (month, seed)
    python -m trilevel_v1.rl.b_diag report                  # tables (json + markdown fragments)

Per (month, seed):
1. Trace pass: the stored DeltaE checkpoint 98 drives one account per evaluation segment exactly as
   handmade_reward.eval_segment (deterministic actor, continuous account from 100 USDC, central execution,
   data_limit_continue, mtm_v2 end). The pilot's evaluation stored no per-minute records, so the evaluation is
   recomputed; its block score, PnL, fees, turnover and every segment are compared bit for bit with the stored
   evaluation (eval/<month>_s<seed>.json, slot delta_usd).
2. Branch pass: the recorded action sequence is replayed in slot 0 of a larger engine batch (checked bit for bit
   against the trace pass). Before every decision whose order element was executed (fill > 0) the account of slot 0
   is copied (hlsim.HlEnv.copy_env) into two free slots: slot A executes the actor's decision, slot B a KEEP
   (no order, current leverage, SL / TP elements keep). Afterwards both slots KEEP for the rest of the horizon (the
   actor's later decisions are frozen), so existing SL / TP triggers, funding, liquidation and the execution rules
   work as in the engine. Values recorded after 15 and 60 decision steps (the decision minute included).
   Slot A's decision step is checked bit for bit against slot 0.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np

from . import data as rldata
from . import hpo_data as HD
from . import hpo_run as R
from . import handmade_reward as HR
from . import meta_reward_v2 as MR

OUT = rldata.RL_ROOT / "runs" / "b_eval_diag_v1"
SZ = MR.SZ_SCALE
HORIZONS = (15, 60)
PAIRS = [(b, s) for b in ("feb", "apr", "may", "jun") for s in (37, 38)]
REC = ("t_before", "equity_before", "equity_after", "pos_before", "pos_after", "pos_act_before", "pos_act_after",
       "mark_before", "mark_after", "fees", "fees_tpsl", "fees_liq", "funding", "turnover", "turnover_tpsl",
       "turnover_liq", "act_req_lots", "act_fill_lots", "act_fill_notional", "act_req_notional", "act_status",
       "act_reason", "act_reversal", "sl_n", "tp_n", "sl_fill_notional", "tp_fill_notional", "sl_fill_lots",
       "tp_fill_lots", "lev_after", "lev_changed", "lev_reject", "sl_set", "sl_cancel", "tp_set", "tp_cancel",
       "sl_active", "tp_active", "exec_vs_mark", "pnl_move", "liquidated", "bad_debt", "terminated", "truncated",
       "data_limited", "data_limit_reason", "data_limit_lots", "depth_missing_lots", "n_rejects", "last_reject")
TYPES = ("open", "increase", "reduce", "close", "reversal")


def classify(pb: np.ndarray, pa: np.ndarray) -> np.ndarray:
    """Effect of the executed order element on the position (lots just before / after it)."""
    t = np.full(pb.shape, "", dtype=object)
    same = np.sign(pb) == np.sign(pa)
    t[(pb == 0) & (pa != 0)] = "open"
    t[(pb != 0) & (pa == 0)] = "close"
    t[(pb != 0) & (pa != 0) & same & (np.abs(pa) > np.abs(pb))] = "increase"
    t[(pb != 0) & (pa != 0) & same & (np.abs(pa) < np.abs(pb))] = "reduce"
    t[(pb != 0) & (pa != 0) & ~same] = "reversal"
    return t


def _env(seg):
    import hlsim
    from . import env as E
    from . import hpo_eval as EV
    c = MR.transfer_cfg()
    env_cfg = EV.segment_env_cfg(c, seg, "central")
    market, _ = E.make_market(seg["name"])
    return c, env_cfg, market, hlsim


def trace_segment(seg: dict, actor, fs, threads: int, device) -> tuple[dict, np.ndarray]:
    """handmade_reward.eval_segment for one actor, recording every step field and the action."""
    import torch
    from torchrl.envs.utils import ExplorationType, set_exploration_type
    from .hpo_train import Obs
    c, env_cfg, market, hlsim = _env(seg)
    core = hlsim.HlEnv(market, env_cfg, 1, threads)
    obs = Obs(env_cfg, fs, device)
    out = core.reset_at([MR.ns(seg["start"])])
    n = int(round(env_cfg["episode_len_ms"] / env_cfg["decision_interval_ms"]))
    F = tuple(dict.fromkeys(MR._fields() + REC))
    rec = {k: np.zeros((1, n), np.float64) for k in F}
    acts = np.zeros((n, 4), np.int64)
    with torch.no_grad():
        for k in range(n):
            td = obs.td(out)
            with set_exploration_type(ExplorationType.DETERMINISTIC):
                acts[k] = actor(td[0:1].clone(False))["action"].cpu().numpy()[0]
            out = core.step(np.ascontiguousarray(acts[k:k + 1]))
            for f in F:
                rec[f][:, k] = np.asarray(out[f], np.float64)
            if (np.asarray(out["terminated"]) | np.asarray(out["truncated"])).all():
                rec = {f: v[:, :k + 1] for f, v in rec.items()}
                acts = acts[:k + 1]
                break
    return rec, acts


def branch_segment(seg: dict, rec: dict, acts: np.ndarray, threads: int) -> tuple[list[dict], dict]:
    c, env_cfg, market, hlsim = _env(seg)
    levs = list(env_cfg["leverages"])
    n = acts.shape[0]
    fill = rec["act_fill_lots"][0] != 0
    ev = np.flatnonzero(fill)
    H = max(HORIZONS)
    # pool size from the largest number of overlapping branches
    conc = max([int(((ev >= k - H + 1) & (ev <= k)).sum()) for k in ev] or [0])
    B = 1 + 2 * conc
    core = hlsim.HlEnv(market, env_cfg, B, threads)
    out = core.reset_at([MR.ns(seg["start"])] * B)
    free = list(range(1, B))
    live = []          # dicts: event, slot_a, slot_b, k0, acc
    done_ev = []
    main_check = {f: [] for f in ("equity_after", "fees", "turnover", "pos_after")}
    a_check_bad = 0
    lev_now = np.asarray(out["lev"])
    for k in range(n):
        if fill[k]:
            a, b = free.pop(0), free.pop(0)
            core.copy_env(0, a)
            core.copy_env(0, b)
            lev_now[a] = lev_now[b] = lev_now[0]
            live.append({"k0": k, "a": a, "b": b,
                         "acc": {s: {"eq": None, "fees": 0.0, "funding": 0.0, "turnover": 0.0, "sl": 0, "tp": 0,
                                     "liq": 0, "term": False} for s in "ab"}, "res": {}})
        A = np.zeros((B, 4), np.int64)
        A[:, 1] = [levs.index(int(x)) if int(x) in levs else 0 for x in lev_now]           # KEEP: no order, current leverage, SL/TP keep
        A[0] = acts[k]
        for br in live:
            if br["k0"] == k:
                A[br["a"]] = acts[k]
        out = core.step(np.ascontiguousarray(A))
        lev_now = np.asarray(out["lev_after"]).copy()
        for f in main_check:
            main_check[f].append(float(np.asarray(out[f])[0]))
        keep = []
        for br in live:
            if br["k0"] == k:
                for f in REC:
                    if f in ("t_before",):
                        continue
                    if np.asarray(out[f], np.float64)[br["a"]] != rec[f][0, k]:
                        a_check_bad += 1
                        break
            for s in "ab":
                i = br[s]
                x = br["acc"][s]
                if x["term"]:
                    continue
                x["eq"] = float(out["equity_after"][i])
                x["fees"] += float(out["fees"][i])
                x["funding"] += float(out["funding"][i])
                x["turnover"] += float(out["turnover"][i])
                x["sl"] += int(out["sl_n"][i])
                x["tp"] += int(out["tp_n"][i])
                x["liq"] += int(out["liquidated"][i])
                x["term"] = bool(out["terminated"][i])
            h = k - br["k0"] + 1
            if h in HORIZONS:
                br["res"][h] = {s: dict(br["acc"][s]) for s in "ab"}
            end = h >= H or k == n - 1
            if end:
                done_ev.append(br)
                free.extend([br["a"], br["b"]])
                free.sort()
            else:
                keep.append(br)
        live = keep
        if bool(np.asarray(out["terminated"])[0]):
            break
    mc = {f: bool(np.array_equal(np.array(v), rec[f][0, :len(v)])) for f, v in main_check.items()}
    rows = []
    for br in done_ev:
        k0 = br["k0"]
        r = {"step": k0, "eq0": float(rec["equity_before"][0, k0])}
        for h in HORIZONS:
            v = br["res"].get(h)
            r[f"complete_{h}"] = v is not None
            for s, nm in (("a", "act"), ("b", "keep")):
                for q in ("eq", "fees", "funding", "turnover", "sl", "tp", "liq", "term"):
                    r[f"{nm}_{q}_{h}"] = (v[s][q] if v is not None else None)
        rows.append(r)
    checks = {"main_replay_equal": mc, "branch_a_decision_step_mismatches": a_check_bad, "pool_slots": B,
              "max_concurrent_branches": conc, "events": int(len(ev))}
    return rows, checks


def run_pair(block: str, seed: int, log=print) -> dict:
    import polars as pl
    from hlhist.io import atomic_write_parquet
    from . import hpo_models as HM
    from .hpo_train import load_eval_actor
    HR.activate()
    dst = OUT / "pairs" / f"{block}_s{seed}"
    if (dst / "summary.json").exists():
        return R._j(dst / "summary.json")
    c = MR.transfer_cfg()
    fs, X = R.block_table(c, block)
    fw = HM.FeatureWindow(X)
    cd = HR.control_dir(block, seed)
    ck = cd / R._j(cd / "run.json")["checkpoints"]["98"]["path"]
    actor = load_eval_actor(ck, fw, R.device())[0]
    stored = R._j(HR.STUDY / "eval" / f"{block}_s{seed}.json")[HR.CONTROL]
    env = HD.env_config(c, "central")["env"]
    segs, dec, br_rows, checks = [], [], [], []
    t0 = time.perf_counter()
    for seg in HD.segments(c, block):
        rec, acts = trace_segment(seg, actor, fs, R.threads(), R.device())
        _, env_cfg, _, _ = _env(seg)
        s = MR._summ({k: v for k, v in rec.items() if k in MR._fields()}, env_cfg, seg)[0]
        n = acts.shape[0]
        term = rec["terminated"][0].astype(bool)
        s["active_minutes"] = int(term.argmax()) + 1 if term.any() else n
        s["segment_minutes"] = int(round(env_cfg["episode_len_ms"] / env_cfg["decision_interval_ms"]))
        s["exhausted_at_utc"] = None
        segs.append(s)
        d = {f: rec[f][0] for f in REC}
        d.update({"segment": [seg["name"]] * n, "step": np.arange(n), "a_order": acts[:, 0], "a_lev": acts[:, 1],
                  "a_sl": acts[:, 2], "a_tp": acts[:, 3]})
        dec.append(pl.DataFrame(d))
        rows, chk = branch_segment(seg, rec, acts, R.threads())
        for r in rows:
            r["segment"] = seg["name"]
        br_rows += rows
        checks.append({"segment": seg["name"], **chk})
        log(json.dumps({"pair": f"{block}_s{seed}", "segment": seg["name"], **chk}))
    res = HR.block_result(segs, env)
    repro = {"score_equal": res["score"] == stored["score"], "pnl_equal": res["pnl_usd"] == stored["pnl_usd"],
             "fees_equal": res["fees_usd"] == stored["fees_usd"], "turnover_equal": res["turnover_usd"] == stored["turnover_usd"],
             "segments_equal": all(a[k] == b[k] for a, b in zip(segs, stored["segments"])
                                   for k in ("pnl_usd", "fees_usd", "turnover_usd", "funding_usd", "max_drawdown",
                                             "sl_exits", "tp_exits", "position_changes")),
             "score": res["score"], "stored_score": stored["score"], "pnl_usd": res["pnl_usd"],
             "stored_pnl_usd": stored["pnl_usd"]}
    D = pl.concat(dec).with_columns(pl.lit(block).alias("block"), pl.lit(seed).alias("seed"),
                                     pl.from_epoch(pl.col("t_before").cast(pl.Int64), time_unit="ns")
                                     .dt.replace_time_zone("UTC").alias("time_utc"))
    Bt = pl.DataFrame(br_rows, infer_schema_length=None).with_columns(pl.lit(block).alias("block"),
                                                                     pl.lit(seed).alias("seed"))
    dst.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(D, dst / "decisions.parquet")
    atomic_write_parquet(Bt, dst / "branches.parquet")
    summ = {"block": block, "seed": seed, "checkpoint": str(ck).replace("\\", "/"), "checkpoint_sha256": R._sha_file(ck),
            "reproduction": repro, "branch_checks": checks, "elapsed_s": round(time.perf_counter() - t0, 1),
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "git": HR._git()}
    R._jw(summ, dst / "summary.json")
    log(json.dumps({"pair": f"{block}_s{seed}", "repro": repro, "s": summ["elapsed_s"]}))
    return summ


# ------------------------------------------------------------------------------------------------ report
REPORT = Path("reports/rl_b_eval_diag_v1")
LABEL = {"open": "otwarcie", "increase": "zwiększenie", "reduce": "redukcja", "close": "zamknięcie",
         "reversal": "rewers", "sl": "SL", "tp": "TP", "liq": "likwidacja"}


def _pair(b: str, s: int) -> str:
    return f"{b}_s{s}"


def load_all():
    import polars as pl
    D = pl.concat([pl.read_parquet(OUT / "pairs" / _pair(b, s) / "decisions.parquet") for b, s in PAIRS])
    Bt = pl.concat([pl.read_parquet(OUT / "pairs" / _pair(b, s) / "branches.parquet") for b, s in PAIRS],
                   how="diagonal_relaxed")
    return D, Bt


def enrich(D):
    import polars as pl
    t = classify(D["pos_act_before"].to_numpy(), D["pos_act_after"].to_numpy())
    t[D["act_fill_lots"].to_numpy() == 0] = ""
    c = MR.transfer_cfg()
    levs = HD.env_config(c, "central")["env"]["leverages"]
    return D.with_columns(
        pl.Series("dtype", t.astype(str)),
        pl.concat_str([pl.col("block"), pl.lit("_s"), pl.col("seed").cast(pl.Utf8)]).alias("pair"),
        pl.col("time_utc").dt.date().alias("day"),
        (pl.col("pos_after") / SZ * pl.col("mark_after")).abs().alias("notional_abs"),
        ((pl.col("pos_after") / SZ * pl.col("mark_after")).abs() / pl.col("equity_after").clip(1e-9)).alias("expo"),
        (pl.col("fees") - pl.col("fees_tpsl") - pl.col("fees_liq")).alias("fees_order"),
        (pl.col("turnover") - pl.col("turnover_tpsl") - pl.col("turnover_liq")).alias("turnover_order"),
        (pl.col("equity_after") - pl.col("equity_before")).alias("pnl_net"),
        pl.col("a_lev").replace_strict(list(range(len(levs))), levs).alias("lev_req"),
    )


def executions(D):
    """One row per execution: order fills (by effect), SL fills, TP fills, liquidations."""
    import polars as pl
    base = ["pair", "block", "seed", "segment", "step", "time_utc", "lev_after", "mark_after"]
    o = D.filter(pl.col("dtype") != "").select(
        *base, pl.col("dtype").alias("kind"), pl.col("a_order"), pl.col("pos_act_before").alias("pos_before_lots"),
        pl.col("pos_act_after").alias("pos_after_lots"), pl.col("act_fill_lots").abs().alias("lots"),
        pl.col("act_fill_notional").alias("notional_usd"), pl.col("fees_order").alias("fee_usd"))
    # reversal: one event, its notional split over the closing and the opening leg by lots (one IOC, counted once)
    o = o.with_columns(
        pl.when(pl.col("kind") == "reversal").then(pl.col("pos_before_lots").abs() / pl.col("lots")).otherwise(None)
        .alias("close_leg_share"))
    sl = D.filter(pl.col("sl_n") > 0).select(*base, pl.lit("sl").alias("kind"), pl.lit(None, pl.Int64).alias("a_order"),
                                             pl.col("pos_before").alias("pos_before_lots"),
                                             pl.col("pos_after").alias("pos_after_lots"),
                                             pl.col("sl_fill_lots").abs().alias("lots"),
                                             pl.col("sl_fill_notional").alias("notional_usd"),
                                             (pl.col("fees_tpsl") * pl.col("sl_fill_notional") /
                                              pl.col("turnover_tpsl").clip(1e-12)).alias("fee_usd"),
                                             pl.lit(None, pl.Float64).alias("close_leg_share"))
    tp = D.filter(pl.col("tp_n") > 0).select(*base, pl.lit("tp").alias("kind"), pl.lit(None, pl.Int64).alias("a_order"),
                                             pl.col("pos_before").alias("pos_before_lots"),
                                             pl.col("pos_after").alias("pos_after_lots"),
                                             pl.col("tp_fill_lots").abs().alias("lots"),
                                             pl.col("tp_fill_notional").alias("notional_usd"),
                                             (pl.col("fees_tpsl") * pl.col("tp_fill_notional") /
                                              pl.col("turnover_tpsl").clip(1e-12)).alias("fee_usd"),
                                             pl.lit(None, pl.Float64).alias("close_leg_share"))
    lq = D.filter(pl.col("liquidated") > 0).select(*base, pl.lit("liq").alias("kind"), pl.lit(None, pl.Int64).alias("a_order"),
                                                   pl.col("pos_before").alias("pos_before_lots"),
                                                   pl.col("pos_after").alias("pos_after_lots"),
                                                   pl.lit(None, pl.Float64).alias("lots"),
                                                   pl.col("turnover_liq").alias("notional_usd"),
                                                   pl.col("fees_liq").alias("fee_usd"),
                                                   pl.lit(None, pl.Float64).alias("close_leg_share"))
    return pl.concat([o, sl, tp, lq], how="diagonal_relaxed").sort("pair", "segment", "step", "kind")


def daily(D):
    import polars as pl
    g = D.sort("pair", "segment", "step").with_columns(
        pl.col("equity_after").cum_max().over("pair", "day").alias("_pk"),
        pl.col("equity_before").first().over("pair", "day").alias("_e0"))
    g = g.with_columns((1 - pl.col("equity_after") / pl.max_horizontal("_pk", "_e0")).alias("_dd"))
    return g.group_by("pair", "block", "seed", "day").agg(
        pl.col("pnl_net").sum().alias("pnl_net"), pl.col("fees").sum().alias("fees"),
        pl.col("funding").sum().alias("funding"), pl.col("turnover").sum().alias("turnover"),
        pl.col("expo").mean().alias("expo_mean"), pl.col("expo").max().alias("expo_max"),
        pl.col("_dd").max().alias("dd_max"), (pl.col("dtype") != "").sum().alias("order_fills"),
        (pl.col("sl_n") + pl.col("tp_n")).sum().alias("tpsl_fills"),
        pl.col("equity_after").last().alias("equity_end"),
    ).with_columns((pl.col("pnl_net") + pl.col("fees")).alias("pnl_before_fees")).sort("pair", "day")


def concentration(dd):
    import polars as pl
    rows = []
    for (p,), g in dd.group_by("pair", maintain_order=True):
        g = g.sort("turnover", descending=True)
        T, F, N, P = (g[c].sum() for c in ("turnover", "fees", "pnl_net", "pnl_before_fees"))
        loss = -g.filter(pl.col("pnl_net") < 0)["pnl_net"].sum()
        r = {"pair": p, "days": g.height, "turnover": T, "fees": F, "pnl_net": N, "pnl_before_fees": P, "loss_days_sum": loss}
        for k in (1, 3, 5):
            h = g.head(k)
            r[f"top{k}_turnover_share"] = h["turnover"].sum() / T if T else None
            r[f"top{k}_fees_share"] = h["fees"].sum() / F if F else None
            r[f"top{k}_pnl_net"] = h["pnl_net"].sum()
            r[f"top{k}_pnl_before_fees"] = h["pnl_before_fees"].sum()
            r[f"top{k}_loss_share"] = (-h.filter(pl.col("pnl_net") < 0)["pnl_net"].sum() / loss) if loss else None
        rows.append(r)
    return pl.DataFrame(rows)


def turnover_split(E, D):
    import polars as pl
    t = E.group_by("pair", "kind").agg(pl.len().alias("n"), pl.col("notional_usd").sum().alias("turnover"),
                                       pl.col("fee_usd").sum().alias("fees"))
    tot = D.group_by("pair").agg(pl.col("turnover").sum().alias("turnover_total"), pl.col("fees").sum().alias("fees_total"))
    return t.join(tot, on="pair").with_columns((pl.col("turnover") / pl.col("turnover_total")).alias("share"))


def branch_table(Bt, D):
    import polars as pl
    k = D.select("pair", "segment", "step", "dtype", "lev_after", "act_fill_notional")
    b = Bt.with_columns(pl.concat_str([pl.col("block"), pl.lit("_s"), pl.col("seed").cast(pl.Utf8)]).alias("pair"))
    b = b.join(k, on=["pair", "segment", "step"], how="left")
    for h in HORIZONS:
        b = b.with_columns((pl.col(f"act_eq_{h}") - pl.col(f"keep_eq_{h}")).alias(f"d_net_{h}"),
                           (pl.col(f"act_eq_{h}") - pl.col(f"keep_eq_{h}") + pl.col(f"act_fees_{h}") -
                            pl.col(f"keep_fees_{h}")).alias(f"d_bf_{h}"),
                           (pl.col(f"act_fees_{h}") - pl.col(f"keep_fees_{h}")).alias(f"d_fees_{h}"),
                           (pl.col(f"act_funding_{h}") - pl.col(f"keep_funding_{h}")).alias(f"d_funding_{h}"))
    return b


def branch_stats(b, by):
    import polars as pl
    aggs = [pl.len().alias("n")]
    for h in HORIZONS:
        ok = pl.col(f"complete_{h}")
        aggs += [ok.sum().alias(f"n_{h}"),
                 pl.col(f"d_bf_{h}").filter(ok).mean().alias(f"bf_mean_{h}"),
                 pl.col(f"d_bf_{h}").filter(ok).median().alias(f"bf_med_{h}"),
                 pl.col(f"d_net_{h}").filter(ok).mean().alias(f"net_mean_{h}"),
                 pl.col(f"d_net_{h}").filter(ok).median().alias(f"net_med_{h}"),
                 pl.col(f"d_fees_{h}").filter(ok).mean().alias(f"fees_mean_{h}"),
                 (pl.col(f"d_bf_{h}").filter(ok) > 0).mean().alias(f"bf_pos_share_{h}"),
                 pl.col(f"d_bf_{h}").filter(ok).sum().alias(f"bf_sum_{h}"),
                 pl.col(f"d_net_{h}").filter(ok).sum().alias(f"net_sum_{h}")]
    return b.group_by(by).agg(aggs).sort(by)


def round_trips(D):
    """Position episodes from flat to flat: opening decision, how it ended, duration, legs and turnover."""
    """A trip starts at the step that opens a position from flat (or at a sign flip) and ends at the step that
    leaves it flat; a reversal step belongs to the new trip and ends the old one ("reversal"). Trips still open at
    the segment end are "open_end"."""
    import polars as pl
    g = D.sort("pair", "segment", "step").with_columns(
        pl.col("pos_after").shift(1).over("pair", "segment").fill_null(0.0).alias("_prev"))
    g = g.with_columns((pl.col("_prev").sign() * pl.col("pos_after").sign() < 0).alias("_flip"))
    g = g.with_columns((((pl.col("_prev") == 0) & (pl.col("pos_after") != 0)) | pl.col("_flip")).alias("_start"),
                       pl.col("_flip").shift(-1).over("pair", "segment").fill_null(False).alias("_next_flip"))
    g = g.with_columns(pl.col("_start").cast(pl.Int64).cum_sum().over("pair", "segment").alias("_tid"))
    g = g.filter((pl.col("pos_after") != 0) | ((pl.col("_prev") != 0) & ~pl.col("_flip")))
    t = g.group_by("pair", "segment", "_tid").agg(
        pl.col("step").first().alias("start_step"), pl.col("step").last().alias("end_step"), pl.len().alias("minutes"),
        pl.col("pos_after").first().sign().cast(pl.Int8).alias("side"), pl.col("lev_after").first().alias("lev"),
        pl.col("turnover").sum(), pl.col("fees").sum(), pl.col("pnl_net").sum(),
        (pl.col("pnl_net") + pl.col("fees")).sum().alias("pnl_before_fees"), (pl.col("dtype") != "").sum().alias("order_fills"),
        pl.col("sl_n").last().alias("_sl"), pl.col("tp_n").last().alias("_tp"), pl.col("liquidated").last().alias("_liq"),
        pl.col("pos_after").last().alias("_pl"), pl.col("_next_flip").last().alias("_nf"))
    end = (pl.when(pl.col("_sl") > 0).then(pl.lit("sl")).when(pl.col("_tp") > 0).then(pl.lit("tp"))
           .when(pl.col("_liq") > 0).then(pl.lit("liq")).when(pl.col("_pl") == 0).then(pl.lit("close/reduce"))
           .when(pl.col("_nf")).then(pl.lit("reversal")).otherwise(pl.lit("open_end")))
    return t.with_columns(end.alias("end")).drop("_tid", "_sl", "_tp", "_liq", "_pl", "_nf").sort("pair", "segment", "start_step")


def md(df, cols: dict, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    head = "| " + " | ".join(cols.values()) + " |\n|" + "|".join("---" if i == 0 else "---:" for i in range(len(cols))) + "|\n"
    out = []
    data = df.select(list(cols)).to_dict(as_series=False)
    for j in range(df.height):
        cells = []
        for c in cols:
            v = data[c][j]
            f = fmt.get(c)
            if v is None:
                cells.append("–")
            elif f == "pct":
                cells.append(f"{100 * v:.1f}%")
            elif isinstance(f, int):
                cells.append(f"{v:,.{f}f}".replace(",", " "))
            elif isinstance(v, float):
                cells.append(f"{v:.3f}")
            else:
                cells.append(LABEL.get(v, str(v)) if isinstance(v, str) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return head + "\n".join(out) + "\n"


def report():
    import polars as pl
    from hlhist.io import atomic_write_parquet
    D, Bt = load_all()
    D = enrich(D)
    E = executions(D)
    dd = daily(D)
    con = concentration(dd)
    ts = turnover_split(E, D)
    b = branch_table(Bt, D)
    rt = round_trips(D)
    atomic_write_parquet(D, OUT / "decisions_all.parquet")
    atomic_write_parquet(E, OUT / "executions_all.parquet")
    atomic_write_parquet(b, OUT / "branches_all.parquet")
    atomic_write_parquet(dd, OUT / "daily_all.parquet")
    atomic_write_parquet(rt, OUT / "round_trips_all.parquet")
    summ = {p: R._j(OUT / "pairs" / p / "summary.json") for p in (_pair(*x) for x in PAIRS)}
    REPORT.mkdir(parents=True, exist_ok=True)
    order = [_pair(*x) for x in PAIRS]
    T = {}
    # reproduction
    T["repro"] = pl.DataFrame([{"pair": p, "score_pm": 1000 * s["reproduction"]["score"],
                                "stored_pm": 1000 * s["reproduction"]["stored_score"],
                                "pnl": s["reproduction"]["pnl_usd"], "stored_pnl": s["reproduction"]["stored_pnl_usd"],
                                "equal": all(s["reproduction"][k] for k in ("score_equal", "pnl_equal", "fees_equal",
                                                                             "turnover_equal", "segments_equal")),
                                "main_replay": all(all(c["main_replay_equal"].values()) for c in s["branch_checks"]),
                                "a_mismatch": sum(c["branch_a_decision_step_mismatches"] for c in s["branch_checks"]),
                                "events": sum(c["events"] for c in s["branch_checks"])} for p, s in summ.items()])
    # pair summary from daily
    ps = dd.group_by("pair").agg(pl.col("pnl_net").sum(), pl.col("pnl_before_fees").sum(), pl.col("fees").sum(),
                                 pl.col("funding").sum(), pl.col("turnover").sum(), pl.len().alias("days"),
                                 (pl.col("turnover") > 0).sum().alias("active_days"))
    blk = D.group_by("pair").agg(pl.col("expo").mean().alias("expo_mean"), pl.col("expo").max().alias("expo_max"))
    # block drawdown as in the pilot: per segment 1 - E / running max(100, E)
    ddb = (D.sort("pair", "segment", "step")
           .with_columns(pl.max_horizontal(pl.col("equity_after").cum_max().over("pair", "segment"), pl.lit(100.0)).alias("_pk"))
           .with_columns((1 - pl.col("equity_after") / pl.col("_pk")).alias("_dd"))
           .group_by("pair").agg(pl.col("_dd").max().alias("dd_block")))
    T["pairs"] = ps.join(blk, on="pair").join(ddb, on="pair").join(con.select("pair", "top1_turnover_share",
                                                                              "top3_turnover_share", "top3_fees_share",
                                                                              "top3_pnl_net", "top3_pnl_before_fees",
                                                                              "top3_loss_share", "loss_days_sum"), on="pair")
    T["pairs"] = T["pairs"].with_columns(pl.col("pair").replace_strict(order, list(range(len(order)))).alias("_o")).sort("_o")
    # turnover split wide
    kinds = ["open", "increase", "reduce", "close", "reversal", "sl", "tp", "liq"]
    w = []
    for p in order:
        r = {"pair": p}
        x = ts.filter(pl.col("pair") == p)
        tot = D.filter(pl.col("pair") == p)["turnover"].sum()
        r["total"] = tot
        s = 0.0
        for k in kinds:
            y = x.filter(pl.col("kind") == k)
            r[f"{k}_n"] = int(y["n"].sum()) if y.height else 0
            r[f"{k}_t"] = float(y["turnover"].sum()) if y.height else 0.0
            s += r[f"{k}_t"]
        r["check"] = s - tot
        w.append(r)
    T["split"] = pl.DataFrame(w)
    # feb s37 details
    f = D.filter((pl.col("pair") == "feb_s37") & (pl.col("dtype") != ""))
    T["feb_type_lev"] = (f.group_by("dtype", "lev_after").agg(pl.len().alias("n"), pl.col("act_fill_notional").sum().alias("turnover"),
                                                            pl.col("act_fill_notional").mean().alias("mean_notional"),
                                                            pl.col("fees_order").sum().alias("fees"))
                         .sort("turnover", descending=True))
    T["feb_size"] = (f.group_by("dtype", "a_order").agg(pl.len().alias("n"), pl.col("act_fill_notional").sum().alias("turnover"))
                     .sort("dtype", "a_order"))
    T["rt"] = (rt.group_by("pair", "end").agg(pl.len().alias("n"), pl.col("minutes").median().alias("min_med"),
                                             pl.col("turnover").sum().alias("turnover"), pl.col("fees").sum().alias("fees"),
                                             pl.col("pnl_before_fees").sum().alias("pnl_bf"), pl.col("pnl_net").sum().alias("pnl_net"),
                                             pl.col("lev").median().alias("lev_med"))
               .with_columns(pl.col("pair").replace_strict(order, list(range(len(order)))).alias("_o")).sort("_o", "end"))
    # trailing SL / TP: share of KEEP-order minutes in position that re-set SL / TP
    T["tpsl_use"] = D.group_by("pair").agg(
        ((pl.col("a_order") == 0) & (pl.col("pos_before") != 0)).sum().alias("noop_in_pos"),
        ((pl.col("a_order") == 0) & (pl.col("pos_before") != 0) & (pl.col("a_sl") >= 2)).sum().alias("noop_sl_set"),
        ((pl.col("a_order") == 0) & (pl.col("pos_before") != 0) & (pl.col("a_tp") >= 2)).sum().alias("noop_tp_set"),
        pl.col("sl_set").sum().alias("sl_set_steps"))
    # branches
    b = b.with_columns((pl.col("pair") == "feb_s37").alias("is_feb37"))
    T["br_all"] = branch_stats(b, ["dtype"])
    T["br_ex"] = branch_stats(b.filter(~pl.col("is_feb37")), ["dtype"])
    T["br_feb37"] = branch_stats(b.filter(pl.col("is_feb37")), ["dtype"])
    T["br_pair"] = branch_stats(b, ["pair", "dtype"]).with_columns(
        pl.col("pair").replace_strict(order, list(range(len(order)))).alias("_o")).sort("_o", "dtype")
    T["br_main"] = branch_stats(b.filter(pl.col("block").is_in(["may", "jun"])), ["dtype"])
    # actual path (actor keeps deciding, incl. per-minute SL / TP re-anchoring) vs frozen branch A after h steps
    cum = D.sort("pair", "segment", "step").with_columns(pl.col("fees").cum_sum().over("pair", "segment").alias("_cf"))
    m = cum.select("pair", "segment", "step", "equity_after", "_cf")
    lat = b.select("pair", "segment", "step", "dtype", "eq0", *[f"act_eq_{h}" for h in HORIZONS],
                   *[f"act_fees_{h}" for h in HORIZONS], *[f"complete_{h}" for h in HORIZONS])
    prev = m.select("pair", "segment", (pl.col("step") + 1).alias("step"), pl.col("_cf").alias("_cf0"))
    lat = lat.join(prev, on=["pair", "segment", "step"], how="left").with_columns(pl.col("_cf0").fill_null(0.0))
    for h in HORIZONS:
        mh = m.select("pair", "segment", (pl.col("step") - (h - 1)).alias("step"),
                      pl.col("equity_after").alias(f"main_eq_{h}"), pl.col("_cf").alias(f"_cfh_{h}"))
        lat = lat.join(mh, on=["pair", "segment", "step"], how="left").with_columns(
            (pl.col(f"main_eq_{h}") - pl.col(f"act_eq_{h}")).alias(f"d_net_{h}"),
            (pl.col(f"main_eq_{h}") - pl.col(f"act_eq_{h}") + (pl.col(f"_cfh_{h}") - pl.col("_cf0")) -
             pl.col(f"act_fees_{h}")).alias(f"d_bf_{h}"),
            ((pl.col(f"_cfh_{h}") - pl.col("_cf0")) - pl.col(f"act_fees_{h}")).alias(f"d_fees_{h}"),
            pl.lit(None, pl.Float64).alias(f"d_funding_{h}"))
        lat = lat.with_columns((pl.col(f"complete_{h}") & pl.col(f"main_eq_{h}").is_not_null()).alias(f"complete_{h}"))
    lat = lat.with_columns((pl.col("pair") == "feb_s37").alias("is_feb37"))
    T["later_all"] = branch_stats(lat, ["dtype"])
    T["later_feb37"] = branch_stats(lat.filter(pl.col("is_feb37")), ["dtype"])
    T["later_ex"] = branch_stats(lat.filter(~pl.col("is_feb37")), ["dtype"])
    out = {k: v.to_dict(as_series=False) for k, v in T.items()}
    R._jw(json.loads(json.dumps(out, default=str)), REPORT / "tables.json")
    # daily appendix
    lines = ["# Dzienne wyniki ΔE w ocenie B (rl_b_eval_diag_v1)\n",
             "Kwoty w USD. PnL przed prowizjami = PnL netto + prowizje (funding wliczony). Ekspozycja = |pozycja × mark| / equity "
             "po każdej minucie. Obsunięcie dnia = maks. 1 − E / szczyt od otwarcia dnia.\n"]
    for p in order:
        g = dd.filter(pl.col("pair") == p)
        lines.append(f"\n## {p}\n")
        lines.append(md(g, {"day": "dzień", "pnl_net": "PnL netto", "pnl_before_fees": "PnL przed prow.", "fees": "prowizje",
                            "funding": "funding", "turnover": "obrót", "expo_mean": "śr. ekspozycja",
                            "expo_max": "maks. ekspozycja", "dd_max": "maks. obsunięcie", "order_fills": "wykonane decyzje",
                            "tpsl_fills": "SL/TP"},
                        {"pnl_net": 2, "pnl_before_fees": 2, "fees": 3, "funding": 3, "turnover": 0, "expo_mean": 3,
                         "expo_max": 2, "dd_max": "pct"}))
    (REPORT / "daily.md").write_text("".join(lines), encoding="utf-8")
    print(json.dumps({"repro": T["repro"].to_dict(as_series=False)}, default=str, indent=1))
    return T


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    if a.cmd == "report":
        report()
        return 0
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    for b, s in PAIRS:
        if a.only and f"{b}_s{s}" not in a.only.split(","):
            continue
        run_pair(b, s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
