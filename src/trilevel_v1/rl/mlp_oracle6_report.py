"""Report of rl_mlp_oracle_v6: reports/rl_mlp_oracle_v6.md + reports/rl_mlp_oracle_v6/{trials,cells}.csv."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from . import mlp_oracle6 as M

REP = Path("reports/rl_mlp_oracle_v6.md")
CSV_DIR = Path("reports/rl_mlp_oracle_v6")
MN = [m[0] for m in M.MONTHS]


def f2(x):
    return "N/A" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:,.2f}".replace(",", " ")


def f4(x):
    return "N/A" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.4f}"


def ratios(daily_by_month: list) -> dict:
    """Sharpe / Sortino of daily returns of the account value inside each month (jump at the reset skipped)."""
    r = np.concatenate([np.diff(np.asarray(e, np.float64)) / np.asarray(e, np.float64)[:-1] for e in daily_by_month])
    out = {"days": int(len(r)), "mean": float(r.mean()) if len(r) else None}
    sd = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    dd = float(np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))) if len(r) else 0.0
    out["sharpe_d"] = out["mean"] / sd if sd > 0 else None
    out["sortino_d"] = out["mean"] / dd if dd > 0 else None
    out["sharpe_ann"] = out["sharpe_d"] * math.sqrt(365) if out["sharpe_d"] is not None else None
    out["sortino_ann"] = out["sortino_d"] * math.sqrt(365) if out["sortino_d"] is not None else None
    return out


def arch(p: dict) -> str:
    c = M.canon(p)
    ls = "; ".join(f"{x['width']} {x['act']}" + (f" dropout {x['p']:.4f}" if x["dropout"] else "") for x in c["layers"])
    cl = "off" if c["clip"]["mode"] == "off" else f"adaptive, tail {c['clip']['tail']:.6g} (q {1 - c['clip']['tail']:.4f})"
    return (f"{c['n_layers']} hidden layers [{ls}], history {c['history']} min, lr {c['lr']:.6g}, "
            f"weight decay {c['weight_decay']:.6g}, clipping {cl}")


def trial_block(t: dict, title: str) -> list:
    L = [f"### {title}: trial {t['number']} ({t['origin']}), cfg `{t['cfg_id']}`", "",
         f"- architecture: {arch(t['params'])}",
         f"- objective {f2(t['value'])} USDC = 0.5 x mean of 9 ({f2(t['mean_all'])}) + 0.5 x mean of the 3 lowest "
         f"({f2(t['mean_lowest'])})", "",
         "Closed-position score (USDC), seed x month:", "",
         "| seed | " + " | ".join(MN) + " | seed mean | best epoch / run | stop |",
         "|---|" + "---|" * (len(MN) + 3)]
    by_m = {m: [] for m in MN}
    for sd in map(str, M.SEEDS):
        s = t["seeds"][sd]
        row = [s["months"][m]["score_usdc"] for m in MN]
        for m, v in zip(MN, row):
            by_m[m].append(v)
        L.append(f"| {sd} | " + " | ".join(f2(v) for v in row) + f" | {f2(float(np.mean(row)))} | "
                 f"{s['best_epoch']} / {s['epochs_run']} | {s['stop_reason']} |")
    L.append("| month mean | " + " | ".join(f2(float(np.mean(by_m[m]))) for m in MN) + " | | | |")
    L += ["", "| seed | month | closes | openings | fees | funding (closed / open) | realised price closed | "
          "PnL mtm (open marked) | max DD (close) | open at end |", "|---|---|---|---|---|---|---|---|---|---|"]
    for sd in map(str, M.SEEDS):
        for m in MN:
            x = t["seeds"][sd]["months"][m]
            L.append(f"| {sd} | {m} | {x['closes']} | {x['openings']} | {f2(x['fees'])} | {f2(x['funding'])} "
                     f"({f2(x['funding_closed'])} / {f2(x['funding_open'])}) | {f2(x['realized_price_closed'])} | "
                     f"{f2(x['pnl_mtm_usdc'])} | {f4(x['max_drawdown_close'])} | "
                     f"{({1: 'LONG', -1: 'SHORT'}.get(x['open_side'], '-') if x['open_at_end'] else '-')} |")
    L += ["", "Daily-return diagnostics per seed (account value at 00:00 UTC, returns inside each month, jump at the "
          "reset skipped, threshold 0; N/A = zero denominator):", "",
          "| seed | days | mean daily return | Sharpe (daily) | Sortino (daily) | Sharpe x sqrt(365) | Sortino x sqrt(365) |",
          "|---|---|---|---|---|---|---|"]
    for sd in map(str, M.SEEDS):
        r = ratios([t["seeds"][sd]["months"][m]["equity_daily"] for m in MN])
        L.append(f"| {sd} | {r['days']} | {f4(r['mean'])} | {f4(r['sharpe_d'])} | {f4(r['sortino_d'])} | "
                 f"{f4(r['sharpe_ann'])} | {f4(r['sortino_ann'])} |")
    L.append("")
    return L


def write() -> dict:
    led = M._j(M.OUT / "ledger.json")
    if led is None:
        raise RuntimeError("no ledger")
    tr = led["trials"]
    win = M._j(M.OUT / "winner.json") or M.leader(tr, M.storage())
    flat = M._j(M.OUT / "flat.json")
    chk = M._j(M.OUT / "checks" / "checks.json")
    cnt = M._j(M.OUT / "data_counts.json")
    st = Counter(t["status"] for t in tr)
    rej = [t for t in tr if t["status"] == M.REJECTED]
    place = Counter((t["first_stop"]["seed"], t["first_stop"]["month"]) for t in rej)
    skipped_tr = sum(t["decision"]["skipped_trainings"] for t in tr)
    skipped_rp = sum(t["decision"]["skipped_replays"] for t in tr)
    trained = [s for t in tr for s in t["seeds"].values() if s["train_status"] == "ok"]
    be = Counter(s["best_epoch"] for s in trained)
    lim = sum(1 for s in trained if s["stop_reason"] == "max_epochs")
    phases = {ph: Counter(t["status"] for t in tr if t["phase"] == ph) for ph in ("v5_start", "random", "tpe")}
    L = ["# rl_mlp_oracle_v6 — MLP HPO with July early stopping, adaptive clipping and monthly replays", "",
         f"Configuration `configs/rl_mlp_oracle_v6.json` (committed before the first trial), code "
         f"`src/trilevel_v1/rl/mlp_oracle6.py`, branch `study/mlp-oracle-v6` (from v5 `ddc77c4`). "
         f"Artefacts: `{M.OUT}` (optuna.db, ledger.json, runs/<cfg_id>/s<seed>/...).", "",
         "**August, September and October 2026 are the period of economic selection**: every trial is replayed on "
         "them and the score steers the following TPE proposals, so the leader's numbers are not an out-of-sample "
         "result.", "",
         "**Labels.** The t68 path and labels are the existing ones, computed on the whole development up to "
         "2026-08-01. Training targets before 2026-07-01 can therefore depend on July prices (the Oracle saw the "
         "whole development); the July validation CE is not free of that dependence.", "",
         "## Protocol", "",
         "- Trials 0-2: v5 trials 0, 80, 96 (v5 ranks 1-3, parameters checked against the v5 ledger), each with "
         "clip_mode = adaptive, clip_tail = 0.01, enqueued; 3-27 RandomSampler; 28-102 TPESampler(n_startup_trials=0). "
         "Only hyperparameters come from v5.",
         "- Training: targets t + 1 before 2026-07-01, scaler and 50/50 loss weights from those rows only; seeds 37, "
         "38, 39 from random initialisation; AdamW, batch 256, float32; warm-up over the first 5 % of the first "
         "epoch, then constant LR; <= 15 epochs, July soft CE 50/50 after each epoch, strict improvement, patience 3, "
         "ties -> earlier; only the best checkpoint is replayed.",
         "- Clipping: off (no clipping) or adaptive (from update 257 the 1 - tail quantile of <= 1024 previous raw "
         "norms; tail log-uniform in [0.005, 0.05]).",
         "- Replays: per seed in order, months Aug / Sep / Oct 2026 separately from 10 000 USDC and FLAT, earlier "
         "candles as context, v5 execution and closed-position score, no forced close at the month end. The first "
         "seed x month without a real close prunes the trial (constraint zero_close_month = +1, PRUNED, no value); "
         "remaining months and later seeds are not run.",
         "- Objective (complete trials): 0.5 x mean of the 9 cells + 0.5 x mean of the 3 lowest cells.",
         "- Execution choices fixed in the configuration before the first trial (not stated in the instruction): "
         "clip_mode off = no clipping at all; a numerical error would end the trial as FAIL keeping its phase slot "
         "(did not occur); epoch e visits windows in the order default_rng([seed, 1, e]).", ""]
    if chk:
        a, b = chk["prune"], chk["complete"]
        L += ["## Launcher-path checks (before the study)", "",
              f"Real Context, training, replays and driver on a small configuration ({arch(chk['config'])}) in "
              f"`checks/` with their own Optuna databases; only the executed sides were set by a check hook.", "",
              f"- aggregation example 6 x +300, 3 x -300: mean {f2(chk['aggregation']['mean_all'])}, lowest tercile "
              f"{f2(chk['aggregation']['mean_lowest'])}, objective {f2(chk['aggregation']['value'])} — "
              f"{'OK' if chk['aggregation']['ok'] else 'FAIL'}",
              f"- prune (seed 37 August executed FLAT): state {a['state']}, value {a['value']}, constraints "
              f"{a['constraints']}, reports {a['intermediate_values']}; seed 37 Sep/Oct absent "
              f"{a['s37_sep_absent'] and a['s37_oct_absent']}, seeds 38/39 not trained {a['s38_absent'] and a['s39_absent']}; "
              f"resume kept the decision without new work {a['resume']['ok']} — {'OK' if a['ok'] else 'FAIL'}",
              f"- complete (LONG 120 / FLAT 120 min): state {b['state']}, value {f2(b['value'])} = objective of the "
              f"9 stored cells; month bounds / feature rows / start equity 10 000 {b['month_bounds_ok']}; reset seen "
              f"{b['reset_seen']}; best checkpoint (argmin with earliest tie, recomputed CE equal, stop rule) "
              f"{all(x['ok'] for x in b['best_checkpoint'].values())}; clipping thresholds = quantile of previous "
              f"<= 1024 norms {all(x['ok'] for x in b['clipping'].values())}; seed-37 training identical in both "
              f"checks {b['seed37_weights_equal_A']} — {'OK' if b['ok'] else 'FAIL'}", ""]
    L += ["## Outcome", "",
          f"- trials: {len(tr)} — admissible (COMPLETE) {st.get(M.COMPLETE, 0)}, rejected (PRUNED, zero-close month) "
          f"{st.get(M.REJECTED, 0)}, numerical errors (FAIL) {st.get(M.NUMERICAL, 0)}",
          "- per phase: " + "; ".join(f"{ph} " + ", ".join(f"{k} {v}" for k, v in sorted(c.items()))
                                     for ph, c in phases.items()),
          "- place of the first rejection (seed, month): " + (", ".join(f"s{s} {m}: {n}" for (s, m), n in
                                                                       sorted(place.items())) or "none"),
          f"- skipped trainings {skipped_tr} of {3 * len(tr)}, skipped replays {skipped_rp} of {9 * len(tr)}",
          f"- trainings run to the end {len(trained)}; best epoch distribution: "
          + ", ".join(f"{k}: {v}" for k, v in sorted(be.items())),
          f"- stopped by the 15-epoch limit: {lim} of {len(trained)} ({100.0 * lim / max(1, len(trained)):.1f} %)", ""]
    if flat:
        L += ["FLAT benchmark (0 closes in every month, so inadmissible under the rule; score 0 USDC): "
              + ", ".join(f"{m} score {f2(v['closed_score']['score_usdc'])} closes {v['closed_score']['closes']}"
                          for m, v in flat["months"].items()), ""]
    by = {t["number"]: t for t in tr}
    if win.get("winner") is None:
        L += ["## Leader", "", "**No admissible configuration — no winner.**", ""]
    else:
        w = by[win["winner"]]
        L += ["## Leader overall", "", f"Rule: {win['rule']}. Optuna best_trial = {win.get('optuna_best_trial')} "
              f"(agrees: {win.get('optuna_agrees')}).", ""] + trial_block(w, "Leader overall")
        wb = win.get("winner_in_budget")
        if wb is not None and wb != win["winner"]:
            L += ["## Leader among the new trials (3-102)", ""] + trial_block(by[wb], "Leader among new trials")
        elif wb is not None:
            L += [f"The overall leader is also the leader among the new trials (3-102).", ""]
        else:
            L += ["No admissible configuration among the new trials (3-102).", ""]
        pos = [t for t in M.ranking(tr) if t["value"] > 0]
        L += [f"Admissible configurations with a positive objective: {len(pos)}; "
              f"admissible with every one of the 9 cells > 0: "
              f"{sum(1 for t in M.ranking(tr) if min(c['score_usdc'] for c in t['cells']) > 0)}.", ""]
    L += ["## Start trials (v5 0, 80, 96 + adaptive clipping 0.01)", "",
          "| trial | v5 trial | status | objective | first stop | v5 mean score (one epoch, whole Aug-Nov 3 replay) |",
          "|---|---|---|---|---|---|"]
    v5 = {t["number"]: t for t in M._j(M.V5_RUN / "ledger.json")["trials"]}
    for t in tr[:M.N_START]:
        n5 = M.START_V5[t["number"]]
        fs = t["first_stop"]
        fs_s = "-" if fs is None else (f"s{fs['seed']} {fs['month']} (replays before: "
                                       + ", ".join(f"s{r['seed']} {r['month']} {f2(r['score_usdc'])} / {r['closes']} closes"
                                                   for r in fs.get("replays_done", [])) + ")")
        L.append(f"| {t['number']} | {n5} | {t['status']} | {f2(t['value'])} | {fs_s} | "
                 f"{f2(v5[n5]['value'])} |")
    L += ["", "The v5 numbers come from a different protocol (one epoch on the whole development, one replay "
          "2026-08-01..11-03) and are listed only for orientation.", "",
          "## All trials", "",
          "| # | phase | status | objective | mean 9 | mean 3 lowest | first stop | clip | best epochs | layers / H |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    rows, cells = [], []
    for t in tr:
        c = t["params"]["clip"]
        cl = "off" if c["mode"] == "off" else f"{c['tail']:.4f}"
        fs = t["first_stop"]
        fs_s = "-" if fs is None else (f"s{fs['seed']} {fs['month']}" if "month" in fs else f"s{fs['seed']} numerical")
        bes = "/".join(str(s["best_epoch"]) for s in t["seeds"].values())
        L.append(f"| {t['number']} | {t['phase']} | {t['status']} | {f2(t['value'])} | {f2(t.get('mean_all'))} | "
                 f"{f2(t.get('mean_lowest'))} | {fs_s} | {cl} | {bes} | {t['params']['n_layers']} / "
                 f"{t['params']['history']} |")
        rows.append({"trial": t["number"], "phase": t["phase"], "status": t["status"], "value": t["value"],
                     "mean_all": t.get("mean_all"), "mean_lowest": t.get("mean_lowest"), "first_stop": fs_s,
                     "clip_mode": c["mode"], "clip_tail": c["tail"], "n_layers": t["params"]["n_layers"],
                     "history": t["params"]["history"], "lr": t["params"]["lr"],
                     "weight_decay": t["params"]["weight_decay"], "cfg_id": t["cfg_id"]})
        for sd, s in t["seeds"].items():
            for m, x in s["months"].items():
                cells.append({"trial": t["number"], "seed": int(sd), "month": m, "best_epoch": s["best_epoch"],
                              "stop_reason": s["stop_reason"], "score_usdc": x["score_usdc"], "closes": x["closes"],
                              "openings": x["openings"], "fees": x["fees"], "funding": x["funding"],
                              "pnl_mtm_usdc": x["pnl_mtm_usdc"], "max_drawdown_close": x["max_drawdown_close"]})
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, infer_schema_length=None).write_csv(CSV_DIR / "trials.csv")
    pl.DataFrame(cells, infer_schema_length=None).write_csv(CSV_DIR / "cells.csv")
    if cnt:
        L += ["", "## Data", "", f"Training rows {cnt['training_rows']} (near {cnt['training_near']}, far "
              f"{cnt['training_far']}), July validation rows {cnt['valid_rows']} (near {cnt['valid_near']}, far "
              f"{cnt['valid_far']}); month decision rows "
              + ", ".join(f"{k} {v['decision_rows']}" for k, v in cnt["months"].items())
              + f"; features `{cnt['feature_meta']['sha256'][:16]}` (354 columns)."]
    REP.write_text("\n".join(L) + "\n", encoding="utf-8")
    return {"report": str(REP)}
