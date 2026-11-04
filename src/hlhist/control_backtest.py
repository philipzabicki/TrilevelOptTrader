"""Stage 4: control backtest FLAT / HOLD_LONG / HOLD_SHORT on the frozen promoted 1m bars.

    python -m hlhist control-backtest [--equity 10000] [--slippage-bps 0] [--tests "..."]

Inputs (local, no AWS): promoted bars (BTC/datasets.json current version, the original
market-2 definition: on-book liquidations stay in the candles; no flat-candle repair), funding_events,
asset_ctxs oracle snapshots. Outputs: ledger + minute paths under data/results/control_backtest/ (not in
git), small tables/figures under reports/, report reports/hyperliquid_control_backtest.md."""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from trilevel_v1 import benchmark as bm

from . import bars as barsmod
from . import config
from .fees import SCHEDULE_PATH
from .io import atomic_write_json, atomic_write_parquet, sha256_file
from .pandas_compat import load_bars_pandas  # legacy pandas module (docs/performance_exceptions.md)
from .ohlcv_profile import C_EARLY, C_GAP, C_LATE, _datefmt, _mpl, git_commit

log = logging.getLogger(__name__)
NAME = "hyperliquid_control_backtest"
NS_MIN = 60_000_000_000
CRASH_WEEK = ("2025-10-06", "2025-10-13")
COLORS = {"FLAT": "#666666", "HOLD_LONG": C_EARLY, "HOLD_SHORT": C_LATE}


def out_dirs() -> tuple[Path, Path, Path]:
    rep = config.REPO_ROOT / "reports"
    fig, tab = rep / "figures" / NAME, rep / "tables" / NAME
    fig.mkdir(parents=True, exist_ok=True)
    tab.mkdir(parents=True, exist_ok=True)
    return rep, fig, tab


def results_dir(version: str, end: pd.Timestamp) -> Path:
    d = config.DATA_ROOT.parent / "results" / "control_backtest" / f"{version}_end{end:%Y%m%d}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- frozen inputs
def freeze_range(b: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Same freeze as stage 3: from the first source minute to the start of the UTC day that contains the
    last source minute + 1 min (the incomplete last day is the unready tail and is excluded)."""
    src = b.status.ne("before_first_source") & b.status.ne("after_last_source")
    first_src, last_src = b.minute_start[src].iloc[0], b.minute_start[src].iloc[-1]
    end = (last_src + pd.Timedelta(minutes=1)).floor("D")
    a = b[(b.minute_start >= first_src) & (b.minute_start < end)].reset_index(drop=True)
    meta = {"first_source_minute": str(first_src), "last_source_minute": str(last_src),
            "range_end_exclusive": str(end), "unready_tail_minutes_excluded": int(((b.minute_start >= end)
                                                                                   & src).sum())}
    return a, meta


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    ds = json.loads((config.btc_dir() / "datasets.json").read_text())["ohlcv_1m"]
    version = ds["current"]
    if not version.startswith("market-2_"):
        raise RuntimeError(f"control benchmark expects the original market-2 bar definition, got {version}")
    raw = load_bars_pandas()
    if set(raw.get("dataset_version", pd.Series([version])).unique()) != {version}:
        raise RuntimeError("mixed bar versions in the promoted root")
    b, meta = freeze_range(raw)
    end = pd.Timestamp(meta["range_end_exclusive"])
    f = pd.read_parquet(config.btc_dir() / "funding_events" / "funding_events.parquet")
    f = f[(f.time_utc >= b.minute_start.iloc[0]) & (f.time_utc < end)][["time", "time_utc", "funding_rate_f64"]]
    days = pd.date_range(b.minute_start.iloc[0].floor("D") - pd.Timedelta(days=1), end, freq="D")
    files = [config.btc_dir() / "oracle" / f"asset_ctxs_{d:%Y%m%d}.parquet" for d in days]
    o = (pl.scan_parquet([str(p) for p in files if p.exists()]).select("time", "oracle_px").collect()
         .to_pandas())   # one parallel scan instead of one pandas read per day file
    meta.update({"bar_version": version, "bar_root": str(barsmod.current_root()), "promoted_at": ds["promoted_at"],
                 "flat_candle_repair": "cancelled by the user (2026-11-04); original candles used, 88 flat candles kept",
                 "funding_file": str(config.btc_dir() / "funding_events" / "funding_events.parquet"),
                 "funding_file_sha256": sha256_file(config.btc_dir() / "funding_events" / "funding_events.parquet"),
                 "oracle_files": int(sum(p.exists() for p in files)), "oracle_snapshots": int(len(o)),
                 "fee_schedule_sha256": sha256_file(SCHEDULE_PATH), "minutes": int(len(b)),
                 "status_counts": b.status.value_counts().to_dict(), "flat_candles": int(
                     (b.status.eq("trades") & b.open.eq(b.high) & b.high.eq(b.low) & b.low.eq(b.close)).sum())})
    return b, f, o, meta


# ---------------------------------------------------------------- independent analytic check
def _fee_rate_from_json(ts: pd.Timestamp) -> float:
    """Tier-0 taker rate read straight from the schedule file (independent of FeeResolver)."""
    doc = json.loads(SCHEDULE_PATH.read_text(encoding="utf-8"))
    for v in doc["versions"]:
        lo = pd.Timestamp(v["effective_from"]) if v["effective_from"] else pd.Timestamp.min.tz_localize("UTC")
        hi = pd.Timestamp(v["effective_to"]) if v["effective_to"] else pd.Timestamp.max.tz_localize("UTC")
        if lo <= ts < hi:
            for w in (v.get("effective_from_uncertainty"), v.get("effective_to_uncertainty")):
                if w and pd.Timestamp(w[0]) <= ts < pd.Timestamp(w[1]):
                    raise ValueError(f"{ts} inside an uncertain fee window")
            return v["taker"] if v["kind"] == "flat" else next(t for t in v["tiers"]
                                                                if t["min_volume_14d_exclusive"] is None)["taker"]
    raise ValueError(f"no fee version for {ts}")


def analytic_check(b: pd.DataFrame, funding: pd.DataFrame, oracle: pd.DataFrame, win: dict,
                   cfg: bm.BenchmarkConfig, side: int) -> dict:
    """Closed-form result for a constant q, recomputed from raw inputs with different code paths:
    pandas merge_asof for prices, the fee JSON directly, the sizing formula written out."""
    k = cfg.slippage_bps / 1e4
    pe = float(b.open.iloc[win["entry_idx"]]) * (1 + k * side)
    px = float(b.close.iloc[win["exit_idx"]]) * (1 - k * side)
    t0 = pd.Timestamp(win["entry_time_ns"], tz="UTC")
    t1 = pd.Timestamp(win["exit_time_ns"], tz="UTC")
    fe, fx = _fee_rate_from_json(t0), _fee_rate_from_json(t1 - pd.Timedelta(milliseconds=1))
    lot = 10 ** cfg.sz_decimals
    q = math.floor(cfg.equity0 / (pe * (1 + fe)) * lot + 1e-9) / lot
    fees = q * pe * fe + q * px * fx
    s = funding.assign(ts=pd.to_datetime(funding["time"], unit="ms", utc=True))
    s = s[(s.ts > t0) & (s.ts < t1)].sort_values("ts")[["ts", "funding_rate_f64"]]
    o = oracle.dropna(subset=["oracle_px"]).assign(ts=lambda d: pd.to_datetime(d.time, utc=True)).sort_values("ts")
    s = pd.merge_asof(s, o[["ts", "oracle_px"]], on="ts", direction="backward",
                      tolerance=pd.Timedelta(seconds=cfg.oracle_max_age_s))
    tb = b[b.status.eq("trades") & b.quality.eq("valid")]
    pb = pd.DataFrame({"ts": (tb.minute_start + pd.Timedelta(minutes=1)).values, "close": tb.close.values})
    pb["ts"] = pd.to_datetime(pb.ts, utc=True)
    s = pd.merge_asof(s, pb, on="ts", direction="backward", allow_exact_matches=True)
    ref = s.oracle_px.fillna(s.close)
    fund = float((-side * q * ref * s.funding_rate_f64).sum())
    fund_proxy_only = float((-side * q * s.close * s.funding_rate_f64).sum())
    pnl = side * q * (px - pe)
    return {"qty_btc": side * q, "entry_fill_px": pe, "exit_fill_px": px, "price_pnl": pnl, "fees": fees,
            "funding_net": fund, "equity_final": cfg.equity0 + pnl - fees + fund, "settlements": int(len(s)),
            "unpriced": int(ref.isna().sum()), "funding_net_proxy_only": fund_proxy_only,
            "entry_fee_rate": fe, "exit_fee_rate": fx}


# ---------------------------------------------------------------- derived tables
def funding_coverage(res: dict, b: pd.DataFrame) -> pd.DataFrame:
    rows = []
    led = res["ledger"]
    for s in ("HOLD_LONG", "HOLD_SHORT"):
        f = led[(led.scenario == s) & (led.event_type == "funding")]
        sm = res["summary"][s]
        ref = res["ref"].set_index("settlement_ns")
        ns = f.event_time.astype("datetime64[ns, UTC]").astype("int64").values
        r = ref.loc[ns]
        q = sm["qty_btc"]
        proxy_only = -q * r.proxy_px.values * f.funding_rate.values
        isp = (r.price_source == "trade_close_proxy").values
        rows.append({"scenario": s, "settlements_in_position": len(f), "with_rate": int(f.funding_rate.notna().sum()),
                     "missing_rate_hours": sm["settlements_missing_rate"],
                     "priced_oracle": int((r.price_source == "oracle_snapshot").sum()), "priced_proxy": int(isp.sum()),
                     "proxy_after_gap": int(r.proxy_after_gap.sum()), "unpriced": sm["settlements_unpriced"],
                     "oracle_age_s_max": float(r.oracle_age_s[~isp].max()),
                     "proxy_age_s_p50": float(np.median(r.proxy_age_s[isp])) if isp.any() else np.nan,
                     "proxy_age_s_max": float(r.proxy_age_s[isp].max()) if isp.any() else np.nan,
                     "funding_from_oracle": float(f.funding_cashflow[~isp].sum()),
                     "funding_from_proxy": float(f.funding_cashflow[isp].sum()),
                     "funding_net": float(f.funding_cashflow.sum()),
                     "funding_net_proxy_only_variant": float(np.nansum(proxy_only)),
                     "proxy_only_minus_main": float(np.nansum(proxy_only) - f.funding_cashflow.sum()),
                     "proxy_only_minus_main_on_oracle_events": float(np.nansum(proxy_only[~isp])
                                                                     - f.funding_cashflow[~isp].sum()),
                     "status": sm["funding_status"]})
    return pd.DataFrame(rows)


def monthly(res: dict) -> pd.DataFrame:
    out = []
    led = res["ledger"]
    for s in ("HOLD_LONG", "HOLD_SHORT"):
        p = res["path"][s]
        l = led[led.scenario == s]
        m = p.minute_start.dt.strftime("%Y-%m")
        fees = l.groupby(l.event_time.dt.strftime("%Y-%m")).fee_amount.sum()
        fund = l.groupby(l.event_time.dt.strftime("%Y-%m")).funding_cashflow.sum()
        eq_end = p.groupby(m).equity.last()
        months = eq_end.index
        fees, fund = fees.reindex(months, fill_value=0.0), fund.reindex(months, fill_value=0.0)
        net = eq_end.diff().fillna(eq_end.iloc[0] - p.cash.iloc[0])
        out.append(pd.DataFrame({"scenario": s, "month": months, "price_pnl": (net + fees - fund).values,
                                 "fees": fees.values, "funding": fund.values, "net": net.values,
                                 "equity_end": eq_end.values}))
    return pd.concat(out, ignore_index=True)


def path_identity(res: dict) -> dict:
    """Minute-to-minute identity d(equity) = q * d(valuation) + d(cash) on the engine's own path."""
    out = {}
    for s, p in res["path"].items():
        q = p.qty.shift(1).fillna(0.0).values
        dv = p.valuation_price.diff().values
        # cash without the realised booking = fees + funding; at the exit minute the realised PnL replaces the
        # unrealised one, so with zero slippage the residual is 0 there too (else it equals the slippage cost)
        resid = (p.equity.diff().values - np.nan_to_num(q * dv)
                 - (p.cash.diff().values - p.realized_pnl_cum.diff().values)
                 - np.where((q == 0) & (p.qty.values != 0), p.unrealized_pnl.values, 0.0))  # entry minute: open->close
        out[s] = float(np.nanmax(np.abs(resid[1:]))) if len(p) > 1 else 0.0
    return out


# ---------------------------------------------------------------- figures
def _hourly(p: pd.DataFrame, col: str) -> pd.Series:
    return p.set_index("minute_start")[col].resample("1h").last()


def figures(res: dict, b: pd.DataFrame, cov: pd.DataFrame, mon: pd.DataFrame, fig: Path) -> list[str]:
    plt = _mpl()
    made = []
    S = res["summary"]
    gaps = b.minute_start[b.status.ne("trades")]

    f, ax = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.3, 1]})
    for s in bm.SCENARIOS:
        e = _hourly(res["path"][s], "equity_strict")
        ax[0].plot(e.index, e.values, color=COLORS[s], lw=1.0, label=f"{s}: {S[s]['equity_final']:,.0f} USDC")
    ax[0].axhline(S["FLAT"]["equity0"], color="black", lw=0.6, ls=":")
    ax[0].set_ylabel("kapitał [USDC]")
    ax[0].set_title("Kapitał trzech scenariuszy kontrolnych (wycena: close ostatniej minuty z transakcjami)")
    ax[0].legend(loc="upper left")
    for s in ("HOLD_LONG", "HOLD_SHORT"):
        d = _hourly(res["path"][s], "drawdown") * 100
        ax[1].fill_between(d.index, d.values, 0, color=COLORS[s], alpha=0.35, lw=0,
                           label=f"{s}: max {100 * S[s]['max_drawdown_close']:.1f}%")
    ax[1].set_ylabel("obsunięcie [%]")
    ax[1].legend(loc="lower left")
    px = _hourly(res["path"]["HOLD_LONG"], "valuation_price")
    ax[2].plot(px.index, px.values, color="black", lw=0.8)
    ax[2].plot([pd.Timestamp(S["HOLD_LONG"]["entry_bar"]), pd.Timestamp(S["HOLD_LONG"]["exit_bar"])],
               [S["HOLD_LONG"]["entry_fill_px"], S["HOLD_LONG"]["exit_fill_px"]], "o", color=C_GAP, ms=5,
               label="wejście (open) / wyjście (close)")
    ax[2].plot(gaps, np.full(len(gaps), np.nanmin(px.values) * 0.97), "|", color=C_GAP, ms=6, label="minuty luk źródła")
    ax[2].set_ylabel("BTC [USD]")
    ax[2].legend(loc="upper left", fontsize=7)
    _datefmt(ax[2])
    f.tight_layout()
    f.savefig(fig / "01_equity_drawdown.png")
    plt.close(f)
    made.append("01_equity_drawdown.png")

    f, ax = plt.subplots(figsize=(9, 4.2))
    comps = ["price_pnl", "fees", "funding_net", "net"]
    lab = {"price_pnl": "PnL cenowy", "fees": "− prowizje", "funding_net": "funding netto", "net": "wynik netto"}
    w = 0.26
    for j, s in enumerate(bm.SCENARIOS):
        v = [S[s]["price_pnl"], -S[s]["fees"] + 0.0, S[s]["funding_net"], S[s]["equity_final"] - S[s]["equity0"]]
        xs = np.arange(len(comps)) + (j - 1) * w
        ax.bar(xs, v, width=w, color=COLORS[s], label=s)
        for xx, vv in zip(xs, v):
            ax.text(xx, vv, f"{vv:,.0f}" if abs(vv) >= 0.5 else "0", ha="center", va="bottom" if vv >= 0 else "top", fontsize=7)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(np.arange(len(comps)), [lab[c] for c in comps])
    ax.set_ylabel("USDC")
    ax.set_title("Rozbicie wyniku: cena / prowizje / funding (kapitał startowy 10 000 USDC na scenariusz)")
    ax.legend()
    f.tight_layout()
    f.savefig(fig / "02_pnl_breakdown.png")
    plt.close(f)
    made.append("02_pnl_breakdown.png")

    f, ax = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for a, s in zip(ax, ("HOLD_LONG", "HOLD_SHORT")):
        m = mon[mon.scenario == s]
        x = pd.to_datetime(m.month)
        a.bar(x, m.price_pnl, width=20, color=COLORS[s], alpha=0.75, label="PnL cenowy")
        a.bar(x, m.funding, width=20, bottom=np.where(m.funding * m.price_pnl > 0, m.price_pnl, 0), color="#7a5195",
              label="funding")
        a.plot(x, m.net, "_", color="black", ms=14, mew=2, label="netto (po prowizjach)")
        a.axhline(0, color="black", lw=0.6)
        a.set_ylabel("USDC / miesiąc")
        a.set_title(f"{s}: miesięczne wkłady do wyniku (jedna pozycja przez cały okres, bez rebalansowania)")
        a.legend(loc="lower left", fontsize=7)
    _datefmt(ax[1])
    f.tight_layout()
    f.savefig(fig / "03_monthly_contributions.png")
    plt.close(f)
    made.append("03_monthly_contributions.png")

    f, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ref = res["ref"]
    led = res["ledger"]
    for s in ("HOLD_LONG", "HOLD_SHORT"):
        l = led[(led.scenario == s) & (led.event_type == "funding")]
        ax[0].plot(l.event_time, l.funding_cashflow.cumsum(), color=COLORS[s], lw=1.0,
                   label=f"{s}: {l.funding_cashflow.sum():,.1f} USDC")
    ax[0].axhline(0, color="black", lw=0.6)
    ax[0].set_ylabel("skumulowany funding [USDC]")
    ax[0].set_title("Funding w okresie pozycji (oracle ≤5 min, w braku: close ostatniej zakończonej świecy)")
    ax[0].legend(loc="upper left")
    t = pd.to_datetime(ref.settlement_ns, utc=True)
    pr = ref.assign(t=t, proxy=ref.price_source.eq("trade_close_proxy")).set_index("t").proxy.resample("MS").agg(
        ["sum", "count"])
    ax[1].bar(pr.index, 100 * pr["sum"] / pr["count"], width=20, color=C_GAP)
    ax[1].set_ylabel("% settlementów z ceną proxy")
    ax[1].set_title("Udział settlementów bez migawki oracle ≤5 min (obcięte pliki asset_ctxs)")
    _datefmt(ax[1])
    f.tight_layout()
    f.savefig(fig / "04_funding.png")
    plt.close(f)
    made.append("04_funding.png")

    lo, hi = (pd.Timestamp(x, tz="UTC") for x in CRASH_WEEK)
    f, ax = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.6, 1]})
    p = res["path"]["HOLD_LONG"]
    w_ = p[(p.minute_start >= lo) & (p.minute_start < hi)]
    bw = b[(b.minute_start >= lo) & (b.minute_start < hi)]
    ax[0].fill_between(bw.minute_start, bw.low, bw.high, color="grey", alpha=0.4, lw=0, step="post")
    ax[0].plot(w_.minute_start, w_.valuation_price, color="black", lw=0.6)
    ax[0].set_ylabel("BTC [USD]")
    ax[0].set_title("Kontrola ledgeru: tydzień z krachem 2025-10-10 (wycinek pełnego przebiegu, bez dopasowań)")
    for s in ("HOLD_LONG", "HOLD_SHORT"):
        pp = res["path"][s]
        ww = pp[(pp.minute_start >= lo) & (pp.minute_start < hi)]
        ax[1].plot(ww.minute_start, ww.equity_strict, color=COLORS[s], lw=0.8, label=f"{s} (close minuty)")
        ax[1].plot(ww.minute_start, ww.equity_adverse_intrabar, color=COLORS[s], lw=0.5, alpha=0.6,
                   label=f"{s} przy niekorzystnym low/high świecy")
        l = led[(led.scenario == s) & (led.event_type == "funding") & (led.event_time >= lo) & (led.event_time < hi)]
        ax[2].bar(l.event_time + pd.Timedelta(minutes=12 if s == "HOLD_SHORT" else -12), l.funding_cashflow,
                  width=pd.Timedelta(minutes=24), color=COLORS[s], label=s)
    ax[1].set_ylabel("kapitał [USDC]")
    ax[1].legend(loc="lower left", fontsize=7)
    ax[2].axhline(0, color="black", lw=0.6)
    ax[2].set_ylabel("funding / settlement [USDC]")
    ax[2].legend(fontsize=7)
    _datefmt(ax[2], "%m-%d")
    f.tight_layout()
    f.savefig(fig / "05_crash_week_ledger.png")
    plt.close(f)
    made.append("05_crash_week_ledger.png")
    return made


# ---------------------------------------------------------------- run
def run(equity0: float = 10_000.0, slippage_bps: float = 0.0, tests: str | None = None) -> int:
    rep, fig, tab = out_dirs()
    cfg = bm.BenchmarkConfig(equity0=equity0, slippage_bps=slippage_bps)
    b, f, o, meta = load_inputs()
    log.info("frozen range %s .. %s, %d minutes", b.minute_start.iloc[0], meta["range_end_exclusive"], len(b))
    res = bm.run_all(b, f, o, cfg)
    again = bm.run_all(b, f, o, cfg)          # reproducibility on identical inputs
    win = res["window"]
    S = res["summary"]
    checks = {}
    for s, side in (("HOLD_LONG", 1), ("HOLD_SHORT", -1)):
        a = analytic_check(b, f, o, win, cfg, side)
        d = {k: S[s][k] - a[k] for k in ("qty_btc", "entry_fill_px", "exit_fill_px", "price_pnl", "fees",
                                         "funding_net", "equity_final")}
        d["settlements_engine_minus_analytic"] = S[s]["settlements_in_position"] - a["settlements"]
        checks[s] = {"analytic": a, "engine_minus_analytic": d}
    fl = S["FLAT"]
    checks["FLAT"] = {"equity_final_minus_initial": fl["equity_final"] - fl["equity0"], "fees": fl["fees"],
                      "funding": fl["funding_net"], "price_pnl": fl["price_pnl"],
                      "path_equity_range": float(res["path"]["FLAT"].equity.max() - res["path"]["FLAT"].equity.min())}
    tol = 1e-6
    passed = (all(abs(v) <= tol for s in ("HOLD_LONG", "HOLD_SHORT")
                  for v in checks[s]["engine_minus_analytic"].values())
              and all(abs(v) == 0 for v in checks["FLAT"].values())
              and all(abs(S[s]["accounting_residual"]) <= tol and abs(S[s]["path_vs_ledger_final"]) <= tol
                      for s in bm.SCENARIOS)
              and res["digest"] == again["digest"])
    ident = path_identity(res)
    cov = funding_coverage(res, b)
    mon = monthly(res)

    out = results_dir(meta["bar_version"], pd.Timestamp(meta["range_end_exclusive"]))
    atomic_write_parquet(res["ledger"], out / "ledger.parquet")
    res["ledger"].to_csv(out / "ledger.csv", index=False)
    for s, p in res["path"].items():
        atomic_write_parquet(p, out / f"equity_path_{s}.parquet")
    atomic_write_parquet(res["ref"], out / "funding_reference.parquet")

    res_tab = pd.DataFrame([{k: v for k, v in S[s].items() if not isinstance(v, (dict, list))} for s in bm.SCENARIOS])
    res_tab.to_csv(tab / "results.csv", index=False)
    cov.to_csv(tab / "funding_coverage.csv", index=False)
    mon.to_csv(tab / "monthly_contributions.csv", index=False)
    pd.DataFrame([{"scenario": s, "quantity": k, "engine_minus_analytic": v}
                  for s in ("HOLD_LONG", "HOLD_SHORT") for k, v in checks[s]["engine_minus_analytic"].items()]
                 ).to_csv(tab / "analytic_check.csv", index=False)
    lo, hi = (pd.Timestamp(x, tz="UTC") for x in CRASH_WEEK)
    led = res["ledger"]
    led[(led.event_time >= lo) & (led.event_time < hi)].to_csv(tab / "crash_week_ledger.csv", index=False)
    figs = figures(res, b, cov, mon, fig)

    crash = {}
    for s in ("HOLD_LONG", "HOLD_SHORT"):
        p = res["path"][s]
        w = p[(p.minute_start >= lo) & (p.minute_start < hi)]
        de = w.equity.diff().abs()
        crash[s] = {"minutes": int(len(w)), "stale_minutes": int(w.stale.sum()),
                    "equity_start": float(w.equity.iloc[0]), "equity_end": float(w.equity.iloc[-1]),
                    "equity_min_close": float(w.equity_strict.min()),
                    "equity_min_adverse_intrabar": float(w.equity_adverse_intrabar.min()),
                    "max_abs_equity_change_1m": float(de.max()),
                    "max_abs_equity_change_at": str(w.minute_start.iloc[int(np.nanargmax(de.values))]),
                    "funding_events": int(((led.scenario == s) & (led.event_type == "funding") & (led.event_time >= lo)
                                           & (led.event_time < hi)).sum()),
                    "max_gross_leverage_close": float(w.gross_leverage.max())}
    man = {"name": NAME, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "code_commit": git_commit(), "config": cfg.as_dict(), "inputs": meta,
           "window": {k: (str(v) if not isinstance(v, (int, dict)) else v) for k, v in win.items()},
           "summary": S, "analytic_check": checks, "tolerance_usd": tol, "path_identity_max_abs": ident,
           "ledger_digest": res["digest"], "ledger_digest_rerun": again["digest"], "accounting_check_passed": passed,
           "crash_week": crash, "outputs_dir": str(out), "figures": figs, "tests": tests,
           "command": "$env:PYTHONPATH = \"$PWD\\src\"; .\\.venv\\Scripts\\python.exe -m hlhist control-backtest"}
    atomic_write_json(man, config.manifests_dir() / "control_backtest.json")
    atomic_write_json({"config": cfg.as_dict(), "inputs": {k: meta[k] for k in ("bar_version", "first_source_minute",
                                                                                "range_end_exclusive")},
                       "window": man["window"]}, tab / "run_config.json")
    atomic_write_json(man, out / "manifest.json")
    from .control_backtest_report import write_report
    write_report(man, res_tab, cov, mon, rep / f"{NAME}.md")
    log.info("control backtest: passed=%s digest=%s", passed, res["digest"])
    return 0 if passed else 1
