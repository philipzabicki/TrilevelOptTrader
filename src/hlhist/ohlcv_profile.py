"""Time profile of the promoted BTC-perp 1m OHLCV (stage 3): activity, candle shape, stagnation and the
daily API history since 2023. Writes reports/hyperliquid_ohlcv_time_profile.md, figures under
reports/figures/hyperliquid_ohlcv_time_profile/ and small CSV tables under
reports/tables/hyperliquid_ohlcv_time_profile/.

Minute classes (from bars.status / quality):
  trade minute         status trades, quality valid (OHLC from book trades incl. on-book liquidations)
  confirmed no-trade   status no_trades_confirmed (a real zero; counted as 0 volume / 0 trades)
  source gap           status source_gap (unknown, never a zero)
  outside              before_first_source / after_last_source (not part of the analysed range)
Activity distributions use observed minutes (trade + confirmed no-trade). Shape metrics use trade
minutes only. Returns and open-vs-previous-close need two trade minutes exactly 60 s apart: a gap or
a no-trade minute breaks the series. Price comparisons use the stored integer e8 prices (exact)."""
from __future__ import annotations

import json
import logging
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from . import bars, config, hlapi
from .io import atomic_write_json

log = logging.getLogger(__name__)

NAME = "hyperliquid_ohlcv_time_profile"
COLS = ["minute_start", "open", "high", "low", "close", "open_e8", "high_e8", "low_e8", "close_e8", "volume_btc",
        "volume_quote", "trade_count", "status", "quality", "gap_kind", "source", "n_liq_book", "n_adl",
        "n_vault_netting", "n_backstop_transfer", "liq_book_volume_btc_e8"]
Q = (0.01, 0.05, 0.5, 0.95, 0.99)
NS_MIN = 60_000_000_000
CRASH_DAY = "2025-10-10"


def out_dirs() -> tuple[Path, Path, Path]:
    rep = config.REPO_ROOT / "reports"
    fig, tab = rep / "figures" / NAME, rep / "tables" / NAME
    fig.mkdir(parents=True, exist_ok=True)
    tab.mkdir(parents=True, exist_ok=True)
    return rep, fig, tab


# ---------------------------------------------------------------- loading and per-minute derivation
def load(root: Path | None = None) -> tuple[pd.DataFrame, dict]:
    # Polars scan of the needed columns; to_pandas gives float64 + NaN for the nullable integer columns
    # (open_e8.. close_e8, trade_count: values < 2^53, exact) and pandas str for text
    b = bars.load_bars(root=root, columns=COLS).select(COLS).to_pandas()
    meta = {"dataset_version": bars.read_pointer().get("ohlcv_1m", {}).get("current"),
            "root": str(root or bars.current_root()), "rows": int(len(b))}
    return b, meta


def checks(b: pd.DataFrame) -> dict:
    """Basic integrity of the grid: UTC, unique ordered minutes, OHLC consistency, non-negative counts."""
    t = b.minute_start
    tr = b.status.eq("trades")
    x = b[tr]
    return {
        "tz": str(t.dt.tz), "unique_minutes": bool(t.is_unique), "sorted": bool(t.is_monotonic_increasing),
        "regular_60s_grid": bool((t.diff().dropna() == pd.Timedelta(minutes=1)).all()),
        "seconds_zero": bool((t.dt.second == 0).all()),
        "ohlc_violations": int(((x.high_e8 < x[["open_e8", "close_e8"]].max(axis=1)) |
                                (x.low_e8 > x[["open_e8", "close_e8"]].min(axis=1)) | (x.low_e8 <= 0)).sum()),
        "negative_volume_or_count": int(((b.volume_btc < 0) | (b.trade_count < 0) | (b.volume_quote < 0)).sum()),
        "trade_minutes_with_zero_count_or_volume": int(((x.trade_count <= 0) | (x.volume_btc <= 0)).sum()),
        "non_trade_minutes_with_prices": int(b.loc[~tr, "close_e8"].notna().sum()),
        "price_integer_usd_share": float((x.close_e8 % 100_000_000 == 0).mean()),
        "close_last_digit_share": (x.close_e8 // 100_000_000 % 10).value_counts(normalize=True).sort_index().round(4).to_dict(),
        "vwap_outside_low_high": int(((x.volume_quote / x.volume_btc < x.low * (1 - 1e-9)) |
                                      (x.volume_quote / x.volume_btc > x.high * (1 + 1e-9))).sum()),
        "units": "price USDC per BTC (float = e8 / 1e8), volume_btc in BTC (sz), volume_quote = sum(px*sz) in USDC",
    }


def derive(b: pd.DataFrame) -> pd.DataFrame:
    b = b.copy()
    t_ns = pd.DatetimeIndex(b.minute_start).as_unit("ns").asi8
    b["is_trade"] = b.status.eq("trades") & b.quality.eq("valid")
    b["is_nt"] = b.status.eq("no_trades_confirmed")
    b["is_gap"] = b.status.eq("source_gap")
    b["observed"] = b.is_trade | b.is_nt
    # observed activity: confirmed no-trade minutes are real zeros; gaps stay NaN
    for c in ("volume_btc", "volume_quote", "trade_count"):
        b[c + "_obs"] = np.where(b.is_trade, b[c], np.where(b.is_nt, 0.0, np.nan))
    tm = b.is_trade
    o, h, l, c = (b[k + "_e8"].where(tm) for k in ("open", "high", "low", "close"))
    b["range_bps"] = 1e4 * np.log(h / l)
    b["body_bps"] = 1e4 * np.abs(np.log(c / o))
    b["uwick_bps"] = 1e4 * (h - np.maximum(o, c)) / o
    b["lwick_bps"] = 1e4 * (np.minimum(o, c) - l) / o
    b["flat"] = (o == h) & (h == l) & (l == c)
    b["avg_trade_btc"] = (b.volume_btc / b.trade_count).where(tm & (b.trade_count > 0))
    b["tick_bps"] = (1e4 * 1e8 / c)  # one 1-USD tick relative to the close
    b["range_ticks"] = (h - l) / 1e8  # prices are whole USD (checked): tick = 1 USD
    # consecutive trade minutes exactly 60 s apart
    prev_ok = np.r_[False, (np.diff(t_ns) == NS_MIN) & tm.values[:-1]] & tm.values
    b["pair_ok"] = prev_ok
    pc = c.shift(1)
    b["ret_bps"] = (1e4 * np.log(c / pc)).where(prev_ok)
    b["gap_oc_bps"] = (1e4 * np.log(o / pc)).where(prev_ok)
    b["close_unchanged"] = (c == pc).where(prev_ok)
    b["dclose_ticks"] = ((c - pc).abs() / 1e8).where(prev_ok)
    b["has_liq"] = (b.n_liq_book > 0).where(tm)
    b["day"] = b.minute_start.dt.floor("D").dt.tz_localize(None)
    b["month"] = b.minute_start.dt.strftime("%Y-%m")
    return b


def runs(flag: pd.Series, breaker: pd.Series) -> np.ndarray:
    """Lengths of runs of True in `flag`; a False or a `breaker` minute ends a run."""
    f = flag.fillna(False).values.astype(bool) & ~breaker.values.astype(bool)
    if not f.any():
        return np.array([], dtype=int)
    e = np.flatnonzero(np.diff(np.r_[0, f.astype(int), 0]))
    return e[1::2] - e[::2]


# ---------------------------------------------------------------- metrics for a set of minutes
def _q(s: pd.Series, prefix: str, qs=Q) -> dict:
    s = s.dropna()
    out = {f"{prefix}_mean": float(s.mean()) if len(s) else np.nan}
    for q in qs:
        out[f"{prefix}_p{int(q * 100):02d}"] = float(s.quantile(q)) if len(s) else np.nan
    out[f"{prefix}_max"] = float(s.max()) if len(s) else np.nan
    return out


def metrics(x: pd.DataFrame, expected_minutes: int) -> dict:
    tm, obs = x.is_trade, x.observed
    n_obs = int(obs.sum())
    n_tr = int(tm.sum())
    tc = x.trade_count_obs
    m = {"expected_minutes": expected_minutes, "observed_minutes": n_obs, "trade_minutes": n_tr,
         "confirmed_no_trade_minutes": int(x.is_nt.sum()), "source_gap_minutes": int(x.is_gap.sum()),
         "coverage": n_obs / expected_minutes if expected_minutes else np.nan,
         "volume_btc_sum": float(x.volume_btc_obs.sum()), "volume_quote_sum": float(x.volume_quote_obs.sum()),
         "trades_sum": float(tc.sum())}
    m.update(_q(x.volume_btc_obs, "vol_btc_min"))
    m.update(_q(x.volume_quote_obs, "vol_quote_min", (0.5, 0.99)))
    m.update(_q(tc, "trades_min"))
    m.update({"share_1_trade": float((tc == 1).sum() / n_obs) if n_obs else np.nan,
              "share_le5_trades": float((tc <= 5).sum() / n_obs) if n_obs else np.nan,
              "share_zero_trades": float((tc == 0).sum() / n_obs) if n_obs else np.nan,
              "avg_trade_btc_aggregate": float(x.volume_btc_obs.sum() / tc.sum()) if tc.sum() else np.nan,
              "avg_trade_btc_minute_p50": float(x.avg_trade_btc.median())})
    for k in ("range_bps", "body_bps", "uwick_bps", "lwick_bps"):
        m.update(_q(x[k], k, (0.5, 0.95, 0.99)))
    m.update(_q(x.ret_bps.abs(), "absret_bps", (0.5, 0.95, 0.99)))
    m.update(_q(x.gap_oc_bps.abs(), "abs_open_gap_bps", (0.5, 0.99)))
    npair = int(x.pair_ok.sum())
    m.update({"return_pairs": npair, "return_pair_share_of_trade_minutes": npair / n_tr if n_tr else np.nan,
              "open_ne_prev_close_share": float((x.gap_oc_bps.dropna() != 0).mean()) if npair else np.nan,
              "flat_share": float(x.flat[tm].mean()) if n_tr else np.nan,
              "close_unchanged_share": float(x.close_unchanged.dropna().mean()) if npair else np.nan,
              "liq_minute_share": float(x.has_liq[tm].mean()) if n_tr else np.nan,
              "range_ticks_p50": float(x.range_ticks.median()), "range_ticks_p05": float(x.range_ticks.quantile(0.05)),
              "range_le1tick_share": float((x.range_ticks[tm] <= 1).mean()) if n_tr else np.nan,
              "range_le2tick_share": float((x.range_ticks[tm] <= 2).mean()) if n_tr else np.nan,
              "dclose_1tick_share": float((x.dclose_ticks.dropna() == 1).mean()) if npair else np.nan,
              "dclose_le1tick_share": float((x.dclose_ticks.dropna() <= 1).mean()) if npair else np.nan,
              "tick_bps_p50": float(x.tick_bps.median())})
    breaker = ~tm
    fr = runs(x.flat, breaker)
    cr = runs(x.close_unchanged.astype(float).fillna(0) > 0, ~x.pair_ok)
    m.update({"flat_runs": int(len(fr)), "flat_run_max": int(fr.max()) if len(fr) else 0,
              "flat_runs_ge3": int((fr >= 3).sum()),
              "unchanged_close_runs": int(len(cr)), "unchanged_close_run_max_pairs": int(cr.max()) if len(cr) else 0,
              "unchanged_close_runs_ge3": int((cr >= 3).sum()),
              "no_trade_run_max": int(runs(x.is_nt, ~x.is_nt).max()) if x.is_nt.any() else 0})
    d = daily(x)
    full = d[d.coverage >= 0.999]
    m.update({"days": int(len(d)), "days_full_coverage": int(len(full)),
              "daily_volume_btc_p50": float(d.volume_btc.median()), "daily_trades_p50": float(d.trades.median()),
              "daily_active_minutes_p50": float(d.trade_minutes.median()),
              "daily_rv_bps_p50": float(d.rv_bps.median()), "daily_rv_bps_p50_full_days": float(full.rv_bps.median()),
              "sources": ",".join(sorted(x.source.dropna().unique()))})
    return m


_DAILY_FLOAT = ("volume_btc_obs", "volume_quote_obs", "trade_count_obs", "range_bps", "ret_bps", "close", "high",
                "low", "range_ticks")
_DAILY_BOOL = ("observed", "is_trade", "is_gap", "flat", "pair_ok")
_DAILY_INT = ("n_liq_book", "n_adl", "n_vault_netting", "n_backstop_transfer")


def daily(x: pd.DataFrame) -> pd.DataFrame:
    """Per-day profile, computed in Polars (one group_by, no per-group Python callbacks); returned as a
    pandas frame indexed by `day` for the rest of this (legacy pandas) module. NaN = missing, as in pandas;
    quantiles use linear interpolation like pandas."""
    cols = {"day": x["day"].to_numpy()}
    cols |= {c: pl.Series(c, x[c].to_numpy(dtype=float, na_value=np.nan)).fill_nan(None) for c in _DAILY_FLOAT}
    cols |= {c: x[c].to_numpy(dtype=bool) for c in _DAILY_BOOL}
    cols |= {c: x[c].to_numpy(dtype=np.int64) for c in _DAILY_INT}
    cols["close_unchanged"] = pl.Series(pd.to_numeric(x["close_unchanged"], errors="coerce")
                                        .to_numpy(dtype=float, na_value=np.nan)).fill_nan(None)
    tr = pl.col("is_trade")
    ret = pl.col("ret_bps")
    d = pl.DataFrame(cols).group_by("day").agg(
        expected_minutes=pl.len().cast(pl.Int64), observed_minutes=pl.col("observed").sum().cast(pl.Int64),
        trade_minutes=tr.sum().cast(pl.Int64), gap_minutes=pl.col("is_gap").sum().cast(pl.Int64),
        volume_btc=pl.col("volume_btc_obs").sum(), volume_quote=pl.col("volume_quote_obs").sum(),
        trades=pl.col("trade_count_obs").sum(), flat_n=pl.col("flat").sum().cast(pl.Int64),
        range_p50=pl.col("range_bps").median(), range_p99=pl.col("range_bps").quantile(0.99, "linear"),
        absret_p99=ret.abs().quantile(0.99, "linear"), rv_bps=(ret ** 2).sum().sqrt(),
        return_pairs=pl.col("pair_ok").sum().cast(pl.Int64),
        close=pl.col("close").drop_nulls().last(), high=pl.col("high").max(), low=pl.col("low").min(),
        liq_book_trades=pl.col("n_liq_book").sum(), adl=pl.col("n_adl").sum(),
        vault_netting=pl.col("n_vault_netting").sum(), backstop=pl.col("n_backstop_transfer").sum(),
        flat_share=pl.col("flat").filter(tr).mean(),
        range_le1tick_share=(pl.col("range_ticks").filter(tr) <= 1).mean(),
        close_unchanged_share=pl.col("close_unchanged").drop_nulls().mean(),
    ).sort("day").with_columns(coverage=pl.col("observed_minutes") / pl.col("expected_minutes"))
    order = ["expected_minutes", "observed_minutes", "trade_minutes", "gap_minutes", "volume_btc", "volume_quote",
             "trades", "flat_n", "range_p50", "range_p99", "absret_p99", "rv_bps", "return_pairs", "close", "high",
             "low", "liq_book_trades", "adl", "vault_netting", "backstop", "coverage", "flat_share",
             "range_le1tick_share", "close_unchanged_share"]
    out = d.select(order).to_pandas()
    out.index = pd.Index(d["day"].to_numpy().astype(x["day"].dtype), name="day")
    return out


# ---------------------------------------------------------------- daily API history
def fetch_api_daily(no_fetch: bool = False) -> tuple[pd.DataFrame, dict]:
    raw_dir = config.btc_dir() / "api_candles_1d"
    raw_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(raw_dir.glob("candleSnapshot_1d_*.json"))
    if not no_fetch:
        now_ms = int(time.time() * 1000)
        raw = hlapi.info({"type": "candleSnapshot", "req": {"coin": config.COIN, "interval": "1d",
                                                             "startTime": 1640995200000, "endTime": now_ms}})
        f = raw_dir / f"candleSnapshot_1d_{datetime.fromtimestamp(now_ms / 1000, timezone.utc):%Y%m%dT%H%M%SZ}.json"
        f.write_text(json.dumps({"fetched_at_ms": now_ms, "request": {"coin": config.COIN, "interval": "1d",
                                 "startTime": 1640995200000, "endTime": now_ms}, "response": raw}), encoding="utf-8")
        files.append(f)
    if not files:
        raise RuntimeError("no stored candleSnapshot 1d response; run without --no-fetch")
    blob = json.loads(files[-1].read_text(encoding="utf-8"))
    df = pd.DataFrame(blob["response"])
    df["day"] = pd.to_datetime(df["t"], unit="ms")
    for c in "ohlcv":
        df[c] = df[c].astype("float64")
    df["n"] = df["n"].astype("int64")
    df = df[df["T"] < blob["fetched_at_ms"]].sort_values("day").reset_index(drop=True)  # completed days only
    first = df.index[(df.v > 0) | (df.n > 0)][0]
    pre = df.iloc[:first]
    post = df.iloc[first:].copy()
    info = {"file": files[-1].name, "fetched_at": str(pd.Timestamp(blob["fetched_at_ms"], unit="ms", tz="UTC")),
            "candles": int(len(df)), "first_candle": str(df.day.iloc[0].date()),
            "leading_synthetic_zero_days": int(len(pre)), "first_nonzero_day": str(post.day.iloc[0].date()),
            "last_completed_day": str(post.day.iloc[-1].date()),
            "later_zero_volume_days": [str(x.date()) for x in post.day[(post.v == 0) | (post.n == 0)]],
            "missing_days_after_start": int(len(pd.date_range(post.day.iloc[0], post.day.iloc[-1])) - len(post))}
    post["range_bps"] = 1e4 * np.log(post.h / post.l)
    post["absret_bps"] = (1e4 * np.log(post.c / post.c.shift(1))).abs()
    post["month"] = post.day.dt.strftime("%Y-%m")
    return post, info


def api_monthly(api: pd.DataFrame) -> pd.DataFrame:
    g = api.groupby("month")
    m = pd.DataFrame({"days": g.size(), "volume_btc_median_day": g.v.median(), "volume_btc_sum": g.v.sum(),
                      "trades_sum": g.n.sum(), "trades_per_min_mean": g.n.sum() / (g.size() * 1440),
                      "range_bps_median_day": g.range_bps.median(), "absret_bps_median_day": g.absret_bps.median(),
                      "close_last": g.c.last(), "volume_btc_min_day": g.v.min(), "trades_min_day": g.n.min()})
    m["days_in_month"] = [pd.Period(x).days_in_month for x in m.index]
    m["partial"] = m.days < m.days_in_month
    return m


# ---------------------------------------------------------------- figures
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 110, "font.size": 9, "axes.grid": True,
                         "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False})
    return plt


C_EARLY, C_LATE, C_GAP, C_SRC = "#1f6fb4", "#d1612b", "#b51d1d", "#666666"


def _datefmt(ax, fmt="%Y-%m", n=8):
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=n))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


def _src_lines(ax, bounds, label=True):
    for t, name in bounds:
        ax.axvline(t, color=C_SRC, lw=0.8, ls="--")
        if label:
            ax.text(t, 1.0, " " + name, transform=ax.get_xaxis_transform(), fontsize=7, va="top", color=C_SRC)


def _candles(ax, x: pd.DataFrame, width_min: float):
    w = pd.Timedelta(minutes=width_min) * 0.7
    up = x.close >= x.open
    for sel, col in ((up, "#2a9d55"), (~up, "#c23b3b")):
        s = x[sel]
        ax.vlines(s.t, s.low, s.high, color=col, lw=0.7)
        ax.bar(s.t, (s.close - s.open).abs().clip(lower=s.close * 2e-6), bottom=s[["open", "close"]].min(axis=1),
               width=w, color=col, align="center")


def _agg(x: pd.DataFrame, rule: str) -> pd.DataFrame:
    x = x[x.is_trade].set_index("minute_start")
    r = x.resample(rule)
    a = pd.DataFrame({"open": r.open.first(), "high": r.high.max(), "low": r.low.min(), "close": r.close.last(),
                      "volume_btc": r.volume_btc.sum(), "trades": r.trade_count.sum(), "minutes": r.close.count(),
                      "le1tick": r.range_ticks.apply(lambda s: (s <= 1).mean()),
                      "unchanged": r.close_unchanged.apply(lambda s: s.dropna().astype(float).mean())})
    a = a[a.minutes > 0]
    a["t"] = a.index + pd.Timedelta(rule) / 2
    return a


def fig_overview(d: pd.DataFrame, mon: pd.DataFrame, bounds, path: Path):
    plt = _mpl()
    fig, ax = plt.subplots(6, 1, figsize=(13, 14), sharex=True)
    t = d.index + pd.Timedelta(hours=12)
    full = d.coverage >= 0.999
    col = np.where(full, C_EARLY, C_GAP)
    mid = pd.to_datetime(mon.index) + pd.Timedelta(days=14)
    ax[0].fill_between(t, d.low, d.high, color="grey", alpha=0.35, lw=0)
    ax[0].plot(t, d.close, ".", ms=1.8, color="black")
    ax[0].set_ylabel("USD"); ax[0].set_title("Cena: zamknięcie dnia (punkty) i dzienny zakres high–low (szare)")
    ax[1].bar(t, d.volume_btc / 1e3, width=0.9, color=col)
    ax[1].plot(mid, mon.daily_volume_btc_p50 / 1e3, "_", ms=22, mew=2.2, color="black", label="mediana dzienna w miesiącu")
    ax[1].set_ylabel("tys. BTC / dzień"); ax[1].legend(loc="upper right", fontsize=7)
    ax[1].set_title("Obrót dzienny BTC (słupek czerwony: dzień z ≥1 minutą luki źródła lub niepełny)")
    ax[2].bar(t, d.trades / 1e3, width=0.9, color=col)
    ax[2].plot(mid, mon.daily_trades_p50 / 1e3, "_", ms=22, mew=2.2, color="black")
    ax[2].set_ylabel("tys. / dzień"); ax[2].set_title("Liczba transakcji dziennie (kreska: mediana dzienna w miesiącu)")
    ax[3].plot(t, 100 * d.close_unchanged_share, ".", ms=2.5, color=C_LATE, label="niezmieniony close (pary 60 s)")
    ax[3].plot(t, 100 * d.range_le1tick_share, ".", ms=2.5, color=C_EARLY, label="zakres H−L ≤ 1 tick (1 USD)")
    ax[3].set_ylabel("% minut"); ax[3].legend(loc="upper left", fontsize=7)
    ax[3].set_title("Zastój w ticku: udział minut bez zmiany close i minut z zakresem ≤ 1 USD")
    ax[4].plot(t, 100 * d.flat_share, ".", ms=2.5, color=C_EARLY)
    ax[4].set_ylabel("% minut")
    ax[4].set_title(f"Płaskie świece O=H=L=C (minuty z transakcjami): łącznie {int(d.flat_n.sum())} z "
                    f"{int(d.trade_minutes.sum()):,} minut; większość dni = 0")
    ax[5].plot(t, d.range_p50, ".", ms=2.5, color=C_EARLY, label="p50 dnia")
    ax[5].plot(t, d.range_p99, ".", ms=2.5, color=C_LATE, label="p99 dnia")
    ax[5].plot(t, d.tick_p50, "-", lw=0.9, color="grey", label="1 tick (1 USD) w bps")
    ax[5].set_yscale("log"); ax[5].set_ylabel("bps (log)"); ax[5].legend(loc="upper right", fontsize=7, ncol=3)
    ax[5].set_title("Zakres świecy 1m 10000·ln(H/L): mediana i p99 w każdym dniu")
    for a in ax:
        _src_lines(a, bounds, a is ax[0])
    _datefmt(ax[5], "%Y-%m", 12)
    fig.tight_layout()
    fig.savefig(path); plt.close(fig)


def fig_first_day(b: pd.DataFrame, first_trade: pd.Timestamp, path: Path):
    plt = _mpl()
    fig = plt.figure(figsize=(13, 9.5))
    gs = fig.add_gridspec(4, 1, height_ratios=[3, 1, 3, 1], hspace=0.55)
    s = first_trade.floor("D") + pd.Timedelta(hours=10, minutes=30)
    x = b[(b.minute_start >= s) & (b.minute_start < first_trade + pd.Timedelta(hours=2))].copy()
    x["t"] = x.minute_start + pd.Timedelta(seconds=30)
    a0 = fig.add_subplot(gs[0]); a1 = fig.add_subplot(gs[1], sharex=a0)
    _candles(a0, x[x.is_trade], 1)
    for g in x[x.is_gap].minute_start:
        a0.axvspan(g, g + pd.Timedelta(minutes=1), color=C_GAP, alpha=0.3)
    a0.axvspan(s, b.loc[b.status.ne("before_first_source"), "minute_start"].iloc[0], color="grey", alpha=0.15)
    a0.set_title(f"Pierwsze 2 h zbioru (świece 1m). Szare: przed pierwszymi danymi źródła (10:48); czerwone: luka "
                 f"źródła 10:48–10:49; pierwsza transakcja {first_trade:%Y-%m-%d %H:%M} UTC (sobota)")
    a0.set_ylabel("USD")
    a1.bar(x.t, x.volume_btc_obs, width=pd.Timedelta(seconds=40), color=C_EARLY)
    a1.set_ylabel("BTC / min")
    _datefmt(a1, "%H:%M", 10)
    y = _agg(b[(b.minute_start >= first_trade.floor("D")) & (b.minute_start < first_trade.floor("D") + pd.Timedelta(days=2))], "15min")
    a2 = fig.add_subplot(gs[2]); a3 = fig.add_subplot(gs[3], sharex=a2)
    _candles(a2, y, 15)
    a2.set_title("Pierwsze 2 dni (sob 22.03 – nd 23.03.2025): świece 15 min z minut 1m (statystyki raportu są minutowe)")
    a2.set_ylabel("USD")
    a3.bar(y.t, y.volume_btc, width=pd.Timedelta(minutes=11), color=C_EARLY)
    a3.set_ylabel("BTC / 15 min")
    _datefmt(a3, "%d.%m %H:%M", 10)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def fig_first_week_month(b: pd.DataFrame, win: dict, path: Path):
    plt = _mpl()
    fig, ax = plt.subplots(4, 2, figsize=(14, 10.5), sharex="col")
    for j, (key, rule, lab) in enumerate((("first7", "1h", "1 h"), ("first30", "4h", "4 h"))):
        s, e = win[key]
        x = b[(b.minute_start >= s) & (b.minute_start < e)]
        a = _agg(x, rule)
        full = a.minutes == (pd.Timedelta(rule) // pd.Timedelta(minutes=1))
        ax[0, j].fill_between(a.t, a.low, a.high, color="grey", alpha=0.3, lw=0)
        ax[0, j].plot(a.t, a.close, color="black", lw=0.9)
        ax[0, j].set_title(f"{'pierwsze 7' if j == 0 else 'pierwsze 30'} pełnych dni: {s:%Y-%m-%d} → "
                           f"{(e - pd.Timedelta(days=1)):%Y-%m-%d}; agregacja {lab} z minut 1m")
        ax[0, j].set_ylabel("USD (close, zakres)")
        ax[1, j].bar(a.t, a.volume_btc, width=pd.Timedelta(rule) * 0.85, color=np.where(full, C_EARLY, C_GAP))
        ax[1, j].set_ylabel(f"BTC / {lab}")
        ax[2, j].bar(a.t, a.trades / a.minutes, width=pd.Timedelta(rule) * 0.85, color=np.where(full, C_EARLY, C_GAP))
        ax[2, j].set_ylabel("transakcji / min (śr.)")
        ax[3, j].plot(a.t, 100 * a.unchanged, ".", ms=3, color=C_LATE, label="niezmieniony close")
        ax[3, j].plot(a.t, 100 * a.le1tick, ".", ms=3, color=C_EARLY, label="zakres ≤ 1 tick")
        ax[3, j].set_ylabel("% minut 1m"); ax[3, j].legend(fontsize=7, loc="upper left")
        _datefmt(ax[3, j], "%d.%m", 8)
    ax[1, 0].text(0.01, 0.95, "czerwone: interwał z luką źródła", transform=ax[1, 0].transAxes, fontsize=7,
                  va="top", color=C_GAP)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def _hist(ax, series: dict, bins, xlabel, log1p=False, zero_note=True):
    for lab, (s, col) in series.items():
        s = s.dropna()
        v = np.log1p(s) if log1p else np.log10(s[s > 0])
        w = np.full(len(v), 100.0 / len(s)) if len(s) else None
        ax.hist(v, bins=bins, weights=w, histtype="step", lw=1.4, color=col,
                label=f"{lab} (n={len(s):,}; zer: {int((s == 0).sum()):,})" if zero_note else f"{lab} (n={len(s):,})")
    ax.set_xlabel(xlabel); ax.set_ylabel("% obserwacji okna"); ax.legend(fontsize=7)


def _log_ticks(ax, vals, log1p):
    ticks = np.array(vals, dtype=float)
    ax.set_xticks(np.log1p(ticks) if log1p else np.log10(ticks))
    ax.set_xticklabels([f"{v:g}" for v in ticks])


def _tick_bars(ax, series: dict, kmax: int, xlabel: str):
    k = np.arange(kmax + 1)
    wdt = 0.4
    for j, (lab, (s, col)) in enumerate(series.items()):
        s = s.dropna()
        cnt = np.array([(s == i).sum() for i in k[:-1]] + [(s >= kmax).sum()])
        ax.bar(k + (j - 0.5) * wdt, 100 * cnt / len(s), width=wdt, color=col, label=f"{lab} (n={len(s):,})")
    ax.set_xticks(k); ax.set_xticklabels([*map(str, k[:-1]), f"≥{kmax}"])
    ax.set_xlabel(xlabel); ax.set_ylabel("% obserwacji okna"); ax.legend(fontsize=7)


def fig_compare(b: pd.DataFrame, win: dict, path: Path):
    plt = _mpl()
    E = b[(b.minute_start >= win["first30"][0]) & (b.minute_start < win["first30"][1])]
    L = b[(b.minute_start >= win["last30"][0]) & (b.minute_start < win["last30"][1])]
    fig, ax = plt.subplots(2, 4, figsize=(19, 8.5))
    le, ll = "pierwsze 30 dni", "ostatnie 30 dni"
    _hist(ax[0, 0], {le: (E.volume_btc_obs, C_EARLY), ll: (L.volume_btc_obs, C_LATE)}, np.linspace(0, 8, 81),
          "BTC / min (oś log1p)", log1p=True)
    _log_ticks(ax[0, 0], [0, 1, 3, 10, 30, 100, 300, 1000], True)
    ax[0, 0].set_title("Wolumen na minutę")
    _hist(ax[0, 1], {le: (E.trade_count_obs, C_EARLY), ll: (L.trade_count_obs, C_LATE)}, np.linspace(0, 9, 91),
          "transakcji / min (oś log1p)", log1p=True)
    _log_ticks(ax[0, 1], [0, 1, 5, 20, 100, 500, 2000, 8000], True)
    ax[0, 1].set_title("Liczba transakcji na minutę")
    _hist(ax[0, 2], {le: (E.avg_trade_btc, C_EARLY), ll: (L.avg_trade_btc, C_LATE)}, np.linspace(-4, 1, 81),
          "BTC (oś log10)", zero_note=False)
    _log_ticks(ax[0, 2], [0.0001, 0.001, 0.01, 0.1, 1, 10], False)
    ax[0, 2].set_title("Średnia wielkość transakcji w minucie (volume / count)")
    for lab, x, col in ((le, E, C_EARLY), (ll, L, C_LATE)):
        r = runs(x.close_unchanged.astype(float).fillna(0) > 0, ~x.pair_ok)
        k = np.arange(1, 11)
        cnt = np.array([(r == i).sum() for i in k[:-1]] + [(r >= 10).sum()])
        ax[0, 3].plot(k, np.where(cnt > 0, cnt / max(x.pair_ok.sum(), 1) * 1e4, np.nan), "o-", color=col, label=lab)
    ax[0, 3].set_yscale("log"); ax[0, 3].set_xticks(range(1, 11))
    ax[0, 3].set_xticklabels([*map(str, range(1, 10)), "≥10"])
    ax[0, 3].set_xlabel("długość serii (kolejnych par minut z tym samym close)")
    ax[0, 3].set_ylabel("serii na 10 000 par minut (log; brak punktu = 0)"); ax[0, 3].legend(fontsize=7)
    ax[0, 3].set_title("Serie niezmienionego zamknięcia")
    _hist(ax[1, 0], {le: (E.range_bps[E.is_trade], C_EARLY), ll: (L.range_bps[L.is_trade], C_LATE)},
          np.linspace(0, 6, 61), "bps (oś log1p); zera = płaskie świece", log1p=True)
    _log_ticks(ax[1, 0], [0, 1, 3, 10, 30, 100, 300], True)
    ax[1, 0].set_title("Zakres świecy 10000·ln(H/L)")
    _hist(ax[1, 1], {le: (E.ret_bps.abs(), C_EARLY), ll: (L.ret_bps.abs(), C_LATE)}, np.linspace(0, 6, 61),
          "bps (oś log1p); zera = close bez zmiany", log1p=True)
    _log_ticks(ax[1, 1], [0, 1, 3, 10, 30, 100, 300], True)
    ax[1, 1].set_title("|zwrot close-to-close 1m| (tylko pary 60 s)")
    _tick_bars(ax[1, 2], {le: (E.range_ticks[E.is_trade], C_EARLY), ll: (L.range_ticks[L.is_trade], C_LATE)}, 15,
               "H − L w tickach (1 tick = 1 USD)")
    ax[1, 2].set_title("Zakres świecy w tickach (mała skala)")
    _tick_bars(ax[1, 3], {le: (E.dclose_ticks, C_EARLY), ll: (L.dclose_ticks, C_LATE)}, 15,
               "|close − poprzedni close| w tickach")
    ax[1, 3].set_title("Zmiana zamknięcia w tickach")
    fig.suptitle(f"Pierwsze 30 pełnych dni ({win['first30'][0]:%Y-%m-%d} → {win['first30'][1] - pd.Timedelta(days=1):%Y-%m-%d}) "
                 f"vs ostatnie 30 pełnych dni ({win['last30'][0]:%Y-%m-%d} → {win['last30'][1] - pd.Timedelta(days=1):%Y-%m-%d}); "
                 "rozkłady minutowe, ten sam słownik definicji", fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_seasonality(b: pd.DataFrame, win: dict, path: Path):
    plt = _mpl()
    x = b[b.observed]
    hw = x.groupby([x.minute_start.dt.day_of_week, x.minute_start.dt.hour]).trade_count_obs.median().unstack()
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.4, 1, 1]})
    im = ax[0].imshow(hw.values, aspect="auto", cmap="viridis")
    ax[0].set_yticks(range(7)); ax[0].set_yticklabels(["pn", "wt", "śr", "cz", "pt", "so", "nd"])
    ax[0].set_xticks(range(0, 24, 2)); ax[0].set_xlabel("godzina UTC"); ax[0].grid(False)
    ax[0].set_title("Mediana transakcji/min wg dnia tygodnia i godziny UTC (cały zakres)")
    fig.colorbar(im, ax=ax[0], fraction=0.04)
    for key, col, lab in (("first30", C_EARLY, "pierwsze 30 dni"), ("last30", C_LATE, "ostatnie 30 dni")):
        y = x[(x.minute_start >= win[key][0]) & (x.minute_start < win[key][1])]
        h = y.groupby(y.minute_start.dt.hour)
        ax[1].plot(h.trade_count_obs.median().index, h.trade_count_obs.median(), "o-", ms=3, color=col, label=lab)
        ax[2].plot(h.range_bps.median().index, h.range_bps.median(), "o-", ms=3, color=col, label=lab)
    ax[1].set_title("Mediana transakcji/min wg godziny UTC"); ax[1].set_xlabel("godzina UTC"); ax[1].legend(fontsize=7)
    ax[2].set_title("Mediana zakresu świecy (bps) wg godziny UTC"); ax[2].set_xlabel("godzina UTC")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def pick_anomalies(b: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Largest 1m ranges, at most one per UTC day, plus the largest open-vs-previous-close jump."""
    tr = b[b.is_trade].sort_values("range_bps", ascending=False)
    picked, days = [], set()
    for r in tr.itertuples():
        if r.day not in days:
            picked.append(r.Index); days.add(r.day)
        if len(picked) == n:
            break
    why = ["największy zakres 1m (≤1/dzień)"] * len(picked)
    j = b.gap_oc_bps.abs().idxmax()
    if b.loc[j, "day"] not in days:
        picked.append(j); why.append("największa |open − poprzedni close|")
    out = b.loc[picked, ["minute_start", "open", "high", "low", "close", "volume_btc", "trade_count", "range_bps",
                         "ret_bps", "gap_oc_bps", "n_liq_book", "n_adl", "n_backstop_transfer", "source"]].copy()
    out["why"] = why
    return out


def quiet_hours(b: pd.DataFrame, win: dict) -> pd.DataFrame:
    """Quietest fully observed 60-minute window (lowest BTC volume) in the first 30 days, the period between
    them and the last 30 days."""
    rows = []
    for lab, (s, e) in (("pierwsze 30 dni", win["first30"]), ("między tymi oknami", (win["first30"][1], win["last30"][0])),
                        ("ostatnie 30 dni", win["last30"])):
        x = b[(b.minute_start >= s) & (b.minute_start < e)].reset_index(drop=True)
        v = x.volume_btc_obs.rolling(60).sum()
        ok = x.observed.astype(int).rolling(60).sum() == 60
        i = v.where(ok).idxmin()
        w = x.iloc[i - 59:i + 1]
        rows.append({"label": lab, "start": w.minute_start.iloc[0], "volume_btc": float(w.volume_btc_obs.sum()),
                     "trades": int(w.trade_count_obs.sum()), "range_le1tick_share": float((w.range_ticks <= 1).mean()),
                     "close_unchanged_share": float(w.close_unchanged.dropna().astype(float).mean()),
                     "flat": int(w.flat.sum()), "hi_lo_usd": float(w.high.max() - w.low.min())})
    return pd.DataFrame(rows)


def fig_quiet(b: pd.DataFrame, qh: pd.DataFrame, path: Path):
    plt = _mpl()
    fig, ax = plt.subplots(2, len(qh), figsize=(5.2 * len(qh), 6), gridspec_kw={"height_ratios": [3, 1]})
    for j, r in enumerate(qh.itertuples()):
        x = b[(b.minute_start >= r.start - pd.Timedelta(minutes=30)) &
              (b.minute_start < r.start + pd.Timedelta(minutes=90))].copy()
        x["t"] = x.minute_start + pd.Timedelta(seconds=30)
        _candles(ax[0, j], x[x.is_trade], 1)
        ax[0, j].axvspan(r.start, r.start + pd.Timedelta(minutes=60), color="#f2d16b", alpha=0.25)
        for g in x[x.is_gap].minute_start:
            ax[0, j].axvspan(g, g + pd.Timedelta(minutes=1), color=C_GAP, alpha=0.3)
        ax[0, j].set_title(f"{r.label}: {r.start:%Y-%m-%d %a %H:%M} UTC\n60 min: {r.volume_btc:.0f} BTC, {r.trades} transakcji, "
                           f"zakres ≤1 tick {100 * r.range_le1tick_share:.0f}%, close bez zmiany "
                           f"{100 * r.close_unchanged_share:.0f}%", fontsize=8)
        ax[0, j].set_ylabel("USD" if j == 0 else "")
        ax[1, j].bar(x.t, x.volume_btc_obs, width=pd.Timedelta(seconds=45), color=C_EARLY)
        ax[1, j].set_ylabel("BTC/min" if j == 0 else "")
        for a in ax[:, j]:
            _datefmt(a, "%H:%M", 7)
    fig.suptitle("Najspokojniejsze pełne godziny (najmniejszy wolumen BTC w 60 min, żółte tło) z ±30 min otoczenia; świece 1m",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_anomalies(b: pd.DataFrame, an: pd.DataFrame, path: Path):
    plt = _mpl()
    k = len(an)
    fig, ax = plt.subplots(2, k, figsize=(3.4 * k, 6), gridspec_kw={"height_ratios": [3, 1]})
    for j, r in enumerate(an.itertuples()):
        x = b[(b.minute_start >= r.minute_start - pd.Timedelta(minutes=45)) &
              (b.minute_start <= r.minute_start + pd.Timedelta(minutes=45))].copy()
        x["t"] = x.minute_start + pd.Timedelta(seconds=30)
        _candles(ax[0, j], x[x.is_trade], 1)
        for g in x[x.is_gap].minute_start:
            ax[0, j].axvspan(g, g + pd.Timedelta(minutes=1), color=C_GAP, alpha=0.3)
        ax[0, j].axvline(r.minute_start + pd.Timedelta(seconds=30), color="black", lw=0.5, ls=":")
        ax[0, j].set_title(f"{r.minute_start:%Y-%m-%d %H:%M}\nzakres {r.range_bps:.0f} bps, likw. na książce {r.n_liq_book}",
                           fontsize=8)
        ax[1, j].bar(x.t, x.volume_btc_obs, width=pd.Timedelta(seconds=45), color=C_EARLY)
        ax[1, j].set_ylabel("BTC/min" if j == 0 else "")
        for a in ax[:, j]:
            _datefmt(a, "%H:%M", 5)
            a.tick_params(axis="x", labelsize=7)
    fig.suptitle("Największe świece 1m (zakres; maks. 1 na dzień): ±45 min otoczenia, świece 1m, czerwone pasy = luka źródła",
                 fontsize=10)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_api(api: pd.DataFrame, am: pd.DataFrame, cmp_d: pd.DataFrame, local_start, path: Path):
    plt = _mpl()
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    mt = pd.to_datetime(am.index) + pd.Timedelta(days=14)
    part = am.partial.values
    for a, col, lab in ((ax[0, 0], "volume_btc_median_day", "mediana dziennego wolumenu BTC (log)"),
                        (ax[0, 1], "trades_per_min_mean", "średnia transakcji/min = Σn/(dni·1440) (log)"),
                        (ax[0, 2], "range_bps_median_day", "mediana dziennego zakresu ln(H/L) (bps)")):
        a.bar(mt, am[col], width=25, color=np.where(part, "#bbbbbb", C_EARLY))
        if "log" in lab:
            a.set_yscale("log")
        a.axvline(local_start, color=C_LATE, lw=1)
        a.text(local_start, 1.0, " start lokalnego 1m", color=C_LATE, transform=a.get_xaxis_transform(), fontsize=7,
               va="top")
        a.set_title(f"API 1d, miesięcznie: {lab}\n(szare: miesiąc niepełny)", fontsize=9)
        _datefmt(a, "%Y-%m", 8)
    z = api[api.day < "2024-01-01"]
    ax[1, 0].plot(z.day, z.v, ".", ms=3, color=C_EARLY)
    ax[1, 0].set_yscale("log"); ax[1, 0].set_title("Zoom 2023: dzienny wolumen BTC (log), każdy dzień", fontsize=9)
    ax[1, 1].plot(z.day, z.n / 1440, ".", ms=3, color=C_EARLY)
    ax[1, 1].set_yscale("log"); ax[1, 1].set_title("Zoom 2023: raportowane transakcje/min (średnia dnia, log)", fontsize=9)
    for a in ax[1, :2]:
        _datefmt(a, "%Y-%m", 7)
    c = cmp_d[cmp_d.full_day]
    dn = 100 * (c.local_n_api_def / c.api_n - 1)
    dv = 100 * (c.local_v / c.api_v - 1)
    ax[1, 2].plot(c.index, dn, ".", ms=3, color=C_EARLY, label=f"liczba transakcji: {int((dn == 0).sum())}/{len(c)} dni = 0")
    ax[1, 2].plot(c.index, dv, ".", ms=3, color=C_LATE,
                  label=f"wolumen BTC: {int((dv.abs() < 1e-9).sum())}/{len(c)} dni = 0 (±1e-9)")
    ax[1, 2].axhline(0, color="black", lw=0.6)
    ax[1, 2].set_title("Lokalne 1m → doba vs API 1d (dni z pełnym pokryciem): różnica %\n"
                       "n lokalne = transakcje na książce + ADL + netting (definicja API)", fontsize=9)
    ax[1, 2].legend(fontsize=7); _datefmt(ax[1, 2], "%Y-%m", 7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ---------------------------------------------------------------- orchestration
def windows(first_full_day: pd.Timestamp, end: pd.Timestamp) -> dict:
    D = pd.Timedelta(days=1)
    return {"first7": (first_full_day, first_full_day + 7 * D), "first30": (first_full_day, first_full_day + 30 * D),
            "last30": (end - 30 * D, end), "last7": (end - 7 * D, end)}


def git_commit() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.REPO_ROOT, capture_output=True,
                           text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=config.REPO_ROOT,
                               capture_output=True, text=True).stdout.strip()
        return h + ("+uncommitted-src" if dirty else "")
    except OSError:
        return "unknown"


def run(no_fetch: bool = False) -> int:
    rep, fig, tab = out_dirs()
    raw, meta = load()
    chk = checks(raw)
    b = derive(raw)
    first_src = b.minute_start[b.status.ne("before_first_source")].iloc[0]
    first_trade = b.minute_start[b.is_trade].iloc[0]
    last_src = b.minute_start[b.status.ne("after_last_source")].iloc[-1]
    end = (last_src + pd.Timedelta(minutes=1)).floor("D")  # freeze: last complete UTC day
    tail = b[(b.minute_start >= end) & (b.minute_start <= last_src)]
    A = b[(b.minute_start >= first_src) & (b.minute_start < end)].copy()
    meta.update({"first_source_minute": str(first_src), "first_trade_minute": str(first_trade),
                 "last_source_minute": str(last_src), "analysis_end_exclusive": str(end),
                 "unready_tail": {"from": str(end), "source_minutes": int(len(tail)),
                                  "after_last_source_minutes": int(b.status.eq("after_last_source").sum())},
                 "event_filter": "market-2: ordinary_trade + liquidation_on_book (+unknown, flagged); backstop, ADL, "
                                 "vault netting excluded and counted", "analysis_commit": git_commit(),
                 "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "checks": chk})
    first_full = first_src.ceil("D")
    win = windows(first_full, end)

    def sub(s, e):
        return A[(A.minute_start >= s) & (A.minute_start < e)]

    rows = {"first_day_partial": metrics(sub(first_src, first_full), int((first_full - first_src) / pd.Timedelta(minutes=1)))}
    for k, (s, e) in win.items():
        rows[k] = metrics(sub(s, e), int((e - s) / pd.Timedelta(minutes=1)))
    rows["full_range"] = metrics(A, len(A))
    wt = pd.DataFrame(rows).T
    wt.insert(0, "end_exclusive", [str(first_full)] + [str(e) for _, e in win.values()] + [str(end)])
    wt.insert(0, "start", [str(first_src)] + [str(s) for s, _ in win.values()] + [str(first_src)])
    wt.to_csv(tab / "windows.csv", index_label="window")

    d = daily(A)
    d["tick_p50"] = A.groupby("day").tick_bps.median()
    mrows = {}
    for mth, x in A.groupby("month"):
        p = pd.Period(mth)
        s, e = max(p.start_time.tz_localize("UTC"), first_src), min((p + 1).start_time.tz_localize("UTC"), end)
        mrows[mth] = metrics(x, int((e - s) / pd.Timedelta(minutes=1)))
        mrows[mth]["partial_month"] = bool(s > p.start_time.tz_localize("UTC") or e < (p + 1).start_time.tz_localize("UTC"))
    mon = pd.DataFrame(mrows).T
    mon.to_csv(tab / "monthly.csv", index_label="month")
    d.to_csv(tab / "daily.csv", index_label="day", float_format="%.6g")

    # source boundaries
    sb = A.dropna(subset=["source"]).copy()
    ch = sb.source.ne(sb.source.shift())
    bounds = [(r.minute_start.tz_localize(None), r.source) for r in sb[ch].itertuples()][1:]
    src_cmp = []
    for t, name in bounds:
        tt = pd.Timestamp(t, tz="UTC")
        for lab, s, e in (("7d_before", tt - pd.Timedelta(days=7), tt), ("7d_after", tt, tt + pd.Timedelta(days=7))):
            m = metrics(sub(s, e), int((e - s) / pd.Timedelta(minutes=1)))
            src_cmp.append({"boundary": str(t), "to_source": name, "window": lab,
                            **{k: m[k] for k in ("coverage", "trades_min_p50", "trades_min_mean", "vol_btc_min_p50",
                                                 "avg_trade_btc_aggregate", "share_1_trade", "flat_share",
                                                 "close_unchanged_share", "range_bps_p50", "absret_bps_p50")}})
    pd.DataFrame(src_cmp).to_csv(tab / "source_boundaries.csv", index=False)

    an = pick_anomalies(A)
    qh = quiet_hours(A, win)
    qh.to_csv(tab / "quiet_hours.csv", index=False)
    # the first (partial) day is a Saturday from 10:50: compare with the same clock hours on other Saturdays
    sat = []
    t0 = first_trade - first_trade.floor("D")
    for key in ("first30", "last30"):
        s_, e_ = win[key]
        x = A[(A.minute_start >= s_) & (A.minute_start < e_) & (A.minute_start.dt.day_of_week == first_trade.day_of_week)
              & ((A.minute_start - A.minute_start.dt.floor("D")) >= t0)]
        for dd, y in x.groupby("day"):
            sat.append({"window": key, "day": str(dd.date()), "vol_btc_min_p50": float(y.volume_btc_obs.median()),
                        "trades_min_p50": float(y.trade_count_obs.median()), "range_bps_p50": float(y.range_bps.median()),
                        "range_le1tick_share": float((y.range_ticks[y.is_trade] <= 1).mean()),
                        "close_unchanged_share": float(y.close_unchanged.dropna().astype(float).mean())})
    y = sub(first_trade, first_full)
    sat.insert(0, {"window": "first_day", "day": str(first_trade.date()), "vol_btc_min_p50": float(y.volume_btc_obs.median()),
                   "trades_min_p50": float(y.trade_count_obs.median()), "range_bps_p50": float(y.range_bps.median()),
                   "range_le1tick_share": float((y.range_ticks[y.is_trade] <= 1).mean()),
                   "close_unchanged_share": float(y.close_unchanged.dropna().astype(float).mean())})
    sat = pd.DataFrame(sat)
    sat.to_csv(tab / "first_day_vs_same_weekday_hours.csv", index=False)
    crash = A[(A.day == pd.Timestamp(CRASH_DAY))]
    an.to_csv(tab / "anomalies.csv", index=False)
    top_ret = A.loc[A.ret_bps.abs().nlargest(10).index, ["minute_start", "ret_bps", "gap_oc_bps", "range_bps",
                                                         "volume_btc", "trade_count", "n_liq_book", "source"]]
    top_ret.to_csv(tab / "top_abs_returns.csv", index=False)

    # flat / unchanged runs, whole range
    fr = runs(A.flat, ~A.is_trade)
    cr = runs(A.close_unchanged.astype(float).fillna(0) > 0, ~A.pair_ok)
    longest = []
    f = (A.close_unchanged.astype(float).fillna(0) > 0).values & A.pair_ok.values
    e = np.flatnonzero(np.diff(np.r_[0, f.astype(int), 0]))
    if len(e):
        lens = e[1::2] - e[::2]
        for i in np.argsort(-lens)[:5]:
            longest.append({"start": str(A.minute_start.iloc[e[::2][i]]), "pairs": int(lens[i]),
                            "price": float(A.close.iloc[e[::2][i]]),
                            "trades_in_run": int(A.trade_count.iloc[e[::2][i]:e[1::2][i]].sum())})

    # API daily
    api, api_info = fetch_api_daily(no_fetch)
    am = api_monthly(api)
    am.to_csv(tab / "api_daily_monthly.csv", index_label="month", float_format="%.6g")
    checkpoints = {"2023-03": (106.5462, 15.7731), "2023-06": (29.269495, 1.8328), "2024-10": (7024.23017, 40.6132),
                   "2025-03": (28788.0383, 243.9255), "2026-10": (27861.98697, 189.9840)}
    cp = [{"month": k, "given_median_btc_day": v[0], "recomputed_median_btc_day": float(am.loc[k, "volume_btc_median_day"]),
           "given_trades_per_min": v[1], "recomputed_trades_per_min": float(am.loc[k, "trades_per_min_mean"]),
           "days": int(am.loc[k, "days"])} for k, v in checkpoints.items() if k in am.index]
    # API daily vs local daily aggregates (API v/n: all trades except backstops; local main: book trades incl.
    # on-book liquidations, excluding ADL/netting/backstop -> add ADL + netting counts for n)
    api_d = api.set_index("day")
    cmp_d = pd.DataFrame({"api_v": api_d.v, "api_n": api_d.n}).join(
        pd.DataFrame({"local_v": d.volume_btc, "local_n": d.trades, "adl": d.adl, "netting": d.vault_netting,
                      "coverage": d.coverage}), how="inner")
    cmp_d["local_n_api_def"] = cmp_d.local_n + cmp_d.adl + cmp_d.netting
    cmp_d["full_day"] = cmp_d.coverage >= 0.999
    cmp_d.to_csv(tab / "api_vs_local_daily.csv", index_label="day", float_format="%.6g")
    cf = cmp_d[cmp_d.full_day]
    api_cmp = {"days_compared": int(len(cmp_d)), "full_coverage_days": int(len(cf)),
               "n_rel_diff_quantiles": (cf.local_n_api_def / cf.api_n - 1).quantile([0, 0.01, 0.5, 0.99, 1]).to_dict(),
               "n_exact_match_days": int((cf.local_n_api_def == cf.api_n).sum()),
               "v_rel_diff_quantiles": (cf.local_v / cf.api_v - 1).quantile([0, 0.01, 0.5, 0.99, 1]).to_dict()}
    gap_days = cmp_d[~cmp_d.full_day]
    api_cmp["gap_days_n_rel_diff_median"] = float((gap_days.local_n_api_def / gap_days.api_n - 1).median()) if len(gap_days) else None
    early_api = api[(api.day >= pd.Timestamp(first_full.tz_localize(None))) &
                    (api.day < pd.Timestamp(win["first30"][1].tz_localize(None)))]
    low_days = api.nsmallest(10, "v")[["day", "v", "n", "range_bps", "c"]]

    # figures
    fig_overview(d, mon.assign(daily_volume_btc_p50=mon.daily_volume_btc_p50.astype(float),
                               daily_trades_p50=mon.daily_trades_p50.astype(float), flat_share=mon.flat_share.astype(float)),
                 bounds, fig / "01_overview_daily.png")
    fig_first_day(b, first_trade, fig / "02_first_hours_day.png")
    fig_first_week_month(A, win, fig / "03_first_week_month.png")
    fig_compare(A, win, fig / "04_first30_vs_last30.png")
    fig_anomalies(A, an, fig / "05_anomalies.png")
    fig_quiet(A, qh, fig / "08_quiet_hours.png")
    fig_seasonality(A, win, fig / "06_hour_weekday.png")
    fig_api(api, am, cmp_d, pd.Timestamp(first_trade.tz_localize(None)), fig / "07_api_daily_since_2023.png")

    res = {"meta": meta, "windows": wt.drop(columns=["start", "end_exclusive"]).to_dict("index"),
           "windows_range": {k: [str(s), str(e)] for k, (s, e) in win.items()},
           "source_boundaries": [(str(t), n) for t, n in bounds], "source_boundary_metrics": src_cmp,
           "runs": {"flat_runs": int(len(fr)), "flat_run_max": int(fr.max()) if len(fr) else 0,
                    "flat_run_len_counts": pd.Series(fr).value_counts().sort_index().head(10).to_dict(),
                    "unchanged_close_runs": int(len(cr)), "unchanged_close_run_max_pairs": int(cr.max()) if len(cr) else 0,
                    "unchanged_close_len_counts": pd.Series(cr).value_counts().sort_index().head(10).to_dict(),
                    "longest_unchanged_close": longest},
           "crash_day": {"day": CRASH_DAY, "max_range_bps": float(crash.range_bps.max()),
                         "max_abs_ret_bps": float(crash.ret_bps.abs().max()), "liq_book_trades": int(crash.n_liq_book.sum()),
                         "adl": int(crash.n_adl.sum()), "backstop": int(crash.n_backstop_transfer.sum()),
                         "gap_minutes": int(crash.is_gap.sum()), "volume_btc": float(crash.volume_btc.sum())},
           "anomalies": an.astype(str).to_dict("records"), "quiet_hours": qh.astype(str).to_dict("records"),
           "first_day_vs_same_weekday_hours": sat.to_dict("records"), "top_abs_returns": top_ret.astype(str).to_dict("records"),
           "api": api_info, "api_checkpoints": cp, "api_vs_local": api_cmp,
           "api_first30_window": {"median_v": float(early_api.v.median()), "trades_per_min": float(early_api.n.sum() / (len(early_api) * 1440))},
           "api_lowest_volume_days": low_days.astype(str).to_dict("records"),
           "api_monthly": am.reset_index().astype({"month": str}).to_dict("records"),
           "gap_minutes_by_kind": A[A.is_gap].gap_kind.value_counts().to_dict(),
           "gap_weekday_counts": A[A.is_gap].minute_start.dt.day_name().value_counts().to_dict(),
           "monthly": mon.rename_axis("month").reset_index().to_dict("records")}
    atomic_write_json(json.loads(json.dumps(res, default=str)), config.manifests_dir() / "ohlcv_time_profile.json")
    from . import ohlcv_profile_report
    ohlcv_profile_report.write(res, rep / f"{NAME}.md")
    log.info("ohlcv profile written: %s", rep / f"{NAME}.md")
    return 0
