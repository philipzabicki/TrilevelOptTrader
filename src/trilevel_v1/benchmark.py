"""Deterministic control benchmark (stage 4): FLAT, HOLD_LONG and HOLD_SHORT over a frozen range.
It checks position/fee/funding/equity accounting and gives a reference for the Oracle; it is not a
strategy and not a performance claim.

Contract (user decisions 2026-11-04):
  * one entry at the OPEN of the first valid bar of the range, one exit at the CLOSE of the last valid
    completed bar; both chosen from data availability before any result; no signal, no look-ahead;
  * entry size from the existing 1x sizing (`sizing.max_increase_qty`) with the dated entry fee rate as
    the fee reserve and the fixed slippage (default 0) as the slippage reserve, rounded down to the
    lot: q_abs <= equity0 / (entry_px * (1 + f_entry)); the signed q is then constant until the exit;
  * no execution-liquidity limit and no market impact; fees: taker from the dated schedule per fill;
  * perpetual accounting (no spot cash flows): cash changes only by fees, funding and realised PnL;
    equity = cash + q * (valuation - entry_px); valuation = last traded close (declared mark proxy);
  * funding: one cashflow per settlement strictly inside (entry_time, exit_time):
    -q * reference_px * rate; reference = newest asset_ctxs oracle snapshot <= settlement with age
    <= max age, else (declared approximation) the close of the last completed trade bar with
    minute_end <= settlement; never a later price; no price -> unpriced (not zero);
  * entry/exit boundary: the entry trade happens at an unknown ms inside the entry minute and the exit
    trade at an unknown ms inside the exit minute; a settlement inside either minute is ambiguous, so the
    entry moves to the next / the exit to the previous valid minute (same range for both directions);
  * gaps: no trade at an invented price; the position and settlements persist; the valuation carries
    the last close flagged `stale`, the strict path is NaN there."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from hlhist.fees import AccountState

from . import costs
from .config import V1Config
from .sim import _apply_fill
from .sizing import Account, liquidation_estimate, max_increase_qty

NS_MIN = 60_000_000_000
SCENARIOS = ("FLAT", "HOLD_LONG", "HOLD_SHORT")
LEDGER_COLS = ["scenario", "event_time", "event_type", "qty_before", "qty_after", "fill_price", "price_source",
               "fee_rate", "fee_amount", "funding_rate", "funding_reference_price", "funding_cashflow",
               "realized_pnl_delta", "cash_after", "unrealized_pnl", "equity", "valuation_price", "valuation_age_s",
               "quality_flags"]


@dataclass(frozen=True)
class BenchmarkConfig:
    equity0: float = 10_000.0
    slippage_bps: float = 0.0            # optional fixed cost through worse fill prices (not a liquidity model)
    market_impact_bps: float = 0.0       # V1 ignores own market impact; anything else is refused
    fee_role: str = "taker"
    fee_policy: str = "raise"            # a fill in an uncertain fee window must be priced explicitly
    oracle_max_age_s: float = 300.0
    sz_decimals: int = 5
    maintenance_margin_rate: float = V1Config.maintenance_margin_rate

    def __post_init__(self):
        if self.market_impact_bps != 0:
            raise ValueError("V1 control benchmark ignores market impact (market_impact_bps must be 0)")
        if self.equity0 <= 0 or self.slippage_bps < 0:
            raise ValueError("equity0 > 0 and slippage_bps >= 0 required")

    def as_dict(self) -> dict:
        return asdict(self)


def _ns(s) -> np.ndarray:
    return pd.DatetimeIndex(s).as_unit("ns").asi8


def valid_bars(bars: pd.DataFrame) -> np.ndarray:
    """Bars with a real traded OHLC (status trades, quality valid). Flat candles are valid observations."""
    return (bars["status"].eq("trades") & bars["quality"].eq("valid")).values


def select_window(bars: pd.DataFrame, settle_ns: np.ndarray) -> dict:
    """Entry bar (filled at its open) and exit bar (filled at its close) from data availability only."""
    v = np.flatnonzero(valid_bars(bars))
    if len(v) < 2:
        raise ValueError("need at least two valid bars")
    t = _ns(bars["minute_start"])
    s = np.sort(settle_ns)

    def ambiguous(i):
        return bool(np.any((s >= t[i]) & (s < t[i] + NS_MIN)))

    a, b = 0, len(v) - 1
    moved = {"entry": 0, "exit": 0}
    while a < b and ambiguous(v[a]):
        a += 1
        moved["entry"] += 1
    while b > a and ambiguous(v[b]):
        b -= 1
        moved["exit"] += 1
    e, x = int(v[a]), int(v[b])
    return {"entry_idx": e, "exit_idx": x, "entry_time_ns": int(t[e]), "exit_time_ns": int(t[x] + NS_MIN),
            "entry_bar": pd.Timestamp(t[e], tz="UTC"), "exit_bar": pd.Timestamp(t[x], tz="UTC"),
            "moved_for_settlement_ambiguity": moved}


def funding_reference(settle_ns: np.ndarray, oracle: pd.DataFrame, bars: pd.DataFrame,
                      max_age_s: float = 300.0) -> pd.DataFrame:
    """Per settlement: oracle snapshot (<= settlement, age <= max) else last completed trade-bar close."""
    o = costs.oracle_at(oracle, settle_ns, pd.Timedelta(seconds=max_age_s))
    tb = bars[valid_bars(bars)]
    end_ns = _ns(tb["minute_start"]) + NS_MIN
    j = np.searchsorted(end_ns, settle_ns, side="right") - 1   # last bar whose minute ended <= settlement
    ok = j >= 0
    jj = np.clip(j, 0, None)
    closes = np.r_[tb["close"].values, np.nan]                  # sentinel keeps indexing valid with no bars
    ends = np.r_[end_ns, 0]
    proxy = np.where(ok, closes[jj], np.nan)
    proxy_age = np.where(ok, (settle_ns - ends[jj]) / 1e9, np.nan)
    use_o = o["oracle_px"].notna().values
    src = np.where(use_o, "oracle_snapshot", np.where(ok, "trade_close_proxy", "no_price"))
    return pd.DataFrame({"settlement_ns": settle_ns, "oracle_px": o["oracle_px"].values,
                         "oracle_age_s": o["oracle_age_s"].values, "proxy_px": proxy, "proxy_age_s": proxy_age,
                         "proxy_bar_ns": np.where(ok, ends[jj] - NS_MIN, np.iinfo(np.int64).min),
                         "ref_px": np.where(use_o, o["oracle_px"].values, proxy), "price_source": src,
                         # the proxy minute is not the one right before the settlement (source gap in between)
                         "proxy_after_gap": (src == "trade_close_proxy") & (proxy_age > 60.0)})


def expected_hourly_missing(funding_ns: np.ndarray, start_ns: int, end_ns: int) -> list[pd.Timestamp]:
    """Hourly-era check: every full hour strictly inside (start, end) should have one settlement record."""
    hours = pd.date_range(pd.Timestamp(start_ns, tz="UTC").ceil("h"), pd.Timestamp(end_ns, tz="UTC"), freq="h")
    hours = hours[(hours.asi8 > start_ns) & (hours.asi8 < end_ns)]
    have = pd.DatetimeIndex(pd.to_datetime(funding_ns, utc=True)).floor("h")
    return list(hours.difference(have))


def run_scenario(name: str, bars: pd.DataFrame, funding: pd.DataFrame, ref: pd.DataFrame, win: dict,
                 cfg: BenchmarkConfig) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """bars: frozen range (all minute statuses); funding: time (ms), funding_rate_f64; ref: funding_reference
    for the same settlements. Returns (ledger, minute path, summary)."""
    if name not in SCENARIOS:
        raise ValueError(name)
    bars = bars.reset_index(drop=True)
    t = _ns(bars["minute_start"])
    is_trade = valid_bars(bars)
    close_obs = np.where(is_trade, bars["close"].values, np.nan)
    val = pd.Series(close_obs).ffill().values                      # last observed close (stale on gaps)
    val_age = (t - pd.Series(np.where(is_trade, t, np.nan)).ffill().values) / 1e9
    f_ns = funding["time"].values.astype("int64") * 1_000_000
    f_rate = funding["funding_rate_f64"].values
    acct = Account(cfg.equity0)
    rows: list[dict] = []
    side = {"HOLD_LONG": 1, "HOLD_SHORT": -1}.get(name, 0)
    e, x = win["entry_idx"], win["exit_idx"]
    t0, t1 = win["entry_time_ns"], win["exit_time_ns"]
    q = 0.0
    entry_px = exit_px = np.nan
    fees = [0.0, 0.0]
    rates = [np.nan, np.nan]
    realized = 0.0
    fund = pd.DataFrame(columns=["settlement_ns", "rate", "cashflow"])

    def row(ts, typ, qb, qa, **kw):
        upx = kw.pop("valuation_price", np.nan)
        unreal = acct.pos().qty * (upx - acct.pos().entry_px) if acct.pos().qty else 0.0
        r = dict.fromkeys(LEDGER_COLS, np.nan)
        r.update(scenario=name, event_time=pd.Timestamp(ts, tz="UTC"), event_type=typ, qty_before=qb, qty_after=qa,
                 cash_after=acct.collateral, unrealized_pnl=unreal, equity=acct.collateral + unreal,
                 valuation_price=upx, quality_flags="", price_source="")
        r.update(kw)
        rows.append(r)

    row(t[0], "start", 0.0, 0.0, valuation_price=val[0] if not np.isnan(val[0]) else np.nan,
        price_source="last_trade_close")
    if side:
        b_side = "B" if side > 0 else "A"
        k = cfg.slippage_bps / 1e4
        entry_px = bars["open"].values[e] * (1 + k * side)           # buy pays more, sell receives less
        ts_e = pd.Timestamp(t0, tz="UTC")
        rates[0] = costs.fill_fee(ts_e, 1.0, entry_px, cfg.fee_role, AccountState(), cfg.fee_policy).rate
        scfg = V1Config(sz_decimals=cfg.sz_decimals, fee_reserve_rate=rates[0], slippage_reserve_bps=0.0,
                        maintenance_margin_rate=cfg.maintenance_margin_rate)
        q = side * max_increase_qty(acct, b_side, entry_px, scfg)
        if q == 0:
            raise ValueError("equity too small for one lot")
        fr = costs.fill_fee(ts_e, q, entry_px, cfg.fee_role, AccountState(), cfg.fee_policy)
        fees[0] = fr.amount
        _apply_fill(acct, q, entry_px, fees[0])
        row(t0, "fill_entry", 0.0, q, fill_price=entry_px, price_source="bar_open" + ("+slippage" if k else ""),
            fee_rate=fr.rate, fee_amount=fees[0], realized_pnl_delta=0.0, valuation_price=entry_px,
            valuation_age_s=0.0, quality_flags=f"fee:{fr.status}:{fr.version}")
        # funding settlements strictly inside the holding interval
        m = (f_ns > t0) & (f_ns < t1)
        r = ref[m].reset_index(drop=True)
        pay = -q * r["ref_px"].values * f_rate[m]
        priced = ~np.isnan(pay)
        rows.append(_funding_block(name, f_ns[m], f_rate[m], r, pay, priced, q, acct))
        if len(pay):
            acct.collateral = float(rows[-1]["cash_after"].iloc[-1])
        fund = pd.DataFrame({"settlement_ns": f_ns[m], "rate": f_rate[m], "cashflow": np.where(priced, pay, np.nan),
                             "price_source": r.price_source.values})
        # exit at the close of the exit bar
        exit_px = bars["close"].values[x] * (1 - k * side)            # closing long sells, closing short buys
        ts_x = pd.Timestamp(t1, tz="UTC") - pd.Timedelta(milliseconds=1)   # last trade of the exit minute
        fr = costs.fill_fee(ts_x, q, exit_px, cfg.fee_role, AccountState(), cfg.fee_policy)
        fees[1], rates[1] = fr.amount, fr.rate
        realized = _apply_fill(acct, -q, exit_px, fees[1])
        row(t1, "fill_exit", q, 0.0, fill_price=exit_px, price_source="bar_close" + ("+slippage" if k else ""),
            fee_rate=fr.rate, fee_amount=fees[1], realized_pnl_delta=realized, valuation_price=exit_px,
            valuation_age_s=0.0, quality_flags=f"fee:{fr.status}:{fr.version}")
    row(t[-1] + NS_MIN, "end", 0.0, 0.0, valuation_price=val[-1], price_source="last_trade_close")
    frames, buf = [], []
    for p in rows:                     # single-event dict rows + the columnar funding block
        if isinstance(p, dict):
            buf.append(p)
        else:
            frames += [pd.DataFrame(buf), p]
            buf = []
    ledger = pd.concat([f for f in frames + [pd.DataFrame(buf)] if len(f)], ignore_index=True)[LEDGER_COLS]

    # ---- minute path (valuation at each minute close)
    qty = np.zeros(len(t))
    if side:
        qty[e:x] = q                     # open from the entry minute's open to the exit minute's close
    cash = np.full(len(t), cfg.equity0)
    if side:
        mend = t + NS_MIN
        cum_f = np.concatenate([[0.0], np.cumsum(np.nan_to_num(fund.cashflow.values))])
        nf = np.searchsorted(fund.settlement_ns.values, mend, side="left")   # settlements before minute end
        cash = cfg.equity0 + cum_f[nf]
        cash[e:] -= fees[0]
        cash[x:] += realized - fees[1]
    unreal = np.where(qty != 0, qty * (val - entry_px), 0.0)
    equity = cash + unreal
    stale = ~is_trade
    path = pd.DataFrame({"minute_start": bars["minute_start"].array, "qty": qty, "valuation_price": val,
                         "valuation_age_s": val_age, "stale": stale, "cash": cash, "unrealized_pnl": unreal,
                         "equity": equity, "equity_strict": np.where(stale, np.nan, equity)})
    path["realized_pnl_cum"] = np.where(np.arange(len(t)) >= x, realized, 0.0) if side else 0.0
    path["gross_leverage"] = np.where((qty != 0) & (equity > 0), np.abs(qty * val) / equity, np.nan)
    # adverse intrabar trade price (low for long, high for short): diagnostic only, not the venue mark
    adv = np.where(qty > 0, bars["low"].values, np.where(qty < 0, bars["high"].values, np.nan))
    path["equity_adverse_intrabar"] = np.where(qty != 0, cash + qty * (adv - entry_px), np.nan)
    mm = cfg.maintenance_margin_rate * np.abs(qty) * val
    path["margin_breach_close"] = (qty != 0) & (equity <= mm)
    peak = pd.Series(path.equity_strict).cummax().ffill().values
    path["drawdown"] = path.equity_strict / peak - 1

    fsum = float(np.nansum(fund.cashflow.values)) if len(fund) else 0.0
    n_set = len(fund)
    n_unpriced = int(fund.cashflow.isna().sum()) if n_set else 0
    missing_rates = expected_hourly_missing(f_ns, t0, t1) if side else []
    dd_i = int(np.nanargmin(path.drawdown.values)) if side else 0
    summ = {"scenario": name, "equity0": cfg.equity0, "entry_bar": str(win["entry_bar"]) if side else None,
            "exit_bar": str(win["exit_bar"]) if side else None, "entry_fill_px": entry_px, "exit_fill_px": exit_px,
            "qty_btc": q, "entry_notional": abs(q) * entry_px if side else 0.0,
            "entry_exposure_after_fee": abs(q) * entry_px / (cfg.equity0 - fees[0]) if side else 0.0,
            "entry_fee_rate": rates[0], "exit_fee_rate": rates[1], "fee_entry": fees[0], "fee_exit": fees[1],
            "fees": fees[0] + fees[1], "price_pnl": realized, "funding_net": fsum,
            "equity_final": acct.collateral, "net_return": acct.collateral / cfg.equity0 - 1,
            "max_drawdown_close": float(np.nanmin(path.drawdown.values)) if side else 0.0,
            "max_drawdown_at": str(path.minute_start.iloc[dd_i]) if side else None,
            "min_equity_close": float(np.nanmin(path.equity_strict.values)),
            "min_equity_adverse_intrabar": float(np.nanmin(path.equity_adverse_intrabar.values)) if side else None,
            "max_gross_leverage_close": float(np.nanmax(path.gross_leverage.values)) if side else 0.0,
            "margin_breach_minutes_close": int(path.margin_breach_close.sum()),
            "equity_nonpositive_minutes": int((path.equity <= 0).sum()),
            "stale_minutes_in_position": int((stale & (qty != 0)).sum()),
            "settlements_in_position": n_set, "settlements_unpriced": n_unpriced,
            "settlements_missing_rate": len(missing_rates), "missing_rate_hours": [str(h) for h in missing_rates],
            "liquidation_estimate_at_entry": _liq(q, entry_px, cfg.equity0 - fees[0], cfg) if side else None}
    summ["accounting_residual"] = summ["equity_final"] - (cfg.equity0 + realized - summ["fees"] + fsum)
    summ["path_vs_ledger_final"] = float(equity[-1] - acct.collateral)
    summ["funding_status"] = ("NOT_APPLICABLE" if not side else
                              "COMPLETE_UNDER_DECLARED_APPROXIMATION" if n_unpriced == 0 and not missing_rates
                              else "PARTIAL")
    return ledger, path, summ


def _funding_block(name: str, ts_ns: np.ndarray, rate: np.ndarray, r: pd.DataFrame, pay: np.ndarray,
                   priced: np.ndarray, q: float, acct: Account) -> pd.DataFrame:
    """Ledger rows of all settlements in the position, built column-wise. Cash is the sequential running
    sum (np.cumsum adds in order, like the former per-event loop; an unpriced event adds exactly 0.0)."""
    n = len(ts_ns)
    cash = np.cumsum(np.r_[acct.collateral, np.where(priced, pay, 0.0)])[1:]
    entry = acct.pos().entry_px
    unreal = q * (r["proxy_px"].values - entry) if q else np.zeros(n)
    src = r["price_source"].values.astype(str)
    is_proxy = src == "trade_close_proxy"
    is_oracle = src == "oracle_snapshot"
    after_gap = r["proxy_after_gap"].values.astype(bool)
    age = np.where(is_oracle, r["oracle_age_s"].values, r["proxy_age_s"].values)
    age_txt = np.char.add("ref_age_s=", np.char.mod("%.1f", age))
    parts = [np.where(is_proxy, "proxy_price", ""), np.where(is_proxy & after_gap, "proxy_after_gap", ""),
             np.where(~priced, "unpriced", ""), np.where(is_oracle | priced, age_txt, "")]
    flags = parts[0]
    for p in parts[1:]:
        flags = np.where((flags != "") & (p != ""), np.char.add(np.char.add(flags, ";"), p), np.char.add(flags, p))
    out = pd.DataFrame({c: np.full(n, np.nan) for c in LEDGER_COLS})
    out["scenario"] = name
    out["event_time"] = pd.to_datetime(ts_ns, utc=True)
    out["event_type"] = "funding"
    out["qty_before"] = q
    out["qty_after"] = q
    out["price_source"] = src
    out["funding_rate"] = rate
    out["funding_reference_price"] = r["ref_px"].values
    out["funding_cashflow"] = np.where(priced, pay, np.nan)
    out["cash_after"] = cash
    out["unrealized_pnl"] = unreal
    out["equity"] = cash + unreal
    out["valuation_price"] = r["proxy_px"].values        # last close before the settlement
    out["valuation_age_s"] = r["proxy_age_s"].values
    out["quality_flags"] = flags.astype(object)
    return out


def _liq(q: float, px: float, cash: float, cfg: BenchmarkConfig) -> dict:
    """Existing single-position estimate on the trade-price proxy at entry (no funding path, no tiers)."""
    a = Account(cash)
    a.pos().qty, a.pos().entry_px = q, px
    d = liquidation_estimate(a, {"BTC": px}, V1Config(maintenance_margin_rate=cfg.maintenance_margin_rate))
    return {"liq_px_trade_proxy": d.get("liq_px"), "mmr": d["mmr"]}


def run_all(bars: pd.DataFrame, funding: pd.DataFrame, oracle: pd.DataFrame, cfg: BenchmarkConfig) -> dict:
    funding = funding.sort_values("time").reset_index(drop=True)
    f_ns = funding["time"].values.astype("int64") * 1_000_000
    win = select_window(bars, f_ns)
    ref = funding_reference(f_ns, oracle, bars, cfg.oracle_max_age_s)
    out = {"window": win, "ref": ref, "ledger": [], "path": {}, "summary": {}}
    for s in SCENARIOS:
        led, path, summ = run_scenario(s, bars, funding, ref, win, cfg)
        out["ledger"].append(led)
        out["path"][s] = path
        out["summary"][s] = summ
    out["ledger"] = pd.concat(out["ledger"], ignore_index=True)
    out["digest"] = ledger_digest(out["ledger"])
    return out


def market_arrays(bars: pd.DataFrame, funding: pd.DataFrame, oracle: pd.DataFrame,
                  max_age_s: float = 300.0) -> dict:
    """pandas -> NumPy boundary for the Oracle V1 stack (trilevel_v1.market): the frozen bars as plain arrays
    and the funding reference price of every settlement from the verified `funding_reference` (oracle
    snapshot <= settlement with age <= max, else the last completed trade-bar close). Nothing is filled:
    OHLC of non-valid minutes stay NaN."""
    funding = funding.sort_values("time").reset_index(drop=True)
    f_ns = funding["time"].values.astype("int64") * 1_000_000
    ref = funding_reference(f_ns, oracle, bars, max_age_s)
    src = ref["price_source"].values.astype(str)
    out = {"t_ns": _ns(bars["minute_start"]), "valid": valid_bars(bars).astype(bool),
           "settle_ns": f_ns, "rate": funding["funding_rate_f64"].values.astype(np.float64),
           "ref_px": ref["ref_px"].values.astype(np.float64),
           "ref_src": np.select([src == "oracle_snapshot", src == "trade_close_proxy"], [0, 1], 2).astype(np.int8),
           "ref_after_gap": ref["proxy_after_gap"].values.astype(bool)}
    for c in ("open", "high", "low", "close", "volume_btc", "taker_buy_volume_btc", "trade_count"):
        out[c] = bars[c].astype("float64").to_numpy(na_value=np.nan)
    return out


def ledger_digest(ledger: pd.DataFrame) -> str:
    """Stable hash of the ledger values (reproducibility check)."""
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(ledger.astype(str), index=False).values.tobytes())
    return h.hexdigest()[:16]
