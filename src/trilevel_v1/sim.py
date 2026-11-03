"""Minimal bar-level simulation harness to exercise data -> sizing -> costs -> PnL end to end.
It is an integration fixture, not a strategy and not a performance claim.

Execution model (declared before any result):
  * a decision uses only bars closed at t (target exposure in [-1, 1] of the 1x cap);
  * the order executes at the open of the next executable bar (status 'trades') at
    open * (1 +/- slippage_bps); never at the bar high/low;
  * risk-increasing orders carry a protection price (decision close +/- slippage reserve) and are
    cancelled if the next open is beyond it or if the next bar is not executable (the decision went
    stale); at execution the post-fill state is re-checked at the execution open (incl. fee and
    slippage reserve) and the order is clipped or cancelled, so a fill never leaves gross > cap at the
    fill price; reduce-only (drift) orders wait for the next executable bar;
  * while bars are unusable (gaps) no decision is taken; minutes with an open position inside a gap
    are flagged `path_uncertain` (stops/targets cannot be verified there);
  * mark price proxy = last traded close (the venue mark is oracle based: declared approximation);
  * fees: taker on every fill from the dated schedule; funding: hlhist funding records priced with
    the newest oracle snapshot <= settlement (max age 5 min) else 'no_price' (counted, not zero)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from hlhist.fees import AccountState

from . import costs, features
from .config import V1Config
from .sizing import (Account, Order, check_order, drift_order, floor_lot, gross_leverage, liquidation_estimate,
                     max_increase_qty, protection_px)


@dataclass
class SimResult:
    log: pd.DataFrame
    fills: pd.DataFrame
    funding: pd.DataFrame
    summary: dict = field(default_factory=dict)


def _apply_fill(acct: Account, qty: float, px: float, fee: float) -> float:
    """Signed qty fill; returns realised PnL. PnL comes from quantity only (no leverage multiplier)."""
    p = acct.pos()
    realised = 0.0
    if p.qty == 0 or np.sign(p.qty) == np.sign(qty):
        new = p.qty + qty
        p.entry_px = (p.entry_px * abs(p.qty) + px * abs(qty)) / abs(new)
        p.qty = new
    else:
        closing = min(abs(qty), abs(p.qty))
        realised = closing * (px - p.entry_px) * np.sign(p.qty)
        rest = abs(qty) - closing
        p.qty += np.sign(qty) * closing
        if rest > 0:
            p.qty, p.entry_px = np.sign(qty) * rest, px
        elif p.qty == 0:
            p.entry_px = 0.0
    acct.collateral += realised - fee
    return realised


def simulate(bars: pd.DataFrame, target: pd.Series, cfg: V1Config, funding: pd.DataFrame, oracle: pd.DataFrame,
             equity0: float = 10_000.0, slippage_bps: float = 2.0, fee_policy: str = "raise",
             fee_account: AccountState = AccountState(), oracle_max_age=pd.Timedelta(minutes=5),
             rebalance_band: float = 0.05) -> SimResult:
    """rebalance_band: trade toward the target only when the change exceeds this fraction of equity
    (avoids paying fees for tiny equity-drift adjustments)."""
    bars = bars.reset_index(drop=True)
    target = target.reindex(bars.index)
    usable = features.usable(bars).values
    tradable = bars["status"].eq("trades").values
    close = features.carried_close(bars).ffill().values
    opens = bars["open"].values
    t_ns = features._ns(bars)
    f = funding.sort_values("time")
    f_ns = f["time"].values.astype("int64") * 1_000_000
    f_rate = f["funding_rate_f64"].values
    f_px = costs.oracle_at(oracle, f_ns, oracle_max_age)
    fi = int(np.searchsorted(f_ns, t_ns[0], side="left"))
    acct = Account(equity0)
    pending: Order | None = None
    logs, fills, fund_rows = [], [], []
    cum_fee = cum_fund = cum_real = 0.0
    cancelled = clipped = 0
    for i in range(len(bars)):
        # 1) execution at this bar's open
        if pending is not None and not pending.reduce_only:
            px_try = opens[i] * (1 + slippage_bps / 1e4 * (1 if pending.side == "B" else -1)) if tradable[i] else np.nan
            beyond = pending.limit_px is not None and tradable[i] and (
                px_try > pending.limit_px if pending.side == "B" else px_try < pending.limit_px)
            if not tradable[i] or beyond:
                cancelled += 1
                pending = None
            else:
                # re-check the post-fill state at the execution bar: a short top-up decided at the previous
                # close can breach the cap when the price gaps up (existing short loses equity while the
                # price limit of a sell is still satisfied); clip to the room left or cancel
                ok, _, o2 = check_order(acct, Order(pending.side, pending.qty), opens[i], cfg)
                if not ok:
                    mq = max_increase_qty(acct, pending.side, opens[i], cfg)
                    o2 = Order(pending.side, mq, False, "BTC", pending.limit_px) if mq > 0 else None
                    clipped += 1
                    if o2 is None:
                        cancelled += 1
                pending = o2
        if pending is not None and tradable[i]:
            px = opens[i] * (1 + slippage_bps / 1e4 * (1 if pending.side == "B" else -1))
            ts = pd.Timestamp(t_ns[i], tz="UTC")
            fr = costs.fill_fee(ts, pending.qty, px, "taker", fee_account, policy=fee_policy)
            fee = fr.amount if fr.amount is not None else 0.0
            lev_before = gross_leverage(acct, {"BTC": px})
            cum_real += _apply_fill(acct, pending.signed, px, fee)
            cum_fee += fee
            fills.append({"time_ns": int(t_ns[i]), "side": pending.side, "qty": pending.signed, "px": px, "fee": fee,
                          "fee_status": fr.status, "reduce_only": pending.reduce_only,
                          "gross_lev_before": lev_before, "gross_lev_after_at_fill": gross_leverage(acct, {"BTC": px})})
            pending = None
        # 2) funding settlements inside this minute (position after fills at the minute open)
        nxt = t_ns[i] + 60_000_000_000
        while fi < len(f_ns) and f_ns[fi] < nxt:
            q = acct.pos().qty
            px = f_px["oracle_px"].values[fi]
            if q == 0:
                pay, st = 0.0, "flat"
            elif np.isnan(px):
                pay, st = 0.0, "no_price"
            else:
                pay, st = -q * px * f_rate[fi], "approx_oracle_snapshot"
            acct.collateral += pay
            cum_fund += pay
            fund_rows.append({"settlement_ns": int(f_ns[fi]), "qty": q, "rate": f_rate[fi], "oracle_px": px,
                              "oracle_age_s": f_px["oracle_age_s"].values[fi], "payment": pay, "status": st})
            fi += 1
        # 3) decision at this bar's close
        mark = {"BTC": close[i]} if not np.isnan(close[i]) else None
        eq = acct.equity(mark) if mark else np.nan
        lev = gross_leverage(acct, mark) if mark else np.nan
        if usable[i] and mark:
            d = drift_order(acct, mark, cfg)
            if d is not None:
                pending = d
            elif not np.isnan(target.iloc[i]):
                want = float(np.clip(target.iloc[i], -1, 1)) * cfg.max_gross_leverage * max(eq, 0) / close[i]
                delta = floor_lot(want - acct.pos().qty, cfg.sz_decimals) if want >= acct.pos().qty else \
                    -floor_lot(acct.pos().qty - want, cfg.sz_decimals)
                if abs(delta) * close[i] > rebalance_band * max(eq, 0):
                    o = Order("B" if delta > 0 else "A", abs(delta))
                    ok, _, o2 = check_order(acct, o, close[i], cfg)
                    if not ok:  # clip to the cap instead of rejecting outright
                        mq = max_increase_qty(acct, o.side, close[i], cfg)
                        o2 = Order(o.side, mq, False, "BTC", protection_px(o.side, close[i], cfg)) if mq > 0 else None
                    pending = o2
        logs.append({"minute_start": bars["minute_start"].iloc[i], "qty": acct.pos().qty, "equity": eq,
                     "gross_leverage": lev, "collateral": acct.collateral, "cum_fee": cum_fee,
                     "cum_funding": cum_fund, "path_uncertain": (acct.pos().qty != 0) and not usable[i]})
    log = pd.DataFrame(logs)
    fl = pd.DataFrame(fills)
    fu = pd.DataFrame(fund_rows)
    last_mark = {"BTC": close[-1]}
    summary = {"equity0": equity0, "equity_end": acct.equity(last_mark), "realised_pnl": cum_real,
               "unrealised_pnl": acct.equity(last_mark) - acct.collateral, "fees": cum_fee, "funding": cum_fund,
               "n_fills": len(fl), "max_gross_lev_at_fill": float(fl.gross_lev_after_at_fill.max()) if len(fl) else 0.0,
               "max_gross_lev_logged": float(np.nanmax(log.gross_leverage.values)) if len(log) else 0.0,
               "funding_no_price_events": int((fu.status == "no_price").sum()) if len(fu) else 0,
               "path_uncertain_minutes": int(log.path_uncertain.sum()), "orders_cancelled": cancelled,
               "orders_clipped_at_execution": clipped,
               "liquidation": liquidation_estimate(acct, last_mark, cfg)}
    summary["accounting_residual"] = summary["equity_end"] - (equity0 + cum_real + summary["unrealised_pnl"]
                                                              - cum_fee + cum_fund)
    return SimResult(log, fl, fu, summary)
