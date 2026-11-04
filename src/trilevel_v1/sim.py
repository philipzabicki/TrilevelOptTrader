"""Minimal bar-level simulation harness to exercise data -> sizing -> costs -> PnL end to end.
It is an integration fixture, not a strategy and not a performance claim.

Position contract V1 (user decision 2026-11-04): single entry -> hold -> exit, no adding.
  * `signal` per bar close: +1 long, -1 short, 0 flat, NaN = no new decision (keep the state);
  * flat + signal != 0: one entry sized at 1x of equity (after fee/slippage reserve and lot rounding);
  * the BTC quantity fixed at entry stays constant until the exit: a repeated signal or equity growth
    never adds, price drift never forces a reduction (cfg.drift_reduction, off by default);
  * signal 0 -> exit (close all); opposite signal -> flip = close + new entry at the same open, both
    legs pay fees; a side disabled in the config only exits.

Execution model (declared before any result):
  * a decision uses only bars closed at t; the order executes at the open of the next executable bar
    (status 'trades') at open * (1 +/- slippage_bps); never at the bar high/low; slippage_bps is a
    fixed cost parameter, not a liquidity/market-impact model (V1 ignores execution liquidity);
  * an entry carries a protection price (decision close +/- slippage reserve) and is cancelled if the
    next open is beyond it or if the next bar is not executable (stale decision); at execution the
    entry is re-sized at the execution open (fee + slippage reserve) and clipped if needed, so an entry
    fill never exceeds 1x at the fill price; exits wait for the next executable bar;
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
from .sizing import (Account, Order, check_order, drift_order, gross_leverage, liquidation_estimate, max_increase_qty,
                     protection_px)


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


@dataclass
class _Pending:
    kind: str                      # entry | exit | flip | drift
    side: str                      # side of the order (exit/flip: closing side; entry: opening side)
    qty: float = 0.0               # entry: qty sized at the decision close; drift: reduce qty
    limit_px: float | None = None  # protection price of the (new) entry leg
    new_side: str | None = None    # flip: side of the new entry


def simulate(bars: pd.DataFrame, signal: pd.Series, cfg: V1Config, funding: pd.DataFrame, oracle: pd.DataFrame,
             equity0: float = 10_000.0, slippage_bps: float = 2.0, fee_policy: str = "raise",
             fee_account: AccountState = AccountState(), oracle_max_age=pd.Timedelta(minutes=5)) -> SimResult:
    bars = bars.reset_index(drop=True)
    signal = np.sign(signal.reindex(bars.index).astype(float)).values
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
    pending: _Pending | None = None
    logs, fills, fund_rows = [], [], []
    cum_fee = cum_fund = cum_real = 0.0
    n = {"entries": 0, "exits": 0, "flips": 0, "drift_reductions": 0, "cancelled": 0, "clipped": 0}
    allowed = {"B": cfg.allow_long, "A": cfg.allow_short}

    def fill(i: int, side: str, qty: float, kind: str):
        nonlocal cum_fee, cum_real
        px = opens[i] * (1 + slippage_bps / 1e4 * (1 if side == "B" else -1))
        fr = costs.fill_fee(pd.Timestamp(t_ns[i], tz="UTC"), qty, px, "taker", fee_account, policy=fee_policy)
        fee = fr.amount if fr.amount is not None else 0.0
        lev_before = gross_leverage(acct, {"BTC": px})
        cum_real += _apply_fill(acct, qty if side == "B" else -qty, px, fee)
        cum_fee += fee
        fills.append({"time_ns": int(t_ns[i]), "kind": kind, "side": side, "qty": qty if side == "B" else -qty,
                      "px": px, "fee": fee, "fee_status": fr.status, "reduce_only": kind != "entry",
                      "gross_lev_before": lev_before, "gross_lev_after_at_fill": gross_leverage(acct, {"BTC": px})})

    def entry_at_open(i: int, side: str, qty: float | None, limit_px: float | None):
        """Entry at open i: cancelled beyond the protection price, re-sized at the execution open."""
        px_try = opens[i] * (1 + slippage_bps / 1e4 * (1 if side == "B" else -1))
        if limit_px is not None and (px_try > limit_px if side == "B" else px_try < limit_px):
            n["cancelled"] += 1
            return
        mq = max_increase_qty(acct, side, opens[i], cfg)
        if qty is None:
            qty = mq
        elif qty > mq + 1e-12:
            qty = mq
            n["clipped"] += 1
        if qty <= 0:
            n["cancelled"] += 1
            return
        fill(i, side, qty, "entry")
        n["entries"] += 1

    for i in range(len(bars)):
        # 1) execution at this bar's open
        if pending is not None:
            if pending.kind == "entry" and not tradable[i]:
                n["cancelled"] += 1          # stale decision
                pending = None
            elif tradable[i]:
                q = acct.pos().qty
                if pending.kind == "entry":
                    entry_at_open(i, pending.side, pending.qty, pending.limit_px)
                elif pending.kind == "drift":
                    ok, _, o2 = check_order(acct, Order(pending.side, pending.qty, True), opens[i], cfg)
                    if ok:
                        fill(i, o2.side, o2.qty, "drift")
                        n["drift_reductions"] += 1
                elif q != 0:                 # exit / flip: close the whole position first
                    fill(i, "A" if q > 0 else "B", abs(q), pending.kind)
                    n["exits"] += 1
                    if pending.kind == "flip":
                        n["flips"] += 1
                        entry_at_open(i, pending.new_side, None, pending.limit_px)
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
        if usable[i] and mark and pending is None:
            q = acct.pos().qty
            sig = signal[i]
            want = "B" if sig > 0 else "A" if sig < 0 else None
            if q == 0:
                if want is not None and allowed[want]:
                    mq = max_increase_qty(acct, want, close[i], cfg)
                    if mq > 0:
                        pending = _Pending("entry", want, mq, protection_px(want, close[i], cfg))
            elif not np.isnan(sig):
                held = "B" if q > 0 else "A"
                if want is None or (want != held and not allowed[want]):
                    pending = _Pending("exit", "A" if q > 0 else "B")
                elif want != held:
                    pending = _Pending("flip", "A" if q > 0 else "B", limit_px=protection_px(want, close[i], cfg),
                                       new_side=want)
            if pending is None and q != 0 and cfg.drift_reduction:
                d = drift_order(acct, mark, cfg)
                if d is not None:
                    pending = _Pending("drift", d.side, d.qty)
        logs.append({"minute_start": bars["minute_start"].iloc[i], "qty": acct.pos().qty, "equity": eq,
                     "gross_leverage": lev, "collateral": acct.collateral, "cum_fee": cum_fee,
                     "cum_funding": cum_fund, "path_uncertain": (acct.pos().qty != 0) and not usable[i]})
    log = pd.DataFrame(logs)
    fl = pd.DataFrame(fills)
    fu = pd.DataFrame(fund_rows)
    last_mark = {"BTC": close[-1]}
    ent = fl[fl.kind == "entry"] if len(fl) else fl
    summary = {"equity0": equity0, "equity_end": acct.equity(last_mark), "realised_pnl": cum_real,
               "unrealised_pnl": acct.equity(last_mark) - acct.collateral, "fees": cum_fee, "funding": cum_fund,
               "n_fills": len(fl), "n_entries": n["entries"], "n_exits": n["exits"], "n_flips": n["flips"],
               "n_drift_reductions": n["drift_reductions"],
               "max_gross_lev_at_entry_fill": float(ent.gross_lev_after_at_fill.max()) if len(ent) else 0.0,
               "max_gross_lev_logged": float(np.nanmax(log.gross_leverage.values)) if len(log) else 0.0,
               "funding_no_price_events": int((fu.status == "no_price").sum()) if len(fu) else 0,
               "path_uncertain_minutes": int(log.path_uncertain.sum()), "orders_cancelled": n["cancelled"],
               "entries_clipped_at_execution": n["clipped"],
               "liquidation": liquidation_estimate(acct, last_mark, cfg)}
    summary["accounting_residual"] = summary["equity_end"] - (equity0 + cum_real + summary["unrealised_pnl"]
                                                              - cum_fee + cum_fund)
    return SimResult(log, fl, fu, summary)
