"""Replay of a trade list in the verified stage-4 accounting (Oracle V1 and Student paths).

This is the multi-trade generalisation of benchmark.run_scenario, built from the same verified pieces:
sizing.max_increase_qty (1x at entry with the dated entry fee as reserve, lot floor), costs.fill_fee (dated
schedule, tier-0 taker, policy 'raise'), sim._apply_fill (perp booking: cash changes only by fees, funding
and realised PnL) and the per-settlement funding reference of benchmark.funding_reference (in Market).
Funding of a trade: settlements strictly inside (entry fill time, exit fill time), -q * ref_px * rate, added
sequentially. No accounting of its own beyond that; the solver's line algebra is NOT used here.

Every trade is checked against the execution contract (Horizon.exe / terminal L); a violation raises.
An entry that would get q == 0 (non-positive or too small equity) is refused, recorded with status
`entry_refused`, and its exit is dropped (no position, no fee). Fill times: open fills at the minute start,
the terminal close at the end of minute L (fee looked up 1 ms earlier, as the stage-4 exit).

terminal = "mtm_v2" (docs/simple_students_v2_contract.md): the end of minute L is a valuation event, not a fill.
A trade flagged terminal stays open: no exit fill, no exit fee, no exit time; its funding is booked up to the end
of minute L as before (settlements strictly inside (entry fill, end of L)), and it is reported as an open
position (status `open_at_end`, mark = close[L], the existing valuation proxy). equity_final = cash + q * (mark -
entry price); realised and unrealised price PnL are reported separately. close_v1 (default) is the historical
forced close, unchanged."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from hlhist.fees import AccountState

from . import costs
from .config import V1Config
from .market import NS_MIN, NS_MS, Horizon
from .sim import _apply_fill
from .sizing import Account, max_increase_qty

TRADE_SCHEMA = {"trade_id": pl.Int64, "entry_idx": pl.Int64, "exit_idx": pl.Int64, "side": pl.Int8,
                "status": pl.String, "qty": pl.Float64, "cash_before": pl.Float64, "entry_px": pl.Float64,
                "exit_px": pl.Float64, "entry_fee": pl.Float64, "exit_fee": pl.Float64, "funding": pl.Float64,
                "realized": pl.Float64, "net": pl.Float64, "settlements": pl.Int64, "unpriced": pl.Int64,
                "terminal": pl.Boolean, "exposure_after_fee": pl.Float64, "entry_time_ns": pl.Int64,
                "exit_time_ns": pl.Int64}
EVENT_TYPES = ("fill_entry", "fill_exit", "fill_reverse_close", "fill_reverse_open", "fill_terminal_close", "funding")
MTM_TRADE_EXTRA = {"mark_px": pl.Float64, "unrealized": pl.Float64}


@dataclass
class ReplayResult:
    ledger: pl.DataFrame
    trades: pl.DataFrame
    path: dict                     # minute arrays (end-of-minute state)
    summary: dict
    open_position: dict | None = None   # mtm_v2: the position open at the valuation end (None: flat)


class _Fees:
    """costs.fill_fee with the rate memoised per fill timestamp (the amount is rate * |q * px| either way)."""

    def __init__(self, policy: str = "raise", extra: float = 0.0):
        self.policy = policy
        self.extra = extra
        self.cache: dict[int, costs.FeeResult] = {}

    def rate(self, ts_ns: int) -> costs.FeeResult:
        r = self.cache.get(ts_ns)
        if r is None:
            r = self.cache[ts_ns] = costs.fill_fee(int(ts_ns), 1.0, 1.0, "taker", AccountState(), self.policy)
        return r

    def fee(self, ts_ns: int, qty: float, px: float) -> tuple[float, costs.FeeResult]:
        r = self.rate(ts_ns)
        return (r.rate + self.extra) * abs(qty * px), r


def replay(hz: Horizon, trades: np.ndarray, equity0: float = 10_000.0, slippage_bps: float = 0.0,
           run_id: str = "", sz_decimals: int = 5, maintenance_margin_rate: float = V1Config.maintenance_margin_rate,
           check_contract: bool = True, check_virtual_fee: float = 0.0, terminal: str = "close_v1") -> ReplayResult:
    """check_virtual_fee > 0 books the solver's optimisation model (fee + kappa on every fill, also in the
    sizing reserve) to verify a virtual-fee Oracle; it is never an economic result."""
    if terminal not in ("close_v1", "mtm_v2"):
        raise ValueError(f"terminal {terminal!r}")
    mtm = terminal == "mtm_v2"
    open_pos = None
    m = hz.m
    t = m.t_ns
    k = slippage_bps / 1e4
    fees = _Fees(extra=check_virtual_fee)
    acct = Account(equity0)
    L = hz.L
    ev = {c: [] for c in ("trade_id", "event_type", "minute_idx", "event_time_ns", "decision_time_ns", "side",
                          "qty_before", "qty_after", "fill_price", "fee_rate", "fee_amount", "funding_rate",
                          "funding_reference_price", "funding_price_source", "funding_cashflow",
                          "realized_pnl_delta", "cash_after", "is_terminal", "quality_flags")}
    tr_rows = []
    prev_exit = -1
    prev_side = 0
    f_ns = m.settle_ns

    def push(tid, typ, mi, ts, dts, side, qb, qa, **kw):
        ev["trade_id"].append(tid)
        ev["event_type"].append(typ)
        ev["minute_idx"].append(mi)
        ev["event_time_ns"].append(ts)
        ev["decision_time_ns"].append(dts)
        ev["side"].append(side)
        ev["qty_before"].append(qb)
        ev["qty_after"].append(qa)
        for c in ("fill_price", "fee_rate", "fee_amount", "funding_rate", "funding_reference_price",
                  "funding_cashflow", "realized_pnl_delta"):
            ev[c].append(kw.get(c, np.nan))
        ev["funding_price_source"].append(kw.get("funding_price_source", ""))
        ev["cash_after"].append(acct.collateral)
        ev["is_terminal"].append(kw.get("is_terminal", False))
        ev["quality_flags"].append(kw.get("quality_flags", ""))

    qty_end = np.zeros(len(t))
    entry_px_end = np.zeros(len(t))
    for tid, tr in enumerate(trades):
        j, e, s, term = int(tr["entry"]), int(tr["exit"]), int(tr["side"]), bool(tr["terminal"])
        if check_contract:
            if not hz.exe[j]:
                raise ValueError(f"trade {tid}: entry minute {j} not executable")
            if j < prev_exit:
                raise ValueError(f"trade {tid}: overlaps the previous trade")
            if term != (e == L + 1) or (not term and not (e <= L and hz.exe[e])) or e <= j:
                raise ValueError(f"trade {tid}: exit {e} not executable (terminal={term}, L={L})")
            if j == prev_exit and s == prev_side:
                raise ValueError(f"trade {tid}: same-side re-entry at the exit open (resize) is not allowed")
        reverse_open = j == prev_exit
        # ---- entry at the open of j (decision after the close of j-1)
        ts0 = int(t[j])
        px = float(m.open[j]) * (1 + k * s)
        fr = fees.rate(ts0)
        scfg = V1Config(sz_decimals=sz_decimals, fee_reserve_rate=fr.rate + check_virtual_fee, slippage_reserve_bps=0.0,
                        maintenance_margin_rate=maintenance_margin_rate)
        cash_before = acct.collateral
        q = s * max_increase_qty(acct, "B" if s > 0 else "A", px, scfg)
        if q == 0:
            tr_rows.append({"trade_id": tid, "entry_idx": j, "exit_idx": e, "side": s, "status": "entry_refused",
                            "qty": 0.0, "cash_before": cash_before})
            continue
        fee_e, fr = fees.fee(ts0, q, px)
        _apply_fill(acct, q, px, fee_e)
        push(tid, "fill_reverse_open" if reverse_open else "fill_entry", j, ts0, ts0, s, 0.0, q, fill_price=px,
             fee_rate=fr.rate, fee_amount=fee_e, quality_flags=f"fee:{fr.status}:{fr.version}")
        # ---- funding strictly inside (entry fill time, exit fill time)
        ts1 = int(t[L] + NS_MIN) if term else int(t[e])
        i0, i1 = np.searchsorted(f_ns, ts0, side="right"), np.searchsorted(f_ns, ts1, side="left")
        pay = -q * m.ref_px[i0:i1] * m.rate[i0:i1]
        priced = ~np.isnan(pay)
        cash_seq = np.cumsum(np.r_[acct.collateral, np.where(priced, pay, 0.0)])[1:]
        if i1 > i0:
            acct.collateral = float(cash_seq[-1])
            src = np.where(m.ref_src[i0:i1] == 0, "oracle_snapshot",
                           np.where(m.ref_src[i0:i1] == 1, "trade_close_proxy", "no_price"))
            smin = hz.settle_min[i0:i1]
            n_ = i1 - i0
            ev["trade_id"] += [tid] * n_
            ev["event_type"] += ["funding"] * n_
            ev["minute_idx"] += smin.tolist()
            ev["event_time_ns"] += f_ns[i0:i1].tolist()
            ev["decision_time_ns"] += [None] * n_
            ev["side"] += [s] * n_
            ev["qty_before"] += [q] * n_
            ev["qty_after"] += [q] * n_
            for c in ("fill_price", "fee_rate", "fee_amount", "realized_pnl_delta"):
                ev[c] += [np.nan] * n_
            ev["funding_rate"] += m.rate[i0:i1].tolist()
            ev["funding_reference_price"] += m.ref_px[i0:i1].tolist()
            ev["funding_price_source"] += src.tolist()
            ev["funding_cashflow"] += np.where(priced, pay, np.nan).tolist()
            ev["cash_after"] += cash_seq.tolist()
            ev["is_terminal"] += [False] * n_
            ev["quality_flags"] += np.where(~priced, "unpriced",
                                            np.where(m.ref_after_gap[i0:i1], "proxy_after_gap", "")).tolist()
        fund_sum = float(np.nansum(np.where(priced, pay, np.nan))) if i1 > i0 else 0.0
        # ---- exit
        if term and mtm:
            mark = float(m.close[L])
            unreal = q * (mark - px)
            qty_end[j:L + 1] = q
            entry_px_end[j:L + 1] = px
            open_pos = {"trade_id": tid, "side": s, "qty": q, "entry_idx": j, "entry_time_ns": ts0, "entry_px": px,
                        "entry_fee": fee_e, "funding_to_mark": fund_sum, "settlements": int(i1 - i0),
                        "mark_idx": L, "mark_time_ns": ts1, "mark_px": mark, "mark_source": "close[L] (last valid "
                        "close, the existing valuation proxy)", "unrealized": unreal, "cash_at_mark": acct.collateral,
                        "equity_at_mark": acct.collateral + unreal}
            tr_rows.append({"trade_id": tid, "entry_idx": j, "exit_idx": None, "side": s, "status": "open_at_end",
                            "qty": q, "cash_before": cash_before, "entry_px": px, "exit_px": None,
                            "entry_fee": fee_e, "exit_fee": None, "funding": fund_sum, "realized": None,
                            "net": unreal - fee_e + fund_sum, "settlements": int(i1 - i0),
                            "unpriced": int((~priced).sum()), "terminal": True,
                            "exposure_after_fee": abs(q) * px / (cash_before - fee_e),
                            "entry_time_ns": ts0, "exit_time_ns": None, "mark_px": mark, "unrealized": unreal})
            prev_exit, prev_side = (e, s)
            continue
        if term:
            px_x = float(m.close[L]) * (1 - k * s)
            fee_x, frx = fees.fee(ts1 - NS_MS, q, px_x)
            mi, typ, dts = L, "fill_terminal_close", ts1
        else:
            px_x = float(m.open[e]) * (1 - k * s)
            fee_x, frx = fees.fee(ts1, q, px_x)
            nxt = trades[tid + 1] if tid + 1 < len(trades) else None
            rev = nxt is not None and int(nxt["entry"]) == e
            mi, typ, dts = e, "fill_reverse_close" if rev else "fill_exit", ts1
        realized = _apply_fill(acct, -q, px_x, fee_x)
        push(tid, typ, mi, ts1, dts, s, q, 0.0, fill_price=px_x, fee_rate=frx.rate, fee_amount=fee_x,
             realized_pnl_delta=realized, is_terminal=term, quality_flags=f"fee:{frx.status}:{frx.version}")
        qty_end[j:(L if term else e)] = q
        entry_px_end[j:(L if term else e)] = px
        tr_rows.append({"trade_id": tid, "entry_idx": j, "exit_idx": e, "side": s, "status": "filled", "qty": q,
                        "cash_before": cash_before, "entry_px": px, "exit_px": px_x, "entry_fee": fee_e,
                        "exit_fee": fee_x, "funding": fund_sum, "realized": realized,
                        "net": realized - fee_e - fee_x + fund_sum, "settlements": int(i1 - i0),
                        "unpriced": int((~priced).sum()), "terminal": term,
                        "exposure_after_fee": abs(q) * px / (cash_before - fee_e),
                        "entry_time_ns": ts0, "exit_time_ns": ts1})
        prev_exit, prev_side = (e, s)

    ledger = pl.DataFrame(ev, schema_overrides={"decision_time_ns": pl.Int64, "minute_idx": pl.Int64,
                                                "event_time_ns": pl.Int64, "side": pl.Int8})
    trades_df = pl.DataFrame(tr_rows, schema=dict(TRADE_SCHEMA, **MTM_TRADE_EXTRA) if mtm else TRADE_SCHEMA)
    path = _path(hz, ledger, qty_end, entry_px_end, equity0, maintenance_margin_rate)
    summary = _summary(hz, ledger, trades_df, path, equity0, acct.collateral, run_id,
                       open_pos["unrealized"] if open_pos else 0.0)
    if mtm:
        fills = ledger.filter(pl.col("event_type") != "funding")
        et = fills["event_type"].cast(pl.String)
        summary.update(terminal_semantics="mtm_v2", open_at_end=open_pos is not None,
                       open_position=open_pos, n_openings=int((et == "fill_entry").sum() + (et == "fill_reverse_open").sum()),
                       n_closes=int((et == "fill_exit").sum() + (et == "fill_reverse_close").sum()),
                       n_terminal_fills=int((et == "fill_terminal_close").sum()))
    else:
        summary["terminal_semantics"] = "close_v1"
    return ReplayResult(ledger, trades_df, path, summary, open_pos)


def _path(hz: Horizon, ledger: pl.DataFrame, qty_end, entry_px_end, equity0, mmr) -> dict:
    """End-of-minute state: cash after every event of the minute, valuation = last valid close (stale on
    gaps), equity = cash + q * (valuation - entry price)."""
    m = hz.m
    n = len(m)
    val = m.close.copy()
    val[~m.valid] = np.nan
    idx = np.where(np.isfinite(val), np.arange(n), -1)
    np.maximum.accumulate(idx, out=idx)
    stale = ~m.valid
    val = np.where(idx >= 0, val[np.clip(idx, 0, None)], np.nan)
    mi = ledger["minute_idx"].to_numpy()
    cash_after = ledger["cash_after"].to_numpy()
    order = np.argsort(mi, kind="stable")       # events are appended per trade in time order already
    last = np.searchsorted(mi[order], np.arange(n), side="right") - 1
    cash = (np.where(last >= 0, cash_after[order][np.clip(last, 0, None)], equity0) if len(mi)
            else np.full(n, float(equity0)))
    unreal = np.where(qty_end != 0, qty_end * (val - entry_px_end), 0.0)
    equity = cash + unreal
    eq_strict = np.where(stale, np.nan, equity)
    peak = np.fmax.accumulate(np.where(np.isfinite(eq_strict), eq_strict, -np.inf))
    dd = np.where(np.isfinite(eq_strict), eq_strict / peak - 1, np.nan)
    gross = np.where((qty_end != 0) & (equity > 0), np.abs(qty_end * val) / equity, np.nan)
    margin_breach = (qty_end != 0) & (equity <= mmr * np.abs(qty_end) * val)
    return {"t_ns": m.t_ns, "qty": qty_end, "valuation_price": val, "stale": stale, "cash": cash,
            "unrealized_pnl": unreal, "equity": equity, "equity_strict": eq_strict, "drawdown": dd,
            "gross_leverage": gross, "margin_breach_close": margin_breach}


def _summary(hz, ledger: pl.DataFrame, trades: pl.DataFrame, path: dict, equity0: float, final_cash: float,
             run_id: str, unrealized: float = 0.0) -> dict:
    """unrealized: value of a position left open at the mtm_v2 valuation end (0 in close_v1): equity_final =
    final cash + unrealized, price_pnl = realised + unrealised."""
    fills = ledger.filter(pl.col("event_type") != "funding")
    fund = ledger.filter(pl.col("event_type") == "funding")
    realized_pnl = float(fills["realized_pnl_delta"].fill_nan(0.0).sum()) if len(fills) else 0.0
    price_pnl = realized_pnl + unrealized
    final_cash = final_cash + unrealized         # equity at the end (cash already holds fees, funding, realised)
    fee_sum = float(fills["fee_amount"].sum()) if len(fills) else 0.0
    fund_sum = float(fund["funding_cashflow"].fill_nan(0.0).sum()) if len(fund) else 0.0
    filled = (trades.filter(pl.col("status").is_in(["filled", "open_at_end"])) if "status" in trades.columns
              and len(trades) else trades)
    n_tr = len(filled)
    turnover = float((fills["qty_before"].abs() + fills["qty_after"].abs()).dot(fills["fill_price"])) if len(fills) \
        else 0.0
    q = path["qty"]
    dd = path["drawdown"]
    s = {"run_id": run_id, "equity0": equity0, "equity_final": final_cash, "net_return": final_cash / equity0 - 1,
         "log_return": float(np.log(final_cash / equity0)) if final_cash > 0 else float("-inf"),
         "price_pnl": price_pnl, "realized_price_pnl": realized_pnl, "unrealized_price_pnl": unrealized,
         "fees": fee_sum, "funding": fund_sum,
         "economic_pnl": price_pnl - fee_sum + fund_sum, "n_trades": n_tr, "n_fills": len(fills),
         "n_entries_refused": int((trades["status"] == "entry_refused").sum()) if "status" in trades.columns
         and len(trades) else 0,
         "n_terminal": int(fills["is_terminal"].sum()) if len(fills) else 0,
         "turnover_notional": turnover, "turnover_x_equity0": turnover / equity0,
         "exposure_frac": float((q != 0).mean()) if len(q) else 0.0,
         "long_frac": float((q > 0).mean()) if len(q) else 0.0, "short_frac": float((q < 0).mean()) if len(q) else 0.0,
         "max_drawdown_close": float(np.nanmin(dd)) if np.isfinite(dd).any() else 0.0,
         "min_equity_close": float(np.nanmin(path["equity_strict"])) if np.isfinite(path["equity_strict"]).any()
         else equity0,
         "equity_nonpositive_minutes": int((path["equity"] <= 0).sum()),
         "margin_breach_minutes_close": int(path["margin_breach_close"].sum()),
         "stale_minutes_in_position": int((path["stale"] & (q != 0)).sum()),
         "settlements_in_position": len(fund),
         "settlements_unpriced": int(fund["funding_cashflow"].is_nan().sum()) if len(fund) else 0,
         "settlements_proxy": int((fund["funding_price_source"] == "trade_close_proxy").sum()) if len(fund) else 0,
         "max_entry_exposure_after_fee": float(filled["exposure_after_fee"].max()) if n_tr else 0.0,
         "max_gross_leverage_close": float(np.nanmax(path["gross_leverage"])) if np.isfinite(
             path["gross_leverage"]).any() else 0.0}
    s["accounting_residual"] = s["equity_final"] - (equity0 + s["economic_pnl"])
    s["path_vs_ledger_final"] = float(path["equity"][hz.L] - final_cash) if hz.L >= 0 else 0.0
    s["funding_status"] = ("NOT_APPLICABLE" if not len(fund) else "COMPLETE_UNDER_DECLARED_APPROXIMATION"
                           if s["settlements_unpriced"] == 0 else "PARTIAL")
    return s
