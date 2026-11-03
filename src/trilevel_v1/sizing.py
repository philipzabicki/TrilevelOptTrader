"""Sizing and the 1x gross-exposure limit (see config.V1Config).

Checks happen at two moments:
  * pre-trade (`max_increase_qty`, `check_order`): before any risk-increasing order, on the state
    *after* the order and all pending risk-increasing orders would fill, at a conservative price
    (reference + slippage reserve), with equity reduced by the fee reserve, after lot rounding
    (always rounded down). Rounding, fees and slippage therefore cannot breach the cap at entry.
  * drift (`drift_order`): at every decision point (1m bar close in backtests) on mark-to-market
    equity. Price moves, funding and costs can push the realised leverage above the cap between
    decisions; above the cap a reduce-only order is created for the next executable bar. There is
    no intrabar guarantee: 1m bars cannot prove the cap held inside the minute.
Reduce-only orders are always allowed (they never flip the position). Risk-increasing orders carry
a protection price = reference * (1 +/- slippage reserve): a fill beyond it is refused (IOC-limit
semantics), so a price jump between decision and execution cannot breach the cap either."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import V1Config


@dataclass
class Position:
    qty: float = 0.0          # signed BTC
    entry_px: float = 0.0     # average entry price


@dataclass
class Account:
    collateral: float                       # settlement currency (USDC); realised PnL, fees, funding included
    positions: dict[str, Position] = field(default_factory=dict)

    def pos(self, coin: str = "BTC") -> Position:
        return self.positions.setdefault(coin, Position())

    def equity(self, marks: dict[str, float]) -> float:
        return self.collateral + sum(p.qty * (marks[c] - p.entry_px) for c, p in self.positions.items() if p.qty)

    def gross_notional(self, marks: dict[str, float]) -> float:
        return sum(abs(p.qty * marks[c]) for c, p in self.positions.items())


@dataclass(frozen=True)
class Order:
    side: str                 # "B" buy / "A" sell
    qty: float                # > 0, BTC
    reduce_only: bool = False
    coin: str = "BTC"
    limit_px: float | None = None   # protection price of a risk-increasing order (worst acceptable fill)

    @property
    def signed(self) -> float:
        return self.qty if self.side == "B" else -self.qty


def gross_leverage(acct: Account, marks: dict[str, float]) -> float:
    g = acct.gross_notional(marks)
    e = acct.equity(marks)
    if g == 0:
        return 0.0
    return math.inf if e <= 0 else g / e


def floor_lot(qty: float, sz_decimals: int) -> float:
    f = 10 ** sz_decimals
    return math.floor(qty * f + 1e-9) / f


def ceil_lot(qty: float, sz_decimals: int) -> float:
    f = 10 ** sz_decimals
    return math.ceil(qty * f - 1e-9) / f


def _worst_case_qty(base_qty: float, pending: list[Order], direction: int) -> float:
    """Position if every pending non-reduce-only order in `direction` fills (reduce-only orders and
    the opposite direction are assumed not to fill: they cannot free capacity)."""
    q = base_qty
    for o in pending:
        if not o.reduce_only and (1 if o.side == "B" else -1) == direction:
            q += o.signed
    return q


def max_increase_qty(acct: Account, side: str, ref_px: float, cfg: V1Config,
                     pending: list[Order] = (), coin: str = "BTC", marks: dict[str, float] | None = None) -> float:
    """Largest lot-rounded qty of a new risk-increasing order on `side` that keeps the worst-case
    post-fill gross exposure <= cap * (equity - fee reserve). 0 if equity <= 0 or side disabled."""
    if (side == "B" and not cfg.allow_long) or (side == "A" and not cfg.allow_short):
        return 0.0
    marks = dict(marks or {})
    marks.setdefault(coin, ref_px)
    equity = acct.equity(marks)
    if equity <= 0:
        return 0.0
    d = 1 if side == "B" else -1
    px = ref_px * (1 + cfg.slippage_reserve_bps / 1e4)   # higher price -> larger notional and fee
    f = cfg.fee_reserve_rate
    cap = cfg.max_gross_leverage
    base = _worst_case_qty(acct.pos(coin).qty, pending, d)
    pend_notional = sum(o.qty * px for o in pending if not o.reduce_only)
    other = sum(abs(p.qty * marks[c]) for c, p in acct.positions.items() if c != coin)
    # constraint on the coin leg after the new order: d*(base + d*x) * px <= cap*(E - f*(pend + x*px)) - other
    room = cap * (equity - f * pend_notional) - other - d * base * px
    x = room / (px * (1 + cap * f))
    if x <= 0:
        return 0.0
    # the order may not make the opposite worst case worse either (it cannot: it moves toward d)
    return max(0.0, floor_lot(x, cfg.sz_decimals))


def check_order(acct: Account, order: Order, ref_px: float, cfg: V1Config,
                pending: list[Order] = ()) -> tuple[bool, str, Order | None]:
    """Returns (accepted, reason, possibly clipped order)."""
    q = acct.pos(order.coin).qty
    if order.reduce_only:
        if q == 0 or (q > 0) == (order.side == "B"):
            return False, "reduce_only_would_increase", None
        qty = min(order.qty, abs(q))  # never flip
        return True, "reduce_only", Order(order.side, floor_lot(qty, cfg.sz_decimals) or qty, True, order.coin)
    if order.qty != floor_lot(order.qty, cfg.sz_decimals):
        return False, "qty_not_lot_multiple", None
    # part of a non-reduce order that only reduces the current position is not risk-increasing
    reducing = min(order.qty, abs(q)) if q and (q > 0) != (order.side == "B") else 0.0
    increase = order.qty - reducing
    if increase <= 0:
        return True, "reduces_exposure", order
    cap_qty = max_increase_qty(acct, order.side, ref_px, cfg, pending, order.coin)
    if order.qty <= cap_qty + 1e-12:
        return True, "within_cap", Order(order.side, order.qty, False, order.coin, protection_px(order.side, ref_px, cfg))
    return False, f"exceeds_cap(max={cap_qty})", None


def protection_px(side: str, ref_px: float, cfg: V1Config) -> float:
    k = cfg.slippage_reserve_bps / 1e4
    return ref_px * (1 + k) if side == "B" else ref_px * (1 - k)


def drift_order(acct: Account, marks: dict[str, float], cfg: V1Config, coin: str = "BTC") -> Order | None:
    """Reduce-only order restoring gross <= cap (target cap*drift_target_fraction). Equity <= 0:
    close the whole position."""
    p = acct.pos(coin)
    if p.qty == 0:
        return None
    side = "A" if p.qty > 0 else "B"
    e = acct.equity(marks)
    if e <= 0:
        return Order(side, abs(p.qty), True, coin)
    lev = gross_leverage(acct, marks)
    if lev <= cfg.max_gross_leverage:
        return None
    other = sum(abs(q.qty * marks[c]) for c, q in acct.positions.items() if c != coin)
    target_notional = max(0.0, cfg.max_gross_leverage * cfg.drift_target_fraction * e - other)
    qty = ceil_lot(abs(p.qty) - target_notional / marks[coin], cfg.sz_decimals)
    return Order(side, min(qty, abs(p.qty)), True, coin)


def liquidation_estimate(acct: Account, marks: dict[str, float], cfg: V1Config, coin: str = "BTC") -> dict:
    """Single-position cross-margin estimate: equity(P) = collateral + q*(P - entry) falls to
    MMR*|q|*P. Never certifies safety: 1x at entry does not make a short unliquidatable."""
    p = acct.pos(coin)
    out = {"liquidation_possible": p.qty != 0, "mmr": cfg.maintenance_margin_rate,
           "limitations": ["mark price path inside a bar unknown", "margin tiers for large notional not modelled",
                           "other positions assumed zero", "backstop/ADL mechanics not simulated"]}
    if p.qty == 0:
        out["liq_px"] = None
        return out
    q, e0, c, m = p.qty, p.entry_px, acct.collateral, cfg.maintenance_margin_rate
    liq = (q * e0 - c) / (q * (1 - m)) if q > 0 else (q * e0 - c) / (q * (1 + m))
    out["liq_px"] = liq if liq > 0 else None
    out["distance_frac"] = (liq / marks[coin] - 1) if liq > 0 else None
    return out
