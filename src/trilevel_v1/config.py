"""V1 configuration. The 1x decision limits the size of a new entry relative to the strategy's own
equity (after fee/slippage reserve and lot rounding), not the exchange leverage setting:

    gross_leverage_at_entry = sum(|position_qty_i * price_i|) / strategy_equity   <= max_gross_leverage

After the entry the quantity is held constant (single entry -> hold -> exit); later price drift can
move the realised leverage above the cap without a forced reduction (see drift_reduction).

Separate legs are never netted. With equity <= 0 no risk-increasing order is allowed."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class V1Config:
    max_gross_leverage: float = 1.0
    # direction comes from the (future) strategy configuration; V1 does not impose long-only
    allow_long: bool = True
    allow_short: bool = True
    # Hyperliquid BTC perp size precision (szDecimals=5 -> lot 0.00001 BTC)
    sz_decimals: int = 5
    # cost reserve used when sizing a risk-increasing order (worst plausible taker fee + slippage)
    fee_reserve_rate: float = 0.00045
    slippage_reserve_bps: float = 5.0
    # drift policy. V1 (user decision 2026-11-04): the cap applies to sizing a new entry only; the entry
    # quantity is then held constant, so price drift that raises the realised leverage forces no
    # reduction. drift_reduction=True restores the optional reduce-only order back to
    # `drift_target_fraction * cap` at a decision point above the cap (not part of the V1 default).
    drift_reduction: bool = False
    drift_target_fraction: float = 0.98
    # venue setting kept consistent for later live use; never sent by V1 code
    venue_leverage_setting: int = 1
    venue_margin_mode: str = "cross"
    # maintenance margin rate for liquidation estimates: BTC max leverage 40x -> MMR = 1/(2*40)
    # (docs: maintenance margin = half the initial margin at max leverage). Margin tiers for large
    # notionals are not modelled: the estimate is only valid for small accounts.
    maintenance_margin_rate: float = 0.0125

    def __post_init__(self):
        if not 0 < self.max_gross_leverage <= 1.0:
            raise ValueError("V1 allows max_gross_leverage in (0, 1]")
        if self.venue_leverage_setting != 1:
            raise ValueError("V1 keeps the venue leverage setting at 1x")
