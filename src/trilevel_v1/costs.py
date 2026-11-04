"""Trading fees and funding cashflows for V1 backtests.

Fees: every fill pays `rate(ts, role) * |qty * fill_px|` from the dated schedule (hlhist.fees).
Inside a version-boundary uncertainty window the caller must choose a policy; `policy="raise"`
(default) refuses to price it, `"exclude"` returns status "uncertain_fee" with both candidate
amounts, "earlier"/"later"/"max" pick a side explicitly. Builder fees are a separate charge
only when the strategy routes through a builder (V1: none); the venue `fee` field already
contains any builder fee (measured, see readiness report), so it must not be added twice.

Funding: one cashflow per settlement event, payment = -qty * oracle_px * rate (positive rate:
longs pay shorts). Position = after all fills with time strictly before the settlement time;
a fill with exactly the same millisecond is treated as after the settlement and flagged
(`same_ms_fill`), because intra-block order of settlement vs fill is not published. The oracle
price is the newest asset_ctxs snapshot at or before the settlement (never a later one) and must
be at most `max_age` old, otherwise the event is "no_price" (not zero funding). Funding records
are used as recorded: 8h-era rates are full 8h payments, hourly-era rates hourly; nothing is
multiplied by 8."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hlhist.fees import AccountState, FeeResolver, UncertainFeeError

_RESOLVER: FeeResolver | None = None


def resolver() -> FeeResolver:
    global _RESOLVER
    if _RESOLVER is None:
        _RESOLVER = FeeResolver()
    return _RESOLVER


@dataclass(frozen=True)
class FeeResult:
    amount: float | None          # positive = paid
    rate: float | None
    status: str                   # exact_schedule | uncertain_fee | policy_<x>
    version: str | None
    candidates: tuple = ()


def fill_fee(ts, qty: float, px: float, role: str, acct: AccountState = AccountState(),
             policy: str = "raise") -> FeeResult:
    notional = abs(qty * px)
    fr = resolver()
    try:
        q = fr.rate(ts, role, acct, on_uncertain="raise")
        return FeeResult(q.rate * notional, q.rate, "exact_schedule", q.version)
    except UncertainFeeError:
        if policy == "raise":
            raise
    cands = tuple(fr.rate(ts, role, acct, on_uncertain=s) for s in ("earlier", "later"))
    if policy == "exclude":
        return FeeResult(None, None, "uncertain_fee", None, tuple((c.version, c.rate * notional) for c in cands))
    q = fr.rate(ts, role, acct, on_uncertain=policy)
    return FeeResult(q.rate * notional, q.rate, f"policy_{policy}", q.version,
                     tuple((c.version, c.rate * notional) for c in cands))


def oracle_at(oracle: pd.DataFrame, ts_ns: np.ndarray, max_age: pd.Timedelta) -> pd.DataFrame:
    """Newest snapshot at or before each ts (no look-ahead). oracle: columns time (UTC), oracle_px."""
    o = oracle[["time", "oracle_px"]].dropna().sort_values("time")
    ot = o["time"].astype("datetime64[ns, UTC]").astype("int64").values
    if len(ot) == 0:                       # no snapshots at all: every event is unpriced, never zero
        n = len(ts_ns)
        return pd.DataFrame({"oracle_px": np.full(n, np.nan), "oracle_age_s": np.full(n, np.nan),
                             "price_status": np.full(n, "no_price", dtype=object)})
    idx = np.searchsorted(ot, ts_ns, side="right") - 1
    ok = idx >= 0
    snap_t = np.where(ok, ot[np.clip(idx, 0, None)], np.iinfo(np.int64).min)
    age = ts_ns - snap_t
    px = np.where(ok, o["oracle_px"].values[np.clip(idx, 0, None)], np.nan)
    good = ok & (age <= max_age.value)
    return pd.DataFrame({"oracle_px": np.where(good, px, np.nan), "oracle_age_s": np.where(ok, age / 1e9, np.nan),
                         "price_status": np.where(good, "oracle_snapshot", "no_price")})


def funding_cashflows(fills: pd.DataFrame, funding: pd.DataFrame, oracle: pd.DataFrame,
                      max_age: pd.Timedelta = pd.Timedelta(minutes=5), start_qty: float = 0.0) -> pd.DataFrame:
    """fills: time_ns, signed qty (BTC). funding: time (ms), funding_rate_f64. One row per settlement."""
    f = funding.sort_values("time")
    st_ns = f["time"].values.astype("int64") * 1_000_000
    fl = fills.sort_values("time_ns")
    cum = np.concatenate([[0.0], np.cumsum(fl["qty"].values)]) + start_qty
    pos_idx = np.searchsorted(fl["time_ns"].values, st_ns, side="left")  # strictly before settlement
    qty = cum[pos_idx]
    same = np.isin(st_ns, fl["time_ns"].values)
    px = oracle_at(oracle, st_ns, max_age)
    rate = f["funding_rate_f64"].values
    pay = -qty * px["oracle_px"].values * rate
    out = pd.DataFrame({"settlement_ns": st_ns, "rate": rate, "position_qty": qty, "same_ms_fill": same})
    out = pd.concat([out, px], axis=1)
    out["payment"] = np.where(qty == 0, 0.0, pay)
    out["status"] = np.where(qty == 0, "flat", np.where(out["price_status"] == "no_price", "no_price",
                                                         "approx_oracle_snapshot"))
    out.loc[out["status"] == "no_price", "payment"] = np.nan
    return out
