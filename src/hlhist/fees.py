"""Dated fee-schedule resolver for backtests of a native BTC-perp strategy.

    from hlhist.fees import FeeResolver, AccountState
    fr = FeeResolver()
    q = fr.rate("2024-08-01T12:00Z", "taker", AccountState(volume_14d_usd=3e6))
    q.rate  # 0.00035

Default scenario (AccountState()): no staking, no referral, no builder, no maker-rebate share,
tier from the caller's simulated 14d volume. Timestamps in a version-boundary uncertainty window
raise UncertainFeeError unless `on_uncertain` picks a side ("earlier", "later", "max").
Maker vs taker must come from the execution model; this module never infers it."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

SCHEDULE_PATH = Path(__file__).with_name("fee_schedule_history.json")


class UncertainFeeError(LookupError):
    pass


@dataclass(frozen=True)
class AccountState:
    volume_14d_usd: float = 0.0          # tier volume as of the last completed UTC day
    hype_staked: float = 0.0
    maker_volume_share_14d: float = 0.0  # share of exchange-wide maker volume
    referral: bool = False               # referral discount size is account specific: unsupported


@dataclass(frozen=True)
class FeeQuote:
    rate: float
    version: str
    tier: int | None
    staking_discount: float = 0.0
    notes: list[str] = field(default_factory=list)


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


class FeeResolver:
    def __init__(self, path: Path = SCHEDULE_PATH):
        self.doc = json.loads(Path(path).read_text(encoding="utf-8"))
        self.versions = self.doc["versions"]

    def version_at(self, ts, on_uncertain: str = "raise") -> dict:
        t = _ts(ts)
        for i, v in enumerate(self.versions):
            lo = _ts(v["effective_from"]) if v["effective_from"] else None
            hi = _ts(v["effective_to"]) if v["effective_to"] else None
            if (lo is None or t >= lo) and (hi is None or t < hi):
                for key, nb in (("effective_from_uncertainty", i - 1), ("effective_to_uncertainty", i + 1)):
                    w = v.get(key)
                    if w and _ts(w[0]) <= t < _ts(w[1]):
                        if on_uncertain == "raise":
                            raise UncertainFeeError(
                                f"{t} lies in the uncertain boundary {w} of {v['id']}; pass on_uncertain")
                        if on_uncertain in ("earlier", "later"):
                            pick = min(i, nb) if on_uncertain == "earlier" else max(i, nb)
                            return self.versions[pick]
                        if on_uncertain == "max":
                            return {"id": "max", "candidates": [self.versions[i], self.versions[nb]]}
                return v
        raise UncertainFeeError(f"no fee schedule covers {t}")

    def _rate_in(self, v: dict, role: str, acct: AccountState) -> FeeQuote:
        if role not in ("taker", "maker"):
            raise ValueError("role must be 'taker' or 'maker'")
        if acct.referral:
            raise UncertainFeeError("referral discount size is account specific and not documented")
        notes = []
        if v["kind"] == "flat":
            return FeeQuote(v[role], v["id"], None, 0.0, notes)
        tier = None
        for t in v["tiers"]:
            thr = t["min_volume_14d_exclusive"]
            if thr is None or acct.volume_14d_usd > thr:
                tier = t
        rate = tier[role]
        disc = 0.0
        for s in v.get("staking_discounts", []):
            if acct.hype_staked > s["min_hype_staked_exclusive"]:
                disc = s["discount"]
        if disc and rate > 0:
            rate = rate * (1 - disc)
            notes.append("staking discount applied to the base rate; docs tables show rounded values")
        if role == "maker":
            for r in v.get("maker_rebate_tiers", []):
                if acct.maker_volume_share_14d > r["min_maker_volume_share_exclusive"]:
                    rate = min(rate, r["maker"])
        return FeeQuote(rate, v["id"], tier["tier"], disc, notes)

    def rate(self, ts, role: str, acct: AccountState = AccountState(), on_uncertain: str = "raise") -> FeeQuote:
        v = self.version_at(ts, on_uncertain)
        if v["id"] == "max":
            qs = [self._rate_in(c, role, acct) for c in v["candidates"]]
            q = max(qs, key=lambda q: q.rate)
            return FeeQuote(q.rate, q.version, q.tier, q.staking_discount, q.notes + ["max over uncertain boundary"])
        return self._rate_in(v, role, acct)


def rolling_tier_volume(daily_volume_usd: pd.Series) -> pd.Series:
    """Tier volume applicable during each UTC day: sum of the previous 14 completed days
    (assessment at end of each UTC day). Index: daily UTC timestamps."""
    s = daily_volume_usd.asfreq("D", fill_value=0.0)
    return s.rolling(14, min_periods=1).sum().shift(1).fillna(0.0)
