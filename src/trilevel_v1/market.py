"""Oracle V1 market arrays and the execution grid (docs/oracle_v1_contract.md).

`Market` holds the frozen 1-minute bars and the funding settlements as NumPy arrays (one contiguous minute
grid, gaps are rows with valid=False and NaN prices). `horizon()` turns a [start, end) slice into the
quantities every Oracle V1 component shares:

  * exe[i]   - an order may fill at the OPEN of minute i: minute i and the decision minute i-1 are valid
               (decision after the close of i-1, execution at the next real candle; no carry over a gap),
               minute i holds no funding settlement (fill/settlement order inside the minute is unknown),
               and the fill time is outside a fee-schedule uncertainty window; i >= 1;
  * L        - terminal minute: last valid minute without a settlement whose close time is fee-certain;
               an open position is liquidated at close[L] (time = end of minute L), flagged terminal;
  * fee_open - dated tier-0 taker rate at each minute start (fill time of an open fill), fee_term at
               end of minute L minus 1 ms (as in the stage-4 exit);
  * G[i]     - sum of ref_px * rate over settlements in minutes < i (funding of a constant position is
               -q * (G[exit] - G[entry + 1])).

The fee arrays are computed here straight from fee_schedule_history.json (vectorised); the replay prices
every fill through costs.fill_fee instead, so solver and replay do not share that code path."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from hlhist.fees import SCHEDULE_PATH

NS_MIN = 60_000_000_000
NS_MS = 1_000_000
I64_MIN, I64_MAX = np.iinfo(np.int64).min, np.iinfo(np.int64).max


@dataclass
class Market:
    t_ns: np.ndarray            # minute starts (int64 ns, contiguous)
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    valid: np.ndarray           # status trades & quality valid (stage-4 definition)
    volume_btc: np.ndarray
    taker_buy_volume_btc: np.ndarray
    trade_count: np.ndarray
    settle_ns: np.ndarray       # funding settlements (sorted, int64 ns)
    rate: np.ndarray
    ref_px: np.ndarray          # funding reference price (oracle snapshot or trade-close proxy)
    ref_src: np.ndarray         # 0 oracle snapshot, 1 trade-close proxy, 2 no price
    ref_after_gap: np.ndarray
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if len(self.t_ns) > 1 and not np.all(np.diff(self.t_ns) == NS_MIN):
            raise ValueError("minute grid must be contiguous (gaps are rows with valid=False)")
        if len(self.settle_ns) > 1 and np.any(np.diff(self.settle_ns) <= 0):
            raise ValueError("settlements must be strictly increasing")

    def __len__(self) -> int:
        return len(self.t_ns)

    def index_of(self, ns: int) -> int:
        return int(np.searchsorted(self.t_ns, ns, side="left"))

    def slice(self, i0: int, i1: int) -> "Market":
        """Minutes [i0, i1) and the settlements inside them (time in [t[i0], t[i1-1] + 1 min))."""
        lo, hi = self.t_ns[i0], self.t_ns[i1 - 1] + NS_MIN
        s0, s1 = np.searchsorted(self.settle_ns, [lo, hi], side="left")
        kw = {k: getattr(self, k)[i0:i1] for k in ("t_ns", "open", "high", "low", "close", "valid", "volume_btc",
                                                   "taker_buy_volume_btc", "trade_count")}
        kw.update({k: getattr(self, k)[s0:s1] for k in ("settle_ns", "rate", "ref_px", "ref_src", "ref_after_gap")})
        return Market(**kw, meta=dict(self.meta, slice=(int(i0), int(i1))))


def load_frozen(max_age_s: float = 300.0) -> Market:
    """The stage-4 frozen range (promoted market-2 bars, original candles, unready tail excluded)."""
    from hlhist import control_backtest as cb   # legacy pandas boundary (docs/performance_exceptions.md)
    from . import benchmark as bm
    b, f, o, meta = cb.load_inputs()
    arr = bm.market_arrays(b, f, o, max_age_s)
    meta = dict(meta, oracle_max_age_s=max_age_s)
    return Market(**arr, meta=meta)


# ---------------------------------------------------------------- fee schedule (vectorised, tier 0 taker)
def _iso_ns(s: str) -> int:
    return int(np.datetime64(s.replace("Z", "")).astype("datetime64[ns]").astype(np.int64))


def taker_rate_tier0(ts_ns: np.ndarray, path=SCHEDULE_PATH) -> tuple[np.ndarray, np.ndarray]:
    """(rate, uncertain) per timestamp: tier-0 taker rate of the dated version containing ts; uncertain where
    ts lies in that version's boundary uncertainty window (FeeResolver would refuse to price it)."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    ts = np.asarray(ts_ns, dtype=np.int64)
    rate = np.full(ts.shape, np.nan)
    unc = np.zeros(ts.shape, dtype=bool)
    for v in doc["versions"]:
        lo = _iso_ns(v["effective_from"]) if v["effective_from"] else I64_MIN
        hi = _iso_ns(v["effective_to"]) if v["effective_to"] else I64_MAX
        m = (ts >= lo) & (ts < hi)
        r = v["taker"] if v["kind"] == "flat" else next(t for t in v["tiers"]
                                                        if t["min_volume_14d_exclusive"] is None)["taker"]
        rate[m] = r
        for key in ("effective_from_uncertainty", "effective_to_uncertainty"):
            w = v.get(key)
            if w:
                unc |= m & (ts >= _iso_ns(w[0])) & (ts < _iso_ns(w[1]))
    return rate, unc


# ---------------------------------------------------------------- execution grid of one horizon
@dataclass
class Horizon:
    m: Market
    exe: np.ndarray             # bool[n]
    L: int                      # terminal minute (-1: nothing tradable)
    fee_open: np.ndarray        # float[n]
    fee_term: float
    G: np.ndarray               # float[n + 1]
    settle_min: np.ndarray      # minute index of each settlement
    flags: dict

    @property
    def n(self) -> int:
        return len(self.m)

    def time_of_exit(self, e: int) -> int:
        """Fill time of an exit with index e (e == L + 1: terminal close at the end of minute L)."""
        return int(self.m.t_ns[self.L] + NS_MIN) if e == self.L + 1 else int(self.m.t_ns[e])


def horizon(m: Market) -> Horizon:
    n = len(m)
    t = m.t_ns
    smin = (np.searchsorted(t, m.settle_ns, side="right") - 1).astype(np.int64)
    if len(smin) and (smin.min() < 0 or np.any(m.settle_ns >= t[smin] + NS_MIN)):
        raise ValueError("settlement outside the minute grid")
    has_settle = np.zeros(n, dtype=bool)
    has_settle[smin] = True
    fee_open, unc_open = taker_rate_tier0(t)
    exe = m.valid & np.r_[False, m.valid[:-1]] & ~has_settle & ~unc_open
    fee_end, unc_end = taker_rate_tier0(t + NS_MIN - NS_MS)
    term_ok = m.valid & ~has_settle & ~unc_end
    cand = np.flatnonzero(term_ok)
    L = int(cand[-1]) if len(cand) else -1
    if L >= 0:
        exe[L + 1:] = False
    # funding: ref*rate per settlement summed per minute, prefix over minutes
    unpriced = ~np.isfinite(m.ref_px) | ~np.isfinite(m.rate)
    per_min = np.zeros(n)
    np.add.at(per_min, smin, np.where(unpriced, 0.0, m.ref_px * m.rate))
    G = np.r_[0.0, np.cumsum(per_min)]
    flags = {"unpriced_settlements": int(unpriced.sum()), "proxy_priced_settlements": int((m.ref_src == 1).sum()),
             "settlement_minutes": int(has_settle.sum()), "fee_uncertain_minutes": int(unc_open.sum()),
             "executable_minutes": int(exe.sum()), "minutes": n, "valid_minutes": int(m.valid.sum())}
    if flags["unpriced_settlements"]:
        # holding through an unpriced settlement would silently count it as zero: refuse (no masking)
        raise ValueError(f"{flags['unpriced_settlements']} unpriced settlements in the horizon")
    return Horizon(m, exe, L, fee_open, float(fee_end[L]) if L >= 0 else np.nan, G, smin, flags)
