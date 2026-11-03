"""Gap-aware feature helpers. A valid current bar does not make a rolling feature valid: every
minute of the window must be usable. Usable = quality 'valid' (market trades, certain
classification) or 'no_trades_confirmed' (price unchanged, previous close carried, flagged).
source_gap, classification_uncertain, before_first_source and after_last_source break the window,
so a return is never computed across a gap as if it were one step, and every gap is followed by a
fresh warm-up of `window` minutes."""
from __future__ import annotations

import numpy as np
import pandas as pd

USABLE = ("valid", "no_trades_confirmed")


def _ns(bars: pd.DataFrame) -> np.ndarray:
    return pd.DatetimeIndex(bars["minute_start"]).as_unit("ns").asi8


def usable(bars: pd.DataFrame) -> pd.Series:
    started = bars["status"].eq("trades").cummax()
    return bars["quality"].isin(USABLE) & started


def window_valid(bars: pd.DataFrame, window: int) -> pd.Series:
    """True where the last `window` minutes (incl. current) are all usable and consecutive."""
    ok = usable(bars).values
    contig = np.r_[True, np.diff(_ns(bars)) == 60_000_000_000]
    groups = np.cumsum(~(ok & contig))  # a new run starts at every unusable or non-contiguous minute
    run = pd.Series(ok.astype(int), index=bars.index).groupby(groups).cumsum()
    return run >= window


def carried_close(bars: pd.DataFrame) -> pd.Series:
    c = bars["close"].where(bars["status"].eq("trades"))
    return c.ffill().where(usable(bars))


def log_return(bars: pd.DataFrame, k: int) -> pd.Series:
    """log(close_t / close_{t-k}); NaN unless the k+1 minutes are usable and contiguous."""
    c = carried_close(bars)
    r = np.log(c / c.shift(k))
    return r.where(window_valid(bars, k + 1))


def warmup_report(bars: pd.DataFrame, windows: dict[str, int]) -> dict:
    """Per example feature config: minutes excluded beyond the unusable minutes themselves."""
    u = usable(bars)
    out = {"minutes": int(len(bars)), "unusable_minutes": int((~u).sum())}
    for name, w in windows.items():
        v = window_valid(bars, w)
        out[name] = {"window_min": w, "valid_minutes": int(v.sum()),
                     "excluded_minutes": int((~v).sum()),
                     "excluded_by_warmup": int((~v & u).sum()),
                     "valid_frac": float(v.mean())}
    return out


def gap_segments(bars: pd.DataFrame) -> pd.DataFrame:
    """Runs of unusable minutes after trading started: [start, end) and length."""
    u = usable(bars).values
    started = bars["status"].eq("trades").cummax().values
    bad = (~u) & started
    if not bad.any():
        return pd.DataFrame(columns=["start", "end", "minutes"])
    edges = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(int), [0]])))
    starts, ends = edges[::2], edges[1::2]
    ms = pd.DatetimeIndex(bars["minute_start"]).tz_convert(None).to_numpy()
    end_ts = [ms[e] if e < len(ms) else ms[-1] + np.timedelta64(1, "m") for e in ends]
    return pd.DataFrame({"start": ms[starts], "end": end_ts, "minutes": ends - starts})
