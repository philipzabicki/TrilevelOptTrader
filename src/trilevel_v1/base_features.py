"""BASE features: one formula + state contract for history (batch) and live (incremental) inputs.

Contract: docs/base_features_contract.md, configs/base_features.json. BASE is small, frozen and independent of any
Oracle, target or Student: 11 core features of the last closed and available 1-minute candle and the decision time,
plus extensions that passed the history/live source audit (separate column list, separate dataset, same key).

One Numba kernel (`_candle_kernel`) computes every candle feature sequentially with an explicit state (previous
minute, its log close / log volume, streak). The batch builder calls it once per day over the minute grid; the
incremental `BaseState.update_closed_candle` calls the very same kernel with one row. Calendar features are a
function of the decision time only (`calendar`), shared by both paths. Nothing here reads a target, a position or a
fitted parameter.

Missing data: a minute without a usable input yields null candle features (never 0); the two one-minute changes
need exactly the previous calendar minute; a gap or an invalid input breaks the streak. No backfill, interpolation,
scaling or imputation."""
from __future__ import annotations

import hashlib
import json
import logging
import subprocess
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO / "configs" / "base_features.json"
UTC = timezone.utc
NS_S = 1_000_000_000
NS_MIN = 60 * NS_S
NS_HOUR = 60 * NS_MIN
NS_DAY = 1440 * NS_MIN
NO_MINUTE = np.iinfo(np.int64).min  # state sentinel: no previous minute processed

CORE = ("log_return_1m", "candle_body_log_return", "candle_range_relative", "candle_body_pressure",
        "candle_close_location", "log_volume_btc", "log_volume_change_1m", "signed_candle_streak",
        "time_of_day_sin", "time_of_day_cos", "day_of_week")
CANDLE_FLOAT = CORE[:7]                       # float64 outputs of the kernel, in this order
CALENDAR = ("time_of_day_sin", "time_of_day_cos", "day_of_week")
KEY = ("minute_start", "bar_end", "decision_time")
# technical columns (never model inputs, never in feature lists)
TECH = ("input_state",)
INPUT_STATES = {0: "missing", 1: "candle", 2: "no_trade_minute", 3: "invalid"}

FEATURE_DTYPES = {**{c: pl.Float64 for c in CANDLE_FLOAT}, "signed_candle_streak": pl.Int32,
                  "time_of_day_sin": pl.Float64, "time_of_day_cos": pl.Float64, "day_of_week": pl.Int8}
EXT_DTYPES = {"log_trade_count_1m": pl.Float64, "taker_imbalance_1m": pl.Float64,
              "last_known_funding_rate": pl.Float64, "time_to_next_funding_seconds": pl.Float64,
              "perp_oracle_log_basis": pl.Float64}
TS = pl.Datetime("us", "UTC")


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def code_id() -> str:
    """Identifier of the code + contract that determine the values (kernel, adapters, config)."""
    h = hashlib.sha256()
    for p in (Path(__file__), CONFIG_PATH):
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def git_head() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD", "--", "src", "configs"], cwd=REPO) != 0
        return sha + ("+dirty" if dirty else "")
    except Exception:  # git missing: recorded, not fatal
        return "unknown"


# ------------------------------------------------------------------------------------------------ kernel
@njit(cache=True)
def _candle_kernel(minute, has_minute, has_candle, o, h, l, c, v, ist, fst, out_f, out_streak, out_state):
    """Sequential BASE candle features over rows with strictly increasing `minute` (epoch minutes; gaps allowed:
    a jump breaks the continuity). Writes out_f[i, 0..6] (CANDLE_FLOAT order, NaN = null), out_streak[i]
    (valid only where out_state[i] == 1) and out_state[i] (INPUT_STATES code).

    ist (int64[5], in/out): prev_minute, prev_price_ok, prev_sign, prev_streak, prev_vol_ok
    fst (float64[2], in/out): prev_log_close, prev_log1p_volume
    Returns -1 on success, else the index of the first non-increasing minute (nothing after it is written)."""
    n = minute.shape[0]
    for i in range(n):
        m = minute[i]
        if ist[0] != NO_MINUTE and m <= ist[0]:
            return i
        contiguous = ist[0] != NO_MINUTE and ist[0] == m - 1
        for k in range(7):
            out_f[i, k] = np.nan
        out_streak[i] = 0
        price_ok = False
        vol_ok = False
        state = 0
        oo = np.nan
        hh = np.nan
        ll = np.nan
        cc = np.nan
        if has_minute[i]:
            vv = v[i]
            vok = np.isfinite(vv) and vv >= 0.0
            if has_candle[i]:
                oo = o[i]
                hh = h[i]
                ll = l[i]
                cc = c[i]
                pok = (np.isfinite(oo) and np.isfinite(hh) and np.isfinite(ll) and np.isfinite(cc)
                       and oo > 0.0 and hh > 0.0 and ll > 0.0 and cc > 0.0
                       and ll <= min(oo, cc) and max(oo, cc) <= hh)
                if pok and vok:
                    price_ok = True
                    vol_ok = True
                    state = 1
                else:
                    state = 3
            elif vok:
                vol_ok = True
                state = 2
            else:
                state = 3
        out_state[i] = state
        lc = np.nan
        lv = np.nan
        s = 0
        st = 0
        if price_ok:
            lc = np.log(cc)
            out_f[i, 1] = lc - np.log(oo)
            rng = hh - ll
            out_f[i, 2] = rng / oo
            if rng > 0.0:
                out_f[i, 3] = (cc - oo) / rng
                out_f[i, 4] = (2.0 * cc - hh - ll) / rng
            else:  # valid flat candle H = L (then O = C = H): neutral values, no epsilon anywhere
                out_f[i, 3] = 0.0
                out_f[i, 4] = 0.0
            if contiguous and ist[1] == 1:
                out_f[i, 0] = lc - fst[0]
            if cc > oo:
                s = 1
            elif cc < oo:
                s = -1
            if s == 0:
                st = 0
            elif contiguous and ist[1] == 1 and ist[2] == s:
                st = ist[3] + s
            else:
                st = s
            out_streak[i] = st
        if vol_ok:
            lv = np.log1p(v[i])
            out_f[i, 5] = lv
            if contiguous and ist[4] == 1:
                out_f[i, 6] = lv - fst[1]
        ist[0] = m
        ist[1] = 1 if price_ok else 0
        ist[2] = s
        ist[3] = st
        ist[4] = 1 if vol_ok else 0
        fst[0] = lc
        fst[1] = lv
    return -1


def calendar(decision_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """time_of_day_sin/cos and day_of_week (Monday 0) of UTC decision times (epoch ns, int64). m counts minutes
    since UTC midnight including seconds/sub-seconds (integer at full minutes)."""
    d = np.asarray(decision_ns, dtype=np.int64)
    m = (d % NS_DAY).astype(np.float64) / float(NS_MIN)
    ang = 2.0 * np.pi * m / 1440.0
    dow = ((d // NS_DAY + 3) % 7).astype(np.int8)   # 1970-01-01 was a Thursday (= 3)
    return np.sin(ang), np.cos(ang), dow


# ------------------------------------------------------------------------------------------------ state
def _new_state_arrays():
    return np.array([NO_MINUTE, 0, 0, 0, 0], dtype=np.int64), np.array([np.nan, np.nan], dtype=np.float64)


def _hex(x: float) -> str:
    return float(x).hex()


class CorrectionConflict(RuntimeError):
    """A different value arrived for a minute that is already committed (policy: never overwritten silently)."""


class OutOfOrder(RuntimeError):
    pass


@dataclass
class BaseState:
    """Incremental BASE state. `update_closed_candle` commits one closed minute (candle, confirmed no-trade minute
    or missing/incomplete minute) through the same kernel as the batch builder. Re-sending the identical committed
    minute is a no-op (idempotent); a different value for it raises CorrectionConflict; an older minute raises
    OutOfOrder. `recent` keeps the last committed rows for `features_at`."""
    ist: np.ndarray = field(default_factory=lambda: _new_state_arrays()[0])
    fst: np.ndarray = field(default_factory=lambda: _new_state_arrays()[1])
    schema_version: str = "base-1.0"
    code_id: str = ""
    series_note: str = "new observed series at the first processed minute (no context before it)"
    last_input: tuple | None = None
    recent: deque = field(default_factory=lambda: deque(maxlen=8))

    @property
    def last_minute(self) -> int | None:
        return None if self.ist[0] == NO_MINUTE else int(self.ist[0])

    def update_closed_candle(self, minute_start_ns: int, o=np.nan, h=np.nan, l=np.nan, c=np.nan, v=np.nan,
                             has_minute: bool = True, has_candle: bool = True,
                             committed_at_ns: int | None = None) -> dict:
        minute = int(minute_start_ns) // NS_MIN
        if minute_start_ns % NS_MIN:
            raise ValueError("minute_start must be a full UTC minute")
        inp = (minute, bool(has_minute), bool(has_candle), *(_hex(x) for x in (o, h, l, c, v)))
        if self.last_minute is not None and minute == self.last_minute:
            if inp == self.last_input:
                return self.recent[-1][2]
            raise CorrectionConflict(f"minute {minute} already committed with other inputs")
        if self.last_minute is not None and minute < self.last_minute:
            raise OutOfOrder(f"minute {minute} < last committed {self.last_minute}")
        f = np.empty((1, 7))
        sk = np.empty(1, np.int64)
        stt = np.empty(1, np.int8)
        rc = _candle_kernel(np.array([minute], np.int64), np.array([has_minute]), np.array([has_candle]),
                            *(np.array([x], np.float64) for x in (o, h, l, c, v)), self.ist, self.fst, f, sk, stt)
        if rc != -1:
            raise OutOfOrder(f"kernel rejected minute {minute}")
        row = {k: (None if np.isnan(f[0, j]) else float(f[0, j])) for j, k in enumerate(CANDLE_FLOAT)}
        row["signed_candle_streak"] = int(sk[0]) if stt[0] == 1 else None
        row["input_state"] = INPUT_STATES[int(stt[0])]
        row["minute_start_ns"] = int(minute_start_ns)
        self.last_input = inp
        bar_end = int(minute_start_ns) + NS_MIN
        self.recent.append((int(minute_start_ns), int(committed_at_ns if committed_at_ns is not None else bar_end),
                            row))
        return row

    def features_at(self, decision_ns: int) -> dict:
        """Core features at a decision time from information available then: the latest committed minute row whose
        bar ended and which was committed at or before `decision_ns` (gap minutes are rows too, so an old candle is
        never carried over a gap). Calendar from the decision time. Technical fields: source_minute_start_ns,
        source_lag_s (decision - bar end of the source minute); not features."""
        src = None
        for ms, cat, row in reversed(self.recent):
            if ms + NS_MIN <= decision_ns and cat <= decision_ns:
                src = (ms, row)
                break
        sn, cs, dw = calendar(np.array([decision_ns], np.int64))
        out = {k: None for k in CANDLE_FLOAT}
        out["signed_candle_streak"] = None
        out["source_minute_start_ns"] = None
        out["source_lag_s"] = None
        if src is not None:
            out.update({k: src[1][k] for k in (*CANDLE_FLOAT, "signed_candle_streak")})
            out["source_minute_start_ns"] = src[0]
            out["source_lag_s"] = (decision_ns - src[0] - NS_MIN) / NS_S
        out.update(time_of_day_sin=float(sn[0]), time_of_day_cos=float(cs[0]), day_of_week=int(dw[0]),
                   decision_ns=int(decision_ns))
        return out

    # exact JSON round trip (floats as hex) for checkpoints
    def to_json(self) -> dict:
        return {"schema_version": self.schema_version, "code_id": self.code_id,
                "ist": [int(x) for x in self.ist], "fst": [_hex(x) for x in self.fst],
                "series_note": self.series_note, "last_input": list(self.last_input) if self.last_input else None,
                "recent": [[ms, cat, row] for ms, cat, row in self.recent]}

    @classmethod
    def from_json(cls, d: dict) -> "BaseState":
        s = cls(ist=np.array(d["ist"], dtype=np.int64), fst=np.array([float.fromhex(x) for x in d["fst"]]),
                schema_version=d["schema_version"], code_id=d["code_id"], series_note=d["series_note"],
                last_input=tuple(d["last_input"]) if d["last_input"] else None)
        s.recent.extend((int(ms), int(cat), row) for ms, cat, row in d["recent"])
        return s

    def state_key(self) -> str:
        """Comparable identity of the formula state (not of the `recent` view buffer)."""
        return json.dumps({"ist": [int(x) for x in self.ist], "fst": [_hex(x) for x in self.fst]})


# ------------------------------------------------------------------------------------------------ batch
def bar_inputs(bars: pl.DataFrame) -> dict[str, np.ndarray]:
    """Kernel inputs from canonical market bars (hlhist.bars schema). A candle = status trades with quality valid;
    a confirmed no-trade minute = status no_trades_confirmed (V = 0 confirmed, no OHLC). Everything else
    (source_gap, classification_uncertain, before/after source) is a missing minute."""
    st, q = bars["status"], bars["quality"]
    cand = ((st == "trades") & (q == "valid")).to_numpy()
    notr = (st == "no_trades_confirmed").to_numpy()
    f = {c: bars[c].cast(pl.Float64).fill_null(np.nan).to_numpy() for c in ("open", "high", "low", "close")}
    v = bars["volume_btc"].cast(pl.Float64).fill_null(np.nan).to_numpy().copy()
    v[notr] = 0.0
    ms = bars["minute_start"].dt.epoch("ns").to_numpy()
    return {"minute_start_ns": ms, "minute": ms // NS_MIN, "has_minute": cand | notr, "has_candle": cand,
            "o": f["open"], "h": f["high"], "l": f["low"], "c": f["close"], "v": v}


def run_kernel(inp: dict, state: BaseState) -> dict[str, np.ndarray]:
    n = len(inp["minute"])
    out_f = np.empty((n, 7))
    out_s = np.empty(n, np.int64)
    out_st = np.empty(n, np.int8)
    rc = _candle_kernel(inp["minute"], inp["has_minute"], inp["has_candle"], inp["o"], inp["h"], inp["l"],
                        inp["c"], inp["v"], state.ist, state.fst, out_f, out_s, out_st)
    if rc != -1:
        raise OutOfOrder(f"non-increasing minute at row {rc}")
    if n:
        last = n - 1
        state.last_input = (int(inp["minute"][last]), bool(inp["has_minute"][last]), bool(inp["has_candle"][last]),
                            *(_hex(inp[k][last]) for k in ("o", "h", "l", "c", "v")))
        for i in range(max(0, n - state.recent.maxlen), n):
            ms = int(inp["minute_start_ns"][i])
            row = {k: (None if np.isnan(out_f[i, j]) else float(out_f[i, j])) for j, k in enumerate(CANDLE_FLOAT)}
            row["signed_candle_streak"] = int(out_s[i]) if out_st[i] == 1 else None
            row["input_state"] = INPUT_STATES[int(out_st[i])]
            row["minute_start_ns"] = ms
            state.recent.append((ms, ms + NS_MIN, row))
    return {"f": out_f, "streak": out_s, "state": out_st}


def core_frame(inp: dict, res: dict, decision_ns: np.ndarray) -> pl.DataFrame:
    """Canonical core rows: key, 11 features (core order), technical input_state. Nulls (not NaN) where missing."""
    sn, cs, dw = calendar(decision_ns)
    ms = inp["minute_start_ns"]
    cols = {"minute_start": pl.Series(ms).cast(pl.Datetime("ns", "UTC")).cast(TS),
            "bar_end": pl.Series(ms + NS_MIN).cast(pl.Datetime("ns", "UTC")).cast(TS),
            "decision_time": pl.Series(decision_ns).cast(pl.Datetime("ns", "UTC")).cast(TS)}
    for j, k in enumerate(CANDLE_FLOAT):
        cols[k] = pl.Series(k, res["f"][:, j]).fill_nan(None)
    sk = pl.Series(np.where(res["state"] == 1, res["streak"], 0)).cast(pl.Int32)
    cols["signed_candle_streak"] = pl.select(pl.when(pl.Series(res["state"] == 1)).then(sk)).to_series()
    cols["time_of_day_sin"], cols["time_of_day_cos"] = pl.Series(sn), pl.Series(cs)
    cols["day_of_week"] = pl.Series(dw).cast(pl.Int8)
    cols["input_state"] = pl.Series(res["state"]).replace_strict(INPUT_STATES, return_dtype=pl.String)
    return pl.DataFrame(cols).select(*KEY, *CORE, *TECH)


def build_base(bars: pl.DataFrame, state: BaseState | None = None, availability_lag_s: float = 0.0
               ) -> tuple[pl.DataFrame, BaseState]:
    """Batch BASE core over a bar frame (one row per input minute, sorted). `state` carries the context of the
    previous chunk (None = new observed series). Reference decision time = bar_end + availability_lag_s."""
    state = state or BaseState(code_id=code_id())
    inp = bar_inputs(bars)
    res = run_kernel(inp, state)
    dec = inp["minute_start_ns"] + NS_MIN + int(round(availability_lag_s * NS_S))
    return core_frame(inp, res, dec), state


def decision_view(core: pl.DataFrame, decision_times: pl.Series, availability_lag_s: float = 0.0) -> pl.DataFrame:
    """Historical decision view: for each decision time d the source row is the latest minute with
    bar_end + lag <= d (the minute grid is complete, gaps are rows with null candle features, so an older candle is
    never used across a gap). Calendar is recomputed for d. Same definition as BaseState.features_at with
    committed_at = bar_end + lag."""
    d = decision_times.cast(pl.Datetime("ns", "UTC")).dt.epoch("ns").to_numpy()
    lag = int(round(availability_lag_s * NS_S))
    src = ((d - lag) // NS_MIN) * NS_MIN - NS_MIN
    sn, cs, dw = calendar(d)
    q = pl.DataFrame({"decision_time": pl.Series(d).cast(pl.Datetime("ns", "UTC")).cast(TS),
                      "minute_start": pl.Series(src).cast(pl.Datetime("ns", "UTC")).cast(TS)})
    cand = core.select("minute_start", *CANDLE_FLOAT, "signed_candle_streak")
    v = q.join(cand, on="minute_start", how="left", validate="m:1", maintain_order="left")
    return v.with_columns(time_of_day_sin=pl.Series(sn), time_of_day_cos=pl.Series(cs),
                          day_of_week=pl.Series(dw).cast(pl.Int8)).rename({"minute_start": "source_minute_start"})


# ------------------------------------------------------------------------------------------------ extensions
def trade_extensions(state_code: np.ndarray, trade_count: np.ndarray, vol_e8: np.ndarray, taker_buy_e8: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray]:
    """log_trade_count_1m = log1p(N), taker_imbalance_1m = (V_buy - V_sell) / (V_buy + V_sell) from exact e8
    integers; a confirmed no-trade minute gives 0 and 0; missing/invalid minutes give NaN (null)."""
    ok = state_code == 1
    notr = state_code == 2
    n = np.asarray(trade_count, dtype=np.float64)
    ltc = np.where(ok, np.log1p(np.where(ok, n, 0.0)), np.where(notr, 0.0, np.nan))
    ve = np.asarray(vol_e8, dtype=np.int64)
    tb = np.asarray(taker_buy_e8, dtype=np.int64)
    num = (2 * tb - ve).astype(np.float64)
    den = ve.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        imb = np.where(ok & (ve > 0), num / np.where(den > 0, den, 1.0), np.nan)
    imb = np.where(notr | (ok & (ve == 0)), 0.0, imb)
    return ltc, imb


def last_known(decision_ns: np.ndarray, avail_ns: np.ndarray, values: np.ndarray,
               known_until_ns: int | None = None) -> np.ndarray:
    """Value of the latest record available at each decision time (avail <= d). Records sorted by record time,
    availability non-decreasing (asserted). Decision times after `known_until_ns` (end of the record log) -> NaN."""
    a = np.asarray(avail_ns, dtype=np.int64)
    if len(a) > 1 and np.any(np.diff(a) < 0):
        raise ValueError("availability times must be non-decreasing in record order")
    d = np.asarray(decision_ns, dtype=np.int64)
    k = np.searchsorted(a, d, side="right") - 1
    out = np.where(k >= 0, np.asarray(values, dtype=np.float64)[np.clip(k, 0, None)], np.nan)
    if known_until_ns is not None:
        out = np.where(d <= known_until_ns, out, np.nan)
    return out


def time_to_next_funding(decision_ns: np.ndarray, hourly_since_ns: int) -> np.ndarray:
    """(next full UTC hour strictly after d) - d in seconds; NaN before the hourly schedule regime."""
    d = np.asarray(decision_ns, dtype=np.int64)
    nxt = (d // NS_HOUR + 1) * NS_HOUR
    return np.where(d >= hourly_since_ns, (nxt - d).astype(np.float64) / NS_S, np.nan)


def oracle_basis(decision_ns: np.ndarray, close: np.ndarray, candle_ok: np.ndarray, snap_ns: np.ndarray,
                 oracle_px: np.ndarray, max_age_s: float) -> tuple[np.ndarray, np.ndarray]:
    """perp_oracle_log_basis = ln(close) - ln(oracle) with the latest oracle observation at or before d and age
    <= max_age_s (causal as-of; no nearest/future snapshot, no carry over a long gap). Returns (basis, age_s)."""
    ok_px = np.isfinite(oracle_px) & (oracle_px > 0)
    sn, px = np.asarray(snap_ns)[ok_px], np.asarray(oracle_px)[ok_px]
    d = np.asarray(decision_ns, dtype=np.int64)
    k = np.searchsorted(sn, d, side="right") - 1
    has = k >= 0
    kk = np.clip(k, 0, None)
    age = np.where(has, (d - sn[kk]).astype(np.float64) / NS_S if len(sn) else np.nan, np.nan)
    use = has & (age <= max_age_s) & candle_ok
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.where(use, np.log(np.where(use, close, 1.0)) - np.log(px[kk] if len(sn) else 1.0), np.nan)
    return b, age


def funding_records(cfg: dict) -> dict:
    """Settled fundingHistory records with their history availability time = record time + the declared
    publication lag (configs: funding.history_publication_lag_s, ASSUMED); known until the end of the download."""
    from hlhist.io import sha256_file
    p = REPO / cfg["input"]["funding_file"]
    f = pl.read_parquet(p, columns=["time", "funding_rate_f64", "funding_rate_str", "run_end_ms"]).sort("time")
    if f["time"].n_unique() != f.height:
        raise RuntimeError("duplicate funding record times")
    lag = int(round(cfg["funding"]["history_publication_lag_s"] * NS_S))
    t = f["time"].to_numpy().astype(np.int64) * 1_000_000
    return {"time_ns": t, "avail_ns": t + lag, "rate": f["funding_rate_f64"].to_numpy(),
            "known_until_ns": int(f["run_end_ms"].max()) * 1_000_000, "sha256": sha256_file(p), "path": str(p)}


def ext_frame(cfg: dict, inp: dict, res: dict, bars: pl.DataFrame, dec: np.ndarray, fund: dict) -> pl.DataFrame:
    """Enabled extension columns for history rows (same key as core); bars give exact e8 trade aggregates."""
    cols = {}
    en = cfg["enabled_extension_columns"]
    if "log_trade_count_1m" in en or "taker_imbalance_1m" in en:
        ltc, imb = trade_extensions(res["state"], bars["trade_count"].fill_null(0).to_numpy(),
                                    bars["volume_btc_e8"].fill_null(0).to_numpy(),
                                    bars["taker_buy_volume_btc_e8"].fill_null(0).to_numpy())
        cols["log_trade_count_1m"], cols["taker_imbalance_1m"] = ltc, imb
    if "last_known_funding_rate" in en:
        cols["last_known_funding_rate"] = last_known(dec, fund["avail_ns"], fund["rate"], fund["known_until_ns"])
    if "time_to_next_funding_seconds" in en:
        cols["time_to_next_funding_seconds"] = time_to_next_funding(
            dec, int(utc(cfg["funding"]["hourly_schedule_since"]).timestamp()) * NS_S)
    if "perp_oracle_log_basis" in en:
        raise NotImplementedError("perp_oracle_log_basis is audit-only in base-1.0")
    ms = inp["minute_start_ns"]
    df = pl.DataFrame({"minute_start": pl.Series(ms).cast(pl.Datetime("ns", "UTC")).cast(TS),
                       "bar_end": pl.Series(ms + NS_MIN).cast(pl.Datetime("ns", "UTC")).cast(TS),
                       "decision_time": pl.Series(dec).cast(pl.Datetime("ns", "UTC")).cast(TS),
                       **{k: pl.Series(k, cols[k]).fill_nan(None) for k in en}})
    return df.select(*KEY, *en)


# ------------------------------------------------------------------------------------------------ storage
def output_root(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    return REPO / cfg["output"]["root"]


def day_dir(root: Path, kind: str, day: datetime) -> Path:
    return root / kind / f"date={day:%Y-%m-%d}"


def scan_core(root: Path | None = None) -> pl.LazyFrame:
    root = root or output_root()
    return pl.scan_parquet(str(root / "core" / "date=*" / "part-0.parquet"), hive_partitioning=False)


def scan_ext(root: Path | None = None) -> pl.LazyFrame:
    root = root or output_root()
    return pl.scan_parquet(str(root / "ext" / "date=*" / "part-0.parquet"), hive_partitioning=False)


def utc(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(UTC)


def days_between(start: datetime, end: datetime) -> list[datetime]:
    d = start.replace(hour=0, minute=0, second=0, microsecond=0)
    out = []
    while d < end:
        out.append(d)
        d += timedelta(days=1)
    return out
