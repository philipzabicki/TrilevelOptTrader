"""BASE25 (schema base-2.0): the 15 base-1.0 columns + 10 higher-timeframe candle columns (docs/base_features_v2_contract.md,
configs/base_features_v2.json; instruction 2026-11-14 section 4).

The 15 base-1.0 columns are computed by the unchanged base-1.0 code (base_features._candle_kernel, calendar, ext_frame)
on the same inputs, so they are identical to base-1.0 on the same range. The 10 new columns are ln(C/O) and ln(H/L)
of the last CLOSED UTC bucket of 5m / 15m / 1h / 4h / 1D, aggregated from the canonical 1m candles by one Numba
kernel (`_htf_kernel`) with an explicit state (`HTFState`) shared by the batch builder (one call per day) and the
incremental path (one call per minute): a bucket is available from its end (decision_time = end of the 1m candle,
equality = available), stays constant until the next close, a bucket with a missing / invalid minute gives null
(kept on the time axis, never an older valid bucket), the first partial bucket of the series gives null until the
first complete close. No repair, interpolation, forward fill of raw prices or epsilon.

Layout (git-ignored): <root>/base25/date=YYYY-MM-DD/part-0.parquet (+ _meta.json with the start / end state of both
kernels), checkpoint.json (continuation state at the end of the built range), manifest.json, checks.json."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from . import base_features as bf

log = logging.getLogger(__name__)
REPO = bf.REPO
CONFIG_PATH = REPO / "configs" / "base_features_v2.json"
UTC = timezone.utc
NS_MIN = bf.NS_MIN
NO = np.iinfo(np.int64).min

HTF = (("5m", 5), ("15m", 15), ("1h", 60), ("4h", 240), ("1d", 1440))
HTF_MINUTES = np.array([m for _, m in HTF], np.int64)
HTF_COLUMNS = tuple(c for s, _ in HTF for c in (f"htf_body_log_return_{s}", f"htf_range_log_{s}"))
HTF_STATUS_COLUMNS = tuple(f"htf_status_{s}" for s, _ in HTF)
HTF_STATUS = {0: "valid", 1: "initial_partial_or_no_close", 2: "gap_bucket", 3: "no_trade_bucket"}
OLD15 = (*bf.CORE, "log_trade_count_1m", "taker_imbalance_1m", "last_known_funding_rate",
         "time_to_next_funding_seconds")
FEATURES = (*OLD15, *HTF_COLUMNS)
TECH = ("input_state", *HTF_STATUS_COLUMNS)
NI = len(HTF)
# integer state per interval: 0 bucket id, 1 minutes counted, 2 broken, 3 has trade, 4 first bucket started late,
# 5 status of the last closed bucket, 6 bucket finalised, 7 last processed minute (same for every interval)
NIST = 8
NFST = 6   # float state per interval: acc O, H, L, C, last body, last range


def load_config(path: Path = CONFIG_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def code_id() -> str:
    h = hashlib.sha256()
    for p in (Path(__file__), Path(bf.__file__), CONFIG_PATH, bf.CONFIG_PATH):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ kernel
@njit(cache=True)
def _close_bucket(ist, fst, k, I):
    """Finalise the current bucket of interval k (its last minute was processed or the series jumped past it)."""
    if ist[k, 1] == I and ist[k, 2] == 0 and ist[k, 3] == 1:
        fst[k, 4] = np.log(fst[k, 3] / fst[k, 0])
        fst[k, 5] = np.log(fst[k, 1] / fst[k, 2])
        ist[k, 5] = 0
    else:
        fst[k, 4] = np.nan
        fst[k, 5] = np.nan
        if ist[k, 4] == 1:
            ist[k, 5] = 1
        elif ist[k, 1] == I and ist[k, 2] == 0:
            ist[k, 5] = 3                      # complete, no missing minute, but no trade at all: undefined OHLC
        else:
            ist[k, 5] = 2
    ist[k, 6] = 1


@njit(cache=True)
def _htf_kernel(minute, state, o, h, l, c, mins, ist, fst, out_f, out_st):
    """Sequential HTF features over rows with strictly increasing `minute` (epoch minutes; absent minutes allowed).
    state: base_features input state codes (1 candle, 2 confirmed no-trade minute, 0 missing, 3 invalid).
    out_f[i, 2k] = ln(C/O), out_f[i, 2k+1] = ln(H/L) of the last bucket of interval k closed at or before the end of
    minute i (NaN = null); out_st[i, k] = status of that bucket. Returns -1 or the first non-increasing index."""
    n = minute.shape[0]
    nk = mins.shape[0]
    for i in range(n):
        m = minute[i]
        if ist[0, 7] != NO and m <= ist[0, 7]:
            return i
        s = state[i]
        for k in range(nk):
            I = mins[k]
            b = m // I
            cur = ist[k, 0]
            if cur != b:
                if cur != NO and ist[k, 6] == 0:
                    _close_bucket(ist, fst, k, I)          # jumped past the end of an unfinished bucket
                if cur != NO and b > cur + 1:
                    fst[k, 4] = np.nan                     # whole buckets without any row closed in between
                    fst[k, 5] = np.nan
                    ist[k, 5] = 2
                ist[k, 4] = 1 if (cur == NO and m != b * I) else 0
                ist[k, 0] = b
                ist[k, 1] = 0
                ist[k, 2] = 0
                ist[k, 3] = 0
                ist[k, 6] = 0
                if cur == NO:
                    ist[k, 5] = 1
            ist[k, 1] += 1
            if s == 0 or s == 3:
                ist[k, 2] = 1
            elif s == 1:
                if ist[k, 3] == 0:
                    fst[k, 0] = o[i]
                    fst[k, 1] = h[i]
                    fst[k, 2] = l[i]
                    ist[k, 3] = 1
                else:
                    if h[i] > fst[k, 1]:
                        fst[k, 1] = h[i]
                    if l[i] < fst[k, 2]:
                        fst[k, 2] = l[i]
                fst[k, 3] = c[i]
            if m == (b + 1) * I - 1:
                _close_bucket(ist, fst, k, I)
            out_f[i, 2 * k] = fst[k, 4]
            out_f[i, 2 * k + 1] = fst[k, 5]
            out_st[i, k] = ist[k, 5]
            ist[k, 7] = m
    return -1


def _new_state():
    ist = np.zeros((NI, NIST), np.int64)
    ist[:, 0] = NO
    ist[:, 5] = 1
    ist[:, 7] = NO
    fst = np.full((NI, NFST), np.nan)
    return ist, fst


@dataclass
class HTFState:
    ist: np.ndarray = field(default_factory=lambda: _new_state()[0])
    fst: np.ndarray = field(default_factory=lambda: _new_state()[1])
    schema_version: str = "base-2.0"

    def to_json(self) -> dict:
        return {"schema_version": self.schema_version, "intervals": [s for s, _ in HTF],
                "ist": [[int(x) for x in r] for r in self.ist], "fst": [[float(x).hex() for x in r] for r in self.fst]}

    @classmethod
    def from_json(cls, d: dict) -> "HTFState":
        if d["intervals"] != [s for s, _ in HTF]:
            raise ValueError("HTF state intervals differ from the contract")
        return cls(ist=np.array(d["ist"], np.int64), fst=np.array([[float.fromhex(x) for x in r] for r in d["fst"]]),
                   schema_version=d["schema_version"])

    def key(self) -> str:
        return json.dumps({"ist": self.to_json()["ist"], "fst": self.to_json()["fst"]})

    def update(self, minute_start_ns: int, state_code: int, o=np.nan, h=np.nan, l=np.nan, c=np.nan) -> dict:
        """Incremental entry point: one closed minute (same kernel as the batch path)."""
        if minute_start_ns % NS_MIN:
            raise ValueError("minute_start must be a full UTC minute")
        f = np.empty((1, 2 * NI))
        st = np.empty((1, NI), np.int8)
        rc = _htf_kernel(np.array([minute_start_ns // NS_MIN], np.int64), np.array([state_code], np.int8),
                         *(np.array([x], np.float64) for x in (o, h, l, c)), HTF_MINUTES, self.ist, self.fst, f, st)
        if rc != -1:
            raise bf.OutOfOrder(f"HTF kernel rejected minute {minute_start_ns // NS_MIN}")
        row = {k: (None if np.isnan(f[0, j]) else float(f[0, j])) for j, k in enumerate(HTF_COLUMNS)}
        row.update({k: int(st[0, j]) for j, k in enumerate(HTF_STATUS_COLUMNS)})
        return row


def run_htf(inp: dict, state_code: np.ndarray, st: HTFState) -> tuple[np.ndarray, np.ndarray]:
    n = len(inp["minute"])
    f = np.empty((n, 2 * NI))
    s = np.empty((n, NI), np.int8)
    rc = _htf_kernel(inp["minute"], state_code.astype(np.int8), inp["o"], inp["h"], inp["l"], inp["c"], HTF_MINUTES,
                     st.ist, st.fst, f, s)
    if rc != -1:
        raise bf.OutOfOrder(f"non-increasing minute at row {rc}")
    return f, s


# ------------------------------------------------------------------------------------------------ frames
def base1_cfg() -> dict:
    return bf.load_config()


def funding_dev(cfg2: dict) -> dict:
    """Funding records restricted to availability <= the range end (decisions of the range see the same values as
    base-1.0; nothing after the range is used)."""
    fund = bf.funding_records(base1_cfg())
    end = bf.utc(cfg2["range"]["end"])
    lim = int(end.timestamp()) * bf.NS_S
    keep = fund["avail_ns"] <= lim
    return dict(fund, time_ns=fund["time_ns"][keep], avail_ns=fund["avail_ns"][keep], rate=fund["rate"][keep],
                known_until_ns=lim)


def frame(bars: pl.DataFrame, bstate: bf.BaseState, hstate: HTFState, fund: dict, cfg1: dict) -> pl.DataFrame:
    """BASE25 rows of a bar frame (sorted minutes); both states carried in place."""
    inp = bf.bar_inputs(bars)
    res = bf.run_kernel(inp, bstate)
    lag = int(round(cfg1["time"]["history_availability_lag_s"] * bf.NS_S))
    dec = inp["minute_start_ns"] + NS_MIN + lag
    core = bf.core_frame(inp, res, dec)
    ext = bf.ext_frame(cfg1, inp, res, bars, dec, fund)
    hf, hs = run_htf(inp, res["state"], hstate)
    cols = {k: pl.Series(k, hf[:, j]).fill_nan(None) for j, k in enumerate(HTF_COLUMNS)}
    cols.update({k: pl.Series(k, hs[:, j]).cast(pl.Int8) for j, k in enumerate(HTF_STATUS_COLUMNS)})
    out = pl.concat([core, ext.select(cfg1["enabled_extension_columns"]), pl.DataFrame(cols)], how="horizontal")
    return out.select(*bf.KEY, *FEATURES, *TECH)


# ------------------------------------------------------------------------------------------------ build
def output_root(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    return REPO / cfg["output"]["root"]


def scan(root: Path | None = None) -> pl.LazyFrame:
    root = root or output_root()
    return pl.scan_parquet(str(root / "base25" / "date=*" / "part-0.parquet"), hive_partitioning=False)


def _state_key(b: bf.BaseState, h: HTFState) -> str:
    return hashlib.sha1((b.state_key() + h.key()).encode()).hexdigest()


def build(cfg: dict | None = None, root: Path | None = None, end: str | None = None, force: bool = False,
          write_threads: int = 4) -> dict:
    """Day partitions of [range.start, end or range.end); resume: a day with the same code id, input hash, bounds and
    start state is skipped and its stored end state continues the chain."""
    from hlhist.io import atomic_write_json, atomic_write_parquet, sha256_file
    from . import base_pipeline as bp
    t0 = time.perf_counter()
    cfg = cfg or load_config()
    cfg1 = base1_cfg()
    root = Path(root or output_root(cfg))
    s = bf.utc(cfg["range"]["start"])
    e = bf.utc(end or cfg["range"]["end"])
    if e > bf.utc(cfg["range"]["end"]):
        raise ValueError("BASE25 of this stage ends at the development end (holdout not read)")
    broot = bp.bar_root(cfg1)
    cid = code_id()
    fund = funding_dev(cfg)
    bstate, hstate = bf.BaseState(code_id=bf.code_id()), HTFState()
    stats = {"days": 0, "computed": 0, "skipped": 0, "rows": 0}
    pool = ThreadPoolExecutor(max_workers=write_threads)
    pending = []

    def write(df, d, meta):
        atomic_write_parquet(df, d / "part-0.parquet")
        meta["sha256"] = sha256_file(d / "part-0.parquet")
        atomic_write_json(meta, d / "_meta.json")

    for day in bf.days_between(s, e):
        lo, hi = max(day, s), min(day + timedelta(days=1), e)
        stats["days"] += 1
        bfile, bsha = bp.bar_day_file(broot, day)
        d = root / "base25" / f"date={day:%Y-%m-%d}"
        want = {"code_id": cid, "bar_sha256": bsha, "lo": lo.isoformat(), "hi": hi.isoformat(),
                "funding_sha256": fund["sha256"], "start_state": _state_key(bstate, hstate)}
        mp = d / "_meta.json"
        if not force and mp.exists() and (d / "part-0.parquet").exists():
            meta = json.loads(mp.read_text())
            if {k: meta.get(k) for k in want} == want:
                bstate = bf.BaseState.from_json(meta["end_base_state"])
                hstate = HTFState.from_json(meta["end_htf_state"])
                stats["skipped"] += 1
                continue
        from hlhist import bars as barsmod
        b = (pl.scan_parquet(str(bfile), schema=barsmod.BAR_SCHEMA, hive_partitioning=False).select(bp.BAR_COLUMNS)
             .filter((pl.col("minute_start") >= lo) & (pl.col("minute_start") < hi)).sort("minute_start").collect())
        df = frame(b, bstate, hstate, fund, cfg1)
        meta = dict(want, rows=df.height, end_base_state=bstate.to_json(), end_htf_state=hstate.to_json(),
                    written_at=datetime.now(UTC).isoformat())
        pending.append(pool.submit(write, df, d, meta))
        while len(pending) > 4 * write_threads:
            pending.pop(0).result()
        stats["computed"] += 1
        stats["rows"] += df.height
    for f in pending:
        f.result()
    pool.shutdown()
    atomic_write_json({"last_minute_exclusive": e.isoformat(), "code_id": cid, "base_state": bstate.to_json(),
                       "htf_state": hstate.to_json(), "written_at": datetime.now(UTC).isoformat()},
                      root / "checkpoint.json")
    stats["wall_s"] = round(time.perf_counter() - t0, 2)
    write_manifest(cfg, root, s, e, stats)
    return stats


def write_manifest(cfg, root, s, e, stats) -> dict:
    from hlhist.io import atomic_write_json
    from . import base_pipeline as bp
    lf = scan(root).filter((pl.col("minute_start") >= s) & (pl.col("minute_start") < e))
    summ = lf.select(pl.len().alias("rows"), *[pl.col(c).null_count().alias(c) for c in FEATURES]).collect()
    metas = sorted((root / "base25").glob("date=*/_meta.json"))
    chain = "".join(json.loads(p.read_text())["sha256"] for p in metas)
    formulas = dict(bp.FORMULAS)
    for sname, mins in HTF:
        formulas[f"htf_body_log_return_{sname}"] = f"ln(C/O) of the last closed complete {mins}-minute UTC bucket"
        formulas[f"htf_range_log_{sname}"] = f"ln(H/L) of the last closed complete {mins}-minute UTC bucket"
    man = {"schema_version": cfg["schema_version"], "config": "configs/base_features_v2.json", "contract": cfg["doc"],
           "code_id": code_id(), "git_head": bf.git_head(), "built_at": datetime.now(UTC).isoformat(),
           "feature_columns": list(FEATURES), "key_columns": list(bf.KEY), "technical_columns": list(TECH),
           "formulas": {c: formulas[c] for c in FEATURES},
           "range": {"start": s.isoformat(), "end_exclusive": e.isoformat(), "rows": int(summ["rows"][0])},
           "null_counts": {c: int(summ[c][0]) for c in FEATURES}, "partitions": len(metas),
           "partition_chain_sha256": hashlib.sha256(chain.encode()).hexdigest(), "last_build": stats,
           "parent": cfg["parent"]}
    atomic_write_json(man, root / "manifest.json")
    return man


# ------------------------------------------------------------------------------------------------ loader
def load(root: Path | None = None, end: str | None = None) -> tuple[list[str], np.ndarray, dict]:
    """BASE25 features (float64, NaN = null) on the minute grid [range.start, end); filtered before materialisation.
    Requires checks.json ok. Returns (names, X, meta with minute_start_ns, manifest identity)."""
    cfg = load_config()
    root = Path(root or output_root(cfg))
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    chk = json.loads((root / "checks.json").read_text(encoding="utf-8"))
    if not chk.get("ok"):
        raise RuntimeError("BASE25 checks.json is not ok")
    if man["feature_columns"] != list(FEATURES):
        raise RuntimeError("BASE25 manifest columns differ from the code")
    s = bf.utc(cfg["range"]["start"])
    e = bf.utc(end or cfg["range"]["end"])
    df = scan(root).filter((pl.col("minute_start") >= s) & (pl.col("minute_start") < e)) \
        .select("minute_start", *FEATURES).sort("minute_start").collect()
    n = int((e - s).total_seconds() // 60)
    if df.height != n:
        raise RuntimeError(f"BASE25 rows {df.height} != {n}")
    x = df.select([pl.col(c).cast(pl.Float64) for c in FEATURES]).fill_null(np.nan).to_numpy()
    meta = {"schema_version": man["schema_version"], "code_id": man["code_id"],
            "partition_chain_sha256": man["partition_chain_sha256"], "columns": list(FEATURES),
            "minute_start_ns": df["minute_start"].dt.epoch("ns").to_numpy()}
    return list(FEATURES), np.ascontiguousarray(x), meta


# ------------------------------------------------------------------------------------------------ reference
def reference_htf(bars: pl.DataFrame) -> pl.DataFrame:
    """Independent re-statement with Polars (no shared code with the kernel): bucket aggregation by integer bucket id,
    completeness by the count of present good minutes, as-of join on the bucket end <= decision_time. Assumes the
    minute grid of `bars` is complete (one row per minute; gaps are rows) as in the canonical bar files."""
    good = (((pl.col("status") == "trades") & (pl.col("quality") == "valid") & (pl.col("low") > 0)
             & (pl.col("open") > 0) & (pl.col("close") > 0) & (pl.col("high") > 0)
             & (pl.col("low") <= pl.min_horizontal("open", "close")) & (pl.col("max_oc") <= pl.col("high"))
             & (pl.col("volume_btc") >= 0)) | (pl.col("status") == "no_trades_confirmed"))
    tr = (pl.col("status") == "trades")
    b = bars.with_columns(m=pl.col("minute_start").dt.epoch("ns") // NS_MIN,
                          max_oc=pl.max_horizontal("open", "close")).with_columns(_good=good.fill_null(False),
                                                                                    _tr=tr & good.fill_null(False))
    first_m = int(b["m"].min())
    out = b.select("minute_start", "m")
    for sname, I in HTF:
        g = (b.with_columns(bk=pl.col("m") // I)
             .group_by("bk").agg(n=pl.len(), ng=pl.col("_good").sum(), ntr=pl.col("_tr").sum(),
                                 O=pl.col("open").filter("_tr").first(), H=pl.col("high").filter("_tr").max(),
                                 L=pl.col("low").filter("_tr").min(), C=pl.col("close").filter("_tr").last())
             .with_columns(end_m=(pl.col("bk") + 1) * I))
        ok = (pl.col("n") == I) & (pl.col("ng") == I) & (pl.col("ntr") > 0)
        g = g.with_columns(body=pl.when(ok).then((pl.col("C") / pl.col("O")).log()),
                           rng=pl.when(ok).then((pl.col("H") / pl.col("L")).log()),
                           st=pl.when(ok).then(0).when(pl.col("bk") * I < first_m).then(1)
                           .when((pl.col("n") == I) & (pl.col("ng") == I)).then(3).otherwise(2).cast(pl.Int8))
        g = g.sort("end_m").select("end_m", pl.col("body").alias(f"htf_body_log_return_{sname}"),
                                   pl.col("rng").alias(f"htf_range_log_{sname}"), pl.col("st").alias(f"htf_status_{sname}"))
        out = out.with_columns(dm=pl.col("m") + 1).sort("dm").join_asof(g, left_on="dm", right_on="end_m",
                                                                         strategy="backward").drop("dm", "end_m")
        out = out.with_columns(pl.col(f"htf_status_{sname}").fill_null(1))
    return out.sort("minute_start").select("minute_start", *HTF_COLUMNS, *HTF_STATUS_COLUMNS)
