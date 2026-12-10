"""Exploratory audit of the 354 predictors used by rl_mlp_oracle_v6 and rl_tcn_oracle_v2 (worktree TrilevelOptTrader-mlp6).

Read-only audit of the network inputs: provenance and hashes, per feature x period distributions (raw and after the
stored production scaler), missing values, drift between training months and July, redundancy, timestamp alignment
and truncated-history causality of the generators. Nothing here changes a generator, the feature set, the scaler or
a model, and nothing is trained.

    python -m trilevel_v1.rl.feature_audit stats     # provenance, split, scaler check, per feature x period tables
    python -m trilevel_v1.rl.feature_audit corr      # identical columns + Pearson / Spearman on a training sample
    python -m trilevel_v1.rl.feature_audit align     # timestamp grid, t / t + 1 alignment, HTF availability
    python -m trilevel_v1.rl.feature_audit causal    # truncated-history checks of all 33 generators + BASE25

Rows: only the development rows (< 2026-08-01). The replay months August..October are dropped right after the
feature archive is decompressed and are never used in any statistic. Periods follow the launcher split
(mlp_oracle6.Context): decision row t belongs to the period of its target minute t + 1.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

WT = Path(__file__).resolve().parents[3]                       # TrilevelOptTrader-rl
MLP6 = WT.parent / "TrilevelOptTrader-mlp6"
FEAT = WT / "data" / "rl" / "features2"
OUT = WT / "reports" / "rl_feature_audit_v1"
RUNS = {"tcn_oracle_v2": MLP6 / "data/rl/runs/tcn_oracle_v2", "mlp_oracle_v6": MLP6 / "data/rl/runs/mlp_oracle_v6",
        "tcn_oracle_v1": MLP6 / "data/rl/runs/tcn_oracle_v1", "mlp_oracle_v6_tcn": MLP6 / "data/rl/runs/mlp_oracle_v6_tcn"}
CFGS = {"tcn_oracle_v2": MLP6 / "configs/rl_tcn_oracle_v2.json", "mlp_oracle_v6": MLP6 / "configs/rl_mlp_oracle_v6.json"}
WARM = 43200                                                   # mlp_oracle.WARM (first eligible decision row)
JULY = "2026-07-01T00:00:00Z"
DEV_END = "2026-08-01T00:00:00Z"
NS_MIN = 60 * 10 ** 9
SEED = 37
QS = (0.1, 1, 5, 25, 50, 75, 95, 99, 99.9)
THREADS = 12
# thresholds fixed before the statistics were looked at
TH = {"missing_material": 0.001,          # > 0.1 % NaN on training or July rows = material missing values
      "near_constant_top_share": 0.99,    # the most frequent value covers >= 99 % of the finite training rows
      "near_constant_unique": 10,         # or <= 10 distinct finite values
      "z_extreme": (5.0, 10.0),
      "z_extreme_feature": 1e-4,          # >= 0.01 % of training rows with |z| > 10 -> feature with extreme values
      "spike_tail_share": 0.5,            # top 0.1 % rows carry >= 50 % of the training sum of squares around the mean
      "spike_sd_ratio": 3.0,              # or sd >= 3 x IQR / 1.349
      "drift_median_iqr": 0.5,            # |median(month) - median(train)| / IQR(train)
      "drift_iqr_ratio": (0.5, 2.0),
      "drift_ks": 0.2,
      "freeze_change_ratio": 0.25,        # change share of a month < 25 % of the training change share
      "redundant_r": 0.95, "redundant_r_strict": 0.99, "corr_min_common": 10000,
      "corr_sample_rows": 200000}


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _jw(obj, p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=_default), encoding="utf-8")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def sha_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def ns(s: str) -> int:
    return int(dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()) * 10 ** 9


def utc(t_ns) -> str:
    return dt.datetime.fromtimestamp(int(t_ns) / 1e9, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")


def log(msg: str) -> None:
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ================================================================================================= inventory
BASE_INFO = {
    "log_return_1m": ("log(C_t / C_t-1)", "log price", "1m, previous minute"),
    "candle_body_log_return": ("log(C / O) of candle t", "log price", "1m"),
    "candle_range_relative": ("(H - L) / O", "fraction of price", "1m"),
    "candle_body_pressure": ("(C - O) / (H - L)", "[-1, 1]", "1m"),
    "candle_close_location": ("(2C - H - L) / (H - L)", "[-1, 1]", "1m"),
    "log_volume_btc": ("log1p(volume BTC)", "log BTC", "1m"),
    "log_volume_change_1m": ("log1p(V_t) - log1p(V_t-1)", "log ratio", "1m, previous minute"),
    "signed_candle_streak": ("signed count of consecutive same-sign candles", "candles", "unbounded run"),
    "time_of_day_sin": ("sin(2 pi minute-of-day / 1440) of the decision time", "[-1, 1]", "calendar"),
    "time_of_day_cos": ("cos(2 pi minute-of-day / 1440)", "[-1, 1]", "calendar"),
    "day_of_week": ("UTC weekday, Monday 0", "0..6", "calendar"),
    "log_trade_count_1m": ("log1p(number of trades)", "log count", "1m"),
    "taker_imbalance_1m": ("(V_buy - V_sell) / (V_buy + V_sell)", "[-1, 1]", "1m"),
    "last_known_funding_rate": ("last published hourly funding rate", "rate per hour", "1h step"),
    "time_to_next_funding_seconds": ("seconds to the next funding settlement", "s", "1h saw-tooth"),
}
for _s, _m in (("5m", 5), ("15m", 15), ("1h", 60), ("4h", 240), ("1d", 1440)):
    BASE_INFO[f"htf_body_log_return_{_s}"] = (f"ln(C / O) of the last closed UTC {_s} bucket", "log price",
                                              f"{_m} min bucket, constant until next close")
    BASE_INFO[f"htf_range_log_{_s}"] = (f"ln(H / L) of the last closed UTC {_s} bucket", "log price",
                                        f"{_m} min bucket, constant until next close")
FAMILY_UNITS = {"MA": "log price", "MACD": "fraction of price", "BB": "std units", "KC": "ATR units",
                "ADX": "0..100 points", "STOCH": "0..100 points", "CHAIKIN": "minutes of volume",
                "VP": "log density ratio / volume share", "RP": "decayed reaction strength / bins"}


def _lookback(fam: str, params: dict, col: str) -> str:
    if fam in ("VP", "RP"):
        for h in ("short", "medium", "long", "all"):
            if f"_{h}_" in col:
                if h == "all":
                    return "horizon all: no decay, accumulates from 2025-03-22 10:48"
                return f"horizon {h}: half-life {params[f'{h}_half_life']} min (exponential, from 2025-03-22)"
        return ""
    keys = sorted(k for k in params if "period" in k)
    return ", ".join(f"{k}={params[k]}" for k in keys)


def inventory(meta: dict) -> pl.DataFrame:
    confs = {c["key"]: c for c in meta["configurations"]}
    rows = []
    for j, (name, pv) in enumerate(zip(meta["columns"], meta["provenance"])):
        if pv["column"] != name:
            raise RuntimeError("provenance order differs from the column order")
        if pv["source"] == "BASE25":
            d, u, lb = BASE_INFO[name]
            rows.append({"j": j, "feature": name, "family": "BASE25", "generator": "BASE25", "key": "",
                         "trials": "", "source": f"BASE25 {pv['schema']}", "definition": d, "unit": u,
                         "interval_lookback": lb, "params": ""})
        else:
            c = confs[pv["key"]]
            tr = sorted({t["trial"] for t in pv["trials"]})
            fam_label = "+".join(tr) if len(tr) > 1 else tr[0]
            rows.append({"j": j, "feature": name, "family": fam_label, "generator": pv["family"], "key": pv["key"],
                         "trials": json.dumps(pv["trials"]), "source": "featgen.gen3 on repair v2 OHLCV",
                         "definition": name.split(pv["key"] + "_", 1)[1], "unit": FAMILY_UNITS[pv["family"]],
                         "interval_lookback": _lookback(pv["family"], c["params"], name),
                         "params": json.dumps(c["params"], sort_keys=True)})
    return pl.DataFrame(rows)


# ================================================================================================= loading
class Dev:
    """Development rows of the features2 table (replay rows dropped immediately), split as mlp_oracle6.Context."""

    def __init__(self):
        t0 = time.perf_counter()
        self.meta = _j(FEAT / "meta.json")
        self.names = list(self.meta["columns"])
        n = int(self.meta["dev_rows"])
        with np.load(FEAT / "features.npz") as z:
            self.minute = np.array(z["minute_start_ns"][:n])
            self.avail = np.array(z["avail_ns"][:n])
            self.syn = np.array(z["synthetic"][:n]).astype(bool)
            X = z["X"]
            self.Xf = np.asfortranarray(X[:n])                  # column-contiguous development rows only
            del X
        self.n = n
        if int(self.minute[-1]) + NS_MIN != ns(DEV_END):
            raise RuntimeError("development rows do not end at 2026-08-01")
        t = np.arange(n)
        elig = (t >= WARM) & (t <= n - 2)
        ms = int(np.searchsorted(self.minute, ns(JULY)))
        self.ms = ms
        self.train = np.flatnonzero(elig & (t + 1 < ms))
        self.july = np.flatnonzero(elig & (t + 1 >= ms) & (t + 1 < n))
        self.load_s = time.perf_counter() - t0

    def periods(self) -> dict:
        """name -> (lo, hi) contiguous row range [lo, hi)."""
        p = {"warmup": (0, WARM), "train": (int(self.train[0]), int(self.train[-1]) + 1),
             "july": (int(self.july[0]), int(self.july[-1]) + 1)}
        lab = self.minute[self.train + 1]
        months = np.array([utc(x)[:7] for x in lab[::1440]])
        for m in sorted(set(months)):
            a = ns(f"{m}-01T00:00:00Z")
            y, mo = int(m[:4]), int(m[5:])
            b = ns(f"{y + (mo == 12)}-{(mo % 12) + 1:02d}-01T00:00:00Z")
            sel = np.flatnonzero((lab >= a) & (lab < b))
            if len(sel):
                p[f"train_{m}"] = (int(self.train[sel[0]]), int(self.train[sel[-1]]) + 1)
        return p


# ================================================================================================= statistics
def _runs(mask: np.ndarray) -> tuple[int, int]:
    """Longest run of True: (length, start index)."""
    if not mask.any():
        return 0, -1
    m = np.r_[False, mask, False].astype(np.int8)
    d = np.diff(m)
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    k = int(np.argmax(e - s))
    return int(e[k] - s[k]), int(s[k])


def col_stats(x: np.ndarray) -> dict:
    n = len(x)
    nan = np.isnan(x)
    pinf = np.isposinf(x)
    ninf = np.isneginf(x)
    fin = ~(nan | pinf | ninf)
    f = x[fin]
    r = {"n": n, "n_finite": int(fin.sum()), "share_nan": nan.mean() if n else np.nan,
         "share_pinf": pinf.mean() if n else np.nan, "share_ninf": ninf.mean() if n else np.nan}
    nonfin_run, nonfin_start = _runs(~fin)
    r["longest_missing_run"] = nonfin_run
    r["longest_missing_run_start"] = nonfin_start
    if len(f) == 0:
        r.update({"share_zero": np.nan, "n_unique": 0, "top_value_share": np.nan})
        for k in ("min", "max", "mean", "std", "median", "iqr", "change_share", "longest_const_run",
                  "tail_ss_share", "sd_over_robust", *[f"p{q:g}" for q in QS]):
            r[k] = np.nan
        return r
    r["share_zero"] = float((f == 0).mean())
    u, cnt = np.unique(f, return_counts=True)
    r["n_unique"] = int(len(u))
    r["top_value_share"] = float(cnt.max() / len(f))
    r["top_value"] = float(u[np.argmax(cnt)])
    r["min"], r["max"] = float(f.min()), float(f.max())
    r["mean"], r["std"] = float(f.mean()), float(f.std())
    pq = np.percentile(f, QS)
    for q, v in zip(QS, pq):
        r[f"p{q:g}"] = float(v)
    r["median"] = r["p50"]
    r["iqr"] = r["p75"] - r["p25"]
    both = fin[1:] & fin[:-1]
    ch = (x[1:] != x[:-1]) & both
    r["change_share"] = float(ch.sum() / both.sum()) if both.any() else np.nan
    same = (x[1:] == x[:-1]) & both
    cr, _ = _runs(same)
    r["longest_const_run"] = cr + 1 if cr else 1
    dev = (f - r["mean"]) ** 2
    ss = dev.sum()
    k = max(1, int(np.ceil(0.001 * len(f))))
    r["tail_ss_share"] = float(np.partition(dev, len(dev) - k)[-k:].sum() / ss) if ss > 0 else np.nan
    rob = r["iqr"] / 1.349
    r["sd_over_robust"] = float(r["std"] / rob) if rob > 0 else (np.inf if r["std"] > 0 else np.nan)
    return r


def z_col(x: np.ndarray, med: float, mu: float, sc: float) -> np.ndarray:
    """prep.apply on one column (identical element-wise arithmetic)."""
    xf = np.where(np.isfinite(x), x, np.nan)
    xi = np.where(np.isnan(xf), med, xf)
    return ((xi - mu) / sc).astype(np.float32)


def z_stats(x: np.ndarray, z: np.ndarray) -> dict:
    imp = ~np.isfinite(x)
    a = np.abs(z)
    pq = np.percentile(z, (0.1, 1, 50, 99, 99.9))
    return {"z_share_imputed": float(imp.mean()), "z_mean": float(z.mean(dtype=np.float64)),
            "z_std": float(z.std(dtype=np.float64)), "z_min": float(z.min()), "z_max": float(z.max()),
            "z_p0.1": float(pq[0]), "z_p1": float(pq[1]), "z_p50": float(pq[2]), "z_p99": float(pq[3]),
            "z_p99.9": float(pq[4]), "z_n_abs_gt5": int((a > 5).sum()), "z_n_abs_gt10": int((a > 10).sum()),
            "z_share_abs_gt5": float((a > 5).mean()), "z_share_abs_gt10": float((a > 10).mean()),
            "z_argmax_abs": int(np.argmax(a))}


def provenance_checks(dev: Dev) -> dict:
    meta = dev.meta
    out = {"features_npz": str(FEAT / "features.npz"), "features_npz_sha256": sha_file(FEAT / "features.npz"),
           "meta_sha256_field": meta["sha256"], "meta_json_sha256": sha_file(FEAT / "meta.json"),
           "x_sha256_field": meta["x_sha256"], "schema": meta["schema"], "n_columns": meta["n_columns"],
           "dev_rows": meta["dev_rows"], "built_utc": meta["built_utc"], "data_version": meta["data_version"],
           "trials": meta["trials"], "studies": {}}
    out["features_npz_sha256_matches_meta"] = out["features_npz_sha256"] == meta["sha256"]
    for k, d in RUNS.items():
        rec = {}
        sp = d / "scalers" / "train_before_july.json"
        s = _j(sp)
        rec["scaler_file"] = str(sp)
        rec["scaler_file_sha256"] = sha_file(sp)
        rec["scaler_sha"] = s["sha"]
        rec["scaler_n_rows"] = s["n_rows"]
        rec["scaler_columns_equal_meta_order"] = list(s["columns"]) == list(meta["columns"])
        pj = d / "plan.json"
        if pj.exists():
            p = _j(pj)
            rec["plan_features_sha256"] = p.get("features_sha256")
            rec["plan_features_sha256_equal"] = p.get("features_sha256") == meta["sha256"]
            rec["plan_target_t68_content_sha256"] = p.get("target_t68_content_sha256")
            rec["plan_config_sha256"] = p.get("config_sha256")
        dc = d / "data_counts.json"
        if dc.exists():
            c = _j(dc)
            rec["data_counts"] = {k2: c.get(k2) for k2 in ("training_rows", "training_rows_range", "valid_rows",
                                                           "valid_rows_range", "scaler_sha256", "scaler_n_rows")}
            fm = c.get("feature_meta") or {}
            rec["data_counts_feature_path"] = fm.get("path")
            rec["data_counts_feature_sha256"] = fm.get("sha256")
        # every trained seed records the scaler it used
        shas, files = set(), 0
        for tj in (d / "runs").glob("*/s*/train.json"):
            t = _j(tj)
            files += 1
            shas.add((t.get("scaler_sha256"), t.get("scaler_sha")))
        rec["train_json_files"] = files
        rec["train_json_scaler_values"] = sorted(map(list, shas))
        out["studies"][k] = rec
    for k, p in CFGS.items():
        out["studies"][k]["config_sha256_now"] = sha_file(p)
        out["studies"][k]["config_sha256_equal_plan"] = sha_file(p) == out["studies"][k].get("plan_config_sha256")
    return out


def stats(log=log) -> dict:
    from trilevel_v1.students.market_only import prep
    OUT.mkdir(parents=True, exist_ok=True)
    dev = Dev()
    log(f"loaded development rows {dev.n} x {dev.Xf.shape[1]} in {dev.load_s:.1f} s")
    prov = provenance_checks(dev)
    inv = inventory(dev.meta)
    inv.write_csv(OUT / "inventory.csv")
    per = dev.periods()
    # split check against the launcher's stored counts
    dc = prov["studies"]["tcn_oracle_v2"]["data_counts"]
    split = {"train_rows": int(len(dev.train)), "train_range": [int(dev.train[0]), int(dev.train[-1])],
             "july_rows": int(len(dev.july)), "july_range": [int(dev.july[0]), int(dev.july[-1])],
             "july_start_row": dev.ms, "july_start_minute": utc(dev.minute[dev.ms]),
             "train_first_decision_minute": utc(dev.minute[dev.train[0]]),
             "train_last_decision_minute": utc(dev.minute[dev.train[-1]]),
             "train_last_label_minute": utc(dev.minute[dev.train[-1] + 1]),
             "july_first_decision_minute": utc(dev.minute[dev.july[0]]),
             "july_first_label_minute": utc(dev.minute[dev.july[0] + 1]),
             "july_last_label_minute": utc(dev.minute[dev.july[-1] + 1]),
             "periods": {k: {"rows": [a, b], "n": b - a, "first_decision": utc(dev.minute[a]),
                             "last_decision": utc(dev.minute[b - 1])} for k, (a, b) in per.items()}}
    split["equal_launcher_counts"] = (split["train_rows"] == dc["training_rows"]
                                      and split["train_range"] == dc["training_rows_range"]
                                      and split["july_rows"] == dc["valid_rows"]
                                      and split["july_range"] == dc["valid_rows_range"])
    # scaler: refit on the exact training rows with the production code, compare with the stored file
    log("refitting the scaler on the training rows")
    Xc = np.ascontiguousarray(dev.Xf[dev.train[0]:dev.train[-1] + 1])
    pp = prep.fit(Xc, np.arange(len(dev.train)))
    del Xc
    s = _j(RUNS["tcn_oracle_v2"] / "scalers" / "train_before_july.json")
    med, mu, sc = np.asarray(s["median"]), np.asarray(s["mean"]), np.asarray(s["scale"])
    split["scaler_refit"] = {"sha": prep.sha(pp), "stored_sha": s["sha"], "n_rows": pp["n_rows"],
                             "median_equal": bool(np.array_equal(pp["median"], med)),
                             "mean_equal": bool(np.array_equal(pp["mean"], mu)),
                             "scale_equal": bool(np.array_equal(pp["scale"], sc)),
                             "constant": s["constant"], "all_missing": s["all_missing"]}
    # element-wise z equals prep.apply on a block of rows
    blk = slice(dev.train[0], dev.train[0] + 5000)
    za = prep.apply(np.ascontiguousarray(dev.Xf[blk]), {"median": med, "mean": mu, "scale": sc})
    zb = np.column_stack([z_col(dev.Xf[blk, j], med[j], mu[j], sc[j]) for j in range(dev.Xf.shape[1])])
    split["z_col_equals_prep_apply"] = bool(np.array_equal(za, zb))
    _jw({"provenance": prov, "split": split, "thresholds": TH}, OUT / "provenance_split.json")
    log(f"split equal launcher: {split['equal_launcher_counts']}, scaler refit equal: {split['scaler_refit']}")

    F = dev.Xf.shape[1]
    zper = ("train", "july")

    def one(j):
        x = dev.Xf[:, j]
        recs = []
        for pn, (a, b) in per.items():
            r = {"feature": dev.names[j], "j": j, "period": pn}
            r.update(col_stats(x[a:b]))
            if r["longest_missing_run_start"] >= 0:
                r["longest_missing_run_start_utc"] = utc(dev.minute[a + r["longest_missing_run_start"]])
            if pn != "warmup":
                xz = x[a:b]
                z = z_col(xz, med[j], mu[j], sc[j])
                zs = z_stats(xz, z)
                zs["z_argmax_abs_utc"] = utc(dev.minute[a + zs["z_argmax_abs"]])
                zs["z_argmax_abs_raw"] = float(xz[zs["z_argmax_abs"]])
                zs["z_argmax_abs_z"] = float(z[zs["z_argmax_abs"]])
                r.update(zs)
            recs.append(r)
        # leading missing run from row 0 (generator warm-up) and NaN after the first finite value
        fin = np.isfinite(x)
        first = int(np.argmax(fin)) if fin.any() else len(x)
        lead = {"feature": dev.names[j], "leading_missing_rows": first,
                "first_finite_utc": utc(dev.minute[first]) if first < len(x) else None,
                "missing_after_first_finite_dev": int((~fin[first:]).sum())}
        return recs, lead

    log("per feature x period statistics")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(THREADS) as ex:
        res = list(ex.map(one, range(F)))
    log(f"  done in {time.perf_counter() - t0:.0f} s")
    rows = [r for rr, _ in res for r in rr]
    tab = pl.DataFrame(rows, infer_schema_length=None)
    tab.write_parquet(OUT / "feature_period_stats.parquet")
    tab.write_csv(OUT / "feature_period_stats.csv")
    pl.DataFrame([l for _, l in res]).write_csv(OUT / "leading_missing.csv")

    # ---------------------------------------------------------------- missing values in time
    log("missing values in time")
    day = (dev.minute - dev.minute[0]) // (1440 * NS_MIN)
    nd = int(day[-1]) + 1
    dstart = [utc(dev.minute[np.searchsorted(day, d)]) for d in range(nd)]
    miss_day = np.zeros((nd, F))
    cnt_day = np.bincount(day, minlength=nd).astype(float)
    for j in range(F):
        miss_day[:, j] = np.bincount(day, weights=(~np.isfinite(dev.Xf[:, j])).astype(float), minlength=nd) / cnt_day
    np.savez_compressed(OUT / "missing_by_day.npz", share=miss_day, day_start=np.array(dstart), names=np.array(dev.names))
    # episodes after the warm-up: rows where any feature is missing
    a, b = WARM, dev.n
    M = ~np.isfinite(dev.Xf[a:b])
    anyM = M.any(1)
    m8 = np.r_[False, anyM, False].astype(np.int8)
    dd = np.diff(m8)
    s_, e_ = np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)
    # input state / htf status of the stored BASE file for explanations
    from trilevel_v1 import base25mc2 as b2
    bdf = pl.read_parquet(b2.out_dir(37) / "base25.parquet",
                          columns=["minute_start", "input_state", "synthetic", *[f"htf_status_{x}" for x in
                                                                                 ("5m", "15m", "1h", "4h", "1d")]])
    if not np.array_equal(bdf["minute_start"].dt.epoch("ns").to_numpy(), dev.minute):
        raise RuntimeError("BASE file grid != feature grid")
    state = bdf["input_state"].to_numpy()
    eps = []
    for s0, e0 in zip(s_, e_):
        r0, r1 = a + s0, a + e0
        cols = np.flatnonzero(M[s0:e0].any(0))
        st = {k: int(v) for k, v in zip(*np.unique(state[r0:r1], return_counts=True))}
        # minutes since the last non-candle input state before / within the episode
        lo = max(0, r0 - 1440)
        prev_bad = np.flatnonzero(state[lo:r1] != "candle")
        eps.append({"start_row": int(r0), "end_row": int(r1 - 1), "minutes": int(r1 - r0),
                    "start_utc": utc(dev.minute[r0]), "end_utc": utc(dev.minute[r1 - 1]),
                    "n_features_missing": int(len(cols)),
                    "features_missing": [dev.names[c] for c in cols][:400],
                    "input_state_counts": st, "synthetic_in_episode": int(dev.syn[r0:r1].sum()),
                    "synthetic_within_1440_before": int(dev.syn[lo:r0].sum()),
                    "last_noncandle_state_before_utc": utc(dev.minute[lo + prev_bad[-1]]) if len(prev_bad) else None,
                    "period": "train" if r1 - 1 < per["train"][1] else ("july" if r0 >= per["july"][0] else "mixed")})
    _jw(eps, OUT / "missing_episodes.json")
    # co-missing groups (identical non-finite masks on training + July rows)
    keys = {}
    for j in range(F):
        h = hashlib.sha1(np.packbits(M[:, j]).tobytes()).hexdigest()
        keys.setdefault(h, []).append(dev.names[j])
    groups = sorted(([v, int(M[:, dev.names.index(v[0])].sum())] for v in keys.values()), key=lambda g: -len(g[0]))
    _jw([{"n_features": len(g), "missing_rows": m, "features": g} for g, m in groups], OUT / "co_missing_groups.json")
    # synthetic minutes and input states inside the eligible rows
    syn_info = {"synthetic_dev": int(dev.syn.sum()), "synthetic_train_rows": int(dev.syn[dev.train].sum()),
                "synthetic_july_rows": int(dev.syn[dev.july].sum()),
                "synthetic_warmup_rows": int(dev.syn[:WARM].sum()),
                "input_state_dev": {k: int(v) for k, v in zip(*np.unique(state, return_counts=True))},
                "input_state_train": {k: int(v) for k, v in zip(*np.unique(state[dev.train], return_counts=True))},
                "input_state_july": {k: int(v) for k, v in zip(*np.unique(state[dev.july], return_counts=True))},
                "synthetic_input_state": {k: int(v) for k, v in zip(*np.unique(state[dev.syn], return_counts=True))},
                "missing_rows_after_warmup_any_feature": int(anyM.sum()),
                "missing_rows_after_warmup_synthetic": int((anyM & dev.syn[a:b]).sum()),
                "synthetic_rows_after_warmup_with_missing": int((anyM & dev.syn[a:b]).sum()),
                "synthetic_days": sorted({utc(m)[:10] for m in dev.minute[dev.syn]})}
    # rows whose MLP / TCN input window contains a synthetic minute (history H / window W up to 360)
    cs = np.r_[0, np.cumsum(dev.syn.astype(np.int64))]
    for w in (1, 16, 120, 360):
        t = dev.train
        syn_info[f"train_rows_window{w}_with_synthetic"] = int(((cs[t + 1] - cs[np.maximum(t - w + 1, 0)]) > 0).sum())
        t = dev.july
        syn_info[f"july_rows_window{w}_with_synthetic"] = int(((cs[t + 1] - cs[np.maximum(t - w + 1, 0)]) > 0).sum())
    _jw(syn_info, OUT / "synthetic_and_states.json")

    # ---------------------------------------------------------------- drift: KS July vs training sample
    log("KS July vs training")
    from scipy.stats import ks_2samp
    rng = np.random.default_rng(SEED)
    smp = np.sort(rng.choice(dev.train, size=100000, replace=False))
    ks = []
    for j in range(F):
        x = dev.Xf[:, j]
        u, v = x[smp], x[dev.july]
        u, v = u[np.isfinite(u)], v[np.isfinite(v)]
        if len(u) and len(v):
            k = ks_2samp(u, v)
            ks.append({"feature": dev.names[j], "ks_july_vs_train": float(k.statistic), "ks_p": float(k.pvalue)})
        else:
            ks.append({"feature": dev.names[j], "ks_july_vs_train": None, "ks_p": None})
    pl.DataFrame(ks).write_csv(OUT / "ks_july.csv")

    # ---------------------------------------------------------------- anomaly examples (largest |z| in train / July)
    log("anomaly examples")
    an = []
    z_tab = tab.filter(pl.col("period").is_in(zper))
    top = (z_tab.with_columns(pl.max_horizontal(pl.col("z_max").abs(), pl.col("z_min").abs()).alias("zabs"))
           .sort("zabs", descending=True).unique("feature", keep="first").sort("zabs", descending=True).head(40))
    for r in top.iter_rows(named=True):
        j = r["j"]
        a0, b0 = per[r["period"]]
        x = dev.Xf[a0:b0, j]
        z = z_col(x, med[j], mu[j], sc[j])
        for k in np.argsort(-np.abs(z))[:3]:
            row = a0 + int(k)
            lo, hi = max(0, row - 3), min(dev.n, row + 4)
            an.append({"feature": r["feature"], "period": r["period"], "row": row, "utc": utc(dev.minute[row]),
                       "raw": float(x[k]), "z": float(z[k]), "synthetic": bool(dev.syn[row]),
                       "synthetic_within_60_before": int(dev.syn[max(0, row - 60):row + 1].sum()),
                       "input_state": str(state[row]), "train_median": float(med[j]), "train_mean": float(mu[j]),
                       "train_scale": float(sc[j]),
                       "context_raw": [float(v) for v in dev.Xf[lo:hi, j]],
                       "context_utc": [utc(m) for m in dev.minute[lo:hi]]})
    _jw(an, OUT / "anomaly_examples.json")
    # z samples of the most suspicious features for the before / after plot
    log("done stats")
    return {"split": split}


# ================================================================================================= correlation
def corr(log=log) -> dict:
    from scipy.stats import rankdata
    dev = Dev()
    s = _j(RUNS["tcn_oracle_v2"] / "scalers" / "train_before_july.json")
    med, mu, sc = np.asarray(s["median"]), np.asarray(s["mean"]), np.asarray(s["scale"])
    F = dev.Xf.shape[1]
    a, b = int(dev.train[0]), int(dev.train[-1]) + 1
    # identical columns on all training rows (raw incl. missing positions; and after imputation)
    log("identical columns")
    raw_keys, z_keys = {}, {}
    for j in range(F):
        x = dev.Xf[a:b, j]
        xr = np.where(np.isfinite(x), x, np.nan)
        raw_keys.setdefault(hashlib.sha1(xr.tobytes()).hexdigest(), []).append(dev.names[j])
        z_keys.setdefault(hashlib.sha1(z_col(x, med[j], mu[j], sc[j]).tobytes()).hexdigest(), []).append(dev.names[j])
    ident = {"raw": [g for g in raw_keys.values() if len(g) > 1], "after_scaler": [g for g in z_keys.values() if len(g) > 1]}
    # sample of training rows
    rng = np.random.default_rng(SEED)
    smp = np.sort(rng.choice(dev.train, size=TH["corr_sample_rows"], replace=False))
    X = np.ascontiguousarray(dev.Xf[smp])
    X[~np.isfinite(X)] = np.nan
    Z = np.column_stack([z_col(dev.Xf[smp, j], med[j], mu[j], sc[j]) for j in range(F)]).astype(np.float64)
    log("pairwise-complete Pearson / Spearman")

    def pairwise(A):
        Mk = (~np.isnan(A)).astype(np.float64)
        cm = np.nanmean(A, 0)
        A0 = np.where(np.isnan(A), 0.0, A - cm)
        nn = Mk.T @ Mk
        S = A0.T @ A0
        P = A0.T @ Mk                        # P[i, j] = sum of x_i over rows where both i and j are present
        Q = (A0 ** 2).T @ Mk
        with np.errstate(all="ignore"):
            cov = S / nn - (P / nn) * (P.T / nn)
            vi = Q / nn - (P / nn) ** 2
            r = cov / np.sqrt(vi * vi.T)
        return r, nn

    pr, nn = pairwise(X)
    R = np.full_like(X, np.nan)
    for j in range(F):
        f = ~np.isnan(X[:, j])
        if f.any():
            R[f, j] = rankdata(X[f, j])
    sr, _ = pairwise(R)
    with np.errstate(all="ignore"):
        zr = np.corrcoef(Z, rowvar=False)
    np.savez_compressed(OUT / "corr_train_sample.npz", pearson_raw=pr, spearman_raw=sr, pearson_after_scaler=zr,
                        n_common=nn, names=np.array(dev.names), sample_rows=smp)
    inv = pl.read_csv(OUT / "inventory.csv")
    fam = dict(zip(inv["feature"], inv["family"]))
    gen = dict(zip(inv["feature"], inv["generator"]))
    iu = np.triu_indices(F, 1)
    pairs = pl.DataFrame({"a": np.array(dev.names)[iu[0]], "b": np.array(dev.names)[iu[1]],
                          "pearson_raw": pr[iu], "spearman_raw": sr[iu], "pearson_after_scaler": zr[iu],
                          "n_common": nn[iu].astype(np.int64)})
    pairs = pairs.with_columns(
        pl.col("a").replace_strict(fam).alias("family_a"), pl.col("b").replace_strict(fam).alias("family_b"),
        pl.col("a").replace_strict(gen).alias("gen_a"), pl.col("b").replace_strict(gen).alias("gen_b"),
        pl.max_horizontal(pl.col("pearson_raw").abs().fill_nan(0), pl.col("spearman_raw").abs().fill_nan(0)).alias("raw_abs"))
    strong = pairs.filter((pl.col("raw_abs") >= TH["redundant_r"]) | (pl.col("pearson_after_scaler").abs() >= TH["redundant_r"]))
    strong.sort("raw_abs", descending=True).write_csv(OUT / "corr_pairs_strong.csv")
    # groups: connected components of raw |r| >= threshold with enough common rows
    def comps(th):
        par = list(range(F))

        def fnd(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i
        e = pairs.filter((pl.col("raw_abs") >= th) & (pl.col("n_common") >= TH["corr_min_common"]))
        idx = {n: i for i, n in enumerate(dev.names)}
        for x, y in zip(e["a"], e["b"]):
            ra, rb = fnd(idx[x]), fnd(idx[y])
            if ra != rb:
                par[ra] = rb
        g = {}
        for i in range(F):
            g.setdefault(fnd(i), []).append(dev.names[i])
        out = []
        for v in g.values():
            if len(v) < 2:
                continue
            ii = [idx[n] for n in v]
            sub_p = np.abs(pr[np.ix_(ii, ii)])
            sub_s = np.abs(sr[np.ix_(ii, ii)])
            m = np.maximum(np.nan_to_num(sub_p), np.nan_to_num(sub_s))
            np.fill_diagonal(m, np.nan)
            out.append({"size": len(v), "families": sorted({fam[n] for n in v}),
                        "generators": sorted({gen[n] for n in v}), "min_pair_raw_abs": float(np.nanmin(m)),
                        "max_pair_raw_abs": float(np.nanmax(m)), "features": v})
        return sorted(out, key=lambda r: -r["size"])
    g95, g99 = comps(TH["redundant_r"]), comps(TH["redundant_r_strict"])
    imp_only = pairs.filter((pl.col("pearson_after_scaler").abs() >= TH["redundant_r"]) & (pl.col("raw_abs") < TH["redundant_r"]))
    res = {"sample": {"rows": TH["corr_sample_rows"], "method": "uniform without replacement from the training rows, "
                      "numpy default_rng(37).choice, sorted", "seed": SEED},
           "spearman_note": "ranks computed per column on its non-missing sample values, then pairwise-complete Pearson "
                            "of the ranks (exact where both columns are present on the same rows)",
           "identical_columns": ident, "groups_095": g95, "groups_099": g99,
           "n_pairs_raw_ge_095": int((pairs["raw_abs"] >= 0.95).sum()),
           "n_pairs_raw_ge_099": int((pairs["raw_abs"] >= 0.99).sum()),
           "n_pairs_after_scaler_ge_095": int((pairs["pearson_after_scaler"].abs() >= 0.95).sum()),
           "imputation_only_pairs_095": imp_only.sort("pearson_after_scaler", descending=True).head(50).to_dicts(),
           "n_imputation_only_pairs_095": imp_only.height,
           "examples_within_family": pairs.filter((pl.col("family_a") == pl.col("family_b")) & (pl.col("raw_abs") >= 0.95))
           .sort("raw_abs", descending=True).head(15).to_dicts(),
           "examples_between_families": pairs.filter((pl.col("family_a") != pl.col("family_b")) & (pl.col("raw_abs") >= 0.9))
           .sort("raw_abs", descending=True).head(25).to_dicts()}
    _jw(res, OUT / "redundancy.json")
    log(f"groups >= 0.95: {len(g95)}, >= 0.99: {len(g99)}, identical raw {len(ident['raw'])}")
    return res


# ================================================================================================= alignment
def ohlcv_dev() -> tuple[dict, pl.DataFrame]:
    """Generator OHLCV of features2.v2_inputs, restricted to rows < 2026-08-01 (same masks)."""
    from trilevel_v1 import base25mc2 as b2
    from trilevel_v1 import base_features as bf
    from trilevel_v1 import repair_mc2 as rm2
    cfg = b2.load_config()
    view, _ = rm2.load_view(37, end=DEV_END)
    view = view.filter(pl.col("minute_start") >= bf.utc(cfg["range"]["start"]))
    ok = ((pl.col("status") == "trades") & (pl.col("quality") == "valid") & (pl.col("origin") == "observed")
          & (pl.col("low") > 0) & (pl.col("low") <= pl.min_horizontal("open", "close"))
          & (pl.max_horizontal("open", "close") <= pl.col("high")) & (pl.col("volume_btc") >= 0))
    v = view.with_columns(_ok=ok.fill_null(False), _syn=(pl.col("origin") == "synthetic"))
    use = pl.col("_ok") | pl.col("_syn")
    oh = {"minute_start_ns": v["minute_start"].dt.epoch("ns").to_numpy(), "valid": v["_ok"].to_numpy(),
          "synthetic": v["_syn"].to_numpy()}
    for src, dst in (("open", "open"), ("high", "high"), ("low", "low"), ("close", "close"), ("volume_btc", "volume")):
        oh[dst] = v.select(pl.when(use).then(pl.col(src)).otherwise(None)).to_series().cast(pl.Float64) \
            .fill_null(np.nan).to_numpy().copy()
    return oh, view


def align(log=log) -> dict:
    dev = Dev()
    out = {}
    d = np.diff(dev.minute)
    out["grid"] = {"rows": dev.n, "first": utc(dev.minute[0]), "last": utc(dev.minute[-1]),
                   "all_steps_60s": bool((d == NS_MIN).all()), "duplicates": int((d == 0).sum()),
                   "gaps": int((d > NS_MIN).sum()), "non_increasing": int((d <= 0).sum()),
                   "avail_equals_minute_end": bool((dev.avail == dev.minute + NS_MIN).all())}
    oh, view = ohlcv_dev()
    if not np.array_equal(oh["minute_start_ns"], dev.minute):
        raise RuntimeError("OHLCV grid != feature grid")
    out["ohlcv"] = {"rows": len(oh["close"]), "valid_observed": int(oh["valid"].sum()),
                    "synthetic": int(oh["synthetic"].sum()),
                    "neither_valid_nor_synthetic": int((~oh["valid"] & ~oh["synthetic"]).sum()),
                    "neither_rows_utc": [utc(m) for m in dev.minute[~oh["valid"] & ~oh["synthetic"]]][:50]}
    nm = {n: i for i, n in enumerate(dev.names)}
    C, O, H, L, V = (oh[k] for k in ("close", "open", "high", "low", "volume"))
    checks = {}

    def cmp(name, ref, shift_ref=None):
        x = dev.Xf[:, nm[name]]
        m = np.isfinite(x) & np.isfinite(ref)
        r = {"rows_compared": int(m.sum()), "max_abs_diff": float(np.max(np.abs(x[m] - ref[m]))) if m.any() else None,
             "share_equal_1e12": float((np.abs(x[m] - ref[m]) <= 1e-12).mean()) if m.any() else None,
             "table_finite_ref_missing": int((np.isfinite(x) & ~np.isfinite(ref)).sum()),
             "table_missing_ref_finite": int((~np.isfinite(x) & np.isfinite(ref)).sum())}
        if shift_ref is not None:
            m2 = np.isfinite(x) & np.isfinite(shift_ref)
            r["share_equal_if_next_minute"] = float((np.abs(x[m2] - shift_ref[m2]) <= 1e-12).mean())
        checks[name] = r

    lc = np.log(C)
    ret = np.r_[np.nan, lc[1:] - lc[:-1]]
    cmp("log_return_1m", ret, np.r_[ret[1:], np.nan])
    body = np.log(C) - np.log(O)
    cmp("candle_body_log_return", body, np.r_[body[1:], np.nan])
    cmp("candle_range_relative", (H - L) / O)
    cmp("log_volume_btc", np.log1p(V))
    # HTF: last closed UTC bucket at decision time minute_start + 1 min
    for s, m in (("5m", 5), ("15m", 15), ("1h", 60), ("4h", 240), ("1d", 1440)):
        mins = dev.minute // NS_MIN
        dec = mins + 1
        end = (dec // m) * m                                 # end (exclusive) of the last closed bucket, in minutes
        first_bucket_start = ((mins[0] + m - 1) // m) * m
        idx_end = end - mins[0] - 1                          # row of the last minute of the bucket
        idx_start = end - m - mins[0]
        okb = idx_start >= 0
        ok_rows = (oh["valid"] | oh["synthetic"]).astype(np.int64)
        cs = np.r_[0, np.cumsum(ok_rows)]
        full = np.zeros(dev.n, bool)
        full[okb] = (cs[idx_end[okb] + 1] - cs[idx_start[okb]]) == m
        hb = np.full(dev.n, np.nan)
        rb = np.full(dev.n, np.nan)
        # bucket high / low via a sparse-free loop over buckets
        e_u = np.unique(end[okb & full])
        hi_map, lo_map = {}, {}
        for e in e_u:
            i0, i1 = int(e - m - mins[0]), int(e - mins[0])
            hi_map[e], lo_map[e] = H[i0:i1].max(), L[i0:i1].min()
        sel = np.flatnonzero(okb & full)
        hb[sel] = np.log(C[idx_end[sel]]) - np.log(O[idx_start[sel]])
        rb[sel] = np.log(np.array([hi_map[e] for e in end[sel]])) - np.log(np.array([lo_map[e] for e in end[sel]]))
        # the bucket that would include minute t + 1 (one step later) for the look-ahead comparison
        end2 = ((dec + 1) // m) * m
        sel2 = np.flatnonzero((end2 - m - mins[0] >= 0) & (end2 - mins[0] - 1 < dev.n))
        hb2 = np.full(dev.n, np.nan)
        hb2[sel2] = np.log(C[(end2 - mins[0] - 1)[sel2]]) - np.log(O[(end2 - m - mins[0])[sel2]])
        cmp(f"htf_body_log_return_{s}", hb, hb2)
        cmp(f"htf_range_log_{s}", rb)
        checks[f"htf_body_log_return_{s}"]["first_complete_bucket_start_utc"] = utc(first_bucket_start * NS_MIN)
    out["formula_checks"] = checks
    # target alignment: decision row t -> label minute t + 1 (position at the open of t + 1)
    out["target_alignment"] = {
        "rule": "decision row t uses candle t (closed at minute_start_t + 1 min); target = q of label minute t + 1",
        "train_last_decision_utc": utc(dev.minute[dev.train[-1]]), "train_last_label_utc": utc(dev.minute[dev.train[-1] + 1]),
        "july_first_decision_utc": utc(dev.minute[dev.july[0]]), "july_first_label_utc": utc(dev.minute[dev.july[0] + 1]),
        "scaler_last_row_utc": utc(dev.minute[dev.train[-1]]),
        "tcn_window_max": 360, "july_first_window_start_utc": utc(dev.minute[dev.july[0] - 359])}
    _jw(out, OUT / "alignment.json")
    log(json.dumps(out["grid"]))
    return out


# ================================================================================================= causality
def causal(log=log) -> dict:
    from trilevel_v1 import base25 as b25
    from trilevel_v1 import base25mc as bm1
    from trilevel_v1 import base25mc2 as b2
    from trilevel_v1 import base_features as bf
    from trilevel_v1 import repair_mc2 as rm2
    from trilevel_v1.featgen import gen3
    dev = Dev()
    oh, view = ohlcv_dev()
    cols = {k: oh[k] for k in ("open", "high", "low", "close", "volume")}
    cuts = ["2025-12-01T13:37:00Z", "2026-07-01T00:00:00Z", "2026-07-15T12:34:00Z"]
    cut_rows = [int(np.searchsorted(dev.minute, ns(c))) for c in cuts]
    nm = {n: i for i, n in enumerate(dev.names)}
    res = {"cuts": [{"utc": c, "row": r} for c, r in zip(cuts, cut_rows)], "generators": [], "base25": []}
    for c in dev.meta["configurations"]:
        t0 = time.perf_counter()
        full = gen3.make(c["family"], c["params"]).run(cols)
        stored = dev.Xf[:, [nm[x] for x in c["columns"]]]
        rec = {"family": c["family"], "key": c["key"], "n_columns": len(c["columns"]),
               "trials": sorted({t["trial"] for t in c["trials"]}),
               "full_dev_equals_stored": bool(np.array_equal(full, stored, equal_nan=True)), "cuts": []}
        for cr in cut_rows:
            part = gen3.make(c["family"], c["params"]).run({k: v[:cr] for k, v in cols.items()})
            rec["cuts"].append({"row": cr, "prefix_equal": bool(np.array_equal(part, full[:cr], equal_nan=True))})
        rec["s"] = round(time.perf_counter() - t0, 1)
        res["generators"].append(rec)
        log(json.dumps({k: v for k, v in rec.items() if k != "trials"}))
    # BASE25: the base-2.2-mc frame on the view cut at each point (same start, same warm-up)
    names_b = list(b2.FEATURES)
    jb = [nm[x] for x in names_b]
    cfg = b2.load_config()
    for cut, cr in zip(cuts, cut_rows):
        t0 = time.perf_counter()
        v = view.filter(pl.col("minute_start") < bf.utc(cut))
        fund = b25.funding_dev({"range": {"end": cut}})
        bs, hs = bf.BaseState(code_id=bf.code_id()), b25.HTFState()
        base = bm1.frame_mc(v, bs, hs, fund, bf.load_config(), rm2.load_config())
        xb = base.select([pl.col(x).cast(pl.Float64) for x in names_b]).fill_null(np.nan).to_numpy()
        eq = [bool(np.array_equal(xb[:, k], dev.Xf[:cr, jb[k]], equal_nan=True)) for k in range(len(names_b))]
        res["base25"].append({"cut": cut, "row": cr, "rows": int(xb.shape[0]), "all_equal": all(eq),
                              "unequal_columns": [names_b[k] for k in range(len(eq)) if not eq[k]],
                              "s": round(time.perf_counter() - t0, 1)})
        log(json.dumps(res["base25"][-1]))
    # where the generator parameters come from
    root = WT.parent / "TrilevelOptTrader" / "data/results/trilevel/trilevel_full_oracle_v4/teachers"
    prov = []
    for t in dev.meta["trials"]:
        sf = _j(root / t["teacher_id"] / "fold0" / "features" / "selected_features.json")
        prov.append({"trial": t["trial"], "teacher_id": t["teacher_id"], "selection_train_utc": sf["train_utc"],
                     "generation_rows": sf["generation_rows"], "inner_folds": [f["block"] for f in sf["inner_folds"]],
                     "metric": sf["metric"], "mode": sf["mode"], "base": sf["base"],
                     "labels_key": sf["labels_key"], "accepted": len(sf["accepted"]),
                     "ranking_basis": "Student Y of the July replay 2026-07-02..2026-08-01 (features2.rank)"})
    res["parameter_provenance"] = prov
    _jw(res, OUT / "causality.json")
    return res


def repair(log=log) -> dict:
    """Influence of the repaired (synthetic) minutes on the generator columns: rerun every generator with the 333
    repaired development minutes as gaps (NaN OHLCV, the generators' own gap rule) and compare in scaler units."""
    from trilevel_v1.featgen import gen3
    dev = Dev()
    oh, _ = ohlcv_dev()
    s = _j(RUNS["tcn_oracle_v2"] / "scalers" / "train_before_july.json")
    sc = np.asarray(s["scale"])
    syn = oh["synthetic"]
    cols = {k: np.where(syn, np.nan, oh[k]) for k in ("open", "high", "low", "close", "volume")}
    nm = {n: i for i, n in enumerate(dev.names)}
    tr = slice(int(dev.train[0]), int(dev.train[-1]) + 1)
    ju = slice(int(dev.july[0]), int(dev.july[-1]) + 1)
    out = []
    for c in dev.meta["configurations"]:
        x = gen3.make(c["family"], c["params"]).run(cols)
        for k, name in enumerate(c["columns"]):
            j = nm[name]
            ref = dev.Xf[:, j]
            d = np.abs(x[:, k] - ref) / sc[j]
            rec = {"feature": name, "family": c["family"]}
            for pn, sl in (("train", tr), ("july", ju)):
                dd = d[sl]
                fin = np.isfinite(dd)
                rec[f"{pn}_share_dz_gt_0.01"] = float((dd[fin] > 0.01).mean())
                rec[f"{pn}_share_dz_gt_0.1"] = float((dd[fin] > 0.1).mean())
                rec[f"{pn}_max_dz"] = float(dd[fin].max()) if fin.any() else None
                rec[f"{pn}_nan_changed"] = int((np.isfinite(x[sl, k]) != np.isfinite(ref[sl])).sum())
            out.append(rec)
        log(f"{c['family']} {c['key']} done")
    pl.DataFrame(out).write_csv(OUT / "repair_influence.csv")
    return {"rows": len(out)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.feature_audit")
    ap.add_argument("cmd", choices=["stats", "corr", "align", "causal", "repair"])
    a = ap.parse_args(argv)
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    {"stats": stats, "corr": corr, "align": align, "causal": causal, "repair": repair}[a.cmd]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
