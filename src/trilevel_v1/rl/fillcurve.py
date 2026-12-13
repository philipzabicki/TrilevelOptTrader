"""Fill-price curve model without a per-account order book: training examples from the real S3 l2Book snapshots.

    python -m trilevel_v1.rl.fillcurve labels [--workers 8]

Agreed with the user 2026-12-12: the order book is used only to fit an execution model; the simulator gets, for every
minute and side, the average execution price of a taker order as a function of its size (10 USDC .. 1 M USDC),
relative to the mark. Missing l2Book hours are not reconstructed: they simply give no training examples.

Example of minute m (ctx minute series, modelled gaps included for the mark): the first real snapshot at or after the
minute's mark time (within MAX_AGE_S, same UTC day file), walked statically for every size of SIZES_USD:

    cost_bps = side * (avg_px / mark - 1) * 1e4      (side +1 buy walks the asks, -1 sell walks the bids)

The same walk is also stored relative to the last trade at or before the snapshot (`ref_last`, columns `lcost_*`):
on sample days the mark (one value per minute) is 0.2 bps (median) / 1.5-2.4 bps (p95) away from the book mid,
the last trade 0.04-0.08 / 0.07-0.27 bps. Which reference the simulator uses is the user's choice.

A size larger than the 20 shown levels is completed at the worst shown price (a lower bound of the true cost) and the
unfilled share is kept in `unfilled_*` so those examples can be told apart. Development rows only (< 2026-11-01).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
import polars as pl

from . import data as rldata
from . import history

SIZES_USD = np.array([10, 30, 100, 300, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6], dtype=np.float64)
MAX_AGE_S = 10.0
DEV_START = history.DEV_START
DEV_END = rldata.HOLDOUT_START_PIPELINE
OUT = rldata.WT_ROOT / "data" / "results" / "fillcurve" / "labels_v1.parquet"
PX, SZ = 10.0, 1e5           # integer scales of the parsed snapshots (rl.data)


@nb.njit(cache=True)
def _walk(px, sz, sizes, mark, side, cost, unfilled):
    """px, sz: one side's 20 levels (int64, 0 = absent), best first. Writes cost (bps) and unfilled share per size."""
    L = px.shape[0]
    worst = 0.0
    for i in range(sizes.shape[0]):
        need = sizes[i]
        got_usd = 0.0
        got_btc = 0.0
        for j in range(L):
            if px[j] <= 0 or sz[j] <= 0:
                continue
            p = px[j] / PX
            worst = p
            lv = p * (sz[j] / SZ)
            take = min(lv, need - got_usd)
            got_usd += take
            got_btc += take / p
            if got_usd >= need:
                break
        rest = need - got_usd
        if rest > 0 and worst > 0:
            got_btc += rest / worst
        if got_btc > 0:
            cost[i] = side * (need / got_btc / mark - 1.0) * 1e4
            unfilled[i] = rest / need
        else:
            cost[i] = np.nan
            unfilled[i] = 1.0


@nb.njit(cache=True)
def _day(snap_t, bid_px, bid_sz, ask_px, ask_sz, m_t, mark, tr_t, tr_px, sizes, max_age_ns, out_cost, out_unf, out_age,
         out_ok, out_last, out_lcost):
    n = m_t.shape[0]
    k = sizes.shape[0]
    tmp_c = np.empty(k)
    tmp_u = np.empty(k)
    for i in range(n):
        j = np.searchsorted(snap_t, m_t[i])
        if j >= snap_t.shape[0] or snap_t[j] - m_t[i] > max_age_ns or not mark[i] > 0:
            out_ok[i] = False
            continue
        out_ok[i] = True
        out_age[i] = (snap_t[j] - m_t[i]) * 1e-9
        _walk(ask_px[j], ask_sz[j], sizes, mark[i], 1.0, tmp_c, tmp_u)
        out_cost[i, :k] = tmp_c
        out_unf[i, :k] = tmp_u
        _walk(bid_px[j], bid_sz[j], sizes, mark[i], -1.0, tmp_c, tmp_u)
        out_cost[i, k:] = tmp_c
        out_unf[i, k:] = tmp_u
        q = np.searchsorted(tr_t, snap_t[j], side="right") - 1
        if q >= 0:
            last = tr_px[q] / PX
            out_last[i] = last
            for s in range(2):
                sg = 1.0 if s == 0 else -1.0
                for z in range(k):
                    # avg / mark = 1 + sg*c/1e4  ->  relative to the last trade
                    avg = mark[i] * (1.0 + sg * out_cost[i, s * k + z] * 1e-4)
                    out_lcost[i, s * k + z] = sg * (avg / last - 1.0) * 1e4


def _labels_day(day: dt.date, ctx: pl.DataFrame) -> pl.DataFrame | None:
    lo = dt.datetime.combine(day, dt.time(), dt.timezone.utc)
    hi = min(lo + dt.timedelta(days=1), DEV_END)
    rldata._guard(lo, hi, boundary=DEV_END)
    b = history.load_snapshots(lo, hi)
    try:
        tr = rldata.load_trades(lo - dt.timedelta(hours=1), hi)
    except FileNotFoundError:
        return None
    c = ctx.filter((pl.col("t") >= lo) & (pl.col("t") < hi))
    if not b or c.is_empty():
        return None
    m_t = c["t"].dt.epoch("ns").to_numpy()
    mark = c["mark_px"].to_numpy().astype(np.float64)
    n, k = len(m_t), len(SIZES_USD)
    cost = np.full((n, 2 * k), np.nan)
    unf = np.full((n, 2 * k), np.nan)
    age = np.full(n, np.nan)
    ok = np.zeros(n, dtype=np.bool_)
    last = np.full(n, np.nan)
    lcost = np.full((n, 2 * k), np.nan)
    _day(b["snap_t"], b["bid_px"], b["bid_sz"], b["ask_px"], b["ask_sz"], m_t, mark, tr["tr_t"], tr["tr_px"],
         SIZES_USD, int(MAX_AGE_S * rldata.NS), cost, unf, age, ok, last, lcost)
    cols = {"t": c["t"].filter(pl.Series(ok)), "mark": mark[ok], "modelled_mark": c["modelled"].filter(pl.Series(ok)),
            "snap_age_s": age[ok], "ref_last": last[ok]}
    for s, name in ((0, "buy"), (1, "sell")):
        for i, q in enumerate(SIZES_USD):
            cols[f"cost_{name}_{int(q)}"] = cost[ok, s * k + i]
            cols[f"unfilled_{name}_{int(q)}"] = unf[ok, s * k + i]
            cols[f"lcost_{name}_{int(q)}"] = lcost[ok, s * k + i]
    return pl.DataFrame(cols)


def build_labels(workers: int = 8) -> dict:
    from hlhist.io import atomic_write_parquet
    ctx = (pl.scan_parquet(rldata.CTX_MODEL_TABLE).select("t", "mark_px", "modelled")
           .filter((pl.col("t") >= DEV_START.replace(minute=0)) & (pl.col("t") < DEV_END)).sort("t").collect())
    days, d = [], DEV_START.date()
    while d < DEV_END.date():
        days.append(d)
        d += dt.timedelta(days=1)
    with ThreadPoolExecutor(workers) as ex:
        parts = [p for p in ex.map(lambda x: _labels_day(x, ctx), days) if p is not None]
    df = pl.concat(parts).sort("t")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(df, OUT)
    summary = {"rows": df.height, "ctx_minutes": ctx.height, "days": len(days), "days_with_rows": len(parts),
               "sizes_usd": SIZES_USD.tolist(), "max_age_s": MAX_AGE_S, "range": [str(DEV_START), str(DEV_END)],
               "path": str(OUT)}
    OUT.with_suffix(".json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


# ------------------------------------------------------------------------------------------------ inputs
# Inputs available at every minute without the order book: trades with time <= the minute's mark time, the mark, the
# clock. Computed for the label minutes (training) and, later, for every minute of a fragment (simulation).
WINDOWS_S = (10, 60, 300, 1800)
FEAT_OUT = OUT.with_name("features_v1.parquet")


@nb.njit(cache=True)
def _trade_inputs(tr_t, tr_px, tr_sz, tr_side, q_t, wins_ns, out):
    """out[i] per window w: log1p notional, log1p count, signed share of notional, log sqrt realized var (bps),
    price change (bps); then log1p seconds since last trade, last side, log1p last notional."""
    n = tr_t.shape[0]
    cn = np.zeros(n + 1)
    cc = np.zeros(n + 1)
    cs = np.zeros(n + 1)
    cv = np.zeros(n + 1)
    for i in range(n):
        p = tr_px[i] / PX
        v = p * tr_sz[i] / SZ
        cn[i + 1] = cn[i] + v
        cc[i + 1] = cc[i] + 1.0
        cs[i + 1] = cs[i] + v * tr_side[i]
        r = 0.0 if i == 0 else np.log(tr_px[i] / tr_px[i - 1]) * 1e4
        cv[i + 1] = cv[i] + r * r
    W = wins_ns.shape[0]
    for i in range(q_t.shape[0]):
        hi = np.searchsorted(tr_t, q_t[i], side="right")
        if hi == 0:
            for c in range(out.shape[1]):
                out[i, c] = np.nan
            continue
        last = tr_px[hi - 1]
        for w in range(W):
            lo = np.searchsorted(tr_t, q_t[i] - wins_ns[w], side="right")
            nt = cn[hi] - cn[lo]
            out[i, 5 * w] = np.log1p(nt)
            out[i, 5 * w + 1] = np.log1p(cc[hi] - cc[lo])
            out[i, 5 * w + 2] = (cs[hi] - cs[lo]) / nt if nt > 0 else 0.0
            lo2 = lo + 1 if lo + 1 <= hi else hi          # returns inside the window only
            out[i, 5 * w + 3] = np.log1p(np.sqrt(max(cv[hi] - cv[lo2], 0.0)))
            ref = tr_px[lo - 1] if lo > 0 else tr_px[0]
            out[i, 5 * w + 4] = np.log(last / ref) * 1e4
        k = 5 * W
        out[i, k] = np.log1p((q_t[i] - tr_t[hi - 1]) * 1e-9)
        out[i, k + 1] = tr_side[hi - 1]
        out[i, k + 2] = np.log1p(tr_px[hi - 1] / PX * tr_sz[hi - 1] / SZ)


def input_names() -> list[str]:
    names = []
    for w in WINDOWS_S:
        names += [f"lvol_{w}s", f"lcnt_{w}s", f"imb_{w}s", f"lrv_{w}s", f"ret_{w}s"]
    return names + ["lsince_last", "last_side", "llast_usd"]


def minute_inputs(q_t: np.ndarray, mark: np.ndarray, tr: dict) -> dict:
    """Inputs at times q_t (ns) from the trades `tr` (rl.data.load_trades, covering at least the longest window
    before q_t[0]) and the mark of each time."""
    names = input_names()
    out = np.full((len(q_t), len(names)), np.nan)
    _trade_inputs(tr["tr_t"], tr["tr_px"], tr["tr_sz"], tr["tr_side"].astype(np.float64), q_t,
                  np.array(WINDOWS_S, dtype=np.int64) * rldata.NS, out)
    cols = {nm: out[:, j] for j, nm in enumerate(names)}
    hi = np.searchsorted(tr["tr_t"], q_t, side="right") - 1
    last = tr["tr_px"][np.maximum(hi, 0)] / PX
    cols["mark_vs_last_bps"] = np.where(hi >= 0, (mark / last - 1.0) * 1e4, np.nan)
    sec = (q_t // rldata.NS) % 86400
    cols["hour_sin"] = np.sin(2 * np.pi * sec / 86400)
    cols["hour_cos"] = np.cos(2 * np.pi * sec / 86400)
    cols["weekday"] = (((q_t // rldata.NS) // 86400 + 3) % 7).astype(np.float64)    # 1970-01-01 was a Thursday
    return cols


def _features_day(day: dt.date, lab: pl.DataFrame) -> pl.DataFrame | None:
    lo = dt.datetime.combine(day, dt.time(), dt.timezone.utc)
    hi = min(lo + dt.timedelta(days=1), DEV_END)
    rldata._guard(lo, hi, boundary=DEV_END)
    L = lab.filter((pl.col("t") >= lo) & (pl.col("t") < hi))
    if L.is_empty():
        return None
    tr = rldata.load_trades(lo - dt.timedelta(seconds=max(WINDOWS_S) + 3600), hi)
    q_t = L["t"].dt.epoch("ns").to_numpy()
    cols = minute_inputs(q_t, L["mark"].to_numpy(), tr)
    return pl.DataFrame({"t": L["t"], **cols})


def build_features(workers: int = 8) -> dict:
    from hlhist.io import atomic_write_parquet
    lab = pl.read_parquet(OUT, columns=["t", "mark"])
    days = sorted(set(lab["t"].dt.date().to_list()))
    with ThreadPoolExecutor(workers) as ex:
        parts = [p for p in ex.map(lambda x: _features_day(x, lab), days) if p is not None]
    df = pl.concat(parts).sort("t")
    atomic_write_parquet(df, FEAT_OUT)
    return {"rows": df.height, "inputs": df.width - 1, "path": str(FEAT_OUT)}


# ------------------------------------------------------------------------------------------------ model
# Split (user 2026-12-12: check on September-October 2026): fit before 2026-08-01, early stopping on August 2026,
# test on 2026-09-01 .. 2026-11-01. One model per side and target (mean = L2, cautious = 90th percentile), the log
# size is an input; the mean model has a monotone (non-decreasing) constraint on it (LightGBM refuses one for the
# quantile objective), and the curve on the size grid is made non-decreasing by a running maximum for both. Target: cost vs the last trade (`lcost_*`).
FIT_END = dt.datetime(2026, 8, 1, tzinfo=dt.timezone.utc)
TEST_START = dt.datetime(2026, 9, 1, tzinfo=dt.timezone.utc)
MODEL_DIR = OUT.with_name("models_v1")


def _long(df: pl.DataFrame, side: str, names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X0 = df.select(names).to_numpy()
    xs, ys, cs, ss = [], [], [], []
    for q in SIZES_USD:
        y = df[f"lcost_{side}_{int(q)}"].to_numpy()
        u = df[f"unfilled_{side}_{int(q)}"].to_numpy()
        xs.append(np.column_stack([X0, np.full(len(df), np.log10(q))]))
        ys.append(y)
        cs.append(u > 0)
        ss.append(np.full(len(df), q))
    return np.vstack(xs), np.concatenate(ys), np.concatenate(cs), np.concatenate(ss)


def fit(workers: int = 16) -> dict:
    import lightgbm as lgb
    lab = pl.read_parquet(OUT)
    fea = pl.read_parquet(FEAT_OUT)
    df = lab.join(fea, on="t", how="inner", validate="1:1")
    names = [c for c in fea.columns if c != "t"]
    parts = {"fit": df.filter(pl.col("t") < FIT_END),
             "stop": df.filter((pl.col("t") >= FIT_END) & (pl.col("t") < TEST_START)),
             "test": df.filter(pl.col("t") >= TEST_START)}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    report = {"rows": {k: v.height for k, v in parts.items()}, "inputs": names + ["log10_size_usd"], "sides": {}}
    for side in ("buy", "sell"):
        data = {k: _long(v, side, names) for k, v in parts.items()}
        mono = [0] * len(names) + [1]
        rs = {}
        preds = {}
        for target, params in (("mean", {"objective": "regression"}),
                               ("q90", {"objective": "quantile", "alpha": 0.9})):
            Xf, yf, _, _ = data["fit"]
            Xs, ys, _, _ = data["stop"]
            ok_f, ok_s = np.isfinite(yf), np.isfinite(ys)
            p = {**params, "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 200,
                 **({"monotone_constraints": mono, "monotone_constraints_method": "advanced"}
                    if target == "mean" else {}),
                 "feature_fraction": 0.9, "bagging_fraction": 0.5, "bagging_freq": 1, "seed": 37,
                 "num_threads": workers, "verbose": -1}
            dtr = lgb.Dataset(Xf[ok_f], yf[ok_f], free_raw_data=False)
            dst = lgb.Dataset(Xs[ok_s], ys[ok_s], reference=dtr)
            bst = lgb.train(p, dtr, num_boost_round=3000, valid_sets=[dst],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
            bst.save_model(str(MODEL_DIR / f"{side}_{target}.txt"), num_iteration=bst.best_iteration)
            Xt, yt, ct, st = data["test"]
            pr = bst.predict(Xt, num_iteration=bst.best_iteration).reshape(len(SIZES_USD), -1)
            preds[target] = np.maximum.accumulate(pr, axis=0).ravel()      # rows are size-major (_long)
            rs[target] = {"trees": bst.best_iteration}
        Xt, yt, ct, st = data["test"]
        yfit, _, _, sfit = data["fit"][1], None, None, data["fit"][3]
        const = np.array([np.nanmedian(yfit[sfit == q]) for q in SIZES_USD])
        base = const[np.searchsorted(SIZES_USD, st)]
        per = {}
        for q in SIZES_USD:
            m = (st == q) & np.isfinite(yt)
            per[str(int(q))] = {
                "mae_model": float(np.mean(np.abs(preds["mean"][m] - yt[m]))),
                "mae_const": float(np.mean(np.abs(base[m] - yt[m]))),
                "q90_cover": float(np.mean(yt[m] <= preds["q90"][m])),
                "mean_true": float(np.mean(yt[m])), "mean_pred": float(np.mean(preds["mean"][m])),
                "censored_share": float(np.mean(ct[m]))}
        rs["test_by_size_usd"] = per
        report["sides"][side] = rs
    (MODEL_DIR / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


# ------------------------------------------------------------------------------------ simulator table
# exec_model "curve" of hlsim (user decision 2026-12-12: size curve plus the real deviation of a random minute): every
# taker order draws one real minute and takes that minute's cost at its size. The rows come from the fit period
# (before FIT_END), so the Sep-Oct test minutes and the later validation periods never feed the simulator; a fixed
# subsample keeps the table small (it is copied into every engine).
TABLE_ROWS = 100_000


def curve_table(rows: int = TABLE_ROWS, seed: int = 37) -> dict:
    cols = [f"lcost_{s}_{int(q)}" for s in ("buy", "sell") for q in SIZES_USD]
    df = pl.read_parquet(OUT, columns=["t"] + cols).filter(pl.col("t") < FIT_END)
    a = df.select(cols).to_numpy()
    a = a[np.isfinite(a).all(axis=1)]
    idx = np.sort(np.random.default_rng(seed).choice(len(a), size=min(rows, len(a)), replace=False))
    return {"sizes_usd": SIZES_USD.tolist(), "table": a[idx].astype(np.float32).ravel(), "rows": int(len(idx)),
            "source_rows": int(len(a))}


TABLE_FILE = OUT.with_name("curve_table_v1.f32")


def write_curve_table(rows: int = TABLE_ROWS, seed: int = 37) -> dict:
    """The simulator table as little-endian float32 (hlsim exec_curve.table_path) and its metadata next to it."""
    import hashlib
    tab = curve_table(rows, seed)
    b = np.ascontiguousarray(tab["table"], dtype="<f4").tobytes()
    tmp = TABLE_FILE.with_suffix(".part")
    tmp.write_bytes(b)
    tmp.replace(TABLE_FILE)
    meta = {"sizes_usd": tab["sizes_usd"], "rows": tab["rows"], "source_rows": tab["source_rows"], "seed": seed,
            "before": str(FIT_END), "labels": str(OUT), "table_path": str(TABLE_FILE),
            "sha256": hashlib.sha256(b).hexdigest()}
    TABLE_FILE.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def curve_source() -> dict:
    """exec_curve of the env config: the table file (written once by `fillcurve table`), checked by sha256."""
    import hashlib
    meta_p = TABLE_FILE.with_suffix(".json")
    if not meta_p.exists():
        raise FileNotFoundError(f"{meta_p} missing: run python -m trilevel_v1.rl.fillcurve table")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if hashlib.sha256(TABLE_FILE.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"{TABLE_FILE}: sha256 differs from {meta_p}")
    return {"sizes_usd": meta["sizes_usd"], "table_path": str(TABLE_FILE), "rows": meta["rows"],
            "sha256": meta["sha256"]}


def curve_env(env: dict, rows: int = TABLE_ROWS) -> dict:
    """The hlsim env config with exec_model "curve" (no order book) instead of its execution model."""
    return {**env, "exec_model": "curve", "exec_curve": curve_source()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.fillcurve")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("labels")
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("features")
    p.add_argument("--workers", type=int, default=8)
    p = sub.add_parser("fit")
    p.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("table")
    p.add_argument("--workers", type=int, default=0)
    a = ap.parse_args(argv)
    fn = {"labels": build_labels, "features": build_features, "fit": fit,
          "table": lambda _w: write_curve_table()}[a.cmd]
    print(json.dumps(fn(a.workers), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
