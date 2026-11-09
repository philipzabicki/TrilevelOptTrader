"""Before / after evidence for every moving average of the source (instruction 2026-11-09 §3) ->
data/results/featgen/ma_evidence.json, used by featgen/ma_report.py.

Input: the development close series (valid candles only, gaps removed — the source never handled gaps), the
source module features/ta_custom_ma.py (blob of configs/feature_generators.json, imported read-only from a
temporary copy) and TA-Lib for the TA-Lib entries of the source dispatcher (features/ta_tools.py MA_FUNCS).
For each source function and period p in PERIODS, from the same start:
  both_finite      rows where source and ours are finite; max_abs (USD), max_rel, max_bp (1e-4 of price);
  src_only / ours_only  rows finite in one output only (warm-up garbage, missing values, alignment);
  shift_by_one     (FIR CWMA/FWMA) max_rel of source[t] vs ours[t-1] (the source window ends at t-1).
Special cases: LINEARREG drift after the whole series vs an exact window recomputation (USD, bp, multiple of the
1-minute return std), VIDYA ma-2.0 (window CMO) vs ma-2.1 (TA-Lib CMO), GMA_or_SMA with a future non-positive value,
NaN after one gap, NW p = 1.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from numba import njit

from . import data, ma

PERIODS = (5, 20, 100, 500)


@njit(cache=True)
def _vidya_ma20(x, p):
    """HISTORICAL ma-2.0 VIDYA (window CMO), for the 2.0 -> 2.1 comparison only."""
    st = np.zeros(ma.H + (p + 1) + 3 + 4)
    st[0] = ma.VIDYA
    st[1] = p
    out = np.empty(x.shape[0])
    for i in range(x.shape[0]):
        out[i] = ma._kama_vidya_step(st, ma.VIDYA, p, x[i])
    return out


def _cmp(src, ours, x):
    s, o = np.asarray(src, float), np.asarray(ours, float)
    fs, fo = np.isfinite(s), np.isfinite(o)
    b = fs & fo
    d = np.abs(s[b] - o[b])
    r = d / np.abs(o[b]) if b.any() else np.empty(0)
    return {"both_finite": int(b.sum()), "src_only": int((fs & ~fo).sum()), "ours_only": int((fo & ~fs).sum()),
            "max_abs": float(d.max()) if d.size else None, "max_rel": float(r.max()) if r.size else None,
            "median_rel": float(np.median(r)) if r.size else None,
            "max_bp": float((d / np.abs(x[b])).max() * 1e4) if d.size else None,
            "bitwise_equal_on_both": bool(np.array_equal(s[b], o[b]))}


def _ours(kind, p, x, v=None):
    try:
        return ma.ma_batch(kind, p, x, v if kind == ma.VWMA else None)[0]
    except ValueError as ex:
        return str(ex)


def run(source_dir: str) -> dict:
    import talib
    src = Path(source_dir) / "features" / "ta_custom_ma.py"
    blob = src.read_bytes().replace(bytes([13, 10]), bytes([10]))
    tmp = Path(tempfile.mkdtemp())
    shutil.copy(src, tmp / "ta_custom_ma_src.py")
    spec = importlib.util.spec_from_file_location("ta_custom_ma_src", tmp / "ta_custom_ma_src.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    o = data.load_ohlcv(dev_only=True)
    ok = o["valid"]
    x = np.ascontiguousarray(o["close"][ok])
    v = np.ascontiguousarray(o["volume"][ok])
    ret = np.diff(np.log(x))
    res = {"source_blob_sha1": hashlib.sha1(b"blob %d\0" % len(blob) + blob).hexdigest(), "n": int(len(x)),
           "input": "development close, valid candles only (rows < 2026-08-01)", "ret_std": float(ret.std()),
           "functions": {}}
    K = ma.KIND_BY_NAME
    entries = {
        # name: (source callable(x, p) or None, our kind name, note)
        "SMA (talib.SMA)": (lambda s, p: talib.SMA(s, p), "SMA"),
        "EMA (talib.EMA)": (lambda s, p: talib.EMA(s, p), "EMA"),
        "WMA (talib.WMA)": (lambda s, p: talib.WMA(s, p), "WMA"),
        "KAMA (talib.KAMA)": (lambda s, p: talib.KAMA(s, p), "KAMA"),
        "TRIMA (talib.TRIMA)": (lambda s, p: talib.TRIMA(s, p), "TRIMA"),
        "DEMA (talib.DEMA)": (lambda s, p: talib.DEMA(s, p), "DEMA"),
        "TEMA (talib.TEMA)": (lambda s, p: talib.TEMA(s, p), "TEMA"),
        "T3 (talib.T3)": (lambda s, p: talib.T3(s, p), "T3"),
        "LINREG (LINEARREG_fast)": (lambda s, p: S.LINEARREG_fast(s, p), "LINREG"),
        "LSMA": (lambda s, p: S.LSMA(s.copy(), p), "LINREG"),
        "HMA (HullMA, max(p,4))": (lambda s, p: S.HullMA(s, max(p, 4)), "HMA"),
        "RMA": (lambda s, p: S.RMA(s, p), "RMA"),
        "LWMA": (lambda s, p: S.LWMA(s, p), "WMA"),
        "MGD": (lambda s, p: S.MGD(s, p), "MGD"),
        "GMA (GMA_or_SMA)": (lambda s, p: S.GMA_or_SMA(s.copy(), p), "GMA"),
        "GMA (raw)": (lambda s, p: S.GMA(s.copy(), p), "GMA"),
        "FBA": (lambda s, p: S.FBA(s, p), "FBA"),
        "NWMA_GAUSS": (lambda s, p: S.NadarayWatsonMA(s, p, 0), "NW_GAUSS"),
        "NWMA_EPAN": (lambda s, p: S.NadarayWatsonMA(s, p, 1), "NW_EPAN"),
        "NWMA_UNIF": (lambda s, p: S.NadarayWatsonMA(s, p, 2), "SMA"),
        "NWMA_TRIA": (lambda s, p: S.NadarayWatsonMA(s, p, 3), "WMA"),
        "NWMA_BIW": (lambda s, p: S.NadarayWatsonMA(s, p, 4), "NW_BIW"),
        "NWMA_COS": (lambda s, p: S.NadarayWatsonMA(s, p, 5), "NW_COS"),
        "VWMA": (lambda s, p: S.VWMA(s, v, p), "VWMA"),
        "VWMA_PTA": (lambda s, p: S.VWMA(s, v, p), "VWMA"),
        "VWMAv1": (lambda s, p: S.VWMAv1(s, v, p), "VWMA"),
        "SWMA (SWMA_fast)": (lambda s, p: S.SWMA_fast(s, p), "SWMA"),
        "SWMA_INV (SWMA_INV_fast)": (lambda s, p: S.SWMA_INV_fast(s, p), "SWMA_INV"),
        "ALMA": (lambda s, p: S.ALMA(s, p), "ALMA"),
        "HAMMING (HammingMA)": (lambda s, p: S.HammingMA(s, p), "HAMMING"),
        "VIDYA (k = talib.CMO)": (lambda s, p: S.VIDYA(s.copy(), talib.CMO(s, p), p), "VIDYA"),
        "FWMA (CWMA + fib_to)": (lambda s, p: S.CWMA(s, S.fib_to(p + 1, normalization=True)[1:], p), "FWMA"),
    }
    for name, (fs, kname) in entries.items():
        rr = {"ours": kname, "periods": {}}
        for p in PERIODS:
            n = len(x) if p <= 100 else len(x)
            xs = x[:n]
            try:
                s = fs(xs, p)
            except Exception as ex:                              # the source failing is evidence too
                rr["periods"][str(p)] = {"source_error": f"{type(ex).__name__}: {ex}"}
                continue
            ob = _ours(K[kname], max(p, 4) if kname == "HMA" else p, xs, v[:n])
            if isinstance(ob, str):
                rr["periods"][str(p)] = {"ours_error": ob}
                continue
            c = _cmp(s, ob, xs)
            if name.startswith("FWMA"):
                c["shift_by_one_max_rel"] = float(np.nanmax(np.abs(np.asarray(s[p:], float) - ob[p - 1:-1]) / ob[p - 1:-1]))
                c["src_zeros_in_warmup"] = int((np.asarray(s[:p - 1]) == 0).sum())
            rr["periods"][str(p)] = c
        res["functions"][name] = rr
    # ---- VIDYA ma-2.0 (window CMO) vs ma-2.1 (TA-Lib CMO, source)
    res["VIDYA_ma20_vs_ma21"] = {str(p): _cmp(_vidya_ma20(x, p), ma.ma_batch(ma.VIDYA, p, x)[0], x) for p in PERIODS}
    # ---- LINEARREG drift on the whole dev series
    p = 50
    r = S.LINEARREG_fast(x, p)
    win = np.lib.stride_tricks.sliding_window_view(x[-4049:], p)
    k = np.arange(p)
    exact = win.mean(1) + ((win * k).sum(1) * p - k.sum() * win.sum(1)) / (p * (k * k).sum() - k.sum() ** 2) * (p - 1) / 2
    ours = ma.ma_batch(ma.LINREG, p, x)[0][-4000:]
    d = np.abs(r[-4000:] - exact)
    res["LINEARREG_drift_end_of_dev"] = {"p": p, "steps": int(len(x)), "src_max_abs_usd": float(d.max()),
                                         "src_max_rel": float((d / exact).max()),
                                         "src_max_bp": float((d / exact).max() * 1e4),
                                         "src_over_ret_std": float((d / exact).max() / ret.std()),
                                         "ours_max_rel": float((np.abs(ours - exact) / exact).max())}
    # ---- GMA_or_SMA with a future non-positive value
    y = x[:20000].copy()
    a = S.GMA_or_SMA(y[:10000].copy(), 20)
    y2 = y.copy()
    y2[15000] = -1.0
    b = S.GMA_or_SMA(y2.copy(), 20)[:10000]
    res["GMA_or_SMA_future_negative"] = {"prefix_max_abs_usd_change": float(np.nanmax(np.abs(a - b))),
                                         "ours_prefix_identical": bool(np.array_equal(
                                             ma.ma_batch(ma.GMA, 20, y[:10000])[0], ma.ma_batch(ma.GMA, 20, y2)[0][:10000],
                                             equal_nan=True))}
    # ---- NaN after one gap (grid series with a missing minute), NW p=1
    z = x[:5000].copy()
    z[1000] = np.nan
    res["nan_after_one_gap_src_never_recovers"] = {
        nm: bool(np.isnan(f(z)[1000:]).all()) for nm, f in (
            ("LINEARREG_fast", lambda s: S.LINEARREG_fast(s, 20)), ("GMA", lambda s: S.GMA(s.copy(), 20)),
            ("VWMA", lambda s: S.VWMA(s, np.ones_like(s), 20)), ("RMA", lambda s: S.RMA(s, 20)),
            ("talib.EMA", lambda s: talib.EMA(s, 20)), ("talib.SMA", lambda s: talib.SMA(s, 20)))}
    res["nan_after_one_gap_ours_recovers"] = {
        nm: bool(np.isfinite(ma.ma_batch(K[nm], 20, z)[0][1100:]).all()) for nm in ("LINREG", "GMA", "RMA", "EMA", "SMA")}
    res["NW_p1_src_finite_of_5000"] = int(np.isfinite(S.NadarayWatsonMA(x[:5000], 1, 0)).sum())
    res["NW_p1_ours_equals_input"] = bool(np.array_equal(ma.ma_batch(ma.NW_GAUSS, 1, x[:5000])[0], x[:5000]))
    res["HullMA_first_index"] = {str(p): int(np.flatnonzero(~np.isnan(S.HullMA(x[:5000], p)))[0]) for p in (4, 9, 16, 100)}
    res["MGD_leading_nan_src_finite"] = int(np.isfinite(S.MGD(np.r_[np.nan, x[:50]], 5)).sum())
    res["talib_MAMA_period_ignored"] = bool(np.array_equal(talib.MAMA(x[:5000])[0], talib.MAMA(x[:5000])[0]))
    shutil.rmtree(tmp, ignore_errors=True)
    from hlhist.io import atomic_write_json
    atomic_write_json(res, data.ROOT / "data/results/featgen/ma_evidence.json")
    return res


if __name__ == "__main__":
    c = json.loads((data.ROOT / "configs/feature_generators.json").read_text(encoding="utf-8"))
    r = run(c["source"]["local_path"])
    print(json.dumps({k: v for k, v in r.items() if k != "functions"}, indent=1)[:5000])
    for k, v in r["functions"].items():
        print(k, {p: (q.get("max_rel"), q.get("src_only"), q.get("ours_only")) if "max_rel" in q else q for p, q in v["periods"].items()})
