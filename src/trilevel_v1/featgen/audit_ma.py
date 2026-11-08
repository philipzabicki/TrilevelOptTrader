"""MA audit on real data (contract §3): warm-up from shorter histories, causality / chunk invariance on the real
series, long-run drift vs exact recomputation, float32 output rounding, scale / shift equivariance, cost per candle
and state memory. Tolerances are read from configs/feature_generators.json (fixed before the run).

Warm-up measurement: reference = run from the first valid candle of the frozen range; for S starts spread over the
series, the run started at s is compared with the reference at every later candle s + age (age < max_age). The error
profile e(age) = max over starts; the required warm-up W(tol) is the smallest age after which e stays <= tol up to
max_age (finite windows: exactly lookback + 1, recursive kinds: measured). Two inputs: the close price (relative
error) and the 1-minute log return (error / std of the input: different scale, sign changes).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import data, ma

OUT = data.ROOT / "data/results/featgen"


def _cfg():
    return json.loads((data.ROOT / "configs/feature_generators.json").read_text(encoding="utf-8"))


def _run(kind, p, x, v=None, st=None):
    return ma.ma_batch(kind, p, x, v if kind == ma.VWMA else None, state=st)


def warmup_profile(kind, p, x, v, scale, starts, max_age, tol_list):
    ref, _ = _run(kind, p, x, v)
    lb = ma.first_valid_index_formula(kind, p)
    e = np.zeros(max_age)
    nan_mismatch = 0
    for s in starts:
        L = min(max_age, len(x) - s)
        out, _ = _run(kind, p, x[s:s + L], None if v is None else v[s:s + L])
        r = ref[s:s + L]
        ok = ~np.isnan(out)
        nan_mismatch += int(np.sum(ok & np.isnan(r)))
        err = np.where(ok & ~np.isnan(r), np.abs(out - r), 0.0)
        err = err / (np.abs(r) if scale is None else scale)
        e[:L] = np.maximum(e[:L], np.where(np.isnan(err), 0.0, err))
    res = {"lookback_first_index": int(lb), "max_age": int(max_age), "nan_mismatch": nan_mismatch,
           "err_at_lookback": float(e[lb]) if lb < max_age else None}
    for tol in tol_list:
        bad = np.flatnonzero(e > tol)
        w = int(bad[-1] + 1) if bad.size else 0
        w = max(w, lb + 1)
        res[f"W_{tol:g}"] = w if (not bad.size or bad[-1] < max_age - 1) else None   # None: > max_age
    for m in (1, 2, 3, 5, 10, 20, 50):
        a = lb + m * p
        if a < max_age:
            res[f"err_at_lb_plus_{m}p"] = float(e[a])
    return res


def run(source_dir: str | None = None) -> dict:
    cfg = _cfg()["ma_audit"]
    o = data.load_ohlcv()
    ok = o["valid"]
    close = np.ascontiguousarray(o["close"][ok])
    vol = np.ascontiguousarray(o["volume"][ok])
    ret = np.r_[np.nan, np.diff(np.log(close))]
    ret[0] = 0.0
    rstd = float(np.std(ret))
    n = len(close)
    rng = np.random.default_rng(cfg["seed"])
    starts = np.linspace(int(0.05 * n), int(0.85 * n), cfg["starts"]).astype(int)
    tols = cfg["tolerances_rel"]
    res = {"n_valid_candles": n, "starts": starts.tolist(), "tolerances": tols, "kinds": {}}
    t0 = time.perf_counter()
    ma.ma_batch(ma.SMA, 5, close[:10])
    res["jit_first_call_s"] = time.perf_counter() - t0
    for kind, name in enumerate(ma.KIND_NAMES):
        kr = {"periods": {}}
        for p in cfg["periods"]:
            try:
                ma.new_state(kind, p)
            except ValueError as ex:
                kr["periods"][str(p)] = {"invalid": str(ex)}
                continue
            max_age = int(min(cfg["max_age_cap"], max(ma.first_valid_index_formula(kind, p) + 2,
                                                       cfg["max_age_periods"] * p, cfg["max_age_min"])))
            pr = {"price": warmup_profile(kind, p, close, vol, None, starts, max_age, tols)}
            if kind not in ma.POSITIVE_DOMAIN and kind != ma.VWMA:
                pr["log_return"] = warmup_profile(kind, p, ret, None, rstd, starts, max_age, tols)
            # cost (warm): full real series, best of 3
            best = 1e9
            for _ in range(3):
                t = time.perf_counter()
                _run(kind, p, close, vol)
                best = min(best, time.perf_counter() - t)
            pr["ns_per_candle"] = best / n * 1e9
            pr["state_bytes"] = int(ma.state_size(kind, p) * 8)
            kr["periods"][str(p)] = pr
        # causality + chunk invariance on the real series (p = 100)
        p = 100 if kind != ma.FBA else 100
        full, _ = _run(kind, p, close, vol)
        cut = int(0.6 * n)
        pref, _ = _run(kind, p, close[:cut], vol[:cut])
        cuts = np.sort(rng.choice(np.arange(1, n), 25, replace=False))
        st = ma.new_state(kind, p)
        parts = []
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, n]):
            out, st = _run(kind, p, close[a:b], vol[a:b], st)
            parts.append(out)
        kr["real_prefix_identical"] = bool(np.array_equal(pref, full[:cut], equal_nan=True))
        kr["real_chunks_identical"] = bool(np.array_equal(np.concatenate(parts), full, equal_nan=True))
        # float32 output rounding (feature storage); arithmetic stays float64
        f = full[~np.isnan(full)]
        kr["float32_output_max_rel"] = float(np.max(np.abs(f.astype(np.float32).astype(np.float64) - f) / np.abs(f)))
        # scale / shift equivariance (synthetic, positive)
        z = close[:20000]
        a1, _ = _run(kind, 20, z, vol[:20000])
        a2, _ = _run(kind, 20, z * 1e-3, vol[:20000])
        a3, _ = _run(kind, 20, z + 5000.0, vol[:20000])
        m = ~np.isnan(a1)
        kr["scale_equivariant"] = bool(np.allclose(a2[m] * 1e3, a1[m], rtol=1e-10, atol=0))
        kr["shift_equivariant"] = bool(np.allclose(a3[m] - 5000.0, a1[m], rtol=1e-10, atol=1e-6))
        res["kinds"][name] = kr
    # long-run drift of running sums vs exact sliding windows at the end of the real series
    drift = {}
    p = 50
    win = np.lib.stride_tricks.sliding_window_view(close, p)[-2000:]
    vwin = np.lib.stride_tricks.sliding_window_view(vol, p)[-2000:]
    k = np.arange(p)
    ref = {ma.SMA: win.mean(1), ma.WMA: (win * (k + 1)).sum(1) / (p * (p + 1) / 2),
           ma.GMA: np.exp(np.log(win).mean(1)), ma.VWMA: (win * vwin).sum(1) / vwin.sum(1),
           ma.LINREG: win.mean(1) + ((win * k).sum(1) * p - k.sum() * win.sum(1)) / (p * (k * k).sum() - k.sum() ** 2) * (p - 1) / 2}
    for kind, r in ref.items():
        out = _run(kind, p, close, vol)[0][-2000:]
        drift[ma.KIND_NAMES[kind]] = float(np.max(np.abs(out - r) / np.abs(r)))
    res["drift_rel_end_of_series_p50"] = drift
    if source_dir:
        res["source_findings"] = source_findings(source_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    from hlhist.io import atomic_write_json
    atomic_write_json(res, OUT / "ma_audit.json")
    return res


def source_findings(source_dir: str) -> dict:
    """Empirical check of the historical source (read-only import of features/ta_custom_ma.py)."""
    import hashlib
    import importlib.util
    import shutil
    import tempfile
    src = Path(source_dir) / "features" / "ta_custom_ma.py"
    blob = src.read_bytes().replace(bytes([13, 10]), bytes([10]))      # git stores LF (autocrlf checkout)
    sha = hashlib.sha1(b"blob %d\0" % len(blob) + blob).hexdigest()
    tmp = Path(tempfile.mkdtemp())
    shutil.copy(src, tmp / "ta_custom_ma_src.py")          # numba cache files stay out of the source repo
    spec = importlib.util.spec_from_file_location("ta_custom_ma_src", tmp / "ta_custom_ma_src.py")
    o = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(o)
    rng = np.random.default_rng(1)
    x = 100000 * np.exp(np.cumsum(rng.normal(0, 1e-3, 3000)))
    f = {"git_blob_sha1": sha}
    a = o.GMA_or_SMA(x[:2000].copy(), 20)
    y = x.copy()
    y[2500] = -1.0
    f["GMA_or_SMA_prefix_change_by_future_negative"] = float(np.nanmax(np.abs(a - o.GMA_or_SMA(y, 20)[:2000])))
    f["VIDYA_finite_values_in_warmup_of_19"] = int(np.isfinite(o.VIDYA(x.copy(), np.full_like(x, 50.0), 20)[:19]).sum())
    f["LSMA_finite_values_in_warmup_of_19"] = int(np.isfinite(o.LSMA(x.copy(), 20)[:19]).sum())
    w = np.arange(1, 6, dtype=float)
    c = o.CWMA(x, w, 5)
    f["CWMA_value_t5_equals_window_ending_t4"] = bool(np.isclose(c[5], np.dot(x[0:5], w) / w.sum()))
    f["CWMA_warmup_zeros_not_nan"] = bool((c[:4] == 0).all())
    f["NW_period1_finite_outputs_of_3000"] = int(np.isfinite(o.NadarayWatsonMA(x, 1, 0)).sum())
    f["HullMA_first_index"] = {str(p): int(np.flatnonzero(~np.isnan(o.HullMA(x, p)))[0]) for p in (4, 9, 16, 100)}
    z = x.copy()
    z[1000] = np.nan
    f["nan_never_recovers_after_one_gap"] = {
        nm: bool(np.isnan(fn(z)[1000:]).all()) for nm, fn in (
            ("LINEARREG_fast", lambda s: o.LINEARREG_fast(s, 20)), ("GMA", lambda s: o.GMA(s, 20)),
            ("VWMA", lambda s: o.VWMA(s, np.ones_like(s), 20)), ("RMA", lambda s: o.RMA(s, 20)))}
    f["GMA_of_constant_minus5"] = float(o.GMA(np.full(10, -5.0), 3)[5])
    f["MGD_leading_nan_finite_outputs"] = int(np.isfinite(o.MGD(np.r_[np.nan, x[:50]], 5)).sum())
    n = 2_000_000
    xs = 100000 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    r = o.LINEARREG_fast(xs, 50)
    out, _ = ma.ma_batch(ma.LINREG, 50, xs)
    f["LINEARREG_fast_drift_rel_after_2M_vs_ma2"] = float(np.max(np.abs(r[-4000:] - out[-4000:]) / out[-4000:]))
    win = np.lib.stride_tricks.sliding_window_view(xs[-4049:], 50)
    k = np.arange(50)
    exact = win.mean(1) + ((win * k).sum(1) * 50 - k.sum() * win.sum(1)) / (50 * (k * k).sum() - k.sum() ** 2) * 24.5
    f["LINEARREG_fast_drift_rel_after_2M_vs_exact"] = float(np.max(np.abs(r[-4000:] - exact) / exact))
    f["ma2_LINREG_drift_rel_after_2M_vs_exact"] = float(np.max(np.abs(out[-4000:] - exact) / exact))
    shutil.rmtree(tmp, ignore_errors=True)
    return f


if __name__ == "__main__":
    c = _cfg()
    src = c["source"]["local_path"]
    r = run(src if Path(src).exists() else None)
    print(json.dumps({k: v for k, v in r.items() if k != "kinds"}, indent=1))
