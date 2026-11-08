"""Benchmark of the generator families (contract §9): cold JIT (empty NUMBA_CACHE_DIR, fresh process) vs warm
full-series generation, binning + histogram + stump scoring, per representative configuration of every family.
Writes benchmarks/results/featgen_bench.json. Usage: .venv\\Scripts\\python.exe benchmarks\\featgen_bench.py"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = {
    "MA": {"ma_type": "EMA", "ma_period": 200, "source": "close"},
    "MA_FIR2000": {"ma_type": "ALMA", "ma_period": 2000, "source": "close"},
    "MACD": {"fast_source": "close", "slow_source": "close", "fast_period": 12, "slow_period": 26, "signal_period": 9,
             "fast_ma_type": "EMA", "slow_ma_type": "EMA", "signal_ma_type": "EMA"},
    "BB": {"ma_type": "SMA", "ma_period": 300, "ma_source": "close", "std_ma_type": "SMA", "std_ma_period": 300,
           "std_source": "close"},
    "KC": {"ma_type": "EMA", "ma_period": 100, "atr_ma_type": "RMA", "atr_period": 100, "source": "hlc3"},
    "ADX": {"atr_period": 14, "posDM_period": 14, "negDM_period": 14, "adx_period": 14, "ma_type_atr": "RMA",
            "ma_type_posDM": "RMA", "ma_type_negDM": "RMA", "ma_type_adx": "RMA"},
    "STOCH": {"fastK_period": 500, "slowK_period": 3, "slowD_period": 3, "slowK_ma_type": "SMA", "slowD_ma_type": "SMA"},
    "CHAIKIN": {"fast_period": 3, "slow_period": 10, "fast_ma_type": "EMA", "slow_ma_type": "EMA"},
    "VP": {"step": 20, "half_life": 1440, "local_window": 2, "neighbor_bins": 2, "sigma_divisor": 4.0, "min_sigma": 2.5},
    "RP": {"bin_size": 20, "half_life": 1440, "local_window": 64, "neighbor_bins": 3.0},
}


def child(mode):
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    import psutil
    from trilevel_v1.featgen import data, probe, registry
    t = time.perf_counter()
    o = data.load_ohlcv()
    t_io = time.perf_counter() - t
    cols = {k: o[k] for k in ("open", "high", "low", "close", "volume")}
    small = {k: v[:2000] for k, v in cols.items()}
    out = {"mode": mode, "io_ohlcv_s": t_io, "families": {}}
    rng = np.random.default_rng(37)
    n = len(o["close"])
    g = rng.normal(size=(n, 3))
    h = np.full((n, 3), 2.0)
    block = np.repeat(np.arange(6), n // 6 + 1)[:n].astype(np.int64)
    strat = rng.integers(0, 3, n).astype(np.int64)
    base = np.ones(6)
    pcfg = registry.config()["probe"]
    for name, p in REP.items():
        fam = name.split("_")[0]
        r = {}
        t = time.perf_counter()
        registry.make(fam, p).run(small)
        r["first_call_s"] = time.perf_counter() - t
        if mode == "warm":
            ts = []
            for _ in range(5):
                t = time.perf_counter()
                x = registry.make(fam, p).run(cols)
                ts.append(time.perf_counter() - t)
            r["generate_s_median"] = float(np.median(ts))
            r["generate_s_min_max"] = [float(min(ts)), float(max(ts))]
            r["ns_per_candle"] = float(np.median(ts)) / n * 1e9
            ps = []
            for _ in range(5):
                t = time.perf_counter()
                for j in range(x.shape[1]):
                    probe.score_column(x[:, j], g, h, np.where(block >= 1, block, -1), strat, base, pcfg)
                ps.append(time.perf_counter() - t)
            r["probe_s_median_all_columns"] = float(np.median(ps))
            r["columns"] = int(x.shape[1])
        out["families"][name] = r
    out["peak_rss_gb"] = psutil.Process().memory_info().peak_wset / 1e9 if hasattr(psutil.Process().memory_info(), "peak_wset") else None
    print(json.dumps(out))


def main():
    res = {}
    with tempfile.TemporaryDirectory() as td:
        env = dict(os.environ, NUMBA_CACHE_DIR=td, PYTHONPATH=str(ROOT / "src"))
        r = subprocess.run([sys.executable, __file__, "--child", "cold"], env=env, capture_output=True, text=True)
        res["cold_jit_empty_cache"] = json.loads(r.stdout.strip().splitlines()[-1])
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, __file__, "--child", "warm"], env=env, capture_output=True, text=True)
    res["warm"] = json.loads(r.stdout.strip().splitlines()[-1])
    out = ROOT / "benchmarks/results/featgen_bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        main()
