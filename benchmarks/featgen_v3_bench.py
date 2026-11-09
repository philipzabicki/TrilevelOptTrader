"""Cost of the v3 set metric on the real development data (one Oracle, stage 0 = BASE + context):
reference F0 per scheme, X codes, control corrections, generator + candidate evaluation for representative
configurations (MA, MACD, ADX, VP / RP source defaults and a fine-grid VP), thread scaling of the candidate
evaluation, TPE ask/tell time; peak RSS. Writes data/results/featgen/v3_bench.json (development rows only).

    PYTHONPATH=src .venv/Scripts/python.exe benchmarks/featgen_v3_bench.py [oracle]
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from hlhist.io import atomic_write_json
from trilevel_v1.featgen import common, data, gen3, metric3, search3, tpe3


def main(oracle="f4_h0"):
    cfg = gen3.config_v3()
    rss = common.PeakRSS()
    out = {"oracle": oracle, "machine": f"{platform.processor()} / {os.cpu_count()} logical CPUs",
           "python": sys.version.split()[0], "code_hash_v3": search3.code_hash3(),
           "config_hash": common.config_hash(cfg), "correction": cfg["correction"],
           "reference": cfg["reference"]["params"]}
    import numba
    import optuna
    out["versions"] = {"numpy": np.__version__, "numba": numba.__version__, "optuna": optuna.__version__}
    t0 = time.perf_counter()
    ctx = common.DevContext(oracle, cfg)
    out["io_context_s"] = time.perf_counter() - t0
    s = search3.Search3(oracle, cfg, log=print)
    s.cache_dir = data.ROOT / "data/results/featgen/v3_bench_cache"     # cold reference timing, own cache
    t0 = time.perf_counter()
    sm, names, bp, X = s.stage_metric(ctx, [])
    out["stage_metric_init_s"] = time.perf_counter() - t0
    out["stage_metric_timing"] = sm.timing
    out["stage_metric_summary"] = sm.summary()
    out["x_columns"] = len(names)
    t0 = time.perf_counter()
    sm2, *_ = s.stage_metric(ctx, [])
    out["stage_metric_init_cached_s"] = time.perf_counter() - t0
    out["stage_metric_cached_timing"] = sm2.timing
    rng = np.random.default_rng(5)
    cfgs = {"MA_KAMA367": ("MA", {"ma_type": "KAMA", "ma_period": 367, "source": "low"}),
            "MACD": ("MACD", {"fast_source": "close", "slow_source": "close", "fast_period": 12, "slow_period": 26,
                              "signal_period": 9, "fast_ma_type": "EMA", "slow_ma_type": "EMA",
                              "signal_ma_type": "EMA"}),
            "ADX": ("ADX", {"atr_period": 14, "posDM_period": 14, "negDM_period": 14, "adx_period": 14,
                            "ma_type_atr": "RMA", "ma_type_posDM": "RMA", "ma_type_negDM": "RMA",
                            "ma_type_adx": "RMA"}),
            "VP_source_default": ("VP", gen3.source_default("VP")),
            "RP_source_default": ("RP", gen3.source_default("RP"))}
    vpf = dict(gen3.source_default("VP"))
    for h in gen3.HORIZONS:
        vpf[f"{h}_step"] = 1
    cfgs["VP_step1"] = ("VP", vpf)
    rpf = dict(gen3.source_default("RP"), bin_size=1)
    cfgs["RP_bin1"] = ("RP", rpf)
    ev = {}
    for nm, (fam, p) in cfgs.items():
        reps = []
        for _ in range(3):
            t0 = time.perf_counter()
            r = s.evaluate(ctx, sm, fam, p)
            reps.append({"total_s": time.perf_counter() - t0, "gen_s": r.get("gen_s"), "metric_s": r.get("metric_s")})
        ev[nm] = {"columns": r.get("z_columns"), "score": r.get("score"), "status": r["status"],
                  "total_s_median": statistics.median(x["total_s"] for x in reps[1:]),
                  "gen_s_median": statistics.median(x["gen_s"] for x in reps[1:]),
                  "metric_s_median": statistics.median(x["metric_s"] for x in reps[1:]),
                  "first_call_s": reps[0]["total_s"], "repeats": reps,
                  "z_kept": {k: v["z_kept"] for k, v in r["schemes"].items()}}
        print(nm, json.dumps(ev[nm]["z_kept"]), round(ev[nm]["total_s_median"], 2), r.get("score"), flush=True)
    out["evaluate"] = ev
    # thread scaling of a batch of 8 VP / MA configurations
    scal = {}
    for fam in ("MA", "VP", "RP"):
        plan = tpe3.plan_batch(fam, cfg, [], 0, 0, 8)
        for w in (1, 4, 8):
            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=w) as ex:
                list(ex.map(lambda x: s.evaluate(ctx, sm, fam, x["params"]), plan))
            scal[f"{fam}_w{w}"] = time.perf_counter() - t0
            print(fam, w, round(scal[f"{fam}_w{w}"], 2), flush=True)
    out["batch8_wall_s"] = scal
    # TPE ask/tell for a 128-trial study (scores synthetic)
    tr = []
    t0 = time.perf_counter()
    for b in range(16):
        bb = tpe3.plan_batch("VP", cfg, tr, 0, b, 8)
        for x in bb:
            tr.append(dict(x, state="COMPLETE", value=float(rng.normal())))
    out["tpe_ask_tell_VP_128_s"] = time.perf_counter() - t0
    out["peak_rss_gb"] = rss.gb()
    atomic_write_json(out, data.ROOT / "data/results/featgen/v3_bench.json")
    print(json.dumps({k: v for k, v in out.items() if k not in ("stage_metric_summary",)}, indent=1, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:])
