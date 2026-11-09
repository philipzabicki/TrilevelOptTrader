"""Benchmark of the sequential search on the real development data (contract §9) ->
benchmarks/results/featgen_seq_bench.json.

Measured separately (warm, median of repeats unless noted): context I/O; reference preparation (hist_gbdt, once
per stage); per family a representative candidate set: generator from the anchor over the dev rows (= the
one-off state build of that candidate), binning, histogram, stump / gain evaluation; candidates per second for
1 and N worker threads (whole evaluation incl. generator); live cost of the accepted set of the trial (per-candle
update of all accepted generators and their state bytes); cold JIT (first call in a fresh process, measured by a
subprocess); peak RSS. Campaign estimate = candidates x measured cost + references per stage.
Run: PYTHONPATH=src .venv/Scripts/python.exe benchmarks/featgen_seq_bench.py
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trilevel_v1.featgen import common, loss, probe, reference, registry, seqsearch, state  # noqa: E402


def _med(f, k=3):
    ts = []
    out = None
    for _ in range(k):
        t = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts)), float(np.max(ts) - np.min(ts)), out


def cold_jit():
    code = ("import time;t=time.perf_counter();import numpy as np;from trilevel_v1.featgen import registry;"
            "c={k:np.linspace(1e4,2e4,500) for k in ('open','high','low','close','volume')};"
            "[registry.make(f,registry.sample(f,np.random.default_rng(1))).run(c) for f in "
            "('MA','MACD','BB','KC','ADX','STOCH','CHAIKIN','VP','RP')];print(time.perf_counter()-t)")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=ROOT)
    return float(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else r.stderr[-500:]


def main(oracle="f4_h0", workers=8, per_family=16):
    cfg = registry.config()
    rss = common.PeakRSS()
    res = {"machine": {"cpu": platform.processor(), "logical_cpus": os.cpu_count(), "python": sys.version.split()[0],
                       "numpy": np.__version__}, "oracle": oracle, "code_hash": common.code_hash()}
    import numba
    res["machine"]["numba"] = numba.__version__
    res["cold_jit_all_families_s"] = cold_jit()
    t = time.perf_counter()
    ctx = common.DevContext(oracle, cfg)
    res["context_io_s"] = time.perf_counter() - t
    X = np.column_stack([ctx.base_x, ctx.state_x])
    t = time.perf_counter()
    F, info = reference.oof_reference("hist_gbdt", X, ctx.prob, ctx.block, ctx.block_edges, ctx.embargo,
                                      cfg["reference"]["params"])
    res["reference_hist_gbdt_s"] = time.perf_counter() - t
    Fz = np.nan_to_num(F)
    g, h = loss.grad_hess(Fz, ctx.prob["y"], ctx.prob["m"])
    g[ctx.block < 1] = 0.0
    h[ctx.block < 1] = 0.0
    bl = np.array([loss.loss(Fz[ctx.block == b], ctx.prob["y"][ctx.block == b], ctx.prob["m"][ctx.block == b])
                   for b in range(ctx.B)])
    bp = np.where(ctx.block >= 1, ctx.block, -1)
    pc = cfg["probe"]
    fam_res = {}
    for fi, fam in enumerate(cfg["search"]["order"]):
        rng = np.random.default_rng([99, fi])
        ps = [registry.sample(fam, rng, cfg) for _ in range(per_family)]
        gen_t, bin_t, hist_t, gain_t, sb = [], [], [], [], []
        for p in ps:
            gen = registry.make(fam, p)
            t = time.perf_counter()
            x = gen.run(ctx.cols)
            gen_t.append(time.perf_counter() - t)
            sb.append(state.nbytes(gen))
            col = np.ascontiguousarray(x[:, 0])
            t = time.perf_counter()
            fit0 = np.isin(bp, pc["evaluations"][0][0])
            e = probe.make_edges(col[fit0], int(pc["bins"]))
            codes = np.empty(col.shape[0], np.int32)
            probe.bin_codes(col, e, codes)
            bin_t.append(time.perf_counter() - t)
            t = time.perf_counter()
            Gb, Hb, Cb = probe.build_hist(codes, g, h, bp, ctx.stratum, ctx.B, e.shape[0] + 1)
            hist_t.append(time.perf_counter() - t)
            t = time.perf_counter()
            for fb, ev in pc["evaluations"] + pc["confirm"]:
                fb = np.array(fb)
                out = probe.fit_stump(Gb[fb].sum(0).sum(0), Hb[fb].sum(0).sum(0), Cb[fb].sum(0).sum(0), 1.0, 2000.0, 0.01)
                if out[1] >= 0:
                    probe.eval_correction(Gb[ev].sum(0), Hb[ev].sum(0), out[1], out[2], out[3], out[4], out[5])
            gain_t.append(time.perf_counter() - t)
        k = len(registry.outputs(fam, ps[0]))
        fam_res[fam] = {"outputs": k, "generate_median_s": float(np.median(gen_t)), "generate_max_s": float(np.max(gen_t)),
                        "bin_per_column_s": float(np.median(bin_t)), "hist_per_column_s": float(np.median(hist_t)),
                        "gain_per_column_s": float(np.median(gain_t)), "state_bytes_median": int(np.median(sb)),
                        "state_bytes_max": int(np.max(sb))}
    res["families"] = fam_res
    # whole evaluation throughput, 1 vs N workers
    s = seqsearch.SeqSearch(oracle, cfg, root=ROOT / "data/results/featgen/_bench", log=lambda m: None)
    thr = {}
    for fam in ("MA", "BB", "VP"):
        rng = np.random.default_rng([7, len(fam)])
        ps = [registry.sample(fam, rng, cfg) for _ in range(32)]
        for w in (1, workers):
            t = time.perf_counter()
            with ThreadPoolExecutor(max_workers=w) as ex:
                list(ex.map(lambda p: s.evaluate(ctx, fam, p, g, h, bl), ps))
            thr[f"{fam}_w{w}"] = len(ps) / (time.perf_counter() - t)
    res["candidates_per_s"] = thr
    # live cost of the accepted set of the trial
    live = {}
    for o in cfg["data"]["oracles_trial"]:
        sp = sorted((ROOT / "data/results/featgen/seq" / o).glob("*/state.json"))
        if not sp:
            continue
        acc = json.loads(sp[-1].read_text())["accepted"]
        gens = []
        for a in acc:
            gg = registry.make(a["family"], a["params"])
            gg.run(ctx.cols)                       # bootstrap from the anchor
            gens.append(gg)
        last = {k: v[-1:] for k, v in ctx.cols.items()}
        n = 2000
        t = time.perf_counter()
        for _ in range(n):
            for gg in gens:
                gg.run(last)
        live[o] = {"accepted": [a["column"] for a in acc], "update_us_per_candle_all": (time.perf_counter() - t) / n * 1e6,
                   "state_bytes_total": int(sum(state.nbytes(gg) for gg in gens))}
    res["live_accepted"] = live
    # campaign estimate (per Oracle): candidates per generator x 9 generators
    pg = cfg["search"]["per_generator"]
    n_c = int(pg["n_random"]) + int(pg["refine_rounds"]) * int(pg["refine_top"]) * int(pg["refine_per_top"])
    rate = {f: thr.get(f"{f}_w{workers}") for f in ("MA", "BB", "VP")}
    mean_rate = float(np.mean([v for v in rate.values() if v]))
    res["campaign_estimate"] = {"candidates_per_generator": n_c, "generators": len(cfg["search"]["order"]),
                                "seconds_per_oracle_trial_budget": n_c * 9 / mean_rate + 9 * res["reference_hist_gbdt_s"],
                                "seconds_per_oracle_10k_per_generator": 10000 * 9 / mean_rate + 9 * res["reference_hist_gbdt_s"],
                                "assumed_rate_candidates_per_s": mean_rate}
    res["peak_rss_gb"] = rss.gb()
    out = ROOT / "benchmarks/results/featgen_seq_bench.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
