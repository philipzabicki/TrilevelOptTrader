"""Real-data paired benchmark of full vs training-prefix candidate generation plus the same plain-v5 evaluation.
No outer objective, no Student fit, no proposal is imported into the optimiser.
PYTHONPATH=src .venv/Scripts/python.exe benchmarks/benchmark_extopt_prefix.py --variant full|prefix --out PATH
"""
import argparse
import time

import numpy as np

from trilevel_v1.extopt import common as C, features as F, space as S, teacher as T
from trilevel_v1.featgen import gen3, metric5, opt4


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=("full", "prefix"), required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    C.high_qos()
    cfg = C.load_config()
    peak = C.Peak(0.05)
    started = time.perf_counter()
    full = F.ExtDev(cfg)
    p = S.lhs_plan(cfg)[0]
    tid = S.teacher_id(p)
    fold = C.folds(cfg)[0]
    lab = T.load_labels(cfg, tid, 0)
    L = len(lab["q"])
    prefix = full.prefix(L, fold["train"][1])
    c5 = F.v5_config(cfg)
    t = F.fold_teacher(cfg, prefix, tid, 0, lab["q"], C.expanding_config(cfg)["periods"]["warmup_minutes"],
                       lab["manifest"]["key"])
    stage = metric5.Stage(t, prefix.base_x, prefix.base_names, c5, log=lambda m: None)
    prep_s = time.perf_counter() - started
    inputs = full.cols if a.variant == "full" else prefix.cols
    gcfg = gen3.config()
    rows = []
    for family in c5["flow"]["order"]:
        params = opt4.shared_start(family, gcfg, 37, 1)[0]["params"]
        stage.set_shifts({"base_seed": 37, "generation": 1, "generator": family})
        # Load compiled kernels and warm the evaluator before timing three identical repetitions.
        z = np.ascontiguousarray(gen3.make(family, params).run(inputs), dtype=np.float64)
        stage.evaluate(z)
        del z
        gen_s, eval_s, canonical = [], [], []
        for _ in range(3):
            ts = time.perf_counter()
            z = np.ascontiguousarray(gen3.make(family, params).run(inputs), dtype=np.float64)
            tm = time.perf_counter()
            r = stage.evaluate(z)
            end = time.perf_counter()
            gen_s.append(tm - ts)
            eval_s.append(end - tm)
            canonical.append({"score": r["score"], "s": r["s"], "fold_losses": [f["L"] for f in r["folds"]]})
            del z
        assert canonical[0] == canonical[1] == canonical[2]
        rows.append({"family": family, "params": params, "generation_seconds": gen_s, "evaluation_seconds": eval_s,
                     "median_generation_s": float(np.median(gen_s)), "median_evaluation_s": float(np.median(eval_s)),
                     "result": canonical[0]})
    out = {"t": C.now(), "variant": a.variant, "git": C.git(), "config_sha256": C.sha_file(C.CONFIG),
           "data": full.data_key, "labels": lab["manifest"]["key"], "input_rows": len(inputs["close"]),
           "training_rows": L, "setup_s": prep_s, "total_s": time.perf_counter() - started,
           "peak_process_rss_gib": peak.gib(), "rows": rows,
           "scope": "9 fixed configurations x 3 warmed repeats; real fold0 labels and the same Stage; no new outer observation"}
    C.jwrite(out, a.out)
    print({k: v for k, v in out.items() if k != "rows"}, flush=True)


if __name__ == "__main__":
    main()
