"""Speed of ensemble PPO (nets2.ppo.EnsTrainer) against the existing single-seed trainer (rl.ppo_train.Trainer).

Real data: fold 1 of the stage-3 pipeline (rl.ppo_n155: netsearch5 inputs, fold scaler, training fragments, env), the
PPO settings of configs/rl_ppo_n155_pilot_v1.json (B 1024, H 60, 4 epochs, minibatch 4096). Each run trains `rollouts`
rollouts per member from a fresh start; the first rollout (compilation, engine start) is reported apart.

  python -m trilevel_v1.nets2.ppo_bench --ens 1 4 [--baseline] [--rollouts 4] [--out reports/nets2_ppo_bench_v1.json]
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from ..rl import ppo_n155 as N

GENOME = {"window": 32, "stem": {"kind": "minute", "patch": 4, "pos": "rope"}, "d": 128, "norm": "rms",
          "blocks": [{"mixers": [{"type": "attn", "heads": 4, "causal": True}], "combine": "sum",
                      "ffn": {"kind": "swiglu", "mult": 2.0, "act": "SiLU"}},
                     {"mixers": [{"type": "mamba2", "expand": 2, "headdim": 32, "d_state": 32}], "combine": "sum",
                      "ffn": {"kind": "swiglu", "mult": 2.0, "act": "SiLU"}}],
          "readout": "last", "dropout": {"res": 0.0, "attn": 0.0, "head": 0.0}, "head_act": "GELU"}


SMALL = {"window": 4, "stem": {"kind": "minute", "patch": 4, "pos": "learned"}, "d": 40, "norm": "ln",
         "blocks": [{"mixers": [{"type": "attn", "heads": 4, "causal": True}], "combine": "sum",
                     "ffn": {"kind": "mlp", "mult": 4.0, "act": "SiLU"}}] * 3,
         "readout": "last", "dropout": {"res": 0.0, "attn": 0.0, "head": 0.0}, "head_act": "ReLU"}
"""The n155 transformer shape (window 4, width 40, 3 causal blocks, FFN 4x SiLU) in nets2 blocks."""


def setup():
    fold = N.folds()[0]
    X, avail_at, _ = N.inputs()
    Z, _ = N.table(fold, X, avail_at)
    return fold, Z, N.Rows(avail_at), N.env_cfg(), N.fold_fragments(fold)


def run_ens(E: int, rollouts: int, compile_: bool, data, genome=None) -> dict:
    genome = genome or GENOME
    from . import ppo as PP
    fold, Z, rows, env, frags = data
    dev = torch.device("cuda")
    pp = {k: v for k, v in N.cfg()["ppo"].items() if not k.startswith("_")}
    P = {"actor": {"genome": genome, "head_hidden": 128, "head_act": "GELU"},
         "critic": {"genome": genome, "head_hidden": 128, "head_act": "GELU"}, "ppo": pp}
    torch.cuda.reset_peak_memory_stats()
    X = torch.from_numpy(Z).to(dev)
    tr = PP.EnsTrainer(P, list(range(37, 37 + E)), X, rows, env, frags, N.THREADS, dev, log=lambda *_: None,
                       n_dev=rows.n_dev, compile_=compile_)
    per = tr.B * tr.H
    times = []
    for k in range(rollouts):
        t0 = time.perf_counter()
        tr.train_to((k + 1) * per)
        times.append(time.perf_counter() - t0)
    m = tr.metrics
    warm = times[1:]
    return {"kind": "ens", "genome": "small" if genome is SMALL else "default", "E": E, "compile": compile_, "decisions_per_member": per * rollouts,
            "first_rollout_s": times[0], "warm_rollout_s": warm,
            "warm_median_s": float(np.median(warm)) if warm else None,
            "collect_s": [r["collect_s"] for r in m], "update_s": [r["update_s"] for r in m],
            "member_decisions_per_s": E * per / float(np.median(warm)) if warm else None,
            "cuda_max_alloc_gb": torch.cuda.max_memory_allocated() / 2 ** 30, "micro_per_member": tr.micro,
            "mean_reward": [r["mean_reward"] for r in m], "skipped": [r["skipped"] for r in m]}


def run_base(rollouts: int, data) -> dict:
    """The existing trainer with the n155 transformer (stage-3 pilot) for one seed."""
    from ..rl import ppo_nets as PN
    from ..rl import ppo_train as T
    fold, Z, rows, env, frags = data
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    tab = PN.SignalTable(torch.from_numpy(Z).to(dev))
    P = N.P()
    tr = T.Trainer(P, 37, Path("tmp/ppo_bench_base"), tab, rows, env, frags, N.THREADS, dev, log=lambda *_: None,
                   n_dev=rows.n_dev)
    per = tr.B * tr.H
    times = []
    for k in range(rollouts):
        t0 = time.perf_counter()
        tr.train_to((k + 1) * per, {})
        times.append(time.perf_counter() - t0)
    warm = times[1:]
    return {"kind": "baseline_n155_single_seed", "E": 1, "decisions_per_member": per * rollouts,
            "first_rollout_s": times[0], "warm_rollout_s": warm, "warm_median_s": float(np.median(warm)),
            "member_decisions_per_s": per / float(np.median(warm)),
            "collect_s": [r["collect_s"] for r in tr.metrics], "update_s": [r["update_s"] for r in tr.metrics],
            "cuda_max_alloc_gb": torch.cuda.max_memory_allocated() / 2 ** 30}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ens", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--small", action="store_true", help="n155-sized genome (SMALL)")
    ap.add_argument("--out")
    a = ap.parse_args()
    data = setup()
    res = []
    if a.baseline:
        res.append(run_base(a.rollouts, data))
        print(json.dumps({k: v for k, v in res[-1].items() if k not in ("collect_s", "update_s")}), flush=True)
        torch.cuda.empty_cache()
    for E in a.ens:
        res.append(run_ens(E, a.rollouts, not a.no_compile, data, SMALL if a.small else None))
        print(json.dumps({k: v for k, v in res[-1].items() if k not in ("mean_reward", "skipped")}), flush=True)
        torch.cuda.empty_cache()
    if a.out:
        info = {"commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                         text=True).stdout.strip(),
                "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "python": platform.python_version(),
                "genome": GENOME, "ppo": N.cfg()["ppo"], "threads": N.THREADS}
        Path(a.out).write_text(json.dumps({"setup": info, "runs": res}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
