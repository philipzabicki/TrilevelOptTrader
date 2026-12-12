"""Training-step throughput of the ensemble networks on the GPU (synthetic market matrix of the stage-2 size).

    python -m trilevel_v1.nets2.bench [--out reports/nets2_bench.json]

One step = window gather (E, B, W, F) from a device matrix, bf16 autocast forward, per-member mean soft-free CE,
backward, EnsAdamW with per-member clipping. Timed with CUDA synchronisation after warm-up; 3 repeats of 40 steps,
median and spread reported. Baseline: the stage-2 GRU of netsearch_nets (cuDNN, one network, fused AdamW)."""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import ens as EN, model as M

ROWS, NF, W, B, D = 200_000, 211, 32, 512, 128
MIXERS = {
    "attn": {"type": "attn", "heads": 4, "causal": False},
    "mamba2": {"type": "mamba2", "expand": 2, "headdim": 32, "d_state": 32},
    "lru": {"type": "lru", "state": 64, "r_min": 0.5, "max_phase": 2 * math.pi},
    "mlstm": {"type": "mlstm", "heads": 4},
    "slstm": {"type": "slstm", "heads": 4},
    "gru": {"type": "gru"},
    "conv": {"type": "conv", "kernel": 4, "dilation": 1},
    "tsmixer": {"type": "tsmixer", "act": "GELU"},
}


def genome(mix: dict, blocks: int = 2) -> dict:
    return {"window": W, "stem": {"kind": "minute", "pos": "none"}, "d": D, "norm": "rms",
            "blocks": [{"mixers": [mix], "ffn": {"kind": "swiglu", "mult": 2.0}} for _ in range(blocks)],
            "readout": "last", "dropout": {"res": 0.0, "attn": 0.0, "head": 0.0}, "head_act": "GELU"}


def timed(step, n=40, reps=3):
    for _ in range(10):
        step()
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for _ in range(n):
            step()
        torch.cuda.synchronize()
        out.append((time.perf_counter() - t0) / n)
    return out


def bench_ens(X, gm, E, compile_=False):
    net = M.build(gm, NF, list(range(37, 37 + E)), "cuda")
    opt = EN.EnsAdamW(net.parameters(), lr=1e-4, weight_decay=1e-4, clip=1.0)
    fwd = torch.compile(net, dynamic=False) if compile_ else net
    if compile_:
        opt.step = torch.compile(opt.step, dynamic=False)
    ar = torch.arange(-W + 1, 1, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(0)

    def step():
        idx = torch.randint(W, ROWS, (E, B), device="cuda", generator=gen)
        y = torch.randint(0, 3, (E, B), device="cuda", generator=gen)
        x = X[idx[..., None] + ar]
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = fwd(x)
        lm = F.cross_entropy(out.float().reshape(-1, 3), y.reshape(-1), reduction="none").view(E, B).mean(1)
        lm.sum().backward()
        opt.step(lm)
    torch.cuda.reset_peak_memory_stats()
    t = timed(step)
    return t, torch.cuda.max_memory_allocated() / 2 ** 30


def bench_baseline(X):
    from ..extopt import netsearch_nets as NN
    a = {"family": "GRU", "window": W, "width": D, "layers": 2, "dropout_between": 0.0, "dropout_out": 0.0,
         "head_act": "GELU", "head_dropout": 0.0}
    net = NN.build(a, NF, 37, "cuda")
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=1e-4, fused=True)
    ar = torch.arange(-W + 1, 1, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(0)

    def step():
        idx = torch.randint(W, ROWS, (B,), device="cuda", generator=gen)
        y = torch.randint(0, 3, (B,), device="cuda", generator=gen)
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(X[idx[:, None] + ar])
        F.cross_entropy(out.float(), y).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    torch.cuda.reset_peak_memory_stats()
    t = timed(step)
    return t, torch.cuda.max_memory_allocated() / 2 ** 30


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/nets2_bench.json")
    ap.add_argument("--ens", default="1,4,8")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--mixers", default=",".join(MIXERS))
    a = ap.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    X = torch.randn(ROWS, NF, device="cuda")
    res = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "python": platform.python_version(),
           "shape": {"rows": ROWS, "features": NF, "window": W, "batch_per_member": B, "d": D, "blocks": 2,
                     "ffn": "swiglu x2", "amp": "bf16"}, "rows": []}
    t, mem = bench_baseline(X)
    res["baseline_gru_cudnn"] = {"ms_step_median": 1e3 * statistics.median(t), "ms_spread": [1e3 * min(t),
                                 1e3 * max(t)], "peak_gb": mem}
    print(f"baseline GRU cuDNN (1 net): {1e3 * statistics.median(t):.2f} ms/step, {mem:.2f} GB", flush=True)
    res["compile"] = bool(a.compile)
    for name in a.mixers.split(","):
        gm = genome(MIXERS[name])
        for E in [int(v) for v in a.ens.split(",")]:
            try:
                torch._dynamo.reset()
                t0 = time.perf_counter()
                t, mem = bench_ens(X, gm, E, a.compile)
                warm = time.perf_counter() - t0
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                res["rows"].append({"mixer": name, "E": E, "oom": True})
                print(f"{name:8s} E={E}: OOM", flush=True)
                continue
            med = statistics.median(t)
            r = {"mixer": name, "E": E, "params_per_member": M.n_params(gm, NF), "ms_step_median": 1e3 * med,
                 "ms_spread": [1e3 * min(t), 1e3 * max(t)], "ms_per_member_step": 1e3 * med / E, "peak_gb": mem,
                 "setup_and_timing_s": warm}
            res["rows"].append(r)
            print(f"{name:8s} E={E}: {r['ms_step_median']:7.2f} ms/step  {r['ms_per_member_step']:6.2f} ms/member-step"
                  f"  {mem:5.2f} GB  ({r['params_per_member']} params)", flush=True)
            torch.cuda.empty_cache()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
