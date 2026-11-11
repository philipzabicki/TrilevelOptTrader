"""Training and encoding of the neural Students (docs/neural_students_contract.md §5, §7).

The preprocessed global feature matrix lives on the GPU once (float32, ~0.2 GB); a batch of windows is gathered as
X[g - L + 1 .. g] by index arithmetic (no N x L x F tensor is ever materialised for a period). Losses (float32):
  T1  masked cross-entropy over the reachable sides
  T2  mean over minutes of the mean squared error over the legal alternatives of A / s (KEEP = 0, not learned)
  T3  KL(p_oracle || softmax over the legal logits)
AdamW, linear warm-up 5 % then cosine to lr_min over 12 passes, clip 1, bf16 autocast forward, one optimizer step per
effective batch of 256 minutes (micro-batches accumulate; OOM halves the micro-batch and repeats the step). After every
pass `last.pt` (model, optimizer, step, pass, RNG, curves) is written atomically; at the checkpoint passes the model
weights are kept (`ckpt_ep{e}.pt`)."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import nets as N

TARGETS = ("T1_POSITION", "T2_ADVANTAGE", "T3_SOFT_PREFERENCE")
LOG_EVERY = 50
DIAG_ROWS = 8192
DIAG_SEED = 12345


class GpuData:
    """Training arrays on the device. Xn: preprocessed global features [rows, F]."""

    def __init__(self, Xn: np.ndarray, ts: dict, s: float, device="cuda"):
        self.dev = device
        self.X = torch.as_tensor(Xn, device=device)
        self.grow = torch.as_tensor(ts["grow"], dtype=torch.long, device=device)
        self.ctx = torch.as_tensor(ts["ctx"], dtype=torch.float32, device=device)
        self.y1 = torch.as_tensor(ts["y1"], dtype=torch.long, device=device)
        self.reach = torch.as_tensor(ts["reach"], dtype=torch.bool, device=device)
        self.legal = torch.as_tensor(ts["legal"], dtype=torch.bool, device=device)
        A = np.where(ts["legal"], ts["A"], 0.0) / s
        self.A = torch.as_tensor(A, dtype=torch.float32, device=device)
        self.p3 = torch.as_tensor(ts["p3"], dtype=torch.float32, device=device)
        self.n = int(len(ts["grow"]))
        self.s = float(s)

    def windows(self, g: torch.Tensor, L: int) -> torch.Tensor:
        if L == 1:
            return self.X[g][:, None, :]
        ar = torch.arange(-L + 1, 1, device=self.dev)
        return self.X[g[:, None] + ar[None, :]]


def loss_fn(target: str, out: torch.Tensor, d: GpuData, i: torch.Tensor) -> torch.Tensor:
    """Per-row loss (float32) of the batch rows i."""
    out = out.float()
    if target == "T1_POSITION":
        z = out.masked_fill(~d.reach[i], float("-inf"))
        return torch.logsumexp(z, dim=1) - z.gather(1, d.y1[i][:, None])[:, 0]
    if target == "T2_ADVANTAGE":
        m = d.legal[i][:, 1:].float()
        se = (out - d.A[i][:, 1:]).pow(2) * m
        return se.sum(dim=1) / m.sum(dim=1)
    lg = d.legal[i]
    z = out.masked_fill(~lg, float("-inf"))
    logq = z - torch.logsumexp(z, dim=1, keepdim=True)
    p = d.p3[i]
    pos = p > 0
    logp = torch.where(pos, torch.log(torch.where(pos, p, torch.ones_like(p))), torch.zeros_like(p))
    return torch.where(pos, p * (logp - torch.where(pos, logq, torch.zeros_like(logq))), torch.zeros_like(p)).sum(1)


def lr_at(step: int, total: int, warm: int, lr: float, lr_min: float) -> float:
    if step < warm:
        return lr * (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build_model(spec: dict, n_feat: int, seed: int, device="cuda") -> N.Student:
    torch.manual_seed(int(seed))
    return N.Student(spec["family"], spec["L"], spec["width"], n_feat, spec["target"]).to(device)


def diag(model, target, d: GpuData, L: int, rows: torch.Tensor, mb: int) -> dict:
    """Loss of the fixed diagnostic rows in train mode (dropout active, no gradient) and in eval mode, and the
    agreement of the eval-mode decision with the teacher on the teacher's own state."""
    out = {}
    for mode in ("train", "eval"):
        model.train(mode == "train")
        tot, agree = 0.0, 0
        with torch.no_grad():
            for k in range(0, len(rows), mb):
                i = rows[k:k + mb]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(d.windows(d.grow[i], L), d.ctx[i])
                tot += float(loss_fn(target, o, d, i).sum())
                if mode == "eval":
                    agree += int((_teacher_state_action(target, o.float(), d, i) == _teacher_action(d, i)).sum())
        out[f"loss_{mode}"] = tot / len(rows)
        if mode == "eval":
            out["teacher_state_action_agreement"] = agree / len(rows)
    model.train(True)
    return out


def _teacher_action(d: GpuData, i):
    """Teacher decision at its own state: the side class of T1 (as action) / argmax A (KEEP first on ties)."""
    A = torch.where(d.legal[i], d.A[i], torch.full_like(d.A[i], float("-inf")))
    return A.argmax(dim=1)


def _teacher_state_action(target, o, d: GpuData, i):
    if target == "T1_POSITION":
        # map the chosen side to the action from the teacher state (own side = KEEP)
        z = o.masked_fill(~d.reach[i], float("-inf"))
        c = z.argmax(dim=1)
        cur = torch.where(d.ctx[i][:, 0] > 0, 1, torch.where(d.ctx[i][:, 1] > 0, 2, 0))
        act = torch.where(c == cur, 0, c + 1)
        return act
    if target == "T2_ADVANTAGE":
        v = torch.cat([torch.zeros_like(o[:, :1]), o], dim=1).masked_fill(~d.legal[i], float("-inf"))
        return v.argmax(dim=1)
    return o.masked_fill(~d.legal[i], float("-inf")).argmax(dim=1)


def fit(spec: dict, d: GpuData, n_feat: int, tcfg: dict, out_dir: Path, stop_epoch: int, log=print) -> dict:
    """Train one Student to pass `stop_epoch` (<= tcfg epochs; the schedule is always the 12-pass schedule),
    resuming from last.pt. Returns the training record (also written to train.json)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = d.dev
    seed, L, target = int(spec["seed"]), int(spec["L"]), spec["target"]
    E, B = int(tcfg["epochs"]), int(tcfg["batch"])
    ckpts = [e for e in tcfg["checkpoints"] if e <= stop_epoch]
    spe = math.ceil(d.n / B)
    total = E * spe
    warm = math.ceil(0.05 * total)
    oc = tcfg["optimizer"]
    model = build_model(spec, n_feat, seed, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=oc["lr"], weight_decay=oc["weight_decay"],
                            betas=tuple(oc["betas"]), eps=oc["eps"])
    rec = {"spec": spec, "params": N.n_params(model), "steps_per_epoch": spe, "total_steps_planned": total,
           "warmup_steps": warm, "support_rows": d.n, "epochs_done": 0, "step": 0, "curve": [], "epochs": [],
           "skipped_steps": 0, "oom_events": 0, "microbatch": spec.get("microbatch", B), "diag": {},
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cudnn": torch.backends.cudnn.version()}
    lastp = out_dir / "last.pt"
    if lastp.exists():
        ck = torch.load(lastp, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        rec = ck["rec"]
        torch.set_rng_state(ck["rng_cpu"].cpu())
        torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        log(f"  resume {spec['id']} from pass {rec['epochs_done']} step {rec['step']}")
    if int(d.grow.min()) < L - 1:
        raise RuntimeError("a training window starts before the first row of the grid")
    g = torch.Generator().manual_seed(DIAG_SEED)
    diag_rows = torch.randperm(d.n, generator=g)[:min(DIAG_ROWS, d.n)].sort().values.to(dev)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model.train(True)
    mb = int(rec["microbatch"])
    while rec["epochs_done"] < stop_epoch:
        e = rec["epochs_done"] + 1
        perm = np.random.default_rng([seed, e]).permutation(d.n)
        perm_t = torch.as_tensor(perm, device=dev)
        t_ep = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        acc_l, acc_g, acc_gmax, acc_n = 0.0, 0.0, 0.0, 0
        for b in range(spe):
            idx = perm_t[b * B:(b + 1) * B]
            nb = len(idx)
            lr = lr_at(rec["step"], total, warm, oc["lr"], tcfg["lr_min"])
            for pg in opt.param_groups:
                pg["lr"] = lr
            while True:
                try:
                    opt.zero_grad(set_to_none=True)
                    lsum = torch.zeros((), device=dev)
                    for k in range(0, nb, mb):
                        i = idx[k:k + mb]
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            o = model(d.windows(d.grow[i], L), d.ctx[i])
                        lv = loss_fn(target, o, d, i).sum() / nb
                        lv.backward()
                        lsum += lv.detach()
                    break
                except torch.OutOfMemoryError:
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    if mb == 1:
                        raise
                    mb //= 2
                    rec["microbatch"] = mb
                    rec["oom_events"] += 1
                    log(f"  OOM: micro-batch -> {mb}")
            gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["clip_grad_norm"])
            gn, lsum = (float(v) for v in torch.stack([gn_t.float(), lsum.float()]).cpu())
            if not math.isfinite(gn) or not math.isfinite(lsum):
                rec["skipped_steps"] += 1
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()
            rec["step"] += 1
            acc_l += lsum
            acc_g += gn if math.isfinite(gn) else 0.0
            acc_gmax = max(acc_gmax, gn if math.isfinite(gn) else 0.0)
            acc_n += 1
            if acc_n == LOG_EVERY or b == spe - 1:
                rec["curve"].append({"step": rec["step"], "epoch": e, "loss": acc_l / acc_n, "grad_norm": acc_g / acc_n,
                                     "grad_norm_max": acc_gmax, "lr": lr})
                acc_l, acc_g, acc_gmax, acc_n = 0.0, 0.0, 0.0, 0
        torch.cuda.synchronize()
        dt = time.perf_counter() - t_ep
        ep = {"epoch": e, "seconds": dt, "samples_per_s": d.n / dt, "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
              "mean_loss": float(np.mean([c["loss"] for c in rec["curve"] if c["epoch"] == e])),
              "microbatch": mb}
        rec["epochs"].append(ep)
        rec["epochs_done"] = e
        if e in ckpts:
            rec["diag"][str(e)] = diag(model, target, d, L, diag_rows, mb)
            _atomic_save({"model": model.state_dict(), "spec": spec, "epoch": e, "params": rec["params"]},
                         out_dir / f"ckpt_ep{e}.pt")
        _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "rec": rec,
                      "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, lastp)
        log(f"  {spec['id']} pass {e}/{stop_epoch}: loss {ep['mean_loss']:.5f} {dt:.0f}s "
            f"{ep['samples_per_s']:.0f}/s VRAM {ep['peak_vram_gb']:.2f} GB"
            + (f" diag train/eval {rec['diag'][str(e)]['loss_train']:.4f}/{rec['diag'][str(e)]['loss_eval']:.4f}"
               if str(e) in rec["diag"] else ""))
    rec["complete"] = True
    rec["seconds_total"] = float(sum(x["seconds"] for x in rec["epochs"]))
    with open(out_dir / "train.json.tmp", "w") as f:
        json.dump(rec, f)
    os.replace(out_dir / "train.json.tmp", out_dir / "train.json")
    return rec


def load_ckpt(path: Path, n_feat: int, device="cuda") -> N.Student:
    ck = torch.load(path, map_location=device, weights_only=False)
    sp = ck["spec"]
    m = N.Student(sp["family"], sp["L"], sp["width"], n_feat, sp["target"]).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


@torch.inference_mode()
def encode(model: N.Student, X: torch.Tensor, grows: np.ndarray, L: int, batch: int = 2048) -> np.ndarray:
    """Market embeddings z of the global rows `grows` in eval mode, float32 without TF32 (explicit windows,
    exactly L rows each; nothing outside the window is visible)."""
    model.eval()
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        out = np.empty((len(grows), N.D_Z), np.float32)
        ar = torch.arange(-L + 1, 1, device=X.device)
        g_all = torch.as_tensor(grows, dtype=torch.long, device=X.device)
        bs = batch
        k = 0
        while k < len(grows):
            g = g_all[k:k + bs]
            try:
                xb = X[g][:, None, :] if L == 1 else X[g[:, None] + ar[None, :]]
                out[k:k + len(g)] = model.encode(xb).float().cpu().numpy()
                k += len(g)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev
