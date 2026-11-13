"""Training of the market-only Student (docs/student_market_only_contract.md §8).

    fit(recipe, data, tcfg, out_dir, stop_epoch)    data = TrainData(Xn, rows, y): the preprocessed market matrix,
                                                    the decision rows of the support and their labels

Plain cross-entropy over the three classes FLAT / LONG / SHORT (no mask, unit weight per minute; target_kind HARD) or
the soft-target CE of target_eng.soft_ce on (N, 3) float32 probabilities (target_kind SOFT, explicit), AdamW, linear warm-up
5 % then cosine to lr_min over the 12-pass schedule, clip 1, bf16 autocast of the forward pass on CUDA (loss in
float32), one optimizer step per effective batch of 256 windows (micro-batches accumulate; OOM halves the micro-batch
and repeats the step). One fixed RNG configuration (tcfg["seed"]); pass e uses numpy default_rng([seed, e]). After
every pass last.pt (model, optimizer, record, RNG, protocol / data signature) is written atomically; the weights of
the checkpoint passes are kept (ckpt_ep{e}.pt). A resume with a different protocol / data signature is refused.

Nothing here receives an Oracle, its parameters, an account or a teacher mask."""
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

LOG_EVERY = 50
DIAG_ROWS = 8192
DIAG_SEED = 12345


HARD = "hard_indices"                 # y: (N,) int64 class indices FLAT 0 / LONG 1 / SHORT 2 (historical path)
SOFT = "soft_probabilities"           # y: (N, 3) float32 class probabilities FLAT / LONG / SHORT (soft CE)
TARGET_KINDS = (HARD, SOFT)


class TrainData:
    """Xn: preprocessed global market matrix [rows, F] (float32); rows: decision rows of the support (global);
    y: targets of these rows. target_kind HARD (default, unchanged path): (N,) class indices, int64 on the device;
    SOFT: (N, 3) probabilities kept float32 on the device (never cast to int64, never argmax-ed before the loss)."""

    def __init__(self, Xn: np.ndarray, rows: np.ndarray, y: np.ndarray, device: str = "cuda",
                 target_kind: str = HARD):
        if target_kind not in TARGET_KINDS:
            raise ValueError(f"target_kind {target_kind!r}")
        if len(rows) != len(y):
            raise ValueError("rows / labels")
        self.dev = device
        self.target_kind = target_kind
        self.X = torch.as_tensor(np.ascontiguousarray(Xn, dtype=np.float32), device=device)
        self.rows = torch.as_tensor(np.asarray(rows, np.int64), device=device)
        if target_kind == HARD:
            if np.ndim(y) != 1:
                raise ValueError("hard targets must be (N,) class indices (soft targets need target_kind=SOFT)")
            self.y = torch.as_tensor(np.asarray(y, np.int64), device=device)
        else:
            from ...target_eng.soft_ce import validate_targets
            q = np.asarray(y)
            if q.dtype != np.float32:
                raise TypeError("soft targets must be float32 (computed / checked in float64 upstream)")
            validate_targets(q)
            self.y = torch.as_tensor(np.ascontiguousarray(q), device=device)
        self.n = int(len(rows))
        self.n_feat = int(Xn.shape[1])

    def windows(self, g: torch.Tensor, L: int) -> torch.Tensor:
        if L == 1:
            return self.X[g][:, None, :]
        ar = torch.arange(-L + 1, 1, device=self.X.device)
        return self.X[g[:, None] + ar[None, :]]


def loss_rows(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-row cross-entropy over all three classes (float32)."""
    return F.cross_entropy(logits.float(), y, reduction="none")


def target_loss_rows(d: TrainData, logits: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
    """Per-row loss of rows i of d by its explicit target kind: HARD -> loss_rows (unchanged), SOFT -> the tested
    soft CE of target_eng.soft_ce (-sum_c q_c log softmax_c, float32). A one-hot q gives the hard loss and gradient."""
    if d.target_kind == HARD:
        return loss_rows(logits, d.y[i])
    from ...target_eng.soft_ce import soft_loss_rows
    return soft_loss_rows(logits, d.y[i])


def target_agreement(d: TrainData, logits: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
    """Count of rows where argmax(logits) equals the hard class (HARD) or argmax(q) (SOFT: a diagnostic of the argmax
    of the soft target only, NOT a ground-truth accuracy)."""
    ref = d.y[i] if d.target_kind == HARD else d.y[i].argmax(dim=1)
    return (logits.float().argmax(dim=1) == ref).sum()


def lr_at(step: int, total: int, warm: int, lr: float, lr_min: float) -> float:
    if step < warm:
        return lr * (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def _atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build(recipe: dict, n_feat: int, seed: int, device: str = "cuda") -> N.MarketStudent:
    torch.manual_seed(int(seed))
    return N.MarketStudent(recipe["family"], recipe["L"], recipe["width"], n_feat).to(device)


def _amp(device: str, tcfg: dict):
    if str(device).startswith("cuda") and tcfg.get("amp") == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    import contextlib
    return contextlib.nullcontext()


def diag(model, d: TrainData, L: int, rows: torch.Tensor, mb: int, tcfg: dict) -> dict:
    """Loss / accuracy of the fixed diagnostic rows in train mode (dropout active, no gradient) and eval mode."""
    out = {}
    for mode in ("train", "eval"):
        model.train(mode == "train")
        tot, acc = 0.0, 0
        with torch.no_grad():
            for k in range(0, len(rows), mb):
                i = rows[k:k + mb]
                with _amp(d.dev, tcfg):
                    o = model(d.windows(d.rows[i], L))
                tot += float(target_loss_rows(d, o, i).sum())
                acc += int(target_agreement(d, o, i))
        if d.target_kind == HARD:
            out[f"loss_{mode}"] = tot / len(rows)
            out[f"accuracy_{mode}"] = acc / len(rows)
        else:
            out[f"soft_ce_{mode}"] = tot / len(rows)
            out[f"argmax_q_agreement_diagnostic_{mode}"] = acc / len(rows)
    model.train(True)
    return out


def fit(recipe: dict, d: TrainData, tcfg: dict, out_dir: Path, stop_epoch: int, signature: dict,
        log=print) -> dict:
    """Train one Student to pass `stop_epoch` (the schedule is always the tcfg['epochs']-pass schedule), resuming
    from last.pt. `signature` identifies the protocol version and the training inputs (hashes); a checkpoint of
    another signature is refused. Returns the training record (also written to train.json)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = d.dev
    cuda = str(dev).startswith("cuda")
    seed, L = int(tcfg["seed"]), int(recipe["L"])
    E, B = int(tcfg["epochs"]), int(tcfg["batch"])
    ckpts = [e for e in tcfg["checkpoints"] if e <= stop_epoch]
    spe = math.ceil(d.n / B)
    total = E * spe
    warm = math.ceil(0.05 * total)
    oc = tcfg["optimizer"]
    model = build(recipe, d.n_feat, seed, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=oc["lr"], weight_decay=oc["weight_decay"],
                            betas=tuple(oc["betas"]), eps=oc["eps"])
    rec = {"recipe": recipe, "signature": signature, "params": N.n_params(model), "steps_per_epoch": spe,
           "total_steps_planned": total, "warmup_steps": warm, "support_rows": d.n, "n_feat": d.n_feat,
           "epochs_done": 0, "step": 0, "curve": [], "epochs": [], "skipped_steps": 0, "oom_events": 0,
           "microbatch": int(tcfg.get("microbatch_start", B)), "diag": {}, "seed": seed,
           "device": torch.cuda.get_device_name(0) if cuda else "cpu", "torch": torch.__version__,
           "cudnn": torch.backends.cudnn.version() if cuda else None}
    lastp = out_dir / "last.pt"
    if lastp.exists():
        ck = torch.load(lastp, map_location=dev, weights_only=False)
        if ck["rec"].get("signature") != signature:
            raise RuntimeError(f"checkpoint {lastp} has another protocol / data signature: refusing to resume")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        rec = ck["rec"]
        torch.set_rng_state(ck["rng_cpu"].cpu())
        if cuda and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        log(f"  resume {recipe['id']} from pass {rec['epochs_done']} step {rec['step']}")
    if int(d.rows.min()) < L - 1:
        raise RuntimeError("a training window starts before the first row of the matrix")
    g = torch.Generator().manual_seed(DIAG_SEED)
    diag_rows = torch.randperm(d.n, generator=g)[:min(DIAG_ROWS, d.n)].sort().values.to(dev)
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model.train(True)
    mb = int(rec["microbatch"])
    while rec["epochs_done"] < stop_epoch:
        e = rec["epochs_done"] + 1
        perm = np.random.default_rng([seed, e]).permutation(d.n)
        perm_t = torch.as_tensor(perm, device=dev)
        t_ep = time.perf_counter()
        if cuda:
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
                        with _amp(dev, tcfg):
                            o = model(d.windows(d.rows[i], L))
                        lv = target_loss_rows(d, o, i).sum() / nb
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
            gn, ls = (float(v) for v in torch.stack([gn_t.float(), lsum.float()]).cpu())
            if not math.isfinite(gn) or not math.isfinite(ls):
                rec["skipped_steps"] += 1
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()
            rec["step"] += 1
            acc_l += ls
            acc_g += gn if math.isfinite(gn) else 0.0
            acc_gmax = max(acc_gmax, gn if math.isfinite(gn) else 0.0)
            acc_n += 1
            if acc_n == LOG_EVERY or b == spe - 1:
                rec["curve"].append({"step": rec["step"], "epoch": e, "loss": acc_l / acc_n, "grad_norm": acc_g / acc_n,
                                     "grad_norm_max": acc_gmax, "lr": lr})
                acc_l, acc_g, acc_gmax, acc_n = 0.0, 0.0, 0.0, 0
        if cuda:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t_ep
        ep = {"epoch": e, "seconds": dt, "samples_per_s": d.n / dt,
              "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
              "mean_loss": float(np.mean([c["loss"] for c in rec["curve"] if c["epoch"] == e])), "microbatch": mb}
        rec["epochs"].append(ep)
        rec["epochs_done"] = e
        if e in ckpts:
            rec["diag"][str(e)] = diag(model, d, L, diag_rows, mb, tcfg)
            _atomic_save({"model": model.state_dict(), "recipe": recipe, "epoch": e, "params": rec["params"],
                          "n_feat": d.n_feat, "signature": signature}, out_dir / f"ckpt_ep{e}.pt")
        _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "rec": rec,
                      "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state() if cuda else None},
                     lastp)
        dg = rec["diag"].get(str(e))
        log(f"  {recipe['id']} pass {e}/{stop_epoch}: loss {ep['mean_loss']:.5f} {dt:.0f}s {ep['samples_per_s']:.0f}/s"
            + (f" VRAM {ep['peak_vram_gb']:.2f} GB" if cuda else "")
            + (f" diag loss train/eval {dg['loss_train']:.4f}/{dg['loss_eval']:.4f} acc {dg['accuracy_eval']:.4f}"
               if dg and d.target_kind == HARD else ""))
    rec["complete"] = True
    rec["seconds_total"] = float(sum(x["seconds"] for x in rec["epochs"]))
    with open(out_dir / "train.json.tmp", "w") as f:
        json.dump(rec, f)
    os.replace(out_dir / "train.json.tmp", out_dir / "train.json")
    return rec


def load_ckpt(path: Path, device: str = "cuda", signature: dict | None = None) -> N.MarketStudent:
    ck = torch.load(path, map_location=device, weights_only=False)
    if signature is not None and ck.get("signature") != signature:
        raise RuntimeError(f"checkpoint {path}: protocol / data signature differs")
    r = ck["recipe"]
    m = N.MarketStudent(r["family"], r["L"], r["width"], ck["n_feat"]).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m
