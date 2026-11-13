"""Early-stopping training of the market-only Student (protocol student_expanding_v1,
docs/student_expanding_performance_contract.md §6–§7).

    fit_es(recipe, d, tcfg, es, out_dir, signature, validate)   d = train.TrainData(Xn, rows, y) of ONE fold

After every pass the full validation block is evaluated by `validate(model) -> {"J": ..., ...}` (eval mode,
inference_mode, the training RNG saved and restored around it). Stopping: monitor validation_J, mode min; an
epoch improves when J < best - min_delta; stop when `patience` epochs in a row did not improve or at max_epochs.
best.pt = weights of the best epoch (restored at the end), last.pt = full training state (model, optimizer, record
with the stopping state, RNG) for a resume; a checkpoint of another signature (protocol / fold / data /
preprocessing / backend / recipe) is refused.

Step modes (identical loss, schedule, clipping and effective batch; the mode is part of the signature):
    sync_foreach   historical v1 step: foreach AdamW; after clipping the grad norm and the loss are copied to the
                   host every step (torch.stack(...).cpu()) and a non-finite step is skipped from Python
    sync_fused     the same host check with the fused AdamW kernel (decomposition of the measurement only)
    device_fused   fused AdamW; the non-finite flag (grad norm or loss) is computed on the device and passed as
                   found_inf: the kernel skips the update and the step counter is rolled back (exactly what not
                   calling step() does), no host synchronisation per step; diagnostics (loss sum, finite grad-norm
                   sum / max, skipped steps) accumulate on the device and are copied every LOG_EVERY steps
NaN / inf are never ignored: a skipped step is counted, and a pass whose every step was skipped raises.

Nothing here receives an Oracle, its parameters, a reference, an account or a teacher mask; `validate` is a closure
built by the driver that returns the monitor value."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from . import nets as N
from .train import (DIAG_ROWS, DIAG_SEED, HARD, LOG_EVERY, TrainData, _amp, _atomic_save, build, loss_rows, lr_at,
                    target_agreement, target_loss_rows)

STEP_MODES = ("sync_foreach", "sync_fused", "device_fused")
DEFAULT_STEP_MODE = "device_fused"


def make_optimizer(model, oc: dict, mode: str, cuda: bool):
    if mode not in STEP_MODES:
        raise ValueError(mode)
    kw = dict(lr=oc["lr"], weight_decay=oc["weight_decay"], betas=tuple(oc["betas"]), eps=oc["eps"])
    if mode == "sync_foreach" or not cuda:
        return torch.optim.AdamW(model.parameters(), **kw)
    return torch.optim.AdamW(model.parameters(), fused=True, **kw)


class Stepper:
    """One optimizer step per effective batch (micro-batches accumulate; OOM halves the micro-batch and repeats)."""

    def __init__(self, model, d: TrainData, L: int, tcfg: dict, mode: str, total: int, warm: int, mb: int,
                 opt=None, log=print):
        self.model, self.d, self.L, self.tcfg, self.mode = model, d, int(L), tcfg, mode
        self.cuda = str(d.dev).startswith("cuda")
        if mode == "device_fused" and not self.cuda:
            mode = self.mode = "sync_foreach"
        self.oc = tcfg["optimizer"]
        self.opt = opt if opt is not None else make_optimizer(model, self.oc, mode, self.cuda)
        self.total, self.warm, self.mb, self.log = total, warm, int(mb), log
        self.B = int(tcfg["batch"])
        self.acc = torch.zeros(4, device=d.dev, dtype=torch.float32)   # loss sum, finite gn sum, gn max, skipped
        self.host = [0.0, 0.0, 0.0, 0]
        self.n_acc = 0
        self.oom_events = 0

    def step(self, idx: torch.Tensor, step_no: int) -> float:
        d, model, opt = self.d, self.model, self.opt
        nb = len(idx)
        lr = lr_at(step_no, self.total, self.warm, self.oc["lr"], self.tcfg["lr_min"])
        for pg in opt.param_groups:
            pg["lr"] = lr
        while True:
            try:
                opt.zero_grad(set_to_none=True)
                lsum = torch.zeros((), device=d.dev)
                for k in range(0, nb, self.mb):
                    i = idx[k:k + self.mb]
                    with _amp(d.dev, self.tcfg):
                        o = model(d.windows(d.rows[i], self.L))
                    lv = target_loss_rows(d, o, i).sum() / nb
                    lv.backward()
                    lsum += lv.detach()
                break
            except torch.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if self.mb == 1:
                    raise
                self.mb //= 2
                self.oom_events += 1
                self.log(f"  OOM: micro-batch -> {self.mb}")
        gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), self.tcfg["clip_grad_norm"])
        if self.mode == "device_fused":
            bad = (~(torch.isfinite(gn_t) & torch.isfinite(lsum))).float()
            opt.grad_scale, opt.found_inf = None, bad
            try:
                opt.step()
            finally:
                del opt.grad_scale, opt.found_inf
            gnf = torch.where(bad > 0, torch.zeros_like(gn_t, dtype=torch.float32), gn_t.float())
            self.acc[0] += lsum.float()
            self.acc[1] += gnf
            torch.maximum(self.acc[2], gnf, out=self.acc[2])
            self.acc[3] += bad
        else:
            gn, ls = (float(v) for v in torch.stack([gn_t.float(), lsum.float()]).cpu())
            if not math.isfinite(gn) or not math.isfinite(ls):
                self.host[3] += 1
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()
            self.host[0] += ls
            self.host[1] += gn if math.isfinite(gn) else 0.0
            self.host[2] = max(self.host[2], gn if math.isfinite(gn) else 0.0)
        self.n_acc += 1
        return lr

    def flush(self) -> dict | None:
        """Diagnostics since the last flush (one device -> host copy in device_fused)."""
        if self.n_acc == 0:
            return None
        if self.mode == "device_fused":
            a = self.acc.cpu().tolist()
            self.acc.zero_()
        else:
            a = list(self.host)
            self.host = [0.0, 0.0, 0.0, 0]
        n = self.n_acc
        self.n_acc = 0
        return {"steps": n, "loss": a[0] / n, "grad_norm": a[1] / max(1, n - int(a[3])), "grad_norm_max": a[2],
                "skipped": int(round(a[3]))}


def run_pass(st: Stepper, perm_t: torch.Tensor, step0: int, e: int, curve: list, n_steps: int | None = None) -> dict:
    """One pass (or its first n_steps) in the order perm_t. Returns {'steps', 'skipped', 'loss_mean', 'lr_last'}."""
    B = st.B
    spe = math.ceil(len(perm_t) / B)
    n = spe if n_steps is None else min(spe, int(n_steps))
    step, skipped, lsum, nls, lr = step0, 0, 0.0, 0, None
    for b in range(n):
        lr = st.step(perm_t[b * B:(b + 1) * B], step)
        step += 1
        if st.n_acc == LOG_EVERY or b == n - 1:
            f = st.flush()
            f.update(step=step, epoch=e, lr=lr)
            curve.append(f)
            skipped += f["skipped"]
            lsum += f["loss"] * f["steps"]
            nls += f["steps"]
    if skipped == n:
        raise FloatingPointError(f"pass {e}: every step had a non-finite loss / gradient")
    return {"steps": n, "skipped": skipped, "loss_mean": lsum / max(1, nls), "lr_last": lr}


class EarlyStopping:
    """monitor validation_J, mode min: improve <=> value < best - min_delta; stop after `patience` epochs without
    improvement or at max_epochs. The state is a plain dict (saved in last.pt / train.json)."""

    def __init__(self, patience: int, min_delta: float, max_epochs: int, state: dict | None = None):
        if patience < 1 or max_epochs < 1 or min_delta < 0:
            raise ValueError("patience >= 1, max_epochs >= 1, min_delta >= 0")
        self.patience, self.min_delta, self.max_epochs = int(patience), float(min_delta), int(max_epochs)
        self.s = dict(state) if state else {"best": math.inf, "best_epoch": None, "wait": 0, "stopped": False,
                                            "stop_reason": None, "history": []}

    def update(self, epoch: int, value: float) -> bool:
        """Record the monitor of `epoch`; returns True when this epoch is the new best."""
        if not math.isfinite(value):
            raise FloatingPointError(f"validation monitor of epoch {epoch} is not finite")
        s = self.s
        improved = value < s["best"] - self.min_delta
        if improved:
            s["best"], s["best_epoch"], s["wait"] = float(value), int(epoch), 0
        else:
            s["wait"] += 1
        s["history"].append({"epoch": int(epoch), "value": float(value), "improved": bool(improved),
                             "wait": int(s["wait"])})
        if s["wait"] >= self.patience:
            s["stopped"], s["stop_reason"] = True, f"patience {self.patience} exhausted"
        elif epoch >= self.max_epochs:
            s["stopped"], s["stop_reason"] = True, f"max_epochs {self.max_epochs} reached"
        return improved


def _rng_get(cuda: bool):
    return torch.get_rng_state(), (torch.cuda.get_rng_state() if cuda else None)


def _rng_set(st, cuda: bool):
    torch.set_rng_state(st[0])
    if cuda and st[1] is not None:
        torch.cuda.set_rng_state(st[1])


def run_validation(model, validate, cuda: bool) -> dict:
    """validate(model) in eval mode under inference_mode; the training RNG and train mode are restored."""
    rs = _rng_get(cuda)
    was = model.training
    model.eval()
    try:
        with torch.inference_mode():
            m = validate(model)
    finally:
        model.train(was)
        _rng_set(rs, cuda)
    return m


def diag_ce(model, d: TrainData, L: int, rows: torch.Tensor, mb: int, tcfg: dict) -> dict:
    """CE / accuracy of a FIXED SUBSAMPLE of training rows in eval mode (diagnostic, not the full set). SOFT targets:
    soft CE and the agreement with argmax(q) (a diagnostic of that argmax, not a ground-truth accuracy)."""
    was = model.training
    model.eval()
    tot = torch.zeros((), device=d.dev)
    acc = torch.zeros((), device=d.dev, dtype=torch.int64)
    with torch.inference_mode():
        for k in range(0, len(rows), mb):
            i = rows[k:k + mb]
            with _amp(d.dev, tcfg):
                o = model(d.windows(d.rows[i], L))
            tot += target_loss_rows(d, o, i).sum()
            acc += target_agreement(d, o, i)
    model.train(was)
    n = len(rows)
    if d.target_kind == HARD:
        return {"subsample_rows": int(n), "ce": float(tot) / n, "errors": int(n - int(acc)), "accuracy": int(acc) / n}
    return {"subsample_rows": int(n), "soft_ce": float(tot) / n,
            "argmax_q_agreement_diagnostic": int(acc) / n, "target_kind": d.target_kind}


def _sync(cuda):
    if cuda:
        torch.cuda.synchronize()


def fit_signature(recipe: dict, signature: dict, tcfg: dict, es: dict, step_mode: str) -> dict:
    """Signature of one (config, fold) fit: the fold signature + step mode, recipe, stopping, torch, amp."""
    return dict(signature, step_mode=step_mode, recipe={k: recipe[k] for k in ("family", "L", "width")},
                early_stopping={k: es[k] for k in ("monitor", "mode", "patience", "min_delta", "max_epochs")},
                torch=torch.__version__, amp=tcfg.get("amp"))


def _norm(x):
    return json.loads(json.dumps(x, default=float))


def completed_record(out_dir: Path, sig: dict) -> dict | None:
    """The finished train.json of out_dir when its signature equals `sig`; None when there is no finished fit;
    RuntimeError when a finished fit of ANOTHER signature is there (complete=true alone is never enough)."""
    p = Path(out_dir) / "train.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    if not r.get("complete"):
        return None
    if _norm(r.get("signature")) != _norm(sig):
        raise RuntimeError(f"{p}: finished fit of another signature: refusing to reuse or overwrite it")
    return r


def fit_es(recipe: dict, d: TrainData, tcfg: dict, es: dict, out_dir: Path, signature: dict, validate,
           step_mode: str = DEFAULT_STEP_MODE, log=print, train_eval=None, progress=None) -> tuple[torch.nn.Module, dict]:
    """Train one (config, fold) from scratch with early stopping on the validation J; returns (model with the best
    weights, record). `train_eval(model) -> dict` (optional) is evaluated once on the best weights (full training J).
    `progress(rec, stopping_state)` (optional) is called after every saved epoch (status / ETA only).
    Resumes from last.pt of the same signature; a finished record is returned without training."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = d.dev
    cuda = str(dev).startswith("cuda")
    seed, L = int(tcfg["seed"]), int(recipe["L"])
    E, B = int(es["max_epochs"]), int(tcfg["batch"])
    spe = math.ceil(d.n / B)
    total = E * spe
    warm = math.ceil(float(tcfg.get("warmup_share", 0.05)) * total)
    sig = fit_signature(recipe, signature, tcfg, es, step_mode)
    model = build(recipe, d.n_feat, seed, dev)
    st = Stepper(model, d, L, tcfg, step_mode, total, warm, int(tcfg.get("microbatch_start", B)), log=log)
    rec = {"recipe": recipe, "signature": sig, "params": N.n_params(model), "steps_per_epoch": spe,
           "max_steps": total, "warmup_steps": warm, "support_rows": d.n, "n_feat": d.n_feat, "epochs_done": 0,
           "step": 0, "curve": [], "epochs": [], "skipped_steps": 0, "oom_events": 0, "microbatch": st.mb,
           "seed": seed, "step_mode": step_mode, "device": torch.cuda.get_device_name(0) if cuda else "cpu",
           "torch": torch.__version__, "cudnn": torch.backends.cudnn.version() if cuda else None,
           "stopping": None, "complete": False}
    stop = EarlyStopping(es["patience"], es["min_delta"], E)
    lastp, bestp = out_dir / "last.pt", out_dir / "best.pt"
    if lastp.exists():
        ck = torch.load(lastp, map_location=dev, weights_only=False)
        if ck["rec"].get("signature") != sig:
            raise RuntimeError(f"checkpoint {lastp} has another signature: refusing to resume")
        model.load_state_dict(ck["model"])
        st.opt.load_state_dict(ck["opt"])
        rec = ck["rec"]
        st.mb, st.oom_events = int(rec["microbatch"]), int(rec["oom_events"])
        stop = EarlyStopping(es["patience"], es["min_delta"], E, rec["stopping"])
        torch.set_rng_state(ck["rng_cpu"].cpu())
        if cuda and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"].cpu())
        log(f"  resume {recipe['id']} after epoch {rec['epochs_done']} (best {stop.s['best_epoch']}, "
            f"wait {stop.s['wait']})")
    if int(d.rows.min()) < L - 1:
        raise RuntimeError("a training window starts before the first row of the matrix")
    g = torch.Generator().manual_seed(DIAG_SEED)
    diag_rows = torch.randperm(d.n, generator=g)[:min(DIAG_ROWS, d.n)].sort().values.to(dev)
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model.train(True)
    while not stop.s["stopped"]:
        e = rec["epochs_done"] + 1
        t0 = time.perf_counter()
        perm_t = torch.as_tensor(np.random.default_rng([seed, e]).permutation(d.n), device=dev)
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        ps = run_pass(st, perm_t, rec["step"], e, rec["curve"])
        _sync(cuda)
        t1 = time.perf_counter()
        vm = run_validation(model, validate, cuda)
        dg = diag_ce(model, d, L, diag_rows, max(st.mb, 1024), tcfg)
        _sync(cuda)
        t2 = time.perf_counter()
        rec["step"] += ps["steps"]
        rec["skipped_steps"] += ps["skipped"]
        rec["oom_events"] = st.oom_events
        rec["microbatch"] = st.mb
        improved = stop.update(e, float(vm["J"]))
        if improved:
            _atomic_save({"model": model.state_dict(), "recipe": recipe, "epoch": e, "params": rec["params"],
                          "n_feat": d.n_feat, "signature": sig, "validation": vm}, bestp)
        rec["epochs_done"] = e
        rec["stopping"] = stop.s
        ep = {"epoch": e, "train_seconds": t1 - t0, "validation_seconds": t2 - t1, "samples_per_s": d.n / (t1 - t0),
              "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
              "train_loss_mean": ps["loss_mean"], "skipped_steps": ps["skipped"], "lr_last": ps["lr_last"],
              "validation": vm, "diag_subsample": dg, "improved": improved, "wait": stop.s["wait"]}
        rec["epochs"].append(ep)
        _atomic_save({"model": model.state_dict(), "opt": st.opt.state_dict(), "rec": rec,
                      "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state() if cuda else None},
                     lastp)
        ep["checkpoint_seconds"] = time.perf_counter() - t2
        ep["epoch_seconds_total"] = time.perf_counter() - t0
        if progress is not None:
            progress(rec, stop.s)
        log(f"  {recipe['id']} epoch {e}/{E}: loss {ps['loss_mean']:.5f} val J {vm['J']:.4f}"
            f"{' *' if improved else ''} best {stop.s['best']:.4f}@{stop.s['best_epoch']} wait {stop.s['wait']}/"
            f"{stop.patience} train {t1 - t0:.0f}s val {t2 - t1:.1f}s ckpt {ep['checkpoint_seconds']:.1f}s"
            + (f" VRAM {ep['peak_vram_gb']:.2f} GB" if cuda else ""))
    ck = torch.load(bestp, map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    if not rec.get("complete"):
        rec["best_epoch"], rec["best_validation"] = ck["epoch"], ck["validation"]
        if train_eval is not None:
            t0 = time.perf_counter()
            rec["train_metrics_best"] = run_validation(model, train_eval, cuda)
            rec["train_metrics_seconds"] = time.perf_counter() - t0
        rec["complete"] = True
        rec["seconds_total"] = float(sum(x.get("epoch_seconds_total", x["train_seconds"] + x["validation_seconds"])
                                       for x in rec["epochs"]))
        with open(out_dir / "train.json.tmp", "w") as f:
            json.dump(rec, f, default=float)
        os.replace(out_dir / "train.json.tmp", out_dir / "train.json")
    return model, rec
