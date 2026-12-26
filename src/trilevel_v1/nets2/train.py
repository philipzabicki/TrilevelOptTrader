"""One fold of E seeds of one genome trained at once (the stage-2 training recipe, per member).

Per member e (seed s_e) everything is what a single training with seed s_e does:
  * initial weights from torch.Generator(s_e) (nets2.ens.initialize);
  * the row order of epoch k is np.random.default_rng([s_e, k]).permutation(n), as in netsearch5.train_fold;
  * the loss of a step is the member's mean soft CE over its batch; gradient clipped by the member's own norm;
    AdamW with the shared LR schedule (warm-up, cosine over the max_epochs horizon, lr_at);
  * checkpoints at the dense epoch-1 fractions, then every epoch (meta5.checkpoint_steps); after each, the soft CE
    of the early-stopping rows; patience counted per member; a member that has stopped keeps its best checkpoint
    (its later weights are never used), training ends when every member has stopped or at max_epochs.
At every checkpoint the scores of the early-stopping rows and of the validation rows are kept per member (float32),
so the caller can replay any (checkpoint, theta) pair without storing weights; the best-CE checkpoint's weights of
every member are kept for saving. Dropout masks are drawn for the stacked tensor (see ens.py), so with dropout > 0 a
member's mask stream depends on E; everything else is per member."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import ens as EN, es_select as ES, model as M


def lr_at(step: int, total: int, warm: int, lr: float, lr_min: float) -> float:
    if step < warm:
        return lr * (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def soft_ce_np(scores: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Per-row soft CE in float64 (meta5._soft_ce)."""
    z = scores.astype(np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    return -(q.astype(np.float64) * logp).sum(axis=-1)


_VRAM_GUARD_SET: set[int] = set()


def ensure_vram_guard(device: str = "cuda", fraction: float = 0.85) -> None:
    """Cap PyTorch's CUDA allocator to physical VRAM (`fraction` of device memory) so Windows WDDM never silently
    spills allocations over PCIe into system RAM; instead PyTorch raises `OutOfMemoryError` and microbatching kicks in."""
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return
    idx = torch.device(device).index
    if idx is None:
        idx = torch.cuda.current_device()
    if idx not in _VRAM_GUARD_SET:
        torch.cuda.set_per_process_memory_fraction(float(fraction), idx)
        _VRAM_GUARD_SET.add(idx)


@torch.inference_mode()
def predict(net: M.EnsembleNet, X: torch.Tensor, rows: np.ndarray, batch: int | None = None) -> np.ndarray:
    """(E, len(rows), 3) float32 scores in eval mode, float32 arithmetic (TF32 off), as predict.predict_scores."""
    was = net.training
    net.eval()
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        L = net.L
        rows = np.asarray(rows, np.int64)
        if len(rows) and rows.min() < L - 1:
            raise ValueError("a window starts before the first row of the matrix")
        bs = max(32, min(4096 // max(1, net.E), 131072 // max(1, net.E * L))) if batch is None else int(batch)
        out = np.empty((net.E, len(rows), 3), np.float32)
        ar = torch.arange(-L + 1, 1, device=X.device)
        g_all = torch.as_tensor(rows, device=X.device)
        k = 0
        while k < len(rows):
            try:
                g = g_all[k:k + bs]
                out[:, k:k + len(g)] = net(X[g[:, None] + ar]).float().cpu().numpy()
                k += len(g)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs <= 32:
                    raise
                bs = max(32, bs // 2)
        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev
        net.train(was)


def train_fold(genome: dict, seeds, Xn: np.ndarray, rows: np.ndarray, q: np.ndarray, es_rows: np.ndarray,
               keep_rows: np.ndarray, rule: dict, steps, tcfg: dict, device: str = "cuda", compile_: bool = True,
               log=print, *, val_rows: np.ndarray | None = None, keep_scores: bool = True,
               microbatch: int | None = None) -> dict:
    """Xn: preprocessed market matrix up to the end of the validation month (float32, rows x F); rows: training
    decision rows; q: soft targets of ALL rows of Xn's support indexed by global row (q[rows], q[es_rows],
    q[val_rows] used); rule / steps: meta5.checkpoint_rule and meta5.checkpoint_steps(rule, steps_per_epoch);
    tcfg: {lr, lr_min, weight_decay, betas, eps, clip, batch, warmup_share, amp}. es_rows: rows of the early-stopping
    CE; keep_rows: rows whose scores are kept at every checkpoint (for replays when keep_scores=True).

    Upgrades (backward-compatible with original signature):
      * single-pass checkpoint prediction when `keep_scores=True` and `es_rows` / `val_rows` lie inside contiguous
        `keep_rows` (cuts checkpoint GPU eval time ~30-40%);
      * optional `val_rows` -> records per-member `val_ce` at every checkpoint and `best_val_ce` at each member's
        min-ES-CE checkpoint (for Stage-2 objective "C": multi-seed relative CE drop without hlsim replay);
      * records per-checkpoint hourly block SE (`es_ce_block_se`) for Breiman 1-SE checkpoint selection;
      * automatic OOM microbatch halving down to 32 (preserves exact effective batch size and mean-loss gradients).
    """
    seeds = [int(s) for s in seeds]
    E, B = len(seeds), int(tcfg["batch"])
    mb = B if microbatch is None else min(B, int(microbatch))
    cuda = str(device).startswith("cuda")
    if cuda:
        ensure_vram_guard(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()
    X = torch.as_tensor(np.ascontiguousarray(Xn, dtype=np.float32), device=device)
    rows_t = torch.as_tensor(np.asarray(rows, np.int64), device=device)
    ls_eps = float(tcfg.get("label_smoothing", 0.0))
    q_tr_np = np.ascontiguousarray(q[rows], dtype=np.float32)
    if ls_eps > 0.0:
        q_tr_np = (1.0 - ls_eps) * q_tr_np + (ls_eps / float(q_tr_np.shape[-1]))
    y = torch.as_tensor(q_tr_np, device=device)
    n = len(rows)
    spe = math.ceil(n / B)
    total = int(rule["max_epochs"]) * spe
    warm = math.ceil(float(tcfg["warmup_share"]) * total)
    net = M.build(genome, X.shape[1], seeds, device)
    if int(np.asarray(rows).min()) < net.L - 1:
        raise RuntimeError("a training window starts before the first row")
    # Pre-cap initial microbatch on CUDA so gathered (E, mb, W, F) input windows stay well under WDDM VRAM limit
    # without wasting 2-3 cold Triton recompilations on step-0 OOM for long windows (W=256..1024).
    if cuda and microbatch is None:
        in_cap = 750_000_000
        while mb > 32 and (E * mb * net.L * int(X.shape[1]) * 4) > in_cap:
            mb = max(32, mb // 2)
    opt = EN.EnsAdamW(net.parameters(), lr=tcfg["lr"], betas=tuple(tcfg["betas"]), eps=tcfg["eps"],
                      weight_decay=tcfg["weight_decay"], clip=tcfg["clip"],
                      no_decay=[])
    ema_decay = float(tcfg.get("ema_decay", 0.0))
    ema_P = opt.P.detach().clone() if ema_decay > 0.0 else None
    ema_t = torch.zeros(E, device=device, dtype=torch.float32) if ema_decay > 0.0 else None
    fwd = torch.compile(net, dynamic=False) if (compile_ and cuda) else net
    step_fn = torch.compile(opt.step, dynamic=False) if (compile_ and cuda) else opt.step
    ar = torch.arange(-net.L + 1, 1, device=device)
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (cuda and tcfg.get("amp") == "bf16") else None
    es_rows_a = np.asarray(es_rows, np.int64)
    keep_rows_a = np.asarray(keep_rows, np.int64)
    val_rows_a = None if val_rows is None else np.asarray(val_rows, np.int64)
    q_es = q[es_rows_a]
    q_val = None if val_rows_a is None else q[val_rows_a]

    # Check if keep_rows is a contiguous range containing es_rows (and val_rows) for single-pass eval
    keep_contiguous = bool(len(keep_rows_a) > 0 and np.array_equal(keep_rows_a, np.arange(keep_rows_a[0], keep_rows_a[0] + len(keep_rows_a))))
    keep_r0 = int(keep_rows_a[0]) if keep_contiguous else 0
    keep_r1 = keep_r0 + len(keep_rows_a) if keep_contiguous else 0
    es_in_keep = bool(keep_scores and keep_contiguous and len(es_rows_a) > 0 and es_rows_a.min() >= keep_r0 and es_rows_a.max() < keep_r1)
    val_in_keep = bool(keep_scores and keep_contiguous and val_rows_a is not None and len(val_rows_a) > 0 and val_rows_a.min() >= keep_r0 and val_rows_a.max() < keep_r1)

    best_ce = np.full(E, np.inf)
    best_val_ce = np.full(E, np.nan)
    best_ck = [None] * E
    best_ci = [-1] * E
    bad = np.zeros(E, int)
    active = np.ones(E, bool)
    best_state = [None] * E
    hist, kept = [], []
    loss_acc = torch.zeros(E, device=device)
    skipped = torch.zeros(E, device=device)
    step, perm, t0, n_loss = 0, None, time.perf_counter(), 0
    net.train(True)

    def _run_step(idx_t: torch.Tensor) -> torch.Tensor:
        nonlocal mb, fwd
        nb = int(idx_t.shape[1])
        while True:
            opt.zero_grad()
            try:
                if mb >= nb:
                    g = rows_t[idx_t]
                    if amp is None:
                        out = fwd(X[g[..., None] + ar])
                    else:
                        with amp():
                            out = fwd(X[g[..., None] + ar])
                    lm = -(y[idx_t] * F.log_softmax(out.float(), dim=-1)).sum(-1).mean(-1)
                    lm.sum().backward()
                    return lm
                # Microbatch gradient accumulation (exact mean loss over nb items)
                lm_tot = torch.zeros(E, device=device)
                for off in range(0, nb, mb):
                    sub = idx_t[:, off:off + mb]
                    w_frac = float(sub.shape[1]) / float(nb)
                    g = rows_t[sub]
                    if amp is None:
                        out = fwd(X[g[..., None] + ar])
                    else:
                        with amp():
                            out = fwd(X[g[..., None] + ar])
                    lm_sub = -(y[sub] * F.log_softmax(out.float(), dim=-1)).sum(-1).mean(-1) * w_frac
                    lm_sub.sum().backward()
                    lm_tot = lm_tot + lm_sub.detach()
                return lm_tot
            except torch.OutOfMemoryError:
                opt.zero_grad()
                torch.cuda.empty_cache()
                if mb <= 32:
                    raise
                mb = max(32, mb // 2)
                log(f"  OOM at step {step}: halving microbatch to {mb}")
                # Keep Triton compilation when halving on step 0 (before any update); drop to eager if OOM hits mid-run
                if compile_ and cuda:
                    if step == 0:
                        torch._dynamo.reset()
                        fwd = torch.compile(net, dynamic=False)
                    else:
                        fwd = net

    for ck_idx, (ep_ck, at, label) in enumerate(steps):
        while step < at:
            ep = step // spe + 1
            if perm is None or perm[0] != ep:
                perm = (ep, torch.stack([torch.as_tensor(np.random.default_rng([s, ep]).permutation(n), device=device)
                                         for s in seeds]))
            b = step - (ep - 1) * spe
            idx = perm[1][:, b * B:(b + 1) * B]                                   # (E, nb)
            opt.lr = lr_at(step, total, warm, tcfg["lr"], tcfg["lr_min"])
            lm = _run_step(idx)
            r = step_fn(lm)
            if ema_P is not None:
                with torch.no_grad():
                    ok_m = r["ok"]
                    ema_t.add_(ok_m.float())
                    d_eff = torch.minimum(
                        torch.full_like(ema_t, ema_decay),
                        (1.0 + ema_t) / (10.0 + ema_t),
                    )
                    alpha = torch.where(ok_m, 1.0 - d_eff, 0.0)[opt.mid].to(ema_P.dtype)
                    ema_P.lerp_(opt.P, alpha)
            loss_acc += torch.where(r["ok"], lm.detach(), 0.0)
            skipped += (~r["ok"]).float()
            n_loss += 1
            step += 1

        saved_P = None
        if ema_P is not None:
            with torch.no_grad():
                saved_P = opt.P.detach().clone()
                opt.P.copy_(ema_P)
        try:
            if keep_scores:
                s_keep = predict(net, X, keep_rows_a)
                kept.append(s_keep)
                s_es = s_keep[:, es_rows_a - keep_r0] if es_in_keep else predict(net, X, es_rows_a)
                s_val = None if val_rows_a is None else (s_keep[:, val_rows_a - keep_r0] if val_in_keep else predict(net, X, val_rows_a))
            else:
                s_es = predict(net, X, es_rows_a)
                s_val = None if val_rows_a is None else predict(net, X, val_rows_a)

            ce_es_mat = soft_ce_np(s_es, q_es[None])                                 # (E, len(es_rows))
            ce = ce_es_mat.mean(axis=1)                                              # (E,)
            ce_se = [ES.block_se(ce_es_mat[e], 60) for e in range(E)]
            vce = None if s_val is None else soft_ce_np(s_val, q_val[None]).mean(axis=1)
            if not np.isfinite(ce[active]).all():
                raise FloatingPointError(f"early-stopping CE at checkpoint {label} is not finite")
            improved = active & (ce < best_ce)
            for e in np.flatnonzero(improved):
                best_ce[e], best_ck[e], best_ci[e], bad[e] = ce[e], label, ck_idx, 0
                if vce is not None:
                    best_val_ce[e] = float(vce[e])
                best_state[e] = {k: v.detach().clone() for k, v in EN.member_state(net, int(e)).items()}
        finally:
            if saved_P is not None:
                with torch.no_grad():
                    opt.P.copy_(saved_P)
        bad[active & ~improved] += 1
        stop_now = active & (bad >= int(rule["patience_checkpoints"]))
        h_rec = {
            "checkpoint": label, "epoch": ep_ck, "step": step,
            "early_stopping_ce": ce.tolist(), "es_ce_block_se": ce_se,
            "active": active.tolist(), "improved": improved.tolist(),
            "train_loss": (loss_acc / max(1, n_loss)).tolist(), "skipped_steps": skipped.tolist(),
        }
        if vce is not None:
            h_rec["validation_ce"] = vce.tolist()
        hist.append(h_rec)
        loss_acc.zero_()
        n_loss = 0
        log(f"  checkpoint {label} (step {step}): ES CE " + " ".join(f"{v:.5f}" for v in ce)
            + f" | active {int(active.sum())}/{E}")
        active &= ~stop_now
        if not active.any():
            break
    out = {
        "seeds": seeds, "steps_per_epoch": spe, "steps_trained": step, "train_seconds": time.perf_counter() - t0,
        "history": hist, "labels": [h["checkpoint"] for h in hist],
        "best_checkpoint": best_ck, "best_ci": best_ci, "best_ce": best_ce.tolist(),
        "best_val_ce": None if val_rows_a is None else best_val_ce.tolist(),
        "scores": np.stack(kept, 1) if keep_scores else None,
        "best_state": best_state, "n_params": M.n_params(genome, X.shape[1]),
        "microbatch_used": int(mb),
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
    }
    return out
