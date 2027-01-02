"""Multi-task fold trainer (`E` seeds x `H` heads trained together on GPU with normalized CE loss).

Per member `e` (seed `s_e`), every optimization step minimizes the dimensionless mean normalized soft CE across
all `H` Oracle heads:
    L_e = (1 / H) * sum_{h=1..H} CE(p_{e,h}, q_h) / ce_const_train[h]
where `ce_const_train[h]` is the fold's causal constant-prior training entropy of head `h`.
Early stopping (`patience_checkpoints = 3`) monitors the causal mean normalized ES CE:
    ES_norm_ce_e = (1 / H) * sum_{h=1..H} ES_ce_{e,h} / ce_const_es[h]
while also recording per-head ES CE, per-head 60-min block SE (for `ce_1se` on every head in Rung 2), and
per-head validation CE / relative CE drop.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import ens as EN, es_select as ES, mt_model as MM, train as TR

VERSION = "nets2_mt_train-1.0"


def soft_ce_mt_np(scores: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Per-row, per-head soft CE in float64.

    `scores`: `(E, R, H, 3)`, `q`: `(1 or E, R, H, 3)` -> returns `(E, R, H)` float64.
    """
    z = scores.astype(np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
    return -(q.astype(np.float64) * logp).sum(axis=-1)


@torch.inference_mode()
def predict_mt(net: MM.MultiTaskEnsembleNet, X: torch.Tensor, rows: np.ndarray,
               batch: int | None = None) -> np.ndarray:
    """`(E, len(rows), H, 3)` float32 scores in eval mode, exact float32 arithmetic (TF32 off)."""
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
        out = np.empty((net.E, len(rows), net.n_heads, 3), np.float32)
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


def train_fold_mt(
    genome: dict,
    seeds,
    Xn: np.ndarray,
    rows: np.ndarray,
    q: np.ndarray,                       # (N_rows, H, 3) float32 soft targets
    ce_const_train: list[float],         # [H] causal training baseline CE per head
    ce_const_es: list[float],            # [H] causal ES baseline CE per head
    es_rows: np.ndarray,
    keep_rows: np.ndarray,
    rule: dict,
    steps,
    tcfg: dict,
    device: str = "cuda",
    compile_: bool = True,
    log=print,
    *,
    val_rows: np.ndarray | None = None,
    keep_scores: bool = True,
    microbatch: int | None = None,
) -> dict:
    """Train `E` members of a shared-encoder `H`-head network for one fold.

    Returns per-member & per-head histories, best checkpoints (by mean normalized ES CE), per-head 60-min
    block SEs, optional `(E, C, len(keep_rows), H, 3)` score tensor when `keep_scores=True`, and best weights.
    """
    seeds = [int(s) for s in seeds]
    if q.ndim != 3 or q.shape[2] != 3:
        raise ValueError(f"q must have shape (N, H, 3), got {q.shape}")
    H = int(q.shape[1])
    if len(ce_const_train) != H or len(ce_const_es) != H:
        raise ValueError(f"baseline CE lengths ({len(ce_const_train)}, {len(ce_const_es)}) != H={H}")

    E, B = len(seeds), int(tcfg["batch"])
    mb = B if microbatch is None else min(B, int(microbatch))
    cuda = str(device).startswith("cuda")
    if cuda:
        TR.ensure_vram_guard(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    X = torch.as_tensor(np.ascontiguousarray(Xn, dtype=np.float32), device=device)
    rows_t = torch.as_tensor(np.asarray(rows, np.int64), device=device)
    ls_eps = float(tcfg.get("label_smoothing", 0.0))
    q_tr_np = np.ascontiguousarray(q[rows], dtype=np.float32)       # (n_train, H, 3)
    if ls_eps > 0.0:
        q_tr_np = (1.0 - ls_eps) * q_tr_np + (ls_eps / 3.0)
    y = torch.as_tensor(q_tr_np, device=device)
    inv_w_tr = torch.as_tensor(
        [1.0 / max(float(v), 1e-12) for v in ce_const_train], device=device, dtype=torch.float32
    )  # (H,)
    es_base_np = np.asarray([max(float(v), 1e-12) for v in ce_const_es], dtype=np.float64)  # (H,)

    n = len(rows)
    spe = math.ceil(n / B)
    total = int(rule["max_epochs"]) * spe
    warm = math.ceil(float(tcfg["warmup_share"]) * total)
    net = MM.build_mt(genome, X.shape[1], seeds, n_heads=H, device=device)
    if int(np.asarray(rows).min()) < net.L - 1:
        raise RuntimeError("a training window starts before the first row")

    if cuda and microbatch is None:
        in_cap = 750_000_000
        while mb > 32 and (E * mb * net.L * int(X.shape[1]) * 4) > in_cap:
            mb = max(32, mb // 2)

    opt = EN.EnsAdamW(
        net.parameters(), lr=tcfg["lr"], betas=tuple(tcfg["betas"]), eps=tcfg["eps"],
        weight_decay=tcfg["weight_decay"], clip=tcfg["clip"], no_decay=[],
    )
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
    q_es = q[es_rows_a]                                             # (R_es, H, 3)
    q_val = None if val_rows_a is None else q[val_rows_a]           # (R_val, H, 3)

    keep_contiguous = bool(
        len(keep_rows_a) > 0
        and np.array_equal(keep_rows_a, np.arange(keep_rows_a[0], keep_rows_a[0] + len(keep_rows_a)))
    )
    keep_r0 = int(keep_rows_a[0]) if keep_contiguous else 0
    keep_r1 = keep_r0 + len(keep_rows_a) if keep_contiguous else 0
    es_in_keep = bool(
        keep_scores and keep_contiguous and len(es_rows_a) > 0
        and es_rows_a.min() >= keep_r0 and es_rows_a.max() < keep_r1
    )
    val_in_keep = bool(
        keep_scores and keep_contiguous and val_rows_a is not None and len(val_rows_a) > 0
        and val_rows_a.min() >= keep_r0 and val_rows_a.max() < keep_r1
    )

    best_norm_ce = np.full(E, np.inf)
    best_es_ce_by_head = np.full((E, H), np.nan)
    best_val_ce_by_head = np.full((E, H), np.nan)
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
                        out = fwd(X[g[..., None] + ar])              # (E, nb, H, 3)
                    else:
                        with amp():
                            out = fwd(X[g[..., None] + ar])
                    ce_eh = -(y[idx_t] * F.log_softmax(out.float(), dim=-1)).sum(dim=-1).mean(dim=1)  # (E, H)
                    lm = (ce_eh * inv_w_tr[None, :]).mean(dim=-1)    # (E,)
                    lm.sum().backward()
                    return lm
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
                    ce_eh = -(y[sub] * F.log_softmax(out.float(), dim=-1)).sum(dim=-1).mean(dim=1)
                    lm_sub = (ce_eh * inv_w_tr[None, :]).mean(dim=-1) * w_frac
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
                perm = (ep, torch.stack([
                    torch.as_tensor(np.random.default_rng([s, ep]).permutation(n), device=device)
                    for s in seeds
                ]))
            b = step - (ep - 1) * spe
            idx = perm[1][:, b * B:(b + 1) * B]                     # (E, nb)
            opt.lr = TR.lr_at(step, total, warm, tcfg["lr"], tcfg["lr_min"])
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
                s_keep = predict_mt(net, X, keep_rows_a)             # (E, R_keep, H, 3)
                kept.append(s_keep)
                s_es = s_keep[:, es_rows_a - keep_r0] if es_in_keep else predict_mt(net, X, es_rows_a)
                s_val = None if val_rows_a is None else (
                    s_keep[:, val_rows_a - keep_r0] if val_in_keep else predict_mt(net, X, val_rows_a)
                )
            else:
                s_es = predict_mt(net, X, es_rows_a)
                s_val = None if val_rows_a is None else predict_mt(net, X, val_rows_a)

            ce_es_mat = soft_ce_mt_np(s_es, q_es[None])              # (E, R_es, H)
            es_ce_eh = ce_es_mat.mean(axis=1)                        # (E, H)
            norm_ce = (es_ce_eh / es_base_np[None, :]).mean(axis=1)  # (E,)
            es_se_eh = [
                [float(ES.block_se(ce_es_mat[e, :, h], 60)) for h in range(H)]
                for e in range(E)
            ]
            vce_eh = None if s_val is None else soft_ce_mt_np(s_val, q_val[None]).mean(axis=1)  # (E, H)

            if not np.isfinite(norm_ce[active]).all() or not np.isfinite(es_ce_eh[active]).all():
                raise FloatingPointError(f"early-stopping normalized CE at checkpoint {label} is not finite")
            improved = active & (norm_ce < best_norm_ce)
            for e in np.flatnonzero(improved):
                best_norm_ce[e], best_ck[e], best_ci[e], bad[e] = norm_ce[e], label, ck_idx, 0
                best_es_ce_by_head[e] = es_ce_eh[e]
                if vce_eh is not None:
                    best_val_ce_by_head[e] = vce_eh[e]
                best_state[e] = {k: v.detach().clone() for k, v in EN.member_state(net, int(e)).items()}
        finally:
            if saved_P is not None:
                with torch.no_grad():
                    opt.P.copy_(saved_P)

        bad[active & ~improved] += 1
        stop_now = active & (bad >= int(rule["patience_checkpoints"]))
        h_rec = {
            "checkpoint": label,
            "epoch": ep_ck,
            "step": step,
            "early_stopping_norm_ce": norm_ce.tolist(),
            "early_stopping_ce_by_head": es_ce_eh.tolist(),          # (E, H)
            "es_ce_block_se_by_head": es_se_eh,                      # (E, H)
            "active": active.tolist(),
            "improved": improved.tolist(),
            "train_loss": (loss_acc / max(1, n_loss)).tolist(),
            "skipped_steps": skipped.tolist(),
        }
        if vce_eh is not None:
            h_rec["validation_ce_by_head"] = vce_eh.tolist()         # (E, H)
        hist.append(h_rec)
        loss_acc.zero_()
        n_loss = 0
        log(f"  checkpoint {label} (step {step}): ES normCE " + " ".join(f"{v:.5f}" for v in norm_ce)
            + f" | active {int(active.sum())}/{E}")
        active &= ~stop_now
        if not active.any():
            break

    return {
        "seeds": seeds,
        "n_heads": H,
        "steps_per_epoch": spe,
        "steps_trained": step,
        "train_seconds": time.perf_counter() - t0,
        "history": hist,
        "labels": [h["checkpoint"] for h in hist],
        "best_checkpoint": best_ck,
        "best_ci": best_ci,
        "best_norm_ce": best_norm_ce.tolist(),
        "best_es_ce_by_head": best_es_ce_by_head.tolist(),           # (E, H)
        "best_val_ce_by_head": None if val_rows_a is None else best_val_ce_by_head.tolist(),  # (E, H)
        "scores": np.stack(kept, 1) if keep_scores else None,        # (E, C, R_keep, H, 3)
        "best_state": best_state,
        "n_params": MM.n_params_mt(genome, X.shape[1], n_heads=H),
        "microbatch_used": int(mb),
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
    }
