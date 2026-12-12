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

from . import ens as EN, model as M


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


@torch.inference_mode()
def predict(net: M.EnsembleNet, X: torch.Tensor, rows: np.ndarray, batch: int = 4096) -> np.ndarray:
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
        out = np.empty((net.E, len(rows), 3), np.float32)
        ar = torch.arange(-L + 1, 1, device=X.device)
        g_all = torch.as_tensor(rows, device=X.device)
        for k in range(0, len(rows), batch):
            g = g_all[k:k + batch]
            out[:, k:k + len(g)] = net(X[g[:, None] + ar]).float().cpu().numpy()
        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev
        net.train(was)


def train_fold(genome: dict, seeds, Xn: np.ndarray, rows: np.ndarray, q: np.ndarray, es_rows: np.ndarray,
               keep_rows: np.ndarray, rule: dict, steps, tcfg: dict, device: str = "cuda", compile_: bool = True,
               log=print) -> dict:
    """Xn: preprocessed market matrix up to the end of the validation month (float32, rows x F); rows: training
    decision rows; q: soft targets of ALL rows of Xn's support indexed by global row (q[rows], q[es_rows] used);
    rule / steps: meta5.checkpoint_rule and meta5.checkpoint_steps(rule, steps_per_epoch); tcfg: {lr, lr_min,
    weight_decay, betas, eps, clip, batch, warmup_share, amp}. es_rows: rows of the early-stopping CE; keep_rows: rows
    whose scores are kept at every checkpoint (for the replays). Returns per-member checkpoint history, the kept scores
    (E, checkpoints, len(keep_rows), 3) and every member's best-CE weights."""
    seeds = [int(s) for s in seeds]
    E, B = len(seeds), int(tcfg["batch"])
    cuda = str(device).startswith("cuda")
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    X = torch.as_tensor(np.ascontiguousarray(Xn, dtype=np.float32), device=device)
    rows_t = torch.as_tensor(np.asarray(rows, np.int64), device=device)
    y = torch.as_tensor(np.ascontiguousarray(q[rows], dtype=np.float32), device=device)
    n = len(rows)
    spe = math.ceil(n / B)
    total = int(rule["max_epochs"]) * spe
    warm = math.ceil(float(tcfg["warmup_share"]) * total)
    net = M.build(genome, X.shape[1], seeds, device)
    if int(np.asarray(rows).min()) < net.L - 1:
        raise RuntimeError("a training window starts before the first row")
    opt = EN.EnsAdamW(net.parameters(), lr=tcfg["lr"], betas=tuple(tcfg["betas"]), eps=tcfg["eps"],
                      weight_decay=tcfg["weight_decay"], clip=tcfg["clip"],
                      no_decay=[])
    fwd = torch.compile(net, dynamic=False) if (compile_ and cuda) else net
    step_fn = torch.compile(opt.step, dynamic=False) if (compile_ and cuda) else opt.step
    ar = torch.arange(-net.L + 1, 1, device=device)
    amp = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (cuda and tcfg.get("amp") == "bf16") else None
    q_es = q[es_rows]
    best_ce = np.full(E, np.inf)
    best_ck = [None] * E
    bad = np.zeros(E, int)
    active = np.ones(E, bool)
    best_state = [None] * E
    hist, kept = [], []
    loss_acc = torch.zeros(E, device=device)
    skipped = torch.zeros(E, device=device)
    step, perm, t0, n_loss = 0, None, time.perf_counter(), 0
    net.train(True)
    for ep_ck, at, label in steps:
        while step < at:
            ep = step // spe + 1
            if perm is None or perm[0] != ep:
                perm = (ep, torch.stack([torch.as_tensor(np.random.default_rng([s, ep]).permutation(n), device=device)
                                         for s in seeds]))
            b = step - (ep - 1) * spe
            idx = perm[1][:, b * B:(b + 1) * B]                                   # (E, nb)
            g = rows_t[idx]
            opt.lr = lr_at(step, total, warm, tcfg["lr"], tcfg["lr_min"])
            opt.zero_grad()
            if amp is None:
                out = fwd(X[g[..., None] + ar])
            else:
                with amp():
                    out = fwd(X[g[..., None] + ar])
            lm = -(y[idx] * F.log_softmax(out.float(), dim=-1)).sum(-1).mean(-1)   # (E,) soft CE per member
            lm.sum().backward()
            r = step_fn(lm)
            loss_acc += torch.where(r["ok"], lm.detach(), 0.0)
            skipped += (~r["ok"]).float()
            n_loss += 1
            step += 1
        s_es = predict(net, X, es_rows)
        kept.append(predict(net, X, keep_rows))
        ce = soft_ce_np(s_es, q_es[None]).mean(axis=1)                           # (E,)
        if not np.isfinite(ce[active]).all():
            raise FloatingPointError(f"early-stopping CE at checkpoint {label} is not finite")
        improved = active & (ce < best_ce)
        for e in np.flatnonzero(improved):
            best_ce[e], best_ck[e], bad[e] = ce[e], label, 0
            best_state[e] = {k: v.detach().clone() for k, v in EN.member_state(net, int(e)).items()}
        bad[active & ~improved] += 1
        stop_now = active & (bad >= int(rule["patience_checkpoints"]))
        hist.append({"checkpoint": label, "epoch": ep_ck, "step": step, "early_stopping_ce": ce.tolist(),
                     "active": active.tolist(), "improved": improved.tolist(),
                     "train_loss": (loss_acc / max(1, n_loss)).tolist(), "skipped_steps": skipped.tolist()})
        loss_acc.zero_()
        n_loss = 0
        log(f"  checkpoint {label} (step {step}): ES CE " + " ".join(f"{v:.5f}" for v in ce)
            + f" | active {int(active.sum())}/{E}")
        active &= ~stop_now
        if not active.any():
            break
    return {"seeds": seeds, "steps_per_epoch": spe, "steps_trained": step, "train_seconds": time.perf_counter() - t0,
            "history": hist, "labels": [h["checkpoint"] for h in hist], "best_checkpoint": best_ck,
            "best_ce": best_ce.tolist(), "scores": np.stack(kept, 1),
            "best_state": best_state, "n_params": M.n_params(genome, X.shape[1]),
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None}
