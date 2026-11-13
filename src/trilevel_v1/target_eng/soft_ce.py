"""Soft-target 3-class cross-entropy (contract §9). PyTorch is imported lazily (CPU path of the layer stays torch-free).

    loss_t = -sum_c q[t, c] * log_softmax(logits[t])[c],   loss = mean over the eligible minutes (weight 1 each)

No class weighting, oversampling, focal loss, extra label smoothing, argmax of q, or row filtering by events /
entropy. A one-hot q gives the same loss and gradient as the existing hard CE (train.loss_rows). The model
interface is unchanged: forward(x) / predict(model, X) with three outputs FLAT, LONG, SHORT."""
from __future__ import annotations

import numpy as np


def validate_targets(q, atol: float = 1e-6) -> None:
    """(N, 3) float, finite, >= 0, rows summing to 1 (numpy or torch)."""
    a = q.detach().cpu().numpy() if hasattr(q, "detach") else np.asarray(q)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError("soft targets must have shape (N, 3) in the order FLAT, LONG, SHORT")
    if not np.issubdtype(a.dtype, np.floating):
        raise TypeError("soft targets must be floating point")
    if not np.all(np.isfinite(a)):
        raise ValueError("soft targets contain non-finite values (pending rows must not reach the loss)")
    if a.size and (a.min() < -atol or np.abs(a.sum(axis=1) - 1.0).max() > atol):
        raise ValueError("soft targets must be non-negative and sum to 1 per row")


def soft_loss_rows(logits, q):
    """Per-row soft CE in float32 (same precision handling as train.loss_rows)."""
    import torch.nn.functional as F
    return -(q.float() * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1)


def soft_loss(logits, q):
    """Mean over the given rows (every eligible minute weight 1)."""
    return soft_loss_rows(logits, q).mean()


def torch_ce_prob_targets(logits, q):
    """Reference: torch.nn.functional.cross_entropy with class-probability targets of the installed PyTorch."""
    import torch.nn.functional as F
    return F.cross_entropy(logits.float(), q.float(), reduction="none")
