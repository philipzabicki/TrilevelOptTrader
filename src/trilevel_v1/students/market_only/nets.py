"""Market-only Student networks (docs/student_market_only_contract.md §8).

    scores_t = head(encoder(X_t)),  X_t = market rows [t - L + 1 .. t]  (B, L, F)

The encoders are the unchanged implementations of students/neural/nets.py (MLP / TCN with the exact last-step
lattice / GRU with a zero state per window / 16-minute patch Transformer with a causal mask). The expanding protocol
(student_expanding_v1) adds TRANSFORMER: the same pre-LN blocks (neural.nets.TFBlock), positions, causal mask, explicit
initialisation and last-token read-out, with ONE MINUTE = ONE TOKEN (W = 16 / 32 / 64 -> 16 / 32 / 64 tokens) instead
of 16-minute patches. The head is
embedding (128) -> Linear(128, 128) -> GELU -> Dropout(0.1) -> Linear(128, 3) (FLAT, LONG, SHORT). There is no context
input: forward takes the market window only, any further argument is a TypeError."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..neural.nets import (D_Z, DROPOUT, GRU_LAYERS, MLP_BLOCKS, SIZE_TOL, SIZES, TF_HEADS, TF_LAYERS, WINDOWS,
                           GRUEncoder, MLPEncoder, PatchTransformerEncoder, TCNEncoder, TFBlock, flops_per_window,
                           tcn_blocks, tcn_receptive_field)

HEAD_HIDDEN = 128
N_CLASSES = 3
FAMILIES = ("MLP", "TCN", "GRU", "PATCH_TRANSFORMER", "TRANSFORMER")
WINDOWS = dict(WINDOWS, TRANSFORMER=(16, 32, 64))
WINDOWS_EXPANDING = {"MLP": (1,), "TCN": (16, 32, 64), "GRU": (16, 32, 64), "TRANSFORMER": (16, 32, 64)}


class TokenTransformerEncoder(nn.Module):
    """Causal Transformer over minute tokens: token_j = Linear(F, width)(x_j) + pos_j (j = 0 .. W - 1, the last token
    is minute t), TF_LAYERS separately constructed pre-LN blocks (TF_HEADS heads, causal mask: a token attends only
    itself and earlier minutes), LayerNorm, read-out of the last token -> Linear(width, D_Z). Initialisation as
    PatchTransformerEncoder._init (positions N(0, 0.02), Xavier uniform projections, zero biases)."""

    def __init__(self, n_feat: int, width: int, L: int, layers: int = TF_LAYERS):
        super().__init__()
        self.P = int(L)
        self.proj = nn.Linear(n_feat, width)
        self.pos = nn.Parameter(torch.zeros(self.P, width))
        self.blocks = nn.ModuleList([TFBlock(width) for _ in range(layers)])
        self.out_ln = nn.LayerNorm(width)
        self.out = nn.Linear(width, D_Z)
        self.register_buffer("causal", torch.triu(torch.ones(self.P, self.P, dtype=torch.bool), diagonal=1),
                             persistent=False)
        PatchTransformerEncoder._init(self)

    def forward(self, x):                      # x (B, W, F), chronological, last row = minute t
        tok = self.proj(x) + self.pos[None]
        for blk in self.blocks:
            tok = blk(tok, self.causal, None)
        return self.out(self.out_ln(tok[:, -1, :]))


def flops(family: str, L: int, width: int, n_feat: int) -> float:
    if family == "TRANSFORMER":
        return 2.0 * (L * n_feat * width + TF_LAYERS * (L * 12 * width * width + 2 * L * L * width))
    return flops_per_window(family, L, width, n_feat)
__all__ = ["MarketStudent", "PositionHead", "size_config", "n_params", "WINDOWS", "SIZES", "SIZE_TOL",
           "flops_per_window", "FAMILIES"]


class PositionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(D_Z, HEAD_HIDDEN)
        self.drop = nn.Dropout(DROPOUT)
        self.fc2 = nn.Linear(HEAD_HIDDEN, N_CLASSES)

    def forward(self, z):
        return self.fc2(self.drop(F.gelu(self.fc1(z))))


class MarketStudent(nn.Module):
    def __init__(self, family: str, L: int, width: int, n_feat: int):
        super().__init__()
        self.family, self.L, self.width, self.n_feat = family, int(L), int(width), int(n_feat)
        if family == "MLP":
            if L != 1:
                raise ValueError("MLP window is 1")
            self.enc = MLPEncoder(n_feat, width)
        elif family == "TCN":
            self.enc = TCNEncoder(n_feat, width, L)
        elif family == "GRU":
            self.enc = GRUEncoder(n_feat, width)
        elif family == "PATCH_TRANSFORMER":
            self.enc = PatchTransformerEncoder(n_feat, width, L)
        elif family == "TRANSFORMER":
            self.enc = TokenTransformerEncoder(n_feat, width, L)
        else:
            raise ValueError(family)
        self.head = PositionHead()

    def forward(self, x):
        if x.dim() != 3 or x.shape[1] != self.L or x.shape[2] != self.n_feat:
            raise ValueError(f"market window shape {tuple(x.shape)} != (B, {self.L}, {self.n_feat})")
        return self.head(self.enc(x))


def n_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


def count(family: str, L: int, width: int, n_feat: int) -> int:
    with torch.device("meta"):
        return n_params(MarketStudent(family, L, width, n_feat))


def size_config(family: str, L: int, size: str, n_feat: int) -> dict:
    """Width (multiple of 8; of 8 heads for the Transformer) with the trainable parameter count closest to the size
    target, chosen from the parameter count only; depth fixed per family."""
    tgt = SIZES[size]
    best = None
    for w in range(8, 2049, 8):
        c = count(family, L, w, n_feat)
        if best is None or abs(c - tgt) < abs(best[1] - tgt):
            best = (w, c)
        if c > 2 * tgt:
            break
    w, c = best
    return {"family": family, "L": int(L), "size": size, "width": int(w), "params": int(c), "target_params": tgt,
            "within_tolerance": abs(c / tgt - 1) <= SIZE_TOL,
            "depth": {"MLP": MLP_BLOCKS, "TCN": tcn_blocks(L) if family == "TCN" else None, "GRU": GRU_LAYERS,
                      "PATCH_TRANSFORMER": TF_LAYERS, "TRANSFORMER": TF_LAYERS}[family],
            "receptive_field": tcn_receptive_field(L) if family == "TCN" else int(L),
            "tokens": (L // 16 if family == "PATCH_TRANSFORMER" else L) if "TRANSFORMER" in family else None,
            "flops_per_window": flops(family, L, w, n_feat)}
