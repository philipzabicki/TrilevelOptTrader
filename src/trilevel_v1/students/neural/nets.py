"""Neural Student architectures of the f4_h120 campaign (docs/neural_students_contract.md §5).

Every model is   z_t = encoder(X_t),  X_t = market rows [t - L + 1 .. t]  (B, L, F)
                 scores_t = head(concat(z_t, context_t))
The encoder sees market features only; the account context (8 columns, students/neural/data.py CTX_NAMES) enters the
small decision head, so market embeddings can be computed once per period and the head runs sequentially on the
Student's own account (neural/exec.py). The head is the same construction for every family:
Linear(D_Z + N_CTX, HEAD_HIDDEN) -> GELU (exact erf) -> Dropout -> Linear(HEAD_HIDDEN, n_out).

Families (widths are chosen constructively from the parameter count only, `size_config`):
  MLP                L = 1: input projection, residual pre-LN blocks x + W2 GELU(W1 LN(x)) (expansion 2), LN, z
  TCN                L in {64, 256, 1024}: 1x1 input conv, residual blocks of two causal dilated convs (kernel 3,
                     left padding only, dilations 1, 2, 4, ...; receptive field >= L), LayerNorm over the channels
                     of each time step (never over the time axis), read-out of the last step
  GRU                L in {64, 256, 1024}: 2-layer GRU, zero initial state for every window (no state across
                     windows), read-out of the final hidden state
  PATCH_TRANSFORMER  L in {64, 256, 1024}: non-overlapping 16-minute patches (the last patch ends at t), shared
                     linear patch projection, learned positions, separately constructed and explicitly initialised
                     pre-LN encoder blocks with a causal mask (and an optional key padding mask), read-out of the
                     last token
Dropout 0.1 inside residual branches / between GRU layers / attention and feed-forward, and in the head."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

D_Z = 128
HEAD_HIDDEN = 128
N_CTX = 8
DROPOUT = 0.1
PATCH = 16
FAMILIES = ("MLP", "TCN", "GRU", "PATCH_TRANSFORMER")
WINDOWS = {"MLP": (1,), "TCN": (64, 256, 1024), "GRU": (64, 256, 1024), "PATCH_TRANSFORMER": (64, 256, 1024)}
SIZES = {"S": 500_000, "L": 2_000_000}
SIZE_TOL = 0.25
MLP_BLOCKS = 4
GRU_LAYERS = 2
TF_LAYERS = 4
TF_HEADS = 8
TCN_KERNEL = 3
N_OUT = {"T1_POSITION": 3, "T2_ADVANTAGE": 3, "T3_SOFT_PREFERENCE": 4}


def tcn_blocks(L: int) -> int:
    """Smallest number of residual blocks (dilations 1 .. 2^(B-1), two convs of kernel 3 each) whose receptive
    field 1 + 2 (k - 1) (2^B - 1) covers the whole window L."""
    B = 1
    while 1 + 2 * (TCN_KERNEL - 1) * (2 ** B - 1) < L:
        B += 1
    return B


def tcn_receptive_field(L: int) -> int:
    return 1 + 2 * (TCN_KERNEL - 1) * (2 ** tcn_blocks(L) - 1)


# ------------------------------------------------------------------------------------------------ building blocks
class Head(nn.Module):
    def __init__(self, n_out: int):
        super().__init__()
        self.fc1 = nn.Linear(D_Z + N_CTX, HEAD_HIDDEN)
        self.drop = nn.Dropout(DROPOUT)
        self.fc2 = nn.Linear(HEAD_HIDDEN, n_out)

    def forward(self, z, ctx):
        h = F.gelu(self.fc1(torch.cat([z, ctx], dim=-1)))
        return self.fc2(self.drop(h))


class MLPEncoder(nn.Module):
    def __init__(self, n_feat: int, width: int, blocks: int = MLP_BLOCKS):
        super().__init__()
        self.inp = nn.Linear(n_feat, width)
        self.ln = nn.ModuleList([nn.LayerNorm(width) for _ in range(blocks)])
        self.w1 = nn.ModuleList([nn.Linear(width, 2 * width) for _ in range(blocks)])
        self.w2 = nn.ModuleList([nn.Linear(2 * width, width) for _ in range(blocks)])
        self.drop = nn.Dropout(DROPOUT)
        self.out_ln = nn.LayerNorm(width)
        self.out = nn.Linear(width, D_Z)

    def forward(self, x):                      # x (B, 1, F)
        h = self.inp(x[:, -1, :])
        for ln, w1, w2 in zip(self.ln, self.w1, self.w2):
            h = h + self.drop(w2(F.gelu(w1(ln(h)))))
        return self.out(self.out_ln(h))


class TimeLN(nn.Module):
    """LayerNorm over the channels of each time step of a (B, C, T) tensor (no statistic over time)."""

    def __init__(self, c: int, eps: float = 1e-5):
        super().__init__()
        self.g = nn.Parameter(torch.ones(c))
        self.b = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        return (x - mu) * torch.rsqrt(var + self.eps) * self.g[None, :, None] + self.b[None, :, None]


class CausalConv(nn.Module):
    def __init__(self, c: int, dilation: int, k: int = TCN_KERNEL):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(c, c, k, dilation=dilation)

    def forward(self, x):                      # left padding only: output t depends on inputs <= t
        return self.conv(F.pad(x, (self.pad, 0)))


class TCNEncoder(nn.Module):
    def __init__(self, n_feat: int, width: int, L: int):
        super().__init__()
        nb = tcn_blocks(L)
        self.L = L
        self.inp = nn.Conv1d(n_feat, width, 1)
        self.ln1 = nn.ModuleList([TimeLN(width) for _ in range(nb)])
        self.c1 = nn.ModuleList([CausalConv(width, 2 ** b) for b in range(nb)])
        self.ln2 = nn.ModuleList([TimeLN(width) for _ in range(nb)])
        self.c2 = nn.ModuleList([CausalConv(width, 2 ** b) for b in range(nb)])
        self.drop = nn.Dropout(DROPOUT)
        self.out_ln = nn.LayerNorm(width)
        self.out = nn.Linear(width, D_Z)

    def forward_full(self, x):                 # explicit dilated computation of every time step (reference path)
        h = self.inp(x.transpose(1, 2))
        for ln1, c1, ln2, c2 in zip(self.ln1, self.c1, self.ln2, self.c2):
            y = self.drop(F.gelu(c1(ln1(h))))
            y = self.drop(F.gelu(c2(ln2(y))))
            h = h + y
        return self.out(self.out_ln(h[:, :, -1]))

    def forward(self, x):
        """Exact last-step output on the lattice of the read-out: block b (dilation 2^b) only needs the time steps
        t - j 2^b of its input, so it runs as an undilated causal conv (kernel 3, left zero padding 2) on that
        subsequence; the next block keeps every other element counted from the end. Negative positions are the
        same zero padding as in forward_full, so the result equals forward_full (test_neural_students)."""
        h = self.inp(x.transpose(1, 2))
        for b, (ln1, c1, ln2, c2) in enumerate(zip(self.ln1, self.c1, self.ln2, self.c2)):
            if b:
                n = h.shape[2]
                h = h[:, :, (n - 1) % 2::2]
            y = F.conv1d(F.pad(ln1(h), (TCN_KERNEL - 1, 0)), c1.conv.weight, c1.conv.bias)
            y = self.drop(F.gelu(y))
            y = F.conv1d(F.pad(ln2(y), (TCN_KERNEL - 1, 0)), c2.conv.weight, c2.conv.bias)
            h = h + self.drop(F.gelu(y))
        return self.out(self.out_ln(h[:, :, -1]))


class GRUEncoder(nn.Module):
    def __init__(self, n_feat: int, width: int, layers: int = GRU_LAYERS):
        super().__init__()
        self.gru = nn.GRU(n_feat, width, num_layers=layers, batch_first=True, dropout=DROPOUT)
        self.out_ln = nn.LayerNorm(width)
        self.out = nn.Linear(width, D_Z)

    def forward(self, x):                      # x (B, L, F); h0 = 0 for every window (no state across windows)
        y, _ = self.gru(x)
        return self.out(self.out_ln(y[:, -1, :]))


class TFBlock(nn.Module):
    """Pre-LN encoder block (self-attention with causal / padding masks, GELU feed-forward 4 D)."""

    def __init__(self, d: int, heads: int = TF_HEADS):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=DROPOUT, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, 4 * d)
        self.ff2 = nn.Linear(4 * d, d)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x, mask, kpm):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, key_padding_mask=kpm, need_weights=False)
        x = x + self.drop(a)
        return x + self.drop(self.ff2(self.drop(F.gelu(self.ff1(self.ln2(x))))))


class PatchTransformerEncoder(nn.Module):
    def __init__(self, n_feat: int, width: int, L: int, layers: int = TF_LAYERS):
        super().__init__()
        if L % PATCH:
            raise ValueError("window must be a multiple of the patch length")
        self.P = L // PATCH
        self.proj = nn.Linear(PATCH * n_feat, width)
        self.pos = nn.Parameter(torch.zeros(self.P, width))
        self.blocks = nn.ModuleList([TFBlock(width) for _ in range(layers)])   # separately constructed
        self.out_ln = nn.LayerNorm(width)
        self.out = nn.Linear(width, D_Z)
        self.register_buffer("causal", torch.triu(torch.ones(self.P, self.P, dtype=torch.bool), diagonal=1),
                             persistent=False)                   # True = a later patch, not attended
        self._init()

    def _init(self):
        """Explicit initialisation of every block (each from its own RNG draws): attention in-projection Xavier
        uniform (PyTorch's MultiheadAttention default), out-projection / feed-forward Xavier uniform with zero
        biases, positions N(0, 0.02)."""
        nn.init.normal_(self.pos, std=0.02)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        for b in self.blocks:
            nn.init.xavier_uniform_(b.attn.in_proj_weight)
            nn.init.zeros_(b.attn.in_proj_bias)
            nn.init.xavier_uniform_(b.attn.out_proj.weight)
            nn.init.zeros_(b.attn.out_proj.bias)
            for lin in (b.ff1, b.ff2):
                nn.init.xavier_uniform_(lin.weight)
                nn.init.zeros_(lin.bias)

    def forward(self, x, pad=None):            # x (B, L, F); pad (B, L) bool True = padded row (optional)
        """A patch is padded only if all its rows are; a real patch never attends a padded one, a padded patch
        attends only itself (a query row without any admissible key would give NaN that leaks through 0 * NaN)."""
        B, L, Fd = x.shape
        tok = self.proj(x.reshape(B, self.P, PATCH * Fd)) + self.pos[None]
        mask = self.causal
        if pad is not None:
            kpm = pad.reshape(B, self.P, PATCH).all(dim=2)                       # (B, P)
            eye = torch.eye(self.P, dtype=torch.bool, device=x.device)
            m3 = self.causal[None] | (kpm[:, None, :] & ~eye[None])             # (B, P, P), True = not attended
            mask = m3.repeat_interleave(self.blocks[0].attn.num_heads, dim=0)
        for blk in self.blocks:
            tok = blk(tok, mask, None)
        return self.out(self.out_ln(tok[:, -1, :]))


class Student(nn.Module):
    def __init__(self, family: str, L: int, width: int, n_feat: int, target: str):
        super().__init__()
        self.family, self.L, self.width, self.target = family, int(L), int(width), target
        if family == "MLP":
            self.enc = MLPEncoder(n_feat, width)
        elif family == "TCN":
            self.enc = TCNEncoder(n_feat, width, L)
        elif family == "GRU":
            self.enc = GRUEncoder(n_feat, width)
        elif family == "PATCH_TRANSFORMER":
            self.enc = PatchTransformerEncoder(n_feat, width, L)
        else:
            raise ValueError(family)
        self.head = Head(N_OUT[target])

    def encode(self, x):
        return self.enc(x)

    def forward(self, x, ctx):
        return self.head(self.enc(x), ctx)


def n_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


def _count(family: str, L: int, width: int, n_feat: int, target: str) -> int:
    with torch.device("meta"):
        return n_params(Student(family, L, width, n_feat, target))


def size_config(family: str, L: int, size: str, n_feat: int, target: str = "T3_SOFT_PREFERENCE") -> dict:
    """Width (multiple of 8; of TF_HEADS for the Transformer) whose trainable parameter count is closest to the size
    target, chosen from the parameter count only (before any training). The head output (3 or 4) changes the count
    by < 0.03 %, so the width is fixed per (family, L, size) with the 4-output head."""
    tgt = SIZES[size]
    best = None
    for w in range(8, 2049, 8):
        c = _count(family, L, w, n_feat, target)
        if best is None or abs(c - tgt) < abs(best[1] - tgt):
            best = (w, c)
        if c > 2 * tgt:
            break
    w, c = best
    return {"family": family, "L": L, "size": size, "width": w, "params_T3": c, "target_params": tgt,
            "within_tolerance": abs(c / tgt - 1) <= SIZE_TOL,
            "depth": {"MLP": MLP_BLOCKS, "TCN": tcn_blocks(L) if family == "TCN" else None, "GRU": GRU_LAYERS,
                      "PATCH_TRANSFORMER": TF_LAYERS}[family],
            "receptive_field": tcn_receptive_field(L) if family == "TCN" else L}


def flops_per_window(family: str, L: int, width: int, n_feat: int) -> float:
    """Approximate multiply-accumulate x 2 of one forward pass of the encoder (reported next to the parameter
    count; the families differ in compute per parameter)."""
    if family == "MLP":
        return 2.0 * (n_feat * width + MLP_BLOCKS * 4 * width * width)
    if family == "TCN":
        nb = tcn_blocks(L)
        return 2.0 * L * (n_feat * width + nb * 2 * TCN_KERNEL * width * width)
    if family == "GRU":
        return 2.0 * L * 3 * (width * (n_feat + width) + (GRU_LAYERS - 1) * width * 2 * width)
    P = L // PATCH
    return 2.0 * (P * PATCH * n_feat * width + TF_LAYERS * (P * 12 * width * width + 2 * P * P * width))


def head_arrays(model: Student) -> dict:
    """Head weights for the Numba replay (float64 copies of the trained float32 weights)."""
    h = model.head
    return {"W1": h.fc1.weight.detach().cpu().double().numpy().copy(),
            "b1": h.fc1.bias.detach().cpu().double().numpy().copy(),
            "W2": h.fc2.weight.detach().cpu().double().numpy().copy(),
            "b2": h.fc2.bias.detach().cpu().double().numpy().copy()}


def head_torch64(model: Student, z, ctx):
    """Native PyTorch head in float64 on CPU (eval mode: no dropout) — the reference of the replay head."""
    h = model.head
    W1, b1 = h.fc1.weight.detach().cpu().double(), h.fc1.bias.detach().cpu().double()
    W2, b2 = h.fc2.weight.detach().cpu().double(), h.fc2.bias.detach().cpu().double()
    x = torch.cat([torch.as_tensor(z, dtype=torch.float64), torch.as_tensor(ctx, dtype=torch.float64)], dim=-1)
    return F.linear(F.gelu(F.linear(x, W1, b1)), W2, b2).numpy()

