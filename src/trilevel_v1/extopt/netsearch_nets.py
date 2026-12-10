"""Configurable signal networks of stage 2 (network search, configs/netsearch5_v1.json; user decisions 2026-12-09).

    scores_t = head(encoder(X_t)),  X_t = market rows [t - W + 1 .. t]  (B, W, F)

The constructions follow students/neural/nets.py and students/market_only/nets.py (same embedding D_Z = 128, same
head shape, same initialisation), with the searched settings made explicit. One parameter per kind of place, shared
by the repeated blocks of a model (user 2026-12-09):

  head         Linear(128, 128) -> act_head -> Dropout(head_dropout) -> Linear(128, 3)
  MLP          the window W x F flattened -> Linear(W F, width); blocks h + Dropout_res(W2 act(W1 LN(h)))
               (expansion 2); LN; Linear(width, 128)
  TCN          1x1 input conv; blocks h + Dropout_2(act_2(conv_2(LN(Dropout_1(act_1(conv_1(LN(h)))))))) with causal
               dilated convs of kernel k (dilations 1, 2, 4, ...; the smallest block count whose receptive field
               1 + 2 (k - 1) (2^B - 1) covers W); LayerNorm over the channels of each step; read-out of the last
               step (exact last-step lattice, equal to the full dilated computation: tests/test_netsearch5.py)
  GRU          nn.GRU(F, width, layers, dropout between layers when layers > 1); Dropout_out on the last hidden
               state (new place: makes dropout possible with one layer); LN; Linear(width, 128). Activations of
               the GRU cell (sigmoid / tanh) are built in and not searched.
  TRANSFORMER  one minute = one token, Linear(F, d) + learned positions, pre-LN blocks with a causal mask:
               x + Dropout_res(attention with Dropout_attn on the weights), x + Dropout_res(ff2(Dropout_ff(act(
               ff1(LN(x)))))), feed-forward d x ff_mult; LN; read-out of the last token -> Linear(d, 128)

A dropout of 0 is the identity (no module call, so no random draw), and the GRU of the stage-1 recipe (GRU W16 L,
2 layers, dropout 0.1 between them, head GELU + 0.1, no output dropout) builds the same parameters in the same order
as market_only.nets.MarketStudent: the same seed gives identical weights and training (checked by --parity)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

VERSION = "ns5-nets-1.0"
D_Z = 128
HEAD_HIDDEN = 128
N_CLASSES = 3
FAMILIES = ("GRU", "TCN", "TRANSFORMER", "MLP")
ACTIVATIONS = ("GELU", "SiLU", "ReLU")


def act_fn(name: str):
    if name == "GELU":
        return F.gelu                     # exact erf form, as the stage-1 networks
    if name == "SiLU":
        return F.silu
    if name == "ReLU":
        return F.relu
    raise ValueError(f"activation {name!r}")


def drop(p: float) -> nn.Module:
    p = float(p)
    if not 0.0 <= p < 1.0:
        raise ValueError(f"dropout {p}")
    return nn.Identity() if p == 0.0 else nn.Dropout(p)


def tcn_blocks(W: int, k: int) -> int:
    B = 1
    while 1 + 2 * (k - 1) * (2 ** B - 1) < W:
        B += 1
    return B


def tcn_receptive_field(W: int, k: int) -> int:
    return 1 + 2 * (k - 1) * (2 ** tcn_blocks(W, k) - 1)


class Head(nn.Module):
    def __init__(self, act: str, p: float):
        super().__init__()
        self.fc1 = nn.Linear(D_Z, HEAD_HIDDEN)
        self.drop = drop(p)
        self.fc2 = nn.Linear(HEAD_HIDDEN, N_CLASSES)
        self.act = act_fn(act)

    def forward(self, z):
        return self.fc2(self.drop(self.act(self.fc1(z))))


class MLPEncoder(nn.Module):
    def __init__(self, n_feat: int, W: int, width: int, blocks: int, act: str, p_res: float):
        super().__init__()
        self.inp = nn.Linear(W * n_feat, width)
        self.ln = nn.ModuleList([nn.LayerNorm(width) for _ in range(blocks)])
        self.w1 = nn.ModuleList([nn.Linear(width, 2 * width) for _ in range(blocks)])
        self.w2 = nn.ModuleList([nn.Linear(2 * width, width) for _ in range(blocks)])
        self.drop = drop(p_res)
        self.out_ln = nn.LayerNorm(width)
        self.out = nn.Linear(width, D_Z)
        self.act = act_fn(act)

    def forward(self, x):                      # x (B, W, F) -> flattened window
        h = self.inp(x.reshape(x.shape[0], -1))
        for ln, w1, w2 in zip(self.ln, self.w1, self.w2):
            h = h + self.drop(w2(self.act(w1(ln(h)))))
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


class TCNEncoder(nn.Module):
    def __init__(self, n_feat: int, W: int, width: int, k: int, act1: str, act2: str, p1: float, p2: float):
        super().__init__()
        nb = tcn_blocks(W, k)
        self.k = int(k)
        self.inp = nn.Conv1d(n_feat, width, 1)
        self.ln1 = nn.ModuleList([TimeLN(width) for _ in range(nb)])
        self.c1 = nn.ModuleList([nn.Conv1d(width, width, k, dilation=2 ** b) for b in range(nb)])
        self.ln2 = nn.ModuleList([TimeLN(width) for _ in range(nb)])
        self.c2 = nn.ModuleList([nn.Conv1d(width, width, k, dilation=2 ** b) for b in range(nb)])
        self.drop1, self.drop2 = drop(p1), drop(p2)
        self.act1, self.act2 = act_fn(act1), act_fn(act2)
        self.out_ln = nn.LayerNorm(width)
        self.out = nn.Linear(width, D_Z)

    def forward_full(self, x):                 # explicit dilated computation of every step (reference path)
        h = self.inp(x.transpose(1, 2))
        for b, (ln1, c1, ln2, c2) in enumerate(zip(self.ln1, self.c1, self.ln2, self.c2)):
            pad = (self.k - 1) * 2 ** b
            y = self.drop1(self.act1(c1(F.pad(ln1(h), (pad, 0)))))
            h = h + self.drop2(self.act2(c2(F.pad(ln2(y), (pad, 0)))))
        return self.out(self.out_ln(h[:, :, -1]))

    def forward(self, x):
        """Exact last-step output on the lattice of the read-out: block b (dilation 2^b) only needs the steps
        t - j 2^b of its input, so it runs as an undilated causal conv (left zero padding k - 1) on that subsequence;
        the next block keeps every other element counted from the end."""
        h = self.inp(x.transpose(1, 2))
        for b, (ln1, c1, ln2, c2) in enumerate(zip(self.ln1, self.c1, self.ln2, self.c2)):
            if b:
                n = h.shape[2]
                h = h[:, :, (n - 1) % 2::2]
            y = F.conv1d(F.pad(ln1(h), (self.k - 1, 0)), c1.weight, c1.bias)
            y = self.drop1(self.act1(y))
            y = F.conv1d(F.pad(ln2(y), (self.k - 1, 0)), c2.weight, c2.bias)
            h = h + self.drop2(self.act2(y))
        return self.out(self.out_ln(h[:, :, -1]))


class GRUEncoder(nn.Module):
    def __init__(self, n_feat: int, width: int, layers: int, p_between: float, p_out: float):
        super().__init__()
        self.gru = nn.GRU(n_feat, width, num_layers=layers, batch_first=True,
                          dropout=float(p_between) if layers > 1 else 0.0)
        self.out_ln = nn.LayerNorm(width)
        self.out = nn.Linear(width, D_Z)
        self.drop_out = drop(p_out)

    def forward(self, x):                      # h0 = 0 for every window (no state across windows)
        y, _ = self.gru(x)
        return self.out(self.out_ln(self.drop_out(y[:, -1, :])))


class TFBlock(nn.Module):
    def __init__(self, d: int, heads: int, ff_mult: int, act: str, p_attn: float, p_ff: float, p_res: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=float(p_attn), batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ff_mult * d)
        self.ff2 = nn.Linear(ff_mult * d, d)
        self.drop_ff, self.drop_res = drop(p_ff), drop(p_res)
        self.act = act_fn(act)

    def forward(self, x, mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=mask, need_weights=False)
        x = x + self.drop_res(a)
        return x + self.drop_res(self.ff2(self.drop_ff(self.act(self.ff1(self.ln2(x))))))


class TransformerEncoder(nn.Module):
    def __init__(self, n_feat: int, W: int, d: int, heads: int, layers: int, ff_mult: int, act: str,
                 p_attn: float, p_ff: float, p_res: float):
        super().__init__()
        if d % heads:
            raise ValueError("the model dimension must be divisible by the number of heads")
        self.P = int(W)
        self.proj = nn.Linear(n_feat, d)
        self.pos = nn.Parameter(torch.zeros(self.P, d))
        self.blocks = nn.ModuleList([TFBlock(d, heads, ff_mult, act, p_attn, p_ff, p_res) for _ in range(layers)])
        self.out_ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, D_Z)
        self.register_buffer("causal", torch.triu(torch.ones(self.P, self.P, dtype=torch.bool), diagonal=1),
                             persistent=False)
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

    def forward(self, x):
        tok = self.proj(x) + self.pos[None]
        for blk in self.blocks:
            tok = blk(tok, self.causal)
        return self.out(self.out_ln(tok[:, -1, :]))


class SignalNet(nn.Module):
    """forward(x) with x (B, W, F) market rows only; attribute L = W (read by the shared predictor / trainer)."""

    def __init__(self, arch: dict, n_feat: int):
        super().__init__()
        a = dict(arch)
        fam, W = a["family"], int(a["window"])
        self.family, self.L, self.n_feat, self.arch = fam, W, int(n_feat), a
        if fam == "MLP":
            self.enc = MLPEncoder(n_feat, W, int(a["width"]), int(a["blocks"]), a["act"], a["dropout_res"])
        elif fam == "TCN":
            self.enc = TCNEncoder(n_feat, W, int(a["channels"]), int(a["kernel"]), a["act1"], a["act2"],
                                  a["dropout1"], a["dropout2"])
        elif fam == "GRU":
            self.enc = GRUEncoder(n_feat, int(a["width"]), int(a["layers"]), a.get("dropout_between", 0.0),
                                  a["dropout_out"])
        elif fam == "TRANSFORMER":
            self.enc = TransformerEncoder(n_feat, W, int(a["dim"]), int(a["heads"]), int(a["layers"]),
                                          int(a["ff_mult"]), a["act"], a["dropout_attn"], a["dropout_ff"],
                                          a["dropout_res"])
        else:
            raise ValueError(fam)
        self.head = Head(a["head_act"], a["head_dropout"])

    def forward(self, x):
        if x.dim() != 3 or x.shape[1] != self.L or x.shape[2] != self.n_feat:
            raise ValueError(f"market window shape {tuple(x.shape)} != (B, {self.L}, {self.n_feat})")
        return self.head(self.enc(x))


def build(arch: dict, n_feat: int, seed: int, device: str = "cuda") -> SignalNet:
    torch.manual_seed(int(seed))
    return SignalNet(arch, n_feat).to(device)


def n_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


def count(arch: dict, n_feat: int) -> int:
    with torch.device("meta"):
        return n_params(SignalNet(arch, n_feat))
