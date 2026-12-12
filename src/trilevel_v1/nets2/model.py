"""Genome -> ensemble signal network.

    scores[e] = head(readout(blocks(stem(X_window))))     X_window (B, W, F) shared by the members or (E, B, W, F)

genome = {
  "window": W,                                   minutes in the window (rows t - W + 1 .. t)
  "stem": {"kind": "minute" | "patch", "patch": p, "pos": "none" | "learned"},
                                                 minute: one token per minute, Linear(F, d); patch: non-overlapping
                                                 patches of p minutes (PatchTST), the window padded with zero rows on
                                                 the old side to a multiple of p, Linear(p F, d)
  "d": model width, "norm": "ln" | "rms",
  "blocks": [{"mixers": [mixer spec, (second mixer spec)], "combine": "sum" | "gate" | "concat",
              "ffn": {"kind": "none" | "swiglu" | "mlp", "mult": m, "act": a}}, ...]
                                                 pre-norm residual block: h + drop(mix(norm(h))), then
                                                 h + drop(ffn(norm(h))); two mixers run in parallel on the same input
                                                 and are combined (gate: sigmoid(Linear(h)) a + (1 - g) b)
  "readout": "last" | "mean" | "attn",           attn: learned query pooling over the tokens
  "dropout": {"res": p, "attn": p, "head": p},
  "head_act": "GELU" | "SiLU" | "ReLU"
}
The head keeps the shape of the stage-2 networks (netsearch_nets): norm -> Linear(d, 128) -> Linear(128, 128) ->
act -> dropout -> Linear(128, 3)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import blocks as BL
from .ens import EnsModule, Linear, Norm, Drop, act_fn, bc, initialize, _set, _n

VERSION = "nets2-1.0"
D_Z = 128
N_CLASSES = 3


def n_tokens(g: dict) -> int:
    W = int(g["window"])
    st = g["stem"]
    return W if st["kind"] == "minute" else -(-W // int(st["patch"]))


class Stem(nn.Module):
    def __init__(self, E: int, n_feat: int, g: dict):
        super().__init__()
        st, d = g["stem"], int(g["d"])
        self.kind, self.W = st["kind"], int(g["window"])
        self.p = 1 if self.kind == "minute" else int(st["patch"])
        self.T = n_tokens(g)
        self.proj = Linear(E, self.p * n_feat, d, init="xavier")
        self.pos = None
        if st.get("pos", "none") == "learned":
            self.pos = BL.Param(E, (self.T, d), lambda s, gg: _n(s, 0.02, gg))

    def forward(self, x):                               # x (E, B, W, F)
        E, B, W, Fd = x.shape
        if self.p > 1:
            pad = self.T * self.p - W
            if pad:
                x = F.pad(x, (0, 0, pad, 0))
            x = x.reshape(E, B, self.T, self.p * Fd)
        h = self.proj(x)
        if self.pos is not None:
            h = h + self.pos.p[:, None].to(h.dtype)
        return h


class Block(nn.Module):
    def __init__(self, E: int, d: int, T: int, spec: dict, norm: str, p_res: float, p_attn: float):
        super().__init__()
        ms = spec["mixers"]
        if not 1 <= len(ms) <= 2:
            raise ValueError("a block has one or two mixers")
        self.n1 = Norm(E, d, norm)
        self.mix = nn.ModuleList([BL.mixer(E, d, T, m, p_attn) for m in ms])
        self.combine = spec.get("combine", "sum") if len(ms) == 2 else None
        if self.combine == "gate":
            self.gate = Linear(E, d, d)
        elif self.combine == "concat":
            self.cat = Linear(E, 2 * d, d)
        elif self.combine not in (None, "sum"):
            raise ValueError(self.combine)
        f = spec.get("ffn", {"kind": "none"})
        self.ffn = None if f["kind"] == "none" else BL.FFN(E, d, f["kind"], float(f["mult"]), f.get("act", "GELU"))
        self.n2 = Norm(E, d, norm) if self.ffn is not None else None
        self.drop = Drop(p_res)

    def forward(self, h):
        u = self.n1(h)
        if len(self.mix) == 1:
            y = self.mix[0](u)
        else:
            a, b = self.mix[0](u), self.mix[1](u)
            if self.combine == "sum":
                y = a + b
            elif self.combine == "gate":
                gt = torch.sigmoid(self.gate(u))
                y = gt * a + (1.0 - gt) * b
            else:
                y = self.cat(torch.cat([a, b], dim=-1))
        h = h + self.drop(y)
        if self.ffn is not None:
            h = h + self.drop(self.ffn(self.n2(h)))
        return h


class Readout(nn.Module):
    def __init__(self, E: int, d: int, kind: str):
        super().__init__()
        self.kind = kind
        if kind == "attn":
            self.q = BL.Param(E, (d,), lambda s, g: _n(s, 1.0 / math.sqrt(s[0]), g))
        elif kind not in ("last", "mean"):
            raise ValueError(kind)

    def forward(self, h):                               # (E, B, T, d) -> (E, B, d)
        if self.kind == "last":
            return h[:, :, -1]
        if self.kind == "mean":
            return h.mean(dim=2)
        s = torch.einsum("ebtd,ed->ebt", h.float(), self.q.p.float()) / math.sqrt(h.shape[-1])
        w = torch.softmax(s, dim=-1).to(h.dtype)
        return torch.einsum("ebt,ebtd->ebd", w, h)


class EnsembleNet(nn.Module):
    """E members of the network of one genome; forward(x) -> (E, B, 3) scores. Attribute L = window (read by the
    shared window gathering)."""

    def __init__(self, genome: dict, n_feat: int, E: int):
        super().__init__()
        g = dict(genome)
        self.genome, self.E, self.L, self.n_feat = g, int(E), int(g["window"]), int(n_feat)
        d, T = int(g["d"]), n_tokens(g)
        dp = g.get("dropout", {})
        self.stem = Stem(E, n_feat, g)
        self.blocks = nn.ModuleList([Block(E, d, T, b, g["norm"], float(dp.get("res", 0.0)),
                                           float(dp.get("attn", 0.0))) for b in g["blocks"]])
        self.out_norm = Norm(E, d, g["norm"])
        self.readout = Readout(E, d, g["readout"])
        self.z = Linear(E, d, D_Z)
        self.fc1 = Linear(E, D_Z, D_Z)
        self.fc2 = Linear(E, D_Z, N_CLASSES)
        self.head_act = act_fn(g.get("head_act", "GELU"))
        self.head_drop = Drop(float(dp.get("head", 0.0)))

    def embed(self, x):
        """(E, B, W, F) or shared (B, W, F) market windows -> (E, B, D_Z) representation."""
        if x.dim() == 3:
            x = x.unsqueeze(0).expand(self.E, *x.shape)
        if x.dim() != 4 or x.shape[0] != self.E or x.shape[2] != self.L or x.shape[3] != self.n_feat:
            raise ValueError(f"market window shape {tuple(x.shape)} != (E={self.E}, B, {self.L}, {self.n_feat})")
        h = self.stem(x)
        for b in self.blocks:
            h = b(h)
        return self.z(self.readout(self.out_norm(h)))

    def forward(self, x):
        z = self.embed(x)
        return self.fc2(self.head_drop(self.head_act(self.fc1(z))))


def build(genome: dict, n_feat: int, seeds, device="cuda") -> EnsembleNet:
    """Members initialised on the CPU from their own seeds, then moved to the device."""
    m = EnsembleNet(genome, n_feat, len(seeds))
    initialize(m, seeds)
    return m.to(device)


def n_params(genome: dict, n_feat: int) -> int:
    """Parameters of ONE member."""
    with torch.device("meta"):
        m = EnsembleNet(genome, n_feat, 1)
    return int(sum(p.numel() for p in m.parameters()))


class Member(nn.Module):
    """One member of an ensemble as a stand-alone (B, W, F) -> (B, 3) model (attribute L), for the shared predictor,
    the replays and PPO."""

    def __init__(self, net: EnsembleNet, e: int):
        super().__init__()
        self.net, self.e, self.L = net, int(e), net.L

    def forward(self, x):
        xe = x.unsqueeze(0).expand(self.net.E, *x.shape)
        return self.net(xe)[self.e]


class PolicyNet(nn.Module):
    """PPO actor or critic of E members: the genome's encoder of the signal-table window (embed -> D_Z), concatenated
    with the member's LayerNorm-ed account block, then Linear(D_Z + A, H) -> act -> Linear(H, out) (the head of the
    n155 PPO nets, ppo_nets.Net). forward(x (E, N, W, F), account (E, N, A)) -> (E, N, out)."""

    def __init__(self, genome: dict, n_feat: int, E: int, account_dim: int, hidden: int, out: int, act: str):
        super().__init__()
        self.enc = EnsembleNet(genome, n_feat, E)
        del self.enc.fc1, self.enc.fc2                 # the encoder's 3-class head is not used
        self.E, self.L, self.out_dim = int(E), self.enc.L, int(out)
        self.acc_norm = Norm(E, account_dim, "ln")
        self.h1 = Linear(E, D_Z + account_dim, hidden)
        self.h2 = Linear(E, hidden, out)
        self.act = act_fn(act)

    def forward(self, x, account):
        z = self.enc.embed(x)
        return self.h2(self.act(self.h1(torch.cat([z, self.acc_norm(account).to(z.dtype)], -1))))


def build_policy(genome: dict, n_feat: int, seeds, account_dim: int, hidden: int, out: int, act: str,
                 device="cuda") -> PolicyNet:
    m = PolicyNet(genome, n_feat, len(seeds), account_dim, hidden, out, act)
    initialize(m, seeds)
    return m.to(device)