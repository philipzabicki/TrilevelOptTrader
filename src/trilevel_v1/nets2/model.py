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

VERSION = "nets2-1.1"
D_Z = 128
N_CLASSES = 3
LARGE_PATCH_FACTOR_THRESHOLD = 16
MULTISCALE_FINE_MAX_TOKENS = 32


def _multiscale_dims(W: int, p_fine: int, p_coarse: int) -> tuple[int, int, int]:
    """Return `(T_coarse, W_fine, T_fine)` for a dual-scale stem (coarse full window + fine recent tail)."""
    T_coarse = -(-W // p_coarse)
    W_fine = min(W, MULTISCALE_FINE_MAX_TOKENS * p_fine)
    T_fine = -(-W_fine // p_fine)
    return T_coarse, W_fine, T_fine


def _patch_in_dim(p: int, n_feat: int) -> int:
    """Flattened `p * F` for short patches (p < 16, v1 parity); 3-stat `(mean, last, delta)` for large patches."""
    return (3 * n_feat) if p >= LARGE_PATCH_FACTOR_THRESHOLD else (p * n_feat)


def _extract_patch_features(x: torch.Tensor, p: int, T: int) -> torch.Tensor:
    """Convert `(E, B, W, F)` into `(E, B, T, in_dim)` using exact concat (p < 16) or 3-stat summary (p >= 16)."""
    E, B, W, Fd = x.shape
    pad = T * p - W
    if pad:
        x = F.pad(x, (0, 0, pad, 0))
    if p < LARGE_PATCH_FACTOR_THRESHOLD:
        return x.reshape(E, B, T, p * Fd)
    xp = x.reshape(E, B, T, p, Fd)
    p_mean = xp.mean(dim=3)
    p_last = xp[:, :, :, -1, :]
    p_delta = p_last - xp[:, :, :, 0, :]
    return torch.cat((p_mean, p_last, p_delta), dim=-1)


def n_tokens(g: dict) -> int:
    W = int(g["window"])
    st = g["stem"]
    kind = st["kind"]
    if kind == "minute":
        return W
    if kind == "patch":
        return -(-W // int(st["patch"]))
    if kind == "multiscale":
        p_f, p_c = int(st["patches"][0]), int(st["patches"][1])
        T_c, _, T_f = _multiscale_dims(W, p_f, p_c)
        return T_c + T_f
    raise ValueError(f"unknown stem kind {kind!r}")


class RevIN(EnsModule):
    """Per-window reversible instance normalization over the time axis `W` with per-member affine `(E, F)`."""

    def __init__(self, E: int, n_feat: int, eps: float = 1e-5):
        super().__init__()
        self.n_feat, self.eps = int(n_feat), float(eps)
        self.weight = nn.Parameter(torch.ones(E, self.n_feat))
        self.bias = nn.Parameter(torch.zeros(E, self.n_feat))

    def init_member(self, e, g):
        _set(self.weight, e, torch.ones(self.n_feat))
        _set(self.bias, e, torch.zeros(self.n_feat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # (E, B, W, F)
        xf = x.float()
        mu = xf.mean(dim=2, keepdim=True)
        var = xf.var(dim=2, unbiased=False, keepdim=True)
        y = (xf - mu) * torch.rsqrt(var + self.eps)
        y = y * bc(self.weight.float(), y) + bc(self.bias.float(), y)
        return y.to(x.dtype)


class FeatureDrop(nn.Module):
    """Channel-wise feature dropout across the whole window `(E, B, 1, F)` during training."""

    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)
        if not 0.0 <= self.p < 1.0:
            raise ValueError(f"feature dropout {self.p}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty(x.shape[0], x.shape[1], 1, x.shape[3]).bernoulli_(keep).div_(keep)
        return x * mask


class InputNoise(nn.Module):
    """Additive Gaussian noise on standardized inputs during training."""

    def __init__(self, std: float):
        super().__init__()
        self.std = float(std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.std == 0.0 or not self.training:
            return x
        return x + torch.randn_like(x) * self.std


class DropPath(nn.Module):
    """Stochastic depth per sample `(E, B, 1, 1)` on residual branches during training."""

    def __init__(self, p: float):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty(x.shape[0], x.shape[1], 1, 1).bernoulli_(keep).div_(keep)
        return x * mask


class Stem(nn.Module):
    def __init__(self, E: int, n_feat: int, g: dict):
        super().__init__()
        st, d = g["stem"], int(g["d"])
        self.kind, self.W = st["kind"], int(g["window"])
        self.T = n_tokens(g)
        reg = g.get("input_reg") or {}
        dp = g.get("dropout") or {}
        self.revin = RevIN(E, n_feat) if bool(reg.get("revin", False)) else None
        p_feat = float(dp.get("feat", 0.0))
        self.feat_drop = FeatureDrop(p_feat) if p_feat > 0.0 else None
        n_std = float(reg.get("noise_std", 0.0))
        self.input_noise = InputNoise(n_std) if n_std > 0.0 else None

        if self.kind == "multiscale":
            self.p_fine, self.p_coarse = int(st["patches"][0]), int(st["patches"][1])
            self.T_coarse, self.W_fine, self.T_fine = _multiscale_dims(self.W, self.p_fine, self.p_coarse)
            self.p = 0
            self.proj_coarse = Linear(E, _patch_in_dim(self.p_coarse, n_feat), d, init="xavier")
            self.proj_fine = Linear(E, _patch_in_dim(self.p_fine, n_feat), d, init="xavier")
            self.proj = None
        else:
            self.p = 1 if self.kind == "minute" else int(st["patch"])
            self.proj = Linear(E, _patch_in_dim(self.p, n_feat), d, init="xavier")
            self.proj_coarse = None
            self.proj_fine = None
        self.pos = None
        if st.get("pos", "none") == "learned":
            self.pos = BL.Param(E, (self.T, d), lambda s, gg: _n(s, 0.02, gg))

    def forward(self, x):                               # x (E, B, W, F)
        if self.revin is not None:
            x = self.revin(x)
        if self.feat_drop is not None:
            x = self.feat_drop(x)
        if self.input_noise is not None:
            x = self.input_noise(x)
        if self.kind == "multiscale":
            hc = self.proj_coarse(_extract_patch_features(x, self.p_coarse, self.T_coarse))
            xf = x[:, :, -self.W_fine:, :]
            hf = self.proj_fine(xf if self.p_fine == 1 else _extract_patch_features(xf, self.p_fine, self.T_fine))
            h = torch.cat((hc, hf), dim=2)
        elif self.p > 1:
            h = self.proj(_extract_patch_features(x, self.p, self.T))
        else:
            h = self.proj(x)
        if self.pos is not None:
            h = h + self.pos.p[:, None].to(h.dtype)
        return h


class Block(nn.Module):
    def __init__(self, E: int, d: int, T: int, spec: dict, norm: str, p_res: float, p_attn: float,
                 d_in: int | None = None, p_drop_path: float = 0.0):
        super().__init__()
        ms = spec["mixers"]
        if not 1 <= len(ms) <= 2:
            raise ValueError("a block has one or two mixers")
        d_in = d if d_in is None else int(d_in)
        self.in_proj = Linear(E, d_in, d, init="xavier") if d_in != d else None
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
        self.drop_path = DropPath(p_drop_path) if p_drop_path > 0.0 else None

    def forward(self, h):
        if self.in_proj is not None:
            h = self.in_proj(h)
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
        ry = self.drop(y)
        h = h + (self.drop_path(ry) if self.drop_path is not None else ry)
        if self.ffn is not None:
            rf = self.drop(self.ffn(self.n2(h)))
            h = h + (self.drop_path(rf) if self.drop_path is not None else rf)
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
        d0, T = int(g["d"]), n_tokens(g)
        self.d_z = int(g.get("d_z", D_Z))
        dp = g.get("dropout", {})
        p_res = float(dp.get("res", 0.0))
        p_attn = float(dp.get("attn", 0.0))
        p_dp_max = float(dp.get("drop_path", 0.0))
        self.stem = Stem(E, n_feat, g)
        blks = []
        n_b = len(g["blocks"])
        d_cur = d0
        for i, b in enumerate(g["blocks"]):
            d_blk = int(b.get("d", d0))
            p_dp = p_dp_max * (i + 1) / n_b if (p_dp_max > 0.0 and n_b >= 2) else 0.0
            blks.append(Block(E, d_blk, T, b, g["norm"], p_res, p_attn, d_in=d_cur, p_drop_path=p_dp))
            d_cur = d_blk
        self.blocks = nn.ModuleList(blks)
        self.out_norm = Norm(E, d_cur, g["norm"])
        self.readout = Readout(E, d_cur, g["readout"])
        self.z = Linear(E, d_cur, self.d_z)
        self.fc1 = Linear(E, self.d_z, self.d_z)
        self.fc2 = Linear(E, self.d_z, N_CLASSES)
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
    n155 PPO nets, ppo_nets.Net). forward(x (E, N, W, F), account (E, N, A)) -> (E, N, out).

    Default (`split_direction=False`): one unified actor head receiving `[z, acc_norm(account)]` for all outputs
    (both `impulse` and `target_side`). Optional legacy `split_direction=True` splits direction logits `[FLAT, LONG,
    SHORT]` to see only `z` without `account` (kept for backward compatibility with pilot v2/v3 checkpoints).
    """

    def __init__(self, genome: dict, n_feat: int, E: int, account_dim: int, hidden: int, out: int, act: str,
                 target_side: bool = False, split_direction: bool = False):
        super().__init__()
        self.enc = EnsembleNet(genome, n_feat, E)
        del self.enc.fc1, self.enc.fc2                 # the encoder's 3-class head is not used
        self.E, self.L, self.out_dim = int(E), self.enc.L, int(out)
        self.target_side = bool(target_side)
        self.split_direction = bool(split_direction)
        if self.split_direction and not self.target_side:
            raise ValueError("split_direction=True requires target_side=True")
        self.acc_norm = Norm(E, account_dim, "ln")
        self.act = act_fn(act)
        if self.split_direction:
            if self.out_dim <= 3:
                raise ValueError(f"split_direction actor needs out > 3, got {out}")
            self.dir_h1 = Linear(E, self.enc.d_z, hidden)
            self.dir_h2 = Linear(E, hidden, 3)
            self.h1 = Linear(E, self.enc.d_z + account_dim, hidden)
            self.h2 = Linear(E, hidden, self.out_dim - 3)
        else:
            self.dir_h1 = self.dir_h2 = None
            self.h1 = Linear(E, self.enc.d_z + account_dim, hidden)
            self.h2 = Linear(E, hidden, self.out_dim)

    def head_from_z(self, z: torch.Tensor, account: torch.Tensor) -> torch.Tensor:
        risk_in = torch.cat([z, self.acc_norm(account).to(z.dtype)], -1)
        risk = self.h2(self.act(self.h1(risk_in)))
        if not self.split_direction:
            return risk
        direction = self.dir_h2(self.act(self.dir_h1(z)))
        return torch.cat([direction, risk], dim=-1)

    def forward(self, x, account):
        return self.head_from_z(self.enc.embed(x), account)


def build_policy(genome: dict, n_feat: int, seeds, account_dim: int, hidden: int, out: int, act: str,
                 device="cuda", target_side: bool = False, split_direction: bool = False) -> PolicyNet:
    m = PolicyNet(genome, n_feat, len(seeds), account_dim, hidden, out, act,
                  target_side=target_side, split_direction=split_direction)
    initialize(m, seeds)
    return m.to(device)


class FrozenHeadPolicyNet(nn.Module):
    """PPO actor or critic of E members consuming precomputed frozen Stage-2 encoder outputs (L = 1).

    Default (`split_direction=False`): one unified head over `[s, acc_norm(account)]`. Optional legacy
    `split_direction=True` feeds direction logits `[FLAT, LONG, SHORT]` from `s` alone.
    """

    def __init__(self, sig_dim: int, E: int, account_dim: int, hidden: int, out: int, act: str, layers: int = 2,
                 target_side: bool = False, split_direction: bool = False):
        super().__init__()
        self.E, self.L, self.sig_dim, self.out_dim = int(E), 1, int(sig_dim), int(out)
        self.layers = int(layers)
        self.target_side = bool(target_side)
        self.split_direction = bool(split_direction)
        if self.split_direction and not self.target_side:
            raise ValueError("split_direction=True requires target_side=True")
        if self.layers not in (1, 2):
            raise ValueError(f"FrozenHeadPolicyNet layers must be 1 or 2, got {layers}")
        self.sig_norm = Norm(E, self.sig_dim, "ln")
        self.acc_norm = Norm(E, account_dim, "ln")
        self.act = act_fn(act)
        if self.split_direction:
            if self.out_dim <= 3:
                raise ValueError(f"split_direction actor needs out > 3, got {out}")
            self.dir_h1 = Linear(E, self.sig_dim, hidden)
            self.dir_h2 = Linear(E, hidden, hidden) if self.layers == 2 else None
            self.dir_out = Linear(E, hidden, 3)
            self.h1 = Linear(E, self.sig_dim + account_dim, hidden)
            self.h2 = Linear(E, hidden, hidden) if self.layers == 2 else None
            self.out = Linear(E, hidden, self.out_dim - 3)
        else:
            self.dir_h1 = self.dir_h2 = self.dir_out = None
            self.h1 = Linear(E, self.sig_dim + account_dim, hidden)
            self.h2 = Linear(E, hidden, hidden) if self.layers == 2 else None
            self.out = Linear(E, hidden, self.out_dim)

    def forward(self, x, account):
        sig = x.squeeze(2) if x.dim() == 4 else x
        s = self.sig_norm(sig)
        a = self.acc_norm(account).to(s.dtype)
        h = self.act(self.h1(torch.cat([s, a], dim=-1)))
        if self.h2 is not None:
            h = self.act(self.h2(h))
        risk = self.out(h)
        if not self.split_direction:
            return risk
        hd = self.act(self.dir_h1(s))
        if self.dir_h2 is not None:
            hd = self.act(self.dir_h2(hd))
        return torch.cat([self.dir_out(hd), risk], dim=-1)


def build_frozen_policy(sig_dim: int, seeds, account_dim: int, hidden: int, out: int, act: str,
                        device="cuda", layers: int = 2, target_side: bool = False,
                        split_direction: bool = False) -> FrozenHeadPolicyNet:
    m = FrozenHeadPolicyNet(sig_dim, len(seeds), account_dim, hidden, out, act, layers=layers,
                            target_side=target_side, split_direction=split_direction)
    initialize(m, seeds)
    return m.to(device)


class FlatWindowPolicyNet(nn.Module):
    """PPO actor or critic of E members over a flattened signal window `(E, N, W, F)` + current account `(E, N, A)`.

    Default (`split_direction=False`): one unified head over `[s, acc_norm(account)]`. Optional legacy
    `split_direction=True` feeds direction logits `[FLAT, LONG, SHORT]` from `s` alone.
    """

    def __init__(self, sig_dim: int, window: int, E: int, account_dim: int, hidden: int, out: int,
                 act: str, layers: int = 2, target_side: bool = False, split_direction: bool = False):
        super().__init__()
        self.E, self.L, self.sig_dim, self.out_dim = int(E), int(window), int(sig_dim), int(out)
        self.layers = int(layers)
        self.target_side = bool(target_side)
        self.split_direction = bool(split_direction)
        if self.split_direction and not self.target_side:
            raise ValueError("split_direction=True requires target_side=True")
        if self.L < 1:
            raise ValueError(f"FlatWindowPolicyNet window must be >= 1, got {window}")
        if self.layers not in (1, 2):
            raise ValueError(f"FlatWindowPolicyNet layers must be 1 or 2, got {layers}")
        flat_dim = self.L * self.sig_dim
        self.sig_norm = Norm(E, flat_dim, "ln")
        self.acc_norm = Norm(E, account_dim, "ln")
        self.act = act_fn(act)
        if self.split_direction:
            if self.out_dim <= 3:
                raise ValueError(f"split_direction actor needs out > 3, got {out}")
            self.dir_h1 = Linear(E, flat_dim, hidden)
            self.dir_h2 = Linear(E, hidden, hidden) if self.layers == 2 else None
            self.dir_out = Linear(E, hidden, 3)
            self.h1 = Linear(E, flat_dim + account_dim, hidden)
            self.h2 = Linear(E, hidden, hidden) if self.layers == 2 else None
            self.out = Linear(E, hidden, self.out_dim - 3)
        else:
            self.dir_h1 = self.dir_h2 = self.dir_out = None
            self.h1 = Linear(E, flat_dim + account_dim, hidden)
            self.h2 = Linear(E, hidden, hidden) if self.layers == 2 else None
            self.out = Linear(E, hidden, self.out_dim)

    def forward(self, x, account):
        E, N = x.shape[0], x.shape[1]
        flat = x.reshape(E, N, self.L * self.sig_dim)
        s = self.sig_norm(flat)
        a = self.acc_norm(account).to(s.dtype)
        h = self.act(self.h1(torch.cat([s, a], dim=-1)))
        if self.h2 is not None:
            h = self.act(self.h2(h))
        risk = self.out(h)
        if not self.split_direction:
            return risk
        hd = self.act(self.dir_h1(s))
        if self.dir_h2 is not None:
            hd = self.act(self.dir_h2(hd))
        return torch.cat([self.dir_out(hd), risk], dim=-1)


def build_flat_window_policy(sig_dim: int, window: int, seeds, account_dim: int, hidden: int, out: int,
                             act: str, device="cuda", layers: int = 2,
                             target_side: bool = False, split_direction: bool = False) -> FlatWindowPolicyNet:
    m = FlatWindowPolicyNet(sig_dim, window, len(seeds), account_dim, hidden, out, act, layers=layers,
                            target_side=target_side, split_direction=split_direction)
    initialize(m, seeds)
    return m.to(device)


def apply_actor_init_prior(actor: nn.Module, sp: dict, prior: dict, action_style: str = "impulse") -> None:
    """Apply a safe step-0 output bias/scale prior to an actor head (all 1..lev_max and SL/TP stay fully trainable).

    Keys in `prior`:
      * weight_scale   (float, default 0.1): scales the final linear layer's weights so initial logits reflect the prior
        cleanly without noisy random initial spikes;
      * noop_bias      (float, default 2.5): impulse mode only — initial logit offset for order=NOOP;
      * lev_decay      (float, default 0.7): initial leverage logit offset `-lev_decay * (lev - 1)` so step-0 draws
        concentrate near 1-3x (~2.0x mean) instead of ~24x while keeping all 1..lev_max probabilities strictly > 0;
      * tpsl_keep_bias (float, default 2.5): initial logit offset for SL/TP KEEP relative to CANCEL/SET (0.0).
    """
    from ..rl import cont_action as CA

    sz = CA.sizes(sp, action_style=action_style)
    w_scale = float(prior.get("weight_scale", 0.1))
    noop_b = float(prior.get("noop_bias", 2.5))
    lev_decay = float(prior.get("lev_decay", 0.7))
    keep_b = float(prior.get("tpsl_keep_bias", 2.5))

    if getattr(actor, "split_direction", False):
        dir_head = actor.dir_out if getattr(actor, "dir_out", None) is not None else actor.dir_h2
        risk_head = actor.out if hasattr(actor, "out") else actor.h2
        if dir_head.o != sz[0] or risk_head.o != sum(sz[1:]):
            raise ValueError(f"target_side head dims ({dir_head.o}, {risk_head.o}) != ({sz[0]}, {sum(sz[1:])})")
        risk_bias = torch.zeros(risk_head.o, dtype=torch.float32)
        off = 0
        risk_bias[off:off + sz[1]] = -lev_decay * torch.arange(sz[1], dtype=torch.float32)
        off += sz[1]
        risk_bias[off + 0] = keep_b
        off += sz[2]
        risk_bias[off + 0] = keep_b
        with torch.no_grad():
            dir_head.weight.mul_(w_scale)
            if dir_head.bias is not None:
                dir_head.bias.zero_()
            risk_head.weight.mul_(w_scale)
            if risk_head.bias is not None:
                risk_head.bias.copy_(risk_bias.to(risk_head.bias.device, risk_head.bias.dtype).unsqueeze(0).expand_as(risk_head.bias))
        return

    head = actor.out if hasattr(actor, "out") else actor.h2
    if head.o != sum(sz):
        raise ValueError(f"actor head out_dim {head.o} != sum(cont_action.sizes) {sum(sz)}")
    bias = torch.zeros(head.o, dtype=torch.float32)
    off = 0
    if action_style == "impulse":
        bias[off + 0] = noop_b
    off += sz[0]
    bias[off:off + sz[1]] = -lev_decay * torch.arange(sz[1], dtype=torch.float32)
    off += sz[1]
    bias[off + 0] = keep_b
    off += sz[2]
    bias[off + 0] = keep_b
    with torch.no_grad():
        head.weight.mul_(w_scale)
        if head.bias is not None:
            head.bias.copy_(bias.to(head.bias.device, head.bias.dtype).unsqueeze(0).expand_as(head.bias))