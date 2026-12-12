"""Token mixers and feed-forwards on (E, B, T, D) tensors (E = ensemble members, see ens.py).

The window holds only past minutes (row t - W + 1 .. t), so a mixer may look at the whole window; the order-aware
mixers (Mamba-2, LRU, mLSTM, sLSTM, GRU, causal conv) read it from the oldest to the newest minute, attention may be
causal or full. All recurrences of time-invariant or input-gated linear form are computed in their exact parallel
(quadratic in T) form, which is cheap for windows of <= a few hundred tokens and avoids custom CUDA kernels:

  attn     multi-head attention with rotary positions (RoFormer, Su et al. 2021), torch SDPA kernels
  mamba2   selective state space model with scalar decay per head (Mamba-2 / SSD, Dao & Gu 2024): in-projection
           (z, x, B, C, dt), causal depthwise conv, y_t = sum_{s<=t} exp(sum_{r=s+1..t} A dt_r) (C_t.B_s) dt_s x_s
           + D x_t, gated RMS norm, out-projection
  lru      linear recurrent unit (Orvieto et al. 2023): diagonal complex recurrence with exponential
           parametrisation and gamma normalisation, h_t = sum_{s<=t} lambda^{t-s} gamma B x_s, y = Re(C h) + D x
  mlstm    xLSTM matrix-memory cell, parallel form with exponential input gate, sigmoid forget gate and the max
           stabiliser (Beck et al. 2024), up-projection 2, causal conv on the q / k path, gated output, learnable skip
  slstm    xLSTM scalar-memory cell with exponential gating and head-wise (block-diagonal) recurrent memory mixing;
           sequential over T (memory mixing has no parallel form)
  gru      gated recurrent unit (torch equations), sequential over T
  conv     depthwise causal dilated convolution (ConvNeXt-style token mixing; channel mixing is the block's FFN)
  tsmixer  MLP across the time axis shared by the channels (TSMixer, Chen et al. 2023)
  ffn      SwiGLU (Shazeer 2020) or GELU feed-forward of the block
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ens import EnsModule, Linear, Norm, Drop, act_fn, bc, _set, _u, _n


# --------------------------------------------------------------------------------------------------- helpers
class DWConv(EnsModule):
    """Depthwise causal conv over T of x (E, B, T, C): kernel k, dilation dl, left zero padding (k - 1) dl."""

    def __init__(self, E: int, C: int, k: int, dilation: int = 1):
        super().__init__()
        self.C, self.k, self.dl = int(C), int(k), int(dilation)
        self.weight = nn.Parameter(torch.empty(E, C, k))
        self.bias = nn.Parameter(torch.empty(E, C))

    def init_member(self, e, g):                       # torch Conv1d default: fan_in = k (depthwise)
        b = 1.0 / math.sqrt(self.k)
        _set(self.weight, e, _u((self.C, self.k), b, g))
        _set(self.bias, e, _u((self.C,), b, g))

    def forward(self, x):
        E, B, T, C = x.shape
        u = x.permute(1, 0, 3, 2).reshape(B, E * C, T)
        u = F.pad(u, ((self.k - 1) * self.dl, 0))
        y = F.conv1d(u, self.weight.reshape(E * C, 1, self.k).to(u.dtype), self.bias.reshape(E * C).to(u.dtype),
                     dilation=self.dl, groups=E * C)
        return y.view(B, E, C, T).permute(1, 0, 3, 2)


class Param(EnsModule):
    """A free (E, *shape) parameter with a member initialiser fn(shape, g) -> tensor."""

    def __init__(self, E: int, shape, fn):
        super().__init__()
        self.shape, self.fn = tuple(shape), fn
        self.p = nn.Parameter(torch.empty(E, *self.shape))

    def init_member(self, e, g):
        _set(self.p, e, self.fn(self.shape, g))


def _lower(T: int, device) -> torch.Tensor:
    return torch.ones(T, T, dtype=torch.bool, device=device).tril()


def _rope(T: int, dh: int, base: float, device, dtype):
    inv = 1.0 / (base ** (torch.arange(0, dh, 2, device=device, dtype=torch.float32) / dh))
    ang = torch.arange(T, device=device, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos().to(dtype), ang.sin().to(dtype)


def _apply_rope(x, cos, sin):                          # x (..., T, dh), rotate-half form
    x1, x2 = x[..., ::2], x[..., 1::2]
    r1, r2 = x1 * cos - x2 * sin, x1 * sin + x2 * cos
    return torch.stack((r1, r2), dim=-1).flatten(-2)



# --------------------------------------------------------------------------------------------------- parallel forms
def ssd(x, dt, A, Bm, Cm, D):
    """Mamba-2 scan in its exact quadratic form. x (E, B, T, H, P), dt (E, B, T, H) > 0, A (E, H) < 0,
    Bm / Cm (E, B, T, N), D (E, H) -> y (E, B, T, H, P), float32:
        y_t = sum_{s<=t} exp(sum_{r=s+1..t} A dt_r) (C_t . B_s) dt_s x_s + D x_t"""
    T = x.shape[2]
    cum = torch.cumsum(dt * bc(A, dt), dim=2).transpose(2, 3)               # (E, B, H, T)
    seg = (cum[..., :, None] - cum[..., None, :]).masked_fill(~_lower(T, x.device), float("-inf"))
    Wm = torch.exp(seg) * torch.einsum("ebtn,ebsn->ebts", Cm, Bm)[:, :, None]
    return torch.einsum("ebhts,ebshp->ebthp", Wm, x * dt[..., None]) + x * bc(D, dt)[..., None]


def lru_scan(bre, bim, logr, th):
    """h_t = sum_{s<=t} lambda^{t-s} b_s with lambda = exp(logr + i th) per state (E, N); b (E, B, T, N) as real /
    imaginary parts -> (h_re, h_im), exact (Toeplitz form of the time-invariant recurrence)."""
    T = bre.shape[2]
    ar = torch.arange(T, device=bre.device)
    kk = (ar[:, None] - ar[None, :]).clamp(min=0).float()
    mag = torch.exp(logr[:, :, None, None] * kk) * _lower(T, bre.device)    # (E, N, t, s)
    Kre, Kim = mag * torch.cos(th[:, :, None, None] * kk), mag * torch.sin(th[:, :, None, None] * kk)
    hre = torch.einsum("ents,ebsn->ebtn", Kre, bre) - torch.einsum("ents,ebsn->ebtn", Kim, bim)
    him = torch.einsum("ents,ebsn->ebtn", Kre, bim) + torch.einsum("ents,ebsn->ebtn", Kim, bre)
    return hre, him


def mlstm_parallel(q, k, v, ig, fg):
    """xLSTM mLSTM cell, stabilised parallel form. q, k, v (..., H, T, dh); input / forget gate pre-activations
    ig, fg (..., H, T) -> h (..., H, T, dh):
        D_ts = sum_{r=s+1..t} log sigmoid(f_r) + i_s (s <= t), m_t = max_s D_ts
        h_t = sum_s C_ts v_s / max(|sum_s C_ts|, exp(-m_t)),  C_ts = (q_t . k_s / sqrt(dh)) exp(D_ts - m_t)"""
    T, dh = q.shape[-2], q.shape[-1]
    Fc = torch.cumsum(F.logsigmoid(fg), dim=-1)
    Dl = (Fc[..., :, None] - Fc[..., None, :] + ig[..., None, :]).masked_fill(~_lower(T, q.device), float("-inf"))
    m = Dl.amax(dim=-1, keepdim=True)
    S = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dh) * torch.exp(Dl - m)
    n = torch.maximum(S.sum(-1, keepdim=True).abs(), torch.exp(-m))
    return torch.matmul(S / n, v)


# --------------------------------------------------------------------------------------------------- mixers
class Attention(nn.Module):
    def __init__(self, E: int, d: int, heads: int, causal: bool, p_attn: float = 0.0, rope_base: float = 10000.0):
        super().__init__()
        if d % heads or (d // heads) % 2:
            raise ValueError("d must split into heads of even size")
        self.H, self.dh, self.causal, self.p, self.base = int(heads), d // heads, bool(causal), float(p_attn), rope_base
        self.qkv = Linear(E, d, 3 * d, init="xavier")
        self.out = Linear(E, d, d, init="xavier")

    def forward(self, x):
        E, B, T, D = x.shape
        q, k, v = self.qkv(x).view(E * B, T, 3, self.H, self.dh).permute(2, 0, 3, 1, 4).unbind(0)
        cos, sin = _rope(T, self.dh, self.base, x.device, q.dtype)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal,
                                           dropout_p=self.p if self.training else 0.0)
        return self.out(o.transpose(1, 2).reshape(E, B, T, D))


class Mamba2(nn.Module):
    def __init__(self, E: int, d: int, expand: int, headdim: int, d_state: int, conv: int = 4):
        super().__init__()
        di = int(expand) * d
        if di % headdim:
            raise ValueError("expand * d must be a multiple of headdim")
        self.di, self.P, self.N, self.H = di, int(headdim), int(d_state), di // int(headdim)
        self.inp = Linear(E, d, 2 * di + 2 * self.N + self.H)
        self.conv = DWConv(E, di + 2 * self.N, conv)

        def dt_bias(shape, g):                          # dt ~ logU(1e-3, 1e-1), bias = softplus^-1(dt) (Mamba)
            dt = torch.exp(torch.rand(shape, generator=g, dtype=torch.float64) * (math.log(0.1) - math.log(1e-3))
                           + math.log(1e-3)).clamp(min=1e-4)
            return (dt + torch.log(-torch.expm1(-dt))).float()
        self.dt_bias = Param(E, (self.H,), dt_bias)
        self.A_log = Param(E, (self.H,), lambda s, g: torch.log(1.0 + 15.0 * torch.rand(s, generator=g,
                                                                                         dtype=torch.float64)).float())
        self.D = Param(E, (self.H,), lambda s, g: torch.ones(s))
        self.norm = Norm(E, di, "rms")
        self.out = Linear(E, di, d)

    def forward(self, x):
        E, B, T, _ = x.shape
        di, N, H, P = self.di, self.N, self.H, self.P
        z, xbc, dt = torch.split(self.inp(x), [di, di + 2 * N, H], dim=-1)
        xbc = F.silu(self.conv(xbc))
        xs, Bm, Cm = torch.split(xbc.float(), [di, N, N], dim=-1)
        dt = F.softplus(dt.float() + bc(self.dt_bias.p, dt))                 # (E, B, T, H)
        y = ssd(xs.view(E, B, T, H, P), dt, -torch.exp(self.A_log.p.float()), Bm, Cm, self.D.p.float())
        y = y.reshape(E, B, T, di).to(x.dtype)
        return self.out(self.norm(y * F.silu(z)))


class LRU(nn.Module):
    def __init__(self, E: int, d: int, state: int, r_min: float, r_max: float = 0.999, max_phase: float = 2 * math.pi):
        super().__init__()
        self.N, self.d = int(state), int(d)

        def nu(shape, g):
            u = torch.rand(shape, generator=g, dtype=torch.float64)
            return torch.log(-0.5 * torch.log(u * (r_max ** 2 - r_min ** 2) + r_min ** 2)).float()

        def theta(shape, g):
            return torch.log(max_phase * torch.rand(shape, generator=g, dtype=torch.float64).clamp(min=1e-12)).float()
        self.nu_log = Param(E, (self.N,), nu)
        self.theta_log = Param(E, (self.N,), theta)
        self.B_re = Param(E, (d, self.N), lambda s, g: _n(s, 1.0 / math.sqrt(2 * d), g))
        self.B_im = Param(E, (d, self.N), lambda s, g: _n(s, 1.0 / math.sqrt(2 * d), g))
        self.C_re = Param(E, (self.N, d), lambda s, g: _n(s, 1.0 / math.sqrt(self.N), g))
        self.C_im = Param(E, (self.N, d), lambda s, g: _n(s, 1.0 / math.sqrt(self.N), g))
        self.Dp = Param(E, (d,), lambda s, g: _n(s, 1.0, g))

    def forward(self, x):
        E, B, T, d = x.shape
        xf = x.float()
        logr = -torch.exp(self.nu_log.p.float())                                # (E, N)
        th = torch.exp(self.theta_log.p.float())
        gamma = torch.sqrt(1.0 - torch.exp(2.0 * logr))                       # sqrt(1 - |lambda|^2)
        x2 = xf.reshape(E, B * T, d)
        bre = (torch.bmm(x2, self.B_re.p.float()) * gamma[:, None]).view(E, B, T, self.N)
        bim = (torch.bmm(x2, self.B_im.p.float()) * gamma[:, None]).view(E, B, T, self.N)
        hre, him = lru_scan(bre, bim, logr, th)
        y = (torch.bmm(hre.reshape(E, B * T, self.N), self.C_re.p.float())
             - torch.bmm(him.reshape(E, B * T, self.N), self.C_im.p.float())).view(E, B, T, d)
        return (y + xf * bc(self.Dp.p.float(), xf)).to(x.dtype)


class HeadNorm(EnsModule):
    """Normalisation of each head's dh channels (group norm with one group per head) with a member weight (E, di)."""

    def __init__(self, E: int, di: int, heads: int, eps: float = 1e-5):
        super().__init__()
        self.di, self.H, self.eps = di, heads, eps
        self.weight = nn.Parameter(torch.ones(E, di))

    def init_member(self, e, g):
        _set(self.weight, e, torch.ones(self.di))

    def forward(self, h):                              # h (E, B, T, H, dh)
        y = F.layer_norm(h.float(), (h.shape[-1],), eps=self.eps).flatten(-2).to(h.dtype)
        return y * bc(self.weight, y)


def _gate_bias(kind):
    if kind == "forget":                               # xLSTM: forget bias linspace(3, 6) over the heads
        return lambda s, g: torch.linspace(3.0, 6.0, s[0])
    return lambda s, g: _n(s, 0.1, g)                  # input gate bias ~ N(0, 0.1)


class MLSTM(nn.Module):
    def __init__(self, E: int, d: int, heads: int, conv: int = 4, up: int = 2):
        super().__init__()
        di = up * d
        if di % heads:
            raise ValueError("2 d must be a multiple of the heads")
        self.di, self.H, self.dh = di, int(heads), di // int(heads)
        self.up = Linear(E, d, 2 * di)
        self.conv = DWConv(E, di, conv)
        self.q, self.k, self.v = Linear(E, di, di), Linear(E, di, di), Linear(E, di, di)
        self.ig = Linear(E, 3 * di, self.H, init="zero")
        self.fg = Linear(E, 3 * di, self.H, init="zero")
        self.ig_b = Param(E, (self.H,), _gate_bias("input"))
        self.fg_b = Param(E, (self.H,), _gate_bias("forget"))
        self.norm = HeadNorm(E, di, self.H)
        self.skip = Param(E, (di,), lambda s, g: torch.ones(s))
        self.down = Linear(E, di, d)

    def forward(self, x):
        E, B, T, _ = x.shape
        H, dh = self.H, self.dh
        xm, z = self.up(x).chunk(2, dim=-1)
        xc = F.silu(self.conv(xm))
        q, k, v = self.q(xc), self.k(xc), self.v(xm)
        qkv = torch.cat([q, k, v], dim=-1)
        ig = (self.ig(qkv) + bc(self.ig_b.p, qkv[..., :H])).float().transpose(2, 3)      # (E, B, H, T)
        fg = (self.fg(qkv) + bc(self.fg_b.p, qkv[..., :H])).float().transpose(2, 3)
        hv = [t.float().view(E, B, T, H, dh).transpose(2, 3) for t in (q, k, v)]
        h = mlstm_parallel(*hv, ig, fg).transpose(2, 3).to(x.dtype)                    # (E, B, T, H, dh)
        h = self.norm(h) + xc * bc(self.skip.p, xc)
        return self.down(h * F.silu(z))


class SLSTM(nn.Module):
    def __init__(self, E: int, d: int, heads: int):
        super().__init__()
        if d % heads:
            raise ValueError("d must be a multiple of the heads")
        self.d, self.H, self.dh = int(d), int(heads), d // int(heads)
        self.W = Linear(E, d, 4 * d)                    # z, i, f, o pre-activations (head-major inside each gate)
        self.R = Param(E, (self.H, self.dh, 4 * self.dh), lambda s, g: _n(s, 1.0 / math.sqrt(s[1]), g))
        self.f_b = Param(E, (self.H, self.dh), lambda s, g: torch.linspace(3.0, 6.0, s[0])[:, None].expand(s).clone())
        self.norm = HeadNorm(E, d, self.H)
        self.out = Linear(E, d, d)

    def forward(self, x):
        E, B, T, d = x.shape
        H, dh = self.H, self.dh
        wx = self.W(x).float().view(E, B, T, 4, H, dh)
        R = self.R.p.float().reshape(E * H, dh, 4 * dh)
        fb = self.f_b.p.float()[:, None]                                       # (E, 1, H, dh)
        h = torch.zeros(E, B, H, dh, device=x.device)
        c, n, m = torch.zeros_like(h), torch.zeros_like(h), torch.zeros_like(h)
        outs = []
        for t in range(T):
            rh = torch.bmm(h.permute(0, 2, 1, 3).reshape(E * H, B, dh), R)      # (E H, B, 4 dh)
            rh = rh.view(E, H, B, 4, dh).permute(0, 2, 3, 1, 4)                 # (E, B, 4, H, dh)
            pre = wx[:, :, t] + rh
            zt, it, ft, ot = pre.unbind(2)
            lf = F.logsigmoid(ft + fb)
            m_new = torch.maximum(lf + m, it)
            i_ = torch.exp(it - m_new)
            f_ = torch.exp(lf + m - m_new)
            c = f_ * c + i_ * torch.tanh(zt)
            n = f_ * n + i_
            h = torch.sigmoid(ot) * c / n
            m = m_new
            outs.append(h)
        y = torch.stack(outs, dim=2).to(x.dtype)                               # (E, B, T, H, dh)
        return self.out(self.norm(y))


class GRU(EnsModule):
    """torch GRU equations, run by cuDNN once per member (weights kept in cuDNN layout (E, 3d, d), gates r, z, n).
    Initialised as torch.nn.GRU: every weight and bias uniform +-1/sqrt(d)."""

    def __init__(self, E: int, d: int):
        super().__init__()
        self.d = int(d)
        self.w_ih = nn.Parameter(torch.empty(E, 3 * d, d))
        self.w_hh = nn.Parameter(torch.empty(E, 3 * d, d))
        self.b_ih = nn.Parameter(torch.empty(E, 3 * d))
        self.b_hh = nn.Parameter(torch.empty(E, 3 * d))

    def init_member(self, e, g):
        b = 1.0 / math.sqrt(self.d)
        for p in (self.w_ih, self.w_hh, self.b_ih, self.b_hh):
            _set(p, e, _u(tuple(p.shape[1:]), b, g))

    def forward(self, x):
        E, B, T, d = x.shape
        h0 = x.new_zeros(1, B, d)
        out = [torch._VF.gru(x[e], h0, [self.w_ih[e], self.w_hh[e], self.b_ih[e], self.b_hh[e]], True, 1, 0.0,
                             self.training, False, True)[0] for e in range(E)]
        return torch.stack(out, 0)

class Conv(nn.Module):
    def __init__(self, E: int, d: int, kernel: int, dilation: int):
        super().__init__()
        self.c = DWConv(E, d, kernel, dilation)

    def forward(self, x):
        return self.c(x)


class TSMixer(nn.Module):
    def __init__(self, E: int, T: int, act: str):
        super().__init__()
        self.lin = Linear(E, T, T)
        self.act = act_fn(act)

    def forward(self, x):                               # mixes the T steps of each channel
        return self.act(self.lin(x.transpose(2, 3))).transpose(2, 3)


class FFN(nn.Module):
    def __init__(self, E: int, d: int, kind: str, mult: float, act: str = "GELU"):
        super().__init__()
        self.kind = kind
        h = max(8, int(round(mult * d / 8.0)) * 8)
        if kind == "swiglu":
            self.w1, self.w2 = Linear(E, d, 2 * h), Linear(E, h, d)
        elif kind == "mlp":
            self.w1, self.w2, self.act = Linear(E, d, h), Linear(E, h, d), act_fn(act)
        else:
            raise ValueError(kind)

    def forward(self, x):
        if self.kind == "swiglu":
            a, b = self.w1(x).chunk(2, dim=-1)
            return self.w2(F.silu(a) * b)
        return self.w2(self.act(self.w1(x)))


MIXERS = ("attn", "mamba2", "lru", "mlstm", "slstm", "gru", "conv", "tsmixer")


def mixer(E: int, d: int, T: int, spec: dict, p_attn: float = 0.0) -> nn.Module:
    k = spec["type"]
    if k == "attn":
        return Attention(E, d, int(spec["heads"]), bool(spec["causal"]), p_attn)
    if k == "mamba2":
        return Mamba2(E, d, int(spec["expand"]), int(spec["headdim"]), int(spec["d_state"]), int(spec.get("conv", 4)))
    if k == "lru":
        return LRU(E, d, int(spec["state"]), float(spec["r_min"]), max_phase=float(spec["max_phase"]))
    if k == "mlstm":
        return MLSTM(E, d, int(spec["heads"]), int(spec.get("conv", 4)))
    if k == "slstm":
        return SLSTM(E, d, int(spec["heads"]))
    if k == "gru":
        return GRU(E, d)
    if k == "conv":
        return Conv(E, d, int(spec["kernel"]), int(spec["dilation"]))
    if k == "tsmixer":
        return TSMixer(E, T, spec["act"])
    raise ValueError(f"mixer {k!r}")
