"""Market encoders of the architecture study (configs/rl_arch_study_v1.json): 6 baselines / homogeneous controls and
6 families x 3 (full hybrid + two simplifications).

Every architecture is split into
    market(x)      x [N, W, F] standardised feature window (oldest -> newest) -> state-independent part
    read(m, s)     m from market(), s [N, ds] position / account state -> e [N, out_dim]
`state_dependent` is True when read() uses s (fusion gate of ps_h, position query of pr_h); otherwise s is ignored
there and the head is the only place that sees the state. The same class serves the imitation model (two heads,
s = the teacher's own state) and the PPO actor / critic (hpo_models.Net family "arch", s = LayerNorm(account 24)).

Specs are dicts {"arch": name, "width": w, ...}; build(spec, F, ds) returns the module. Window W is spec["window"]
(64 for every sequence model, 1 for the minute-only MLPs).
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as Fn

from .hpo_models import CausalConvBlock, tcn_levels

GROUPS_FILE = "data/rl/runs/gate_tcn_v1/groups.json"


# ----------------------------------------------------------------------------------------------- blocks
class TCN(nn.Module):
    """Causal dilated residual TCN (hpo_models.CausalConvBlock) with receptive field >= W; output [N, C, W]."""

    def __init__(self, width: int, W: int, k: int = 3, levels: int | None = None):
        super().__init__()
        L = levels if levels is not None else tcn_levels(W, k)
        self.blocks = nn.ModuleList(CausalConvBlock(width, k, 2 ** i) for i in range(L))
        self.receptive_field = 1 + (k - 1) * (2 ** L - 1)

    def forward(self, z):                      # [N, C, W]
        for b in self.blocks:
            z = b(z)
        return z


def causal_mask(T: int, band: int | None, device) -> torch.Tensor:
    """Boolean attention mask [T, T]: True = may attend (j <= i and i - j < band)."""
    i = torch.arange(T, device=device).view(-1, 1)
    j = torch.arange(T, device=device).view(1, -1)
    m = j <= i
    if band is not None:
        m = m & (i - j < band)
    return m


class Attn(nn.Module):
    """Pre-LN multi-head self-attention sublayer with residual; optional causal band."""

    def __init__(self, d: int, heads: int = 4, band: int | None = None, causal: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.h, self.band, self.causal = heads, band, causal
        self._m: dict = {}

    def forward(self, x):                      # [N, T, d]
        N, T, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(N, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        mask = None
        if self.causal:
            key = (T, str(x.device))
            mask = self._m.get(key)
            if mask is None:
                mask = causal_mask(T, self.band, x.device)
                self._m[key] = mask
        y = Fn.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return x + self.out(y.transpose(1, 2).reshape(N, T, d))


class MLPBlock(nn.Module):
    def __init__(self, d: int, mult: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.net = nn.Sequential(nn.Linear(d, mult * d), nn.GELU(), nn.Linear(mult * d, d))

    def forward(self, x):
        return x + self.net(self.norm(x))


class ConvBlock(nn.Module):
    """Pre-LN causal Conv1d (kernel k, dilation 1) sublayer with residual, on [N, T, d]."""

    def __init__(self, d: int, k: int = 3):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, k)
        self.k = k

    def forward(self, x):
        y = self.norm(x).transpose(1, 2)
        y = self.conv(Fn.pad(y, (self.k - 1, 0)))
        return x + Fn.gelu(y).transpose(1, 2)


class GRUBlock(nn.Module):
    """Pre-LN GRU sublayer with residual on [N, T, d]."""

    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.rnn = nn.GRU(d, d, batch_first=True)

    def forward(self, x):
        y, _ = self.rnn(self.norm(x))
        return x + y


# ------------------------------------------------------------------------------------------- base class
class Arch(nn.Module):
    state_dependent = False

    def __init__(self, spec: dict, F: int, ds: int):
        super().__init__()
        self.spec, self.F, self.ds = dict(spec), F, ds
        self.W = int(spec["window"])
        self.out_dim = int(spec["width"])

    def market(self, x):
        raise NotImplementedError

    def read(self, m, s):
        return m

    def forward(self, x, s):
        return self.read(self.market(x), s)


# ------------------------------------------------------------------------------------------- baselines
class MLPW1(Arch):
    """Current-minute MLP: LayerNorm(x_t) -> layers x (Linear(width), tanh) (s00 = 2 x 128)."""

    def __init__(self, spec, F, ds):
        super().__init__(spec, F, ds)
        w, L = int(spec["width"]), int(spec["layers"])
        mods: list[nn.Module] = [nn.LayerNorm(F)]
        for i in range(L):
            mods += [nn.Linear(F if i == 0 else w, w), nn.Tanh()]
        self.net = nn.Sequential(*mods)

    def market(self, x):
        return self.net(x[:, -1])


class GRUEnc(Arch):
    def __init__(self, spec, F, ds):
        super().__init__(spec, F, ds)
        w = int(spec["width"])
        self.inp = nn.Linear(F, w)
        self.rnn = nn.GRU(w, w, num_layers=int(spec.get("layers", 1)), batch_first=True)

    def market(self, x):
        y, _ = self.rnn(self.inp(x))
        return y[:, -1]


class TCNEnc(Arch):
    def __init__(self, spec, F, ds):
        super().__init__(spec, F, ds)
        w = int(spec["width"])
        self.inp = nn.Linear(F, w)
        self.tcn = TCN(w, self.W, int(spec.get("kernel", 3)))

    def market(self, x):
        return self.tcn(self.inp(x).transpose(1, 2))[:, :, -1]


class TFEnc(Arch):
    """Small pre-LN Transformer (learned positions, causal, newest token)."""

    def __init__(self, spec, F, ds):
        super().__init__(spec, F, ds)
        w = int(spec["width"])
        self.inp = nn.Linear(F, w)
        self.pos = nn.Parameter(torch.zeros(1, self.W, w))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList()
        for _ in range(int(spec.get("blocks", 1))):
            self.blocks += [Attn(w, 4), MLPBlock(w)]
        self.norm = nn.LayerNorm(w)

    def market(self, x):
        z = self.inp(x) + self.pos
        for b in self.blocks:
            z = b(z)
        return self.norm(z[:, -1])


# ------------------------------------------------------------------------------------ F1 parallel scales
class ParallelScales(Arch):
    """fast: TCN over the newest `fast` minutes; slow: GRU over patches of the older minutes (patch token =
    Linear(mean, max of the projected minutes)); fusion "state" (gate from fast, slow and state), "fixed" (learned
    constant gate) or "fast_only"."""

    def __init__(self, spec, F, ds):
        super().__init__(spec, F, ds)
        w = int(spec["width"])
        self.mode = spec["fusion"]
        self.fast, self.P = int(spec.get("fast", 16)), int(spec.get("patch", 8))
        self.inp = nn.Linear(F, w)
        self.tcn = TCN(w, self.fast, 3)
        if self.mode != "fast_only":
            self.n_patch = (self.W - self.fast) // self.P
            self.patch = nn.Linear(2 * w, w)
            self.rnn = nn.GRU(w, w, batch_first=True)
            if self.mode == "state":
                self.gate = nn.Linear(2 * w + ds, w)
                self.state_dependent = True
            elif self.mode == "fixed":
                self.gate_p = nn.Parameter(torch.zeros(w))
            else:
                raise ValueError(self.mode)

    def market(self, x):
        h = self.inp(x)                                          # [N, W, w]
        f = self.tcn(h[:, -self.fast:].transpose(1, 2))[:, :, -1]
        if self.mode == "fast_only":
            return f
        old = h[:, self.W - self.fast - self.n_patch * self.P:self.W - self.fast]
        N, _, w = old.shape
        old = old.reshape(N, self.n_patch, self.P, w)
        tok = self.patch(torch.cat([old.mean(2), old.amax(2)], -1))
        y, _ = self.rnn(tok)
        return f, y[:, -1]

    def read(self, m, s):
        if self.mode == "fast_only":
            return m
        f, sl = m
        if self.mode == "state":
            g = torch.sigmoid(self.gate(torch.cat([f, sl, s], -1)))
        else:
            g = torch.sigmoid(self.gate_p)
        return g * f + (1 - g) * sl


# ------------------------------------------------------------------------------------- F2 mixed blocks
class MixedBlocks(Arch):
    """layout "interleaved": n x (conv, local attention, MLP); "sections": n x conv, n x attention with an MLP
    after each section; "no_attention": n x (conv, conv, MLP). Local attention = causal band `band` minutes."""

    def __init__(self, spec, F, ds):
        super().__init__(spec, F, ds)
        w, n, band = int(spec["width"]), int(spec.get("n", 2)), int(spec.get("band", 16))
        lay = spec["layout"]
        self.inp = nn.Linear(F, w)
        subs: list[nn.Module] = []
        if lay == "interleaved":
            for _ in range(n):
                subs += [ConvBlock(w, 3), Attn(w, 4, band), MLPBlock(w)]
        elif lay == "sections":
            subs += [ConvBlock(w, 3) for _ in range(n)] + [MLPBlock(w)]
            subs += [Attn(w, 4, band) for _ in range(n)] + [MLPBlock(w)]
        elif lay == "no_attention":
            for _ in range(n):
                subs += [ConvBlock(w, 3), ConvBlock(w, 3), MLPBlock(w)]
        else:
            raise ValueError(lay)
        self.subs = nn.ModuleList(subs)
        self.norm = nn.LayerNorm(w)

    def market(self, x):
        z = self.inp(x)
        for b in self.subs:
            z = b(z)
        return self.norm(z[:, -1])


# --------------------------------------------------------------------------------- F3 memory and attention
class MemAttn(Arch):
    """order "alternating": GRU, attention, GRU, attention; "attn_end": GRU, GRU, attention, attention;
    "memory": GRU x n_gru (no attention). Causal full-window attention."""

    def __init__(self, spec, F, ds):
        super().__init__(spec, F, ds)
        w = int(spec["width"])
        order = spec["order"]
        self.inp = nn.Linear(F, w)
        seq = {"alternating": "GAGA", "attn_end": "GGAA", "memory": "G" * int(spec.get("n_gru", 2))}[order]
        self.subs = nn.ModuleList(GRUBlock(w) if c == "G" else Attn(w, 4) for c in seq)
        self.norm = nn.LayerNorm(w)

    def market(self, x):
        z = self.inp(x)
        for b in self.subs:
            z = b(z)
        return self.norm(z[:, -1])


# ----------------------------------------------------------------------------- F4 feature groups x time
class GroupTime(Arch):
    """Group tokens per patch: token (patch p, group g) = Linear_g(the P x n_g values of group g in patch p).
    mode "alternating": n x (time attention per group (causal over patches), group attention per patch, MLP);
    "time_only": n x (time attention, time attention, MLP); "compressed": one token per patch (Linear of all the
    patch's values), n x (time attention, time attention, MLP). Output: newest patch, mean over its group tokens ->
    Linear(width)."""

    def __init__(self, spec, F, ds):
        super().__init__(spec, F, ds)
        from .gate_models import load_groups
        import hashlib
        from pathlib import Path
        d, n, self.P = int(spec["d_token"]), int(spec.get("n", 2)), int(spec.get("patch", 8))
        self.mode = spec["mode"]
        self.T = self.W // self.P
        if self.mode == "compressed":
            self.tok = nn.Linear(F * self.P, d)
        else:
            gid = load_groups(GROUPS_FILE, hashlib.sha256(Path(GROUPS_FILE).read_bytes()).hexdigest())
            if gid.numel() != F:
                raise ValueError("group map")
            G = int(gid.max()) + 1
            order = torch.argsort(gid, stable=True)
            self.register_buffer("order", order, persistent=False)
            sizes = torch.bincount(gid, minlength=G).tolist()
            self.sizes = sizes
            self.tok = nn.ModuleList(nn.Linear(s * self.P, d) for s in sizes)
            self.G = G
            self.gpos = nn.Parameter(torch.zeros(1, 1, G, d))
            nn.init.normal_(self.gpos, std=0.02)
        self.tpos = nn.Parameter(torch.zeros(1, self.T, 1, d))
        nn.init.normal_(self.tpos, std=0.02)
        subs: list[nn.Module] = []
        for _ in range(n):
            if self.mode == "alternating":
                subs += [Attn(d, 4), Attn(d, 4, causal=False), MLPBlock(d)]
            else:
                subs += [Attn(d, 4), Attn(d, 4), MLPBlock(d)]
        self.kinds = [("t" if isinstance(b, Attn) and b.causal else "g" if isinstance(b, Attn) else "m") for b in subs]
        self.subs = nn.ModuleList(subs)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, int(spec["width"]))

    def market(self, x):                       # [N, W, F]
        N = x.shape[0]
        xp = x.reshape(N, self.T, self.P, -1)
        if self.mode == "compressed":
            z = self.tok(xp.reshape(N, self.T, -1)).unsqueeze(2) + self.tpos      # [N, T, 1, d]
        else:
            xo = xp[..., self.order]
            parts = torch.split(xo, self.sizes, dim=-1)
            z = torch.stack([lin(pt.reshape(N, self.T, -1)) for lin, pt in zip(self.tok, parts)], 2)
            z = z + self.tpos + self.gpos                                         # [N, T, G, d]
        N, T, G, d = z.shape
        for kind, b in zip(self.kinds, self.subs):
            if kind == "t":                    # over patches, per group
                z = b(z.transpose(1, 2).reshape(N * G, T, d)).reshape(N, G, T, d).transpose(1, 2)
            elif kind == "g":                  # over groups, per patch
                z = b(z.reshape(N * T, G, d)).reshape(N, T, G, d)
            else:
                z = b(z)
        return self.out(self.norm(z[:, -1].mean(1)))


# ------------------------------------------------------------------------- F5 position-dependent read
class PositionRead(Arch):
    """Market encoder: Linear + causal TCN (`levels`) + learned positions -> W history tokens. Read: "state"
    (query = MLP(state), cross-attention, 4 heads), "learned" (one learned query) or "pool" (mean of tokens);
    readout -> Linear(width). The head gets the state in every variant."""

    def __init__(self, spec, F, ds):
        super().__init__(spec, F, ds)
        w = int(spec["width"])
        self.mode = spec["read"]
        self.inp = nn.Linear(F, w)
        self.tcn = TCN(w, self.W, 3, levels=int(spec.get("levels", 3)))
        self.pos = nn.Parameter(torch.zeros(1, self.W, w))
        nn.init.normal_(self.pos, std=0.02)
        self.knorm = nn.LayerNorm(w)
        if self.mode in ("state", "learned"):
            self.kv = nn.Linear(w, 2 * w)
            self.h = 4
            if self.mode == "state":
                self.q = nn.Sequential(nn.Linear(ds, w), nn.Tanh(), nn.Linear(w, w))
                self.state_dependent = True
            else:
                self.q0 = nn.Parameter(torch.zeros(w))
                nn.init.normal_(self.q0, std=0.02)
        elif self.mode != "pool":
            raise ValueError(self.mode)
        self.out = nn.Linear(w, w)

    def market(self, x):
        z = self.tcn(self.inp(x).transpose(1, 2)).transpose(1, 2) + self.pos
        return self.knorm(z)

    def read(self, m, s):
        if self.mode == "pool":
            return self.out(m.mean(1))
        N, T, w = m.shape
        k, v = self.kv(m).view(N, T, 2, self.h, w // self.h).permute(2, 0, 3, 1, 4)
        q = self.q(s) if self.mode == "state" else self.q0.expand(N, w)
        q = q.view(N, self.h, 1, w // self.h)
        y = Fn.scaled_dot_product_attention(q, k, v)
        return self.out(y.reshape(N, w))


# --------------------------------------------------------------------------------- F6 mixture of experts
class Experts(Arch):
    """Branches on a shared Linear(F, w_b): TCN (receptive field >= W), GRU, one causal attention block (newest
    token); each -> Linear(width). mix "router": softmax weights from MLP(x_t) (current minute only); "fixed":
    softmax of learned constants. mix "single": one wider encoder of kind spec["single"] instead (matched size)."""

    def __init__(self, spec, F, ds):
        super().__init__(spec, F, ds)
        wb, w = int(spec["branch_width"]), int(spec["width"])
        self.mix = spec["mix"]
        if self.mix == "single":
            kind = spec["single"]
            self.single = {"gru": GRUEnc, "tcn": TCNEnc}[kind]({"window": self.W, "width": wb}, F, ds)
            self.proj = nn.Linear(wb, w)
            return
        self.inp = nn.Linear(F, wb)
        self.tcn = TCN(wb, self.W, 3)
        self.rnn = nn.GRU(wb, wb, batch_first=True)
        self.pos = nn.Parameter(torch.zeros(1, self.W, wb))
        nn.init.normal_(self.pos, std=0.02)
        self.att = nn.Sequential(Attn(wb, 4), MLPBlock(wb))
        self.anorm = nn.LayerNorm(wb)
        self.proj = nn.ModuleList(nn.Linear(wb, w) for _ in range(3))
        if self.mix == "router":
            self.router = nn.Sequential(nn.LayerNorm(F), nn.Linear(F, 32), nn.Tanh(), nn.Linear(32, 3))
        elif self.mix == "fixed":
            self.logit = nn.Parameter(torch.zeros(3))
        else:
            raise ValueError(self.mix)

    def market(self, x):
        if self.mix == "single":
            return self.proj(self.single.market(x))
        h = self.inp(x)
        b0 = self.tcn(h.transpose(1, 2))[:, :, -1]
        b1 = self.rnn(h)[0][:, -1]
        b2 = self.anorm(self.att(h + self.pos)[:, -1])
        br = torch.stack([p(b) for p, b in zip(self.proj, (b0, b1, b2))], 1)     # [N, 3, w]
        if self.mix == "router":
            wts = torch.softmax(self.router(x[:, -1]), -1)
        else:
            wts = torch.softmax(self.logit, -1).expand(x.shape[0], 3)
        return (wts.unsqueeze(-1) * br).sum(1)

    def router_weights(self, x):
        return torch.softmax(self.router(x[:, -1]), -1) if self.mix == "router" else None


CLASSES = {"mlp_w1": MLPW1, "gru": GRUEnc, "tcn": TCNEnc, "transformer": TFEnc, "parallel_scales": ParallelScales,
           "mixed_blocks": MixedBlocks, "mem_attn": MemAttn, "group_time": GroupTime, "position_read": PositionRead,
           "experts": Experts}


def build(spec: dict, F: int, ds: int) -> Arch:
    return CLASSES[spec["arch"]](spec, F, ds)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ------------------------------------------------------------------------------------------ the 24 specs
def base_specs() -> list[dict]:
    """Specs before width matching. `match` = name of the full hybrid whose parameter count the free width of this
    control is matched to (mechanism unchanged); None = fixed."""
    W = 64
    S = []

    def add(name, family, role, spec, match=None):
        S.append({"name": name, "family": family, "role": role, "match": match, "spec": {"window": W, **spec}})

    add("b_mlp", "baseline", "baseline", {"arch": "mlp_w1", "window": 1, "width": 128, "layers": 2})
    add("b_gru", "baseline", "baseline", {"arch": "gru", "width": 128, "layers": 1})
    add("b_tcn", "baseline", "baseline", {"arch": "tcn", "width": 128, "kernel": 3})
    add("b_tf", "baseline", "baseline", {"arch": "transformer", "width": 64, "blocks": 1})
    add("c_mlp_big", "strong_control", "strong_control", {"arch": "mlp_w1", "window": 1, "width": 256, "layers": 3})
    add("c_tcn_wide", "strong_control", "strong_control", {"arch": "tcn", "width": 192, "kernel": 3})
    add("ps_h", "parallel_scales", "hybrid", {"arch": "parallel_scales", "width": 128, "fusion": "state"})
    add("ps_fixed", "parallel_scales", "control", {"arch": "parallel_scales", "width": 128, "fusion": "fixed"})
    add("ps_fast", "parallel_scales", "control", {"arch": "parallel_scales", "width": 128, "fusion": "fast_only"},
        match="ps_h")
    add("mb_h", "mixed_blocks", "hybrid", {"arch": "mixed_blocks", "width": 128, "layout": "interleaved"})
    add("mb_sections", "mixed_blocks", "control", {"arch": "mixed_blocks", "width": 128, "layout": "sections"})
    add("mb_noattn", "mixed_blocks", "control", {"arch": "mixed_blocks", "width": 128, "layout": "no_attention"},
        match="mb_h")
    add("ma_h", "mem_attn", "hybrid", {"arch": "mem_attn", "width": 128, "order": "alternating"})
    add("ma_end", "mem_attn", "control", {"arch": "mem_attn", "width": 128, "order": "attn_end"})
    add("ma_mem", "mem_attn", "control", {"arch": "mem_attn", "width": 128, "order": "memory", "n_gru": 2},
        match="ma_h")
    add("gt_h", "group_time", "hybrid", {"arch": "group_time", "width": 128, "d_token": 64, "mode": "alternating"})
    add("gt_time", "group_time", "control", {"arch": "group_time", "width": 128, "d_token": 64, "mode": "time_only"})
    add("gt_comp", "group_time", "control", {"arch": "group_time", "width": 128, "d_token": 64, "mode": "compressed"},
        match="gt_h")
    add("pr_h", "position_read", "hybrid", {"arch": "position_read", "width": 128, "read": "state"})
    add("pr_learned", "position_read", "control", {"arch": "position_read", "width": 128, "read": "learned"})
    add("pr_pool", "position_read", "control", {"arch": "position_read", "width": 128, "read": "pool"})
    add("moe_h", "experts", "hybrid", {"arch": "experts", "width": 128, "branch_width": 64, "mix": "router"})
    add("moe_fixed", "experts", "control", {"arch": "experts", "width": 128, "branch_width": 64, "mix": "fixed"})
    add("moe_single", "experts", "control", {"arch": "experts", "width": 128, "branch_width": 64, "mix": "single",
                                             "single": "gru"}, match="moe_h")
    return S


MATCH_KEY = {"ps_fast": "width", "mb_noattn": "width", "ma_mem": "width", "gt_comp": "d_token",
             "moe_single": "branch_width"}


def matched_specs(F: int, ds: int) -> list[dict]:
    """Width matching of the `match` controls (free width in steps of 8 / 4 heads, closest parameter count to the
    hybrid's; encoder only, head excluded) and the parameter count of every encoder."""
    S = base_specs()
    by = {s["name"]: s for s in S}
    for s in S:
        s["params"] = n_params(build(s["spec"], F, ds))
    for s in S:
        if s["match"] is None:
            continue
        target = by[s["match"]]["params"]
        key = MATCH_KEY[s["name"]]
        best = None
        for w in range(32, 513, 8):
            sp = dict(s["spec"], **{key: w})
            if key == "width" and sp["arch"] in ("mixed_blocks", "mem_attn") and w % 4:
                continue
            p = n_params(build(sp, F, ds))
            if best is None or abs(p - target) < abs(best[1] - target):
                best = (w, p)
        s["spec"][key] = best[0]
        s["params"] = best[1]
        s["match_target_params"] = target
    return S
