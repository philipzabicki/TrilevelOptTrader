"""Ensemble primitives: E independent copies of one network trained at once (one training seed per member).

Every parameter has the leading member axis E. Activations are (E, ...): member e only ever reads parameters [e] and
its own inputs, so the members never mix:
  * the loss is the SUM over members of each member's own mean loss, so the gradient of member e equals the
    gradient of that member trained alone;
  * gradient clipping uses each member's own norm (torch's clip_grad_norm_ would couple the members through one
    global norm);
  * AdamW keeps per-member step counters; a member whose loss or gradient is not finite skips its update (moments,
    weights and step count unchanged), exactly what skipping opt.step() does for a single network, while the other
    members are updated.
Initialisation: member e is initialised from torch.Generator(seed_e) only, visiting the modules and their parameters
in a fixed order on the CPU, so a member's initial weights depend on its seed alone (not on E or the other seeds).
Dropout masks are drawn for the whole (E, ...) tensor, so with dropout > 0 a member's mask stream depends on the set of
members; with dropout 0 member e trains exactly as the same network alone (tests/test_nets2.py, float tolerance)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------------------- init helpers
def _u(shape, bound, g):
    return (torch.rand(shape, generator=g, dtype=torch.float64) * 2.0 - 1.0).mul_(bound).float()


def _n(shape, std, g):
    return (torch.randn(shape, generator=g, dtype=torch.float64) * std).float()


def _set(p: torch.Tensor, e: int, v: torch.Tensor):
    with torch.no_grad():
        p[e].copy_(v.to(p.device, p.dtype))


class EnsModule(nn.Module):
    """A module whose parameters carry the member axis. init_member(e, g) initialises slice e from generator g."""

    def init_member(self, e: int, g: torch.Generator):
        pass


def initialize(model: nn.Module, seeds) -> None:
    """Member e <- generator(seed e); every EnsModule in model.modules() order."""
    for e, s in enumerate(seeds):
        g = torch.Generator().manual_seed(int(s))
        for m in model.modules():
            if isinstance(m, EnsModule):
                m.init_member(e, g)


def bc(p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Parameter (E, *s) viewed to broadcast against x (E, ..., *s)."""
    return p.view(p.shape[0], *([1] * (x.dim() - p.dim())), *p.shape[1:])


# --------------------------------------------------------------------------------------------------- layers
class Linear(EnsModule):
    """y = x W_e + b_e for x (E, ..., i); W (E, i, o). Initialised as torch.nn.Linear (uniform +-1/sqrt(i) for
    weight and bias) unless init='xavier' (xavier uniform weight, zero bias) or init='zero'."""

    def __init__(self, E: int, i: int, o: int, bias: bool = True, init: str = "torch"):
        super().__init__()
        self.i, self.o, self.kind = int(i), int(o), init
        self.weight = nn.Parameter(torch.empty(E, i, o))
        self.bias = nn.Parameter(torch.empty(E, o)) if bias else None

    def init_member(self, e, g):
        if self.kind == "torch":
            b = 1.0 / math.sqrt(self.i)
            _set(self.weight, e, _u((self.i, self.o), b, g))
            if self.bias is not None:
                _set(self.bias, e, _u((self.o,), b, g))
        elif self.kind == "xavier":
            _set(self.weight, e, _u((self.i, self.o), math.sqrt(6.0 / (self.i + self.o)), g))
            if self.bias is not None:
                _set(self.bias, e, torch.zeros(self.o))
        elif self.kind == "zero":
            _set(self.weight, e, torch.zeros(self.i, self.o))
            if self.bias is not None:
                _set(self.bias, e, torch.zeros(self.o))
        else:
            raise ValueError(self.kind)

    def forward(self, x):
        E, lead = x.shape[0], x.shape[1:-1]
        x2 = x.reshape(E, -1, self.i)
        y = torch.bmm(x2, self.weight) if self.bias is None else torch.baddbmm(self.bias[:, None, :], x2, self.weight)
        return y.view(E, *lead, self.o)


class Norm(EnsModule):
    """LayerNorm ('ln', weight + bias) or RMSNorm ('rms', weight) over the last axis, per member."""

    def __init__(self, E: int, d: int, kind: str = "ln", eps: float = 1e-5):
        super().__init__()
        if kind not in ("ln", "rms"):
            raise ValueError(kind)
        self.kind, self.d, self.eps = kind, int(d), float(eps)
        self.weight = nn.Parameter(torch.ones(E, d))
        self.bias = nn.Parameter(torch.zeros(E, d)) if kind == "ln" else None

    def init_member(self, e, g):
        _set(self.weight, e, torch.ones(self.d))
        if self.bias is not None:
            _set(self.bias, e, torch.zeros(self.d))

    def forward(self, x):
        if self.kind == "ln":
            y = F.layer_norm(x, (self.d,), eps=self.eps)
            return y * bc(self.weight, y) + bc(self.bias, y)
        y = F.rms_norm(x, (self.d,), eps=self.eps)
        return y * bc(self.weight, y)


class Drop(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        p = float(p)
        if not 0.0 <= p < 1.0:
            raise ValueError(f"dropout {p}")
        self.p = p

    def forward(self, x):
        return x if self.p == 0.0 or not self.training else F.dropout(x, self.p, True)


def act_fn(name: str):
    return {"GELU": F.gelu, "SiLU": F.silu, "ReLU": F.relu, "Tanh": torch.tanh}[name]


# --------------------------------------------------------------------------------------------------- optimisation
def member_sq_norms(tensors) -> torch.Tensor:
    """(E,) sum of squares of the member slices of all tensors (float32)."""
    tot = None
    for t in tensors:
        s = t.float().pow(2).reshape(t.shape[0], -1).sum(1)
        tot = s if tot is None else tot + s
    return tot


class EnsAdamW:
    """AdamW (decoupled weight decay, torch formula) over member-axis parameters with per-member clipping, per-member
    step counters and per-member skipping of non-finite steps. step(member_loss) -> per-member diagnostics.
        p *= 1 - lr wd;  m = lerp(m, g, 1 - b1);  v = b2 v + (1 - b2) g^2
        p -= (lr / (1 - b1^t)) * m / (sqrt(v) / sqrt(1 - b2^t) + eps)
    The parameters (and their gradients) are moved into one flat buffer, each parameter a contiguous (E, n) block, so
    a step is a fixed handful of kernels over the buffer, whatever the number of parameters; per-member scalars reach
    the elements through a gather by the element's member index. Call it before the first forward: the parameters'
    .data and .grad become views of the buffers (zero_grad zeroes the gradient buffer, autograd accumulates in place)."""

    def __init__(self, params, lr: float, betas=(0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.0,
                 clip: float | None = None, no_decay=(), decoupled: bool = True):
        """params: tensors, or groups [{"params": [...], "lr": x}] whose lr multiplies the schedule value lr (a group
        lr is relative to it: effective step = lr * group lr; with groups pass lr=1.0 for absolute group rates).
        decoupled=False: torch.optim.Adam's coupled L2 (g += wd p before the moments) instead of AdamW's decay."""
        params = list(params)
        groups = params if params and isinstance(params[0], dict) else [{"params": params, "lr": 1.0}]
        rel = {}
        for gr in groups:
            for p in gr["params"]:
                rel[id(p)] = float(gr.get("lr", 1.0))
        self.params = [p for gr in groups for p in gr["params"] if p.requires_grad]
        self.decoupled = bool(decoupled)
        if not self.params:
            raise ValueError("no parameters")
        self.E = int(self.params[0].shape[0])
        if any(int(p.shape[0]) != self.E for p in self.params):
            raise ValueError("every parameter needs the member axis E first")
        dev, dt = self.params[0].device, self.params[0].dtype
        nd = {id(p) for p in no_decay}
        sizes = [p.numel() for p in self.params]
        N = sum(sizes)
        self.P = torch.empty(N, device=dev, dtype=dt)
        self.G = torch.zeros(N, device=dev, dtype=dt)
        mid, dec, lrel, off = [], [], [], 0
        self.member_views = []                                              # gradient slices per (param, member)
        for p, n in zip(self.params, sizes):
            self.P[off:off + n].copy_(p.detach().reshape(-1))
            p.data = self.P[off:off + n].view(p.shape)
            p.grad = self.G[off:off + n].view(p.shape)
            per = n // self.E
            mid.append(torch.arange(self.E, device=dev).repeat_interleave(per))
            dec.append(torch.full((n,), 0.0 if id(p) in nd else 1.0, device=dev, dtype=dt))
            lrel.append(torch.full((n,), rel[id(p)], device=dev, dtype=dt))
            self.member_views += [self.G[off + e * per: off + (e + 1) * per] for e in range(self.E)]
            off += n
        self.mid = torch.cat(mid)
        self.decay = torch.cat(dec)
        self.lr_rel = torch.cat(lrel)
        self._lr0, self.b1, self.b2, self.eps, self.wd = float(lr), float(betas[0]), float(betas[1]), float(eps), \
            float(weight_decay)
        self.clip = None if clip is None else float(clip)
        self.M = torch.zeros_like(self.P)
        self.V = torch.zeros_like(self.P)
        self.t = torch.zeros(self.E, device=dev, dtype=torch.float32)
        self.lr_t = torch.tensor(self._lr0, device=dev, dtype=torch.float32)   # a tensor: a compiled step never
                                                                              # recompiles when the LR changes

    @property
    def lr(self) -> float:
        return float(self.lr_t)

    @lr.setter
    def lr(self, v: float):
        if hasattr(self, "lr_t"):
            self.lr_t.fill_(float(v))
        else:
            self._lr0 = float(v)

    def zero_grad(self):
        self.G.zero_()

    def member_grad_norms(self) -> torch.Tensor:
        n = torch.stack(torch._foreach_norm(self.member_views)).view(-1, self.E)
        return n.float().pow(2).sum(0).sqrt()

    @torch.no_grad()
    def step(self, member_loss: torch.Tensor | None = None) -> dict:
        gn = self.member_grad_norms()                                       # (E,) pre-clip norm
        ok = torch.isfinite(gn)
        if member_loss is not None:
            ok &= torch.isfinite(member_loss.detach().float())
        okf = ok.float()
        coef = torch.clamp(self.clip / (gn + 1e-6), max=1.0) if self.clip is not None else torch.ones_like(gn)
        self.t += okf
        tt = torch.clamp(self.t, min=1.0)
        tab = torch.stack([okf,                                             # 0 update gate
                           torch.where(ok, coef, 0.0),                       # 1 gradient scale
                           (1.0 - self.b1) * okf,                            # 2 lerp weight of m
                           self.lr_t / (1.0 - self.b1 ** tt) * okf,          # 3 step size
                           torch.sqrt(1.0 - self.b2 ** tt)]).to(self.P.dtype)  # 4 bias correction of v
        el = tab[:, self.mid]                                               # (5, N)
        g = torch.where(el[0] > 0, self.G * el[1], 0.0)
        if self.wd and self.decoupled:
            self.P.mul_(1.0 - (self.lr_t * self.wd) * self.lr_rel * self.decay * el[0])
        elif self.wd:
            g = g + torch.where(el[0] > 0, self.wd * self.decay * self.P, 0.0)
        self.M.lerp_(g, el[2])
        self.V.add_(el[0] * ((self.b2 - 1.0) * self.V + (1.0 - self.b2) * g * g))
        denom = (self.V.sqrt() / el[4]).add_(self.eps)
        self.P.addcdiv_(self.M * el[3] * self.lr_rel, denom, value=-1.0)
        return {"grad_norm": gn, "ok": ok}

    def state_dict(self) -> dict:
        return {"M": self.M, "V": self.V, "t": self.t, "lr": self.lr}

    def load_state_dict(self, sd: dict):
        self.M.copy_(sd["M"])
        self.V.copy_(sd["V"])
        self.t.copy_(sd["t"])
        self.lr = float(sd["lr"])

def member_state(model: nn.Module, e: int) -> dict:
    """The weights of member e (each tensor's slice [e]) — for saving one member's checkpoint."""
    return {k: v[e].detach().clone() for k, v in model.state_dict().items()}


def load_member(model: nn.Module, e: int, state: dict):
    sd = model.state_dict()
    with torch.no_grad():
        for k, v in state.items():
            sd[k][e].copy_(v)
