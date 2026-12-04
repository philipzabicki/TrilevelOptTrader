"""Policy / value networks of the window study (rl_window_hpo_v1): MLP, GRU, TCN and Transformer over a window of W
minutes of market features plus the own account state.

Inputs (TensorDict keys):
  feat_idx  int64 [N]      row r of the shared standardised feature table = last row available at the observation
  account   float32 [N, 24] own account / position / SL-TP fields (engine account block without episode_progress)
The window rows r-W+1 .. r (oldest -> newest) are gathered on the device from ONE copy of the table (FeatureWindow);
rollouts store only r. The table is held outside the module tree (not a parameter or buffer): checkpoints contain the
weights only, and the loss' functional parameter copies never touch it.
"""
from __future__ import annotations

import math

import torch
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl.modules import ProbabilisticActor, ValueOperator

from .train import FactoredMaskedCategorical, head_keys, mask_keys

ACCOUNT_DIM = 24


class FeatureWindow:
    """One standardised feature table on the device; window(idx, W) -> [N, W, F]."""

    def __init__(self, X: torch.Tensor):
        self.X = X
        self.F = int(X.shape[1])
        self._offs: dict[int, torch.Tensor] = {}

    def window(self, idx: torch.Tensor, W: int) -> torch.Tensor:
        off = self._offs.get(W)
        if off is None or off.device != idx.device:
            off = torch.arange(-W + 1, 1, device=idx.device, dtype=torch.int64)
            self._offs[W] = off
        rows = idx.reshape(-1, 1) + off
        return self.X[rows]


class _Holder:
    """Keeps the FeatureWindow out of nn.Module registration."""

    def __init__(self, fw: FeatureWindow | None):
        self.fw = fw


def tcn_levels(W: int, k: int) -> int:
    """Smallest number of dilated levels (dilations 1, 2, 4, ...) whose receptive field 1 + (k-1)(2^L - 1) >= W."""
    if W <= 1:
        return 1
    return max(1, math.ceil(math.log2((W - 1) / (k - 1) + 1)))


class CausalConvBlock(nn.Module):
    def __init__(self, width: int, k: int, dilation: int):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(width, width, k, dilation=dilation)
        self.act = nn.GELU()

    def forward(self, x):                      # [N, C, W]
        y = self.conv(nn.functional.pad(x, (self.pad, 0)))
        return x + self.act(y)


class Encoder(nn.Module):
    """Window encoder of a sequence family -> [N, width] (the newest minute's representation)."""

    def __init__(self, family: str, F: int, W: int, width: int, p: dict):
        super().__init__()
        self.family, self.W = family, W
        self.inp = nn.Linear(F, width)
        if family == "gru":
            self.rnn = nn.GRU(width, width, num_layers=int(p["gru_layers"]), batch_first=True)
        elif family == "tcn":
            k = int(p["tcn_kernel"])
            L = tcn_levels(W, k)
            self.blocks = nn.ModuleList(CausalConvBlock(width, k, 2 ** i) for i in range(L))
            self.receptive_field = 1 + (k - 1) * (2 ** L - 1)
        elif family == "transformer":
            self.pos = nn.Parameter(torch.zeros(1, W, width))
            nn.init.normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(width, int(p.get("transformer_heads", 4)), 2 * width, dropout=0.0,
                                               activation="gelu", batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, int(p["transformer_blocks"]), enable_nested_tensor=False)
            self.norm = nn.LayerNorm(width)
        else:
            raise ValueError(family)

    def forward(self, x):                      # [N, W, F]
        h = self.inp(x)
        if self.family == "gru":
            out, _ = self.rnn(h)
            return out[:, -1]
        if self.family == "tcn":
            return self._tcn_pruned(h.transpose(1, 2))
        return self._tf_last(h + self.pos)

    def _tf_last(self, z):
        """Pre-LN encoder; the last block computes only the newest minute's token (its attention reads every token's
        keys / values): the same function as running the whole last block and taking the newest token."""
        layers = self.tf.layers
        for lay in layers[:-1]:
            z = lay(z)
        lay = layers[-1]
        y = lay.norm1(z)
        a = lay.self_attn(y[:, -1:], y, y, need_weights=False)[0]
        x = z[:, -1:] + lay.dropout1(a)
        x = x + lay._ff_block(lay.norm2(x))
        return self.norm(x[:, 0])

    def tf_full(self, h):                      # reference (tests)
        return self.norm(self.tf(h + self.pos)[:, -1])

    def _tcn_plan(self, device):
        """Per level: the output positions the newest minute depends on, their k input positions (index into the
        previous level's positions; the extra index = zero padding) and the residual input position."""
        key = str(device)
        if getattr(self, "_plan_key", None) == key:
            return self._plan
        W = self.W
        k = self.blocks[0].conv.kernel_size[0]
        need = [[W - 1]]
        for blk in reversed(self.blocks):
            d = blk.conv.dilation[0]
            nxt = sorted({p - m * d for p in need[0] for m in range(k) if p - m * d >= 0} | set(need[0]))
            need.insert(0, nxt)
        plan = []
        for li, blk in enumerate(self.blocks):
            d = blk.conv.dilation[0]
            prev = {p: i for i, p in enumerate(need[li])}
            pad = len(need[li])
            out = need[li + 1]
            # Conv1d weight[:, :, j] multiplies x[p - (k - 1 - j) * d] (left padding (k - 1) * d)
            g = [[prev.get(p - (k - 1 - j) * d, pad) if p - (k - 1 - j) * d >= 0 else pad for j in range(k)]
                 for p in out]
            r = [prev[p] for p in out]
            plan.append((torch.tensor(g, dtype=torch.int64, device=device),
                         torch.tensor(r, dtype=torch.int64, device=device)))
        self._plan = (torch.tensor(need[0], dtype=torch.int64, device=device), plan)
        self._plan_key = key
        return self._plan

    def _tcn_grid(self) -> list[int]:
        """n[l] = number of positions of level l the newest minute depends on. They form a grid of step
        2^l ending at W - 1 (level 0 = input projection, step 1), so level l+1 is a stride-2 convolution of level l's
        grid with the same weights (dilation 1 on the grid)."""
        if getattr(self, "_grid", None) is None:
            k = self.blocks[0].conv.kernel_size[0]
            L = len(self.blocks)
            n = [0] * (L + 1)
            n[L] = 1
            for lv in range(L, 0, -1):
                d = 2 ** (lv - 1)
                n[lv - 1] = 1 + min((n[lv] - 1) * 2 + (k - 1), (self.W - 1) // d)
            self._grid = n
        return self._grid

    def _tcn_pruned(self, z):                  # [N, C, W] -> [N, C]: same function as the full causal TCN
        n = self._tcn_grid()
        k = self.blocks[0].conv.kernel_size[0]
        z = z[:, :, self.W - n[0]:]
        for lv, blk in enumerate(self.blocks, start=1):
            pad = 2 * n[lv] + k - 2 - n[lv - 1]
            x = nn.functional.pad(z, (pad, 0)) if pad >= 0 else z[:, :, -pad:]
            y = nn.functional.conv1d(x, blk.conv.weight, blk.conv.bias, stride=2)
            res = z[:, :, n[lv - 1] - 2 * n[lv] + 1::2]
            z = res + blk.act(y)
        return z[:, :, -1]

    def tcn_full(self, h):                     # reference (tests): every position at every level
        z = h.transpose(1, 2)
        for b in self.blocks:
            z = b(z)
        return z[:, :, -1]


class Net(nn.Module):
    """Actor (out = sum of the action element sizes, split into logits) or critic (out = 1)."""

    def __init__(self, p: dict, F: int, sizes: list[int], holder: _Holder):
        super().__init__()
        self.p, self.sizes, self.holder = p, sizes, holder
        fam, W, width = p["family"], int(p["window"]), int(p["width"])
        self.family, self.W = fam, W
        out = sum(sizes)
        if fam == "mlp":
            d = W * F + ACCOUNT_DIM
            layers: list[nn.Module] = [nn.LayerNorm(d)]
            for i in range(int(p["mlp_layers"])):
                layers += [nn.Linear(d if i == 0 else width, width), nn.Tanh()]
            layers.append(nn.Linear(width, out))
            self.mlp = nn.Sequential(*layers)
        else:
            if fam == "enc":           # gate x short-history study (gate_models): 64-D market representation
                from .gate_models import MarketEncoder
                self.enc = MarketEncoder(F, p)
                edim = self.enc.out_dim
            elif fam == "arch":        # architecture study (arch_models): encoder + its fusion with the account
                from .arch_models import build as build_arch
                if int(p["arch_spec"]["window"]) != W:
                    raise ValueError("arch_spec window != params window")
                self.enc = build_arch(p["arch_spec"], F, ACCOUNT_DIM)
                edim = self.enc.out_dim
            else:
                self.enc = Encoder(fam, F, W, width, p)
                edim = width
            self.acc_norm = nn.LayerNorm(ACCOUNT_DIM)
            self.head = nn.Sequential(nn.Linear(edim + ACCOUNT_DIM, width), nn.Tanh(), nn.Linear(width, out))

    def features(self, feat_idx):
        return self.holder.fw.window(feat_idx, self.W)

    def raw(self, feat_idx, account):
        x = self.features(feat_idx)
        if self.family == "mlp":
            return self.mlp(torch.cat([x.reshape(x.shape[0], -1), account], -1))
        if self.family == "arch":
            a = self.acc_norm(account)
            e = self.enc.read(self.enc.market(x), a)
            return self.head(torch.cat([e, a], -1))
        e = self.enc(x)
        return self.head(torch.cat([e, self.acc_norm(account)], -1))

    def forward(self, feat_idx, account):
        lead = feat_idx.shape
        y = self.raw(feat_idx.reshape(-1), account.reshape(-1, ACCOUNT_DIM)).float()
        y = y.reshape(*lead, y.shape[-1])
        if len(self.sizes) == 1:
            return y
        return tuple(torch.split(y, self.sizes, dim=-1))


def build(p: dict, F: int, n_actions: int, n_lev: int, n_sl: int, n_tp: int, fw: FeatureWindow | None, device):
    """ProbabilisticActor + ValueOperator sharing one FeatureWindow holder (set holder.fw to swap the table)."""
    holder = _Holder(fw)
    heads = head_keys(n_sl)
    actor_net = Net(p, F, [n_actions, n_lev] + ([n_sl, n_tp] if n_sl else []), holder)
    mod = TensorDictModule(actor_net, in_keys=["feat_idx", "account"], out_keys=[f"{h}logits" for h in heads])
    in_keys = {}
    for h, mk in zip(heads, mask_keys(n_sl)):
        in_keys[f"{h}logits"] = f"{h}logits"
        in_keys[f"{h}mask" if h else "mask"] = mk
    actor = ProbabilisticActor(mod, in_keys=in_keys, out_keys=["action"], distribution_class=FactoredMaskedCategorical,
                               return_log_prob=True).to(device)
    critic = ValueOperator(Net(p, F, [1], holder), in_keys=["feat_idx", "account"]).to(device)
    return actor, critic, holder


def build_cont(p: dict, F: int, sp: dict, fw: FeatureWindow | None, device):
    """Continuous action space (cont_action): same networks, actor heads = 4 order + lev_max leverage + 3 SL + 3 TP
    logits and three (alpha, beta) pairs; distribution HybridActionDist."""
    from . import cont_action as CA
    holder = _Holder(fw)
    actor_net = Net(p, F, CA.sizes(sp), holder)
    mod = TensorDictModule(actor_net, in_keys=["feat_idx", "account"], out_keys=list(CA.HEADS))
    in_keys = {h: h for h in CA.HEADS}
    in_keys.update(CA.MASKS)
    actor = ProbabilisticActor(mod, in_keys=in_keys, out_keys=["action"], distribution_class=CA.HybridActionDist,
                               return_log_prob=True).to(device)
    critic = ValueOperator(Net(p, F, [1], holder), in_keys=["feat_idx", "account"]).to(device)
    return actor, critic, holder


def build_any(st_or_p: dict, F: int, dims, fw: FeatureWindow | None, device, cont_spec: dict | None = None):
    """Discrete build (dims = (A, n_lev, n_sl, n_tp)) or continuous build (cont_spec given)."""
    if cont_spec is not None:
        return build_cont(st_or_p, F, cont_spec, fw, device)
    return build(st_or_p, F, *dims, fw, device)


def n_params(m: nn.Module) -> int:
    return sum(x.numel() for x in m.parameters())
