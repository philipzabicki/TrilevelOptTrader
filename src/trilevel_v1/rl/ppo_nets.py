"""Actor and critic networks of the PPO study (configs/rl_ppo_study_v1.json): each network has its own family and window.

Input of both networks (TensorDict keys, as in hpo_models):
  feat_idx  int64 [N]      row r of the t136 signal table = last features2 row available at the observation
  account   float32 [N, 24] own account / position / SL-TP fields (engine account block without episode_progress)
The signal table holds the 87 values of the frozen t136 (last TCN block) per features2 row, standardised; a network with
window W reads rows r-W+1 .. r (oldest -> newest). The raw 354 market features never enter these networks (they only
fed t136 when its vectors were computed).

Families (spec keys):
  mlp          flattened window [W * 87] + account -> LayerNorm over the whole input -> hidden layers -> output
               (layers 1-3, units per layer, one activation)
  gru          GRU over the window (input 87, hidden size, 1-2 layers, zero initial state at the oldest minute)
  tcn          1x1 input projection 87 -> C, then 1-3 residual causal convolution blocks (kernel k, dilation 2^i, GELU)
  transformer  linear 87 -> d + learned positions, 1-2 pre-LN causal blocks (heads, FFN 2x / 4x d, GELU), final LN
The sequence families read the newest minute's representation, concatenate the LayerNorm-ed account state and apply a
head with 0 or 1 hidden layer (units, activation).

  n155         stage-3 PPO pilot (configs/rl_ppo_n155_pilot_v1.json): the TRANSFORMER encoder of netsearch5_v1 trial n155
               (extopt.netsearch_nets.TransformerEncoder: Linear(F, d) + learned positions, pre-LN causal blocks, LN,
               last token -> Linear(d, 128), its initialisation) with every dropout 0 (user 2026-12-10); input = the
               155 standardised t77 columns of the window; head as the n155 head with the account appended:
               concat(z 128, LayerNorm(account)) -> Linear(152, 128) -> head activation -> Linear(128, out)
"""
from __future__ import annotations

import torch
from tensordict.nn import TensorDictModule
from torch import nn
from torchrl.modules import ProbabilisticActor, ValueOperator

from . import cont_action as CA

ACCOUNT_DIM = 24
ACTS = {"tanh": nn.Tanh, "relu": nn.ReLU, "silu": nn.SiLU, "gelu": nn.GELU}


class SignalTable:
    """One standardised signal table on the device; window(idx, W) -> [N, W, F]."""

    def __init__(self, X: torch.Tensor):
        self.X = X
        self.F = int(X.shape[1])
        self._offs: dict[tuple, torch.Tensor] = {}

    def window(self, idx: torch.Tensor, W: int) -> torch.Tensor:
        key = (W, idx.device)
        off = self._offs.get(key)
        if off is None:
            off = torch.arange(-W + 1, 1, device=idx.device, dtype=torch.int64)
            self._offs[key] = off
        return self.X[idx.reshape(-1, 1) + off]


class _Holder:
    """Keeps the table out of nn.Module registration (checkpoints contain weights only)."""

    def __init__(self, tab: SignalTable | None):
        self.tab = tab


class CausalBlock(nn.Module):
    def __init__(self, C: int, k: int, dilation: int):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(C, C, k, dilation=dilation)
        self.act = nn.GELU()

    def forward(self, x):                      # [N, C, W]
        return x + self.act(self.conv(nn.functional.pad(x, (self.pad, 0))))


def tcn_receptive_field(blocks: int, k: int) -> int:
    return 1 + (k - 1) * (2 ** blocks - 1)


class Net(nn.Module):
    """One network (actor: out = action head sizes; critic: out = [1])."""

    def __init__(self, spec: dict, F: int, sizes: list[int], holder: _Holder):
        super().__init__()
        self.spec, self.sizes, self.holder = dict(spec), list(sizes), holder
        fam, W = spec["family"], int(spec["window"])
        self.family, self.W = fam, W
        out = sum(sizes)
        if fam == "n155":
            from ..extopt import netsearch_nets as NS
            a = spec["arch"]
            if a["family"] != "TRANSFORMER" or int(a["window"]) != W:
                raise ValueError("n155 spec: TRANSFORMER arch with the spec window expected")
            self.enc = NS.TransformerEncoder(F, W, int(a["dim"]), int(a["heads"]), int(a["layers"]),
                                             int(a["ff_mult"]), a["act"], 0.0, 0.0, 0.0)
            self.acc_norm = nn.LayerNorm(ACCOUNT_DIM)
            hact = {"ReLU": nn.ReLU, "SiLU": nn.SiLU, "GELU": nn.GELU}[a["head_act"]]
            self.head = nn.Sequential(nn.Linear(NS.D_Z + ACCOUNT_DIM, NS.HEAD_HIDDEN), hact(),
                                      nn.Linear(NS.HEAD_HIDDEN, out))
            # frozen encoder (n155 study v2): no gradient, weights stay as loaded (stage-2 weights)
            self.enc_frozen = bool(spec.get("freeze_encoder", False))
            if self.enc_frozen:
                self.enc.requires_grad_(False)
            return
        if fam == "mlp":
            d = W * F + ACCOUNT_DIM
            act = ACTS[spec["act"]]
            layers: list[nn.Module] = [nn.LayerNorm(d)]
            for u in spec["units"]:
                layers += [nn.Linear(d, int(u)), act()]
                d = int(u)
            layers.append(nn.Linear(d, out))
            self.mlp = nn.Sequential(*layers)
            return
        if fam == "gru":
            h = int(spec["hidden"])
            self.rnn = nn.GRU(F, h, num_layers=int(spec["layers"]), batch_first=True)
            edim = h
        elif fam == "tcn":
            C, k = int(spec["channels"]), int(spec["kernel"])
            self.proj = nn.Conv1d(F, C, 1)
            self.blocks = nn.ModuleList(CausalBlock(C, k, 2 ** i) for i in range(int(spec["blocks"])))
            edim = C
        elif fam == "transformer":
            d = int(spec["width"])
            self.inp = nn.Linear(F, d)
            self.pos = nn.Parameter(torch.zeros(1, W, d))
            nn.init.normal_(self.pos, std=0.02)
            self.layers = nn.ModuleList(
                nn.TransformerEncoderLayer(d, int(spec["heads"]), int(spec["ffn"]) * d, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True) for _ in range(int(spec["blocks"])))
            self.norm = nn.LayerNorm(d)
            self.register_buffer("causal", torch.triu(torch.full((W, W), float("-inf")), diagonal=1), persistent=False)
            edim = d
        else:
            raise ValueError(fam)
        self.acc_norm = nn.LayerNorm(ACCOUNT_DIM)
        hl = int(spec["head_layers"])
        if hl == 0:
            self.head = nn.Linear(edim + ACCOUNT_DIM, out)
        else:
            u = int(spec["head_units"])
            self.head = nn.Sequential(nn.Linear(edim + ACCOUNT_DIM, u), ACTS[spec["head_act"]](), nn.Linear(u, out))

    # ------------------------------------------------------------------------------------------- encoders
    def encode(self, x):                       # [N, W, F] -> [N, edim]: representation of the newest minute
        if self.family == "n155":
            if self.enc_frozen:
                with torch.no_grad():
                    return self.enc(x).detach()
            return self.enc(x)
        if self.family == "gru":
            out, _ = self.rnn(x)
            return out[:, -1]
        if self.family == "tcn":
            z = self.proj(x.transpose(1, 2))
            for b in self.blocks:
                z = b(z)
            return z[:, :, -1]
        z = self.inp(x) + self.pos
        for lay in self.layers[:-1]:
            z = lay(z, src_mask=self.causal, is_causal=True)
        # last block: only the newest token is needed (its causal attention reads every token of the window);
        # same function as running the whole block with the causal mask and taking the newest position
        lay = self.layers[-1]
        y = lay.norm1(z)
        a = lay.self_attn(y[:, -1:], y, y, need_weights=False)[0]
        h = z[:, -1:] + lay.dropout1(a)
        h = h + lay._ff_block(lay.norm2(h))
        return self.norm(h[:, 0])

    def encode_full(self, x):                  # reference for the transformer shortcut (tests)
        z = self.inp(x) + self.pos
        for lay in self.layers:
            z = lay(z, src_mask=self.causal, is_causal=True)
        return self.norm(z[:, -1])

    def raw(self, feat_idx, account):
        x = self.holder.tab.window(feat_idx, self.W)
        if self.family == "mlp":
            return self.mlp(torch.cat([x.reshape(x.shape[0], -1), account], -1))
        return self.head(torch.cat([self.encode(x), self.acc_norm(account)], -1))

    def forward(self, feat_idx, account):
        lead = feat_idx.shape
        y = self.raw(feat_idx.reshape(-1), account.reshape(-1, ACCOUNT_DIM)).float()
        y = y.reshape(*lead, y.shape[-1])
        if len(self.sizes) == 1:
            return y
        return tuple(torch.split(y, self.sizes, dim=-1))


def build(actor_spec: dict, critic_spec: dict, F: int, sp: dict, tab: SignalTable | None, device):
    """ProbabilisticActor (continuous hybrid action distribution) + ValueOperator, sharing one table holder."""
    holder = _Holder(tab)
    actor_net = Net(actor_spec, F, CA.sizes(sp), holder)
    mod = TensorDictModule(actor_net, in_keys=["feat_idx", "account"], out_keys=list(CA.HEADS))
    in_keys = {h: h for h in CA.HEADS}
    in_keys.update(CA.MASKS)
    actor = ProbabilisticActor(mod, in_keys=in_keys, out_keys=["action"], distribution_class=CA.HybridActionDist,
                               return_log_prob=True).to(device)
    critic = ValueOperator(Net(critic_spec, F, [1], holder), in_keys=["feat_idx", "account"]).to(device)
    return actor, critic, holder


def n_params(m: nn.Module) -> int:
    return sum(x.numel() for x in m.parameters())


def max_window(*specs: dict) -> int:
    return max(int(s["window"]) for s in specs)


@torch.no_grad()
def deterministic_action(actor_net: Net, feat_idx, account, masks: dict) -> torch.Tensor:
    """Mode of every action element (same values as HybridActionDist.mode), without the TensorDict machinery: masked
    argmax of each categorical, (a - 1) / (a + b - 2) of each Beta. Used by the replay; checked against the actor."""
    outs = actor_net(feat_idx, account)
    cats = []
    for logits, mk in zip(outs[:4], ("action_mask", "lev_mask", "sl_mask", "tp_mask")):
        lg = logits.masked_fill(~masks[mk], float("-inf"))
        cats.append(lg.argmax(-1).float())
    us = [CA.beta_mode(CA._beta(ab)) for ab in outs[4:]]
    return torch.stack(cats + us, -1)
