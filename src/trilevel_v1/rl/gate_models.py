"""Market encoders of the feature-group gate x short-history study (configs/rl_gate_tcn_v1.json).

One encoder family ("enc") with four variants, all producing a 64-D market representation that the shared actor /
critic head of hpo_models.Net concatenates with LayerNorm(account) only before the decision heads:

  A  mlp            e_t = MLP(x_t)                                       (current minute only)
  B  gate + mlp     e_t = MLP(g(x_t) * x_t)                               (group gates on the input)
  C  mlp + tcn      e_t = MLP(x_t) per minute; h = e_t + P(TCN(e_{t-15..t})[t])
  D  gate+mlp+tcn   as C with the gates of B applied to every minute before its MLP

Gates: one logit per feature group from that minute's whole observation, multiplier 2 * sigmoid(logit), logits start
at 0 (zero-initialised linear map) so every multiplier starts at 1; the multiplier scales every column of its group.
The MLP, gates and TCN use the same weights for every minute of the window.

Control ("tcn_input": "repeat"): the TCN receives 16 copies of the current minute's encoding instead of the
trajectory; the window gathered from the feature table is the current row only (no history is ever read).

Window: rows r-15 .. r of the standardised table, r = last row available at the observation time (hpo_models
.FeatureWindow, oldest -> newest); the TCN is causal and only its output at the newest position is used.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from .hpo_models import CausalConvBlock, tcn_levels

_GROUPS: dict[str, torch.Tensor] = {}


def load_groups(path: str, sha256: str) -> torch.Tensor:
    """Column -> group index (int64 [F]) from the frozen group map; its sha256 must match the params."""
    key = f"{path}|{sha256}"
    if key not in _GROUPS:
        raw = Path(path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError(f"{path}: sha256 differs from the one recorded in the run params")
        m = json.loads(raw.decode("utf-8"))
        _GROUPS[key] = torch.tensor([c["group_index"] for c in m["columns"]], dtype=torch.int64)
    return _GROUPS[key]


class MarketEncoder(nn.Module):
    def __init__(self, F: int, p: dict):
        super().__init__()
        self.use_gate = bool(p["gate"])
        self.tcn_input = p.get("tcn_input")              # None | "history" | "repeat"
        hid, d = int(p["enc_hidden"]), int(p["enc_dim"])
        self.out_dim = d
        if self.use_gate:
            gid = load_groups(p["groups"], p["groups_sha256"])
            if gid.numel() != F:
                raise ValueError(f"group map has {gid.numel()} columns, feature table {F}")
            self.register_buffer("group_of", gid.clone(), persistent=False)
            self.n_groups = int(gid.max()) + 1
            self.gate_lin = nn.Linear(F, self.n_groups)
            nn.init.zeros_(self.gate_lin.weight)
            nn.init.zeros_(self.gate_lin.bias)
        self.mlp = nn.Sequential(nn.Linear(F, hid), nn.Tanh(), nn.Linear(hid, d), nn.Tanh())
        if self.tcn_input is not None:
            if self.tcn_input not in ("history", "repeat"):
                raise ValueError(self.tcn_input)
            self.T = int(p["tcn_steps"])
            k = int(p["tcn_kernel"])
            L = tcn_levels(self.T, k)
            self.blocks = nn.ModuleList(CausalConvBlock(d, k, 2 ** i) for i in range(L))
            self.receptive_field = 1 + (k - 1) * (2 ** L - 1)
            self.tcn_out = nn.Linear(d, d)

    def multipliers(self, x: torch.Tensor) -> torch.Tensor:   # [..., F] -> [..., G]
        return 2.0 * torch.sigmoid(self.gate_lin(x))

    def gated(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_gate:
            return x
        return x * self.multipliers(x)[..., self.group_of]

    def forward(self, x: torch.Tensor) -> torch.Tensor:       # [N, W, F] -> [N, d]
        if self.tcn_input is None:
            return self.mlp(self.gated(x[:, -1]))
        if self.tcn_input == "repeat":
            cur = self.mlp(self.gated(x[:, -1]))                  # the same encoding 16 times
            e = cur.unsqueeze(1).expand(-1, self.T, -1)
        else:
            if x.shape[1] != self.T:
                raise ValueError(f"window {x.shape[1]} != tcn_steps {self.T}")
            e = self.mlp(self.gated(x))                           # per minute, shared weights
            cur = e[:, -1]
        z = e.transpose(1, 2)
        for b in self.blocks:
            z = b(z)
        return cur + self.tcn_out(z[:, :, -1])
