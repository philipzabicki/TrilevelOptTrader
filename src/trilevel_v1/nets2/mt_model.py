"""Multi-task ensemble signal network: ONE shared `nets2` encoder (`embed -> z`) + `H` parallel 3-class heads.

Reuses all frozen encoder building blocks from `nets2.model` and `nets2.ens` without modifying them, so 100% of
`nets2.space` (`nets2_space-2.0`: all 8 mixers, dual-parallel hybrids, minute/patch/multiscale stems, RevIN,
dropout/drop_path/noise, pyramidal block widths, `d_z`) works identically.

    z = embed(X_window)                          # (E, B, d_z) shared multi-horizon latent representation
    scores = forward(X_window)                   # (E, B, H, 3) logits for H Oracle heads in parallel

When `n_heads == 1`, head 0's parameters and initialization order match `nets2.model.EnsembleNet` bit-for-bit.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from . import ens as EN, model as M

VERSION = "nets2_mt-1.0"


class TaskHead(nn.Module):
    """Per-horizon classification head: `Linear(d_z, d_z) -> act -> drop -> Linear(d_z, 3)` across `E` members."""

    def __init__(self, E: int, d_z: int, head_act: str, p_head_drop: float, n_classes: int = M.N_CLASSES):
        super().__init__()
        self.fc1 = EN.Linear(E, d_z, d_z)
        self.fc2 = EN.Linear(E, d_z, n_classes)
        self.act = EN.act_fn(head_act)
        self.drop = EN.Drop(p_head_drop)

    def forward(self, z: torch.Tensor) -> torch.Tensor:  # (E, B, d_z) -> (E, B, 3)
        return self.fc2(self.drop(self.act(self.fc1(z))))


class MultiTaskEnsembleNet(nn.Module):
    """`E` independent members of a shared encoder with `H` parallel 3-class heads; `forward(x) -> (E, B, H, 3)`."""

    def __init__(self, genome: dict, n_feat: int, E: int, n_heads: int = 3):
        super().__init__()
        if int(n_heads) < 1:
            raise ValueError(f"n_heads must be >= 1, got {n_heads}")
        g = dict(genome)
        self.genome = g
        self.E = int(E)
        self.L = int(g["window"])
        self.n_feat = int(n_feat)
        self.n_heads = int(n_heads)

        d0, T = int(g["d"]), M.n_tokens(g)
        self.d_z = int(g.get("d_z", M.D_Z))
        dp = g.get("dropout", {})
        p_res = float(dp.get("res", 0.0))
        p_attn = float(dp.get("attn", 0.0))
        p_dp_max = float(dp.get("drop_path", 0.0))
        p_head = float(dp.get("head", 0.0))
        head_act = str(g.get("head_act", "GELU"))

        self.stem = M.Stem(self.E, self.n_feat, g)
        blks = []
        n_b = len(g["blocks"])
        d_cur = d0
        for i, b in enumerate(g["blocks"]):
            d_blk = int(b.get("d", d0))
            p_dp = p_dp_max * (i + 1) / n_b if (p_dp_max > 0.0 and n_b >= 2) else 0.0
            blks.append(M.Block(self.E, d_blk, T, b, g["norm"], p_res, p_attn, d_in=d_cur, p_drop_path=p_dp))
            d_cur = d_blk
        self.blocks = nn.ModuleList(blks)
        self.out_norm = EN.Norm(self.E, d_cur, g["norm"])
        self.readout = M.Readout(self.E, d_cur, g["readout"])
        self.z = EN.Linear(self.E, d_cur, self.d_z)
        self.heads = nn.ModuleList([
            TaskHead(self.E, self.d_z, head_act, p_head) for _ in range(self.n_heads)
        ])

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """`(E, B, W, F)` or shared `(B, W, F)` market windows -> `(E, B, d_z)` shared latent."""
        if x.dim() == 3:
            x = x.unsqueeze(0).expand(self.E, *x.shape)
        if x.dim() != 4 or x.shape[0] != self.E or x.shape[2] != self.L or x.shape[3] != self.n_feat:
            raise ValueError(f"market window shape {tuple(x.shape)} != (E={self.E}, B, {self.L}, {self.n_feat})")
        h = self.stem(x)
        for b in self.blocks:
            h = b(h)
        return self.z(self.readout(self.out_norm(h)))

    def forward_with_latent(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(scores (E, B, H, 3), z (E, B, d_z))` in a single encoder pass (for Stage-3 PPO export)."""
        z = self.embed(x)
        outs = [hd(z) for hd in self.heads]
        return torch.stack(outs, dim=2), z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return `(E, B, H, 3)` logits across all `H` Oracle heads."""
        z = self.embed(x)
        return torch.stack([hd(z) for hd in self.heads], dim=2)


def build_mt(genome: dict, n_feat: int, seeds, n_heads: int = 3, device: str = "cuda") -> MultiTaskEnsembleNet:
    """Initialize each member `e` on CPU from `seed_e` independently, then move to `device`."""
    m = MultiTaskEnsembleNet(genome, n_feat, len(seeds), n_heads=n_heads)
    EN.initialize(m, seeds)
    return m.to(device)


def n_params_mt(genome: dict, n_feat: int, n_heads: int = 3) -> int:
    """Exact parameter count of ONE member of the multi-task network."""
    with torch.device("meta"):
        m = MultiTaskEnsembleNet(genome, n_feat, 1, n_heads=n_heads)
    return int(sum(p.numel() for p in m.parameters()))
