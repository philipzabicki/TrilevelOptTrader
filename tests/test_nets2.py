"""Ensemble signal networks of the second network search (src/trilevel_v1/nets2)."""
from __future__ import annotations

import copy
import math

import numpy as np

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from trilevel_v1.nets2 import blocks as BL  # noqa: E402
from trilevel_v1.nets2 import ens as EN  # noqa: E402
from trilevel_v1.nets2 import model as M  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

MIX = {
    "attn": {"type": "attn", "heads": 2, "causal": False},
    "attn_c": {"type": "attn", "heads": 2, "causal": True},
    "mamba2": {"type": "mamba2", "expand": 2, "headdim": 8, "d_state": 8},
    "lru": {"type": "lru", "state": 8, "r_min": 0.5, "max_phase": 2 * math.pi},
    "mlstm": {"type": "mlstm", "heads": 2},
    "slstm": {"type": "slstm", "heads": 2},
    "gru": {"type": "gru"},
    "conv": {"type": "conv", "kernel": 3, "dilation": 2},
    "tsmixer": {"type": "tsmixer", "act": "GELU"},
}


def genome(mixers, *, combine="sum", stem="minute", readout="last", ffn="swiglu", W=12, d=16):
    return {"window": W, "stem": {"kind": stem, "patch": 4, "pos": "learned"}, "d": d, "norm": "ln",
            "blocks": [{"mixers": mixers, "combine": combine, "ffn": {"kind": ffn, "mult": 2.0, "act": "GELU"}}],
            "readout": readout, "dropout": {"res": 0.0, "attn": 0.0, "head": 0.0}, "head_act": "GELU"}


# ------------------------------------------------------------------------------------------ parallel forms exact
def test_ssd_equals_recurrence():
    g = torch.Generator().manual_seed(1)
    E, B, T, H, P, N = 2, 3, 9, 2, 4, 5
    x = torch.randn(E, B, T, H, P, generator=g, dtype=torch.float64)
    dt = F.softplus(torch.randn(E, B, T, H, generator=g, dtype=torch.float64))
    A = -torch.rand(E, H, generator=g, dtype=torch.float64) * 3
    Bm, Cm = torch.randn(E, B, T, N, generator=g, dtype=torch.float64), torch.randn(E, B, T, N, generator=g,
                                                                                    dtype=torch.float64)
    D = torch.randn(E, H, generator=g, dtype=torch.float64)
    y = BL.ssd(x, dt, A, Bm, Cm, D)
    S = torch.zeros(E, B, H, P, N, dtype=torch.float64)
    for t in range(T):
        dA = torch.exp(dt[:, :, t] * A[:, None])                                     # (E, B, H)
        S = S * dA[..., None, None] + (dt[:, :, t, :, None] * x[:, :, t])[..., None] * Bm[:, :, t, None, None, :]
        yt = (S * Cm[:, :, t, None, None, :]).sum(-1) + x[:, :, t] * D[:, None, :, None]
        assert torch.allclose(y[:, :, t], yt, atol=1e-10, rtol=1e-10)


def test_lru_scan_equals_recurrence():
    g = torch.Generator().manual_seed(2)
    E, B, T, N = 2, 3, 11, 4
    bre, bim = torch.randn(E, B, T, N, generator=g, dtype=torch.float64), torch.randn(E, B, T, N, generator=g,
                                                                                      dtype=torch.float64)
    logr = -torch.rand(E, N, generator=g, dtype=torch.float64)
    th = torch.rand(E, N, generator=g, dtype=torch.float64) * 6
    hre, him = BL.lru_scan(bre, bim, logr, th)
    lam = torch.exp(torch.complex(logr, th))
    h = torch.zeros(E, B, N, dtype=torch.complex128)
    for t in range(T):
        h = lam[:, None] * h + torch.complex(bre[:, :, t], bim[:, :, t])
        assert torch.allclose(hre[:, :, t], h.real, atol=1e-10) and torch.allclose(him[:, :, t], h.imag, atol=1e-10)


def test_mlstm_parallel_equals_recurrent_form():
    g = torch.Generator().manual_seed(3)
    H, T, dh = 2, 10, 4
    q, k, v = (torch.randn(1, H, T, dh, generator=g, dtype=torch.float64) for _ in range(3))
    ig, fg = torch.randn(1, H, T, generator=g, dtype=torch.float64) * 2, torch.randn(1, H, T, generator=g,
                                                                                     dtype=torch.float64) * 2
    h = BL.mlstm_parallel(q, k, v, ig, fg)
    C = torch.zeros(1, H, dh, dh, dtype=torch.float64)
    n = torch.zeros(1, H, dh, dtype=torch.float64)
    m = torch.full((1, H), float("-inf"), dtype=torch.float64)
    for t in range(T):                                  # xLSTM recurrent form with the max stabiliser
        lf = F.logsigmoid(fg[..., t])
        m_new = torch.maximum(lf + m, ig[..., t])
        i_, f_ = torch.exp(ig[..., t] - m_new), torch.exp(lf + m - m_new)
        kt = k[:, :, t] / math.sqrt(dh)
        C = f_[..., None, None] * C + i_[..., None, None] * v[:, :, t, :, None] * kt[:, :, None, :]
        n = f_[..., None] * n + i_[..., None] * kt
        num = (C * q[:, :, t, None, :]).sum(-1)
        den = torch.maximum((n * q[:, :, t]).sum(-1).abs(), torch.exp(-m_new))
        assert torch.allclose(h[:, :, t], num / den[..., None], atol=1e-10, rtol=1e-9)
        m = m_new


# ------------------------------------------------------------------------------------------ ensemble properties
@pytest.mark.parametrize("name", list(MIX))
def test_every_mixer_runs_and_members_are_independent(name):
    gm = genome([MIX[name]])
    net = M.build(gm, 5, [11, 12, 13], "cpu")
    x = torch.randn(3, 4, gm["window"], 5)
    y = net(x)
    assert y.shape == (3, 4, 3) and torch.isfinite(y).all()
    net2 = copy.deepcopy(net)
    with torch.no_grad():                               # perturb member 1 only
        for p in net2.parameters():
            p[1].add_(0.5)
    y2 = net2(x)
    assert torch.equal(y[0], y2[0]) and torch.equal(y[2], y2[2]) and not torch.equal(y[1], y2[1])
    loss = y[0].sum()                                   # gradient of member 0's output touches member 0 only
    loss.backward()
    for p in net.parameters():
        if p.grad is not None:
            assert p.grad[1:].abs().max() == 0


@pytest.mark.parametrize("variant", [dict(combine="gate", mixers=["mamba2", "attn"]),
                                     dict(combine="concat", mixers=["lru", "conv"]),
                                     dict(combine="sum", mixers=["mlstm", "gru"]),
                                     dict(stem="patch", readout="attn", mixers=["attn_c"]),
                                     dict(readout="mean", ffn="mlp", mixers=["tsmixer"])])
def test_branches_stems_readouts(variant):
    mixers = [MIX[m] for m in variant.pop("mixers")]
    gm = genome(mixers, **variant)
    net = M.build(gm, 5, [1, 2], "cpu")
    y = net(torch.randn(2, 3, gm["window"], 5))
    assert y.shape == (2, 3, 3) and torch.isfinite(y).all()
    assert M.n_params(gm, 5) == sum(p[0].numel() for p in net.parameters())


def test_member_init_depends_on_its_seed_only():
    gm = genome([MIX["mamba2"], MIX["attn"]], combine="gate")
    a = M.build(gm, 5, [7, 9, 4], "cpu")
    b = M.build(gm, 5, [9], "cpu")
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa[1], pb[0])


def test_window_shape_is_checked():
    net = M.build(genome([MIX["gru"]]), 5, [1], "cpu")
    with pytest.raises(ValueError):
        net(torch.randn(1, 2, 7, 5))


# ------------------------------------------------------------------------------------------ optimiser
def test_ens_adamw_equals_torch_adamw_for_one_member():
    torch.manual_seed(0)
    lin = torch.nn.Linear(6, 3)
    ref = copy.deepcopy(lin)
    w = torch.nn.Parameter(lin.weight.detach().t().clone()[None])     # (1, 6, 3)
    b = torch.nn.Parameter(lin.bias.detach().clone()[None])
    opt_r = torch.optim.AdamW(ref.parameters(), lr=1e-2, weight_decay=0.1, betas=(0.9, 0.99), eps=1e-8)
    opt_e = EN.EnsAdamW([w, b], lr=1e-2, weight_decay=0.1, betas=(0.9, 0.99), eps=1e-8, clip=0.5)
    for s in range(6):
        x = torch.randn(8, 6)
        opt_r.zero_grad()
        ref(x).pow(2).sum().backward()
        torch.nn.utils.clip_grad_norm_(ref.parameters(), 0.5)
        opt_r.step()
        opt_e.zero_grad()
        (x @ w[0] + b[0]).pow(2).sum().backward()
        opt_e.step()
    assert torch.allclose(w[0], ref.weight.t(), atol=1e-6) and torch.allclose(b[0], ref.bias, atol=1e-6)


def _train(net, opt, data, steps, nan_member=None):
    for s in range(steps):
        x, y = data[s]                                 # (E, B, W, F), (E, B)
        opt.zero_grad()
        out = net(x)
        lm = F.cross_entropy(out.reshape(-1, 3), y.reshape(-1), reduction="none").view(y.shape).mean(1)
        if nan_member is not None and s == 1:
            lm = lm.clone()
            lm[nan_member] = float("nan")
        lm.sum().backward()
        opt.step(lm)


@pytest.mark.parametrize("mix", ["mamba2", "attn", "slstm", "lru"])
def test_member_trains_as_alone(mix):
    """E = 3 with dropout 0: each member after 4 steps equals that member trained alone on its own batches."""
    gm = genome([MIX[mix]])
    seeds = [21, 22, 23]
    g = torch.Generator().manual_seed(5)
    data = [(torch.randn(3, 6, gm["window"], 5, generator=g), torch.randint(0, 3, (3, 6), generator=g))
            for _ in range(4)]
    net = M.build(gm, 5, seeds, "cpu")
    _train(net, EN.EnsAdamW(net.parameters(), lr=3e-3, weight_decay=0.01, clip=1.0), data, 4)
    xt = torch.randn(7, gm["window"], 5, generator=g)
    out = net(xt)
    for e, s in enumerate(seeds):
        one = M.build(gm, 5, [s], "cpu")
        _train(one, EN.EnsAdamW(one.parameters(), lr=3e-3, weight_decay=0.01, clip=1.0),
               [(x[e:e + 1], y[e:e + 1]) for x, y in data], 4)
        # compared as functions: some biases have an exactly zero gradient (attention keys: softmax shift invariance;
        # sLSTM input gate: c / n is invariant to a common shift of the exponential input gate), so Adam turns float
        # noise of ~1e-10 there into lr-sized moves of parameters that change no output
        assert torch.allclose(out[e], one(xt)[0], atol=1e-5, rtol=1e-5), mix
        for (n, pa), pb in zip(net.named_parameters(), one.parameters()):
            if not (n.endswith("qkv.bias") or (mix == "slstm" and n.endswith("mix.0.W.bias"))):
                assert torch.allclose(pa[e], pb[0], atol=2e-6, rtol=1e-5), (mix, n)


def test_nonfinite_member_skips_its_step_only():
    gm = genome([MIX["conv"]])
    g = torch.Generator().manual_seed(6)
    data = [(torch.randn(2, 4, gm["window"], 5, generator=g), torch.randint(0, 3, (2, 4), generator=g))
            for _ in range(3)]
    a = M.build(gm, 5, [1, 2], "cpu")
    oa = EN.EnsAdamW(a.parameters(), lr=1e-2, clip=1.0)
    _train(a, oa, data, 3, nan_member=1)
    assert oa.t.tolist() == [3.0, 2.0]
    b = M.build(gm, 5, [1, 2], "cpu")                  # member 1 trained on steps 0 and 2 only
    ob = EN.EnsAdamW(b.parameters(), lr=1e-2, clip=1.0)
    _train(b, ob, data[:1], 1)
    x2, y2 = data[2]
    ob.zero_grad()
    out = b(x2)
    lm = F.cross_entropy(out.reshape(-1, 3), y2.reshape(-1), reduction="none").view(y2.shape).mean(1)
    lm.sum().backward()
    ob.step(lm)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.allclose(pa[1], pb[1], atol=1e-6)


def test_gru_equals_torch_gru():
    m = BL.GRU(2, 6)
    EN.initialize(m, [3, 4])
    x = torch.randn(2, 5, 7, 6)
    y = m(x)
    for e in range(2):
        ref = torch.nn.GRU(6, 6, batch_first=True)
        with torch.no_grad():
            ref.weight_ih_l0.copy_(m.w_ih[e]); ref.weight_hh_l0.copy_(m.w_hh[e])
            ref.bias_ih_l0.copy_(m.b_ih[e]); ref.bias_hh_l0.copy_(m.b_hh[e])
        assert torch.allclose(y[e], ref(x[e])[0], atol=1e-6)

def _fold_inputs():
    from trilevel_v1.nets2 import train as TR
    g = np.random.default_rng(0)
    N, Fd = 400, 5
    X = g.standard_normal((N, Fd)).astype(np.float32)
    q = g.dirichlet([1, 1, 1], N).astype(np.float32)
    rows = np.arange(20, 300)
    rule = {"patience_checkpoints": 2, "max_epochs": 3}
    tc = {"lr": 3e-3, "lr_min": 3e-5, "weight_decay": 0.01, "betas": (0.9, 0.999), "eps": 1e-8, "clip": 1.0,
          "batch": 64, "warmup_share": 0.05, "amp": None}
    spe = -(-len(rows) // 64)
    steps = [(1, 2, "1/2"), (1, spe, "1/1"), (2, 2 * spe, "epoch 2"), (3, 3 * spe, "epoch 3")]
    return TR, X, q, rows, np.arange(300, 350), np.arange(350, 400), rule, steps, tc


def test_ensemble_fold_member_equals_single_run():
    TR, X, q, rows, es, va, rule, steps, tc = _fold_inputs()
    gm = genome([MIX["mamba2"]])
    a = TR.train_fold(gm, [5, 6], X, rows, q, es, va, rule, steps, tc, "cpu", False, log=lambda *_: None)
    b = TR.train_fold(gm, [6], X, rows, q, es, va, rule, steps, tc, "cpu", False, log=lambda *_: None)
    k = len(b["labels"])
    assert a["labels"][:k] == b["labels"] and a["best_checkpoint"][1] == b["best_checkpoint"][0]
    assert np.allclose(a["scores"][1, :k], b["scores"][0], atol=1e-5)
    for kk, v in b["best_state"][0].items():
        assert torch.allclose(a["best_state"][1][kk], v, atol=1e-5)