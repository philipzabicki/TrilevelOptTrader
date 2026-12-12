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

def test_ens_adam_groups_and_coupled_l2_equal_torch():
    torch.manual_seed(1)
    a, c = torch.nn.Linear(4, 3), torch.nn.Linear(4, 1)
    ra, rc = copy.deepcopy(a), copy.deepcopy(c)
    pa = [torch.nn.Parameter(a.weight.detach().t().clone()[None]), torch.nn.Parameter(a.bias.detach().clone()[None])]
    pc = [torch.nn.Parameter(c.weight.detach().t().clone()[None]), torch.nn.Parameter(c.bias.detach().clone()[None])]
    for decoupled, cls in ((True, torch.optim.AdamW), (False, torch.optim.Adam)):
        A, Cc, qa, qc = copy.deepcopy(ra), copy.deepcopy(rc), [p.detach().clone().requires_grad_() for p in pa], \
            [p.detach().clone().requires_grad_() for p in pc]
        o_r = cls([{"params": A.parameters(), "lr": 1e-2}, {"params": Cc.parameters(), "lr": 3e-3}], weight_decay=0.05)
        o_e = EN.EnsAdamW([{"params": qa, "lr": 1e-2}, {"params": qc, "lr": 3e-3}], lr=1.0, weight_decay=0.05,
                          clip=0.7, decoupled=decoupled)
        for s in range(5):
            x = torch.randn(6, 4)
            o_r.zero_grad()
            (A(x).pow(2).sum() + Cc(x).sum()).backward()
            torch.nn.utils.clip_grad_norm_(list(A.parameters()) + list(Cc.parameters()), 0.7)
            o_r.step()
            o_e.zero_grad()
            ((x @ qa[0][0] + qa[1][0]).pow(2).sum() + (x @ qc[0][0] + qc[1][0]).sum()).backward()
            o_e.step()
        assert torch.allclose(qa[0][0], A.weight.t(), atol=1e-6) and torch.allclose(qc[1][0], Cc.bias, atol=1e-6)

# ------------------------------------------------------------------------------------------------ PPO of E seeds
def _ppo_bits(E=2, seed0=37, gw=None):
    from trilevel_v1.nets2 import ppo as PP
    from trilevel_v1.rl import cont_action as CA
    sp = {"lev_max": 5, "size_frac_min": 0.05, "sl_bps_min": 10.0, "sl_bps_max": 500.0, "tp_bps_min": 10.0,
          "tp_bps_max": 500.0}
    g = gw or genome([MIX["attn_c"], MIX["mamba2"]], combine="gate", W=8, d=16)
    P = {"actor": {"genome": g, "head_hidden": 32, "head_act": "Tanh"},
         "critic": {"genome": g, "head_hidden": 32, "head_act": "Tanh"},
         "ppo": {"gamma": 0.99, "gae_lambda": 0.95, "clip_epsilon": 0.2, "entropy_coef": 0.01, "critic_coef": 0.5,
                 "critic_loss": "smooth_l1", "value_clip": 0.3, "adv_norm": "minibatch"}}
    tr = PP.EnsTrainer.__new__(PP.EnsTrainer)
    tr.P, tr.pp, tr.sp, tr.E = P, P["ppo"], sp, E
    tr.seeds = list(range(seed0, seed0 + E))
    torch.manual_seed(0)
    tr.X = torch.randn(300, 7)
    tr.device = torch.device("cpu")
    tr.actor, tr.critic = PP.build(P, 7, tr.seeds, sp, "cpu")
    tr.fa, tr.fc, tr.Wa, tr.Wc = tr.actor, tr.critic, tr.actor.L, tr.critic.L
    tr.micro, tr.log = 1024, print
    return PP, CA, tr


def _ppo_batch(PP, CA, tr, n=64, gen=1):
    E = tr.E
    gn = torch.Generator().manual_seed(gen)
    idx = torch.randint(20, 290, (E, n), generator=gn)
    acc = torch.randn(E, n, 24, generator=gn)
    masks = {"action_mask": torch.ones(E, n, 4, dtype=torch.bool),
             "lev_mask": torch.ones(E, n, tr.sp["lev_max"], dtype=torch.bool),
             "sl_mask": torch.ones(E, n, 3, dtype=torch.bool), "tp_mask": torch.ones(E, n, 3, dtype=torch.bool)}
    masks["action_mask"][:, :5, 2] = False
    m = {"feat_idx": idx, "account": acc, **masks}
    with torch.no_grad():
        d = tr._policy(m)
        torch.manual_seed(gen)
        a = d.sample()
        m["action"], m["lp"] = a, d.log_prob(a) + 0.05 * torch.randn(E, n, generator=gn)
        m["value"] = tr._value(idx, acc) + 0.1 * torch.randn(E, n, generator=gn)
    m["advantage"] = torch.randn(E, n, generator=gn)
    m["value_target"] = m["value"] + torch.randn(E, n, generator=gn)
    return m


def test_ens_ppo_loss_equals_torchrl_clip_ppo():
    from tensordict import TensorDict
    from tensordict.nn import TensorDictModule
    from torch import nn
    from torchrl.modules import ProbabilisticActor, ValueOperator
    from torchrl.objectives import ClipPPOLoss
    PP, CA, tr = _ppo_bits(E=1)
    m = _ppo_batch(PP, CA, tr)

    class A(nn.Module):
        def __init__(s, net):
            super().__init__()
            s.net = net

        def forward(s, fi, acc):
            return tuple(torch.split(s.net(PP.windows(tr.X, fi[None], s.net.L), acc[None])[0].float(),
                                     CA.sizes(tr.sp), -1))

    class C(A):
        def forward(s, fi, acc):
            return s.net(PP.windows(tr.X, fi[None], s.net.L), acc[None])[0].float()

    actor = ProbabilisticActor(TensorDictModule(A(tr.actor), ["feat_idx", "account"], list(CA.HEADS)),
                               in_keys={**{h: h for h in CA.HEADS}, **CA.MASKS}, out_keys=["action"],
                               distribution_class=CA.HybridActionDist, return_log_prob=True)
    critic = ValueOperator(C(tr.critic), in_keys=["feat_idx", "account"])
    pp = tr.pp
    L = ClipPPOLoss(actor, critic, clip_epsilon=pp["clip_epsilon"], entropy_bonus=True,
                    entropy_coeff=pp["entropy_coef"], normalize_advantage=False, loss_critic_type=pp["critic_loss"],
                    critic_coeff=pp["critic_coef"], clip_value=pp["value_clip"])
    from torchrl.objectives.ppo import _standardize
    td = TensorDict({"feat_idx": m["feat_idx"][0], "account": m["account"][0],
                     **{k: m[k][0] for k in PP.MASK_KEYS}, "action": m["action"][0],
                     L.tensor_keys.sample_log_prob: m["lp"][0], "state_value": m["value"][0][:, None],
                     "advantage": _standardize(m["advantage"][0][:, None]),
                     "value_target": m["value_target"][0][:, None]}, batch_size=[m["lp"].shape[1]])
    ref = sum(v for k, v in L(td).items() if k.startswith("loss_"))
    mine = tr._loss(m)[0]
    assert torch.allclose(mine, ref, rtol=1e-5, atol=1e-6), (float(mine), float(ref))


def test_ens_ppo_member_gradient_is_its_own():
    """Member 1 of an E=2 ensemble gets the same gradient as the E=1 net holding its weights and its data."""
    from trilevel_v1.nets2 import ens as EN
    PP, CA, tr2 = _ppo_bits(E=2, seed0=37)
    _, _, tr1 = _ppo_bits(E=1, seed0=38)
    for net in ("actor", "critic"):
        EN.load_member(getattr(tr1, net), 0, EN.member_state(getattr(tr2, net), 1))
    m2 = _ppo_batch(PP, CA, tr2)
    m1 = {k: v[1:2] for k, v in m2.items()}
    for t in (tr1, tr2):
        for p in list(t.actor.parameters()) + list(t.critic.parameters()):
            p.grad = None
    tr2._loss(m2).sum().backward()
    tr1._loss(m1).sum().backward()
    for a, b in zip(list(tr2.actor.parameters()) + list(tr2.critic.parameters()),
                    list(tr1.actor.parameters()) + list(tr1.critic.parameters())):
        assert torch.allclose(a.grad[1], b.grad[0], rtol=1e-4, atol=1e-6)


def test_ens_ppo_gae_equals_torchrl():
    from tensordict import TensorDict
    from torchrl.objectives.value.functional import generalized_advantage_estimate
    PP, CA, tr = _ppo_bits(E=2)
    tr.pp = {**tr.pp, "adv_norm": "minibatch"}
    g = torch.Generator().manual_seed(3)
    E, B, h = 2, 5, 12
    b = {"reward": torch.randn(E, B, h, generator=g), "value": torch.randn(E, B, h, generator=g),
         "next_value": torch.randn(E, B, h, generator=g),
         "done": torch.rand(E, B, h, generator=g) < 0.2}
    b["terminated"] = b["done"] & (torch.rand(E, B, h, generator=g) < 0.5)
    tr._gae(b)
    adv, vt = generalized_advantage_estimate(0.99, 0.95, b["value"][..., None], b["next_value"][..., None],
                                             b["reward"][..., None], done=b["done"][..., None],
                                             terminated=b["terminated"][..., None], time_dim=-2)
    assert torch.allclose(b["advantage"], adv[..., 0], atol=1e-5)
    assert torch.allclose(b["value_target"], vt[..., 0], atol=1e-5)

def test_ens_ppo_micro_chunks_same_gradient():
    from trilevel_v1.nets2 import ens as EN
    PP, CA, tr = _ppo_bits(E=2)
    m = tr._norm_adv(_ppo_batch(PP, CA, tr, n=50))
    tr.opt = EN.EnsAdamW(list(tr.actor.parameters()) + list(tr.critic.parameters()), lr=1e-3)
    tr.micro = 64
    tr._accumulate(m, 50)
    g1 = tr.opt.G.clone()
    tr.micro = 7
    tr._accumulate(m, 50)
    assert torch.allclose(tr.opt.G, g1, rtol=1e-4, atol=1e-7)