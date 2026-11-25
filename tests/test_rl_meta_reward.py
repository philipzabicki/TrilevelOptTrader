"""Meta-learned reward (trilevel_v1.rl.meta_reward): differentiable GAE equals TorchRL's, and the meta path on a toy
environment with two actions and a known economic result (action 1 earns, action 0 loses)."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from tensordict import TensorDict  # noqa: E402
from torchrl.objectives.ppo import _standardize  # noqa: E402
from torchrl.objectives.value import GAE  # noqa: E402

from trilevel_v1.rl import hpo_models as HM  # noqa: E402
from trilevel_v1.rl import meta_reward as M  # noqa: E402

GAIN = 0.01          # log-equity change of action 1 (better); action 0 gives -GAIN
DIMS = (2, 1)        # order head with two actions, leverage head with one option


def test_gae_matches_torchrl_and_is_differentiable():
    g = torch.Generator().manual_seed(3)
    B, H = 16, 20
    r = torch.randn(B, H, generator=g, requires_grad=True)
    v = torch.randn(B, H, generator=g)
    nv = torch.randn(B, H, generator=g)
    done = torch.rand(B, H, generator=g) < 0.1
    term = done & (torch.rand(B, H, generator=g) < 0.5)
    adv, vt = M.gae(r, v, nv, done, term, 0.999, 0.95)
    a_std = _standardize(adv.reshape(-1))
    td = TensorDict({"state_value": v.unsqueeze(-1), "done": done.unsqueeze(-1), "terminated": term.unsqueeze(-1),
                     ("next", "state_value"): nv.unsqueeze(-1), ("next", "reward"): r.detach().unsqueeze(-1),
                     ("next", "done"): done.unsqueeze(-1), ("next", "terminated"): term.unsqueeze(-1)},
                    batch_size=[B, H])
    with torch.no_grad():
        GAE(gamma=0.999, lmbda=0.95, value_network=None, average_gae=False)(td, time_dim=1)
    assert torch.allclose(adv.detach(), td["advantage"].squeeze(-1), atol=1e-5)
    assert torch.allclose(vt.detach(), td["value_target"].squeeze(-1), atol=1e-5)
    td2 = td.clone()
    with torch.no_grad():
        GAE(gamma=0.999, lmbda=0.95, value_network=None, average_gae=True)(td2, time_dim=1)
    assert torch.allclose(a_std.detach(), td2["advantage"].reshape(-1), atol=1e-4)
    (a_std * torch.randn(B * H, generator=g)).sum().backward()
    assert r.grad is not None and torch.isfinite(r.grad).all() and float(r.grad.abs().sum()) > 0


# --------------------------------------------------------------------------------------------- toy
def toy_actor(seed=0):
    torch.manual_seed(seed)
    X = torch.randn(64, 3)
    p = {"family": "mlp", "window": 1, "width": 16, "mlp_layers": 2}
    actor, critic, holder = HM.build(p, 3, DIMS[0], DIMS[1], 0, 0, HM.FeatureWindow(X), torch.device("cpu"))
    return M.actor_net(actor), X


def toy_obs(n, gen):
    return TensorDict({"feat_idx": torch.randint(0, 64, (n,), generator=gen), "account": torch.zeros(n, 24),
                       "action_mask": torch.ones(n, 2, dtype=torch.bool), "lev_mask": torch.ones(n, 1, dtype=torch.bool)},
                      batch_size=[n])


def outcome(a):                      # known economic result of the order element
    return torch.where(a[..., 0] == 1, GAIN, -GAIN).double()


def toy_aux(a):                      # action one-hot + executed result (equity change)
    return torch.cat([M.onehot_actions(a, DIMS), outcome(a).float().unsqueeze(-1)], -1)


def p_better(net, theta, X, td):
    with torch.no_grad():
        d = M.dist_of(net, theta, td, DIMS)
        return float(d.parts[0].probs[:, 1].mean())


def toy_batch(net, X, n=4096, seed=1):
    gen = torch.Generator().manual_seed(seed)
    td = toy_obs(n, gen)
    with torch.no_grad():
        a = M.dist_of(net, dict(net.named_parameters()), td, DIMS).sample()
    td["action"] = a
    td["delta_usd"] = (100 * outcome(a)).float()
    return td


def wrong_reward_net(X, aux_dim):
    """Network initialised to reward the WORSE action (fitted to -equity change)."""
    torch.manual_seed(5)
    rn = M.RewardNet(3, aux_dim, 32)
    a = torch.randint(0, 2, (2048, 2))
    a[:, 1] = 0
    aux = toy_aux(a)
    idx = torch.randint(0, 64, (2048,))
    rn.set_stats(torch.cat([X[idx], aux], 1))
    opt = torch.optim.Adam(rn.parameters(), lr=1e-2)
    for _ in range(300):
        loss = ((rn(X[idx], aux) + 100 * outcome(a).float()) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return rn


def toy_meta(rn, net, X, td, alpha, seed=2, n_outer=4096):
    n = td.shape[0]
    z = torch.zeros(n, 1)
    one = torch.ones(n, 1, dtype=torch.bool)

    def outer_fn(theta):
        gen = torch.Generator().manual_seed(seed)
        o = toy_obs(n_outer, gen)
        torch.manual_seed(seed)
        with torch.no_grad():
            a = M.dist_of(net, theta, o, DIMS).sample()
        store = {k: o[k].unsqueeze(1) for k in o.keys()}
        store["action"] = a.unsqueeze(1)
        import numpy as np
        G = outcome(a).numpy()
        return {"store": store, "alive": np.ones((n_outer, 1), bool), "dlog": G[:, None], "result": G}

    return M.meta_gradient(rn, X[td["feat_idx"]], toy_aux(td["action"]), (n, 1), z, z, one, one, 0.999, 0.95, net,
                           td, alpha, 0.0, DIMS, outer_fn)


def trial_p(rn, net, X, td, alpha):
    n = td.shape[0]
    with torch.no_grad():
        r = rn(X[td["feat_idx"]], toy_aux(td["action"])).reshape(n, 1)
    a = _standardize(M.gae(r, torch.zeros(n, 1), torch.zeros(n, 1), torch.ones(n, 1, dtype=torch.bool),
                           torch.ones(n, 1, dtype=torch.bool), 0.999, 0.95)[0].reshape(-1))
    th, _ = M.trial_step(net, td, a, alpha, 0.0, DIMS, create_graph=False)
    return p_better(net, th, X, td)


def run_toy(n_updates=30, alpha=0.5, lr=0.02):
    net, X = toy_actor()
    td = toy_batch(net, X)
    rn = wrong_reward_net(X, 4)
    p0 = p_better(net, dict(net.named_parameters()), X, td)
    before = trial_p(rn, net, X, td, alpha)
    opt = torch.optim.Adam(rn.parameters(), lr=lr)
    norms = []
    for k in range(n_updates):
        mg, _, roll, info = toy_meta(rn, net, X, td, alpha, seed=100 + k)
        norms.append(float(torch.sqrt(sum((g ** 2).sum() for g in mg))))
        assert all(torch.isfinite(g).all() for g in mg)
        opt.zero_grad()
        for p, g in zip(rn.parameters(), mg):
            p.grad = -g
        opt.step()
    after = trial_p(rn, net, X, td, alpha)
    return {"p_better_policy": p0, "p_better_after_trial_step_initial_net": before,
            "p_better_after_trial_step_meta_net": after, "meta_grad_norms": norms, "updates": n_updates,
            "alpha": alpha, "meta_lr": lr}


def test_meta_gradient_finite_nonzero_and_improves_trial_step():
    res = run_toy()
    assert res["meta_grad_norms"][0] > 0 and all(math.isfinite(x) for x in res["meta_grad_norms"])
    # the wrong initial network makes the trial step lower the better action's probability ...
    assert res["p_better_after_trial_step_initial_net"] < res["p_better_policy"]
    # ... after the meta updates the trial step raises it
    assert res["p_better_after_trial_step_meta_net"] > res["p_better_policy"]
    out = os.environ.get("META_TOY_OUT")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")


def test_single_meta_gradient_points_to_better_trial_step():
    """One small step along the meta-gradient raises p(better) after the trial step (first-order check)."""
    net, X = toy_actor()
    td = toy_batch(net, X)
    rn = wrong_reward_net(X, 4)
    mg, *_ = toy_meta(rn, net, X, td, 0.5)
    before = trial_p(rn, net, X, td, 0.5)
    with torch.no_grad():
        nrm = torch.sqrt(sum((g ** 2).sum() for g in mg))
        for p, g in zip(rn.parameters(), mg):
            p.add_(1e-2 * g / nrm)
    assert trial_p(rn, net, X, td, 0.5) > before


def test_meta_update_has_no_delta_e_reconstruction_term():
    """The meta-gradient does not depend on the DeltaE target stored with the batch (it only feeds logging): replacing
    it by noise gives the identical gradient. The network output is the reward as is (no DeltaE added)."""
    net, X = toy_actor()
    td = toy_batch(net, X)
    rn = wrong_reward_net(X, 4)
    g1, r1, *_ = toy_meta(rn, net, X, td, 0.5)
    td2 = td.clone()
    td2["delta_usd"] = torch.randn_like(td2["delta_usd"]) * 1e3
    g2, r2, *_ = toy_meta(rn, net, X, td2, 0.5)
    assert all(torch.equal(a, b) for a, b in zip(g1, g2))
    with torch.no_grad():
        assert torch.equal(r1.reshape(-1), rn(X[td["feat_idx"]], toy_aux(td["action"])))


def test_meta_driver_uses_only_meta_gradient():
    """Static check of the driver: the reward-network update in Meta.run takes its gradient from meta_gradient only
    (no MSE / DeltaE loss after the init stage)."""
    import inspect
    from trilevel_v1.rl import meta_reward_run as MR
    src = inspect.getsource(MR.Meta.run)
    assert "M.meta_gradient(" in src
    assert "delta_usd\"] -" not in src and "mse" not in src.lower() and "** 2).mean()" not in src
    assert "p.grad = -x" in src
