"""Architecture study (configs/rl_arch_study_v1.json): metrics, weights, encoders, PPO wiring."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from trilevel_v1.rl import arch_imit as A  # noqa: E402
from trilevel_v1.rl import arch_models as AM  # noqa: E402


def test_ap_matches_definition():
    assert A.ap_score(np.array([1, 0, 1, 0]), np.array([.9, .8, .7, .1])) == pytest.approx((1 + 2 / 3) / 2)
    # tied scores form one threshold (sklearn convention)
    assert A.ap_score(np.array([0, 1, 1]), np.array([.5, .5, .2])) == pytest.approx(0.5 * 0.5 + 0.5 * 2 / 3)
    assert np.isnan(A.ap_score(np.array([0, 0]), np.array([.1, .2])))


def test_match_events_tolerance():
    rows = np.arange(100)
    pred = np.zeros(100, bool)
    true = np.zeros(100, bool)
    true[[10, 60]] = True
    pred[[24, 80]] = True          # 24 within 15 of 10; 80 is 20 from 60
    assert A.match_events(rows, pred, true) == (1, 1, 1)


def test_class_weights_mean_one():
    rec = {"t": {"pre": np.array([1] * 98 + [2, 2]), "post": np.array([1] * 97 + [2, 2, 1])}}
    w = A.class_weights(rec, "t")
    assert w[rec["t"]["pre"], rec["t"]["post"]].mean() == pytest.approx(1.0)
    assert w[1, 2] > w[1, 1]


def test_all_specs_forward_and_matching():
    S = AM.matched_specs(354, 2)
    assert len(S) == 24
    assert len({s["name"] for s in S}) == 24
    for s in S:
        m = A.ImitModel(s["spec"], 354)
        x = torch.randn(3, s["spec"]["window"], 354)
        out = m(x, [torch.randn(3, 2), torch.randn(3, 2)])
        assert [tuple(o.shape) for o in out] == [(3, 3), (3, 3)]
        if s.get("match_target_params"):
            assert abs(s["params"] / s["match_target_params"] - 1) < 0.05


def test_state_dependence_flags():
    S = {s["name"]: s for s in AM.matched_specs(354, 2)}
    for nm in S:
        m = AM.build(S[nm]["spec"], 354, 2)
        assert m.state_dependent == (nm in ("ps_h", "pr_h"))
    # a state-dependent read changes with the state, the controls do not
    torch.manual_seed(0)
    x = torch.randn(2, 64, 354)
    for nm, dep in (("pr_h", True), ("pr_learned", False), ("ps_h", True), ("ps_fixed", False)):
        m = AM.build(S[nm]["spec"], 354, 2)
        mm = m.market(x)
        a = m.read(mm, torch.zeros(2, 2))
        b = m.read(mm, torch.ones(2, 2))
        assert (not torch.allclose(a, b)) == dep


def test_ppo_net_arch_family():
    from trilevel_v1.rl import hpo_models as HM
    S = {s["name"]: s for s in AM.matched_specs(354, 2)}
    p = {"family": "arch", "window": 64, "width": 128, "lr": 3e-4, "gamma": 0.999, "entropy_coeff": 0.01,
         "arch": "pr_h", "arch_spec": S["pr_h"]["spec"]}
    X = torch.randn(300, 354)
    actor, critic, _ = HM.build(p, 354, 10, 4, 7, 7, HM.FeatureWindow(X), torch.device("cpu"))
    v = critic.module(torch.tensor([100, 200]), torch.randn(2, 24))
    assert tuple(v.shape) == (2, 1)
    with pytest.raises(ValueError):
        HM.build(dict(p, window=16), 354, 10, 4, 7, 7, HM.FeatureWindow(X), torch.device("cpu"))
