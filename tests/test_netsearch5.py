"""Stage-2 networks (extopt/netsearch_nets.py) and the proposal space of extopt/netsearch5.py (needs torch)."""
import random

import pytest

torch = pytest.importorskip("torch")

from trilevel_v1.extopt import netsearch5 as NS
from trilevel_v1.extopt import netsearch_nets as NN


@pytest.mark.parametrize("k", [2, 3, 5])
@pytest.mark.parametrize("W", [2, 3, 7, 16, 33, 64])
def test_tcn_last_step_lattice_equals_full_computation(k, W):
    torch.manual_seed(0)
    enc = NN.TCNEncoder(11, W, 24, k, "SiLU", "ReLU", 0.0, 0.0).double().eval()
    x = torch.randn(5, W, 11, dtype=torch.float64)
    assert NN.tcn_receptive_field(W, k) >= W
    assert torch.allclose(enc(x), enc.forward_full(x), rtol=0, atol=1e-12)


def test_gru_recipe_builds_the_stage1_weights():
    from trilevel_v1.students.market_only import nets as MO
    a = {"family": "GRU", "window": 16, "width": 96, "layers": 2, "dropout_between": 0.1, "dropout_out": 0.0,
         "head_act": "GELU", "head_dropout": 0.1}
    torch.manual_seed(37)
    old = MO.MarketStudent("GRU", 16, 96, 30)
    new = NN.build(a, 30, 37, "cpu")
    so, sn = old.state_dict(), new.state_dict()
    assert list(so) == list(sn)
    assert all(torch.equal(so[k], sn[k]) for k in so)
    x = torch.randn(4, 16, 30)
    old.eval(), new.eval()
    assert torch.equal(old(x), new(x))


def test_zero_dropout_is_identity():
    assert isinstance(NN.drop(0.0), torch.nn.Identity)
    assert isinstance(NN.drop(0.2), torch.nn.Dropout)


class FakeTrial:
    def __init__(self, seed):
        self.r = random.Random(seed)

    def suggest_categorical(self, name, choices):
        return self.r.choice(choices)

    def suggest_int(self, name, low, high, step=1, log=False):
        return self.r.randrange(low, high + 1, step)

    def suggest_float(self, name, low, high, log=False):
        return self.r.uniform(low, high)


def test_every_family_of_the_space_builds_and_runs():
    space = NS.own()["space"]
    seen = set()
    for s in range(200):
        p = NS.suggest(FakeTrial(s), space)
        a, tr = NS.arch_of(p)
        seen.add(a["family"])
        if a["family"] == "GRU" and a["layers"] == 1:
            assert "dropout_between" not in a
        if s % 10:
            continue
        m = NN.build(a, 7, 37, "cpu").eval()
        y = m(torch.randn(3, a["window"], 7))
        assert y.shape == (3, 3) and torch.isfinite(y).all()
        assert set(tr) == {"lr", "batch", "weight_decay"}
    assert seen == set(space["family"])
