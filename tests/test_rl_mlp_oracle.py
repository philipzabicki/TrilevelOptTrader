"""Unit checks of the MLP study helpers (no data, CPU)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from trilevel_v1.rl import mlp_oracle as MO  # noqa: E402


def test_gather_time_order_current_last():
    Z = torch.arange(10 * 2, dtype=torch.float32).reshape(10, 2)
    off = torch.arange(-3 + 1, 1)
    x = MO.gather(Z, torch.tensor([5, 9]), off)
    assert x.shape == (2, 6)
    assert x[0].tolist() == [6, 7, 8, 9, 10, 11]          # rows 3, 4, 5 -> row 5 last
    assert x[1].tolist()[-2:] == [18, 19]


def test_head_metrics_missing_group_not_zero():
    ce = np.array([1.0, 2.0, 3.0])
    m = MO.head_metrics(ce, np.array([False, False, False]))
    assert m["score"] is None and m["ce_near"] is None and m["status"] == "GROUP_MISSING"
    m = MO.head_metrics(ce, np.array([True, False, False]))
    assert m["score"] == pytest.approx(0.5 * (1.0 + 2.5))


def test_model_heads_and_activations():
    p = {"n_layers": 2, "width": 8, "dropout": 0.1, "history": 4, "lr": 1e-3, "weight_decay": 1e-4,
         "act_0": "gelu", "act_1": "silu"}
    m = MO.build_model(3, p)
    a, b = m(torch.zeros(5, 12))
    assert a.shape == (5, 3) and b.shape == (5, 3)
    acts = [type(x).__name__ for x in m.body]
    assert acts == ["Linear", "GELU", "Dropout", "Linear", "SiLU", "Dropout"]


def test_soft_ce_equals_hard_ce_on_one_hot():
    lg = torch.tensor([[0.2, -1.0, 0.5]])
    q = torch.tensor([[0.0, 0.0, 1.0]])
    assert float(MO.soft_ce(lg, q)) == pytest.approx(float(torch.nn.functional.cross_entropy(lg, torch.tensor([2]))))


def test_cfg_id_ignores_unused_activations():
    p = {"n_layers": 1, "width": 8, "dropout": 0.0, "history": 1, "lr": 1e-3, "weight_decay": 1e-4, "act_0": "relu"}
    assert MO.cfg_id(p) == MO.cfg_id(dict(p, act_3="gelu"))
