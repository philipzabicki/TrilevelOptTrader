"""Gate x short-history encoders (trilevel_v1.rl.gate_models): window indexing, causality, gate initialisation,
repeat control and the group map."""
from __future__ import annotations

import hashlib
import json

import pytest

torch = pytest.importorskip("torch")

from trilevel_v1.rl import hpo_models as HM  # noqa: E402
from trilevel_v1.rl import gate_models as GM  # noqa: E402

F, G = 12, 4
SIZES = [6, 3, 4, 4]


@pytest.fixture()
def groups(tmp_path):
    m = {"columns": [{"column": f"c{i}", "group_index": i % G} for i in range(F)]}
    p = tmp_path / "groups.json"
    p.write_text(json.dumps(m), encoding="utf-8")
    return str(p), hashlib.sha256(p.read_bytes()).hexdigest()


def params(v, groups):
    tcn = {"A": None, "B": None, "C": "history", "D": "history", "Cr": "repeat", "Dr": "repeat"}[v]
    p = {"family": "enc", "variant": v, "window": 16 if tcn == "history" else 1, "width": 32, "enc_hidden": 16,
         "enc_dim": 8, "gate": v in ("B", "D", "Dr"), "tcn_input": tcn}
    if p["gate"]:
        p["groups"], p["groups_sha256"] = groups
    if tcn:
        p["tcn_steps"], p["tcn_kernel"] = 16, 2
    return p


def net(v, groups, X, seed=0):
    torch.manual_seed(seed)
    n = HM.Net(params(v, groups), F, SIZES, HM._Holder(HM.FeatureWindow(X))).double()
    return n


def out(n, idx, X):
    n.holder.fw = HM.FeatureWindow(X)
    acc = torch.zeros(len(idx), HM.ACCOUNT_DIM, dtype=torch.float64)
    return torch.cat(n(torch.tensor(idx), acc), -1)


def test_window_rows_oldest_to_newest():
    X = torch.arange(40, dtype=torch.float64).reshape(40, 1)
    w = HM.FeatureWindow(X).window(torch.tensor([20]), 16)
    assert w[0, :, 0].tolist() == list(range(5, 21))


@pytest.mark.parametrize("v", ["A", "B", "C", "D", "Cr", "Dr"])
def test_no_future_rows(v, groups):
    torch.manual_seed(1)
    X = torch.randn(60, F, dtype=torch.float64)
    n = net(v, groups, X)
    y0 = out(n, [30], X)
    X2 = X.clone()
    X2[31:] = torch.randn(29, F, dtype=torch.float64) * 5
    assert torch.equal(out(n, [30], X2), y0)


@pytest.mark.parametrize("v,lag,changes", [
    ("A", 1, False), ("B", 1, False), ("Cr", 1, False), ("Dr", 1, False),
    ("C", 1, True), ("C", 15, True), ("C", 16, False), ("D", 15, True), ("D", 16, False)])
def test_history_dependence(v, lag, changes, groups):
    torch.manual_seed(2)
    X = torch.randn(60, F, dtype=torch.float64)
    n = net(v, groups, X)
    y0 = out(n, [30], X)
    X2 = X.clone()
    X2[30 - lag] += 3.0
    assert (not torch.equal(out(n, [30], X2), y0)) == changes


def test_gates_start_at_one(groups):
    torch.manual_seed(3)
    X = torch.randn(60, F, dtype=torch.float64)
    a, b = net("A", groups, X, seed=5), net("B", groups, X, seed=5)
    assert torch.equal(b.enc.multipliers(X), torch.ones(60, G, dtype=torch.float64))
    sa = a.state_dict()
    b.load_state_dict({**{k: v for k, v in b.state_dict().items() if k.startswith("enc.gate_lin")}, **sa})
    assert torch.equal(out(a, [10, 30], X), out(b, [10, 30], X))


def test_gate_scales_whole_group(groups):
    X = torch.randn(5, F, dtype=torch.float64)
    n = net("B", groups, X)
    with torch.no_grad():
        n.enc.gate_lin.bias[1] = 10.0           # group 1 multiplier -> ~2
    g = n.enc.gated(X) / X
    gid = torch.arange(F) % G
    assert torch.allclose(g[:, gid == 1], torch.full_like(g[:, gid == 1], 2.0), atol=1e-4)
    assert torch.allclose(g[:, gid != 1], torch.ones_like(g[:, gid != 1]))


def test_repeat_control_equals_history_on_constant_trajectory(groups):
    torch.manual_seed(4)
    X = torch.randn(60, F, dtype=torch.float64)
    X[15:31] = X[30]                              # rows 15..30 identical: the trajectory is 16 copies of row 30
    for v in ("C", "D"):
        h, r = net(v, groups, X, seed=7), net(v + "r", groups, X, seed=7)
        r.load_state_dict(h.state_dict())
        assert torch.allclose(out(h, [30], X), out(r, [30], X))


def test_tcn_receptive_field_is_16(groups):
    X = torch.randn(40, F, dtype=torch.float64)
    assert net("C", groups, X).enc.receptive_field == 16


def test_group_map_covers_all_columns():
    from trilevel_v1.rl import data as rldata
    if not (rldata.RL_ROOT / "features2" / "meta.json").exists():
        pytest.skip("feature table metadata not available")
    from trilevel_v1.rl import gate_tcn
    g = gate_tcn.build_groups()
    assert g["n_columns"] == 354 and len(g["columns"]) == 354
    assert sum(x["n_columns"] for x in g["groups"]) == 354
    assert len({c["column"] for c in g["columns"]}) == 354
