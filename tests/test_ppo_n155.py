"""Stage-3 PPO pilot (configs/rl_ppo_n155_pilot_v1.json): n155 inside actor / critic, data plan, holdout guard."""
import datetime as dt

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchrl")

from trilevel_v1.extopt import netsearch_nets as NS  # noqa: E402
from trilevel_v1.rl import cont_action as CA  # noqa: E402
from trilevel_v1.rl import data as rldata  # noqa: E402
from trilevel_v1.rl import ppo_n155 as M  # noqa: E402
from trilevel_v1.rl import ppo_nets as PN  # noqa: E402

UTC = dt.timezone.utc
needs_n155 = pytest.mark.skipif(not (M.NS5 / "trials" / "n155" / "proposal.json").exists(), reason="local netsearch5_v1 n155 data missing")


def _net(out_sizes, F=155, seed=0):
    torch.manual_seed(seed)
    tab = PN.SignalTable(torch.randn(50, F))
    spec = M.P()["actor"]
    return PN.Net(spec, F, out_sizes, PN._Holder(tab)), tab, spec


@needs_n155
def test_no_dropout_and_recipe():
    a = M.n155_arch()
    assert a["family"] == "TRANSFORMER" and a["window"] == 4 and a["dim"] == 40 and a["layers"] == 3
    assert all(a[k] == 0.0 for k in ("dropout_attn", "dropout_ff", "dropout_res", "head_dropout"))
    net, _, _ = _net([1])
    assert not any(isinstance(m, torch.nn.Dropout) for m in net.modules())
    assert all(b.attn.dropout == 0.0 for b in net.enc.blocks)


@needs_n155
def test_encoder_is_the_netsearch_transformer():
    net, tab, spec = _net([1])
    a = spec["arch"]
    ref = NS.TransformerEncoder(155, 4, a["dim"], a["heads"], a["layers"], a["ff_mult"], a["act"], 0.0, 0.0, 0.0)
    ref.load_state_dict(net.enc.state_dict())
    idx = torch.tensor([3, 10, 49])
    x = tab.window(idx, 4)
    assert torch.equal(net.encode(x), ref(x))
    # window = rows r-3 .. r, oldest first
    assert torch.equal(x[1], tab.X[7:11])


@needs_n155
def test_actor_critic_separate_and_shapes():
    sp = {"lev_max": 40, "size_frac_min": 0.01, "sl_bps_min": 1.0, "sl_bps_max": 1e4, "tp_bps_min": 1.0,
          "tp_bps_max": 1e5}
    tab = PN.SignalTable(torch.randn(30, 155))
    P = M.P()
    actor, critic, _ = PN.build(P["actor"], P["critic"], 155, sp, tab, torch.device("cpu"))
    a_ids = {id(p) for p in actor.parameters()}
    assert not a_ids & {id(p) for p in critic.parameters()}
    net = actor.module[0].module if hasattr(actor.module[0], "module") else None
    out = PN.Net(P["actor"], 155, CA.sizes(sp), PN._Holder(tab))(torch.tensor([5, 6]), torch.zeros(2, 24))
    assert [o.shape[-1] for o in out] == CA.sizes(sp)
    v = critic.module(torch.tensor([5]), torch.zeros(1, 24))
    assert v.shape == (1, 1)
    del net


def test_rows_last_available():
    at = np.array([60, 120, 180, 240], np.int64)
    r = M.Rows(at)
    assert r.rows([60, 119, 120, 1000]).tolist() == [0, 0, 1, 3]
    with pytest.raises(ValueError):
        r.rows([59])


def test_fragments_contiguous_and_before_holdout():
    fr = M.fragment_plan()
    s = [M.utc(f["start"]) for f in fr]
    e = [M.utc(f["end"]) for f in fr]
    assert s[0] == dt.datetime(2025, 4, 21, 10, 48, tzinfo=UTC)
    assert e[-1] == dt.datetime(2026, 11, 1, tzinfo=UTC)
    assert all(a == b for a, b in zip(e[:-1], s[1:]))              # nothing left out
    assert all(0 < (b - a).total_seconds() <= 7 * 86400 for a, b in zip(s, e))
    for f in M.folds():
        end = M.utc(f["train"][1])
        names = set(M.fold_fragments(f))
        assert all((M.utc(x["end"]) <= end) == (x["name"] in names) for x in fr)
        assert any(M.utc(x["end"]) == end for x in fr)


def test_guard_boundary():
    b = rldata.HOLDOUT_START_PIPELINE
    rldata._guard(dt.datetime(2026, 10, 1, tzinfo=UTC), b, boundary=b)
    with pytest.raises(ValueError):
        rldata._guard(dt.datetime(2026, 10, 31, tzinfo=UTC), b + dt.timedelta(minutes=1), boundary=b)
    with pytest.raises(ValueError):
        rldata._guard(dt.datetime(2026, 10, 1, tzinfo=UTC), b, allow_holdout=True, boundary=b)
    with pytest.raises(ValueError):                                 # default boundary unchanged for older studies
        rldata._guard(dt.datetime(2026, 7, 31, tzinfo=UTC), dt.datetime(2026, 8, 2, tzinfo=UTC))


@needs_n155
def test_thresholds_whole_steps():
    B = M.P()["ppo"]["num_envs"]
    assert all(t % B == 0 for t in M.THR) and M.THR[-1] == 6_021_120
