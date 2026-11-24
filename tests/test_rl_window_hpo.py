"""Window study (rl_window_hpo_v1): policy input, window order across fragments, execution-variant independence,
continuous evaluation account across day / file boundaries, models, schedule and micro-batching."""
import datetime as dt

import numpy as np
import pytest

pytest.importorskip("hlsim")
torch = pytest.importorskip("torch")

from trilevel_v1.rl import data as rldata  # noqa: E402
from trilevel_v1.rl import env as E  # noqa: E402
from trilevel_v1.rl import hpo_data as HD  # noqa: E402

NS = rldata.NS
FEAT = rldata.RL_ROOT / "features2" / "meta.json"
needs_data = pytest.mark.skipif(not FEAT.exists() or not (rldata.RL_ROOT / "fragments" / "eval_jul_1" / "meta.json").exists(),
                                reason="features2 table / evaluation fragments not built")


@pytest.fixture(scope="module")
def fs():
    from trilevel_v1.rl import features2 as F2
    return F2.FeatureSource()


def _ts(s):
    return int(dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc).timestamp()) * NS


def _env_cfg(variant="central", **kw):
    cfg = HD.load_cfg()
    env = dict(HD.env_config(cfg, variant)["env"])
    env.update(kw)
    return cfg, env


@needs_data
def test_account_input_drops_episode_progress(fs):
    from trilevel_v1.rl.hpo_train import Obs
    _, env = _env_cfg()
    o = Obs(env, fs, torch.device("cpu"))
    assert "episode_progress" not in o.names and len(o.names) == 24
    assert o.names[:3] == ["pos_notional_rel", "entry_bps_vs_mark", "margin_rel"]
    assert o.names[-6:] == ["sl_on", "sl_bps_vs_mark", "tp_on", "tp_bps_vs_mark", "sl_fired_since_obs", "tp_fired_since_obs"]


@needs_data
def test_window_is_consecutive_minutes_and_equal_in_two_fragments(fs):
    """The same decision time in a weekly training fragment and in the continuous evaluation fragment gives the same
    feature window (rows of the shared table, oldest -> newest, last closed minute before the observation)."""
    from trilevel_v1.rl.hpo_models import FeatureWindow
    from trilevel_v1.rl.hpo_train import Obs
    _, env = _env_cfg(episode_len_ms=3_600_000)
    t = _ts("2026-07-24T00:00:00")          # inside btc_20260723_7d and inside eval_jul_1
    X = torch.from_numpy(fs.X[:, :8].copy())
    fw = FeatureWindow(X)
    got = []
    for frag in ("btc_20260723_7d", "eval_jul_1"):
        m, _ = E.make_market(frag)
        core = __import__("hlsim").HlEnv(m, env, 1, 1)
        out = core.reset_at([t + 60 * NS])
        td = Obs(env, fs, torch.device("cpu")).td(out)
        got.append((int(td["feat_idx"][0]), td["account"].numpy().copy()))
    assert got[0][0] == got[1][0]
    np.testing.assert_array_equal(got[0][1], got[1][1])
    r = got[0][0]
    W = 128
    win = fw.window(torch.tensor([r]), W)[0].numpy()
    np.testing.assert_array_equal(win, fs.X[r - W + 1:r + 1, :8])
    mins = fs.minute[r - W + 1:r + 1]
    assert (np.diff(mins) == 60 * NS).all()
    # last row = minute closed before the observation (decision 00:01:00 - 200 ms -> minute 23:59..00:00 closed? no:
    # the minute [00:00, 00:01) closes at 00:01:00 > observation time, so the last row is 23:59)
    assert mins[-1] == t - 60 * NS
    # the window of the first decision of a fragment reaches into the previous fragment's period
    assert mins[0] < t


@needs_data
def test_policy_input_and_masks_identical_across_execution_variants(fs):
    from trilevel_v1.rl.hpo_train import Obs
    import hlsim
    t = _ts("2026-07-25T12:00:00")
    m, _ = E.make_market("btc_20260723_7d")
    outs = {}
    for v in ("central", "adverse", "simple"):
        _, env = _env_cfg(v, episode_len_ms=3_600_000)
        core = hlsim.HlEnv(m, env, 1, 1)
        o = Obs(env, fs, torch.device("cpu"))
        out = core.reset_at([t])
        seq = []
        for k in range(20):          # no fills: leverage changes and empty SL / TP elements only
            td = o.td(out)
            seq.append({x: td[x].numpy().copy() for x in ("feat_idx", "account", "action_mask", "lev_mask",
                                                          "sl_mask", "tp_mask")})
            out = core.step(np.array([[0, k % 3, 0, 0]], np.int64))
        outs[v] = seq
    for v in ("adverse", "simple"):
        for a, b in zip(outs["central"], outs[v]):
            for x in a:
                np.testing.assert_array_equal(a[x], b[x])


def _mark_path(frag):
    arr, _ = rldata.load_fragment(frag)
    return arr["mk_t"], arr["mark_px"]


@needs_data
def test_position_opened_before_midnight_closes_by_sl_tp_after_it():
    """One continuous account in the evaluation fragment eval_jul_1: a long or short opened before 00:00 (day file and
    hourly l2Book file boundary) is closed by its SL or TP after the boundary, with the account carried over."""
    import hlsim
    cfg, env = _env_cfg(episode_len_ms=4 * 3_600_000, data_limit_continue=True)
    mt, mp = _mark_path("eval_jul_1")
    mid = _ts("2026-07-12T00:00:00")
    found = None
    for start_min in range(30, 0, -5):             # open at 23:30 .. 23:55
        t0 = mid - start_min * 60 * NS
        k0 = np.searchsorted(mt, t0 + 300_000_000, side="right") - 1
        m0 = mp[k0]
        before = (mt > t0) & (mt <= mid)
        after = (mt > mid) & (mt <= t0 + 3 * 3_600 * NS)
        for side in (1, -1):
            for j, bps in enumerate(env["sl_bps"]):
                lo, hi = m0 * (1 - bps * 1e-4), m0 * (1 + bps * 1e-4)
                inside = ((mp[before] > lo) & (mp[before] < hi)).all()
                crossed = ((mp[after] <= lo) | (mp[after] >= hi)).any()
                if inside and crossed:
                    found = (t0, side, j)
                    break
            if found:
                break
        if found:
            break
    assert found, "no SL / TP crossing after midnight found in the data"
    t0, side, j = found
    m, meta = E.make_market("eval_jul_1")
    core = hlsim.HlEnv(m, env, 1, 1)
    core.reset_at([t0])
    nf = len(env["size_fracs"])
    lev = env["leverages"].index(5)
    first = np.array([[2 + (0 if side > 0 else nf) + env["size_fracs"].index(0.25), lev, 2 + j, 2 + j]], np.int64)
    hold = np.array([[0, lev, 0, 0]], np.int64)
    out = core.step(first)
    assert out["pos_after"][0] != 0
    eq_prev = float(out["equity_after"][0])
    fired_t = None
    pos_at_mid = None
    for k in range(1, 240):
        out = core.step(hold)
        assert abs(float(out["equity_before"][0]) - eq_prev) < 1e-9      # one account, no reset at the boundary
        eq_prev = float(out["equity_after"][0])
        if out["t_before"][0] <= mid < out["t_after"][0] + 1:
            pos_at_mid = int(out["pos_before"][0]) if out["t_before"][0] == mid else pos_at_mid
        n = int(out["sl_n"][0]) + int(out["tp_n"][0])
        if n:
            fired_t = max(int(out["sl_trig_t"][0]), int(out["tp_trig_t"][0]))
            assert out["pos_after"][0] == 0
            break
    assert fired_t is not None and fired_t > mid
    assert pos_at_mid not in (None, 0)
    assert not out["truncated"][0] and not out["terminated"][0]


def test_eval_segments_follow_data_coverage_only():
    cfg = HD.load_cfg()
    s = HD.segments(cfg, "jul")
    assert [(x["start"][:10], x["end"][:10]) for x in s] == [("2026-07-01", "2026-07-08"), ("2026-07-09", "2026-08-01")]
    assert sum(x["days"] for x in s) == 30


def test_visit_sequence_extends():
    from trilevel_v1.rl.hpo_train import visit_sequence
    fr = [f"f{i}" for i in range(38)]
    a = visit_sequence(fr, 37, 4, 196)
    b = visit_sequence(fr, 37, 4, 391)
    assert sum(n for *_, n in a) == 196 and sum(n for *_, n in b) == 391
    assert b[:len(a)] == a
    assert visit_sequence(fr, 38, 4, 196) != a


def test_lowdisc_schedule_covers_the_period_before_the_first_checkpoint():
    """v2 schedule: one iteration per visit, every fragment once per pass, consecutive visits spread over the period;
    a longer budget extends a shorter one."""
    from trilevel_v1.rl.hpo_train import visit_sequence
    fr = [f"f{i:02d}" for i in range(38)]
    a = visit_sequence(fr, 37, 1, 49, "lowdisc")
    assert {f for _, f, _ in a[:38]} == set(fr)
    idx = [int(f[1:]) for _, f, _ in a[:8]]
    assert max(idx) - min(idx) >= 25                       # the first visits already span most of the period
    assert visit_sequence(fr, 37, 1, 196, "lowdisc")[:49] == a
    assert visit_sequence(fr, 38, 1, 49, "lowdisc") != a


@pytest.mark.parametrize("fam,W",[("mlp", 1), ("mlp", 8), ("gru", 8), ("tcn", 16), ("tcn", 128), ("transformer", 8)])
def test_models_forward_backward(fam, W):
    from trilevel_v1.rl import hpo_models as HM
    from tensordict import TensorDict
    F = 6
    fw = HM.FeatureWindow(torch.randn(300, F))
    p = {"family": fam, "window": W, "width": 64, "mlp_layers": 2, "gru_layers": 2, "tcn_kernel": 3,
         "transformer_blocks": 1, "transformer_heads": 4, "entropy_coeff": 0.01}
    actor, critic, _ = HM.build(p, F, 10, 7, 7, 7, fw, torch.device("cpu"))
    td = TensorDict({"feat_idx": torch.arange(200, 205), "account": torch.randn(5, 24),
                     "action_mask": torch.ones(5, 10, dtype=torch.bool), "lev_mask": torch.ones(5, 7, dtype=torch.bool),
                     "sl_mask": torch.ones(5, 7, dtype=torch.bool), "tp_mask": torch.ones(5, 7, dtype=torch.bool)}, [5])
    out = actor(td.clone())
    assert out["action"].shape == (5, 4)
    v = critic(td.clone())["state_value"]
    assert v.shape == (5, 1)
    v.sum().backward()
    if fam == "tcn":
        assert critic.module.enc.receptive_field >= W


@pytest.mark.parametrize("W,k", [(8, 3), (16, 5), (32, 3), (64, 5), (128, 3), (128, 5)])
def test_tcn_pruned_equals_full_causal_tcn(W, k):
    """The pruned TCN (only the positions the newest minute depends on) is the same function as the full causal TCN,
    values and gradients."""
    from trilevel_v1.rl.hpo_models import Encoder
    torch.manual_seed(1)
    enc = Encoder("tcn", 6, W, 16, {"tcn_kernel": k}).double()
    x = torch.randn(4, W, 6, dtype=torch.float64)
    a = enc(x)
    b = enc.tcn_full(enc.inp(x))
    torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    ga = torch.autograd.grad(a.sum(), list(enc.parameters()), allow_unused=True)
    gb = torch.autograd.grad(enc.tcn_full(enc.inp(x)).sum(), list(enc.parameters()), allow_unused=True)
    for u, v in zip(ga, gb):
        torch.testing.assert_close(u, v, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("W,blocks", [(8, 1), (16, 2), (128, 2)])
def test_transformer_last_token_equals_full_encoder(W, blocks):
    from trilevel_v1.rl.hpo_models import Encoder
    torch.manual_seed(2)
    enc = Encoder("transformer", 6, W, 16, {"transformer_blocks": blocks, "transformer_heads": 4}).double()
    x = torch.randn(3, W, 6, dtype=torch.float64)
    a = enc(x)
    b = enc.tf_full(enc.inp(x))
    torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)
    ga = torch.autograd.grad(a.sum(), list(enc.parameters()))
    gb = torch.autograd.grad(enc.tf_full(enc.inp(x)).sum(), list(enc.parameters()))
    for u, v in zip(ga, gb):
        torch.testing.assert_close(u, v, rtol=1e-8, atol=1e-10)


def test_tcn_levels_cover_window():
    from trilevel_v1.rl.hpo_models import tcn_levels
    for k in (3, 5):
        for W in (8, 16, 32, 64, 128):
            L = tcn_levels(W, k)
            assert 1 + (k - 1) * (2 ** L - 1) >= W
            assert L == 1 or 1 + (k - 1) * (2 ** (L - 1) - 1) < W


def test_micro_batching_equals_full_minibatch():
    """Gradient of one PPO minibatch is the same whether it is processed whole or in micro-batches."""
    from tensordict import TensorDict
    from torchrl.objectives import ClipPPOLoss
    from torchrl.objectives.ppo import _standardize
    from trilevel_v1.rl import hpo_models as HM
    torch.manual_seed(0)
    F, n = 5, 64
    fw = HM.FeatureWindow(torch.randn(400, F))
    p = {"family": "gru", "window": 8, "width": 32, "gru_layers": 1}
    actor, critic, _ = HM.build(p, F, 10, 7, 7, 7, fw, torch.device("cpu"))
    loss = ClipPPOLoss(actor, critic, clip_epsilon=0.2, entropy_coeff=0.01, normalize_advantage=False)
    td = TensorDict({"feat_idx": torch.randint(10, 400, (n,)), "account": torch.randn(n, 24),
                     "action_mask": torch.ones(n, 10, dtype=torch.bool), "lev_mask": torch.ones(n, 7, dtype=torch.bool),
                     "sl_mask": torch.ones(n, 7, dtype=torch.bool), "tp_mask": torch.ones(n, 7, dtype=torch.bool)}, [n])
    with torch.no_grad():
        td = actor(td)
    td.set("advantage", _standardize(torch.randn(n, 1)))
    td.set("value_target", torch.randn(n, 1))
    td.set("state_value", torch.randn(n, 1))

    def grads(micro):
        loss.zero_grad()
        for u in range(0, n, micro):
            part = td[u:u + micro]
            ld = loss(part)
            ((ld["loss_objective"] + ld["loss_critic"] + ld["loss_entropy"]) * part.shape[0] / n).backward()
        return [q.grad.clone() for q in loss.parameters() if q.grad is not None]

    a, b = grads(n), grads(16)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
