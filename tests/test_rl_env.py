"""rl_env_v1: batch/single equivalence, thread invariance, accounting identity, reward recompute, renderer vs
engine log, refusals. Engine-level execution tests (queue priority, partial fills, cancel near fill, ALO/IOC,
fees, funding, margin, liquidation) are Rust unit tests: `cargo test --no-default-features` in rust/hlsim.

Needs the compiled `hlsim` module and the dev fragment btc_20260701 (python -m trilevel_v1.rl.data build ...);
tests skip with the reason when either is missing.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

hlsim = pytest.importorskip("hlsim")
torch = pytest.importorskip("torch")

from trilevel_v1.rl import data as rldata  # noqa: E402

FRAG = "btc_20260701"
ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "configs" / "rl_env_smoke_v1.json"
pytestmark = pytest.mark.skipif(not (rldata.RL_ROOT / "fragments" / FRAG / "market.npz").exists(),
                                reason=f"dev fragment {FRAG} not built")


@pytest.fixture(scope="module")
def market():
    from trilevel_v1.rl import env as E
    return E.make_market(FRAG)[0]


@pytest.fixture(scope="module")
def cfg():
    from trilevel_v1.rl import env as E
    return E.load_config(SMOKE)


def det_actions(o: dict, step: int, salt: np.ndarray) -> np.ndarray:
    """Deterministic (order, leverage) action from the masks, independent of batch layout: the k-th valid one."""
    out = np.zeros((o["mask"].shape[0], 2), np.int64)
    for i, (m, ml) in enumerate(zip(o["mask"], o["lev_mask"])):
        v, w = np.flatnonzero(m), np.flatnonzero(ml)
        out[i, 0] = v[(step * 7919 + int(salt[i])) % len(v)]
        out[i, 1] = w[(step * 104729 + int(salt[i])) % len(w)]
    return out


def run_core(market, cfg, seeds, threads, steps):
    core = hlsim.HlEnv(market, cfg["env"], len(seeds), threads, [])
    o = core.reset(list(seeds))
    salt = np.array([s % 1000 for s in seeds])
    rec = []
    for s in range(steps):
        o = core.step(det_actions(o, s, salt))
        rec.append({k: np.asarray(v).copy() for k, v in o.items()})
    return rec


def test_batch_equals_single_and_threads(market, cfg):
    seeds = [11, 22, 33, 44, 55, 66, 77, 88]
    steps = 30
    b8 = run_core(market, cfg, seeds, 8, steps)
    b1 = run_core(market, cfg, seeds, 1, steps)
    singles = [run_core(market, cfg, [s], 1, steps) for s in seeds]
    for t in range(steps):
        for k in b8[t]:
            assert np.array_equal(b8[t][k], b1[t][k], equal_nan=True), (t, k)
            stacked = np.concatenate([singles[i][t][k] for i in range(len(seeds))])
            assert np.array_equal(b8[t][k].reshape(stacked.shape), stacked, equal_nan=True), (t, k)


def test_accounting_identity_every_step(market, cfg):
    rec = run_core(market, cfg, list(range(100, 132)), 8, 60)
    for o in rec:
        d_eq = o["equity_after"] - o["equity_before"]
        rhs = (o["upnl_after"] - o["upnl_before"]) + o["realized"] + o["funding"] - o["fees"] + o["bad_debt"]
        live = o["t_after"] > o["t_before"]
        assert np.allclose(d_eq[live], rhs[live], atol=1e-6, rtol=0), np.abs(d_eq - rhs).max()
        assert (o["equity_after"][live] > 0).all()


def test_reward_components_count_costs_once(market, cfg):
    from trilevel_v1.rl import reward as rw
    o = run_core(market, cfg, [5, 6, 7, 8], 2, 20)[-1]
    tr = {k: torch.from_numpy(np.asarray(v)) for k, v in o.items() if k not in ("obs", "mask", "lev_mask")}
    out = rw.equity_delta_v1(tr, {"scale": 1.0})
    c = out.components
    assert torch.allclose(c["price_pnl"] - c["fees"] + c["funding"], c["equity_delta"], atol=1e-9)
    assert torch.allclose(out.reward.double(), c["equity_delta"], atol=1e-3)


def test_rollout_recompute_and_renderer_match_engine(tmp_path, cfg):
    from trilevel_v1.rl import recompute, render, rollout
    out = rldata.RL_ROOT / "runs" / "_pytest_rollout"
    info = rollout.run(str(SMOKE), FRAG, 8, 4, 123, 1, [0, 3], "random", out)
    assert info["n_traces"] == 2
    trans = pl.read_parquet(out / "transitions.parquet").sort(["env", "episode", "step"])
    df = recompute.recompute(trans, cfg["reward"]).sort(["env", "episode", "step"])
    assert np.array_equal(df["reward"].to_numpy(), trans["reward"].to_numpy())
    trace = next(p.name for p in out.iterdir() if p.name.startswith("trace_0_"))
    p = render.build_payload(out, trace)
    ev = pl.read_parquet(out / trace / "events.parquet")
    fills = ev.filter(pl.col("kind").is_in([3, 5]))
    assert len(p["fills"]["t_ms"]) == len(fills)
    assert np.allclose(p["fills"]["px"], fills["px"].to_numpy() / 10.0)
    assert np.allclose(p["fills"]["sz"], fills["sz"].to_numpy() / 1e5)
    assert np.allclose(p["fills"]["queue_ahead"], fills["queue_ahead"].to_numpy() / 1e5)
    assert p["fills"]["oid"] == fills["oid"].to_list()
    env_id, ep = (int(x) for x in trace.split("_")[1:3])
    tr = trans.filter((pl.col("env") == env_id) & (pl.col("episode") == ep))
    assert p["steps"]["equity"] == tr["equity_after"].to_list()
    assert len(p["decisions"]) == len(tr)
    # fills in the trace add up to the per-step fill counts of the engine
    assert len(fills) == int(tr["n_fills"].sum())
    # renderer frames decode to the engine's book/account states; decision frames carry the step's "before" state
    import base64, gzip
    unpack = lambda s, dt: np.frombuffer(gzip.decompress(base64.b64decode(s)), dtype=dt)
    book = pl.read_parquet(out / trace / "book.parquet")
    fr = p["frames"]
    assert fr["n"] == len(book)
    assert np.array_equal(unpack(fr["t"], np.float64), book["t"].to_numpy() / 1e6)
    L = p["levels"]
    bpx = unpack(fr["bid_px"], np.int32).reshape(-1, L)
    assert np.array_equal(bpx, np.stack([book[f"bid_px_{j}"].to_numpy() for j in range(L)], 1))
    eq = unpack(fr["equity"], np.float64)
    is_dec = unpack(fr["kind"], np.uint8) == 1
    assert np.allclose(eq[is_dec], tr["equity_before"].to_numpy(), rtol=0, atol=1e-9)
    assert np.array_equal(unpack(fr["pos"], np.int32)[is_dec], tr["pos_before"].to_numpy())
    ostart = unpack(fr["ostart"], np.int32)
    assert ostart[-1] == len(pl.read_parquet(out / trace / "orders.parquet"))


def test_leverage_element_changes_leverage_with_open_position(market, cfg):
    """Leverage is a separate action element: with a position open, a higher target leverage is applied (Hyperliquid
    docs), the order element is unaffected, and the margin stays with the position."""
    core = hlsim.HlEnv(market, cfg["env"], 1, 1, [])
    levs = list(core.leverages)
    cat = core.catalog()
    o = core.reset([7])
    ioc_buy = int(np.flatnonzero((cat["op"] == 5) & (cat["side"] == 1) & (cat["step"] == 0)
                                 & (cat["size_frac"] == min(cfg["env"]["size_fracs"])))[0])
    o = core.step(np.array([[ioc_buy, 0]], np.int64))
    assert o["pos_after"][0] > 0 and o["lev"][0] == levs[0]
    m0 = o["margin_after"][0]
    o = core.step(np.array([[0, len(levs) - 1]], np.int64))  # noop + highest leverage
    assert o["lev_changed"][0] and o["lev_reject"][0] == 0 and o["lev"][0] == levs[-1]
    assert o["act_status"][0] == 0 and o["pos_after"][0] == o["pos_before"][0]
    assert abs(o["margin_after"][0] - m0 - o["funding"][0]) < 1e-9


def test_feature_rows_known_at_observation_time(cfg):
    """Every observation uses a feature row whose minute closed (and whose repair was known) before the
    observation time; the next row would not have been available."""
    from trilevel_v1.rl import features as F
    d = F.out_dir("t221", FRAG)
    if not (d / "features.npz").exists():
        pytest.skip("feature table t221 not built")
    ft = F.FeatureTable("t221", FRAG)
    assert all(g["training_prefix_equal"] for g in ft.meta["generator_checks"])
    assert ft.meta["n_columns"] == len(ft.meta["columns"]) == 162
    _, meta = rldata.load_fragment(FRAG)
    t0 = int(rldata._utc(meta["start"]).timestamp() * 1e9)
    t_obs = t0 + 600 * 10**9 + np.arange(1200, dtype=np.int64) * 60 * 10**9 - int(cfg["env"]["obs_delay_ms"] * 1e6)
    r = ft.rows(t_obs)
    assert (ft.avail[r] <= t_obs).all()
    assert (ft.minute[r] + 60 * 10**9 <= t_obs).all()
    nxt = np.minimum(r + 1, len(ft.avail) - 1)
    assert (ft.avail[nxt] > t_obs).all()
    # with a 200 ms observation delay the minute that closes at the decision itself is never seen
    assert (ft.minute[r] == (t_obs // (60 * 10**9) - 1) * 60 * 10**9).all()
    base = F.FeatureTable("base25", FRAG) if (F.out_dir("base25", FRAG) / "features.npz").exists() else None
    if base is not None:
        assert np.array_equal(base.X, ft.X[:, :25]) and np.array_equal(base.avail, ft.avail)


def test_null_config_refused():
    from trilevel_v1.rl import env as E
    with pytest.raises(ValueError, match="undecided"):
        E.load_config(ROOT / "configs" / "rl_env_v1.json")


def test_holdout_refused():
    with pytest.raises(ValueError, match="holdout"):
        rldata._guard(dt.datetime(2026, 7, 31, tzinfo=dt.timezone.utc), dt.datetime(2026, 8, 2, tzinfo=dt.timezone.utc))


def test_engine_rejects_null_key(market, cfg):
    bad = dict(cfg["env"])
    bad["action_latency_ms"] = None
    with pytest.raises(KeyError):
        hlsim.HlEnv(market, bad, 1, 1, [])


EXEC = ROOT / "configs" / "rl_env_exec_hyb_smoke_v1.json"


def test_exec_config_resolves_table_and_refuses_open_choices():
    from trilevel_v1.rl import env as E
    cfg = E.load_config(EXEC)
    t = cfg["env"]["exec_cal"]
    assert isinstance(t, dict) and t["beyond_best"] == "replay_depth" and t["switch_age_s"] == 1.0
    base = json.loads(EXEC.read_text(encoding="utf-8"))["env"]
    with pytest.raises(ValueError):
        E.resolve_exec({**base, "exec_variant": "median"})
    with pytest.raises(ValueError):
        E.resolve_exec({**base, "exec_beyond_best": None})
    # user decisions 2026-11-24 in the RL config: central + replay_depth for training, adverse for evaluation
    v1 = json.loads((ROOT / "configs" / "rl_env_v1.json").read_text(encoding="utf-8"))
    assert (v1["env"]["exec_variant"], v1["env"]["exec_beyond_best"]) == ("central", "replay_depth")
    assert v1["evaluation"]["exec_variant"] == "adverse" and v1["env"]["equity0_usd"] == 100.0
    adv = E.load_config(EXEC, exec_variant="adverse")
    assert adv["env"]["exec_cal_source"]["variant"] == "adverse"


def test_exec_observation_block_names_and_values(market):
    """The observation carries the estimated bid / ask (at the observation time) with size, availability, source
    and wider-group flag; names line up with the engine's layout."""
    from trilevel_v1.rl import env as E
    cfg = E.load_config(EXEC)
    core = hlsim.HlEnv(market, cfg["env"], 4, 2, [])
    names = E.obs_names(cfg["env"]["obs_levels"], exec_obs=True)
    assert core.obs_dim == len(names) == hlsim.OBS_FIXED + 4 * cfg["env"]["obs_levels"] + hlsim.OBS_EXEC
    o = core.reset([1, 2, 3, 4])
    for _ in range(5):
        o = core.step(np.zeros((4, 2), np.int64))
    ob = np.asarray(o["obs"])
    ix = {n: i for i, n in enumerate(names)}
    assert (ob[:, ix["est_bid_available"]] == 1).all() and (ob[:, ix["est_ask_available"]] == 1).all()
    src = ob[:, ix["est_ask_src_snapshot"]] + ob[:, ix["est_ask_src_trade"]]
    assert (src == 1).all()
    # the trade table is the source exactly when the snapshot is at least 1 s old
    old = ob[:, ix["snapshot_age_s"]] >= 1.0
    assert np.array_equal(ob[:, ix["est_ask_src_trade"]] == 1, old)
    assert (ob[:, ix["est_bid_bps_vs_last_trade"]] <= ob[:, ix["est_ask_bps_vs_last_trade"]]).all()


@pytest.mark.parametrize("variant,beyond", [("central", "replay_depth"), ("adverse", "truncate")])
def test_exec_cal_batch_equals_single_threads_and_identity(market, variant, beyond):
    from trilevel_v1.rl import env as E
    cfg = E.load_config(EXEC)
    base = json.loads(EXEC.read_text(encoding="utf-8"))["env"]
    cfg["env"] = E.resolve_exec({**base, "exec_variant": variant, "exec_beyond_best": beyond})
    seeds = [3, 14, 15, 92, 65, 35]
    steps = 40
    b6 = run_core(market, cfg, seeds, 6, steps)
    b1 = run_core(market, cfg, seeds, 1, steps)
    singles = [run_core(market, cfg, [s], 1, steps) for s in seeds]
    for t in range(steps):
        for k in b6[t]:
            assert np.array_equal(b6[t][k], b1[t][k], equal_nan=True), (t, k)
            stacked = np.concatenate([singles[i][t][k] for i in range(len(seeds))])
            assert np.array_equal(b6[t][k].reshape(stacked.shape), stacked, equal_nan=True), (t, k)
        o = b6[t]
        live = o["t_after"] > o["t_before"]
        d_eq = o["equity_after"] - o["equity_before"]
        rhs = (o["upnl_after"] - o["upnl_before"]) + o["realized"] + o["funding"] - o["fees"] + o["bad_debt"]
        assert np.allclose(d_eq[live], rhs[live], atol=1e-6, rtol=0)
        # a data limit is never an exchange reject and always ends the episode
        dl = o["data_limited"]
        assert (o["truncated"][dl] | o["terminated"][dl]).all()


def test_exec_cal_engine_estimate_equals_python_reference(market):
    """The engine's best-level estimate at the order's arrival equals the Python model evaluated on control days."""
    fits_dir = rldata.RL_ROOT / "runs" / "exec_model_v1" / "fits"
    if not (fits_dir / "fits.json").exists():
        pytest.skip("calibration fits not built (python -m trilevel_v1.rl.execstudy calibrate)")
    from trilevel_v1.rl import execmodel as X, execstudy as S
    from trilevel_v1.rl.compare_l2 import action_index
    arrays, _ = rldata.load_fragment(FRAG)
    fits = S.load_fits(fits_dir)
    env = json.loads((ROOT / "configs" / "rl_compare_l2_tardis_v1.json").read_text())["env"]
    for var in ("c", "a"):
        c = {**env, "exec_model": "cal", "exec_cal": X.engine_table(fits, var, float("inf"), X.SWITCH_AGE_S)}
        core = hlsim.HlEnv(market, c, 2, 2, [])
        cat = core.catalog()
        acts = np.array([[action_index(cat, "IOC", 1, -1, 1.0), 0], [action_index(cat, "IOC", -1, -1, 1.0), 0]])
        t0 = int(np.datetime64("2026-07-01T00:10:00").astype("datetime64[ns]").astype(np.int64))
        core.reset_at([t0, t0])
        px, sz, tb = [], [], []
        for _ in range(240):
            o = core.step(acts)
            px.append(o["est_px"].copy()), sz.append(o["est_sz"].copy()), tb.append(int(o["t_before"][0]))
        ref = X.estimate(arrays, np.array(tb) + int(env["action_latency_ms"] * 1e6), fits, var, X.SWITCH_AGE_S)
        px, sz = np.array(px), np.array(sz)
        assert np.array_equal(px[:, 0], ref["ask"][0]) and np.array_equal(sz[:, 0], ref["ask"][1])
        assert np.array_equal(px[:, 1], ref["bid"][0]) and np.array_equal(sz[:, 1], ref["bid"][1])


PILOT = ROOT / "configs" / "rl_env_pilot_v1.json"


def test_pilot_config_explicit_values_and_policy_input():
    """The pilot fills every key the target config leaves null, with the recorded pilot values; the policy input is
    t221 plus the own account (no simulated bid / ask, snapshot age, estimate source or calibration flag)."""
    from trilevel_v1.rl import env as E
    pc = json.loads(PILOT.read_text(encoding="utf-8"))
    v1 = json.loads((ROOT / "configs" / "rl_env_v1.json").read_text(encoding="utf-8"))
    nulls = {k for k, v in v1["env"].items() if v is None}
    assert nulls == set(pc["pilot_values"]) - {"_comment"}
    assert all(pc["env"][k] == pc["pilot_values"][k] for k in nulls)
    for k, v in v1["env"].items():
        if v is not None:
            assert pc["env"][k] == v, k
    assert pc["env"]["policy_input"] == "account" and pc["features"]["variant"] == "t221"
    cfg = E.load_config(PILOT)
    names = E.obs_names(cfg["env"]["obs_levels"], None, True, "account")
    banned = ("snapshot_age", "src_", "wide", "est_", "spread", "bid0", "ask0", "flow_", "mid")
    assert not [n for n in names if any(b in n for b in banned)]
    sim = E.load_config(PILOT, exec_variant="simple")["env"]
    assert sim["exec_model"] == "simple" and sim["exec_simple"]["slip_bps"] == 1.0


@pytest.mark.parametrize("seed", [11, 12])
def test_policy_input_does_not_depend_on_the_execution_variant(market, seed):
    """Same t221 features and the same own-account state: central, adverse and simple execution give the same
    policy input tensor and masks, while the engine's own observation (simulated bid / ask) differs."""
    from trilevel_v1.rl import env as E
    from trilevel_v1.rl import features as F
    if not (F.out_dir("t221", FRAG) / "features.npz").exists():
        pytest.skip("feature table t221 not built")
    obs, masks, engine_est = {}, {}, {}
    for v in ("central", "adverse", "simple"):
        cfg = E.load_config(PILOT, exec_variant=v)
        env = E.HlEnvTorch(market, cfg, 8, 2, seed, features=E.make_features(cfg, FRAG))
        levs = list(env.core.leverages)
        td = env.reset()
        o, m = [td["observation"].clone()], [torch.cat([td["action_mask"], td["lev_mask"]], 1).clone()]
        for _ in range(30):
            # no order: the own account stays identical across variants
            act = np.stack([np.zeros(8, np.int64), E.keep_leverage({"lev": env.cur_lev}, levs)], 1)
            td.set("action", torch.from_numpy(act))
            td = env.step(td)["next"]
            o.append(td["observation"].clone())
            m.append(torch.cat([td["action_mask"], td["lev_mask"]], 1).clone())
        obs[v], masks[v] = torch.stack(o), torch.stack(m)
        assert obs[v].shape[-1] == hlsim.OBS_ACCOUNT + env.features.dim
        ecfg = {**cfg["env"], "policy_input": "engine_obs"}
        core = hlsim.HlEnv(market, ecfg, 8, 2, [])
        r = core.reset([E.splitmix(seed, i, 1) for i in range(8)])
        engine_est[v] = np.asarray(r["obs"])[:, -hlsim.OBS_EXEC:]
    for v in ("adverse", "simple"):
        assert torch.equal(obs[v], obs["central"]), v
        assert torch.equal(masks[v], masks["central"]), v
    # not vacuous: the simulated best levels the engine keeps internally do differ between variants
    assert not np.array_equal(engine_est["central"], engine_est["simple"])
    # the t221 columns move over the 30 minutes
    assert (obs["central"][-1, :, hlsim.OBS_ACCOUNT:] != obs["central"][0, :, hlsim.OBS_ACCOUNT:]).any()
