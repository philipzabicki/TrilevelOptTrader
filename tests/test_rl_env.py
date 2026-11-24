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
