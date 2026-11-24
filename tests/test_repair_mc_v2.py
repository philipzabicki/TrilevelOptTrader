"""Repair v2 (configs/market_feature_repair_mc_v2.json): one global calibration over every real minute of the processed
range (later minutes included), availability at each minute's decision time, synthetic flags kept, v1 method unchanged
otherwise. Synthetic arrays only (no market data needed)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from trilevel_v1 import repair_mc as rm
from trilevel_v1 import repair_mc2 as rm2

NS_MIN = rm.NS_MIN


def _arrays(n: int = 4000, seed: int = 0, gaps=((100, 103), (2000, 2001), (3990, 4000))) -> dict:
    rng = np.random.default_rng(seed)
    c = np.round(60000 * np.exp(np.cumsum(rng.normal(0, 4e-4, n))))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + rng.integers(0, 20, n)
    l = np.minimum(o, c) - rng.integers(0, 20, n)
    ve8 = (rng.integers(1, 5000, n) * 1000).astype(np.int64)
    tb8 = (np.round(ve8 * rng.uniform(0, 1, n) / 1000) * 1000).astype(np.int64)
    v = ve8 / 1e8
    a = {"ms": (np.int64(1_750_000_000) * 1_000_000_000 // NS_MIN * NS_MIN) + np.arange(n, dtype=np.int64) * NS_MIN,
         "obs": np.ones(n, bool), "open": o, "high": h.astype(float), "low": l.astype(float), "close": c,
         "volume_btc": v, "volume_quote": v * (l + (h - l) * 0.5), "taker_buy_volume_btc": tb8 / 1e8,
         "trade_count": rng.integers(1, 200, n).astype(np.int64), "volume_btc_e8": ve8, "taker_buy_volume_btc_e8": tb8}
    for k in rm.PRICE:
        a[f"{k}_e8"] = a[k].astype(np.int64) * 100_000_000
    for s, e in gaps:
        a["obs"][s:e] = False
        for k in (*rm.PRICE, "volume_btc", "volume_quote", "taker_buy_volume_btc"):
            a[k][s:e] = np.nan
    return a


def test_config_differs_from_v1_only_in_calibration_availability_and_identity():
    c1 = json.loads(Path("configs/market_feature_repair_mc_v1.json").read_text(encoding="utf-8"))
    c2 = rm2.load_config()
    for k in ("source", "fields", "prices", "volume", "extra_fields"):
        assert c1[k] == c2[k], k
    assert c1["rng"]["base_seed"] == c2["rng"]["base_seed"] and c1["rng"]["rule"] == c2["rng"]["rule"]
    assert c2["calibration"]["mode"] == "global_frozen_history"
    assert c2["availability"]["mode"] == "historical_immediate"
    assert c2["output"]["status_synthetic"] == c1["output"]["status_synthetic"] == "synthetic_mc"
    assert c2["output"]["root"] != c1["output"]["root"]


def test_every_minute_is_available_at_its_decision_time_and_flags_are_kept():
    a = _arrays()
    cfg = rm2.load_config()
    r, recs = rm2.repair(a, cfg, 37)
    dec = a["ms"] + NS_MIN
    assert np.array_equal(r["row_available_ns"], dec)
    assert np.array_equal(r["synthetic"], ~a["obs"])
    assert len(recs) == 3 and all(g["status"] == "REPAIRED" for g in recs)
    assert {g["anchor_kind"] for g in recs} == {"bridge", "left_only_forward"}
    # anchors and physics of v1 still hold
    assert rm.check_physics(r, np.flatnonzero(r["synthetic"]))["ok"]
    s, e = recs[0]["start_row"], recs[0]["end_row"]
    assert r["open"][s] == a["close"][s - 1] and r["close"][e - 1] == a["open"][e]


def test_calibration_is_global_and_uses_later_real_minutes_but_never_hidden_ones():
    a = _arrays()
    cfg = rm2.load_config()
    r, recs = rm2.repair(a, cfg, 37)
    assert all(g["calibration_real_minutes"] == int(a["obs"].sum()) for g in recs)
    # change only real candles AFTER the first gap: its repaired values change (global calibration)
    b = _arrays()
    k = np.arange(2500, 3900)
    b["high"][k] = np.maximum(b["open"][k], b["close"][k]) + 400
    b["high_e8"][k] = b["high"][k].astype(np.int64) * 100_000_000
    r2, _ = rm2.repair(b, cfg, 37)
    s, e = recs[0]["start_row"], recs[0]["end_row"]
    assert not np.array_equal(r["high"][s:e], r2["high"][s:e])
    # masked (hidden-check) minutes leave the calibration set
    hidden = np.zeros(a["ms"].size, bool)
    hidden[500:520] = True
    _, rh = rm2.repair(a, cfg, 37, hidden=hidden)
    assert all(g["calibration_real_minutes"] == int(a["obs"].sum()) - 20 for g in rh)


def test_same_rng_stream_per_gap_as_v1():
    """With the same calibration set the v2 draw of a gap equals v1's (RNG per durable gap id, fixed draw order)."""
    a = _arrays()
    cfg = rm2.load_config()
    s, e = 2000, 2001
    cal, _ = rm2.global_calib(a, a["obs"], cfg)
    x = rm.synth(cal, e - s, float(a["close"][s - 1]), float(a["open"][e]), rm.gap_rng(37, int(a["ms"][s])), cfg)
    r, _ = rm2.repair(a, cfg, 37)
    assert np.array_equal(x["close"], r["close"][s:e]) and np.array_equal(x["volume_btc_e8"], r["volume_btc_e8"][s:e])
