"""Unit tests for Stage-1 v2 (`rp-2.2` one-pass kernel, split validation, and full-pool runner)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from trilevel_v1.featgen import gen3, profile_batch, rp_norm, stage1_v2


def _ohlcv(n=4000, seed=17):
    rng = np.random.default_rng(seed)
    c = 65000.0 * np.exp(np.cumsum(rng.normal(0.0, 9e-4, n)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0.0, 4e-4, n)))
    l = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0.0, 4e-4, n)))
    v = rng.gamma(2.0, 5.0, n)
    cols = {"open": o, "high": h, "low": l, "close": c, "volume": v}
    for k in cols:
        cols[k] = cols[k].copy()
        cols[k][[400, 401, 1750]] = np.nan
    return cols


def _rp_params():
    return {
        "bin_size": 120,
        "neighbor_bins": 2.5,
        "wick_power": 1.2,
        "distance_power": 1.0,
        "min_reaction_strength": 1e-4,
        "short_half_life": 120,
        "medium_half_life": 1440,
        "long_half_life": 14400,
        "short_local_window": 24,
        "medium_local_window": 48,
        "long_local_window": 64,
        "all_local_window": 96,
    }


def test_reaction_batch_v2_bit_identical_to_reference_and_selected_rows():
    cols = _ohlcv(3000)
    p = _rp_params()
    ref, _ = rp_norm.build_rp_matrix(p, cols, "global_plus_local_imb")
    fast_full = rp_norm.ReactionBatchV2(p).run(cols)
    assert np.array_equal(fast_full, ref, equal_nan=True)

    # Non-contiguous scattered rows including NaN gaps
    rows = np.array([0, 1, 55, 400, 401, 402, 999, 1750, 2999], dtype=np.int64)
    fast_sel = rp_norm.ReactionBatchV2(p).run_selected(cols, rows)
    assert np.array_equal(fast_sel, fast_full[rows], equal_nan=True)

    # First 21 columns (short/medium/long) stay bit-identical to rp-2.1
    rp21 = profile_batch.ReactionBatch(p).run(cols)
    assert np.array_equal(fast_full[:, :21], rp21[:, :21], equal_nan=True)


def test_reaction_batch_v2_chunk_continuation_and_empty_chunk():
    cols = _ohlcv(2500)
    p = _rp_params()
    full = rp_norm.ReactionBatchV2(p).run(cols)
    gen = rp_norm.ReactionBatchV2(p)
    cuts = [0, 1, 400, 401, 1200, 1200, 2500]  # includes empty chunk [1200:1200]
    parts = [gen.run({k: v[a:b] for k, v in cols.items()}) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    assert np.array_equal(np.vstack(parts), full, equal_nan=True)
    assert gen.state_bytes() == gen3.ReactionProfile4(p).state_bytes() + 8


def test_rp22_keys_never_collide_with_rp21():
    p = _rp_params()
    assert rp_norm.key_v2("RP", p) != gen3.key("RP", p)
    assert rp_norm.column_names_v2("RP", p) != gen3.column_names("RP", p)
    assert len(rp_norm.column_names_v2("RP", p)) == 28
    # Non-RP families keep identical keys & columns
    ma = {"ma_type": "EMA", "ma_period": 20, "source": "close"}
    assert rp_norm.key_v2("MA", ma) == gen3.key("MA", ma)
    assert rp_norm.column_names_v2("MA", ma) == gen3.column_names("MA", ma)


def test_split_val_samples_strictly_disjoint_and_deterministic(monkeypatch):
    # Synthetic teacher factory mimicking adaptive_rounds.sample
    n = 12000
    mask = np.ones(n, dtype=bool)
    mask[[2500, 5500, 8500]] = False
    edges = np.array([1000, 3000, 6000, 9000, 12000], dtype=np.int64)

    def fake_sample(ctx, dev, seed, train, val):
        from trilevel_v1.featgen import mcmp, metric5
        sf = mcmp.make_folds(mask, edges, train, val, seed, "extopt_outer_fold0", sequence_minutes=None)
        t = metric5.Teacher.__new__(metric5.Teacher)
        t.mask = mask
        t.edges = edges
        t.folds = [{"fold": f["fold"], "train": f["train"], "val_block": (f["a"], f["b"]), "val": f["val"]} for f in sf]
        t.signature = {"sample": "init"}
        t.inner = [{"fold": f["fold"], "val_rows": len(f["val"])} for f in sf]
        return t

    monkeypatch.setattr(stage1_v2.adaptive_rounds, "sample", fake_sample)
    s1, l1, a1 = stage1_v2.split_val_samples(SimpleNamespace(), SimpleNamespace(), 42, 400, 800, 500)
    s2, l2, a2 = stage1_v2.split_val_samples(SimpleNamespace(), SimpleNamespace(), 42, 400, 800, 500)
    assert a1 == a2
    assert len(a1) == 3
    for f1, f2, f2b in zip(s1.folds, l1.folds, l2.folds, strict=True):
        assert len(f1["val"]) == 500 and len(f2["val"]) == 500
        assert np.intersect1d(f1["val"], f2["val"]).size == 0
        assert np.array_equal(f2["val"], f2b["val"])
        a, b = f1["val_block"]
        assert f2["train"].max() < a <= f2["val"].min() <= f2["val"].max() < b
    assert l1.signature["sample"] != s1.signature["sample"]
    assert l1.signature["split_validation"] == "stage1-split-val-v1"


def test_stage1_v2_runner_schedule_validation():
    from trilevel_v1.extopt import common as C, stage1_v2_runner as R
    exp = C.jread(R.CONFIG)
    jobs = R.schedule(exp)
    assert len(jobs) == 24
    assert jobs[0] == ("t34", 42) and jobs[-1] == ("t45", 43)
    with pytest.raises(ValueError):
        R.schedule(dict(exp, budget=512))
