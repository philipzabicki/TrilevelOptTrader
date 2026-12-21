"""Unit tests for trilevel_v1.featgen.rp_norm."""
import numpy as np
import pytest

from trilevel_v1.featgen import profile_batch, rp_norm


def _ohlcv(n=4000, seed=7):
    rng = np.random.default_rng(seed)
    c = 80000.0 * np.exp(np.cumsum(rng.normal(0, 8e-4, n)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1.0 + np.abs(rng.normal(0, 4e-4, n)))
    l = np.minimum(o, c) * (1.0 - np.abs(rng.normal(0, 4e-4, n)))
    v = rng.gamma(2.0, 5.0, n)
    cols = {"open": o, "high": h, "low": l, "close": c, "volume": v}
    gaps = [i for i in (500, 501, 1800) if i < n]
    for k in cols:
        cols[k] = cols[k].copy()
        cols[k][gaps] = np.nan
    return cols


PARAMS = dict(
    bin_size=50,
    neighbor_bins=2.5,
    short_local_window=16,
    short_half_life=60,
    medium_local_window=32,
    medium_half_life=2000,
    long_local_window=48,
    long_half_life=15000,
    all_local_window=40,
    wick_power=1.5,
    distance_power=0.8,
    min_reaction_strength=0.0002,
)


@pytest.mark.parametrize("mode", ["global_plus_local_imb", "global_share", "local_share"])
def test_normalized_all_chunk_continuation_is_bit_identical(mode):
    cols = _ohlcv()
    full = rp_norm.NormalizedReactionAll(PARAMS, mode=mode).run(cols)
    gen = rp_norm.NormalizedReactionAll(PARAMS, mode=mode)
    cuts = [0, 1, 500, 502, 1800, 2500, 4000]
    parts = [gen.run({k: v[a:b] for k, v in cols.items()}) for a, b in zip(cuts[:-1], cuts[1:])]
    chunked = np.vstack(parts)
    assert np.array_equal(chunked, full, equal_nan=True)
    # Missing candles stay NaN across all 7 columns
    for idx in (500, 501, 1800):
        assert np.all(np.isnan(full[idx]))


@pytest.mark.parametrize("mode", ["global_plus_local_imb", "global_share", "local_share"])
def test_normalized_all_bounds_and_parity_with_rp21_on_other_horizons(mode):
    cols = _ohlcv(2500, seed=11)
    raw = profile_batch.ReactionBatch(PARAMS).run(cols)
    z, names = rp_norm.build_rp_matrix(PARAMS, cols, mode)
    assert z.shape == raw.shape
    assert len(names) == 28
    # First 21 columns (short, medium, long) and last 2 (all center_dist) must match rp-2.1 bit-for-bit
    assert np.array_equal(z[:, :21], raw[:, :21], equal_nan=True)
    np.testing.assert_allclose(z[:, 26:28], raw[:, 26:28], rtol=0.0, atol=1e-12, equal_nan=True)
    valid = np.isfinite(cols["close"])
    assert np.all((z[valid, 21:25] >= 0.0) & (z[valid, 21:25] <= 1.0 + 1e-12))
    assert np.all((z[valid, 25] >= -1.0 - 1e-12) & (z[valid, 25] <= 1.0 + 1e-12))


def test_no_all_mode_drops_only_all_horizon():
    cols = _ohlcv(1000, seed=3)
    raw = profile_batch.ReactionBatch(PARAMS).run(cols)
    z, names = rp_norm.build_rp_matrix(PARAMS, cols, "no_all")
    assert z.shape == (1000, 21)
    assert all("_all_" not in n for n in names)
    assert np.array_equal(z, raw[:, :21], equal_nan=True)
