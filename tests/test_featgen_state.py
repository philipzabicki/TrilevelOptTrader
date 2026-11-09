"""Generator state save / load (featgen/state.py) and VP / RP parity with the source incl. long horizons and `all`.

Tolerances fixed in advance: our own code paths (batch vs chunks with the state written to disk and read back)
must be bit-identical; the source VP / RP builders (features/volume_profile_fixed_range.py,
reaction_profile_fixed_grid.py, imported read-only from a temporary copy) must be bit-identical on valid candles
(same arithmetic order), state included."""
from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

from trilevel_v1.featgen import registry, state


def _ohlcv(n=6000, seed=5, gaps=True):
    rng = np.random.default_rng(seed)
    c = 60000.0 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 4e-4, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 4e-4, n)))
    v = rng.gamma(2.0, 5.0, n)
    cols = {"open": o, "high": h, "low": l, "close": c, "volume": v}
    if gaps:
        for k in cols:
            cols[k] = cols[k].copy()
            cols[k][[700, 701, 2500]] = np.nan
    return cols


FAMS = ["MA", "MACD", "BB", "KC", "ADX", "STOCH", "CHAIKIN", "VP", "RP"]


@pytest.mark.parametrize("fam", FAMS)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_save_load_chunks_bitwise(fam, seed, tmp_path):
    cfg = registry.config()
    p = registry.sample(fam, np.random.default_rng([seed, FAMS.index(fam)]), cfg)
    if fam in ("VP", "RP") and seed == 3:
        p["half_life"] = None                         # horizon `all`
    cols = _ohlcv()
    full = registry.make(fam, p).run(cols)
    gen = registry.make(fam, p)
    parts = []
    cuts = [0, 1, 999, 2500, 2501, 4000, 6000]
    for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        parts.append(gen.run({k: v[a:b] for k, v in cols.items()}))
        f = state.save(gen, fam, p, tmp_path / f"s{i}.npz", {"rows_done": b})
        gen, head = state.load(f, fam, p)
        assert head["rows_done"] == b
    assert np.array_equal(np.vstack(parts), full, equal_nan=True)


def test_load_refuses_other_spec(tmp_path):
    p = {"ma_type": "EMA", "ma_period": 20, "source": "close"}
    g = registry.make("MA", p)
    g.run(_ohlcv(500, gaps=False))
    f = state.save(g, "MA", p, tmp_path / "a.npz")
    with pytest.raises(ValueError):
        state.load(f, "MA", dict(p, ma_period=21))


def _src(name):
    cfg = registry.config()
    path = Path(cfg["source"]["local_path"]) / "features" / f"{name}.py"
    if not path.exists():
        pytest.skip("source repository not available")
    tmp = Path(__import__("tempfile").mkdtemp())
    shutil.copy(path, tmp / f"{name}_src.py")
    spec = importlib.util.spec_from_file_location(f"{name}_src", tmp / f"{name}_src.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vp_matches_source_all_horizons():
    src = _src("volume_profile_fixed_range")
    cols = _ohlcv(20000, gaps=False)
    feat, st = src.build_volume_profile_feature_matrix_from_arrays(cols["high"], cols["low"], cols["volume"])
    for hi, (hname, hl) in enumerate((("short", 1440), ("medium", 10080), ("long", 43200), ("all", None))):
        p = {"step": 5, "local_window": 2, "neighbor_bins": 2, "sigma_divisor": 4.0, "min_sigma": 2.5, "half_life": hl}
        g = registry.make("VP", p)
        ours = g.run(cols)
        assert np.array_equal(ours, feat[:, hi * 7:(hi + 1) * 7]), hname
        assert np.array_equal(g.buf, st["horizons"][hname]["raw_profile"]) and g.scale[0] == st["horizons"][hname]["global_scale"]


def test_rp_matches_source_all_horizons():
    src = _src("reaction_profile_fixed_grid")
    cols = _ohlcv(20000, gaps=False)
    feat, st = src.build_reaction_profile_feature_matrix_from_arrays(cols["open"], cols["high"], cols["low"], cols["close"], None)
    for hi, (hname, hl) in enumerate((("short", 60), ("medium", 3600), ("long", 20000), ("all", None))):
        p = {"bin_size": 5, "local_window": 64, "neighbor_bins": 3.0, "half_life": hl}
        g = registry.make("RP", p)
        ours = g.run(cols)
        assert np.array_equal(ours, feat[:, hi * 7:(hi + 1) * 7], equal_nan=True), hname
        k = len(g.sup)
        assert np.array_equal(g.sup, st["horizons"][hname]["support_profile"][:k])
        assert np.array_equal(g.res, st["horizons"][hname]["resistance_profile"][:k])


def test_profile_grid_bound_raises():
    cols = _ohlcv(100, gaps=False)
    cols = {k: (v * 10 if k != "volume" else v) for k, v in cols.items()}      # ~600 000 USD > RP bound 400 000
    with pytest.raises(ValueError):
        registry.make("RP", {"bin_size": 5, "local_window": 8, "neighbor_bins": 2.0, "half_life": 60}).run(cols)


@pytest.mark.parametrize("fam", FAMS)
def test_empty_chunk_keeps_state(fam, tmp_path):
    p = registry.sample(fam, np.random.default_rng([11, FAMS.index(fam)]), registry.config())
    cols = _ohlcv(3000)
    g = registry.make(fam, p)
    a = g.run({k: v[:1500] for k, v in cols.items()})
    e = g.run({k: v[:0] for k, v in cols.items()})          # empty input: empty output, state unchanged
    b = g.run({k: v[1500:] for k, v in cols.items()})
    assert e.shape == (0, len(registry.outputs(fam, p)))
    assert np.array_equal(np.vstack([a, b]), registry.make(fam, p).run(cols), equal_nan=True)
