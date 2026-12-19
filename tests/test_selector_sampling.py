from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bench_selector_sampling import sampling_config
from scripts.report_selector_sampling import family_wins, merge_replicas
from trilevel_v1.featgen import gen3, mcmp, profile_batch, shared_codes


def candles(n):
    rng = np.random.default_rng(42)
    c = 100.0 + rng.uniform(-20, 20, n)
    c[2:4] = np.nan
    c[7:9] = -2
    return dict(open=c+1, close=c, high=c+2, low=c-3, volume=np.ones(n))


def params():
    return dict(gen3.source_default("RP"), bin_size=9, neighbor_bins=2.3, min_reaction_strength=0.001,
                distance_power=1.2345, wick_power=0.7, short_half_life=1, medium_local_window=11)


def assert_state(a, b):
    for left, right in zip(a.parts, b.parts, strict=True):
        for field in ("sup", "res", "scale"):
            assert getattr(left, field).tobytes() == getattr(right, field).tobytes()


def test_profile_outputs_streaming_and_hidden_state():
    cols = candles(4200)
    a = gen3.make("RP", params())
    b = profile_batch.ReactionBatch(params())
    for start, end in [(0, 0), (0, 8), (8, 201), (201, 202), (202, 4200)]:
        part = {k: v[start:end] for k, v in cols.items()}
        full = a.run(part)
        rows = np.arange(0 if start != 201 else 1, end-start, 3, dtype=np.int64)
        assert b.run_selected(part, rows).tobytes() == full[rows].tobytes()
        assert_state(a, b)
    assert profile_batch._run.nopython_signatures
    assert a.run(cols).tobytes() == b.run(cols).tobytes()
    assert_state(a, b)
    for ix in [[0, 0], [1, 0], [-1], [4200]]:
        with pytest.raises(ValueError):
            b.run_selected(cols, np.array(ix, dtype=np.int64))


def test_compact_codes_match_even_with_missing_rows_and_validation_shifts():
    cols = candles(620)
    folds = [dict(fold=i, train=np.arange(0, cut, 3), a=cut, b=cut+80) for i, cut in enumerate([150, 440])]
    stage = SimpleNamespace(cc={"bins": 32}, folds=folds)
    items = [dict(family=f, params=p, key=gen3.key(f, p)) for f, p in
             [("RP", params()), ("MA", dict(ma_type="SMA", ma_period=5, source="close"))]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        regular = shared_codes.SharedCodes(stage, cols, items, pool, optimized=False)
        sparse = shared_codes.SharedCodes(stage, cols, items, pool, optimized=True)
    for x, y in zip(regular.codes, sparse.codes, strict=True):
        for old, new in zip(x, y, strict=True):
            for a, b in zip(old, new, strict=True):
                np.testing.assert_array_equal(a, b)
    sparse.check(stage)
    folds[0]["train"][0] += 1
    with pytest.raises(ValueError):
        sparse.check(stage)
    folds[0]["train"][0] = 155
    with pytest.raises(ValueError):
        shared_codes.compact_layout(stage, len(cols["close"]))


def test_spread_covers_each_stratum_and_respects_original_boundaries():
    sample = dict(train=24, val=10, seed=7, sequence_minutes=2)
    cfg = {"features": {"inner_cv": {"sample": sample}}}
    mask = np.ones(260, bool)
    mask[9::13] = False
    for mode in ("spread", "spread_full", "third", "full"):
        s = sampling_config(cfg, mode, 11, len(mask))["features"]["inner_cv"]["sample"]
        rows = mcmp.make_folds(mask, [3, 150, 200, 260], s["train"], s["val"], s["seed"], "test")
        for row in rows:
            for key, start, end in [("train", 3, row["a"]), ("val", row["a"], row["b"])]:
                supported = np.flatnonzero(mask[start:end]) + start
                draws = row[key]
                assert len(draws) == min(len(supported), s[key])
                bounds = np.linspace(0, len(supported), len(draws)+1).astype(int)
                assert np.all((supported[bounds[:-1]] <= draws) & (draws <= supported[bounds[1:]-1]))
                assert mask[draws].all()
    assert sample == dict(train=24, val=10, seed=7, sequence_minutes=2)


def test_family_wins_ignore_tied_reference_and_do_not_credit_ties():
    groups = [np.array([0, 1]), np.array([2, 3]), np.array([4, 5])]
    assert family_wins(np.array([1, 1, 1, 2, 1, 3]), np.array([1, 2, 2, 2, 1, 3]), groups) == (1, 2)


def test_replica_pairing_keeps_samples_disjoint_and_sums_time():
    def result(seeds):
        return dict(args=dict(seeds=[42, 43]), teacher="test", runs=[
            dict(mode="third", sample=i, rounds=[dict(k=1, scores={"a": i, "b": 1.0}, score_s=1,
                                                      prep=dict(prepare_s=3))]) for i in seeds])

    data = result([42, 43])
    with pytest.raises(ValueError):
        merge_replicas(data, result([42, 44]))
    merge_replicas(data, result([44, 45]))
    x, y = [r["rounds"][0] for r in data["runs"] if r["mode"] == "mean_two"]
    assert (x["scores"]["a"], y["scores"]["a"]) == (43, 44)
    assert x["score_s"] == 2 and y["prep"]["prepare_s"] == 6
