"""Unit tests for trilevel_v1.featgen.pool_diversity."""
import numpy as np
import pytest

from trilevel_v1.featgen import pool_diversity as pd


DOMAINS = {
    "MA": {
        "ma_type": "ma_kinds_price",
        "ma_period": {"type": "int", "lo": 2, "hi": 2000, "log": True},
        "source": "price_sources",
    },
    "RP": {
        "bin_size": {"type": "int", "lo": 1, "hi": 200, "log": True},
        "neighbor_bins": {"type": "float", "lo": 0.0, "hi": 8.0, "log": False},
    },
}


def test_encode_and_pairwise_distance_bounds_and_symmetry():
    recs = [
        dict(key="a", score=0.5, params=dict(ma_type="SMA", ma_period=2, source="close")),
        dict(key="b", score=0.4, params=dict(ma_type="EMA", ma_period=2000, source="open")),
        dict(key="c", score=0.3, params=dict(ma_type="SMA", ma_period=2, source="close")),
    ]
    d = pd.pairwise_distance("MA", recs, DOMAINS)
    assert d.shape == (3, 3)
    np.testing.assert_allclose(d, d.T)
    assert d[0, 0] == 0.0
    assert d[0, 2] == 0.0
    assert d[0, 1] == pytest.approx(1.0)


def test_diverse_top_keeps_best_and_penalizes_clones():
    # Five near-clones around (bin_size=180, neighbor_bins=2.0) and two distinct good configs.
    recs = [
        dict(key="peak", score=0.050, params=dict(bin_size=180, neighbor_bins=2.0)),
        dict(key="clone1", score=0.049, params=dict(bin_size=181, neighbor_bins=2.01)),
        dict(key="clone2", score=0.048, params=dict(bin_size=179, neighbor_bins=1.99)),
        dict(key="clone3", score=0.047, params=dict(bin_size=182, neighbor_bins=2.02)),
        dict(key="basin2", score=0.040, params=dict(bin_size=10, neighbor_bins=7.0)),
        dict(key="basin3", score=0.035, params=dict(bin_size=40, neighbor_bins=0.5)),
        dict(key="bad_far", score=-0.010, params=dict(bin_size=1, neighbor_bins=8.0)),
    ]
    got = pd.diverse_top("RP", recs, DOMAINS, limit=3, alpha=1.0)
    assert [r["key"] for r in got] == ["peak", "basin2", "basin3"]


def test_diverse_top_handles_all_nonpositive_and_deduplicates_keys():
    recs = [
        dict(key="a", score=-0.01, params=dict(bin_size=10, neighbor_bins=1.0)),
        dict(key="a", score=-0.05, params=dict(bin_size=10, neighbor_bins=1.0)),
        dict(key="b", score=-0.02, params=dict(bin_size=180, neighbor_bins=7.0)),
        dict(key="c", score=-0.03, params=dict(bin_size=50, neighbor_bins=4.0)),
    ]
    got = pd.diverse_top("RP", recs, DOMAINS, limit=3, alpha=1.0)
    assert len(got) == 3
    assert got[0]["key"] == "a"
    assert got[0]["score"] == -0.01


def test_random_start_top_filters_tpe_and_deduplicates_scores():
    recs = [
        dict(key="t1", score=0.09, mode="tpe", params={}),
        dict(key="r1", score=0.05, mode="shared_start", params={}),
        dict(key="r2", score=0.05, mode="shared_start", params={}),
        dict(key="r3", score=0.03, mode="shared_start", params={}),
    ]
    got = pd.random_start_top(recs, limit=2)
    assert [r["key"] for r in got] == ["r1", "r3"]


def test_build_pools_from_search_returns_unique_diverse_and_random_pools():
    from scripts import bench_stage1_diverse_pool as bdp

    search_rec = dict(evaluations=dict(
        RP=[
            dict(key="p1", family="RP", mode="tpe", score=0.05, params=dict(bin_size=180, neighbor_bins=2.0)),
            dict(key="p2", family="RP", mode="tpe", score=0.049, params=dict(bin_size=181, neighbor_bins=2.01)),
            dict(key="r1", family="RP", mode="shared_start", score=0.03, params=dict(bin_size=10, neighbor_bins=7.0)),
            dict(key="r2", family="RP", mode="shared_start", score=0.02, params=dict(bin_size=40, neighbor_bins=0.5)),
        ],
    ))
    pools = bdp.build_pools_from_search(search_rec, ["RP"], DOMAINS, limit=2)
    assert [c["key"] for c in pools["d1_diverse_mult"]] == ["p1", "r1"]
    assert [c["key"] for c in pools["d2_rand_start"]] == ["r1", "r2"]
    assert pools["diversity"]["d1_diverse_mult"]["RP"]["mean_dist"] > 0.5

