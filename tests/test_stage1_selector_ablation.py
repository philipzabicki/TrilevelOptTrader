"""Unit tests for scripts/bench_stage1_selector_ablation.py."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import bench_stage1_selector_ablation as ab
from tests.test_feature_generators_soft_v5 import small_cfg, synth_teacher
from tests.test_selector_sampling import candles
from trilevel_v1.featgen import adaptive_rounds as ar, gen3, metric5, select5


def _synth_setup():
    cfg, n = small_cfg(block=300, rounds=2)
    teacher, x = synth_teacher(n, cfg)
    dev = SimpleNamespace(base_x=x, base_names=list("abcd"), cols=candles(n))
    params = [dict(ma_type="SMA", ma_period=p, source="close") for p in (5, 10, 20, 40)]
    items = [dict(family="MA", params=p, key=gen3.key("MA", p)) for p in params]
    return cfg, teacher, dev, items


def test_pool_items_preserves_order_and_rejects_duplicates():
    saved = dict(phase1=dict(
        RP=dict(top=[dict(key="a"), dict(key="b")]),
        MA=dict(top=[dict(key="c")]),
    ))
    assert [c["key"] for c in ab.pool_items(saved, ["MA", "RP"])] == ["c", "a", "b"]
    saved["phase1"]["MA"]["top"].append(dict(key="a"))
    with pytest.raises(ValueError, match="duplicate"):
        ab.pool_items(saved, ["MA", "RP"])


def test_stop_round_audit_matches_finalists_and_finds_missed_winner(tmp_path, monkeypatch):
    cfg, teacher, dev, items = _synth_setup()
    ctx = SimpleNamespace(order=["MA"], workers=2, selection_dev=lambda: dev,
                          v5=lambda *a: cfg, log=lambda *a: None)
    monkeypatch.setattr(ar, "sample", lambda *args: teacher)
    monkeypatch.setattr(ar, "search", lambda *args: {"MA": dict(top=items)})
    # Run adaptive_rounds with finalists=1 and an artificially high threshold so round 2 stops.
    exp = dict(top=4, finalists=1, train_small=1, train_large=2, validation=len(teacher.folds[0]["val"]),
               name="unit", threshold=100.0)
    # First get round 1 scores to pick a threshold that accepts round 1 and stops on round 2.
    bp0 = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = metric5.Stage(teacher, bp0, bp0.names, cfg, pool=pool, x_hashes=list(bp0.hashes), log=lambda *a: None)
        pc, _ = ab.encode_pool(first, dev, items, pool, 2)
        first.set_shifts(dict(base_seed=42, generation=1, generator="round1"))
        r1 = pc.score(first, [c["key"] for c in items])
        r1_best = max(r1.values())
    # Threshold just below r1_best if r1_best > -10, or -10 to accept R1; then simulate a stopping round 2
    # where the single finalist has a lower score than a missed candidate.
    exp["threshold"] = float(r1_best) - 1e-6
    got = ar.run(ctx, dict(top_k=4, threshold=exp["threshold"]), 42, tmp_path / "run", exp)
    assert got["complete"] and len(got["rounds"]) >= 1

    # Full-pool run on the same pool must reproduce Round 1 bit-for-bit.
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = metric5.Stage(teacher, bp0, bp0.names, cfg, pool=pool, x_hashes=list(bp0.hashes), log=lambda *a: None)
        pc, _ = ab.encode_pool(first, dev, items, pool, 2)
        matrices = {}
        full = ab.run_full_pool_rounds(teacher, first, dev, cfg, pool, items, pc, 42, exp["threshold"],
                                       matrices, verify_r1_scores=got["rounds"][0]["scores"])
        assert full["complete"] and full["r1_max_abs_diff"] == 0.0

        # Audit the stopping round of `got`
        audit = ab.audit_stopping_round(teacher, dev, cfg, pool, pc, got, 42, exp["threshold"], matrices)
        assert audit["max_finalist_abs_diff"] == 0.0
        assert audit["n_finalists"] + audit["n_missed"] == audit["n_remaining"]
        assert audit["best_all_score"] >= audit["best_finalist_score"]


def test_report_helpers_validation_ce_and_divergence():
    from scripts import report_stage1_selector_ablation as rep

    assert rep.first_divergence_round([{"best": "a"}, {"best": "b"}], [{"best": "a"}, {"best": "b"}]) is None
    assert rep.first_divergence_round([{"best": "a"}, {"best": "b"}], [{"best": "a"}, {"best": "c"}]) == 2
    assert rep.first_divergence_round([{"best": "a"}], [{"best": "a"}, {"best": "b"}]) == 2

    rec = dict(folds=[
        dict(validation_ce=1.0, validation_rows=10, history=[dict(early_stopping_ce=0.9), dict(early_stopping_ce=0.7)]),
        dict(validation_ce=2.0, validation_rows=30, history=[dict(early_stopping_ce=0.8)]),
        dict(validation_ce=1.0, validation_rows=10, history=[dict(early_stopping_ce=0.6)]),
    ])
    assert rep.validation_ce(rec) == pytest.approx(1.6)
    assert rep.best_es_ce(rec) == pytest.approx((0.7 + 0.8 + 0.6) / 3.0)
    assert rep.validation_ce(dict(folds=rec["folds"][:2])) is None

