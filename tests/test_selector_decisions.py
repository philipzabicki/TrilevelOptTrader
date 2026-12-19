from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bench_generator_budget import plan
from scripts.bench_selector_decisions import similarity
from scripts.report_selector_decisions import block_weights, choose, paired_choices, rescore
from trilevel_v1.featgen.budget_replay import allocate, apportion, distinct_top, next_batches


def test_allocation_conserves_total_and_only_uses_available_scores():
    histories = [np.arange(200) * (i+1) for i in range(9)]
    caps = [21, 39, 76, 121, 143, 146, 145, 156, 177]
    assert allocate("time", 1024, caps, histories, 40, 8, 8) == caps
    for policy in ("equal", "progress", "level", "rolling"):
        counts = allocate(policy, 1024, caps, histories, 40, 8, 8)
        assert sum(counts) == 1024 and min(counts) >= 40
        if policy != "equal":
            assert all(x % 8 == 0 for x in counts)
        # Poison the unseen suffix. Reference caps are irrelevant to new policies.
        partial = [np.where(np.arange(200) < (count if policy == "rolling" else 40), h, np.nan)
                   for h, count in zip(histories, counts, strict=True)]
        assert allocate(policy, 1024, caps[::-1], partial, 40, 8, 8) == counts
    assert apportion(7, [1, 1, 1]) == [3, 2, 2]
    for weights in ([], [0], [-1], [[1]]):
        with pytest.raises(ValueError):
            apportion(8, weights)


def test_progress_distinguishes_high_flat_scores_from_improvement_and_ties():
    high = np.ones(48) * 100
    improving = np.arange(48)
    for policy, expected in (("progress", [40, 48]), ("rolling", [40, 48]), ("level", [48, 40])):
        assert allocate(policy, 88, [1, 1], [high, improving], 40, 8, 8) == expected
        assert allocate(policy, 96, [1, 1], [high, high], 40, 8, 8) == [48, 48]
        with pytest.raises(ValueError):
            allocate(policy, 79, [1, 1], [high, high], 40, 8, 8)
        with pytest.raises(ValueError):
            allocate(policy, 80, [1, 1], [high, high[:39]], 40, 8, 8)
    assert allocate("rolling", 96, [1, 1], [np.minimum(improving, 32), improving/2], 40, 8, 8) == [48, 48]


def test_next_wave_distributes_only_remaining_trials():
    histories = [np.arange(40)*i for i in range(9)]
    assert next_batches(histories, 1024, 40, 8, 8) == [0]*4 + [8]*5
    assert next_batches(histories, 366, 40, 8, 8) == [0]*8 + [6]
    assert next_batches(histories, 360, 40, 8, 8) == [0]*9
    with pytest.raises(ValueError):
        next_batches(histories, 359, 40, 8, 8)


def test_replay_never_fills_missing_trials_or_counts_ties_twice():
    rows = [dict(key=i, score=i//2) for i in range(40)]
    assert distinct_top(rows, 2) == [38, 36]
    with pytest.raises(ValueError, match="unsupported"):
        plan({"x": rows}, set(), ["x"], 48, 40, 8, 8)


def test_block_bootstrap_preserves_months_and_penalizes_positive_shift_only():
    w = block_weights((3, 1, 4), 2, 200, np.random.default_rng(42))
    for counts, width in zip(np.split(w, [3, 4], axis=1), (3, 1, 4), strict=True):
        np.testing.assert_array_equal(counts.sum(1), np.full(200, width))
    daily = np.array([[[10], [7], [9], [11], [10]], [[10], [7], [11], [11], [11]]])
    scores = rescore(np.repeat(daily, 8, axis=-1), w)
    np.testing.assert_allclose(scores, np.repeat([[.2], [.3]], 200, axis=1))
    with pytest.raises(ValueError):
        block_weights((2, 3), 0, 100, np.random.default_rng(1))


def test_shortlists_and_stopping_only_use_selection_scores():
    pilot = np.array([.5, .4, .1])
    repeat = np.array([.0, .45, 1.])
    large = np.array([.3, .45, .6])
    draws = np.tile(pilot[:, None], (1, 100))
    r2 = np.array([1., 0., 0.])
    picks, escalate = choose(pilot, repeat, large, r2, draws, .2, 2)
    assert not escalate and picks["adaptive"] == picks["stop"] == 0
    assert picks["large"] == picks["mean"] == 2
    assert picks["repeat_top"] == picks["novelty"] == picks["shortlist"] == 1
    assert picks["confirm"] == -1
    paired = paired_choices(pilot, pilot, repeat, large, np.zeros(3), .2, 2)
    assert paired.pop("blocks") == 0
    assert paired.pop("fresh") == -1
    assert all(value == picks[key] for key, value in paired.items())
    draws[0, :20] = .2
    picks, escalate = choose(pilot, repeat, large, r2, draws, .2, 2)
    assert escalate and picks["adaptive"] == 1 and picks["stop"] == -1
    zero = np.zeros(3)
    picks, _ = choose(zero, zero, zero, r2, draws * 0, 0, 2)
    assert set(picks.values()) == {-1}


def test_similarity_handles_duplicates_missing_and_constant_codes_on_training_only():
    x = np.array([1, 2, 1, 2, 32], dtype=np.uint8)
    y = np.array([2, 2, 1, 1, 32], dtype=np.uint8)
    stage = SimpleNamespace(cc={"bins": 32}, folds=[{"Kx_tr": np.column_stack([x, x])}])
    codes = {i: [(a[:, None], None)] for i, a in enumerate((x, x, y, y*0, np.full_like(y, 32)))}
    r2, pairs = similarity(stage, list(codes), codes)
    np.testing.assert_allclose(r2, [1., 1., 0., 1., 1.], atol=1e-12)
    assert pairs[0, 1] == pytest.approx(1)
    assert pairs[0, 2] == pytest.approx(0)
