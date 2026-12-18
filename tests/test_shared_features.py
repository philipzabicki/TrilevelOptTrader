from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bench_shared_signal import errors
from scripts.report_shared_bench import compare, fold_comparison, summarize
from trilevel_v1.extopt.shared_bench import mean_checkpoint
from trilevel_v1.extopt.shared_features import FoldCache, blocks, materialize
from trilevel_v1.featgen import gen3
from trilevel_v1.students.market_only import prep


def market(n):
    rng = np.random.default_rng(42)
    price = np.cumsum(rng.standard_normal(n)) + 60000
    cols = dict(open=price, high=price + 2, low=price - 2, close=price + 1,
                volume=rng.uniform(size=n))
    cols["volume"][20:35] = 0
    return SimpleNamespace(base_names=["a"], base_x=price[:, None], cols=cols, n=n)


def test_matrix_equal_to_serial_and_causal():
    dev = market(3200)
    items = blocks([5, 15, 60, 240, 1440], profiles=True)
    matrix, names = materialize(dev, items, 3)
    assert matrix.flags.c_contiguous and not matrix.flags.writeable
    serial = np.column_stack([dev.base_x] + [gen3.make(c["family"], c["params"]).run(dev.cols) for c in items])
    assert matrix.tobytes() == serial.tobytes()
    end = 1873
    prefix = SimpleNamespace(n=end, base_x=dev.base_x[:end], base_names=dev.base_names,
                             cols={k: v[:end] for k, v in dev.cols.items()})
    early, _ = materialize(prefix, items, 1)
    assert early.tobytes() == matrix[:end].tobytes()
    small, labels = materialize(dev, blocks([5, 15, 60, 240, 1440], profiles=False), 2)
    assert small.tobytes() == matrix[:, [names.index(k) for k in labels]].tobytes()


def test_scalers_are_specific_to_the_training_prefix_and_support():
    x = np.arange(60, dtype=np.float64).reshape(15, 4)
    x[1, 0], x[2, 1] = np.inf, np.nan
    x[10:] *= 10000
    x.flags.writeable = False
    cache = FoldCache(x, prep.fit, prep.apply)
    rows = np.array([0, 1, 2, 4, 4])
    pp = cache.fit(x[:6], rows)
    first = cache.apply(x[:10], pp)
    assert pp is cache.fit(x[:6], rows.copy())
    assert first is cache.apply(x[:10], pp)
    assert first.tobytes() == prep.apply(x[:10], prep.fit(x[:6], rows)).tobytes()
    later = cache.fit(x[:9], np.arange(9))
    assert cache.apply(x[:10], later) is not first
    with pytest.raises(ValueError):
        cache.fit(x[:6], rows[:-1])
    with pytest.raises(ValueError):
        cache.apply(x[1:11], pp)
    with pytest.raises(ValueError):
        cache.fit(x.copy(), rows)


def test_linear_probe_matches_individual_fits():
    rng = np.random.default_rng(12)
    z = rng.normal(size=(100, 8))
    z[:, 1] = z[:, 2]
    targets = rng.dirichlet([1, 2, 3], (100, 3)).reshape(100, 9)
    cols = {"first": np.arange(4), "all": np.arange(8)}
    got = errors(z[:75], targets[:75], z[75:], targets[75:], cols)
    for name, ix in cols.items():
        w = np.linalg.lstsq(z[:75, ix], targets[:75], rcond=None)[0]
        ref = ((z[75:, ix] @ w - targets[75:]) ** 2).reshape(25, 3, 3).sum(2).mean(0)
        np.testing.assert_allclose(got[name], ref, rtol=0, atol=1e-12)


def test_duplicate_blocks_rejected():
    with pytest.raises(ValueError):
        blocks([5, 5], profiles=False)
    with pytest.raises(ValueError):
        materialize(market(100), blocks([5], profiles=False) * 2, 1)


def test_mean_logits_are_pointwise_and_do_not_mutate_input():
    a = np.arange(60, dtype=np.float32).reshape(20, 3)
    b = a * 4
    before = b.copy()
    st = {"checkpoints": [dict(scores=a), dict(scores=b)], "rows0": 100}
    out = mean_checkpoint(st)
    assert len(out["checkpoints"]) == 1 and out["rows0"] == 100
    np.testing.assert_array_equal(out["checkpoints"][0]["scores"], (a + b) / 2)
    np.testing.assert_array_equal(before, b)
    b[10:] += 1
    np.testing.assert_array_equal(mean_checkpoint(st)["checkpoints"][0]["scores"][:10],
                                  out["checkpoints"][0]["scores"][:10])


def test_summary_counts_failed_pair_once():
    def run(seed, value):
        return dict(name="test", teacher_id="tid", seed=seed, value=value,
                    admissible=value is not None, elapsed_s=1,
                    folds=[{"history": [{"early_stopping_ce": 1.0}]}])

    summary = summarize([[run(42, 0), run(43, 2)], [run(42, None), run(43, 3)]], -1)
    assert summary["admissible"] == 1
    assert summary["median_gap"] == 2 and summary["study_mean"] == 0
    other = summarize([[run(42, 1), run(43, 2)], [run(42, 0), run(43, 0)]], -1)
    matched = compare(summary, other)
    assert matched["matched"] == matched["higher_sqn"] == matched["smaller_gap"] == 1
    assert matched["median_gaps"] == [2, 1]
    with pytest.raises(ValueError):
        summarize([[run(42, 1), run(42, 2)]], -1)


def test_paired_folds_do_not_compare_different_months_or_failed_runs():
    fold = dict(fold=1, admissible=True, segments={"val": [10, 20]}, val=dict(pnl_usd=1, closes=2),
                history=[dict(early_stopping_ce=0.25)])
    old = dict(teacher_id="x", seed=1, folds=[fold, dict(fold, fold=2, admissible=False)])
    new = dict(old, folds=[dict(fold, validation_ce=0.4), dict(fold, fold=2)])
    paired = fold_comparison([[old]], [[new]])
    assert paired["matched_folds"] == 1 and "validation_ce" not in paired
    assert paired["pnl_usd"]["means"] == [1, 1]
    new["folds"][0]["segments"] = {"val": [5, 15]}
    with pytest.raises(ValueError):
        fold_comparison([[old]], [[new]])
