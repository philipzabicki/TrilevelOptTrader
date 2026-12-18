from types import SimpleNamespace

import numpy as np
import pytest

from trilevel_v1.extopt import features
from trilevel_v1.extopt.selector_coverage import full_teacher, with_full_validation
from trilevel_v1.extopt.stage1_coverage import paired_seeds


def test_full_coverage_and_sample_boundaries():
    valid = np.ones(120, dtype=bool)
    valid[[4, 33, 54, 80, 95]] = False
    dev = SimpleNamespace(n=120, available=valid, ohlcv={"valid": valid})
    sample = dict(train=8, val=4, seed=46, sequence_minutes=2)
    cfg = {"features": {"inner_cv": dict(folds=2, sample=sample)}}
    ctx = SimpleNamespace(cfg=cfg, tid="teacher", q=np.ones((100, 3)), warm=2,
                          labels_key="key", edges=[2, 50, 75, 100])
    full = full_teacher(ctx, dev, 46)
    original = features.fold_teacher(cfg, dev, ctx.tid, 0, ctx.q, 2, "key", edges=ctx.edges)
    previous = original.signature["sample"]
    train = [f["train"].copy() for f in original.folds]
    hybrid = with_full_validation(original, full)
    assert previous != hybrid.signature["sample"] != full.signature["sample"]
    assert cfg["features"]["inner_cv"]["sample"]["sequence_minutes"] == 2
    for f, h, tr in zip(full.folds, hybrid.folds, train, strict=True):
        a, b = f["val_block"]
        np.testing.assert_array_equal(f["train"], np.flatnonzero(valid[2:a]) + 2)
        np.testing.assert_array_equal(f["val"], np.flatnonzero(valid[a:b]) + a)
        np.testing.assert_array_equal(h["train"], tr)
        np.testing.assert_array_equal(h["val"], f["val"])
        assert h["train"].max() < a <= h["val"].min() <= h["val"].max() < b <= len(ctx.q)
    full.mask_hash = "other"
    with pytest.raises(ValueError, match="teacher mismatch"):
        with_full_validation(hybrid, full)


def test_paired_seeds_require_original_identity(tmp_path):
    (tmp_path / "MA.json").write_text(
        '{"family":"MA","status":"COMPLETE","seed":52,"identity":{"offset":6}}')

    def derive(seed, identity):
        return seed + identity["offset"]

    assert paired_seeds(tmp_path, ["MA"], derive, 46) == {"MA": 52}
    with pytest.raises(ValueError, match="seed mismatch"):
        paired_seeds(tmp_path, ["MA"], derive, 47)
