"""Static checks of the redesigned meta-study (protocol trilevel_meta_v5); no data needed except the seed ledgers."""
import numpy as np
import pytest

from trilevel_v1.extopt import meta5 as M


def test_calendar_matches_pipeline():
    cal = M.calendar(M.config())
    assert [f["valid_utc"][0][:10] for f in cal["folds"]] == ["2026-08-01", "2026-09-01", "2026-10-01"]
    assert cal["folds"][-1]["valid_utc"][1].startswith("2026-11-01")
    for f in cal["folds"]:
        assert f["train_utc"][1] == f["es_utc"][0] and f["es_utc"][1] == f["valid_utc"][0]
    assert cal["feature_edges_utc"][0] == "2025-04-21T10:48:00Z"


def test_vidya_removed_everywhere():
    gc = M.generator_config(M.config())
    assert all("VIDYA" not in v for k, v in gc["domains"].items() if k.startswith("ma_kinds"))


def test_soft_ce_constant_and_onehot():
    q = np.array([[1.0, 0.0, 0.0], [0.2, 0.5, 0.3]])
    s = np.log(np.array([[0.5, 0.25, 0.25], [0.2, 0.5, 0.3]]))
    ce = M._soft_ce(s.astype(np.float32), q)
    assert ce[0] == pytest.approx(np.log(2), rel=1e-6)
    assert ce[1] == pytest.approx(-(q[1] * np.log(q[1])).sum(), rel=1e-6)


def test_startup_order_and_distinct():
    st = M.startup(M.config())
    assert [c["origin"] for c in st] == ["seed"] * 8 + ["lhs"] * 20
    assert [c["source_study"] for c in st[:8:2]] == [s["study"] for s in M.SEED_SOURCES]
    assert sum(c["params"]["f_mode"] == "unlimited" for c in st[8:]) == 1
    ids = {M.S.teacher_id(M.S.from_record(c["params"])) for c in st}
    assert len(ids) == len(st)


def test_student_checkpoint_schedule():
    from trilevel_v1.extopt import meta5 as M
    rule = M.checkpoint_rule(None)
    assert rule["patience_checkpoints"] == 3 and rule["max_epochs"] == 15
    sch = M.checkpoint_steps(rule, 2546)
    assert [x[2] for x in sch[:11]] == [f"{k}/32" for k in range(1, 9)] + ["1/2", "3/4", "1/1"]
    assert [x[1] for x in sch[:3]] == [80, 159, 239] and sch[10][1] == 2546
    assert sch[11] == (2, 5092, "epoch 2") and sch[-1] == (15, 15 * 2546, "epoch 15")
    steps = [x[1] for x in sch]
    assert steps == sorted(set(steps))
