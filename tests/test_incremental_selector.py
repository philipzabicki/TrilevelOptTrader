from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from tests.test_feature_generators_soft_v5 import small_cfg, synth_teacher
from trilevel_v1.featgen import gbdt5, incremental, metric5, rounds6, select5
from scripts.selector_replay_report import check_stop, evaluate


def test_update_reproduces_accepted_predictions_in_each_fold():
    cfg, n = small_cfg(rounds=3, block=400, min_ref=10, min_corr=10)
    rng = np.random.default_rng(42)
    signal = rng.normal(size=n)
    teacher, x = synth_teacher(n, cfg, hidden=signal)
    # A non-contiguous validation selection exercises val_local and missing bins.
    for f in teacher.folds:
        f["val"] = f["val"][1::3]
    bp = select5.BasePlusColumns(x, ["a", "b", "c", "d"])
    with ThreadPoolExecutor(2) as pool:
        stage = metric5.Stage(teacher, bp, bp.names, cfg, pool=pool, log=lambda *a: None)
        for i, z in enumerate([signal[:, None].copy(), np.ones((n, 1))]):
            z[::41] = np.nan
            stage.set_shifts(dict(base_seed=46, generation=1, generator=f"round{i+1}"))
            pairs = rounds6.fold_codes(stage, z)
            with pytest.raises(ValueError):
                incremental.advance(stage, pairs, bp, pool)
            bp.append(z, [f"z{i}"])
            new = incremental.advance(stage, pairs, bp, pool)
            assert new.shifts is None and new.key != stage.key
            assert new.kx == stage.kx + 1
            for j, (prior, after) in enumerate(zip(stage.folds, new.folds, strict=True)):
                score = rounds6.fold_from_codes(stage, j, *pairs[j])
                assert after["L_f0"] == score["L"][0]
                c = stage.cc
                args = (int(c["trees"]), int(c["depth"]), int(c["bins"]) + 1, float(c["lambda"]),
                        float(c["learning_rate"]), float(c["max_step"]), float(c["min_rows_leaf"]))
                # Independently fit the control on all appended columns in one matrix.
                ref = gbdt5.control_fit(after["Kx_tr"], prior["F0_tr"], prior["qtr"], after["Kx_v"], *args)
                for key, index in (("F0_tr", 9), ("F0_v", 10)):
                    expected = prior[key] + ref[index][-1]
                    assert after[key].tobytes() == expected.tobytes()
                assert after["L_control"] == gbdt5.ce_sum_off(after["F0_v"], after["ctrl"][10][-1], after["qv"])
            stage = new


def test_shortlist_rescores_in_original_order_and_applies_strict_threshold():
    ref = {"best": "a", "scores": {"a": 0.3, "b": 0.3, "c": 0.2}}
    screen = {"c": 0.6, "b": 0.6, "a": 0.6}
    assert evaluate(ref, screen, 0.2, 1)["chosen"] == "a"
    screen["c"] = 0.7
    missed = evaluate(ref, screen, 0.2, 1)
    assert missed["chosen"] is None and not missed["hit"]
    assert check_stop({"rounds": [ref]}, [missed], 1) == (["a"], 1, 3, 3)
    assert evaluate(ref, screen, 0.2, 2)["hit"]
    assert evaluate(ref, screen, 0.3, 3)["hit"]
    assert not evaluate(ref, screen, 0.3)["hit"]
    with pytest.raises(ValueError):
        evaluate(ref, {}, 0.2, 1)
