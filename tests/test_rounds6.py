"""rounds6 (meta-study v6 speed-up): scoring from codes computed once must equal metric5.Stage.evaluate bit for bit,
also on a later Stage (another BASE+, other shifts) with the same teacher, and a shallow Stage copy with its own
shifts must not disturb the original."""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from trilevel_v1.featgen import metric5, rounds6
from tests.test_feature_generators_soft_v5 import small_cfg, synth_teacher


def _z(n, seed, hidden):
    rng = np.random.default_rng(seed)
    Z = np.column_stack([hidden + 0.3 * rng.normal(size=n), rng.normal(size=n), rng.normal(size=n) ** 3])
    Z[rng.random(n) < 0.03, 0] = np.nan
    Z[rng.random(n) < 0.01, 2] = np.inf
    return Z


def test_codes_score_equals_evaluate_across_stages():
    cfg, n = small_cfg()
    rng = np.random.default_rng(11)
    hidden = rng.normal(size=n)
    t, X = synth_teacher(n, cfg, seed=11, hidden=hidden, strength=1.5)
    st1 = metric5.Stage(t, X, ["x0", "x1", "x2", "x3"], cfg, log=lambda *a: None)
    st1.set_shifts({"base_seed": 37, "generation": 1, "generator": "round1"})
    Zs = [_z(n, s, hidden) for s in (1, 2, 3)]
    with ThreadPoolExecutor(4) as pool:
        pc = rounds6.PoolCodes(st1, None, pool, 4)
        pc.codes = {f"c{i}": rounds6.fold_codes(st1, Z) for i, Z in enumerate(Zs)}
        got1 = pc.score(st1, list(pc.codes))
        X2 = np.column_stack([X, Zs[0]])                                   # next round: BASE+ grew
        st2 = metric5.Stage(t, X2, ["x0", "x1", "x2", "x3", "a", "b", "c"], cfg, log=lambda *a: None)
        st2.set_shifts({"base_seed": 37, "generation": 1, "generator": "round2"})
        got2 = pc.score(st2, ["c1", "c2"])
    for i, Z in enumerate(Zs):
        assert got1[f"c{i}"] == st1.evaluate(Z)["score"]
    for i in (1, 2):
        assert got2[f"c{i}"] == st2.evaluate(Zs[i])["score"]


def test_shallow_copy_keeps_own_shifts():
    cfg, n = small_cfg()
    rng = np.random.default_rng(5)
    t, X = synth_teacher(n, cfg, seed=5, hidden=rng.normal(size=n))
    st = metric5.Stage(t, X, ["x0", "x1", "x2", "x3"], cfg, log=lambda *a: None)
    st.set_shifts({"base_seed": 37, "generation": 1, "generator": "A"})
    before = (copy.deepcopy(st.shifts), st.scope)
    c = copy.copy(st)
    c.set_shifts({"base_seed": 37, "generation": 1, "generator": "B"})
    assert (st.shifts, st.scope) == before
    assert c.shifts != st.shifts and c.folds is st.folds
