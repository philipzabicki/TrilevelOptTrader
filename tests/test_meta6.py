"""Meta-study v6 driver: pair choice and pooled SQN equal meta5_pnl_measures (measure trade_t) on the stored
meta5_pnl_v2 rescoring; trial value rule; startup list."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from trilevel_v1.extopt import common as C
from trilevel_v1.extopt import meta6 as M6

PNL_V2 = [Path(os.environ["TRILEVEL_META5_PNL_V2_DIR"])] if os.environ.get("TRILEVEL_META5_PNL_V2_DIR") else []
PNL_V2 += [C.ROOT / "data/results/trilevel/meta5_pnl_v2",
           C.ROOT / ".worktrees/rl-hyperliquid-env/data/results/trilevel/meta5_pnl_v2"]


def _stored_dirs():
    root = next((p for p in PNL_V2 if p.exists()), None)
    if root is None:
        return []
    return sorted(root.glob("t*")) + sorted(root.glob("meta5_sqn_seeds_v1/t*/s*"))


def _v6_value(folds):
    vts = []
    for z in folds:
        i, _ = M6.choose_pair(z["es_closes"], z["es_trades"], z["pairs"], 1)
        if i is None or z["val_closes"][i] < 1:
            return None
        from trilevel_v1.extopt import meta5_pnl_measures as PM
        vts.append(PM.trades_of_pair(z["val_trades"], i))
    return M6.pooled_sqn(vts)


def test_choice_and_sqn_equal_measures_on_stored_runs():
    from trilevel_v1.extopt import meta5_pnl_measures as PM
    dirs = _stored_dirs()
    if not dirs:
        pytest.skip("meta5_pnl_v2 results not on this machine")
    n = 0
    for d in dirs:
        x = PM.load_trial(d)
        if x is None:
            continue
        r, folds = x
        ref = PM.evaluate(r, folds)["trade_t"]
        v = _v6_value(folds) if len(folds) == 3 else None
        assert v == ref["value"], d
        n += 1
    assert n >= 80


def test_trial_value_rule():
    rules = {"inadmissible_value": -1.0}
    assert M6.trial_value([{"admissible": True, "value": 0.5}, {"admissible": True, "value": 1.5}], rules) == (1.0, True)
    assert M6.trial_value([{"admissible": True, "value": 3.0}, {"admissible": False, "value": None}], rules) == \
        (-1.0, False)


def test_choose_pair_ties_and_filters():
    # pair 0: no close; pairs 1 and 2: equal SQN -> earlier checkpoint wins; pair 3: one trade -> no SQN
    tr = np.array([[1, 0, 1, 1, 0.01, 1], [1, 2, 3, 1, 0.02, 1], [2, 0, 1, 1, 0.01, 1], [2, 2, 3, 1, 0.02, 1],
                   [3, 0, 1, 1, 0.5, 1]], np.float64)
    pairs = np.array([[0, 0.0], [0, 0.1], [1, 0.0], [1, 0.1]], np.float64)
    i, v = M6.choose_pair(np.array([0, 2, 2, 1]), tr, pairs, 1)
    assert i == 1 and np.isfinite(v)


def test_startup_list():
    if not (C.ROOT / M6.own()["startup"]["seed_trials"]["ledger"]).exists():
        pytest.skip("v5 ledger not on this machine")
    cfg = M6.config()
    st = M6.startup(cfg)
    assert [c["source_trial"] for c in st[:5]] == ["t70", "t09", "t57", "t20", "t55"]
    assert [c["origin"] for c in st] == ["seed"] * 5 + ["lhs"] * 20
    from trilevel_v1.extopt import space as S
    assert len({S.teacher_id(S.from_record(c["params"])) for c in st}) == 25


def test_sampler_amendment_and_proposal_replay():
    """Before the amendment proposals use space.make_sampler unchanged; from it on a multivariate+group TPE with the
    same seed. Every stored TPE proposal of the v6 run replays with the current code (when the run is here)."""
    import optuna
    from trilevel_v1.extopt import run as R, space as S
    cfg = M6.config()
    first = min(int(a["from_trial"]) for a in M6.own().get("sampler_amendments", [])) \
        if M6.own().get("sampler_amendments") else None
    if first is None:
        pytest.skip("no sampler amendment")
    assert M6.sampler_amendment(first - 1) is None
    with M6.tpe_sampler(first - 1):
        smp = S.make_sampler(cfg, first - 1)
        assert not smp._multivariate
    with M6.tpe_sampler(first):
        smp = S.make_sampler(cfg, first)
        assert smp._multivariate and smp._group
        assert isinstance(smp, optuna.samplers.TPESampler)
    assert not S.make_sampler(cfg, first)._multivariate              # restored
    led = R.load_ledger(cfg)
    if led is None:
        pytest.skip("v6 run not on this machine")
    chk = M6.check_proposals(cfg, led)
    assert chk["trials"] and chk["all_equal"], chk


def test_tell_amendment_worst_admissible_minus(monkeypatch):
    """From a tell amendment, inadmissible trials (admissible False or labels refused) are told to TPE as the worst
    admissible told value minus the margin; before it, as stored; stored values never change."""
    tr = [{"state": "COMPLETE", "params": None, "Y": 0.5, "admissible": True},
          {"state": "COMPLETE", "params": None, "Y": -1.0, "admissible": False},
          {"state": "COMPLETE", "params": None, "Y": -2.5, "admissible": True},
          {"state": "COMPLETE", "params": None, "Y": -1.0, "labels_refused": "x", "seeds": None},
          {"state": "RUNNING", "params": None, "Y": None}]
    from trilevel_v1.extopt import space as S
    monkeypatch.setattr(S, "from_record", lambda r: r)
    own = dict(M6.own(), tell_amendments=[{"from_trial": 10, "rule": "worst_admissible_minus", "margin": 1.0}])
    monkeypatch.setattr(M6, "own", lambda: own)
    assert [h["Y"] for h in M6.tpe_history(tr, 9)] == [0.5, -1.0, -2.5, -1.0]
    assert [h["Y"] for h in M6.tpe_history(tr, 10)] == [0.5, -3.5, -2.5, -3.5]
    assert [t["Y"] for t in tr[:4]] == [0.5, -1.0, -2.5, -1.0]
