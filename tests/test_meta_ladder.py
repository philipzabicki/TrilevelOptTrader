"""Seed ladder, constrained TPE and GP assessment of the stage-1 ladder driver (docs/meta_ladder_plan.md)."""
from __future__ import annotations

import json
import math

import pytest

from trilevel_v1.extopt import common as C
from trilevel_v1.extopt import gp_smooth as G
from trilevel_v1.extopt import ladder as L

SEEDS = [42, 43, 44, 45]
V7 = C.ROOT / "data/results/trilevel/trilevel_meta_v7"


def res(seed, value, folds_ok=3):
    adm = value is not None
    return {"seed": seed, "value": value, "admissible": adm,
            "folds": [{"admissible": True}] * folds_ok + ([] if adm else [{"admissible": False}])}


def told(n, y, seeds, adm=True):
    return {"number": n, "name": f"t{n:02d}", "state": "COMPLETE", "Y": y, "admissible": adm,
            "seeds": {str(s): y for s in seeds}}


def test_violation_and_outcome():
    assert L.seed_violation(res(42, 0.3), 3) == 0
    assert L.seed_violation(res(42, None, folds_ok=0), 3) == 3
    assert L.seed_violation(res(42, None, folds_ok=2), 3) == 1
    r = {"seed": 42, "value": None, "admissible": False, "folds": [{"admissible": True}] * 3}   # no SQN, all folds
    assert L.seed_violation(r, 3) == 1
    o = L.outcome([res(42, 0.5), res(43, 1.5)], 3, -1.0)
    assert o == {"Y": 1.0, "admissible": True, "violation": 0, "seeds": {"42": 0.5, "43": 1.5}}
    o = L.outcome([res(42, 0.5), res(43, None, folds_ok=1)], 3, -1.0)
    assert o["Y"] == -1.0 and not o["admissible"] and o["violation"] == 2


def test_ladder_steps():
    me = {"number": 3, "name": "t03", "state": "PENDING"}
    earlier = [told(0, 1.0, SEEDS), told(1, 0.2, SEEDS[:2]), told(2, -1.0, SEEDS[:1], adm=False)]
    trials = earlier + [me]
    assert L.step(me, trials, {}, SEEDS, 0.25) == ("run", [42])
    assert L.step(me, trials, {42: res(42, None, 0)}, SEEDS, 0.25) == ("tell", [42])
    # median of (1.0, 0.2, -inf) = 0.2: 0.1 stops, 0.2 passes
    assert L.step(me, trials, {42: res(42, 0.1)}, SEEDS, 0.25) == ("tell", [42])
    assert L.step(me, trials, {42: res(42, 0.2)}, SEEDS, 0.25) == ("run", [43])
    assert L.step(me, trials, {42: res(42, 0.2), 43: None}, SEEDS, 0.25) == ("wait", None)
    # leader 1.0 (>= 2 seeds): mean 0.75 passes (>= 0.75), 0.7 stops
    assert L.step(me, trials, {42: res(42, 0.5), 43: res(43, 1.0)}, SEEDS, 0.25) == ("run", [44, 45])
    assert L.step(me, trials, {42: res(42, 0.4), 43: res(43, 1.0)}, SEEDS, 0.25) == ("tell", [42, 43])
    full = {42: res(42, 0.5), 43: res(43, 1.0), 44: res(44, 0.1), 45: None}
    assert L.step(me, trials, full, SEEDS, 0.25) == ("wait", None)
    full[45] = res(45, 0.2)
    assert L.step(me, trials, full, SEEDS, 0.25) == ("tell", SEEDS)


def test_gates_wait_for_earlier_trials():
    me = {"number": 1, "name": "t01", "state": "PENDING"}
    t0 = {"number": 0, "name": "t00", "state": "RUNNING"}
    assert L.step(me, [t0, me], {42: res(42, 0.3)}, SEEDS, 0.25) == ("wait", None)
    assert L.step(t0, [t0, me], {}, SEEDS, 0.25) == ("run", [42])          # rung 1 never waits
    first = {"number": 0, "name": "t00", "state": "PENDING"}
    assert L.step(first, [first], {42: res(42, -2.0)}, SEEDS, 0.25) == ("run", [43])          # no earlier trial
    assert L.step(first, [first], {42: res(42, -2.0), 43: res(43, -2.0)}, SEEDS, 0.25) == ("run", [44, 45])


def _space_cfg():
    from trilevel_v1.extopt import meta5 as M
    return M.config()


def test_constrained_proposal_is_deterministic_and_marks_infeasible():
    import optuna
    from trilevel_v1.extopt import space as S
    try:
        cfg = _space_cfg()
    except Exception as e:                                      # noqa: BLE001
        pytest.skip(f"meta5 config not available: {e}")
    led = C.jread(V7 / "trials.json")
    if led is None:
        pytest.skip("v7 ledger not on this machine")
    trials = []
    for t in led["trials"][:40]:
        x = dict(t)
        if not t.get("admissible"):
            x["violation"] = 2
        trials.append(x)
    obs = L.observation(cfg, next(t for t in trials if not t.get("admissible")))
    from optuna.samplers._tpe.sampler import _get_infeasible_trial_score
    assert _get_infeasible_trial_score(obs) == 2.0
    assert _get_infeasible_trial_score(L.observation(cfg, trials[0])) == 0.0
    p1 = L.propose(cfg, trials, 40, 0)
    p2 = L.propose(cfg, trials, 40, 0)
    assert S.record(p1) == S.record(p2)
    # lag 1: trial 39 is pending whatever its state -> the same proposal whether it is told or still running
    q1 = L.propose(cfg, trials, 40, 1)
    q2 = L.propose(cfg, trials[:39] + [dict(trials[39], state="RUNNING", Y=None)], 40, 1)
    assert S.record(q1) == S.record(q2)
    with pytest.raises(ValueError):
        L.propose(cfg, trials[:38] + [dict(trials[38], state="RUNNING")] + trials[39:], 40, 1)
    with pytest.raises(ValueError):
        L.observation(cfg, dict(trials[0], admissible=False, violation=0))
    assert optuna.__version__.startswith("5.")


def test_gp_assess_reproduces_meta7_ranking():
    led, rep = C.jread(V7 / "trials.json"), C.jread(C.ROOT / "reports/meta7_gp_rank.json")
    if led is None or rep is None:
        pytest.skip("v7 ledger not on this machine")
    pts = [{"name": t["name"], "params": t["params"], "seeds": list(t["seeds"].values())}
           for t in led["trials"] if t.get("admissible")]
    a = G.assess(pts, starts=20)
    for r in rep["trials"]:
        g = a["trials"][r["name"]]
        assert math.isclose(g["mean"], r["gp_mean"], rel_tol=0, abs_tol=1e-6), r["name"]
        assert g["rank"] == r["gp_rank"]
    assert G.assess(pts[:5]) is None


def test_ladder_on_v7_values_drops_t20():
    """The ladder replayed on the stored v7 seeds 37/38 (+ 39/40 of the checked trials) as slots s1..s4."""
    led, fin = C.jread(V7 / "trials.json"), C.jread(V7 / "final.json")
    if led is None or fin is None:
        pytest.skip("v7 results not on this machine")
    extra = {t["name"]: t["seeds"] for t in fin["trials"]}
    slots = [37, 38, 39, 40]
    trials = [{"number": t["number"], "name": t["name"], "state": "PENDING"} for t in led["trials"]]
    src = {t["name"]: t for t in led["trials"]}

    def seed_res(name, s):
        t = src[name]
        v = (t.get("seeds") or {}).get(str(s)) if s in (37, 38) else extra.get(name, {}).get(str(s), "unknown")
        if v == "unknown":
            return None
        return res(s, v, folds_ok=0) if v is not None else res(s, None, 0)

    runs = 0
    for t in trials:
        got = {}
        while True:
            a, ss = L.step(t, trials, got, slots, 0.25)
            if a == "run":
                rs = {s: seed_res(t["name"], s) for s in ss}
                if any(r is None for r in rs.values()):       # seeds 39/40 unknown: stop at 2 seeds (simulation)
                    ss = [s for s in slots[:2] if s in got]
                    a = "tell"
                else:
                    got.update(rs)
                    runs += len(ss)
                    continue
            assert a == "tell"
            o = L.outcome([got[s] for s in ss], 3, -1.0)
            t.update(state="COMPLETE", **o)
            break
    by = {t["name"]: t for t in trials}
    assert len(by["t20"]["seeds"]) == 4 and by["t20"]["Y"] < 0.0
    assert not by["t01"]["admissible"]
    assert by["t00"]["admissible"] and abs(by["t00"]["Y"] - 0.4715) < 1e-3
    assert runs < 250


def test_random_start_points(monkeypatch):
    from trilevel_v1.extopt import meta_ladder as ML, space as S
    space = {"f": {"modes": ["finite", "unlimited"], "finite": {"lo": 0.01, "hi": 512.0}},
             "h_min": {"lo": 1, "hi": 720}, "tau": {"lo": 1e-5, "hi": 0.1}, "W": {"lo": 1, "hi": 60}}
    cfg = {"space": space}
    o = {"startup": {"random": {"n": 200, "seed": 7, "unlimited_p": 0.25}}}
    monkeypatch.setattr(ML, "own", lambda: o)
    a, b = ML.random_points(cfg), ML.random_points(cfg)
    assert [S.record(p) for p in a] == [S.record(p) for p in b]
    assert 25 <= sum(p["f_mode"] == "unlimited" for p in a) <= 75
    # the mode share does not move the other draws (one stream, all values drawn for every point)
    o["startup"]["random"]["unlimited_p"] = 0.0
    c = ML.random_points(cfg)
    assert all(p["f_mode"] == "finite" for p in c)
    assert [(p["h_min"], p["tau"], p["W"]) for p in a] == [(p["h_min"], p["tau"], p["W"]) for p in c]
    o["startup"]["random"]["unlimited_p"] = None
    with pytest.raises(RuntimeError):
        ML.random_points(cfg)
