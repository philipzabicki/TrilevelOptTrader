"""Seed ladder and constrained TPE for stage-1 studies (docs/meta_ladder_plan.md; user decisions 2026-12-15).

Ladder (rungs of 1, 2 and 4 seeds; slots s1..s4 are the study's ladder seeds, fresh for every study):
  rung 1  seed s1. Inadmissible -> the trial ends.
  rung 2  seed s2 when the s1 value is in the upper half of the earlier trials (>= their median; inadmissible
          earlier trials count as the lowest values; no earlier trial -> pass).
  rung 3  seeds s3, s4 when the mean of s1, s2 is >= leader - near_leader, leader = the highest value among the
          earlier admissible trials with >= 2 seeds (none -> pass).
  "Earlier" = trials with a lower number, all told before the decision: a decision is a pure function of the trial
  numbers and values, never of the order in which seed runs finish (the coordinator waits for them).
Trial value = mean SQN of its evaluated seeds; any inadmissible seed -> the inadmissible value (stored and ranked as
before). To TPE an inadmissible trial is an infeasible trial (Optuna constraints): violation = folds not passed of
the failing seed (a seed run stops at its first failed fold), at least 1; refused labels = n_folds + 1.
"""
from __future__ import annotations

import math

import numpy as np

CONSTRAINT = "folds_not_passed"        # Optuna 5 named constraint; > 0 = infeasible (TPE splits feasible first)


def seed_violation(result: dict, n_folds: int) -> int:
    """0 for an admissible seed run; otherwise the folds it did not pass (>= 1)."""
    if result["admissible"]:
        return 0
    passed = sum(1 for f in result.get("folds", []) if f.get("admissible"))
    return max(1, int(n_folds) - passed)


def outcome(results: list[dict], n_folds: int, inadmissible_value: float) -> dict:
    """Value of a finished trial from its seed results (in ladder order)."""
    bad = [r for r in results if not r["admissible"]]
    seeds = {str(r["seed"]): r["value"] for r in results}
    if bad:
        return {"Y": float(inadmissible_value), "admissible": False, "violation": seed_violation(bad[0], n_folds),
                "seeds": seeds}
    return {"Y": float(np.mean([r["value"] for r in results])), "admissible": True, "violation": 0, "seeds": seeds}


def _earlier(trials: list[dict], number: int) -> list[dict] | None:
    """Trials before `number`, or None while any of them is not told yet."""
    before = [t for t in trials if t["number"] < number]
    if any(t["state"] != "COMPLETE" for t in before):
        return None
    return before


def gate_rung2(v1: float, earlier: list[dict]) -> bool:
    if not earlier:
        return True
    vals = [t["Y"] if t.get("admissible") else -math.inf for t in earlier]
    return v1 >= float(np.median(vals))


def leader_value(earlier: list[dict]) -> float | None:
    vals = [t["Y"] for t in earlier if t.get("admissible") and len(t.get("seeds") or {}) >= 2]
    return max(vals) if vals else None


def gate_rung3(mean2: float, earlier: list[dict], near_leader: float) -> bool:
    lead = leader_value(earlier)
    return lead is None or mean2 >= lead - float(near_leader)


def step(trial: dict, trials: list[dict], results: dict, ladder_seeds: list[int], near_leader: float):
    """What a non-told trial needs now. results: {seed: result or None (not finished)}.
    Returns ("run", [seeds]) to start, ("wait", None) or ("tell", [seeds of the trial in ladder order])."""
    s1, s2, s3, s4 = (int(s) for s in ladder_seeds)
    r1 = results.get(s1)
    if r1 is None:
        return "run", [s1]
    if not r1["admissible"]:
        return "tell", [s1]
    earlier = _earlier(trials, trial["number"])
    r2 = results.get(s2)
    if r2 is None:
        if s2 in results:                                   # started, not finished
            return "wait", None
        if earlier is None:
            return "wait", None
        return ("run", [s2]) if gate_rung2(r1["value"], earlier) else ("tell", [s1])
    if not r2["admissible"]:
        return "tell", [s1, s2]
    r3, r4 = results.get(s3), results.get(s4)
    if r3 is None and r4 is None and s3 not in results and s4 not in results:
        if earlier is None:
            return "wait", None
        if not gate_rung3((r1["value"] + r2["value"]) / 2.0, earlier, near_leader):
            return "tell", [s1, s2]
        return "run", [s3, s4]
    if r3 is None or r4 is None:
        todo = [s for s, r in ((s3, r3), (s4, r4)) if r is None and s not in results]
        return ("run", todo) if todo else ("wait", None)
    return "tell", [s1, s2, s3, s4]


# ------------------------------------------------------------------------------------------------ TPE with constraints
def observation(cfg: dict, t: dict):
    """A told trial as an Optuna trial; an inadmissible one carries its violation as the constraint value."""
    from optuna.trial import create_trial
    from . import space as S
    params = S._optuna_params(S.from_record(t["params"]))
    dist = S.distributions(cfg)
    v = float(t["violation"]) if (t.get("admissible") is False or t.get("labels_refused")) else 0.0
    if (t.get("admissible") is False or t.get("labels_refused")) and v <= 0:
        raise ValueError(f"{t['name']}: inadmissible without a positive violation")
    return create_trial(value=float(t["Y"]), params=params, distributions={k: dist[k] for k in params},
                        constraints={CONSTRAINT: v})


def make_sampler(cfg: dict, number: int):
    """The study's TPE (v6/v7 options: multivariate, group; seed per proposal number). The constraint values ride on
    the told trials; Optuna 5 TPE puts infeasible trials after the feasible ones, ordered by violation."""
    import warnings
    import optuna
    from . import space as S
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return optuna.samplers.TPESampler(seed=S.sampler_seed(cfg, number),
                                          n_startup_trials=int(cfg["sampler"]["n_startup_trials"]),
                                          multivariate=True, group=True)


def pending(cfg: dict, t: dict):
    """A trial TPE does not know the value of: RUNNING (Optuna constant liar: treated as one of the worst)."""
    from optuna.trial import TrialState, create_trial
    from . import space as S
    params = S._optuna_params(S.from_record(t["params"]))
    dist = S.distributions(cfg)
    return create_trial(state=TrialState.RUNNING, params=params, distributions={k: dist[k] for k in params})


def propose(cfg: dict, trials: list[dict], number: int, lag: int, exclude=frozenset()) -> dict:
    """Proposal `number` with a fixed lag (user 2026-12-15 22:52: two trials at a time): trials 0 .. number-lag-1
    are told with their values, trials number-lag .. number-1 are given as running, whatever their state at the
    time of the call. So a proposal is a pure function of the trials and the seed, never of the timing."""
    import optuna
    from . import space as S
    before = trials[:number]
    if number != len(before) or lag < 0 or lag > number:
        raise ValueError("proposal number / lag out of range")
    known, unknown = before[:number - lag], before[number - lag:]
    if any(t["state"] != "COMPLETE" for t in known):
        raise ValueError("a proposal is made only after every trial before the lag is told")
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(direction="maximize", sampler=make_sampler(cfg, number))
    for t in known:
        study.add_trial(observation(cfg, t))
    for t in unknown:
        study.add_trial(pending(cfg, t))
    for _ in range(100):
        trial = study.ask()
        p = S.suggest(cfg, trial)
        if S.teacher_id(p) not in exclude:
            return p
        study.tell(trial, state=optuna.trial.TrialState.FAIL)
    raise RuntimeError("TPE could not propose a distinct Oracle configuration")
