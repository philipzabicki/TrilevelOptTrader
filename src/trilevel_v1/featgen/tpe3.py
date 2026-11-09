"""Deterministic batched TPE for one generator study (contract §9; Optuna 5.0.0 TPESampler, multivariate, group,
constant liar) and the v2-style random + perturbation planner used only for the optimizer comparison.

A study = (Oracle, stage / generator, BASE+ hash, metric version, space version). Proposals are made by one
coordinator in batches:
  1. a FRESH sampler TPESampler(seed = SeedSequence([seed, stage, batch]), n_startup_trials, multivariate=True,
     group=True, constant_liar=True) and a fresh in-memory study are built; every finished trial of THIS study is
     re-added in trial-number order (params + JSON-serialised distributions + state + value);
  2. `batch` trials are asked in a fixed order (earlier asks of the batch are RUNNING -> constant liar);
  3. the plan (trial numbers, raw params, distributions, canonical keys, proposal mode) is written to the checkpoint
     BEFORE any evaluation;
  4. evaluation in parallel (no sampler mutation); 5. results are told only after the batch closes, in trial order.
Because step 1 rebuilds the sampler state from (seed, stage, batch) and the stored trials only, an interrupted
run that resumes from the checkpoint proposes exactly the same next batches (tested); no pickled sampler is ever
loaded (JSON only). Invalid proposals are FAIL trials (never a score 0); a canonical configuration evaluated before
is a duplicate: it is told the stored value of that configuration and counted apart from unique evaluations.
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from . import gen3

try:
    import optuna
    from optuna.distributions import distribution_to_json, json_to_distribution
    from optuna.trial import TrialState, create_trial
except ImportError:                                  # pragma: no cover
    optuna = None


def _seed(*ints) -> int:
    return int(np.random.SeedSequence([int(i) for i in ints]).generate_state(1)[0])


def _sampler(cfg, seed):
    t = cfg["search"]["tpe"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return optuna.samplers.TPESampler(seed=seed, n_startup_trials=int(cfg["search"]["per_generator"]["n_startup"]),
                                          multivariate=bool(t["multivariate"]), group=bool(t["group"]),
                                          constant_liar=bool(t["constant_liar"]),
                                          n_ei_candidates=int(t["n_ei_candidates"]))


def rebuild(trials: list, sampler):
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    for t in sorted(trials, key=lambda r: r["number"]):
        dists = {k: json_to_distribution(v) for k, v in t["dists"].items()}
        if t["state"] == "COMPLETE":
            ft = create_trial(state=TrialState.COMPLETE, value=float(t["value"]), params=t["raw"], distributions=dists)
        else:
            ft = create_trial(state=TrialState.FAIL, params=t["raw"], distributions=dists)
        study.add_trial(ft)
    return study


def plan_batch(family: str, cfg: dict, trials: list, stage: int, batch_index: int, n: int) -> list:
    """Next `n` proposals of the study (deterministic function of cfg, stage, batch index and the told trials)."""
    seed = _seed(cfg["search"]["seed"], stage, batch_index)
    sampler = _sampler(cfg, seed)
    study = rebuild(trials, sampler)
    n_start = int(cfg["search"]["per_generator"]["n_startup"])
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(n):
            # Optuna 5.0.0 TPESampler: random (startup) while COMPLETE + PRUNED trials < n_startup_trials
            before = sum(1 for t in study.get_trials(deepcopy=False)
                         if t.state in (TrialState.COMPLETE, TrialState.PRUNED))
            tr = study.ask()
            raw = gen3.suggest(tr, family, cfg)
            can, why = gen3.canonicalize(family, raw, cfg)
            out.append({"number": tr.number, "raw": raw,
                        "dists": {k: distribution_to_json(d) for k, d in tr.distributions.items()},
                        "mode": "startup_random" if before < n_start else "tpe", "batch": batch_index,
                        "seed": seed, "params": can, "key": gen3.key(family, can) if can else None,
                        "reject": why})
    return out


# ------------------------------------------------------------------------------------------------ random + perturbation
def _rand_raw(family, cfg, rng):
    """Raw configuration with the same space as TPE (independent uniform / log-uniform draws)."""
    class _T:
        def suggest_int(self, name, lo, hi, log=False):
            if log:
                return int(min(max(int(round(math.exp(rng.uniform(math.log(lo), math.log(hi + 0.4999))))), lo), hi))
            return int(rng.integers(lo, hi + 1))

        def suggest_float(self, name, lo, hi, log=False):
            if log:
                return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
            return float(rng.uniform(lo, hi))

        def suggest_categorical(self, name, choices):
            return choices[int(rng.integers(len(choices)))]
    return gen3.suggest(_T(), family, cfg)


def _mutate_raw(family, cfg, raw, rng, sigma, p_cat):
    dom = cfg["domains"]
    spec = dom["families"][family]
    p = dict(raw)
    for k, v in spec.items():
        if isinstance(v, str):
            if k in p and rng.random() < p_cat:
                p[k] = str(dom[v][int(rng.integers(len(dom[v])))])
            continue
        lo, hi = v["lo"], v["hi"]
        cur = float(p[k])
        new = cur * math.exp(rng.normal(0.0, sigma)) if v.get("log") else cur + rng.normal(0.0, sigma * (hi - lo) / 4)
        p[k] = int(min(max(int(round(new)), lo), hi)) if v["type"] == "int" else float(min(max(new, lo), hi))
    if family == "STOCH":
        if p["slowK_period"] > 1 and "slowK_ma_type" not in p:
            p["slowK_ma_type"] = str(dom[spec["slowK_ma_type"]][int(rng.integers(len(dom[spec["slowK_ma_type"]])))])
        if p["slowK_period"] == 1:
            p.pop("slowK_ma_type", None)
    return p


def random_refine_plan(family, cfg, stage, phase, records, seen) -> list:
    """v2-style plan scaled to the TPE budget: phase 0 = n_random random configurations, phase r = the `top` best
    (score desc, key) perturbed `per_top` times each. Seeds (seed, stage, 4242, phase(, rank))."""
    rr = cfg["comparison"]["random_refine"]
    seed = int(cfg["search"]["seed"])
    out = []
    if phase == 0:
        rng = np.random.default_rng([seed, stage, 4242, 0])
        tries = 0
        while len(out) < int(rr["n_random"]) and tries < 50 * int(rr["n_random"]):
            tries += 1
            raw = _rand_raw(family, cfg, rng)
            can, why = gen3.canonicalize(family, raw, cfg)
            if can is None:
                continue
            k = gen3.key(family, can)
            if k in seen:
                continue
            seen.add(k)
            out.append({"raw": raw, "params": can, "key": k, "mode": "random", "phase": 0})
        return out
    ok = sorted([r for r in records if r.get("value") is not None], key=lambda r: (-r["value"], r["key"]))[:int(rr["top"])]
    for rank, c in enumerate(ok):
        rng = np.random.default_rng([seed, stage, 4242, phase, rank])
        made = 0
        for _ in range(20 * int(rr["per_top"])):
            if made >= int(rr["per_top"]):
                break
            raw = _mutate_raw(family, cfg, c["raw"], rng, float(rr["sigma"]), float(rr["p_cat"]))
            can, why = gen3.canonicalize(family, raw, cfg)
            if can is None:
                continue
            k = gen3.key(family, can)
            if k in seen:
                continue
            seen.add(k)
            out.append({"raw": raw, "params": can, "key": k, "mode": f"refine{phase}", "phase": phase,
                        "parent": c["key"]})
            made += 1
    return out
