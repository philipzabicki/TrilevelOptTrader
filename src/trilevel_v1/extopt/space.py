"""Sampled teacher parameters of the external optimiser (docs/oracle_external_opt_contract.md §2-§3).

    lhs_plan(cfg)                  the eight start proposals (Latin hypercube, seed of the config), a pure function
    propose(cfg, told, number)     proposal `number` of the multi-objective TPE = function of (told trials in ledger
                                   order, seed): a fresh Optuna study is rebuilt from the ledger and asked once
    teacher_id(params)             address of a teacher of this run (never an entry of the 216 archive)

Parameters: f_mode in {finite, unlimited}; f (log-uniform, only when finite); h_min (int minutes, the effective hold);
tau (log-uniform); W (int minutes). Finite f and tau are kept as the exact floats of the sampler (float.hex next to
the value). Nothing here reads the soft-teacher registry."""
from __future__ import annotations

import hashlib
import json
import math
import warnings

import numpy as np

FINITE, UNLIMITED = "finite", "unlimited"
PARAM_ORDER = ("f_mode", "f", "h_min", "tau", "W")


def _fhex(x: float) -> str:
    return float(x).hex()


def canonical(p: dict) -> dict:
    """Exact identity of a parameter set (floats by their hex form; unlimited has no numeric f)."""
    out = {"f_mode": p["f_mode"], "h_min": int(p["h_min"]), "tau_hex": _fhex(p["tau"]), "W": int(p["W"])}
    if p["f_mode"] == FINITE:
        out["f_hex"] = _fhex(p["f"])
    elif p.get("f") is not None:
        raise ValueError("unlimited mode carries no numeric f")
    return out


def teacher_id(p: dict) -> str:
    return "xo_" + hashlib.sha256(json.dumps(canonical(p), sort_keys=True).encode()).hexdigest()[:16]


def record(p: dict) -> dict:
    """Ledger form of a parameter set: readable values + exact hex of the floats."""
    c = canonical(p)
    return {"f_mode": p["f_mode"], "f": float(p["f"]) if p["f_mode"] == FINITE else None, "f_hex": c.get("f_hex"),
            "h_min": c["h_min"], "tau": float(p["tau"]), "tau_hex": c["tau_hex"], "W": c["W"]}


def from_record(r: dict) -> dict:
    """Parameters back from a ledger record through the exact hex forms."""
    p = {"f_mode": r["f_mode"], "f": float.fromhex(r["f_hex"]) if r["f_mode"] == FINITE else None,
         "h_min": int(r["h_min"]), "tau": float.fromhex(r["tau_hex"]), "W": int(r["W"])}
    if record(p) != {k: r[k] for k in ("f_mode", "f", "f_hex", "h_min", "tau", "tau_hex", "W")}:
        raise ValueError("ledger record does not round-trip through its hex values")
    return p


def validate(cfg: dict, p: dict) -> None:
    s = cfg["space"]
    if p["f_mode"] not in s["f"]["modes"]:
        raise ValueError(f"f_mode {p['f_mode']!r}")
    if p["f_mode"] == FINITE and not s["f"]["finite"]["lo"] <= p["f"] <= s["f"]["finite"]["hi"]:
        raise ValueError(f"f {p['f']} outside the domain")
    if not (isinstance(p["h_min"], (int, np.integer)) and s["h_min"]["lo"] <= p["h_min"] <= s["h_min"]["hi"]):
        raise ValueError(f"h_min {p['h_min']!r} outside the domain")
    if not s["tau"]["lo"] <= p["tau"] <= s["tau"]["hi"]:
        raise ValueError(f"tau {p['tau']} outside the domain")
    if not (isinstance(p["W"], (int, np.integer)) and s["W"]["lo"] <= p["W"] <= s["W"]["hi"]):
        raise ValueError(f"W {p['W']!r} outside the domain")


# ------------------------------------------------------------------------------------------------ start plan
def int_groups(lo: int, hi: int, n: int) -> list[np.ndarray]:
    """The ordered integers lo..hi cut into n disjoint groups of (nearly) equal size."""
    return np.array_split(np.arange(int(lo), int(hi) + 1), n)


def log_edges(lo: float, hi: float, n: int) -> np.ndarray:
    return np.exp(np.linspace(math.log(lo), math.log(hi), n + 1))


def _log_draw(rng, lo: float, hi: float, n: int) -> list[float]:
    e = np.log(log_edges(lo, hi, n))
    v = np.exp(e[:-1] + rng.random(n) * (e[1:] - e[:-1]))
    return [float(min(max(x, lo), hi)) for x in v]


def lhs_plan(cfg: dict) -> list[dict]:
    """The start proposals in plan order (trial numbers 0..n-1). See config startup for the draw order."""
    s, n = cfg["space"], int(cfg["startup"]["n"])
    rng = np.random.default_rng([int(cfg["seed"]), 9101])
    hv = [int(rng.choice(g)) for g in int_groups(s["h_min"]["lo"], s["h_min"]["hi"], n)]
    tv = _log_draw(rng, s["tau"]["lo"], s["tau"]["hi"], n)
    wv = [int(rng.choice(g)) for g in int_groups(s["W"]["lo"], s["W"]["hi"], n)]
    unl_row = int(rng.integers(n))
    fv = _log_draw(rng, s["f"]["finite"]["lo"], s["f"]["finite"]["hi"], n - 1)
    ph, pt, pw, pf = (rng.permutation(n), rng.permutation(n), rng.permutation(n), rng.permutation(n - 1))
    fin_rows = [i for i in range(n) if i != unl_row]
    f_of = {fin_rows[j]: fv[int(pf[j])] for j in range(n - 1)}
    out = []
    for i in range(n):
        p = {"f_mode": UNLIMITED if i == unl_row else FINITE, "f": f_of.get(i), "h_min": hv[int(ph[i])],
             "tau": tv[int(pt[i])], "W": wv[int(pw[i])]}
        validate(cfg, p)
        out.append(p)
    return out


def lhs_coverage(cfg: dict, plan: list[dict]) -> dict:
    """Every stratum of every axis holds exactly one start value; exactly one unlimited row."""
    s, n = cfg["space"], int(cfg["startup"]["n"])

    def strata_int(vals, lo, hi):
        gs = int_groups(lo, hi, n)
        return sorted(next(i for i, g in enumerate(gs) if v in g) for v in vals)

    def strata_log(vals, lo, hi, k):
        e = log_edges(lo, hi, k)
        return sorted(int(min(k - 1, max(0, np.searchsorted(e, v, side="right") - 1))) for v in vals)
    fin = [p["f"] for p in plan if p["f_mode"] == FINITE]
    r = {"h_min": strata_int([p["h_min"] for p in plan], s["h_min"]["lo"], s["h_min"]["hi"]) == list(range(n)),
         "W": strata_int([p["W"] for p in plan], s["W"]["lo"], s["W"]["hi"]) == list(range(n)),
         "tau": strata_log([p["tau"] for p in plan], s["tau"]["lo"], s["tau"]["hi"], n) == list(range(n)),
         "f_finite": strata_log(fin, s["f"]["finite"]["lo"], s["f"]["finite"]["hi"], n - 1) == list(range(n - 1)),
         "one_unlimited": sum(p["f_mode"] == UNLIMITED for p in plan) == 1, "n": len(plan) == n,
         "distinct_ids": len({teacher_id(p) for p in plan}) == n}
    r["ok"] = all(r.values())
    return r


# ------------------------------------------------------------------------------------------------ TPE
def distributions(cfg: dict) -> dict:
    from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
    s = cfg["space"]
    return {"f_mode": CategoricalDistribution(list(s["f"]["modes"])),
            "f": FloatDistribution(float(s["f"]["finite"]["lo"]), float(s["f"]["finite"]["hi"]), log=True),
            "h_min": IntDistribution(int(s["h_min"]["lo"]), int(s["h_min"]["hi"])),
            "tau": FloatDistribution(float(s["tau"]["lo"]), float(s["tau"]["hi"]), log=True),
            "W": IntDistribution(int(s["W"]["lo"]), int(s["W"]["hi"]))}


def _optuna_params(p: dict) -> dict:
    out = {"f_mode": p["f_mode"], "h_min": int(p["h_min"]), "tau": float(p["tau"]), "W": int(p["W"])}
    if p["f_mode"] == FINITE:
        out["f"] = float(p["f"])
    return out


def frozen_trial(cfg: dict, p: dict, x: float, y: float):
    from optuna.trial import TrialState, create_trial
    op = _optuna_params(p)
    d = distributions(cfg)
    return create_trial(state=TrialState.COMPLETE, values=[float(x), float(y)], params=op,
                        distributions={k: d[k] for k in op})


def sampler_seed(cfg: dict, number: int) -> int:
    return int(np.random.SeedSequence([int(cfg["seed"]), 7301, int(number)]).generate_state(1)[0])


def make_sampler(cfg: dict, number: int):
    import optuna
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return optuna.samplers.TPESampler(seed=sampler_seed(cfg, number),
                                          n_startup_trials=int(cfg["sampler"]["n_startup_trials"]))


def rebuild(cfg: dict, told: list[dict], number: int, storage=None, study_name: str | None = None):
    """Fresh study holding the told trials in ledger order ([{params, X, Y}, ...])."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(directions=["maximize", "maximize"], sampler=make_sampler(cfg, number),
                                storage=storage, study_name=study_name)
    for t in told:
        study.add_trial(frozen_trial(cfg, t["params"], t["X"], t["Y"]))
    return study


def suggest(cfg: dict, trial) -> dict:
    d = distributions(cfg)
    mode = trial._suggest("f_mode", d["f_mode"])
    p = {"f_mode": mode, "f": float(trial._suggest("f", d["f"])) if mode == FINITE else None,
         "h_min": int(trial._suggest("h_min", d["h_min"])), "tau": float(trial._suggest("tau", d["tau"])),
         "W": int(trial._suggest("W", d["W"]))}
    validate(cfg, p)
    return p


def propose(cfg: dict, told: list[dict], number: int, spy: dict | None = None) -> dict:
    """Proposal `number` after the told trials. `spy` (tests / checks) receives how many parameters were drawn by the
    TPE model and how many by the random start-up sampler."""
    import optuna
    study = rebuild(cfg, told, number)
    smp = study.sampler
    counts = {"tpe": 0, "random": 0}
    rnd = getattr(smp, "_random_sampler", None)
    orig_r = rnd.sample_independent if rnd is not None else None
    orig_s = smp.sample_independent

    def spy_r(*a, **k):
        counts["random"] += 1
        return orig_r(*a, **k)

    def spy_s(*a, **k):
        counts["tpe"] += 1
        return orig_s(*a, **k)
    if rnd is not None:
        rnd.sample_independent = spy_r
    smp.sample_independent = spy_s
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = suggest(cfg, study.ask())
    if spy is not None:
        spy.update(tpe_calls=counts["tpe"], random_calls=counts["random"], model_based=counts["random"] == 0,
                   n_told=len(told), optuna=optuna.__version__, sampler_seed=sampler_seed(cfg, number))
    return p
