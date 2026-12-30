"""Meta-study v10: multi-horizon Stage-1 band search with parameter-free `log_growth_dd` objective.

User decisions 2026-12-30:
  1. Three separate Stage-1 band studies over `h_min` (log-uniform inside each band) to produce Top-3
     non-clustered multi-horizon Oracles (for a future shared multi-task Stage-2 network feeding PPO):
       - Band 1 (`configs/meta10_b1.json`): `h_min` in `[2, 30]` min
       - Band 2 (`configs/meta10_b2.json`): `h_min` in `[31, 120]` min
       - Band 3 (`configs/meta10_b3.json`): `h_min` in `[121, 360]` min
     Other Oracle axes (`f`, `tau`, `W`) remain unchanged from `meta5`–`meta9`.
  2. Parameter-free objective in BOTH Early Stopping and Validation (zero arbitrary thresholds/floors):
       `log_growth_dd = log_growth + log(1 - max_dd) = log((E_end / E_0) * (1 - max_dd))`
     computed in exact log-space on hourly equity curves (`h = diff(log(max(eq, 1e-6)))`):
       - ES rule: `ce_1se + log_growth_dd + es_closes >= 2` (ties: earlier checkpoint, smaller `theta`).
         Only `ce_1se`-allowed checkpoints are replayed on ES (~2.2x faster, bit-for-bit identical).
       - Validation (per seed): chronologically pool that seed's 3 disjoint monthly hourly log-return
         curves (Val1 Aug + Val2 Sep + Val3 Oct) into one 3-month curve -> `log_growth_dd_3m(s)`.
         Trial value `Y = mean` over the trial's evaluated seeds (seeds are NEVER pooled together).
  3. Seed ladder `1 -> 2 -> 4` (4 fresh seeds) with parameter-free median gates:
       - Rung 1 -> 2 (`s2`): `v1 >= median(earlier)` (inadmissible = `-inf`; empty -> pass).
       - Rung 2 -> 3 (`s3, s4`): `mean(v1, v2) >= median(earlier admissible trials with >= 2 seeds)`
         (empty -> pass; replaces scale-dependent `near_leader = 0.25`).
  4. Startup: band-filtered entries from `reports/stage1_hall_of_fame_v3.json` (`lo <= h_min <= hi`),
     followed by log-uniform random startup trials, then constrained Optuna 5 TPE (`folds_not_passed`,
     `tpe_lag = 1`) with `IntDistribution(lo, hi, log=True)` for `h_min`.
  5. Band-aware log-space GP parallel assessment (`encode_v10`), Stage-1 v2 selector (`rp-2.2`),
     `gpu.lock` serialization, off-C: cache dirs, and ZERO modifications to any frozen v5–v9 module.

Usage:
    python -m trilevel_v1.extopt.meta10 --config configs/meta10_b1.json --plan | --status
    python -m trilevel_v1.extopt.meta10 --config configs/meta10_b1.json --run --start --total N
    python -m trilevel_v1.extopt.meta10 --config configs/meta10_b1.json --run [--total N]
    python -m trilevel_v1.extopt.meta10 --config configs/meta10_b1.json --final
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from . import common as C, gp_smooth as G, ladder as L, meta6 as B, meta7 as M7, meta9 as M9, meta_ladder as ML
from . import run as R, space as S
from ..nets2 import es_select as ES

MODULE = "trilevel_v1.extopt.meta10"
VERSION = "meta10-1.0"
OBJECTIVE_NAME = "mean 3-month log_growth_dd of the ladder seeds"

CONFIG: Path | None = (
    (C.ROOT / os.environ["TRILEVEL_META10_CONFIG"]).resolve()
    if os.environ.get("TRILEVEL_META10_CONFIG")
    else None
)

# Capture frozen originals at import time before configure() rebinds module globals.
_ORIG_B_CONFIG = B.config
_ORIG_B_CHILD_ENV = B.child_env
_ORIG_B_TRAIN = B.train_fold_all
_M9_CODE_FILES = M9.code_files


# ------------------------------------------------------------------------------------------------ config helpers
def set_config(path: str | Path) -> Path:
    global CONFIG
    p = Path(path)
    if not p.is_absolute():
        p = (C.ROOT / p).resolve()
    CONFIG = p
    os.environ["TRILEVEL_META10_CONFIG"] = C.rel(CONFIG)
    return CONFIG


def _require_config_path() -> Path:
    if CONFIG is None:
        raise RuntimeError("meta10 config not set: pass --config configs/meta10_b{1,2,3}.json or set TRILEVEL_META10_CONFIG")
    return CONFIG


def own() -> dict:
    p = _require_config_path()
    o = C.jread(p)
    if o is None:
        raise FileNotFoundError(p)
    return o


def required(path: str):
    x = own()
    for k in path.split("."):
        x = x[k]
    if x is None:
        raise RuntimeError(f"{path} is not decided (null in {C.rel(_require_config_path())})")
    return x


def config() -> dict:
    """meta6/meta5 config with meta10 run dir, band `h_min` override, and optional band sampler seed."""
    o = own()
    cfg = copy.deepcopy(_ORIG_B_CONFIG())
    hm = required("space.h_min")
    lo, hi = int(hm["lo"]), int(hm["hi"])
    if lo < 1 or hi < lo:
        raise ValueError(f"invalid h_min band [{lo}, {hi}]")
    cfg["space"] = copy.deepcopy(cfg["space"])
    cfg["space"]["h_min"] = {
        "lo": lo,
        "hi": hi,
        "log": bool(hm.get("log", True)),
        "type": "int",
        "unit": "minutes",
    }
    if o.get("sampler_seed") is not None:
        cfg["seed"] = int(o["sampler_seed"])
    return cfg


def stage1_v2_exp() -> dict:
    exp = dict(own()["selector"]["stage1_v2"])
    if exp.get("engine") != "stage1_v2_rp22-1.0":
        raise ValueError(f"unexpected stage1_v2 engine: {exp.get('engine')!r}")
    return exp


def pnl_rules() -> dict:
    o = own()["objective"]
    pc = C.jread(C.ROOT / o["pnl_config"])
    es_rule = dict(o["es_rule"])
    if es_rule.get("checkpoint_rule") != "ce_1se":
        raise ValueError(f"meta10 expects es_rule.checkpoint_rule == 'ce_1se', got {es_rule.get('checkpoint_rule')!r}")
    if es_rule.get("metric") != "log_growth_dd":
        raise ValueError(f"meta10 expects es_rule.metric == 'log_growth_dd', got {es_rule.get('metric')!r}")
    if int(es_rule.get("min_es_closes", 0)) < 2:
        raise ValueError(f"meta10 expects es_rule.min_es_closes >= 2, got {es_rule.get('min_es_closes')!r}")
    if o.get("measure") != "log_growth_dd":
        raise ValueError(f"meta10 expects objective.measure == 'log_growth_dd', got {o.get('measure')!r}")
    return {
        "theta_grid": [float(v) for v in pc["theta_grid"]],
        "min_val_closes": int(o.get("min_val_closes", pc["rules"]["min_closes"])),
        "es_rule": {
            "checkpoint_rule": str(es_rule["checkpoint_rule"]),
            "metric": str(es_rule["metric"]),
            "min_es_closes": int(es_rule["min_es_closes"]),
            "smooth_theta": bool(es_rule.get("smooth_theta", False)),
        },
        "measure": "log_growth_dd",
        "inadmissible_value": float(o["inadmissible_value"]),
    }


def ladder_seeds() -> list[int]:
    s = [int(v) for v in required("seeds.ladder")]
    if len(s) != 4 or len(set(s)) != 4:
        raise ValueError("seeds.ladder needs 4 distinct seeds (slots s1..s4)")
    return s


# ------------------------------------------------------------------------------------------------ metric: log_growth_dd
def hourly_logret(eq: np.ndarray) -> np.ndarray:
    """Hourly log-returns diff(log(max(eq, 1e-6))) from an hourly equity curve."""
    a = np.asarray(eq, dtype=np.float64)
    if a.size < 2:
        return np.zeros(0, dtype=np.float64)
    return np.diff(np.log(np.maximum(a, 1e-6)))


def log_growth_dd_components(h: np.ndarray) -> tuple[float, float, float]:
    """Exact log-space parameter-free score from hourly log-returns `h`.

    Returns `(score, log_growth, max_dd)` where:
      - `log_growth = log(E_end / E_0) = sum(h)`
      - `log_1m_dd = min(log_eq - running_peak(log_eq)) = log(1 - max_dd) <= 0`
      - `score = log_growth + log_1m_dd = log((E_end / E_0) * (1 - max_dd))`
      - `max_dd = 1 - exp(log_1m_dd)` in `[0, 1)`
    """
    a = np.asarray(h, dtype=np.float64)
    if a.size == 0 or not np.all(np.isfinite(a)):
        return float("nan"), float("nan"), float("nan")
    log_eq = np.empty(a.size + 1, dtype=np.float64)
    log_eq[0] = 0.0
    np.cumsum(a, out=log_eq[1:])
    peak = np.maximum.accumulate(log_eq)
    log_1m_dd = float(np.min(log_eq - peak))
    log_growth = float(log_eq[-1])
    max_dd = float(1.0 - math.exp(log_1m_dd))
    return float(log_growth + log_1m_dd), log_growth, max_dd


def log_growth_dd(h: np.ndarray) -> float:
    return log_growth_dd_components(h)[0]


def choose_pair_v10(
    pairs: np.ndarray,
    es_closes: np.ndarray,
    es_eq: np.ndarray,
    es_ce: np.ndarray,
    es_ce_se: np.ndarray,
    rule: dict,
) -> tuple[int | None, float | None]:
    """Select `(checkpoint, theta)` pair index under `ce_1se + log_growth_dd + min_es_closes >= 2`.

    `pairs[:, 0]` holds the original checkpoint index (so callers may replay only `allowed` checkpoints
    while keeping bit-for-bit identical selection and tie-breaking: earlier checkpoint, smaller theta).
    """
    ckpt_rule = str(rule["checkpoint_rule"])
    metric = str(rule["metric"])
    if metric != "log_growth_dd":
        raise ValueError(f"unsupported meta10 ES metric: {metric!r}")
    min_cl = int(rule.get("min_es_closes", 2))
    if bool(rule.get("smooth_theta", False)):
        raise ValueError("smooth_theta is not enabled in meta10")

    allowed = ES.allowed_checkpoints(ckpt_rule, es_ce, es_ce_se)
    best: int | None = None
    bkey: tuple[float, float, float] | None = None
    for i in range(len(pairs)):
        ci = int(pairs[i, 0])
        if ci not in allowed or int(es_closes[i]) < min_cl:
            continue
        v = log_growth_dd(hourly_logret(es_eq[i]))
        if not np.isfinite(v):
            continue
        key = (float(v), -float(pairs[i, 0]), -float(pairs[i, 1]))
        if bkey is None or key > bkey:
            best, bkey = i, key
    return (None, None) if best is None else (best, float(bkey[0]))


# ------------------------------------------------------------------------------------------------ startup / space / TPE
def seed_trials(cfg: dict) -> list[dict]:
    """Band-filtered unique Hall of Fame entries (`lo <= h_min <= hi`)."""
    s = required("startup.seed_trials")
    hof = C.jread(C.ROOT / s["measures"])
    if hof is None:
        raise FileNotFoundError(C.ROOT / s["measures"])
    lo = int(cfg["space"]["h_min"]["lo"])
    hi = int(cfg["space"]["h_min"]["hi"])
    out, seen = [], set()
    for x in hof["hall_of_fame"]:
        p = S.from_record(x["params"])
        if not (lo <= int(p["h_min"]) <= hi):
            continue
        S.validate(cfg, p)
        tid = S.teacher_id(p)
        if tid in seen:
            continue
        seen.add(tid)
        out.append({
            "origin": "seed",
            "source_study": x["study"],
            "source_trial": x["leader"],
            "source_score": float(x["value"]),
            "params": S.record(p),
        })
    return out


def _draw_int_h_min(rng: np.random.Generator, h_spec: dict) -> int:
    lo, hi = int(h_spec["lo"]), int(h_spec["hi"])
    if h_spec.get("log", False) and hi > lo:
        # Exact Optuna 5 IntDistribution(lo, hi, log=True) continuous-endpoint rounding:
        # every integer k in [lo, hi] receives probability proportional to log((k + 0.5) / (k - 0.5)).
        raw = math.exp(float(rng.uniform(math.log(lo - 0.5), math.log(hi + 0.5))))
        return int(min(hi, max(lo, int(round(raw)))))
    return int(rng.integers(lo, hi + 1))


def random_points(cfg: dict) -> list[dict]:
    """Independent random start points with log-uniform `h_min` inside the band."""
    r = own()["startup"].get("random")
    if not r:
        return []
    if r.get("n") is None:
        raise RuntimeError(f"startup.random.n is not decided (null in {C.rel(_require_config_path())})")
    if r.get("unlimited_p") is None:
        raise RuntimeError(f"startup.random.unlimited_p is not decided (null in {C.rel(_require_config_path())})")
    n = int(r["n"])
    if n < 0:
        raise ValueError(f"startup.random.n must be >= 0, got {n}")
    p_unl = float(r["unlimited_p"])
    s = cfg["space"]
    rng = np.random.default_rng([int(r["seed"]), 8801])
    lu = lambda lo, hi: float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    out = []
    for _ in range(n):
        unl = bool(rng.random() < p_unl)
        f = lu(s["f"]["finite"]["lo"], s["f"]["finite"]["hi"])
        h = _draw_int_h_min(rng, s["h_min"])
        tau = lu(s["tau"]["lo"], s["tau"]["hi"])
        w = int(rng.integers(s["W"]["lo"], s["W"]["hi"] + 1))
        q = {"f_mode": S.UNLIMITED if unl else S.FINITE, "f": None if unl else f, "h_min": h, "tau": tau, "W": w}
        S.validate(cfg, q)
        out.append(q)
    return out


def startup(cfg: dict) -> list[dict]:
    if own()["startup"].get("latin_hypercube"):
        raise RuntimeError("meta10 studies start without Latin hypercube")
    cands = seed_trials(cfg)
    seen = {S.teacher_id(S.from_record(c["params"])) for c in cands}
    for q in random_points(cfg):
        if S.teacher_id(q) in seen:
            raise ValueError("a random point repeats an earlier start trial")
        seen.add(S.teacher_id(q))
        cands.append({"origin": "random", "params": S.record(q)})
    return cands


def distributions_v10(cfg: dict) -> dict:
    from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution
    s = cfg["space"]
    return {
        "f_mode": CategoricalDistribution(list(s["f"]["modes"])),
        "f": FloatDistribution(float(s["f"]["finite"]["lo"]), float(s["f"]["finite"]["hi"]), log=True),
        "h_min": IntDistribution(int(s["h_min"]["lo"]), int(s["h_min"]["hi"]), log=bool(s["h_min"].get("log", False))),
        "tau": FloatDistribution(float(s["tau"]["lo"]), float(s["tau"]["hi"]), log=True),
        "W": IntDistribution(int(s["W"]["lo"]), int(s["W"]["hi"])),
    }


def observation_v10(cfg: dict, t: dict):
    from optuna.trial import create_trial
    params = S._optuna_params(S.from_record(t["params"]))
    dist = distributions_v10(cfg)
    v = float(t["violation"]) if (t.get("admissible") is False or t.get("labels_refused")) else 0.0
    if (t.get("admissible") is False or t.get("labels_refused")) and v <= 0:
        raise ValueError(f"{t['name']}: inadmissible without a positive violation")
    return create_trial(
        value=float(t["Y"]),
        params=params,
        distributions={k: dist[k] for k in params},
        constraints={L.CONSTRAINT: v},
    )


def pending_v10(cfg: dict, t: dict):
    from optuna.trial import TrialState, create_trial
    params = S._optuna_params(S.from_record(t["params"]))
    dist = distributions_v10(cfg)
    return create_trial(state=TrialState.RUNNING, params=params, distributions={k: dist[k] for k in params})


def suggest_v10(cfg: dict, trial) -> dict:
    d = distributions_v10(cfg)
    mode = trial._suggest("f_mode", d["f_mode"])
    p = {
        "f_mode": mode,
        "f": float(trial._suggest("f", d["f"])) if mode == S.FINITE else None,
        "h_min": int(trial._suggest("h_min", d["h_min"])),
        "tau": float(trial._suggest("tau", d["tau"])),
        "W": int(trial._suggest("W", d["W"])),
    }
    S.validate(cfg, p)
    return p


def propose_v10(cfg: dict, trials: list[dict], number: int, lag: int, exclude=frozenset()) -> dict:
    """Constrained Optuna 5 TPE proposal with log-uniform `h_min` inside the band."""
    import optuna
    before = trials[:number]
    if number != len(before) or lag < 0 or lag > number:
        raise ValueError("proposal number / lag out of range")
    known, unknown = before[: number - lag], before[number - lag :]
    if any(t["state"] != "COMPLETE" for t in known):
        raise ValueError("a proposal is made only after every trial before the lag is told")
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    study = optuna.create_study(direction="maximize", sampler=L.make_sampler(cfg, number))
    for t in known:
        study.add_trial(observation_v10(cfg, t))
    for t in unknown:
        study.add_trial(pending_v10(cfg, t))
    for _ in range(100):
        trial = study.ask()
        p = suggest_v10(cfg, trial)
        if S.teacher_id(p) not in exclude:
            return p
        study.tell(trial, state=optuna.trial.TrialState.FAIL)
    raise RuntimeError("TPE could not propose a distinct Oracle configuration")


def rung3_quantile() -> float:
    q = float(own()["ladder"].get("rung3_quantile", 0.5))
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"ladder.rung3_quantile must be in [0, 1], got {q!r}")
    return q


# ------------------------------------------------------------------------------------------------ ladder (quantile Rung 3)
def gate_rung3_quantile(mean2: float, earlier: list[dict], quantile: float = 0.5) -> bool:
    """Parameter-free Rung-3 quantile gate (user 2026-12-30/31: 0.5 median in Band 1, 0.75 upper quartile in Bands 2-3):
    advance to 4 seeds iff mean(s1, s2) >= quantile of earlier admissible trials with >= 2 seeds (empty -> pass).
    """
    q = float(quantile)
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"rung3_quantile must be in [0, 1], got {q!r}")
    vals = [float(t["Y"]) for t in earlier if t.get("admissible") and len(t.get("seeds") or {}) >= 2]
    if not vals:
        return True
    return mean2 >= float(np.quantile(vals, q))


def gate_rung3_median(mean2: float, earlier: list[dict]) -> bool:
    return gate_rung3_quantile(mean2, earlier, 0.5)


def ladder_step_v10(trial: dict, trials: list[dict], results: dict, seeds: list[int], rung3_q: float = 0.5):
    """Pure-function 1 -> 2 -> 4 seed ladder with parameter-free quantile gates at Rung 2 (median) and Rung 3 (`rung3_q`)."""
    s1, s2, s3, s4 = (int(s) for s in seeds)
    r1 = results.get(s1)
    if r1 is None:
        return "run", [s1]
    if not r1["admissible"]:
        return "tell", [s1]
    earlier = L._earlier(trials, trial["number"])
    r2 = results.get(s2)
    if r2 is None:
        if s2 in results:
            return "wait", None
        if earlier is None:
            return "wait", None
        return ("run", [s2]) if L.gate_rung2(r1["value"], earlier) else ("tell", [s1])
    if not r2["admissible"]:
        return "tell", [s1, s2]
    r3, r4 = results.get(s3), results.get(s4)
    if r3 is None and r4 is None and s3 not in results and s4 not in results:
        if earlier is None:
            return "wait", None
        if not gate_rung3_quantile((r1["value"] + r2["value"]) / 2.0, earlier, rung3_q):
            return "tell", [s1, s2]
        return "run", [s3, s4]
    if r3 is None or r4 is None:
        todo = [s for s, r in ((s3, r3), (s4, r4)) if r is None and s not in results]
        return ("run", todo) if todo else ("wait", None)
    return "tell", [s1, s2, s3, s4]


# ------------------------------------------------------------------------------------------------ band-aware GP
def encode_v10(cfg: dict, p: dict) -> list[float]:
    """Scale Oracle parameters to [0, 1] inside the band (log scale for `h_min` when `h_min.log` is True)."""
    s = cfg["space"]
    f_lo, f_hi = float(s["f"]["finite"]["lo"]), float(s["f"]["finite"]["hi"])
    t_lo, t_hi = float(s["tau"]["lo"]), float(s["tau"]["hi"])
    h_lo, h_hi = float(s["h_min"]["lo"]), float(s["h_min"]["hi"])
    w_lo, w_hi = float(s["W"]["lo"]), float(s["W"]["hi"])
    f_enc = 1.1 if p["f_mode"] != S.FINITE else math.log(p["f"] / f_lo) / math.log(f_hi / f_lo)
    if s["h_min"].get("log", False) and h_hi > h_lo:
        h_enc = math.log(p["h_min"] / h_lo) / math.log(h_hi / h_lo)
    else:
        h_enc = (p["h_min"] - h_lo) / max(h_hi - h_lo, 1.0)
    t_enc = math.log(p["tau"] / t_lo) / math.log(t_hi / t_lo)
    w_enc = (p["W"] - w_lo) / max(w_hi - w_lo, 1.0)
    return [f_enc, h_enc, t_enc, w_enc]


def gp_assess_v10(cfg: dict, points: list[dict], starts: int = 20) -> dict | None:
    """Band-aware Gaussian-process smoothing reusing `gp_smooth.py` kernel/fit."""
    pts = [p for p in points if p["seeds"]]
    var, pairs = G.pooled_seed_variance([p["seeds"] for p in pts])
    if len(pts) < G.MIN_POINTS or pairs < G.MIN_PAIRS or not math.isfinite(var) or var <= 0:
        return None
    X = np.array([encode_v10(cfg, p["params"]) for p in pts], dtype=np.float64)
    y = np.array([float(np.mean(p["seeds"])) for p in pts], dtype=np.float64)
    noise = np.array([var / len(p["seeds"]) for p in pts], dtype=np.float64)
    s2, ls, mu, Ki = G.fit(X, y, noise, starts=starts)
    Ks = s2 * G.matern52(X, X, ls)
    post = mu + Ks @ (Ki @ (y - mu))
    sd = np.sqrt(np.maximum(s2 - np.einsum("ij,jk,ik->i", Ks, Ki, Ks), 0.0))
    order = sorted(range(len(pts)), key=lambda i: (-post[i], pts[i]["name"]))
    rank = {pts[i]["name"]: k + 1 for k, i in enumerate(order)}
    h_name = "log_h_min" if cfg["space"]["h_min"].get("log", False) else "h_min"
    return {
        "trials": {
            p["name"]: {
                "mean": float(post[i]),
                "sd": float(sd[i]),
                "rank": rank[p["name"]],
                "raw": float(y[i]),
                "n_seeds": len(p["seeds"]),
            }
            for i, p in enumerate(pts)
        },
        "seed_sd": math.sqrt(var),
        "signal_sd": math.sqrt(s2),
        "mean_level": mu,
        "length_scales": dict(zip(["log_f", h_name, "log_tau", "W"], map(float, ls))),
        "n": len(pts),
    }


def gp_line_v10(cfg: dict, led: dict, name: str) -> str:
    try:
        a = gp_assess_v10(cfg, ML.gp_points(led["trials"]), starts=int(own()["gp"]["starts_during"]))
    except Exception as e:
        return f"GP: error {type(e).__name__}"
    if a is None:
        return "GP: too little data"
    t = a["trials"].get(name)
    lead = min(a["trials"].items(), key=lambda kv: kv[1]["rank"])
    own_part = "" if t is None else f"GP {t['mean']:+.4f} ± {t['sd']:.4f} (rank {t['rank']}/{a['n']}); "
    return own_part + f"GP leader {lead[0]} {lead[1]['mean']:+.4f}"


# ------------------------------------------------------------------------------------------------ code / plan / env
def code_files() -> list[Path]:
    extra = [
        Path(__file__),
        C.ROOT / "src" / "trilevel_v1" / "nets2" / "es_select.py",
    ]
    seen = set()
    out = []
    for p in _M9_CODE_FILES() + extra:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def plan(cfg: dict, saved_startup=None, *, allow_undecided: bool = False) -> dict:
    for k in ("protocol_version", "run.run_label", "seeds.ladder", "startup.seed_trials", "space.h_min"):
        required(k)
    ladder_seeds()
    o = own()
    undecided: list[str] = []
    rnd = o["startup"].get("random")
    if rnd is not None:
        if rnd.get("n") is None:
            undecided.append("startup.random.n")
        if rnd.get("unlimited_p") is None:
            undecided.append("startup.random.unlimited_p")
    if saved_startup is None:
        if undecided:
            if not allow_undecided:
                raise RuntimeError(f"undecided config fields: {undecided} in {C.rel(_require_config_path())}")
            st = seed_trials(cfg)
        else:
            st = startup(cfg)
    else:
        st = saved_startup
    p = M7.plan(cfg, st)
    p["driver_version"] = VERSION
    p["stage1_v2"] = stage1_v2_exp()
    p["band_h_min"] = dict(cfg["space"]["h_min"])
    p["total_trials"] = o.get("total_trials")
    p["ladder"] = {k: v for k, v in o["ladder"].items() if not k.startswith("_")}
    p["inadmissible_to_tpe"] = "constraint folds_not_passed (Optuna 5 native, meta10)"
    p["gp"] = {k: v for k, v in o["gp"].items() if not k.startswith("_")}
    p.pop("reuse_v6_seed_runs", None)
    p.pop("final", None)
    p["seeds"] = {"ladder": o["seeds"]["ladder"]}
    p.pop("tell_amendments", None)
    if undecided:
        p["startup_random"] = {k: v for k, v in (rnd or {}).items() if not k.startswith("_")}
        p["undecided"] = undecided
        p["ready_to_run"] = False
    else:
        p["ready_to_run"] = True
    return p


def child_env(kind: str) -> dict:
    env = _ORIG_B_CHILD_ENV(kind)
    env["TRILEVEL_META10_CONFIG"] = C.rel(_require_config_path())
    env["TEMP"] = str(C.ROOT / ".cache/tmp")
    env["TMP"] = str(C.ROOT / ".cache/tmp")
    env["CUDA_CACHE_PATH"] = str(C.ROOT / ".cache/cuda")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(C.ROOT / ".cache/torchinductor")
    env["TRITON_CACHE_DIR"] = str(C.ROOT / ".cache/triton")
    return env


# ------------------------------------------------------------------------------------------------ fold scoring & seed run
def score_fold_v10(MP, st: dict, fold_k: int, rules: dict, threads: int) -> dict:
    """ES replay on `ce_1se`-allowed checkpoints only (~2.2x faster, bit-for-bit identical),
    pair choice by `log_growth_dd` (`es_closes >= 2`), validation replay returning hourly equity.
    """
    from . import meta5 as M
    from ..rl import ppo_n155 as PB

    thetas = rules["theta_grid"]
    es_rule = rules["es_rule"]
    fold_b = next(x for x in PB.folds() if x["id"] == fold_k)
    ev = {kk: PB.segment(v) for kk, v in PB.eval_periods(fold_b).items()}

    es_ce = np.asarray(st["es_ce"], dtype=np.float64)
    es_ce_se = np.asarray(st["es_ce_se"], dtype=np.float64)
    allowed = sorted(ES.allowed_checkpoints(es_rule["checkpoint_rule"], es_ce, es_ce_se))
    P_allowed = [MP.probs(st["checkpoints"][ci]["scores"]) for ci in allowed]
    pairs = np.array([[ci, th] for ci in allowed for th in thetas], dtype=np.float64)

    t0 = time.perf_counter()
    es, es_eq, es_tr = MP.replay_many(ev["es"], P_allowed, st["rows0"], thetas, threads=threads, want_series=True)
    t_es = time.perf_counter() - t0

    es_closes = np.array([x["closes"] for x in es], dtype=np.int32)
    local_idx, es_score = choose_pair_v10(pairs, es_closes, es_eq, es_ce, es_ce_se, es_rule)

    rec = {
        "fold": int(fold_k),
        "driver": VERSION,
        "segments": {k: [v["start"], v["end"]] for k, v in ev.items()},
        "checkpoints": [c["checkpoint"] for c in st["checkpoints"]],
        "allowed_checkpoints": [int(c) for c in allowed],
        "n_checkpoints_total": int(len(st["checkpoints"])),
        "n_checkpoints_allowed": int(len(allowed)),
        "es_ce": [float(v) for v in es_ce],
        "es_ce_se": [float(v) for v in es_ce_se],
        "history": st["history"],
        "stop": st["stop"],
        "scaler_sha": st["scaler_sha"],
        "n_pairs_replayed": int(len(pairs)),
        "es_replay_s": round(t_es, 1),
        "es_pairs_passing_closes": int((es_closes >= int(es_rule["min_es_closes"])).sum()),
    }
    arrays = {
        "pairs": pairs,
        "allowed_checkpoints": np.asarray(allowed, dtype=np.int32),
        "es_ce": es_ce,
        "es_ce_se": es_ce_se,
        "es_eq": es_eq.astype(np.float32),
        "es_trades": es_tr,
        "es_closes": es_closes,
        "es_pnl": np.array([x["pnl_usd"] for x in es], dtype=np.float64),
        "es_fees": np.array([x["fees_usd"] for x in es], dtype=np.float64),
    }

    if local_idx is None:
        rec.update(
            chosen=None,
            admissible=False,
            reason=f"no (checkpoint, theta) passing {es_rule['checkpoint_rule']} + {es_rule['metric']} (es_closes >= {es_rule['min_es_closes']})",
        )
        return {"rec": rec, "arrays": arrays, "val_eq": None, "val_trades": None}

    orig_ci = int(pairs[local_idx, 0])
    theta = float(pairs[local_idx, 1])
    t1 = time.perf_counter()
    va_list, val_eq, val_tr = MP.replay_many(
        ev["val"], [MP.probs(st["checkpoints"][orig_ci]["scores"])], st["rows0"], [theta],
        threads=threads, want_series=True,
    )
    va = va_list[0]
    val_eq_1d = np.asarray(val_eq[0], dtype=np.float64)
    vt = val_tr[val_tr[:, 0] == 0, 4] if len(val_tr) else np.zeros(0, dtype=np.float64)
    val_score, val_lg, val_dd = log_growth_dd_components(hourly_logret(val_eq_1d))
    ok = int(va["closes"]) >= int(rules["min_val_closes"]) and math.isfinite(val_score)

    val_rel, val_q = st["validation"]
    logits = st["checkpoints"][orig_ci]["scores"][val_rel]
    ce = M._soft_ce(logits, val_q)
    if not len(ce) or not np.isfinite(ce).all():
        raise ValueError("invalid validation loss")

    _, es_lg, es_dd = log_growth_dd_components(hourly_logret(es_eq[local_idx]))
    rec.update(
        chosen={
            "local_pair": int(local_idx),
            "checkpoint": st["checkpoints"][orig_ci]["checkpoint"],
            "ci": int(orig_ci),
            "theta": float(theta),
            "es_log_growth_dd": float(es_score),
            "es_log_growth": float(es_lg),
            "es_max_dd": float(es_dd),
            "es_pnl_usd": float(es[local_idx]["pnl_usd"]),
            "es_closes": int(es[local_idx]["closes"]),
        },
        val={
            **{k: va[k] for k in ("pnl_usd", "closes", "fees_usd", "funding_usd", "equity_end") if k in va},
            "log_growth_dd": float(val_score) if math.isfinite(val_score) else None,
            "log_growth": float(val_lg) if math.isfinite(val_lg) else None,
            "max_dd": float(val_dd) if math.isfinite(val_dd) else None,
        },
        val_trades=int(len(vt)),
        val_replay_s=round(time.perf_counter() - t1, 1),
        validation_ce=float(ce.mean()),
        validation_rows=int(len(ce)),
        admissible=bool(ok),
        reason=None if ok else "no close in the validation month",
    )
    arrays["val_eq"] = val_eq_1d
    arrays["val_trades"] = val_tr
    return {"rec": rec, "arrays": arrays, "val_eq": val_eq_1d, "val_trades": vt}


def seed_run_v10(name: str, seed: int, device: str = "cuda") -> dict:
    """One seed run of `meta10`: Stage-1 v2 selector (`rp-2.2`), GPU fold training under `gpu.lock`,
    ES choice by `ce_1se + log_growth_dd + es_closes >= 2`, and per-seed pooled 3-month `log_growth_dd`.
    """
    import psutil
    import torch
    from hlhist.array_cache import write_npz
    from . import market5, meta5 as M, teacher as T
    from ..featgen import rp_norm, stage1_v2

    B.require_oracle_hash()
    C.high_qos()
    cfg = config()
    o = own()
    exp = stage1_v2_exp()
    tr = next(t for t in R.load_ledger(cfg)["trials"] if t["name"] == name)
    tid = tr["teacher_id"]
    dest = B.seed_dir(cfg, tid, int(seed))
    old = B.seed_result(cfg, tid, int(seed))
    if old:
        return old

    dest.mkdir(parents=True, exist_ok=True)
    pr = B.prepared(cfg, tid)
    if not pr or pr.get("labels_refused"):
        raise RuntimeError(f"{name}: not prepared or labels refused")

    t_all = time.perf_counter()
    grid, data, gc = market5.Grid(), M.ExtDev5(cfg), M.generator_config(cfg)
    lab = T.load_labels(cfg, tid, M.SLOT)
    if lab is None or lab["manifest"]["key"] != pr["labels_key"]:
        raise RuntimeError(f"{name}: labels differ from the prepared record")
    q = lab["q"]
    ex = o["execution"]
    ctx = B.SelectionContext(
        cfg, grid, data, tid, q, lab["manifest"]["key"], int(ex["selector_workers"]), gc,
        log=lambda *a: print(*a, flush=True),
    )
    sel = B.selector_settings()
    sd = dest / "selection"
    rec = C.jread(sd / "rounds.json")
    restored = None
    t0 = time.perf_counter()
    if rec and rec.get("complete") and rec.get("engine") == stage1_v2.VERSION:
        restored = rec
    else:
        if sd.exists():
            sd.rename(dest / f"selection.partial-{time.strftime('%Y%m%dT%H%M%S')}")
        rec = stage1_v2.run(ctx, sel, int(seed), sd, exp)
    t_sel = time.perf_counter() - t0

    X, names = rp_norm.base_plus_v2(ctx, rec["accepted"])
    MP = B.pnl_engine()
    rules = pnl_rules()

    gpu_lock_path = C.run_dir(cfg) / "gpu.lock"
    gpu_wait = None
    folds, val_eqs, vts = [], [], []
    timing = {"selection_s": round(t_sel, 1), "train_s": 0.0, "replay_s": 0.0}

    with ExitStack() as locks:
        for f in B.calendar(cfg)["folds"]:
            k = int(f["fold"])
            fjson = dest / f"fold{k}.json"
            fnpz = dest / f"fold{k}.npz"
            saved = C.jread(fjson)
            if saved and fnpz.exists() and saved.get("admissible") is not None and saved.get("driver") == VERSION:
                with np.load(fnpz, allow_pickle=False) as arr:
                    veq = np.asarray(arr["val_eq"], dtype=np.float64) if "val_eq" in arr.files else None
                    vtr_arr = arr["val_trades"] if "val_trades" in arr.files else None
                vt = vtr_arr[vtr_arr[:, 0] == 0, 4] if (vtr_arr is not None and len(vtr_arr)) else np.zeros(0, dtype=np.float64)
                folds.append(saved)
                if not saved["admissible"] or veq is None:
                    break
                val_eqs.append(veq)
                vts.append(vt)
                continue

            if gpu_wait is None:
                t_lk = time.perf_counter()
                locks.enter_context(C.file_lock(gpu_lock_path, wait=True))
                gpu_wait = time.perf_counter() - t_lk

            t1 = time.perf_counter()
            st = _ORIG_B_TRAIN(cfg, grid, data, X, names, q, f, int(seed), torch.device(device))
            t_tr = time.perf_counter() - t1

            es_rows_abs = M._score_rows(grid, data, st["e0"], st["v0"], len(q))
            val_rows_abs = M._score_rows(grid, data, st["v0"], st["v1"], len(q))
            es_rel = es_rows_abs - st["rows0"]
            val_rel = val_rows_abs - st["rows0"]
            es_q = q[es_rows_abs]
            val_q = q[val_rows_abs]
            es_ce, es_ce_se = [], []
            for ck in st["checkpoints"]:
                ce_vec = M._soft_ce(ck["scores"][es_rel], es_q)
                es_ce.append(float(ce_vec.mean()))
                es_ce_se.append(ES.block_se(ce_vec, block=60))
            st["es_ce"] = np.asarray(es_ce, dtype=np.float64)
            st["es_ce_se"] = np.asarray(es_ce_se, dtype=np.float64)
            st["validation"] = (val_rel, val_q)

            t2 = time.perf_counter()
            sf = score_fold_v10(MP, st, k, rules, int(ex["replay_threads"]))
            t_rp = time.perf_counter() - t2
            timing["train_s"] = round(timing["train_s"] + t_tr, 1)
            timing["replay_s"] = round(timing["replay_s"] + t_rp, 1)

            if not write_npz(fnpz, sf["arrays"]):
                raise RuntimeError("disk full: the fold arrays are a result, not a cache")
            sf["rec"]["train_s"] = round(t_tr, 1)
            C.jwrite(sf["rec"], fjson)
            folds.append(sf["rec"])

            c = sf["rec"]["chosen"]
            if c is None:
                B.log(f"{name} s{seed} fold {k}: no admissible pair on ES | train {t_tr:.0f} s")
            else:
                vr = sf["rec"]["val"]
                B.log(
                    f"{name} s{seed} fold {k}: {c['checkpoint']} theta {c['theta']} "
                    f"(ES lgdd {c['es_log_growth_dd']:+.4f}, {sf['rec']['n_checkpoints_allowed']}/{sf['rec']['n_checkpoints_total']} ckpts) "
                    f"-> val lgdd {vr['log_growth_dd']:+.4f} ({vr['pnl_usd']:+.1f} USDC, DD {100.0 * vr['max_dd']:.1f}%, "
                    f"{vr['closes']} closes) | train {t_tr:.0f} s"
                )
            if not sf["rec"]["admissible"]:
                break
            val_eqs.append(sf["val_eq"])
            vts.append(sf["val_trades"])

    adm = len(folds) == len(B.calendar(cfg)["folds"]) and all(x["admissible"] for x in folds)
    value, lg_3m, dd_3m, sqn_ref = None, None, None, None
    pnl_total, closes_total = None, None
    if adm:
        h_3m = np.concatenate([hourly_logret(eq) for eq in val_eqs])
        v, lg, dd = log_growth_dd_components(h_3m)
        if math.isfinite(v):
            value, lg_3m, dd_3m = float(v), float(lg), float(dd)
            sqn_ref = B.pooled_sqn(vts)
            pnl_total = float(sum(float(x["val"]["pnl_usd"]) for x in folds))
            closes_total = int(sum(int(x["val"]["closes"]) for x in folds))
        else:
            adm = False

    session_s = round(time.perf_counter() - t_all, 1)
    timing["total_s"] = session_s
    if restored:
        timing["selection_s"] = round(float(restored["wall_s_session"]), 1)
        timing["resumed_session_s"] = session_s
        timing["total_s"] = round(session_s + timing["selection_s"], 1)

    res = {
        "name": name,
        "teacher_id": tid,
        "seed": int(seed),
        "params": tr["params"],
        "objective_measure": "log_growth_dd",
        "es_rule": rules["es_rule"],
        "value": value,
        "log_growth_3m": lg_3m,
        "max_dd_3m": dd_3m,
        "pnl_usd_3m": pnl_total,
        "val_closes_3m": closes_total,
        "sqn_3m_ref": sqn_ref,
        "admissible": bool(adm),
        "folds": folds,
        "selection": {
            "accepted": len(rec["accepted"]),
            "columns": len(names),
            "rounds": len(rec["rounds"]),
            "stop": rec.get("stop"),
            "timing": rec.get("timing"),
        },
        "timing": timing,
        "rp_semantics": exp["rp_semantics"],
        "stage1_v2": stage1_v2.VERSION,
        "driver": VERSION,
        "complete": True,
        "t": C.now(),
    }
    if restored:
        res["reused_selection"] = True
    C.jwrite(res, dest / "result.json")
    C.jwrite(
        {
            "peak_rss": psutil.Process().memory_info().peak_wset,
            "gpu_wait_s": gpu_wait,
            "cuda_reserved": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0,
            "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "complete": res["complete"],
        },
        dest / "resources.json",
    )
    B.log(
        f"{name} s{seed}: log_growth_dd {value if value is None else format(value, '+.4f')} "
        f"(admissible {adm}"
        + (f", lg {lg_3m:+.4f}, DD {100.0 * dd_3m:.1f}%, PnL {pnl_total:+.1f} USDC" if adm else "")
        + f") | selection {timing['selection_s']:.0f} s, {len(rec['accepted'])} configs"
    )
    return res


# ------------------------------------------------------------------------------------------------ coordinator
def ranked(led: dict) -> list[dict]:
    """Rank completed trials: admissible first (descending Y), then inadmissible, tie by trial number."""
    return sorted(
        [t for t in led["trials"] if t["state"] == R.COMPLETE],
        key=lambda t: (not bool(t.get("admissible")), -float(t["Y"]), int(t["number"])),
    )


def tell_v10(cfg: dict, led: dict, t: dict, seeds: list[int], rules: dict) -> None:
    rs = [B.seed_result(cfg, t["teacher_id"], s) for s in seeds]
    o = L.outcome(rs, len(B.calendar(cfg)["folds"]), rules["inadmissible_value"])
    t.update(state=R.COMPLETE, X=None, told_at=C.now(), **o)
    p = t["params"]
    f_txt = "unlimited" if p.get("f_mode") != S.FINITE else f"{p['f']:.4g}"
    B.log(
        f"{t['name']} ({t['origin']}): lgdd {t['Y']:+.4f} | seeds "
        + ", ".join(f"s{r['seed']} {'-' if r['value'] is None else format(r['value'], '+.4f')}" for r in rs)
        + (f" | violation {o['violation']}" if o["violation"] else "")
        + f" | f={f_txt} h_min={p['h_min']} tau={p['tau']:.3g} W={p['W']} | "
        + gp_line_v10(cfg, led, t["name"])
    )


def propose_and_save_v10(cfg: dict, led: dict) -> None:
    import optuna
    n = len(led["trials"])
    lag = int(own()["ladder"]["tpe_lag"])
    p = propose_v10(cfg, led["trials"], n, lag, exclude={t["teacher_id"] for t in led["trials"]})
    t = R.new_trial(
        n,
        p,
        "tpe",
        {
            "sampler": {
                "objective": led["objective"],
                "optuna": optuna.__version__,
                "sampler_seed": S.sampler_seed(cfg, n),
                "n_told": n - lag,
                "n_pending": lag,
                "constraint": L.CONSTRAINT,
                "h_min_log": bool(cfg["space"]["h_min"].get("log", False)),
            }
        },
    )
    led["trials"].append(t)
    R.save_ledger(cfg, led)
    B.log(f"{t['name']}: TPE proposal {t['params']}")


def run(start: bool = False, total: int | None = None) -> None:
    C.high_qos()
    B.keep_awake()
    cfg = config()
    rules = pnl_rules()
    seeds = ladder_seeds()
    rq = rung3_quantile()
    n_f = len(B.calendar(cfg)["folds"])
    with C.coordinator_lock(cfg), B.fee_crlf():
        spec = B.require_plan(cfg, start)
        led = R.load_ledger(cfg)
        if led is None:
            led = B.initial_ledger(spec)
            led["objective"] = OBJECTIVE_NAME
            R.save_ledger(cfg, led)
        if led["plan_key"] != C.sha_obj(spec):
            raise RuntimeError("ledger belongs to another plan")
        if total is not None:
            if total < R.authorised(led):
                raise ValueError("the total cannot shrink")
            if total > R.authorised(led):
                led["budget"]["grants"].append({"n": total - R.authorised(led), "reason": "user grant", "t": C.now()})
                R.save_ledger(cfg, led)
        if R.authorised(led) == 0:
            raise RuntimeError("no approved budget: start with --total N (the user approves N)")
        lanes = B.Lanes(cfg)
        try:
            while True:
                lanes.poll()
                changed = False
                n_auth = R.authorised(led)
                for t in led["trials"]:
                    if t["state"] == R.COMPLETE or t["number"] >= n_auth:
                        continue
                    pr = B.prepared(cfg, t["teacher_id"])
                    if pr is None:
                        lanes.prepare(t["name"], t["teacher_id"])
                        continue
                    if pr.get("labels_refused"):
                        t.update(
                            state=R.COMPLETE,
                            X=None,
                            Y=float(rules["inadmissible_value"]),
                            admissible=False,
                            labels_refused=pr["labels_refused"],
                            violation=n_f + 1,
                            seeds=None,
                            told_at=C.now(),
                        )
                        B.log(f"{t['name']}: labels refused -> {t['Y']}")
                        changed = True
                        continue
                    res = {s: B.seed_result(cfg, t["teacher_id"], s) for s in seeds}
                    res = {s: r for s, r in res.items() if r is not None or (t["teacher_id"], s) in lanes.runs}
                    action, ss = ladder_step_v10(t, led["trials"], res, seeds, rung3_q=rq)
                    if action == "run":
                        for s in ss:
                            if lanes.seed(t["name"], t["teacher_id"], s) and t["state"] == R.PENDING:
                                t["state"] = R.RUNNING
                                changed = True
                    elif action == "tell":
                        tell_v10(cfg, led, t, ss, rules)
                        changed = True
                if changed:
                    R.save_ledger(cfg, led)
                    B.publish(cfg, led)
                if R.n_evaluated(led) >= n_auth and not lanes.busy():
                    break
                lag = int(own()["ladder"]["tpe_lag"])
                n = len(led["trials"])
                if n < n_auth and all(t["state"] == R.COMPLETE for t in led["trials"][: max(0, n - lag)]):
                    propose_and_save_v10(cfg, led)
                time.sleep(3)
        finally:
            lanes.stop()
        B.publish(cfg, led)
        B.log(f"{R.n_evaluated(led)}/{R.authorised(led)} trials complete")


def final() -> None:
    """Top N by band-aware GP mean: run fresh final seeds; final value = mean 3m log_growth_dd."""
    C.high_qos()
    B.keep_awake()
    cfg = config()
    rules = pnl_rules()
    extra = [int(s) for s in required("seeds.final_extra")]
    top_n = int(required("final.top"))
    with C.coordinator_lock(cfg), B.fee_crlf():
        spec = B.require_plan(cfg)
        led = R.load_ledger(cfg)
        if (
            led["plan_key"] != C.sha_obj(spec)
            or R.n_evaluated(led) < R.authorised(led)
            or any(t["state"] != R.COMPLETE for t in led["trials"][: R.authorised(led)])
        ):
            raise RuntimeError("the search is not finished")
        a = gp_assess_v10(cfg, ML.gp_points(led["trials"]), starts=int(own()["gp"]["starts_final"]))
        if a is None:
            raise RuntimeError("too little data for the GP assessment")
        by = {t["name"]: t for t in led["trials"]}
        top = [by[n] for n, _ in sorted(a["trials"].items(), key=lambda kv: kv[1]["rank"])[:top_n]]
        lanes = B.Lanes(cfg)
        try:
            while True:
                lanes.poll()
                todo = [(t, s) for t in top for s in extra if B.seed_result(cfg, t["teacher_id"], s) is None]
                if not todo and not lanes.busy():
                    break
                for t, s in todo:
                    lanes.seed(t["name"], t["teacher_id"], s)
                time.sleep(3)
        finally:
            lanes.stop()
        rows = []
        for t in top:
            ss = [int(s) for s in t["seeds"]] + extra
            rs = [B.seed_result(cfg, t["teacher_id"], s) for s in ss]
            y, adm = B.trial_value(rs, rules)
            g = a["trials"][t["name"]]
            rows.append({
                "name": t["name"],
                "params": t["params"],
                "search_value": t["Y"],
                "gp_mean": g["mean"],
                "gp_rank": g["rank"],
                "final_value": y,
                "admissible": adm,
                "seeds": {str(r["seed"]): r["value"] for r in rs},
            })
        rows.sort(key=lambda r: (not bool(r["admissible"]), -float(r["final_value"])))
        C.jwrite(
            {
                "rule": f"top N by band-aware GP mean; final value = mean 3m log_growth_dd over ladder + final seeds, any inadmissible seed -> {rules['inadmissible_value']}",
                "final_seeds": extra,
                "gp": {k: v for k, v in a.items() if k != "trials"},
                "leader": rows[0]["name"],
                "trials": rows,
                "t": C.now(),
            },
            C.run_dir(cfg) / "final.json",
        )
        B.log("final: " + " | ".join(f"{r['name']} {r['final_value']:+.4f} (GP rank {r['gp_rank']})" for r in rows))


def status() -> dict:
    cfg = config()
    o = own()
    led = R.load_ledger(cfg)
    band = cfg["space"]["h_min"]
    if led is None:
        return {
            "protocol": o["protocol_version"],
            "band_h_min": [band["lo"], band["hi"]],
            "total_trials_planned": o.get("total_trials"),
            "state": "NOT_STARTED",
        }
    best = ranked(led)
    adm_best = [t for t in best if t.get("admissible")]
    lead = adm_best[0] if adm_best else (best[0] if best else None)
    gp = None
    try:
        gp = gp_assess_v10(cfg, ML.gp_points(led["trials"]), starts=int(o["gp"]["starts_during"]))
    except Exception:
        gp = None
    gp_lead = None
    if gp is not None:
        gn, gi = min(gp["trials"].items(), key=lambda kv: kv[1]["rank"])
        gt = next(t for t in led["trials"] if t["name"] == gn)
        gp_lead = {
            "name": gn,
            "gp_mean": round(gi["mean"], 4),
            "gp_sd": round(gi["sd"], 4),
            "raw": round(gi["raw"], 4),
            "n_seeds": gi["n_seeds"],
            "params": {k: gt["params"].get(k) for k in ("f_mode", "f", "h_min", "tau", "W")},
        }
    return {
        "protocol": o["protocol_version"],
        "band_h_min": [band["lo"], band["hi"]],
        "complete": R.n_evaluated(led),
        "authorised": R.authorised(led),
        "total_trials_planned": o.get("total_trials"),
        "admissible": len(adm_best),
        "running": [t["name"] for t in led["trials"] if t["state"] == R.RUNNING],
        "leader": None
        if lead is None
        else {
            "name": lead["name"],
            "value": round(float(lead["Y"]), 4),
            "admissible": bool(lead.get("admissible")),
            "seeds": lead.get("seeds"),
            "params": {k: lead["params"].get(k) for k in ("f_mode", "f", "h_min", "tau", "W")},
        },
        "gp_leader": gp_lead,
        "top5": [
            {
                "name": t["name"],
                "value": round(float(t["Y"]), 4),
                "n_seeds": len(t.get("seeds") or {}),
                "h_min": t["params"]["h_min"],
                "f": t["params"].get("f"),
                "tau": t["params"]["tau"],
                "W": t["params"]["W"],
            }
            for t in adm_best[:5]
        ],
    }


# ------------------------------------------------------------------------------------------------ wire & CLI
def configure(config_path: str | Path | None = None) -> None:
    if config_path is not None:
        set_config(config_path)
    p = _require_config_path()
    ML.CONFIG = p
    ML.configure()
    M7.reuse_v6 = ML.reuse_none
    B.CONFIG = p
    M7.CONFIG = p
    M9.CONFIG = p
    B.MODULE = MODULE
    B.VERSION = VERSION
    B.own = own
    M7.own = own
    ML.own = own
    M9.own = own
    B.config = config
    B.pnl_rules = pnl_rules
    B.seed_trials = seed_trials
    M7.seed_trials = seed_trials
    ML.seed_trials = seed_trials
    B.startup = startup
    M7.startup = startup
    ML.startup = startup
    B.code_files = code_files
    M7.code_files = code_files
    ML.code_files = code_files
    M9.code_files = code_files
    B.plan = plan
    B.child_env = child_env
    B.seed_run = seed_run_v10
    B.ranked = ranked
    B.status = status
    B.run = run
    B.final = final


def _extract_config_arg(argv: list[str]) -> tuple[str | None, list[str]]:
    cfg_path = None
    rest: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i] == "--config":
            if i + 1 >= len(argv):
                raise SystemExit("--config requires a path")
            cfg_path = argv[i + 1]
            i += 2
        elif argv[i].startswith("--config="):
            cfg_path = argv[i].split("=", 1)[1]
            i += 1
        else:
            rest.append(argv[i])
            i += 1
    return cfg_path, rest


def main(argv=None) -> int:
    raw = sys.argv[1:] if argv is None else list(argv)
    cfg_path, rest = _extract_config_arg(raw)
    configure(cfg_path)
    if rest == ["--plan"]:
        print(json.dumps(plan(config(), allow_undecided=True), indent=1, default=str))
        return 0
    return B.main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
