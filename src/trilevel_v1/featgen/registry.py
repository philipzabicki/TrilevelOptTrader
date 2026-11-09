"""Generator specs (contract §4-§5): parameter domains, sampling, canonical keys, outputs, graph warm-up, state.

Every generator is defined from the FIXED accumulation anchor (first minute of the frozen range) with persistent
state (featgen/state.py); its warm-up is INFORMATION about a restart without state (how much history a cold start
needs to agree with the anchored state within 1e-6), never an admissibility rule (contract §2, instruction
2026-11-09: slow forgetting / infinite memory with a small exact state is allowed).

Warm-up of a generator = conservative sum along every dependency chain of its stages; a stage's warm-up is its
measured W(1e-6) from the MA audit (data/results/featgen/ma_audit.json; finite windows: lookback + 1, recursive
kinds: the measured ratio W/p at the nearest audited periods, taking the larger neighbour), VP / RP: the age after
which the initial (empty) profile weighs <= 1e-6 of the reference, i.e. half_life * log2(1e6).
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from . import data, indicators, ma, profiles

_IND = f"{indicators.SEMANTICS}/{ma.SEMANTICS}"      # composite indicators depend on the MA kernel version too
SEMANTICS = {"MA": _IND, "MACD": _IND, "BB": _IND, "KC": _IND, "ADX": _IND, "STOCH": _IND, "CHAIKIN": _IND,
             "VP": profiles.VP_SEMANTICS, "RP": profiles.RP_SEMANTICS}
INT_PARAMS = {"ma_period", "fast_period", "slow_period", "signal_period", "std_ma_period", "atr_period",
              "posDM_period", "negDM_period", "adx_period", "fastK_period", "slowK_period", "slowD_period",
              "step", "half_life", "local_window", "neighbor_bins_int"}
LOG_PARAMS = INT_PARAMS - {"local_window"} | {"bin_size"}
MIN_PERIOD = {"HMA": 4, "LINREG": 2, "FBA": 2, "VIDYA": 2}
FAMILY_META_KEYS = {"half_life_all_share"}     # sampling controls, not generator parameters


def config() -> dict:
    # v2 code reads the frozen v2 configuration (configs/feature_generators.json is v3 since 2026-11-09: featgen/gen3.py)
    return json.loads((data.ROOT / "configs/feature_generators_v2.json").read_text(encoding="utf-8"))


def _choices(dom, name):
    return dom[name] if isinstance(name, str) else name


def _ma_param_pairs(family):
    return {"MA": [("ma_type", "ma_period")],
            "MACD": [("fast_ma_type", "fast_period"), ("slow_ma_type", "slow_period"), ("signal_ma_type", "signal_period")],
            "BB": [("ma_type", "ma_period"), ("std_ma_type", "std_ma_period")],
            "KC": [("ma_type", "ma_period"), ("atr_ma_type", "atr_period")],
            "ADX": [("ma_type_atr", "atr_period"), ("ma_type_posDM", "posDM_period"), ("ma_type_negDM", "negDM_period"),
                    ("ma_type_adx", "adx_period")],
            "STOCH": [("slowK_ma_type", "slowK_period"), ("slowD_ma_type", "slowD_period")],
            "CHAIKIN": [("fast_ma_type", "fast_period"), ("slow_ma_type", "slow_period")]}.get(family, [])


def sample(family: str, rng: np.random.Generator, cfg=None) -> dict:
    cfg = cfg or config()
    dom = cfg["domains"]
    spec = dom["families"][family]
    while True:
        p = {}
        for k, v in spec.items():
            if k in FAMILY_META_KEYS:
                continue
            if isinstance(v, str):
                p[k] = str(rng.choice(dom[v]))
            elif isinstance(v[0], int) and isinstance(v[1], int):
                lo, hi = v
                if k in LOG_PARAMS:
                    p[k] = int(round(math.exp(rng.uniform(math.log(lo), math.log(hi + 0.4999)))))
                else:
                    p[k] = int(rng.integers(lo, hi + 1))
                p[k] = min(max(p[k], lo), hi)
            else:
                lo, hi = float(v[0]), float(v[1])
                if k in LOG_PARAMS and lo > 0:
                    p[k] = float(round(math.exp(rng.uniform(math.log(lo), math.log(hi))), 4))
                else:
                    p[k] = float(round(rng.uniform(lo, hi), 4))
        if "half_life" in p and rng.random() < float(spec.get("half_life_all_share", 0.0)):
            p["half_life"] = None                       # source horizon `all` (no decay)
        for tk, pk in _ma_param_pairs(family):
            if p[tk] in MIN_PERIOD and p[pk] < MIN_PERIOD[p[tk]]:
                p[pk] = MIN_PERIOD[p[tk]]
        if family == "MACD" and (p["fast_source"], p["fast_ma_type"], p["fast_period"]) == \
                (p["slow_source"], p["slow_ma_type"], p["slow_period"]):
            continue
        if family == "STOCH" and p["slowK_period"] == 1:
            p["slowK_ma_type"] = "SMA"          # unused: raw fast K (canonical form)
        return p


def _fix(family, p):
    for tk, pk in _ma_param_pairs(family):
        if p[tk] in MIN_PERIOD and p[pk] < MIN_PERIOD[p[tk]]:
            p[pk] = MIN_PERIOD[p[tk]]
    if family == "STOCH" and p["slowK_period"] == 1:
        p["slowK_ma_type"] = "SMA"
    return p


def mutate(family: str, params: dict, rng: np.random.Generator, cfg=None, sigma=0.35, p_cat=0.15) -> dict:
    """Local perturbation for the refinement phase: periods / half-lives / log params multiplied by
    exp(N(0, sigma)) (rounded, clipped to the domain), linear numbers moved by N(0, sigma * range / 4),
    categoricals (and the half_life None <-> number switch) re-drawn with probability p_cat. Domain rules as sample()."""
    cfg = cfg or config()
    dom = cfg["domains"]
    spec = dom["families"][family]
    for _ in range(50):
        p = dict(params)
        for k, v in spec.items():
            if k in FAMILY_META_KEYS:
                continue
            if isinstance(v, str):
                if rng.random() < p_cat:
                    p[k] = str(rng.choice(dom[v]))
                continue
            lo, hi = v
            if k == "half_life" and (p[k] is None or rng.random() < p_cat * float(spec.get("half_life_all_share", 0.0))):
                if p[k] is None:
                    if rng.random() < p_cat:
                        p[k] = int(round(math.exp(rng.uniform(math.log(lo), math.log(hi)))))
                    continue
                p[k] = None
                continue
            cur = float(p[k])
            if k in LOG_PARAMS and lo > 0:
                new = cur * math.exp(rng.normal(0.0, sigma))
            else:
                new = cur + rng.normal(0.0, sigma * (float(hi) - float(lo)) / 4.0)
            if isinstance(lo, int) and isinstance(hi, int):
                p[k] = int(min(max(int(round(new)), lo), hi))
            else:
                p[k] = float(round(min(max(new, float(lo)), float(hi)), 4))
        p = _fix(family, p)
        if family == "MACD" and (p["fast_source"], p["fast_ma_type"], p["fast_period"]) ==                 (p["slow_source"], p["slow_ma_type"], p["slow_period"]):
            continue
        return p
    return dict(params)


def canonical(family: str, params: dict) -> dict:
    return {"family": family, "semantics": SEMANTICS[family], "params": {k: params[k] for k in sorted(params)}}


def key(family: str, params: dict) -> str:
    return hashlib.sha1(json.dumps(canonical(family, params), sort_keys=True).encode()).hexdigest()[:16]


def outputs(family: str, params: dict) -> tuple:
    if family == "VP":
        nb = int(params.get("neighbor_bins", 2))
        return tuple([f"ldr_m{k}" for k in range(nb, 0, -1)] + [f"ldr_p{k}" for k in range(1, nb + 1)]
                     + ["above_below_lr", "share_local", "share_peak"])
    if family == "RP":
        return profiles.ReactionProfile.outputs
    return indicators.FAMILIES[family].outputs


def n_outputs_typical(family: str) -> int:
    return {"VP": 7, "RP": 7}.get(family, len(indicators.FAMILIES[family].outputs) if family in indicators.FAMILIES else 1)


def make(family: str, params: dict):
    if family == "VP":
        return profiles.VolumeProfile(params)
    if family == "RP":
        return profiles.ReactionProfile(params)
    return indicators.make(family, params)


def column_names(family: str, params: dict) -> list[str]:
    k = key(family, params)
    return [f"{family.lower()}_{k}_{o}" for o in outputs(family, params)]


# ------------------------------------------------------------------------------------------------ warm-up
class Warmup:
    """W(tol) per stage from the MA audit. Input classes: 'price' (positive level: the price profile of the audit),
    'signed' / 'nonneg' (oscillators, variance, TR, DM, ADL: the larger of the price and log-return profiles)."""

    def __init__(self, audit: dict | None, tol: float = 1e-6, unmeasured_factor: int = 60):
        self.tol = tol
        self.f = unmeasured_factor
        self.table = {}
        if audit:
            for name, kr in audit["kinds"].items():
                pts = []
                for p, pr in kr["periods"].items():
                    if "price" not in pr:
                        continue
                    w = pr["price"].get(f"W_{tol:g}")
                    wl = pr["log_return"].get(f"W_{tol:g}") if "log_return" in pr else w
                    pts.append((int(p), w, wl))
                self.table[name] = sorted(pts)

    def stage(self, kind: str, p: int, inp: str = "price") -> float:
        kid = ma.KIND_BY_NAME[kind]
        p = int(p)
        lb = ma.first_valid_index_formula(kid, p) + 1
        if kid in ma.FIR_KINDS or kid in (ma.SMA, ma.WMA, ma.LINREG, ma.TRIMA, ma.HMA, ma.GMA, ma.VWMA):
            return float(lb)
        pts = self.table.get(kind)
        if not pts:
            return float(max(lb, self.f * p))
        pts = [(q, (w if inp == "price" else (None if (w is None or wl is None) else max(w, wl)))) for q, w, wl in pts]
        ps = np.array([q for q, _ in pts], float)
        lo = ps[ps <= p].max() if (ps <= p).any() else ps.min()
        hi = ps[ps >= p].min() if (ps >= p).any() else ps.max()
        rat = []
        for q, w in pts:
            if q in (lo, hi):
                if w is None:
                    return math.inf          # did not converge within the audited age
                rat.append(w / q)
        # the larger neighbour ratio (conservative); below the smallest audited period the absolute W of that
        # period is kept (a recursion with a short period is not assumed to forget faster than measured)
        w_abs = max(w for q, w in pts if q == lo) if p < ps.min() else 0.0
        return float(max(lb, max(rat) * p, w_abs))

    def generator(self, family: str, params: dict) -> float:
        p = params
        s = self.stage
        if family == "MA":
            return s(p["ma_type"], p["ma_period"])
        if family == "MACD":
            return max(s(p["fast_ma_type"], p["fast_period"]), s(p["slow_ma_type"], p["slow_period"]))                 + s(p["signal_ma_type"], p["signal_period"], "signed")
        if family == "BB":
            return s(p["ma_type"], p["ma_period"]) + s(p["std_ma_type"], p["std_ma_period"], "nonneg")
        if family == "KC":
            return max(s(p["ma_type"], p["ma_period"]), 1 + s(p["atr_ma_type"], p["atr_period"], "nonneg"))
        if family == "ADX":
            return 1 + max(s(p["ma_type_atr"], p["atr_period"], "nonneg"), s(p["ma_type_posDM"], p["posDM_period"], "nonneg"),
                           s(p["ma_type_negDM"], p["negDM_period"], "nonneg")) + s(p["ma_type_adx"], p["adx_period"], "nonneg") + 1
        if family == "STOCH":
            k = s(p["slowK_ma_type"], p["slowK_period"], "nonneg") if p["slowK_period"] > 1 else 0
            return p["fastK_period"] + k + s(p["slowD_ma_type"], p["slowD_period"], "signed")
        if family == "CHAIKIN":
            return max(s(p["fast_ma_type"], p["fast_period"], "signed"), s(p["slow_ma_type"], p["slow_period"], "signed"),
                       s("SMA", p["slow_period"])) + 1
        if family in ("VP", "RP"):
            return math.inf if p["half_life"] is None else float(p["half_life"]) * math.log2(1.0 / self.tol)
        raise KeyError(family)


def load_warmup(cfg=None) -> Warmup:
    cfg = cfg or config()
    f = data.ROOT / cfg["output"]["root"] / "ma_audit.json"
    audit = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    return Warmup(audit, 1e-6, int(cfg["warmup"]["unmeasured_kind_factor"]))
