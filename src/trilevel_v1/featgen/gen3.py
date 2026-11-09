"""Generators of the v3 search (configs/feature_generators.json v3.0, docs/feature_generators_contract.md §4-§5, §9).

  * MA, MACD, BB, KC, ADX, STOCH, CHAIKIN: unchanged indicators (featgen/indicators.py, semantics ind-2.0/ma-2.1);
    the canonical key is the v2 key (same computation, shared feature cache).
  * VP, RP: ONE configuration = the four source horizons short, medium, long, all (5min_up_down_pred
    features/volume_profile_fixed_range.py, features/reaction_profile_fixed_grid.py). Each horizon is the audited
    single-horizon kernel of featgen/profiles.py (vp-2.1 / rp-2.1, bitwise equal to the source per horizon:
    data/results/featgen/profiles_audit.json) with its own accumulated state from the fixed anchor; `all` has decay 1
    (half_life None) and never forgets. The package keeps the source parameter schema:
        VP  shared neighbor_bins (price grid price_min 1, price_max 200 000, eps 1e-6 as the source);
            per horizon step, local_window, sigma_divisor, min_sigma, half_life (all: None, fixed)
            -> 4 x (2 neighbor_bins + 3) columns (28 for neighbor_bins 2)
        RP  shared bin_size, neighbor_bins, wick_power, distance_power, min_reaction_strength;
            per horizon local_window, half_life (all: None, fixed)  -> 4 x 7 = 28 columns
    Column names carry the horizon with the source suffixes (vp_<h>_log_density_ratio_to_current_bin_minus_k, ...).
    A configuration is accepted or skipped as a whole (no best column / horizon).

Parameter spaces for TPE (define-by-run, featgen/tpe3.py): periods / steps / half-lives log-scaled integers, MA kinds
categorical, horizon half-life ranges disjoint and ordered (short < medium < long, `all` fixed) so that the horizon
name keeps its meaning; STOCH slowK_ma_type is a conditional parameter (only when slowK_period > 1). Canonical form:
the minimum period of the kernel domain (HMA >= 4, LINREG / FBA / VIDYA >= 2) is applied after the proposal and the
canonical parameters are what is evaluated and keyed (equal canonical configurations = duplicates, counted apart);
an infeasible proposal (MACD with identical fast and slow branches) is a rejection (TPE trial state FAIL), never a
score.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from . import data, indicators, profiles, registry, state

HORIZONS = ("short", "medium", "long", "all")
VP4_SEMANTICS = f"vp4-3.0({profiles.VP_SEMANTICS})"
RP4_SEMANTICS = f"rp4-3.0({profiles.RP_SEMANTICS})"
SEMANTICS = dict(registry.SEMANTICS, VP=VP4_SEMANTICS, RP=RP4_SEMANTICS)
VP_SUFFIX_FIXED = ("local_above_below_volume_log_ratio", "current_bin_volume_share_of_local_window",
                   "current_bin_volume_share_of_local_peak")
RP_SUFFIX = ("support_below", "resistance_above", "support_above", "resistance_below", "imbalance",
             "support_center_dist", "resistance_center_dist")


def config() -> dict:
    """Current config (v4.0: domains shared with v3, score_v4 / optimizers / measurement / fit_v4)."""
    return json.loads((data.ROOT / "configs/feature_generators.json").read_text(encoding="utf-8"))


def config_v3() -> dict:
    """Frozen v3.0 config (hash c47cf6f94d8bb25c) used by the historical v3 modules search3 / controls3 / report3."""
    return json.loads((data.ROOT / "configs/feature_generators_v3.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ VP / RP packages
class VolumeProfile4:
    """Four independent single-horizon volume profiles (own buffer / scale each), outputs stacked by horizon."""
    family = "VP"

    def __init__(self, params: dict):
        self.params = dict(params)
        nb = int(params["neighbor_bins"])
        self.parts = []
        for h in HORIZONS:
            p1 = {"step": int(params[f"{h}_step"]), "local_window": int(params[f"{h}_local_window"]),
                  "sigma_divisor": float(params[f"{h}_sigma_divisor"]), "min_sigma": float(params[f"{h}_min_sigma"]),
                  "neighbor_bins": nb, "half_life": None if h == "all" else int(params[f"{h}_half_life"])}
            g = profiles.VolumeProfile(p1)
            self.parts.append(g)
            setattr(self, f"buf_{h}", g.buf)          # state arrays exposed for featgen/state.py (same objects)
            setattr(self, f"scale_{h}", g.scale)
        self.outputs = vp_outputs(nb)

    def run(self, cols):
        return np.hstack([g.run(cols) for g in self.parts])

    def state_bytes(self):
        return int(sum(g.state_bytes() for g in self.parts))


class ReactionProfile4:
    family = "RP"

    def __init__(self, params: dict):
        self.params = dict(params)
        shared = {k: params[k] for k in ("bin_size", "neighbor_bins", "wick_power", "distance_power",
                                         "min_reaction_strength")}
        self.parts = []
        for h in HORIZONS:
            p1 = dict(shared, local_window=int(params[f"{h}_local_window"]),
                      half_life=None if h == "all" else int(params[f"{h}_half_life"]))
            g = profiles.ReactionProfile(p1)
            self.parts.append(g)
            setattr(self, f"sup_{h}", g.sup)
            setattr(self, f"res_{h}", g.res)
            setattr(self, f"scale_{h}", g.scale)
        self.outputs = rp_outputs()

    def run(self, cols):
        return np.hstack([g.run(cols) for g in self.parts])

    def state_bytes(self):
        return int(sum(g.state_bytes() for g in self.parts))


def vp_outputs(nb: int) -> tuple:
    out = []
    for h in HORIZONS:
        out += [f"{h}_log_density_ratio_to_current_bin_minus_{k}" for k in range(nb, 0, -1)]
        out += [f"{h}_log_density_ratio_to_current_bin_plus_{k}" for k in range(1, nb + 1)]
        out += [f"{h}_{s}" for s in VP_SUFFIX_FIXED]
    return tuple(out)


def rp_outputs() -> tuple:
    return tuple(f"{h}_{s}" for h in HORIZONS for s in RP_SUFFIX)


def source_default(family: str) -> dict:
    """The source default configuration (compatibility test of the package, not a fitted value)."""
    if family == "VP":
        p = {"neighbor_bins": 2}
        for h, hl in zip(HORIZONS, (1440, 10080, 43200, None)):
            p.update({f"{h}_step": 5, f"{h}_local_window": 2, f"{h}_sigma_divisor": 4.0, f"{h}_min_sigma": 2.5})
            if hl is not None:
                p[f"{h}_half_life"] = hl
        return p
    if family == "RP":
        p = {"bin_size": 5, "neighbor_bins": 3.0, "wick_power": 1.0, "distance_power": 1.0,
             "min_reaction_strength": 0.0}
        for h, hl in zip(HORIZONS, (60, 3600, 20000, None)):
            p[f"{h}_local_window"] = 64
            if hl is not None:
                p[f"{h}_half_life"] = hl
        return p
    raise KeyError(family)


def to_source_config(family: str, params: dict) -> dict:
    """The same configuration in the source schema (normalize_config of the source modules), for compatibility
    tests: VP neighbor_bins + horizons{step, local_window, sigma_divisor, min_sigma, half_life_candles}; RP bin_size,
    neighbor_bins, powers, min_reaction_strength + horizons{local_window, half_life_candles}."""
    hz = {}
    for h in HORIZONS:
        hl = None if h == "all" else int(params[f"{h}_half_life"])
        if family == "VP":
            hz[h] = {"step": int(params[f"{h}_step"]), "local_window": int(params[f"{h}_local_window"]),
                     "sigma_divisor": float(params[f"{h}_sigma_divisor"]), "min_sigma": float(params[f"{h}_min_sigma"]),
                     "half_life_candles": hl}
        else:
            hz[h] = {"local_window": int(params[f"{h}_local_window"]), "half_life_candles": hl}
    if family == "VP":
        return {"neighbor_bins": int(params["neighbor_bins"]), "horizons": hz}
    return {"bin_size": float(params["bin_size"]), "neighbor_bins": float(params["neighbor_bins"]),
            "wick_power": float(params["wick_power"]), "distance_power": float(params["distance_power"]),
            "min_reaction_strength": float(params["min_reaction_strength"]), "horizons": hz}


# ------------------------------------------------------------------------------------------------ generic API
def make(family: str, params: dict):
    if family == "VP":
        return VolumeProfile4(params)
    if family == "RP":
        return ReactionProfile4(params)
    return indicators.make(family, params)


def outputs(family: str, params: dict) -> tuple:
    if family == "VP":
        return vp_outputs(int(params["neighbor_bins"]))
    if family == "RP":
        return rp_outputs()
    return indicators.FAMILIES[family].outputs


def canonical(family: str, params: dict) -> dict:
    return {"family": family, "semantics": SEMANTICS[family], "params": {k: params[k] for k in sorted(params)}}


def key(family: str, params: dict) -> str:
    if family not in ("VP", "RP"):
        return registry.key(family, params)          # identical computation and canonical form as v2
    return hashlib.sha1(json.dumps(canonical(family, params), sort_keys=True).encode()).hexdigest()[:16]


def column_names(family: str, params: dict) -> list[str]:
    k = key(family, params)
    return [f"{family.lower()}_{k}_{o}" for o in outputs(family, params)]


# ------------------------------------------------------------------------------------------------ TPE spaces
def _dom(cfg, family):
    return cfg["domains"]["families"][family]


def suggest(trial, family: str, cfg: dict) -> dict:
    """Raw proposal of one configuration (define-by-run, Optuna trial API: suggest_int / suggest_float /
    suggest_categorical). Integers with log=True for periods / steps / half-lives / bin sizes."""
    dom = cfg["domains"]
    spec = _dom(cfg, family)
    p = {}
    for k, v in spec.items():
        if k.startswith("_"):
            continue
        if isinstance(v, str):                                     # categorical list name
            if family == "STOCH" and k == "slowK_ma_type":
                continue                                           # conditional, below
            p[k] = trial.suggest_categorical(k, list(dom[v]))
        elif isinstance(v, dict):                                  # {"lo", "hi", "log", "type"}
            if v["type"] == "int":
                p[k] = trial.suggest_int(k, int(v["lo"]), int(v["hi"]), log=bool(v.get("log", False)))
            else:
                p[k] = trial.suggest_float(k, float(v["lo"]), float(v["hi"]), log=bool(v.get("log", False)))
        else:
            raise ValueError(f"domain entry {family}.{k} has an unsupported form {v!r}")
    if family == "STOCH" and p["slowK_period"] > 1:
        p["slowK_ma_type"] = trial.suggest_categorical("slowK_ma_type", list(dom[spec["slowK_ma_type"]]))
    return p


def canonicalize(family: str, raw: dict, cfg: dict) -> tuple[dict | None, str | None]:
    """(canonical params, None) or (None, rejection reason). Fixed parameters of the family are added."""
    p = dict(raw)
    fixed = cfg["domains"].get("fixed", {}).get(family, {})
    for k, v in fixed.items():
        p.setdefault(k, v)
    for tk, pk in registry._ma_param_pairs(family):
        if tk in p and p[tk] in registry.MIN_PERIOD and p[pk] < registry.MIN_PERIOD[p[tk]]:
            p[pk] = registry.MIN_PERIOD[p[tk]]
    if family == "STOCH" and p["slowK_period"] == 1:
        p["slowK_ma_type"] = "SMA"                    # unused (raw fast K): one canonical form
    if family == "MACD" and (p["fast_source"], p["fast_ma_type"], p["fast_period"]) == \
            (p["slow_source"], p["slow_ma_type"], p["slow_period"]):
        return None, "MACD fast and slow branches identical (line identically 0)"
    if family in ("VP", "RP"):
        hs = [p[f"{h}_half_life"] for h in HORIZONS[:3]]
        if not (hs[0] < hs[1] < hs[2]):
            return None, f"half-lives not ordered short < medium < long: {hs}"
    return {k: p[k] for k in sorted(p)}, None


def space_description(family: str, cfg: dict) -> dict:
    """Explicit description of the TPE space of a family (report / contract)."""
    dom = cfg["domains"]
    spec = _dom(cfg, family)
    out = {"parameters": {}, "fixed": cfg["domains"].get("fixed", {}).get(family, {}),
           "conditional": {}, "constraints": []}
    for k, v in spec.items():
        if k.startswith("_"):
            continue
        if isinstance(v, str):
            out["parameters"][k] = {"type": "categorical", "choices": len(dom[v]), "set": v}
        else:
            out["parameters"][k] = dict(v)
    if family == "STOCH":
        out["conditional"]["slowK_ma_type"] = "only when slowK_period > 1 (else canonical SMA, unused)"
    if family in registry.MIN_PERIOD or registry._ma_param_pairs(family):
        out["constraints"].append("kernel minimum period after the proposal: HMA >= 4, LINREG / FBA / VIDYA >= 2")
    if family == "MACD":
        out["constraints"].append("fast branch != slow branch (else rejected)")
    if family in ("VP", "RP"):
        out["constraints"].append("half-life ranges disjoint: short < medium < long; all = no decay (fixed)")
    return out


# ------------------------------------------------------------------------------------------------ state
def save_state(gen, family: str, params: dict, path: Path, meta: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = state._arrays(gen)
    head = {"format": "featgen-state-3", "canonical": canonical(family, params), "key": key(family, params),
            "arrays": {k: [list(a.shape), str(a.dtype)] for k, a in arr.items()}, **(meta or {})}
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, __header__=np.frombuffer(json.dumps(head, sort_keys=True).encode(), dtype=np.uint8),
             **{k.replace(".", "__"): a for k, a in arr.items()})
    os.replace(tmp, path)
    return path


def load_state(path: Path, family: str | None = None, params: dict | None = None):
    """Plain npz arrays (no pickle: allow_pickle=False) + JSON header; layout / semantics must match exactly."""
    with np.load(Path(path), allow_pickle=False) as z:
        head = json.loads(bytes(z["__header__"]).decode())
        if head.get("format") != "featgen-state-3":
            raise ValueError(f"unknown state format {head.get('format')!r}")
        can = head["canonical"]
        if family is not None and can != canonical(family, params):
            raise ValueError("state file belongs to another generator spec / semantics version")
        if can["semantics"] != SEMANTICS[can["family"]]:
            raise ValueError(f"state semantics {can['semantics']} != current {SEMANTICS[can['family']]}")
        gen = make(can["family"], can["params"])
        cur = state._arrays(gen)
        if sorted(cur) != sorted(head["arrays"]):
            raise ValueError("state arrays do not match the generator layout")
        for k, a in cur.items():
            s = z[k.replace(".", "__")]
            if s.shape != a.shape or s.dtype != a.dtype:
                raise ValueError(f"state array {k}: {s.shape}/{s.dtype} != {a.shape}/{a.dtype}")
            a[...] = s
    return gen, head


def n_outputs(family: str, params: dict | None = None) -> int:
    if params is not None:
        return len(outputs(family, params))
    return {"VP": 28, "RP": 28}.get(family, len(indicators.FAMILIES[family].outputs))


def warmup_info(family: str, params: dict) -> float | None:
    """Restart-without-state horizon (information only); VP / RP packages contain `all` -> never converges."""
    if family in ("VP", "RP"):
        return None
    w = registry.load_warmup(registry.config()).generator(family, params)
    return None if math.isinf(w) else float(w)
