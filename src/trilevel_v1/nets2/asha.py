"""Self-calibrating ASHA / Successive-Halving scheduler and Regularized Evolution proposer for Stage 2 (`nets2`).

Design (user decisions 2026-12-12, docs/STAN_PROJEKTU.md Section 4):
  * Objective "C": prune and rank by mean multi-seed relative validation CE drop `(CE_const - CE_net) / CE_const`;
    SQN replay runs only on promoted finalists (`rung2`, e.g. 3 -> 6 seeds).
  * ZERO thresholds inherited from netsearch v1: every pruning / promotion cutoff is a live quantile computed strictly
    from the current study's own completed trials at that rung (after a configurable `min_completed` calibration floor).
  * Deterministic proposal stream keyed by `(study_seed, trial_number)` so pausing/resuming never alters proposals.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import space as SP

VERSION = "nets2_asha-1.1"


def should_prune_rung(score: float, completed_scores: list[float], eta: float, min_completed: int) -> tuple[bool, float | None]:
    """Self-calibrating ASHA keep/prune check at any rung (higher `score` = better).

    Returns `(pruned, threshold)`. Never prunes until at least `min_completed` finite scores exist at this rung.
    Keeps the top `1 / eta` fraction of trials (inclusive of ties at the quantile boundary).
    """
    if not math.isfinite(score):
        return True, None
    if eta is None or eta <= 1.0:
        return False, None
    vals = sorted(float(v) for v in completed_scores if math.isfinite(v))
    if len(vals) < int(min_completed):
        return False, None
    # Top `1/eta` fraction -> cutoff is the `(1 - 1/eta)` quantile
    q = 1.0 - 1.0 / float(eta)
    thresh = float(np.quantile(vals, q))
    return bool(score < thresh), thresh


def promotion_candidates(trials: list[dict], eta: float, min_completed: int, max_promotions: int | None = None) -> list[dict]:
    """Return completed rung-1 trials eligible for rung-2 (`3 -> 6` seeds + SQN) promotion, best first.

    Strictly uses the study's own rung-1 CE-drop distribution (no external/v1 thresholds).
    """
    r1_done = [t for t in trials if t.get("rung1_ce_drop") is not None and math.isfinite(t["rung1_ce_drop"])]
    if len(r1_done) < int(min_completed):
        return []
    already_r2 = sum(1 for t in trials if t.get("state") in ("RUNG2_RUNNING", "COMPLETE_RUNG2", "FAILED_RUNG2"))
    # Number of slots = ceil(len(r1_done) / eta) capped by max_promotions if given
    slots = max(1, int(math.ceil(len(r1_done) / float(eta))))
    if max_promotions is not None:
        slots = min(slots, int(max_promotions))
    if already_r2 >= slots:
        return []
    # Eligible = completed rung1 cleanly, not yet promoted/running rung2, ranked by rung1_ce_drop descending
    elig = [t for t in r1_done if t.get("state") == "COMPLETE_RUNG1"]
    elig.sort(key=lambda t: (-float(t["rung1_ce_drop"]), int(t["number"])))
    need = slots - already_r2
    return elig[:need]


def best_ce_score(t: dict) -> float | None:
    """Best full 3-fold CE-drop estimate for evolution selection (prefers 6-seed rung-2 score when available).

    Strictly excludes `fold1_ce_drop` / `PRUNED_FOLD1` trials: Fold 1 alone sits on an easier calendar scale
    than the 3-fold average, so mixing 1-fold and 3-fold CE drops caused Fold-1 rejects to beat 3-fold winners.
    """
    for key in ("rung2_ce_drop", "rung1_ce_drop"):
        v = t.get(key)
        if v is not None and math.isfinite(v):
            return float(v)
    return None


def proposal_rng(study_seed: int, trial_number: int) -> np.random.Generator:
    ss = np.random.SeedSequence([int(study_seed), 9521, int(trial_number)])
    return np.random.default_rng(ss)


def propose_next(
    trials: list[dict],
    trial_number: int,
    n_feat: int,
    *,
    study_seed: int,
    n_random_startup: int,
    baselines: list[dict] | None = None,
    population_size: int = 32,
    elite_k: int = 8,
    tournament_k: int = 5,
    explore_p: float = 0.20,
    crossover_p: float = 0.25,
    max_params: int = SP.DEFAULT_MAX_PARAMS,
) -> tuple[dict, str, dict[str, Any]]:
    """Propose the next `(candidate, origin, meta)` deterministically without duplicates."""
    rng = proposal_rng(study_seed, trial_number)
    used = {t["candidate_id"] for t in trials}

    # 1. Canonical reference baselines first (if not already queued)
    if baselines:
        for b in baselines:
            cid = SP.candidate_id(b)
            if cid not in used:
                ok, _, _ = SP.validate_candidate(b, n_feat, max_params=max_params)
                if ok:
                    return {"genome": SP.repair_genome(b["genome"]), "training": dict(b["training"])}, "baseline", {
                        "tag": b.get("tag", cid)
                    }

    # 2. Random startup phase
    n_non_base = sum(1 for t in trials if t.get("origin") != "baseline")
    if n_non_base < int(n_random_startup):
        for _ in range(64):
            cand = SP.sample_candidate(rng, n_feat, max_params=max_params)
            if SP.candidate_id(cand) not in used:
                return cand, "random", {"seed_trial": trial_number}
        raise RuntimeError("could not find unique random candidate")

    # 3. Regularized (Aging) Evolution + random exploration
    scored = [(t, best_ce_score(t)) for t in trials if best_ce_score(t) is not None]
    if len(scored) < max(3, tournament_k) or rng.random() < float(explore_p):
        for _ in range(64):
            cand = SP.sample_candidate(rng, n_feat, max_params=max_params)
            if SP.candidate_id(cand) not in used:
                return cand, "explore", {"seed_trial": trial_number}
        raise RuntimeError("could not find unique exploration candidate")

    # Keep the most recent `population_size` full 3-fold trials PLUS top `elite_k` global 3-fold elites
    # so proven leaders never age out of the parent pool while fresh exploration continues.
    recent = scored[-int(population_size):]
    if int(elite_k) > 0:
        elites = sorted(scored, key=lambda p: (-p[1], int(p[0]["number"])))[:int(elite_k)]
        seen_names = {p[0]["name"] for p in recent}
        pop = [p for p in elites if p[0]["name"] not in seen_names] + recent
    else:
        pop = recent

    def _tournament(exclude_name: str | None = None) -> dict:
        pool = [x for x in pop if x[0]["name"] != exclude_name] or pop
        k = min(int(tournament_k), len(pool))
        idx = rng.choice(len(pool), size=k, replace=False)
        best_pair = max((pool[int(i)] for i in idx), key=lambda p: p[1])
        return best_pair[0]

    for _ in range(48):
        p1 = _tournament()
        if rng.random() < float(crossover_p) and len(pop) >= 2:
            p2 = _tournament(exclude_name=p1["name"])
            cand = SP.crossover_candidates(p1["candidate"], p2["candidate"], rng, n_feat, max_params=max_params)
            origin = "crossover"
            meta = {"parents": [p1["name"], p2["name"]]}
        else:
            cand = SP.mutate_candidate(p1["candidate"], rng, n_feat, max_params=max_params)
            origin = "mutation"
            meta = {"parents": [p1["name"]]}
        if SP.candidate_id(cand) not in used:
            return cand, origin, meta

    # Fallback: fresh random
    for _ in range(64):
        cand = SP.sample_candidate(rng, n_feat, max_params=max_params)
        if SP.candidate_id(cand) not in used:
            return cand, "explore_fallback", {"seed_trial": trial_number}
    raise RuntimeError("failed to generate unique candidate")
