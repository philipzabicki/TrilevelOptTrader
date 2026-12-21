"""Parameter-space diversity selection for Phase-1 generator pools.

Selects `limit` configurations from a family's completed Phase-1 evaluations by
preserving the top-scoring configuration (#1) and greedily choosing subsequent
configurations that maximize `normalized_quality * (min_distance ** alpha)` in the
generator's canonical search space (using the exact linear/log/categorical domain
definitions from the generator configuration).
"""
from __future__ import annotations

import math

import numpy as np


def encode_params(family: str, params: dict, domains: dict) -> tuple[np.ndarray, tuple]:
    """Map one configuration to normalized numeric coordinates in [0, 1] and categorical values."""
    spec = domains[family]
    num: list[float] = []
    cat: list = []
    for k, v in spec.items():
        if k not in params:
            continue
        val = params[k]
        if isinstance(v, str) or val is None:
            cat.append(val)
            continue
        lo, hi = float(v["lo"]), float(v["hi"])
        if hi <= lo:
            num.append(0.0)
            continue
        if v.get("log") and lo > 0.0:
            u = (math.log(max(float(val), lo)) - math.log(lo)) / (math.log(hi) - math.log(lo))
        else:
            u = (float(val) - lo) / (hi - lo)
        num.append(min(max(u, 0.0), 1.0))
    return np.asarray(num, dtype=np.float64), tuple(cat)


def pairwise_distance(family: str, records: list[dict], domains: dict) -> np.ndarray:
    """Normalized RMS distance matrix in [0, 1] across numeric and categorical parameters."""
    n = len(records)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    encs = [encode_params(family, r["params"], domains) for r in records]
    n_num = len(encs[0][0])
    n_cat = len(encs[0][1])
    dim = n_num + n_cat
    if dim == 0:
        return np.zeros((n, n), dtype=np.float64)
    sq = np.zeros((n, n), dtype=np.float64)
    if n_num:
        x = np.vstack([e[0] for e in encs])
        diff = x[:, None, :] - x[None, :, :]
        sq += np.sum(diff * diff, axis=2)
    if n_cat:
        for c in range(n_cat):
            vals = np.array([e[1][c] for e in encs], dtype=object)
            sq += (vals[:, None] != vals[None, :]).astype(np.float64)
    return np.sqrt(sq / float(dim))


def diverse_top(family: str, records: list[dict], domains: dict, limit: int = 8, alpha: float = 1.0) -> list[dict]:
    """Select up to `limit` diverse high-scoring configurations from `records`.

    Always keeps the highest-scoring configuration at slot 0, then greedily adds
    configurations maximizing `q(c) * min_dist(c, chosen) ** alpha` where `q(c)`
    is the non-negative score normalized by the #1 score. Ties break deterministically
    by (-score, key).
    """
    if limit < 1:
        raise ValueError("limit must be positive")
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    # Deduplicate by canonical key keeping deterministic order (-score, key)
    by_key: dict[str, dict] = {}
    for r in records:
        if r.get("score") is None or not math.isfinite(float(r["score"])):
            continue
        k = r["key"]
        if k not in by_key or float(r["score"]) > float(by_key[k]["score"]):
            by_key[k] = r
    ranked = sorted(by_key.values(), key=lambda x: (-float(x["score"]), x["key"]))
    if len(ranked) <= limit:
        return list(ranked)

    dist = pairwise_distance(family, ranked, domains)
    scores = np.array([float(r["score"]) for r in ranked], dtype=np.float64)
    best_score = scores[0]
    if best_score > 0.0:
        quality = np.maximum(0.0, scores) / best_score
    else:
        span = scores[0] - scores[-1]
        quality = (scores - scores[-1]) / span if span > 0.0 else np.ones_like(scores)

    chosen = [0]
    chosen_mask = np.zeros(len(ranked), dtype=bool)
    chosen_mask[0] = True
    min_d = dist[0].copy()

    for _ in range(1, limit):
        objective = quality * np.power(min_d, alpha)
        objective[chosen_mask] = -1.0
        best_val = float(objective.max())
        if best_val > 0.0:
            # Deterministic tie-break: earliest index in `ranked` (highest score, then key)
            idx = int(np.flatnonzero(objective == best_val)[0])
        else:
            # Fallback when no remaining candidate has both positive quality and non-zero distance
            idx = int(np.flatnonzero(~chosen_mask)[0])
        chosen.append(idx)
        chosen_mask[idx] = True
        min_d = np.minimum(min_d, dist[idx])

    return [ranked[i] for i in chosen]


def random_start_top(records: list[dict], limit: int = 8) -> list[dict]:
    """Select up to `limit` top-scoring configurations restricted to the random startup trials."""
    if limit < 1:
        raise ValueError("limit must be positive")
    rand_recs = [r for r in records if r.get("mode") == "shared_start"
                 and r.get("score") is not None and math.isfinite(float(r["score"]))]
    ranked = sorted(rand_recs, key=lambda x: (-float(x["score"]), x["key"]))
    seen_scores: set[float] = set()
    out: list[dict] = []
    for r in ranked:
        sc = float(r["score"])
        if sc not in seen_scores:
            out.append(r)
            seen_scores.add(sc)
            if len(out) == limit:
                break
    return out
