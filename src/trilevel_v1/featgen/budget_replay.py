"""Allocation experiments on fixed prefixes. No production defaults or sampler calls."""
import numpy as np


def apportion(total, weights):
    """Hamilton allocation, breaking equal remainders in input order."""
    w = np.asarray(weights, dtype=np.int64)
    if total < 0 or w.ndim != 1 or (w <= 0).any() or not len(w):
        raise ValueError("invalid allocation")
    counts, rest = np.divmod(w * total, w.sum())
    counts[np.argsort(-rest, kind="stable")[:total - counts.sum()]] += 1
    return counts.tolist()


def _quality(history, batch, top, progress):
    x = np.asarray(history, dtype=float)
    if not np.all(np.isfinite(x)):
        raise ValueError("missing score")
    best = np.sort(x)[-top:].mean()
    if progress:
        best -= np.sort(x[:-2*batch])[-top:].mean()
    return best


def next_batches(observed, total, pilot, batch, top):
    """Return additional evaluations for one wave, using only completed family histories."""
    counts = [len(h) for h in observed]
    left = total - sum(counts)
    n = len(counts)
    if not n or batch < 1 or top < 1 or pilot < top + 2 * batch or min(counts) < pilot or left < 0:
        raise ValueError("invalid pilot or remaining budget")
    gains = [_quality(h, batch, top, True) for h in observed]
    order = sorted(range(n), key=lambda j: (-gains[j], counts[j]))
    grants = [0] * n
    for j in order[:(n+1)//2]:
        grants[j] = min(batch, left)
        left -= grants[j]
    return grants


def allocate(policy, total, caps, histories, pilot, batch, top):
    """Replay allocations using only scores available at each decision point."""
    n = len(caps)
    if not n or len(histories) != n or batch < 1 or top < 1 or pilot < top + 2 * batch:
        raise ValueError("invalid pilot")
    if policy == "time":
        return apportion(total, caps)
    if policy == "equal":
        return apportion(total, [1]*n)
    if policy not in ("level", "progress", "rolling") or total < n * pilot:
        raise ValueError("invalid policy or total")

    if any(len(h) < pilot for h in histories):
        raise ValueError("missing pilot")
    if policy == "rolling":
        counts = [pilot] * n
        while sum(counts) < total:
            observed = [h[:c] for h, c in zip(histories, counts, strict=True)]
            grants = next_batches(observed, total, pilot, batch, top)
            counts = [c + g for c, g in zip(counts, grants, strict=True)]
            if any(c > len(h) for h, c in zip(histories, counts, strict=True)):
                raise ValueError("missing history")
        return counts

    # Twice the midrank gives tied improvements the same weight.
    scores = np.array([_quality(h[:pilot], batch, top, policy == "progress") for h in histories])
    ordered = np.sort(scores)
    weights = 1 + np.searchsorted(ordered, scores) + np.searchsorted(ordered, scores, side="right")
    blocks, extra = divmod(total - n*pilot, batch)
    counts = pilot + batch * np.array(apportion(blocks, weights))
    if extra:
        counts[scores.argmax()] += extra
    return counts.tolist()


def distinct_top(records, limit):
    if limit < 1:
        raise ValueError("expected positive limit")
    ranked = sorted(records, key=lambda x: -x["score"])
    seen, keys = set(), []
    for r in ranked:
        if r["score"] not in seen:
            keys.append(r["key"])
            seen.add(r["score"])
            if len(keys) == limit:
                break
    return keys
