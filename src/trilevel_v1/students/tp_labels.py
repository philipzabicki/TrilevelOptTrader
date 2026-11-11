"""Labels, masks and weights of the target pilot from the existing mtm_v2 reference (contract §4, §6-§9).

Rows are decision rows t of the calibration grid (information after the close of t, fill at the open of t + 1).
The reference state at row t is oracle_action_targets.reference_states (fills at opens <= t done):

    p*_t           = reference side at row t + 1 (after its decision at t is filled) - a label, never a feature
    change rows    = rows whose reference action is not KEEP (the change is filled at t + 1)
    next event     = first change row t' >= t; d_t = minute(t') - minute(t) in real minutes

Every function is pure (arrays in, arrays out) and is tested on tiny fixtures."""
from __future__ import annotations

import numpy as np

CLS_SIDE = np.array([0, 1, -1], np.int8)          # position class -> side (FLAT, LONG, SHORT; also the tie order)
TIME_CLASSES = ("NOW", "SOON5", "SOON15", "SOON60", "NONE60")
KEEP = 0


def side_to_class(side: np.ndarray) -> np.ndarray:
    s = np.asarray(side, np.int64)
    out = np.where(s == 0, 0, np.where(s > 0, 1, 2)).astype(np.int8)
    return out


def norm_mean1(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, np.float64)
    m = w[w > 0].mean() if (w > 0).any() else 1.0
    return w / m if len(w) else w


# ------------------------------------------------------------------------------------------------ M1 position
def position_labels(ref_side: np.ndarray, warm: int, L: int) -> dict:
    """Rows t in [warm, L - 1] (t + 1 <= L), class of p*_t = ref_side[t + 1], segment weights 1 / n_j (mean 1)."""
    rows = np.arange(warm, L, dtype=np.int64)
    p = np.asarray(ref_side, np.int64)[rows + 1]
    y = side_to_class(p)
    w, seg = segment_weights(y)
    return {"rows": rows, "y": y, "side": p.astype(np.int8), "w": w, "segment": seg,
            "segments": int(seg.max() + 1) if len(seg) else 0}


def segment_weights(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maximal runs of a constant label: every run has the same total mass (raw 1 / n_j), then mean 1."""
    y = np.asarray(y)
    if not len(y):
        return np.zeros(0), np.zeros(0, np.int64)
    brk = np.r_[True, y[1:] != y[:-1]]
    seg = np.cumsum(brk) - 1
    cnt = np.bincount(seg)
    return norm_mean1(1.0 / cnt[seg]), seg.astype(np.int64)


# ------------------------------------------------------------------------------------------------ M2 action rank
def action_groups(ref_action: np.ndarray) -> np.ndarray:
    """Group id per row: every change row its own group, every maximal KEEP block between real changes one group
    (ids of the two kinds never collide)."""
    ra = np.asarray(ref_action)
    n = len(ra)
    chg = ra != KEEP
    before = np.cumsum(chg) - chg
    return np.where(chg, n + np.arange(n), before).astype(np.int64)


def action_labels(ref_action: np.ndarray, legal: np.ndarray, decision: np.ndarray, warm: int, L: int) -> dict:
    """Training rows of M2: decision rows t in [warm, L - 1] with >= 2 legal actions. Target a*_t = reference
    action; group weights 1 / (used rows of the group), mean 1 over the used rows."""
    n = len(ref_action)
    t = np.arange(n)
    nleg = np.asarray(legal, bool).sum(axis=1)
    use = np.asarray(decision, bool) & (t >= warm) & (t <= L - 1) & (nleg >= 2)
    rows = np.flatnonzero(use)
    gid = action_groups(ref_action)[rows]
    _, inv, cnt = np.unique(gid, return_inverse=True, return_counts=True)
    w = norm_mean1(1.0 / cnt[inv])
    a = np.asarray(ref_action, np.int64)[rows]
    if not np.asarray(legal, bool)[rows, a].all():
        raise ValueError("a reference action of a training row is not legal")
    return {"rows": rows, "a": a.astype(np.int8), "w": w, "groups": int(len(cnt)),
            "change_rows": int((a != KEEP).sum()), "single_legal_excluded": int(
                (np.asarray(decision, bool) & (t >= warm) & (t <= L - 1) & (nleg < 2)).sum())}


# ------------------------------------------------------------------------------------------------ M3 next event
def next_event(ref_action: np.ndarray, ref_side: np.ndarray, minutes: np.ndarray, warm: int, L: int,
               horizon: int = 60) -> dict:
    """Time class and next-event side of every row t in [warm, L - 1] whose next `horizon` minutes lie in the
    calibration decisions (minute(t) + horizon <= minute(L - 1)). Censoring at the data end is not an event."""
    ra = np.asarray(ref_action)
    mins = np.asarray(minutes, np.int64)
    chg = np.flatnonzero(ra[:L] != KEEP)                      # change decisions with a fill <= L
    rows = np.arange(warm, L, dtype=np.int64)
    rows = rows[mins[rows] + horizon <= mins[L - 1]]
    k = np.searchsorted(chg, rows, side="left")
    has = k < len(chg)
    tn = np.where(has, chg[np.minimum(k, max(len(chg) - 1, 0))] if len(chg) else 0, -1)
    d = np.where(has, mins[np.maximum(tn, 0)] - mins[rows], np.iinfo(np.int64).max)
    cls = np.full(len(rows), 4, np.int8)
    cls[d <= 60] = 3
    cls[d <= 15] = 2
    cls[d <= 5] = 1
    cls[d == 0] = 0
    # time weights: inverse count of the classes present, mean 1
    cnt = np.bincount(cls, minlength=5)
    wt = norm_mean1(1.0 / cnt[cls])
    near = has & (d <= horizon)
    srows = rows[near]
    ev = tn[near]
    sside = np.asarray(ref_side, np.int64)[ev + 1]
    _, inv, ecnt = np.unique(ev, return_inverse=True, return_counts=True)
    ws = norm_mean1(1.0 / ecnt[inv]) if len(ev) else np.zeros(0)
    return {"rows": rows, "time_cls": cls, "d": np.where(has, d, -1), "w_time": wt,
            "class_counts": {TIME_CLASSES[i]: int(cnt[i]) for i in range(5)},
            "side_rows": srows, "side_y": side_to_class(sside), "w_side": ws, "side_event": ev,
            "events_in_side_rows": int(len(ecnt))}


# ------------------------------------------------------------------------------------------------ M4 sample + query
def m4_sample(change_rows: np.ndarray, warm: int, L: int, cfg: dict) -> dict:
    """Frozen plan of the delay-cost states (before any query; never by D): 8 equal spans of the eligible rows,
    per span up to `event_quota_per_bin` rows from {change row + offset} (seeded permutation), the rest evenly over
    time from the other eligible rows of the span."""
    hmax = max(cfg["horizons"])
    e0, e1 = int(warm), int(L - 1 - hmax)                       # t + 1 + hmax <= L
    if e1 < e0:
        return {"rows": np.zeros(0, np.int64), "bin": np.zeros(0, np.int8), "group": np.zeros(0, np.int8),
                "edges": [], "eligible": [e0, e1]}
    nb = int(cfg["bins"])
    span = e1 - e0 + 1
    edges = [e0 + span * k // nb for k in range(nb + 1)]
    cand = np.unique(np.concatenate([np.asarray(change_rows, np.int64) + int(o) for o in cfg["event_offsets"]]))
    cand = cand[(cand >= e0) & (cand <= e1)]
    rng = np.random.default_rng(int(cfg["seed"]))
    rows, bins, grp = [], [], []
    for b in range(nb):
        lo, hi = edges[b], edges[b + 1]
        cb = cand[(cand >= lo) & (cand < hi)]
        perm = rng.permutation(len(cb))
        take = np.sort(cb[perm[:min(int(cfg["event_quota_per_bin"]), len(cb))]])
        rest_n = int(cfg["per_bin"]) - len(take)
        allb = np.arange(lo, hi, dtype=np.int64)
        rest = np.setdiff1d(allb, take, assume_unique=True)
        k = min(rest_n, len(rest))
        fill = rest[np.floor((np.arange(k) + 0.5) * len(rest) / k).astype(np.int64)] if k > 0 else np.zeros(0, np.int64)
        r = np.r_[take, fill]
        g = np.r_[np.zeros(len(take), np.int8), np.ones(len(fill), np.int8)]
        o = np.argsort(r, kind="stable")
        rows.append(r[o])
        grp.append(g[o])
        bins.append(np.full(len(r), b, np.int8))
    rows = np.concatenate(rows)
    if len(np.unique(rows)) != len(rows):
        raise RuntimeError("duplicate rows in the M4 plan")
    return {"rows": rows, "bin": np.concatenate(bins), "group": np.concatenate(grp), "edges": edges,
            "eligible": [e0, e1], "event_candidates": int(len(cand))}


def keep_query(st: dict, K: int | None, t: int, d: int) -> dict:
    """KEEP for d minutes from the reference state at row t (no order at the fills t + 1 .. t + d), then the
    optimum: oracle_bnb query with t0 = t + 1 + d, the same cash / q / entry / remaining K (d = 1: the KEEP
    query of oracle_action_targets._query_of)."""
    side = int(st["side"][t])
    left = 0 if K is None else int(K - st["used"][t])
    t0 = int(t) + 1 + int(d)
    if side == 0:
        return dict(kind=0, s0=0, j0=0, q0=0.0, cb0=float(st["cash"][t]), r0=left, t0=t0)
    return dict(kind=2, s0=1 if side < 0 else 0, j0=int(st["entry"][t]), q0=float(st["q"][t]),
                cb0=float(st["cash"][t]), r0=left, t0=t0)


def reference_free(ref_action: np.ndarray, t: int, d: int) -> bool:
    """True if the reference places no order in the decisions t .. t + d - 1 (its own path satisfies the forced
    KEEP, so the constrained optimum equals G* exactly)."""
    return bool((np.asarray(ref_action)[t:t + d] == KEEP).all())
