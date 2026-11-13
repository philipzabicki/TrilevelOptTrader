"""Soft position targets from raw shift profiles (contract §7–§8).

    w_k(d) = softmax_d(dG_k(d) / tau)        over the SCORED candidates (status OK) of ONE event k; max-subtracted
    F_k(p) = sum of w_k over candidate fills T <= p
    q_t    = (1 - F_k(t + 1)) * onehot(a) + F_k(t + 1) * onehot(b)    for a single non-colliding change a -> b

Row t (features after the close of t) -> position after the possible fill at the open of t + 1. Classes in the
existing order FLAT 0, LONG 1, SHORT 2; -1 and +1 are never averaged into FLAT. Outside every uncertain range the
label is the source side (one-hot). tau has NO default (user decision): every function requires an explicit
positive value. Overlapping clouds of neighbouring events have NO default policy: their rows are PENDING (NaN),
never silently split, shortened, hardened or dropped. An event with a candidate pending on the boundary-funding
semantics has no weights (PENDING) — a semantic block, not an infeasible minute.

Candidates outside the period / on a gap / in an order conflict have no score and therefore no weight (they are
not executable alternatives under the frozen neighbours); this is reported per event, never hidden."""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .shift_profiles import OK, PENDING_FUNDING

EV_READY, EV_PENDING_FUNDING, EV_NO_SCORED = 0, 1, 2
ROW_HARD, ROW_SOFT, ROW_PENDING_COLLISION, ROW_PENDING_FUNDING = 0, 1, 2, 4
CLASS_NAMES = ("FLAT", "LONG", "SHORT")


def _check_tau(tau) -> float:
    if isinstance(tau, bool) or not isinstance(tau, (int, float, np.floating, np.integer)):
        raise TypeError("tau must be an explicit positive number (no default)")
    t = float(tau)
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("tau must be finite and > 0")
    return t


def event_weights(prof: dict, tau) -> tuple[np.ndarray, np.ndarray]:
    """(W [M, B] float64, event status). Rows of PENDING / unscored events are NaN."""
    t = _check_tau(tau)
    st, dG = prof["status"], prof["dG"]
    ok = st == OK
    pend = np.any(st == PENDING_FUNDING, axis=1)
    has = ok.any(axis=1)
    z = np.where(ok, dG / t, -np.inf)
    zmax = np.where(has, np.max(np.where(ok, z, -np.inf), axis=1), 0.0)
    w = np.where(ok, np.exp(z - zmax[:, None]), 0.0)
    s = w.sum(axis=1)
    W = np.where(has[:, None], w / np.where(s > 0, s, 1.0)[:, None], np.nan)
    evs = np.where(pend, EV_PENDING_FUNDING, np.where(has, EV_READY, EV_NO_SCORED)).astype(np.int8)
    W[evs != EV_READY] = np.nan
    return W, evs


def uncertain_ranges(prof: dict) -> tuple[np.ndarray, np.ndarray]:
    """Weight-independent candidate span of every event: (cmin, cmax) over candidates that are scored or pending
    (the only ones that can carry weight). The label positions p in [cmin, cmax - 1] are uncertain."""
    st = prof["status"]
    u = prof["events"]["u"]
    live = (st == OK) | (st == PENDING_FUNDING)
    d = np.arange(prof["d_min"], prof["d_max"] + 1)
    big = np.iinfo(np.int64).max
    dmin = np.where(live, d[None, :], big).min(axis=1)
    dmax = np.where(live, d[None, :], -big).max(axis=1)
    none = ~live.any(axis=1)
    cmin = np.where(none, u, u + dmin).astype(np.int64)
    cmax = np.where(none, u, u + dmax).astype(np.int64)
    return cmin, cmax


def collisions(prof: dict) -> dict:
    """Pairs of neighbouring events whose candidate spans are not strictly ordered (cmin_{k+1} <= cmax_k): their
    clouds overlap or can land on the same open. Groups = maximal chains of colliding neighbours."""
    cmin, cmax = uncertain_ranges(prof)
    M = len(cmin)
    pair = (cmin[1:] <= cmax[:-1]) if M > 1 else np.zeros(0, bool)
    inv = np.zeros(M, bool)
    if M > 1:
        inv[:-1] |= pair
        inv[1:] |= pair
    # group id: a new group starts at an event that does not collide with its predecessor
    start = np.r_[True, ~pair] if M else np.zeros(0, bool)
    gid = np.cumsum(start) - 1
    gsize = np.bincount(gid, minlength=int(gid.max()) + 1 if M else 0) if M else np.zeros(0, np.int64)
    sizes = gsize[gid[inv]] if inv.any() else np.zeros(0, np.int64)
    return {"cmin": cmin, "cmax": cmax, "pair": pair, "involved": inv, "group": gid, "group_size": gsize,
            "n_events": int(M), "n_pairs": int(pair.sum()), "n_involved": int(inv.sum()),
            "share_involved": float(inv.mean()) if M else 0.0,
            "n_groups_colliding": int((gsize >= 2).sum()) if M else 0,
            "max_group": int(gsize.max()) if M else 0,
            "median_group_of_involved": float(np.median(sizes)) if len(sizes) else 0.0}


@njit(cache=True)
def _labels(L, side_cls, u, a_cls, b_cls, cmin, cmax, W, dmin, evstate, q, rs):
    """q [L, 3], rs [L]: rows t in [0, L) -> position after the open of t + 1. evstate: 0 ready, 1 pending funding,
    2 pending collision, 3 pending both, 4 no scored candidate (hard source label kept)."""
    for t in range(L):
        cl = side_cls[t + 1]
        for c in range(3):
            q[t, c] = 0.0
        q[t, cl] = 1.0
        rs[t] = 0
    M = u.shape[0]
    B = W.shape[1]
    for k in range(M):
        if cmax[k] <= cmin[k] or evstate[k] == 4:
            continue
        pa = a_cls[k]                   # side before the event
        pb = b_cls[k]                   # side after the event
        for p in range(cmin[k], cmax[k]):
            t = p - 1
            if t < 0 or t >= L:
                continue
            if evstate[k] != 0:
                for c in range(3):
                    q[t, c] = np.nan
                if evstate[k] & 2:
                    rs[t] |= 2
                if evstate[k] & 1:
                    rs[t] |= 4
                continue
            F = 0.0
            for b in range(B):
                if u[k] + dmin + b <= p:
                    w = W[k, b]
                    if w == w:
                        F += w
            if F > 1.0:
                F = 1.0
            for c in range(3):
                q[t, c] = 0.0
            q[t, pa] += 1.0 - F
            q[t, pb] += F
            rs[t] = 1


def side_class(side) -> np.ndarray:
    s = np.asarray(side)
    return np.where(s > 0, 1, np.where(s < 0, 2, 0)).astype(np.int8)


def soft_position_labels(prof: dict, side_after: np.ndarray, L: int, tau, collision_policy=None) -> dict:
    """Soft targets for label rows t in [0, L). collision_policy: no policy is implemented yet (user decision);
    None -> colliding rows are PENDING (NaN). Any other value is refused."""
    if collision_policy is not None:
        raise NotImplementedError("no collision policy is approved (contract §8 / decision 2)")
    W, evs = event_weights(prof, tau)
    col = collisions(prof)
    state = np.zeros(len(evs), np.int8)
    state[evs == EV_PENDING_FUNDING] |= 1
    state[col["involved"]] |= 2
    state[(evs == EV_NO_SCORED) & ~col["involved"]] = 4
    q = np.empty((L, 3))
    rs = np.zeros(L, np.int8)
    ev = prof["events"]
    sc = side_class(side_after)
    _labels(int(L), sc, ev["u"], side_class(ev["from_side"]), side_class(ev["to_side"]), col["cmin"], col["cmax"], np.ascontiguousarray(W),
            int(prof["d_min"]), state, q, rs)
    return {"q": q, "row_status": rs, "event_weights": W, "event_status": evs, "event_state": state,
            "collisions": col}


def check_targets(q: np.ndarray, defined: np.ndarray | None = None, atol: float = 1e-9) -> dict:
    """Shape (N, 3), finite non-negative probabilities summing to 1 on the defined rows."""
    if q.ndim != 2 or q.shape[1] != 3:
        raise ValueError("targets must be (N, 3) in the order FLAT, LONG, SHORT")
    d = np.all(np.isfinite(q), axis=1) if defined is None else defined
    x = q[d]
    out = {"rows": int(q.shape[0]), "defined": int(d.sum()), "min": float(x.min()) if len(x) else None,
           "max_abs_mass_err": float(np.abs(x.sum(axis=1) - 1).max()) if len(x) else 0.0}
    out["ok"] = bool(np.all(np.isfinite(x)) and (len(x) == 0 or (x.min() >= -atol and out["max_abs_mass_err"] <= atol)))
    return out
