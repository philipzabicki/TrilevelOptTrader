"""One imitation-metric module for every method, control and the M5 fitness (contract §11).

Inputs are two side series on the same minute grid (side after the fills at the open of each minute: the Student's
own replay and the reference) and the real minute number of each row. Nothing here reads PnL.

    L_position = mean over the reference classes c present of  #(ref = c and student != c) / #(ref = c)
    events     = transitions of the side between consecutive rows r - 1 -> r (r > r0), type (before, after);
                 a reversal is one transition; nothing is added at the end
    matching   = per type, one-to-one, two pointers (earliest feasible pair), which is a maximum-cardinality
                 matching for a symmetric window on a line; EXACT: same minute, TOL5: |dt| <= 5 real minutes
    F1         = 1 if both sides have no event, 0 if only one side has none
    J          = 0.5 * L_position + 0.5 * (1 - F1_TOL5)"""
from __future__ import annotations

import numpy as np
from numba import njit

CLASSES = ((0, "FLAT"), (1, "LONG"), (-1, "SHORT"))


def events(side: np.ndarray, minutes: np.ndarray, r0: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(minute of each transition, type code (before + 1) * 3 + (after + 1)) for rows r in (r0, n)."""
    s = np.asarray(side, np.int64)[r0:]
    idx = np.flatnonzero(s[1:] != s[:-1]) + 1
    typ = (s[idx - 1] + 1) * 3 + (s[idx] + 1)
    return np.asarray(minutes, np.int64)[r0:][idx], typ.astype(np.int64)


@njit(cache=True)
def _match_sorted(a, b, tol):
    """Two sorted minute lists of one type: (#pairs, signed lags b - a of the pairs)."""
    i, j, m = 0, 0, 0
    lags = np.empty(min(a.shape[0], b.shape[0]), np.int64)
    while i < a.shape[0] and j < b.shape[0]:
        if b[j] < a[i] - tol:
            j += 1
        elif b[j] > a[i] + tol:
            i += 1
        else:
            lags[m] = b[j] - a[i]
            m += 1
            i += 1
            j += 1
    return m, lags[:m]


def match(ref_t, ref_typ, st_t, st_typ, tol: int) -> tuple[int, np.ndarray]:
    """One-to-one matching per transition type. Returns (#matched, signed lags student - reference)."""
    tot, lags = 0, []
    for ty in np.union1d(ref_typ, st_typ):
        a = np.sort(ref_t[ref_typ == ty])
        b = np.sort(st_t[st_typ == ty])
        m, lg = _match_sorted(a, b, int(tol))
        tot += int(m)
        lags.append(lg)
    return tot, (np.concatenate(lags) if lags else np.zeros(0, np.int64))


def prf(m: int, n_ref: int, n_st: int) -> dict:
    if n_ref == 0 and n_st == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if n_ref == 0 or n_st == 0:
        return {"precision": float(m / n_st) if n_st else 0.0, "recall": float(m / n_ref) if n_ref else 0.0,
                "f1": 0.0}
    p, r = m / n_st, m / n_ref
    return {"precision": float(p), "recall": float(r), "f1": float(2 * p * r / (p + r)) if m else 0.0}


def position_error(ref: np.ndarray, st: np.ndarray) -> dict:
    ref = np.asarray(ref, np.int64)
    st = np.asarray(st, np.int64)
    per = {}
    for c, nm in CLASSES:
        msk = ref == c
        n = int(msk.sum())
        if n:
            per[nm] = {"minutes": n, "error": float((st[msk] != c).sum() / n)}
    L = float(np.mean([v["error"] for v in per.values()])) if per else 0.0
    return {"L_position": L, "accuracy": float((ref == st).mean()) if len(ref) else 1.0, "per_class": per}


def imitation(ref_side, st_side, minutes, r0: int = 0, tol: int = 5) -> dict:
    """All metrics of one Student trajectory vs the reference on rows [r0, n)."""
    ref_side = np.asarray(ref_side)
    st_side = np.asarray(st_side)
    if ref_side.shape != st_side.shape or ref_side.shape[0] != len(minutes):
        raise ValueError("side series / minutes of different lengths")
    pe = position_error(ref_side[r0:], st_side[r0:])
    rt, rty = events(ref_side, minutes, r0)
    stt, stty = events(st_side, minutes, r0)
    m0, _ = match(rt, rty, stt, stty, 0)
    m5, lags = match(rt, rty, stt, stty, tol)
    ex, t5 = prf(m0, len(rt), len(stt)), prf(m5, len(rt), len(stt))
    J = 0.5 * pe["L_position"] + 0.5 * (1.0 - t5["f1"])
    return {"J": float(J), "L_position": pe["L_position"], "accuracy": pe["accuracy"], "per_class": pe["per_class"],
            "events_ref": int(len(rt)), "events_student": int(len(stt)),
            "exact": dict(ex, matched=int(m0)), "tol5": dict(t5, matched=int(m5)),
            "missed_tol5": int(len(rt) - m5), "extra_tol5": int(len(stt) - m5),
            "lag_tol5": {"mean": float(lags.mean()) if len(lags) else None,
                         "median": float(np.median(lags)) if len(lags) else None,
                         "mean_abs": float(np.abs(lags).mean()) if len(lags) else None},
            "rows": int(len(ref_side) - r0)}


def better_key(m: dict, idx: int) -> tuple:
    """Order of the M5 candidates: J, then L_position, then fewer extra TOL5 events, then the older index."""
    return (m["J"], m["L_position"], m["extra_tol5"], idx)
