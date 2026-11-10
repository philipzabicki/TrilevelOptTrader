"""Pareto front (both axes maximised) and the frozen knee rule of configs/simple_students_v1.json `pareto`.

dominance: a dominates b iff x_a >= x_b and y_a >= y_b with at least one strict.
knee: on the front's DISTINCT points, min-max of both axes; endpoints = the max-X point and the max-Y point; knee =
the largest perpendicular distance to the segment joining them (ties: lowest id). No knee when there are fewer than
3 distinct points, an axis has zero range, or the largest distance is below min_distance (min-max units)."""
from __future__ import annotations

import numpy as np


def dominates(xa, ya, xb, yb) -> bool:
    return xa >= xb and ya >= yb and (xa > xb or ya > yb)


def front(ids: list[str], X, Y) -> list[str]:
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    out = []
    for i in range(len(ids)):
        if not any(dominates(X[j], Y[j], X[i], Y[i]) for j in range(len(ids)) if j != i):
            out.append(ids[i])
    return sorted(out, key=lambda a: (X[ids.index(a)], -Y[ids.index(a)], a))


def knee(ids: list[str], X, Y, min_distance: float = 0.05) -> dict:
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    f = front(ids, X, Y)
    res = {"front": f, "knee": None, "status": None, "distances": {}}
    pts = {}
    for a in sorted(f):                                       # distinct points: lowest id represents duplicates
        pts.setdefault((X[ids.index(a)], Y[ids.index(a)]), a)
    rep = sorted(pts.values())
    res["distinct_points"] = len(rep)
    if len(rep) < 3:
        res["status"] = f"no_knee_fewer_than_3_distinct_points ({len(rep)})"
        return res
    x = np.array([X[ids.index(a)] for a in rep])
    y = np.array([Y[ids.index(a)] for a in rep])
    if not (x.max() > x.min()) or not (y.max() > y.min()):
        res["status"] = "no_knee_zero_axis_range"
        return res
    xn, yn = (x - x.min()) / (x.max() - x.min()), (y - y.min()) / (y.max() - y.min())
    ida = np.array(rep)
    a = int(np.lexsort((ida, -yn, -xn))[0])                   # max X (ties: higher Y, lower id)
    b = int(np.lexsort((ida, -xn, -yn))[0])                   # max Y (ties: higher X, lower id)
    p, q = np.array([xn[a], yn[a]]), np.array([xn[b], yn[b]])
    seg = q - p
    ln = float(np.hypot(*seg))
    d = np.zeros(len(rep))
    for i in range(len(rep)):
        if i in (a, b) or ln == 0:
            continue
        v = np.array([xn[i], yn[i]]) - p
        d[i] = abs(seg[0] * v[1] - seg[1] * v[0]) / ln
    res["distances"] = {rep[i]: float(d[i]) for i in range(len(rep))}
    res["endpoints"] = [rep[a], rep[b]]
    i = int(np.lexsort((ida, -d))[0])
    if d[i] < min_distance:
        res["status"] = f"no_clear_knee (max distance {d[i]:.4f} < {min_distance})"
        return res
    res["knee"], res["status"] = rep[i], "knee"
    res["knee_distance"] = float(d[i])
    return res
