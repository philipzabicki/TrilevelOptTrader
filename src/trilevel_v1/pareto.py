"""Pareto front and the knee rule frozen in configs/oracle_population.json (before any validation result).

front: points not dominated in (X, Y), both maximised (>= in both and > in one dominates).
knee:  front with >= 3 points; normalise X and Y over the front points (min-max, or z-score as a sensitivity);
       knee = point with the largest perpendicular distance to the segment joining the max-X and max-Y endpoints;
       distance < 0.05 (min-max units) -> no clear knee; ties -> lower id. Selection: knee, else max Y on the front."""
from __future__ import annotations

import numpy as np

MIN_KNEE_DISTANCE = 0.05


def front(ids: list[str], X: np.ndarray, Y: np.ndarray) -> list[str]:
    out = []
    for i, a in enumerate(ids):
        dom = any((X[j] >= X[i] and Y[j] >= Y[i]) and (X[j] > X[i] or Y[j] > Y[i]) for j in range(len(ids)) if j != i)
        if not dom:
            out.append(a)
    return sorted(out)


def knee(ids: list[str], X: np.ndarray, Y: np.ndarray, norm: str = "minmax") -> dict:
    f = front(ids, X, Y)
    idx = [ids.index(a) for a in f]
    res = {"front": f, "knee": None, "status": None, "distances": {}}
    if len(f) < 3:
        res["status"] = f"degenerate_front_{len(f)}_points"
        return res
    x, y = X[idx].astype(float), Y[idx].astype(float)
    if norm == "minmax":
        xn = (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.zeros_like(x)
        yn = (y - y.min()) / (y.max() - y.min()) if y.max() > y.min() else np.zeros_like(y)
    else:
        xn = (x - x.mean()) / x.std() if x.std() > 0 else np.zeros_like(x)
        yn = (y - y.mean()) / y.std() if y.std() > 0 else np.zeros_like(y)
    a = int(np.lexsort((np.array(f), -yn, -xn))[0])          # max X endpoint (ties: higher Y, lower id)
    b = int(np.lexsort((np.array(f), -xn, -yn))[0])          # max Y endpoint
    p, q = np.array([xn[a], yn[a]]), np.array([xn[b], yn[b]])
    seg = q - p
    ln = np.hypot(*seg)
    d = np.zeros(len(f))
    for i in range(len(f)):
        if i in (a, b) or ln == 0:
            continue
        v = np.array([xn[i], yn[i]]) - p
        d[i] = abs(seg[0] * v[1] - seg[1] * v[0]) / ln
    res["distances"] = {f[i]: float(d[i]) for i in range(len(f))}
    i = int(np.lexsort((np.array(f), -d))[0])
    # the threshold is defined in min-max units only; the z-score sensitivity reports the farthest point as is
    if norm == "minmax" and d[i] < MIN_KNEE_DISTANCE:
        res["status"] = "no_clear_knee"
        return res
    res["knee"], res["status"] = f[i], "knee"
    return res


def select(ids: list[str], X: np.ndarray, Y: np.ndarray) -> dict:
    k = knee(ids, X, Y)
    if k["knee"] is not None:
        return {**k, "selected": k["knee"], "rule": "knee"}
    f = k["front"]
    yi = {a: Y[ids.index(a)] for a in f}
    sel = sorted(f, key=lambda a: (-yi[a], a))[0]
    return {**k, "selected": sel, "rule": "max_Y_on_front (no knee)"}
