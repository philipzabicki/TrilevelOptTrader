"""Market adapter of the rule-witness trial (`rwg-adapter-1.0`), versioned separately from the formula (rwg.py).

The prototype worked on complete, comparably scaled synthetic arrays. The adapter turns raw market columns (NaN =
missing) into such arrays; every parameter comes from the DISCOVERY part of the fold's train (the earliest half) and
is frozen before the estimation part and the validation block are touched. The same rule is used for a column
whether it sits in X or in Z:

  continuous   (x - median) / IQR of the finite discovery values; IQR == 0 -> population standard deviation;
               still 0 -> 1. Non-finite -> 0 after centring.
  indicator    one 0 / 1 column `name#miss` when the discovery part has both missing and finite values.
  empty        no finite discovery value: the column is dropped (no value, no indicator), also later.
  new missing  a missing value in a column without an indicator (estimation part, validation, shifted Z) is coded 0
               (the discovery median) and counted; nothing is refitted and no row is dropped.
  categorical  listed by name (day_of_week): one 0 / 1 column `name#=level` per level seen in the discovery part,
               unscaled; an unseen level / missing value gives zeros in every level column.
  constant     an encoded column without two distinct discovery values is dropped (no rule can be found on it, and
               a constant Z column times X would be a pure function of X).

A block with no remaining column (empty, or without any discovery variation, indicators included) is scored 0."""
from __future__ import annotations

import numpy as np

VERSION = "rwg-adapter-1.0"


def center_scale(v: np.ndarray) -> tuple[float, float, int]:
    """(median, scale, zero-IQR flag) of finite values: IQR, else population standard deviation, else 1."""
    m = float(np.median(v))
    q1, q3 = np.quantile(v, [0.25, 0.75])
    s = float(q3 - q1)
    if s > 0:
        return m, s, 0
    s = float(np.std(v))
    return m, (s if s > 0 else 1.0), 1


class Adapter:
    def __init__(self, Ra: np.ndarray, names: list[str], categorical=("day_of_week",)):
        Ra = np.asarray(Ra, np.float64)
        self.spec = []
        self.names: list[str] = []
        self.stats = {"raw": int(Ra.shape[1]), "empty_train": 0, "constant_dropped": 0, "indicators": 0,
                      "zero_iqr": 0}
        for j, nm in enumerate(names):
            x = Ra[:, j]
            fin = np.isfinite(x)
            if nm in categorical:
                for lv in np.unique(x[fin]):
                    e = (x == lv)
                    if e.any() and not e.all():
                        self.spec.append(("level", j, float(lv), 1.0))
                        self.names.append(f"{nm}#={lv:g}")
                    else:
                        self.stats["constant_dropped"] += 1
                continue
            if not fin.any():
                self.stats["empty_train"] += 1
                continue
            m, s, zero = center_scale(x[fin])
            self.stats["zero_iqr"] += zero
            e = np.where(fin, (x - m) / s, 0.0)
            if e.min() < e.max():
                self.spec.append(("value", j, m, s))
                self.names.append(nm)
            else:
                self.stats["constant_dropped"] += 1
            if not fin.all():
                self.spec.append(("miss", j, 0.0, 1.0))
                self.names.append(f"{nm}#miss")
                self.stats["indicators"] += 1
        self.k = len(self.spec)
        self._ind = {j for kind, j, _, _ in self.spec if kind == "miss"}
        self._val = sorted({j for kind, j, _, _ in self.spec if kind == "value"})

    def transform(self, R: np.ndarray) -> np.ndarray:
        R = np.asarray(R, np.float64)
        out = np.empty((R.shape[0], self.k))
        for c, (kind, j, m, s) in enumerate(self.spec):
            x = R[:, j]
            if kind == "value":
                out[:, c] = np.where(np.isfinite(x), (x - m) / s, 0.0)
            elif kind == "miss":
                out[:, c] = ~np.isfinite(x)
            else:
                out[:, c] = (x == m)
        return out

    def new_missing(self, R: np.ndarray) -> int:
        """Missing values coded as the discovery median in kept value columns that have no indicator."""
        cols = [j for j in self._val if j not in self._ind]
        return int((~np.isfinite(np.asarray(R)[:, cols])).sum()) if cols else 0

    def param(self, j: int):
        """(median, scale) of the kept value column of raw column j (None when dropped)."""
        for kind, jj, m, s in self.spec:
            if kind == "value" and jj == j:
                return m, s
        return None
