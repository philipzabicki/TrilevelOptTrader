"""Expanding-window folds inside the development range (docs/student_expanding_performance_contract.md §3).

    train_i = [development_start, train_end_i)
    valid_i = [train_end_i, train_end_i + validation)          valid_end_i <= holdout_start
    train_end_i = first_train_end + i * step                    i = 0 .. n - 1
    n = floor((T - initial - validation) / step) + 1            T = holdout_start - development_start

The training start is fixed, its end moves; validation always follows the training. The number of folds is a
RESULT of (initial, validation, step, remainder rule), never an input.

Remainder rule (T - initial - validation - (n - 1) step >= 0 minutes left over):
    "end_anchored"    the last validation ends exactly at the holdout start; the remainder lengthens the first
                      training prefix (first_train_end = holdout - validation - (n - 1) step >= start + initial)
    "start_anchored"  first_train_end = start + initial; the remainder after the last validation is not validated

Overlapping validations (step < validation) are refused unless allow_overlap is set. Durations are whole minutes;
the boundaries are timestamps on the real (contiguous) minute grid, gaps of data are rows of the grid, never
compressed."""
from __future__ import annotations

import datetime as dt

import numpy as np

NS_MIN = 60_000_000_000
REMAINDER_RULES = ("end_anchored", "start_anchored")


def _iso(ns: int) -> str:
    return dt.datetime.fromtimestamp(int(ns) / 1e9, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def minutes_of(d) -> int:
    """'180d' / '30d' / '12h' / '90m' / int minutes -> minutes."""
    if isinstance(d, (int, np.integer)):
        return int(d)
    s = str(d).strip().lower()
    unit = {"d": 1440, "h": 60, "m": 1}[s[-1]]
    return int(round(float(s[:-1]) * unit))


def n_folds(T: int, initial: int, validation: int, step: int) -> int:
    if min(initial, validation, step) <= 0:
        raise ValueError("durations must be positive")
    if T < initial + validation:
        return 0
    return (T - initial - validation) // step + 1


def expanding_folds(start_ns: int, holdout_ns: int, initial, validation, step, remainder: str = "end_anchored",
                    allow_overlap: bool = False) -> list[dict]:
    """Folds of the rule as dicts with ns boundaries, ISO strings and minute counts (nothing is read from data)."""
    if remainder not in REMAINDER_RULES:
        raise ValueError(f"remainder rule {remainder!r}")
    ini, val, stp = minutes_of(initial), minutes_of(validation), minutes_of(step)
    if (holdout_ns - start_ns) % NS_MIN or start_ns % NS_MIN:
        raise ValueError("boundaries not on the minute grid")
    if stp < val and not allow_overlap:
        raise ValueError("step < validation: overlapping validations need allow_overlap")
    T = (holdout_ns - start_ns) // NS_MIN
    n = n_folds(T, ini, val, stp)
    if n < 1:
        raise ValueError(f"no full fold: T {T} min < initial {ini} + validation {val}")
    rest = T - ini - val - (n - 1) * stp
    first = ini + (rest if remainder == "end_anchored" else 0)
    out = []
    for i in range(n):
        te = start_ns + (first + i * stp) * NS_MIN
        ve = te + val * NS_MIN
        if ve > holdout_ns:
            raise AssertionError("validation reaches the holdout")
        out.append({"fold": i, "train": [int(start_ns), int(te)], "valid": [int(te), int(ve)],
                    "train_utc": [_iso(start_ns), _iso(te)], "valid_utc": [_iso(te), _iso(ve)],
                    "train_minutes": int((te - start_ns) // NS_MIN), "valid_minutes": int(val)})
    return out


def check(folds: list[dict], start_ns: int, holdout_ns: int) -> dict:
    """Nested prefixes with a fixed start, validation after training, nothing at / after the holdout."""
    ok_start = all(f["train"][0] == start_ns for f in folds)
    nested = all(a["train"][1] < b["train"][1] for a, b in zip(folds, folds[1:]))
    after = all(f["valid"][0] == f["train"][1] < f["valid"][1] for f in folds)
    before = all(f["valid"][1] <= holdout_ns for f in folds)
    return {"fixed_start": ok_start, "nested_prefixes": nested, "validation_after_train": after,
            "before_holdout": before, "ok": ok_start and nested and after and before}


def summary_rule(initial, validation, step, remainder: str, T: int) -> dict:
    ini, val, stp = minutes_of(initial), minutes_of(validation), minutes_of(step)
    n = n_folds(T, ini, val, stp)
    return {"initial_minutes": ini, "validation_minutes": val, "step_minutes": stp, "remainder_rule": remainder,
            "T_minutes": int(T), "n_folds": int(n),
            "remainder_minutes": int(T - ini - val - (n - 1) * stp) if n else None,
            "formula": "n = floor((T - initial - validation) / step) + 1"}
