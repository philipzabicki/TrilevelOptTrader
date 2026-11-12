"""Preprocessing of the market matrix (docs/student_market_only_contract.md §7): fitted on the unique training
market rows only, the same scheme for every compared model.

    +-inf -> missing; median of the finite values (all missing -> 0); mean / sd after imputation on the same rows;
    sd 0 or non-finite -> scale 1. No clipping, winsorising, bfill or holdout statistic."""
from __future__ import annotations

import hashlib

import numpy as np


def fit(X: np.ndarray, rows: np.ndarray) -> dict:
    Z = X[np.unique(np.asarray(rows, np.int64))]
    with np.errstate(all="ignore"):
        Zf = np.where(np.isfinite(Z), Z, np.nan)
        all_nan = np.all(np.isnan(Zf), axis=0)
        med = np.where(all_nan, 0.0, np.nanmedian(np.where(all_nan[None, :], 0.0, Zf), axis=0))
        Zi = np.where(np.isnan(Zf), med[None, :], Zf)
        mu = Zi.mean(axis=0)
        sd = Zi.std(axis=0)
    const = ~np.isfinite(sd) | (sd == 0)
    sd = np.where(const, 1.0, sd)
    return {"n_rows": int(len(Z)), "median": med, "mean": mu, "scale": sd, "all_missing": all_nan,
            "constant": const, "missing_share": np.isnan(Zf).mean(axis=0)}


def apply(X: np.ndarray, pp: dict) -> np.ndarray:
    Xf = np.where(np.isfinite(X), X, np.nan)
    Xi = np.where(np.isnan(Xf), pp["median"][None, :], Xf)
    return np.ascontiguousarray(((Xi - pp["mean"][None, :]) / pp["scale"][None, :]).astype(np.float32))


def sha(pp: dict) -> str:
    h = hashlib.sha256()
    for k in ("median", "mean", "scale"):
        h.update(np.ascontiguousarray(pp[k], np.float64).tobytes())
    return h.hexdigest()[:16]


def to_json(pp: dict, names) -> dict:
    return {"n_rows": pp["n_rows"], "columns": list(names), "median": pp["median"].tolist(),
            "mean": pp["mean"].tolist(), "scale": pp["scale"].tolist(),
            "all_missing": [n for n, b in zip(names, pp["all_missing"]) if b],
            "constant": [n for n, b in zip(names, pp["constant"]) if b],
            "missing_share": dict(zip(names, map(float, pp["missing_share"]))), "sha": sha(pp)}


def from_json(d: dict) -> dict:
    return {"n_rows": d["n_rows"], "median": np.asarray(d["median"]), "mean": np.asarray(d["mean"]),
            "scale": np.asarray(d["scale"])}
