"""Engine of the trial "v5 with the correction learned on forecasts of earlier minutes" (instruction
TRILEVELOPTTRADER_V5_PROGNOZY_Z_WCZESNIEJSZYCH_MINUT.md; config configs/v5_prefix_forecast_v1.json;
docs/v5_prefix_forecast_contract.md).

Three paths of the v5 metric on one fold sample (8192 train / 2048 validation minutes), all with the unchanged
metric5 / gbdt5 arithmetic and parameters:

  full     F0 fitted once on all 8192 train minutes, both corrections learn on F0's forecasts of the same 8192
           minutes (= the existing v5, mch.V5Fold; reproduced bitwise)
  ctl6144  the same full F0 and the same forecasts, both corrections learn only on T1..T3 (6144 minutes)
  prefix   F0 fitted on T0 forecasts T1, F0 fitted on T0+T1 forecasts T2, F0 fitted on T0+T1+T2 forecasts T3
           (every prefix model fits everything on its prefix: 64-bin edges, initial class logits, trees); both
           corrections learn on these forecasts of T1..T3

T0..T3 = the sorted 8192 train indices cut into four consecutive groups of 2048. The validation forecast of the base
model is identical in all three paths (the full 8192-minute F0); each path applies its own corrections to it. Inside
a path both corrections get identical rows, base forecasts, weights and soft target; the 32-bin correction edges
(X and Z) come from the path's own correction rows. Nothing here selects or accepts a feature."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import gbdt5, mch, metric5

VERSION = "v5-prefix-forecast-1.0"
PATHS = ("full", "ctl6144", "prefix")
N_GROUPS = 4


def groups(train: np.ndarray, k: int = N_GROUPS) -> list:
    """Sorted train indices cut into k consecutive groups of equal size (time order = minute order)."""
    s = np.sort(np.asarray(train, np.int64))
    if s.size % k or np.any(np.diff(s) <= 0):
        raise ValueError(f"{s.size} train rows are not divisible into {k} equal groups / not unique")
    return np.split(s, k)


def f0_fit_rows(X: np.ndarray, rows: np.ndarray, q: np.ndarray, ref: dict) -> dict:
    """F0 on `rows` exactly as metric5.Stage does it (edges, codes, initial logits, trees all from these rows)."""
    nbr = int(ref["bins"])
    kx = X.shape[1]
    KT = np.empty((rows.size, kx), np.uint8)
    edges = []
    for j in range(kx):
        xt = np.ascontiguousarray(X[rows, j])
        e = gbdt5.column_edges(xt, nbr)
        gbdt5.codes(xt, e, nbr, KT, j)
        edges.append(e)
    qtr = np.ascontiguousarray(q[rows])
    init = gbdt5.init_logits(qtr, float(ref["init_pseudocount"]))
    mdl = gbdt5.f0_fit(np.ascontiguousarray(KT.T), qtr, init, ref)
    mdl["edges"] = edges
    return mdl


def f0_predict_rows(mdl: dict, X: np.ndarray, rows: np.ndarray, ref: dict) -> np.ndarray:
    nbr = int(ref["bins"])
    K = np.empty((rows.size, X.shape[1]), np.uint8)
    for j, e in enumerate(mdl["edges"]):
        gbdt5.codes(np.ascontiguousarray(X[rows, j]), e, nbr, K, j)
    return gbdt5.f0_predict(mdl, np.ascontiguousarray(K.T))


def mean_ce(F: np.ndarray, q: np.ndarray) -> float:
    return float(gbdt5.ce_sum(np.ascontiguousarray(F), np.ascontiguousarray(q))) / F.shape[0]


def _hb(a) -> str:
    return mch._hb(np.ascontiguousarray(a))


class BaseFold:
    """Base model (F0) forecasts of one fold for one training target: the full fit (train order as stored, = the
    existing v5) and the three prefix fits. Cached on disk under a key of teacher signature, BASE+ hash, training
    target, train / validation indices, split rule and versions."""

    def __init__(self, X: np.ndarray, x_hashes: list, q_train: np.ndarray, fold: dict, ref: dict, target_id: str,
                 teacher_key: str, cache_dir: Path | None = None):
        t0 = time.perf_counter()
        tr = np.asarray(fold["train"], np.int64)
        ve = np.asarray(fold["val"], np.int64)
        self.fold = int(fold["fold"])
        self.tr, self.ve = tr, ve
        self.G = groups(tr)
        pos = np.argsort(tr, kind="stable")
        self.key = metric5.sha({"v": VERSION, "teacher": teacher_key, "bp": metric5.sha(list(x_hashes)),
                                "target": target_id, "q_train": metric5.col_hash(q_train[tr]), "train": _hb(tr),
                                "val": _hb(ve), "split": f"sorted-{N_GROUPS}-equal-prefix", "ref": ref,
                                "gbdt": gbdt5.GBDT5_VERSION, "metric": metric5.METRIC5_VERSION})
        path = Path(cache_dir) / f"base_{self.key}.npz" if cache_dir else None
        self.cached = bool(path is not None and path.exists())
        if self.cached:
            with np.load(path, allow_pickle=False) as z:
                d = {k: z[k] for k in z.files}
            self.F0_tr, self.F0_v = d["F0_tr"], d["F0_v"]
            self.P = [d[f"P{g}"] for g in (1, 2, 3)]
            self.diag = json.loads(str(d["diag"]))
        else:
            tf = time.perf_counter()
            full = f0_fit_rows(X, tr, q_train, ref)
            self.F0_tr = full["F_train"]
            self.F0_v = f0_predict_rows(full, X, ve, ref)
            Fs = self.F0_tr[pos]                                     # full in-sample forecasts in sorted order
            off = np.cumsum([0] + [x.size for x in self.G])
            diag = {"full": {"splits": int((full["T_col"] >= 0).sum()),
                             "ce_train": mean_ce(self.F0_tr, q_train[tr]),
                             "ce_groups_in_sample": [mean_ce(Fs[off[g]:off[g + 1]], q_train[self.G[g]])
                                                     for g in range(N_GROUPS)]},
                    "prefix": []}
            diag["full_fit_s"] = time.perf_counter() - tf
            tp = time.perf_counter()
            self.P = []
            for g in (1, 2, 3):
                pre = np.concatenate(self.G[:g])
                tgt = self.G[g]
                if not pre.max() < tgt.min():
                    raise RuntimeError("a prefix row is not earlier than every predicted row")
                mdl = f0_fit_rows(X, pre, q_train, ref)
                P = f0_predict_rows(mdl, X, tgt, ref)
                self.P.append(P)
                diag["prefix"].append({"group": g, "fit_rows": int(pre.size), "last_fit_row": int(pre.max()),
                                       "first_predicted_row": int(tgt.min()),
                                       "splits": int((mdl["T_col"] >= 0).sum()),
                                       "trees_with_split": int((mdl["T_col"] >= 0).any(axis=1).sum()),
                                       "ce_fit_in_sample": mean_ce(mdl["F_train"], q_train[pre]),
                                       "ce_predicted": mean_ce(P, q_train[tgt]),
                                       "ce_predicted_by_full_in_sample": diag["full"]["ce_groups_in_sample"][g],
                                       "pred_spread": [float(P[:, 0].std()), float(P[:, 1].std())]})
            diag["prefix_fit_s"] = time.perf_counter() - tp
            self.diag = diag
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + ".tmp.npz")
                np.savez(tmp, F0_tr=self.F0_tr, F0_v=self.F0_v, P1=self.P[0], P2=self.P[1], P3=self.P[2],
                         diag=np.array(json.dumps(diag)))
                os.replace(tmp, path)
        self.Fs = self.F0_tr[pos]
        self.rows6144 = np.concatenate(self.G[1:])
        self.v_hash = _hb(self.F0_v)
        self.prep_s = time.perf_counter() - t0

    def path_inputs(self, path: str) -> tuple:
        """(correction rows, base forecasts of these rows) of a path."""
        if path == "full":
            return self.tr, self.F0_tr
        n0 = self.G[0].size
        if path == "ctl6144":
            return self.rows6144, np.ascontiguousarray(self.Fs[n0:])
        if path == "prefix":
            return self.rows6144, np.ascontiguousarray(np.concatenate(self.P))
        raise ValueError(path)


class PathFold(mch.V5Fold):
    """Corrections of one path on one fold: control D_X and (per candidate) D_XZ on the path's rows with the path's
    base forecasts; validation offset = the full F0. The candidate evaluation is mch.V5Fold.eval unchanged (Z edges
    from the same correction rows, the same shifts)."""

    def __init__(self, X: np.ndarray, base: BaseFold, path: str, q_train: np.ndarray, qv: np.ndarray, fold: dict,
                 shifts: list, cc: dict):
        t0 = time.perf_counter()
        rows, F0r = base.path_inputs(path)
        nbc = int(cc["bins"])
        kx = X.shape[1]
        ve = base.ve
        Kx_tr = np.empty((rows.size, kx), np.uint8)
        Kx_v = np.empty((ve.size, kx), np.uint8)
        for j in range(kx):
            xt = np.ascontiguousarray(X[rows, j])
            e = gbdt5.column_edges(xt, nbc)
            gbdt5.codes(xt, e, nbc, Kx_tr, j)
            gbdt5.codes(np.ascontiguousarray(X[ve, j]), e, nbc, Kx_v, j)
        qtr = np.ascontiguousarray(q_train[rows])
        F0r = np.ascontiguousarray(F0r)
        ctrl = gbdt5.control_fit(Kx_tr, F0r, qtr, Kx_v, int(cc["trees"]), int(cc["depth"]), nbc + 1,
                                 float(cc["lambda"]), float(cc["learning_rate"]), float(cc["max_step"]),
                                 float(cc["min_rows_leaf"]))
        a, b = int(fold["a"]), int(fold["b"])
        k = int(fold["fold"])
        self.f = {"fold": k, "train": rows, "val": ve, "a": a, "b": b, "n_val": b - a,
                  "val_local": (ve - a).astype(np.int64), "qtr": qtr, "qv": np.ascontiguousarray(qv),
                  "Kx_tr": Kx_tr, "Kx_v": Kx_v, "F0_tr": F0r, "F0_v": base.F0_v, "ctrl": ctrl}
        self.st = SimpleNamespace(cc=cc, shifts={k: [int(d) for d in shifts]}, kx=kx)
        self.fold = k
        self.path = path
        self.F_ctrl = base.F0_v + ctrl[10][-1]
        self.f0_cached = base.cached
        self.rows_hash = _hb(rows)
        self.input_hash = metric5.sha([_hb(rows), _hb(F0r), metric5.col_hash(qtr)])
        self.control_splits = int((ctrl[0] >= 0).sum())
        self.ce_train_base = float(gbdt5.ce_sum(F0r, qtr)) / rows.size
        self.ce_train_control = float(gbdt5.ce_sum_off(F0r, ctrl[9][-1], qtr)) / rows.size
        self.prep_s = time.perf_counter() - t0
