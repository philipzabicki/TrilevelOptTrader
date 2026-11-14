"""Score v5 of one generator configuration on one soft teacher (docs/feature_generators_soft_v5_contract.md §4-§6;
instruction 2026-11-14 sections 6-9). Mode fixed_teacher_feature_cv_v1.

Data: BASE25 (base-2.0) + the accepted columns of this teacher = BASE+ (X); candidate columns Z; soft targets q of
the frozen full-development teacher (label_dependency_end 2026-08-01, loaded by target_eng.soft_targets). Fixed
evaluation mask (identical for every candidate, shift and capacity): in_support & valid 1m source candle at the
decision minute & finite q. Six blocks of 111 972 minutes after the 43 200-minute warm-up; fold k (1..5) fits on
B0..B(k-1) and validates on Bk.

Per fold (fitted once per BASE+ / teacher / fold / metric parameters, shared by every candidate):
    F0  = reference model(BASE+) on the train rows (64-bin edges from train, softmax-CE GBDT, gbdt5.f0_fit)
    D_X = control correction(BASE+) with offset F0 on the train rows (32-bin edges from train)
Per configuration and fold: D_XZ fitted ONCE on the unshifted train rows (Z edges from train), then four validation
predictions: j = 0 original Z, j = 1..3 Z (all columns and missing masks jointly) rolled circularly inside the
validation block by the fold's fixed distances (BASE+, q and the mask stay in place):
    Z_j[r] = Z[a + ((r - a - d_j) mod n_val)],  r in [a, b) = the validation block on the full minute grid.
Score (sums over the evaluated minutes of all five validation blocks; never a mean of per-fold percentages):
    s_j = (L_control - L_j) / L_control,   score = s_0 - max(0, s_1, s_2, s_3)
A mean control CE <= 1e-12 gives CONTROL_LOSS_ZERO (absolute differences only, no division by an epsilon)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import gbdt5

METRIC5_VERSION = "soft-ce-cv-shift5-1.0"
SHIFT_RULE = "v5-val-shift-1.0"
MODE = "fixed_teacher_feature_cv_v1"
N_SHIFTS = 3
NS_MIN = 60_000_000_000


def sha(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def col_hash(x) -> str:
    return hashlib.sha1(np.ascontiguousarray(x, dtype=np.float64).tobytes()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ data
class SoftDev:
    """Development market data shared by every teacher of a process (read once, read-only): OHLCV for the generators
    and BASE25; rows [2025-03-22 10:48, 2026-08-01) only (filtered before materialisation)."""

    def __init__(self):
        from trilevel_v1 import base25
        from . import data
        self.ohlcv = data.load_ohlcv(dev_only=True)
        self.base_names, self.base_x, self.bmeta = base25.load()
        if not np.array_equal(self.bmeta["minute_start_ns"], self.ohlcv["minute_start_ns"]):
            raise RuntimeError("BASE25 grid != OHLCV grid")
        self.n = self.base_x.shape[0]
        self.cols = {k: self.ohlcv[k] for k in ("open", "high", "low", "close", "volume")}
        for a in list(self.ohlcv.values()) + [self.base_x]:
            a.setflags(write=False)
        self.data_key = sha({"base": self.bmeta["schema_version"], "base_code": self.bmeta["code_id"],
                             "base_chain": self.bmeta["partition_chain_sha256"], "rows": int(self.n),
                             "ohlcv_valid": col_hash(self.ohlcv["valid"].astype(np.float64))})

    @classmethod
    def from_arrays(cls, ohlcv: dict, base_x: np.ndarray, base_names: list[str]) -> "SoftDev":
        """Synthetic / test construction (same fields)."""
        self = cls.__new__(cls)
        self.ohlcv = ohlcv
        self.base_names, self.base_x = list(base_names), np.ascontiguousarray(base_x, dtype=np.float64)
        self.bmeta = {"schema_version": "test", "code_id": "test", "partition_chain_sha256": "test",
                      "minute_start_ns": ohlcv["minute_start_ns"]}
        self.n = self.base_x.shape[0]
        self.cols = {k: ohlcv[k] for k in ("open", "high", "low", "close", "volume")}
        self.data_key = sha({"test": col_hash(self.base_x), "close": col_hash(ohlcv["close"])})
        return self


def blocks(cfg: dict, n: int) -> np.ndarray:
    cv = cfg["cv"]
    w, B = int(cv["warmup_minutes"]), int(cv["blocks"])
    if (n - w) % B:
        raise ValueError(f"{n - w} evaluable minutes are not divisible into {B} blocks")
    L = (n - w) // B
    return np.array([w + i * L for i in range(B + 1)], np.int64)


class Teacher:
    """Soft targets of one teacher aligned to the minute grid + the fixed evaluation mask + the folds."""

    def __init__(self, sid: str, dev: SoftDev, cfg: dict, registry: dict | None = None):
        from trilevel_v1.target_eng import soft_targets as st
        self.sid = sid
        lde = cfg["teacher"]["label_dependency_end"]
        self.st = st.load(sid, label_dependency_end=lde, registry=registry)
        if self.st.label_dependency_end != st.ns_iso(st.iso_ns(lde)):
            raise RuntimeError("label dependency end of the loaded teacher differs from the mode")
        n = dev.n
        rows = self.st.decision_row.astype(np.int64)
        if rows.min() < 0 or rows.max() >= n or np.any(np.diff(rows) <= 0):
            raise RuntimeError("teacher rows outside the grid / not increasing")
        if not np.array_equal(self.st.decision_ns, dev.ohlcv["minute_start_ns"][rows]):
            raise RuntimeError("teacher decision minutes != grid minutes")
        q = np.full((n, 3), np.nan)
        q[rows] = self.st.q.astype(np.float64)                 # exact float32 -> float64, never renormalised
        sup = np.zeros(n, bool)
        sup[rows] = self.st.in_support
        fin = np.all(np.isfinite(q), axis=1)
        self.mask = sup & dev.ohlcv["valid"] & fin
        if np.any(sup & dev.ohlcv["valid"] & ~fin):
            raise RuntimeError("non-finite q inside the support (input error)")
        self.q = q
        self.edges = blocks(cfg, n)
        self._make_folds(n)
        self.mask_hash = col_hash(self.mask.astype(np.float64))
        self.signature = dict(st.signature(self.st), mode=MODE, mask_hash=self.mask_hash,
                              supervision_horizon=self.st.label_dependency_end,
                              fold_edges=[int(x) for x in self.edges])

    @classmethod
    def from_arrays(cls, sid: str, q: np.ndarray, mask: np.ndarray, cfg: dict) -> "Teacher":
        """Synthetic / test construction: q (n, 3) on the grid (NaN outside), fixed mask; same folds rule."""
        self = cls.__new__(cls)
        self.sid = sid
        self.st = None
        n = q.shape[0]
        self.q = np.asarray(q, dtype=np.float64)
        self.mask = np.asarray(mask, bool) & np.all(np.isfinite(self.q), axis=1)
        self.edges = blocks(cfg, n)
        self._make_folds(n)
        self.mask_hash = col_hash(self.mask.astype(np.float64))
        self.signature = {"soft_teacher_id": sid, "test": col_hash(self.q), "mask_hash": self.mask_hash,
                          "mode": MODE, "fold_edges": [int(x) for x in self.edges]}
        return self

    def _make_folds(self, n: int) -> None:
        self.folds = []
        idx = np.arange(n)
        for k in range(1, len(self.edges) - 1):
            a, b = int(self.edges[k]), int(self.edges[k + 1])
            tr = np.flatnonzero(self.mask & (idx >= self.edges[0]) & (idx < a))
            ve = np.flatnonzero(self.mask[a:b]) + a
            self.folds.append({"fold": k, "train": tr, "val_block": (a, b), "val": ve})

    def describe(self) -> dict:
        return {"soft_teacher_id": self.sid, "signature": self.signature, "evaluated_minutes": int(self.mask.sum()),
                "folds": [{"fold": f["fold"], "train_rows": int(len(f["train"])), "val_block": list(f["val_block"]),
                           "val_rows": int(len(f["val"]))} for f in self.folds]}


# ------------------------------------------------------------------------------------------------ shifts
def fold_shifts(n_val: int, material: dict, k: int = N_SHIFTS) -> list[int]:
    """k distinct integer distances in [ceil(0.1 n_val), floor(0.9 n_val)] (0 and n_val excluded), drawn without
    replacement from a seed derived from `material` (never from candidate parameters / method / worker order)."""
    lo, hi = math.ceil(0.1 * n_val), math.floor(0.9 * n_val)
    lo, hi = max(lo, 1), min(hi, n_val - 1)
    if hi - lo + 1 < k:
        raise ValueError(f"configuration error: [{lo}, {hi}] of n_val={n_val} holds fewer than {k} distances")
    h = hashlib.sha256(json.dumps(material, sort_keys=True).encode()).digest()
    rng = np.random.default_rng(np.random.SeedSequence([int.from_bytes(h[i:i + 4], "little") for i in range(0, 16, 4)]))
    out: list[int] = []
    while len(out) < k:
        d = int(rng.integers(lo, hi + 1))
        if d not in out:
            out.append(d)
    return out


def combine(Lc: float, L: list, n_eval: int, zero_tol: float) -> dict:
    out = {"L_control": Lc, "L": list(L), "dL": [Lc - x for x in L], "n_eval": int(n_eval),
           "mean_ce_control": Lc / n_eval, "mean_ce": [x / n_eval for x in L]}
    if Lc / n_eval <= zero_tol:
        out.update(status="CONTROL_LOSS_ZERO", s=None, penalty=None, score=None)
        return out
    s = [(Lc - x) / Lc for x in L]
    pen = max(0.0, *s[1:])
    out.update(status="OK", s=s, penalty=pen, score=s[0] - pen)
    return out


# ------------------------------------------------------------------------------------------------ stage
class Stage:
    """One frozen BASE+ on one teacher: per-fold F0, control D_X and their validation sums; fixed shifts of one study
    identity (set_shifts). evaluate_fold / evaluate score a candidate Z."""

    def __init__(self, teacher: Teacher, X: np.ndarray, names: list[str], cfg: dict, cache_dir: Path | None = None,
                 correction: dict | None = None, log=print, x_hashes: list[str] | None = None, pool=None):
        """pool: optional ThreadPoolExecutor for the per-column binning and the per-fold control fits (F0 itself is
        parallel over columns inside numba)."""
        t0 = time.perf_counter()
        self.t = teacher
        self.cfg = cfg
        self.ref = dict(cfg["reference"])
        self.cc = dict(correction or cfg["correction"])
        self.names = list(names)
        self.x_hashes = x_hashes or [col_hash(X[:, j]) for j in range(X.shape[1])]
        self.bp_hash = sha([self.names, self.x_hashes])
        self.kx = X.shape[1]
        self.timing = {"f0_s": 0.0, "control_s": 0.0, "binning_s": 0.0, "f0_cached": []}
        self.f0_key = sha({"teacher": teacher.signature, "bp": self.bp_hash, "ref": self.ref,
                           "gbdt": gbdt5.GBDT5_VERSION, "metric": METRIC5_VERSION})
        self.key = sha({"f0": self.f0_key, "correction": self.cc})
        cache = Path(cache_dir) / f"f0_{self.f0_key}.npz" if cache_dir else None
        cached = None
        if cache is not None and cache.exists():
            with np.load(cache, allow_pickle=False) as z:
                cached = {k: z[k] for k in z.files}
        nbr, nbc = int(self.ref["bins"]), int(self.cc["bins"])
        own_pool = pool is None
        if own_pool:
            from concurrent.futures import ThreadPoolExecutor
            pool = ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4))
        try:
            self.folds = []
            new_cache = {}
            for f in teacher.folds:
                tr, ve = f["train"], f["val"]
                a, b = f["val_block"]
                k = f["fold"]
                qtr, qv = np.ascontiguousarray(teacher.q[tr]), np.ascontiguousarray(teacher.q[ve])
                tb = time.perf_counter()
                Kx_tr = np.empty((len(tr), self.kx), np.uint8)
                Kx_v = np.empty((len(ve), self.kx), np.uint8)
                need_f0 = cached is None
                KT_tr = np.empty((len(tr), self.kx), np.uint8) if need_f0 else None
                KT_v = np.empty((len(ve), self.kx), np.uint8) if need_f0 else None

                def bin_col(j):
                    xt = np.ascontiguousarray(X[tr, j])
                    xv = np.ascontiguousarray(X[ve, j])
                    e = gbdt5.column_edges(xt, nbc)
                    gbdt5.codes(xt, e, nbc, Kx_tr, j)
                    gbdt5.codes(xv, e, nbc, Kx_v, j)
                    if need_f0:
                        e2 = gbdt5.column_edges(xt, nbr)
                        gbdt5.codes(xt, e2, nbr, KT_tr, j)
                        gbdt5.codes(xv, e2, nbr, KT_v, j)
                list(pool.map(bin_col, range(self.kx)))
                self.timing["binning_s"] += time.perf_counter() - tb
                tf = time.perf_counter()
                if not need_f0:
                    F0_tr, F0_v = cached[f"F0_tr_{k}"], cached[f"F0_v_{k}"]
                    self.timing["f0_cached"].append(k)
                else:
                    init = gbdt5.init_logits(qtr, float(self.ref["init_pseudocount"]))
                    mdl = gbdt5.f0_fit(np.ascontiguousarray(KT_tr.T), qtr, init, self.ref)
                    F0_tr = mdl["F_train"]
                    F0_v = gbdt5.f0_predict(mdl, np.ascontiguousarray(KT_v.T))
                    new_cache[f"F0_tr_{k}"], new_cache[f"F0_v_{k}"] = F0_tr, F0_v
                    del KT_tr, KT_v, mdl
                self.timing["f0_s"] += time.perf_counter() - tf
                self.folds.append({"fold": k, "train": tr, "val": ve, "a": a, "b": b, "n_val": b - a,
                                   "val_local": (ve - a).astype(np.int64), "qtr": qtr, "qv": qv, "Kx_tr": Kx_tr,
                                   "Kx_v": Kx_v, "F0_tr": F0_tr, "F0_v": F0_v})
            if cache is not None and new_cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_name(cache.name + ".tmp.npz")
                np.savez(tmp, **new_cache)
                os.replace(tmp, cache)
            tc = time.perf_counter()
            c = self.cc

            def ctrl_fit(fd):
                return gbdt5.control_fit(fd["Kx_tr"], fd["F0_tr"], fd["qtr"], fd["Kx_v"], int(c["trees"]),
                                         int(c["depth"]), nbc + 1, float(c["lambda"]), float(c["learning_rate"]),
                                         float(c["max_step"]), float(c["min_rows_leaf"]))
            ctrls = list(pool.map(ctrl_fit, self.folds))
            self.timing["control_s"] = time.perf_counter() - tc
        finally:
            if own_pool:
                pool.shutdown()
        for fd, ctrl in zip(self.folds, ctrls):
            fd["ctrl"] = ctrl
            fd["L_control"] = float(gbdt5.ce_sum_off(fd["F0_v"], ctrl[10][-1], fd["qv"]))
            fd["L_f0"] = float(gbdt5.ce_sum(fd["F0_v"], fd["qv"]))
            fd["L_train_f0"] = float(gbdt5.ce_sum(fd["F0_tr"], fd["qtr"]))
            fd["L_train_control"] = float(gbdt5.ce_sum_off(fd["F0_tr"], ctrl[9][-1], fd["qtr"]))
            fd["control_splits"] = int((ctrl[0] >= 0).sum())
        self.L_control = float(sum(f["L_control"] for f in self.folds))
        self.n_eval = int(sum(len(f["val"]) for f in self.folds))
        self.shifts = None
        self.timing["prepare_s"] = time.perf_counter() - t0
        log(f"stage {self.bp_hash} kx={self.kx}: F0 {self.timing['f0_s']:.1f}s (cached folds "
            f"{self.timing['f0_cached']}), control {self.timing['control_s']:.1f}s, binning "
            f"{self.timing['binning_s']:.1f}s; mean CE control {self.L_control / self.n_eval:.6f}")

    def set_shifts(self, material: dict) -> None:
        self.shift_material = dict(material, rule=SHIFT_RULE, base_plus_hash=self.bp_hash,
                                   teacher=self.t.sid)
        self.shifts = {f["fold"]: fold_shifts(f["n_val"], dict(self.shift_material, fold=f["fold"]))
                       for f in self.folds}
        self.scope = sha({"stage": self.key, "shifts": self.shifts, "metric": METRIC5_VERSION})

    def summary(self) -> dict:
        return {"base_plus_hash": self.bp_hash, "x_columns": self.kx, "metric_key": self.key, "f0_key": self.f0_key,
                "reference": self.ref, "correction": self.cc, "L_control": self.L_control, "n_eval": self.n_eval,
                "mean_ce_control": self.L_control / self.n_eval, "shifts": self.shifts,
                "folds": [{"fold": f["fold"], "train_rows": int(len(f["train"])), "val_rows": int(len(f["val"])),
                           "L_control": f["L_control"], "L_f0": f["L_f0"], "L_train_f0": f["L_train_f0"],
                           "L_train_control": f["L_train_control"],
                           "control_splits": f["control_splits"],
                           "mean_ce_control": f["L_control"] / len(f["val"])} for f in self.folds],
                "timing": self.timing}

    # ---- candidate
    def evaluate_fold(self, fi: int, Z: np.ndarray) -> dict:
        """D_XZ of fold index fi fitted once; L_0..L_3 of the four validation variants."""
        t0 = time.perf_counter()
        f = self.folds[fi]
        c = self.cc
        nbc = int(c["bins"])
        kz = Z.shape[1]
        tr = f["train"]
        a, b = f["a"], f["b"]
        Kz_tr = np.empty((len(tr), kz), np.uint8)
        Kz_b = np.empty((b - a, kz), np.uint8)
        for j in range(kz):
            zt = np.ascontiguousarray(Z[tr, j])
            e = gbdt5.column_edges(zt, nbc)
            gbdt5.codes(zt, e, nbc, Kz_tr, j)
            gbdt5.codes(np.ascontiguousarray(Z[a:b, j]), e, nbc, Kz_b, j)
        tb = time.perf_counter() - t0
        ct = f["ctrl"]
        trees, depth = int(c["trees"]), int(c["depth"])
        start, C_col, C_thr, C_ml, C_leaf = gbdt5.candidate_fit(
            f["Kx_tr"], Kz_tr, f["F0_tr"], f["qtr"], trees, depth, nbc + 1, float(c["lambda"]),
            float(c["learning_rate"]), float(c["max_step"]), float(c["min_rows_leaf"]), ct[0], ct[1], ct[2], ct[4],
            ct[5], ct[7], ct[8], ct[9])
        tf = time.perf_counter() - t0 - tb
        L = []
        if start == trees:
            L = [f["L_control"]] * (N_SHIFTS + 1)
        else:
            D = np.empty((len(f["val"]), 2))
            for d in [0] + list(self.shifts[f["fold"]]):
                zidx = (f["val_local"] - d) % f["n_val"]
                gbdt5.predict_from(f["Kx_v"], Kz_b, zidx, start, trees, depth, nbc + 1, C_col, C_thr, C_ml, C_leaf,
                                   ct[10][start], D)
                L.append(float(gbdt5.ce_sum_off(f["F0_v"], D, f["qv"])))
        kx = self.kx
        used = C_col[start:]
        return {"fold": f["fold"], "L_control": f["L_control"], "L": L, "start_tree": int(start),
                "z_splits": int((used >= kx).sum()), "splits": int((used >= 0).sum()),
                "z_cols_used": sorted({int(x) - kx for x in used.ravel() if x >= kx}),
                "bin_s": tb, "fit_s": tf, "seconds": time.perf_counter() - t0}

    def assemble(self, per_fold: list[dict]) -> dict:
        per_fold = sorted(per_fold, key=lambda r: r["fold"])
        Lc = float(sum(r["L_control"] for r in per_fold))
        L = [float(sum(r["L"][j] for r in per_fold)) for j in range(N_SHIFTS + 1)]
        out = combine(Lc, L, self.n_eval, float(self.cfg["score"]["control_loss_zero_mean_ce"]))
        out["folds"] = [{"fold": r["fold"], "L_control": r["L_control"], "L": r["L"], "start_tree": r["start_tree"],
                         "z_splits": r["z_splits"], "n_val": int(len(self.folds[r["fold"] - 1]["val"])),
                         "s0_fold": (r["L_control"] - r["L"][0]) / r["L_control"] if r["L_control"] > 0 else None}
                        for r in per_fold]
        out["z_cols_used"] = sorted({c for r in per_fold for c in r["z_cols_used"]})
        out["fold_seconds"] = [r["seconds"] for r in per_fold]
        return out

    def evaluate(self, Z: np.ndarray) -> dict:
        if self.shifts is None:
            raise RuntimeError("shifts are not set (set_shifts before the first evaluation)")
        Z = np.ascontiguousarray(Z, dtype=np.float64)
        return self.assemble([self.evaluate_fold(i, Z) for i in range(len(self.folds))])
