"""Engine of the generator-metric choice experiment (instruction TRILEVELOPTTRADER_WYBOR_METRYKI_GENERATOROW.md;
config configs/feature_metric_choice_v1.json; docs/feature_metric_choice_contract.md).

Two existing methods are compared on identical X, Z, q, mask, rows and shifts, each with its own unchanged fit:

  RWG  rule_witness_gain_v1 (featgen/rwg.py + rwg_adapter.py): per-minute contribution g of the rule over X
  v5   the tree metric on the stored samples (featgen/metric5.Stage as in mcmp.v5_stage): per-minute contribution
       CE(control correction on X) - CE(correction with X and Z), same minute, same soft q

Positive = improvement according to the method. The per-minute contributions of the true (unshifted) minutes sum to
the native raw value (RWG: G0 * n; v5: L_control - L_0, s_0 = that / L_control). The shift penalty stays one per
configuration after the folds are pooled (never a separate maximum per period).

This module holds the method-independent pieces: calendar periods inside one validation block, frequency / balance
statistics, the block bootstrap with common draws, the known-answer construction (slow sign processes, regime days,
modified soft targets, method-independent truth) and the two per-fold evaluators that expose the minute
contributions. Nothing here selects, accepts or rejects a feature."""
from __future__ import annotations

import hashlib
import math
import time
from types import SimpleNamespace

import numpy as np

from . import gbdt5, mcmp, metric5, rwg, rwg_adapter

VERSION = "mchoice-1.0"
DAY_NS = 86_400_000_000_000
V = np.array([0.0, 1.0, -1.0])                 # direction of the embedded dependence (FLAT, LONG, SHORT)
NEAR_ZERO = (1e-6, 1e-5, 1e-4)                 # reporting grid of |period effect| (nats / minute); not a threshold
HELPS, HARMS, OPEN = "HELPS_MORE_OFTEN", "HARMS_MORE_OFTEN", "UNRESOLVED"


# ------------------------------------------------------------------------------------------------ periods
class Periods:
    """Calendar periods (UTC days, or Monday-based UTC weeks) of the minutes of one validation block. A period is
    counted only when all of its minutes lie inside the block (never glued across folds)."""

    def __init__(self, ns_block: np.ndarray, kind: str):
        d = np.asarray(ns_block, np.int64) // DAY_NS
        ids = d if kind == "day" else (d + 3) // 7           # 1970-01-05 (day 4) was a Monday
        self.kind = kind
        self.first_id = int(ids[0])
        self.local = (ids - ids[0]).astype(np.int64)
        self.n = int(self.local[-1]) + 1
        need = 1440 if kind == "day" else 10080
        self.full = np.bincount(self.local, minlength=self.n) == need

    def table(self, rows_local: np.ndarray, g: np.ndarray):
        """(sum of contributions, evaluated minutes) per period for rows given as offsets inside the block."""
        p = self.local[rows_local]
        return np.bincount(p, weights=g, minlength=self.n), np.bincount(p, minlength=self.n)


def freq_stats(tabs: list) -> dict:
    """tabs: per fold (sum, count, full). Every counted period has one vote; ties (exact zeros) are kept."""
    es, ss, cs = [], [], []
    partial = empty = 0
    for s, c, full in tabs:
        ok = full & (c > 0)
        partial += int((~full).sum())
        empty += int((full & (c == 0)).sum())
        es.append(s[ok] / c[ok])
        ss.append(s[ok])
        cs.append(c[ok])
    e, s, c = np.concatenate(es), np.concatenate(ss), np.concatenate(cs)
    n = int(e.size)
    out = {"n": n, "skipped_partial": partial, "skipped_empty": empty, "minutes": int(c.sum())}
    if n == 0:
        return out
    pos, neg = int((e > 0).sum()), int((e < 0).sum())
    ae = np.abs(e)
    out.update(pos=pos, neg=neg, zero=n - pos - neg, share_pos=pos / n, share_neg=neg / n,
               freq_diff_pp=100.0 * (pos - neg) / n, median=float(np.median(e)),
               mean_gain_pos=float(e[e > 0].mean()) if pos else None,
               mean_loss_neg=float(e[e < 0].mean()) if neg else None,
               balance=float(s.sum() / c.sum()),
               abs_q10=float(np.quantile(ae, 0.1)), abs_q50=float(np.quantile(ae, 0.5)),
               abs_q90=float(np.quantile(ae, 0.9)),
               near_zero={f"{t:g}": float((ae <= t).mean()) for t in NEAR_ZERO})
    return out


class Boot:
    """Block bootstrap inside folds: the full periods of a fold are cut into consecutive blocks of `length` periods
    (the last block may be shorter), and whole blocks are drawn with replacement, fold by fold. The draws depend only
    on the layout (fold, number of blocks, length, replicate count): methods and candidates share them."""

    def __init__(self, fulls: list, length: int, reps: int, rule: str = "mchoice-boot-1.0"):
        self.length, self.reps = int(length), int(reps)
        self.block_of, self.draws, self.nb = [], [], []
        for k, full in enumerate(fulls):
            order = np.cumsum(full) - 1
            nb = int(math.ceil(int(full.sum()) / length))
            self.block_of.append(np.where(full, order // length, -1))
            rng = mcmp.rng_from({"rule": rule, "fold": k, "blocks": nb, "length": int(length), "reps": int(reps)})
            self.draws.append(rng.integers(0, nb, (reps, nb)))
            self.nb.append(nb)
        self.blocks = int(sum(self.nb))

    def ci(self, tabs: list, level: float = 0.95) -> dict:
        tot = np.zeros((self.reps, 5))
        for (s, c, full), bo, dr, nb in zip(tabs, self.block_of, self.draws, self.nb):
            ok = full & (c > 0)
            e = np.where(ok, s / np.maximum(c, 1), 0.0)
            b = bo[ok]
            agg = np.column_stack([np.bincount(b, weights=w, minlength=nb) for w in
                                   ((e[ok] > 0).astype(float), (e[ok] < 0).astype(float), np.ones(b.size),
                                    s[ok], c[ok].astype(float))])
            tot += agg[dr].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            fd = 100.0 * (tot[:, 0] - tot[:, 1]) / tot[:, 2]
            bal = tot[:, 3] / tot[:, 4]
        lo, hi = 50.0 * (1 - level), 100.0 - 50.0 * (1 - level)
        return {"length": self.length, "blocks": self.blocks, "reps": self.reps,
                "freq": [float(np.nanpercentile(fd, lo)), float(np.nanpercentile(fd, hi))],
                "balance": [float(np.nanpercentile(bal, lo)), float(np.nanpercentile(bal, hi))]}


def verdict(ci: list) -> str:
    """The whole interval above zero -> helps more often; below -> harms more often; otherwise unresolved."""
    return HELPS if ci[0] > 0 else HARMS if ci[1] < 0 else OPEN


def sign_word(ci: list) -> int:
    return 1 if ci[0] > 0 else -1 if ci[1] < 0 else 0


def summarize(tabs_day: list, tabs_week: list, boots: dict, min_blocks: int) -> dict:
    """Frequency and balance of one evaluation: days (basic period), weeks, per fold, block intervals (7 / 14 days)."""
    out = {"day": freq_stats(tabs_day), "week": freq_stats(tabs_week),
           "folds": [{k: v for k, v in freq_stats([t]).items()
                      if k in ("n", "pos", "neg", "zero", "freq_diff_pp", "balance", "minutes")} for t in tabs_day]}
    cis = {L: b.ci(tabs_day) for L, b in boots.items()}
    L0, L1 = sorted(boots)
    out["ci"] = {str(L): c for L, c in cis.items()}
    v0, v1 = verdict(cis[L0]["freq"]), verdict(cis[L1]["freq"])
    out["verdict"] = v0                                              # the rule of the instruction (7-day blocks)
    out["verdict_14"] = v1
    out["block_sensitive"] = bool(v0 != v1)
    out["few_blocks"] = bool(cis[L0]["blocks"] < min_blocks)
    out["verdict_strict"] = v0 if (v0 == v1 and not out["few_blocks"]) else OPEN
    out["balance_sign_ci"] = sign_word(cis[L0]["balance"])
    out["balance_sign_ci_14"] = sign_word(cis[L1]["balance"])
    return out


# ------------------------------------------------------------------------------------------------ known answer
def ar_sign(material: dict, n: int, half_life: float = 1440.0) -> np.ndarray:
    """Sign (+1 / -1, float64) of a stationary AR(1) process with the given half-life in minutes, on the full minute
    grid; the seed comes from `material` only (independent of X, q, the market and the teacher)."""
    from scipy.signal import lfilter
    rng = mcmp.rng_from(material)
    e = rng.standard_normal(n)
    phi = 0.5 ** (1.0 / half_life)
    e[1:] *= math.sqrt(1.0 - phi * phi)
    x = lfilter([1.0], [1.0, -phi], e)
    return np.where(x > 0, 1.0, -1.0)


def regime_minor(n_full: int, share: float, segment: int, rng: np.random.Generator) -> np.ndarray:
    """Marks round(share * n_full) of the full days as the minority regime, in runs of `segment` consecutive days
    drawn in random order (the last drawn run is cut at its end so that the planned count is exact)."""
    minor = np.zeros(n_full, bool)
    left = int(round(share * n_full))
    starts = np.arange(0, n_full, segment)
    for i in rng.permutation(starts.size):
        if left <= 0:
            break
        a = int(starts[i])
        b = min(a + min(segment, left), n_full)
        minor[a:b] = True
        left -= b - a
    return minor


def block_amplitude(per: Periods, minor: np.ndarray | None, major_a: float, minor_a: float) -> np.ndarray:
    """Amplitude a_d of every minute of the validation block; partial edge days take the regime of the nearest full
    day (they are not counted as periods)."""
    if minor is None:
        return np.full(per.local.size, float(major_a))
    first = int(np.flatnonzero(per.full)[0])
    day = np.clip(per.local - first, 0, minor.size - 1)
    return np.where(minor[day], float(minor_a), float(major_a))


def q_mix(q: np.ndarray, weight: float) -> np.ndarray:
    """q0 = weight * q + (1 - weight) * (1/3, 1/3, 1/3): every mass >= (1 - weight) / 3."""
    return weight * q + (1.0 - weight) / 3.0


def q_shift(q0: np.ndarray, a: np.ndarray | float, z: np.ndarray) -> np.ndarray:
    """q_test = q0 + a * z * v, v = (0, +1, -1): valid masses without clipping while |a| <= (1 - weight) / 3."""
    return q0 + (np.asarray(a) * z)[:, None] * V


def truth_rows(q0: np.ndarray, a: np.ndarray, c: float) -> np.ndarray:
    """Method-independent answer: per-minute CE decrease of the frozen forecast q0 + c * s * v against the reference
    forecast q0 when the target is q0 + a * s * v, averaged with equal weight over both signs s (so the sign of the
    feature cannot be accidentally correlated with the market). No method sees q0 or these forecasts."""
    out = np.zeros(q0.shape[0])
    for s in (1.0, -1.0):
        out += (q0[:, 1] + a * s) * np.log1p(c * s / q0[:, 1]) + (q0[:, 2] - a * s) * np.log1p(-c * s / q0[:, 2])
    return out / 2.0


# ------------------------------------------------------------------------------------------------ RWG per fold
def _hb(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


class RwgFold:
    """X part of one (context, fold sample, validation rows): adapter + rwg.XPrep, shared by every target and item
    (same rows, split and adapter as rwg_real.FoldCtx; `val_rows` replaces the stored validation sample, e.g. by
    all allowed minutes of the block - nothing fitted depends on the validation rows)."""

    def __init__(self, X: np.ndarray, names: list, fold: dict, shifts: list, categorical=("day_of_week",),
                 val_rows: np.ndarray | None = None):
        from .rwg_real import split_rows
        t0 = time.perf_counter()
        self.fold = int(fold["fold"])
        r = split_rows(fold["train"], fold["val"] if val_rows is None else val_rows)
        self.a, self.b, self.c = r["a"], r["b"], r["c"]
        self.block = (int(fold["a"]), int(fold["n_val"]))
        self.srows = [mcmp.shifted_rows(self.c, fold["a"], fold["n_val"], int(d)) for d in shifts]
        Xa = X[self.a]
        self.ax = rwg_adapter.Adapter(Xa, names, categorical)
        self.xp = rwg.XPrep(self.ax.transform(Xa), self.ax.transform(X[self.b]), self.ax.transform(X[self.c]))
        self.prep_s = time.perf_counter() - t0

    def target(self, q_train: np.ndarray, q_val: np.ndarray | None = None) -> rwg.QPrep:
        """q part of the engine: residuals / m(X) from the train rows of `q_train`; `q_val` (rows c) is the
        validation target of the contributions (default: q_train on the validation rows)."""
        t0 = time.perf_counter()
        qc = q_train[self.c] if q_val is None else q_val
        qp = rwg.QPrep(self.xp, np.ascontiguousarray(q_train[self.a]), np.ascontiguousarray(q_train[self.b]),
                       np.ascontiguousarray(qc))
        qp.prep_s = time.perf_counter() - t0
        return qp

    def eval(self, qp: rwg.QPrep, Z: np.ndarray, znames: list, extra_Qc: list | None = None,
             categorical=()) -> dict:
        Za = Z[self.a]
        az = rwg_adapter.Adapter(Za, znames, categorical)
        ns = len(self.srows)
        nc = int(self.c.size)
        if az.k == 0:
            st = "EMPTY_Z" if Z.shape[1] == 0 else "NO_TRAIN_VARIATION"
            out = {"fold": self.fold, "status": st, "n": nc, "g_sum": [0.0] * (ns + 1), "g_rows": np.zeros(nc)}
            if extra_Qc is not None:
                out["extra"] = [[np.zeros(nc) for _ in range(ns + 1)] for _ in extra_Qc]
            return out
        r = rwg.evaluate(qp, az.transform(Za), az.transform(Z[self.b]), az.transform(Z[self.c]),
                         [az.transform(Z[s]) for s in self.srows], rows=True, extra_Qc=extra_Qc)
        ru = r["rule"]
        ru["z_names"] = [az.names[i] for i in ru["z"]]
        ru["x_name"] = None if ru["x"] is None else self.ax.names[ru["x"]]
        r["fold"] = self.fold
        return r


# ------------------------------------------------------------------------------------------------ v5 per fold
class V5Fold:
    """One fold of the unchanged v5 metric on the stored sample (metric5.Stage with a single fold: F0 and the control
    correction fitted on the fold's train rows of `q_train`). The identifier of the (possibly modified) target, the
    train rows and the validation rows are part of the F0 cache key."""

    def __init__(self, X: np.ndarray, names: list, x_hashes: list, q_train: np.ndarray, fold: dict, shifts: list,
                 v5cfg: dict, target_id: str, cache_dir=None, pool=None, val_rows: np.ndarray | None = None):
        t0 = time.perf_counter()
        k = int(fold["fold"])
        ve = np.asarray(fold["val"] if val_rows is None else val_rows, np.int64)
        tr = np.asarray(fold["train"], np.int64)
        sig = {"target": target_id, "fold": k, "q_train": metric5.col_hash(q_train[tr]), "train": _hb(tr),
               "val": _hb(ve), "mode": "mchoice-one-fold-1.0"}
        t = SimpleNamespace(sid=target_id, q=q_train, signature=sig,
                            folds=[{"fold": k, "train": tr, "val_block": (int(fold["a"]), int(fold["b"])), "val": ve}])
        self.st = metric5.Stage(t, X, names, v5cfg, cache_dir=cache_dir, log=lambda *a: None, x_hashes=x_hashes,
                                pool=pool)
        self.st.shifts = {k: [int(d) for d in shifts]}
        self.f = self.st.folds[0]
        self.fold = k
        self.F_ctrl = self.f["F0_v"] + self.f["ctrl"][10][-1]
        self.f0_cached = bool(self.st.timing["f0_cached"])
        self.prep_s = time.perf_counter() - t0

    def control_rows(self, qv: np.ndarray) -> np.ndarray:
        out = np.empty(qv.shape[0])
        gbdt5.ce_rows(self.F_ctrl, qv, out)
        return out

    def eval(self, Z: np.ndarray, qv_list: list | None = None) -> dict:
        """D_XZ fitted once on the train rows (as metric5.Stage.evaluate_fold); for every validation target:
        L_control, L_0..L_3 (sequential sums, as the existing driver) and the per-minute contributions of the true
        minutes, CE(control) - CE(candidate)."""
        f, st = self.f, self.st
        c = st.cc
        nbc = int(c["bins"])
        Z = np.ascontiguousarray(Z, dtype=np.float64)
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
        ct = f["ctrl"]
        trees, depth = int(c["trees"]), int(c["depth"])
        start, C_col, C_thr, C_ml, C_leaf = gbdt5.candidate_fit(
            f["Kx_tr"], Kz_tr, f["F0_tr"], f["qtr"], trees, depth, nbc + 1, float(c["lambda"]),
            float(c["learning_rate"]), float(c["max_step"]), float(c["min_rows_leaf"]), ct[0], ct[1], ct[2], ct[4],
            ct[5], ct[7], ct[8], ct[9])
        qvs = [f["qv"]] if qv_list is None else qv_list
        nv = len(f["val"])
        Ds = []
        if start < trees:
            for d in [0] + list(st.shifts[f["fold"]]):
                D = np.empty((nv, 2))
                zidx = (f["val_local"] - d) % f["n_val"]
                gbdt5.predict_from(f["Kx_v"], Kz_b, zidx, start, trees, depth, nbc + 1, C_col, C_thr, C_ml, C_leaf,
                                   ct[10][start], D)
                Ds.append(D)
        res = []
        row = np.empty(nv)
        for qv in qvs:
            Lc = float(gbdt5.ce_sum_off(f["F0_v"], ct[10][-1], qv))
            if start == trees:
                res.append({"L_control": Lc, "L": [Lc] * (metric5.N_SHIFTS + 1), "g": np.zeros(nv)})
                continue
            L = [float(gbdt5.ce_sum_off(f["F0_v"], D, qv)) for D in Ds]
            gbdt5.ce_rows(f["F0_v"] + Ds[0], qv, row)
            res.append({"L_control": Lc, "L": L, "g": self.control_rows(qv) - row})
        used = C_col[start:]
        return {"fold": f["fold"], "n": nv, "start_tree": int(start), "z_splits": int((used >= st.kx).sum()),
                "res": res}


def combine_v5(per_fold: list, zero_tol: float) -> dict:
    """Native v5 score over the folds: s_j = (L_control - L_j) / L_control from the sums, score = s_0 - max(0, s_1..)."""
    Lc = float(sum(r["L_control"] for r in per_fold))
    L = [float(sum(r["L"][j] for r in per_fold)) for j in range(metric5.N_SHIFTS + 1)]
    n = int(sum(r["n"] for r in per_fold))
    out = metric5.combine(Lc, L, n, zero_tol)
    out["raw"] = None if out["s"] is None else out["s"][0]
    return out
