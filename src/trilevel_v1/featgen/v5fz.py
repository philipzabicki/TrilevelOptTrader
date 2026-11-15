"""Engine of the trial "a small correction to the frozen BASE+ forecast" (instruction
TRILEVELOPTTRADER_TEST_ZAMROZONEJ_PROGNOZY_BASE.md; config configs/v5_frozen_forecast_v1.json;
docs/v5_frozen_forecast_contract.md).

Two complete procedures score one block Z of new columns on one fold of the unchanged v5 reference (mch.V5Fold:
base model F0 and the control correction D_X fitted on the fold's 8192 train minutes):

  v5   control F0 + D_X; candidate F0 + the standard tree correction learned from X and Z (mch.V5Fold.eval, unchanged)
  fz   control the identical F0 + D_X = F_ctrl, frozen; candidate F_ctrl + a small linear correction that depends on Z:
         every column of Z -> mid-rank in [-1, 1] of its finite train values (missing -> 0, plus a centred missing
         indicator when the train rows hold both missing and finite values); components constant on the train rows
         are dropped, identical components are counted once;
         two inputs per component z: z and z * (p_LONG - p_SHORT), probabilities of F_ctrl in the receiving minute;
         per free logit (LONG, SHORT) the correction is a sum of inputs times coefficients, no intercept;
         train objective = mean 3-class soft CE of F_ctrl + correction + ridge / 2 * sum of squared coefficients,
         subject to sum |coefficients| <= radius per logit (so each logit moves by at most `radius`).

Both procedures share L_control (the same sums), the forecast of the empty addition and the three validation shifts;
score = s_0 - max(0, s_1, s_2, s_3) after pooling the folds (mch.combine_v5). Nothing here selects a feature."""
from __future__ import annotations

import time

import numpy as np
from numba import njit

from . import gbdt5, metric5

VERSION = "v5-frozen-forecast-1.0"
METHODS = ("v5", "fz")
BOUND_TOL = 1e-12                      # reporting / check tolerance of the L1 constraint (rounding of the projection)


class FitNotConverged(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ Z -> components
class ZMap:
    """Train-fitted map of a block Z into components in [-1, 1]. Non-finite values (NaN, +-inf) are missing.

    value component of a column: 2 * (n_less + 0.5 * n_equal) / n_finite - 1 against the finite train values, 0 for
    a missing value; missing component (only when the train rows hold both): 1{missing} - train share of missing.
    A component constant on the train rows is dropped (also in validation); components identical on the train rows
    are kept once (the first in column order, value before missing)."""

    def __init__(self, Ztr: np.ndarray):
        Ztr = np.asarray(Ztr, np.float64)
        n, kz = Ztr.shape
        self.kz = kz
        self.spec = []                                   # (column, kind, sorted finite train values | missing share)
        self.constant = self.duplicate = 0
        seen = set()
        for j in range(kz):
            x = Ztr[:, j]
            fin = np.isfinite(x)
            nf = int(fin.sum())
            cands = []
            if nf:
                cands.append((j, "value", np.sort(x[fin])))
            if 0 < nf < n:
                cands.append((j, "missing", 1.0 - nf / n))
            for c in cands:
                u = self._one(c, x)
                if u.min() == u.max():
                    self.constant += 1
                    continue
                key = u.tobytes()
                if key in seen:
                    self.duplicate += 1
                    continue
                seen.add(key)
                self.spec.append(c)
        self.m = len(self.spec)

    @staticmethod
    def _one(c, x: np.ndarray) -> np.ndarray:
        _, kind, par = c
        fin = np.isfinite(x)
        if kind == "missing":
            return np.where(fin, 0.0, 1.0) - par
        out = np.zeros(x.size)
        xf = x[fin]
        out[fin] = (np.searchsorted(par, xf, "left") + np.searchsorted(par, xf, "right")) / par.size - 1.0
        return out

    def transform(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, np.float64)
        C = np.empty((Z.shape[0], self.m))
        for i, c in enumerate(self.spec):
            C[:, i] = self._one(c, Z[:, c[0]])
        return C

    def names(self) -> list:
        return [f"c{j}:{kind}" for j, kind, _ in self.spec]


def inputs(C: np.ndarray, d: np.ndarray) -> np.ndarray:
    """[z, z * (p_LONG - p_SHORT)] for every component z (n x 2m, C-contiguous)."""
    return np.ascontiguousarray(np.hstack([C, C * d[:, None]]))


# ------------------------------------------------------------------------------------------------ kernels
@njit(cache=True, nogil=True)
def p_diff(F, out):
    """out[i] = p_LONG - p_SHORT of the logits F[i] = (u_LONG, u_SHORT), FLAT = 0."""
    for i in range(F.shape[0]):
        lse = gbdt5._lse(F[i, 0], F[i, 1])
        out[i] = np.exp(F[i, 0] - lse) - np.exp(F[i, 1] - lse)


@njit(cache=True, nogil=True)
def obj_grad(U, F, q, W, lam, G):
    """Train objective mean CE(F + U W, q) + lam / 2 * sum W^2 and its gradient G (k x 2); sequential sums."""
    n, k = U.shape
    for j in range(k):
        G[j, 0] = 0.0
        G[j, 1] = 0.0
    s = 0.0
    for i in range(n):
        dL = 0.0
        dS = 0.0
        for j in range(k):
            dL += U[i, j] * W[j, 0]
            dS += U[i, j] * W[j, 1]
        uL = F[i, 0] + dL
        uS = F[i, 1] + dS
        lse = gbdt5._lse(uL, uS)
        m = q[i, 0] + q[i, 1] + q[i, 2]
        s += m * lse - q[i, 1] * uL - q[i, 2] * uS
        rL = m * np.exp(uL - lse) - q[i, 1]
        rS = m * np.exp(uS - lse) - q[i, 2]
        for j in range(k):
            G[j, 0] += U[i, j] * rL
            G[j, 1] += U[i, j] * rS
    reg = 0.0
    for j in range(k):
        for c in range(2):
            reg += W[j, c] * W[j, c]
            G[j, c] = G[j, c] / n + lam * W[j, c]
    return s / n + 0.5 * lam * reg


@njit(cache=True, nogil=True)
def lipschitz(U, q, lam):
    """Upper bound of the gradient's Lipschitz constant: 0.5 * max mass * min(trace, max abs row sum) of U'U / n
    + lam (the 2x2 logit Hessian of the soft CE is <= 0.5 * mass)."""
    n, k = U.shape
    A = np.zeros((k, k))
    mm = 0.0
    for i in range(n):
        m = q[i, 0] + q[i, 1] + q[i, 2]
        if m > mm:
            mm = m
        for a in range(k):
            ua = U[i, a]
            for b in range(a, k):
                A[a, b] += ua * U[i, b]
    tr = 0.0
    rs = 0.0
    for a in range(k):
        tr += A[a, a]
        r = 0.0
        for b in range(k):
            r += abs(A[a, b]) if b >= a else abs(A[b, a])
        if r > rs:
            rs = r
    return 0.5 * mm * min(tr, rs) / n + lam


@njit(cache=True, nogil=True)
def proj_l1(v, r, buf):
    """In-place Euclidean projection of v onto {sum |v| <= r} (sort-based)."""
    k = v.shape[0]
    s = 0.0
    for i in range(k):
        buf[i] = abs(v[i])
        s += buf[i]
    if s <= r:
        return
    b = np.sort(buf)
    cs = 0.0
    theta = 0.0
    for j in range(k):
        u = b[k - 1 - j]
        cs += u
        t = (cs - r) / (j + 1)
        if u - t > 0.0:
            theta = t
        else:
            break
    for i in range(k):
        a = abs(v[i]) - theta
        if a > 0.0:
            v[i] = a if v[i] > 0.0 else -a
        else:
            v[i] = 0.0


@njit(cache=True, nogil=True)
def solve(U, F, q, lam, radius, L, tol, max_iter):
    """Accelerated projected gradient (step 1 / L, gradient restart) from W = 0. Stops when the projected-gradient
    mapping at the extrapolated point, L * max |P(Y - G / L) - Y|, is <= tol. Returns (W, iterations, converged,
    last mapping norm)."""
    k = U.shape[1]
    X = np.zeros((k, 2))
    Y = np.zeros((k, 2))
    Xn = np.zeros((k, 2))
    G = np.zeros((k, 2))
    buf = np.zeros(k)
    col = np.zeros(k)
    t = 1.0
    gm = np.inf
    for it in range(1, max_iter + 1):
        obj_grad(U, F, q, Y, lam, G)
        gm = 0.0
        for c in range(2):
            for j in range(k):
                col[j] = Y[j, c] - G[j, c] / L
            proj_l1(col, radius, buf)
            for j in range(k):
                Xn[j, c] = col[j]
                a = abs(col[j] - Y[j, c]) * L
                if a > gm:
                    gm = a
        if gm <= tol:
            return Xn, it, True, gm
        dot = 0.0
        for c in range(2):
            for j in range(k):
                dot += (Y[j, c] - Xn[j, c]) * (Xn[j, c] - X[j, c])
        if dot > 0.0:
            t = 1.0
            for c in range(2):
                for j in range(k):
                    Y[j, c] = Xn[j, c]
        else:
            tn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            w = (t - 1.0) / tn
            for c in range(2):
                for j in range(k):
                    Y[j, c] = Xn[j, c] + w * (Xn[j, c] - X[j, c])
            t = tn
        for c in range(2):
            for j in range(k):
                X[j, c] = Xn[j, c]
    return X, max_iter, False, gm


@njit(cache=True, nogil=True)
def lin_off(U, W, D0, D):
    """D = D0 + U W (sequential)."""
    n, k = U.shape
    for i in range(n):
        dL = 0.0
        dS = 0.0
        for j in range(k):
            dL += U[i, j] * W[j, 0]
            dS += U[i, j] * W[j, 1]
        D[i, 0] = D0[i, 0] + dL
        D[i, 1] = D0[i, 1] + dS


def fit(U: np.ndarray, F: np.ndarray, q: np.ndarray, pp: dict) -> dict:
    """The small correction on the train rows. Raises FitNotConverged when the criterion of the config is not met."""
    lam, radius = float(pp["ridge"]), float(pp["l1_radius"])
    L = float(lipschitz(U, q, lam))
    W, it, ok, gm = solve(U, F, q, lam, radius, L, float(pp["tol"]), int(pp["max_iter"]))
    if not ok:
        raise FitNotConverged(f"small correction not converged: {it} iterations, mapping norm {gm:.3e}")
    l1 = [float(np.abs(W[:, c]).sum()) for c in range(2)]
    if max(l1) > radius + BOUND_TOL:
        raise RuntimeError(f"L1 constraint violated: {l1}")
    return {"W": W, "iters": int(it), "gm": float(gm), "L": L, "l1": l1}


# ------------------------------------------------------------------------------------------------ fold
class FrozenFold:
    """The frozen control forecast F_ctrl = F0 + D_X of one fold and the evaluation of a block Z by the small
    correction. `f` is the fold dict of metric5.Stage / mch.V5Fold (F0_tr, F0_v, ctrl, qtr, train, val, a, b, n_val,
    val_local); the reference is confirmed by reproducing the control sums before the arrays are used."""

    def __init__(self, f: dict, shifts: list, pp: dict):
        t0 = time.perf_counter()
        ct = f["ctrl"]
        self.f = f
        self.pp = pp
        self.fold = int(f["fold"])
        self.shifts = [int(d) for d in shifts]
        self.Dtr, self.Dv = np.ascontiguousarray(ct[9][-1]), np.ascontiguousarray(ct[10][-1])
        self.Ftr = np.ascontiguousarray(f["F0_tr"] + self.Dtr)
        self.Fv = np.ascontiguousarray(f["F0_v"] + self.Dv)
        self.L_train_control = float(gbdt5.ce_sum(self.Ftr, f["qtr"]))
        ref_tr = float(gbdt5.ce_sum_off(f["F0_tr"], self.Dtr, f["qtr"]))
        ref_v = float(gbdt5.ce_sum_off(f["F0_v"], self.Dv, f["qv"]))
        own_v = float(gbdt5.ce_sum(self.Fv, f["qv"]))
        self.ref_check = {"train_v5": ref_tr, "train_frozen": self.L_train_control, "val_v5": ref_v,
                          "val_frozen": own_v, "equal": bool(ref_tr == self.L_train_control and ref_v == own_v)}
        if not self.ref_check["equal"]:
            raise RuntimeError(f"fold {self.fold}: F0 + D_X does not reproduce the control sums {self.ref_check}")
        self.d_tr = np.empty(self.Ftr.shape[0])
        self.d_v = np.empty(self.Fv.shape[0])
        p_diff(self.Ftr, self.d_tr)
        p_diff(self.Fv, self.d_v)
        self.prep_s = time.perf_counter() - t0

    @classmethod
    def of(cls, vf, pp: dict):
        return cls(vf.f, vf.st.shifts[vf.f["fold"]], pp)

    def ctrl_hash(self) -> str:
        return metric5.sha([metric5.col_hash(self.Ftr), metric5.col_hash(self.Fv)])

    def eval(self, Z: np.ndarray, qv_list: list | None = None) -> dict:
        f = self.f
        Z = np.ascontiguousarray(Z, dtype=np.float64)
        tr = f["train"]
        a, b = f["a"], f["b"]
        nv = len(f["val"])
        qvs = [f["qv"]] if qv_list is None else qv_list
        Ztr = Z[tr]
        zm = ZMap(Ztr)
        out = {"fold": self.fold, "n": nv, "columns": int(Z.shape[1]), "components": zm.m, "inputs": 2 * zm.m,
               "dropped_constant": zm.constant, "dropped_duplicate": zm.duplicate}
        Lcs = [float(gbdt5.ce_sum_off(f["F0_v"], self.Dv, qv)) for qv in qvs]
        if zm.m == 0:
            out.update(status="EMPTY_Z" if Z.shape[1] == 0 else "NO_TRAIN_VARIATION", W=None, l1=[0.0, 0.0],
                       iters=0, max_abs_delta_train=0.0, ce_train=[self.L_train_control / len(tr)] * 2,
                       res=[{"L_control": Lc, "L": [Lc] * (metric5.N_SHIFTS + 1)} for Lc in Lcs])
            return out
        U = inputs(zm.transform(Ztr), self.d_tr)
        r = fit(U, self.Ftr, f["qtr"], self.pp)
        W = r["W"]
        Dt = np.empty((len(tr), 2))
        lin_off(U, W, np.zeros((len(tr), 2)), Dt)
        Cb = zm.transform(Z[a:b])
        Ds = []
        for d in [0] + self.shifts:
            zidx = (f["val_local"] - d) % f["n_val"]
            D = np.empty((nv, 2))
            lin_off(inputs(Cb[zidx], self.d_v), W, self.Dv, D)
            Ds.append(D)
        out.update(status="OK", W=W.tolist(), l1=r["l1"], iters=r["iters"], gm=r["gm"], lipschitz=r["L"],
                   at_bound=[bool(x >= float(self.pp["l1_radius"]) - 1e-9) for x in r["l1"]],
                   max_abs_delta_train=float(np.abs(Dt).max()),
                   ce_train=[self.L_train_control / len(tr), float(gbdt5.ce_sum_off(self.Ftr, Dt, f["qtr"])) / len(tr)],
                   res=[{"L_control": Lc, "L": [float(gbdt5.ce_sum_off(f["F0_v"], D, qv)) for D in Ds]}
                        for Lc, qv in zip(Lcs, qvs)])
        return out
