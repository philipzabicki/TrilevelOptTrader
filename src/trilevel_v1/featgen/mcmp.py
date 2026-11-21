"""Engine of the experimental comparison of incremental feature scores (configs/feature_metric_comparison_v1.json,
docs/feature_metric_comparison_contract.md; instruction 2026-11-14 NAPRAWA_LUK sections 7-10, 14).

Notation: X = current BASE+ (context), Z = the whole block of one generator configuration, q = the stored soft
FLAT / LONG / SHORT masses. Both methods use the same folds (v5 expanding), the same stratified train / validation
samples, the same shared encoding and the same three circular validation shifts of Z.

  Method A  soft_knn_loggain_v1: k nearest train rows in the encoded X space and in [X, Z] (d2 = 0.5 d2_X + 0.5 d2_Z);
            p_c = (sum_w q_ic + alpha pi_c) / (sum_w sum_d q_id + alpha); validation CE of p(X) and p(X, Z_j);
            s_j = (L_X - L_XZj) / L_X, score_A = s_0 - max(0, s_1, s_2, s_3). A non-parametric probability
            estimator: an approximation of the conditional CE gain, not an exact information measure.
  Method B  conditional_kernel_soft_v1: ridge residuals of q and of random Fourier features of [X, Z] after the
            linear + random-feature representation of X; T = ||cov(R_psi, R_q)||_F^2 / (s_psi s_q) (validation
            covariance, train scales); score_B = T_0 - max(0, T_1, T_2, T_3). An experimental dependence score: not a
            CE decrease, not an exact CMI and not a significance test.
  v5        the unchanged tree metric (metric5.Stage) on the same samples / shifts, as a diagnostic point.

Empty Z (or Z without a non-constant train column) has score 0 exactly in every method (no pseudo test)."""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

from . import metric5

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "feature_metric_comparison_v1.json"
VERSION = "mcmp-1.0"
N_SHIFTS = 3


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def rng_from(material: dict) -> np.random.Generator:
    h = hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode()).digest()
    return np.random.default_rng(np.random.SeedSequence([int.from_bytes(h[i:i + 4], "little") for i in range(0, 16, 4)]))


# ------------------------------------------------------------------------------------------------ sampling
def strat_sample(rows: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """m rows uniform in time: consecutive equal-count strata, one row drawn per stratum (all rows if fewer)."""
    rows = np.asarray(rows, np.int64)
    if rows.size <= m:
        return rows.copy()
    e = np.linspace(0, rows.size, m + 1).astype(np.int64)
    pick = e[:-1] + np.floor(rng.random(m) * (e[1:] - e[:-1])).astype(np.int64)
    return rows[pick]


def sequence_sample(rows: np.ndarray, minutes: int, width: int, rng: np.random.Generator) -> np.ndarray:
    """Sample whole disjoint sequences from chronological runs of eligible minute indices."""
    if minutes <= 0 or width <= 0 or minutes % width:
        raise ValueError("sample minutes must be a positive multiple of the sequence length")
    rows = np.asarray(rows, np.int64)
    boundaries = np.r_[0, np.flatnonzero(np.diff(rows) != 1) + 1, rows.size]
    lengths = np.diff(boundaries)
    complete = lengths >= width
    sizes, tail = np.divmod(lengths[complete], width)
    wanted = minutes // width
    if sizes.sum() < wanted:
        raise ValueError(f"need {wanted} complete sequences of {width} minutes, have {sizes.sum()}")
    # Place disjoint blocks inside each run, with an offset drawn from its unused minutes.
    starts = rows[boundaries[:-1][complete]] + rng.integers(tail + 1)
    preceding = np.cumsum(sizes) - sizes
    offsets = np.arange(sizes.sum()) - np.repeat(preceding, sizes)
    candidates = np.repeat(starts, sizes) + width * offsets
    selected = strat_sample(candidates, wanted, rng)
    return (selected[:, None] + np.arange(width)).ravel()


def make_folds(mask: np.ndarray, edges: np.ndarray, n_train: int, n_val: int, seed: int, teacher: str,
               *, sequence_minutes: int | None = None) -> list[dict]:
    idx = np.arange(mask.size)
    rule = "mcmp-sample-1.0" if sequence_minutes is None else "mcmp-sequence-v1"

    def sample(rows, size, fold, part):
        material = {"rule": rule, "seed": seed, "teacher": teacher, "fold": fold, "part": part, "size": size}
        if sequence_minutes is None:
            return strat_sample(rows, size, rng_from(material))
        material["sequence_minutes"] = sequence_minutes
        return sequence_sample(rows, size, sequence_minutes, rng_from(material))

    out = []
    for k in range(1, len(edges) - 1):
        a, b = int(edges[k]), int(edges[k + 1])
        tr_all = np.flatnonzero(mask & (idx >= edges[0]) & (idx < a))
        v_all = np.flatnonzero(mask[a:b]) + a
        tr = sample(tr_all, n_train, k, "train")
        v = sample(v_all, n_val, k, "val")
        out.append({"fold": k, "train": tr, "val": v, "a": a, "b": b, "n_val": b - a,
                    "train_allowed": int(tr_all.size), "val_allowed": int(v_all.size)})
    return out


def shift_plan(folds: list[dict], teacher: str, context: str, base_seed: int = 37) -> dict:
    return {f["fold"]: metric5.fold_shifts(f["n_val"], {"rule": "mcmp-shift-1.0", "base_seed": base_seed,
                                                        "teacher": teacher, "context": context, "fold": f["fold"]})
            for f in folds}


def shifted_rows(v: np.ndarray, a: int, n_val: int, d: int) -> np.ndarray:
    """Z_j[r] = Z[a + ((r - a - d) mod n_val)] for the evaluated validation rows r."""
    return a + ((v - a - d) % n_val)


# ------------------------------------------------------------------------------------------------ encoding
class Encoder:
    """Shared encoding fitted on train rows: mid-rank transform (continuous), one-hot (categorical), u = 0.5 + missing
    indicator coordinate for missing values; every column scaled to unit mean pairwise squared distance on train."""

    def __init__(self, Xtr: np.ndarray, names: list[str], categorical=("day_of_week",)):
        self.cols = []
        Xtr = np.asarray(Xtr, np.float64)
        for j in range(Xtr.shape[1]):
            x = Xtr[:, j]
            miss = np.isnan(x)
            spec = {"j": j, "miss": bool(miss.any())}
            if names[j] in categorical:
                spec["kind"] = "cat"
                spec["levels"] = np.unique(x[~miss]).astype(np.float64)
            else:
                spec["kind"] = "rank"
                spec["sorted"] = np.sort(x[~miss])
            c = self._coords(spec, x)
            var = c.var(axis=0) if c.shape[0] else np.zeros(c.shape[1])
            E = 2.0 * float(var.sum())
            if not E > 0.0:
                spec["kind"] = "const"
                spec["dims"] = 0
            else:
                spec["scale"] = 1.0 / math.sqrt(E)
                spec["dims"] = c.shape[1]
            self.cols.append(spec)
        self.k_eff = sum(1 for s in self.cols if s["kind"] != "const")
        self.dims = sum(s["dims"] for s in self.cols)
        self.constant = sum(1 for s in self.cols if s["kind"] == "const")

    @staticmethod
    def _coords(spec, x):
        miss = np.isnan(x)
        if spec["kind"] == "cat":
            lv = spec["levels"]
            c = (x[:, None] == lv[None, :]).astype(np.float64)
        else:
            s = spec["sorted"]
            nf = s.size
            if nf == 0:
                u = np.full(x.size, 0.5)
            else:
                xx = np.where(miss, 0.0, x)
                u = (np.searchsorted(s, xx, "left") + np.searchsorted(s, xx, "right")) / (2.0 * nf)
                u[miss] = 0.5
            c = u[:, None]
        if spec["miss"]:
            c = np.hstack([c, miss[:, None].astype(np.float64)])
        return c

    def transform(self, X: np.ndarray, weight: float = 1.0) -> np.ndarray:
        """Coordinates whose squared Euclidean distance = weight * mean contribution over the non-constant columns."""
        X = np.asarray(X, np.float64)
        out = np.empty((X.shape[0], self.dims))
        p = 0
        g = math.sqrt(weight / self.k_eff) if self.k_eff else 0.0
        for s in self.cols:
            if s["kind"] == "const":
                continue
            c = self._coords(s, X[:, s["j"]])
            out[:, p:p + s["dims"]] = c * (s["scale"] * g)
            p += s["dims"]
        return np.ascontiguousarray(out)


# ------------------------------------------------------------------------------------------------ kernels
@njit(parallel=True, cache=True)
def sqdist(A, B, out):
    """out[i, t] = ||A_i - B_t||^2 (exact float64 loop: identical rows give exactly 0, symmetric ties)."""
    nv, ntr, d = A.shape[0], B.shape[0], A.shape[1]
    for i in prange(nv):
        for t in range(ntr):
            s = 0.0
            for c in range(d):
                x = A[i, c] - B[t, c]
                s += x * x
            out[i, t] = s


@njit(parallel=True, cache=True)
def knn_ce(DX, wx, Av, Btr, wz, k, Qtr, prior, alpha, Qv, ce_out, ties_out):
    """Validation CE of the soft k-NN estimate with d = wx * DX + wz * ||Av_i - Btr_t||^2; fractional weights for the
    rows tied at the k-th distance."""
    nv, ntr, dz = DX.shape[0], DX.shape[1], Av.shape[1]
    kk = min(k, ntr)
    for i in prange(nv):
        d = np.empty(ntr)
        for t in range(ntr):
            s = 0.0
            for c in range(dz):
                x = Av[i, c] - Btr[t, c]
                s += x * x
            d[t] = wx * DX[i, t] + wz * s
        part = np.partition(d, kk - 1)
        dk = part[kk - 1]
        nl = 0
        ne = 0
        for t in range(ntr):
            if d[t] < dk:
                nl += 1
            elif d[t] == dk:
                ne += 1
        wf = (kk - nl) / ne
        a0 = 0.0
        a1 = 0.0
        a2 = 0.0
        m = 0.0
        for t in range(ntr):
            if d[t] < dk:
                w = 1.0
            elif d[t] == dk:
                w = wf
            else:
                continue
            a0 += w * Qtr[t, 0]
            a1 += w * Qtr[t, 1]
            a2 += w * Qtr[t, 2]
            m += w * (Qtr[t, 0] + Qtr[t, 1] + Qtr[t, 2])
        den = m + alpha
        p0 = (a0 + alpha * prior[0]) / den
        p1 = (a1 + alpha * prior[1]) / den
        p2 = (a2 + alpha * prior[2]) / den
        ce_out[i] = -(Qv[i, 0] * math.log(p0) + Qv[i, 1] * math.log(p1) + Qv[i, 2] * math.log(p2))
        ties_out[i] = ne


def soft_prior(Qtr: np.ndarray, pseudo: float) -> np.ndarray:
    s = Qtr.sum(axis=0)
    return (s + pseudo) / (s.sum() + 3.0 * pseudo)


def ce_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Soft cross-entropy per row, -sum_c q_c log p_c (reference helper for tests)."""
    return -(Q * np.log(P)).sum(axis=1)


# ------------------------------------------------------------------------------------------------ fold preparation
class FoldPrep:
    """Everything of one (context X, teacher q, fold sample) shared by the candidates."""

    def __init__(self, X: np.ndarray, names: list[str], q: np.ndarray, fold: dict, shifts: list[int],
                 categorical=("day_of_week",)):
        self.f = fold
        self.tr, self.v = fold["train"], fold["val"]
        self.a, self.n_val = fold["a"], fold["n_val"]
        self.shifts = list(shifts)
        self.Qtr = np.ascontiguousarray(q[self.tr], np.float64)
        self.Qv = np.ascontiguousarray(q[self.v], np.float64)
        t0 = time.perf_counter()
        self.encX = Encoder(X[self.tr], names, categorical)
        self.CXtr = self.encX.transform(X[self.tr])
        self.CXv = self.encX.transform(X[self.v])
        self.categorical = categorical
        self.t_encode = time.perf_counter() - t0
        self.A = {}
        self.B = {}
        self.timing = {"encode_s": self.t_encode}

    def z_coords(self, Z: np.ndarray, znames: list[str]):
        """Encoded Z (train, list of the 4 validation variants); None if Z has no non-constant train column."""
        enc = Encoder(Z[self.tr], znames, self.categorical)
        if enc.k_eff == 0:
            return None
        ztr = enc.transform(Z[self.tr])
        zv = [enc.transform(Z[self.v])]
        for d in self.shifts:
            zv.append(enc.transform(Z[shifted_rows(self.v, self.a, self.n_val, d)]))
        return ztr, zv, enc

    # ---- method A
    def prep_a(self, k: int, alpha: float, pseudo: float) -> dict:
        key = (k, alpha, pseudo)
        if key in self.A:
            return self.A[key]
        t0 = time.perf_counter()
        if "DX" not in self.A:
            DX = np.empty((self.v.size, self.tr.size))
            sqdist(self.CXv, self.CXtr, DX)
            self.A["DX"] = DX
        prior = soft_prior(self.Qtr, pseudo)
        ce = np.empty(self.v.size)
        ties = np.empty(self.v.size, np.int64)
        knn_ce(self.A["DX"], 1.0, np.empty((self.v.size, 0)), np.empty((self.tr.size, 0)), 0.0, k, self.Qtr, prior,
               alpha, self.Qv, ce, ties)
        r = {"prior": prior, "L_X": float(ce.sum()), "ties_X": int((ties > 1).sum()), "k": k, "alpha": alpha,
             "small_train": bool(self.tr.size < k), "seconds": time.perf_counter() - t0}
        self.A[key] = r
        self.timing[f"prep_a_k{k}_s"] = r["seconds"]
        return r

    def eval_a(self, zc, k: int, alpha: float, pseudo: float) -> dict:
        pa = self.prep_a(k, alpha, pseudo)
        if zc is None:
            return {"L_X": pa["L_X"], "L": [pa["L_X"]] * (N_SHIFTS + 1), "status": "EMPTY_Z", "n_val": int(self.v.size)}
        ztr, zv, _ = zc
        L, ties = [], []
        ce = np.empty(self.v.size)
        tt = np.empty(self.v.size, np.int64)
        for zj in zv:
            knn_ce(self.A["DX"], 0.5, zj, ztr, 0.5, k, self.Qtr, pa["prior"], alpha, self.Qv, ce, tt)
            L.append(float(ce.sum()))
            ties.append(int((tt > 1).sum()))
        return {"L_X": pa["L_X"], "L": L, "status": "SMALL_TRAIN" if pa["small_train"] else "OK",
                "n_val": int(self.v.size), "ties_rows": ties}

    # ---- method B
    def prep_b(self, dx: int, ridge: float, seed: int, ctx: str) -> dict:
        key = (dx, ridge, seed)
        if key in self.B:
            return self.B[key]
        t0 = time.perf_counter()
        rng = rng_from({"rule": "mcmp-rff-1.0", "seed": seed, "context": ctx, "fold": self.f["fold"], "part": "X"})
        sig = pair_median(self.CXtr, rng)
        W = rng.standard_normal((self.CXtr.shape[1], dx)) / sig if sig > 0 else np.zeros((self.CXtr.shape[1], dx))
        b = rng.uniform(0.0, 2.0 * np.pi, dx)
        Ptr = np.hstack([self.CXtr, rff(self.CXtr, W, b)])
        Pv = np.hstack([self.CXv, rff(self.CXv, W, b)])
        mu, sd = Ptr.mean(axis=0), Ptr.std(axis=0)
        keep = sd > 0
        Ptr = (Ptr[:, keep] - mu[keep]) / sd[keep]
        Pv = (Pv[:, keep] - mu[keep]) / sd[keep]
        n, p = Ptr.shape
        lam = ridge * n                           # = ridge * tr(Phi'Phi) / p for standardised columns
        G = Ptr.T @ Ptr + lam * np.eye(p)
        M = np.linalg.solve(G, Ptr.T)              # (p, n_train) hat factor, shared by every candidate
        qm = self.Qtr.mean(axis=0)
        Qc = self.Qtr - qm
        Aq = M @ Qc
        Rq_tr = Qc - Ptr @ Aq
        Rq_v = (self.Qv - qm) - Pv @ Aq
        # exactly constant train target -> no variation (never a float residue of ~1e-33 used as a scale)
        s_q = 0.0 if np.all(self.Qtr == self.Qtr[0]) else float((Rq_tr ** 2).sum(axis=1).mean())
        r = {"Ptr": Ptr, "Pv": Pv, "M": M, "Rq_v": Rq_v - Rq_v.mean(axis=0), "s_q": s_q, "sigma_x": sig, "p": int(p),
             "dropped": int((~keep).sum()), "seconds": time.perf_counter() - t0}
        self.B[key] = r
        self.timing[f"prep_b_{dx}_{ridge}_{seed}_s"] = r["seconds"]
        return r

    def eval_b(self, zc, dx: int, dxz: int, ridge: float, seed: int, ctx: str, cand: str) -> dict:
        pb = self.prep_b(dx, ridge, seed, ctx)
        nv = int(self.v.size)
        if zc is None:
            return {"T": [0.0] * (N_SHIFTS + 1), "status": "EMPTY_Z", "n_val": nv}
        ztr, zv, _ = zc
        h = math.sqrt(0.5)
        Jtr = np.hstack([h * self.CXtr, h * ztr])
        rng = rng_from({"rule": "mcmp-rff-1.0", "seed": seed, "context": ctx, "fold": self.f["fold"], "part": "XZ",
                        "candidate": cand})
        sig = pair_median(Jtr, rng)
        W = rng.standard_normal((Jtr.shape[1], dxz)) / sig if sig > 0 else np.zeros((Jtr.shape[1], dxz))
        b = rng.uniform(0.0, 2.0 * np.pi, dxz)
        Str = rff(Jtr, W, b)
        sm = Str.mean(axis=0)
        Sc = Str - sm
        Bc = pb["M"] @ Sc
        Rs_tr = Sc - pb["Ptr"] @ Bc
        s_s = 0.0 if np.all(Str == Str[0]) else float((Rs_tr ** 2).sum(axis=1).mean())
        if not (pb["s_q"] > 0 and s_s > 0):
            return {"T": [0.0] * (N_SHIFTS + 1), "status": "NO_VARIATION", "n_val": nv, "s_q": pb["s_q"], "s_psi": s_s}
        T, s_val = [], []
        for zj in zv:
            Sv = rff(np.hstack([h * self.CXv, h * zj]), W, b) - sm
            Rs_v = Sv - pb["Pv"] @ Bc
            Rs_v -= Rs_v.mean(axis=0)
            C = Rs_v.T @ pb["Rq_v"] / nv
            T.append(float((C ** 2).sum() / (s_s * pb["s_q"])))
            s_val.append(float((Rs_v ** 2).sum(axis=1).mean()))     # diagnostic only (validation residual scale)
        return {"T": T, "status": "OK", "n_val": nv, "s_q": pb["s_q"], "s_psi": s_s, "sigma_xz": sig,
                "sigma_x": pb["sigma_x"], "s_psi_val": s_val, "s_q_val": float((pb["Rq_v"] ** 2).sum(axis=1).mean())}


def rff(C: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    return math.sqrt(2.0 / W.shape[1]) * np.cos(C @ W + b)


def pair_median(C: np.ndarray, rng: np.random.Generator, n_pairs: int = 2000) -> float:
    """Median of the positive Euclidean distances of n_pairs deterministic random train pairs (0 if none)."""
    n = C.shape[0]
    if n < 2:
        return 0.0
    i = rng.integers(0, n, n_pairs)
    j = rng.integers(0, n, n_pairs)
    d = np.sqrt(((C[i] - C[j]) ** 2).sum(axis=1))
    d = d[d > 0]
    return float(np.median(d)) if d.size else 0.0


# ------------------------------------------------------------------------------------------------ combination
def combine_a(per_fold: list[dict]) -> dict:
    LX = float(sum(r["L_X"] for r in per_fold))
    L = [float(sum(r["L"][j] for r in per_fold)) for j in range(N_SHIFTS + 1)]
    n = int(sum(r["n_val"] for r in per_fold))
    out = {"L_X": LX, "L": L, "dL": [LX - x for x in L], "n_eval": n}
    if all(r["status"] == "EMPTY_Z" for r in per_fold):
        out.update(status="EMPTY_Z", s=[0.0] * (N_SHIFTS + 1), raw=0.0, penalty=0.0, score=0.0)
        return out
    if not LX > 0:
        out.update(status="LX_ZERO", s=None, raw=None, penalty=None, score=None)
        return out
    s = [(LX - x) / LX for x in L]
    pen = max(0.0, *s[1:])
    out.update(status="OK", s=s, raw=s[0], penalty=pen, score=s[0] - pen)
    return out


def combine_b(per_fold: list[dict]) -> dict:
    n = np.array([r["n_val"] for r in per_fold], float)
    T = [float(np.sum(n * np.array([r["T"][j] for r in per_fold])) / n.sum()) for j in range(N_SHIFTS + 1)]
    st = sorted({r["status"] for r in per_fold})
    pen = max(0.0, *T[1:])
    return {"T": T, "raw": T[0], "penalty": pen, "score": T[0] - pen, "n_eval": int(n.sum()),
            "status": st[0] if len(st) == 1 else "+".join(st)}


# ------------------------------------------------------------------------------------------------ v5 diagnostic
def v5_stage(sid: str, q: np.ndarray, mask: np.ndarray, folds: list[dict], shifts: dict, X: np.ndarray,
             names: list[str], v5cfg: dict, log=print):
    """metric5.Stage of the unchanged v5 metric on the given samples (train / val rows replaced by the samples)."""
    t = metric5.Teacher.from_arrays(sid, q, mask, v5cfg)
    t.folds = [{"fold": f["fold"], "train": f["train"], "val_block": (f["a"], f["b"]), "val": f["val"]} for f in folds]
    t.signature = dict(t.signature, sample=sha([[int(x) for x in f["train"][:50]] for f in folds]))
    st = metric5.Stage(t, X, names, v5cfg, cache_dir=None, log=log)
    st.shifts = {int(k): list(v) for k, v in shifts.items()}
    return st
