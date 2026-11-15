"""Rule-witness gain (`rule_witness_gain_v1`): port of the delivered research prototype `proba_repo.py`
(`enriched=True`; tests/data/rwg_prototype, archive SHA-256 1e70759c...9391) to reusable pieces
(instruction TRILEVELOPTTRADER_PROBA_METRYKI_NA_72_KONFIGURACJACH.md, docs/feature_rule_gain_trial_contract.md).

Notation: X = current BASE+ (complete, comparably scaled columns), Z = the whole block of one configuration,
q = soft FLAT / LONG / SHORT masses. One fold has three row groups in time order:

  a  discovery   (earliest part of the fold's train): ONE rule r in {-1, +1} is found here
  b  estimation  (later part of the train, split in time into b_fit | b_check): m(X) ~ E[q | X], h(X) ~ E[t | X]
  c  validation  per-minute contribution  g = sum_c [ q_c log1p(t_c) - m_c t_c - (q_c - m_c) h_c ],  t_c = amp_c r

The arithmetic follows the reference expression by expression (same operation order, same tie handling: first
maximum of the rule statistic, `np.argsort` tail for the 16 X-X interactions, first minimum of the binned losses), so
on the reference arrays the port reproduces the prototype to float64 round-off. Only the row layout differs: the
reference indexes full arrays, the port receives the a / b / c rows directly (every reference operation reads only
those rows). Nothing here knows about market scaling or missing values (featgen/rwg_adapter.py).

The statistic is a variational (Nguyen-Wainwright-Jordan type) witness evaluated with estimated conditional means:
nats per evaluated minute of this statistic, not a measured cross-entropy decrease of a Student, not a percentage
and not an exact amount of new information; with estimated means it may exceed the true information."""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

VERSION = "rwg-1.0"
RIDGE = 0.001          # relative ridge of every projection (x number of rows)
AMP_MAX = 0.8          # |amplitude| limit per class
PI_EPS = 0.0001        # added to the class means in the rule statistic / amplitude
N_BINS = 64            # single-column reconstruction: quantile bins of every X column
BIN_PRIOR = 2.0        # pseudo-count of the binned means (towards the b_fit mean of the rule)
TOP_XX = 16            # X-X sign interactions added to the design (chosen on a, per target)
VAR_FLOOR = 1e-12


class XPrep:
    """Everything of one fold that depends on X only (shared by teachers with the same rows, and by all candidates)."""

    def __init__(self, Xa: np.ndarray, Xb: np.ndarray, Xc: np.ndarray):
        self.na, self.nb, self.nc = len(Xa), len(Xb), len(Xc)
        if self.nb % 2:
            raise ValueError("the estimation part must split into two equal halves")
        self.p = p = Xa.shape[1]
        self.h = self.nb // 2
        med = np.median(Xa, axis=0)
        self.med = med
        self.sxa = np.where(Xa > med, 1., -1.)
        self.sxb = np.where(Xb > med, 1., -1.)
        self.sxc = np.where(Xc > med, 1., -1.)
        self.D0a = np.column_stack([np.ones(self.na), self.sxa, np.tanh(Xa), np.tanh(Xa * Xa - 1)])
        self.D0b = np.column_stack([np.ones(self.nb), self.sxb, np.tanh(Xb), np.tanh(Xb * Xb - 1)])
        self.D0c = np.column_stack([np.ones(self.nc), self.sxc, np.tanh(Xc), np.tanh(Xc * Xc - 1)])
        qs = np.arange(1, N_BINS) / N_BINS
        off = N_BINS * np.arange(p)
        edges = [np.quantile(Xb[:self.h, j], qs) for j in range(p)]          # bins fitted on b_fit only
        self.codes_b = np.column_stack([np.searchsorted(edges[j], Xb[:, j]) for j in range(p)]) + off
        self.codes_c = np.column_stack([np.searchsorted(edges[j], Xc[:, j]) for j in range(p)]) + off
        self.bf = self.codes_b[:self.h].ravel()
        self.counts = np.bincount(self.bf, minlength=N_BINS * p)
        self.tri = np.triu_indices(p, 1)


def _fact(Ds: np.ndarray):
    g = Ds.T @ Ds
    g.flat[::len(g) + 1] += RIDGE * len(Ds)
    return cho_factor(g)


class QPrep:
    """Everything of one fold that depends on X and q only (shared by all candidates and all shifts)."""

    def __init__(self, xp: XPrep, Qa: np.ndarray, Qb: np.ndarray, Qc: np.ndarray, enriched: bool = True):
        self.xp = xp
        self.Qc = Qc
        Da, Db, Dc = xp.D0a, xp.D0b, xp.D0c
        self.top = np.empty(0, np.int64)
        if enriched:
            qa = Qa - Qa.mean(0)
            tri = xp.tri
            strength = sum((((xp.sxa * qc[:, None]).T @ xp.sxa / xp.na)[tri]) ** 2 for qc in qa.T)
            top = np.argsort(strength)[-min(TOP_XX, len(strength)):]
            self.top = top
            i, j = tri[0][top], tri[1][top]
            Da = np.column_stack([Da, xp.sxa[:, i] * xp.sxa[:, j]])
            Db = np.column_stack([Db, xp.sxb[:, i] * xp.sxb[:, j]])
            Dc = np.column_stack([Dc, xp.sxc[:, i] * xp.sxc[:, j]])
        self.Db, self.Dc = Db, Dc
        self.fac = _fact(Db)
        self.res = Qa - Da @ cho_solve(_fact(Da), Da.T @ Qa)          # in-sample residual of q on the discovery part
        self.M = Dc @ cho_solve(self.fac, Db.T @ Qb)                   # m(X) on validation, fitted on all of b
        self.pi = Qa.mean(0)
        Dfit = Db[:xp.h]
        self.cf = cho_factor(Dfit.T @ Dfit + RIDGE * len(Dfit) * np.eye(Dfit.shape[1]))
        self.design_columns = int(Db.shape[1])


def evaluate(qp: QPrep, Za: np.ndarray, Zb: np.ndarray, Zc: np.ndarray, Zshift: list[np.ndarray],
             rows: bool = False, extra_Qc: list[np.ndarray] | None = None) -> dict:
    """One configuration (the whole block Z) on one fold: the rule found on a, means on b, contributions on c for
    the true minutes and for every shifted Z (thresholds, amplitudes, m and h frozen; the rule value recomputed with
    the receiver's X). Sums are over the evaluated minutes; an empty block gives exact zeros.

    Optional outputs (the stored fields and their arithmetic are unchanged): `rows` adds `g_rows` = the per-minute
    contributions of the true minutes (their sum is g_sum[0]); `extra_Qc` adds `extra` = for every alternative
    validation target (same rows, same frozen rule / amplitude / m / h) the list of per-minute contribution arrays
    of the true and the shifted Z."""
    xp = qp.xp
    k = Za.shape[1]
    ns = len(Zshift)
    if k == 0:
        opt = {"g_rows": np.zeros(xp.nc)} if rows else {}
        if extra_Qc is not None:
            opt["extra"] = [[np.zeros(xp.nc) for _ in range(ns + 1)] for _ in extra_Qc]
        return {**opt, "status": "EMPTY_Z", "n": xp.nc, "g_sum": [0.0] * (ns + 1), "g_mean": [0.0] * (ns + 1),
                "rules": 0}
    na, p, h = xp.na, xp.p, xp.h
    th = np.median(Za, axis=0)
    hi = np.max(Za, axis=0)
    lo = np.min(Za, axis=0)
    th = np.where((th == hi) & (hi > lo), (hi + lo) / 2, th)
    W = np.where(Za > th, 1., -1.)
    ii, jj = np.triu_indices(k, 1)
    vv = []
    for rc in qp.res.T:
        J = (W * rc[:, None]).T @ xp.sxa / na
        u = W.T @ rc / na
        pair = ((W * rc[:, None]).T @ W / na)[ii, jj]
        vv.append(np.r_[u, J.ravel(), pair])
    v = np.array(vv).T
    pi = qp.pi
    stat = (v * v / (pi + PI_EPS)).sum(1)
    ix = int(np.argmax(stat))
    nu, nj = k, k * p
    if ix < nu:
        kind, cz, cx = "z", (ix,), None
    elif ix < nu + nj:
        i, j = np.unravel_index(ix - nu, (k, p))
        kind, cz, cx = "zx", (int(i),), int(j)
    else:
        t = ix - nu - nj
        kind, cz, cx = "zz", (int(ii[t]), int(jj[t])), None

    def rule(V, sx):
        Wv = np.where(V > th, 1., -1.)
        if kind == "z":
            return Wv[:, cz[0]]
        if kind == "zx":
            return Wv[:, cz[0]] * sx[:, cx]
        return Wv[:, cz[0]] * Wv[:, cz[1]]

    rb, rc_ = rule(Zb, xp.sxb), rule(Zc, xp.sxc)
    amp = np.clip(v[ix] / (pi + PI_EPS), -AMP_MAX, AMP_MAX)
    H = qp.Dc @ cho_solve(qp.fac, qp.Db.T @ rb)
    rfit, rchk = rb[:h], rb[h:]
    Tbc = qp.Db[h:] @ cho_solve(qp.cf, qp.Db[:h].T @ rfit)
    av = (np.bincount(xp.bf, weights=np.repeat(rfit, p), minlength=N_BINS * p) + BIN_PRIOR * rfit.mean()) \
        / (xp.counts + BIN_PRIOR)
    losses = ((av[xp.codes_b[h:]] - rchk[:, None]) ** 2).mean(0)
    i = int(np.argmin(losses))
    lossr = float(np.mean((Tbc - rchk) ** 2))
    binned = bool(losses[i] < lossr)
    if binned:
        H = av[xp.codes_c[:, i]]
    var = float(np.var(rchk))
    temper = min(1., min(lossr, float(losses[i])) / max(var, VAR_FLOOR))
    amp = amp * temper
    M = qp.M

    def gain(rr, Qc=qp.Qc):
        t = amp * rr[:, None]
        hh = amp * H[:, None]
        return (Qc * np.log1p(t) - M * t - (Qc - M) * hh).sum(1)

    rcs = [rc_] + [rule(Zs, xp.sxc) for Zs in Zshift]
    gs = [gain(rr) for rr in rcs]
    opt = {}
    if rows:
        opt["g_rows"] = gs[0]
    if extra_Qc is not None:
        opt["extra"] = [[gain(rr, Q) for rr in rcs] for Q in extra_Qc]
    return {**opt, "status": "OK", "n": xp.nc, "g_sum": [float(g.sum()) for g in gs], "g_mean": [float(np.mean(g)) for g in gs],
            "g_sq": [float((g * g).sum()) for g in gs],
            "rule": {"kind": kind, "z": list(cz), "x": cx, "index": ix}, "rules": int(len(stat)),
            "stat": float(stat[ix]), "amp_raw": [float(x) for x in np.clip(v[ix] / (pi + PI_EPS), -AMP_MAX, AMP_MAX)],
            "amp": [float(x) for x in amp], "temper": float(temper), "h_source": f"bin:{i}" if binned else "ridge",
            "loss_ridge": lossr, "loss_bin": float(losses[i]), "var_rule": var,
            "rule_mean_val": float(rc_.mean())}


def combine(per_fold: list[dict]) -> dict:
    """G_j = sum of the minute contributions of all folds / evaluated minutes (j = 0 true, 1..3 shifted);
    score = G_0 - max(0, G_1, G_2, G_3), applied once after the aggregation. Negative values are kept."""
    n = int(sum(r["n"] for r in per_fold))
    ns = len(per_fold[0]["g_sum"])
    G = [float(sum(r["g_sum"][j] for r in per_fold) / n) for j in range(ns)]
    pen = max(0.0, *G[1:]) if ns > 1 else 0.0
    st = sorted({r["status"] for r in per_fold})
    return {"G": G, "raw": G[0], "penalty": pen, "score": G[0] - pen, "n_eval": n,
            "status": st[0] if len(st) == 1 else "+".join(st)}
