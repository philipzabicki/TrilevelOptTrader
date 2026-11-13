"""Joint ordered shift inference of the position changes of a source path (contract §9–§11, user approval 2026-11-13).

Family of schedules: the source order and kinds of the M changes are kept; change k moves to T_k in its domain
D_k = {u_k + d : d in [d_min, d_max]} ∩ [1, L] ∩ executable minutes (costs_v1 exe_ok: settlement and fee-uncertain
minutes included; no teacher mask, no K / h_min / epsilon), and T_1 < T_2 < ... < T_M (strict: two changes never
share an open; a reversal is ONE change with two fills on one open). The source schedule (all shifts 0) must be a
valid member (witness); otherwise a concrete error is raised, never a fallback.

Score (continuous_shift_score_v2): G(T) = sum over the trades of log m(entry, exit, side); the trade between the
changes k and k + 1 with side s_k != 0 is the pair factor g_k(T_k, T_{k+1}) (both fees once, interior funding signed,
boundary funding min(-s F, 0) per unit); a FLAT segment gives 0; an open position after the last change is valued
at close[L] (mtm_v2, no exit fee). The start is FLAT (every stored reference starts FLAT).

    P(T) = exp[(G(T) - G_source) / tau] / Z        tau explicit (no default here; config: approved 0.001)

Forward-backward over the chain of pair factors gives the marginals rho_k(c) = P(T_k = c) and the pair marginals
xi_k(a, b) = P(T_k = a, T_{k+1} = b) — a sum over ALL ordered schedules, not a max / Viterbi path. Log space with
per-layer normalisation (log-sum-exp) and compensated (Neumaier) sums of the log normalisers; float64, no fastmath.
Factors are relative to the source pair (g - g_source) / tau: G_source cancels in Z.

Labels: decision row t -> position after the open of t + 1, p = t + 1:

    q_p(c) = sum over segments k of [class(s_k) = c] * P(T_k <= p < T_{k+1})

with T_0 = -inf (side s_0) and T_{M+1} = +inf. P(T_k <= p < T_{k+1}) is built from the pair marginals by sums of
non-negative terms only (no difference of CDFs -> non-negative by construction); it equals
q = onehot(s_0) + sum_k F_k(p) (onehot(s_k) - onehot(s_{k-1})). Cost O(M * B^2 + N), B = d_max - d_min + 1; pair
factors O(1) each from prefix sums. Pair tensors can be processed in chunks of transitions (then recomputed in the
backward pass); chunks, thread count and repeats give bitwise identical results (the message passes are sequential,
the pair evaluation is independent per transition)."""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit, prange

from . import shift_profiles as SP
from .costs_v1 import MODE_PROD_V2, SCORING_POLICY_V2, CostArrays
from .soft_labels import _check_tau, side_class

METHOD = "joint_ordered_shift_forward_backward_v1"
LABELS = "soft_position_labels_joint_marginals_v1"
POLICY = SCORING_POLICY_V2

# domain status of a moment (shared codes with shift_profiles)
D_IN, D_OUT_OF_HORIZON, D_NO_DATA, D_RESTRICTED = 0, 1, 2, 3
DOMAIN_STATUS_NAMES = ("IN_DOMAIN", "OUT_OF_HORIZON", "NO_DATA", "RESTRICTED_DIAGNOSTIC")
# pair counters (per transition)
C_OK, C_ORDER, C_UNPRICED, C_NONPOS, C_NONFINITE = 0, 1, 2, 3, 4
PAIR_COUNT_NAMES = ("priced_ok", "order_rejected", "unpriced_funding", "nonpositive_multiplier", "nonfinite")


class JointFamilyError(ValueError):
    """The family cannot be priced / is empty / the source schedule is not a valid member."""


# ------------------------------------------------------------------------------------------------ kernels
@njit(cache=True, inline="always")
def _nadd(st, x):
    """Neumaier compensated running sum: st = [sum, compensation]."""
    s = st[0]
    t = s + x
    if abs(s) >= abs(x):
        st[1] += (s - t) + x
    else:
        st[1] += (x - t) + s
    st[0] = t


@njit(cache=True)
def _lse(v):
    mx = -np.inf
    for i in range(v.shape[0]):
        if v[i] > mx:
            mx = v[i]
    if mx == -np.inf:
        return -np.inf
    s = 0.0
    for i in range(v.shape[0]):
        if v[i] != -np.inf:
            s += np.exp(v[i] - mx)
    return mx + np.log(s)


@njit(cache=True)
def _log_factor(a, b, s, term, L, o, c, fee, Fm, Gp, Up, comp):
    """(code, log m) of the trade entry a, exit b (or terminal valuation), side s under the v2 boundary rule."""
    code = SP._trade(a, b, float(s), term, False, False, L, o, c, fee, Fm, Gp, Up, MODE_PROD_V2, comp)
    if code != 0:
        return code, np.nan
    return 0, np.log(comp[4])


@njit(cache=True, parallel=True)
def _pairs(t0, t1, u, side, dmin, dom, gsrc, tau, L, o, c, fee, Fm, Gp, Up, W, cnt):
    """W[i, x, y] = (g_t(a_x, b_y) - g_t(source)) / tau for the transitions t = t0 + i (between the changes t and
    t + 1, side = side after change t); -inf for a pair outside the family. cnt[t] counts the pair outcomes."""
    B = dom.shape[1]
    for i in prange(t1 - t0):
        t = t0 + i
        comp = np.empty(5)
        s = side[t]
        n_ok = 0
        n_ord = 0
        n_unp = 0
        n_np = 0
        n_nf = 0
        for x in range(B):
            for y in range(B):
                W[i, x, y] = -np.inf
            if not dom[t, x]:
                continue
            a = u[t] + dmin + x
            for y in range(B):
                if not dom[t + 1, y]:
                    continue
                b = u[t + 1] + dmin + y
                if b <= a:
                    n_ord += 1
                    continue
                if s == 0:
                    W[i, x, y] = 0.0
                    n_ok += 1
                    continue
                code, lg = _log_factor(a, b, s, False, L, o, c, fee, Fm, Gp, Up, comp)
                if code == 0:
                    W[i, x, y] = (lg - gsrc[t]) / tau
                    n_ok += 1
                elif code == 6:
                    n_unp += 1
                elif code == 7:
                    n_np += 1
                else:
                    n_nf += 1
        cnt[t, 0] = n_ok
        cnt[t, 1] = n_ord
        cnt[t, 2] = n_unp
        cnt[t, 3] = n_np
        cnt[t, 4] = n_nf


@njit(cache=True)
def _forward(t0, t1, W, alpha, la, A, ast):
    """alpha[t + 1] from alpha[t] for t in [t0, t1) (normalised rows, log normaliser la, compensated cumsum A).
    Returns -1, or the first layer with no reachable moment."""
    B = alpha.shape[1]
    tmp = np.empty(B)
    for i in range(t1 - t0):
        t = t0 + i
        for y in range(B):
            mx = -np.inf
            for x in range(B):
                v = alpha[t, x] + W[i, x, y]
                if v > mx:
                    mx = v
            if mx == -np.inf:
                tmp[y] = -np.inf
                continue
            s = 0.0
            for x in range(B):
                v = alpha[t, x] + W[i, x, y]
                if v != -np.inf:
                    s += np.exp(v - mx)
            tmp[y] = mx + np.log(s)
        cc = _lse(tmp)
        if cc == -np.inf:
            return t + 1
        for y in range(B):
            alpha[t + 1, y] = tmp[y] - cc
        la[t + 1] = cc
        _nadd(ast, cc)
        A[t + 1] = ast[0] + ast[1]
    return -1


@njit(cache=True)
def _segment(a0, b0, xi, R, cls, L, q):
    """Add P(T_k <= p < T_{k+1}) of one transition to q[p - 1, cls] for p in [1, L]. a_x = a0 + x, b_y = b0 + y.
    Only sums of non-negative terms (suffix sums of xi over y, then sums over x)."""
    B = xi.shape[0]
    for x in range(B):
        acc = 0.0
        R[x, B] = 0.0
        for y in range(B - 1, -1, -1):
            acc += xi[x, y]
            R[x, y] = acc
    total = 0.0
    for x in range(B):
        total += R[x, 0]
    p_lo = max(a0, 1)
    p_hi = min(b0 + B - 2, L)
    full_lo = a0 + B - 1          # p >= full_lo: every a_x <= p
    full_hi = b0 - 1              # p <= full_hi: every b_y > p
    for p in range(p_lo, p_hi + 1):
        if p >= full_lo and p <= full_hi:
            s = total
        else:
            xm = min(p - a0, B - 1)
            ym = max(p - b0 + 1, 0)
            s = 0.0
            if ym < B:
                for x in range(xm + 1):
                    s += R[x, ym]
        q[p - 1, cls] += s


@njit(cache=True)
def _backward(t0, t1, W, alpha, A, beta, lb, Bc, bst, logZ, u, dmin, cls_after, L, q, xr, xc):
    """beta[t] from beta[t + 1] for t = t1 - 1 down to t0; per transition the pair marginals xi_t, their segment
    occupancy into q and the row / column sums (consistency with rho). Returns -1 or the failing layer."""
    B = alpha.shape[1]
    tmp = np.empty(B)
    xi = np.empty((B, B))
    R = np.empty((B, B + 1))
    for i in range(t1 - t0 - 1, -1, -1):
        t = t0 + i
        for x in range(B):
            mx = -np.inf
            for y in range(B):
                v = W[i, x, y] + beta[t + 1, y]
                if v > mx:
                    mx = v
            if mx == -np.inf:
                tmp[x] = -np.inf
                continue
            s = 0.0
            for y in range(B):
                v = W[i, x, y] + beta[t + 1, y]
                if v != -np.inf:
                    s += np.exp(v - mx)
            tmp[x] = mx + np.log(s)
        cc = _lse(tmp)
        if cc == -np.inf:
            return t
        for x in range(B):
            beta[t, x] = tmp[x] - cc
        lb[t] = cc
        K = A[t] + Bc[t + 1] - logZ
        for y in range(B):
            xc[t + 1, y] = 0.0
        for x in range(B):
            rs = 0.0
            for y in range(B):
                v = alpha[t, x] + W[i, x, y] + beta[t + 1, y]
                if v == -np.inf:
                    xi[x, y] = 0.0
                else:
                    xi[x, y] = np.exp(v + K)
                rs += xi[x, y]
                xc[t + 1, y] += xi[x, y]
            xr[t, x] = rs
        _segment(u[t] + dmin, u[t + 1] + dmin, xi, R, cls_after[t], L, q)
        _nadd(bst, cc)
        Bc[t] = bst[0] + bst[1]
    return -1


@njit(cache=True)
def _edge_segments(a_first, rho_first, cls0, a_last, rho_last, clsM, L, q):
    """Before the first change (class cls0): P(T_1 > p); after the last change (class clsM): P(T_M <= p)."""
    B = rho_first.shape[0]
    suf = np.zeros(B + 1)
    for x in range(B - 1, -1, -1):
        suf[x] = suf[x + 1] + rho_first[x]
    for p in range(1, min(a_first + B - 2, L) + 1):
        k = p - a_first + 1                  # first x with a_x > p
        if k <= 0:
            q[p - 1, cls0] += suf[0]
        elif k < B:
            q[p - 1, cls0] += suf[k]
    pre = np.zeros(B + 1)
    for x in range(B):
        pre[x + 1] = pre[x] + rho_last[x]
    for p in range(max(a_last, 1), L + 1):
        k = p - a_last + 1                   # number of x with a_x <= p
        if k >= B:
            q[p - 1, clsM] += pre[B]
        else:
            q[p - 1, clsM] += pre[k]


# ------------------------------------------------------------------------------------------------ driver
def domains(ca: CostArrays, u: np.ndarray, d_min: int, d_max: int, restrict=None) -> tuple[np.ndarray, np.ndarray]:
    """(dom [M, B] bool, status [M, B] int8): full ±range domains from the data (never from old ORDER_CONFLICT)."""
    B = d_max - d_min + 1
    cnd = u[:, None] + np.arange(d_min, d_max + 1, dtype=np.int64)[None, :]
    inside = (cnd >= 1) & (cnd <= ca.L)
    exe = ca.exe_ok[np.clip(cnd, 0, ca.n - 1)]
    st = np.where(~inside, D_OUT_OF_HORIZON, np.where(~exe, D_NO_DATA, D_IN)).astype(np.int8)
    if restrict is not None:
        r = np.asarray(restrict, bool)
        if r.shape != (len(u), B):
            raise ValueError("restrict_domain shape")
        st = np.where((st == D_IN) & ~r, D_RESTRICTED, st).astype(np.int8)
    return st == D_IN, st


def joint_inference(ca: CostArrays, trades, d_min: int, d_max: int, tau, *, chunk_layers: int | None = None,
                    restrict_domain=None) -> dict:
    """Marginals and minute labels of the joint shift distribution of `trades` on `ca` (policy v2).

    tau: explicit (no default). chunk_layers: technical size of the pair-tensor chunks (None = one chunk; results
    are identical). restrict_domain: DIAGNOSTIC / TEST ONLY (e.g. freeze the other moments to obtain a conditional
    distribution); production calls pass None. No teacher parameter is accepted."""
    tau = _check_tau(tau)
    if not (isinstance(d_min, (int, np.integer)) and isinstance(d_max, (int, np.integer)) and d_min <= 0 <= d_max):
        raise ValueError("shift range must be integers with d_min <= 0 <= d_max")
    if ca.meta.get("max_settlements_per_minute", 0) > 1:
        raise JointFamilyError("more than one settlement inside a minute: the per-settlement boundary rule would "
                               "differ from the per-minute kernel")
    T = {}
    t_all = time.perf_counter()
    t = time.perf_counter()
    ev = SP.events_of(trades, ca.L)
    u = ev["u"]
    M = len(u)
    B = int(d_max - d_min + 1)
    L = int(ca.L)
    side_after_ev = ev["to_side"].astype(np.int64)
    s0 = int(ev["from_side"][0]) if M else 0
    if s0 != 0:
        raise JointFamilyError("the source does not start FLAT")
    if M and side_after_ev[-1] != 0 and not ev["tr_terminal"][-1]:
        raise JointFamilyError("open position after the last change without a terminal trade")
    dom, dst = domains(ca, u, int(d_min), int(d_max), restrict_domain)
    T["domains_s"] = time.perf_counter() - t
    out = {"method": METHOD, "labels": LABELS, "policy": POLICY, "tau": tau, "d_min": int(d_min), "d_max": int(d_max),
           "events": ev, "dom": dom, "dom_status": dst, "M": M, "B": B, "L": L}
    q = np.zeros((L, 3))
    cls_after = side_class(side_after_ev).astype(np.int64)
    if M == 0:
        q[:, int(side_class(np.array([s0]))[0])] = 1.0
        out.update(rho=np.zeros((0, B)), logZ=0.0, logZ_bwd=0.0, q=q, pair_counts=np.zeros((0, 5), np.int64),
                   gsrc=np.zeros(0), gend_src=0.0, checks={}, timing={**T, "total_s": time.perf_counter() - t_all})
        out["checks"] = _checks(out, None, None)
        return out
    z = -int(d_min)
    miss = np.flatnonzero(~dom[:, z])
    if len(miss):
        k = int(miss[0])
        raise JointFamilyError(f"source moment of change {k} (row {int(u[k])}) is not in its domain: "
                               f"{DOMAIN_STATUS_NAMES[int(dst[k, z])]} ({len(miss)} such changes)")
    # source pair factors (witness) and the end factor
    t = time.perf_counter()
    comp = np.empty(5)
    gsrc = np.zeros(max(M - 1, 0))
    for k in range(M - 1):
        if side_after_ev[k] != 0:
            code, lg = _log_factor(int(u[k]), int(u[k + 1]), int(side_after_ev[k]), False, L, ca.open, ca.close,
                                   ca.fee, ca.Fm, ca.Gp, ca.Up, comp)
            if code != 0:
                raise JointFamilyError(f"source trade between changes {k} and {k + 1} is not priced "
                                       f"({SP.STATUS_NAMES[code]})")
            gsrc[k] = lg
    end = np.full(B, -np.inf)
    gend_src = 0.0
    n_end_bad = np.zeros(5, np.int64)
    sM = int(side_after_ev[-1])
    if sM != 0:
        code, gend_src = _log_factor(int(u[-1]), 0, sM, True, L, ca.open, ca.close, ca.fee, ca.Fm, ca.Gp, ca.Up, comp)
        if code != 0:
            raise JointFamilyError(f"terminal valuation of the source is not priced ({SP.STATUS_NAMES[code]})")
    for x in range(B):
        if not dom[-1, x]:
            continue
        if sM == 0:
            end[x] = 0.0
            n_end_bad[C_OK] += 1
            continue
        code, lg = _log_factor(int(u[-1] + d_min + x), 0, sM, True, L, ca.open, ca.close, ca.fee, ca.Fm, ca.Gp,
                               ca.Up, comp)
        if code == 0:
            end[x] = (lg - gend_src) / tau
            n_end_bad[C_OK] += 1
        else:
            n_end_bad[{6: C_UNPRICED, 7: C_NONPOS}.get(code, C_NONFINITE)] += 1
    T["source_factors_s"] = time.perf_counter() - t
    # ---- forward
    nt = M - 1
    if chunk_layers is not None and (isinstance(chunk_layers, bool) or int(chunk_layers) < 1):
        raise ValueError("chunk_layers must be None or >= 1")
    ch = nt if (chunk_layers is None or chunk_layers >= nt) else int(chunk_layers)
    chunks = [(a, min(a + ch, nt)) for a in range(0, nt, ch)] if nt > 0 else []
    Wbuf = np.empty((max(ch, 1), B, B))
    cnt = np.zeros((max(nt, 0), 5), np.int64)
    cnt_dummy = np.zeros_like(cnt)
    alpha = np.full((M, B), -np.inf)
    la = np.zeros(M)
    A = np.zeros(M)
    ast = np.zeros(2)
    n0 = int(dom[0].sum())
    alpha[0, dom[0]] = -math.log(n0)
    la[0] = math.log(n0)
    ast[0] = la[0]
    A[0] = la[0]
    t_pairs = t_fwd = 0.0
    for (a, b) in chunks:
        t = time.perf_counter()
        _pairs(a, b, u, side_after_ev, int(d_min), dom, gsrc, tau, L, ca.open, ca.close, ca.fee, ca.Fm, ca.Gp, ca.Up,
               Wbuf, cnt)
        t_pairs += time.perf_counter() - t
        t = time.perf_counter()
        bad = _forward(a, b, Wbuf, alpha, la, A, ast)
        t_fwd += time.perf_counter() - t
        if bad >= 0:
            raise JointFamilyError(f"no ordered schedule reaches change {bad}")
    T["pairs_forward_s"] = t_pairs
    T["forward_s"] = t_fwd
    if float(_lse(alpha[-1] + end)) == -np.inf:
        raise JointFamilyError("no ordered schedule has a priced end")
    # beta of the last layer = end factor, normalised
    beta = np.full((M, B), -np.inf)
    lb = np.zeros(M)
    Bc = np.zeros(M)
    lb_end = float(_lse(end))
    beta[-1] = end - lb_end
    lb[-1] = lb_end
    bst = np.array([lb_end, 0.0])
    Bc[-1] = lb_end
    logZ = float(A[-1] + Bc[-1] + _lse(alpha[-1] + beta[-1]))
    # ---- backward (+ pair marginals, segment occupancy)
    xr = np.zeros((M, B))
    xc = np.zeros((M, B))
    t_pairs_b = t_bwd = 0.0
    for (a, b) in reversed(chunks):
        if len(chunks) > 1:
            t = time.perf_counter()
            _pairs(a, b, u, side_after_ev, int(d_min), dom, gsrc, tau, L, ca.open, ca.close, ca.fee, ca.Fm, ca.Gp,
                   ca.Up, Wbuf, cnt_dummy)
            t_pairs_b += time.perf_counter() - t
        t = time.perf_counter()
        bad = _backward(a, b, Wbuf, alpha, A, beta, lb, Bc, bst, logZ, u, int(d_min), cls_after, L, q, xr, xc)
        t_bwd += time.perf_counter() - t
        if bad >= 0:
            raise JointFamilyError(f"backward message empty at change {bad}")
    T["pairs_backward_recompute_s"] = t_pairs_b
    T["backward_labels_s"] = t_bwd
    t = time.perf_counter()
    logZ_bwd = float(A[0] + Bc[0] + _lse(alpha[0] + beta[0]))
    K = (A + Bc - logZ)[:, None]
    with np.errstate(invalid="ignore"):
        lr = alpha + beta + K
    rho = np.where(np.isfinite(lr), np.exp(np.where(np.isfinite(lr), lr, 0.0)), 0.0)
    cls0 = int(side_class(np.array([s0]))[0])
    a0 = int(u[0] + d_min)
    aM = int(u[-1] + d_min)
    _edge_segments(a0, np.ascontiguousarray(rho[0]), cls0, aM, np.ascontiguousarray(rho[-1]), int(cls_after[-1]), L, q)
    T["marginals_edges_s"] = time.perf_counter() - t
    T["chunks"] = len(chunks)
    T["chunk_layers"] = int(ch) if nt > 0 else 0
    out.update(rho=rho, logZ=logZ, logZ_bwd=logZ_bwd, q=q, pair_counts=cnt, end_counts=n_end_bad, gsrc=gsrc,
               gend_src=float(gend_src), log_norm_fwd=la, log_norm_bwd=lb)
    t = time.perf_counter()
    out["checks"] = _checks(out, xr, xc)
    T["checks_s"] = time.perf_counter() - t
    T["total_s"] = time.perf_counter() - t_all
    out["timing"] = T
    return out


def _checks(r: dict, xr, xc) -> dict:
    """Technical consistency of the inference (tolerances are compared by the caller with the config values)."""
    q = r["q"]
    rho = r["rho"]
    M = r["M"]
    out = {"labels_finite": bool(np.all(np.isfinite(q))), "labels_min": float(q.min()) if q.size else 0.0,
           "labels_max_abs_mass_err": float(np.abs(q.sum(axis=1) - 1.0).max()) if q.size else 0.0}
    if M:
        out.update({
            "rho_finite": bool(np.all(np.isfinite(rho))), "rho_min": float(rho.min()),
            "rho_max_abs_mass_err": float(np.abs(rho.sum(axis=1) - 1.0).max()),
            "rho_outside_domain_max": float(np.abs(rho[~r["dom"]]).max()) if (~r["dom"]).any() else 0.0,
            "logZ_fwd_bwd_abs_diff": abs(r["logZ"] - r["logZ_bwd"]),
        })
        if xr is not None and M > 1:
            out["pair_marginal_row_vs_rho_max_abs"] = float(np.abs(xr[:-1] - rho[:-1]).max())
            out["pair_marginal_col_vs_rho_max_abs"] = float(np.abs(xc[1:] - rho[1:]).max())
        # order of the marginals: E[T_k] strictly increasing is implied; check the support bounds
        c = r["events"]["u"][:, None] + np.arange(r["d_min"], r["d_max"] + 1)[None, :]
        live = rho > 0
        lo = np.where(live, c, np.iinfo(np.int64).max).min(axis=1)
        hi = np.where(live, c, np.iinfo(np.int64).min).max(axis=1)
        out["support_lo_increasing"] = bool(np.all(np.diff(lo) > 0)) if M > 1 else True
        out["support_hi_increasing"] = bool(np.all(np.diff(hi) > 0)) if M > 1 else True
    return out


def pair_count_summary(r: dict) -> dict:
    """Domains and pair outcomes (structural rejections vs real data gaps vs pricing failures)."""
    M, B = r["M"], r["B"]
    dst = r["dom_status"]
    cnt = r["pair_counts"]
    nt = max(M - 1, 0)
    dom = r["dom"]
    feas = int((dom[:-1].sum(axis=1) * dom[1:].sum(axis=1)).sum()) if M > 1 else 0
    tot = cnt.sum(axis=0) if len(cnt) else np.zeros(5, np.int64)
    out = {"changes": int(M), "domain_slots": int(M * B),
           "domain_status": {DOMAIN_STATUS_NAMES[i]: int((dst == i).sum()) for i in range(len(DOMAIN_STATUS_NAMES))},
           "domain_size_quantiles": _quant(dom.sum(axis=1)) if M else None,
           "transitions": int(nt), "pairs_possible": int(nt * B * B), "pairs_domain_excluded": int(nt * B * B - feas),
           "pairs_in_domains": feas, **{f"pairs_{PAIR_COUNT_NAMES[i]}": int(tot[i]) for i in range(5)}}
    if M:
        e = r["end_counts"]
        out["end_factors"] = {PAIR_COUNT_NAMES[i]: int(e[i]) for i in range(5)}
    out["pricing_failures"] = int(tot[C_UNPRICED] + tot[C_NONPOS] + tot[C_NONFINITE]) + (
        int(r["end_counts"][C_UNPRICED] + r["end_counts"][C_NONPOS] + r["end_counts"][C_NONFINITE]) if M else 0)
    return out


def _quant(x) -> dict:
    x = np.asarray(x, np.float64)
    qs = np.quantile(x, [0.0, 0.1, 0.5, 0.9, 1.0]) if len(x) else [np.nan] * 5
    return {"n": int(len(x)), **{k: float(v) for k, v in zip(("min", "q10", "median", "q90", "max"), qs)}}


def event_diagnostics(r: dict) -> dict:
    """Per change (arrays, M): mass at the source minute, mean |shift|, mean shift, entropy (nats), effective number
    of moments exp(H), mass at the ±range edges, P(later) - P(earlier)."""
    rho = r["rho"]
    d = np.arange(r["d_min"], r["d_max"] + 1, dtype=np.float64)
    z = -r["d_min"]
    with np.errstate(divide="ignore", invalid="ignore"):
        H = -np.sum(np.where(rho > 0, rho * np.log(np.where(rho > 0, rho, 1.0)), 0.0), axis=1)
    return {"mass_source": rho[:, z], "mean_abs_shift": rho @ np.abs(d), "mean_shift": rho @ d, "entropy": H,
            "eff_moments": np.exp(H), "mass_edge_lo": rho[:, 0], "mass_edge_hi": rho[:, -1],
            "later_minus_earlier": rho[:, z + 1:].sum(axis=1) - rho[:, :z].sum(axis=1)}


def source_log_growth(r: dict) -> float:
    """G of the source schedule under policy v2 (sum of the source pair factors + the terminal valuation)."""
    return float(np.sum(r["gsrc"]) + r["gend_src"])
