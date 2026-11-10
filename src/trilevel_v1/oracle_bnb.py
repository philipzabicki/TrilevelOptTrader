"""Exact action values by a pruned forward search (branch and bound) on the solver's arithmetic.

docs/oracle_action_targets_contract.md §4. One query = one start state after a forced action (flat with cash
c and r openings left from fill t0; an opening at fill j0; or an open position held from t0). The value is the
maximum final equity over all legal continuations under the exact contract (lot floor, fees, funding, h_min,
budget, terminal close): the same quantity as oracle_budget.solve_family from that start.

The search is the forward DP of the exact solver restricted to the states that can still matter:
  * flat states keep, per layer (openings left), only the highest cash (exact dominance, family contract §4);
  * open positions are kept individually; a new position is dropped only when a live position of the same
    side, opened no later, with at least as many openings left, gives at least as much cash at every exit
    value it could still use (linear in the exit value: checked at both ends of that range);
  * a state is dropped when its relaxed upper bound (oracle_relaxed) x (1 + margin) is below theta, the best
    value already attained by a complete legal path (theta starts from the greedy path of the relaxed
    pointers booked in the exact arithmetic);
  * aligned blocks of BS minutes are skipped when no live state can reach theta inside them (block maxima).
Nothing else is pruned, so the result is the exact optimum (tests vs oracle_budget and the exhaustive
reference). Optionally (tol_tail > 0) a flat / just-closed state whose cash is so large that the rounding loss
of its greedy continuation is provably below tol_tail (relative: lot * max(A) * G / c, G = summed gain of the
greedy path, contract §4) is closed with the certified interval [c V (1 - slack), c V (1 + margin)] instead of
being followed to the end; the query then returns an interval of that width.

Upper bounds of an open position (side s, entry j, q, intercept i = q Z_s(j) + rem, r openings left):
  min( q * A_s(j) * O_{r+1}(s, j) + max(rem, 0) * F_r(t),  max(i + q * Xmax_s(t), 0) * F_r(t) )
(W_r(s, e) <= F_r(e) <= F_r(t) for e >= t; O_{r+1}(s, j) is the relaxed value over all its exits, replaced by
the bound O2 of the later exits once the best exit has passed). Outside the stored band of layers the relaxed
values are bounded by the nearest stored layer above (more openings never hurt) and the Lagrangian bound."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

NEG = -np.inf

# statuses (every status other than OK / GREEDY_FALLBACK is a computation gap, never a value)
OK = 0
OVERFLOW = 1          # live-position list full (max_live_positions)
OVERFLOW_LIVE = OVERFLOW
GREEDY_FALLBACK = 2   # informational: theta started from the simple fallback path
OVERFLOW_FLAT = 3     # flat-layer list full (MAXF layers alive at once)
OVERFLOW_EVENTS = 4   # event buffer of the path reconstruction full (track mode)
NONFINITE = 5         # non-finite value (arithmetic overflow / NaN)
STATUS_NAMES = {OK: "OK", OVERFLOW_LIVE: "live_positions_capacity", GREEDY_FALLBACK: "OK_greedy_fallback",
                OVERFLOW_FLAT: "flat_layers_capacity", OVERFLOW_EVENTS: "event_buffer_capacity",
                NONFINITE: "nonfinite_arithmetic"}
NOUT = 24             # value_lo, value_hi, status, minutes, max_live, out_of_band, greedy, skipped blocks,
#                       max layers above / below the reference, path length, tracked value, t of max above, item,
#                       position-minutes, flat-minutes, positions opened, openings cut by the bound, openings
#                       dominated, live positions cut by the bound, flat states cut by the bound, certified tails,
#                       max flat layers, (spare)


@njit(cache=True, inline="always")
def _ix(unl, lo, hi, base, r, t):
    if unl:
        return t
    if r < 0 or r >= lo.shape[0]:
        return -1
    if t < lo[r] or t > hi[r]:
        return -1
    return base[r] + t - lo[r]


@njit(cache=True, inline="always")
def _floor_q(c, a, lotf):
    """The solver's sizing (oracle_budget.qty / the kernels): floor to the lot of cash / (pe * (1 + fee))."""
    if not (c > 0.0):
        return 0.0
    x = c / a
    return np.floor(x * lotf + 1e-9) / lotf


# ---------------------------------------------------------------- relaxed values with out-of-band bounds
@njit(cache=True, inline="always")
def _above(unl, lo, hi, base, rref, B, r, t):
    """Index of the nearest stored layer r' >= r at fill t (more openings: an upper bound), -1 if none."""
    if unl:
        return t
    st = r
    if t < rref.shape[0] and st < rref[t] - B:
        st = rref[t] - B
    for rr in range(max(st, 0), min(st + 65, lo.shape[0])):
        ix = _ix(unl, lo, hi, base, rr, t)
        if ix >= 0:
            return ix
    return -1


@njit(cache=True, inline="always")
def _Fv(unl, lo, hi, base, bF, rref, B, lam, LF, r, t, cnt):
    """F_r(t) (exact in band) or an upper bound; second value: in band."""
    ix = _ix(unl, lo, hi, base, r, t)
    if ix >= 0:
        return bF[ix], True
    cnt[0] += 1
    best = np.inf
    ia = _above(unl, lo, hi, base, rref, B, r, t)
    if ia >= 0:
        best = bF[ia]
    for k in range(lam.shape[0]):
        v = np.exp(lam[k] * r + LF[k, t])
        if v < best:
            best = v
    return best, False


@njit(cache=True, inline="always")
def _Ov(unl, lo, hi, base, bO, rref, B, lam, LO, r, s, t, cnt):
    ix = _ix(unl, lo, hi, base, r, t)
    if ix >= 0:
        return bO[ix, s], True
    cnt[0] += 1
    best = np.inf
    ia = _above(unl, lo, hi, base, rref, B, r, t)
    if ia >= 0:
        best = bO[ia, s]
    for k in range(lam.shape[0]):
        v = np.exp(lam[k] * r + LO[k, t, s])
        if v < best:
            best = v
    return best, False


@njit(cache=True, inline="always")
def _Wv(unl, L, lo, hi, base, bF, bO, rref, B, lam, LF, LO, LW, r, s, e, cnt):
    """W_r(s, e) = max(F_r(e + 1), O_r(1 - s, e)) at an exit-capable fill e (1 at the terminal close); second
    value: reversal is the argmax; third: in band."""
    if e == L + 1:
        return 1.0, False, True
    ix = _ix(unl, lo, hi, base, r, e)
    ix1 = _ix(unl, lo, hi, base, r, e + 1)
    if ix >= 0:
        ov = bO[ix, 1 - s]
        fv = bF[ix1] if ix1 >= 0 else bF[ix]      # F non-increasing in t: F(e) bounds F(e + 1)
        if ov > fv:
            return ov, True, ix1 >= 0
        return fv, False, ix1 >= 0
    cnt[0] += 1
    best = np.inf
    ia = _above(unl, lo, hi, base, rref, B, r, e)
    if ia >= 0:
        best = max(bO[ia, 1 - s], bF[ia])
    for k in range(lam.shape[0]):
        v = np.exp(lam[k] * r + LW[k, e, s])
        if v < best:
            best = v
    return best, False, False


# ---------------------------------------------------------------- per-minute memo of W / F by layer
MC = 192        # memo slots: layers rref(t) - B ... rref(t) - B + MC - 1


@njit(cache=True, inline="always")
def _slot(unl, rref, B, r, t):
    if unl:
        return 0
    off = r - (rref[t] - B)
    if off >= 0 and off < MC:
        return off
    return -1


@njit(cache=True, inline="always")
def _Wm(unl, L, lo, hi, base, bF, bO, rref, B, lam, LF, LO, LW, r, s, e, cnt, mst, mW, mR, mI):
    """_Wv memoised per fill e and layer slot."""
    sl = _slot(unl, rref, B, r, e)
    if sl >= 0 and mst[sl] == e:
        return mW[sl, s], mR[sl, s] == 1, mI[sl, s] == 1
    w0, r0_, i0 = _Wv(unl, L, lo, hi, base, bF, bO, rref, B, lam, LF, LO, LW, r, 0, e, cnt)
    w1, r1_, i1 = _Wv(unl, L, lo, hi, base, bF, bO, rref, B, lam, LF, LO, LW, r, 1, e, cnt)
    if sl >= 0:
        mst[sl] = e
        mW[sl, 0] = w0
        mW[sl, 1] = w1
        mR[sl, 0] = 1 if r0_ else 0
        mR[sl, 1] = 1 if r1_ else 0
        mI[sl, 0] = 1 if i0 else 0
        mI[sl, 1] = 1 if i1 else 0
    if s == 0:
        return w0, r0_, i0
    return w1, r1_, i1


@njit(cache=True, inline="always")
def _Fm(unl, lo, hi, base, bF, rref, B, lam, LF, r, t, cnt, mst, mF, mI):
    """_Fv memoised per fill t and layer slot."""
    sl = _slot(unl, rref, B, r, t)
    if sl >= 0 and mst[sl] == t:
        return mF[sl], mI[sl] == 1
    v, inb = _Fv(unl, lo, hi, base, bF, rref, B, lam, LF, r, t, cnt)
    if sl >= 0:
        mst[sl] = t
        mF[sl] = v
        mI[sl] = 1 if inb else 0
    return v, inb


# ---------------------------------------------------------------- the greedy path (theta)
@njit(cache=True)
def _greedy(kind, s0, j0, q0, cb0, r0, t0, L, h, mtm, exe, X, Y, A, Xmax, lotf, lotAmax, unl, lo, hi, base, bF, bO, bOe,
            bnx, bGf, bGw, rref, B, lam, LF, LO, LW, tol_tail, scan_cap, cnt):
    """Value of the greedy continuation (relaxed pointers, exact booking). Returns (lower bound, ok). A
    certified tail (slack <= tol_tail) ends the walk with c * V * (1 - slack). Fails (ok False) outside the
    band."""
    st = 0          # 0 flat(c, r, t), 1 open(s, j, c, r), 2 just closed s at t with cash c
    c = cb0
    r = r0
    t = t0
    s = s0
    j = j0
    if kind == 1:
        st = 1
    elif kind == 2:
        icpt = cb0 - q0 * Y[s0, j0]
        ia = _ix(unl, lo, hi, base, r0 + (0 if unl else 1), j0)
        e1 = -1
        if ia >= 0:
            e1 = bOe[ia, s0]
        emin = max(t0, j0 + h)
        if mtm and emin > L + 1:
            emin = L + 1                # valuation at the end whatever the remaining hold
        if e1 < emin:
            best = NEG
            e1 = -1
            e = emin
            n_ = 0
            while e <= L + 1 and n_ < scan_cap:
                if e == L + 1 or exe[e]:
                    wv, rev, inb = _Wv(unl, L, lo, hi, base, bF, bO, rref, B, lam, LF, LO, LW, r0, s0, e, cnt)
                    if not inb:
                        break
                    v = (icpt + q0 * X[s0, e]) * wv
                    if v > best:
                        best = v
                        e1 = e
                    fv, inb2 = _Fv(unl, lo, hi, base, bF, rref, B, lam, LF, r0, e, cnt)
                    if (icpt + q0 * Xmax[s0, e]) * fv < best:
                        break
                e += 1
                n_ += 1
            if e1 < 0:
                return NEG, False
        c = icpt + q0 * X[s0, e1]
        s = s0
        t = e1
        st = 2
    for _ in range(100_000_000):
        if st == 0:
            ix = _ix(unl, lo, hi, base, r, t)
            if ix < 0:
                return NEG, False
            if bF[ix] > 0.0 and lotAmax * bGf[ix] <= tol_tail * c:
                return c * bF[ix] * (1.0 - lotAmax * bGf[ix] / c), True
            nx = bnx[ix]
            if nx < 0:
                return c, True
            j = nx >> 1
            s = nx & 1
            st = 1
        elif st == 1:
            q = _floor_q(c, A[s, j], lotf)
            if q <= 0.0:
                return c, True             # cannot open: stay flat (feasible)
            ix = _ix(unl, lo, hi, base, r, j)
            if ix < 0:
                return NEG, False
            e = bOe[ix, s]
            if e < 0:
                return c, True
            c = (c - q * Y[s, j]) + q * X[s, e]
            if not unl:
                r -= 1
            t = e
            st = 2
        else:
            if t == L + 1:
                return c, True
            wv, rev, inb = _Wv(unl, L, lo, hi, base, bF, bO, rref, B, lam, LF, LO, LW, r, s, t, cnt)
            ix = _ix(unl, lo, hi, base, r, t)
            if not inb or ix < 0:
                return NEG, False
            if wv > 0.0 and lotAmax * bGw[ix, s] <= tol_tail * c:
                return c * wv * (1.0 - lotAmax * bGw[ix, s] / c), True
            if rev:
                j = t
                s = 1 - s
                st = 1
            else:
                t = t + 1
                st = 0
    return NEG, False


@njit(cache=True)
def _fallback(kind, s0, j0, q0, cb0, t0, L, h, exe, X, Y, A, lotf):
    """A simple feasible continuation: leave the market at the first legal exit and stay flat."""
    if kind == 0:
        return cb0
    if kind == 1:
        q = _floor_q(cb0, A[s0, j0], lotf)
        if q <= 0.0:
            return cb0
        icpt = cb0 - q * Y[s0, j0]
        emin = j0 + h
    else:
        q = q0
        icpt = cb0 - q0 * Y[s0, j0]
        emin = max(t0, j0 + h)
    e = emin
    while e <= L:
        if exe[e]:
            break
        e += 1
    if e > L:
        e = L + 1
    return icpt + q * X[s0, e]


# ---------------------------------------------------------------- live positions
@njit(cache=True)
def _spawn(sd, j, c, rr, unl, L, h, mtm, Y, A, Xmax, lotf, lo, hi, base, bF, bO, bOe, bO2, rref, B, lam, LF, LO, up,
           theta, forced, ls, lj, lq, lic, lr, lH, lrem, le1, lH2, nl, maxl, cnt, out):
    """Open side sd at fill j from cash c with rr openings left before the opening (legality checked by the
    caller). Returns the new number of live positions (unchanged if pruned / dominated), -1 on overflow.
    Counts in out[16] (opened), out[17] (cut by the bound), out[18] (dominated)."""
    a = A[sd, j]
    q = _floor_q(c, a, lotf)
    if q <= 0.0:
        return nl
    icpt = c - q * Y[sd, j]
    rn = rr if unl else rr - 1
    io = _ix(unl, lo, hi, base, rr, j)
    if io >= 0:
        ov = bO[io, sd]
        e1 = bOe[io, sd]
        o2 = bO2[io, sd]
    else:
        ov, _ = _Ov(unl, lo, hi, base, bO, rref, B, lam, LO, rr, sd, j, cnt)
        e1 = L + 1                      # best exit unknown: the static bound holds to the end
        o2 = ov
    rem = c - q * a
    jh = j + h
    if jh > L + 1:
        jh = L + 1                      # mtm: the only exit is the valuation at L + 1 (never reached otherwise)
    f2, _ = _Fv(unl, lo, hi, base, bF, rref, B, lam, LF, rn, jh, cnt)
    ub = q * a * ov + max(rem, 0.0) * f2
    if not forced and ub * up < theta:
        out[17] += 1
        return nl
    if not forced and f2 > 0.0:
        x0 = (theta / (up * f2) - icpt) / q
        x1 = Xmax[sd, jh]
        for k in range(nl):
            if ls[k] == sd and lr[k] >= rn and lj[k] <= j:
                if lic[k] + lq[k] * x0 >= icpt + q * x0 and lic[k] + lq[k] * x1 >= icpt + q * x1:
                    out[18] += 1
                    return nl
    if nl >= maxl:
        return -1
    out[16] += 1
    ls[nl] = sd
    lj[nl] = j
    lq[nl] = q
    lic[nl] = icpt
    lr[nl] = rn
    lH[nl] = q * a * ov
    lrem[nl] = rem
    le1[nl] = e1
    lH2[nl] = q * a * o2 if o2 > NEG else NEG
    return nl + 1


@njit(cache=True)
def _can_skip(t, BS, unl, nl, ls, lic, lq, lr, nf, fr, fa, fp, XmaxB, blo, bhi, bbase, WmaxB, OmaxB, lotAmax, up,
              theta, lo, hi, base, bF, rref, B, lam, LF, cnt):
    """True when no live state can reach theta anywhere in the aligned block [t, t + BS) (all fills <= L):
    no exit can give (i + q Xmax) * Wmax >= theta and no opening c * Omax + lot * Amax * F_r(t) >= theta."""
    b = t // BS
    for k in range(nl):
        r = 0 if unl else lr[k]
        if r < 0 or r >= blo.shape[0] or b < blo[r] or b > bhi[r]:
            return False
        ib = bbase[r] + b - blo[r]
        v = lic[k] + lq[k] * XmaxB[ls[k], b]
        if v > 0.0 and v * WmaxB[ib, ls[k]] * up >= theta:
            return False
    for k in range(nf):
        c = max(fa[k], fp[k])
        if not (c > NEG):
            continue
        r = 0 if unl else fr[k]
        if not unl and r < 1:
            continue
        if r >= blo.shape[0] or b < blo[r] or b > bhi[r]:
            return False
        ib = bbase[r] + b - blo[r]
        fv, _ = _Fv(unl, lo, hi, base, bF, rref, B, lam, LF, r, t, cnt)
        if (c * OmaxB[ib] + lotAmax * fv) * up >= theta:
            return False
    return True


# ---------------------------------------------------------------- one query
@njit(cache=True)
def bnb_query(kind, s0, j0, q0, cb0, r0, t0, L, h, mtm, exe, X, Y, A, Xmax, lotf, lotAmax, unl, lo, hi, base, bF, bO,
              bOe, bnx, bGf, bGw, bO2, rref, B, lam, LF, LO, LW, BS, XmaxB, blo, bhi, bbase, WmaxB, OmaxB, margin,
              tol_tail, maxl, scan_cap, track, eva, evs, evp, path_out, out):
    """kind 0: flat with cash cb0, r0 openings left, from fill t0. kind 1: open side s0 at fill j0 from cash
    cb0 with r0 openings left before the opening. kind 2: position (s0, entry j0, q0, cash before entry cb0)
    with r0 openings left after its opening, exits from fill t0.
    out (NOUT): value_lo, value_hi, status, minutes processed, max live positions, out-of-band lookups, greedy
    value, skipped blocks, max layers above / below the reference, path length, tracked value, fill of the max
    above, its item (0 flat / 1 position).
    track: record openings / exits of the explored states (eva fill index, evs side, evp parent: the opening of
    an exit, the exit or flat origin of an opening, -1 start) and write the optimal continuation (entry, exit,
    side index) to path_out, newest first (use with tol_tail = 0)."""
    up = 1.0 + margin
    cnt = np.zeros(1, np.int64)
    theta, ok = _greedy(kind, s0, j0, q0, cb0, r0, t0, L, h, mtm, exe, X, Y, A, Xmax, lotf, lotAmax, unl, lo, hi, base,
                        bF, bO, bOe, bnx, bGf, bGw, rref, B, lam, LF, LO, LW, tol_tail, scan_cap, cnt)
    status = OK
    if not ok:
        theta = _fallback(kind, s0, j0, q0, cb0, t0, L, h, exe, X, Y, A, lotf)
        status = GREEDY_FALLBACK
    gval = theta
    ubmax = NEG
    ls = np.empty(maxl, np.int64)
    lj = np.empty(maxl, np.int64)
    lq = np.empty(maxl)
    lic = np.empty(maxl)
    lr = np.empty(maxl, np.int64)
    lH = np.empty(maxl)
    lrem = np.empty(maxl)
    le1 = np.empty(maxl, np.int64)
    lH2 = np.empty(maxl)
    lid = np.full(maxl, -1, np.int64)
    nl = 0
    MAXF = 256
    fr = np.empty(MAXF, np.int64)       # layer (openings left)
    fa = np.full(MAXF, NEG)             # active cash (may open at the current fill)
    fp = np.full(MAXF, NEG)             # pending cash (closed at the current fill, active from the next)
    fao = np.full(MAXF, -1, np.int64)   # origin event of the cash (track)
    fpo = np.full(MAXF, -1, np.int64)
    nf = 0
    nev = 0
    maxev = eva.shape[0]
    best_val = NEG
    best_org = -1
    maxlive = 0
    mWst = np.full(MC, -1, np.int64)
    mW = np.empty((MC, 2))
    mR = np.zeros((MC, 2), np.int8)
    mI = np.zeros((MC, 2), np.int8)
    mFst = np.full(MC, -1, np.int64)
    mF = np.empty(MC)
    mFI = np.zeros(MC, np.int8)
    if kind == 0:
        fr[0] = r0
        fa[0] = cb0
        nf = 1
    elif kind == 2:
        ls[0] = s0
        lj[0] = j0
        lq[0] = q0
        lic[0] = cb0 - q0 * Y[s0, j0]
        lr[0] = r0
        ra = r0 + (0 if unl else 1)
        ia = _ix(unl, lo, hi, base, ra, j0)
        if ia >= 0:
            lH[0] = q0 * A[s0, j0] * bO[ia, s0]
            le1[0] = bOe[ia, s0]
            lH2[0] = q0 * A[s0, j0] * bO2[ia, s0] if bO2[ia, s0] > NEG else NEG
        else:
            ov, _ = _Ov(unl, lo, hi, base, bO, rref, B, lam, LO, ra, s0, j0, cnt)
            lH[0] = q0 * A[s0, j0] * ov
            le1[0] = L + 1
            lH2[0] = lH[0]
        lrem[0] = cb0 - q0 * A[s0, j0]
        nl = 1
    t = j0 if kind == 1 else t0
    minutes = 0
    skipped = 0
    dup = 0
    ddn = 0
    forced_c = cb0 if kind == 1 else NEG
    while t <= L + 1:
        for k in range(nf):
            if fp[k] > fa[k]:
                fa[k] = fp[k]
                fao[k] = fpo[k]
            fp[k] = NEG
        if t % BS == 0 and t + BS <= L + 1 and forced_c == NEG:
            if _can_skip(t, BS, unl, nl, ls, lic, lq, lr, nf, fr, fa, fp, XmaxB, blo, bhi, bbase, WmaxB, OmaxB,
                         lotAmax, up, theta, lo, hi, base, bF, rref, B, lam, LF, cnt):
                skipped += 1
                t += BS
                continue
        minutes += 1
        exit_ok = t == L + 1 or exe[t]
        # ---- 1) exits of open positions at t
        k = 0
        while k < nl:
            dead = False
            if exit_ok and (t >= lj[k] + h or (mtm and t == L + 1)):
                cp = lic[k] + lq[k] * X[ls[k], t]
                if t == L + 1:
                    if cp > theta:
                        theta = cp
                    if track and cp >= best_val:
                        if nev >= maxev:
                            out[2] = OVERFLOW_EVENTS
                            out[3] = minutes
                            return
                        eva[nev] = t
                        evs[nev] = ls[k]
                        evp[nev] = lid[k]
                        best_val = cp
                        best_org = nev
                        nev += 1
                    dead = True
                else:
                    rr = lr[k]
                    wv, rev, inb = _Wm(unl, L, lo, hi, base, bF, bO, rref, B, lam, LF, LO, LW, rr, ls[k], t, cnt,
                                       mWst, mW, mR, mI)
                    if cp > 0.0 and cp * wv * up >= theta:
                        xev = -1
                        if track:
                            if nev >= maxev:
                                out[2] = OVERFLOW_EVENTS
                                out[3] = minutes
                                return
                            eva[nev] = t
                            evs[nev] = ls[k]
                            evp[nev] = lid[k]
                            xev = nev
                            nev += 1
                        iw = _ix(unl, lo, hi, base, rr, t)
                        if inb and iw >= 0 and lotAmax * bGw[iw, ls[k]] <= tol_tail * cp:
                            gs = lotAmax * bGw[iw, ls[k]] / cp
                            out[21] += 1
                            lb = cp * wv * (1.0 - gs)
                            if lb > theta:
                                theta = lb
                            hv = cp * wv * up if gs > 0.0 else cp * wv
                            if hv > ubmax:
                                ubmax = hv
                            if track and gs == 0.0 and cp * wv >= best_val:
                                best_val = cp * wv
                                best_org = xev
                        else:
                            fv, _ = _Fm(unl, lo, hi, base, bF, rref, B, lam, LF, rr, t + 1, cnt, mFst, mF, mFI)
                            if cp * fv * up >= theta:
                                f = -1
                                for u in range(nf):
                                    if fr[u] == rr:
                                        f = u
                                        break
                                if f < 0:
                                    if nf >= MAXF:
                                        out[2] = OVERFLOW_FLAT
                                        out[3] = minutes
                                        out[4] = nl
                                        out[22] = nf
                                        return
                                    f = nf
                                    fr[f] = rr
                                    fa[f] = NEG
                                    fp[f] = NEG
                                    fao[f] = -1
                                    fpo[f] = -1
                                    nf += 1
                                if cp > fp[f]:
                                    fp[f] = cp
                                    fpo[f] = xev
                            if (unl or rr >= 1) and t <= L and (mtm or t + h <= L + 1):
                                nl2 = _spawn(1 - ls[k], t, cp, rr, unl, L, h, mtm, Y, A, Xmax, lotf, lo, hi, base, bF,
                                             bO, bOe, bO2, rref, B, lam, LF, LO, up, theta, False, ls, lj, lq, lic,
                                             lr, lH, lrem, le1, lH2, nl, maxl, cnt, out)
                                if nl2 < 0:
                                    out[2] = OVERFLOW
                                    out[3] = minutes
                                    out[4] = nl
                                    return
                                if track and nl2 > nl:
                                    if nev >= maxev:
                                        out[2] = OVERFLOW_EVENTS
                                        out[3] = minutes
                                        return
                                    eva[nev] = t
                                    evs[nev] = 1 - ls[k]
                                    evp[nev] = xev
                                    lid[nl] = nev
                                    nev += 1
                                nl = nl2
            if not dead and t <= L:
                fv, _ = _Fm(unl, lo, hi, base, bF, rref, B, lam, LF, lr[k], t + 1, cnt, mFst, mF, mFI)
                hb = lH[k] if t + 1 <= le1[k] else lH2[k]
                ub1 = hb + max(lrem[k], 0.0) * fv
                ub2 = max(lic[k] + lq[k] * Xmax[ls[k], t + 1], 0.0) * fv
                if min(ub1, ub2) * up < theta:
                    dead = True
                    out[19] += 1
            if dead:
                nl -= 1
                ls[k] = ls[nl]
                lj[k] = lj[nl]
                lq[k] = lq[nl]
                lic[k] = lic[nl]
                lr[k] = lr[nl]
                lH[k] = lH[nl]
                lrem[k] = lrem[nl]
                le1[k] = le1[nl]
                lH2[k] = lH2[nl]
                lid[k] = lid[nl]
            else:
                k += 1
        # ---- 2) openings at t (flats active before t, or the forced opening)
        if t <= L and exe[t] and (mtm or t + h <= L + 1):
            if forced_c > NEG:
                nl2 = _spawn(s0, t, forced_c, r0, unl, L, h, mtm, Y, A, Xmax, lotf, lo, hi, base, bF, bO, bOe, bO2, rref,
                             B, lam, LF, LO, up, theta, True, ls, lj, lq, lic, lr, lH, lrem, le1, lH2, nl, maxl, cnt, out)
                if nl2 < 0:
                    out[2] = OVERFLOW_LIVE
                    out[3] = minutes
                    out[4] = nl
                    return
                if track and nl2 > nl:
                    if nev >= maxev:
                        out[2] = OVERFLOW_EVENTS
                        out[3] = minutes
                        return
                    eva[nev] = t
                    evs[nev] = s0
                    evp[nev] = -1
                    lid[nl] = nev
                    nev += 1
                nl = nl2
            for u in range(nf):
                c = fa[u]
                rr = fr[u]
                if not (c > NEG):
                    continue
                if not unl and rr < 1:
                    continue
                for sd in range(2):
                    nl2 = _spawn(sd, t, c, rr, unl, L, h, mtm, Y, A, Xmax, lotf, lo, hi, base, bF, bO, bOe, bO2, rref,
                                 B, lam, LF, LO, up, theta, False, ls, lj, lq, lic, lr, lH, lrem, le1, lH2, nl, maxl,
                                 cnt, out)
                    if nl2 < 0:
                        out[2] = OVERFLOW
                        out[3] = minutes
                        out[4] = nl
                        return
                    if track and nl2 > nl:
                        if nev >= maxev:
                            out[2] = OVERFLOW_EVENTS
                            out[3] = minutes
                            return
                        eva[nev] = t
                        evs[nev] = sd
                        evp[nev] = fao[u]
                        lid[nl] = nev
                        nev += 1
                    nl = nl2
        forced_c = NEG
        # ---- 3) flats: terminal value, death, certified tail
        k = 0
        while k < nf:
            dead = False
            if t == L + 1:
                v = fa[k]
                vo = fao[k]
                if fp[k] > v:
                    v = fp[k]
                    vo = fpo[k]
                if v > theta:
                    theta = v
                if track and v >= best_val:
                    best_val = v
                    best_org = vo
                dead = True
            else:
                for which in range(2):
                    c = fa[k] if which == 0 else fp[k]
                    if not (c > NEG):
                        continue
                    fv, inb = _Fm(unl, lo, hi, base, bF, rref, B, lam, LF, fr[k], t + 1, cnt, mFst, mF, mFI)
                    ix = _ix(unl, lo, hi, base, fr[k], t + 1)
                    if c * fv * up < theta:
                        c = NEG
                        out[20] += 1
                    elif inb and lotAmax * bGf[ix] <= tol_tail * c:
                        gs = lotAmax * bGf[ix] / c
                        out[21] += 1
                        lb = c * fv * (1.0 - gs)
                        if lb > theta:
                            theta = lb
                        hv = c * fv * up if gs > 0.0 else c * fv
                        if hv > ubmax:
                            ubmax = hv
                        if track and gs == 0.0 and c * fv >= best_val:
                            best_val = c * fv
                            best_org = fao[k] if which == 0 else fpo[k]
                        c = NEG
                    if which == 0:
                        fa[k] = c
                    else:
                        fp[k] = c
                if not (fa[k] > NEG) and not (fp[k] > NEG):
                    dead = True
            if dead:
                nf -= 1
                fr[k] = fr[nf]
                fa[k] = fa[nf]
                fp[k] = fp[nf]
                fao[k] = fao[nf]
                fpo[k] = fpo[nf]
            else:
                k += 1
        if not unl and nf > 1:
            # a flat with no more openings left and no more cash than another flat is dominated
            k = 0
            while k < nf:
                dom = False
                for u in range(nf):
                    if u != k and fr[u] >= fr[k] and fa[u] >= fa[k] and fp[u] >= fp[k] and (fr[u] > fr[k] or u < k):
                        dom = True
                        break
                if dom:
                    nf -= 1
                    fr[k] = fr[nf]
                    fa[k] = fa[nf]
                    fp[k] = fp[nf]
                    fao[k] = fao[nf]
                    fpo[k] = fpo[nf]
                else:
                    k += 1
        if nl > maxlive:
            maxlive = nl
        if nf > out[22]:
            out[22] = nf
        out[14] += nl
        out[15] += nf
        if not unl:
            rt = rref[min(t + 1, rref.shape[0] - 1)]
            for k in range(nf):
                d = fr[k] - rt
                if d > dup:
                    dup = d
                    out[12] = t
                    out[13] = 0
                ddn = max(ddn, -d)
            for k in range(nl):
                d = lr[k] - rt
                if d > dup:
                    dup = d
                    out[12] = t
                    out[13] = 1
                ddn = max(ddn, -d)
        if nl == 0 and nf == 0:
            break
        t += 1
    out[0] = theta
    out[1] = max(theta, ubmax)
    out[2] = status
    if not (np.isfinite(theta) and np.isfinite(out[1])):
        out[2] = NONFINITE
    out[3] = minutes
    out[4] = maxlive
    out[5] = cnt[0]
    out[6] = gval
    out[7] = skipped
    out[8] = dup
    out[9] = ddn
    if track:
        npth = 0
        ev = best_org
        while ev >= 0 and npth < path_out.shape[0]:
            op = evp[ev]                        # the opening of this exit
            if op < 0:                          # exit of the held start position (kind 2)
                path_out[npth, 0] = j0
                path_out[npth, 1] = eva[ev]
                path_out[npth, 2] = s0
                npth += 1
                break
            path_out[npth, 0] = eva[op]
            path_out[npth, 1] = eva[ev]
            path_out[npth, 2] = evs[op]
            npth += 1
            ev = evp[op]                        # exit before it (reversal / flat origin), -1 = start
        out[10] = npth
        out[11] = best_val


@njit(cache=True, parallel=True)
def bnb_batch(kind, s0, j0, q0, cb0, r0, t0, L, h, mtm, exe, X, Y, A, Xmax, lotf, lotAmax, unl, lo, hi, base, bF, bO, bOe,
              bnx, bGf, bGw, bO2, rref, B, lam, LF, LO, LW, BS, XmaxB, blo, bhi, bbase, WmaxB, OmaxB, margin, tol_tail,
              maxl, scan_cap, OUT):
    eva = np.zeros(1, np.int64)
    evs = np.zeros(1, np.int8)
    evp = np.zeros(1, np.int64)
    pth = np.zeros((1, 3), np.int64)
    for i in prange(kind.shape[0]):
        bnb_query(kind[i], s0[i], j0[i], q0[i], cb0[i], r0[i], t0[i], L, h, mtm, exe, X, Y, A, Xmax, lotf, lotAmax, unl,
                  lo, hi, base, bF, bO, bOe, bnx, bGf, bGw, bO2, rref, B, lam, LF, LO, LW, BS, XmaxB, blo, bhi, bbase,
                  WmaxB, OmaxB, margin, tol_tail, maxl, scan_cap, False, eva, evs, evp, pth, OUT[i])


def _band_args(rg, b):
    return (rg.L, rg.h, bool(getattr(rg, "mtm", False)), rg.exe, rg.X, rg.Y, rg.A, rg.Xmax, rg.lotf, rg.lotAmax, b.unl, b.lo, b.hi, b.base, b.F, b.O,
            b.Oe, b.nxt, b.Gf, b.Gw, b.O2, b.rref, b.B, b.lam, b.LF, b.LO, b.LW, b.BS, b.XmaxB, b.blo, b.bhi, b.bbase,
            b.WmaxB, b.OmaxB)


def run_queries(rg, band, q: dict, margin: float = 1e-10, tol_tail: float = 0.0, maxl: int = 4096,
                scan_cap: int = 2_000_000) -> np.ndarray:
    """q: arrays kind, s0, j0, q0, cb0, r0, t0 (equal length). tol_tail 0: every path followed to the end.
    Returns OUT [n, NOUT] (see bnb_query)."""
    n = len(q["kind"])
    OUT = np.zeros((n, NOUT))
    OUT[:, 2] = -1
    # queries differ by orders of magnitude in cost (early ones walk far): a fixed permutation spreads them
    # over the static chunks of prange; results are put back in the input order
    perm = np.random.default_rng(12345).permutation(n)
    sub = {k: np.ascontiguousarray(np.asarray(v)[perm]) for k, v in q.items()}
    OP = np.zeros((n, NOUT))
    OP[:, 2] = -1
    bnb_batch(sub["kind"].astype(np.int64), sub["s0"].astype(np.int64), sub["j0"].astype(np.int64),
              sub["q0"].astype(np.float64), sub["cb0"].astype(np.float64), sub["r0"].astype(np.int64),
              sub["t0"].astype(np.int64), *_band_args(rg, band), margin, tol_tail, maxl, scan_cap, OP)
    OUT[perm] = OP
    return OUT


def run_path(rg, band, kind: int, s0: int, j0: int, q0: float, cb0: float, r0: int, t0: int,
             margin: float = 1e-10, maxl: int = 8192, max_events: int = 20_000_000, max_trades: int = 200_000):
    """One exact query with its optimal continuation (tol_tail = 0). Returns (OUT row, trades [m, 3] as
    (entry, exit, side index 0 long / 1 short) in time order)."""
    out = np.zeros(NOUT)
    out[2] = -1
    eva = np.zeros(max_events, np.int64)
    evs = np.zeros(max_events, np.int8)
    evp = np.zeros(max_events, np.int64)
    pth = np.zeros((max_trades, 3), np.int64)
    bnb_query(int(kind), int(s0), int(j0), float(q0), float(cb0), int(r0), int(t0), *_band_args(rg, band), margin,
              0.0, maxl, 2_000_000, True, eva, evs, evp, pth, out)
    m = int(out[10])
    return out, pth[:m][::-1].copy()
