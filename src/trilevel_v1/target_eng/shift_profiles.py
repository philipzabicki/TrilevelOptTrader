"""Raw economic profiles of shifting the position changes of a source path (contract §4–§6).

Event = a real change of side at the open of minute u: OPEN (FLAT -> s), CLOSE (s -> FLAT), REVERSAL (s -> -s: two
fills on the same open, closing + opposite opening, shifted together). Holding is not an event; the mtm_v2 end of an
open trade is a valuation, never an event / order.

Candidate of event k: fill minute c = u + d for every integer d in [d_min, d_max] (planning assumption ±15), every
other moment of the source schedule frozen. Continuous normalised score (costs_v1):

    q = E / (P_j (1 + f_j)),  m = 1 + r / (P_j (1 + f_j)),  G(schedule) = sum log m_k
    dG(d) = G(schedule with event k at u + d) - G(source schedule)        (same policy on both sides)

A plain shift changes one trade factor, a reversal the two adjacent ones; everything else cancels (E-independent).
Cost: O(N) arrays + O(M * B) kernel; no solver, no Q, no full path per candidate.

Candidate status (int8, STATUS_NAMES): a candidate outside the period, on a gap, in an order conflict with the
neighbouring events, with an unpriced settlement, depending on the undecided boundary-funding semantics, or with a
non-positive / non-finite multiplier gets its own status and NaN dG — never 0. Legality under the old teacher (K,
h_min, epsilon, forced KEEP) is not a status here: the kernel never sees those parameters.
dG > 0 is kept (no clipping): the source path is not the optimum of the new score.

Policy (explicit argument, no default): continuous_shift_score_v1 (historical profiles: boundary receipts and
reversal settlements PENDING, diagnostics D1 / D2 / D3) or continuous_shift_score_v2 (approved adverse order: no
PENDING; arithmetic of the former D3). In v2 the profiles are the CONDITIONAL single-event view (all other moments
frozen); the approved joint distribution of all moments is computed by joint_shift."""
from __future__ import annotations

import numpy as np
from numba import njit, prange

from .costs_v1 import POLICIES, PROD_MODE, CostArrays

OK, OUT_OF_HORIZON, NO_DATA, ORDER_COINCIDENT, ORDER_CROSSING = 0, 1, 2, 3, 4
PENDING_FUNDING, NO_FUNDING_PRICE, NONPOSITIVE_MULT, NONFINITE, BASE_UNSCORABLE = 5, 6, 7, 8, 9
STATUS_NAMES = ("OK", "OUT_OF_HORIZON", "NO_DATA", "ORDER_CONFLICT_COINCIDENT", "ORDER_CONFLICT_CROSSING",
                "PENDING_FUNDING_SEMANTICS", "NO_FUNDING_PRICE", "NONPOSITIVE_MULTIPLIER", "NONFINITE",
                "BASE_UNSCORABLE")
KIND_OPEN, KIND_CLOSE, KIND_REVERSAL = 0, 1, 2
KIND_NAMES = ("OPEN", "CLOSE", "REVERSAL")
COMP_NAMES = ("a_price", "a_fee", "a_fund_interior", "a_fund_boundary", "a_log_m",
              "b_price", "b_fee", "b_fund_interior", "b_fund_boundary", "b_log_m")
DIAG_NAMES = ("dG_diag_D1_settle_before_fill", "dG_diag_D2_settle_after_fill", "dG_diag_D3_charges_only")


# ------------------------------------------------------------------------------------------------ events
def events_of(trades, L: int) -> dict:
    """Events of a source trade list (structured: entry, exit, side, terminal; time order), strictly increasing.
    lo / hi = minutes of the previous / next event (0 / L + 1 at the ends; the terminal valuation is no event)."""
    # contiguous copies (fields of a structured array are strided views: one kernel signature for every source)
    ent = np.ascontiguousarray(trades["entry"], np.int64)
    ex = np.ascontiguousarray(trades["exit"], np.int64)
    sd = np.ascontiguousarray(trades["side"], np.int64)
    term = np.ascontiguousarray(trades["terminal"], bool)
    N = len(ent)
    if N:
        if np.any(ex <= ent) or np.any(sd == 0):
            raise ValueError("source trade with exit <= entry or side 0")
        if np.any(ent[1:] < ex[:-1]):
            raise ValueError("source trades overlap")
        if np.any(term[:-1]) or (term[-1] and ex[-1] != L + 1) or np.any(ex[~term] > L):
            raise ValueError("source terminal flags / exits outside [1, L]")
        if ent[0] < 1:
            raise ValueError("source entry before minute 1")
    ent_rev = np.zeros(N, bool)
    ex_rev = np.zeros(N, bool)
    if N > 1:
        rv = ent[1:] == ex[:-1]
        if np.any(rv & (sd[1:] == sd[:-1])):
            raise ValueError("source re-enters the same side on the same open (forbidden by the contract)")
        ent_rev[1:] = rv
        ex_rev[:-1] = rv
    idx = np.arange(N, dtype=np.int64)
    # opens from FLAT
    o_m = ~ent_rev
    u_o, ta_o, tb_o, k_o = ent[o_m], np.full(o_m.sum(), -1), idx[o_m], np.full(o_m.sum(), KIND_OPEN)
    # closes / reversals at the exits of non-terminal trades
    c_m = ~term
    rv_m = c_m & ex_rev
    cl_m = c_m & ~ex_rev
    u_c, ta_c, tb_c, k_c = ex[cl_m], idx[cl_m], np.full(cl_m.sum(), -1), np.full(cl_m.sum(), KIND_CLOSE)
    u_r, ta_r, tb_r, k_r = ex[rv_m], idx[rv_m], idx[rv_m] + 1, np.full(rv_m.sum(), KIND_REVERSAL)
    u = np.concatenate([u_o, u_c, u_r]).astype(np.int64)
    ta = np.concatenate([ta_o, ta_c, ta_r]).astype(np.int64)
    tb = np.concatenate([tb_o, tb_c, tb_r]).astype(np.int64)
    kind = np.concatenate([k_o, k_c, k_r]).astype(np.int8)
    order = np.argsort(u, kind="stable")
    u, ta, tb, kind = u[order], ta[order], tb[order], kind[order]
    if len(u) > 1 and np.any(np.diff(u) <= 0):
        raise ValueError("two events on the same open")
    lo = np.r_[0, u[:-1]].astype(np.int64)
    hi = np.r_[u[1:], L + 1].astype(np.int64)
    from_side = np.where(ta >= 0, sd[np.maximum(ta, 0)], 0).astype(np.int8)
    to_side = np.where(tb >= 0, sd[np.maximum(tb, 0)], 0).astype(np.int8)
    return {"u": u, "lo": lo, "hi": hi, "ta": ta, "tb": tb, "kind": kind, "from_side": from_side,
            "to_side": to_side, "tr_entry": ent, "tr_exit": ex, "tr_side": sd, "tr_terminal": term,
            "tr_entry_rev": ent_rev, "tr_exit_rev": ex_rev, "n_trades": N}


def side_after(trades, n: int) -> np.ndarray:
    """Side of the source path after the fills at the open of every row t in [0, n) (labels.reference_side)."""
    s = np.zeros(n + 1, np.int64)
    ent = np.asarray(trades["entry"], np.int64)
    ex = np.minimum(np.asarray(trades["exit"], np.int64), n)
    sd = np.asarray(trades["side"], np.int64)
    np.add.at(s, ent, sd)
    np.add.at(s, ex, -sd)
    return np.cumsum(s)[:n].astype(np.int8)


# ------------------------------------------------------------------------------------------------ kernel
@njit(cache=True, inline="always")
def _bnd(F, s, is_rev, mode, is_exit):
    """Boundary funding per unit of a fill on a settlement minute: (amount, pending, unpriced)."""
    if F != F:
        return 0.0, False, True
    if F == 0.0:
        return 0.0, False, False
    a = -s * F
    if mode == 0:
        if is_rev or a > 0.0:
            return 0.0, True, False
        return a, False, False
    if mode == 1:
        return (a if is_exit else 0.0), False, False
    if mode == 2:
        return (0.0 if is_exit else a), False, False
    return min(a, 0.0), False, False          # mode 3 (D3 diagnostic of v1) and mode 4 (production v2)


@njit(cache=True)
def _trade(j, e, s, term, ent_rev, ex_rev, L, o, c, fee, Fm, Gp, Up, mode, comp):
    """Factor of one trade (entry j, exit e or terminal valuation, side s). comp <- price, fee, funding interior,
    funding boundary (per unit of entry capital P_j (1 + f_j)), m. Returns 0 ok, 5 pending, 6 unpriced,
    7 non-positive, 8 non-finite."""
    for z in range(5):
        comp[z] = np.nan
    P = o[j]
    fj = fee[j]
    den = P * (1.0 + fj)
    if term:
        px = c[L]
        fe = 0.0
        ei = L + 1
    else:
        px = o[e]
        fe = fee[e]
        ei = e
    if Up[ei] - Up[j + 1] > 0:
        return 6
    price = s * (px - P)
    fees = -fj * P - fe * px
    fint = -s * (Gp[ei] - Gp[j + 1])
    a1, p1, u1 = _bnd(Fm[j], s, ent_rev, mode, False)
    bnd, pend, unp = a1, p1, u1
    if not term:
        a2, p2, u2 = _bnd(Fm[e], s, ex_rev, mode, True)
        bnd += a2
        pend = pend or p2
        unp = unp or u2
    if unp:
        return 6
    r = price + fees + fint + bnd
    m = 1.0 + r / den
    comp[0] = price / den
    comp[1] = fees / den
    comp[2] = fint / den
    comp[3] = bnd / den
    comp[4] = m
    if pend:
        return 5
    if not np.isfinite(m):
        return 8
    if m <= 0.0:
        return 7
    return 0


@njit(cache=True)
def _combine(a, b):
    """Status precedence of two trade codes: unpriced > pending > non-finite > non-positive > ok."""
    for code in (6, 5, 8, 7):
        if a == code or b == code:
            return code
    return 0


@njit(cache=True)
def _base(tr_ent, tr_ex, tr_side, tr_term, tr_ent_rev, tr_ex_rev, L, o, c, fee, Fm, Gp, Up, blog, bst):
    comp = np.empty(5)
    for i in range(tr_ent.shape[0]):
        for mode in range(5):
            code = _trade(tr_ent[i], tr_ex[i], float(tr_side[i]), tr_term[i], tr_ent_rev[i], tr_ex_rev[i], L, o, c,
                          fee, Fm, Gp, Up, mode, comp)
            bst[i, mode] = code
            blog[i, mode] = np.log(comp[4]) if code == 0 else np.nan


@njit(cache=True, parallel=True)
def _profiles(kind, u, lo, hi, ta, tb, tr_ent, tr_ex, tr_side, tr_term, tr_ent_rev, tr_ex_rev, blog, bst,
              L, o, c, fee, exe_ok, Fm, Gp, Up, dmin, B, pmode, st, dG, dGd, comp):
    M = u.shape[0]
    for k in prange(M):
        ca = np.empty(5)
        cb = np.empty(5)
        rev = kind[k] == 2
        a = ta[k]
        bt = tb[k]
        for b in range(B):
            for z in range(10):
                comp[k, b, z] = np.nan
            for z in range(3):
                dGd[k, b, z] = np.nan
            dG[k, b] = np.nan
            cn = u[k] + dmin + b
            if cn < 1 or cn > L:
                st[k, b] = 1
                continue
            if cn <= lo[k] or cn >= hi[k]:
                st[k, b] = 3 if (cn == lo[k] or cn == hi[k]) else 4
                continue
            if not exe_ok[cn]:
                st[k, b] = 2
                continue
            if (a >= 0 and bst[a, pmode] != 0) or (bt >= 0 and bst[bt, pmode] != 0):
                st[k, b] = 9
                continue
            code = 0
            for it in range(4):
                mode = pmode if it == 0 else it
                lg = 0.0
                base = 0.0
                ca_code = 0
                cb_code = 0
                if a >= 0:
                    ca_code = _trade(tr_ent[a], cn, float(tr_side[a]), False, tr_ent_rev[a], rev, L, o, c, fee, Fm,
                                     Gp, Up, mode, ca)
                    lg += np.log(ca[4]) if ca[4] > 0.0 else np.nan
                    base += blog[a, mode]
                if bt >= 0:
                    cb_code = _trade(cn, tr_ex[bt], float(tr_side[bt]), tr_term[bt], rev, tr_ex_rev[bt], L, o, c, fee,
                                     Fm, Gp, Up, mode, cb)
                    lg += np.log(cb[4]) if cb[4] > 0.0 else np.nan
                    base += blog[bt, mode]
                mc = _combine(ca_code, cb_code)
                if it == 0:
                    code = mc
                    st[k, b] = code
                    if a >= 0:
                        for z in range(4):
                            comp[k, b, z] = ca[z]
                        comp[k, b, 4] = np.log(ca[4]) if ca[4] > 0.0 else np.nan
                    if bt >= 0:
                        for z in range(4):
                            comp[k, b, 5 + z] = cb[z]
                        comp[k, b, 9] = np.log(cb[4]) if cb[4] > 0.0 else np.nan
                    if code == 0:
                        dG[k, b] = lg - base
                        break
                    if code != 5:
                        break
                    comp[k, b, 3] = np.nan
                    comp[k, b, 8] = np.nan
                    comp[k, b, 4] = np.nan
                    comp[k, b, 9] = np.nan
                else:
                    ok_base = (a < 0 or bst[a, mode] == 0) and (bt < 0 or bst[bt, mode] == 0)
                    if mc == 0 and ok_base:
                        dGd[k, b, mode - 1] = lg - base


def build_profiles(ca: CostArrays, trades, d_min: int, d_max: int, policy: str) -> dict:
    """Raw profiles of every event of `trades` on the cost arrays `ca` for every integer shift in [d_min, d_max]
    under the named scoring policy (explicit, no default). No teacher parameter is accepted (f / K / h_min /
    epsilon / budget / masks)."""
    if policy not in POLICIES:
        raise ValueError(f"unknown scoring policy {policy!r}")
    pmode = int(PROD_MODE[policy])
    if not (isinstance(d_min, (int, np.integer)) and isinstance(d_max, (int, np.integer)) and d_min <= 0 <= d_max):
        raise ValueError("shift range must be integers with d_min <= 0 <= d_max")
    ev = events_of(trades, ca.L)
    B = int(d_max - d_min + 1)
    M = len(ev["u"])
    N = ev["n_trades"]
    blog = np.full((N, 5), np.nan)
    bst = np.zeros((N, 5), np.int8)
    tr_side = ev["tr_side"].astype(np.int64)
    if N:
        _base(ev["tr_entry"], ev["tr_exit"], tr_side, ev["tr_terminal"], ev["tr_entry_rev"], ev["tr_exit_rev"],
              ca.L, ca.open, ca.close, ca.fee, ca.Fm, ca.Gp, ca.Up, blog, bst)
    st = np.zeros((M, B), np.int8)
    dG = np.full((M, B), np.nan)
    dGd = np.full((M, B, 3), np.nan)
    comp = np.full((M, B, 10), np.nan)
    if M:
        _profiles(ev["kind"], ev["u"], ev["lo"], ev["hi"], ev["ta"], ev["tb"], ev["tr_entry"], ev["tr_exit"], tr_side,
                  ev["tr_terminal"], ev["tr_entry_rev"], ev["tr_exit_rev"], blog, bst, ca.L, ca.open, ca.close,
                  ca.fee, ca.exe_ok, ca.Fm, ca.Gp, ca.Up, int(d_min), B, pmode, st, dG, dGd, comp)
    return {"events": ev, "d_min": int(d_min), "d_max": int(d_max), "policy": policy, "status": st, "dG": dG,
            "dG_diag": dGd, "comp": comp, "base_log_m": blog[:, pmode], "base_status": bst[:, pmode]}


def source_log_growth(prof: dict) -> float:
    """G of the source schedule in the new continuous score (NaN if any trade factor is unscorable)."""
    b = prof["base_log_m"]
    return float(np.sum(b)) if np.all(prof["base_status"] == 0) else float("nan")


# ------------------------------------------------------------------------------------------------ tables
def profile_frame(prof: dict, ca: CostArrays):
    """Long Polars table: one row per (event, shift)."""
    import polars as pl
    ev = prof["events"]
    M, B = prof["status"].shape
    d = np.arange(prof["d_min"], prof["d_max"] + 1, dtype=np.int64)
    k = np.repeat(np.arange(M, dtype=np.int64), B)
    dd = np.tile(d, M)
    u = np.repeat(ev["u"], B)
    cnd = u + dd
    inside = (cnd >= 0) & (cnd < ca.n)
    cc = np.clip(cnd, 0, ca.n - 1)
    cols = {
        "event_id": k.astype(np.int32), "kind": np.repeat(ev["kind"], B), "from_side": np.repeat(ev["from_side"], B),
        "to_side": np.repeat(ev["to_side"], B), "u_row": u.astype(np.int32), "u_ns": ca.t_ns[np.repeat(ev["u"], B)],
        "delta": dd.astype(np.int8), "c_row": cnd.astype(np.int32),
        "c_ns": np.where(inside, ca.t_ns[cc], np.int64(-1)),
        "status": prof["status"].reshape(-1), "dG": prof["dG"].reshape(-1), "loss_vs_source": -prof["dG"].reshape(-1),
        "settlement_at_c": inside & ca.has_settle[cc], "fee_uncertain_at_c": inside & ca.fee_uncertain[cc],
    }
    comp = prof["comp"].reshape(M * B, 10)
    for i, nm in enumerate(COMP_NAMES):
        cols[nm] = comp[:, i]
    dgd = prof["dG_diag"].reshape(M * B, 3)
    for i, nm in enumerate(DIAG_NAMES):
        cols[nm] = dgd[:, i]
    return pl.DataFrame(cols)


def event_frame(prof: dict, ca: CostArrays):
    import polars as pl
    ev = prof["events"]
    blog = prof["base_log_m"]
    ta, tb = ev["ta"], ev["tb"]
    return pl.DataFrame({
        "event_id": np.arange(len(ev["u"]), dtype=np.int32), "kind": ev["kind"], "from_side": ev["from_side"],
        "to_side": ev["to_side"], "u_row": ev["u"].astype(np.int32), "u_ns": ca.t_ns[ev["u"]],
        "prev_event_row": ev["lo"].astype(np.int32), "next_event_row": ev["hi"].astype(np.int32),
        "trade_a": ta.astype(np.int32), "trade_b": tb.astype(np.int32),
        "base_log_m_a": np.where(ta >= 0, blog[np.maximum(ta, 0)] if len(blog) else np.nan, np.nan),
        "base_log_m_b": np.where(tb >= 0, blog[np.maximum(tb, 0)] if len(blog) else np.nan, np.nan)})


def status_counts(st: np.ndarray) -> dict:
    bc = np.bincount(st.reshape(-1).astype(np.int64), minlength=len(STATUS_NAMES))
    return {STATUS_NAMES[i]: int(bc[i]) for i in range(len(STATUS_NAMES))}
