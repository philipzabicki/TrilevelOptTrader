"""Common executor of the position policies of the target pilot (docs/student_target_pilot_contract.md §5).

A position policy requests FLAT / LONG / SHORT (or KEEP) for the decision after the close of t; the order is filled
at the open of t + 1. The executor owns the Student's account (side, q, entry, cash in the solver arithmetic, used
openings) and applies exactly the legality of policy.run_policy / run_policy_soft (same reason codes and precedence;
`_open_reason` / `_qty` are imported from policy.py):

    requested == own side          -> KEEP
    FLAT while in a position       -> CLOSE
    LONG / SHORT while flat        -> TO_LONG / TO_SHORT (an opening)
    the other side in a position   -> TO_LONG / TO_SHORT (a reversal: close + opening, two fills)
    requested change illegal       -> KEEP, the reason code of the requested action is logged (an illegal reversal is
                                      never replaced by a legal CLOSE)

Rows t < warm_keep are forced KEEP (the training rollout starts after the warm-up, FLAT / 10 000). The trade list is
booked by replay.replay (mtm_v2: a position open at the end is valued, never closed); the kernel cash is a
cross-check."""
from __future__ import annotations

import numpy as np
from numba import njit

from ..oracle_action_targets import R_BOUNDARY, R_FILL_NOT_EXECUTABLE, R_LEGAL, R_MIN_HOLD, R_NOT_APPLICABLE
from ..oracle_solver import TRADE_DTYPE
from .policy import _open_reason, _qty

REQ_KEEP = -9                    # request code: no target (M3 when the time model does not say NOW)
KEEP, CLOSE, TO_LONG, TO_SHORT = 0, 1, 2, 3
# outcome codes of the log
O_BOUNDARY = 0                   # t + 1 > L: no decision
O_KEEP_SAME = 1                  # requested own side / no request
O_ACTION = 2                     # the requested change executed
O_REFUSED = 3                    # requested change illegal -> KEEP (reason logged)
O_WARM = 4                       # forced KEEP in the warm-up
OUTCOMES = ("boundary", "keep_same_side", "action", "refused_illegal", "warmup_keep")


@njit(cache=True)
def run_position(req, n_period, L, exe, K, h, pe, fo, X, Y, lotf, equity0, mtm, warm_keep):
    """req[t] in {-9 KEEP, 0 FLAT, 1 LONG, -1 SHORT}. K < 0: unlimited. Returns trades, final cash, openings and
    the per-minute log (side before = side after the fills at opens <= t, reasons, action, outcome, refusal)."""
    n = req.shape[0]
    tr_e = np.zeros(n + 1, np.int64)
    tr_x = np.zeros(n + 1, np.int64)
    tr_s = np.zeros(n + 1, np.int8)
    tr_t = np.zeros(n + 1, np.bool_)
    ntr = 0
    lg_side = np.zeros(n, np.int8)
    lg_used = np.zeros(n, np.int32)
    lg_cash = np.zeros(n)
    lg_reason = np.full((n, 4), R_BOUNDARY, np.uint8)
    lg_act = np.full(n, -1, np.int8)
    lg_out = np.zeros(n, np.int8)
    lg_ref = np.full(n, 255, np.uint8)                # reason of a refused request
    side, q, entry, cash, used = 0, 0.0, -1, equity0, 0
    for t in range(n):
        f = t + 1
        lg_side[t] = side
        lg_used[t] = used
        lg_cash[t] = cash
        if f > L:
            continue
        fill_ok = exe[f]
        rs = lg_reason[t]
        rs[KEEP] = R_LEGAL
        c_after = np.nan
        if side == 0:
            rs[CLOSE] = R_NOT_APPLICABLE
            rs[TO_LONG] = _open_reason(cash, 0, f, L, h, fill_ok, K, used, pe, fo, lotf, mtm)
            rs[TO_SHORT] = _open_reason(cash, 1, f, L, h, fill_ok, K, used, pe, fo, lotf, mtm)
        else:
            sdi = 0 if side > 0 else 1
            cr = R_LEGAL
            if f - entry < h:
                cr = R_MIN_HOLD
            if not fill_ok:
                cr = R_FILL_NOT_EXECUTABLE
            rs[CLOSE] = cr
            if cr == R_LEGAL:
                c_after = (cash - q * Y[sdi, entry]) + q * X[sdi, f]
                cc = c_after if np.isfinite(c_after) else 0.0
                rr = _open_reason(cc, 1 - sdi, f, L, h, fill_ok, K, used, pe, fo, lotf, mtm)
            else:
                rr = cr
            if side > 0:
                rs[TO_LONG] = R_NOT_APPLICABLE
                rs[TO_SHORT] = rr
            else:
                rs[TO_SHORT] = R_NOT_APPLICABLE
                rs[TO_LONG] = rr
        if t < warm_keep:
            lg_act[t] = KEEP
            lg_out[t] = O_WARM
            continue
        r = req[t]
        if r == REQ_KEEP or r == side:
            lg_act[t] = KEEP
            lg_out[t] = O_KEEP_SAME
            continue
        if r == 0:
            a = CLOSE
        elif r > 0:
            a = TO_LONG
        else:
            a = TO_SHORT
        if rs[a] != R_LEGAL:
            lg_act[t] = KEEP
            lg_out[t] = O_REFUSED
            lg_ref[t] = rs[a]
            continue
        lg_act[t] = a
        lg_out[t] = O_ACTION
        if side != 0:                                       # CLOSE or reversal: exit at the open of f
            tr_e[ntr], tr_x[ntr], tr_s[ntr], tr_t[ntr] = entry, f, side, False
            ntr += 1
            cash = c_after
            side, q, entry = 0, 0.0, -1
        if a == TO_LONG or a == TO_SHORT:
            s = 1 if a == TO_LONG else -1
            sdi = 0 if s > 0 else 1
            q = _qty(cash, sdi, f, pe, fo, lotf)
            side, entry = s, f
            used += 1
    if side != 0:                    # mtm_v2: valued at the end (the replay books no exit fill)
        sdi = 0 if side > 0 else 1
        tr_e[ntr], tr_x[ntr], tr_s[ntr], tr_t[ntr] = entry, L + 1, side, True
        ntr += 1
        cash = (cash - q * Y[sdi, entry]) + q * X[sdi, L + 1]
    return (tr_e[:ntr], tr_x[:ntr], tr_s[:ntr], tr_t[:ntr], cash, used, lg_side, lg_used, lg_cash, lg_reason,
            lg_act, lg_out, lg_ref)


def execute(g, req: np.ndarray, K: int | None, h_min: int, warm_keep: int = 0) -> dict:
    """Run the executor on a prepared grid (oracle_budget.Grid, mtm_v2)."""
    from ..oracle_budget import eff_hold
    req = np.ascontiguousarray(req, dtype=np.int8)
    if req.shape[0] != g.n:
        raise ValueError(f"requests {req.shape[0]} != grid minutes {g.n}")
    out = run_position(req, g.n, g.L, g.exe, -1 if K is None else int(K), eff_hold(h_min), g.pe, g.fo, g.X, g.Y,
                       g.lotf, g.equity0, bool(getattr(g, "mtm", False)), int(warm_keep))
    (e, x, s, term, cash, used, side, usedl, lcash, reason, act, outc, refr) = out
    tr = np.zeros(len(e), dtype=TRADE_DTYPE)
    tr["entry"], tr["exit"], tr["side"], tr["terminal"] = e, x, s, term
    return {"trades": tr, "cash_final_solver": float(cash), "openings": int(used),
            "log": {"side_before": side, "used_before": usedl, "cash_before_solver": lcash, "reason": reason,
                    "action": act, "outcome": outc, "refused_reason": refr, "request": req}}


def side_after_open(g, trades) -> np.ndarray:
    """Side of an account after the fills at the open of every minute (= side before the decision at that row)."""
    from ..oracle_action_targets import reference_states
    return reference_states(g, trades)["side"].astype(np.int8)
