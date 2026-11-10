"""Closed-loop decision rule of a Student on its OWN account (contract §6), then the shared accounting (replay.py).

The kernel walks the decisions after the close of every minute t of the evaluation horizon (fill at the open of
t + 1). Its only inputs are the causal market matrix of the period, the model and the execution grid; the account
state (side, q, entry, cash in the solver arithmetic, openings used) is the Student's own and is updated by its own
fills. Legality is the rule of oracle_action_targets.legality / oracle_budget.legal_actions (same reason codes and
precedence); context columns are rebuilt from the own state. KEEP = 0; the best legal action with a head is taken
only if its predicted advantage is strictly > 0 (exact tie -> KEEP; ties among actions: CLOSE, TO_LONG, TO_SHORT).
The resulting trade list is booked by replay.replay (fees, funding, rounding, terminal close); the kernel's own
cash (solver arithmetic) is only a cross-check of the booking and the zero-quantity rule."""
from __future__ import annotations

import numpy as np
from numba import njit

from ..oracle_action_targets import (R_BOUNDARY, R_BUDGET, R_FILL_NOT_EXECUTABLE, R_LEGAL, R_MIN_HOLD, R_NO_EXIT,
                                     R_NOT_APPLICABLE, R_ZERO_QTY)
from ..oracle_solver import TRADE_DTYPE
from .models import model_row, tree_row

KEEP, CLOSE, TO_LONG, TO_SHORT = 0, 1, 2, 3
# choice codes of the decision log
C_KEEP_NO_LEGAL = 0          # fill executable but no legal action with a head besides KEEP
C_KEEP_NOT_POSITIVE = 1      # best predicted advantage <= 0
C_ACTION = 2                 # a non-KEEP action taken
C_NOT_EXECUTABLE = 3         # no executable fill at t + 1 (only KEEP)
C_BOUNDARY = 4               # t + 1 > L: no decision (terminal close after L if in position)
CHOICES = ("keep_no_legal_alternative", "keep_best_not_positive", "action", "keep_fill_not_executable",
           "boundary_no_decision")


@njit(cache=True, inline="always")
def _qty(cash, sd, j, pe, fo, lotf):
    if not cash > 0.0:
        return 0.0
    x = cash / (pe[sd, j] * (1.0 + fo[j]))
    return np.floor(x * lotf + 1e-9) / lotf


@njit(cache=True, inline="always")
def _open_reason(cash, sd, f, L, h, fill_ok, K, used, pe, fo, lotf, mtm):
    r = R_LEGAL
    if _qty(cash, sd, min(f, pe.shape[1] - 1), pe, fo, lotf) <= 0.0:
        r = R_ZERO_QTY
    if f + h > L + 1 and not mtm:               # mtm_v2: the position may stay open at the valuation end
        r = R_NO_EXIT
    if K >= 0 and K - used <= 0:
        r = R_BUDGET
    if not fill_ok:
        r = R_FILL_NOT_EXECUTABLE
    return r


@njit(cache=True)
def run_policy(Xm, use_budget_ctx, n_period, L, exe, K, h, pe, fo, X, Y, lotf, equity0, mtm,
               kind, head_ok, med, mu, sd, b, beta, roots, feat, thr, left, right, dleft, mtype, val):
    """Xm [n, pm] causal market features of the period (row t = information after the close of t).
    K < 0: unlimited. Returns trades (entry, exit, side, terminal), final cash and the per-minute decision log."""
    n, pm = Xm.shape
    pc = 4 if use_budget_ctx else 3
    x = np.empty(pm + pc)
    tr_e = np.zeros(n + 1, np.int64)
    tr_x = np.zeros(n + 1, np.int64)
    tr_s = np.zeros(n + 1, np.int8)
    tr_t = np.zeros(n + 1, np.bool_)
    ntr = 0
    lg_side = np.zeros(n, np.int8)
    lg_used = np.zeros(n, np.int32)
    lg_hold = np.zeros(n, np.int32)
    lg_brate = np.full(n, np.nan)
    lg_cash = np.zeros(n)
    lg_reason = np.full((n, 4), R_BOUNDARY, np.uint8)
    lg_pred = np.full((n, 3), np.nan)
    lg_act = np.full(n, -1, np.int8)
    lg_choice = np.full(n, C_BOUNDARY, np.int8)
    side, q, entry, cash, used = 0, 0.0, -1, equity0, 0
    for t in range(n):
        f = t + 1
        lg_side[t] = side
        lg_used[t] = used
        lg_cash[t] = cash
        hold_left = max(0, entry + h - f) if side != 0 else 0
        lg_hold[t] = hold_left
        if f > L:
            continue                                        # boundary rows: no decision
        rem_days = max((n_period - t) / 1440.0, 1.0 / 1440.0)
        brate = (K - used) / rem_days if K >= 0 else np.nan
        lg_brate[t] = brate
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
        if not fill_ok:
            lg_act[t] = KEEP
            lg_choice[t] = C_NOT_EXECUTABLE
            continue
        # context from the own account, model input x = [market, context]
        for j in range(pm):
            x[j] = Xm[t, j]
        x[pm] = 1.0 if side > 0 else 0.0
        x[pm + 1] = 1.0 if side < 0 else 0.0
        x[pm + 2] = float(hold_left)
        if use_budget_ctx:
            x[pm + 3] = brate
        best, besta, nleg = 0.0, KEEP, 0
        for a in range(1, 4):
            if rs[a] != R_LEGAL or not head_ok[a - 1]:
                continue
            v = model_row(x, a - 1, kind, head_ok, med, mu, sd, b, beta, roots, feat, thr, left, right, dleft,
                          mtype, val)
            lg_pred[t, a - 1] = v
            if not np.isfinite(v):
                continue
            nleg += 1
            if v > best:                                   # strict: tie with KEEP (0) or an earlier action stays
                best, besta = v, a
        lg_act[t] = besta
        lg_choice[t] = C_ACTION if besta != KEEP else (C_KEEP_NO_LEGAL if nleg == 0 else C_KEEP_NOT_POSITIVE)
        if besta == KEEP:
            continue
        if side != 0:                                       # CLOSE or reversal: exit at the open of f
            tr_e[ntr], tr_x[ntr], tr_s[ntr], tr_t[ntr] = entry, f, side, False
            ntr += 1
            cash = c_after
            side, q, entry = 0, 0.0, -1
        if besta == TO_LONG or besta == TO_SHORT:
            s = 1 if besta == TO_LONG else -1
            sdi = 0 if s > 0 else 1
            q = _qty(cash, sdi, f, pe, fo, lotf)
            side, entry = s, f
            used += 1
    if side != 0:                    # close_v1: forced terminal close at the end of L; mtm_v2: valued, stays open
        sdi = 0 if side > 0 else 1
        tr_e[ntr], tr_x[ntr], tr_s[ntr], tr_t[ntr] = entry, L + 1, side, True
        ntr += 1
        cash = (cash - q * Y[sdi, entry]) + q * X[sdi, L + 1]
    return (tr_e[:ntr], tr_x[:ntr], tr_s[:ntr], tr_t[:ntr], cash, used, lg_side, lg_used, lg_hold, lg_brate,
            lg_cash, lg_reason, lg_pred, lg_act, lg_choice)


def simulate(g, Xm: np.ndarray, K: int | None, h_min: int, fl, use_budget_ctx: bool) -> dict:
    """Run the kernel on the prepared grid g (oracle_budget.Grid of the evaluation period)."""
    from ..oracle_budget import eff_hold
    if Xm.shape[0] != g.n:
        raise ValueError(f"market rows {Xm.shape[0]} != horizon minutes {g.n}")
    out = run_policy(np.ascontiguousarray(Xm, dtype=np.float64), bool(use_budget_ctx), g.n, g.L, g.exe,
                     -1 if K is None else int(K), eff_hold(h_min), g.pe, g.fo, g.X, g.Y, g.lotf, g.equity0,
                     bool(getattr(g, "mtm", False)), *fl.args())
    (e, x, s, term, cash, used, side, usedl, hold, brate, lcash, reason, pred, act, choice) = out
    tr = np.zeros(len(e), dtype=TRADE_DTYPE)
    tr["entry"], tr["exit"], tr["side"], tr["terminal"] = e, x, s, term
    return {"trades": tr, "cash_final_solver": float(cash), "openings": int(used),
            "log": {"side_before": side, "used_before": usedl, "hold_left": hold, "budget_rate": brate,
                    "cash_before_solver": lcash, "reason": reason, "pred": pred, "action": act, "choice": choice}}


# ------------------------------------------------------------------------------------------------ v2 action chooser
@njit(cache=True)
def run_policy_soft(Xm, use_budget_ctx, n_period, L, exe, K, h, pe, fo, X, Y, lotf, equity0, mtm,
                    roots, feat, thr, left, right, dleft, mtype, val, warm_keep):
    """The pilot v2 Student (students/soft.py): the same legality and own-account context as run_policy; the model
    gives four raw logits (KEEP learned, not a fixed zero) and the legal argmax is taken (exact ties: KEEP, CLOSE,
    TO_LONG, TO_SHORT). No threshold. Rows t < warm_keep are forced KEEP (training rollout warm-up, contract §6;
    0 in the evaluation). Returns the same tuple as run_policy (pred = the 4 logits)."""
    n, pm = Xm.shape
    pc = 4 if use_budget_ctx else 3
    x = np.empty(pm + pc)
    tr_e = np.zeros(n + 1, np.int64)
    tr_x = np.zeros(n + 1, np.int64)
    tr_s = np.zeros(n + 1, np.int8)
    tr_t = np.zeros(n + 1, np.bool_)
    ntr = 0
    lg_side = np.zeros(n, np.int8)
    lg_used = np.zeros(n, np.int32)
    lg_hold = np.zeros(n, np.int32)
    lg_brate = np.full(n, np.nan)
    lg_cash = np.zeros(n)
    lg_q = np.zeros(n)
    lg_entry = np.full(n, -1, np.int64)
    lg_reason = np.full((n, 4), R_BOUNDARY, np.uint8)
    lg_pred = np.full((n, 4), np.nan)
    lg_act = np.full(n, -1, np.int8)
    lg_choice = np.full(n, C_BOUNDARY, np.int8)
    side, q, entry, cash, used = 0, 0.0, -1, equity0, 0
    for t in range(n):
        f = t + 1
        lg_side[t] = side
        lg_used[t] = used
        lg_cash[t] = cash
        lg_q[t] = q
        lg_entry[t] = entry
        hold_left = max(0, entry + h - f) if side != 0 else 0
        lg_hold[t] = hold_left
        if f > L:
            continue
        rem_days = max((n_period - t) / 1440.0, 1.0 / 1440.0)
        brate = (K - used) / rem_days if K >= 0 else np.nan
        lg_brate[t] = brate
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
        if not fill_ok:
            lg_act[t] = KEEP
            lg_choice[t] = C_NOT_EXECUTABLE
            continue
        nleg = 0
        for a in range(1, 4):
            if rs[a] == R_LEGAL:
                nleg += 1
        if nleg == 0:
            lg_act[t] = KEEP
            lg_choice[t] = C_KEEP_NO_LEGAL
            continue
        if t < warm_keep:
            lg_act[t] = KEEP
            lg_choice[t] = C_KEEP_NOT_POSITIVE
            continue
        for j in range(pm):
            x[j] = Xm[t, j]
        x[pm] = 1.0 if side > 0 else 0.0
        x[pm + 1] = 1.0 if side < 0 else 0.0
        x[pm + 2] = float(hold_left)
        if use_budget_ctx:
            x[pm + 3] = brate
        best = tree_row(x, 0, roots, feat, thr, left, right, dleft, mtype, val)
        lg_pred[t, 0] = best
        besta = KEEP
        for a in range(1, 4):
            if rs[a] != R_LEGAL:
                continue
            v = tree_row(x, a, roots, feat, thr, left, right, dleft, mtype, val)
            lg_pred[t, a] = v
            if v > best:                                   # strict: ties keep the earlier (KEEP first)
                best, besta = v, a
        lg_act[t] = besta
        lg_choice[t] = C_ACTION if besta != KEEP else C_KEEP_NOT_POSITIVE
        if besta == KEEP:
            continue
        if side != 0:
            tr_e[ntr], tr_x[ntr], tr_s[ntr], tr_t[ntr] = entry, f, side, False
            ntr += 1
            cash = c_after
            side, q, entry = 0, 0.0, -1
        if besta == TO_LONG or besta == TO_SHORT:
            s = 1 if besta == TO_LONG else -1
            sdi = 0 if s > 0 else 1
            q = _qty(cash, sdi, f, pe, fo, lotf)
            side, entry = s, f
            used += 1
    if side != 0:
        sdi = 0 if side > 0 else 1
        tr_e[ntr], tr_x[ntr], tr_s[ntr], tr_t[ntr] = entry, L + 1, side, True
        ntr += 1
        cash = (cash - q * Y[sdi, entry]) + q * X[sdi, L + 1]
    return (tr_e[:ntr], tr_x[:ntr], tr_s[:ntr], tr_t[:ntr], cash, used, lg_side, lg_used, lg_hold, lg_brate,
            lg_cash, lg_reason, lg_pred, lg_act, lg_choice, lg_q, lg_entry)


def simulate_soft(g, Xm: np.ndarray, K: int | None, h_min: int, fl, use_budget_ctx: bool, warm_keep: int = 0) -> dict:
    from ..oracle_budget import eff_hold
    if Xm.shape[0] != g.n:
        raise ValueError(f"market rows {Xm.shape[0]} != horizon minutes {g.n}")
    out = run_policy_soft(np.ascontiguousarray(Xm, dtype=np.float64), bool(use_budget_ctx), g.n, g.L, g.exe,
                          -1 if K is None else int(K), eff_hold(h_min), g.pe, g.fo, g.X, g.Y, g.lotf, g.equity0,
                          bool(getattr(g, "mtm", False)), fl.roots, fl.feat, fl.thr, fl.left, fl.right, fl.dleft,
                          fl.mtype, fl.val, int(warm_keep))
    (e, x, s, term, cash, used, side, usedl, hold, brate, lcash, reason, pred, act, choice, lq, lent) = out
    tr = np.zeros(len(e), dtype=TRADE_DTYPE)
    tr["entry"], tr["exit"], tr["side"], tr["terminal"] = e, x, s, term
    return {"trades": tr, "cash_final_solver": float(cash), "openings": int(used),
            "log": {"side_before": side, "used_before": usedl, "hold_left": hold, "budget_rate": brate,
                    "cash_before_solver": lcash, "q_before": lq, "entry_before": lent, "reason": reason,
                    "pred": pred, "action": act, "choice": choice}}
