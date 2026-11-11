"""Closed-loop replay of a neural (or tree) Student on its OWN account (docs/neural_students_contract.md §6).

The market embedding z_t (computed once per period by the encoder in eval mode, it does not depend on decisions)
is the only market input of the replay for a neural Student; the 8 context columns are rebuilt every minute from the
Student's own account (data.ctx_fill) and the small head runs here in float64 (exported float32 weights, exact-erf
GELU). Tree controls (LightGBM) use x = [market BASE+, context] with the compiled trees (students/models.tree_row).
Legality, fills and the account are those of students/tp_exec._run_core / policy.run_policy (same reason codes,
_open_reason / _qty imported; fill at the open of t + 1; mtm_v2, nothing is closed at the end).

Decision rules (no threshold, no hysteresis, no pacing):
  T1_POSITION        3 side scores (FLAT, LONG, SHORT); argmax over the sides reachable by a legal action plus the
                     own side (= KEEP); ties: own side, then FLAT, LONG, SHORT; FLAT -> CLOSE, other side -> TO_*
  T2_ADVANTAGE       KEEP = 0, predicted advantages of the legal CLOSE / TO_LONG / TO_SHORT; strict argmax, ties KEEP,
                     then CLOSE, TO_LONG, TO_SHORT
  T3_SOFT_PREFERENCE 4 logits, legal argmax, ties KEEP, CLOSE, TO_LONG, TO_SHORT
Rows with no legal action besides KEEP are KEEP without evaluating the head; rows t < warm_keep are KEEP (training
rollout from the end of the warm-up). `force[t] >= 0` replaces the head's choice at row t (only used to make the
trajectory follow the native PyTorch head where the float64 kernel and the library disagree; recorded)."""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from ...oracle_action_targets import R_BOUNDARY, R_FILL_NOT_EXECUTABLE, R_LEGAL, R_MIN_HOLD, R_NOT_APPLICABLE
from ...oracle_solver import TRADE_DTYPE
from ..models import tree_row
from ..policy import _open_reason, _qty
from .data import ctx_fill

KEEP, CLOSE, TO_LONG, TO_SHORT = 0, 1, 2, 3
TARGET_CODE = {"T1_POSITION": 1, "T2_ADVANTAGE": 2, "T3_SOFT_PREFERENCE": 3}
N_SCORE = {1: 3, 2: 3, 3: 4}
# choice codes
CH_BOUNDARY, CH_WARM, CH_FORCED_KEEP, CH_HEAD, CH_FORCE = 0, 1, 2, 3, 4
CHOICES = ("boundary", "warmup_keep", "keep_no_legal_alternative", "head", "forced_native")
SQRT1_2 = 0.7071067811865476


@njit(cache=True, inline="always")
def _gelu(x):
    return 0.5 * x * (1.0 + math.erf(x * SQRT1_2))


@njit(cache=True)
def head_scores(z, c, W1, b1, W2, b2, out):
    """out = W2 GELU(W1 [z, c] + b1) + b2 (float64)."""
    nh, nz = W1.shape[0], z.shape[0]
    hbuf = np.empty(nh)
    for i in range(nh):
        s = b1[i]
        for j in range(nz):
            s += W1[i, j] * z[j]
        for j in range(c.shape[0]):
            s += W1[i, nz + j] * c[j]
        hbuf[i] = _gelu(s)
    for k in range(W2.shape[0]):
        s = b2[k]
        for i in range(nh):
            s += W2[k, i] * hbuf[i]
        out[k] = s


@njit(cache=True, inline="always")
def choose(target, sc, rs, side):
    """Action of the decision rule from the scores and the legality of this row (module doc)."""
    if target == 1:
        cur = 0 if side == 0 else (1 if side > 0 else 2)
        best_c, best = cur, sc[cur]
        for c in range(3):
            if c == cur:
                continue
            a = CLOSE if c == 0 else (TO_LONG if c == 1 else TO_SHORT)
            if rs[a] == R_LEGAL and sc[c] > best:
                best_c, best = c, sc[c]
        if best_c == cur:
            return KEEP
        return CLOSE if best_c == 0 else (TO_LONG if best_c == 1 else TO_SHORT)
    if target == 2:
        besta, best = KEEP, 0.0
        for a in range(1, 4):
            if rs[a] == R_LEGAL and sc[a - 1] > best:
                besta, best = a, sc[a - 1]
        return besta
    besta, best = KEEP, sc[0]
    for a in range(1, 4):
        if rs[a] == R_LEGAL and sc[a] > best:
            besta, best = a, sc[a]
    return besta


@njit(cache=True)
def run_student(kind, target, Z, W1, b1, W2, b2, Xm, roots, feat, thr, left, right, dleft, mtype, val, force,
                n_period, L, exe, K, h, pe, fo, X, Y, lotf, equity0, mtm, warm_keep, close_ff, open_):
    """kind 0: neural head on [Z[t], ctx]; kind 1: trees on [Xm[t], ctx]. Returns trades, final solver cash,
    openings, per-row logs (side / used / cash before, reasons, context, scores, action, choice) and an error flag
    (1: non-finite score, 2: forced action illegal)."""
    n = exe.shape[0]
    ns = 3 if target != 3 else 4
    tr_e = np.zeros(n + 1, np.int64)
    tr_x = np.zeros(n + 1, np.int64)
    tr_s = np.zeros(n + 1, np.int8)
    tr_t = np.zeros(n + 1, np.bool_)
    ntr = 0
    lg_side = np.zeros(n, np.int8)
    lg_used = np.zeros(n, np.int32)
    lg_cash = np.zeros(n)
    lg_reason = np.full((n, 4), R_BOUNDARY, np.uint8)
    lg_ctx = np.full((n, 8), np.nan)
    lg_sc = np.full((n, ns), np.nan)
    lg_act = np.full(n, -1, np.int8)
    lg_ch = np.zeros(n, np.int8)
    c = np.empty(8)
    sc = np.empty(ns)
    pm = Xm.shape[1] if kind == 1 else 0
    xb = np.empty(pm + 8)
    err = 0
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
            lg_ch[t] = CH_WARM
            continue
        nleg = 0
        for a in range(1, 4):
            if rs[a] == R_LEGAL:
                nleg += 1
        if nleg == 0:
            lg_act[t] = KEEP
            lg_ch[t] = CH_FORCED_KEEP
            continue
        ctx_fill(c, side, entry, used, t, K, n_period, h, close_ff, open_)
        for j in range(8):
            lg_ctx[t, j] = c[j]
        if kind == 0:
            head_scores(Z[t], c, W1, b1, W2, b2, sc)          # float32 z promoted to float64 per product
        else:
            for j in range(pm):
                xb[j] = Xm[t, j]
            for j in range(8):
                xb[pm + j] = c[j]
            for k in range(ns):
                sc[k] = tree_row(xb, k, roots, feat, thr, left, right, dleft, mtype, val)
        for k in range(ns):
            lg_sc[t, k] = sc[k]
            if not np.isfinite(sc[k]):
                err = 1
        a = choose(target, sc, rs, side)
        lg_ch[t] = CH_HEAD
        if force[t] >= 0:
            a = force[t]
            lg_ch[t] = CH_FORCE
            if rs[a] != R_LEGAL:
                err = 2
                a = KEEP
        lg_act[t] = a
        if a == KEEP:
            continue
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
    if side != 0:                    # mtm_v2: valued at the end, never closed (the replay books no exit fill)
        sdi = 0 if side > 0 else 1
        tr_e[ntr], tr_x[ntr], tr_s[ntr], tr_t[ntr] = entry, L + 1, side, True
        ntr += 1
        cash = (cash - q * Y[sdi, entry]) + q * X[sdi, L + 1]
    return (tr_e[:ntr], tr_x[:ntr], tr_s[:ntr], tr_t[:ntr], cash, used, lg_side, lg_used, lg_cash, lg_reason,
            lg_ctx, lg_sc, lg_act, lg_ch, err)


def choose_np(target: int, sc: np.ndarray, reason: np.ndarray, side: np.ndarray) -> np.ndarray:
    """Vectorised `choose` (for the native check)."""
    n = len(side)
    legal = reason == R_LEGAL
    act = np.zeros(n, np.int8)
    if target == 1:
        cur = np.where(side == 0, 0, np.where(side > 0, 1, 2))
        best = sc[np.arange(n), cur].copy()
        best_c = cur.copy()
        for c_ in range(3):
            a = (CLOSE, TO_LONG, TO_SHORT)[c_]
            upd = (cur != c_) & legal[:, a] & (sc[:, c_] > best)
            best_c = np.where(upd, c_, best_c)
            best = np.where(upd, sc[:, c_], best)
        amap = np.array([CLOSE, TO_LONG, TO_SHORT], np.int8)
        act = np.where(best_c == cur, KEEP, amap[best_c]).astype(np.int8)
        return act
    if target == 2:
        best = np.zeros(n)
        for a in range(1, 4):
            upd = legal[:, a] & (sc[:, a - 1] > best)
            act = np.where(upd, a, act)
            best = np.where(upd, sc[:, a - 1], best)
        return act.astype(np.int8)
    best = sc[:, 0].copy()
    for a in range(1, 4):
        upd = legal[:, a] & (sc[:, a] > best)
        act = np.where(upd, a, act)
        best = np.where(upd, sc[:, a], best)
    return act.astype(np.int8)


def top_gap(target: int, sc: np.ndarray, reason: np.ndarray, side: np.ndarray) -> np.ndarray:
    """Gap between the best and the second-best admissible score of each row (inf if only one candidate)."""
    n = len(side)
    legal = reason == R_LEGAL
    cand = np.full((n, 4), -np.inf)
    if target == 1:
        cur = np.where(side == 0, 0, np.where(side > 0, 1, 2))
        for c_ in range(3):
            a = (CLOSE, TO_LONG, TO_SHORT)[c_]
            ok = (cur == c_) | legal[:, a]
            cand[:, c_] = np.where(ok, sc[:, c_], -np.inf)
    elif target == 2:
        cand[:, 0] = 0.0
        for a in range(1, 4):
            cand[:, a] = np.where(legal[:, a], sc[:, a - 1], -np.inf)
    else:
        cand[:, 0] = sc[:, 0]
        for a in range(1, 4):
            cand[:, a] = np.where(legal[:, a], sc[:, a], -np.inf)
    s = np.sort(cand, axis=1)
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(s[:, -2]), s[:, -1] - s[:, -2], np.inf)


class Head:
    """Parameters of one Student for run_student: neural (z, head weights) or trees (Flat, market matrix)."""

    def __init__(self, target: str, Z=None, W=None, flat=None, Xm=None):
        self.target = TARGET_CODE[target]
        if Z is not None:
            self.kind = 0
            self.Z = np.ascontiguousarray(Z, dtype=np.float32)
            self.W1, self.b1, self.W2, self.b2 = (np.ascontiguousarray(W[k], dtype=np.float64)
                                                  for k in ("W1", "b1", "W2", "b2"))
            d = np.zeros(1)
            self.Xm = np.zeros((1, 1))
            self.tr = (np.full((1, 1), -1, np.int64), np.zeros(1, np.int32), d, np.zeros(1, np.int32),
                       np.zeros(1, np.int32), np.zeros(1, np.bool_), np.zeros(1, np.int8), d)
        else:
            self.kind = 1
            self.Z = np.zeros((1, 1), np.float32)
            self.W1, self.b1, self.W2, self.b2 = np.zeros((1, 1)), np.zeros(1), np.zeros((1, 1)), np.zeros(1)
            self.Xm = np.ascontiguousarray(Xm, dtype=np.float64)
            self.tr = (flat.roots, flat.feat, flat.thr, flat.left, flat.right, flat.dleft, flat.mtype, flat.val)


def replay(g, head: Head, K: int, h_eff: int, warm_keep: int, close_ff: np.ndarray, open_: np.ndarray,
           force: np.ndarray | None = None) -> dict:
    n = g.n
    if head.kind == 0 and head.Z.shape[0] != n:
        raise ValueError("embedding rows != grid rows")
    if head.kind == 1 and head.Xm.shape[0] != n:
        raise ValueError("market rows != grid rows")
    if force is None:
        force = np.full(n, -1, np.int8)
    out = run_student(head.kind, head.target, head.Z, head.W1, head.b1, head.W2, head.b2, head.Xm, *head.tr,
                      np.ascontiguousarray(force, dtype=np.int8), n, g.L, g.exe, int(K), int(h_eff), g.pe, g.fo,
                      g.X, g.Y, g.lotf, g.equity0, bool(g.mtm), int(warm_keep),
                      np.ascontiguousarray(close_ff, dtype=np.float64), np.ascontiguousarray(open_, dtype=np.float64))
    (e, x, s, term, cash, used, side, usedl, lcash, reason, ctx, sc, act, ch, err) = out
    tr = np.zeros(len(e), dtype=TRADE_DTYPE)
    tr["entry"], tr["exit"], tr["side"], tr["terminal"] = e, x, s, term
    return {"trades": tr, "cash_final_solver": float(cash), "openings": int(used), "error": int(err),
            "log": {"side_before": side, "used_before": usedl, "cash_before_solver": lcash, "reason": reason,
                    "ctx": ctx, "score": sc, "action": act, "choice": ch}}
