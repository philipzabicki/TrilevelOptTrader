"""Diagnostics of the paired hard vs soft comparison (protocol student_soft_target_paired_v2,
docs/student_soft_target_pilot_contract.md §10-§16). Pure NumPy / Numba on saved arrays; nothing here trains,
predicts, executes or reads a market file.

Conventions (one validation block, rows of the block grid):
    decision row t in [0, L)      -> the network output (logits FLAT / LONG / SHORT) of the close of minute t
    position row p = t + 1         -> the position held after the open of minute t + 1
    y[t]  = class(reference side[t + 1])          (the source hard target of the validation reference)
    q[t]  = q_val of the evaluation-only joint v2 builder on the same validation reference (q[t] <-> p = t + 1)
    a[t]  = argmax class of the logits (ties FLAT -> LONG -> SHORT; predict.target_sides)
    position series (J meaning): pos[0] = FLAT, pos[p] = side of a[p - 1] if the open of p is executable else pos[p-1]

These diagnostics evaluate finished predictions. They are no selection criterion, no threshold of success and no
weighted score; the aggregation is the equal mean over folds plus median / spread / counts."""
from __future__ import annotations

import numpy as np
from numba import njit

from ...target_eng.shift_profiles import _trade as _trade_v2

CLASS_NAMES = ("FLAT", "LONG", "SHORT")
CLASS_SIDE = np.array([0, 1, -1], np.int8)
NEAR_MINUTES = 15
TOLERANCES = tuple(range(0, 16))


def side_class(side) -> np.ndarray:
    s = np.asarray(side)
    return np.where(s > 0, 1, np.where(s < 0, 2, 0)).astype(np.int8)


# ------------------------------------------------------------------------------------------------ probabilities
def log_softmax64(logits: np.ndarray) -> np.ndarray:
    """Stable log-softmax in float64 of saved float32 logits (output temperature 1, no calibration)."""
    z = np.asarray(logits, np.float64)
    m = z.max(axis=1, keepdims=True)
    s = z - m
    return s - np.log(np.exp(s).sum(axis=1, keepdims=True))


def _xlogy_neg(q: np.ndarray, logp: np.ndarray) -> np.ndarray:
    """-sum_c q_c log p_c with 0 log 0 = 0 (a zero q never multiplies a -inf log p)."""
    return -np.where(q > 0, q * np.where(q > 0, logp, 0.0), 0.0).sum(axis=1)


def prob_rows(logp: np.ndarray, y: np.ndarray, q: np.ndarray) -> dict:
    """Per-row scores of one model on identical targets (float64): NLL / Brier vs the hard y, CE(q, p), H(q),
    KL(q || p) = CE - H and D_B(q, p) = sum_c (p_c - q_c)^2."""
    logp = np.asarray(logp, np.float64)
    q = np.asarray(q, np.float64)
    y = np.asarray(y, np.int64)
    p = np.exp(logp)
    n = len(y)
    oh = np.zeros((n, 3))
    oh[np.arange(n), y] = 1.0
    ce = _xlogy_neg(q, logp)
    hq = _xlogy_neg(q, np.log(np.where(q > 0, q, 1.0)))
    return {"nll": -logp[np.arange(n), y], "brier": ((p - oh) ** 2).sum(axis=1), "ce_q": ce, "h_q": hq,
            "kl_q": ce - hq, "d_b": ((p - q) ** 2).sum(axis=1), "q_sq": (q ** 2).sum(axis=1)}


PROB_KEYS = ("nll", "brier", "ce_q", "h_q", "kl_q", "d_b")


def _mean_of(rows: dict, m: np.ndarray) -> dict:
    n = int(m.sum())
    out = {"minutes": n}
    for k in PROB_KEYS:
        out[k] = float(rows[k][m].mean()) if n else None
    out["expected_brier_q"] = (float(rows["d_b"][m].mean() + 1.0 - rows["q_sq"][m].mean()) if n else None)
    return out


def change_rows(ref_pos: np.ndarray, L: int) -> np.ndarray:
    """Position rows p in [1, L] where the reference side changes (pos[p] != pos[p - 1])."""
    s = np.asarray(ref_pos, np.int64)[:L + 1]
    return (np.flatnonzero(s[1:] != s[:-1]) + 1).astype(np.int64)


def distance_to_change(label_rows: np.ndarray, ch: np.ndarray) -> np.ndarray:
    """Minimal |label row - change row| in real minutes (rows of one contiguous block); a large value without changes."""
    lr = np.asarray(label_rows, np.int64)
    if len(ch) == 0:
        return np.full(len(lr), np.iinfo(np.int32).max, np.int64)
    i = np.searchsorted(ch, lr)
    lo = np.abs(lr - ch[np.clip(i - 1, 0, len(ch) - 1)])
    hi = np.abs(ch[np.clip(i, 0, len(ch) - 1)] - lr)
    return np.minimum(lo, hi)


def prob_sections(rows: dict, y: np.ndarray, near: np.ndarray) -> dict:
    """Equal weight per minute on all eligible decision rows; per source class (with counts); near (<= 15 real
    minutes from any reference change) / far. The class-mean is labelled separately from the minute mean."""
    y = np.asarray(y)
    allm = np.ones(len(y), bool)
    out = {"all": _mean_of(rows, allm), "near_change_le15": _mean_of(rows, near), "far_from_change": _mean_of(rows, ~near),
           "by_source_class": {nm: _mean_of(rows, y == c) for c, nm in enumerate(CLASS_NAMES)}}
    present = [out["by_source_class"][nm] for nm in CLASS_NAMES if out["by_source_class"][nm]["minutes"]]
    out["class_mean_not_minute_mean"] = {k: float(np.mean([d[k] for d in present])) for k in PROB_KEYS} if present else None
    return out


# ------------------------------------------------------------------------------------------------ decisions
@njit(cache=True)
def _runs(mask):
    """Number of maximal runs of True and the longest run."""
    n_runs, best, cur = 0, 0, 0
    for i in range(mask.shape[0]):
        if mask[i]:
            cur += 1
            if cur == 1:
                n_runs += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return n_runs, best


def _cat(mask: np.ndarray) -> dict:
    n_runs, best = _runs(np.ascontiguousarray(mask, np.bool_))
    return {"minutes": int(mask.sum()), "runs": int(n_runs), "longest_run": int(best)}


def decision_breakdown(y: np.ndarray, a_h: np.ndarray, a_s: np.ndarray, q: np.ndarray) -> dict:
    """Corrections / regressions of the soft argmax w.r.t. the hard argmax (vs the hard reference y) and the cloud
    advantage A_t = q[t, a_s] - q[t, a_h] (expected classification error under q_val; not money, not a Q value)."""
    y, a_h, a_s = (np.asarray(v, np.int64) for v in (y, a_h, a_s))
    q = np.asarray(q, np.float64)
    n = len(y)
    hc, sc = a_h == y, a_s == y
    cats = {"both_correct": hc & sc, "regression_hard_correct_soft_wrong": hc & ~sc,
            "correction_hard_wrong_soft_correct": ~hc & sc, "both_wrong_same_class": ~hc & ~sc & (a_h == a_s),
            "both_wrong_different_class": ~hc & ~sc & (a_h != a_s)}
    out = {"minutes": n, "categories": {k: _cat(m) for k, m in cats.items()}}
    out["categories_sum_equals_minutes"] = int(sum(v["minutes"] for v in out["categories"].values())) == n
    tm = np.zeros((3, 3, 3), np.int64)                       # [reference class, hard class, soft class]
    np.add.at(tm, (y, a_h, a_s), 1)
    out["transition_ref_hard_soft"] = tm.tolist()
    ch = a_h != a_s
    lsx = ((a_h == 1) & (a_s == 2)) | ((a_h == 2) & (a_s == 1))
    out["changed"] = {"minutes": int(ch.sum()), "share": float(ch.mean()) if n else 0.0,
                      "long_short_swap": int(lsx.sum()), "flat_to_direction": int(((a_h == 0) & (a_s != 0)).sum()),
                      "direction_to_flat": int(((a_h != 0) & (a_s == 0)).sum())}
    r = np.arange(n)
    A = q[r, a_s] - q[r, a_h]
    Rh, Rs = float((1.0 - q[r, a_h]).mean()), float((1.0 - q[r, a_s]).mean())
    sub = A[ch]
    out["A"] = {"sum": float(A.sum()), "mean_all_rows": float(A.mean()) if n else 0.0,
                "sum_positive": float(A[A > 0].sum()), "sum_negative": float(A[A < 0].sum()),
                "rows_positive": int((A > 0).sum()), "rows_negative": int((A < 0).sum()),
                "changed_rows": {"n": int(ch.sum()), "mean": float(sub.mean()) if len(sub) else None,
                                 "quantiles": (dict(zip(("min", "q10", "q25", "median", "q75", "q90", "max"),
                                                        map(float, np.quantile(sub, [0, .1, .25, .5, .75, .9, 1]))))
                                               if len(sub) else None)},
                "R_q_hard": Rh, "R_q_soft": Rs, "delta_R_q_soft_minus_hard": Rs - Rh,
                "identity_delta_R_equals_minus_mean_A": bool(abs((Rs - Rh) + float(A.mean())) <= 1e-12)}
    # cross map: hard-reference correctness x cloud mass, on the changed rows
    xm = {}
    for nm, m in (("regression_hard_correct_soft_wrong", cats["regression_hard_correct_soft_wrong"]),
                  ("correction_hard_wrong_soft_correct", cats["correction_hard_wrong_soft_correct"]),
                  ("both_wrong_different_class", cats["both_wrong_different_class"])):
        a = A[m]
        xm[nm] = {"n": int(m.sum()), "A_positive": int((a > 0).sum()), "A_zero": int((a == 0).sum()),
                  "A_negative": int((a < 0).sum()), "A_sum": float(a.sum())}
    out["cross_map_hard_correctness_vs_A"] = xm
    return out


def event_profile(ch: np.ndarray, L: int, y: np.ndarray, a_h: np.ndarray, a_s: np.ndarray, q: np.ndarray,
                  rng: int = NEAR_MINUTES) -> dict:
    """Event-centred profile around every reference change at position row u: for signed distance d in [-rng, rng]
    the label row p = u + d (decision row t = p - 1, 0 <= t < L): hard / soft correctness vs y and A_t. A minute
    can enter several events (dense overlapping windows); this multiple counting is used only for the profile, never
    for the global result. Returns the numbers of events and unique minutes."""
    y, a_h, a_s = (np.asarray(v, np.int64) for v in (y, a_h, a_s))
    q = np.asarray(q, np.float64)
    d = np.arange(-rng, rng + 1)
    B = len(d)
    cnt = np.zeros(B, np.int64)
    hc = np.zeros(B)
    sc = np.zeros(B)
    As = np.zeros(B)
    qh = np.zeros(B)
    qs = np.zeros(B)
    used = np.zeros(L, bool)
    r = np.arange(L)
    A = q[r, a_s] - q[r, a_h]
    qa_h, qa_s = q[r, a_h], q[r, a_s]
    for u in np.asarray(ch, np.int64):
        t = u + d - 1
        ok = (t >= 0) & (t < L)
        tt = t[ok]
        cnt[ok] += 1
        hc[ok] += (a_h[tt] == y[tt])
        sc[ok] += (a_s[tt] == y[tt])
        As[ok] += A[tt]
        qh[ok] += qa_h[tt]
        qs[ok] += qa_s[tt]
        used[tt] = True
    c = np.maximum(cnt, 1)
    return {"d": d.tolist(), "count": cnt.tolist(), "hard_correct": (hc / c).tolist(), "soft_correct": (sc / c).tolist(),
            "A_mean": (As / c).tolist(), "q_of_hard_argmax": (qh / c).tolist(), "q_of_soft_argmax": (qs / c).tolist(),
            "events": int(len(ch)), "unique_minutes": int(used.sum()), "minutes_in_block": int(L),
            "rule": "label row p = u + d of every reference change u (d < 0 before the change); event-centred, a minute "
                    "may be counted in several events; not used for global results"}


# ------------------------------------------------------------------------------------------------ change events
def _events(side: np.ndarray, minutes: np.ndarray, r0: int):
    from .. import tp_metrics as MT
    return MT.events(side, minutes, r0)


TYPE_CODES = {(a + 1) * 3 + (b + 1): f"{n1}->{n2}" for a, n1 in ((0, "FLAT"), (1, "LONG"), (-1, "SHORT"))
              for b, n2 in ((0, "FLAT"), (1, "LONG"), (-1, "SHORT")) if a != b}


def event_curves(ref_pos: np.ndarray, st_pos: np.ndarray, minutes: np.ndarray, r0: int, L: int,
                 tols=TOLERANCES) -> list[dict]:
    """Precision / recall / F1 of the change events for every tolerance (real minutes), with the existing matching of
    tp_metrics (one-to-one per transition type, earliest-feasible two pointers, no DTW, no reuse). Linear passes over
    sorted events per type and tolerance (no dense pair matrix)."""
    from .. import tp_metrics as MT
    Lp = L + 1
    rt, rty = _events(ref_pos[:Lp], minutes[:Lp], r0)
    st, sty = _events(st_pos[:Lp], minutes[:Lp], r0)
    by = {ty: (np.sort(rt[rty == ty]), np.sort(st[sty == ty])) for ty in np.union1d(rty, sty)}
    out = []
    for tol in tols:
        m = 0
        for a, b in by.values():
            mm, _ = MT._match_sorted(a, b, int(tol))
            m += int(mm)
        out.append(dict(MT.prf(m, len(rt), len(st)), tol=int(tol), matched=m, n_ref=int(len(rt)), n_student=int(len(st))))
    return out


def _q(x) -> dict | None:
    x = np.asarray(x, np.float64)
    if not len(x):
        return None
    v = np.quantile(x, [0, .1, .25, .5, .75, .9, 1])
    return dict(zip(("min", "q10", "q25", "median", "q75", "q90", "max"), map(float, v)), mean=float(x.mean()),
                mean_abs=float(np.abs(x).mean()))


def lag_breakdown(ref_pos: np.ndarray, st_pos: np.ndarray, minutes: np.ndarray, r0: int, L: int, tol: int) -> dict:
    """Signed lags student - reference of the matched pairs at one tolerance, per type, with matched / missed / extra
    counts. The matching maximises the number of pairs in a symmetric window; it does not minimise mean |lag| and the
    pairs differ between variants (lag medians are not the same pairs across models)."""
    from .. import tp_metrics as MT
    Lp = L + 1
    rt, rty = _events(ref_pos[:Lp], minutes[:Lp], r0)
    st, sty = _events(st_pos[:Lp], minutes[:Lp], r0)
    per, allg = {}, []
    for ty, nm in TYPE_CODES.items():
        a, b = np.sort(rt[rty == ty]), np.sort(st[sty == ty])
        m, lg = MT._match_sorted(a, b, int(tol))
        allg.append(lg)
        per[nm] = {"reference": int(len(a)), "student": int(len(b)), "matched": int(m), "missed": int(len(a) - m),
                   "extra": int(len(b) - m), "student_earlier": int((lg < 0).sum()), "same_minute": int((lg == 0).sum()),
                   "student_later": int((lg > 0).sum()), "lags": _q(lg)}
    lg = np.concatenate(allg) if allg else np.zeros(0, np.int64)
    hist = np.bincount(lg + tol, minlength=2 * tol + 1).tolist() if len(lg) else [0] * (2 * tol + 1)
    return {"tol": int(tol), "per_type": per, "matched": int(len(lg)), "n_ref": int(len(rt)), "n_student": int(len(st)),
            "lags": _q(lg), "lag_histogram": {"lag": list(range(-tol, tol + 1)), "count": hist},
            "student_earlier": int((lg < 0).sum()), "same_minute": int((lg == 0).sum()),
            "student_later": int((lg > 0).sum())}


# ------------------------------------------------------------------------------------------------ segments
@njit(cache=True)
def _segments(ref, st, r0, L, out):
    """Maximal constant runs of the reference on rows [r0, L]; out[k] = start, end, side, correct, longest correct,
    student changes inside (rows (start, end]), opposite total, opposite longest, exposure total, exposure longest."""
    k = 0
    s = r0
    while s <= L:
        e = s
        while e + 1 <= L and ref[e + 1] == ref[s]:
            e += 1
        side = ref[s]
        cor = 0
        best = 0
        cur = 0
        chg = 0
        opp = 0
        obest = 0
        ocur = 0
        expo = 0
        ebest = 0
        ecur = 0
        for r in range(s, e + 1):
            if st[r] == side:
                cor += 1
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
            if r > s and st[r] != st[r - 1]:
                chg += 1
            if side != 0 and st[r] == -side:
                opp += 1
                ocur += 1
                if ocur > obest:
                    obest = ocur
            else:
                ocur = 0
            if side == 0 and st[r] != 0:
                expo += 1
                ecur += 1
                if ecur > ebest:
                    ebest = ecur
            else:
                ecur = 0
        out[k, 0] = s
        out[k, 1] = e
        out[k, 2] = side
        out[k, 3] = cor
        out[k, 4] = best
        out[k, 5] = chg
        out[k, 6] = opp
        out[k, 7] = obest
        out[k, 8] = expo
        out[k, 9] = ebest
        k += 1
        s = e + 1
    return k


SEG_COLS = ("start", "end", "side", "correct", "longest_correct", "student_changes_inside", "opposite_total",
            "opposite_longest", "exposure_total", "exposure_longest")


def segments(ref_pos: np.ndarray, st_pos: np.ndarray, r0: int, L: int) -> dict:
    """Per maximal reference segment (rows [r0, L]) the continuity of the correct position of one arm. The first /
    last segment is flagged as truncated by the block boundary. For a FLAT reference segment no opposite position
    exists; its directional exposure is reported separately."""
    ref = np.ascontiguousarray(ref_pos, np.int64)
    st = np.ascontiguousarray(st_pos, np.int64)
    out = np.zeros((L - r0 + 1, len(SEG_COLS)), np.int64)
    k = _segments(ref, st, int(r0), int(L), out)
    a = out[:k]
    cols = {c: a[:, i] for i, c in enumerate(SEG_COLS)}
    cols["length"] = a[:, 1] - a[:, 0] + 1
    cols["truncated_start"] = a[:, 0] == r0
    cols["truncated_end"] = a[:, 1] == L
    return cols


def segment_summary(seg: dict) -> dict:
    """Segment-mean (each segment one vote) and minute-pooled (each minute one vote) aggregates per class; the two
    are different questions and are labelled separately."""
    out = {}
    side_of = {"FLAT": 0, "LONG": 1, "SHORT": -1}
    for nm, sd in side_of.items():
        m = seg["side"] == sd
        n = int(m.sum())
        if not n:
            out[nm] = {"segments": 0}
            continue
        ln = seg["length"][m].astype(np.float64)
        share = seg["correct"][m] / ln
        lr = seg["longest_correct"][m] / ln
        d = {"segments": n, "segments_truncated": int((seg["truncated_start"][m] | seg["truncated_end"][m]).sum()),
             "minutes": int(ln.sum()), "length": _q(ln),
             "segment_mean": {"share_correct": float(share.mean()), "longest_correct_over_length": float(lr.mean()),
                              "student_changes_inside": float(seg["student_changes_inside"][m].mean()),
                              "share_segments_without_student_change": float((seg["student_changes_inside"][m] == 0).mean()),
                              "share_segments_fully_correct": float((seg["correct"][m] == seg["length"][m]).mean())},
             "share_correct_quantiles_segments": _q(share),
             "minute_pooled": {"share_correct": float(seg["correct"][m].sum() / ln.sum()),
                               "student_changes_inside_per_1000_min": float(1000 * seg["student_changes_inside"][m].sum()
                                                                            / ln.sum())}}
        if sd != 0:
            d["minute_pooled"]["opposite_share"] = float(seg["opposite_total"][m].sum() / ln.sum())
            d["segment_mean"]["opposite_longest"] = float(seg["opposite_longest"][m].mean())
            d["opposite_longest_max"] = int(seg["opposite_longest"][m].max())
        else:
            d["minute_pooled"]["directional_exposure_share"] = float(seg["exposure_total"][m].sum() / ln.sum())
            d["segment_mean"]["exposure_longest"] = float(seg["exposure_longest"][m].mean())
            d["exposure_longest_max"] = int(seg["exposure_longest"][m].max())
        out[nm] = d
    return out


# ------------------------------------------------------------------------------------------------ continuous score
@njit(cache=True)
def _schedule(ent, ex, sd, term, ent_rev, ex_rev, L, o, c, fee, Fm, Gp, Up, mode, logm, code, comp_out):
    comp = np.empty(5)
    for i in range(ent.shape[0]):
        k = _trade_v2(ent[i], ex[i], float(sd[i]), term[i], ent_rev[i], ex_rev[i], L, o, c, fee, Fm, Gp, Up, mode,
                      comp)
        code[i] = k
        for z in range(5):
            comp_out[i, z] = comp[z]
        logm[i] = np.log(comp[4]) if (k == 0) else np.nan


def schedule_log_growth(ca, trades) -> dict:
    """G of a FIXED, already executed schedule under continuous_shift_score_v2 (costs_v1 arrays of the block; trade
    factor = target_eng.shift_profiles._trade in the production v2 mode): q = E / (P_entry (1 + fee_entry)) at entry,
    constant to the exit; both fees of a reversal; boundary funding min(-s F, 0) per unit; signed interior funding;
    mtm_v2 valuation at close[L] without exit fee; no lots, no slippage. G = sum of the log trade multipliers
    (E-independent). No new moment is chosen and no trade is added or dropped; an unpriced / non-positive /
    non-finite factor gives an explicit status (no clipping)."""
    from ...target_eng.costs_v1 import MODE_PROD_V2
    from ...target_eng.shift_profiles import STATUS_NAMES
    ent = np.ascontiguousarray(trades["entry"], np.int64)
    ex = np.ascontiguousarray(trades["exit"], np.int64)
    sd = np.ascontiguousarray(trades["side"], np.int64)
    term = np.ascontiguousarray(trades["terminal"], np.bool_)
    N = len(ent)
    if N:
        if np.any(ex <= ent) or np.any(sd == 0) or np.any(ent[1:] < ex[:-1]):
            raise ValueError("schedule: exit <= entry, side 0 or overlapping trades")
        if np.any(term[:-1]) or (term[-1] and ex[-1] != ca.L + 1) or np.any(ex[~term] > ca.L) or ent[0] < 1:
            raise ValueError("schedule: terminal flags / bounds")
    ent_rev = np.zeros(N, np.bool_)
    ex_rev = np.zeros(N, np.bool_)
    if N > 1:
        rv = ent[1:] == ex[:-1]
        ent_rev[1:] = rv
        ex_rev[:-1] = rv
    logm = np.full(N, np.nan)
    code = np.zeros(N, np.int8)
    comp = np.full((N, 5), np.nan)
    if N:
        _schedule(ent, ex, sd, term, ent_rev, ex_rev, int(ca.L), ca.open, ca.close, ca.fee, ca.Fm, ca.Gp, ca.Up,
                  int(MODE_PROD_V2), logm, code, comp)
    bad = np.flatnonzero(code != 0)
    fills = np.r_[ent, ex[~term]]
    st = {STATUS_NAMES[int(k)]: int((code == k).sum()) for k in np.unique(code)} if N else {}
    out = {"G": float(logm.sum()) if not len(bad) else None,
           "status": "OK" if not len(bad) else "UNSCORABLE",
           "reason": None if not len(bad) else f"{len(bad)} trade factors not scorable: {st}",
           "trades": int(N), "trade_status": st, "reversals": int(ex_rev.sum()),
           "components_sum": {nm: float(np.nansum(comp[:, i])) for i, nm in
                              enumerate(("price", "fee", "funding_interior", "funding_boundary"))},
           "fills_not_exe_ok_in_score_arrays": int((~ca.exe_ok[fills]).sum()) if len(fills) else 0,
           "fills_on_settlement_minutes": int(ca.has_settle[fills].sum()) if len(fills) else 0,
           "fills_on_fee_uncertain_minutes": int(ca.fee_uncertain[fills].sum()) if len(fills) else 0,
           "open_at_end": bool(N and term[-1])}
    return out, logm


def drawdown_times(equity: np.ndarray, r0: int, levels=(0.9, 0.5, 0.1, 0.01)) -> dict:
    """First row (minutes from the block start) at which the equity of the account is <= level x equity0."""
    e = np.asarray(equity, np.float64)[r0:]
    e0 = e[0]
    out = {}
    for lv in levels:
        hit = np.flatnonzero(e <= lv * e0)
        out[f"le_{lv:g}"] = int(hit[0]) if len(hit) else None
    out["minutes"] = int(len(e))
    out["mean_equity_over_equity0"] = float(e.mean() / e0)
    return out


# ------------------------------------------------------------------------------------------------ aggregation
def paired(hard: list, soft: list, better: str) -> dict:
    """9 paired differences soft - hard of one Oracle: equal mean over folds, median, sd, range, counts of folds
    better / worse / tie for soft (better = 'lower' or 'higher'). None values -> excluded and counted."""
    h = np.array([np.nan if v is None else v for v in hard], np.float64)
    s = np.array([np.nan if v is None else v for v in soft], np.float64)
    ok = np.isfinite(h) & np.isfinite(s)
    d = (s - h)[ok]
    if better not in ("lower", "higher"):
        raise ValueError(better)
    sg = -1 if better == "lower" else 1
    return {"n": int(ok.sum()), "n_missing": int((~ok).sum()), "better": better,
            "hard_mean": float(h[ok].mean()) if ok.any() else None, "soft_mean": float(s[ok].mean()) if ok.any() else None,
            "diff_mean": float(d.mean()) if len(d) else None, "diff_median": float(np.median(d)) if len(d) else None,
            "diff_sd": float(d.std(ddof=1)) if len(d) > 1 else None,
            "diff_min": float(d.min()) if len(d) else None, "diff_max": float(d.max()) if len(d) else None,
            "folds_soft_better": int((sg * d > 0).sum()), "folds_soft_worse": int((sg * d < 0).sum()),
            "folds_tie": int((d == 0).sum()), "diffs": [None if not k else float(x) for k, x in
                                                         zip(ok, np.where(ok, s - h, np.nan))]}
