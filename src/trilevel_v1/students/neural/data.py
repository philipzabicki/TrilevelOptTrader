"""Inputs of the neural f4_h120 campaign (docs/neural_students_contract.md §2–§4).

Periods (UTC, [start, end)) on the frozen minute grid (row = minute; calibration row r = global row r):
  selection   [2025-03-22 10:48, 2026-06-01)  reference ref_selection (exact mtm_v2 optimum, K_sel = floor(4 D))
              and a new action-value table on its states (oracle_bnb, the v2 teacher's search settings)
  validation  [2026-06-01, 2026-08-01)        reference ref_validation (FLAT / 10 000, K_val = floor(4 D))
  calibration [2025-03-22 10:48, 2026-08-01)  v2 teacher reference + table (reused, key / sha checked)
  benchmark   [2026-08-01, 2026-11-03)        v2 ref_eval (reused)
The first 43 200 minutes are the feature warm-up: never a loss row, history for the first windows.

Training support of the three targets (one set, unit weight per minute): decision rows t in [warm, L - 1] with at
least one legal non-KEEP action and an exact action value for every legal action. Rows with only KEEP legal are
excluded from the loss (counted, still in every replay / metric). A missing value is never 0: an eligible row with
an inexact legal value is listed (TECHNICAL_INCOMPLETE).

Context (8 columns, the same njit function in training and in the replay):
  0 is_long, 1 is_short, 2 log1p(minutes held = t + 1 - entry), 3 hold_left / h_min (hold_left = max(0, entry +
  h - (t + 1))), 4 (K - used) / K, 5 log1p(ctx_budget_rate) with ctx_budget_rate = (K - used) / max((n - t) / 1440,
  1 / 1440) (policy.run_policy's definition), 6 (n - t) / n, 7 side * log(close_ffill[t] / open[entry]); FLAT -> 0
  for 2, 3, 7. Exposure q * mark / equity is not a column: at the 1x opening rule it is a function of the side and
  column 7 (fees / lot rounding aside), so it adds scale, not state."""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from hlhist.io import atomic_write_json, atomic_write_parquet

from .. import common as C
from .. import v2common as V

ORACLE = "f4_h120"
F_VALUE = 4.0
H_MIN = 120
ACTS = ("KEEP", "CLOSE", "TO_LONG", "TO_SHORT")
CTX_NAMES = ("ctx_is_long", "ctx_is_short", "ctx_log1p_minutes_held", "ctx_hold_left_rel", "ctx_slots_left_rel",
             "ctx_log1p_budget_rate", "ctx_time_left_rel", "ctx_position_log_return")
CLS_SIDE = np.array([0, 1, -1], np.int8)          # T1 classes FLAT, LONG, SHORT


def side_class(side):
    s = np.asarray(side)
    return np.where(s > 0, 1, np.where(s < 0, 2, 0)).astype(np.int8)


# ------------------------------------------------------------------------------------------------ context (shared)
@njit(cache=True, inline="always")
def ctx_fill(out, side, entry, used, t, K, n_period, h, close_ff, open_):
    """The 8 context columns of the account state before the decision at the close of t (float64)."""
    out[0] = 1.0 if side > 0 else 0.0
    out[1] = 1.0 if side < 0 else 0.0
    if side != 0:
        out[2] = math.log1p(float(t + 1 - entry))
        out[3] = max(0, entry + h - (t + 1)) / float(h)
        out[7] = float(side) * math.log(close_ff[t] / open_[entry])
    else:
        out[2] = 0.0
        out[3] = 0.0
        out[7] = 0.0
    out[4] = (K - used) / float(K)
    rem_days = max((n_period - t) / 1440.0, 1.0 / 1440.0)
    out[5] = math.log1p((K - used) / rem_days)
    out[6] = (n_period - t) / float(n_period)


@njit(cache=True)
def ctx_rows(rows, side, entry, used, K, n_period, h, close_ff, open_):
    out = np.empty((rows.shape[0], 8))
    for i in range(rows.shape[0]):
        t = rows[i]
        ctx_fill(out[i], side[t], entry[t], used[t], t, K, n_period, h, close_ff, open_)
    return out


# ------------------------------------------------------------------------------------------------ helpers
def k_of(f: float, start_iso: str, end_iso: str) -> int:
    """K = floor(f * D), D = (end - start) / 86400 s in exact rational arithmetic (oracle_family.K_of)."""
    from ...oracle_family import K_of, period_days
    return int(K_of(f, period_days(C.iso_to_ns(start_iso), C.iso_to_ns(end_iso))))


def sha_arr(*arrs) -> str:
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def trades_df(tr) -> pl.DataFrame:
    return pl.DataFrame({"entry_idx": tr["entry"].astype(np.int64), "exit_idx": tr["exit"].astype(np.int64),
                         "side": tr["side"].astype(np.int8), "terminal": tr["terminal"].astype(bool)})


def trades_of(df):
    from ..teacher import _trades_of
    return _trades_of(df)


# ------------------------------------------------------------------------------------------------ the action table
class _Period:
    def __init__(self, g, hz, label_end: str, name: str):
        self.g, self.hz, self.name, self.label_end = g, hz, name, label_end

    def manifest(self):
        return {"label_end_time": self.label_end, "name": self.name}


def action_table(name: str, g, hz, ref: dict, K: int, h: int, label_end: str, search: dict, out: Path,
                 threads: int, key: str) -> dict:
    """Action values of every legal non-reference action on the states of the reference `ref` of period `name`
    (the v2 teacher's procedure, students/teacher.targets, with the label end of this period): oracle_bnb exact
    search on oracle_relaxed bounds around the reference, mtm_v2, checkpointed chunks; a replay check of 8 paths."""
    from ... import oracle_action_targets as oat
    from ... import oracle_bnb as bb
    from ... import oracle_relaxed as orx
    from ...replay import replay
    fpart, ftab = out / f"partition_{name}_{ORACLE}.json", out / f"targets_{name}_{ORACLE}.parquet"
    if fpart.exists() and ftab.exists():
        p = json.loads(fpart.read_text())
        if p.get("key") == key and p.get("complete"):
            return p
    tcfg = {"tolerance": {"q_log_exact": search["q_log_exact"], "search_margin_rel": search["search_margin_rel"],
                          "tail_slack_rel": search["tail_slack_rel"], "replay_rel": search["replay_rel"]}}
    t_start = time.perf_counter()
    tr = ref["trades"]
    G = ref["objective"]
    G_log = math.log(G / g.equity0)
    st = oat.reference_states(g, tr)
    reasons, c_after = oat.legality(g, st, K, h)
    Q = oat.build_queries(g, st, reasons, c_after, K)
    n = len(Q["row"])
    V.log(f"  table {name}: {n} queries, K={K} h={h}")
    t1 = time.perf_counter()
    rg = orx.rgrid(g, h)
    band = orx.solve_relaxed(rg, K, oat._r_ref(g.n, tr, K), B=search["band_down"], Bu=search["band_up"],
                             margin=search["band_margin_minutes"], threads=threads,
                             progress=lambda r, R, s: V.log(f"    relaxed {r}/{R} {s:.0f}s") if r % 2000 < threads
                             else None)
    t_rel = time.perf_counter() - t1
    ck = out / "_ckpt" / name
    ck.mkdir(parents=True, exist_ok=True)
    h_ = hashlib.sha256()
    for k in ("row", "action", "kind", "s0", "j0", "q0", "cb0", "r0", "t0"):
        h_.update(np.ascontiguousarray(Q[k]).tobytes())
    qh = h_.hexdigest()[:16]
    mf = ck / "meta.json"
    if mf.exists() and json.loads(mf.read_text()).get("qhash") != qh:
        for f in ck.glob("chunk_*.npy"):
            f.unlink()
    atomic_write_json({"qhash": qh, "n": n, "key": key}, mf)
    CH = search["chunk_queries"]
    OUT = np.zeros((n, bb.NOUT))
    t2 = time.perf_counter()
    resumed = 0
    for c0 in range(0, n, CH):
        c1 = min(n, c0 + CH)
        fn = ck / f"chunk_{c0 // CH:05d}.npy"
        if fn.exists():
            a = np.load(fn)
            if a.shape == (c1 - c0, bb.NOUT):
                OUT[c0:c1] = a
                resumed += c1 - c0
                continue
        sub = {k: v[c0:c1] for k, v in Q.items()}
        OUT[c0:c1] = bb.run_queries(rg, band, sub, margin=search["search_margin_rel"],
                                    tol_tail=search["tail_slack_rel"], maxl=search["max_live_positions"])
        tmp = fn.with_suffix(".tmp.npy")
        np.save(tmp, OUT[c0:c1])
        os.replace(tmp, fn)
        el = time.perf_counter() - t2
        rate = (c1 - resumed) / max(el, 1e-9)
        V.log(f"    {name}: {c1}/{n} queries ({c1 / n:.1%}), {el:.0f}s, ETA {(n - c1) / max(rate, 1e-9) / 60:.1f} min")
    bad = np.flatnonzero(OUT[:, 2] == bb.OVERFLOW)
    first_over = int(len(bad))
    if len(bad):
        sub = {k: v[bad] for k, v in Q.items()}
        OUT[bad] = bb.run_queries(rg, band, sub, margin=search["search_margin_rel"], tol_tail=search["tail_slack_rel"],
                                  maxl=search["retry_max_live_positions"])
    t_q = time.perf_counter() - t2
    rng = np.random.default_rng(37)
    okq = np.flatnonzero((OUT[:, 2] == bb.OK) | (OUT[:, 2] == bb.GREEDY_FALLBACK))
    samp = []
    for i in (rng.choice(okq, min(8, len(okq)), replace=False) if len(okq) else []):
        t, a = int(Q["row"][i]), int(Q["action"][i])
        res, pth = bb.run_path(rg, band, Q["kind"][i], Q["s0"][i], Q["j0"][i], Q["q0"][i], Q["cb0"][i], Q["r0"][i],
                               Q["t0"][i], margin=search["search_margin_rel"])
        fp = oat._full_path(tr, st, t, a, pth, g.L)
        rep = replay(hz, fp, g.equity0, terminal=V.TERMINAL)
        samp.append({"t": t, "action": oat.ACTIONS[a], "q_table": float(OUT[i, 0]), "q_path": float(res[0]),
                     "replay_final": float(rep.summary["equity_final"]),
                     "rel_replay_vs_path": float(rep.summary["equity_final"] / res[0] - 1),
                     "log_table_minus_path": float(np.log(OUT[i, 0]) - np.log(res[0]))})
    del band
    df, counts, tgt, qst = oat.build_table(_Period(g, hz, label_end, name), {"oracle_id": ORACLE, "h_eff": h}, K, st,
                                           reasons, Q, OUT, G_log, tcfg)
    df = df.rename({"terminal_close_after": "terminal_valuation_after"})
    atomic_write_parquet(df, ftab)
    st_counts = {bb.STATUS_NAMES.get(int(k), str(k)): int((OUT[:, 2] == k).sum()) for k in np.unique(OUT[:, 2])}
    import psutil
    mi = psutil.Process().memory_info()
    p = {"key": key, "oracle": ORACLE, "period": name, "label_end_time": label_end, "terminal_semantics": V.TERMINAL,
         "K": K, "h_eff": h, "G_star": G, "G_star_log": G_log, "reference_trades": int(len(tr)), "counts": counts,
         "queries": n, "queries_resumed": resumed, "query_status": st_counts, "overflow_first_pass": first_over,
         "seconds_relaxed": t_rel, "seconds_queries": t_q, "seconds_total": time.perf_counter() - t_start,
         "replay_sample": samp,
         "replay_sample_ok": all(abs(s["rel_replay_vs_path"]) <= search["replay_rel"] for s in samp),
         "peak_rss_gb_worker": getattr(mi, "peak_wset", mi.rss) / 1e9,
         "rows_complete": counts["rows_complete"], "rows": counts["rows_written"], "complete": True, "t": V.now()}
    atomic_write_json(p, fpart)
    import shutil
    shutil.rmtree(ck, ignore_errors=True)
    return p


def load_table(path: Path) -> dict:
    """Teacher table -> legal [n, 4], exact [n, 4], A [n, 4] (Q_log(a) - Q_log(KEEP); KEEP column 0 where exact),
    reference action, state side (students/pilot.load_teacher plus the reference action)."""
    df = pl.read_parquet(path).sort("decision_idx")
    n = df.height
    if not np.array_equal(df["decision_idx"].to_numpy(), np.arange(n)):
        raise RuntimeError("decision_idx")

    def arr(c):
        return df[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
    cols = ("keep", "close", "to_long", "to_short")                   # column prefixes of the table
    legal = np.column_stack([(df[f"{a}_reason"] == 0).to_numpy() for a in cols])
    exact = np.column_stack([df[f"{a}_qstat"].is_in([0, 1]).to_numpy() for a in cols])
    A = np.column_stack([arr(f"{a}_target") for a in cols])
    decision = (df["row_status"] == 0).to_numpy() & legal[:, 0] & exact[:, 0]
    return {"n": n, "A": A, "legal": legal, "exact": exact, "decision": decision,
            "ref_action": df["ref_action"].to_numpy(), "side": df["state_side"].to_numpy(),
            "qlog": np.column_stack([arr(f"{a}_q_log") for a in cols])}


# ------------------------------------------------------------------------------------------------ training set
def training_set(tab: dict, st: dict, g, warm: int, K: int, h: int, close_ff: np.ndarray, open_: np.ndarray,
                 row_offset: int) -> dict:
    """The common support of T1 / T2 / T3 on the reference states `st` of the grid g (rows of g; `row_offset` maps a
    row to the global feature row). Returns arrays and counts; raises on a contract inconsistency."""
    n, L = g.n, g.L
    t = np.arange(n, dtype=np.int64)
    rng_rows = (t >= warm) & (t <= L - 1)
    legal, exact, A = tab["legal"], tab["exact"], tab["A"]
    alt = legal[:, 1:].any(axis=1)
    complete = np.all(~legal | exact, axis=1)
    elig = rng_rows & tab["decision"] & alt
    incomplete = np.flatnonzero(elig & ~complete)
    rows = np.flatnonzero(elig & complete)
    forced = np.flatnonzero(rng_rows & ~alt)
    if not np.array_equal(tab["side"], st["side"]):
        raise RuntimeError("teacher table state side != reconstructed reference states")
    if not np.array_equal(tab["ref_action"][:L], st["ref_action"][:L]):
        raise RuntimeError("teacher table reference action != reconstructed reference states")
    side = st["side"].astype(np.int64)
    # T1: side after the fill of the decision at t (row t + 1); reachable sides from the state at t
    y1 = side_class(side[rows + 1])
    reach = np.zeros((len(rows), 3), bool)
    cur = side_class(side[rows])
    reach[np.arange(len(rows)), cur] = True
    reach[:, 0] |= legal[rows, 1]
    reach[:, 1] |= legal[rows, 2]
    reach[:, 2] |= legal[rows, 3]
    if not np.all(reach[np.arange(len(rows)), y1]):
        raise RuntimeError("T1 target outside the reachable set of the teacher state")
    # T2 / T3: advantages of the legal actions (KEEP = 0), NaN for illegal; scale fitted on these rows
    Ar = np.where(legal[rows], A[rows], np.nan)
    Ar[:, 0] = 0.0
    lg = legal[rows].copy()
    lg[:, 0] = True
    if not np.all(np.isfinite(Ar[lg])):
        raise RuntimeError("non-finite advantage of a legal action in the support")
    k_alt = lg[:, 1:].sum(axis=1)
    msq = np.nansum(np.where(lg[:, 1:], Ar[:, 1:] ** 2, 0.0), axis=1) / k_alt
    s = float(math.sqrt(float(msq.mean()))) if len(rows) else 1.0
    all_zero = bool(s == 0.0)
    if all_zero:
        s = 1.0
    ctx = ctx_rows(rows, st["side"].astype(np.int64), st["entry"].astype(np.int64), st["used"].astype(np.int64),
                   int(K), int(n), int(h), close_ff, open_)
    ref_act = st["ref_action"][rows].astype(np.int8)
    cnt = {"rows_period": int(n), "L": int(L), "warm": int(warm), "rows_warm_to_L_minus_1": int(rng_rows.sum()),
           "support_rows": int(len(rows)), "forced_keep_rows": int(len(forced)),
           "forced_keep_share": float(len(forced) / max(1, rng_rows.sum())),
           "eligible_incomplete_rows": int(len(incomplete)),
           "non_decision_rows_with_alternative": int((rng_rows & ~tab["decision"] & alt).sum()),
           "T1_class_rows": {nm: int((y1 == c).sum()) for c, nm in enumerate(("FLAT", "LONG", "SHORT"))},
           "ref_action_rows": {nm: int((ref_act == c).sum()) for c, nm in enumerate(ACTS)},
           "legal_alternatives_hist": {str(v): int((k_alt == v).sum()) for v in (1, 2, 3)},
           "A_scale_s": s, "A_all_zero": all_zero,
           "A_abs_max": float(np.nanmax(np.abs(Ar))) if len(rows) else 0.0,
           "first_row": int(rows[0]) if len(rows) else None, "last_row": int(rows[-1]) if len(rows) else None,
           "row_offset": int(row_offset)}
    return {"rows": rows, "grow": rows + row_offset, "y1": y1, "reach": reach, "A": Ar, "legal": lg, "ctx": ctx,
            "s": s, "ref_action": ref_act, "incomplete_rows": incomplete, "counts": cnt}


def soft_targets(A: np.ndarray, legal: np.ndarray, s: float, tau: float = 1.0) -> np.ndarray:
    """p(a|s) = exp(-d / (tau s)) / sum_legal exp(-d / (tau s)), d = max_legal A - A; illegal mass exactly 0
    (stable: the best legal action has exponent 0)."""
    Am = np.where(legal, A, -np.inf)
    d = Am.max(axis=1, keepdims=True) - Am
    e = np.where(legal, np.exp(-np.where(legal, d, 0.0) / (tau * s)), 0.0)
    return e / e.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------------------------------------ preprocessing
def fit_preprocessing(X: np.ndarray, r0: int, r1: int) -> dict:
    """Median imputation and standardisation fitted on the unique market rows [r0, r1) of the training horizon:
    +-inf -> missing (already NaN in the frozen matrices), median of the finite values (all missing -> 0), mean / sd
    after imputation, sd 0 or non-finite -> scale 1. No clipping, no winsorising."""
    Z = X[r0:r1]
    with np.errstate(all="ignore"):
        Zf = np.where(np.isfinite(Z), Z, np.nan)
        all_nan = np.all(np.isnan(Zf), axis=0)
        med = np.where(all_nan, 0.0, np.nanmedian(np.where(all_nan[None, :], 0.0, Zf), axis=0))
        Zi = np.where(np.isnan(Zf), med[None, :], Zf)
        mu = Zi.mean(axis=0)
        sd = Zi.std(axis=0)
    const = ~np.isfinite(sd) | (sd == 0)
    sd = np.where(const, 1.0, sd)
    return {"rows": [int(r0), int(r1)], "median": med, "mean": mu, "scale": sd, "all_missing": all_nan,
            "constant": const, "missing_share": np.isnan(Zf).mean(axis=0)}


def apply_preprocessing(X: np.ndarray, pp: dict) -> np.ndarray:
    Xf = np.where(np.isfinite(X), X, np.nan)
    Xi = np.where(np.isnan(Xf), pp["median"][None, :], Xf)
    return ((Xi - pp["mean"][None, :]) / pp["scale"][None, :]).astype(np.float32)


def pp_json(pp: dict, names) -> dict:
    return {"rows": pp["rows"], "columns": list(names),
            "median": pp["median"].tolist(), "mean": pp["mean"].tolist(), "scale": pp["scale"].tolist(),
            "all_missing": [n for n, b in zip(names, pp["all_missing"]) if b],
            "constant": [n for n, b in zip(names, pp["constant"]) if b],
            "missing_share": dict(zip(names, map(float, pp["missing_share"]))),
            "sha": sha_arr(pp["median"], pp["mean"], pp["scale"])}
