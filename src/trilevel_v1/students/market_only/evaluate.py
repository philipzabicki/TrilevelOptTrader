"""Comparison with the reference and execution of saved predictions (docs/student_market_only_contract.md §9–§10).

compare   raw target-position series of the prediction (aligned to the open of t + 1) vs the reference side on the
          same rows; J = 0.5 L_position + 0.5 (1 - F1_TOL5) of students/tp_metrics.imitation (unchanged).
          Raw series contract (market data only): position[r0] = FLAT (start of the evaluated range, the same start
          as the account), position[r] = predicted target of the decision at r - 1 if the open of r is executable,
          else position[r - 1]; nothing is added at the end.
execute   the saved target sides -> requests of students/tp_exec.run_position with unlimited openings and the
          physical hold of one minute (an exit is at a later open than its entry): no K, no h_min, no teacher mask.
          own side -> keep, FLAT -> close, other side -> opening / reversal; fill at the open of t + 1; booked by
          replay.py in mtm_v2 (no close because of the end). The account never returns to the model."""
from __future__ import annotations

import numpy as np
import polars as pl
from numba import njit

from ...oracle_action_targets import REASONS
from ...oracle_solver import TRADE_DTYPE

TYPE_NAMES = {(a + 1) * 3 + (b + 1): f"{n1}->{n2}" for a, n1 in ((0, "FLAT"), (1, "LONG"), (-1, "SHORT"))
              for b, n2 in ((0, "FLAT"), (1, "LONG"), (-1, "SHORT")) if a != b}
UNLIMITED = -1          # run_position: K < 0 = no opening budget
PHYSICAL_HOLD = 1       # an exit fill is at a later open than the entry fill


@njit(cache=True)
def _raw(pred, exe, r0, L):
    n = pred.shape[0]
    pos = np.zeros(n, np.int8)
    for r in range(r0 + 1, L + 1):
        pos[r] = pred[r - 1] if exe[r] else pos[r - 1]
    for r in range(L + 1, n):
        pos[r] = pos[L]
    return pos


def full_targets(n: int, rows: np.ndarray, sides: np.ndarray) -> np.ndarray:
    """Target side per row of a period (decision rows `rows`, 0 elsewhere — never read outside the rows)."""
    out = np.zeros(n, np.int8)
    out[np.asarray(rows, np.int64)] = sides
    return out


def raw_positions(pred_full: np.ndarray, exe: np.ndarray, r0: int, L: int) -> np.ndarray:
    return _raw(np.ascontiguousarray(pred_full, np.int8), np.ascontiguousarray(exe, np.bool_), int(r0), int(L))


def per_type(ref_s, st_s, minutes, r0: int, tol: int) -> dict:
    from .. import tp_metrics as MT
    rt, rty = MT.events(ref_s, minutes, r0)
    stt, stty = MT.events(st_s, minutes, r0)
    out = {}
    for ty, nm in TYPE_NAMES.items():
        a = np.sort(rt[rty == ty])
        b = np.sort(stt[stty == ty])
        m, _ = MT._match_sorted(a, b, int(tol))
        out[nm] = {"reference": int(len(a)), "student": int(len(b)), "matched": int(m)}
    return out


def compare(ref_side: np.ndarray, pos: np.ndarray, minutes: np.ndarray, r0: int, L: int) -> dict:
    """Imitation metrics of a position series vs the reference on rows [r0, L]."""
    from .. import tp_metrics as MT
    Lp = L + 1
    met = MT.imitation(ref_side[:Lp], pos[:Lp], minutes[:Lp], r0)
    rs, ss = ref_side[r0:Lp].astype(np.int64), pos[r0:Lp].astype(np.int64)
    cm = np.zeros((3, 3), np.int64)
    for i, a in enumerate((0, 1, -1)):
        for j, b in enumerate((0, 1, -1)):
            cm[i, j] = int(((rs == a) & (ss == b)).sum())
    met["confusion_ref_rows_pred_cols_FLAT_LONG_SHORT"] = cm.tolist()
    met["per_type_tol5"] = per_type(ref_side[:Lp], pos[:Lp], minutes[:Lp], r0, 5)
    met["range"] = [int(r0), int(L)]
    return met


def execute(g, pred_full: np.ndarray, r0: int) -> dict:
    """Execute target sides (decision rows [r0, L - 1] of grid g) on an own account from FLAT / equity0."""
    from ..tp_exec import O_REFUSED, REQ_KEEP, run_position
    n, L = g.n, g.L
    req = np.full(n, REQ_KEEP, np.int8)
    req[r0:L] = np.asarray(pred_full, np.int8)[r0:L]
    out = run_position(req, n, L, g.exe, UNLIMITED, PHYSICAL_HOLD, g.pe, g.fo, g.X, g.Y, g.lotf, g.equity0,
                       bool(getattr(g, "mtm", False)), int(r0))
    (e, x, s, term, cash, used, side, usedl, lcash, reason, act, outc, refr) = out
    tr = np.zeros(len(e), dtype=TRADE_DTYPE)
    tr["entry"], tr["exit"], tr["side"], tr["terminal"] = e, x, s, term
    ref_rows = np.flatnonzero(outc == O_REFUSED)
    refused = {REASONS[int(k)]: int((refr[ref_rows] == k).sum()) for k in np.unique(refr[ref_rows])}
    return {"trades": tr, "cash_final_solver": float(cash), "openings": int(used), "side_before": side,
            "refused_rows": int(len(ref_rows)), "refused_by_reason": refused, "action": act}


def economics(hz, g, ex: dict, r0: int, label: str) -> dict:
    """Booking of the executed trades by replay.py (mtm_v2) and the reported economics / checks."""
    from ...replay import replay
    from ..revalue import summarize
    from ..tp_exec import side_after_open
    from ..tp_run import n_reversals
    tr = ex["trades"]
    rep = replay(hz, tr, g.equity0, run_id=label, terminal="mtm_v2")
    S = summarize(hz, rep, g.equity0)
    Lp = g.L + 1
    side = side_after_open(g, tr)
    rel = abs(S["equity_final"] / ex["cash_final_solver"] - 1) if ex["cash_final_solver"] > 0 else None
    fl = rep.ledger.filter(pl.col("event_type") != "funding")
    turnover = float((np.abs(fl["qty_after"].to_numpy() - fl["qty_before"].to_numpy()) *
                      fl["fill_price"].to_numpy()).sum()) if fl.height else 0.0
    chk = {"booking_vs_kernel_rel": rel, "entries_refused_by_replay": int(S["n_entries_refused"]),
           "no_trade_before_start": bool(len(tr) == 0 or int(tr["entry"].min()) > r0),
           "no_terminal_fill": int(rep.summary.get("n_terminal_fills", 0)) == 0,
           "side_log_equals_trades": bool(np.array_equal(side[:Lp], ex["side_before"][:Lp]))}
    chk["ok"] = bool((rel is None or rel <= 1e-9) and chk["entries_refused_by_replay"] == 0 and
                     chk["no_trade_before_start"] and chk["no_terminal_fill"] and chk["side_log_equals_trades"])
    eq = rep.path["equity"]
    hourly = np.arange(r0, len(eq), 60)
    econ = {"pnl_usdc": S["equity_final"] - S["equity0"], "pnl_pct": 100.0 * (S["equity_final"] / S["equity0"] - 1),
            "net_return": S["equity_final"] / S["equity0"] - 1, "equity_final": S["equity_final"],
            "max_drawdown_close": S["max_drawdown_close"], "fees": S["fees"], "funding": S["funding"],
            "turnover_usdc": turnover, "turnover_over_equity0": turnover / g.equity0,
            "exposure_share_minutes": float((side[r0:Lp] != 0).mean()),
            "openings": int(S["n_openings"]), "closes_real": int(S["n_closes"]), "reversals": n_reversals(tr),
            "trades": int(len(tr)), "open_at_end": bool(S["open_at_end"]), "open_side_at_end": int(side[g.L]),
            "hold_median_min": S.get("hold_median_min"), "win_rate": S.get("win_rate"),
            "refused_rows": ex["refused_rows"], "refused_by_reason": ex["refused_by_reason"],
            "months": [{k: v for k, v in mo.items() if isinstance(v, (int, float, str, type(None)))}
                       for mo in S.get("months", [])]}
    return {"economics": econ, "checks": chk, "side": side,
            "equity_hourly": {"row": hourly.astype(np.int64), "equity": eq[hourly]}}


def evaluate_prediction(grids, p: str, rows: np.ndarray, sides: np.ndarray, ref_side: np.ndarray, label: str) -> dict:
    """J of the raw series, then (separately) execution, booking and J of the executed series."""
    g, hz = grids.g[p], grids.hz[p]
    r0, L = grids.period_rows(p)
    pred = full_targets(g.n, rows, sides)
    if not (int(rows[0]) <= r0 and int(rows[-1]) >= L - 1):
        raise ValueError("prediction does not cover the decision rows of the evaluated range")
    pos = raw_positions(pred, g.exe, r0, L)
    raw = compare(ref_side, pos, grids.minutes[p], r0, L)
    ex = execute(g, pred, r0)
    ec = economics(hz, g, ex, r0, label)
    exe_met = compare(ref_side, ec["side"], grids.minutes[p], r0, L)
    diff = int((ec["side"][r0:L + 1] != pos[r0:L + 1]).sum())
    return {"metrics": raw, "metrics_executed": {k: exe_met[k] for k in ("J", "L_position", "accuracy", "tol5",
                                                                           "events_ref", "events_student")},
            "raw_vs_executed_rows_differ": diff, "economics": ec["economics"], "checks": ec["checks"],
            "trades": ex["trades"], "equity_hourly": ec["equity_hourly"], "positions_raw": pos,
            "positions_executed": ec["side"]}


def write_eval(d, tag: str, res: dict, extra: dict) -> dict:
    from hlhist.io import atomic_write_json, atomic_write_parquet
    d.mkdir(parents=True, exist_ok=True)
    tr = res.pop("trades")
    eqh = res.pop("equity_hourly")
    pr, pe = res.pop("positions_raw"), res.pop("positions_executed")
    atomic_write_parquet(pl.DataFrame({"entry_idx": tr["entry"].astype(np.int64), "exit_idx": tr["exit"].astype(np.int64),
                                       "side": tr["side"].astype(np.int8), "terminal": tr["terminal"]}),
                         d / f"{tag}_trades.parquet")
    atomic_write_parquet(pl.DataFrame({"position_raw": pr, "position_executed": pe}), d / f"{tag}_positions.parquet")
    atomic_write_parquet(pl.DataFrame(eqh), d / f"{tag}_equity_hourly.parquet")
    rec = dict(extra, **res)
    rec["status"] = "COMPLETE" if res["checks"]["ok"] else "INVALID"
    atomic_write_json(rec, d / f"{tag}.json")
    return rec
