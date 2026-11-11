"""Own-account evaluation of a Student on one period (docs/neural_students_contract.md §6, §8).

    1. market embeddings of the period rows (encoder in eval mode, float32, explicit windows) — or, for a tree
       control, the raw BASE+ rows;
    2. replay on the Student's own account (exec.run_student, float64 head, own-account context);
    3. native check: the PyTorch float64 head (LightGBM Booster for trees) on every evaluated (z, context) of the
       trajectory must give the same action; at the first disagreement the native action is forced and the replay
       repeated, until none is left (the trajectory is then the native policy's; the number of forced rows and the
       score gaps are recorded);
    4. booking by replay.py (mtm_v2) and the imitation metrics of tp_metrics (unchanged) vs the period reference."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_parquet

from .. import v2common as V
from . import exec as EX

TOL_TREE = (1e-12, 1e-10)
TYPE_NAMES = {(a + 1) * 3 + (b + 1): f"{n1}->{n2}" for a, n1 in ((0, "FLAT"), (1, "LONG"), (-1, "SHORT"))
              for b, n2 in ((0, "FLAT"), (1, "LONG"), (-1, "SHORT")) if a != b}
MAX_FORCE_ROUNDS = 200


def ref_side(inp, p: str, ref: dict) -> np.ndarray:
    from ...oracle_action_targets import reference_states
    return reference_states(inp.grids[p][1], ref["trades"])["side"].astype(np.int8)


def per_type(ref_s, st_s, minutes, r0: int, tol: int) -> dict:
    from .. import tp_metrics as MT
    rt, rty = MT.events(ref_s, minutes, r0)
    stt, stty = MT.events(st_s, minutes, r0)
    out = {}
    for ty, nm in TYPE_NAMES.items():
        a = np.sort(rt[rty == ty])
        b = np.sort(stt[stty == ty])
        m, _ = MT._match_sorted(a, b, int(tol))
        out[nm] = {"reference": int(len(a)), "student": int(len(b)), "matched": int(m), "missed": int(len(a) - m),
                   "extra": int(len(b) - m)}
    return out


def score(inp, p: str, trades, cash_solver: float, r0: int, K: int, rside: np.ndarray, label: str,
          log: dict | None = None) -> dict:
    """All reported quantities of one own trajectory on rows [r0, L] of period p."""
    from ...replay import replay
    from .. import tp_exec as TE
    from .. import tp_metrics as MT
    from ..pb_final import k_exhaustion
    from ..revalue import check_trades, summarize
    from ..tp_run import n_reversals
    hz, g = inp.grids[p]
    minutes = inp.minutes[p]
    side = TE.side_after_open(g, trades)
    Lp = g.L + 1
    met = MT.imitation(rside[:Lp], side[:Lp], minutes[:Lp], r0)
    met["recall"] = {nm: 1.0 - v["error"] for nm, v in met["per_class"].items()}
    cm = np.zeros((3, 3), np.int64)
    rs, ss = rside[r0:Lp].astype(np.int64), side[r0:Lp].astype(np.int64)
    for i, a in enumerate((0, 1, -1)):
        for j, b in enumerate((0, 1, -1)):
            cm[i, j] = int(((rs == a) & (ss == b)).sum())
    met["confusion_ref_rows_student_cols_FLAT_LONG_SHORT"] = cm.tolist()
    met["per_type_exact"] = per_type(rside[:Lp], side[:Lp], minutes[:Lp], r0, 0)
    met["per_type_tol5"] = per_type(rside[:Lp], side[:Lp], minutes[:Lp], r0, 5)
    rep = replay(hz, trades, g.equity0, run_id=label, terminal=V.TERMINAL)
    S = summarize(hz, rep, g.equity0)
    rel = abs(S["equity_final"] / cash_solver - 1) if cash_solver is not None and cash_solver > 0 else None
    chk = {"booking_vs_kernel_rel": rel, "constraints_ok": check_trades(trades, K, max(1, inp.h_min)),
           "entries_refused": int(S["n_entries_refused"]),
           "no_trade_before_start": bool(len(trades) == 0 or int(trades["entry"].min()) > r0),
           "no_terminal_fill": int(rep.summary.get("n_terminal_fills", 0)) == 0}
    if log is not None:
        chk["side_log_equals_trades"] = bool(np.array_equal(side[:Lp], log["side_before"][:Lp]))
    chk["ok"] = bool((rel is None or rel <= 1e-9) and chk["constraints_ok"] and chk["entries_refused"] == 0 and
                     chk["no_trade_before_start"] and chk["no_terminal_fill"] and chk.get("side_log_equals_trades", True))
    fl = rep.ledger.filter(pl.col("event_type") != "funding")
    turnover = float((np.abs(fl["qty_after"].to_numpy() - fl["qty_before"].to_numpy()) *
                      fl["fill_price"].to_numpy()).sum()) if fl.height else 0.0
    gl = rep.path["gross_leverage"][r0:Lp]
    econ = {"pnl_usdc": S["equity_final"] - S["equity0"], "pnl_pct": 100.0 * (S["equity_final"] / S["equity0"] - 1),
            "equity_final": S["equity_final"], "max_drawdown_close": S["max_drawdown_close"], "fees": S["fees"],
            "funding": S["funding"], "turnover_usdc": turnover, "turnover_over_equity0": turnover / g.equity0,
            "exposure_share_minutes": float((side[r0:Lp] != 0).mean()),
            "gross_leverage_mean_in_position": float(np.nanmean(gl)) if np.isfinite(gl).any() else None,
            "openings": int(S["n_openings"]), "closes_real": int(S["n_closes"]), "reversals": n_reversals(trades),
            "exits_real": int(sum(1 for t in trades if not t["terminal"])),
            "open_at_end": bool(S["open_at_end"]), "open_side_at_end": int(side[g.L]), "trades": int(len(trades)),
            "months": [{k: v for k, v in mo.items() if isinstance(v, (int, float, str, type(None)))}
                       for mo in S.get("months", [])]}
    bud = k_exhaustion(trades, side, K, r0, Lp)
    bud["K"] = int(K)
    bud["used"] = int(len(trades))
    bud["used_share"] = len(trades) / K
    eq = rep.path["equity"]
    hourly = np.arange(r0, len(eq), 60)
    return {"metrics": met, "economics": econ, "budget": bud, "checks": chk, "side": side,
            "equity_hourly": {"row": hourly.astype(np.int64), "equity": eq[hourly]}}


# ------------------------------------------------------------------------------------------------ native checks
def native_scores_nn(model, Z: np.ndarray, ctx: np.ndarray) -> np.ndarray:
    from .nets import head_torch64
    return head_torch64(model, Z, ctx)


def native_scores_tree(tree, Xm: np.ndarray, ctx: np.ndarray, target: str) -> np.ndarray:
    """LightGBM raw scores on [market, context]: T1 one multiclass booster, T2 three boosters."""
    x = np.column_stack([Xm, ctx])
    if target == "T1_POSITION":
        return np.asarray(tree.predict(x, raw_score=True, num_threads=16))
    return np.column_stack([tree[h].predict(x, num_threads=16) for h in range(3)])


def run(inp, p: str, head: EX.Head, K: int, warm_keep: int, rside: np.ndarray, native, label: str,
        r0: int | None = None) -> dict:
    """Replay + native reconciliation + score. `native(rows, ctx) -> scores` evaluates the library head."""
    hz, g = inp.grids[p]
    cf, op = inp.period_prices(p)
    force = np.full(g.n, -1, np.int8)
    t0 = time.perf_counter()
    rounds, forced_rows = 0, []
    while True:
        sim = EX.replay(g, head, K, max(1, inp.h_min), warm_keep, cf, op, force)
        if sim["error"]:
            raise RuntimeError(f"{label}: replay error flag {sim['error']}")
        lg = sim["log"]
        ev = np.flatnonzero((lg["choice"] == EX.CH_HEAD) | (lg["choice"] == EX.CH_FORCE))
        sc_nat = native(ev, lg["ctx"][ev])
        act_nat = EX.choose_np(head.target, sc_nat, lg["reason"][ev], lg["side_before"][ev])
        diff = np.flatnonzero(act_nat != lg["action"][ev])
        if len(diff) == 0:
            break
        t_bad = int(ev[diff[0]])
        force[t_bad] = act_nat[diff[0]]
        forced_rows.append(t_bad)
        rounds += 1
        if rounds > MAX_FORCE_ROUNDS:
            raise RuntimeError(f"{label}: native reconciliation did not converge")
    sc_k = lg["score"][ev]
    d = np.abs(sc_k - sc_nat)
    gap = EX.top_gap(head.target, sc_nat, lg["reason"][ev], lg["side_before"][ev])
    nat = {"evaluated_rows": int(len(ev)), "forced_rows": forced_rows, "rounds": rounds,
           "max_abs_score_diff": float(d.max()) if d.size else 0.0,
           "min_top_gap": float(gap.min()) if gap.size else None,
           "rows_top_gap_below_1e-9": int((gap < 1e-9).sum()), "rows_top_gap_below_1e-6": int((gap < 1e-6).sum()),
           "actions_equal": True}
    if head.kind == 1:
        tol = TOL_TREE[0] + TOL_TREE[1] * np.abs(sc_nat)
        nat["tree_scores_within_tolerance"] = bool(np.all(d <= tol))
    s = score(inp, p, sim["trades"], sim["cash_final_solver"], warm_keep if r0 is None else r0, K, rside, label, lg)
    s["native_check"] = nat
    s["seconds_replay"] = time.perf_counter() - t0
    s["choices"] = {nm: int((lg["choice"] == i).sum()) for i, nm in enumerate(EX.CHOICES)}
    s["trades_arr"] = sim["trades"]
    s["actions"] = lg["action"]
    return s


def write(d: Path, tag: str, res: dict, extra: dict) -> dict:
    """<d>/<tag>.json (+ trades / compact decisions / hourly equity parquet). Returns the json record."""
    d.mkdir(parents=True, exist_ok=True)
    tr = res.pop("trades_arr")
    side = res.pop("side")
    act = res.pop("actions")
    eqh = res.pop("equity_hourly")
    atomic_write_parquet(pl.DataFrame({"entry_idx": tr["entry"].astype(np.int64), "exit_idx": tr["exit"].astype(np.int64),
                                       "side": tr["side"].astype(np.int8), "terminal": tr["terminal"]}),
                         d / f"{tag}_trades.parquet")
    atomic_write_parquet(pl.DataFrame({"side_student": side, "action": act}), d / f"{tag}_decisions.parquet")
    atomic_write_parquet(pl.DataFrame(eqh), d / f"{tag}_equity_hourly.parquet")
    rec = dict(extra, **res)
    rec["status"] = "COMPLETE" if res["checks"]["ok"] else "INVALID"
    atomic_write_json(rec, d / f"{tag}.json")
    return rec
