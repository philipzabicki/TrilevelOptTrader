"""Closed-position score of a replay and the hard admissibility rule (user instruction 2026-11-28, v4 rescore).

Economic score of one replay (booked by replay.py in mtm_v2; the period end leaves the last position open):

    realised price PnL of the closed positions (before fees and funding)
  - every fee actually charged (entry fee of every executed position, also the one left open; exit fee of the closed)
  + net funding of the closed positions
  + min(0, net funding of the position left open at the end)

A close counts only when it comes from a model decision executed inside the period: an exit to FLAT
(`fill_exit`) or the close of the old side at a reversal (`fill_reverse_close`); the new side of a reversal is a
separate position. The price change of the position left open contributes nothing, also when it is negative. In
mtm_v2 there is no terminal fill (checked), so every filled trade is such a close.

The fields come from replay.trades: `realized` = price PnL of the exit fill only (sim._apply_fill; fees are booked
separately in the collateral), `entry_fee` / `exit_fee` = the charged fee amounts, `funding` = sum of the priced
funding cashflows strictly inside (entry fill, exit fill) or (entry fill, end) for the open position. None of them is
a net field, so nothing is subtracted twice. Identity (checked): score = equity_final - equity0 - unrealised of the
open position - max(0, its funding).

Admissibility: a configuration is admissible when every seed has at least MIN_CLOSES real closes. FLAT for the
whole period and one opening held to the end both have zero closes and get the same ranking penalty: inadmissible,
below every admissible configuration (also a losing one); their accounting score is kept for diagnostics only.
`constraint` follows the Optuna convention (feasible <= 0): `set_optuna_constraint` stores it with
`Trial.set_constraint` (Optuna 5.0.0; `constraints_func` is deprecated there), which the TPE sampler and
`Study.best_trial` read, so an inadmissible trial cannot be the best one.
"""
from __future__ import annotations

import numpy as np
import polars as pl

RULE = "closed_position_score_v1"
MIN_CLOSES = 1
ADMISSIBLE, INADMISSIBLE = "admissible", "inadmissible"
TOL_USDC = 1e-6            # fixed before the rescore: identity / reproduction checks of sums of up to ~1e4 terms
CONSTRAINT_KEY = "min_closes"


def seed_score(trades, summary: dict, equity0: float) -> dict:
    """Score of one replay from replay.ReplayResult.trades (polars frame) and .summary (mtm_v2)."""
    if summary.get("terminal_semantics") != "mtm_v2":
        raise ValueError("closed-position score needs an mtm_v2 replay")
    if int(summary.get("n_terminal_fills", 0)) != 0:
        raise ValueError("terminal fill in an mtm_v2 replay")
    st = trades["status"].to_numpy()
    bad = set(st.tolist()) - {"filled", "open_at_end", "entry_refused"}
    if bad:
        raise ValueError(f"unknown trade status {bad}")
    closed, opened = st == "filled", st == "open_at_end"
    if int(opened.sum()) > 1 or bool(trades["terminal"].to_numpy()[closed].any()):
        raise ValueError("more than one open position or a terminal close")

    def col(name, mask):                                   # null / NaN -> 0 (absent exit fields of the open row)
        return float(np.nansum(trades[name].cast(pl.Float64).fill_null(np.nan).to_numpy()[mask]))
    realized = col("realized", closed)
    fee_closed = col("entry_fee", closed) + col("exit_fee", closed)
    fee_open = col("entry_fee", opened)
    fund_closed = col("funding", closed)
    fund_open = col("funding", opened)
    unreal_open = col("unrealized", opened)
    fees = fee_closed + fee_open
    score = realized - fees + fund_closed + min(0.0, fund_open)
    pnl = float(summary["equity_final"]) - float(equity0)
    chk = {"fees_vs_ledger": fees - float(summary["fees"]),
           "funding_vs_ledger": fund_closed + fund_open - float(summary["funding"]),
           "realized_vs_ledger": realized - float(summary["realized_price_pnl"]),
           "unrealized_vs_ledger": unreal_open - float(summary["unrealized_price_pnl"]),
           "identity": score - (pnl - unreal_open - max(0.0, fund_open))}
    if not all(abs(v) <= TOL_USDC for v in chk.values()):
        raise RuntimeError(f"closed-position score does not reconcile with the ledger: {chk}")
    n_closed, n_open = int(closed.sum()), int(opened.sum())
    return {"score_usdc": score, "closes": n_closed, "openings": n_closed + n_open,
            "realized_price_closed": realized, "fees": fees, "fees_closed": fee_closed, "fee_open": fee_open,
            "funding_closed": fund_closed, "funding_open": fund_open, "funding_open_counted": min(0.0, fund_open),
            "funding": fund_closed + fund_open, "open_at_end": n_open == 1,
            "open_side": int(trades["side"].to_numpy()[opened][0]) if n_open else 0, "unrealized_open": unreal_open,
            "pnl_mtm_usdc": pnl, "checks": chk}


def trial_score(seeds: dict) -> dict:
    """Configuration score from the per-seed scores {seed: seed_score(...)}; inadmissible -> value None."""
    if not seeds:
        raise ValueError("no seeds")
    closes = {s: int(v["closes"]) for s, v in seeds.items()}
    acc = float(np.mean([v["score_usdc"] for v in seeds.values()]))
    viol = sorted(s for s, c in closes.items() if c < MIN_CLOSES)
    ok = not viol
    return {"rule": RULE, "status": ADMISSIBLE if ok else INADMISSIBLE, "admissible": ok,
            "value": acc if ok else None, "accounting_mean": acc,
            "worst": float(min(v["score_usdc"] for v in seeds.values())),
            "closes": closes, "min_closes": min(closes.values()), "violating_seeds": viol,
            "constraint": float(MIN_CLOSES - min(closes.values()))}


def rank_key(number: int, ts: dict) -> tuple:
    """Sort key: admissible by value (desc, ties -> earlier trial); every inadmissible trial after them with one
    common penalty (no order by its accounting score; listed by trial number)."""
    return (0, -ts["value"], number) if ts["admissible"] else (1, 0.0, number)


def ranking(trials: dict) -> list:
    """trials {number: trial_score} -> ordered list of (number, place or None); None = inadmissible (no place)."""
    out, place = [], 0
    for n in sorted(trials, key=lambda k: rank_key(k, trials[k])):
        if trials[n]["admissible"]:
            place += 1
            out.append((n, place))
        else:
            out.append((n, None))
    return out


def winner(trials: dict):
    """Best admissible trial number, or None when no trial is admissible (no winner)."""
    r = ranking(trials)
    return r[0][0] if r and r[0][1] is not None else None


def set_optuna_constraint(trial, ts: dict) -> None:
    """Store the close rule of trial_score(...) on a running Optuna trial (before `tell`)."""
    trial.set_constraint(CONSTRAINT_KEY, float(ts["constraint"]))
