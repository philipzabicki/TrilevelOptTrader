"""Exhaustive reference for the Oracle V1 solver on tiny fixtures (control only, never used at scale).

Written independently of oracle_solver and replay: it enumerates EVERY target sequence (FLAT/LONG/SHORT at
each executable open, held until the next one) and books each with its own minute-by-minute loop:
fills at opens, funding events one by one inside their minute, terminal close at the close of L. The
execution grid (exe, L) and the fee lookups are recomputed here from plain Python on the raw inputs.
Cost: 3^m sequences for m executable opens; keep m <= ~10.

terminal="mtm": the position open after the last fill is valued at closes[L] without a fee (no fill), and h_min
applies to real exits only (an open position at the end may be younger than h_min)."""
from __future__ import annotations

import itertools
import math

NS_MIN = 60_000_000_000
NS_MS = 1_000_000


def grid(t_ns, valid, settle_ns, fee_unc):
    """(exe list, L) from the contract text: exe needs valid i and i-1, no settlement in minute i, a
    fee-certain fill time; L = last valid minute without settlement whose close time is fee-certain."""
    n = len(t_ns)
    has_s = [any(t_ns[i] <= s < t_ns[i] + NS_MIN for s in settle_ns) for i in range(n)]
    exe = [i >= 1 and valid[i] and valid[i - 1] and not has_s[i] and not fee_unc(t_ns[i]) for i in range(n)]
    L = -1
    for i in range(n):
        if valid[i] and not has_s[i] and not fee_unc(t_ns[i] + NS_MIN - NS_MS):
            L = i
    exe = [e and i <= L for i, e in enumerate(exe)]
    return exe, L


def book(seq_targets, points, t_ns, opens, closes, settle, L, fee_rate, equity0, sz_decimals=5,
         slippage_bps=0.0, virtual_fee=0.0, terminal="close"):
    """Book one target sequence. Returns dict(final, trades=[(entry, exit, side, per_unit_net, q)]) or None
    when an entry would get q == 0 (infeasible). settle: list of (ns, rate, ref_px)."""
    k = slippage_bps / 1e4
    lot = 10 ** sz_decimals
    tgt = dict(zip(points, seq_targets))
    cash, pos, q, pe, j0, acc = equity0, 0, 0.0, 0.0, -1, 0.0
    trades = []

    def close(px_raw, ts, i_exit):
        nonlocal cash, pos, q, acc
        px = px_raw * (1 - k * pos)
        f = fee_rate(ts) + virtual_fee
        pnl = pos * q * (px - pe)
        fee = f * q * px
        cash += pnl - fee
        acc += pnl - fee
        trades.append((j0, i_exit, pos, acc / q, q))
        pos, q = 0, 0.0

    for i in range(L + 1):
        if i in tgt and tgt[i] != pos:
            ts = t_ns[i]
            if pos != 0:
                close(opens[i], ts, i)
            if tgt[i] != 0:
                s = tgt[i]
                px = opens[i] * (1 + k * s)
                f = fee_rate(ts) + virtual_fee
                if cash <= 0:
                    return None
                qq = math.floor(cash / (px * (1 + f)) * lot + 1e-9) / lot
                if qq <= 0:
                    return None
                fee = f * qq * px
                cash -= fee
                pos, q, pe, j0, acc = s, qq, px, i, -fee
        for (sn, rate, ref) in settle:
            if t_ns[i] <= sn < t_ns[i] + NS_MIN and pos != 0:
                pay = -pos * q * ref * rate
                cash += pay
                acc += pay
    if pos != 0 and terminal == "mtm":
        pnl = pos * q * (closes[L] - pe)
        trades.append((j0, L + 1, pos, (acc + pnl) / q, q))
        return {"final": cash + pnl, "trades": trades}
    if pos != 0:
        close(closes[L], t_ns[L] + NS_MIN - NS_MS, L + 1)
    return {"final": cash, "trades": trades}


def enumerate_paths(t_ns, opens, closes, valid, settle, fee_rate, fee_unc, equity0=10_000.0, min_hold=1,
                    max_trades=None, sz_decimals=5, terminal="close"):
    """Every feasible target sequence under (max_trades, min_hold): list of (sequence, final, trades), plus the
    executable points and L. A trade = one opening (a reversal opens one new trade). min_hold is checked on
    exit index - entry index (minutes on the contiguous grid), the terminal close counting as L + 1."""
    exe, L = grid(t_ns, valid, [s[0] for s in settle], fee_unc)
    points = [i for i in range(len(t_ns)) if exe[i]]
    out = []
    for seq in itertools.product((0, 1, -1), repeat=len(points)):
        r = book(seq, points, t_ns, opens, closes, settle, L, fee_rate, equity0, sz_decimals, terminal=terminal)
        if r is None:
            continue
        if max_trades is not None and len(r["trades"]) > max_trades:
            continue
        if any(e - j < min_hold and not (terminal == "mtm" and e == L + 1) for (j, e, s, unit, q) in r["trades"]):
            continue
        out.append((seq, r["final"], r["trades"]))
    return out, points, L


def search(t_ns, opens, closes, valid, settle, fee_rate, fee_unc, equity0=10_000.0, min_hold=1, min_edge=None,
           virtual_fee=0.0, sz_decimals=5, slippage_bps=0.0):
    """Best (final, n_trades, sequence) over all target sequences satisfying the Oracle constraints, plus the
    number of feasible sequences. Ties: higher final, then fewer trades (the value is compared exactly)."""
    exe, L = grid(t_ns, valid, [s[0] for s in settle], fee_unc)
    points = [i for i in range(len(t_ns)) if exe[i]]
    best, feasible = None, 0
    for seq in itertools.product((0, 1, -1), repeat=len(points)):
        r = book(seq, points, t_ns, opens, closes, settle, L, fee_rate, equity0, sz_decimals, slippage_bps,
                 virtual_fee)
        if r is None:
            continue
        ok = True
        for (j, e, s, unit, q) in r["trades"]:
            if e - j < min_hold:
                ok = False
            if min_edge is not None:
                # per-unit net result with the REAL fees (min_edge variants use virtual_fee == 0)
                px_e = opens[j] * (1 + slippage_bps / 1e4 * s)
                if unit < min_edge * px_e:
                    ok = False
        if not ok:
            continue
        feasible += 1
        key = (r["final"], -len(r["trades"]))
        if best is None or key > best[0]:
            best = (key, seq, r)
    return {"final": best[2]["final"], "n_trades": len(best[2]["trades"]), "trades": best[2]["trades"],
            "sequence": best[1], "points": points, "L": L, "feasible": feasible}
