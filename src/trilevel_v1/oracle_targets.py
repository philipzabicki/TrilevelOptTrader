"""Oracle trades -> per-minute targets (docs/oracle_v1_contract.md, §Targets).

Row t = decision after the close of minute t. target_position[t] is the position the Oracle holds during
minute t+1 (after the possible execution at the open of t+1); the Student learns this class (FLAT/LONG/SHORT)
from causal features at the close of t and needs no account state (its own replay re-sizes every entry
from its own equity). target_action compares it with the position held during minute t:
flat / entry / hold / exit / reverse, terminal_exit at the terminal minute.

label_start/end are the execution times bounding the trade (or the flat stretch) the label belongs to.
label_dependency_end is the end of the horizon the Oracle was solved on: a global solution can depend on
every later minute of that horizon, so a training label is only usable when its horizon ends before the
evaluated window (folds regenerate the Oracle on allowed prefixes; no cutting of a global path)."""
from __future__ import annotations

import numpy as np
import polars as pl

from .market import NS_MIN, Horizon

POS_NAME = {0: "FLAT", 1: "LONG", -1: "SHORT"}


def position_during(hz: Horizon, trades: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(side, trade id) held during each minute (open of entry minute .. before the exit open / through L)."""
    n = hz.n
    pos = np.zeros(n, np.int8)
    tid = np.full(n, -1, np.int64)
    for i, tr in enumerate(trades):
        j, e = int(tr["entry"]), int(tr["exit"])
        stop = hz.L + 1 if tr["terminal"] else e
        pos[j:stop] = tr["side"]
        tid[j:stop] = i
    return pos, tid


def build_targets(hz: Horizon, trades: np.ndarray, oracle_id: str) -> pl.DataFrame:
    m = hz.m
    n, L = hz.n, hz.L
    t = m.t_ns
    pos, tid = position_during(hz, trades)
    nxt = np.r_[pos[1:], 0].astype(np.int8)
    nxt_tid = np.r_[tid[1:], -1]
    if L >= 0:
        nxt[L:] = 0                                  # after the terminal close the horizon is flat
        nxt_tid[L:] = -1
    cur = pos.copy()
    if L >= 0:
        cur[L + 1:] = 0
    action = np.full(n, "flat", dtype=object)
    action[(cur == 0) & (nxt != 0)] = "entry"
    action[(cur != 0) & (nxt == cur)] = "hold"
    action[(cur != 0) & (nxt == 0)] = "exit"
    action[(cur != 0) & (nxt == -cur)] = "reverse"
    is_term = np.zeros(n, bool)
    if L >= 0 and cur[L] != 0:
        action[L] = "terminal_exit"
        is_term[L] = True
    exe_next = np.r_[hz.exe[1:], False]
    exec_time = np.where(exe_next, t + NS_MIN, np.iinfo(np.int64).min)
    # label interval: the trade the target belongs to (exits/terminal: the trade being closed)
    lab_tid = np.where(nxt != 0, nxt_tid, np.where(cur != 0, tid, -1))
    ent = np.array([int(t[tr["entry"]]) for tr in trades], np.int64)
    ext = np.array([hz.time_of_exit(int(tr["exit"])) for tr in trades], np.int64)
    # flat stretches: previous exit .. next entry (horizon bounds at the ends)
    h0, h1 = int(t[0]), int(t[-1] + NS_MIN)
    k = np.searchsorted(ent, t + NS_MIN, side="left") if len(ent) else np.zeros(n, np.int64)
    prev_exit = np.where(k > 0, ext[np.clip(k - 1, 0, None)] if len(ext) else h0, h0)
    next_entry = np.where(k < len(ent), ent[np.clip(k, 0, max(len(ent) - 1, 0))] if len(ent) else h1, h1)
    ls = np.where(lab_tid >= 0, ent[np.clip(lab_tid, 0, None)] if len(ent) else h0, prev_exit)
    le = np.where(lab_tid >= 0, ext[np.clip(lab_tid, 0, None)] if len(ext) else h1, next_entry)
    flags = np.where(~m.valid, "decision_bar_invalid", np.where(~exe_next, "not_executable_next_open", ""))
    df = pl.DataFrame({
        "oracle_id": [oracle_id] * n, "minute_idx": np.arange(n), "timestamp": t,
        "decision_time": t + NS_MIN, "execution_time": exec_time,
        "target_position": nxt, "current_position": cur, "target_action": action.astype(str),
        "trade_id": lab_tid, "label_start_time": ls, "label_end_time": le,
        "label_dependency_end": np.full(n, h1, np.int64), "is_terminal": is_term, "quality_flags": flags})
    to_dt = [pl.col(c).cast(pl.Datetime("ns", "UTC")) for c in ("timestamp", "decision_time", "label_start_time",
                                                                "label_end_time", "label_dependency_end")]
    return df.with_columns(*to_dt, pl.when(pl.col("execution_time") == np.iinfo(np.int64).min).then(None)
                           .otherwise(pl.col("execution_time")).cast(pl.Datetime("ns", "UTC")).alias("execution_time"))


def trainable_mask(hz: Horizon) -> np.ndarray:
    """Rows whose decision can execute at the next open (the Student is trained and acts only there)."""
    return hz.m.valid & np.r_[hz.exe[1:], False]
