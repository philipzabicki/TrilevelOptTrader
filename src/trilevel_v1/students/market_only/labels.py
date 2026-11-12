"""Labels and training support of the market-only Student (docs/student_market_only_contract.md §5–§6).

    support   every decision row t in [warm, L - 1] of the calibration grid (t + 1 <= L). Depends on the grid size
              and the warm-up only: no forced KEEP / legality / reachability / remaining K / hold is read.
    label     y_t = class of the reference side after the fill at the open of t + 1 (FLAT 0, LONG 1, SHORT 2).
    weight    1 per minute.

The only teacher input is the reference side series (side after the fills at the open of every row)."""
from __future__ import annotations

import numpy as np

CLASS_SIDE = np.array([0, 1, -1], np.int8)          # class index -> side
CLASS_NAMES = ("FLAT", "LONG", "SHORT")


def side_class(side) -> np.ndarray:
    s = np.asarray(side)
    return np.where(s > 0, 1, np.where(s < 0, 2, 0)).astype(np.int8)


def reference_side(g, trades) -> np.ndarray:
    """Side of a reference path after the fills at the open of every row of grid g (oracle_action_targets)."""
    from ...oracle_action_targets import reference_states
    return reference_states(g, trades)["side"].astype(np.int8)


def support_rows(n_rows: int, L: int, warm: int) -> np.ndarray:
    """Decision rows of the training support: [warm, L - 1] (needs n_rows > L >= warm + 1)."""
    if not (0 <= warm < L < n_rows + 1):
        raise ValueError("support bounds")
    return np.arange(warm, L, dtype=np.int64)


def position_labels(ref_side: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """y_t = class(side[t + 1]) of the decision rows t."""
    rows = np.asarray(rows, np.int64)
    if len(rows) and rows.max() + 1 >= len(ref_side):
        raise ValueError("label row t + 1 outside the reference series")
    return side_class(np.asarray(ref_side)[rows + 1])


def check_label_end(minutes: np.ndarray, rows: np.ndarray, end_ns: int) -> bool:
    """Every label row t + 1 starts before end_ns (the training reference knows no future at / after it)."""
    return bool(len(rows) == 0 or int(minutes[int(np.max(rows)) + 1]) * 60_000_000_000 < int(end_ns))
