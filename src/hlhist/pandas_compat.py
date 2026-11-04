"""The single Polars -> pandas boundary for modules not yet migrated (docs/performance_exceptions.md).

`bars_to_pandas` reproduces the dtypes the pandas implementation of `bars.load_bars` returned
(nullable Int64 for the columns that are null on non-trade minutes, BooleanDtype for order_uncertain,
pandas str for text, datetime64[us, UTC]); checked by tests/test_pandas_compat.py against the legacy
loader's dtypes. Remove a caller from this module once it is migrated; delete the module with the last."""
from __future__ import annotations

import pandas as pd
import polars as pl

from . import bars


def bars_to_pandas(df: pl.DataFrame) -> pd.DataFrame:
    tbl = df.to_arrow(compat_level=pl.CompatLevel.oldest())
    out = {}
    for name in tbl.column_names:
        col = tbl.column(name)
        if name in bars.NULLABLE_INT:
            out[name] = pd.Series(pd.Int64Dtype().__from_arrow__(col), name=name)
        elif name == "order_uncertain":
            out[name] = pd.Series(pd.BooleanDtype().__from_arrow__(col), name=name)
        else:
            out[name] = col.to_pandas()
    return pd.DataFrame(out)


def load_bars_pandas(start: str | None = None, end: str | None = None, root=None) -> pd.DataFrame:
    """Legacy adapter: bars.load_bars(...) as the pandas frame the old loader returned."""
    return bars_to_pandas(bars.load_bars(start, end, root))
