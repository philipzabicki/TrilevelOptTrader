import pandas as pd
import polars as pl

from hlhist import bars
from hlhist.pandas_compat import bars_to_pandas
from conftest import minute_of, trade, write_hour

# dtypes returned by the pandas implementation of bars.load_bars (commit a1054b1), recorded 2026-11-04
LEGACY = {"minute_start": "datetime64[us, UTC]", "trade_count": "Int64", "open_e8": "Int64", "first_trade_ns": "Int64",
          "order_uncertain": "boolean", "classification_uncertain": "bool", "n_offbook": "int64", "open": "float64",
          "status": "str", "gap_kind": "str"}


def test_adapter_reproduces_legacy_dtypes_and_values(data_root):
    t = pd.Timestamp("2025-08-01T00:00:01", tz="UTC").value
    write_hour("node_fills_by_block", "2025-08-01T00:00Z", [trade(t, "100.0", "1.0", tid=1, block=1)],
               {minute_of("2025-08-01T00:00Z"): 5})
    g, _ = bars.build_day(pd.Timestamp("2025-08-01", tz="UTC"), None)
    p = bars_to_pandas(g.cast(bars.BAR_SCHEMA))
    assert {c: str(p[c].dtype) for c in LEGACY} == LEGACY
    assert p.loc[0, "first_trade_ns"] == t and pd.isna(p.loc[1, "first_trade_ns"])   # exact ns, null not NaN-float
    assert p.loc[0, "trade_count"] == 1 and p["trade_count"].isna().sum() == 1439


def test_dedup_keeps_first_row_per_key_with_nulls_equal():
    df = pl.DataFrame({"time_ns": [1, 1, 2, 1], "oid0": [None, None, 3, None], "oid1": [5, 5, 6, 5],
                       "px": ["1.0", "1.0", "2", "1.00"], "sz": ["1"] * 4, "side": ["B"] * 4, "seq": [0, 1, 2, 3]})
    out, n = bars.dedup(df, "node_trades")
    assert out["seq"].to_list() == [0, 2, 3] and n == 1     # px string is part of the key ("1.00" != "1.0")
    assert out.equals(df.unique(subset=bars.DEDUP_KEYS["node_trades"], keep="first", maintain_order=True))
