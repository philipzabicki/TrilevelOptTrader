"""Trade deduplication of the RL market loaders (rl.data.order_trades, used by load_trades and
execmodel.load_trades_any): rows without a trade id are kept in file order, rows with a real id are deduplicated."""
import numpy as np
import polars as pl
import pytest

pytest.importorskip("hlsim")
from trilevel_v1.rl import data as rldata  # noqa: E402


def _frame(rows):
    cols = ("time_ns", "block_number", "seq", "tid", "px_e8", "sz_e8", "side")
    return pl.DataFrame([dict(zip(cols, r)) for r in rows],
                        schema={"time_ns": pl.Int64, "block_number": pl.Int64, "seq": pl.Int64, "tid": pl.Int64,
                                "px_e8": pl.Int64, "sz_e8": pl.Int64, "side": pl.Utf8})


def test_rows_without_tid_are_kept_in_file_order_and_real_tids_deduplicated():
    # two "files" of node_trades (tid / block empty; seq restarts per file), then node_fills-like rows with ids
    old = [
        (1_000, None, 10, None, 1, 100, "B"),
        (2_000, None, 11, None, 2, 100, "A"),
        (2_000, None, 12, None, 3, 100, "B"),     # same timestamp as the previous row
        (2_000, None, 13, None, 3, 100, "B"),     # identical content, still a separate trade
        (5_000, None, 1, None, 4, 100, "A"),      # second file, seq restarts
        (5_000, None, 2, None, 5, 100, "A"),
    ]
    new = [
        (6_000, 7, 1, 900, 6, 100, "B"),
        (6_000, 7, 2, 901, 7, 100, "A"),
        (6_000, 7, 1, 900, 6, 100, "B"),          # repeated real tid (overlapping source): dropped
        (7_000, 8, 1, 902, 8, 100, "B"),
    ]
    df = rldata.order_trades(_frame(old + new).lazy())
    assert df["px_e8"].to_list() == [1, 2, 3, 3, 4, 5, 6, 7, 8]
    assert df["tid"].null_count() == 6
    assert df["tid"].drop_nulls().to_list() == [900, 901, 902]
    assert (np.diff(df["time_ns"].to_numpy()) >= 0).all()


def test_identified_rows_keep_block_seq_order_inside_a_timestamp():
    # block order differs from time order (node_fills): stable time sort keeps (block, seq) inside a timestamp
    rows = [(3_000, 2, 5, 11, 1, 100, "B"), (3_000, 2, 4, 10, 2, 100, "B"), (1_000, 3, 1, 12, 3, 100, "A")]
    df = rldata.order_trades(_frame(rows).lazy())
    assert df["tid"].to_list() == [12, 10, 11]


def test_old_rule_would_have_collapsed_the_rows_without_tid():
    rows = [(1_000, None, 1, None, 1, 100, "B"), (2_000, None, 2, None, 2, 100, "A"), (3_000, None, 3, None, 3, 100, "A")]
    old = _frame(rows).unique(subset=["tid"], keep="first", maintain_order=True)
    assert old.height == 1
    assert rldata.order_trades(_frame(rows).lazy()).height == 3
