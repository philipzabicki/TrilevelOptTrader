import pandas as pd

from hlhist import bars, extract
from conftest import minute_of, trade, write_hour

DAY = pd.Timestamp("2025-08-01", tz="UTC")
NS = 1_000_000_000


def t(s):
    return pd.Timestamp(s, tz="UTC").value


def test_ohlcv_open_close_from_execution_order_and_quote_volume(data_root):
    m = t("2025-08-01T00:00:00")
    rows = [trade(m + 5 * NS, "100.0", "1.0", tid=1, seq=0, block=1),
            trade(m + 5 * NS, "105.0", "2.0", tid=2, seq=1, block=1),   # same ms, later in block
            trade(m + 30 * NS, "90.0", "1.0", tid=3, seq=0, block=2, side="A"),
            trade(m + 59 * NS, "101.0", "0.5", tid=4, seq=0, block=3)]
    write_hour("node_fills_by_block", "2025-08-01T00:00Z", rows, {minute_of("2025-08-01T00:00Z"): 10})
    g, meta = bars.build_day(DAY, None)
    r = g.iloc[0]
    assert (r.open, r.high, r.low, r.close) == (100.0, 105.0, 90.0, 101.0)
    assert r.volume_btc == 4.5 and r.trade_count == 4
    assert abs(r.volume_quote - (100 + 210 + 90 + 50.5)) < 1e-9  # sum(px*sz), not close*volume
    assert r.taker_buy_volume_btc == 3.5
    assert not r.order_uncertain  # block order is authoritative


def test_equal_timestamp_without_block_order_is_flagged(data_root):
    m = t("2025-08-01T00:00:00")
    rows = [trade(m + 1, "100.0", "1.0", tid=1, seq=0), trade(m + 1, "101.0", "1.0", tid=2, seq=1)]
    write_hour("node_fills", "2025-08-01T00:00Z", rows, {minute_of("2025-08-01T00:00Z"): 5})
    g, _ = bars.build_day(DAY, None)
    assert bool(g.iloc[0].order_uncertain)


def test_trade_in_neighbour_hour_file_lands_in_its_minute_and_day_boundary(data_root):
    # file "00" of Aug 2 contains a trade stamped 23:59:59.9 Aug 1 -> belongs to Aug 1 23:59
    late = t("2025-08-01T23:59:59.900")
    write_hour("node_fills_by_block", "2025-08-01T23:00Z", [trade(late - 10 * NS, "1.0", "1.0", tid=1, block=1)],
               {minute_of("2025-08-01T23:59Z"): 3})
    write_hour("node_fills_by_block", "2025-08-02T00:00Z", [trade(late, "2.0", "1.0", tid=2, block=2)],
               {minute_of("2025-08-02T00:00Z"): 3})
    g, _ = bars.build_day(DAY, None)
    last = g[g.minute_start == pd.Timestamp("2025-08-01T23:59Z")].iloc[0]
    assert last.trade_count == 2 and last.close == 2.0
    g2, _ = bars.build_day(DAY + pd.Timedelta(days=1), None)
    assert g2[g2.status == "trades"].empty


def test_duplicate_tid_across_files_counted_once(data_root):
    m = t("2025-08-01T00:59:59")
    r = trade(m, "1.0", "1.0", tid=42, block=1)
    write_hour("node_fills", "2025-08-01T00:00Z", [r], {minute_of("2025-08-01T00:59Z"): 2})
    write_hour("node_fills", "2025-08-01T01:00Z", [r], {minute_of("2025-08-01T01:00Z"): 2})
    g, meta = bars.build_day(DAY, None)
    assert g[g.status == "trades"].trade_count.sum() == 1
    assert meta["sources"]["node_fills"]["duplicates_dropped"] == 1


def test_gap_vs_confirmed_no_trades_vs_blocks_without_fills(data_root):
    mc = {minute_of("2025-08-01T00:00Z") + i: 100 for i in range(0, 5)}   # source active 00:00-00:04
    mc.pop(minute_of("2025-08-01T00:02Z"))                                 # 00:02 has only empty blocks
    rows = [trade(t("2025-08-01T00:00:10"), "1.0", "1.0", tid=1, block=1)]
    write_hour("node_fills_by_block", "2025-08-01T00:00Z", rows, mc,
               block_minute_counts={minute_of("2025-08-01T00:02Z"): 700})
    g, _ = bars.build_day(DAY, None)
    s = g.set_index("minute_start")
    assert s.loc["2025-08-01T00:00Z", "status"] == "trades"
    assert s.loc["2025-08-01T00:01Z", "status"] == "no_trades_confirmed"
    assert s.loc["2025-08-01T00:02Z", "status"] == "source_gap"
    assert s.loc["2025-08-01T00:02Z", "gap_kind"] == "blocks_without_fills"
    assert s.loc["2025-08-01T00:10Z", "gap_kind"] == "no_source_data"
    assert pd.isna(s.loc["2025-08-01T00:01Z", "close"])  # nothing forward-filled in strict bars


def test_before_first_source_and_grid_view_never_fills_before_first_trade(data_root):
    mc = {minute_of("2025-08-01T00:10Z") + i: 50 for i in range(3)}
    write_hour("node_fills_by_block", "2025-08-01T00:00Z",
               [trade(t("2025-08-01T00:11:00"), "5.0", "1.0", tid=1, block=1)], mc)
    g, _ = bars.build_day(DAY, minute_of("2025-08-01T00:10Z"))
    s = g.set_index("minute_start")
    assert s.loc["2025-08-01T00:05Z", "status"] == "before_first_source"
    v = bars.grid_view(g).set_index("minute_start")
    assert pd.isna(v.loc["2025-08-01T00:10Z", "close"])       # confirmed-empty but before first trade
    assert v.loc["2025-08-01T00:12Z", "close"] == 5.0 and v.loc["2025-08-01T00:12Z", "filled"]
    assert pd.isna(v.loc["2025-08-01T00:30Z", "close"])       # gap not filled by default
    assert bars.grid_view(g, fill_gaps=True).set_index("minute_start").loc["2025-08-01T00:30Z", "filled_gap"]


def test_minutes_after_newest_source_data_are_not_gaps(data_root):
    mc = {minute_of("2025-08-01T00:00Z") + i: 10 for i in range(3)}
    write_hour("node_fills_by_block", "2025-08-01T00:00Z", [trade(t("2025-08-01T00:00:01"), "1.0", "1.0", tid=1, block=1)], mc)
    g, _ = bars.build_day(DAY, None, minute_of("2025-08-01T00:02Z"))
    s = g.set_index("minute_start")
    assert s.loc["2025-08-01T00:03Z", "status"] == "after_last_source"
    assert (g.status == "source_gap").sum() == 0
