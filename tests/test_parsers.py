import orjson
import pytest

from hlhist import parsers


def fill_line(user, coin, px, sz, side, t_ms, tid, crossed, oid, fee="0.1"):
    return orjson.dumps([user, {"coin": coin, "px": px, "sz": sz, "side": side, "time": t_ms, "tid": tid,
                                "crossed": crossed, "oid": oid, "fee": fee, "hash": "0x0"}])


def test_maker_taker_fills_collapse_to_one_trade_with_volume_once():
    lines = [
        fill_line("0xa", "BTC", "100000.0", "0.5", "B", 1_000, 7, True, 11),
        fill_line("0xb", "BTC", "100000.0", "0.5", "A", 1_000, 7, False, 22),
        fill_line("0xc", "ETH", "3000.0", "1.0", "B", 1_000, 8, True, 33),
    ]
    rows, st = parsers.parse_node_fills(b"\n".join(lines))
    assert len(rows) == 1
    r = rows[0]
    assert r["sz_e8"] == 50_000_000 and r["side"] == "B" and r["oid0"] == 11 and r["oid1"] == 22
    assert st["tid_not_2_rows"] == 0 and st["fill_rows"] == 2


def test_identical_time_price_size_trades_are_not_merged():
    # two genuine trades, same ms/px/sz, different tids -> both kept
    lines = [fill_line("0xa", "BTC", "1.0", "1.0", "B", 5, 1, True, 1), fill_line("0xb", "BTC", "1.0", "1.0", "A", 5, 1, False, 2),
             fill_line("0xa", "BTC", "1.0", "1.0", "B", 5, 2, True, 3), fill_line("0xd", "BTC", "1.0", "1.0", "A", 5, 2, False, 4)]
    rows, _ = parsers.parse_node_fills(b"\n".join(lines))
    assert [r["tid"] for r in rows] == [1, 2]


def test_spot_or_prefixed_coins_are_excluded():
    lines = [fill_line("0xa", "@142", "1.0", "1.0", "B", 5, 1, True, 1),
             fill_line("0xa", "UBTC/USDC", "1.0", "1.0", "B", 5, 2, True, 1)]
    rows, st = parsers.parse_node_fills(b"\n".join(lines))
    assert rows == [] and st["minute_counts"]  # still counted as source activity


def test_node_trades_ns_time_and_order_preserved():
    def line(t, px, oid):
        return orjson.dumps({"coin": "BTC", "side": "A", "time": t, "px": px, "sz": "0.1", "hash": "0x1",
                             "side_info": [{"oid": oid}, {"oid": oid + 1}]})
    data = b"\n".join([line("2025-03-22T12:00:00.035089698", "2", 1), line("2025-03-22T12:00:00.035089698", "1", 5)])
    rows, st = parsers.parse_node_trades(data)
    assert rows[0]["time_ns"] % 1_000_000_000 == 35_089_698
    assert [r["seq"] for r in rows] == [0, 1] and [r["px"] for r in rows] == ["2", "1"]


def test_by_block_counts_empty_blocks_separately_from_fill_activity():
    b1 = orjson.dumps({"block_time": "2025-07-27T10:05:00.1", "block_number": 10, "events": []})
    b2 = orjson.dumps({"block_time": "2025-07-27T10:07:00.1", "block_number": 11, "events": [
        ["0xa", {"coin": "BTC", "px": "1.0", "sz": "2.0", "side": "B", "time": 1, "tid": 9, "crossed": True, "oid": 1}],
        ["0xb", {"coin": "BTC", "px": "1.0", "sz": "2.0", "side": "A", "time": 1, "tid": 9, "crossed": False, "oid": 2}]]})
    rows, st = parsers.parse_node_fills_by_block(b1 + b"\n" + b2)
    assert len(rows) == 1 and rows[0]["block_number"] == 11
    assert len(st["minute_counts"]) == 1 and len(st["block_minute_counts"]) == 2
    assert st["block_number_jumps"] == []


def test_more_than_8_decimals_rejected():
    with pytest.raises(ValueError):
        parsers.to_e8("0.000000001")
