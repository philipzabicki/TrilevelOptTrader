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


def _fill(user, px, sz, side, tid, crossed, d, liq=None, fee="0.1", bfee=None):
    f = {"coin": "BTC", "px": px, "sz": sz, "side": side, "time": 1_000, "tid": tid, "crossed": crossed,
         "oid": tid * 10 + crossed, "fee": fee, "hash": "0x0", "dir": d, "feeToken": "USDC"}
    if liq:
        f["liquidation"] = {"liquidatedUser": liq[0], "markPx": "100.0", "method": liq[1]}
    if bfee:
        f["builderFee"] = bfee
    return [user, f]


def _block(events, n=1):
    return orjson.dumps({"block_time": "2025-08-01T00:00:01.5", "block_number": n, "events": events})


def test_event_classes_from_fills():
    ev = [_fill("0xa", "100.0", "1.0", "B", 1, True, "Open Long"), _fill("0xb", "100.0", "1.0", "A", 1, False, "Open Short"),
          # on-book market liquidation: both fills carry liquidation.method=market
          _fill("0xc", "99.0", "1.0", "A", 2, True, "Close Long", ("0xc", "market")),
          _fill("0xd", "99.0", "1.0", "B", 2, False, "Open Long", ("0xc", "market")),
          # backstop: position transferred to the liquidator vault
          _fill("0xb0a55f13d22f66e6d495ac98113841b2326e9540",
                "90.0", "0.5", "B", 3, True, "Liquidated Cross Long", ("0xe", "backstop")),
          _fill("0xe", "90.0", "0.5", "A", 3, False, "Liquidated Cross Long", ("0xe", "backstop")),
          _fill("0xf", "95.0", "0.2", "B", 4, True, "Auto-Deleveraging", ("0xv", "backstop")),
          _fill("0xv", "95.0", "0.2", "A", 4, False, "Liquidated Cross Long", ("0xv", "backstop")),
          _fill("0xg", "98.0", "3.0", "B", 5, False, "Net Child Vaults"), _fill("0xh", "98.0", "3.0", "A", 5, True, "Net Child Vaults"),
          _fill("0xi", "97.0", "1.0", "B", 6, True, "Some New Dir"), _fill("0xj", "97.0", "1.0", "A", 6, False, "Open Short")]
    rows, st = parsers.parse_node_fills_by_block(_block(ev))
    cls = {r["tid"]: r["event_class"] for r in rows}
    assert cls == {1: "ordinary_trade", 2: "liquidation_on_book", 3: "backstop_transfer", 4: "adl",
                   5: "vault_netting", 6: "unknown"}
    r2 = next(r for r in rows if r["tid"] == 2)
    assert r2["liquidated_side"] == "taker" and r2["liq_mark_px"] == "100.0"
    r3 = next(r for r in rows if r["tid"] == 3)
    assert r3["involves_system_addr"] and st["backstop_counterparties"] == {"0xb0a55f13d22f66e6d495ac98113841b2326e9540": 1}
    assert all("0x" not in str(v) or k == "hash" for r in rows for k, v in r.items())  # no user addresses stored
    assert rows[0]["block_time_ns"] % 1_000_000_000 == 500_000_000


def test_unknown_liquidation_method_is_not_ordinary():
    ev = [_fill("0xa", "1.0", "1.0", "B", 1, True, "Close Short", ("0xa", "something_new")),
          _fill("0xb", "1.0", "1.0", "A", 1, False, "Close Long", ("0xa", "something_new"))]
    rows, _ = parsers.parse_node_fills_by_block(_block(ev))
    assert rows[0]["event_class"] == "unknown"


def test_node_trades_override_classes_and_system_address():
    def line(tdo, users=("0x1", "0x2")):
        return orjson.dumps({"coin": "BTC", "side": "B", "time": "2025-04-07T14:00:00.1", "px": "1.0", "sz": "1.0",
                             "hash": "0x1", "trade_dir_override": tdo,
                             "side_info": [{"user": users[0], "oid": 1}, {"user": users[1], "oid": 2}]})
    data = b"\n".join([line("Na"), line("LiquidatedMarket"), line("LiquidatedBackstop"),
                       line("Na", ("0xb0a55f13d22f66e6d495ac98113841b2326e9540", "0x2"))])
    rows, st = parsers.parse_node_trades(data)
    assert [r["event_class"] for r in rows] == ["ordinary_trade", "liquidation_on_book", "unknown", "unknown"]
    assert st["raw_marker_counts"]["trade_dir_override=LiquidatedBackstop"] == 1


def test_fee_and_builder_fee_kept_separately():
    ev = [_fill("0xa", "100.0", "1.0", "B", 1, True, "Open Long", fee="0.05", bfee="0.01"),
          _fill("0xb", "100.0", "1.0", "A", 1, False, "Open Short", fee="-0.001")]
    rows, st = parsers.parse_node_fills_by_block(_block(ev))
    r = rows[0]
    assert (r["fee_taker"], r["builder_fee_taker"], r["fee_maker"]) == ("0.05", "0.01", "-0.001")
    assert st["trades_with_builder_fee"] == 1


def test_reclassify_applies_current_rules_without_reparsing():
    import polars as pl
    df = pl.DataFrame({"trade_dir_override": ["Na", "NetChildVaultPositions", None], "involves_system_addr": [False] * 3,
                       "event_class": ["ordinary_trade", "unknown", "liquidation_on_book"],
                       "class_basis": ["trade_dir_override", "trade_dir_override=NetChildVaultPositions", "liquidation.method"]})
    out = parsers.reclassify(df)
    assert out["event_class"].to_list() == ["ordinary_trade", "vault_netting", "liquidation_on_book"]


def test_vectorised_reclassify_equals_scalar_classifier():
    import polars as pl
    vals = ["Na", "LiquidatedMarket", "NetChildVaultPositions", "LiquidatedBackstop", "SomethingNew", ""]
    rows = [(v, s) for v in vals for s in (False, True, None)]
    df = pl.DataFrame({"trade_dir_override": [r[0] for r in rows], "involves_system_addr": [r[1] for r in rows],
                       "event_class": ["x"] * len(rows), "class_basis": ["y"] * len(rows)})
    out = parsers.reclassify(df)
    want = [parsers.classify_node_trade(v, bool(s)) for v, s in rows]
    assert list(zip(out["event_class"], out["class_basis"])) == want
    assert parsers.reclassify(df.clear()).is_empty()
