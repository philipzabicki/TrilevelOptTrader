import gzip

from hlhist import tardis


def test_tardis_csv_adapter_builds_separate_bars(tmp_path):
    p = tmp_path / "trades_2025-08-01_BTC.csv.gz"
    rows = ["exchange,symbol,timestamp,local_timestamp,id,side,price,amount",
            "hyperliquid,BTC,1754006400147000,1754006402701337,11,buy,115725,0.0003",
            "hyperliquid,BTC,1754006400536000,1754006403406442,12,sell,115720.5,0.001",
            "hyperliquid,BTC,1754006460000000,1754006461000000,13,buy,115730,0.002"]
    with gzip.open(p, "wt") as f:
        f.write("\n".join(rows) + "\n")
    df = tardis.load_csv(p)
    assert list(df.tid) == [11, 12, 13] and df.event_class.eq("unknown").all()  # feed has no event class
    assert df.time_ns.iloc[0] == 1754006400147000 * 1000 and df.side.tolist() == ["B", "A", "B"]
    b = tardis.bars_from(df)
    assert len(b) == 2 and b.iloc[0].trade_count == 2
    assert b.iloc[0].low_e8 == 11572050000000 and b.iloc[0].volume_btc_e8 == 130_000
