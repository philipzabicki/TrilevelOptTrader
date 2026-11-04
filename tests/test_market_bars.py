import json
from types import SimpleNamespace

import pandas as pd
import polars as pl
import pytest

from hlhist import bars, config
from conftest import minute_of, trade, write_hour

DAY = pd.Timestamp("2025-08-01", tz="UTC")
NS = 1_000_000_000


def t(s):
    return pd.Timestamp(s, tz="UTC").value


def _minute(cls_rows):
    m = t("2025-08-01T00:00:00")
    rows = [trade(m + (i + 1) * NS, px, sz, tid=i + 1, seq=i, block=i + 1, cls=c) for i, (px, sz, c) in enumerate(cls_rows)]
    write_hour("node_fills_by_block", "2025-08-01T00:00Z", rows, {minute_of("2025-08-01T00:00Z"): 50})
    g, meta = bars.build_day(DAY, None)
    return SimpleNamespace(**g.row(0, named=True)), meta


def test_book_liquidation_stays_backstop_excluded_but_counted(data_root):
    r, meta = _minute([("100.0", "1.0", "ordinary_trade"),
                       ("95.0", "2.0", "liquidation_on_book"),   # real book trade: stays in the bar
                       ("80.0", "0.5", "backstop_transfer"),     # off-book transfer: excluded
                       ("120.0", "0.3", "adl"),
                       ("101.0", "1.0", "ordinary_trade")])
    assert (r.open, r.high, r.low, r.close) == (100.0, 101.0, 95.0, 101.0)
    assert r.volume_btc == 4.0 and r.trade_count == 3
    assert r.n_liq_book == 1 and r.n_offbook == 2 and r.n_backstop_transfer == 1 and r.n_adl == 1
    assert r.offbook_volume_btc_e8 == 80_000_000
    assert r.offbook_changes_ohlc  # v1 bars (all trades) would have had low 80 / high 120
    assert (r.low_nonliq_e8, r.high_nonliq_e8) == (100 * 10**8, 101 * 10**8)  # API-compatible validation OHLC
    assert r.quality == "valid"


def test_unknown_class_is_kept_but_flagged_not_treated_as_ordinary(data_root):
    r, _ = _minute([("100.0", "1.0", "ordinary_trade"), ("90.0", "1.0", "unknown")])
    assert r.low == 90.0 and r.n_unknown_class == 1
    assert r.unknown_changes_ohlc and r.classification_uncertain and r.quality == "classification_uncertain"


def test_unknown_not_changing_ohlc_is_still_valid(data_root):
    r, _ = _minute([("100.0", "1.0", "ordinary_trade"), ("100.0", "1.0", "unknown"), ("100.0", "1.0", "ordinary_trade")])
    assert r.n_unknown_class == 1 and not r.classification_uncertain and r.quality == "valid"


def test_minute_with_only_offbook_events_is_not_a_trade_minute(data_root):
    r, _ = _minute([("80.0", "0.5", "backstop_transfer")])
    assert r.status == "no_trades_confirmed" and r.close is None and r.n_offbook == 1


def test_offbook_only_minute_counts_dropped_when_the_day_has_market_trades(data_root):
    """Inherited pandas behaviour, kept by the Polars port (docs/PERFORMANCE.md): event counts of a minute
    without market trades survive only if the whole source-day has no market trade."""
    m = t("2025-08-01T00:00:00")
    rows = [trade(m + NS, "100.0", "1.0", tid=1, seq=0, block=1),
            trade(m + 61 * NS, "80.0", "0.5", tid=2, seq=0, block=2, cls="backstop_transfer")]
    write_hour("node_fills_by_block", "2025-08-01T00:00Z", rows,
               {minute_of("2025-08-01T00:00Z"): 50, minute_of("2025-08-01T00:01Z"): 50})
    g, meta = bars.build_day(DAY, None)
    assert g["n_offbook"].sum() == 0 and meta["event_counts"]["n_offbook"] == 0


def _two_days(data_root):
    for d in ["2025-08-01", "2025-08-02"]:
        h = f"{d}T00:00Z"
        write_hour("node_fills_by_block", h, [trade(t(f"{d}T00:00:01"), "1.0", "1.0", tid=int(d[-1]), block=1)],
                   {minute_of(h): 5})


def test_build_validate_promote_update_rollback(data_root):
    _two_days(data_root)
    with pytest.raises(bars.VersionError):
        bars.run(None, None)  # tail update refuses before a version is promoted
    bars.run(None, "2025-08-02", build=True)  # interrupted build: only day 1
    with pytest.raises(bars.VersionError):
        bars.promote()  # partial build is never promoted
    assert bars.current_root() == config.ohlcv_v1_dir()
    bars.run(None, None, build=True)  # resume completes the build
    ptr = bars.promote()
    assert ptr["current"] == bars.dataset_version() and ptr["previous"] == "v1_audit:ohlcv_1m"
    df = bars.load_bars()
    assert len(df) == 2 * 1440 and df["minute_start"].is_unique().all()
    # tail update writes into the promoted version with the same definition, no duplicates
    write_hour("node_fills_by_block", "2025-08-02T01:00Z", [trade(t("2025-08-02T01:00:01"), "2.0", "1.0", tid=9, block=2)],
               {minute_of("2025-08-02T01:00Z"): 5})
    bars.run(None, None)
    df = bars.load_bars()
    assert len(df) == 2 * 1440 and df["trade_count"].sum() == 3
    assert bars.validate(bars.current_root())["ok"]
    # a changed bar definition must not be appended to the old version
    cur = bars.read_pointer()
    cur["ohlcv_1m"]["current"] = "market-1_parser1.0"
    (config.datasets_pointer()).write_text(json.dumps(cur))
    with pytest.raises(bars.VersionError):
        bars.run(None, None)
    cur["ohlcv_1m"]["current"] = bars.dataset_version()
    (config.datasets_pointer()).write_text(json.dumps(cur))
    assert bars.rollback()["current"] == "v1_audit:ohlcv_1m"


def test_validate_detects_stale_day_after_input_change(data_root):
    _two_days(data_root)
    bars.run(None, None, build=True)
    write_hour("node_fills_by_block", "2025-08-01T05:00Z", [trade(t("2025-08-01T05:00:01"), "3.0", "1.0", tid=7, block=3)],
               {minute_of("2025-08-01T05:00Z"): 5})
    res = bars.validate(bars.build_dir(bars.dataset_version()))
    assert not res["ok"] and any("stale" in p for p in res["problems"])


def test_empty_input_file_of_lower_precedence_source_does_not_make_day_stale(data_root):
    _two_days(data_root)
    write_hour("node_trades", "2025-08-01T09:00Z", [], {})  # empty source object (0 rows, no minutes)
    bars.run(None, None, build=True)
    res = bars.validate(bars.build_dir(bars.dataset_version()))
    assert res["ok"], res["problems"]
