"""Stage-3 OHLCV profile: gap handling and denominators on a tiny synthetic grid."""
import numpy as np
import pandas as pd

from hlhist import ohlcv_profile as op


def grid():
    # 0..9 trades, 3 = source gap, 6 = confirmed no-trade minute; prices in whole USD
    ms = pd.date_range("2025-08-01", periods=10, freq="min", tz="UTC")
    close = np.array([100, 101, 101, np.nan, 150, 150, np.nan, 150, 151, 151], dtype=float)
    b = pd.DataFrame({"minute_start": ms, "open": close, "high": close, "low": close, "close": close,
                      "volume_btc": 2.0, "volume_quote": 2.0 * close, "trade_count": 4.0, "status": "trades",
                      "quality": "valid", "gap_kind": None, "source": "node_fills_by_block", "n_liq_book": 0,
                      "n_adl": 0, "n_vault_netting": 0, "n_backstop_transfer": 0, "liq_book_volume_btc_e8": 0})
    b.loc[1, "high"] = 102.0                       # minute 1 not flat
    b.loc[3, ["status", "quality", "gap_kind"]] = ["source_gap", "source_gap", "no_source_data"]
    b.loc[6, ["status", "quality"]] = "no_trades_confirmed"
    for i in (3, 6):
        b.loc[i, ["open", "high", "low", "close", "volume_btc", "volume_quote", "trade_count"]] = np.nan
    for c in ("open", "high", "low", "close"):
        b[c + "_e8"] = b[c] * 1e8
    return op.derive(b)


def test_return_never_crosses_a_gap_or_no_trade_minute():
    b = grid()
    assert np.isnan(b.ret_bps[4]) and np.isnan(b.gap_oc_bps[4])        # 101 -> 150 across the source gap
    assert np.isnan(b.ret_bps[7])                                       # after the confirmed no-trade minute
    assert b.pair_ok.sum() == 5 and np.isclose(b.ret_bps[1], 1e4 * np.log(101 / 100))


def test_source_gap_is_not_zero_volume_but_confirmed_no_trade_is():
    b = grid()
    assert np.isnan(b.volume_btc_obs[3]) and np.isnan(b.trade_count_obs[3])
    assert b.volume_btc_obs[6] == 0 and b.trade_count_obs[6] == 0
    m = op.metrics(b, expected_minutes=10)
    assert m["source_gap_minutes"] == 1 and m["confirmed_no_trade_minutes"] == 1
    assert m["observed_minutes"] == 9 and m["coverage"] == 0.9
    assert m["volume_btc_sum"] == 16.0 and np.isclose(m["vol_btc_min_mean"], 16 / 9)  # the real zero counts in the mean


def test_share_denominators():
    b = grid()
    m = op.metrics(b, expected_minutes=10)
    assert np.isclose(m["share_zero_trades"], 1 / 9)                    # over observed minutes, gap excluded
    assert np.isclose(m["flat_share"], 7 / 8)                           # over trade minutes only
    assert np.isclose(m["close_unchanged_share"], 3 / 5)                # over valid 60 s pairs only
    assert m["range_le1tick_share"] == 1.0 and m["unchanged_close_run_max_pairs"] == 1
