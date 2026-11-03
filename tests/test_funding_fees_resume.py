import json

import lz4.frame
import orjson
import pandas as pd
import pytest

from hlhist import extract, funding, inventory, s3util
from hlhist.fees import AccountState, FeeResolver, UncertainFeeError, rolling_tier_volume


# ---------- funding pagination ----------
def make_api(times, page=3):
    calls = []

    def fetch(start, end):
        calls.append(start)
        sel = [t for t in times if start <= t <= end][:page]
        return [{"coin": "BTC", "time": t, "fundingRate": "0.0000125", "premium": "0"} for t in sel]
    return fetch, calls


def test_pagination_advances_by_one_ms_and_keeps_adjacent_records():
    times = [1000, 1001, 1002, 1003, 5000, 5001, 9000]  # 1ms neighbours across page edges
    fetch, calls = make_api(times)
    out = funding.paginate(fetch, 0, 10_000)
    assert [r["time"] for r in out] == times
    assert calls[:3] == [0, 1003, 5002]


def test_pagination_respects_frozen_end_and_does_not_stop_on_short_page():
    fetch, _ = make_api([1, 2, 3, 4, 100, 20_000], page=2)
    out = funding.paginate(fetch, 0, 10_000)
    assert [r["time"] for r in out] == [1, 2, 3, 4, 100]


def test_funding_interval_change_classified_not_forced_to_grid():
    h = 3_600_000
    t0 = 0
    times = [t0, t0 + 8 * h, t0 + 16 * h, t0 + 17 * h, t0 + 18 * h, t0 + 20 * h + 50]
    g = funding.classify_gaps(pd.Series(times))
    assert list(g.kind) == ["8h", "8h", "1h", "1h", "missing_1h_slots"]


# ---------- fees ----------
def test_fee_versions_and_boundaries():
    fr = FeeResolver()
    assert fr.rate("2024-08-01T00:00Z", "taker").rate == 0.00035
    assert fr.rate("2024-08-01T00:00Z", "maker", AccountState(volume_14d_usd=30e6)).rate == 0.0
    assert fr.rate("2025-06-01T00:00Z", "taker").rate == 0.00045
    assert fr.rate("2025-06-01T00:00Z", "maker", AccountState(volume_14d_usd=6e6)).rate == 0.00012
    assert fr.rate("2023-09-01T00:00Z", "maker").rate == -0.00002
    with pytest.raises(UncertainFeeError):
        fr.rate("2025-05-05T03:30Z", "taker")                    # approximate activation hour
    assert fr.rate("2025-05-05T03:30Z", "taker", on_uncertain="earlier").rate == 0.00035
    assert fr.rate("2025-05-05T03:30Z", "taker", on_uncertain="later").rate == 0.00045
    assert fr.rate("2025-05-05T03:30Z", "taker", on_uncertain="max").rate == 0.00045
    with pytest.raises(UncertainFeeError):
        fr.rate("2023-06-15T00:00Z", "taker")                    # only the month is documented


def test_staking_discount_and_rebate_only_when_requested():
    fr = FeeResolver()
    q = fr.rate("2026-01-01T00:00Z", "taker", AccountState(hype_staked=500_001))
    assert abs(q.rate - 0.00045 * 0.6) < 1e-12
    assert fr.rate("2026-01-01T00:00Z", "maker", AccountState(maker_volume_share_14d=0.02)).rate == -0.00002
    with pytest.raises(UncertainFeeError):
        fr.rate("2026-01-01T00:00Z", "taker", AccountState(referral=True))


def test_tier_volume_uses_previous_completed_days_only():
    idx = pd.date_range("2025-06-01", periods=16, freq="D", tz="UTC")
    v = rolling_tier_volume(pd.Series(1e6, index=idx))
    assert v.iloc[0] == 0 and v.iloc[1] == 1e6 and v.iloc[15] == 14e6


# ---------- resume after interruption ----------
def test_extract_resume_skips_committed_and_reprocesses_changed(data_root, monkeypatch):
    hours = [pd.Timestamp("2025-08-01T00:00Z"), pd.Timestamp("2025-08-01T01:00Z")]
    line = orjson.dumps({"block_time": "2025-08-01T00:00:01.0", "block_number": 1, "events": [
        ["0xa", {"coin": "BTC", "px": "1.0", "sz": "1.0", "side": "B", "time": 1754006401000, "tid": 1, "crossed": True, "oid": 1}],
        ["0xb", {"coin": "BTC", "px": "1.0", "sz": "1.0", "side": "A", "time": 1754006401000, "tid": 1, "crossed": False, "oid": 2}]]})
    body = lz4.frame.compress(line)
    gets = []

    def fake_get(bucket, key, attempts=5):
        gets.append(key)
        return body, {"etag": "e1", "version_id": None, "size": len(body), "last_modified": "x"}
    monkeypatch.setattr(s3util, "get_bytes", fake_get)
    inv = pd.DataFrame({"source": "node_fills_by_block", "bucket": "b", "key": [f"k{i}" for i in range(2)],
                        "size": len(body), "etag": "e1", "last_modified": "x", "period_start": hours})
    monkeypatch.setattr(inventory, "load", lambda name: inv)
    # "interrupted" run: only first hour committed
    extract.process_one("node_fills_by_block", "b", "k0", hours[0].isoformat())
    gets.clear()
    monkeypatch.setattr(extract, "ProcessPoolExecutor", _InlineExecutor)
    assert extract.run("node_fills_by_block", None, None, workers=1) == 0
    assert gets == ["k1"]
    # source object changed: skipped by default, re-extracted with reprocess_changed
    inv.loc[0, "etag"] = "e2"
    gets.clear()
    extract.run("node_fills_by_block", None, None, workers=1)
    assert gets == []
    extract.run("node_fills_by_block", None, None, workers=1, reprocess_changed=True)
    assert gets == ["k0"]
    df = pd.read_parquet(extract.out_paths("node_fills_by_block", hours[0])[0])
    assert len(df) == 1  # replaced atomically, not appended


class _InlineExecutor:
    def __init__(self, max_workers=None):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def submit(self, fn, *args):
        from concurrent.futures import Future
        f = Future()
        try:
            f.set_result(fn(*args))
        except Exception as e:
            f.set_exception(e)
        return f
