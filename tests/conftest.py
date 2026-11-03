import json

import pandas as pd
import pyarrow as pa
import pytest

from hlhist import config, extract
from hlhist.io import atomic_write_json, atomic_write_parquet


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_ROOT", tmp_path / "hl")
    return tmp_path / "hl"


def trade(time_ns, px, sz, side="B", tid=None, oid0=1, oid1=2, seq=0, block=None, cls="ordinary_trade"):
    from hlhist.parsers import V2_DEFAULTS, to_e8
    r = dict(V2_DEFAULTS)
    r.update({"time_ns": time_ns, "px": px, "sz": sz, "px_e8": to_e8(px), "sz_e8": to_e8(sz), "side": side,
              "tid": tid, "oid0": oid0, "oid1": oid1, "hash": None, "block_number": block, "seq": seq,
              "n_fill_rows": 2 if tid is not None else None, "event_class": cls})
    return r


def write_hour(source, hour, rows, minute_counts, block_minute_counts=None):
    """Write an extracted hour file + sidecar as extract.process_one would."""
    hour = pd.Timestamp(hour)
    pq, js = extract.out_paths(source, hour)
    atomic_write_parquet(pa.Table.from_pylist(rows, schema=extract.TRADE_SCHEMA), pq)
    stats = {"minute_counts": {str(k): v for k, v in minute_counts.items()}}
    if block_minute_counts:
        stats["block_minute_counts"] = {str(k): v for k, v in block_minute_counts.items()}
    atomic_write_json({"key": f"{source}/hourly/{hour:%Y%m%d}/{hour.hour}.lz4", "src_size": 1, "src_etag": "e",
                       "output": str(pq), "output_sha256": json.dumps([len(rows), sorted(r["tid"] or 0 for r in rows)]),
                       "stats": stats, "parser_version": "2.0",
                       "time_min_ns": None}, js)


def minute_of(ts) -> int:
    return pd.Timestamp(ts).value // 60_000_000_000
