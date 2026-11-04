"""Normalized trade layout: per-hour Parquet + sidecar paths and the Parquet schema. Kept free of
heavy imports (no pandas/boto3) so readers like `bars` start fast; `extract` writes this layout."""
from __future__ import annotations

from pathlib import Path

import pyarrow as pa

from . import config

TRADE_SCHEMA = pa.schema([
    ("time_ns", pa.int64()), ("px", pa.string()), ("sz", pa.string()),
    ("px_e8", pa.int64()), ("sz_e8", pa.int64()), ("side", pa.string()), ("tid", pa.int64()),
    ("oid0", pa.int64()), ("oid1", pa.int64()), ("hash", pa.string()), ("block_number", pa.int64()),
    ("seq", pa.int64()), ("n_fill_rows", pa.int64()),
    ("block_time_ns", pa.int64()), ("event_class", pa.string()), ("class_basis", pa.string()),
    ("liq_method", pa.string()), ("liq_mark_px", pa.string()), ("liquidated_side", pa.string()),
    ("dir_taker", pa.string()), ("dir_maker", pa.string()), ("trade_dir_override", pa.string()),
    ("involves_system_addr", pa.bool_()), ("fee_taker", pa.string()), ("fee_maker", pa.string()),
    ("builder_fee_taker", pa.string()), ("builder_fee_maker", pa.string()), ("fee_token", pa.string()),
])


def out_paths(source: str, period_start) -> tuple[Path, Path]:
    d = config.trades_dir(source) / f"date={period_start:%Y-%m-%d}"
    stem = f"{period_start:%H}"
    return d / f"{stem}.parquet", d / f"{stem}.json"
