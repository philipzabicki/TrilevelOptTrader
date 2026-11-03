"""BTC rows from s3://hyperliquid-archive/asset_ctxs/YYYYMMDD.csv.lz4 (snapshots of funding,
premium, oracle/mark/mid price, open interest). Used to price historical funding payments and to
study what the old funding records mean; NOT a substitute for trade OHLCV."""
from __future__ import annotations

import csv
import io
import json
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd

from . import config, inventory, s3util
from .io import atomic_write_json, atomic_write_parquet, lz4_decompress_all, sha256_file

log = logging.getLogger(__name__)

NUMERIC = ["funding", "open_interest", "prev_day_px", "day_ntl_vlm", "premium", "oracle_px", "mark_px",
           "mid_px", "impact_bid_px", "impact_ask_px"]


def parse_asset_ctxs(data: bytes, coin: str = "BTC") -> pd.DataFrame:
    text = io.StringIO(data.decode("utf-8"))
    rd = csv.DictReader(text)
    rows = [r for r in rd if r.get("coin") == coin]
    df = pd.DataFrame(rows, columns=rd.fieldnames)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    for c in NUMERIC:
        if c in df:
            df[c + "_str"] = df[c]
            df[c] = pd.to_numeric(df[c].replace("", None), errors="coerce").astype("float64")
    return df


def _paths(day: pd.Timestamp):
    d = config.btc_dir() / "oracle"
    return d / f"asset_ctxs_{day:%Y%m%d}.parquet", d / f"asset_ctxs_{day:%Y%m%d}.json"


def process_one(bucket: str, key: str, period_start: str) -> dict:
    body, meta = s3util.get_bytes(bucket, key)
    df = parse_asset_ctxs(lz4_decompress_all(body)[0])
    pq_path, js_path = _paths(pd.Timestamp(period_start))
    atomic_write_parquet(df, pq_path)
    side = {"key": key, "src_size": meta["size"], "src_etag": meta["etag"], "src_version_id": meta["version_id"],
            "bytes_read": len(body), "rows": len(df), "columns": list(df.columns),
            "time_min": str(df["time"].min()) if len(df) else None,
            "time_max": str(df["time"].max()) if len(df) else None,
            "output_sha256": sha256_file(pq_path), "processed_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(side, js_path)
    return side


def run(workers: int = 4) -> int:
    inv = inventory.load("asset_ctxs").sort_values("period_start")
    todo = []
    for r in inv.itertuples():
        _, js = _paths(r.period_start)
        if js.exists():
            sc = json.loads(js.read_text())
            if sc.get("src_etag") == r.etag and sc.get("src_size") == r.size:
                continue
        todo.append(r)
    log.info("asset_ctxs: %d files, %d to do (%.2f GB)", len(inv), len(todo), sum(r.size for r in todo) / 1e9)
    errors, done, nbytes = [], 0, 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process_one, r.bucket, r.key, r.period_start.isoformat()): r.key for r in todo}
        for f in as_completed(futs):
            try:
                sc = f.result()
                done += 1
                nbytes += sc["bytes_read"]
            except Exception as e:
                errors.append(f"{futs[f]}: {e!r}"[:300])
            if done % 100 == 0:
                log.info("asset_ctxs: %d/%d, %.2f GB", done, len(todo), nbytes / 1e9)
    st = {"files": len(inv), "done_this_run": done, "bytes_read_this_run": nbytes, "errors": errors,
          "state": "COMPLETE" if not errors else "PARTIAL", "finished_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(st, config.manifests_dir() / "extract_status_asset_ctxs.json")
    return 0 if not errors else 1


def load_oracle() -> pd.DataFrame:
    import pyarrow.dataset as ds
    return ds.dataset(config.btc_dir() / "oracle", format="parquet").to_table().to_pandas().sort_values("time")
