"""Resumable extraction: S3 hourly file -> lz4 decompress in memory -> BTC filter -> per-hour Parquet.

Each processed source file gets a sidecar JSON manifest next to its Parquet output holding the
source key/size/ETag/VersionId, bytes read, row stats and the output sha256. A file is skipped on
re-run when the sidecar matches the inventory's size+ETag; with --reprocess-changed, mismatching
files are extracted again (atomic replace, so no duplicate rows)."""
from __future__ import annotations

import json
import logging
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa

from . import config, inventory, parsers, s3util
from .io import atomic_write_json, atomic_write_parquet, free_gb, lz4_decompress_all, sha256_file

log = logging.getLogger(__name__)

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


def out_paths(source: str, period_start: pd.Timestamp) -> tuple[Path, Path]:
    d = config.trades_dir(source) / f"date={period_start:%Y-%m-%d}"
    stem = f"{period_start:%H}"
    return d / f"{stem}.parquet", d / f"{stem}.json"


def process_one(source: str, bucket: str, key: str, period_start: str) -> dict:
    t0 = time.time()
    body, meta = s3util.get_bytes(bucket, key)
    t_dl = time.time() - t0
    data, n_frames = lz4_decompress_all(body) if body else (b"", 0)
    rows, stats = parsers.PARSERS[source](data)
    table = pa.Table.from_pylist(rows, schema=TRADE_SCHEMA)
    ps = pd.Timestamp(period_start)
    pq_path, js_path = out_paths(source, ps)
    atomic_write_parquet(table, pq_path)
    side = {"source": source, "bucket": bucket, "key": key, "period_start": period_start,
            "src_size": meta["size"], "src_etag": meta["etag"], "src_version_id": meta["version_id"],
            "src_last_modified": meta["last_modified"], "bytes_read": len(body),
            "bytes_decompressed": len(data), "lz4_frames": n_frames, "rows": table.num_rows, "stats": stats,
            "time_min_ns": min((r["time_ns"] for r in rows), default=None),
            "time_max_ns": max((r["time_ns"] for r in rows), default=None),
            "output": str(pq_path.relative_to(config.DATA_ROOT)), "output_sha256": sha256_file(pq_path),
            "download_s": round(t_dl, 2), "total_s": round(time.time() - t0, 2),
            "parser_version": parsers.PARSER_VERSION, "layout": config.TRADES_LAYOUT,
            "processed_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(side, js_path)  # sidecar last: its presence marks the file committed
    return side


def is_done(source: str, row) -> bool:
    _, js = out_paths(source, row.period_start)
    if not js.exists():
        return False
    try:
        side = json.loads(js.read_text())
    except Exception:
        return False
    return (side.get("key") == row.key and side.get("src_size") == row.size and side.get("src_etag") == row.etag
            and side.get("parser_version") == parsers.PARSER_VERSION)


def has_sidecar(source: str, row) -> bool:
    return out_paths(source, row.period_start)[1].exists()


def run(source: str, start: str | None, end: str | None, workers: int = 4,
        reprocess_changed: bool = False, refresh_inventory: bool = False) -> int:
    if refresh_inventory:
        inventory.run([source])
    inv = inventory.load(source).sort_values("period_start")
    if start:
        inv = inv[inv.period_start >= pd.Timestamp(start, tz="UTC")]
    if end:
        inv = inv[inv.period_start < pd.Timestamp(end, tz="UTC")]
    todo, changed = [], []
    for row in inv.itertuples():
        if is_done(source, row):
            continue
        if has_sidecar(source, row):
            changed.append(row.key)
            if not reprocess_changed:
                continue
        todo.append(row)
    status_path = config.manifests_dir() / f"extract_status_{source}.json"
    total_bytes = int(sum(r.size for r in todo))
    log.info("%s: %d files in range, %d to do (%.2f GB), %d changed-at-source%s",
             source, len(inv), len(todo), total_bytes / 1e9, len(changed),
             "" if reprocess_changed else " (skipped; use --reprocess-changed)")
    status = {"source": source, "range": [start, end], "started_at": datetime.now(timezone.utc).isoformat(),
              "files_in_range": len(inv), "files_todo": len(todo), "bytes_todo": total_bytes,
              "changed_at_source": changed[:100], "done": 0, "bytes_read": 0, "errors": [],
              "state": "RUNNING"}
    atomic_write_json(status, status_path)
    t0 = time.time()
    last_committed = None
    errors: list[str] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        pending, it = set(), iter(todo)
        fatal = None

        def submit_next():
            r = next(it, None)
            if r is None:
                return False
            pending.add(ex.submit(process_one, source, r.bucket, r.key, r.period_start.isoformat()))
            return True

        for _ in range(workers * 2):
            if not submit_next():
                break
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for f in done:
                pending.discard(f)
                try:
                    side = f.result()
                    status["done"] += 1
                    status["bytes_read"] += side["bytes_read"]
                    last_committed = side["period_start"]
                except s3util.S3PermissionError as e:
                    fatal = str(e)
                    errors.append(fatal)
                except Exception as e:  # transient retries exhausted or parse failure
                    errors.append(repr(e)[:500])
                    log.error("file failed: %r", e)
            if fatal or len(errors) > 20:
                log.error("stopping: %s", fatal or "too many errors")
                for f in pending:
                    f.cancel()
                break
            fg = free_gb(config.DATA_ROOT)
            if fg < config.MIN_FREE_GB:
                log.error("free disk %.1f GB below limit %.1f GB; stopping", fg, config.MIN_FREE_GB)
                errors.append(f"disk_low {fg:.1f}GB")
                fatal = "disk_low"
                break
            while len(pending) < workers * 2 and submit_next():
                pass
            if status["done"] % 20 == 0 or not pending:
                el = time.time() - t0
                rate = status["bytes_read"] / max(el, 1e-9)
                eta = (total_bytes - status["bytes_read"]) / rate / 3600 if rate else float("nan")
                status.update(last_committed=last_committed, errors=errors[-50:], elapsed_s=round(el),
                              mb_per_s=round(rate / 1e6, 2), eta_h=round(eta, 2), free_gb=round(fg, 1))
                atomic_write_json(status, status_path)
                log.info("%s: %d/%d files, %.2f GB read, %.1f MB/s, last %s, free %.0f GB, ETA %.1fh, errors %d",
                         source, status["done"], len(todo), status["bytes_read"] / 1e9, rate / 1e6,
                         last_committed, fg, eta, len(errors))
    ok = status["done"] == len(todo) and not errors
    status.update(state="COMPLETE" if ok else ("BLOCKED" if fatal else "PARTIAL"),
                  finished_at=datetime.now(timezone.utc).isoformat(), errors=errors[-50:],
                  last_committed=last_committed, elapsed_s=round(time.time() - t0))
    atomic_write_json(status, status_path)
    log.info("%s finished: state=%s done=%d/%d bytes_read=%.2f GB", source, status["state"],
             status["done"], len(todo), status["bytes_read"] / 1e9)
    return 0 if ok else 1


def load_trades(source: str, t0: pd.Timestamp, t1: pd.Timestamp, pad_hours: int = 1) -> pd.DataFrame:
    """All extracted trades from `source` with time in [t0, t1), reading neighbour hour files too
    because a trade may land in the file of the adjacent hour. Rows tagged with file order."""
    frames = []
    h = (t0 - pd.Timedelta(hours=pad_hours)).floor("h")
    while h < t1 + pd.Timedelta(hours=pad_hours):
        p, _ = out_paths(source, h)
        if p.exists():
            df = pd.read_parquet(p)
            df["file_hour"] = h
            frames.append(df)
        h += pd.Timedelta(hours=1)
    if not frames:
        return pd.DataFrame(columns=[f.name for f in TRADE_SCHEMA] + ["file_hour"])
    df = pd.concat(frames, ignore_index=True)
    lo, hi = t0.value, t1.value
    return parsers.reclassify(df[(df.time_ns >= lo) & (df.time_ns < hi)].reset_index(drop=True))
