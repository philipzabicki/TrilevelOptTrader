"""Atomic file writes (write temp in same dir, fsync, rename) and checksums."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def _atomic(path: Path, writer) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_" + path.name)
    os.close(fd)
    try:
        writer(tmp)
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        # A Windows reader can briefly deny rename/delete sharing (including scanners and sync clients).
        # Retry the same fsynced bytes; never rewrite the destination in place or repeat the writer.
        for attempt in range(9):
            try:
                os.replace(tmp, path)
                break
            except OSError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 8:
                    raise
                time.sleep(0.01 * 2**attempt)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def atomic_write_parquet(df, path: Path) -> None:
    """df: pyarrow Table, Polars DataFrame (written with the oldest Arrow compat level: large_string,
    readable by any pyarrow/pandas) or a pandas DataFrame from a legacy module."""
    if isinstance(df, pa.Table):
        table = df
    elif hasattr(df, "to_arrow"):
        import polars as pl
        table = df.to_arrow(compat_level=pl.CompatLevel.oldest())
    else:
        table = pa.Table.from_pandas(df, preserve_index=False)
    # Float dictionaries fall back on large generated columns; byte-stream split
    # compresses their mantissas/exponents separately without changing any bits.
    floats = [f.name for f in table.schema if pa.types.is_floating(f.type)]
    dictionaries = [f.name for f in table.schema if f.name not in floats]
    _atomic(path, lambda t: pq.write_table(table, t, compression="zstd", compression_level=1,
                                          use_byte_stream_split=floats, use_dictionary=dictionaries))


def atomic_write_json(obj, path: Path) -> None:
    def w(t):
        with open(t, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, default=str)
    _atomic(path, w)


def atomic_write_text(text: str, path: Path) -> None:
    def w(t):
        with open(t, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    _atomic(path, w)


def lz4_decompress_all(body: bytes) -> tuple[bytes, int]:
    """Decompress every concatenated LZ4 frame (lz4.frame.decompress returns only the first one).
    Returns (data, n_frames). All sampled S3 objects were single-frame (checked 2026-11-03)."""
    import lz4.frame
    out, frames, rest = [], 0, body
    while rest:
        d = lz4.frame.LZ4FrameDecompressor()
        out.append(d.decompress(rest))
        frames += 1
        rest = d.unused_data
    return b"".join(out), frames


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def free_gb(path: Path) -> float:
    path = Path(path)
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free / 1e9
