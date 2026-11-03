"""Collect pipeline status from manifests (used by `status` and `report`)."""
from __future__ import annotations

import json
from pathlib import Path

from . import config
from .io import free_gb


def _j(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None


def dir_size_gb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9 if p.exists() else 0.0


def collect() -> dict:
    md = config.manifests_dir()
    st = {"data_root": str(config.DATA_ROOT), "free_gb": round(free_gb(config.DATA_ROOT), 1)}
    run_status = config.logs_dir() / "run_full.status"
    st["run_full"] = run_status.read_text(encoding="utf-8-sig").strip() if run_status.exists() else None
    for s in list(config.TRADE_SOURCES) + ["asset_ctxs"]:
        e = _j(md / f"extract_status_{s}.json")
        if e:
            e.setdefault("bytes_read", e.get("bytes_read_this_run"))
            st[f"extract_{s}"] = {k: e.get(k) for k in ["state", "files_in_range", "files_todo", "done", "bytes_read",
                                                          "last_committed", "mb_per_s", "eta_h", "errors",
                                                          "started_at", "finished_at", "elapsed_s"]}
    st["funding"] = {k: v for k, v in (_j(md / "funding_summary.json") or {}).items() if k != "irregular_intervals"}
    st["candles_check"] = {k: v for k, v in (_j(md / "candles_check.json") or {}).items() if "sample" not in k}
    st["disk_gb"] = {"trades": round(dir_size_gb(config.btc_dir() / "trades"), 2),
                     "ohlcv_1m": round(dir_size_gb(config.ohlcv_dir()), 2),
                     "oracle": round(dir_size_gb(config.btc_dir() / "oracle"), 2),
                     "funding": round(dir_size_gb(config.btc_dir() / "funding_events"), 3)}
    return st
