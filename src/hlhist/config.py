"""Paths and constants. Everything data-related lives under DATA_ROOT (git-ignored)."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("HLHIST_DATA", REPO_ROOT / "data" / "hyperliquid"))
COIN = "BTC"  # native BTC perpetual; spot pairs are "@<n>" / "UBTC/USDC" and are excluded

AWS_PROFILE = os.environ.get("HLHIST_AWS_PROFILE", "hyperliquid-agent")
NODE_BUCKET = "hl-mainnet-node-data"
ARCHIVE_BUCKET = "hyperliquid-archive"
INFO_URL = "https://api.hyperliquid.xyz/info"

# Trade sources, in precedence order for building bars (see docs/sources.md).
TRADE_SOURCES = ("node_trades", "node_fills_by_block", "node_fills")

MIN_FREE_GB = float(os.environ.get("HLHIST_MIN_FREE_GB", "20"))


def btc_dir() -> Path:
    return DATA_ROOT / COIN


def manifests_dir() -> Path:
    return DATA_ROOT / "manifests"


def trades_dir(source: str) -> Path:
    return btc_dir() / "trades" / source


def ohlcv_dir() -> Path:
    return btc_dir() / "ohlcv_1m"


def logs_dir() -> Path:
    return REPO_ROOT / "logs"
