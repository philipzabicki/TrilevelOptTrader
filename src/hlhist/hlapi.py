"""Public Hyperliquid info API with retry/backoff (429, 5xx, timeouts)."""
from __future__ import annotations

import logging
import time

import requests

from . import config

log = logging.getLogger(__name__)
_session = requests.Session()


def info(payload: dict, attempts: int = 8, min_interval: float = 0.25):
    delay = 1.0
    for i in range(attempts):
        try:
            r = _session.post(config.INFO_URL, json=payload, timeout=30)
            if r.status_code == 200:
                time.sleep(min_interval)  # stay well below the documented weight limits
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                err = f"HTTP {r.status_code}"
            else:
                raise RuntimeError(f"info {payload.get('type')} HTTP {r.status_code}: {r.text[:300]}")
        except (requests.Timeout, requests.ConnectionError) as e:
            err = repr(e)
        log.warning("info %s attempt %d: %s; sleeping %.0fs", payload.get("type"), i + 1, err, delay)
        time.sleep(delay)
        delay = min(delay * 2, 60)
    raise RuntimeError(f"info {payload} failed after {attempts} attempts")
