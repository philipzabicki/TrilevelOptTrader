"""Meta-study v10 Q75 driver: raises Rung-3 gate to configurable quantile (0.75 upper quartile for Bands 2-3).

Wraps `trilevel_v1.extopt.meta10` without modifying a single byte of `meta10.py`, so Band 1's saved
`plan.json` stays 100% bit-for-bit valid for resume and final checks (same pattern as `meta7`/`meta9`).

Usage:
    python -m trilevel_v1.extopt.meta10_q75 --config configs/meta10_b2.json --plan | --status
    python -m trilevel_v1.extopt.meta10_q75 --config configs/meta10_b2.json --run --start --total 128
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import ladder as L, meta6 as B, meta7 as M7, meta9 as M9, meta10 as M10, meta_ladder as ML

MODULE = "trilevel_v1.extopt.meta10_q75"
VERSION = "meta10_q75-1.0"

_M10_CODE_FILES = M10.code_files
_M10_PLAN = M10.plan


def rung3_quantile() -> float:
    q = float(M10.own()["ladder"].get("rung3_quantile", 0.75))
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"ladder.rung3_quantile must be in [0, 1], got {q!r}")
    return q


def gate_rung3_quantile(mean2: float, earlier: list[dict], quantile: float = 0.75) -> bool:
    """Parameter-free Rung-3 quantile gate (user 2026-12-31: Q75 upper quartile for Bands 2-3):
    advance to 4 seeds iff mean(s1, s2) >= quantile of earlier admissible trials with >= 2 seeds (empty -> pass).
    """
    q = float(quantile)
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"rung3_quantile must be in [0, 1], got {q!r}")
    vals = [float(t["Y"]) for t in earlier if t.get("admissible") and len(t.get("seeds") or {}) >= 2]
    if not vals:
        return True
    return mean2 >= float(np.quantile(vals, q))


def ladder_step_q(trial: dict, trials: list[dict], results: dict, seeds: list[int], rung3_q: float | None = None):
    """Pure-function 1 -> 2 -> 4 seed ladder with Rung-2 median gate and Rung-3 quantile gate."""
    q = rung3_quantile() if rung3_q is None else float(rung3_q)
    s1, s2, s3, s4 = (int(s) for s in seeds)
    r1 = results.get(s1)
    if r1 is None:
        return "run", [s1]
    if not r1["admissible"]:
        return "tell", [s1]
    earlier = L._earlier(trials, trial["number"])
    r2 = results.get(s2)
    if r2 is None:
        if s2 in results:
            return "wait", None
        if earlier is None:
            return "wait", None
        return ("run", [s2]) if L.gate_rung2(r1["value"], earlier) else ("tell", [s1])
    if not r2["admissible"]:
        return "tell", [s1, s2]
    r3, r4 = results.get(s3), results.get(s4)
    if r3 is None and r4 is None and s3 not in results and s4 not in results:
        if earlier is None:
            return "wait", None
        if not gate_rung3_quantile((r1["value"] + r2["value"]) / 2.0, earlier, q):
            return "tell", [s1, s2]
        return "run", [s3, s4]
    if r3 is None or r4 is None:
        todo = [s for s, r in ((s3, r3), (s4, r4)) if r is None and s not in results]
        return ("run", todo) if todo else ("wait", None)
    return "tell", [s1, s2, s3, s4]


def code_files() -> list[Path]:
    seen = set()
    out = []
    for p in _M10_CODE_FILES() + [Path(__file__)]:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            out.append(p)
    return out


def plan(cfg: dict, saved_startup=None, *, allow_undecided: bool = False) -> dict:
    p = _M10_PLAN(cfg, saved_startup, allow_undecided=allow_undecided)
    p["driver_version"] = VERSION
    return p


def configure(config_path: str | Path | None = None) -> None:
    M10.configure(config_path)
    B.MODULE = MODULE
    B.VERSION = VERSION
    M10.ladder_step_v10 = ladder_step_q
    B.code_files = code_files
    M7.code_files = code_files
    ML.code_files = code_files
    M9.code_files = code_files
    B.plan = plan


def main(argv=None) -> int:
    raw = sys.argv[1:] if argv is None else list(argv)
    cfg_path, rest = M10._extract_config_arg(raw)
    configure(cfg_path)
    if rest == ["--plan"]:
        print(json.dumps(plan(M10.config(), allow_undecided=True), indent=1, default=str))
        return 0
    return B.main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
