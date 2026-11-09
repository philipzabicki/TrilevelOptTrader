"""Save / load of the complete state of any generator (contract §2, §5).

A generator (featgen.indicators.Indicator, profiles.VolumeProfile / ReactionProfile) holds its whole continuation
state in numpy arrays (stage states of the MA kernels, previous candle values, deques, profiles, scales). The state
file is an npz with every array under a stable attribute path plus a JSON header (family, canonical parameters,
semantics, key, accumulation anchor, candles processed, last minute). Loading builds a fresh generator from the
header and overwrites its arrays (names, shapes and dtypes must match exactly), so a loaded generator continues
bit-identically to an uninterrupted one (tests/test_featgen_state.py).

The anchor is part of the definition for generators with long memory (VP / RP `all`, slow recursions): a state is
valid only for the anchor it was built from; a live process keeps updating the saved state, never restarts cold.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from . import registry

STATE_FORMAT = "featgen-state-1"


def _arrays(gen) -> dict[str, np.ndarray]:
    """Every state array of a generator under a stable path (attribute names sorted, Stage -> its .st)."""
    out = {}
    for name in sorted(vars(gen) if hasattr(gen, "__dict__") else []):
        v = getattr(gen, name)
        if isinstance(v, np.ndarray):
            out[name] = v
        elif v is not None and hasattr(v, "st") and isinstance(getattr(v, "st"), np.ndarray):
            out[f"{name}.st"] = v.st
    return out


def save(gen, family: str, params: dict, path: Path, meta: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = _arrays(gen)
    head = {"format": STATE_FORMAT, "canonical": registry.canonical(family, params), "key": registry.key(family, params),
            "arrays": {k: [list(a.shape), str(a.dtype)] for k, a in arr.items()}, **(meta or {})}
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, __header__=np.frombuffer(json.dumps(head, sort_keys=True).encode(), dtype=np.uint8),
             **{k.replace(".", "__"): a for k, a in arr.items()})
    os.replace(tmp, path)
    return path


def load(path: Path, family: str | None = None, params: dict | None = None):
    """Returns (generator, header). If family / params are given they must match the stored canonical spec."""
    with np.load(Path(path)) as z:
        head = json.loads(bytes(z["__header__"]).decode())
        if head.get("format") != STATE_FORMAT:
            raise ValueError(f"unknown state format {head.get('format')!r}")
        can = head["canonical"]
        if family is not None and can != registry.canonical(family, params):
            raise ValueError("state file belongs to another generator spec / semantics version")
        if can["semantics"] != registry.SEMANTICS[can["family"]]:
            raise ValueError(f"state semantics {can['semantics']} != current {registry.SEMANTICS[can['family']]}")
        gen = registry.make(can["family"], can["params"])
        cur = _arrays(gen)
        if sorted(cur) != sorted(head["arrays"]):
            raise ValueError("state arrays do not match the generator layout")
        for k, a in cur.items():
            s = z[k.replace(".", "__")]
            if s.shape != a.shape or s.dtype != a.dtype:
                raise ValueError(f"state array {k}: {s.shape}/{s.dtype} != {a.shape}/{a.dtype}")
            a[...] = s
    return gen, head


def nbytes(gen) -> int:
    return int(sum(a.nbytes for a in _arrays(gen).values()))
