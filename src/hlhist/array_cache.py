"""Lossless, atomic NumPy caches; no pickle and no partial file after failed writes."""
from __future__ import annotations

import errno
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

from .io import _atomic


def write_npz(path: Path, arrays: dict, log=print) -> bool:
    """DEFLATE level 6, streaming each array. ENOSPC only skips this disposable cache.

    The caller already holds the computed arrays. Other I/O errors still propagate.
    Existing uncompressed NPZ files remain readable through np.load.
    """
    def writer(tmp):
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6,
                             allowZip64=True) as archive:
            for name, array in arrays.items():
                with archive.open(name + ".npy", "w", force_zip64=True) as member:
                    np.lib.format.write_array(member, np.asanyarray(array), allow_pickle=False)
    try:
        _atomic(Path(path), writer)
    except OSError as exc:
        if exc.errno != errno.ENOSPC:
            raise
        log(f"WARNING: disk full; skipping disposable F0 cache {path}; computed arrays remain in memory")
        return False
    return True


def retire_npz(cache_dir: Path, key: str, log=print) -> None:
    """Retire only the stage that a durable sequence checkpoint has made obsolete."""
    if len(key) != 16 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("invalid F0 cache key")
    path = Path(cache_dir) / f"f0_{key}.npz"
    try:
        path.unlink(missing_ok=True)
    except PermissionError as exc:
        log(f"WARNING: cannot retire disposable cache {path}: {exc}")


def v5_module_hash(raw: str) -> str:
    """Exact, registered storage-only revision keeps the pre-existing study identity.

    Any unregistered engine OR storage-helper edit changes the identity. The witness
    is separate from this module so its own digest is not self-referential.
    """
    helper = hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    witness = json.loads(Path(__file__).with_name("array_cache_compat.json").read_text(encoding="utf-8"))
    if raw == witness["selector_raw"] and helper == witness["storage_sha256"]:
        return witness["compatible_selector"]
    return hashlib.sha256(f"{raw}:{helper}".encode()).hexdigest()[:16]
