"""Content-addressed full-development Oracle paths with per-parameter manifests."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import common as C

AMENDMENT_FILE = "oracle_cache_amendment.json"
# Fingerprints of the v4 engine and driver before the storage change.
LEGACY_CODE = {
    "engine": "612e53970a2b7ec2",
    "driver": "ccdf33f0880eff4c7877d928029c3eeef2bc7af7fabb2d502085a63467d009b4",
}


def path_hash(trades) -> str:
    h = hashlib.sha256(b"trilevel-oracle-actions-v1")
    h.update(len(trades).to_bytes(8, "little"))
    for field, dtype in (("entry", "<i8"), ("exit", "<i8"), ("side", "i1"), ("terminal", "u1")):
        h.update(np.ascontiguousarray(trades[field], dtype=dtype).tobytes())
    return h.hexdigest()


def _link(source: Path, destination: Path) -> None:
    from hlhist.io import _atomic

    def link(tmp):
        os.unlink(tmp)
        os.link(source, tmp)

    _atomic(destination, link)


def intern(directory: Path, tag: str, trades, *, preserve_existing: bool = True) -> dict:
    """Publish one object per path and keep byte identities already used by trial artefacts."""
    import polars as pl

    manifest = directory / f"ref_eval_{tag}.json"
    meta = C.jread(manifest)
    if not meta or not meta.get("complete") or meta["terminal_semantics"] != "mtm_v2":
        raise ValueError(f"{manifest}: expected a complete mtm_v2 reference")
    digest = path_hash(trades)
    # Same actions on different grids can produce different equity.
    scope = C.sha_obj({"key": meta["key"], "terminal": meta["terminal_semantics"]})
    files = directory / "paths" / scope / digest
    pairs = [(directory / f"ref_eval_{tag}.parquet", files / "trades.parquet"),
             (directory / f"ref_eval_{tag}_equity.parquet", files / "equity.parquet")]
    keep_original = set()
    for alias, canonical in pairs:
        if canonical.is_file() and not os.path.samefile(alias, canonical):
            if C.sha_file(alias) != C.sha_file(canonical):
                if not pl.read_parquet(alias).equals(pl.read_parquet(canonical)):
                    raise RuntimeError(f"{alias.name}: differs from the shared Oracle path")
                if preserve_existing:
                    keep_original.add(alias)
    for alias, canonical in pairs:
        if not canonical.is_file():
            _link(alias, canonical)
        if alias not in keep_original and not os.path.samefile(alias, canonical):
            _link(canonical, alias)
    obj = {"path_sha256": digest, "trades": C.rel(pairs[0][1]), "equity": C.rel(pairs[1][1])}
    if meta.get("cache_object") != obj:
        C.jwrite(dict(meta, cache_object=obj), manifest)
    return obj


def amendment(old, current):
    """Describe the reviewed storage-only change, or refuse a different frozen plan."""
    if any(old["code"].get(k) != v for k, v in LEGACY_CODE.items()):
        raise ValueError("unrecognised pre-deduplication Oracle cache plan")
    new_code = dict(current["code"])
    new_code.pop("oracle_cache")
    new_code.update(LEGACY_CODE)
    if old != dict(current, code=new_code):
        raise ValueError("frozen plan differs beyond the Oracle cache change")
    return {"kind": "oracle_path_storage_v1", "plan_key": C.sha_obj(old),
            "original_code": LEGACY_CODE, "current_code": {k: current["code"][k] for k in
                                                           (*LEGACY_CODE, "oracle_cache")}}


def compact(cfg):
    import polars as pl
    from ..students.teacher import _trades_of
    from . import next_study as N, run as R

    rd = N.directory(cfg)
    if not (rd / "plan.json").is_file():
        raise RuntimeError("study has no reference cache to compact")
    with C.coordinator_lock(cfg):
        frozen = C.jread(rd / "plan.json")
        ledger = N.load_ledger(cfg, frozen)
        if R.n_evaluated(ledger) != R.authorised(ledger):
            raise RuntimeError("finish the current study budget before compacting saved references")
        try:
            N.require_plan(cfg)
        except RuntimeError:
            change = amendment(frozen, N.plan(cfg, frozen["startup"]))
        else:
            change = None
        if change is not None:
            saved = C.jread(rd / AMENDMENT_FILE)
            if saved is not None and saved != change:
                raise RuntimeError("the saved Oracle cache amendment refers to another code version")
        out = C.shared_dir(cfg, "references")
        references = {}
        for t in ledger["trials"]:
            if t["state"] == R.COMPLETE:
                result = C.jread(rd / "teachers" / t["teacher_id"] / "result.json")
                ref = result["oracle"]["reference"]
                references[ref["tag"]] = ref
        for ref in references.values():
            if C.sha_file(C.ROOT / ref["file"]) != ref["source_sha256"]:
                raise RuntimeError(f"{ref['tag']}: saved trades differ from the trial result")
        groups = {}
        for tag, ref in references.items():
            obj = intern(out, tag, _trades_of(pl.read_parquet(C.ROOT / ref["file"])))
            groups.setdefault(obj["trades"], []).append(tag)
        if change is not None and saved is None:
            C.jwrite(change, rd / AMENDMENT_FILE)
        return {"aliases": len(references), "objects": len(groups),
                "shared": [tags for tags in groups.values() if len(tags) > 1]}


if __name__ == "__main__":
    from .next_study import config

    print(json.dumps(compact(config()), indent=2))
