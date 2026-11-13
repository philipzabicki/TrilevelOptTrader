"""Common read contract of the soft teacher targets (docs/soft_oracle_family_contract.md §8, protocol
soft_oracle_family_v1). Light, independent of any model or feature generator.

    load(soft_teacher_id, label_dependency_end=...)   -> SoftTargets (q float32 (N, 3) FLAT / LONG / SHORT, decision
                                                         rows / minutes, label minutes, support mask, manifest)
    find(source_oracle_id, tau, W, label_dependency_end) -> registry entry, or NotAvailable (never computed here)
    required_artifact(soft_teacher_id, label_dependency_end) -> what a shorter-horizon (fold) artefact must be
    load_source_class_diagnostic(...)                 -> the hard source class, explicit diagnostic path only
    signature(st)                                     -> target id / kind / keys / hashes for downstream keys

Rules: target_kind = soft_position_probabilities only; no int64 / argmax / -1,0,+1 mean / target_delta_log; a missing
soft artefact or another target kind is an error, never a fallback to hard labels or Q. Horizon guard: the label
dependency end is part of the address; the full development export (labels know the prices and events up to
2026-08-01) never stands in for a training ending earlier - such a fold needs its own soft artefact computed on the
source reference of its own prefix. Holdout rows / horizons are refused."""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CONFIG = Path(os.environ.get("TRILEVEL_SOFT_FAMILY_CONFIG", ROOT / "configs" / "soft_oracle_family_v1.json"))
TARGET_KIND = "soft_position_probabilities"
CLASSES = ("FLAT", "LONG", "SHORT")
Q_COLUMNS = ("q_flat", "q_long", "q_short")
SEMANTICS = "tev2"
NS_MIN = 60_000_000_000
ID_RE = re.compile(r"^(?P<src>[A-Za-z0-9_.]+)__tau(?P<tau>[0-9.]+)__W(?P<W>[0-9]+)__(?P<sem>[a-z0-9]+)$")


class SoftTargetError(RuntimeError):
    pass


class UnsupportedTargetKind(SoftTargetError):
    pass


class NotAvailable(SoftTargetError):
    pass


class HorizonError(SoftTargetError):
    pass


class IntegrityError(SoftTargetError):
    pass


# ------------------------------------------------------------------------------------------------ identifiers
def canon_tau(x) -> str:
    """Canonical decimal text of tau (shortest round-trip repr, no exponent): 3e-4 / 0.00030 -> '0.0003'.
    Distinct floats never share a text; equal floats always do."""
    if isinstance(x, bool) or not isinstance(x, (int, float, np.floating, np.integer)):
        raise TypeError(f"tau must be a number, got {type(x).__name__}")
    v = float(x)
    if not (np.isfinite(v) and v > 0):
        raise ValueError(f"tau must be finite and > 0, got {x!r}")
    s = format(Decimal(repr(v)).normalize(), "f")
    return s


def soft_teacher_id(source_oracle_id: str, tau, W: int, semantics: str = SEMANTICS) -> str:
    """'<source>__tau<canonical tau>__W<W>__<semantics>' - addressing / provenance only, never a model input."""
    if isinstance(W, bool) or not isinstance(W, (int, np.integer)) or int(W) < 0:
        raise TypeError("W must be a non-negative integer number of minutes")
    if "__" in source_oracle_id or not re.fullmatch(r"[A-Za-z0-9_.]+", source_oracle_id):
        raise ValueError(f"bad source id {source_oracle_id!r}")
    return f"{source_oracle_id}__tau{canon_tau(tau)}__W{int(W)}__{semantics}"


def parse_id(sid: str) -> dict:
    m = ID_RE.match(sid)
    if not m:
        raise SoftTargetError(f"not a soft teacher id: {sid!r}")
    return {"source_oracle_id": m["src"], "tau": m["tau"], "W": int(m["W"]), "semantics": m["sem"]}


def iso_ns(s: str) -> int:
    return int(np.datetime64(s.replace("Z", ""), "ns").astype(np.int64))


def ns_iso(ns: int) -> str:
    return str(np.datetime64(int(ns), "ns").astype("datetime64[s]")) + "Z"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ registry
def load_config(path: Path | None = None) -> dict:
    return json.loads(Path(path or CONFIG).read_text(encoding="utf-8"))


def family_dir(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    return ROOT / cfg["run"]["root"] / cfg["run"]["family_id"]


def load_registry(path: Path | None = None, cfg: dict | None = None) -> dict:
    p = Path(path) if path else family_dir(cfg) / "registry.json"
    if not p.exists():
        raise NotAvailable(f"soft family registry not found: {p}")
    reg = json.loads(p.read_text(encoding="utf-8"))
    if reg.get("target_kind") != TARGET_KIND:
        raise UnsupportedTargetKind(f"registry target_kind {reg.get('target_kind')!r}")
    return reg


def _norm_end(label_dependency_end) -> str:
    if label_dependency_end is None:
        raise HorizonError("label_dependency_end is required (the horizon is part of the address of a soft target)")
    return ns_iso(iso_ns(str(label_dependency_end)))


def _holdout_start(reg: dict) -> int:
    return iso_ns(reg["periods"]["holdout_start"])


def find_entry(reg: dict, sid: str, label_dependency_end) -> dict:
    end = _norm_end(label_dependency_end)
    if iso_ns(end) > _holdout_start(reg):
        raise HorizonError(f"label dependency end {end} lies inside the holdout (>= {reg['periods']['holdout_start']}):"
                           " refused")
    parse_id(sid)
    same = [e for e in reg["artifacts"] if e["soft_teacher_id"] == sid]
    if not same:
        raise NotAvailable(f"{sid}: not a configuration of family {reg['family_id']}")
    hit = [e for e in same if e["label_dependency_end"] == end]
    if not hit:
        have = sorted({e["label_dependency_end"] for e in same})
        raise NotAvailable(
            f"{sid}: no soft artefact with label_dependency_end {end} (available: {have}). An artefact of the full "
            "development horizon must not be cut and used as targets of a training ending earlier; a fold needs the "
            "same (source, tau, W) on the source reference solved on its own prefix and soft labels computed on that "
            "prefix (see required_artifact). Nothing is computed automatically on read.")
    if len(hit) != 1:
        raise IntegrityError(f"{sid}: {len(hit)} registry entries for {end}")
    return hit[0]


def find(source_oracle_id: str, tau, W: int, label_dependency_end, registry: dict | None = None) -> dict:
    reg = registry or load_registry()
    return find_entry(reg, soft_teacher_id(source_oracle_id, tau, W, reg.get("semantics", SEMANTICS)),
                      label_dependency_end)


def required_artifact(sid: str, label_dependency_end, registry: dict | None = None) -> dict:
    """Specification of the artefact a shorter horizon needs (or the existing entry when present). Not computed."""
    reg = registry or load_registry()
    p = parse_id(sid)
    end = _norm_end(label_dependency_end)
    try:
        e = find_entry(reg, sid, end)
        return {"status": "AVAILABLE", "entry": e}
    except NotAvailable:
        pass
    return {"status": "NOT_AVAILABLE", "soft_teacher_id": sid, "label_dependency_end": end,
            "source_oracle_id": p["source_oracle_id"], "tau": p["tau"], "W": p["W"], "semantics": p["semantics"],
            "source_range": [reg["periods"]["history_start"], end],
            "needs": ["source reference of the same (f, h_min) solved on the prefix [history_start, end) (exact, "
                      "mtm_v2, teacher key of the family), never a cut of a longer path",
                      "joint soft inference (same tau, W, policies, method) on that prefix; own content key with "
                      "source_horizon_end = label_dependency_end = end"],
            "computed_on_read": False}


# ------------------------------------------------------------------------------------------------ load
@dataclass
class SoftTargets:
    soft_teacher_id: str
    target_kind: str
    label_dependency_end: str
    content_key: str
    labels_sha256: str
    q: np.ndarray                 # (N, 3) float32, FLAT / LONG / SHORT
    decision_row: np.ndarray      # int32 rows of the decision grid
    decision_ns: np.ndarray       # int64 start of the decision minute (decision after its close)
    label_minute_ns: np.ndarray   # int64 open of t + 1 (the position the target describes)
    in_support: np.ndarray        # bool, the existing support (rows >= warm-up)
    manifest: dict
    entry: dict
    rows: tuple = field(default=None)

    def support(self):
        """(q, decision_row) restricted to the support rows (float q kept)."""
        m = self.in_support
        return self.q[m], self.decision_row[m]


def _check_files(e: dict, d: Path, names) -> None:
    for nm in names:
        f = e["files"][nm]
        p = d / Path(f["path"]).name
        if not p.exists():
            raise IntegrityError(f"{e['soft_teacher_id']}: missing {p}")
        if sha256_file(p) != f["sha256"]:
            raise IntegrityError(f"{e['soft_teacher_id']}: sha256 of {p.name} differs from the registry")


def entry_dir(e: dict) -> Path:
    return ROOT / e["dir"]


def _manifest(e: dict, verify: bool) -> dict:
    d = entry_dir(e)
    mf = d / "manifest.json"
    if not mf.exists():
        raise IntegrityError(f"{e['soft_teacher_id']}: manifest missing in {d}")
    if verify and sha256_file(mf) != e["manifest_sha256"]:
        raise IntegrityError(f"{e['soft_teacher_id']}: manifest sha256 differs from the registry")
    m = json.loads(mf.read_text(encoding="utf-8"))
    if not m.get("complete"):
        raise IntegrityError(f"{e['soft_teacher_id']}: manifest not complete")
    return m


def load(sid: str, *, label_dependency_end, rows: tuple | None = None, verify: bool = True,
         registry: dict | None = None, target_kind: str = TARGET_KIND) -> SoftTargets:
    """Soft targets of `sid` with exactly the given label dependency end. rows = (a, b): a subset of decision rows
    of THIS artefact (diagnostics / a process using the same full supervision horizon); it does not change the label
    dependency end."""
    if target_kind != TARGET_KIND:
        raise UnsupportedTargetKind(f"target_kind {target_kind!r} is not supported by the soft loader "
                                    f"(only {TARGET_KIND!r}; no conversion to hard / Q)")
    import polars as pl
    reg = registry or load_registry()
    e = find_entry(reg, sid, label_dependency_end)
    if e.get("target_kind") != TARGET_KIND:
        raise UnsupportedTargetKind(f"{sid}: entry target_kind {e.get('target_kind')!r}")
    if e.get("status") != "COMPLETE":
        raise IntegrityError(f"{sid}: entry status {e.get('status')!r}")
    man = _manifest(e, verify)
    d = entry_dir(e)
    if verify:
        _check_files(e, d, ["labels"])
    lab = pl.read_parquet(d / Path(e["files"]["labels"]["path"]).name,
                          columns=["row", "decision_ns", "label_minute_ns", "in_support", *Q_COLUMNS])
    if rows is not None:
        a, b = int(rows[0]), int(rows[1])
        if not (0 <= a <= b <= lab.height):
            raise ValueError(f"rows {rows} outside [0, {lab.height}]")
        lab = lab.slice(a, b - a)
    q = np.ascontiguousarray(np.column_stack([lab[c].to_numpy() for c in Q_COLUMNS]))
    if q.dtype != np.float32:
        raise IntegrityError(f"{sid}: q dtype {q.dtype} (float32 expected)")
    dns = lab["decision_ns"].to_numpy()
    hs = _holdout_start(reg)
    lm = lab["label_minute_ns"].to_numpy()
    if len(lm) and int(lm.max()) >= hs:
        raise HorizonError(f"{sid}: label minutes reach the holdout")
    if len(dns) and not np.array_equal(lm, dns + NS_MIN):
        raise IntegrityError(f"{sid}: label minute != decision minute + 1")
    return SoftTargets(soft_teacher_id=sid, target_kind=TARGET_KIND, label_dependency_end=e["label_dependency_end"],
                       content_key=e["content_key"], labels_sha256=e["files"]["labels"]["sha256"], q=q,
                       decision_row=lab["row"].to_numpy().astype(np.int32), decision_ns=dns, label_minute_ns=lm,
                       in_support=lab["in_support"].to_numpy().astype(bool), manifest=man, entry=e,
                       rows=None if rows is None else (int(rows[0]), int(rows[1])))


def load_event_marginals(sid: str, *, label_dependency_end, verify: bool = True, registry: dict | None = None):
    import polars as pl
    reg = registry or load_registry()
    e = find_entry(reg, sid, label_dependency_end)
    d = entry_dir(e)
    if verify:
        _check_files(e, d, ["event_marginals", "events"])
    em = pl.read_parquet(d / Path(e["files"]["event_marginals"]["path"]).name,
                         columns=["event_id", "delta", "c_row", "domain_status", "rho"])
    ev = pl.read_parquet(d / Path(e["files"]["events"]["path"]).name,
                         columns=["event_id", "kind", "from_side", "to_side", "u_row", "u_ns"])
    return em, ev


def load_source_class_diagnostic(sid: str, *, label_dependency_end, registry: dict | None = None) -> dict:
    """EXPLICIT diagnostic path: the hard class of the source path at the label minute (role source_reference_only).
    Never a training target of the soft direction."""
    import polars as pl
    reg = registry or load_registry()
    e = find_entry(reg, sid, label_dependency_end)
    sr = e["source_reference_only"]
    p = ROOT / sr["path"]
    if sha256_file(p) != sr["sha256"]:
        raise IntegrityError(f"{sid}: source class file sha256 differs")
    df = pl.read_parquet(p, columns=["row", "source_class"])
    return {"role": "source_reference_only", "soft_teacher_id": sid, "source_oracle_id": e["source_oracle_id"],
            "row": df["row"].to_numpy(), "source_class": df["source_class"].to_numpy()}


def signature(st: SoftTargets) -> dict:
    """What must enter the keys of future feature selection, target-dependent preprocessing, experiments and
    trainings (a result fitted to another tau / W / horizon is not a result of this target)."""
    return {"target_kind": st.target_kind, "soft_teacher_id": st.soft_teacher_id,
            "label_dependency_end": st.label_dependency_end, "content_key": st.content_key,
            "labels_sha256": st.labels_sha256, "rows": st.rows}
