"""Plain v5 feature selection of one outer fold of one trial (docs/oracle_external_opt_contract.md §5).

Unchanged v5 engine (featgen.select5.Sequence / metric5.Stage / gbdt5): soft cross-entropy on the fold's soft targets,
five inner chronological folds on six blocks, three validation shifts inside the score, EMPTY_ADD = 0, an own TPE
study per generator on the current BASE+, two passes in the order of the v5 config, 64 valid configurations per study.
What this module supplies instead of the full-development teacher of the historical pilot:

  * data      repaired BASE25 (base-2.1-mc, repair seed of the config) and the repaired OHLCV for the generators;
  * teacher   the soft targets of THIS outer fold (future ends at the fold's train end);
  * calendar  six blocks INSIDE the outer training support [warm-up end, terminal minute of the training path);
              no boundary of the historical development calendar is copied;
  * sample    the checked sampled path: up to 8192 train / 2048 validation rows per inner fold (featgen.mcmp
              .make_folds), the same rows for every candidate of a study.

Generators are causal from the fixed start of the history, so their columns on rows before the outer train end do
not depend on later minutes; only such rows are fitted or scored here."""
from __future__ import annotations

import copy
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import common as C

MODE = "extopt_fold_teacher_cv_v1_1"
VERSION = "xo-features-1.1"


class MemoryFeatureStore:
    """Generate accepted blocks for Sequence, which retains them in its current BASE+."""

    @staticmethod
    def get(family, params, cols):
        from ..featgen import gen3
        return gen3.make(family, params).run(cols)


class ExtDev:
    """Repaired development inputs shared by every teacher of a process (the fields select5.Sequence reads)."""

    def __init__(self, cfg: dict):
        from .. import base25mc
        seed = int(cfg["features"]["base"]["repair_seed"])
        self.repair_seed = seed
        self.ohlcv = base25mc.load_ohlcv_mc(seed)
        self.base_names, self.base_x, self.bmeta = base25mc.load(seed)
        if self.bmeta["schema_version"] != cfg["features"]["base"]["schema_version"]:
            raise RuntimeError("BASE25 schema of the store differs from the config")
        if not np.array_equal(self.bmeta["minute_start_ns"], self.ohlcv["minute_start_ns"]):
            raise RuntimeError("BASE25-mc grid != repaired OHLCV grid")
        self.n = int(self.base_x.shape[0])
        self.cols = {k: self.ohlcv[k] for k in ("open", "high", "low", "close", "volume")}
        self.available = np.asarray(self.bmeta["features_available"], bool)
        import polars as pl
        at = pl.read_parquet(base25mc.out_dir(seed) / "base25.parquet", columns=["row_available_at"])["row_available_at"]
        if at.null_count():
            raise RuntimeError("feature availability timestamps contain nulls")
        self.available_at = at.dt.epoch("ns").to_numpy()
        for a in list(self.cols.values()) + [self.base_x]:
            a.setflags(write=False)
        self.data_key = C.sha_obj({"repair_view": self.ohlcv["repair_view_key"], "base": self.bmeta["base_key"],
                                   "rows": self.n, "v": VERSION})

    def prefix(self, rows: int, end_ns: int):
        """Input available at a declared training/evaluation end; no later row enters v5 or its RNG fingerprints.
        A repaired tail whose right anchor is after the cutoff is unknown, including for fingerprinting."""
        if not 0 < int(rows) <= self.n:
            raise ValueError("prefix rows outside the input range")
        e = object.__new__(ExtDev)
        e.repair_seed, e.base_names = self.repair_seed, self.base_names
        e.n, e.end_ns = int(rows), int(end_ns)
        e.available = self.available[:rows]
        e.available_at = self.available_at[:rows]
        e.unknown_at_end = e.available_at > int(end_ns)
        e.base_x = self.base_x[:rows]
        e.ohlcv = {k: v[:rows] if isinstance(v, np.ndarray) and len(v) == self.n else v
                   for k, v in self.ohlcv.items()}
        e.cols = {k: v[:rows] for k, v in self.cols.items()}
        if e.unknown_at_end.any():
            e.base_x = e.base_x.copy()
            e.base_x[e.unknown_at_end] = np.nan
            e.cols = {k: v.copy() for k, v in e.cols.items()}
            for v in e.cols.values():
                v[e.unknown_at_end] = np.nan
        for a in [e.base_x, *e.cols.values()]:
            a.setflags(write=False)
        e.data_key = C.sha_obj({"source": self.data_key, "rows": e.n, "end_ns": e.end_ns,
                               "unknown": C.sha_obj(np.flatnonzero(e.unknown_at_end).tolist()), "v": VERSION})
        return e


def v5_config(cfg: dict) -> dict:
    """The v5 config with the sections this run replaces (mode / teacher / base / cv / output / flow budget)."""
    c5 = copy.deepcopy(json.loads((C.ROOT / cfg["features"]["v5_config"]).read_text(encoding="utf-8")))
    f = cfg["features"]
    c5["mode"] = f.get("mode", MODE)
    c5["teacher"] = f.get("teacher") or {
        "kind": "soft_position_probabilities", "source": "extopt fold labels (teacher.fold_labels)",
        "label_dependency_end": "train end of the outer fold"}
    c5["base"] = dict(f["base"])
    c5["cv"] = dict(f["inner_cv"])
    c5["flow"] = dict(c5["flow"], n_generations=int(f["n_generations"]), budget_extopt=f["budget_per_study"])
    c5["output"] = {"features": C.rel(C.shared_dir(cfg, "feature_store")), "cache": None}
    for k in ("pilot", "sensitivity", "family"):
        c5.pop(k, None)
    return c5


def inner_edges(warm: int, L: int, blocks: int) -> np.ndarray:
    """blocks + 1 edges of the outer training support [warm, L): equal blocks, the remainder lengthens the first."""
    n = int(L) - int(warm)
    if n < blocks * 2:
        raise ValueError("training support too short for the inner calendar")
    b, r = divmod(n, int(blocks))
    e = [int(warm), int(warm) + b + r]
    for _ in range(int(blocks) - 1):
        e.append(e[-1] + b)
    if e[-1] != int(L):
        raise AssertionError("inner edges")
    return np.asarray(e, np.int64)


def fold_teacher(cfg: dict, dev: ExtDev, tid: str, k: int, q32: np.ndarray, warm: int, label_key: str,
                 *, edges=None):
    """metric5.Teacher of one outer fold: q on rows [0, L) of the grid (NaN elsewhere), the fixed mask and the inner
    sampled folds. The sample material names the outer fold only (identical rows for every teacher of that fold)."""
    from ..featgen import mcmp, metric5
    ic = cfg["features"]["inner_cv"]
    L = int(q32.shape[0])
    n = dev.n
    q = np.full((n, 3), np.nan)
    q[:L] = q32.astype(np.float64)                         # exact float32 -> float64, never renormalised
    sup = np.zeros(n, bool)
    sup[int(warm):L] = True
    fin = np.all(np.isfinite(q), axis=1)
    if np.any(sup & ~fin):
        raise RuntimeError("non-finite q inside the support (input error)")
    mask = sup & dev.ohlcv["valid"] & fin
    if np.any(mask & ~dev.available):
        raise RuntimeError("an observed row not yet available would enter v5 fitting")
    if edges is None:
        edges = inner_edges(warm, L, int(ic["blocks"]))
    else:
        edges = np.asarray(edges, dtype=np.int64)
        if len(edges) != ic["folds"] + 2 or edges[0] != warm or edges[-1] != L or np.any(np.diff(edges) <= 0):
            raise ValueError("v5 calendar must cover the supervised prefix with strictly increasing edges")
    sampling = ic["sample"]
    width = sampling.get("sequence_minutes")
    if "sequence_minutes" in sampling and width is None:
        raise ValueError("specify the length of the sampled v5 sequences")
    sf = mcmp.make_folds(mask, edges, int(sampling["train"]), int(sampling["val"]), int(sampling["seed"]),
                         f"extopt_outer_fold{int(k)}", sequence_minutes=width)
    if len(sf) != int(ic["folds"]):
        raise RuntimeError("inner fold count")
    for f in sf:
        if not (f["train"].max() < f["a"] <= f["val"].min() and f["val"].max() < f["b"] <= L):
            raise RuntimeError("inner fold rows outside their blocks / the outer training")
    t = metric5.Teacher.__new__(metric5.Teacher)
    t.sid, t.st, t.q, t.mask, t.edges = tid, None, q, mask, edges
    t.folds = [{"fold": f["fold"], "train": f["train"], "val_block": (f["a"], f["b"]), "val": f["val"]} for f in sf]
    t.mask_hash = metric5.col_hash(mask.astype(np.float64))
    sample = C.sha_obj([[metric5.col_hash(f["train"].astype(np.float64)),
                         metric5.col_hash(f["val"].astype(np.float64))] for f in sf])
    t.signature = {"soft_teacher_id": tid, "labels_key": label_key, "mask_hash": t.mask_hash,
                   "mode": cfg["features"].get("mode", MODE),
                   "outer_fold": int(k), "fold_edges": [int(x) for x in edges], "sample": sample,
                   "outer_train_end_row": L + 1}
    t.inner = [{"fold": f["fold"], "block": [int(f["a"]), int(f["b"])], "train_rows": int(len(f["train"])),
                "val_rows": int(len(f["val"])), "train_allowed": f["train_allowed"],
                "val_allowed": f["val_allowed"], "last_train_row": int(f["train"].max()),
                "first_val_row": int(f["val"].min()), "last_val_row": int(f["val"].max())} for f in sf]
    if width is not None:
        for f in t.inner:
            f.update(sequence_minutes=width, train_sequences=f["train_rows"] // width,
                     val_sequences=f["val_rows"] // width)
    return t


def feat_dir(cfg: dict, tid: str, k: int) -> Path:
    return C.fold_dir(cfg, tid, k) / "features"


def load_selected(cfg: dict, tid: str, k: int) -> dict | None:
    s = C.jread(feat_dir(cfg, tid, k) / "selected_features.json")
    return s if s and s.get("complete") else None


def run_fold(cfg: dict, dev: ExtDev, tid: str, fold: dict, lab: dict, warm: int, workers: int, log=C.log,
             *, edges=None, generator_cfg=None) -> dict:
    """The whole two-pass selection of one outer fold (resumable: study and sequence checkpoints of select5)."""
    from ..featgen import mcmp, metric5, select5
    k = int(fold["fold"])
    L = int(lab["q"].shape[0])
    dev = dev.prefix(L, int(fold["train"][1]))
    old = load_selected(cfg, tid, k)
    c5 = v5_config(cfg)
    identity = {"v": VERSION, "labels": lab["manifest"]["key"], "data": dev.data_key, "cfg5": c5,
                "v5_modules": select5.module_hash()}
    if "sequence_minutes" in cfg["features"]["inner_cv"]["sample"]:
        identity["feature_sampling"] = C.sha_file(Path(mcmp.__file__))
    if edges is not None:
        identity["edges"] = list(map(int, edges))
    if generator_cfg is not None:
        identity["generator_cfg"] = C.sha_obj(generator_cfg)
    unit_key = C.sha_obj(identity)
    if old is not None:
        if old["unit_key"] != unit_key:
            raise RuntimeError(f"{tid} fold {k}: finished selection of another key: refusing to mix")
        return old
    out = feat_dir(cfg, tid, k)
    c5["output"]["cache"] = C.rel(out / "f0cache")
    peak = C.Peak()
    t0 = time.perf_counter()
    teacher = fold_teacher(cfg, dev, tid, k, lab["q"], warm, lab["manifest"]["key"], edges=edges)
    te_row = int(lab["manifest"]["period"]["rows"][1])
    if not (L <= te_row - 1 and max(f["val"].max() for f in teacher.folds) < te_row):
        raise RuntimeError("an inner row reaches the outer validation block")
    budget = cfg["features"]["budget_per_study"]
    seq = select5.Sequence(tid, dev, c5, out, workers=int(workers), budget=budget,
                           n_generations=int(cfg["features"]["n_generations"]), log=log, teacher=teacher,
                           generator_cfg=generator_cfg)
    persist = cfg["features"].get("persist_selected_columns", True)
    if not persist:
        # Preserve c5 and v5 identities so a selection checkpoint can be resumed with the same proposals.
        seq.store = MemoryFeatureStore()
    r = seq.run()
    seq_s = time.perf_counter() - t0
    if r["status"] != "COMPLETE":
        raise RuntimeError(f"{tid} fold {k}: sequence {r['status']}")
    base_plus = seq.base_plus(r["accepted"])
    names, x_hashes = base_plus.names, base_plus.hashes
    acc = r["accepted"]
    if persist:
        acc = []
        for a in r["accepted"]:
            p = seq.store.path(a["family"], a["params"])
            acc.append(dict(a, store_file=C.rel(p), store_sha256=C.sha_file(p)))
    gen_s = ev_s = 0.0
    n_ev = n_fail = 0
    walls = {}
    for s in r["steps"]:
        rec = json.loads((out / "studies" / f"{s['step']}.json").read_text())
        walls[s["step"]] = rec["wall_s"]
        for e in rec["evals"].values():
            if e.get("score") is None:
                n_fail += 1
                continue
            n_ev += 1
            gen_s += float(e.get("gen_s", 0.0))
            ev_s += float(sum(e.get("fold_seconds", [])))
    prep_s = float(sum(s["stage_timing"].get("prepare_s", 0.0) for s in r["steps"]))
    sel = {"t": C.now(), "kind": "extopt_selected_features", "version": VERSION, "unit_key": unit_key,
           "teacher_id": tid, "fold": k, "train_utc": fold["train_utc"], "labels_key": lab["manifest"]["key"],
           "teacher_signature": teacher.signature, "inner_folds": teacher.inner, "mode": c5["mode"],
           "metric": metric5.METRIC5_VERSION, "base": cfg["features"]["base"], "data_key": dev.data_key,
           "generation_rows": dev.n, "fingerprint_scope": "outer_training_prefix_only",
           "unavailable_at_train_end_rows": np.flatnonzero(dev.unknown_at_end).tolist(),
           "generations": int(cfg["features"]["n_generations"]), "budget_per_study": budget,
           "accepted": acc,
           "steps": [{kk: s[kk] for kk in ("step", "generation", "generator", "study_key", "decision", "best_score",
                                           "n_valid", "duplicates", "rejected", "failed", "base_plus_hash_before",
                                           "x_columns_before", "columns_added", "study_wall_s")} for s in r["steps"]],
           "final_columns": names, "final_base_plus_hash": metric5.sha([names, x_hashes]), "n_columns": len(names),
           "n_studies": len(r["steps"]), "valid_evaluations": n_ev, "failed_evaluations": n_fail,
           "v5_module_hash": select5.module_hash(),
           "timing": {"sequence_wall_s": seq_s, "study_wall_s": float(sum(walls.values())),
                      "generation_cpu_s_sum": gen_s, "evaluation_cpu_s_sum": ev_s, "stage_prepare_s_sum": prep_s,
                      "note": "generation / evaluation are sums of per-task seconds over the worker threads (not "
                              "wall clock); sequence_wall_s is the wall clock of the whole selection"},
           "workers": int(workers), "peak_rss_gib": peak.gib(), "complete": True}
    C.jwrite(sel, out / "selected_features.json")
    log(f"{tid} fold {k}: selection complete, {len(names)} columns ({len(acc)} accepted configurations), "
        f"{seq_s:.0f}s wall")
    return sel


def extension_input(cfg: dict, n_rows: int, market_data: ExtDev | None = None) -> ExtDev:
    """Generator input on rows [0, n_rows) as available at the end of the last of these minutes."""
    original = market_data if market_data is not None else ExtDev(cfg)
    end = int(original.ohlcv["minute_start_ns"][n_rows - 1]) + C.NS_MIN
    return original.prefix(n_rows, end)


def extend_accepted(extended: ExtDev, a: dict, prefix: np.ndarray, unavailable_rows) -> np.ndarray:
    """Columns of one accepted configuration on all rows of `extended`, generated causally from row 0 in memory.
    The rows known at the selection cutoff must equal the stored training prefix exactly."""
    from ..featgen import gen3
    z = np.asarray(gen3.make(a["family"], a["params"]).run(extended.cols), np.float64)
    if z.shape != (extended.n, len(a["columns"])) or prefix.shape[1] != z.shape[1]:
        raise RuntimeError("extended columns do not match the selection")
    known = np.ones(prefix.shape[0], bool)
    known[np.asarray(unavailable_rows, np.int64)] = False
    for j in range(z.shape[1]):
        if not np.array_equal(z[:prefix.shape[0], j][known], prefix[:, j][known], equal_nan=True):
            raise RuntimeError("causal extension changed a feature known at the training cutoff")
    return z


def values_sha256(z: np.ndarray) -> str:
    h = hashlib.sha256(b"float64-c-order")
    h.update(np.asarray(z.shape, "<i8").tobytes())
    h.update(np.ascontiguousarray(z, dtype="<f8").tobytes())
    return h.hexdigest()


def memory_blocks(sel: dict, market_data: ExtDev, n_rows: int):
    """Yield the selected blocks and verify their training columns against the saved BASE+ fingerprint."""
    from ..featgen import gen3, metric5

    if not 0 < n_rows <= market_data.n:
        raise ValueError("requested feature rows outside the development data")
    end = int(datetime.fromisoformat(sel["train_utc"][1]).timestamp()) * 10**9
    training = market_data.prefix(sel["generation_rows"], end)
    unavailable = sel["unavailable_at_train_end_rows"]
    if training.data_key != sel["data_key"] or np.flatnonzero(training.unknown_at_end).tolist() != unavailable:
        raise RuntimeError("market prefix differs from the selection")
    extended = None
    if n_rows > training.n:
        evaluation_end = int(market_data.ohlcv["minute_start_ns"][n_rows - 1]) + C.NS_MIN
        extended = market_data.prefix(n_rows, evaluation_end)

    names = list(training.base_names)
    hashes = [metric5.col_hash(column) for column in training.base_x.T]
    for a in sel["accepted"]:
        family, params, columns = a["family"], a["params"], a["columns"]
        if gen3.column_names(family, params) != columns:
            raise RuntimeError(f"{family}: generator columns differ from the selection")
        if extended is not None and not unavailable:
            z = MemoryFeatureStore.get(family, params, extended.cols)
            prefix = z[:training.n]
        else:
            prefix = MemoryFeatureStore.get(family, params, training.cols)
            z = prefix[:n_rows] if extended is None else extend_accepted(extended, a, prefix, unavailable)
        if prefix.shape != (training.n, len(columns)) or z.shape != (n_rows, len(columns)):
            raise RuntimeError(f"{family}: generated shape differs from the selection")
        names.extend(columns)
        hashes.extend(metric5.col_hash(column) for column in prefix.T)
        yield a, z, {"evaluation_values_sha256": values_sha256(z), "rows": n_rows,
                     "known_training_prefix_equal": True}
    if names != sel["final_columns"] or metric5.sha([names, hashes]) != sel["final_base_plus_hash"]:
        raise RuntimeError("regenerated BASE+ differs from the saved selection")


def assemble(cfg: dict, sel: dict, base_names: list, base_x: np.ndarray, n_rows: int,
             return_sources: bool = False, *, market_data: ExtDev | None = None):
    """Assemble repaired BASE25 and selected generator columns on rows [0, n_rows)."""
    if not cfg["features"].get("persist_selected_columns", True):
        market_data = market_data if market_data is not None else ExtDev(cfg)
        if base_names != market_data.base_names or (
            base_x is not market_data.base_x
            and not np.array_equal(base_x[:n_rows], market_data.base_x[:n_rows], equal_nan=True)
        ):
            raise RuntimeError("BASE25 differs from the feature input")
        parts, sources = [np.asarray(base_x[:n_rows], np.float64)], []
        for _, z, source in memory_blocks(sel, market_data, n_rows):
            parts.append(z)
            sources.append(source)
        result = (np.ascontiguousarray(np.column_stack(parts)), list(sel["final_columns"]))
        return (*result, sources) if return_sources else result

    import polars as pl
    parts, names = [np.asarray(base_x[:n_rows], np.float64)], list(base_names)
    extended = None
    sources = []
    for a in sel["accepted"]:
        p = C.ROOT / a["store_file"]
        if C.sha_file(p) != a["store_sha256"]:
            raise RuntimeError(f"{p}: stored columns changed after the selection")
        df = pl.read_parquet(p)
        if df.columns != list(a["columns"]):
            raise RuntimeError(f"{p}: columns / rows differ from the selection")
        if df.height < n_rows:
            if extended is None:
                extended = extension_input(cfg, n_rows, market_data)
            z = extend_accepted(extended, a, df.to_numpy().astype(np.float64),
                                sel["unavailable_at_train_end_rows"])
            sources.append({"training_file": C.rel(p), "training_sha256": a["store_sha256"],
                            "evaluation_values_sha256": values_sha256(z),
                            "rows": int(n_rows), "known_training_prefix_equal": True})
            parts.append(z)
        else:
            parts.append(df.slice(0, n_rows).to_numpy().astype(np.float64))
            sources.append({"evaluation_file": C.rel(p), "evaluation_sha256": a["store_sha256"],
                            "rows": int(n_rows), "known_training_prefix_equal": True})
        names += list(a["columns"])
    if names != list(sel["final_columns"]):
        raise RuntimeError("assembled columns differ from the selection")
    result = (np.ascontiguousarray(np.column_stack(parts)), names)
    return (*result, sources) if return_sources else result
