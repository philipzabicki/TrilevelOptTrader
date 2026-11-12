"""Market-only Student — expanding-window comparison inside the development range (protocol student_expanding_v1,
docs/student_expanding_performance_contract.md, configs/student_expanding_v1.json).

    python -m trilevel_v1.students.market_only.expanding              # status (nothing is computed)
    ... --plan        fold table of the configured rule (dates, minutes, input history, label range), model list,
                      cost estimate from the latest profile (reports/student_expanding_plan_<date>.md)
    ... --profile     short technical measurement (students/market_only/profile_es.py), development rows only
    ... --compare     the validation comparison: every config x fold fitted from scratch with early stopping;
                      REFUSED unless the config is marked approved by the user (folds, sizes, stopping, budget)

Data: only the development grid [2025-03-22 10:48, 2026-08-01) is exposed (DevData). There is no holdout path in
this module: no final refit, no holdout evaluation, no family stage, no Pareto front.

Separation: the Oracle id / f / h_min / K are read ONLY by the fold-reference functions (teacher side) to build
labels y and the validation reference; the trainer receives TrainData(X, rows, y), the predictor (model, X)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json

from .. import common as C
from .. import v2common as V

CONFIG = Path(os.environ.get("TRILEVEL_EXP_CONFIG", C.ROOT / "configs" / "student_expanding_v1.json"))
NS_MIN = 60_000_000_000


def load_config(path: Path | None = None) -> dict:
    return json.loads(Path(path or CONFIG).read_text(encoding="utf-8"))


def run_dir(cfg: dict, kind: str) -> Path:
    d = C.ROOT / cfg["run"]["root"] / kind
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------------------------------------ development data
class DevGrid:
    """mtm_v2 market grid of the development range only (the calibration grid of the targets / v2 teacher):
    rows 0 .. n - 1 = minutes [history start, 2026-08-01). Holdout rows are never kept."""

    def __init__(self, cfg: dict):
        from ...market import horizon, load_frozen
        from ..teacher import calibration_grid
        t0 = time.perf_counter()
        P = cfg["periods"]
        m_full = load_frozen()
        m, hz, g = calibration_grid(m_full)
        del m_full
        self.m, self.hz, self.g = m, hz, g
        self.t_ns = np.asarray(hz.m.t_ns, np.int64)
        self.minutes = (self.t_ns // NS_MIN).astype(np.int64)
        self.n = int(len(self.t_ns))
        self.holdout_ns = C.iso_to_ns(P["holdout_start"])
        self.history_ns = C.iso_to_ns(P["history_start"])
        self.dev_ns = C.iso_to_ns(P["development_start"])
        if int(self.t_ns[0]) != self.history_ns or int(self.t_ns[-1]) + NS_MIN != self.holdout_ns:
            raise RuntimeError("development grid bounds")
        if not np.array_equal(np.diff(self.minutes), np.ones(self.n - 1, np.int64)):
            raise RuntimeError("development minutes not contiguous")
        self.warm = int(P["warmup_minutes"])
        if self.history_ns + self.warm * NS_MIN != self.dev_ns:
            raise RuntimeError("development start != history start + warm-up")
        self.seconds = time.perf_counter() - t0

    def row(self, ns: int) -> int:
        r = (int(ns) - self.history_ns) // NS_MIN
        if not 0 <= r <= self.n or self.history_ns + r * NS_MIN != int(ns):
            raise ValueError("timestamp not on the development grid")
        return int(r)

    def sub(self, a: int, b: int):
        """(hz, g) of rows [a, b) of the development grid (a separate mtm_v2 period starting FLAT)."""
        from ... import oracle_budget as ob
        from ...market import horizon
        hz = horizon(self.m.slice(a, b))
        return hz, ob.prepare(hz, terminal=V.TERMINAL)


class DevFeatures:
    """Frozen BASE+ of one feature set of the feature campaign, DEVELOPMENT TABLE ONLY (rows of the dev grid);
    BASE columns checked against BASE base-1.0 read with dev_only=True. Generator states are not continued: no
    holdout row is computed. The feature set is addressed by the Oracle id it was selected for (a path, never a
    value of X)."""

    def __init__(self, cfg: dict, grid: DevGrid):
        import polars as pl
        from ...featgen import data as fdata
        t0 = time.perf_counter()
        fs = cfg["features"]["feature_set"]
        cfg1 = C.load_config()
        plan1 = json.loads((C.ROOT / cfg["inputs"]["v1_run"] / "plan.json").read_text())
        po = plan1["oracles"][fs]
        self.feature_set, self.spec_path, self.spec_sha256 = fs, po["features_spec"], po["features_spec_sha256"]
        if C.sha(C.ROOT / self.spec_path) != self.spec_sha256:
            raise RuntimeError("feature spec sha256")
        self.spec = json.loads((C.ROOT / self.spec_path).read_text())
        od = C.campaign_dir(cfg1) / "oracles" / fs
        tab = pl.read_parquet(od / self.spec["files"]["table"], columns=["row", "minute_start"] + self.spec["columns"])
        if tab.height != grid.n or not np.array_equal(tab["row"].to_numpy(), np.arange(grid.n)):
            raise RuntimeError("development table rows")
        if not np.array_equal(tab["minute_start"].dt.epoch("ns").to_numpy(), grid.t_ns):
            raise RuntimeError("development table time grid != development grid")
        self.names = list(self.spec["columns"])
        X = tab.select(self.names).to_numpy()
        del tab
        bnames, bx, _ = fdata.load_base(dev_only=True)
        if bnames != self.spec["base"]["columns"] or len(bx) != grid.n:
            raise RuntimeError("BASE columns / rows")
        if not np.array_equal(X[:, :len(bnames)], bx, equal_nan=True):
            raise RuntimeError("BASE of the table != BASE base-1.0 (dev_only)")
        self.base_names = list(bnames)
        X[np.isinf(X)] = np.nan
        self.X = np.ascontiguousarray(X, np.float64)
        self.seconds = time.perf_counter() - t0

    def sha(self, n: int | None = None) -> str:
        return hashlib.sha256(np.ascontiguousarray(self.X[:n]).tobytes()).hexdigest()[:16]

    def provenance(self) -> list[dict]:
        from .inputs import Features
        return Features.provenance(self)


# ------------------------------------------------------------------------------------------------ folds
def folds_of(cfg: dict, grid_or_none=None) -> list[dict]:
    from . import folds as FO
    P, R = cfg["periods"], cfg["folds"]
    return FO.expanding_folds(C.iso_to_ns(P["development_start"]), C.iso_to_ns(P["holdout_start"]),
                              R["initial_train"], R["validation"], R["step"], R["remainder"],
                              bool(R.get("allow_overlap", False)))


# ------------------------------------------------------------------------------------------------ teacher side
def oracle_meta(cfg: dict) -> dict:
    """f / h_min of the label source (v1 plan manifest). Read here only, never passed to the Student."""
    plan1 = json.loads((C.ROOT / cfg["inputs"]["v1_run"] / "plan.json").read_text())
    po = plan1["oracles"][cfg["labels"]["oracle"]]
    return {"oracle": cfg["labels"]["oracle"], "f": po["f"], "h_min": int(po["h_min"]),
            "h_eff": max(1, int(po["h_min"]))}


def fold_reference(cfg: dict, grid: DevGrid, a: int, b: int, kind: str, out: Path, threads: int,
                   compute: bool = True) -> dict | None:
    """mtm_v2 exact optimum of (K = floor(f * D), h_eff) on dev rows [a, b) from FLAT / 10 000 (path only, no Q
    table; students/teacher.reference, replay-checked). Its future ends at the end of the range."""
    from fractions import Fraction
    from ...oracle_family import K_of
    from ..teacher import _trades_of, reference
    import polars as pl
    om = oracle_meta(cfg)
    ta, tb = grid.history_ns + a * NS_MIN, grid.history_ns + b * NS_MIN
    D = Fraction(tb - ta, 86_400 * 10 ** 9)
    K = K_of(om["f"], D)
    name = f"{kind}_{C.ns_iso(ta).replace(':', '').replace('-', '')}_{C.ns_iso(tb).replace(':', '').replace('-', '')}"
    key = V.code_hash(V.MOD_TEACHER)
    out.mkdir(parents=True, exist_ok=True)
    fj, fp = out / f"ref_{name}_{om['oracle']}.json", out / f"ref_{name}_{om['oracle']}.parquet"
    if fj.exists() and fp.exists():
        r = json.loads(fj.read_text())
        if r.get("key") == key and r.get("complete") and r["K"] == K and r["h_eff"] == om["h_eff"]:
            hz, g = grid.sub(a, b)
            return dict(r, trades=_trades_of(pl.read_parquet(fp)), g=g, hz=hz, rows=[a, b], reused=True)
    if not compute:
        return None
    hz, g = grid.sub(a, b)
    r = reference(name, om["oracle"], g, hz, K, om["h_eff"], out, threads, key)
    if r["K"] != K or r["terminal_semantics"] != "mtm_v2":
        raise RuntimeError("fold reference K / terminal")
    return dict(r, g=g, hz=hz, rows=[a, b], reused=False)


def workload_side(cfg: dict, grid: DevGrid) -> np.ndarray:
    """PROFILING WORKLOAD ONLY: side series of the existing v2 calibration reference of the label source (future to
    2026-08-01). Never a label of a fold or a validation reference (those know the future to their own end)."""
    import polars as pl
    from ..teacher import _trades_of
    from .labels import reference_side
    om = oracle_meta(cfg)
    v2 = C.ROOT / cfg["inputs"]["v2_run"] / "B" / "teacher"
    r = json.loads((v2 / f"ref_calibration_{om['oracle']}.json").read_text())
    if r["key"] != cfg["inputs"]["v2_teacher_key"] or not r["complete"]:
        raise RuntimeError("v2 calibration reference key")
    return reference_side(grid.g, _trades_of(pl.read_parquet(v2 / f"ref_calibration_{om['oracle']}.parquet")))


def ref_side(r: dict) -> np.ndarray:
    from .labels import reference_side
    return reference_side(r["g"], r["trades"])


# ------------------------------------------------------------------------------------------------ fold inputs
class FoldInputs:
    """Labels / preprocessing / validation reference of one fold. Training reference: rows [0, te) (history start
    -> train end, future ends at the train end); support rows [warm, L_tr - 1]; scaler / imputer fitted on these
    rows only; validation reference: rows [te, ve) from FLAT, decision rows [te, te + L_v - 1]."""

    def __init__(self, cfg: dict, grid: DevGrid, feat: DevFeatures, fold: dict, refdir: Path, threads: int,
                 compute: bool = True):
        from . import labels as LB
        from . import prep as PP
        t0 = time.perf_counter()
        self.fold = fold
        te, ve = grid.row(fold["train"][1]), grid.row(fold["valid"][1])
        self.te, self.ve = te, ve
        self.ref_tr = fold_reference(cfg, grid, 0, te, "train", refdir, threads, compute)
        self.ref_va = fold_reference(cfg, grid, te, ve, "valid", refdir, threads, compute)
        if self.ref_tr is None or self.ref_va is None:
            raise RuntimeError(f"fold {fold['fold']}: reference missing")
        t1 = time.perf_counter()
        g_tr = self.ref_tr["g"]
        self.side_tr = ref_side(self.ref_tr)
        self.rows = LB.support_rows(g_tr.n, g_tr.L, grid.warm)
        self.y = LB.position_labels(self.side_tr, self.rows)
        if not LB.check_label_end(grid.minutes, self.rows, fold["train"][1]):
            raise RuntimeError("a training label reaches the validation block")
        t2 = time.perf_counter()
        self.pp = PP.fit(feat.X, self.rows)
        self.Xn = PP.apply(feat.X[:ve], self.pp)
        t3 = time.perf_counter()
        g_v = self.ref_va["g"]
        self.side_va = ref_side(self.ref_va)
        self.rows_va = np.arange(0, g_v.L, dtype=np.int64)
        ysha = hashlib.sha256(np.ascontiguousarray(self.rows).tobytes() + np.ascontiguousarray(self.y).tobytes())
        self.signature = {"protocol_version": cfg["protocol_version"], "fold": fold["fold"],
                          "train": fold["train_utc"], "valid": fold["valid_utc"], "features_sha": feat.sha(ve),
                          "feature_columns_sha": hashlib.sha256("|".join(feat.names).encode()).hexdigest()[:16],
                          "preprocessing_sha": PP.sha(self.pp), "rows_labels_sha": ysha.hexdigest()[:16],
                          "train_reference": {k: self.ref_tr[k] for k in ("K", "h_eff", "key", "objective")},
                          "valid_reference": {k: self.ref_va[k] for k in ("K", "h_eff", "key", "objective")}}
        self.counts = {"fold": fold["fold"], "train_utc": fold["train_utc"], "valid_utc": fold["valid_utc"],
                       "support_rows": int(len(self.rows)), "first_row": int(self.rows[0]),
                       "last_row": int(self.rows[-1]), "label_rows": [int(self.rows[0]) + 1, int(self.rows[-1]) + 1],
                       "validation_decision_rows": int(len(self.rows_va)),
                       "class_rows": {nm: int((self.y == c).sum()) for c, nm in enumerate(LB.CLASS_NAMES)},
                       "K_train": self.ref_tr["K"], "K_valid": self.ref_va["K"],
                       "seconds": {"references": t1 - t0, "labels": t2 - t1, "preprocessing": t3 - t2}}

    def validate_fn(self, grid: DevGrid, Xt):
        """Closure: model -> full validation-block J (raw target-position series, r0 = 0, start FLAT)."""
        from . import evaluate as EV
        from .predict import predict_scores, target_sides
        g_v, te, rows, side = self.ref_va["g"], self.te, self.rows_va, self.side_va
        mins = grid.minutes[te:self.ve]

        def validate(model):
            sc = predict_scores(model, Xt, rows + te)
            sides = target_sides(sc)
            pos = EV.raw_positions(EV.full_targets(g_v.n, rows, sides), g_v.exe, 0, g_v.L)
            return metrics_summary(EV.compare(side, pos, mins, 0, g_v.L), sides)
        return validate

    def train_eval_fn(self, grid: DevGrid, Xt):
        """Closure: model -> full training-range J (rows [warm, L_tr], r0 = warm), evaluated once on the best weights."""
        from . import evaluate as EV
        from .predict import predict_scores, target_sides
        g_tr, rows, side = self.ref_tr["g"], self.rows, self.side_tr
        r0 = int(rows[0])

        def train_eval(model):
            sc = predict_scores(model, Xt, rows)
            sides = target_sides(sc)
            pos = EV.raw_positions(EV.full_targets(g_tr.n, rows, sides), g_tr.exe, r0, g_tr.L)
            return metrics_summary(EV.compare(side, pos, grid.minutes[:g_tr.n], r0, g_tr.L), sides)
        return train_eval


def metrics_summary(m: dict, sides: np.ndarray) -> dict:
    """J, L_position, F1 / precision / recall TOL5, matched / missed / extra changes, exact error counts."""
    cm = np.asarray(m["confusion_ref_rows_pred_cols_FLAT_LONG_SHORT"], np.int64)
    rows = int(cm.sum())
    return {"J": m["J"], "L_position": m["L_position"], "accuracy": m["accuracy"], "rows": rows,
            "error_rows": int(rows - np.trace(cm)), "F1_TOL5": m["tol5"]["f1"],
            "precision_TOL5": m["tol5"].get("precision"), "recall_TOL5": m["tol5"].get("recall"),
            "events_ref": m["events_ref"], "events_pred": m["events_student"], "matched_TOL5": m["tol5"]["matched"],
            "missed_TOL5": m["missed_tol5"], "extra_TOL5": m["extra_tol5"], "per_type_tol5": m["per_type_tol5"],
            "confusion_ref_rows_pred_cols_FLAT_LONG_SHORT": m["confusion_ref_rows_pred_cols_FLAT_LONG_SHORT"],
            "predicted_class_rows": {nm: int((sides == s).sum()) for nm, s in (("FLAT", 0), ("LONG", 1), ("SHORT", -1))}}


# ------------------------------------------------------------------------------------------------ specs / plan
def specs(cfg: dict, n_feat: int) -> list[dict]:
    from . import nets as N
    out = []
    A = cfg["architectures"]
    for fam in A["families"]:
        for W in A["windows"][fam]:
            for size in A["sizes_to_profile"]:
                sc = N.size_config(fam, W, size, n_feat)
                out.append(dict(sc, id=f"{fam}__W{W}__{size}"))
    return out


def approved(cfg: dict) -> tuple[bool, list[str]]:
    """GENERAL (full-grid) approval only; a stage approval (cfg['stages']) never satisfies it."""
    a = cfg.get("approval", {})
    miss = [k for k in ("folds", "sizes", "early_stopping", "budget") if not a.get(k)]
    return (not miss), miss


# Stages that the code can run at all, with the exact (family, W, size) set each may train. A config cannot widen
# this: a stage absent here (stage5 ...) or a different list is refused before any data is read. Each stage is
# started on its own (never by another stage). STAGE_PREREQ names the earlier stages that must be COMPLETE before a
# stage starts (checked from their status / plan / comparison files; never re-run, no weights loaded).
# STAGE_REQUIRES is separate: the earlier stage whose saved results the joint comparison of a stage reads (stage2
# only; stage3 has no joint comparison by the user's decision). STAGE_FINAL is the explicit source list of the
# final summary of the whole approved comparison, built after the last stage (stage4: stages 1-4, 10 configs x 9
# folds = 90 model-fold pairs; read only, rebuildable alone with --final).
STAGE_ALLOWED = {"stage1": (("MLP", 1, "L"), ("TCN", 16, "L"), ("GRU", 16, "L"), ("TRANSFORMER", 16, "L")),
                 "stage2": (("TCN", 32, "L"), ("GRU", 32, "L"), ("TRANSFORMER", 32, "L")),
                 "stage3": (("TCN", 64, "L"), ("GRU", 64, "L")),
                 "stage4": (("TRANSFORMER", 64, "L"),)}
STAGE_N_FOLDS = {"stage1": 9, "stage2": 9, "stage3": 9, "stage4": 9}
STAGE_PREREQ = {"stage1": (), "stage2": ("stage1",), "stage3": ("stage1", "stage2"),
                "stage4": ("stage1", "stage2", "stage3")}
STAGE_REQUIRES = {"stage2": "stage1"}
STAGE_FINAL = {"stage4": ("stage1", "stage2", "stage3", "stage4")}
FINAL_N_CONFIGS, FINAL_N_PAIRS = 10, 90
# config sections that define data / features / labels / folds / training / stopping / selection; a stage
# snapshot must equal the current config in all of them (the full-file hash differs after every stage approval)
SNAPSHOT_KEYS = ("protocol_version", "terminal_semantics", "inputs", "periods", "folds", "labels", "features",
                 "architectures", "training", "early_stopping", "selection", "run")


def stage_plan(cfg: dict, stage: str, n_feat: int) -> dict:
    """Validated execution plan of one approved stage: its specs (from the real size_config specs, in a stable
    family order), the folds of the configured rule, the stopping parameters and the fit count. SystemExit on any
    mismatch (unknown / unapproved stage, another config list, size, window, fold rule, fold count, stopping)."""
    def refuse(msg):
        raise SystemExit(f"stage {stage!r} refused: {msg}")
    if stage not in STAGE_ALLOWED:
        refuse(f"not a runnable stage (runnable: {sorted(STAGE_ALLOWED)}); later stages need a new user approval")
    st = cfg.get("stages", {}).get(stage)
    if not st or st.get("approved") is not True:
        refuse("not approved in configs/student_expanding_v1.json stages")
    allowed = STAGE_ALLOWED[stage]
    want = [(c["family"], int(c["W"]), c["size"]) for c in st.get("configs", [])]
    if len(want) != len(set(want)) or sorted(want) != sorted(allowed):
        refuse(f"config list {want} != the approved {list(allowed)}")
    if sorted(st.get("sizes", [])) != sorted({s for _, _, s in allowed}):
        refuse(f"sizes {st.get('sizes')}")
    rule_keys = ("initial_train", "validation", "step", "remainder", "allow_overlap")
    if any(st["folds"].get(k) != cfg["folds"].get(k) for k in rule_keys):
        refuse("the stage fold rule differs from the configured fold rule")
    es_keys = ("monitor", "mode", "patience", "min_delta", "max_epochs")
    if any(st["early_stopping"].get(k) != cfg["early_stopping"].get(k) for k in es_keys):
        refuse("the stage stopping differs from the configured early_stopping")
    folds = folds_of(cfg)
    n_f = STAGE_N_FOLDS[stage]
    if len(folds) != n_f or int(st["folds"]["n_folds"]) != n_f:
        refuse(f"{len(folds)} folds from the rule, approved {n_f}")
    if [f["valid_utc"][0] for f in folds] != st["folds"]["valid_starts_utc"] or \
            folds[-1]["valid_utc"][1] != st["folds"]["last_valid_end_utc"]:
        refuse("validation dates of the generator != the approved control dates")
    by = {(s["family"], s["L"], s["size"]): s for s in specs(cfg, n_feat)}
    sp = []
    for key in allowed:
        s = by.get(key)
        if s is None:
            refuse(f"no spec {key} in the architecture configuration")
        if s["size"] != "L" or (s["family"], s["L"], s["size"]) != key or key not in allowed or \
                not s["within_tolerance"]:
            refuse(f"spec {s['id']} outside the approved scope")
        sp.append(s)
    ms = st.get("model_spec")
    if ms is not None:
        s = sp[0]
        if len(sp) != 1 or (ms.get("family"), ms.get("tokens")) != (s["family"], s["L"]) or \
                any(ms[k] != s.get(k) for k in ("width", "depth", "params") if k in ms):
            refuse(f"model_spec {ms} != the real spec {s['id']} (width {s['width']}, depth {s.get('depth')}, "
                   f"params {s['params']})")
    n_fits = len(sp) * len(folds)
    if n_fits != int(st["n_fits"]) or n_fits != len(allowed) * n_f:
        refuse(f"{n_fits} fits != approved {st['n_fits']}")
    req = STAGE_REQUIRES.get(stage)
    prereq = STAGE_PREREQ[stage]
    for nm in prereq:
        if (cfg.get("stages", {}).get(nm) or {}).get("approved") is not True:
            refuse(f"needs the earlier stage {nm!r} (not approved in the config)")
    return {"stage": stage, "run_label": st["run_label"], "specs": sp, "folds": folds,
            "early_stopping": {k: cfg["early_stopping"][k] for k in es_keys}, "n_fits": n_fits,
            "budget": st["budget"], "next_stage_approved": bool(st.get("next_stage_approved")), "requires": req,
            "prerequisites": list(prereq), "joint": req is not None, "final": stage in STAGE_FINAL,
            "final_sources": list(STAGE_FINAL.get(stage, ()))}


def _rel(p: Path) -> str:
    return p.relative_to(C.ROOT).as_posix() if p.is_relative_to(C.ROOT) else p.as_posix()


def _stage_items(cfg: dict, stage: str) -> tuple[Path, dict, list[tuple]]:
    """(run dir, saved plan.json, [(fold, spec), ...]) of a stage from its own artefacts (nothing is recomputed)."""
    rd = run_dir(cfg, "compare") / cfg["stages"][stage]["run_label"]
    pl = json.loads((rd / "plan.json").read_text())
    return rd, pl, [(f, s) for f in pl["folds"] for s in pl["specs"]]


def _combine(cfg: dict, chain: list[str], what: str) -> dict:
    """Combined ranking of the saved results of the stages in `chain` (the first is the reference of the shared
    settings): reads plan.json / inputs.json / train.json only (never the trainer, never an inference, never a write
    into a stage). Refuses an incomplete fit, a config in two stages, a duplicate model-fold pair, another fold
    boundary / fold input signature / stopping / training / teacher, or a fit whose stored signature disagrees with
    its fold / recipe. Returns the ranking (nothing is written)."""
    stages = {nm: _stage_items(cfg, nm) for nm in chain}
    base = stages[chain[0]][1]
    fold_sig = {}
    es_keys = ("monitor", "mode", "patience", "min_delta", "max_epochs")
    per_cfg: dict[str, dict] = {}
    pairs: set = set()
    run_meta = {}
    for nm in chain:
        rd, pl, items = stages[nm]
        for k in ("early_stopping", "training", "labels_oracle"):
            if _norm(pl[k]) != _norm(base[k]):
                raise RuntimeError(f"{what}: {nm} {k} differs from {chain[0]}")
        if [(f["fold"], f["train_utc"], f["valid_utc"]) for f in pl["folds"]] != \
                [(f["fold"], f["train_utc"], f["valid_utc"]) for f in base["folds"]]:
            raise RuntimeError(f"{what}: {nm} fold boundaries differ from {chain[0]}")
        for f in pl["folds"]:
            sig = json.loads((rd / f"fold{f['fold']}" / "inputs.json").read_text())["signature"]
            if f["fold"] in fold_sig and _norm(fold_sig[f["fold"]]) != _norm(sig):
                raise RuntimeError(f"{what}: fold {f['fold']} inputs of {nm} differ (data / labels / prep)")
            fold_sig.setdefault(f["fold"], sig)
        run_meta[nm] = {"run_dir": _rel(rd), "git_first": pl["git_first"],
                        "config_sha256_first": pl["config_sha256_first"], "n_fits": pl["n_fits"]}
        for f, s in items:
            p = rd / f"fold{f['fold']}" / s["id"] / "train.json"
            r = json.loads(p.read_text())
            if not r.get("complete"):
                raise RuntimeError(f"{what}: {p} is not complete")
            pk = (s["family"], s["L"], s["size"], f["fold"])
            if pk in pairs:
                raise RuntimeError(f"{what}: duplicate model-fold pair {pk} ({nm})")
            pairs.add(pk)
            rs = r["signature"]
            want = dict(fold_sig[f["fold"]], early_stopping={k: base["early_stopping"][k] for k in es_keys})
            got = {k: rs.get(k) for k in want}
            if _norm(got) != _norm(want) or (rs["recipe"]["family"], rs["recipe"]["L"]) != (s["family"], s["L"]) \
                    or rs["recipe"].get("width") != s["width"]:
                raise RuntimeError(f"{what}: {p} signature does not match its fold / stopping / recipe")
            if rs.get("step_mode") != base["training"]["step_mode"]:
                raise RuntimeError(f"{what}: {p} step mode {rs.get('step_mode')}")
            if r["params"] != s["params"]:
                raise RuntimeError(f"{what}: {p} parameter count {r['params']} != spec {s['params']}")
            c = per_cfg.setdefault(s["id"], {"stage": nm, "spec": s, "folds": []})
            if c["stage"] != nm:
                raise RuntimeError(f"{what}: {s['id']} appears in {c['stage']} and {nm}")
            bv = r["best_validation"]
            c["folds"].append({"fold": f["fold"], "J": bv["J"], "L_position": bv["L_position"],
                               "F1_TOL5": bv["F1_TOL5"], "precision_TOL5": bv["precision_TOL5"],
                               "recall_TOL5": bv["recall_TOL5"], "events_ref": bv["events_ref"],
                               "events_pred": bv["events_pred"], "matched_TOL5": bv["matched_TOL5"],
                               "missed_TOL5": bv["missed_TOL5"], "extra_TOL5": bv["extra_TOL5"],
                               "error_rows": bv["error_rows"], "rows": bv["rows"], "best_epoch": r["best_epoch"],
                               "epochs": r["epochs_done"], "stop_reason": r["stopping"]["stop_reason"],
                               "source": _rel(p)})
    n_f = len(base["folds"])
    rows = []
    for sid, c in per_cfg.items():
        if sorted(x["fold"] for x in c["folds"]) != list(range(n_f)):
            raise RuntimeError(f"{what}: {sid} has folds {[x['fold'] for x in c['folds']]}")
        s, per = c["spec"], sorted(c["folds"], key=lambda x: x["fold"])
        J = np.array([x["J"] for x in per])
        rows.append({"id": sid, "stage": c["stage"], "family": s["family"], "W": s["L"], "size": s["size"],
                     "width": s["width"], "depth": s.get("depth"), "params": s["params"], "J_mean": float(J.mean()),
                     "J_sd": float(J.std(ddof=1)), "J_min": float(J.min()), "J_max": float(J.max()),
                     "L_position_mean": float(np.mean([x["L_position"] for x in per])),
                     "F1_TOL5_mean": float(np.mean([x["F1_TOL5"] for x in per])), "folds": per})
    rows.sort(key=lambda r: (r["J_mean"], r["L_position_mean"], -r["F1_TOL5_mean"], r["params"], r["W"], r["id"]))
    n_pairs = sum(len(r["folds"]) for r in rows)
    exp = sum(int(cfg["stages"][nm]["n_fits"]) for nm in chain)
    if n_pairs != exp or n_pairs != len(pairs):
        raise RuntimeError(f"{what}: {n_pairs} model-fold pairs != {exp}")
    # reference changes are a property of the fold (identical for every model): counted once per fold
    ref_ev = {}
    for r in rows:
        for x in r["folds"]:
            if ref_ev.setdefault(x["fold"], x["events_ref"]) != x["events_ref"]:
                raise RuntimeError(f"{what}: reference changes of fold {x['fold']} differ between models")
    return {"stages": chain, "runs": run_meta, "n_configs": len(rows), "n_pairs": n_pairs,
            "rule": cfg["selection"]["rule"], "ranking": rows,
            "reference_events_per_fold": {str(k): v for k, v in sorted(ref_ev.items())},
            "reference_events_total": int(sum(ref_ev.values())),
            "fold_signatures": {str(k): v for k, v in sorted(fold_sig.items())}}


def joint_comparison(cfg: dict, stage: str) -> dict:
    """Joint ranking of `stage` and every earlier stage it requires (stage2 -> stage1), from saved artefacts only
    (see _combine). Written to <stage run>/comparison_joint.json."""
    if stage not in STAGE_REQUIRES:
        raise RuntimeError(f"joint comparison: stage {stage!r} has no joint comparison")
    chain = [stage]
    while STAGE_REQUIRES.get(chain[-1]):
        chain.append(STAGE_REQUIRES[chain[-1]])
    chain = chain[::-1]
    co = _combine(cfg, chain, "joint comparison")
    out = {"t": V.now(), **{k: co[k] for k in ("stages", "runs", "n_configs", "n_pairs", "rule", "ranking")},
           "note": "development validation only; earlier stages read from their saved artefacts (no refit, no "
                   "re-inference); no final refit, no holdout; the leader is not the winner of the whole comparison"}
    atomic_write_json(out, _stage_items(cfg, stage)[0] / "comparison_joint.json")
    return out


def final_comparison(cfg: dict, stage: str = "stage4", in_run: bool = False) -> dict:
    """Final summary of the whole approved comparison from the explicit source list STAGE_FINAL[stage] (stages
    1-4: 10 configs x 9 folds = 90 pairs), read from the saved plan / inputs / train.json of the four stage
    directories only - never the trainer, an inference or a write into stages 1-3; rebuildable alone (--final).
    Checks on top of _combine: every source stage COMPLETE (status / plan / comparison; the running stage itself,
    when in_run, only through its complete train.json files), each stage config snapshot equal to the current
    config in the data / feature / label / fold / training / stopping sections (not the full-file hash), exactly
    10 configs / 90 unique pairs = the union of the approved stage lists. Writes <stage run>/comparison_final.json
    and selected_recipe.json (the winner by the fixed rule: a recipe, not a final model)."""
    if stage not in STAGE_FINAL:
        raise RuntimeError(f"final comparison: stage {stage!r} has no final summary")
    chain = list(STAGE_FINAL[stage])
    for nm in chain:
        prd = run_dir(cfg, "compare") / cfg["stages"][nm]["run_label"]
        if nm == stage and in_run:
            continue
        pst = json.loads((prd / "status.json").read_text()) if (prd / "status.json").exists() else {}
        ppl = json.loads((prd / "plan.json").read_text()) if (prd / "plan.json").exists() else {}
        if not (prd / "comparison.json").exists() or pst.get("phase") != "complete" or \
                int(ppl.get("n_fits", -1)) != int(cfg["stages"][nm]["n_fits"]):
            raise RuntimeError(f"final comparison: source {nm} is not COMPLETE ({prd})")
    snaps = {}
    for nm in chain:
        prd = run_dir(cfg, "compare") / cfg["stages"][nm]["run_label"]
        sn = json.loads((prd / "config_snapshot.json").read_text())
        bad = [k for k in SNAPSHOT_KEYS if _norm(sn.get(k)) != _norm(cfg.get(k))]
        if bad:
            raise RuntimeError(f"final comparison: {nm} config snapshot differs from the current config in {bad}")
        snaps[nm] = {"path": _rel(prd / "config_snapshot.json"), "sha256": C.sha(prd / "config_snapshot.json")}
    co = _combine(cfg, chain, "final comparison")
    keys = {(r["family"], r["W"], r["size"]) for r in co["ranking"]}
    want = {k for nm in chain for k in STAGE_ALLOWED[nm]}
    if co["n_configs"] != FINAL_N_CONFIGS or co["n_pairs"] != FINAL_N_PAIRS or keys != want or \
            len(want) != FINAL_N_CONFIGS:
        raise RuntimeError(f"final comparison: {co['n_configs']} configs / {co['n_pairs']} pairs, expected "
                           f"{FINAL_N_CONFIGS} / {FINAL_N_PAIRS} ({sorted(keys ^ want)})")
    rk = co["ranking"]
    win, second = rk[0], rk[1]
    rd4 = run_dir(cfg, "compare") / cfg["stages"][stage]["run_label"]
    for nm in chain:
        co["runs"][nm]["config_snapshot"] = snaps[nm]
    out = {"t": V.now(), "kind": "final_summary", **co,
           "winner": {"id": win["id"], "stage": win["stage"], "J_mean": win["J_mean"], "J_sd": win["J_sd"],
                      "gap_to_second": second["J_mean"] - win["J_mean"], "second": second["id"]},
           "note": "development validation only (folds share the training start: not independent histories); all "
                   "four stages read from their saved artefacts (no refit, no re-inference); the 57 features were "
                   "selected earlier on development containing these validation blocks; holdout not read (viewed "
                   "before, never independent); J is not PnL"}
    atomic_write_json(out, rd4 / "comparison_final.json")
    spec = next(s for nm in chain for s in _stage_items(cfg, nm)[1]["specs"] if s["id"] == win["id"])
    atomic_write_json({"t": V.now(), "kind": "selected_recipe", "rule": cfg["selection"]["rule"],
                       "family": win["family"], "W": win["W"], "size": win["size"], "spec": spec,
                       "J_mean": win["J_mean"], "J_sd": win["J_sd"], "folds": win["folds"],
                       "gap_to_second": second["J_mean"] - win["J_mean"], "second": second["id"],
                       "source_stage": win["stage"], "source_run": co["runs"][win["stage"]],
                       "training": cfg["training"], "early_stopping": cfg["early_stopping"],
                       "features": cfg["features"], "labels": cfg["labels"], "folds_rule": cfg["folds"],
                       "comparison": _rel(rd4 / "comparison_final.json"),
                       "note": "a choice of HOW to build the Student (family / window / size / recipe) by the fixed "
                               "rule of the approved L comparison; NOT a final model trained on the whole "
                               "development: no fold checkpoint stands in for a final fit; the refit is a later, "
                               "separately approved task; no holdout, no PnL"}, rd4 / "selected_recipe.json")
    return out


def _norm(x):
    return json.loads(json.dumps(x, default=float))


def _git() -> dict:
    import subprocess
    def g(*a):
        return subprocess.run(["git", *a], cwd=C.ROOT, capture_output=True, text=True).stdout.strip()
    return {"head": g("rev-parse", "HEAD"), "branch": g("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_tracked": [l for l in g("status", "--porcelain", "--untracked-files=no").splitlines() if l]}


class StageStatus:
    """status.json of a running stage (PID, active model / fold / epoch, best J, patience, done / total, ETA).
    ETA: per config, measured seconds per (epoch x training row) of that config (else of all configs, else the
    plan estimate); remaining epochs at the mean epoch count of finished fits (else 6) and at the cap."""

    def __init__(self, path: Path, plan: dict, est_s_per_epoch_row: dict):
        self.path, self.plan, self.est = path, plan, est_s_per_epoch_row
        self.t0 = time.time()
        self.done: list[dict] = []
        self.cur: dict = {}
        self.phase = "start"

    def _rate(self, sid: str, extra: list[dict]) -> float:
        rs = [x for x in self.done + extra if x["id"] == sid and x["epoch_row_s"] > 0]
        if rs:
            return float(np.mean([x["epoch_row_s"] for x in rs]))
        return self.est.get(sid, 0.0)

    def write(self, rec: dict | None = None, ss: dict | None = None):
        extra = []
        if rec is not None and rec["epochs"]:
            sec = sum(e.get("epoch_seconds_total", e["train_seconds"] + e["validation_seconds"]) for e in rec["epochs"])
            extra = [{"id": self.cur["id"], "epoch_row_s": sec / len(rec["epochs"]) / rec["support_rows"]}]
            self.cur.update(epoch=rec["epochs_done"], best_J=ss["best"], best_epoch=ss["best_epoch"],
                            wait=ss["wait"], patience=self.plan["early_stopping"]["patience"],
                            max_epochs=self.plan["early_stopping"]["max_epochs"])
        E_cap = self.plan["early_stopping"]["max_epochs"]
        E_mean = float(np.mean([x["epochs"] for x in self.done])) if self.done else 6.0
        done_keys = {(x["fold"], x["id"]) for x in self.done}
        rem_mean = rem_cap = 0.0
        for f in self.plan["folds"]:
            n_tr = f["train_rows"]
            for s in self.plan["specs"]:
                k = (f["fold"], s["id"])
                if k in done_keys:
                    continue
                r = self._rate(s["id"], extra)
                if self.cur and k == (self.cur.get("fold"), self.cur.get("id")):
                    e_done = self.cur.get("epoch", 0)
                    rem_mean += r * n_tr * max(0.0, E_mean - e_done)
                    rem_cap += r * n_tr * (E_cap - e_done)
                else:
                    rem_mean += r * n_tr * E_mean
                    rem_cap += r * n_tr * E_cap
        atomic_write_json({"t": V.now(), "pid": os.getpid(), "stage": self.plan["stage"], "phase": self.phase,
                           "elapsed_s": time.time() - self.t0, "done": len(self.done), "total": self.plan["n_fits"],
                           "active": self.cur, "eta_s_mean_epochs": rem_mean, "eta_s_cap_epochs": rem_cap,
                           "mean_epochs_finished": E_mean, "finished": self.done}, self.path)


def stage_estimate(cfg: dict, plan: dict) -> dict:
    """Cost of the stage from the existing profile (no new fits): plan_es.cost restricted to the stage specs."""
    from . import plan_es as PE
    prof = PE.latest_profile(cfg)
    fr = PE.fold_rows(cfg, cfg["folds"])
    ids = [s["id"] for s in plan["specs"]]
    E_cap = plan["early_stopping"]["max_epochs"]
    out = {"profile": prof["_path"], "scenario_6": PE.cost(cfg, prof, fr, ["L"], 6, ids=ids),
           "cap": PE.cost(cfg, prof, fr, ["L"], E_cap, ids=ids), "fold_rows": fr}
    n_rows = sum(f["train_rows"] for f in fr)
    out["s_per_epoch_row"] = {sid: (out["cap"]["per_config_s"][sid] / E_cap) / n_rows for sid in ids}
    return out


def run_stage(cfg: dict, stage: str, threads: int) -> dict:
    """One approved stage: plan (validated before any data / reference / fit) -> config snapshot -> every missing
    fold reference on the CPU -> every (fold, config) fit on the GPU (stable order, fold-major) -> ranking. Finished
    fits are reused only with an equal signature. Never continues with another stage."""
    import shutil
    import torch
    from .es import completed_record, fit_es, fit_signature
    from .train import TrainData
    from . import nets as N
    from .inputs import audit
    n_feat_spec = len(json.loads((C.ROOT / json.loads((C.ROOT / cfg["inputs"]["v1_run"] / "plan.json").read_text())
                                  ["oracles"][cfg["features"]["feature_set"]]["features_spec"]).read_text())["columns"])
    plan = stage_plan(cfg, stage, n_feat_spec)
    if not torch.cuda.is_available():
        raise SystemExit("stage refused: CUDA not available (the approved backend is device_fused on the GPU)")
    rd = run_dir(cfg, "compare") / plan["run_label"]
    for nm in plan["prerequisites"]:
        prd = run_dir(cfg, "compare") / cfg["stages"][nm]["run_label"]
        pst = json.loads((prd / "status.json").read_text()) if (prd / "status.json").exists() else {}
        ppl = json.loads((prd / "plan.json").read_text()) if (prd / "plan.json").exists() else {}
        if not (prd / "comparison.json").exists() or pst.get("phase") != "complete" or \
                int(ppl.get("n_fits", -1)) != int(cfg["stages"][nm]["n_fits"]):
            raise SystemExit(f"stage {stage} refused: the earlier stage {nm} is not COMPLETE ({prd})")
    est = stage_estimate(cfg, plan)
    fr = {f["fold"]: f for f in est["fold_rows"]}
    for f in plan["folds"]:
        f["train_rows"], f["valid_rows"] = fr[f["fold"]]["train_rows"], fr[f["fold"]]["valid_rows"]
    gi = _git()
    snap = rd / "config_snapshot.json"
    cfg_sha = C.sha(CONFIG)
    old = json.loads((rd / "plan.json").read_text()) if (rd / "plan.json").exists() else None
    if old is not None:
        if [s["id"] for s in old["specs"]] != [s["id"] for s in plan["specs"]] or old["early_stopping"] != \
                plan["early_stopping"] or [f["valid_utc"] for f in old["folds"]] != [f["valid_utc"] for f in plan["folds"]]:
            raise SystemExit(f"{rd / 'plan.json'}: an existing plan of another scope: refusing")
    rd.mkdir(parents=True, exist_ok=True)
    runs = json.loads((rd / "starts.json").read_text()) if (rd / "starts.json").exists() else []
    runs.append({"t": V.now(), "pid": os.getpid(), "git": gi, "config_sha256": cfg_sha})
    atomic_write_json(runs, rd / "starts.json")
    if not snap.exists():
        shutil.copyfile(CONFIG, snap)
    atomic_write_json({"t": V.now(), "stage": stage, "n_fits": plan["n_fits"], "specs": plan["specs"],
                       "folds": plan["folds"], "early_stopping": plan["early_stopping"], "budget": plan["budget"],
                       "training": cfg["training"], "labels_oracle": cfg["labels"]["oracle"],
                       "config_sha256_first": old["config_sha256_first"] if old else cfg_sha,
                       "git_first": old["git_first"] if old else gi,
                       "estimate": {k: est[k] for k in ("profile", "scenario_6", "cap")},
                       "next_stage_approved": plan["next_stage_approved"]}, rd / "plan.json")
    V.log(f"stage {stage}: {len(plan['specs'])} configs x {len(plan['folds'])} folds = {plan['n_fits']} fits; "
          f"estimate {est['scenario_6']['total_s'] / 3600:.2f} h (E=6) .. {est['cap']['total_s'] / 3600:.2f} h (E=15)")
    stat = StageStatus(rd / "status.json", plan, est["s_per_epoch_row"])
    times = {"t_start": V.now()}
    t0 = time.perf_counter()
    stat.phase = "data"
    stat.write()
    grid = DevGrid(cfg)
    feat = DevFeatures(cfg, grid)
    if len(feat.names) != n_feat_spec:
        raise RuntimeError("feature count")
    au = audit(feat)
    if not au["ok"]:
        raise RuntimeError("input audit failed")
    times["data_s"] = time.perf_counter() - t0
    # --- all fold references on the CPU before the first GPU fit
    stat.phase = "references"
    stat.write()
    refdir = run_dir(cfg, "references")
    t1 = time.perf_counter()
    ref_log = []
    for f in plan["folds"]:
        te, ve = grid.row(f["train"][1]), grid.row(f["valid"][1])
        for kind, a, b in (("train", 0, te), ("valid", te, ve)):
            ts = time.perf_counter()
            r = fold_reference(cfg, grid, a, b, kind, refdir, threads)
            ref_log.append({"fold": f["fold"], "kind": kind, "rows": [a, b], "K": r["K"], "reused": r["reused"],
                            "seconds": time.perf_counter() - ts})
            V.log(f"  reference fold {f['fold']} {kind}: K {r['K']} {'cache' if r['reused'] else 'computed'} "
                  f"{time.perf_counter() - ts:.1f}s")
            del r
    times["references_s"] = time.perf_counter() - t1
    times["references"] = ref_log
    atomic_write_json(times, rd / "times.json")
    # --- fits
    stat.phase = "fits"
    for f in plan["folds"]:
        tp = time.perf_counter()
        fi = FoldInputs(cfg, grid, feat, f, refdir, threads, compute=False)
        atomic_write_json(dict(fi.counts, signature=fi.signature), rd / f"fold{f['fold']}" / "inputs.json")
        d = TrainData(fi.Xn, fi.rows, fi.y, "cuda")
        val, tre = fi.validate_fn(grid, d.X), fi.train_eval_fn(grid, d.X)
        times.setdefault("prep_s", {})[str(f["fold"])] = time.perf_counter() - tp
        for s in plan["specs"]:
            fd = rd / f"fold{f['fold']}" / s["id"]
            recipe = {k: s[k] for k in ("id", "family", "L", "size", "width")}
            sig = fit_signature(recipe, fi.signature, cfg["training"], plan["early_stopping"],
                                cfg["training"]["step_mode"])
            rec = completed_record(fd, sig)
            if rec is None:
                V.log(f"fold {f['fold']} {s['id']} ({len(stat.done)}/{plan['n_fits']} done)")
                stat.cur = {"fold": f["fold"], "id": s["id"], "epoch": 0}
                stat.write()
                _, rec = fit_es(recipe, d, cfg["training"], plan["early_stopping"], fd, fi.signature, val,
                                cfg["training"]["step_mode"], log=V.log, train_eval=tre, progress=stat.write)
                if rec["params"] != s["params"]:
                    raise RuntimeError(f"{s['id']}: parameter count {rec['params']} != spec {s['params']}")
            else:
                V.log(f"fold {f['fold']} {s['id']}: finished fit of the same signature reused")
            sec = rec["seconds_total"]
            stat.done.append({"fold": f["fold"], "id": s["id"], "epochs": rec["epochs_done"],
                              "best_epoch": rec["best_epoch"], "J": rec["best_validation"]["J"], "seconds": sec,
                              "epoch_row_s": sec / rec["epochs_done"] / rec["support_rows"]})
            stat.cur = {}
            stat.write()
            torch.cuda.empty_cache()
        del d, fi, val, tre
        torch.cuda.empty_cache()
    times["fits_wall_s"] = time.perf_counter() - t0 - times["data_s"] - times["references_s"]
    times["total_wall_s"] = time.perf_counter() - t0
    times["t_end"] = V.now()
    atomic_write_json(times, rd / "times.json")
    out = aggregate(cfg, rd, plan["specs"], plan["folds"])
    if plan["joint"]:
        jo = joint_comparison(cfg, stage)
        V.log(f"joint comparison {'+'.join(jo['stages'])}: {jo['n_configs']} configs, {jo['n_pairs']} model-fold "
              f"pairs; leader {jo['ranking'][0]['id']} mean J {jo['ranking'][0]['J_mean']:.4f}")
    if plan["final"]:
        stat.phase = "final_summary"
        stat.write()
        fo = final_comparison(cfg, stage, in_run=True)
        V.log(f"final summary {'+'.join(fo['stages'])}: {fo['n_configs']} configs, {fo['n_pairs']} model-fold pairs; "
              f"winner by the fixed rule {fo['winner']['id']} mean J {fo['winner']['J_mean']:.7f}")
    stat.phase = "complete"
    stat.write()
    V.log(f"stage {stage} complete: {plan['n_fits']} fits; leader of the stage {out['ranking'][0]['id']} "
          f"mean J {out['ranking'][0]['J_mean']:.4f}. The next stage is NOT started.")
    return out


def run_compare(cfg: dict, threads: int) -> None:
    """Every approved config x fold from scratch with early stopping, then the per-config mean validation J."""
    import torch
    from .es import fit_es
    from .train import TrainData
    ok, miss = approved(cfg)
    if not ok:
        raise SystemExit(f"--compare refused: the user has not approved {miss} (configs/{CONFIG.name} approval)")
    rd = run_dir(cfg, "compare") / cfg["approval"]["run_label"]
    grid = DevGrid(cfg)
    feat = DevFeatures(cfg, grid)
    from .inputs import audit
    au = audit(feat)
    folds = folds_of(cfg)
    sizes = cfg["approval"]["sizes"]
    sp = [s for s in specs(cfg, len(feat.names)) if s["size"] in sizes]
    es = cfg["early_stopping"]
    atomic_write_json({"t": V.now(), "folds": folds, "specs": sp, "early_stopping": es, "audit_ok": au["ok"],
                       "config_sha256": C.sha(CONFIG)}, rd / "plan.json")
    for f in folds:
        fi = FoldInputs(cfg, grid, feat, f, run_dir(cfg, "references"), threads)
        atomic_write_json(fi.counts, rd / f"fold{f['fold']}" / "inputs.json")
        d = TrainData(fi.Xn, fi.rows, fi.y, "cuda")
        val, tre = fi.validate_fn(grid, d.X), fi.train_eval_fn(grid, d.X)
        for s in sp:
            fd = rd / f"fold{f['fold']}" / s["id"]
            if (fd / "train.json").exists() and json.loads((fd / "train.json").read_text()).get("complete"):
                continue
            V.log(f"fold {f['fold']} {s['id']}")
            recipe = {k: s[k] for k in ("id", "family", "L", "size", "width")}
            _, rec = fit_es(recipe, d, cfg["training"], es, fd, fi.signature, val, cfg["training"]["step_mode"],
                            log=V.log, train_eval=tre)
            torch.cuda.empty_cache()
        del d
        torch.cuda.empty_cache()
    aggregate(cfg, rd, sp, folds)


def aggregate(cfg: dict, rd: Path, sp: list[dict], folds: list[dict]) -> dict:
    """Per config: mean validation J over the folds (equal, disjoint blocks), with every fold's result and the
    spread; ties: lower mean L_position, higher mean F1_TOL5, fewer parameters, shorter window, stable id."""
    rows = []
    for s in sp:
        per = []
        for f in folds:
            r = json.loads((rd / f"fold{f['fold']}" / s["id"] / "train.json").read_text())
            bv = r["best_validation"]
            per.append({"fold": f["fold"], "J": bv["J"], "L_position": bv["L_position"], "F1_TOL5": bv["F1_TOL5"],
                        "best_epoch": r["best_epoch"], "epochs": r["epochs_done"],
                        "stop_reason": r["stopping"]["stop_reason"]})
        J = np.array([p["J"] for p in per])
        rows.append({"id": s["id"], "family": s["family"], "W": s["L"], "size": s["size"], "params": s["params"],
                     "J_mean": float(J.mean()), "J_sd": float(J.std(ddof=1)) if len(J) > 1 else None,
                     "J_min": float(J.min()), "J_max": float(J.max()),
                     "L_position_mean": float(np.mean([p["L_position"] for p in per])),
                     "F1_TOL5_mean": float(np.mean([p["F1_TOL5"] for p in per])), "folds": per})
    rows.sort(key=lambda r: (r["J_mean"], r["L_position_mean"], -r["F1_TOL5_mean"], r["params"], r["W"], r["id"]))
    out = {"t": V.now(), "rule": cfg["selection"]["rule"], "ranking": rows,
           "note": "development validation only; no final refit, no holdout"}
    atomic_write_json(out, rd / "comparison.json")
    return out


def status(cfg: dict) -> dict:
    ok, miss = approved(cfg)
    root = C.ROOT / cfg["run"]["root"]
    stages = {}
    for nm, st in cfg.get("stages", {}).items():
        if not isinstance(st, dict):
            continue
        sp = root / "compare" / str(st.get("run_label"))
        s = {"approved": st.get("approved") is True, "runnable": nm in STAGE_ALLOWED, "n_fits": st.get("n_fits")}
        if (sp / "status.json").exists():
            j = json.loads((sp / "status.json").read_text())
            s.update({k: j.get(k) for k in ("t", "pid", "phase", "done", "total", "active", "eta_s_mean_epochs",
                                            "eta_s_cap_epochs", "elapsed_s")})
        stages[nm] = s
    return {"protocol_version": cfg["protocol_version"], "general_compare_approved": ok, "missing_approval": miss,
            "stages": stages,
            "profiles": sorted(p.name for p in (root / "profile").glob("*")) if (root / "profile").exists() else [],
            "compare_runs": sorted(p.name for p in (root / "compare").glob("*")) if (root / "compare").exists() else []}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for a in ("plan", "profile", "compare"):
        ap.add_argument(f"--{a}", action="store_true")
    ap.add_argument("--stage", default=None, help="run ONE approved stage (stage1 .. stage4); never the next one")
    ap.add_argument("--joint", default=None, help="rebuild the joint comparison of a finished stage (read only)")
    ap.add_argument("--final", default=None, help="rebuild the final summary of a finished stage (stage4; read only)")
    ap.add_argument("--stage-plan", default=None, help="print the validated plan of a stage (nothing is computed)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--profile-id", default=None)
    a = ap.parse_args(argv)
    cfg = load_config()
    if a.stage and (a.plan or a.profile or a.compare):
        raise SystemExit("--stage runs alone")
    if a.stage_plan:
        n_feat = len(json.loads((C.ROOT / json.loads((C.ROOT / cfg["inputs"]["v1_run"] / "plan.json").read_text())
                                 ["oracles"][cfg["features"]["feature_set"]]["features_spec"]).read_text())["columns"])
        p = stage_plan(cfg, a.stage_plan, n_feat)
        print(json.dumps({"stage": p["stage"], "n_fits": p["n_fits"], "early_stopping": p["early_stopping"],
                          "specs": [{k: s[k] for k in ("id", "family", "L", "size", "width", "params")}
                                    for s in p["specs"]],
                          "folds": [[f["fold"], f["train_utc"], f["valid_utc"]] for f in p["folds"]]}, indent=1))
        return 0
    if a.final:
        fo = final_comparison(cfg, a.final)
        print(json.dumps([{k: r[k] for k in ("id", "stage", "J_mean", "J_sd")} for r in fo["ranking"]], indent=1))
        return 0
    if a.joint:
        jo = joint_comparison(cfg, a.joint)
        print(json.dumps([{k: r[k] for k in ("id", "stage", "J_mean", "J_sd")} for r in jo["ranking"]], indent=1))
        return 0
    if not (a.plan or a.profile or a.compare or a.stage):
        print(json.dumps(status(cfg), indent=1))
        return 0
    if a.stage:
        from ...featgen.campaign4 import high_qos
        high_qos()
        run_stage(cfg, a.stage, a.threads)
        return 0
    from ...featgen.campaign4 import high_qos
    high_qos()
    if a.profile:
        from .profile_es import run as run_profile
        run_profile(cfg, a.profile_id)
    if a.plan:
        from .plan_es import build
        print(build(cfg))
    if a.compare:
        run_compare(cfg, a.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
