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
    a = cfg.get("approval", {})
    miss = [k for k in ("folds", "sizes", "early_stopping", "budget") if not a.get(k)]
    return (not miss), miss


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
    return {"protocol_version": cfg["protocol_version"], "approved": ok, "missing_approval": miss,
            "profiles": sorted(p.name for p in (root / "profile").glob("*")) if (root / "profile").exists() else [],
            "compare_runs": sorted(p.name for p in (root / "compare").glob("*")) if (root / "compare").exists() else []}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for a in ("plan", "profile", "compare"):
        ap.add_argument(f"--{a}", action="store_true")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--profile-id", default=None)
    a = ap.parse_args(argv)
    cfg = load_config()
    if not (a.plan or a.profile or a.compare):
        print(json.dumps(status(cfg), indent=1))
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
