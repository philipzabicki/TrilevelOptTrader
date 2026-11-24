"""Minute features of a trilevel study trial as part of the agent observation (Polars / NumPy).

    python -m trilevel_v1.rl.features winner                      # which trial wins and why
    python -m trilevel_v1.rl.features build --variant t221 --fragment btc_20260701
    python -m trilevel_v1.rl.features build --variant base25 --fragment btc_20260701

Variants
  * ``t<NN>``   BASE+ of that trial of trilevel_full_oracle_v4: the repaired BASE25 (base-2.1-mc, seed 37) plus the
                columns of its accepted generator configurations, read from the study's feature store by path and
                sha256 (the evaluation files its July Student used; no generator is run here).
  * ``base25``  the 25 BASE columns alone: reference for a later comparison.
Both are standardised with the trial's *calibration* scaler (students.market_only.prep: median imputation, mean /
sd), fitted on Student training rows before 2026-06-02, i.e. strictly before every fragment of July 2026. The refit
scaler is not used: its rows reach 2026-07-02 and would carry statistics of the fragment day.

Availability (checked, ``checks`` in the table meta): row r (minute [m, m+1)) is usable from
``avail_ns[r] = max(decision_time[r], cummax(row_available_at)[:r+1])``: the minute must be closed (decision_time =
m + 1 min + history_availability_lag_s, 0 s ASSUMED in base-1.0) and every earlier repaired gap must be known
(generators read all earlier rows). An observation taken at time t uses the last row with avail_ns <= t. For the
generator columns the training-time store file (computed with data only up to 2026-06-02) must equal the evaluation
file on every row it holds: later data did not change an earlier value. The holdout (>= 2026-08-01) is never read.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from . import data as rldata

MAIN_ROOT = Path(os.environ.get("TRILEVEL_MAIN_ROOT", rldata.WT_ROOT.parent / "TrilevelOptTrader"))
STUDY = Path("data/results/trilevel/trilevel_full_oracle_v4")
BASE_DIR = Path("data/results/base/base-2.1-mc/seed=37")
NS_MIN = 60 * rldata.NS
SCHEMA = "rl-features-1.0"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _j(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def winner(root: Path = MAIN_ROOT) -> dict:
    """Winning trial = the study's recorded selection (student_selection.json), cross-checked against trials.json:
    highest objective among COMPLETE trials, where the objective is the Student's July replay log equity ratio after
    costs (`Y`) except where the user's 2026-11-19 rule replaced it (`objective_Y` = -1 for an exactly zero Oracle
    July return)."""
    st = root / STUDY
    sel = _j(st / "student_selection.json")
    tr = _j(st / "trials.json")["trials"]
    done = [t for t in tr if t.get("state") == "COMPLETE"]
    obj = lambda t: t["objective_Y"] if t.get("objective_Y") is not None else t["Y"]  # noqa: E731
    best = max(done, key=lambda t: (obj(t), -t["number"]))
    raw = max(done, key=lambda t: (t["Y"], -t["number"]))
    if best["name"] != sel["selected"]:
        raise RuntimeError(f"trials.json winner {best['name']} != student_selection.json {sel['selected']}")
    return {"trial": best["name"], "teacher_id": best["teacher_id"], "objective": obj(best), "Y": best["Y"],
            "objective_name": sel["objective"], "objective_policy": sel["objective_policy"],
            "n_complete": len(done),
            "best_raw_Y": {"trial": raw["name"], "Y": raw["Y"], "objective_Y": raw.get("objective_Y"),
                           "oracle_july_X": raw["X"]},
            "basis": "Student July replay (2026-07-02..2026-08-01, after fees and funding) log equity ratio; "
                     "objective_Y = -1 where the Oracle's July return is exactly zero (user rule 2026-11-19)"}


def _trial_sources(root: Path, trial: str) -> dict:
    st = root / STUDY
    t = next(x for x in _j(st / "trials.json")["trials"] if x["name"] == trial)
    td = st / "teachers" / t["teacher_id"]
    sel = _j(td / "fold0" / "features" / "selected_features.json")
    refit = _j(td / "final_refit.json")
    scaler = _j(td / "calibration" / "scaler.json")
    return {"trial": t, "dir": td, "selected": sel, "refit": refit, "scaler": scaler}


def _base(root: Path) -> tuple[pl.DataFrame, dict]:
    man = _j(root / BASE_DIR / "manifest.json")
    p = root / BASE_DIR / "base25.parquet"
    if _sha(p) != man["sha256"]:
        raise RuntimeError("base25.parquet differs from its manifest")
    cols = ["minute_start", "decision_time", "row_available_at", "features_available", *man["feature_columns"]]
    df = pl.read_parquet(p, columns=cols)
    if df.height != man["rows"] or df["minute_start"].max() >= rldata.HOLDOUT_START:
        raise RuntimeError("BASE rows / range")
    return df, man


def build(variant: str, start: dt.datetime, end: dt.datetime, root: Path = MAIN_ROOT, trial: str | None = None) -> dict:
    """Feature table for decisions in [start, end): rows from one hour before `start` (observation delay and the
    one-minute availability lag need earlier rows)."""
    rldata._guard(start, end)
    trial = trial or (variant if variant.startswith("t") else None)
    if trial is None:
        raise ValueError("base25 needs --trial (its scaler comes from the trial's calibration)")
    src = _trial_sources(root, trial)
    base, bman = _base(root)
    n = base.height
    t_dec = base["decision_time"].dt.epoch("ns").to_numpy()
    t_av = base["row_available_at"].dt.epoch("ns").to_numpy()
    avail = np.maximum(t_dec, np.maximum.accumulate(t_av))
    names = list(bman["feature_columns"])
    blocks = [base.select([pl.col(c).cast(pl.Float64) for c in names]).to_numpy()]
    gen_checks = []
    if variant != "base25":
        for a, s in zip(src["selected"]["accepted"], src["refit"]["feature_sources"]):
            ev = root / s["evaluation_file"]
            if _sha(ev) != s["evaluation_sha256"]:
                raise RuntimeError(f"{ev}: changed after the Student used it")
            z = pl.read_parquet(ev)
            if z.columns != list(a["columns"]) or z.height != n:
                raise RuntimeError(f"{ev}: columns / rows differ from the selection / BASE grid")
            zt = pl.read_parquet(root / s["training_file"])
            k = zt.height
            same = all(np.array_equal(zt[c].to_numpy().astype(np.float64), z[c].to_numpy()[:k].astype(np.float64),
                                      equal_nan=True) for c in z.columns)
            gen_checks.append({"generator": a["generator"], "key": a["key"], "training_rows": k,
                               "evaluation_rows": z.height, "training_prefix_equal": bool(same)})
            if not same:
                raise RuntimeError(f"{ev}: later data changed rows known at the training cutoff (not causal)")
            blocks.append(z.to_numpy().astype(np.float64))
            names += list(a["columns"])
        if names != list(src["selected"]["final_columns"]):
            raise RuntimeError("assembled columns differ from the trial's final_columns")
    X = np.column_stack(blocks)
    sc = src["scaler"]
    idx = [sc["columns"].index(c) for c in names]
    from trilevel_v1.students.market_only import prep
    pp = {k: np.asarray(sc[k])[idx] for k in ("median", "mean", "scale")}
    ms = base["minute_start"].dt.epoch("ns").to_numpy()
    lo = int(start.timestamp() * rldata.NS) - 60 * NS_MIN
    hi = int(end.timestamp() * rldata.NS)
    keep = (ms >= lo) & (ms < hi)
    Xs = prep.apply(X[keep], pp)
    out = {"minute_start_ns": ms[keep], "avail_ns": avail[keep], "X": Xs,
           "features_available": base["features_available"].to_numpy()[keep]}
    if not (np.diff(out["avail_ns"]) >= 0).all():
        raise RuntimeError("availability times not monotone")
    if not (out["avail_ns"] >= out["minute_start_ns"] + NS_MIN).all():
        raise RuntimeError("a row would be available before its minute closes")
    meta = {"schema": SCHEMA, "variant": variant, "trial": trial, "teacher_id": src["trial"]["teacher_id"],
            "columns": names, "n_columns": len(names), "rows": int(keep.sum()),
            "range_utc": [start.isoformat(), end.isoformat()], "base": {k: bman[k] for k in ("schema_version", "sha256", "base_key")},
            "scaler": {"source": str(src["dir"].relative_to(root) / "calibration" / "scaler.json"), "sha": sc.get("sha"),
                       "fit_rows": sc["n_rows"], "fit_until_utc": "2026-06-02T00:00:00Z (calibration train end)"},
            "generator_checks": gen_checks,
            "availability_rule": "avail = max(decision_time, cummax(row_available_at)); observation at t uses the "
                                 "last row with avail <= t; history_availability_lag_s = 0 (ASSUMED in base-1.0)",
            "rows_with_late_repair": int((out["avail_ns"] > out["minute_start_ns"] + NS_MIN).sum())}
    return {"arrays": out, "meta": meta}


def out_dir(variant: str, fragment: str) -> Path:
    return rldata.RL_ROOT / "features" / variant / fragment


def save(tab: dict, variant: str, fragment: str) -> Path:
    from hlhist.array_cache import write_npz
    d = out_dir(variant, fragment)
    d.mkdir(parents=True, exist_ok=True)
    if not write_npz(d / "features.npz", tab["arrays"]):
        raise OSError("features.npz not written")
    tab["meta"]["sha256"] = _sha(d / "features.npz")
    (d / "meta.json").write_text(json.dumps(tab["meta"], indent=1), encoding="utf-8")
    return d


class FeatureTable:
    """Lookup of the standardised feature row known at an observation time."""

    def __init__(self, variant: str, fragment: str):
        d = out_dir(variant, fragment)
        self.meta = _j(d / "meta.json")
        with np.load(d / "features.npz") as z:
            self.avail = z["avail_ns"]
            self.minute = z["minute_start_ns"]
            self.X = z["X"]
        self.names = list(self.meta["columns"]) + ["feat_row_age_min"]
        self.dim = self.X.shape[1] + 1

    def rows(self, t_obs: np.ndarray) -> np.ndarray:
        r = np.searchsorted(self.avail, t_obs, side="right") - 1
        if (r < 0).any():
            raise ValueError("observation before the first available feature row")
        return r

    def lookup(self, t_obs: np.ndarray) -> np.ndarray:
        r = self.rows(t_obs)
        age = ((t_obs - self.avail[r]) / NS_MIN).astype(np.float32)[:, None]
        return np.concatenate([self.X[r], age], axis=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.features")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("winner")
    b = sub.add_parser("build")
    b.add_argument("--variant", required=True, help="t<NN> (trial BASE+) or base25")
    b.add_argument("--trial", help="trial whose calibration scaler standardises base25 (default: the variant)")
    b.add_argument("--fragment", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "winner":
        print(json.dumps(winner(), indent=1))
        return 0
    _, fmeta = rldata.load_fragment(a.fragment)
    tab = build(a.variant, rldata._utc(fmeta["start"]), rldata._utc(fmeta["end"]), trial=a.trial)
    print(save(tab, a.variant, a.fragment))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
