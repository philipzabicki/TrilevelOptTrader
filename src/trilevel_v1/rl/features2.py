"""Shared RL feature table on the Monte Carlo repair v2 input (schema rl-features-2.0, user instruction 2026-11-24).

    python -m trilevel_v1.rl.features2 rank                 # top 1 / top 2 trials (fixed before any column is built)
    python -m trilevel_v1.rl.features2 build                # BASE25 base-2.2-mc + generator columns of both trials
    python -m trilevel_v1.rl.features2 check                # reproduce the stored v1 columns with the same pipeline

Contents (one table, every minute of the frozen repair range 2025-03-22 10:48 -> 2026-11-03, holdout included so the
final test can observe its own minutes; nothing is fitted on it):
  * BASE25 ``base-2.2-mc`` (repair v2, seed 37) once. The stored development artifact covers rows < 2026-08-01; the
    same code (base25mc.frame_mc on the v2 view) is run over the whole range and its development prefix must equal the
    stored base-2.2-mc file bit for bit.
  * the accepted generator configurations of the top-1 and top-2 trials (``rank``), recomputed with featgen.gen3 on
    the v2 OHLCV (repaired minutes are normal values, as in base25mc.load_ohlcv_mc). A configuration that is identical in
    both trials (same family and canonical parameters = same gen3 key) is added once; a generator with different
    parameters keeps both versions.
  * raw values (float64), the repair flag ``synthetic`` per minute (diagnostics, never a policy input) and the
    availability time of every row (v2: the decision time = minute end; no repaired minute waits for its anchor).
Standardisation is NOT stored: every evaluation block fits its own scaler on its training rows (``fit_scaler``) and
the final training fits one on all rows before the holdout.

Causality: every generator column is also computed on the development rows alone; its prefix must be identical to the
whole-range column (later minutes, including the holdout, never change an earlier value). Repaired minutes are not
causal in v2 (their calibration saw the whole history, user decision 2026-11-24); they are flagged.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from . import data as rldata
from . import features as RF

SCHEMA = "rl-features-2.0"
SEED = 37
FULL_END = "2026-11-03T00:00:00Z"
OUT = rldata.RL_ROOT / "features2"
RANK_FILE = Path("reports/rl_window_hpo_v1/trials_top2.json")
NS_MIN = 60 * rldata.NS


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _sha_arr(*arrs) -> str:
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------------------------- ranking
def rank(root: Path = RF.MAIN_ROOT) -> dict:
    """Top 1 and top 2 trials of trilevel_full_oracle_v4 by the Student's result after costs (`Y`: log equity ratio of
    the Student's July 2026-07-02..08-01 replay after fees and funding, one basis for every trial), among COMPLETE
    trials whose Oracle July return `X` is not exactly zero (user rule: such trials are left out of the ranking)."""
    st = root / RF.STUDY
    tr = _j(st / "trials.json")["trials"]
    done = [t for t in tr if t.get("state") == "COMPLETE"]
    zero = sorted((t["name"] for t in done if t["X"] == 0.0), key=lambda n: int(n[1:]))
    ok = sorted((t for t in done if t["X"] != 0.0), key=lambda t: (-t["Y"], t["number"]))
    top = [{"rank": i + 1, "trial": t["name"], "teacher_id": t["teacher_id"], "student_Y": t["Y"],
            "oracle_july_X": t["X"]} for i, t in enumerate(ok[:2])]
    return {"schema": "rl-trials-top2-1.0", "study": str(RF.STUDY).replace("\\", "/"),
            "basis": "Y = log(Student equity end / start) of the July replay 2026-07-02..2026-08-01 after fees and "
                     "funding (trials.json `Y`, the same field for every trial); X = Oracle July log return",
            "excluded_zero_oracle": zero, "n_complete": len(done), "n_ranked": len(ok), "top": top,
            "next": [{"trial": t["name"], "student_Y": t["Y"], "oracle_july_X": t["X"]} for t in ok[2:5]],
            "fixed_utc": dt.datetime.now(dt.timezone.utc).isoformat()}


def top_trials() -> list[dict]:
    if not RANK_FILE.exists():
        raise FileNotFoundError(f"{RANK_FILE}: run `rank` first (the trials are fixed before the columns are built)")
    return _j(RANK_FILE)["top"]


# ------------------------------------------------------------------------------------------- inputs
def v2_inputs(end: str = FULL_END) -> tuple[pl.DataFrame, dict, dict]:
    """BASE25 base-2.2-mc frame and the generator OHLCV on the v2 view, rows [base start, end)."""
    from trilevel_v1 import base25 as b25
    from trilevel_v1 import base25mc as bm1
    from trilevel_v1 import base25mc2 as b2
    from trilevel_v1 import base_features as bf
    from trilevel_v1 import repair_mc2 as rm2
    cfg = b2.load_config()
    view, rman = rm2.load_view(SEED, end=end)
    view = view.filter(pl.col("minute_start") >= bf.utc(cfg["range"]["start"]))
    fund = b25.funding_dev({"range": {"end": end}})
    bs, hs = bf.BaseState(code_id=bf.code_id()), b25.HTFState()
    base = bm1.frame_mc(view, bs, hs, fund, bf.load_config(), rm2.load_config())
    ok = ((pl.col("status") == "trades") & (pl.col("quality") == "valid") & (pl.col("origin") == "observed")
          & (pl.col("low") > 0) & (pl.col("low") <= pl.min_horizontal("open", "close"))
          & (pl.max_horizontal("open", "close") <= pl.col("high")) & (pl.col("volume_btc") >= 0))
    v = view.with_columns(_ok=ok.fill_null(False), _syn=(pl.col("origin") == "synthetic"))
    use = pl.col("_ok") | pl.col("_syn")
    ohlcv = {"minute_start_ns": v["minute_start"].dt.epoch("ns").to_numpy(), "valid": v["_ok"].to_numpy(),
             "synthetic": v["_syn"].to_numpy()}
    for src, dst in (("open", "open"), ("high", "high"), ("low", "low"), ("close", "close"), ("volume_btc", "volume")):
        ohlcv[dst] = v.select(pl.when(use).then(pl.col(src)).otherwise(None)).to_series().cast(pl.Float64) \
            .fill_null(np.nan).to_numpy().copy()
    info = {"repair_version": rman["version"], "repair_view_key": rman["view_key"],
            "repair_view_sha256": rman["view_sha256"], "repair_code_id": rman["code_id"], "base_code_id": b2.code_id()}
    return base, ohlcv, info


def accepted(trial: dict, root: Path = RF.MAIN_ROOT) -> list[dict]:
    td = root / RF.STUDY / "teachers" / trial["teacher_id"]
    return _j(td / "fold0" / "features" / "selected_features.json")["accepted"]


def union_configs(trials: list[dict], root: Path = RF.MAIN_ROOT) -> list[dict]:
    from trilevel_v1.featgen import gen3
    out, seen = [], {}
    for t in trials:
        for k, a in enumerate(accepted(t, root)):
            key = gen3.key(a["family"], a["params"])
            canon = json.dumps(gen3.canonical(a["family"], a["params"]), sort_keys=True)
            if key in seen:
                if seen[key]["canonical"] != canon:
                    raise RuntimeError(f"gen3 key collision {key}")
                seen[key]["trials"].append({"trial": t["trial"], "position": k, "generator": a["generator"]})
                continue
            if list(a["columns"]) != gen3.column_names(a["family"], a["params"]):
                raise RuntimeError(f"{t['trial']} {key}: stored columns differ from gen3.column_names")
            rec = {"family": a["family"], "key": key, "params": a["params"], "canonical": canon,
                   "columns": list(a["columns"]),
                   "trials": [{"trial": t["trial"], "position": k, "generator": a["generator"]}]}
            seen[key] = rec
            out.append(rec)
    return out


# ---------------------------------------------------------------------------------------------- build
def check_v1(root: Path = RF.MAIN_ROOT, log=print) -> dict:
    """The pipeline (gen3.make(...).run on the repaired OHLCV) reproduces the v1 evaluation columns both trials' Students
    used: run it on the v1 development input and compare with the stored feature_store_eval files."""
    from trilevel_v1 import base25mc as bm1
    from trilevel_v1 import repair_mc as rm1
    from trilevel_v1.featgen import gen3
    saved = rm1.REPO
    rm1.REPO = root          # the v1 view lives in the main checkout (read only)
    try:
        oh = bm1.load_ohlcv_mc(SEED)
    finally:
        rm1.REPO = saved
    cols = {k: oh[k] for k in ("open", "high", "low", "close", "volume")}
    res = []
    for t in top_trials():
        td = root / RF.STUDY / "teachers" / t["teacher_id"]
        srcs = _j(td / "final_refit.json")["feature_sources"]
        for a, s in zip(accepted(t, root), srcs):
            z = pl.read_parquet(root / s["evaluation_file"]).to_numpy().astype(np.float64)
            x = gen3.make(a["family"], a["params"]).run(cols)
            eq = bool(z.shape == x.shape and np.array_equal(z, x, equal_nan=True))
            res.append({"trial": t["trial"], "family": a["family"], "key": gen3.key(a["family"], a["params"]),
                        "rows": int(x.shape[0]), "equal": eq})
            log(json.dumps(res[-1]))
    out = {"rows": res, "all_equal": all(r["equal"] for r in res)}
    (OUT / "check_v1.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "check_v1.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def build(root: Path = RF.MAIN_ROOT, log=print) -> dict:
    from trilevel_v1 import base25mc2 as b2
    from trilevel_v1.featgen import gen3
    from hlhist.array_cache import write_npz
    t0 = time.perf_counter()
    trials = top_trials()
    base, oh, info = v2_inputs(FULL_END)
    n = base.height
    ms = base["minute_start"].dt.epoch("ns").to_numpy()
    if not np.array_equal(ms, oh["minute_start_ns"]):
        raise RuntimeError("BASE grid != OHLCV grid")
    if not (np.diff(ms) == NS_MIN).all():
        raise RuntimeError("minute grid not continuous")
    # BASE25: development prefix == stored base-2.2-mc (bit for bit)
    bman = _j(b2.out_dir(SEED) / "manifest.json")
    stored = pl.read_parquet(b2.out_dir(SEED) / "base25.parquet")
    k = stored.height
    names_b = list(b2.FEATURES)
    xb = base.select([pl.col(c).cast(pl.Float64) for c in names_b]).fill_null(np.nan).to_numpy()
    xs = stored.select([pl.col(c).cast(pl.Float64) for c in names_b]).fill_null(np.nan).to_numpy()
    base_prefix_equal = bool(np.array_equal(xb[:k], xs, equal_nan=True)
                             and stored["minute_start"].equals(base["minute_start"].head(k))
                             and stored["row_available_at"].equals(base["row_available_at"].head(k)))
    if not base_prefix_equal:
        raise RuntimeError("whole-range BASE25 differs from the stored base-2.2-mc on the development rows")
    dec = base["decision_time"].dt.epoch("ns").to_numpy()
    av = base["row_available_at"].dt.epoch("ns").to_numpy()
    avail = np.maximum(dec, np.maximum.accumulate(av))
    if not (avail == dec).all():
        raise RuntimeError("v2: a row waits beyond its decision time")
    syn = base["synthetic"].to_numpy().astype(bool)
    if not np.array_equal(syn, oh["synthetic"]):
        raise RuntimeError("synthetic flags of BASE and OHLCV differ")
    # generator columns of both trials (identical configurations once)
    confs = union_configs(trials, root)
    cols_full = {k_: oh[k_] for k_ in ("open", "high", "low", "close", "volume")}
    dev_rows = int(np.searchsorted(ms, int(rldata.HOLDOUT_START.timestamp()) * rldata.NS))
    cols_dev = {k_: v[:dev_rows] for k_, v in cols_full.items()}
    blocks, names, prov, checks = [xb], list(names_b), [], []
    for c in names_b:
        prov.append({"column": c, "source": "BASE25", "schema": bman["schema_version"]})
    for c in confs:
        t1 = time.perf_counter()
        x = gen3.make(c["family"], c["params"]).run(cols_full)
        xd = gen3.make(c["family"], c["params"]).run(cols_dev)
        causal = bool(np.array_equal(x[:dev_rows], xd, equal_nan=True))
        checks.append({"family": c["family"], "key": c["key"], "dev_prefix_equal": causal,
                       "s": round(time.perf_counter() - t1, 2)})
        log(json.dumps(checks[-1]))
        if not causal:
            raise RuntimeError(f"{c['family']} {c['key']}: later rows changed the development prefix")
        blocks.append(x.astype(np.float64))
        names += c["columns"]
        for col in c["columns"]:
            prov.append({"column": col, "source": "generator", "family": c["family"], "key": c["key"],
                         "trials": c["trials"]})
    X = np.ascontiguousarray(np.column_stack(blocks))
    if len(set(names)) != len(names):
        raise RuntimeError("duplicate column names")
    OUT.mkdir(parents=True, exist_ok=True)
    arrays = {"minute_start_ns": ms, "avail_ns": avail, "X": X, "synthetic": syn}
    if not write_npz(OUT / "features.npz", arrays):
        raise OSError("features.npz not written")
    meta = {"schema": SCHEMA, "trials": trials, "columns": names, "n_columns": len(names), "rows": int(n),
            "range_utc": [str(base["minute_start"][0]), str(base["minute_start"][-1])],
            "dev_rows": dev_rows, "holdout_rows": int(n - dev_rows),
            "order": "BASE25 (25), then the accepted configurations of the top-1 trial in its selection order, then "
                     "those of the top-2 trial not already present (identical family + canonical parameters)",
            "configurations": [{k_: v for k_, v in c.items() if k_ != "canonical"} for c in confs],
            "provenance": prov, "data_version": {**info, "base_schema": bman["schema_version"],
                                                 "base_dev_sha256": bman["sha256"], "base_dev_key": bman["base_key"]},
            "checks": {"base_dev_prefix_equal": base_prefix_equal, "generators_dev_prefix_equal": checks,
                       "all_rows_available_at_decision": True, "synthetic_rows": int(syn.sum()),
                       "synthetic_rows_dev": int(syn[:dev_rows].sum())},
            "availability_rule": "row of minute m is available from its decision time m + 1 min (history lag 0 s, "
                                 "ASSUMED in base-1.0); repair v2: no row waits for a right anchor",
            "standardisation": "not stored: fit_scaler on the training rows of each evaluation block / of the final "
                               "training (median imputation, mean / sd: students.market_only.prep)",
            "x_sha256": _sha_arr(X), "build_s": round(time.perf_counter() - t0, 1),
            "built_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    meta["sha256"] = RF._sha(OUT / "features.npz")
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(f"features2: {n} rows x {len(names)} columns in {meta['build_s']} s")
    return meta


# --------------------------------------------------------------------------------------------- runtime
class FeatureSource:
    """Raw table + per-block standardisation; windows are built by index (one copy of the table)."""

    def __init__(self, path: Path = OUT):
        self.meta = _j(path / "meta.json")
        with np.load(path / "features.npz") as z:
            self.minute = z["minute_start_ns"]
            self.avail = z["avail_ns"]
            self.X = z["X"]
            self.synthetic = z["synthetic"]
        self.names = list(self.meta["columns"])
        self.F = self.X.shape[1]

    def fit_scaler(self, train_start: dt.datetime, train_end: dt.datetime) -> dict:
        """Scaler fitted on the minutes of [train_start, train_end) (rows available before train_end)."""
        from trilevel_v1.students.market_only import prep
        lo = int(train_start.timestamp()) * rldata.NS
        hi = int(train_end.timestamp()) * rldata.NS
        rows = np.flatnonzero((self.minute >= lo) & (self.avail <= hi))
        pp = prep.fit(self.X, rows)
        pp["range_utc"] = [train_start.isoformat(), train_end.isoformat()]
        pp["sha"] = prep.sha(pp)
        return pp

    def standardised(self, pp: dict) -> np.ndarray:
        from trilevel_v1.students.market_only import prep
        return prep.apply(self.X, pp)

    def rows(self, t_obs: np.ndarray) -> np.ndarray:
        """Last row available at each observation time."""
        r = np.searchsorted(self.avail, np.asarray(t_obs, np.int64), side="right") - 1
        if (r < 0).any():
            raise ValueError("observation before the first available feature row")
        return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.features2")
    ap.add_argument("cmd", choices=["rank", "build", "check"])
    a = ap.parse_args(argv)
    if a.cmd == "rank":
        if RANK_FILE.exists():
            print(RANK_FILE.read_text(encoding="utf-8"))
            return 0
        r = rank()
        RANK_FILE.parent.mkdir(parents=True, exist_ok=True)
        RANK_FILE.write_text(json.dumps(r, indent=1), encoding="utf-8")
        print(json.dumps(r, indent=1))
    elif a.cmd == "check":
        print(json.dumps({"all_equal": check_v1()["all_equal"]}))
    else:
        build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
