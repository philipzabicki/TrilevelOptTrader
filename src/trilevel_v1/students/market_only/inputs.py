"""Market inputs of the market-only Student (docs/student_market_only_contract.md §3, §6).

Grids   the calibration grid [2025-03-22 10:48, 2026-08-01) (feature warm-up = its first 43 200 rows, training rows
        after it) and the holdout grid [2026-08-01, 2026-11-03), contiguous minutes; global row = calibration row,
        holdout row r = global row n_cal + r. Prices / executable opens / minute numbers are market data.
Features one frozen BASE+ feature set of the feature campaign d511f4fafd7e (development table + the holdout continued
        from the saved end-of-development generator states, students/pilot.market_matrices). The feature set is
        addressed by the Oracle id it was selected for: the id is a path, never a value inside X.
Nothing in this module reads a reference, a teacher table, K, h_min, epsilon or an account."""
from __future__ import annotations

import json
import re
import time

import numpy as np

from .. import common as C

FORBIDDEN_NAME = re.compile(r"(^ctx_|budget|slot|hold|oracle|teacher|equity|cash|position|reach|legal|forced|"
                            r"epsilon|^eps|h_min|^k_|_k$|q_log|qlog|advantage|optimum|entry|trade_idx)", re.I)
FORBIDDEN_PARAM = re.compile(r"(^f$|^k$|h_min|epsilon|^eps$|budget|oracle|teacher|slot|hold|reach|legal)", re.I)


class Grids:
    """Calibration and holdout minute grids (oracle_budget.Grid, mtm_v2) with their horizons."""

    def __init__(self, cfg: dict):
        from ...market import load_frozen
        from ..teacher import calibration_grid, eval_grid
        t0 = time.perf_counter()
        P = cfg["periods"]
        m = load_frozen()
        if m.index_of(C.iso_to_ns(P["history"][0])) != 0:
            raise RuntimeError("history start != first frozen minute")
        _, hz_c, g_c = calibration_grid(m)
        cfg2 = json.loads((C.ROOT / cfg["inputs"]["v2_config"]).read_text())
        _, hz_e, g_e = eval_grid(cfg2)
        del m
        tc, te = hz_c.m.t_ns, hz_e.m.t_ns
        if int(tc[0]) != C.iso_to_ns(P["history"][0]) or int(tc[-1]) + 60_000_000_000 != C.iso_to_ns(P["train"][1]):
            raise RuntimeError("calibration grid bounds")
        if int(te[0]) != C.iso_to_ns(P["holdout"][0]) or int(te[-1]) + 60_000_000_000 != C.iso_to_ns(P["holdout"][1]):
            raise RuntimeError("holdout grid bounds")
        self.hz = {"train": hz_c, "holdout": hz_e}
        self.g = {"train": g_c, "holdout": g_e}
        self.offset = {"train": 0, "holdout": int(g_c.n)}
        self.minutes = {k: (hz.m.t_ns // 60_000_000_000).astype(np.int64) for k, hz in self.hz.items()}
        allm = np.concatenate([self.minutes["train"], self.minutes["holdout"]])
        if not np.array_equal(np.diff(allm), np.ones(len(allm) - 1, np.int64)):
            raise RuntimeError("global minutes not contiguous")
        self.warm = int(P["warmup_minutes"])
        if int(self.minutes["train"][self.warm]) * 60_000_000_000 != C.iso_to_ns(P["train"][0]):
            raise RuntimeError("training start != history start + warm-up")
        self.n_global = int(g_c.n + g_e.n)
        self.seconds = time.perf_counter() - t0

    def period_rows(self, p: str) -> tuple[int, int]:
        """(first decision row r0, L) of the evaluated range of period p (rows of the period)."""
        return (self.warm if p == "train" else 0), int(self.g[p].L)


class Features:
    """The global market matrix of one frozen feature set (float64, +-inf -> NaN) and its column provenance."""

    def __init__(self, cfg: dict, grids: Grids, feature_set: str):
        from .. import pilot as PI
        from .. import pipeline as PL
        t0 = time.perf_counter()
        cfg1 = C.load_config()
        plan1 = json.loads((C.ROOT / cfg["inputs"]["v1_run"] / "plan.json").read_text())
        sh = PL.Shared.get(cfg1)
        if sh.i0 != grids.g["train"].n or sh.i1 != grids.n_global:
            raise RuntimeError("shared feature grid != calibration + holdout grids")
        if int(sh.warm) != grids.warm:
            raise RuntimeError("warm-up minutes")
        if not np.array_equal(sh.ohlcv["minute_start_ns"] // 60_000_000_000,
                              np.concatenate([grids.minutes["train"], grids.minutes["holdout"]])):
            raise RuntimeError("feature grid minutes != market grid minutes")
        po = plan1["oracles"][feature_set]
        self.feature_set = feature_set
        self.spec_path = po["features_spec"]
        self.spec_sha256 = po["features_spec_sha256"]
        self.spec = json.loads((C.ROOT / self.spec_path).read_text())
        mm = PI.market_matrices(feature_set, cfg1, plan1, sh)
        self.names = list(mm["names"])
        self.X = np.ascontiguousarray(np.vstack([mm["Xdev"], mm["Xev"]]))
        self.X[np.isinf(self.X)] = np.nan
        self.base_names = list(sh.base_names)
        self.seconds = time.perf_counter() - t0

    def sha(self) -> str:
        import hashlib
        return hashlib.sha256(np.ascontiguousarray(self.X).tobytes()).hexdigest()[:16]

    def provenance(self) -> list[dict]:
        """Column -> source (BASE core / extension, generator family + parameters)."""
        bc = json.loads((C.ROOT / "configs" / "base_features.json").read_text())
        core = set(bc["core_feature_columns"])
        gen_cols = {}
        for g in self.spec["generators"]:
            for c in g.get("columns", []):
                gen_cols[c] = g
        out = []
        for c in self.names:
            if c in self.base_names:
                out.append({"column": c, "source": "BASE", "group": "core" if c in core else "base-1.0"})
            else:
                g = gen_cols.get(c)
                fam = g["family"] if g else next((gg["family"] for gg in self.spec["generators"]
                                                  if c.lower().startswith(gg["family"].lower())), None)
                out.append({"column": c, "source": "generator", "family": fam,
                            "params": (g or {}).get("params") if g else None})
        return out


def audit(feat: Features) -> dict:
    """Input audit (contract §4): every column is BASE or a market generator; no column name / generator parameter
    names an Oracle / account / teacher quantity. Raises on a violation."""
    bad_cols = [c for c in feat.names if FORBIDDEN_NAME.search(c)]
    bad_params = []
    for g in feat.spec["generators"]:
        for k in g["params"]:
            if FORBIDDEN_PARAM.search(k):
                bad_params.append(f"{g['family']}.{k}")
    fams = {}
    for g in feat.spec["generators"]:
        fams[g["family"]] = fams.get(g["family"], 0) + len(g.get("columns", []))
    n_base = sum(1 for c in feat.names if c in feat.base_names)
    out = {"feature_set": feat.feature_set, "spec": feat.spec_path, "spec_sha256": feat.spec_sha256,
           "n_columns": len(feat.names), "n_base": n_base, "generator_columns": fams,
           "columns": feat.names, "forbidden_column_names": bad_cols, "forbidden_generator_params": bad_params,
           "generators": [{"family": g["family"], "params": g["params"]} for g in feat.spec["generators"]],
           "account_columns_in_X": 0, "ok": not bad_cols and not bad_params}
    if not out["ok"]:
        raise RuntimeError(f"input audit failed: {bad_cols} {bad_params}")
    return out
