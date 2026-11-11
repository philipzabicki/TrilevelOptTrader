"""Preparation stage of the neural f4_h120 campaign: grids, references, the selection action table, training sets,
preprocessing and the contract checks (docs/neural_students_contract.md §2–§4). Everything is written atomically
under <run>/prep and skipped when complete."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json

from .. import common as C
from .. import v2common as V
from . import data as D

PERIODS = ("selection", "validation", "calibration", "benchmark")


class Inputs:
    """Grids of the four periods, the global feature matrix (calibration rows, then benchmark rows), prices and
    references. One instance per process; nothing here is fitted."""

    def __init__(self, cfg: dict, run_dir: Path, threads: int = 16):
        from ...market import horizon, load_frozen
        from ... import oracle_budget as ob
        from .. import pilot as PI
        from .. import pipeline as PL
        from ..teacher import calibration_grid, eval_grid
        self.cfg, self.rd, self.threads = cfg, Path(run_dir), threads
        self.pdir = self.rd / "prep"
        self.pdir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        m = load_frozen()
        P = cfg["periods"]
        ia = m.index_of(C.iso_to_ns(P["history"][0]))
        ij = m.index_of(C.iso_to_ns(P["validation"][0]))
        ig = m.index_of(C.iso_to_ns(P["validation"][1]))
        _, hz_c, g_c = calibration_grid(m)
        hz_s = horizon(m.slice(ia, ij))
        hz_v = horizon(m.slice(ij, ig))
        g_s = ob.prepare(hz_s, terminal=V.TERMINAL)
        g_v = ob.prepare(hz_v, terminal=V.TERMINAL)
        self.cfg2 = json.loads((C.ROOT / cfg["inputs"]["v2_config"]).read_text())
        _, hz_e, g_e = eval_grid(self.cfg2)
        del m
        if ia != 0 or g_c.n != ig or g_s.n != ij:
            raise RuntimeError("grid anchors: calibration row != global row")
        if int(hz_e.m.t_ns[0]) != int(hz_c.m.t_ns[-1]) + 60_000_000_000:
            raise RuntimeError("benchmark grid does not continue the calibration grid")
        self.grids = {"selection": (hz_s, g_s), "validation": (hz_v, g_v), "calibration": (hz_c, g_c),
                      "benchmark": (hz_e, g_e)}
        self.offset = {"selection": 0, "validation": ij, "calibration": 0, "benchmark": g_c.n}
        self.i_val, self.i0 = ij, g_c.n
        self.cfg1 = C.load_config()
        self.plan1 = json.loads((C.ROOT / cfg["inputs"]["v1_run"] / "plan.json").read_text())
        sh = PL.Shared.get(self.cfg1)
        if sh.i0 != g_c.n or sh.i1 != g_c.n + g_e.n:
            raise RuntimeError("shared feature grid != calibration + benchmark grids")
        self.warm = int(sh.warm)
        if self.warm != int(cfg["periods"]["warmup_minutes"]):
            raise RuntimeError("warm-up minutes")
        mm = PI.market_matrices(D.ORACLE, self.cfg1, self.plan1, sh)
        self.names = list(mm["names"])
        self.X = np.ascontiguousarray(np.vstack([mm["Xdev"], mm["Xev"]]))          # global rows, float64
        close = np.concatenate([hz_c.m.close, hz_e.m.close])
        self.close_ff = _ffill(close)
        self.open = np.concatenate([hz_c.m.open, hz_e.m.open])
        self.minutes = {k: (hz.m.t_ns // 60_000_000_000).astype(np.int64) for k, (hz, g) in self.grids.items()}
        for k, mi in self.minutes.items():
            if not np.array_equal(np.diff(mi), np.ones(len(mi) - 1)):
                raise RuntimeError(f"{k}: minutes not contiguous")
        self.h_min = D.H_MIN
        self.seconds_load = time.perf_counter() - t0

    def period_prices(self, p: str) -> tuple[np.ndarray, np.ndarray]:
        """(close_ffill, open) on the rows of period p (global series sliced; the forward fill is causal)."""
        o, n = self.offset[p], self.grids[p][1].n
        return self.close_ff[o:o + n], self.open[o:o + n]

    def period_X(self, p: str) -> np.ndarray:
        o, n = self.offset[p], self.grids[p][1].n
        return self.X[o:o + n]

    # ------------------------------------------------------------------------------------------ references
    def v2_dir(self) -> Path:
        return C.ROOT / self.cfg["inputs"]["v2_run"] / "B" / "teacher"

    def reference(self, p: str) -> dict:
        from ..teacher import _trades_of, reference
        K = self.cfg["oracle"]["K_expected"][p]
        hz, g = self.grids[p]
        if p in ("calibration", "benchmark"):
            nm = "calibration" if p == "calibration" else "eval"
            r = json.loads((self.v2_dir() / f"ref_{nm}_{D.ORACLE}.json").read_text())
            if r["key"] != self.cfg["inputs"]["v2_teacher_key"] or not r["complete"] or r["K"] != K:
                raise RuntimeError(f"v2 reference {nm}: key / K")
            return dict(r, trades=_trades_of(pl.read_parquet(self.v2_dir() / f"ref_{nm}_{D.ORACLE}.parquet")),
                        source=f"{self.cfg['inputs']['v2_run']}/B/teacher/ref_{nm}_{D.ORACLE}")
        key = V.code_hash(V.MOD_TEACHER)
        r = reference(p, D.ORACLE, g, hz, K, max(1, D.H_MIN), self.pdir, self.threads, key)
        return dict(r, source=f"prep/ref_{p}_{D.ORACLE}")


def _ffill(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float64)
    idx = np.where(np.isfinite(a), np.arange(len(a)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = a[idx]
    return out


def prepare(inp: Inputs, threads: int) -> dict:
    """References, the selection action table, training sets (selection / full), preprocessing and checks."""
    from ... import oracle_action_targets as oat
    from .. import tp_exec as EX
    from .. import tp_labels as LB
    cfg, pdir = inp.cfg, inp.pdir
    fdone = pdir / "prepare.json"
    if fdone.exists():
        return json.loads(fdone.read_text())
    out = {"oracle": D.ORACLE, "periods": {}, "checks": {}, "t": V.now()}
    h = max(1, D.H_MIN)
    refs = {}
    for p in PERIODS:
        t0 = time.perf_counter()
        hz, g = inp.grids[p]
        K = cfg["oracle"]["K_expected"][p]
        P = cfg["periods"]
        start, end = {"selection": (P["history"][0], P["validation"][0]), "validation": tuple(P["validation"]),
                      "calibration": (P["history"][0], P["validation"][1]), "benchmark": tuple(P["benchmark"])}[p]
        K_rule = D.k_of(D.F_VALUE, start, end)
        if K_rule != K:
            raise RuntimeError(f"{p}: K by the rule {K_rule} != expected {K}")
        r = inp.reference(p)
        refs[p] = r
        st = oat.reference_states(g, r["trades"])
        # the reference -> its position path -> the common executor reproduces exactly its trades and actions
        pl_ = LB.position_labels(st["side"], 0, g.L)
        req = np.full(g.n, EX.REQ_KEEP, np.int8)
        req[pl_["rows"]] = pl_["side"]
        ex = EX.execute(g, req, K, D.H_MIN)
        same = all(np.array_equal(ex["trades"][k], r["trades"][k]) for k in ("entry", "exit", "side", "terminal"))
        dec = np.arange(g.n) + 1 <= g.L
        ok = bool(same and np.array_equal(ex["log"]["side_before"], st["side"]) and
                  np.array_equal(ex["log"]["action"][dec], st["ref_action"][dec]))
        out["periods"][p] = {"start": start, "end_exclusive": end, "rows": int(g.n), "L": int(g.L), "K": K,
                             "row_offset": inp.offset[p], "reference_source": r["source"],
                             "reference_status": r["status"], "reference_trades": int(r["n_trades"]),
                             "reference_log_growth": float(r["log_opt"]),
                             "reference_open_at_end": bool(r["open_at_end"]),
                             "executor_reproduces_reference": ok,
                             "reference_changes": int((np.diff(st["side"][:g.L + 1].astype(np.int64)) != 0).sum()),
                             "executable_minutes": int(g.exe.sum()), "seconds": time.perf_counter() - t0}
        V.log(f"prepare {p}: rows {g.n} K {K} reference {r['status']} trades {r['n_trades']} "
              f"changes {out['periods'][p]['reference_changes']} executor_ok {ok}")
    # v1 plan / v2 partition agree with the K of the calibration / benchmark
    po = inp.plan1["oracles"][D.ORACLE]
    v2p = json.loads((inp.v2_dir() / f"partition_{D.ORACLE}.json").read_text())
    out["checks"]["K_manifests"] = {"v1_plan": [po["K_calibration"], po["K_eval"]],
                                    "v2_partition": [v2p["K_calibration"], v2p["K_eval"]],
                                    "ok": po["K_calibration"] == v2p["K_calibration"] == 1986 and
                                    po["K_eval"] == v2p["K_eval"] == 376 and po["h_min"] == D.H_MIN}
    # selection action table (new) and the reused calibration table
    hz_s, g_s = inp.grids["selection"]
    search = inp.cfg2["stage_b"]["teacher"]["search"]
    key = V.code_hash(V.MOD_TEACHER) + ":neural_action_table_v1"
    part = D.action_table("selection", g_s, hz_s, refs["selection"], cfg["oracle"]["K_expected"]["selection"], h,
                          cfg["periods"]["validation"][0], search, pdir, threads, key)
    out["selection_table"] = {k: v for k, v in part.items() if k not in ("replay_sample", "counts")}
    out["selection_table"]["replay_sample"] = part["replay_sample"]
    tables = {"selection": pdir / f"targets_selection_{D.ORACLE}.parquet",
              "full": inp.v2_dir() / f"targets_{D.ORACLE}.parquet"}
    if v2p["key"] != cfg["inputs"]["v2_teacher_key"] or not v2p["complete"]:
        raise RuntimeError("v2 calibration table key")
    out["tables"] = {k: {"path": str(v.relative_to(C.ROOT)), "sha256": C.sha(v)} for k, v in tables.items()}
    # training sets
    for hor, per in (("selection", "selection"), ("full", "calibration")):
        t0 = time.perf_counter()
        hz, g = inp.grids[per]
        tab = D.load_table(tables[hor])
        if tab["n"] != g.n:
            raise RuntimeError(f"{hor}: table rows != grid rows")
        st = oat.reference_states(g, refs[per]["trades"])
        cf, op = inp.period_prices(per)
        ts = D.training_set(tab, st, g, inp.warm, cfg["oracle"]["K_expected"][per], h, cf, op, inp.offset[per])
        p3 = D.soft_targets(ts["A"], ts["legal"], ts["s"], cfg["targets"]["tau"])
        ts["p3"] = p3
        if len(ts["incomplete_rows"]):
            atomic_write_json({"rows": ts["incomplete_rows"].tolist()}, pdir / f"incomplete_{hor}.json")
        pp = D.fit_preprocessing(inp.X, inp.warm, int(g.n))
        np.savez(pdir / f"trainset_{hor}.tmp.npz", rows=ts["rows"], grow=ts["grow"], y1=ts["y1"], reach=ts["reach"],
                 A=ts["A"], legal=ts["legal"], ctx=ts["ctx"], p3=p3, ref_action=ts["ref_action"],
                 median=pp["median"], mean=pp["mean"], scale=pp["scale"])
        (pdir / f"trainset_{hor}.tmp.npz").replace(pdir / f"trainset_{hor}.npz")
        ppj = D.pp_json(pp, inp.names)
        atomic_write_json(ppj, pdir / f"preprocessing_{hor}.json")
        # the labels / scaler of the selection horizon use no row at or after 2026-06-01
        cnt = dict(ts["counts"], seconds=time.perf_counter() - t0, preprocessing_sha=ppj["sha"],
                   trainset_sha=D.sha_arr(ts["grow"], ts["y1"], ts["A"], ts["ctx"], p3),
                   max_label_row_plus_one=int(ts["rows"].max() + 1) if len(ts["rows"]) else None,
                   p3_entropy_mean=float(-np.nansum(np.where(p3 > 0, p3 * np.log(np.where(p3 > 0, p3, 1.0)), 0.0),
                                                    axis=1).mean()),
                   teacher_argmax_equals_ref_action=float(
                       (np.argmax(np.where(ts["legal"], ts["A"], -np.inf), axis=1) == ts["ref_action"]).mean()))
        out["checks"][f"{hor}_labels_end"] = bool(len(ts["rows"]) == 0 or ts["rows"].max() + 1 <= g.L)
        out[f"trainset_{hor}"] = cnt
        V.log(f"prepare trainset {hor}: support {cnt['support_rows']} forced KEEP {cnt['forced_keep_rows']} "
              f"({cnt['forced_keep_share']:.3f}) incomplete {cnt['eligible_incomplete_rows']} s {cnt['A_scale_s']:.4g}")
    out["checks"]["executors_ok"] = all(v["executor_reproduces_reference"] for v in out["periods"].values())
    out["checks"]["complete_q"] = all(out[f"trainset_{h_}"]["eligible_incomplete_rows"] == 0
                                      for h_ in ("selection", "full"))
    out["checks"]["selection_table_ok"] = bool(part["replay_sample_ok"] and part["rows_complete"] >= part["rows"] - 1)
    out["status"] = "COMPLETE" if all(v if isinstance(v, bool) else v.get("ok", True)
                                      for v in out["checks"].values()) else "TECHNICAL_INCOMPLETE"
    out["seconds_inputs_load"] = inp.seconds_load
    atomic_write_json(out, fdone)
    return out


def load_trainset(pdir: Path, hor: str) -> dict:
    with np.load(Path(pdir) / f"trainset_{hor}.npz") as z:
        return {k: z[k].copy() for k in z.files}
