"""Faster rounds selector for the meta-study v6 (user request 2026-12-14: speed-ups that leave results bit-identical).

Same selection as `selbake_real.run_rounds` (order-free rounds selector, user design 2026-12-13); only the work
schedule differs:

1. Phase 1 runs the TPE studies of all generators at the same time. Each study gets its own shallow copy of the one
   BASE25 Stage (read-only arrays shared; `set_shifts` rebinds only the copy's shift attributes), so every study sees
   exactly the Stage and shift set it saw when they ran one after another. Each study is a deterministic function of
   (seed, family, told history), so running them concurrently cannot change their records (timings aside).
2. Phase 2 (rounds) no longer regenerates every pool configuration in every round. `metric5.Stage.evaluate_fold`
   reads a candidate only through Z[train rows of the fold] and Z[validation block a:b], binned with edges taken from
   Z[train rows]; the folds (rows, blocks) belong to the teacher and do not change between rounds, and the bin count
   belongs to the fixed correction settings. So the uint8 codes of each pool configuration are computed once and
   every round runs only the per-fold correction fit and the four validation predictions on them
   (`fold_from_codes` = the second half of `metric5.Stage.evaluate_fold`, the same numba calls on the same arrays).

v5 modules (select5, metric5, gbdt5) are imported, never edited (their hashes are part of saved plan keys).
Bit-identity against stored `selbake_real` runs: `python -m trilevel_v1.featgen.rounds6 --check ...`
(docs/PERFORMANCE.md, section "Rounds selector v6").
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np

from . import gbdt5, gen3, metric5, select5

VERSION = "rounds6-1.0"


# ------------------------------------------------------------------------------------------------ codes
def fold_codes(stage: metric5.Stage, Z: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per fold (Kz_tr, Kz_b): exactly the binning part of metric5.Stage.evaluate_fold."""
    nbc = int(stage.cc["bins"])
    kz = Z.shape[1]
    out = []
    for f in stage.folds:
        tr = f["train"]
        a, b = f["a"], f["b"]
        Kz_tr = np.empty((len(tr), kz), np.uint8)
        Kz_b = np.empty((b - a, kz), np.uint8)
        for j in range(kz):
            zt = np.ascontiguousarray(Z[tr, j])
            e = gbdt5.column_edges(zt, nbc)
            gbdt5.codes(zt, e, nbc, Kz_tr, j)
            gbdt5.codes(np.ascontiguousarray(Z[a:b, j]), e, nbc, Kz_b, j)
        out.append((Kz_tr, Kz_b))
    return out


def fold_from_codes(stage: metric5.Stage, fi: int, Kz_tr: np.ndarray, Kz_b: np.ndarray) -> dict:
    """The fit/predict part of metric5.Stage.evaluate_fold on precomputed codes (same calls, same arrays)."""
    t0 = time.perf_counter()
    f = stage.folds[fi]
    c = stage.cc
    nbc = int(c["bins"])
    ct = f["ctrl"]
    trees, depth = int(c["trees"]), int(c["depth"])
    start, C_col, C_thr, C_ml, C_leaf = gbdt5.candidate_fit(
        f["Kx_tr"], Kz_tr, f["F0_tr"], f["qtr"], trees, depth, nbc + 1, float(c["lambda"]),
        float(c["learning_rate"]), float(c["max_step"]), float(c["min_rows_leaf"]), ct[0], ct[1], ct[2], ct[4],
        ct[5], ct[7], ct[8], ct[9])
    tf = time.perf_counter() - t0
    L = []
    if start == trees:
        L = [f["L_control"]] * (metric5.N_SHIFTS + 1)
    else:
        D = np.empty((len(f["val"]), 2))
        for d in [0] + list(stage.shifts[f["fold"]]):
            zidx = (f["val_local"] - d) % f["n_val"]
            gbdt5.predict_from(f["Kx_v"], Kz_b, zidx, start, trees, depth, nbc + 1, C_col, C_thr, C_ml, C_leaf,
                               ct[10][start], D)
            L.append(float(gbdt5.ce_sum_off(f["F0_v"], D, f["qv"])))
    kx = stage.kx
    used = C_col[start:]
    return {"fold": f["fold"], "L_control": f["L_control"], "L": L, "start_tree": int(start),
            "z_splits": int((used >= kx).sum()), "splits": int((used >= 0).sum()),
            "z_cols_used": sorted({int(x) - kx for x in used.ravel() if x >= kx}),
            "bin_s": 0.0, "fit_s": tf, "seconds": time.perf_counter() - t0}


class PoolCodes:
    """Codes of every pool configuration, generated once (bounded number of full Z in memory at a time)."""

    def __init__(self, stage: metric5.Stage, cols: dict, pool: ThreadPoolExecutor, workers: int, log=print):
        self.stage, self.cols, self.pool, self.log = stage, cols, pool, log
        self.inflight = max(2, workers)
        self.codes: dict = {}
        self.errors: dict = {}
        self.gen_s = 0.0

    def _one(self, family, params):
        t0 = time.perf_counter()
        Z = np.ascontiguousarray(gen3.make(family, params).run(self.cols), dtype=np.float64)
        tg = time.perf_counter() - t0
        return fold_codes(self.stage, Z), tg

    def build(self, items: list[dict]) -> float:
        t0 = time.perf_counter()
        queue = [it for it in items if it["key"] not in self.codes and it["key"] not in self.errors]
        futs: dict = {}
        while queue or futs:
            while queue and len(futs) < self.inflight:
                it = queue.pop(0)
                futs[self.pool.submit(self._one, it["family"], it["params"])] = it
            done, _ = wait(list(futs), return_when=FIRST_COMPLETED)
            for f in done:
                it = futs.pop(f)
                try:
                    self.codes[it["key"]], tg = f.result()
                    self.gen_s += tg
                except Exception as ex:                  # the per-round evaluator would fail the same way each round
                    self.errors[it["key"]] = repr(ex)[:500]
        return time.perf_counter() - t0

    def score(self, stage: metric5.Stage, keys: list[str]) -> dict:
        """{key: score or None} on `stage` (a round's Stage with its shifts set)."""
        nf = len(stage.folds)
        futs = {}
        for k in keys:
            if k in self.codes:
                for fi in range(nf):
                    Kz_tr, Kz_b = self.codes[k][fi]
                    futs[self.pool.submit(fold_from_codes, stage, fi, Kz_tr, Kz_b)] = k
        parts: dict = {}
        for f, k in futs.items():
            parts.setdefault(k, []).append(f.result())
        out = {}
        for k in keys:
            if k in self.errors or k not in parts:
                out[k] = None
                continue
            out[k] = stage.assemble(parts[k]).get("score")
        return out


# ------------------------------------------------------------------------------------------------ phase 1
def phase1_parallel(ctx, stage0: metric5.Stage, dev, pool_ex: ThreadPoolExecutor, seed: int, out: Path,
                    families: list[str], c5: dict, top_k: int, evaluator_cls=None) -> dict:
    """All generator studies at once; returns {family: {"top": [...], "wall_s": ...}} as run_rounds records it."""
    evaluator_cls = evaluator_cls or select5.Evaluator
    res: dict = {}
    lock = threading.Lock()

    def one(fam):
        t0 = time.perf_counter()
        st0 = copy.copy(stage0)                     # shared read-only arrays, own shift attributes
        st0.set_shifts({"base_seed": int(seed), "generation": 1, "generator": fam})
        ev = evaluator_cls(st0, dev.cols, pool_ex, ctx.workers, log=ctx.log)
        identity = {"teacher": ctx.tid, "generation": 1, "generator": fam, "base_plus_hash": st0.bp_hash,
                    "metric_key": st0.key, "bakeoff": "selbake-real-1.0", "mode": "rounds"}
        st = select5.run_study(st0, ev, fam, identity, int(ctx.budget[fam]), out / "studies" / f"{fam}.json",
                               c5, ctx.gc, log=ctx.log)
        ranked = sorted([(k, e) for k, e in st["evals"].items() if e.get("score") is not None],
                        key=lambda ke: (-ke[1]["score"], ke[1]["order"]))
        ok, seen = [], set()
        for k, e in ranked:
            if e["score"] in seen:
                continue
            seen.add(e["score"])
            ok.append((k, e))
            if len(ok) == int(top_k):
                break
        r = {"top": [{"family": fam, "key": k, "params": e["params"], "score": e["score"]} for k, e in ok],
             "wall_s": time.perf_counter() - t0}
        with lock:
            res[fam] = r
        ctx.log(f"{fam}: {len(ok)} configurations to the pool ({r['wall_s']:.0f}s, parallel phase 1)")

    with ThreadPoolExecutor(max_workers=len(families)) as outer:
        list(outer.map(one, families))
    return {fam: res[fam] for fam in families}


# ------------------------------------------------------------------------------------------------ selector
def run_rounds(ctx, sel: dict, seed: int, out: Path, perm=None, families=None) -> dict:
    """Drop-in for selbake_real.run_rounds (same record format, `"engine": VERSION` added, timings per phase)."""
    if perm is not None:
        raise NotImplementedError("rounds6: row permutation (test 2) is not supported")
    if families is not None:
        raise NotImplementedError("rounds6: partial runs are not supported")
    top_k, thr = sel.get("top_k"), sel.get("threshold")
    if top_k is None or thr is None:
        raise ValueError("rounds selector: top_k and threshold must be agreed (config)")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "rounds.json"
    if path.exists():
        raise RuntimeError(f"{path} exists: rounds6 does not resume, use a new directory")
    dev = ctx.selection_dev()
    teacher = ctx.teacher(dev, seed)
    c5 = ctx.v5(sel, seed)
    rec = {"phase1": {}, "rounds": [], "accepted": [], "engine": VERSION, "timing": {}}
    pool_ex = ThreadPoolExecutor(max_workers=ctx.workers)
    t_all = time.perf_counter()
    try:
        t0 = time.perf_counter()
        stage0 = metric5.Stage(teacher, dev.base_x, list(dev.base_names), c5, cache_dir=None, log=ctx.log,
                               pool=pool_ex)
        rec["timing"]["stage0_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        rec["phase1"] = phase1_parallel(ctx, stage0, dev, pool_ex, seed, out, list(ctx.order), c5, top_k)
        rec["timing"]["phase1_s"] = time.perf_counter() - t0
        select5.atomic_json(rec, path)
        pool = [c for fam in ctx.order for c in rec["phase1"][fam]["top"]]
        pc = PoolCodes(stage0, dev.cols, pool_ex, ctx.workers, log=ctx.log)
        rec["timing"]["pool_codes_s"] = pc.build(pool)
        rec["timing"]["pool_gen_cpu_s"] = pc.gen_s
        ctx.log(f"pool codes: {len(pc.codes)} configurations ({rec['timing']['pool_codes_s']:.0f}s)")
        taken: set = set()
        bp = select5.BasePlusColumns(dev.base_x, list(dev.base_names))
        while not rec.get("complete"):
            cands = [c for c in pool if c["key"] not in taken]
            if not cands:
                rec["stop"] = "pool empty"
                rec["complete"] = True
                break
            r = len(rec["rounds"]) + 1
            t0 = time.perf_counter()
            stage = metric5.Stage(teacher, bp, bp.names, c5, cache_dir=None, x_hashes=list(bp.hashes), log=ctx.log,
                                  pool=pool_ex)
            stage.set_shifts({"base_seed": int(seed), "generation": 1, "generator": f"round{r}"})
            scores = pc.score(stage, [c["key"] for c in cands])
            valid = [c for c in cands if scores[c["key"]] is not None]
            best = max(valid, key=lambda c: (scores[c["key"]], -cands.index(c))) if valid else None
            rnd = {"round": r, "context_columns": stage.kx, "scores": {c["key"]: scores[c["key"]] for c in cands},
                   "families": {c["key"]: c["family"] for c in cands},
                   "best": None if best is None else best["key"],
                   "best_family": None if best is None else best["family"],
                   "best_score": None if best is None else scores[best["key"]], "wall_s": time.perf_counter() - t0}
            rec["rounds"].append(rnd)
            if best is None or scores[best["key"]] <= float(thr):
                rec["stop"] = f"best score {rnd['best_score']} not above the threshold {thr}"
                rec["complete"] = True
            else:
                cols = gen3.column_names(best["family"], best["params"])
                Z = np.ascontiguousarray(gen3.make(best["family"], best["params"]).run(dev.cols), dtype=np.float64)
                bp.append(Z, cols)
                rec["accepted"].append({"family": best["family"], "key": best["key"], "params": best["params"],
                                        "columns": cols, "score": scores[best["key"]], "round": r})
                taken.add(best["key"])
            select5.atomic_json(rec, path)
            ctx.log(f"round {r}: best {rnd['best_family']} {rnd['best_score']} of {len(cands)} candidates "
                    f"({rnd['wall_s']:.0f}s)")
    finally:
        pool_ex.shutdown()
    rec["timing"]["rounds_s"] = sum(r["wall_s"] for r in rec["rounds"])
    rec["wall_s_session"] = time.perf_counter() - t_all
    select5.atomic_json(rec, path)
    return rec


# ------------------------------------------------------------------------------------------------ check
def compare(new_dir: Path, old_dir: Path) -> dict:
    """Bit-identity of a rounds6 run against a stored selbake_real rounds run (prefix up to the new stop round)."""
    new = json.loads((Path(new_dir) / "rounds.json").read_text())
    old = json.loads((Path(old_dir) / "rounds.json").read_text())
    rep = {"phase1_top_equal": {}, "studies_equal": {}, "rounds": [], "accepted_equal": None}
    for fam, v in new["phase1"].items():
        rep["phase1_top_equal"][fam] = v["top"] == old["phase1"][fam]["top"]
        sn = json.loads((Path(new_dir) / "studies" / f"{fam}.json").read_text())
        so = json.loads((Path(old_dir) / "studies" / f"{fam}.json").read_text())
        drop = {"gen_s", "seconds", "fold_seconds", "t_done"}
        en = {k: {kk: vv for kk, vv in e.items() if kk not in drop} for k, e in sn["evals"].items()}
        eo = {k: {kk: vv for kk, vv in e.items() if kk not in drop} for k, e in so["evals"].items()}
        bdrop = {"propose_s", "eval_wall_s"}
        bn = [{k: v for k, v in b.items() if k not in bdrop} for b in sn["batches"]]
        bo = [{k: v for k, v in b.items() if k not in bdrop} for b in so["batches"]]
        rep["studies_equal"][fam] = {"evals": en == eo, "batches": bn == bo, "decision": sn["decision"] == so["decision"],
                                     "study_key": sn["study_key"] == so["study_key"]}
    for rn in new["rounds"]:
        ro = old["rounds"][rn["round"] - 1] if rn["round"] <= len(old["rounds"]) else None
        rep["rounds"].append({"round": rn["round"], "equal": ro is not None and all(
            rn[k] == ro[k] for k in ("context_columns", "scores", "families", "best", "best_family", "best_score"))})
    n = len(new["accepted"])
    rep["accepted_equal"] = new["accepted"] == old["accepted"][:n]
    rep["all_equal"] = (all(rep["phase1_top_equal"].values()) and all(all(v.values()) for v in rep["studies_equal"].values())
                        and all(r["equal"] for r in rep["rounds"]) and rep["accepted_equal"])
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial", required=True)
    ap.add_argument("--seed", type=int, default=37)
    ap.add_argument("--threshold", type=float, required=True, help="stopping threshold (v6: 0.0002, user 2026-12-13)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("TRILEVEL_SELBAKE_WORKERS", "12")))
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", help="stored selbake_real rounds directory to compare with (bit identity)")
    ap.add_argument("--engine", choices=("rounds6", "selbake_real"), default="rounds6",
                    help="selbake_real = the original run_rounds into --out (benchmark 'before' under equal conditions)")
    a = ap.parse_args(argv)
    from ..extopt import common as C
    from . import selbake_real as SR
    C.high_qos()                                  # no EcoQoS throttling (docs/PERFORMANCE.md)
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    ctx = SR.Context(a.trial, a.workers, log=log)
    sel = dict(SR.selector(SR.load_config(), "rounds"), threshold=float(a.threshold))
    if Path(a.out, "rounds.json").exists():
        raise SystemExit(f"{a.out}/rounds.json exists: use a new directory")
    t0 = time.perf_counter()
    run = run_rounds if a.engine == "rounds6" else SR.run_rounds
    rec = run(ctx, sel, a.seed, Path(a.out))
    log(json.dumps({"engine": a.engine, "timing": rec.get("timing"), "wall_s_session": rec["wall_s_session"],
                    "wall_s_call": time.perf_counter() - t0, "phase1_s": {f: v["wall_s"] for f, v in rec["phase1"].items()},
                    "rounds_s": sum(r["wall_s"] for r in rec["rounds"]),
                    "rounds": len(rec["rounds"]), "accepted": len(rec["accepted"])}))
    if a.check:
        rep = compare(Path(a.out), Path(a.check))
        (Path(a.out) / "check.json").write_text(json.dumps(rep, indent=1))
        log(json.dumps(rep))
        if not rep["all_equal"]:
            raise SystemExit(3)


if __name__ == "__main__":
    main()
