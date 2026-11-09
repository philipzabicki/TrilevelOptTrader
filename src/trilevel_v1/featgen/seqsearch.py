"""Sequential per-generator search with the residual histogram pseudo boost gain (contract §6-§9).

Per Oracle (own selection, own reference, own checkpoint directory); S = BASE+ = BASE + reference-state columns +
every column accepted so far for this Oracle.

  for each generator family in the configured order (search.order — the agent's technical order, not a user
  decision):
    1. reference   F = OOF reference of S (featgen/reference.py, kind from config; PROVISIONAL), computed ONCE for
                   the stage; g, h of the loss at F frozen for the whole stage and shared by all candidates;
    2. random      n_random distinct parameter sets of the family (deterministic RNG (seed, stage, family, 0));
    3. refine      refine_rounds rounds: the refine_top best candidates so far (score desc, key) are perturbed
                   (registry.mutate, RNG (seed, stage, family, round, rank)); plans depend only on stored scores;
    4. score       every candidate: generator from the anchor over the dev rows, each output column -> probe score
                   (featgen/probe.py: frozen stump corrections, ranking blocks 3, 4; confirmation block 5 kept
                   aside); duplicates (same output bytes as an accepted column or an earlier planned candidate)
                   and degenerate columns get a status, never a score; candidate score = best column score;
    5. decide      best candidate (max score, ties by key) -> its best column is ACCEPTED iff the provisional rule
                   of search.acceptance holds (confirmation block improves and the score beats every circular-shift
                   null of the same column), else the generator is SKIPPED; S grows only by accepted columns and the
                   reference is refreshed at the next stage.
Evaluation is parallel over candidates (threads; the Numba kernels release the GIL); results are written in plan
order, duplicates resolved in plan order, so the outcome does not depend on the number of workers or on the
completion order. Checkpoint (atomic JSON / npz): versions (data, code, config, semantics, mask), per stage the
reference hash / version, S, plans (hashes), evaluated candidates, null scores and the decision; status COMPLETE /
PARTIAL / FAILED. Resume never re-evaluates a stored candidate and refuses other versions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json

from . import common, data, loss, probe, reference, registry


class SeqSearch:
    def __init__(self, oracle: str, cfg: dict | None = None, root: Path | None = None, log=print, workers=None):
        self.cfg = cfg or registry.config()
        self.oracle = oracle
        self.log = log
        out = Path(data.ROOT / self.cfg["output"]["root"]) if root is None else Path(root)
        self.root = out
        self.dir = out / "seq" / oracle / common.config_hash(self.cfg)
        self.store = common.FeatureStore(out / "features_v2")
        self.workers = int(self.cfg["search"]["workers"] if workers is None else workers)
        self.timers = common.Timers()
        self.rss = common.PeakRSS()
        self._warm = None

    # -------------------------------------------------------------- checkpoint
    def _state_path(self):
        return self.dir / "state.json"

    def load_state(self, ctx):
        p = self._state_path()
        if not p.exists():
            return {"oracle": self.oracle, "status": "PARTIAL", "versions": ctx.versions, "created": time.time(),
                    "mask": {"block_edges": ctx.block_edges.tolist(), "burn_in": ctx.burn, "embargo": ctx.embargo,
                             "rows_per_block": [int((ctx.block == b).sum()) for b in range(ctx.B)],
                             "mask_hash": ctx.mask_hash, "dev_rows": ctx.n},
                    "data_ranges_read": {"ohlcv_base_rows": [0, ctx.n], "targets": "calibration",
                                         "holdout_read": False},
                    "stages": {}, "accepted": [], "candidates_evaluated": 0, "costs": {}}
        st = json.loads(p.read_text())
        if st["versions"] != ctx.versions:
            diff = {k: (st["versions"].get(k), v) for k, v in ctx.versions.items() if st["versions"].get(k) != v}
            raise RuntimeError(f"checkpoint {p} was written with other versions {diff}: refusing to mix scores")
        return st

    def save_state(self, st):
        st["costs"] = {k: round(v, 3) for k, v in self.timers.items()}
        st["peak_rss_gb"] = round(self.rss.gb(), 3)
        st["updated"] = time.time()
        atomic_write_json(st, self._state_path())

    # -------------------------------------------------------------- reference of S
    def design(self, ctx, accepted_x):
        parts = [ctx.base_x, ctx.state_x] + [x[:, None] for x in accepted_x]
        return np.ascontiguousarray(np.column_stack(parts))

    def stage_reference(self, ctx, st, si, accepted_x):
        rc = self.cfg["reference"]
        acc = [a["column"] for a in st["accepted"]]
        rh = hashlib.sha1(json.dumps({"acc": acc, "v": ctx.versions, "ref": rc}, sort_keys=True).encode()) \
            .hexdigest()[:16]
        f = self.dir / f"reference_s{si}.npz"
        if f.exists():
            z = np.load(f)
            if str(z["key"]) == rh:
                return z["F"], json.loads(str(z["info"])), rh
        self.log(f"[s{si}] reference {rc['kind']} on S = BASE + state + {len(acc)} accepted")
        t0 = time.perf_counter()
        X = self.design(ctx, accepted_x)
        F, info = reference.oof_reference(rc["kind"], X, ctx.prob, ctx.block, ctx.block_edges, ctx.embargo,
                                          rc.get("params", {}))
        self.timers.add("reference", time.perf_counter() - t0)
        info["inputs"] = ctx.base_names + ctx.state_names + acc
        tmp = self.dir / f".tmp_reference_s{si}.npz"
        np.savez(tmp, F=F, key=np.array(rh), info=np.array(json.dumps(info)))
        os.replace(tmp, f)
        return F, info, rh

    # -------------------------------------------------------------- plans
    def plan_random(self, si, fi, fam, exclude):
        pg = self.cfg["search"]["per_generator"]
        rng = np.random.default_rng([int(self.cfg["search"]["seed"]), si, fi, 0])
        out, seen, tries = [], set(exclude), 0
        n = int(pg["n_random"])
        while len(out) < n and tries < 50 * n:
            tries += 1
            p = registry.sample(fam, rng, self.cfg)
            k = registry.key(fam, p)
            if k in seen:
                continue
            seen.add(k)
            out.append({"key": k, "params": p, "phase": "random"})
        return out

    def plan_refine(self, si, fi, fam, r, records, exclude):
        pg = self.cfg["search"]["per_generator"]
        ok = sorted([c for c in records if c["status"] == "OK" and c.get("score") is not None],
                    key=lambda c: (-c["score"], c["key"]))[:int(pg["refine_top"])]
        out, seen = [], set(exclude) | {c["key"] for c in records}
        for rank, c in enumerate(ok):
            rng = np.random.default_rng([int(self.cfg["search"]["seed"]), si, fi, r, rank])
            made = 0
            for _ in range(20 * int(pg["refine_per_top"])):
                if made >= int(pg["refine_per_top"]):
                    break
                p = registry.mutate(fam, c["params"], rng, self.cfg)
                k = registry.key(fam, p)
                if k in seen:
                    continue
                seen.add(k)
                out.append({"key": k, "params": p, "phase": f"refine{r}", "parent": c["key"]})
                made += 1
        return out

    # -------------------------------------------------------------- one candidate
    def evaluate(self, ctx, fam, params, g, h, base_bl):
        rec = {"family": fam, "params": params, "key": registry.key(fam, params), "status": "OK"}
        if self._warm is None:
            self._warm = registry.load_warmup(self.cfg)
        w = self._warm.generator(fam, params)               # information only (restart without state)
        rec["warmup_restart_without_state"] = None if math.isinf(w) else float(w)
        t0 = time.perf_counter()
        try:
            gen = registry.make(fam, params)
            x = gen.run(ctx.cols)
            rec["state_bytes"] = int(gen.state_bytes())
        except Exception as ex:                                    # a generator error is a status, never a score
            rec["status"] = "FAILED_GENERATOR"
            rec["error"] = f"{type(ex).__name__}: {ex}"
            return rec
        dt = time.perf_counter() - t0
        self.timers.add("generate", dt)
        rec["gen_s"] = dt
        t1 = time.perf_counter()
        pcfg = self.cfg["probe"]
        bp = np.where(ctx.block >= 1, ctx.block, -1)
        rec["columns"] = []
        for j, nm in enumerate(registry.outputs(fam, params)):
            col = np.ascontiguousarray(x[:, j])
            cr = {"output": nm, "name": registry.column_names(fam, params)[j], "hash": common.array_hash(col)}
            r = ctx.block >= 0
            cr["nan_share_mask"] = float(np.mean(~np.isfinite(col[r])))
            if cr["nan_share_mask"] > 0.5 or not np.isfinite(np.nanstd(col[r])) or np.nanstd(col[r]) == 0:
                cr["status"] = "DEGENERATE"
            else:
                cr.update(probe.score_column(col, g, h, bp, ctx.stratum, base_bl, pcfg))
                cr["status"] = "OK"
            rec["columns"].append(cr)
        dtp = time.perf_counter() - t1
        self.timers.add("probe", dtp)
        rec["probe_s"] = dtp
        return rec

    @staticmethod
    def resolve(rec, seen_hashes):
        """Duplicates in plan order (deterministic): a column equal to an accepted / earlier column loses its score."""
        for c in rec.get("columns", []):
            if c["status"] == "OK" and c["hash"] in seen_hashes:
                c["status"] = "DUPLICATE_OUTPUT"
                c["duplicate_of"] = seen_hashes[c["hash"]]
        for c in rec.get("columns", []):
            if c["status"] == "OK":
                seen_hashes.setdefault(c["hash"], c["name"])
        ok = [c for c in rec.get("columns", []) if c["status"] == "OK"]
        if rec["status"] == "OK":
            if ok:
                best = max(ok, key=lambda c: (c["score"], c["name"]))
                rec["score"] = best["score"]
                rec["best_column"] = best["name"]
                rec["best_output"] = best["output"]
                rec["confirm_score"] = best.get("confirm_score")
            else:
                rec["score"] = None
                rec["status"] = "NO_SCORABLE_COLUMN"
        return rec

    # -------------------------------------------------------------- acceptance
    def null_scores(self, ctx, si, cand, g, h, base_bl):
        ac = self.cfg["search"]["acceptance"]
        gen = registry.make(cand["family"], cand["params"])
        x = gen.run(ctx.cols)[:, list(registry.outputs(cand["family"], cand["params"])).index(cand["best_output"])]
        rng = np.random.default_rng([int(self.cfg["search"]["seed"]), si, 777])
        lo = int(float(ac["min_shift_share"]) * ctx.n)
        offs = sorted(int(v) for v in rng.integers(lo, ctx.n - lo, int(ac["null_shifts"])))
        bp = np.where(ctx.block >= 1, ctx.block, -1)
        out = []
        for o in offs:
            r = probe.score_column(np.roll(x, o), g, h, bp, ctx.stratum, base_bl, self.cfg["probe"])
            out.append({"shift": o, "score": r["score"], "confirm_score": r.get("confirm_score")})
        return out

    def decide(self, ctx, st, si, fam, records, g, h, base_bl):
        ok = [c for c in records if c["status"] == "OK" and c.get("score") is not None]
        stg = st["stages"][str(si)]
        if not ok:
            stg.update(status="SKIPPED", reason="no scorable candidate")
            return None
        best = max(ok, key=lambda c: (c["score"], c["key"]))
        t0 = time.perf_counter()
        nulls = self.null_scores(ctx, si, best, g, h, base_bl)
        self.timers.add("null", time.perf_counter() - t0)
        nmax = max(n["score"] for n in nulls)
        conf = best.get("confirm_score")
        accept = conf is not None and conf > 0 and best["score"] > nmax
        stg["best"] = {k: best.get(k) for k in ("key", "family", "params", "score", "confirm_score", "best_column",
                                               "best_output", "phase")}
        stg["null"] = {"scores": nulls, "max": nmax, "rule": self.cfg["search"]["acceptance"]["rule"]}
        stg["rank_of_best_among_candidates"] = 1
        if accept:
            stg.update(status="ACCEPTED", reason="confirmation block improves and score > every circular-shift null")
            a = {"stage": si, "family": fam, "key": best["key"], "params": best["params"], "column": best["best_column"],
                 "output": best["best_output"], "score": best["score"], "confirm_score": conf,
                 "null_max": nmax, "reference_hash": stg["reference"]["hash"]}
            st["accepted"].append(a)
            return a
        why = []
        if not (conf is not None and conf > 0):
            why.append(f"confirmation block does not improve (confirm_score {conf})")
        if not best["score"] > nmax:
            why.append(f"score {best['score']:.3g} <= null max {nmax:.3g}")
        stg.update(status="SKIPPED", reason="; ".join(why))
        return None

    # -------------------------------------------------------------- driver
    def run(self, stop_after_candidates=None):
        t_start = time.perf_counter()
        sc = self.cfg["search"]
        self.log(f"[{self.oracle}] dev context ...")
        t0 = time.perf_counter()
        ctx = common.DevContext(self.oracle, self.cfg)
        self.timers.add("io_context", time.perf_counter() - t0)
        self.dir.mkdir(parents=True, exist_ok=True)
        st = self.load_state(ctx)
        if st["status"] == "COMPLETE":
            return st
        self._warm = registry.load_warmup(self.cfg)
        accepted_x = [self._accepted_column(ctx, a) for a in st["accepted"]]
        n_session = 0
        pg = sc["per_generator"]
        try:
            for si, fam in enumerate(sc["order"]):
                fi = si
                stg = st["stages"].setdefault(str(si), {"family": fam, "status": "PENDING"})
                if stg["status"] in ("ACCEPTED", "SKIPPED"):
                    continue
                F, rinfo, rh = self.stage_reference(ctx, st, si, accepted_x)
                if stg.get("reference", {}).get("hash") not in (None, rh):
                    raise RuntimeError("stage reference changed: refusing to mix scores")
                stg["reference"] = {"hash": rh, "kind": rinfo["kind"], "version": rinfo["version"],
                                    "params": rinfo["params"], "inputs": rinfo["inputs"], "seconds": rinfo["seconds"],
                                    "loss_blocks": rinfo["loss_blocks"], "loss_zero_blocks": rinfo["loss_zero_blocks"]}
                stg["base_plus"] = [a["column"] for a in st["accepted"]]
                stg["status"] = "SEARCHING"
                Fz = np.nan_to_num(F)
                g, h = loss.grad_hess(Fz, ctx.prob["y"], ctx.prob["m"])
                g[ctx.block < 1] = 0.0
                h[ctx.block < 1] = 0.0
                base_bl = np.array([loss.loss(Fz[ctx.block == b], ctx.prob["y"][ctx.block == b],
                                              ctx.prob["m"][ctx.block == b]) for b in range(ctx.B)])
                stg["reference"]["base_block_loss"] = base_bl.tolist()
                cpath = self.dir / f"stage{si}_{fam}.json"
                records = json.loads(cpath.read_text()) if cpath.exists() else []
                acc_keys = {a["key"] for a in st["accepted"]}
                phases = ["random"] + [f"refine{r}" for r in range(1, int(pg["refine_rounds"]) + 1)]
                stg.setdefault("plans", {})
                for ph in phases:
                    if stg["plans"].get(ph, {}).get("done"):
                        continue
                    if ph == "random":
                        plan = self.plan_random(si, fi, fam, acc_keys)
                    else:
                        prior = phases[:phases.index(ph)]          # plan depends only on finished phases
                        plan = self.plan_refine(si, fi, fam, int(ph[6:]),
                                                [r for r in records if r["phase"] in prior], acc_keys)
                    ph_hash = hashlib.sha1(json.dumps([c["key"] for c in plan]).encode()).hexdigest()[:16]
                    if stg["plans"].get(ph, {}).get("hash") not in (None, ph_hash):
                        raise RuntimeError(f"plan of stage {si} phase {ph} changed: refusing to mix")
                    stg["plans"][ph] = {"hash": ph_hash, "planned": len(plan), "done": False}
                    self.save_state(st)
                    done = {c["key"] for c in records}
                    todo = [c for c in plan if c["key"] not in done]
                    self.log(f"[s{si} {fam}] {ph}: {len(plan)} planned, {len(plan) - len(todo)} stored")
                    stop = False
                    bs = max(16, 2 * self.workers)
                    while todo:
                        if stop_after_candidates is not None and n_session >= stop_after_candidates or \
                                time.perf_counter() - t_start > float(sc["max_seconds"]) or \
                                st["candidates_evaluated"] >= int(sc["max_candidates_total"]):
                            stop = True
                            break
                        n_take = bs if stop_after_candidates is None else min(bs, stop_after_candidates - n_session)
                        batch, todo = todo[:n_take], todo[n_take:]
                        with ThreadPoolExecutor(max_workers=self.workers) as ex:
                            res = list(ex.map(lambda c: self.evaluate(ctx, fam, c["params"], g, h, base_bl), batch))
                        for c, r in zip(batch, res):
                            r.update(phase=c["phase"], parent=c.get("parent"), reference_hash=rh)
                            records.append(r)
                        n_session += len(batch)
                        st["candidates_evaluated"] += len(batch)
                        self._resolve_all(records, accepted_x, ctx)
                        atomic_write_json(records, cpath)
                        self.save_state(st)
                    if stop:
                        st["status"] = "PARTIAL"
                        st["stop_reason"] = "limit (session / time / candidates)"
                        atomic_write_json(records, cpath)
                        self.save_state(st)
                        return st
                    stg["plans"][ph]["done"] = True
                    self._resolve_all(records, accepted_x, ctx)
                    atomic_write_json(records, cpath)
                    self.save_state(st)
                stg["evaluated"] = len(records)
                stg["status_counts"] = {s: sum(1 for c in records if c["status"] == s) for s in
                                        sorted({c["status"] for c in records})}
                a = self.decide(ctx, st, si, fam, records, g, h, base_bl)
                if a is not None:
                    accepted_x.append(self._accepted_column(ctx, a))
                self.log(f"[s{si} {fam}] {stg['status']}: {stg.get('reason')}")
                self.save_state(st)
            st["status"] = "COMPLETE"
            st["complete_note"] = ("technical run complete: every planned stage decided; NOT a statement on the "
                                   "correctness of the metric or the readiness of a full campaign")
        except Exception as ex:
            st["status"] = "FAILED"
            st["error"] = f"{type(ex).__name__}: {ex}"
            st["traceback"] = traceback.format_exc()[-4000:]
            self.save_state(st)
            raise
        st["wall_s_session"] = time.perf_counter() - t_start
        self.save_state(st)
        return st

    def _resolve_all(self, records, accepted_x, ctx):
        """Re-resolve duplicate statuses of all records in plan order (deterministic for any batch boundary)."""
        seen = {common.array_hash(np.ascontiguousarray(x)): "accepted" for x in accepted_x}
        for r in records:
            for c in r.get("columns", []):
                if c["status"] == "DUPLICATE_OUTPUT":
                    c["status"] = "OK"
                    c.pop("duplicate_of", None)
            if r["status"] in ("OK", "NO_SCORABLE_COLUMN") and r.get("columns"):
                r["status"] = "OK"
            self.resolve(r, seen)

    def _accepted_column(self, ctx, a):
        x = self.store.get(a["family"], a["params"], ctx.cols)
        return np.ascontiguousarray(x[:, list(registry.outputs(a["family"], a["params"])).index(a["output"])])


def main(argv=None):
    ap = argparse.ArgumentParser(description="sequential generator search (configs/feature_generators.json)")
    ap.add_argument("--oracle", action="append", help="Oracle id (default: data.oracles_trial of the config)")
    ap.add_argument("--stop-after-candidates", type=int, default=None, help="session limit (resume test)")
    a = ap.parse_args(argv)
    cfg = registry.config()
    for o in a.oracle or cfg["data"]["oracles_trial"]:
        s = SeqSearch(o, cfg, log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
        st = s.run(stop_after_candidates=a.stop_after_candidates)
        print(json.dumps({"oracle": o, "status": st["status"], "candidates": st["candidates_evaluated"],
                          "accepted": [x["column"] for x in st["accepted"]],
                          "stages": {k: v.get("status") for k, v in st["stages"].items()}}, indent=1))


if __name__ == "__main__":
    main()
