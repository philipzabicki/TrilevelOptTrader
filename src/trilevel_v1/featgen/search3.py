"""Sequential per-Oracle generator search v3: TPE per generator + set metric (docs/feature_generators_contract.md §6-§9).

Per Oracle (own S = BASE, own reference, studies and checkpoints):
  for each family of search.order (MA, MACD, BB, KC, ADX, STOCH, CHAIKIN, VP, RP):
    1. X = [BASE+, C] frozen (BASE + every accepted configuration of this Oracle, all its columns; C = reference-state
       context); StageMetric: F0 per scheme (cached by the real inputs), X codes, control corrections D_X;
    2. a NEW TPE study of this family (featgen/tpe3.py; nothing carried over from earlier generators): batches of
       proposals, parallel evaluation of the whole output set Z of each unique canonical configuration (score of
       featgen/metric3.py), told in trial order, until `unique_valid` unique valid evaluations;
    3. best trial (max score, ties -> lower trial number) -> confirmation on the confirm scheme (never fed to TPE);
       optional whole-search shift replicas (shift_control) -> M_b, p_emp;
    4. decision: technical rule (s > 0 and confirmation > 0 -> ACCEPTED_TECHNICAL) unless full shift calibration is
       configured for the stage (then also p_emp <= alpha); the WHOLE configuration enters BASE+, else SKIPPED.
Checkpoint (JSON only): state.json (versions, stages, accepted) + one file per study with the told trials and the
pending batch plan (written before evaluation) and the results evaluated so far in that batch; resume continues
with identical proposals; other versions are refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json

from . import common, data, gen3, metric3, tpe3

FEATGEN_DIR = Path(__file__).resolve().parent
COMPUTE_MODULES_V3 = ("common.py", "data.py", "indicators.py", "ma.py", "profiles.py", "reference.py", "registry.py",
                      "state.py", "gen3.py", "metric3.py", "tpe3.py", "search3.py")


def code_hash3() -> str:
    h = hashlib.sha1()
    for p in sorted(FEATGEN_DIR / m for m in COMPUTE_MODULES_V3):
        h.update(p.name.encode())
        h.update(p.read_bytes().replace(bytes([13, 10]), bytes([10])))
    return h.hexdigest()[:16]


def _col_hash(x) -> str:
    return hashlib.sha1(np.ascontiguousarray(x, dtype=np.float64).tobytes()).hexdigest()[:16]


class Search3:
    def __init__(self, oracle: str, cfg: dict | None = None, root: Path | None = None, log=print, workers=None):
        self.cfg = cfg or gen3.config_v3()
        self.oracle = oracle
        self.log = log
        out = Path(data.ROOT / self.cfg["output"]["root"]) if root is None else Path(root)
        self.root = out
        self.dir = Path(data.ROOT / self.cfg["output"]["search_root"] if root is None else out / "v3") / oracle / \
            common.config_hash(self.cfg)
        self.cache_dir = Path(data.ROOT / self.cfg["output"]["reference_cache"]) if root is None else out / "v3_cache"
        self.workers = int(self.cfg["search"]["workers"] if workers is None else workers)
        self.timers = common.Timers()
        self.rss = common.PeakRSS()
        self._acc_cache = {}
        self.n_session = 0

    # -------------------------------------------------------------- checkpoint
    def versions(self, ctx) -> dict:
        import optuna
        v = {k: ctx.versions[k] for k in ("targets_dev_sha256", "targets_schema", "epsilon_semantics", "base",
                                          "base_code_id", "bars", "K_dev", "h_min", "dev_rows")}
        v.update(config=common.config_hash(self.cfg), code=code_hash3(), metric=metric3.METRIC_VERSION,
                 semantics=self.cfg["semantics"], optuna=optuna.__version__)
        return v

    def load_state(self, ctx):
        p = self.dir / "state.json"
        if not p.exists():
            return {"oracle": self.oracle, "status": "PARTIAL", "versions": self.versions(ctx), "created": time.time(),
                    "data_ranges_read": {"ohlcv_base_rows": [0, ctx.n], "targets": "calibration",
                                         "holdout_read": False},
                    "mask": {"block_edges": ctx.block_edges.tolist(), "burn_in": ctx.burn, "embargo": ctx.embargo},
                    "stages": {}, "accepted": [], "unique_evaluations": 0}
        st = json.loads(p.read_text())
        v = self.versions(ctx)
        if st["versions"] != v:
            diff = {k: (st["versions"].get(k), v[k]) for k in v if st["versions"].get(k) != v[k]}
            raise RuntimeError(f"checkpoint {p} was written with other versions {diff}: refusing to mix scores")
        return st

    def save_state(self, st):
        st["costs"] = {k: round(v, 3) for k, v in self.timers.items()}
        st["peak_rss_gb"] = round(self.rss.gb(), 3)
        st["updated"] = time.time()
        atomic_write_json(st, self.dir / "state.json")

    # -------------------------------------------------------------- design
    def accepted_x(self, ctx, a):
        k = a["key"]
        if k not in self._acc_cache:
            gen = gen3.make(a["family"], a["params"])
            self._acc_cache[k] = gen.run(ctx.cols)
        return self._acc_cache[k]

    def design(self, ctx, accepted):
        parts = [ctx.base_x, ctx.state_x] + [self.accepted_x(ctx, a) for a in accepted]
        names = ctx.base_names + ctx.state_names + [c for a in accepted for c in a["columns"]]
        X = np.ascontiguousarray(np.column_stack(parts))
        return X, names

    def stage_metric(self, ctx, accepted, log=None):
        X, names = self.design(ctx, accepted)
        hashes = [_col_hash(X[:, j]) for j in range(X.shape[1])]
        sm = metric3.StageMetric(X, names, ctx.prob["y"], ctx.prob["m"], ctx.block, ctx.block_edges, ctx.embargo,
                                 self.cfg, cache_dir=self.cache_dir, log=log or self.log, x_hashes=hashes)
        bp_hash = hashlib.sha1(json.dumps([names, hashes]).encode()).hexdigest()[:16]
        return sm, names, bp_hash, X

    # -------------------------------------------------------------- evaluation of one configuration
    def evaluate(self, ctx, sm, fam, params, shift=0):
        rec = {"status": "OK"}
        t0 = time.perf_counter()
        try:
            gen = gen3.make(fam, params)
            Z = gen.run(ctx.cols)
            rec["state_bytes"] = int(gen.state_bytes())
        except Exception as ex:                                  # a generator error is a status, never a score
            return {"status": "FAILED_GENERATOR", "error": f"{type(ex).__name__}: {ex}"}
        rec["gen_s"] = time.perf_counter() - t0
        self.timers.add("generate", rec["gen_s"])
        names = gen3.column_names(fam, params)
        r = ctx.block >= 0
        rec["nan_share_mask_max"] = float(np.max(np.mean(~np.isfinite(Z[r]), axis=0))) if Z.size else None
        t1 = time.perf_counter()
        ev = sm.evaluate(Z, names, shift=shift)
        rec["metric_s"] = time.perf_counter() - t1
        self.timers.add("metric", rec["metric_s"])
        rec.update({k: ev[k] for k in ("score", "L_control", "L_candidate", "dL", "z_columns")})
        rec["status"] = "OK" if ev["status"] == "OK" else ev["status"]
        rec["schemes"] = ev["schemes"]
        return rec

    # -------------------------------------------------------------- one study
    def run_study(self, ctx, sm, si, fam, path: Path, study_key: str, shift=0, stop_after=None, tag=""):
        pg = self.cfg["search"]["per_generator"]
        U, B, max_asks = int(pg["unique_valid"]), int(pg["batch"]), int(pg["max_asks"])
        rec = json.loads(path.read_text()) if path.exists() else \
            {"study_key": study_key, "family": fam, "stage": si, "shift": shift, "trials": [], "pending": None,
             "batches": 0, "evals": {}, "over_budget": [], "ask_tell_s": 0.0}
        if rec["study_key"] != study_key:
            raise RuntimeError(f"{path}: study key {rec['study_key']} != {study_key}: refusing to mix studies")

        def n_unique():                                    # unique VALID evaluations (errors do not count)
            return sum(1 for e in rec["evals"].values() if e["state"] == "COMPLETE")

        while n_unique() < U and len(rec["trials"]) < max_asks:
            if rec["pending"] is None:
                t0 = time.perf_counter()
                plan = tpe3.plan_batch(fam, self.cfg, rec["trials"], si, rec["batches"], B)
                rec["ask_tell_s"] += time.perf_counter() - t0
                rec["pending"] = {"batch": rec["batches"], "plan": plan, "results": {}}
                atomic_write_json(rec, path)                    # plan stored BEFORE any evaluation
            pend = rec["pending"]
            need, seen = [], set()
            for x in pend["plan"]:
                if x["reject"] or x["key"] in rec["evals"] or x["key"] in seen:
                    continue
                if n_unique() + len(need) >= U:
                    continue                                    # over budget: not evaluated, not told
                seen.add(x["key"])
                need.append(x)
            todo = [x for x in need if x["key"] not in pend["results"]]
            while todo:
                if stop_after is not None and self.n_session >= stop_after:
                    atomic_write_json(rec, path)
                    return rec, False
                n_take = len(todo) if stop_after is None else min(len(todo), stop_after - self.n_session)
                chunk, todo = todo[:n_take], todo[n_take:]
                with ThreadPoolExecutor(max_workers=self.workers) as ex:
                    res = list(ex.map(lambda x: self.evaluate(ctx, sm, fam, x["params"], shift), chunk))
                for x, r in zip(chunk, res):
                    pend["results"][x["key"]] = r
                self.n_session += len(chunk)
                atomic_write_json(rec, path)
            # ---- close the batch: tell in trial order
            t0 = time.perf_counter()
            for x in sorted(pend["plan"], key=lambda z: z["number"]):
                t = {"number": x["number"], "raw": x["raw"], "dists": x["dists"], "mode": x["mode"],
                     "batch": x["batch"], "key": x["key"], "params": x["params"]}
                if x["reject"]:
                    t.update(state="FAIL", status="REJECTED", reason=x["reject"], value=None)
                elif x["key"] in rec["evals"]:
                    e = rec["evals"][x["key"]]
                    t.update(state=e["state"], status="DUPLICATE", value=e["value"], duplicate_of=e["number"])
                elif x["key"] in pend["results"]:
                    r = pend["results"][x["key"]]
                    ok = r["status"] == "OK" and r.get("score") is not None
                    t.update(state="COMPLETE" if ok else "FAIL", status=r["status"], value=r.get("score") if ok else None)
                    rec["evals"][x["key"]] = {"number": x["number"], "state": t["state"], "value": t["value"],
                                              "params": x["params"], "result": r}
                else:
                    rec["over_budget"].append({"number": x["number"], "key": x["key"]})
                    continue
                rec["trials"].append(t)
            rec["ask_tell_s"] += time.perf_counter() - t0
            rec["batches"] += 1
            rec["pending"] = None
            atomic_write_json(rec, path)
        return rec, True

    @staticmethod
    def best_trial(rec):
        ok = [e for e in rec["evals"].values() if e["state"] == "COMPLETE" and e["value"] is not None]
        if not ok:
            return None
        return max(ok, key=lambda e: (e["value"], -e["number"]))

    @staticmethod
    def study_counts(rec) -> dict:
        tr = rec["trials"]
        return {"proposed": len(tr) + len(rec["over_budget"]), "told": len(tr),
                "unique_evaluated": len(rec["evals"]),
                "unique_valid": sum(1 for e in rec["evals"].values() if e["state"] == "COMPLETE"),
                "duplicates": sum(1 for t in tr if t["status"] == "DUPLICATE"),
                "rejected": sum(1 for t in tr if t["status"] == "REJECTED"),
                "errors": sum(1 for t in tr if t["state"] == "FAIL" and t["status"] not in ("REJECTED", "DUPLICATE")),
                "over_budget_not_evaluated": len(rec["over_budget"]),
                "startup_random_trials": sum(1 for t in tr if t["mode"] == "startup_random"),
                "tpe_trials": sum(1 for t in tr if t["mode"] == "tpe"), "batches": rec["batches"],
                "ask_tell_s": rec["ask_tell_s"]}

    def study_key(self, si, fam, bp_hash, sm, shift_b=None):
        space = json.dumps(self.cfg["domains"]["families"][fam], sort_keys=True) + \
            json.dumps(self.cfg["domains"].get("fixed", {}).get(fam, {}), sort_keys=True)
        return hashlib.sha1(json.dumps({"oracle": self.oracle, "stage": si, "family": fam, "base_plus": bp_hash,
                                        "metric": sm.key, "space": space, "search": self.cfg["search"],
                                        "shift": shift_b}, sort_keys=True).encode()).hexdigest()[:16]

    def shift_offsets(self, si, n_rep, n):
        sc = self.cfg["shift_control"]
        lo = int(float(sc["min_shift_share"]) * n)
        out = []
        for b in range(n_rep):
            rng = np.random.default_rng(np.random.SeedSequence([int(self.cfg["search"]["seed"]), si, 7919, b]))
            out.append(int(rng.integers(lo, n - lo)))
        return out

    # -------------------------------------------------------------- driver
    def run(self, stop_after=None):
        t_start = time.perf_counter()
        self.log(f"[{self.oracle}] dev context ...")
        t0 = time.perf_counter()
        ctx = common.DevContext(self.oracle, self.cfg)
        self.timers.add("io_context", time.perf_counter() - t0)
        self.dir.mkdir(parents=True, exist_ok=True)
        st = self.load_state(ctx)
        if st["status"] == "COMPLETE":
            return st
        st["status"] = "PARTIAL"
        sc = self.cfg["shift_control"]
        try:
            for si, fam in enumerate(self.cfg["search"]["order"]):
                stg = st["stages"].setdefault(str(si), {"family": fam, "status": "PENDING"})
                if stg["status"] in ("ACCEPTED", "ACCEPTED_TECHNICAL", "SKIPPED"):
                    continue
                ts = time.perf_counter()
                accepted = list(st["accepted"])
                sm, names, bp_hash, _X = self.stage_metric(ctx, accepted)
                key = self.study_key(si, fam, bp_hash, sm)
                if stg.get("study_key") not in (None, key):
                    raise RuntimeError(f"stage {si}: study key changed ({stg['study_key']} -> {key}): refusing to mix")
                self.timers.add("reference", sm.timing["reference_s"])
                self.timers.add("control", sm.timing["control_s"])
                stg.update(study_key=key, base_plus_hash=bp_hash, base_plus_columns=len(names),
                           base_plus_accepted=[{"stage": a["stage"], "family": a["family"], "key": a["key"],
                                                "columns": len(a["columns"])} for a in accepted],
                           metric=sm.summary(), metric_key=sm.key, metric_timing=sm.timing, status="SEARCHING",
                           space=gen3.space_description(fam, self.cfg))
                self.save_state(st)
                self.log(f"[s{si} {fam}] X = BASE+ ({len(names)} columns), study {key}")
                path = self.dir / f"stage{si}_{fam}.json"
                rec, done = self.run_study(ctx, sm, si, fam, path, key, stop_after=stop_after)
                stg["counts"] = self.study_counts(rec)
                if not done:
                    st["stop_reason"] = "session limit"
                    self.save_state(st)
                    return st
                best = self.best_trial(rec)
                stg["search_s"] = time.perf_counter() - ts
                if best is None:
                    stg.update(status="SKIPPED", reason="no valid evaluated configuration")
                    self.save_state(st)
                    continue
                Zb = gen3.make(fam, best["params"]).run(ctx.cols)
                cnames = gen3.column_names(fam, best["params"])
                conf = sm.evaluate(Zb, cnames, roles=("confirm",))
                stg["best"] = {"number": best["number"], "key": gen3.key(fam, best["params"]), "params": best["params"],
                               "score": best["value"], "result": best["result"], "columns": cnames,
                               "confirm": conf}
                # ---- shift replicas of the whole search (technical / full calibration)
                tech = sc.get("technical", {})
                n_rep = 0
                if self.oracle == tech.get("oracle") and fam == tech.get("family"):
                    n_rep = int(tech["replicas"])
                if n_rep:
                    offs = self.shift_offsets(si, n_rep, ctx.n)
                    reps = stg.setdefault("shift_replicas", {})
                    for b, o in enumerate(offs):
                        if str(b) in reps and reps[str(b)].get("done"):
                            continue
                        t1 = time.perf_counter()
                        k2 = self.study_key(si, fam, bp_hash, sm, shift_b=[b, o])
                        r2, d2 = self.run_study(ctx, sm, si, fam, self.dir / f"stage{si}_{fam}_shift{b}.json", k2,
                                                shift=o, stop_after=stop_after)
                        if not d2:
                            st["stop_reason"] = "session limit"
                            self.save_state(st)
                            return st
                        bb = self.best_trial(r2)
                        reps[str(b)] = {"shift": o, "M_b": bb["value"] if bb else None, "done": True,
                                        "counts": self.study_counts(r2), "seconds": time.perf_counter() - t1}
                        self.save_state(st)
                    M = [r["M_b"] for r in reps.values() if r["M_b"] is not None]
                    s = best["value"]
                    stg["shift_control"] = {"replicas": len(M), "M_b": M, "s": s,
                                            "p_emp": (1 + sum(1 for v in M if v >= s)) / (len(M) + 1),
                                            "resolution": 1.0 / (len(M) + 1),
                                            "role": "technical (function / cost), not a threshold calibration"
                                            if len(M) < int(sc["replicas_full"]) else "full"}
                s, cs = best["value"], conf["score"]
                full = stg.get("shift_control", {}).get("replicas", 0) >= int(sc["replicas_full"])
                why = []
                if not s > 0:
                    why.append(f"best score {s:.4g} <= 0")
                if cs is None or not cs > 0:
                    why.append(f"confirmation score {cs} not > 0")
                if full and stg["shift_control"]["p_emp"] > float(sc["alpha"]):
                    why.append(f"p_emp {stg['shift_control']['p_emp']:.3f} > alpha {sc['alpha']}")
                if why:
                    stg.update(status="SKIPPED", reason="; ".join(why))
                else:
                    stg.update(status="ACCEPTED" if full else "ACCEPTED_TECHNICAL",
                               reason=("s > 0, confirmation > 0" + (", p_emp <= alpha" if full else
                                                                    " (no full background calibration: provisional)")))
                    st["accepted"].append({"stage": si, "family": fam, "key": stg["best"]["key"],
                                           "params": best["params"], "columns": cnames, "score": s,
                                           "confirm_score": cs, "status": stg["status"]})
                st["unique_evaluations"] = sum(v.get("counts", {}).get("unique_evaluated", 0)
                                               for v in st["stages"].values())
                stg["stage_s"] = time.perf_counter() - ts
                self.log(f"[s{si} {fam}] {stg['status']}: {stg['reason']} (s={s:.4g}, confirm={cs})")
                self.save_state(st)
            st["status"] = "COMPLETE"
            st["complete_note"] = ("declared technical run complete (every stage decided); NOT a check of the metric, "
                                   "not a threshold calibration, not a Student choice, not a profitability statement")
        except Exception as ex:
            st["status"] = "FAILED"
            st["error"] = f"{type(ex).__name__}: {ex}"
            st["traceback"] = traceback.format_exc()[-4000:]
            self.save_state(st)
            raise
        st["wall_s_session"] = time.perf_counter() - t_start
        self.save_state(st)
        return st

    # -------------------------------------------------------------- optimizer comparison
    def compare(self, families=None):
        """v2-style random + perturbation with the same 128 unique valid evaluations at the stage reference of the
        finished TPE study (same StageMetric); results -> stage{si}_{fam}_randref.json."""
        ctx = common.DevContext(self.oracle, self.cfg)
        st = self.load_state(ctx)
        out = {}
        for fam in families or self.cfg["comparison"]["families"]:
            si = self.cfg["search"]["order"].index(fam)
            stg = st["stages"].get(str(si), {})
            if "best" not in stg and stg.get("status") != "SKIPPED":
                raise RuntimeError(f"TPE stage {si} {fam} not finished")
            accepted = [a for a in st["accepted"] if a["stage"] < si]
            sm, names, bp_hash, _X = self.stage_metric(ctx, accepted)
            if stg.get("metric_key") and sm.key != stg["metric_key"]:
                raise RuntimeError("stage metric differs from the TPE stage")
            path = self.dir / f"stage{si}_{fam}_randref.json"
            rec = json.loads(path.read_text()) if path.exists() else {"records": [], "phases_done": [],
                                                                      "wall_s": 0.0}
            rr = self.cfg["comparison"]["random_refine"]
            seen = {r["key"] for r in rec["records"]}
            for ph in range(0, int(rr["rounds"]) + 1):
                if ph in rec["phases_done"]:
                    continue
                t0 = time.perf_counter()
                plan = tpe3.random_refine_plan(fam, self.cfg, si, ph, rec["records"], seen)
                with ThreadPoolExecutor(max_workers=self.workers) as ex:
                    res = list(ex.map(lambda x: self.evaluate(ctx, sm, fam, x["params"]), plan))
                for x, r in zip(plan, res):
                    ok = r["status"] == "OK" and r.get("score") is not None
                    rec["records"].append(dict(x, value=r.get("score") if ok else None, status=r["status"],
                                               gen_s=r.get("gen_s"), metric_s=r.get("metric_s")))
                rec["phases_done"].append(ph)
                rec["wall_s"] += time.perf_counter() - t0
                atomic_write_json(rec, path)
            out[fam] = rec
        return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="v3 sequential TPE generator search (configs/feature_generators.json)")
    ap.add_argument("--oracle", action="append", help="Oracle id (default: data.oracles_trial of the config)")
    ap.add_argument("--stop-after", type=int, default=None, help="session limit of evaluations (resume test)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--no-compare", action="store_true")
    a = ap.parse_args(argv)
    cfg = gen3.config_v3()
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)   # noqa: E731
    for o in a.oracle or cfg["data"]["oracles_trial"]:
        s = Search3(o, cfg, log=log, workers=a.workers)
        st = s.run(stop_after=a.stop_after)
        print(json.dumps({"oracle": o, "status": st["status"], "unique": st.get("unique_evaluations"),
                          "accepted": [(x["family"], x["key"]) for x in st["accepted"]],
                          "stages": {k: v.get("status") for k, v in st["stages"].items()}}, indent=1), flush=True)
    if not a.no_compare and a.stop_after is None:
        c = cfg["comparison"]
        s = Search3(c["oracle"], cfg, log=log, workers=a.workers)
        if (s.dir / "state.json").exists() and json.loads((s.dir / "state.json").read_text())["status"] == "COMPLETE":
            s.compare()


if __name__ == "__main__":
    main()
