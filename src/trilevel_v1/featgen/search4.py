"""Sequential per-Oracle fit v4 (config `fit_v4`, campaign `fit_v4.campaign`; contract §23, §25).

    for a concrete Oracle:
        S = BASE
        for each generator in the fixed order (RP, VP, ADX, MACD, CHAIKIN, KC, BB, STOCH, MA):
            freeze S (BASE+) -> one stage case: own reference, masks, schemes, three fixed shifts (Oracle, data, stage,
            BASE+ hash), confirm shifts
            new TPE study (own history, stage seed = stable hash of (main seed, oracle id, stage, generator)) until the
            FIXED budget of unique valid evaluations (working precision of the campaign, e.g. hist-f32)
            winner (max score_v4, exact tie -> earlier proposal) -> confirmation on the confirm block
            verification of the winner in the cpu-f64 reference arithmetic (ranking and confirmation, s0..s3,
            score_v4; tolerance 1e-5 + 1e-3 |ref|) on the SAME case through the read-only exact path; the decision
            uses the float64 values: accepted <=> ranking score_v4 > 0 and confirmation score_v4 > 0 -> S grows by the
            WHOLE output set; else the generator is skipped and S is unchanged
            verification outside the tolerance -> the stage is repeated once in cpu-f64 with its full budget, a new
            history and its own scope (no oscillation)
Every stage starts a new study; nothing is carried over between generators or Oracles; S does not change while a
stage is searched. Told values (working precision) and the float64 verification are stored apart; the TPE history
is never rewritten with values of another execution.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

from hlhist.io import atomic_write_json

from . import common, eval4, gen3, metric4, study4

DONE = ("ACCEPTED_V4", "SKIPPED", "NOT_APPLICABLE_CONTROL_LOSS_ZERO")
SEARCH4_VERSION = "search4-2.0"


def stage_seed(main_seed: int, oracle: str, stage: int, family: str) -> int:
    """Deterministic stage seed: sha256 of JSON [main seed, oracle id, stage number, generator] (never Python hash(),
    time or task order)."""
    h = hashlib.sha256(json.dumps([int(main_seed), str(oracle), int(stage), str(family)]).encode()).digest()
    return int.from_bytes(h[:4], "little") % (2 ** 31 - 1)


def tol(ref: float) -> float:
    return 1e-5 + 1e-3 * abs(ref)


def compare_exec(told: dict, exact: dict) -> dict:
    """told / exact: {'s': [s0..s3], 'score_v4': x} of the same configuration in two arithmetics -> per value
    |diff| <= tol(exact) (None must match None), near-zero flags (|exact| within its tolerance band)."""
    rows, ok = [], True
    for name, a, b in [(f"s{i}", told["s"][i], exact["s"][i]) for i in range(len(exact["s"]))] + \
            [("score_v4", told.get("score_v4"), exact.get("score_v4"))]:
        if a is None or b is None:
            good = a is None and b is None
            rows.append({"value": name, "told": a, "f64": b, "abs_err": None, "tol": None, "pass": good,
                         "near_zero": False})
        else:
            e = abs(float(a) - float(b))
            good = e <= tol(b)
            rows.append({"value": name, "told": a, "f64": b, "abs_err": e, "tol": tol(b), "pass": good,
                         "near_zero": abs(float(b)) <= tol(b), "sign_differs": (a > 0) != (b > 0)})
        ok &= good
    errs = [r["abs_err"] for r in rows if r["abs_err"] is not None]
    return {"pass": bool(ok), "max_abs_err": max(errs) if errs else None, "rows": rows,
            "near_zero": [r["value"] for r in rows if r["near_zero"]]}


def control_loss_zero(case) -> bool:
    sm = case.sm
    t = float(sm.cfg["score"]["zero_control_rel_tol"])
    Lc = sum(sm.schemes[r]["L_control"] for r in metric4.RANKING)
    L0 = sum(sm.schemes[r]["L_zero"] for r in metric4.RANKING)
    return Lc <= t * L0 or Lc <= 0


class Search4:
    def __init__(self, oracle: str, cfg: dict, out_dir: Path, order, budgets: dict, seed: int,
                 precision: str = "hist-f32", workers: int = 8, pool=None, gate=None, shared=None, prep=None,
                 plan_id: str | None = None, log=print, cache_dir: Path | None = None,
                 max_proposal_factor: float = 20.0, method: str = "tpe", progress: dict | None = None,
                 inflight: int | None = None):
        self.cfg = cfg
        self.oracle = oracle
        self.order = list(order)
        self.budgets = {k: int(v) for k, v in budgets.items()}
        self.seed = int(seed)
        self.precision = precision
        self.workers = int(workers)
        self.pool, self.gate, self.shared, self.prep = pool, gate, shared, prep
        self.plan_id = plan_id
        self.log = log
        self.cache_dir = cache_dir
        self.mpf = float(max_proposal_factor)
        self.method = method
        self.inflight = inflight
        self.progress = progress if progress is not None else {}
        self.dir = Path(out_dir)
        self.seeds = {str(si): stage_seed(self.seed, oracle, si, fam) for si, fam in enumerate(self.order)}

    # ---- case construction (stage preparation: F0 / control / traces use parallel Numba kernels)
    def _case(self, accepted, si, precision, ctx):
        def build():
            return eval4.Case(self.oracle, self.cfg, list(accepted), ctx=ctx, log=lambda *a: None,
                              label=f"stage{si}", stage=si, precision=precision, cache_dir=self.cache_dir)
        if self.prep is None:
            return build()
        return self.prep(build)

    def _new_state(self, ctx):
        return {"oracle": self.oracle, "version": SEARCH4_VERSION, "plan_id": self.plan_id, "order": self.order,
                "method": self.method, "budgets": self.budgets, "seed": self.seed, "stage_seeds": self.seeds,
                "precision": self.precision, "metric4": metric4.METRIC4_VERSION,
                "max_proposal_factor": self.mpf, "stages": {}, "accepted": [], "status": "PARTIAL",
                "data_ranges_read": {"ohlcv_base_rows": [0, int(ctx.n)], "targets": "calibration",
                                     "holdout_read": False}, "versions": ctx.versions}

    def check_state(self, st):
        """Whole-campaign consistency, checked BEFORE any completed stage is skipped."""
        want = {"plan_id": self.plan_id, "order": self.order, "method": self.method, "budgets": self.budgets,
                "seed": self.seed, "stage_seeds": self.seeds, "precision": self.precision,
                "metric4": metric4.METRIC4_VERSION, "max_proposal_factor": self.mpf}
        bad = {k: (st.get(k), v) for k, v in want.items() if st.get(k) != v}
        if bad:
            raise RuntimeError(f"{self.oracle}: stored fit state differs from the plan ({sorted(bad)}): refusing to mix")
        acc = [a["stage"] for a in st["accepted"]]
        done_acc = [int(k) for k, s in st["stages"].items() if s["status"] == "ACCEPTED_V4"]
        if sorted(acc) != sorted(done_acc):
            raise RuntimeError(f"{self.oracle}: accepted list does not match the stage statuses")

    def run(self, deadline: float | None = None, ctx=None) -> dict:
        self.dir.mkdir(parents=True, exist_ok=True)
        sp = self.dir / "state.json"
        ctx = ctx or common.DevContext(self.oracle, self.cfg, shared=self.shared)
        st = json.loads(sp.read_text()) if sp.exists() else self._new_state(ctx)
        self.check_state(st)
        if st["versions"]["targets_dev_sha256"] != ctx.versions["targets_dev_sha256"] or \
                st["versions"]["mask_hash"] != ctx.versions["mask_hash"] or \
                st["versions"]["base"] != ctx.versions["base"]:
            raise RuntimeError(f"{self.oracle}: targets / mask / BASE changed since the fit started: refusing to mix")
        atomic_write_json(st, sp)
        for si, fam in enumerate(self.order):
            stg = st["stages"].setdefault(str(si), {"family": fam, "status": "PENDING", "seed": self.seeds[str(si)],
                                                    "budget": self.budgets[fam], "exec": self.precision,
                                                    "runs": {}})
            if stg["status"] in DONE:
                continue
            if stg["status"] == "STALLED":
                self.log(f"[{self.oracle} s{si} {fam}] STALLED (diagnosis needed): stop this Oracle")
                st["status"] = "STALLED"
                atomic_write_json(st, sp)
                return st
            r = self._stage(st, stg, si, fam, ctx, sp, deadline)
            if r != "DONE":
                st["status"] = r
                atomic_write_json(st, sp)
                return st
            self.log(f"[{self.oracle} s{si} {fam}] {stg['status']} ({stg.get('reason')})")
        st["status"] = "COMPLETE"
        atomic_write_json(st, sp)
        return st

    def _stage(self, st, stg, si, fam, ctx, sp, deadline) -> str:
        t0 = time.perf_counter()
        B = int(self.budgets[fam])
        while True:
            exe = stg["exec"]
            self.progress.update(stage=si, family=fam, exec=exe, n_valid=0, budget=B, phase="prepare")
            tp = time.perf_counter()
            case = self._case(st["accepted"], si, exe, ctx)
            prep_s = time.perf_counter() - tp
            run = stg["runs"].setdefault(exe, {})
            if run.get("scope") not in (None, case.scope):
                raise RuntimeError(f"{self.oracle} stage {si}: scope changed ({run['scope']} -> {case.scope})")
            run.update(scope=case.scope, exec_id=case.sm.exec_id, base_plus_hash=case.bp_hash,
                       base_plus_columns=case.n_x, base_plus_names_n=len(case.x_names), shifts=case.sm.shifts,
                       confirm_shifts=case.sm.confirm_shifts, reference_cached=case.timing["reference_cached"])
            run.setdefault("prepare_s", []).append(prep_s)
            if control_loss_zero(case):
                stg.update(status="NOT_APPLICABLE_CONTROL_LOSS_ZERO",
                           reason="control loss of the ranking schemes is zero (contract: nothing to improve)",
                           stage_s=stg.get("stage_s", 0.0) + time.perf_counter() - t0)
                atomic_write_json(st, sp)
                return "DONE"
            stg["status"] = "SEARCHING"
            atomic_write_json(st, sp)
            ev = eval4.Evaluator(case, self.workers, inflight=self.inflight, pool=self.pool, gate=self.gate)
            self.progress["phase"] = "search"
            path = self.dir / f"stage{si}_{fam}_{exe}.json"
            rec = study4.run_study(case, ev, fam, self.method, stg["seed"], B, path, self.cfg, confirm_at=(B,),
                                   log=self.log, deadline=deadline, max_proposal_factor=self.mpf,
                                   progress=self.progress)
            run.update(study=path.name, run_key=rec["run_key"], study_status=rec["status"],
                       n_valid=study4.n_valid(rec), proposals=sum(len(b["proposals"]) for b in rec["batches"]),
                       duplicates=sum(b.get("duplicates", 0) for b in rec["batches"]),
                       rejected=sum(b.get("rejected", 0) for b in rec["batches"]),
                       failed=sum(1 for e in rec["evals"].values() if e.get("score_v4") is None),
                       wall_s=rec["wall_s"], propose_s=rec["propose_s"], tell_s=rec["tell_s"],
                       replay_s=rec.get("replay_s", 0.0), sessions=rec["sessions"])
            if rec["status"] == "STALLED":
                stg.update(status="STALLED", reason=f"proposal limit {self.mpf} x budget reached: {rec['stalled']}")
                atomic_write_json(st, sp)
                return "STALLED"
            if rec["status"] != "BUDGET_REACHED" or B in rec.get("confirm_skipped", []) or \
                    (rec["winners"].get(str(B)) and rec["winners"][str(B)] not in rec["confirm"]):
                stg["status"] = "PARTIAL"
                atomic_write_json(st, sp)
                return "PARTIAL_TIME_LIMIT"
            wk = rec["winners"].get(str(B))
            if wk is None:
                raise RuntimeError(f"{self.oracle} stage {si}: budget reached without a valid evaluation")
            w, cf = rec["evals"][wk], rec["confirm"][wk]
            best = {"key": wk, "params": w["params"], "order": w["order"],
                    "told": {"exec": exe, "s": w["s"], "score_v4": w["score_v4"]},
                    "confirm_told": {"exec": exe, "s": cf.get("s"), "score_v4": cf.get("score_v4")},
                    "z_columns": w.get("z_columns")}
            # ---- float64 verification of the winner (read-only exact path of the same case)
            if exe == "cpu-f64":
                v64 = {"exec": "cpu-f64", "ranking": best["told"], "confirm": best["confirm_told"],
                       "note": "stage evaluated in cpu-f64: told values are the reference values"}
                passed = True
            else:
                v64 = run.get("verification")
                if v64 is None or v64.get("key") != wk:
                    self.progress["phase"] = "verify"
                    tv = time.perf_counter()
                    it = {"key": wk, "family": fam, "params": w["params"]}
                    rr = ev.run([it], exact=True)["records"][wk]
                    rc = ev.run([dict(it)], confirm=True, exact=True)["records"][wk]
                    if rr.get("status") == "PENDING" or rc.get("status") == "PENDING":
                        return "PARTIAL_TIME_LIMIT"
                    ranking = {"s": rr["s"], "score_v4": rr["score_v4"]}
                    confirm = {"s": rc["s"], "score_v4": rc["score_v4"]}
                    v64 = {"exec": "cpu-f64", "key": wk, "ranking": ranking, "confirm": confirm,
                           "check_ranking": compare_exec(best["told"], ranking),
                           "check_confirm": compare_exec(best["confirm_told"], confirm),
                           "seconds": time.perf_counter() - tv}
                    v64["pass"] = v64["check_ranking"]["pass"] and v64["check_confirm"]["pass"]
                    run["verification"] = v64
                    atomic_write_json(st, sp)
                passed = v64["pass"]
            best["verification"] = v64
            run["best"] = best
            if not passed:
                if exe == "cpu-f64":
                    raise RuntimeError("unreachable")
                stg.setdefault("exec_fallback", []).append(
                    {"from": exe, "to": "cpu-f64", "reason": "float64 verification of the winner outside the "
                     "technical tolerance", "max_abs_err": [v64["check_ranking"]["max_abs_err"],
                                                            v64["check_confirm"]["max_abs_err"]]})
                stg["exec"] = "cpu-f64"
                atomic_write_json(st, sp)
                del case, ev
                gc.collect()
                continue
            r64, c64 = v64["ranking"]["score_v4"], v64["confirm"]["score_v4"]
            ok = (r64 is not None and r64 > 0) and (c64 is not None and c64 > 0)
            stg["best"] = best
            stg["decision_exec"] = "cpu-f64"
            stg["n_valid"] = run["n_valid"]
            stg["base_plus_columns"] = case.n_x
            if ok:
                cols = gen3.column_names(fam, w["params"])
                st["accepted"].append({"stage": si, "family": fam, "key": wk, "params": w["params"], "columns": cols,
                                       "semantics": gen3.SEMANTICS[fam], "score_v4_f64": r64,
                                       "confirm_score_v4_f64": c64, "score_v4_told": w["score_v4"],
                                       "confirm_score_v4_told": cf.get("score_v4"), "exec": exe})
                stg.update(status="ACCEPTED_V4", reason="float64 ranking score_v4 > 0 and confirmation score_v4 > 0",
                           columns_added=len(cols))
            else:
                stg.update(status="SKIPPED", reason=f"float64 ranking score_v4 {r64}, confirmation {c64} "
                           "(rule: both > 0)", columns_added=0)
            stg["stage_s"] = stg.get("stage_s", 0.0) + time.perf_counter() - t0
            atomic_write_json(st, sp)
            del case, ev
            gc.collect()
            return "DONE"


def main(argv=None):
    ap = argparse.ArgumentParser(description="v4 sequential fit of ONE Oracle (the campaign driver is campaign4)")
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--precision", default="hist-f32")
    a = ap.parse_args(argv)
    cfg = gen3.config()
    camp = cfg["fit_v4"]["campaign"]
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)     # noqa: E731
    st = Search4(a.oracle, cfg, Path(a.out), cfg["fit_v4"]["order"], camp["budgets"], cfg["fit_v4"]["seed"],
                 precision=a.precision, workers=a.workers, log=log).run()
    print(json.dumps({k: st[k] for k in ("oracle", "status")}, indent=1, default=str))


if __name__ == "__main__":
    main()
