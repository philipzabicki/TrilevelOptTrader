"""Sequential per-Oracle fit v4 (config `fit_v4`; contract §23). NOT run as a campaign in this task: the driver exists so
that the planned fit is executable and tested (small budgets).

    for a concrete Oracle:
        S = BASE
        for each generator in fit_v4.order (measured cost, slowest first):
            new study (own history) of the recommended optimizer against the frozen S, score_v4 told to it
            (three fixed shifts derived from Oracle, data, stage and the BASE+ hash)
            end -> winner (max score_v4) -> confirmation on the confirm block with three other shifts
            accepted (score_v4 > 0 and confirmation score_v4 > 0) -> S grows by the WHOLE output set; else S unchanged
Every stage starts a new study; nothing is carried over between generators or Oracles; S does not change while a
stage is searched. Budgets: unique valid evaluations per generator from fit_v4.budgets[variant] (T / measured cost);
the forecast of a stage may be updated from its own BASE+ (recorded), the objective never changes mid-run.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from hlhist.io import atomic_write_json

from . import common, data, eval4, gen3, metric4, study4


class Search4:
    def __init__(self, oracle: str, cfg: dict | None = None, root: Path | None = None, workers: int = 8,
                 variant: str | None = None, log=print, order=None, methods=None, budgets=None, seed=None):
        self.cfg = cfg or gen3.config()
        f = self.cfg["fit_v4"]
        self.oracle = oracle
        self.variant = variant or f["default_variant"]
        self.order = list(order or f["order"])
        self.methods = dict(methods or f["methods"])
        self.budgets = dict(budgets or f["budgets"][self.variant]["unique_valid"])
        self.seed = int(seed if seed is not None else f["seed"])
        self.workers = int(workers)
        self.log = log
        self.dir = Path(root or data.ROOT / self.cfg["output"]["search_root_v4"] / "fit") / oracle / self.variant

    def run(self, stop_after_variants: int | None = None) -> dict:
        self.dir.mkdir(parents=True, exist_ok=True)
        sp = self.dir / "state.json"
        ctx = common.DevContext(self.oracle, self.cfg)
        st = json.loads(sp.read_text()) if sp.exists() else {
            "oracle": self.oracle, "variant": self.variant, "order": self.order, "methods": self.methods,
            "budgets": self.budgets, "seed": self.seed, "metric4": metric4.METRIC4_VERSION, "stages": {},
            "accepted": [], "status": "PARTIAL", "data_ranges_read": {"ohlcv_base_rows": [0, ctx.n],
                                                                     "targets": "calibration", "holdout_read": False}}
        if st["order"] != self.order or st["methods"] != self.methods or st["budgets"] != self.budgets:
            raise RuntimeError(f"{sp}: other order / methods / budgets: refusing to mix")
        for si, fam in enumerate(self.order):
            stg = st["stages"].setdefault(str(si), {"family": fam, "status": "PENDING"})
            if stg["status"] in ("ACCEPTED_V4", "SKIPPED"):
                continue
            t0 = time.perf_counter()
            case = eval4.Case(self.oracle, self.cfg, list(st["accepted"]), ctx=ctx, log=lambda *a: None,
                              label=f"stage{si}", stage=si)
            if stg.get("scope") not in (None, case.scope):
                raise RuntimeError(f"stage {si}: scope changed ({stg['scope']} -> {case.scope}): refusing to mix")
            stg.update(scope=case.scope, base_plus_hash=case.bp_hash, base_plus_columns=case.n_x,
                       shifts=case.sm.shifts, confirm_shifts=case.sm.confirm_shifts, method=self.methods[fam],
                       budget=int(self.budgets[fam]), status="SEARCHING")
            atomic_write_json(st, sp)
            ev = eval4.Evaluator(case, self.workers)
            B = int(self.budgets[fam])
            rec = study4.run_study(case, ev, fam, self.methods[fam], self.seed, B, self.dir / f"stage{si}_{fam}.json",
                                   self.cfg, stop_after_variants=stop_after_variants, confirm_at=(B,), log=self.log)
            if rec["status"] != "BUDGET_REACHED":
                st["stop_reason"] = "session limit"
                atomic_write_json(st, sp)
                return st
            wk = rec["winners"].get(str(B))
            if wk is None:
                stg.update(status="SKIPPED", reason="no valid evaluated configuration")
            else:
                w, cf = rec["evals"][wk], rec["confirm"][wk]
                stg["best"] = {"key": wk, "params": w["params"], "s": w["s"], "score_v4": w["score_v4"],
                               "confirm_s": cf.get("s"), "confirm_score_v4": cf.get("score_v4")}
                ok = (w["score_v4"] or 0) > 0 and (cf.get("score_v4") or 0) > 0
                if ok:
                    cols = gen3.column_names(fam, w["params"])
                    st["accepted"].append({"stage": si, "family": fam, "key": wk, "params": w["params"],
                                           "columns": cols, "score_v4": w["score_v4"],
                                           "confirm_score_v4": cf["score_v4"]})
                    stg.update(status="ACCEPTED_V4", reason="score_v4 > 0 and confirmation score_v4 > 0")
                else:
                    stg.update(status="SKIPPED", reason=f"score_v4 {w['score_v4']}, confirmation {cf.get('score_v4')}")
            stg["stage_s"] = time.perf_counter() - t0
            atomic_write_json(st, sp)
            self.log(f"[{self.oracle} s{si} {fam}] {stg['status']} ({stg.get('reason')})")
        st["status"] = "COMPLETE"
        atomic_write_json(st, sp)
        return st


def main(argv=None):
    ap = argparse.ArgumentParser(description="v4 sequential fit (plan; not part of the standard chain)")
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)     # noqa: E731
    st = Search4(a.oracle, variant=a.variant, workers=a.workers, log=log).run()
    print(json.dumps({k: st[k] for k in ("oracle", "status", "accepted")}, indent=1, default=str))


if __name__ == "__main__":
    main()
