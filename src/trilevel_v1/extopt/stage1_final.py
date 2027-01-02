"""Stage-1 final check as its own named run (user 2026-12-17: not referred to by the study's name).

Takes a stopped or finished meta_ladder study, picks the top N by the raw ladder mean and the top M by the GP mean
(union, order: raw then GP), runs every pick on the final seeds and ranks by the mean SQN over all its seeds
(ladder + final; any inadmissible seed -> the inadmissible value). The selection is frozen in selection.json on the
first call, so a restart never re-picks. Seed runs are the source study's own children (meta_ladder --seed-run),
written into the source study's folder; this run writes only its selection, log and result.

    python -m trilevel_v1.extopt.stage1_final configs/stage1_final_check_1.json
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from . import common as C


def configure_source(fc: dict):
    """Configure the source study driver (`meta_ladder` default, or `meta9`) without touching frozen plans."""
    src = fc["source_study"]
    driver = src.get("driver", "meta_ladder")
    if driver == "meta_ladder":
        os.environ["TRILEVEL_META_LADDER_CONFIG"] = src["config"]
        from . import gp_smooth as G, meta6 as B, meta_ladder as ML, run as R
        ML.configure()
        ML.M7.reuse_v6 = ML.reuse_none
        return G, B, ML, R
    if driver == "meta9":
        os.environ["TRILEVEL_META9_CONFIG"] = src["config"]
        from . import gp_smooth as G, meta6 as B, meta9 as M9, meta_ladder as ML, run as R
        M9.CONFIG = C.ROOT / src["config"]
        M9.configure()
        return G, B, ML, R
    if driver in ("meta10", "meta10_q75"):
        from types import SimpleNamespace
        from . import meta6 as B, meta10 as M10, meta_ladder as ML, run as R
        if driver == "meta10":
            M10.configure(src["config"])
        else:
            from . import meta10_q75 as M10Q
            M10Q.configure(src["config"])
        G = SimpleNamespace(assess=lambda pts, starts=20: M10.gp_assess_v10(M10.config(), pts, starts=starts))
        return G, B, ML, R
    raise SystemExit(f"unknown source_study.driver: {driver!r}")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) != 1:
        raise SystemExit("usage: python -m trilevel_v1.extopt.stage1_final configs/<final check>.json")
    fc_path = C.ROOT / argv[0]
    fc = C.jread(fc_path)
    if fc is None:
        raise SystemExit(f"missing {fc_path}")
    G, B, ML, R = configure_source(fc)
    sel_cfg = fc["selection"]
    if sel_cfg.get("refill_on_overlap") is not None:
        raise SystemExit("refill_on_overlap is not implemented: the user has not decided it")
    seeds = [int(s) for s in fc["final_seeds"]]
    out = C.ROOT / "data" / "results" / "trilevel" / fc["name"]
    out.mkdir(parents=True, exist_ok=True)
    C.high_qos()
    B.keep_awake()
    cfg = B.config()
    rules = B.pnl_rules()
    with C.coordinator_lock(cfg), B.fee_crlf():
        B.require_plan(cfg)
        led = R.load_ledger(cfg)
        by = {t["name"]: t for t in led["trials"]}
        sel = C.jread(out / "selection.json")
        if sel is None:
            pool = [t for t in led["trials"] if t["state"] == R.COMPLETE and t.get("admissible")]
            if any(int(s) in seeds for t in pool for s in t["seeds"]):
                raise RuntimeError("a final seed was already used by the study")
            raw = [t["name"] for t in sorted(pool, key=lambda t: -t["Y"])[:int(sel_cfg["raw_top"])]]
            a = G.assess(ML.gp_points(led["trials"]), starts=int(sel_cfg["gp_starts"]))
            if a is None:
                raise RuntimeError("too little data for the GP assessment")
            gp = [n for n, _ in sorted(a["trials"].items(), key=lambda kv: kv[1]["rank"])[:int(sel_cfg["gp_top"])]]
            picks = list(dict.fromkeys(raw + gp))
            sel = {"raw_top": raw, "gp_top": gp, "picks": picks, "n_told": len(pool),
                   "gp": {k: v for k, v in a.items() if k != "trials"},
                   "gp_trials": {n: a["trials"][n] for n in a["trials"]}, "t": C.now()}
            C.jwrite(sel, out / "selection.json")
        picks = [by[n] for n in sel["picks"]]
        C.log(f"{fc['name']}: picks {sel['picks']} (raw {sel['raw_top']}, GP {sel['gp_top']}), seeds {seeds}")
        lanes = B.Lanes(cfg)
        done = set()
        try:
            while True:
                lanes.poll()
                for t in picks:
                    if t["name"] not in done and all(B.seed_result(cfg, t["teacher_id"], s) for s in seeds):
                        done.add(t["name"])
                        rs = [B.seed_result(cfg, t["teacher_id"], s) for s in seeds]
                        C.log(f"{fc['name']}: {t['name']} final seeds " + ", ".join(
                            f"s{r['seed']} " + (f"{r['value']:+.3f}" if r["admissible"] else "inadmissible")
                            for r in rs))
                todo = [(t, s) for t in picks for s in seeds if B.seed_result(cfg, t["teacher_id"], s) is None]
                if not todo and not lanes.busy():
                    break
                for t, s in todo:
                    if (t["teacher_id"], s) not in lanes.runs and lanes.seed(t["name"], t["teacher_id"], s):
                        C.log(f"{fc['name']}: {t['name']} s{s} started")
                time.sleep(3)
        finally:
            lanes.stop()
        rows = []
        for t in picks:
            ss = [int(s) for s in t["seeds"]] + seeds
            rs = [B.seed_result(cfg, t["teacher_id"], s) for s in ss]
            y, adm = B.trial_value(rs, rules)
            g = sel["gp_trials"].get(t["name"], {})
            rows.append({"name": t["name"], "params": t["params"], "search_value": t["Y"],
                         "gp_mean": g.get("mean"), "gp_rank": g.get("rank"),
                         "picked_by": [k for k in ("raw_top", "gp_top") if t["name"] in sel[k]],
                         "final_value": y, "admissible": adm,
                         "final_seeds_mean": B.trial_value(rs[len(t["seeds"]):], rules)[0],
                         "seeds": {str(r["seed"]): {"value": r["value"], "admissible": r["admissible"]} for r in rs}})
        rows.sort(key=lambda r: (not bool(r["admissible"]), -float(r["final_value"])))
        C.jwrite({"name": fc["name"], "source_study": fc["source_study"]["config"], "rule": fc["value"],
                  "final_seeds": seeds, "selection": {k: sel[k] for k in ("raw_top", "gp_top", "picks")},
                  "leader": rows[0]["name"], "trials": rows, "t": C.now()}, out / "result.json")
        C.log(f"{fc['name']}: result " + " | ".join(f"{r['name']} {r['final_value']:+.3f}" for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
