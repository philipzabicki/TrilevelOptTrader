"""Stage-1 Hall of Fame: one leader per historical Oracle-parameter study (user 2026-12-15 22:15 Warsaw).

Rule (user): the leader of each study by the metric that study used; when a study's metric changed (or it was
rescored by a later metric) the leader under each metric enters (user 2026-12-15 22:24: v5 t77 and t70); a study enters only when its leader has the full
current parameter set (f_mode, f, h_min, tau, W). Read-only over the stored ledgers; writes reports/stage1_hall_of_fame.json.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data" / "results"
CURRENT = ("f_mode", "f", "h_min", "tau", "W")

# study, ledger, leader, how the study chose it
STUDIES = [
    ("oracle_external_opt_v1_1", "extopt/run_20261115_causal/trials.json", "t06",
     "pareto.select (X-Y front, knee rule), extopt/run_20261115_causal/winner_check.json"),
    ("trilevel_single_selection_v2", "trilevel/trilevel_single_selection_v2/trials.json", "t13",
     "first metric (16 trials): X-Y Pareto knee, trilevel_single_selection_v2/pareto.json"),
    ("trilevel_single_selection_v2", "trilevel/trilevel_single_selection_v2/trials.json", "t19",
     "metric after the change: highest student_log_equity_ratio, trilevel_single_selection_v2/student_selection.json"),
    ("trilevel_ninefold_student_v3", "trilevel/trilevel_ninefold_student_v3/trials.json", "t24",
     "highest student_mean_ninefold_log_equity_ratio (no selection file; highest stored value)"),
    ("trilevel_full_oracle_v4", "trilevel/trilevel_full_oracle_v4/trials.json", "t221",
     "highest student_log_equity_ratio with the July zero-Oracle penalty, trilevel_full_oracle_v4/student_selection.json"),
    ("trilevel_full_oracle_v4", "trilevel/trilevel_full_oracle_v4/trials.json", "t258",
     "highest student_log_equity_ratio before the July zero-Oracle rule (penalised to -1 by that rule; user "
     "2026-12-15 22:27: in the Hall of Fame anyway, the new study re-evaluates it)"),
    ("trilevel_meta_v5", "trilevel/trilevel_meta_v5/trials.json", "t77",
     "CE drop, leader by seed averaging (docs/STAN_PROJEKTU.md journal 12-09)"),
    ("trilevel_meta_v5", "trilevel/trilevel_meta_v5/trials.json", "t70",
     "SQN rescoring of v5 with seeds 38-41 (docs/STAN_PROJEKTU.md journal 12-12)"),
    ("trilevel_meta_v6", "trilevel/trilevel_meta_v6/trials.json", "t01",
     "highest mean SQN of 2 seeds (study stopped after 71 trials, no final check)"),
    ("trilevel_meta_v7", "trilevel/trilevel_meta_v7/trials.json", "t00",
     "final check of the top 3 on seeds 39-41 (trilevel_meta_v7/final.json)"),
]
EXCLUDED = [
    ("oracle_external_opt_v1", "extopt/run_20261115", "TECHNICAL_INVALID (protocol_invalid.json: future rows in the "
     "feature-study hash), 2 trials; rerun as oracle_external_opt_v1_1"),
    ("trilevel_meta_v5 superseded runs", "trilevel/trilevel_meta_v5/superseded_20261208_*",
     "restarts of v5 replaced on 2026-12-08 (protocol changed), not separate studies"),
]


def key(p: dict) -> tuple:
    return (p["f_mode"], p.get("f_hex"), p["h_min"], p.get("tau_hex"), p["W"])


def main() -> None:
    rows, seen = [], {}
    for study, path, leader, how in STUDIES:
        led = json.loads((RES / path).read_text(encoding="utf-8"))
        t = next(x for x in led["trials"] if x["name"] == leader)
        p = t["params"]
        full = all(k in p for k in CURRENT if not (k == "f" and p.get("f_mode") != "finite"))
        k = key(p)
        rows.append({"study": study, "objective": led.get("objective"), "leader": leader,
                     "value": t.get("objective_Y", t["Y"]), "raw_Y": t["Y"], "how_chosen": how,
                     "complete_trials": sum(1 for x in led["trials"] if x["state"] == "COMPLETE"),
                     "full_current_params": full, "params": p,
                     "same_params_as": seen.get(k), "how": how})
        seen.setdefault(k, f"{study}/{leader}")
    out = {"rule": "user 2026-12-15: one leader per stage-1 study by that study's own metric; only leaders with the "
                   "full current parameter set (f_mode, f, h_min, tau, W)",
           "hall_of_fame": [r for r in rows if r["full_current_params"]],
           "unique_param_sets": len({key(r["params"]) for r in rows if r["full_current_params"]}),
           "excluded": [{"study": s, "where": w, "reason": r} for s, w, r in EXCLUDED]}
    (ROOT / "reports" / "stage1_hall_of_fame.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                                              encoding="utf-8")
    for r in rows:
        p = r["params"]
        print(f"{r['study']:30} {r['leader']:5} {r['value']:+.4f}  f {p.get('f') if p.get('f') is None else format(p['f'], '.4g')} ({p['f_mode']}) h_min {p['h_min']} "
              f"tau {p['tau']:.3g} W {p['W']}" + (f"  = {r['same_params_as']}" if r["same_params_as"] else ""))


if __name__ == "__main__":
    main()
