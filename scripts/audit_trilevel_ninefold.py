"""Read-only verification of the approved v3 startup, using saved predictions only."""
from __future__ import annotations

import math

from trilevel_v1.extopt import common as C, features as F, market as M, ninefold as N
from trilevel_v1.extopt import run as R, space as S, student as ST


def audit():
    import optuna
    cfg = N.config()
    rd = C.run_dir(cfg)
    plan, ledger = C.jread(rd / "plan.json"), R.load_ledger(cfg)
    source = C.jread(rd / "source_pilot.json")
    if R.n_evaluated(ledger) != 10 or R.authorised(ledger) != 10 or len(ledger["trials"]) != 11:
        raise RuntimeError("audit requires exactly ten authorised/completed trials and the next proposal")
    complete, pending = ledger["trials"][:10], ledger["trials"][10]
    assert [t["origin"] for t in complete] == ["pilot_recomputed"] * 5 + ["random"] * 5
    assert [t["params"] for t in complete[:5]] == [t["params"] for t in N.pilot_top(source["ledger"])]
    assert [t["params"] for t in complete[5:]] == N.random_start(cfg, source["selected"])
    assert len({t["teacher_id"] for t in complete}) == 10
    assert pending["state"] == R.PENDING and pending["Y"] is None and pending["origin"] == "TPE"
    assert pending["sampler"]["n_told"] == 10 and pending["sampler"]["random_calls"] == 0
    assert pending["params"] == N.next_trial(cfg, dict(ledger, trials=complete))["params"]
    assert not C.trial_dir(cfg, pending["teacher_id"]).exists(), "pending trial has costly artifacts"
    db = optuna.load_study(study_name=N.OBJECTIVE, storage=f"sqlite:///{(rd/'optuna.db').as_posix()}")
    assert len(db.trials) == 10 and [d.name for d in db.directions] == ["MAXIMIZE"]
    assert [t.value for t in db.trials] == [t["Y"] for t in complete]
    for old, new in zip(db.trials, complete):
        assert old.params == S._optuna_params(S.from_record(new["params"]))
    inner, outer = N.meta.calendar(C.folds(cfg))
    assert inner == plan["fixed"]["student_cv"] and outer == plan["fixed"]["selection_horizon"]
    grid = M.DevGrid(C.expanding_config(cfg))
    total_configs = total_folds = 0
    checks = []
    for trial in complete:
        tid = trial["teacher_id"]
        od = C.trial_dir(cfg, tid)
        es = C.jread(od / "early_stopping.json")
        E = es["selected_epochs"]
        n = min(map(len, es["curves_J"]))
        means = [sum(curve[e] for curve in es["curves_J"]) / 9 for e in range(n)]
        assert E == min(range(1, n + 1), key=lambda e: means[e - 1])
        sel = F.load_selected(cfg, tid, outer["fold"])
        assert len(sel["steps"]) == 18 and sel["valid_evaluations"] == 2048
        for g in (1, 2):
            for name, limit in plan["fixed"]["generator_allocations"].items():
                rec = C.jread(F.feat_dir(cfg, tid, outer["fold"]) / "studies" / f"g{g}_{name}.json")
                assert rec["status"] == "COMPLETE" and rec["budget"] == limit
                assert sum(e.get("score") is not None for e in rec["evals"].values()) == limit
                total_configs += limit
        logs, ends = [], []
        for fold in inner:
            r = ST.load_result(cfg, tid, fold["fold"])
            assert r and r["model"]["epochs"] == E
            assert r["features"]["unit_key"] == sel["unit_key"] == es["feature_set"]
            assert r["student"]["J"] == es["curves_J"][fold["fold"]][E - 1]
            assert C.sha_file(C.ROOT / r["preprocessing"]) == r["preprocessing_sha256"]
            ST.read_prediction_checked(ST.stud_dir(cfg, tid, fold["fold"]) / "valid_prediction.parquet", r["prediction"])
            end = r["student"]["equity_final"]
            assert math.isfinite(end) and end >= 0 and r["equity0"] == 10000
            logs.append(math.log(end / 10000) if end else -math.inf)
            ends.append(end)
            check = ST.recompute_accounts(cfg, grid, S.from_record(trial["params"]), tid, fold)
            assert check["student_equal"] and check["oracle_equal"]
            total_folds += 1
        independent = math.fsum(logs) / 9
        assert independent == trial["Y"] or abs(independent - trial["Y"]) <= 2e-15
        assert not (od / "final_refit.json").exists()
        assert ST.load_result(cfg, tid, outer["fold"]) is None
        checks.append({"trial": trial["name"], "Y": trial["Y"], "independent_fsum_Y": independent,
                       "fold_equities": ends, "epoch": E, "folds_replayed": 9, "generator_evaluations": 2048})
    # Alter only comparison-Oracle scores: proposals and ranking must remain identical.
    altered = dict(ledger, trials=[dict(t, X=1e12 - t["number"]) for t in complete])
    assert N.next_trial(cfg, altered)["params"] == pending["params"]
    assert [t["number"] for t in N.ranking(altered["trials"])] == [t["number"] for t in N.ranking(complete)]
    result = {"complete": True, "n_trials": 10, "n_fold_replays": total_folds,
              "generator_evaluations": total_configs, "pending": pending["params"], "checks": checks,
              "aggregate_abs_tolerance": 2e-15, "note": "fsum vs native sum only; exact saved-account replay"}
    C.jwrite(result, C.ROOT / "reports/trilevel_ninefold_v3/audit.json")
    print(f"Verified {len(checks)} fresh trials, {total_folds} replays, {total_configs} generator evaluations; t10 PENDING")


if __name__ == "__main__":
    audit()
