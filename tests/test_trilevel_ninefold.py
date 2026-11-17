from copy import deepcopy
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from trilevel_v1.extopt import generator_budget as B, ninefold as N, meta, run as R, space as S, student as ST


def cfg():
    return N.config()


def startup(c):
    selected = [{"params": S.record(p)} for p in S.lhs_plan(meta.config())[:5]]
    trials = [R.new_trial(i, S.from_record(t["params"]), "pilot_recomputed", {"source": t})
              for i, t in enumerate(selected)]
    trials += [R.new_trial(i + 5, S.from_record(p), "random") for i, p in enumerate(N.random_start(c, selected))]
    return {"trials": trials, "budget": {"grants": [{"n": 10}]}}


def fold_results(ends=None):
    fs, _ = meta.calendar(N.C.folds(cfg()))
    ends = ends or [11000, 9000, 10000, 8000, 12000, 8500, 9500, 10000, 13000]
    out = []
    for f, end in zip(fs, ends):
        account = ST.account({"equity_final": end, "fees": 1, "funding": 0, "pnl_usdc": end - 10000}, 10000)
        account["checks_ok"] = True
        out.append({"complete": True, "fold": f["fold"], "train_utc": f["train_utc"], "valid_utc": f["valid_utc"],
                    "model": {"epochs": 2}, "features": {"unit_key": "features"}, "equity0": 10000,
                    "terminal": "mtm_v2", "student": account})
    return out, fs


def test_largest_remainders():
    assert B.allocate(1024) == dict(zip(B.WEIGHTS, [21, 39, 76, 121, 143, 146, 145, 156, 177]))
    assert B.allocate(8450) == B.WEIGHTS
    for total in list(range(200)) + [1024, 8450, 10**30 + 17]:
        a = B.allocate(total)
        assert sum(a.values()) == total
        assert list(a) == list(B.WEIGHTS)
        assert all(v in (total * B.WEIGHTS[k] // 8450, total * B.WEIGHTS[k] // 8450 + 1) for k, v in a.items())
        assert a == B.allocate(total)
    for bad in (-1, 1.5, True, "1024"):
        with pytest.raises(ValueError):
            B.allocate(bad)


def test_pilot_ranking_unique_and_exact():
    led = startup(cfg())
    for i, t in enumerate(led["trials"]):
        t.update(state=R.COMPLETE, Y=100 - i, X=i * 100)
    led["trials"][1]["params"] = led["trials"][0]["params"]
    led["trials"][2]["Y"] = led["trials"][0]["Y"]
    top = N.pilot_top(led)
    assert [t["number"] for t in top] == [0, 2, 3, 4, 5]
    for t in top:
        assert S.record(S.from_record(t["params"])) == t["params"]


def test_new_startup_no_imported_results_random_and_calendar():
    c = cfg()
    led = startup(c)
    assert all(t["Y"] is None and t["X"] is None and t["state"] == R.PENDING for t in led["trials"])
    assert [t["origin"] for t in led["trials"]] == ["pilot_recomputed"] * 5 + ["random"] * 5
    assert len({t["teacher_id"] for t in led["trials"]}) == 10
    assert [t["params"] for t in led["trials"]] == [t["params"] for t in startup(c)["trials"]]
    inner, outer = meta.calendar(N.C.folds(c))
    assert inner[-1]["valid_utc"][1] == "2026-07-02T00:00:00Z"
    assert inner[0]["valid_utc"][0] == "2025-10-05T00:00:00Z"
    assert inner != N.C.folds(c)


def test_frozen_plan_recovers_ledger_and_rejects_drift(tmp_path):
    from trilevel_v1.extopt import features as F, market as M, teacher as T
    c, led = cfg(), startup(cfg())
    selected = [t["source"] for t in led["trials"][:5]]
    N.C.jwrite({"selected": selected}, tmp_path / "source_pilot.json")
    with patch.object(N.C, "run_dir", return_value=tmp_path), patch.object(M, "DevGrid"), \
            patch.object(F, "ExtDev", return_value=SimpleNamespace(data_key="data")), \
            patch.object(T, "ref_key", return_value="ref"):
        frozen, saved = N.plan(c)
        assert all(t["Y"] is None for t in saved["trials"])
        (tmp_path / "trials.json").unlink()  # crash between plan and ledger writes
        recovered_plan, recovered = N.plan(c)
        assert frozen == recovered_plan
        assert [t["params"] for t in recovered["trials"]] == [t["params"] for t in saved["trials"]]
        drift = deepcopy(c)
        drift["features"]["generator_budget_per_generation"] += 1
        with pytest.raises(RuntimeError, match="frozen nine-fold plan differs"):
            N.plan(drift)


def test_tpe_ten_new_observations_no_oracle_influence(tmp_path):
    import optuna
    c, led = cfg(), startup(cfg())
    with pytest.raises(ValueError):
        N.next_trial(c, led)
    for i, t in enumerate(led["trials"]):
        t.update(state=R.COMPLETE, Y=-0.1 * i, summary={})
    pending = N.next_trial(c, led)
    assert pending["number"] == 10 and pending["origin"] == "TPE" and pending["state"] == R.PENDING
    assert pending["sampler"]["n_told"] == 10 and pending["sampler"]["random_calls"] == 0
    modified = deepcopy(led)
    for t in modified["trials"]:
        t["X"] = 1e8 - t["number"]
    assert N.ranking(led["trials"]) == sorted(led["trials"], key=lambda t: (-t["Y"], t["number"]))
    assert pending["params"] == N.next_trial(c, modified)["params"]
    led["trials"].append(pending)
    with patch.object(N.C, "run_dir", return_value=tmp_path):
        R.save_ledger(c, led)
        N.publish(c, led)
        N.publish(c, R.load_ledger(c))
        loaded = R.load_ledger(c)
        assert loaded["trials"][-1] == pending
        db = optuna.load_study(study_name=N.OBJECTIVE, storage=f"sqlite:///{(tmp_path / 'optuna.db').as_posix()}")
        assert len(db.trials) == 10
        assert [t.value for t in db.trials] == [t["Y"] for t in led["trials"][:10]]
        assert loaded["trials"][-1]["params"] == N.next_trial(c, dict(loaded, trials=loaded["trials"][:10]))["params"]


def test_aggregate_independent_equities_missing_folds_and_epoch():
    rs, fs = fold_results()
    result = N.aggregate(rs, fs, 2, "features")
    assert result["Y"] == sum(math.log(r["student"]["equity_final"] / 10000) for r in rs) / 9
    assert math.isclose(result["geometric_return"], math.prod(r["student"]["equity_final"] / 10000 for r in rs)**(1/9) - 1,
                        rel_tol=1e-12, abs_tol=1e-15)
    assert result["positive_folds"] == 3 and result["worst_fold"] == 3
    for bad in [rs[:8], rs[:8] + [None], rs[:8] + [dict(rs[8], complete=False)]]:
        with pytest.raises(ValueError):
            N.aggregate(bad, fs, 2, "features")
    wrong = deepcopy(rs)
    wrong[0]["model"]["epochs"] = 3
    with pytest.raises(ValueError):
        N.aggregate(wrong, fs, 2, "features")
    rs[0]["student"]["equity_final"] = 9000
    with pytest.raises(ValueError):
        N.aggregate(rs, fs, 2, "features")


def test_zero_equity_is_minus_infinity_not_zero():
    rs, fs = fold_results([0] + [10000] * 8)
    assert N.aggregate(rs, fs, 2, "features")["Y"] == -math.inf
    assert N.aggregate(rs, fs, 2, "features")["geometric_return"] == -1
    assert N.observation(cfg(), {"params": S.lhs_plan(meta.config())[0], "Y": -math.inf}).value == -math.inf
    for bad in (-1, math.inf, math.nan):
        with pytest.raises(ValueError):
            ST.account({"equity_final": bad}, 10000)


def test_run_restarts_current_proposal_and_stops_at_ten(tmp_path):
    from trilevel_v1.extopt import features as F, market as M, teacher as T
    c, led = cfg(), startup(cfg())
    frozen = {"fixed": {"student_cv": [], "selection_horizon": {}}, "data": {"features": "data", "reference": "ref"}}
    visited = []

    def evaluate(c, grid, data, ledger, trial, inner, outer):
        visited.append(trial["number"])
        trial.update(state=R.COMPLETE, Y=-trial["number"], summary={})
        R.save_ledger(c, ledger)
        if trial["number"] == 3 and visited.count(3) == 1:
            raise RuntimeError("power loss after durable result")

    with patch.object(N, "plan", side_effect=lambda c: (frozen, R.load_ledger(c) or led)), \
            patch.object(C := N.C, "run_dir", return_value=tmp_path), patch.object(N, "publish"), \
            patch.object(N, "status"), patch.object(N, "evaluate", side_effect=evaluate), \
            patch.object(M, "DevGrid"), patch.object(F, "ExtDev", return_value=SimpleNamespace(data_key="data")), \
            patch.object(T, "ref_key", return_value="ref"):
        with pytest.raises(RuntimeError, match="power loss"):
            N.run(c)
        N.run(c)
        saved = R.load_ledger(c)
        assert visited == list(range(10))
        assert len(saved["trials"]) == 11 and saved["trials"][-1]["state"] == R.PENDING
        pending = deepcopy(saved["trials"][-1])
        N.run(c)
        assert R.load_ledger(c)["trials"][-1] == pending


def test_selected_common_epoch_restored_before_economic_aggregate(tmp_path):
    torch = pytest.importorskip("torch")
    from trilevel_v1.extopt.ninefold_student import restore_epoch
    from trilevel_v1.students.market_only.train import _atomic_save
    model = torch.nn.Linear(1, 1, bias=False)
    fm = SimpleNamespace(model=model, dev="cpu", sig={"test": "common epoch"},
                         epoch_weights_path=lambda e: tmp_path / f"ep{e}.pt")
    with torch.no_grad():
        model.weight.fill_(1)
    _atomic_save({"model": model.state_dict(), "epoch": 2, "signature": fm.sig}, fm.epoch_weights_path(2))
    with torch.no_grad():
        model.weight.fill_(-1)
    assert model(torch.ones(1)).item() == -1
    restore_epoch(fm, 2)
    terminal = 10000 * (1 + model(torch.ones(1)).item() / 10)
    rs, fs = fold_results([terminal] * 9)
    assert N.aggregate(rs, fs, 2, "features")["Y"] == pytest.approx(math.log(1.1))


def test_non_multiple_batch_resume_preserves_exact_budget(tmp_path):
    # Existing v5/TPE with real synthetic data; 21 is below startup 32 and ends inside a batch of 8.
    from test_feature_generators_soft_v5 import make_seq
    seq = make_seq(tmp_path, tmp_path / "seq", 2)
    seq.cfg["flow"]["optimizer"].update(n_startup=32, batch=8)
    seq.budget = {"MA": 21, "ADX": 7}
    first = seq.run()
    assert [s["n_valid"] for s in first["steps"]] == [21, 7, 21, 7]
    assert sum(s["n_valid"] for s in first["steps"]) == 56
    resumed = make_seq(tmp_path, tmp_path / "seq", 3)
    resumed.cfg["flow"]["optimizer"].update(n_startup=32, batch=8)
    resumed.budget = seq.budget
    assert resumed.run()["steps"] == first["steps"]
    drift = make_seq(tmp_path, tmp_path / "seq", 2)
    drift.cfg["flow"]["optimizer"].update(n_startup=32, batch=8)
    drift.budget = {"MA": 22, "ADX": 7}
    with pytest.raises(RuntimeError, match="identity differs"):
        drift.run()
