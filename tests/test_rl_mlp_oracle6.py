"""rl_mlp_oracle_v6: budget / phases, start trials from v5, space (clip_mode / clip_tail), objective (with the
instruction's example) and the study driver used by the launcher (mlp_oracle6.drive) with a fake runner: PRUNED with
constraint +1 and no value, COMPLETE with constraint 0, FAIL for a numerical error, places kept in the phases,
resume of a RUNNING trial, a rejected trial never wins."""
import json

import optuna
import pytest

from trilevel_v1.rl import mlp_oracle6 as M

KEY = f"constraints:{M.CONSTRAINT_KEY}"


def test_budget_phases_config():
    assert (M.START_V5, M.N_START, M.N_RANDOM, M.N_TPE, M.TOTAL, M.SEEDS) == ((0, 80, 96), 3, 25, 75, 103,
                                                                             (37, 38, 39))
    assert [M.phase_of(k) for k in (0, 2, 3, 27, 28, 102)] == ["v5_start"] * 2 + ["random"] * 2 + ["tpe"] * 2
    assert isinstance(M.make_sampler(5), optuna.samplers.RandomSampler)
    t = M.make_sampler(28)
    assert isinstance(t, optuna.samplers.TPESampler) and t._n_startup_trials == 0
    c = json.load(open(M.CFG, encoding="utf-8"))
    assert c["objective"] == {"weight_mean_all": 0.5, "weight_mean_lowest": 0.5, "n_lowest": 3, "cells": 9}
    assert [m[0] for m in M.MONTHS] == ["2026-08", "2026-09", "2026-10"]
    assert (M.MAX_EPOCHS, M.PATIENCE, M.CLIP_WARM, M.CLIP_WINDOW, M.CLIP_TAIL) == (15, 3, 256, 1024, (0.005, 0.05))


def test_objective_example():
    ob = M.trial_objective([300.0] * 6 + [-300.0] * 3)
    assert (ob["mean_all"], ob["mean_lowest"], ob["value"]) == (100.0, -300.0, -100.0)
    with pytest.raises(ValueError):
        M.trial_objective([1.0] * 8)


BASE = {"n_layers": 1, "width_0": 16, "act_0": "relu", "dropout_0": "off", "history": 2, "lr": 1e-3,
        "weight_decay": 1e-4}


def test_canon_clip():
    a = M.canon(dict(BASE, clip_mode="off"))
    assert a["clip"] == {"mode": "off", "tail": None}
    b = M.canon(dict(BASE, clip_mode="adaptive", clip_tail=0.01))
    assert b["clip"] == {"mode": "adaptive", "tail": 0.01} and M.canon(b) == b
    assert M.cfg_id(dict(BASE, clip_mode="off")) != M.cfg_id(dict(BASE, clip_mode="adaptive", clip_tail=0.01))
    for bad in (dict(BASE, clip_mode="adaptive", clip_tail=0.004), dict(BASE, clip_mode="adaptive", clip_tail=0.06),
                dict(BASE, clip_mode="off", clip_tail=0.01), dict(BASE, clip_mode="fixed")):
        with pytest.raises(ValueError):
            M.canon(bad)


def test_start_params_from_v5():
    sp = M.start_params()                       # v5 ledger: admissible, ranks 1-3, cfg_id
    assert [p["clip_mode"] for p in sp] == ["adaptive"] * 3 and [p["clip_tail"] for p in sp] == [0.01] * 3
    assert sp[0]["n_layers"] == 6 and sp[0]["lr"] == 0.002801376989149905
    assert [M.M4.cfg_id(p) for p in sp] == ["8aaf35f48c2e637d", "f456af9402ea6abb", "fd365f2767207adb"]


def test_suggest_space():
    s = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=1))
    modes = set()
    for _ in range(40):
        t = s.ask()
        p = M.suggest(t)
        c = M.canon(p)
        modes.add(c["clip"]["mode"])
        if c["clip"]["mode"] == "adaptive":
            assert 0.005 <= p["clip_tail"] <= 0.05
        else:
            assert "clip_tail" not in p
        s.tell(t, 0.0)
    assert modes == {"off", "adaptive"}


# ---------------------------------------------------------------- fake runner
def month_res(p, sd, month, score, closes):
    sc = {"score_usdc": score, "closes": closes, "openings": closes + 1, "fees": 1.0, "funding": 0.0,
          "funding_closed": 0.0, "funding_open": 0.0, "realized_price_closed": 0.0, "unrealized_open": 0.0,
          "open_at_end": True, "open_side": 1, "pnl_mtm_usdc": score}
    rp = {"max_drawdown_close": 0.0, "trades": closes + 1, "reversals": 0, "time_share_position": {}}
    return {"complete": True, "cfg_id": M.cfg_id(p), "seed": sd, "month": month, "best_epoch": 2, "closed_score": sc,
            "replay": rp, "equity_daily": [10000.0, 10000.0 + score], "prediction_sha256": "", "side_override": None}


def train_res(p, sd, status="ok"):
    return {"complete": True, "status": status, "cfg_id": M.cfg_id(p), "params": M.canon(p), "seed": sd,
            "best_epoch": 2 if status == "ok" else None, "epochs_run": 5, "stop_reason": "patience", "best_ce": 0.5,
            "ce_history": [{"ce_5050": 0.6}, {"ce_5050": 0.5}], "clipped_share": 0.0, "threshold": {"n": 0},
            "grad_norm": {"median": 1.0}, "n_params": 1, "train_s": 0.0,
            "aborted": {"step": 3} if status != "ok" else None}


def runner_from(rule, calls):
    """rule(p, seed, month) -> (score, closes); rule(p, seed, None) == 'nan' -> numerical error of that training"""
    def run(p):
        seeds, status, first = {}, M.COMPLETE, None
        for sd in M.SEEDS:
            calls.append(("train", sd))
            if rule(p, sd, None) == "nan":
                seeds[str(sd)] = {"status": M.NUMERICAL, "train": train_res(p, sd, M.NUMERICAL), "months": []}
                status, first = M.NUMERICAL, {"seed": sd}
                break
            ms = []
            for name, _, _ in M.MONTHS:
                calls.append(("replay", sd, name))
                sc, cl = rule(p, sd, name)
                ms.append(month_res(p, sd, name, sc, cl))
                if cl == 0:
                    break
            seeds[str(sd)] = {"status": "x", "train": train_res(p, sd), "months": ms}
            if ms[-1]["closed_score"]["closes"] == 0:
                status, first = M.REJECTED, {"seed": sd, "month": ms[-1]["month"]}
                break
        return {"cfg_id": M.cfg_id(p), "params": M.canon(p), "status": status, "first_stop": first, "seeds": seeds,
                "decision": {"status": status}}
    return run


def test_driver_prune_complete_fail(tmp_path):
    st = f"sqlite:///{(tmp_path / 'o.db').as_posix()}"
    calls = []

    def rule(p, sd, month):
        c = M.canon(p)
        if month is None:
            return "nan" if (c["history"] % 5 == 0 and sd == 38) else None
        if c["history"] % 2 == 0 and sd == 37 and month == "2026-08":
            return (9000.0, 0)                  # high score, no close -> rejected
        return (-10.0 * c["n_layers"] - c["history"] + (100 if month == "2026-09" else 0), 2)
    tr = M.drive(st, runner_from(rule, calls), tmp_path / "l.json", M.start_params(), n_random=8, n_tpe=6,
                 log=lambda *a: None)
    assert [t["number"] for t in tr] == list(range(17))
    assert [t["phase"] for t in tr] == ["v5_start"] * 3 + ["random"] * 8 + ["tpe"] * 6
    assert [t["origin"] for t in tr[:3]] == ["v5 trial 0", "v5 trial 80", "v5 trial 96"]
    s = optuna.load_study(study_name=M.STUDY, storage=st)
    by = {t.number: t for t in s.trials}
    for t in tr:
        ot = by[t["number"]]
        assert ot.intermediate_values == {}
        if t["status"] == M.COMPLETE:
            assert ot.state.name == "COMPLETE" and ot.system_attrs[KEY] == 0.0
            assert ot.value == t["value"] == M.trial_objective([c["score_usdc"] for c in t["cells"]])["value"]
        elif t["status"] == M.REJECTED:
            assert ot.state.name == "PRUNED" and ot.value is None and t["value"] is None
            assert ot.system_attrs[KEY] == 1.0 and t["first_stop"] == {"seed": 37, "month": "2026-08"}
            assert list(t["seeds"]) == ["37"] and list(t["seeds"]["37"]["months"]) == ["2026-08"]
        else:
            assert ot.state.name == "FAIL" and ot.value is None and KEY not in ot.system_attrs
    assert {M.REJECTED, M.COMPLETE} <= {t["status"] for t in tr}
    w = M.leader(tr, st)
    assert w["winner"] is not None and tr[w["winner"]]["status"] == M.COMPLETE and w["optuna_agrees"]


def test_rejection_saves_work(tmp_path):
    st = f"sqlite:///{(tmp_path / 'o.db').as_posix()}"
    calls = []

    def rule(p, sd, m):
        if m is None:
            return None
        return (5.0, 0) if (sd == 37 and m == "2026-08" and M.canon(p)["n_layers"] == 6) else (1.0, 1)
    M.drive(st, runner_from(rule, calls), tmp_path / "l.json", M.start_params(), n_random=0, n_tpe=0,
            log=lambda *a: None)
    s = optuna.load_study(study_name=M.STUDY, storage=st)
    assert s.trials[0].state.name == "PRUNED" and s.trials[0].system_attrs[KEY] == 1.0 and s.trials[0].value is None
    assert s.trials[1].state.name == "COMPLETE" and s.trials[1].system_attrs[KEY] == 0.0
    assert calls[:3] == [("train", 37), ("replay", 37, "2026-08"), ("train", 37)]   # trial 0: nothing more


def test_resume_running(tmp_path):
    st = f"sqlite:///{(tmp_path / 'o.db').as_posix()}"
    led = tmp_path / "ledger.json"
    base = runner_from(lambda p, sd, m: None if m is None else (1.0, 1), [])
    n = {"k": 0}

    def crash(p):
        n["k"] += 1
        if n["k"] == 2:
            raise KeyboardInterrupt
        return base(p)
    with pytest.raises(KeyboardInterrupt):
        M.drive(st, crash, led, M.start_params(), n_random=1, n_tpe=1, log=lambda *a: None)
    s = optuna.load_study(study_name=M.STUDY, storage=st)
    assert [t.state.name for t in s.trials][:2] == ["COMPLETE", "RUNNING"]
    tr = M.drive(st, base, led, M.start_params(), n_random=1, n_tpe=1, log=lambda *a: None)
    assert [t["number"] for t in tr] == list(range(5)) and all(t["status"] == M.COMPLETE for t in tr)
