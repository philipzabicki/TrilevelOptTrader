"""rl_mlp_oracle_v5: budget / phases, start trials, and the study driver used by the launcher (mlp_oracle5.drive)
with a fake per-seed runner: enqueue -> random -> TPE(n_startup_trials=0), the seed check before tell, the
constraint before tell in every phase, resume of a RUNNING trial, and that a trial without closes never wins
against an admissible losing trial."""
import json

import optuna
import pytest

from trilevel_v1.rl import closed_score as CS
from trilevel_v1.rl import mlp_oracle5 as M


def test_budget_phases_and_config():
    assert (M.START_V4, M.N_START, M.N_RANDOM, M.N_TPE, M.TOTAL, M.SEEDS) == ((73, 44, 58), 3, 25, 75, 103,
                                                                             (37, 38, 39))
    assert [M.phase_of(k) for k in (0, 2, 3, 27, 28, 102)] == ["v4_start"] * 2 + ["random"] * 2 + ["tpe"] * 2
    assert isinstance(M.make_sampler(5), optuna.samplers.RandomSampler)
    t = M.make_sampler(28)
    assert isinstance(t, optuna.samplers.TPESampler) and t._parzen_estimator_parameters is not None
    assert t._n_startup_trials == 0
    c = json.load(open(M.CFG, encoding="utf-8"))
    assert c["technical"]["replay_utc"] == ["2026-08-01T00:00:00Z", "2026-11-03T00:00:00Z"]
    sp = M.start_params()                                      # checked against the v4 ledger when present
    assert len(sp) == 3 and sp[0]["n_layers"] == 6 and sp[0]["lr"] == 0.002801376989149905
    assert [M.canon(p)["n_layers"] for p in sp] == [6, 7, 7]


# ---------------------------------------------------------------- fake runner
def fake_result(p, seed, score, closes):
    sc = {"score_usdc": score, "closes": closes, "openings": closes + 1, "realized_price_closed": 0.0,
          "fees": 1.0, "fee_open": 1.0, "funding_closed": 0.0, "funding_open": 0.0, "funding_open_counted": 0.0,
          "funding": 0.0, "open_at_end": True, "open_side": 1, "unrealized_open": 0.0, "pnl_mtm_usdc": score}
    rp = {"trades": closes + 1, "reversals": 0, "time_share_position": {}, "side_share_prediction": {}}
    return {"complete": True, "seed": seed, "cfg_id": M.cfg_id(p), "params": M.canon(p), "closed_score": sc,
            "replay": rp, "n_params": 1, "train_loss_mean": 0.0, "clipped_share": 0.0, "train_s": 0.0,
            "weights_sha256": "", "prediction_sha256": "", "weights": f"x/{seed}/ckpt.pt"}


def runner_from(rule):
    """rule(p) -> (score, closes per seed)"""
    def run(p):
        out = {}
        for s in M.SEEDS:
            score, closes = rule(p, s)
            out[str(s)] = fake_result(p, s, score, closes)
        return out
    return run


def starts():
    return M.start_params()


def test_driver_phases_constraints_and_no_close_never_wins(tmp_path):
    st = f"sqlite:///{(tmp_path / 'o.db').as_posix()}"
    led = tmp_path / "ledger.json"

    def rule(p, s):                     # history > 60: no close on seed 39 but a high score; else a losing trader
        if p["history"] > 60:
            return (5000.0, 0 if s == 39 else 3)
        return (-100.0 * p["n_layers"] - p["history"], 2)
    tr = M.drive(st, runner_from(rule), led, starts(), n_random=4, n_tpe=3, log=lambda *a: None)
    assert [t["number"] for t in tr] == list(range(10))
    assert [t["phase"] for t in tr] == ["v4_start"] * 3 + ["random"] * 4 + ["tpe"] * 3
    assert [t["origin"] for t in tr[:3]] == ["v4 trial 73", "v4 trial 44", "v4 trial 58"]
    assert [t["optuna_params"] for t in tr[:3]] == starts()
    assert all(not t["in_budget"] for t in tr[:3]) and all(t["in_budget"] for t in tr[3:])
    s = optuna.load_study(study_name=M.STUDY, storage=st)
    for t in s.trials:                  # constraint stored on every trial, in all three phases
        assert t.state == optuna.trial.TrialState.COMPLETE
        assert t.constraints[CS.CONSTRAINT_KEY] == tr[t.number]["constraint"]
        assert t.value == tr[t.number]["accounting_mean"]
    bad = [t for t in tr if not t["admissible"]]
    good = [t for t in tr if t["admissible"]]
    assert bad and good and max(t["accounting_mean"] for t in bad) > max(t["value"] for t in good)
    w = M.leader(tr, st)
    assert w["winner"] is not None and tr[w["winner"]]["admissible"] and tr[w["winner"]]["value"] < 0
    assert w["optuna_best_trial"] == w["winner"] and w["optuna_agrees"]


def test_no_admissible_trial_means_no_winner(tmp_path):
    st = f"sqlite:///{(tmp_path / 'o.db').as_posix()}"
    tr = M.drive(st, runner_from(lambda p, s: (10.0, 0)), tmp_path / "l.json", starts(), n_random=1, n_tpe=1,
                 log=lambda *a: None)
    w = M.leader(tr, st)
    assert w["winner"] is None and w["optuna_best_trial"] is None and w["winner_in_budget"] is None


def test_incomplete_trial_is_never_told(tmp_path):
    st = f"sqlite:///{(tmp_path / 'o.db').as_posix()}"
    led = tmp_path / "l.json"
    calls = []

    def two_seeds(p):                   # seed 39 missing
        calls.append(p)
        r = runner_from(lambda p, s: (1.0, 1))(p)
        r.pop("39")
        return r
    with pytest.raises(RuntimeError, match="not told"):
        M.drive(st, two_seeds, led, starts(), n_random=1, n_tpe=1, log=lambda *a: None)

    def wrong_seed(p):                  # three keys but the 39 result belongs to seed 38
        r = runner_from(lambda p, s: (1.0, 1))(p)
        r["39"] = dict(r["38"])
        return r

    def incomplete(p):
        r = runner_from(lambda p, s: (1.0, 1))(p)
        r["38"]["complete"] = False
        return r
    for fn in (wrong_seed, incomplete):
        with pytest.raises(RuntimeError, match="not told"):
            M.drive(st, fn, led, starts(), n_random=1, n_tpe=1, log=lambda *a: None)
    s = optuna.load_study(study_name=M.STUDY, storage=st)
    assert [t.state for t in s.trials][0] == optuna.trial.TrialState.RUNNING     # trial 0 stays open
    assert not any(t.state == optuna.trial.TrialState.COMPLETE for t in s.trials)
    assert not led.exists()
    # resume: the RUNNING start trial is finished with its stored parameters, then the study completes
    tr = M.drive(st, runner_from(lambda p, s: (1.0, 1)), led, starts(), n_random=1, n_tpe=1, log=lambda *a: None)
    assert [t["number"] for t in tr] == list(range(5)) and tr[0]["optuna_params"] == starts()[0]
    s = optuna.load_study(study_name=M.STUDY, storage=st)
    assert len(s.trials) == 5 and all(t.state == optuna.trial.TrialState.COMPLETE for t in s.trials)


def test_check_seeds_and_finish_trial_guard():
    p = starts()[0]
    per = runner_from(lambda p, s: (1.0, 1))(p)
    M.check_seeds(per, p)
    other = starts()[1]
    with pytest.raises(RuntimeError, match="not told"):
        M.check_seeds(per, other)                              # results of another configuration
    extra = dict(per, **{"40": per["39"]})
    with pytest.raises(RuntimeError, match="not told"):
        M.check_seeds(extra, p)
