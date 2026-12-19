import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bench_selector_sampling import sampling_config
from scripts.report_stage1_selector_pairs import stale, validation_ce
from tests.test_feature_generators_soft_v5 import small_cfg, synth_teacher
from tests.test_selector_sampling import candles
from trilevel_v1.extopt.stage1_selector_pairs import CONFIG, output, recovery, schedule
from trilevel_v1.featgen import adaptive_rounds as ar, gen3


def test_approved_schedule(tmp_path):
    exp = json.loads(CONFIG.read_bytes())
    jobs = schedule(exp)
    assert len({output(tmp_path, j) for j in jobs}) == 27
    assert [(n, s) for method, n, s in jobs if method == "control"] == [("t34", 43), ("t39", 43), ("t45", 43)]
    with pytest.raises(ValueError):
        schedule(dict(exp, budget=1025))


def test_validation_requires_three_months_and_weights_by_minutes():
    rows = [dict(validation_ce=ce, validation_rows=n) for ce, n in [(1., 30), (2., 30), (1., 20)]]
    assert validation_ce(dict(folds=rows)) == 1.375
    assert validation_ce(dict(folds=rows[:2])) is None
    assert validation_ce(dict(folds=[{}, *rows[:2]])) is None


def test_stale_running_status():
    now = datetime.now(timezone.utc)
    status = dict(updated=now.isoformat(), running=[["new", "t34", 42]])
    assert not stale(status, now)
    assert stale(status, now + timedelta(minutes=2))
    assert not stale(dict(status, running=[]), now + timedelta(minutes=2))


def test_recovery_checks_plan_skips_complete_and_never_restarts_selection(tmp_path):
    exp = json.loads(CONFIG.read_bytes())
    jobs = schedule(exp)
    (tmp_path / "plan.json").write_text(json.dumps(dict(jobs=jobs, experiment=exp, controls={})))
    ended = output(tmp_path, jobs[0])
    ended.mkdir(parents=True)
    (ended / "result.json").write_text(json.dumps(dict(complete=True, name="t34", seed=42)))
    interrupted = output(tmp_path, jobs[1]) / "selection"
    interrupted.mkdir(parents=True)
    with pytest.raises(ValueError, match="unfinished"):
        recovery(exp, tmp_path, {})
    rec = dict(complete=True, engine="rounds6-1.0", wall_s_session=304.49, rounds=[dict(best="a")],
               accepted=[dict(key="a")])
    path = interrupted / "rounds.json"
    path.write_text(json.dumps(rec))
    assert recovery(exp, tmp_path, {}) == (jobs[:1], jobs[1:])
    with pytest.raises(ValueError, match="changed"):
        recovery(dict(exp, finalists=10), tmp_path, {})
    rec["rounds"][0]["best"] = "b"
    path.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="does not match"):
        recovery(exp, tmp_path, {})


def test_report_reads_partial_control_and_final_pairs(tmp_path, monkeypatch, capsys):
    from scripts import report_stage1_selector_pairs as report
    monkeypatch.setattr(report, "RUN", tmp_path)
    def save(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")
    save("plan.json", dict(experiment=dict(trials=["t34"], seeds=[42, 43]), jobs=[], controls={}))
    save("status.json", dict(updated=datetime.now(timezone.utc).isoformat(), done=[],
                             running=[["control", "t34", 43]], failed=[]))
    save("control/t34/s43/selection/rounds.json", dict(rounds=[{}], accepted=[{}]))
    report.main()
    assert "rundy 1" in capsys.readouterr().out
    for seed in [42, 43]:
        for kind, value in [("control", .1), ("new", .3)]:
            save(f"{kind}/t34/s{seed}/result.json", dict(name="t34", seed=seed, teacher_id="test", params={},
                 selection=dict(columns=42, accepted=4), timing=dict(selection_s=12), folds=[], admissible=True, value=value))
    report.main()
    assert "wygrała 2 z 2" in capsys.readouterr().out


def test_proposals_straddling_grants():
    batches = iter([["a", "a", None, "b"], ["a", "c"]])
    told = []
    def propose():
        return [dict(key=k, reject=k is None, params={}, mode="tpe") for k in next(batches)]
    s = ar.Search(SimpleNamespace(propose=propose, tell=lambda p, v: told.append(v)), "MA", 20)
    for i, key in enumerate("abc"):
        assert [x["key"] for x in s.ask(1)] == [key]
        s.evals[key] = dict(score=i)
    assert told == [[0, 0, None, 1]]
    assert ar.rank(dict(b=0, a=0, c=1)) == ["c", "b", "a"]
    with pytest.raises(ValueError):
        ar.rank(dict(a=float("nan")))


def test_calendar_matches_diagnostic(monkeypatch):
    from trilevel_v1.extopt import features
    cfg = {"features": {"inner_cv": {"sample": dict(sequence_minutes=128, train=24576, val=4096, seed=37)}}}
    ctx = SimpleNamespace(cfg=cfg, tid="test", q=None, warm=1, labels_key="key", edges=[])
    monkeypatch.setattr(features, "fold_teacher", lambda config, *args, **kwargs: config)
    for mode, n in [("third", 8192), ("spread", 24576)]:
        assert ar.sample(ctx, None, 42, n, 4096) == sampling_config(cfg, mode, 42, 0)
    assert cfg["features"]["inner_cv"]["sample"]["sequence_minutes"] == 128


def test_rounds_filter_after_first_and_preserve_order(tmp_path, monkeypatch):
    cfg, n = small_cfg(block=300, rounds=2)
    teacher, x = synth_teacher(n, cfg)
    dev = SimpleNamespace(base_x=x, base_names=list("abcd"), cols=candles(n))
    ctx = SimpleNamespace(order=["MA"], workers=2, selection_dev=lambda: dev,
                          v5=lambda *a: cfg, log=lambda *a: None)
    monkeypatch.setattr(ar, "sample", lambda *args: teacher)
    params = [dict(ma_type="SMA", ma_period=p, source="close") for p in (5, 15, 30, 50)]
    items = [dict(family="MA", params=p, key=gen3.key("MA", p)) for p in params]
    monkeypatch.setattr(ar, "search", lambda *args: {"MA": dict(top=items)})
    exp = dict(top=4, finalists=2, train_small=1, train_large=2, validation=len(teacher.folds[0]["val"]),
               name="unit", threshold=-10)
    got = ar.run(ctx, dict(top_k=4, threshold=-10), 42, tmp_path / "out", exp)
    assert got["complete"] and len(got["accepted"]) == 4
    first, second = got["rounds"][:2]
    assert first["initial"] is None and len(first["scores"]) == 4
    assert first["best"] not in second["initial"]
    assert list(second["scores"]) == ar.rank(second["initial"])[:2]
    assert all(v == second["initial"][k] for k, v in second["scores"].items())
