import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from trilevel_v1.extopt import common as C, features as F, market as M, next_student as NS
from trilevel_v1.extopt import next_study as N, run as R, space as S, teacher as T
from trilevel_v1.extopt import student_objective as SO


def test_real_source_seeds_and_expanding_feature_samples():
    cfg = N.config()
    if not (C.ROOT / cfg["startup"]["source_ledger"]).is_file():
        pytest.skip("historical v3 ledger is available on the data machine")
    spec = N.plan(cfg)
    rows = spec["startup"]
    assert [r.get("source_trial") for r in rows[:5]] == ["t24", "t32", "t11", "t51", "t17"]
    old = C.jread(C.ROOT / cfg["startup"]["source_ledger"])
    actual = {t["name"]: t["params"] for t in old["trials"]}
    for row in rows[:5]:
        assert row["params"] == actual[row["source_trial"]]
        assert set(row) == {"source_trial", "params", "origin"}
    lhs_cfg = dict(cfg, startup={"n": 20})
    assert S.lhs_coverage(lhs_cfg, [S.from_record(r["params"]) for r in rows[5:]])["ok"]
    assert len(rows) == spec["startup_evaluations"] == 25
    assert spec["generations"] == 2 and spec["feature_budget_per_generation"] == 1024
    cal = spec["calendar"]
    folds = cal["feature_folds"]
    boundaries = [cal["calibration"]["train_utc"][0], *(f["valid_utc"][0] for f in folds),
                  folds[-1]["valid_utc"][1]]
    start = N.ns(boundaries[0])
    edges = [(N.ns(utc) - start) // C.NS_MIN for utc in boundaries]
    edges[-1] -= 1
    dev = SimpleNamespace(n=edges[-1], ohlcv={"valid": np.ones(edges[-1], bool)}, available=np.ones(edges[-1], bool))
    q = np.broadcast_to(np.array([0.8, 0.1, 0.1], np.float32), (dev.n, 3))
    t = F.fold_teacher(cfg, dev, "test", N.SLOT, q, 0, "full-labels", edges=edges)
    assert [f["train_allowed"] for f in t.inner] == edges[1:-1]
    assert {(f["train_rows"], f["val_rows"]) for f in t.inner} == {(24576, 4096)}
    assert spec["feature_sample"]["sequence_minutes"] == 128
    assert {(f["train_sequences"], f["val_sequences"]) for f in t.inner} == {(192, 32)}
    assert [f["val_block"] for f in t.folds] == list(zip(edges[1:-1], edges[2:]))
    for fold in t.folds:
        for part in ("train", "val"):
            assert np.all(np.diff(fold[part].reshape(-1, 128), axis=1) == 1)


def test_sequences_use_eligible_minutes_within_each_fold():
    from trilevel_v1.featgen.mcmp import make_folds

    mask = np.ones(120, bool)
    mask[[6, 30, 43, 67, 88, 109]] = False
    edges = np.array([4, 44, 80, 119])

    def folds():
        return make_folds(mask, edges, 12, 8, 37, "calendar", sequence_minutes=4)

    for a, b in zip(folds(), folds()):
        for part in ("train", "val"):
            selected = a[part]
            np.testing.assert_array_equal(selected, b[part])
            assert np.all(np.diff(selected.reshape(-1, 4), axis=1) == 1)
            assert np.all(np.diff(selected) > 0)
            assert mask[selected].all()
        assert edges[0] <= a["train"].min() <= a["train"].max() < a["a"]
        assert a["a"] <= a["val"].min() <= a["val"].max() < a["b"]
    with pytest.raises(ValueError, match="complete sequences"):
        make_folds(np.arange(120) % 2 == 0, edges, 12, 8, 37, "calendar", sequence_minutes=4)


def test_missing_sequence_length_does_not_start_study(tmp_path):
    cfg = N.config()
    cfg["run"].update(root=str(tmp_path))
    cfg["features"]["inner_cv"]["sample"]["sequence_minutes"] = None
    with pytest.raises(RuntimeError, match="sequence_minutes"):
        N.run(cfg, start=True)
    assert not N.directory(cfg).exists()


def test_oracle_cache_keeps_distinct_parameters_and_shares_path_files(tmp_path):
    import polars as pl
    from hlhist.io import atomic_write_parquet
    from trilevel_v1.extopt import oracle_cache as OC
    from trilevel_v1.oracle_budget import _trades
    from trilevel_v1.students.teacher import _trades_df

    def write_ref(tag, h, key, trades, alternate_codec=False):
        path = tmp_path / f"ref_eval_{tag}"
        C.jwrite({"key": key, "terminal_semantics": "mtm_v2", "complete": True, "K": 3, "h_eff": h},
                 path.with_suffix(".json"))
        tr = _trades_df(trades)
        if alternate_codec:
            tr.write_parquet(path.with_suffix(".parquet"), compression="gzip")
        else:
            atomic_write_parquet(tr, path.with_suffix(".parquet"))
        eq = pl.DataFrame({"t_ns": [1, 2], "equity": [10000.0, 11000.0]})
        atomic_write_parquet(eq, tmp_path / f"ref_eval_{tag}_equity.parquet")
        return path

    trades = _trades([(1, 200, 1, False)])
    tags = ["K3_h40", "K3_h80", "K3_h120", "K3_h150", "K3_h180"]
    a, b, c, fresh, other = [write_ref(tag, h, "other_grid" if h == 180 else "grid", trades,
                                      alternate_codec=h in (120, 150))
                             for tag, h in zip(tags, (40, 80, 120, 150, 180))]
    originals = {p: C.sha_file(p.with_suffix(".parquet")) for p in (a, b, c, fresh, other)}
    obj = OC.intern(tmp_path, tags[0], trades)
    assert OC.intern(tmp_path, tags[1], trades) == obj
    assert OC.intern(tmp_path, tags[2], trades) == obj
    assert OC.intern(tmp_path, tags[3], trades, preserve_existing=False) == obj
    assert OC.intern(tmp_path, tags[4], trades)["trades"] != obj["trades"]
    assert OC.path_hash(_trades([(1, 201, 1, False)])) != obj["path_sha256"]
    assert all(os.path.samefile(p.with_suffix(".parquet"), obj["trades"]) for p in (a, b, fresh))
    assert all(C.sha_file(p.with_suffix(".parquet")) == originals[p] for p in (a, b, c, other))
    assert C.jread(b.with_suffix(".json"))["h_eff"] == 80
    assert os.path.samefile(tmp_path / "ref_eval_K3_h80_equity.parquet", obj["equity"])
    assert OC.intern(tmp_path, tags[1], trades) == obj


def test_oracle_cache_amendment_preserves_frozen_plan_key(tmp_path, monkeypatch):
    from trilevel_v1.extopt import oracle_cache as OC

    cfg = N.config()
    cfg["run"].update(root=str(tmp_path))
    rd = N.directory(cfg)
    old = {"startup": [], "code": dict(OC.LEGACY_CODE, oracle="solver"), "calendar": ["frozen"]}
    new = dict(old, code={"engine": "updated", "driver": "updated", "oracle": "solver", "oracle_cache": "storage"})
    C.jwrite(old, rd / "plan.json")
    monkeypatch.setattr(N, "plan", lambda *_: new)
    with pytest.raises(RuntimeError, match="differs"):
        N.require_plan(cfg)
    C.jwrite(OC.amendment(old, new), rd / OC.AMENDMENT_FILE)
    assert N.require_plan(cfg) == old
    with pytest.raises(ValueError, match="differs beyond"):
        OC.amendment(old, dict(new, calendar=["changed"]))


def test_oracle_zero_migration_keeps_replays_and_rebuilds_only_objective_history(tmp_path, monkeypatch):
    optuna = pytest.importorskip("optuna")
    from trilevel_v1.extopt import oracle_cache as OC, oracle_zero_penalty as Z

    cfg = N.config()
    cfg["run"].update(root=str(tmp_path))
    rd = N.directory(cfg)
    frozen = {"startup": [], "code": dict(OC.LEGACY_CODE, objective=Z.PREVIOUS_CODE["objective"])}
    before = dict(frozen, code=dict(frozen["code"], **Z.PREVIOUS_CODE, engine="cache_engine"))
    current = dict(before, objective_policy=Z.POLICY,
                   code=dict(before["code"], driver="driver2", objective="objective2",
                             oracle_cache="storage2", oracle_zero_penalty="penalty"))
    C.jwrite(frozen, rd / "plan.json")
    C.jwrite(OC.amendment(frozen, before), rd / OC.AMENDMENT_FILE)
    monkeypatch.setattr(N, "plan", lambda *_: current)
    monkeypatch.setattr(N, "publish", SO.mirror)
    ps = S.lhs_plan(dict(cfg, startup={"n": 4}))
    trials = [R.new_trial(i, p, "tpe" if i == 3 else "lhs") for i, p in enumerate(ps)]
    for t, x, y in zip(trials, [0.0, 1e-10, 0.15], [-0.1, -0.3, -1.2]):
        t.update(state=R.COMPLETE, X=x, Y=y)
    ledger = {"plan_key": C.sha_obj(frozen), "budget": {"grants": [{"n": 3}]}, "trials": trials}
    R.save_ledger(cfg, ledger)
    SO.mirror(cfg, ledger)
    old_sha = C.sha_file(rd / "trials.json")

    change = Z.migrate(cfg)
    after = R.load_ledger(cfg)
    assert Z.migrate(cfg) == change
    assert N.require_plan(cfg) == frozen
    assert R.authorised(after) == R.n_evaluated(after) == 3
    assert after["trials"][-1]["sampler"]["n_told"] == 3
    assert change["superseded_pending"] == trials[-1]
    assert change["penalised"] == ["t00"]
    assert [t["Y"] for t in after["trials"][:3]] == [-0.1, -0.3, -1.2]
    assert [t["Y"] for t in SO.history(after)] == [-1.0, -0.3, -1.2]
    assert N.ranked(after)[0]["name"] == "t01"
    audit = rd / "objective_migrations" / Z.POLICY
    assert C.sha_file(audit / "trials.before.json") == old_sha
    for p, values in [(rd / "student_objective.db", [-1.0, -0.3, -1.2]),
                      (audit / "student_objective.before.db", [-0.1, -0.3, -1.2])]:
        storage = optuna.storages.RDBStorage(f"sqlite:///{p.as_posix()}")
        try:
            study = optuna.load_study(storage=storage, study_name=SO.OBJECTIVE)
            assert [t.value for t in study.trials] == values
        finally:
            storage.remove_session()
            storage.engine.dispose()


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("step_hours", [4, 5])
def test_timed_tpe_finishes_admitted_trial_and_grants_nothing_after_deadline(tmp_path, monkeypatch, absolute,
                                                                         step_hours):
    from trilevel_v1.extopt import timed_study as TS

    cfg = N.config()
    cfg["run"].update(root=str(tmp_path))
    rd = N.directory(cfg)
    spec = {"startup_evaluations": 25}
    monkeypatch.setattr(N, "require_plan", lambda _: spec)
    start = datetime(2026, 11, 19, tzinfo=timezone.utc)
    clock = start
    monkeypatch.setattr(TS, "now", lambda: clock)
    trials = [{"name": R.trial_name(i), "state": R.COMPLETE, "origin": "lhs"} for i in range(25)]
    trials.append({"name": "t25", "state": R.PENDING, "origin": "tpe"})
    ledger = {"trials": trials, "plan_key": C.sha_obj(spec), "budget": {"grants": [{"n": 25}]}}
    R.save_ledger(cfg, ledger)
    launched = []

    def evaluate(cfg, total):
        nonlocal clock
        launched.append((total, clock))
        state = R.load_ledger(cfg)
        state["budget"]["grants"].append({"n": 1})
        state["trials"][-1]["state"] = R.COMPLETE
        state["trials"].append({"name": R.trial_name(total), "state": R.PENDING, "origin": "tpe"})
        R.save_ledger(cfg, state)
        clock += timedelta(hours=step_hours)

    monkeypatch.setattr(TS, "run_one", evaluate)
    if absolute:
        end = (start + timedelta(hours=8)).astimezone(timezone(timedelta(hours=1)))
        TS.continue_until(cfg, deadline=end)
    else:
        TS.continue_until(cfg, 8)
    assert launched == [(26, start), (27, start + timedelta(hours=step_hours))]
    last = R.load_ledger(cfg)
    assert R.n_evaluated(last) == R.authorised(last) == 27
    assert last["trials"][-1] == {"name": "t27", "state": R.PENDING, "origin": "tpe"}
    window = C.jread(rd / TS.STATUS.TIME_WINDOW_FILE)
    assert window["completed"] == 27
    assert datetime.fromisoformat(window["deadline"]) == start + timedelta(hours=8)


@pytest.mark.parametrize("aware", [False, True])
def test_timed_tpe_refuses_naive_or_expired_deadline_before_loading_study(monkeypatch, aware):
    from trilevel_v1.extopt import timed_study as TS

    start = datetime(2026, 11, 19, tzinfo=timezone.utc)
    monkeypatch.setattr(TS, "now", lambda: start)
    monkeypatch.setattr(N, "require_plan", lambda _: pytest.fail("invalid deadline must not access study"))
    end = start if aware else start.replace(tzinfo=None)
    with pytest.raises(ValueError, match="future|time zone"):
        TS.continue_until({}, deadline=end)


def test_timed_tpe_invokes_coordinator_cli_for_one_total(monkeypatch):
    from trilevel_v1.extopt import timed_study as TS

    calls = []
    cfg = N.config()
    monkeypatch.setattr(N, "run", lambda config, start, total: calls.append((start, total)))
    monkeypatch.setattr(TS.subprocess, "run", lambda cmd, **kwargs: N.main(cmd[3:]))
    TS.run_one(cfg, 26)
    assert calls == [(False, 26)]


def test_status_reads_current_feature_progress_and_study_leader(tmp_path):
    from trilevel_v1.extopt import next_status as status

    cfg = N.config()
    cfg["run"].update(root=str(tmp_path))
    rd = N.directory(cfg)
    params = S.lhs_plan(dict(cfg, startup={"n": 3}))
    trials = [R.new_trial(i, p, "lhs") for i, p in enumerate(params)]
    trials[0].update(state=R.COMPLETE, X=0.10, Y=0.25)
    trials[1].update(state=R.RUNNING, origin="source_oracle", source_trial="t24")
    R.save_ledger(cfg, {"trials": trials, "budget": {"grants": [{"n": 2}]}})
    C.jwrite({"oracle": {"reference": {"requested_K": 270}}},
             rd / "teachers" / trials[0]["teacher_id"] / "result.json")
    C.jwrite({"feature_order": ["RP", "VP"], "generations": 2, "feature_budget_per_generator": {"RP": 21, "VP": 39}},
             rd / "plan.json")
    od = rd / "teachers" / trials[1]["teacher_id"]
    status.progress(od, "features")
    stage = od / "fold0" / "features"
    C.jwrite({"steps": [{"step": "g1_RP", "n_valid": 21, "status": R.COMPLETE}]}, stage / "sequence.json")
    C.jwrite({"evals": {"a": {"score": 0.0}, "b": {"score": 0.1}, "c": {"score": None}}},
             stage / "studies" / "g1_VP.json")
    with status.session(rd):
        view = N.status(cfg)
        assert view["status"] == "RUNNING" and view["complete"] == 1 and view["authorised"] == 2
        assert view["next_unfunded"] == "t02"
        assert view["active"]["progress"]["configs_done"] == 23
        out = "\n".join(status.lines(view))
        assert "VP 2/39" in out and "Lider: t00" in out
        watch = "\n".join(status.lines(view, compact=True))
        p = trials[0]["params"]
        assert "Oracle lidera: +10.52% w lipcu  |  X=0.10000" in watch
        assert f"h_min={p['h_min']} min  |  τ={p['tau']:.8g}  |  W={p['W']} min  |  K=270" in watch
        table = status.trial_table(view)
        assert [row.split()[0] for row in table[1:]] == ["t00", "t01", "t02"]
        assert "h_min (min)" in table[0] and "τ" in table[0] and "W (min)" in table[0]
        assert "+10.52%" in table[1] and "+28.40%" in table[1]
        assert "t24 z v3" in table[2] and "poza budżetem" in table[3]
        for row, p in zip(table[1:], params):
            value_f = "bez limitu" if p["f"] is None else f"{p['f']:.8g}"
            assert value_f in row and f"{p['tau']:.8g}" in row
    assert N.status(cfg)["status"] == "INTERRUPTED"


def test_status_displays_user_pause_without_changing_trial_state(tmp_path):
    from trilevel_v1.extopt import next_status as status

    cfg = N.config()
    cfg["run"].update(root=str(tmp_path))
    rd = N.directory(cfg)
    params = S.lhs_plan(dict(cfg, startup={"n": 2}))
    trials = [R.new_trial(i, p, "lhs") for i, p in enumerate(params)]
    trials[0].update(state=R.COMPLETE, X=0.1, Y=-0.2)
    ledger = {"trials": trials, "budget": {"grants": [{"n": 1}]}}
    R.save_ledger(cfg, ledger)
    C.jwrite({"deadline": "2026-11-19T16:05:14+00:00", "ended_at": C.now(),
              "stop_reason": "user_requested_pause_after_current_trial"}, rd / status.TIME_WINDOW_FILE)
    before = (rd / "trials.json").read_bytes()
    view = N.status(cfg)
    assert view["status"] == "BUDGET_COMPLETE" and view["complete"] == 1
    text = "\n".join(status.lines(view))
    assert "wstrzymane na polecenie użytkownika" in text and "uruchamianie prób do" not in text
    assert (rd / "trials.json").read_bytes() == before


def test_watch_reports_batch_eta_without_the_previous_timed_window(monkeypatch):
    from trilevel_v1.extopt import next_status as status

    monkeypatch.setattr(C, "now", lambda: "2026-11-21T00:12:01+00:00")
    last = {"name": "t195", "state": R.COMPLETE, "X": 0.1, "Y": -0.2,
            "proposed_at": "2026-11-20T16:09:55+00:00", "told_at": "2026-11-21T00:10:01+00:00"}
    active = {"name": "t196", "state": R.RUNNING, "origin": "tpe", "progress": {},
              "proposed_at": "2026-11-21T00:10:01+00:00"}
    view = {
        "protocol_version": N.PROTOCOL, "status": "RUNNING", "complete": 196, "authorised": 197,
        "session": {"started_at": "2026-11-21T00:00:00+00:00"}, "active": active,
        "latest_grant": {"n": 2, "t": "2026-11-21T00:00:01+00:00"},
        "time_window": {"ended_at": "2026-11-20T16:09:55+00:00", "deadline": "2026-11-20T16:00:00+00:00",
                        "error": "old session error"},
        "time_window_active": False, "trials": [last, active],
    }
    output = "\n".join(status.lines(view, compact=True))
    assert "196 / 197" in output and "Seria: 1/2 (50%)" in output and "pozostało 1" in output
    assert "21.11 01:20 CET" in output and "10 min 00 s/próbę" in output
    assert "t196" in output and "t195" in output and "Student -18.13%" in output
    assert "Wszystkie próby" not in output and "old session error" not in output and "20.11 17:00" not in output


def test_profile_domains_feed_the_sampler_and_generator():
    optuna = pytest.importorskip("optuna")
    from trilevel_v1.featgen import gen3

    optuna.logging.set_verbosity(optuna.logging.ERROR)
    cfg = N.config()
    gc = N.generator_config(cfg)
    old = gen3.config()["domains"]
    for family in ("MA", "MACD", "BB", "KC", "ADX", "STOCH", "CHAIKIN"):
        assert gc["domains"]["families"][family] == old["families"][family]
    for family in ("VP", "RP"):
        sample = optuna.create_study().ask()
        params, error = gen3.canonicalize(family, gen3.suggest(sample, family, gc), gc)
        assert error is None
        assert 30 <= params["short_half_life"] <= 1440 < params["medium_half_life"] <= 10080
        assert 10080 < params["long_half_life"] <= 43200
        assert gen3.to_source_config(family, params)["horizons"]["all"]["half_life_candles"] is None
        assert list(gen3.make(family, params).outputs)
        if family == "RP":
            assert all(k in sample.params for k in ("wick_power", "distance_power", "min_reaction_strength"))
            assert sample.distributions["neighbor_bins"].low == 0
        else:
            assert sample.distributions["neighbor_bins"].high == 8
            assert sample.distributions["all_local_window"].high == 16
            assert sample.distributions["short_sigma_divisor"].log and sample.distributions["all_min_sigma"].log


def test_v5_runs_two_passes_with_explicit_edges_and_updated_domains(tmp_path):
    pytest.importorskip("optuna")
    from test_feature_generators_soft_v5 import seq_cfg
    from test_oracle_external_opt import _prefix_dev

    cfg = N.config()
    cfg["run"].update(root=str(tmp_path))
    v5, n = seq_cfg(tmp_path)
    v5["flow"]["order"] = ["RP", "VP"]
    v5_file = tmp_path / "v5.json"
    C.jwrite(v5, v5_file)
    cfg["features"]["v5_config"] = str(v5_file)
    cfg["features"]["budget_per_study"] = {"RP": 2, "VP": 3}
    cfg["features"]["inner_cv"]["sample"].update(train=300, val=200, sequence_minutes=10)
    dev, close = _prefix_dev(n + 200)
    warm = 300
    edges = [warm, n - 3600, n - 2400, n - 1200, n]
    change = np.nan_to_num(np.r_[0.0, np.diff(np.log(close[:n]))])
    long = 0.4 + 0.35 * np.tanh(80 * change)
    q = np.column_stack([np.full(n, 0.2), long, 0.8 - long]).astype(np.float32)
    period = {"fold": N.SLOT, "train": [0, (n + 1) * C.NS_MIN], "train_utc": ["start", "cut"]}
    labels = {"q": q, "manifest": {"key": "global-q", "period": {"rows": [0, dev.n]}}}
    gc = N.generator_config(cfg)
    selected = F.run_fold(cfg, dev, "dummy", period, labels, warm, 2, edges=edges, generator_cfg=gc)
    assert [s["n_valid"] for s in selected["steps"]] == [2, 3, 2, 3]
    assert selected["teacher_signature"]["fold_edges"] == edges
    assert selected["teacher_signature"]["labels_key"] == "global-q"
    assert {(f["train_sequences"], f["val_sequences"]) for f in selected["inner_folds"]} == {(30, 20)}
    assert F.run_fold(cfg, dev, "dummy", period, labels, warm, 2, edges=edges, generator_cfg=gc) == selected


def test_authorised_startup_resumes_and_saves_unevaluated_tpe(tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    cfg = N.config()
    cfg["run"].update(root=str(tmp_path))
    cfg["features"]["inner_cv"]["sample"]["sequence_minutes"] = 64
    candidates = [{"origin": "lhs", "params": S.record(p)} for p in S.lhs_plan(dict(cfg, startup={"n": 25}))]
    spec = {"startup": candidates, "startup_evaluations": 25, "calendar": N.calendar(cfg)}
    monkeypatch.setattr(N, "plan", lambda *_: spec)
    monkeypatch.setattr(M, "DevGrid", lambda _: None)
    monkeypatch.setattr(F, "ExtDev", lambda _: None)
    monkeypatch.setattr(N, "publish", lambda cfg, ledger: None)
    evaluated = []

    def evaluate(cfg, grid, data, trial, cal, gc, key):
        evaluated.append(trial["number"])
        if trial["number"] == 5 and evaluated.count(5) == 1:
            raise InterruptedError
        y = -np.inf if trial["number"] == 3 else -0.1 * trial["number"]
        return {"student": {"log_equity_ratio": y}, "oracle": {"july_log_equity_ratio": 7.0}}

    monkeypatch.setattr(N, "evaluate", evaluate)
    assert N.status(cfg)["status"] == "NOT_STARTED"
    with pytest.raises(RuntimeError, match="--start"):
        N.run(cfg)
    with pytest.raises(InterruptedError):
        N.run(cfg, start=True)
    assert R.load_ledger(cfg)["trials"][5]["state"] == R.RUNNING
    N.run(cfg)
    ledger = R.load_ledger(cfg)
    assert evaluated == [*range(6), *range(5, 25)]
    assert R.authorised(ledger) == R.n_evaluated(ledger) == 25
    assert ledger["trials"][25]["state"] == R.PENDING
    assert ledger["trials"][25]["sampler"]["n_told"] == 25
    N.run(cfg, start=True)
    assert R.load_ledger(cfg) == ledger and max(evaluated) == 24
    SO.mirror(cfg, ledger)
    SO.mirror(cfg, ledger)
    assert (N.directory(cfg) / "student_objective.db").is_file()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_full_oracle_two_fits_and_one_continuous_reference(tmp_path, monkeypatch, device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.set_num_threads(1)
    from trilevel_v1.market import Market, horizon
    from trilevel_v1.oracle_budget import prepare
    from trilevel_v1.students.market_only import train as train_module
    from trilevel_v1.students.market_only import evaluate as EV

    cfg = N.config()
    cfg["run"].update(root=str(tmp_path))
    grid = object.__new__(M.DevGrid)
    grid.n, grid.warm = 128, 16
    grid.history_ns = N.ns("2026-06-02T00:00:00Z")
    grid.t_ns = grid.history_ns + C.NS_MIN * np.arange(grid.n)
    grid.minutes = grid.t_ns // C.NS_MIN
    grid.holdout_ns = grid.history_ns + grid.n * C.NS_MIN
    prices = 70_000 + 1_200 * np.sin(np.arange(grid.n) / 6)
    zeros = np.empty(0)
    grid.m = Market(grid.t_ns, prices, prices + 1, prices - 1, prices, np.ones(grid.n, bool),
                    np.ones(grid.n), np.ones(grid.n), np.ones(grid.n), zeros.astype(np.int64), zeros,
                    zeros, zeros.astype(np.int8), zeros.astype(bool), {})
    grid.hz = horizon(grid.m)
    grid.g = prepare(grid.hz, terminal="mtm_v2")

    def stamp(row):
        return datetime.fromtimestamp(grid.history_ns / 1e9 + row * 60, timezone.utc).isoformat().replace("+00:00", "Z")

    cut, july = 70, 96
    cal = {"oracle_utc": [stamp(0), stamp(grid.n)],
           "feature_folds": [{"valid_utc": [stamp(a), stamp(b)]} for a, b in ((40, 50), (50, 60), (60, cut))],
           "calibration": {"train_utc": [stamp(grid.warm), stamp(cut)], "valid_utc": [stamp(cut), stamp(july)]},
           "refit_and_replay": {"train_utc": [stamp(grid.warm), stamp(july)], "valid_utc": [stamp(july), stamp(grid.n)]}}
    cfg["calendar"]["supervised_start"] = stamp(grid.warm)
    cfg["features"]["inner_cv"]["sample"].update(train=12, val=5)
    data = SimpleNamespace(n=grid.n, bmeta={"minute_start_ns": grid.t_ns}, base_names=["px"],
                           base_x=prices[:, None], available=np.ones(grid.n, bool), available_at=grid.t_ns.copy())
    data.available[cut - 2] = False
    data.available_at[cut - 2] = grid.t_ns[cut + 1]
    monkeypatch.setattr(M, "DevGrid", lambda _: grid)
    monkeypatch.setattr(F, "ExtDev", lambda _: data)
    calls = []
    real_reference = T.reference

    def capture_reference(cfg, grid, a, b, *args, **kwargs):
        calls.append((a, b, kwargs["compute"]))
        return real_reference(cfg, grid, a, b, *args, **kwargs)

    monkeypatch.setattr(T, "reference", capture_reference)
    ps = {"f_mode": "finite", "f": 30.0, "h_min": 3, "tau": 0.001, "W": 1}
    trial = R.new_trial(0, ps, "test")
    tid = trial["teacher_id"]

    def pick(cfg, dev, tid, period, labels, warm, workers, *, edges, generator_cfg):
        assert period["train"][1] == int(grid.t_ns[cut])
        assert edges == [warm, 40, 50, 60, cut - 1]
        assert labels["manifest"]["period"]["rows"] == [0, grid.n]
        assert np.array_equal(labels["q"], T.load_labels(cfg, tid, N.SLOT)["q"][:cut - 1])
        row = {"unit_key": "synthetic_selection", "labels_key": labels["manifest"]["key"], "complete": True}
        C.jwrite(row, F.feat_dir(cfg, tid, N.SLOT) / "selected_features.json")
        return row

    monkeypatch.setattr(F, "run_fold", pick)
    monkeypatch.setattr(F, "assemble", lambda *a, **kw: (data.base_x, data.base_names, []))
    selected = N.build_inputs(cfg, grid, data, trial, cal, N.generator_config(cfg))
    allocations = []
    real_train_data = train_module.TrainData

    def count_input(*args, **kwargs):
        allocations.append(args[1])
        return real_train_data(*args, **kwargs)

    monkeypatch.setattr(train_module, "TrainData", count_input)
    refit = NS.train(cfg, tid, ps, cal, "test-plan", device)
    assert len(allocations) == 2
    assert allocations[0][-1] < cut - 2 and allocations[1][-1] == july - 2
    assert cut - 2 not in allocations[0]
    assert refit["n_training_rows"] > len(allocations[0])
    assert all(e["validation"] is None for e in refit["refit_epochs"])
    assert NS.train(cfg, tid, ps, cal, "test-plan", device) == C.jread(C.trial_dir(cfg, tid) / "final_refit.json")
    assert len(allocations) == 2
    rt = N.full_reference(cfg, grid, ps, cal, compute=False)
    bookings = []
    real_evaluate = EV.evaluate_prediction

    def booked(*args, **kwargs):
        bookings.append(args[4].copy())
        return real_evaluate(*args, **kwargs)

    monkeypatch.setattr(EV, "evaluate_prediction", booked)
    result = NS.replay_student(cfg, grid, tid, cal, "test-plan", selected, rt)
    assert NS.check_result(cfg, tid, "test-plan", result) == result
    assert len(bookings) == 1
    assert len(rt["trades"]) > 0 and rt["trades"][0]["entry"] < july
    assert result["oracle"]["equity_before_july"] != 10000.0
    assert result["student"]["equity_final"] / 10000 == result["student"]["equity_ratio"]
    assert all(a == 0 and b == grid.n for a, b, _ in calls)
    assert sum(compute for _, _, compute in calls) == 1
