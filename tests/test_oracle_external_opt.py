"""External Oracle-parameter optimiser (instruction TRILEVELOPTTRADER_ZEWNETRZNA_OPTYMALIZACJA_ORACLE.md,
docs/oracle_external_opt_contract.md): start plan, exact parameter identity, K per horizon, the TPE phase on a cheap
controlled objective, the ask / tell / resume cycle of the ledger, inner calendar, availability carry, separation
from the 216 archive. Synthetic / cheap objectives only: nothing here is a market result (the market run checks
itself: <run>/checks.json, winner_check.json)."""
from __future__ import annotations

import ast
import copy
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from trilevel_v1.extopt import common as C
from trilevel_v1.extopt import features as F
from trilevel_v1.extopt import run as R
from trilevel_v1.extopt import space as S
from trilevel_v1.extopt import teacher as T

CFG = json.loads(C.CONFIG.read_text(encoding="utf-8"))
DAY = 86_400 * 10 ** 9


# ------------------------------------------------------------------------------------------------ start plan
def test_start_plan_covers_every_stratum_and_is_frozen_by_the_seed():
    plan = S.lhs_plan(CFG)
    cov = S.lhs_coverage(CFG, plan)
    assert cov["ok"], cov
    assert [S.record(p) for p in plan] == [S.record(p) for p in S.lhs_plan(CFG)]
    other = S.lhs_plan(dict(CFG, seed=38))
    assert [S.record(p) for p in plan] != [S.record(p) for p in other]
    unl = [p for p in plan if p["f_mode"] == S.UNLIMITED]
    assert len(unl) == 1 and unl[0]["f"] is None and S.record(unl[0])["f_hex"] is None
    assert all(1 <= p["h_min"] <= 240 and 1 <= p["W"] <= 60 for p in plan)


def test_integer_groups_are_disjoint_and_nearly_equal():
    for lo, hi in ((1, 240), (1, 60)):
        gs = S.int_groups(lo, hi, 8)
        flat = np.concatenate(gs)
        assert np.array_equal(flat, np.arange(lo, hi + 1))
        assert max(len(g) for g in gs) - min(len(g) for g in gs) <= 1


def test_exact_float_identity_not_a_short_decimal_print():
    p = S.lhs_plan(CFG)[0]
    q = dict(p, tau=np.nextafter(p["tau"], 1.0))
    assert f"{p['tau']:.6g}" == f"{q['tau']:.6g}" and S.teacher_id(p) != S.teacher_id(q)
    r = S.record(p)
    assert S.from_record(json.loads(json.dumps(r))) == p
    bad = dict(r, tau=r["tau"] * 1.0000001)
    with pytest.raises(ValueError):
        S.from_record(bad)
    with pytest.raises(ValueError):
        S.canonical({"f_mode": S.UNLIMITED, "f": 3.0, "h_min": 5, "tau": 0.001, "W": 3})


def test_K_follows_the_duration_of_each_horizon_and_unlimited_has_none():
    p = {"f_mode": S.FINITE, "f": 1.0603119698059187, "h_min": 7, "tau": 0.001, "W": 5}
    assert T.fold_K(p, 0, 30 * DAY) == 31 and T.fold_K(p, 0, 197 * DAY + 13 * 3600 * 10 ** 9) == 209
    assert T.fold_K(dict(p, f_mode=S.UNLIMITED, f=None), 0, 30 * DAY) is None
    assert T.ref_tag(None, 7) == "unl_h7" and T.ref_tag(31, 7) == "K31_h7"


def test_reference_cache_address_has_no_tau_or_W():
    """X depends on the path only: the reference address is (range, actual K or unlimited, h_min)."""
    src = (C.HERE / "teacher.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "reference")
    names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | {a.arg for a in fn.args.args}
    assert not names & {"tau", "W", "p"}


# ------------------------------------------------------------------------------------------------ TPE phase
def _told(plan, sign=1.0):
    return [{"params": p, "X": sign * R.cheap_objective(p)[0], "Y": sign * R.cheap_objective(p)[1]} for p in plan]


def test_ninth_proposal_is_tpe_and_depends_on_the_returned_values():
    plan = S.lhs_plan(CFG)
    spy = {}
    a = S.propose(CFG, _told(plan), 8, spy)
    assert spy["model_based"] and spy["random_calls"] == 0 and spy["n_told"] == 8
    assert S.record(a) == S.record(S.propose(CFG, _told(plan), 8))            # reproducible
    assert S.record(a) != S.record(S.propose(CFG, _told(plan, -1.0), 8))      # results reach the sampler
    spy7 = {}
    b = S.propose(CFG, _told(plan)[:7], 7, spy7)
    assert not spy7["model_based"]                                            # below the threshold: random start-up
    assert S.record(b) == S.record(S.propose(CFG, _told(plan, -1.0)[:7], 7))


def test_unlimited_is_a_conditional_mode_in_the_sampler():
    plan = S.lhs_plan(CFG)
    d = S.distributions(CFG)
    assert set(d["f_mode"].choices) == {S.FINITE, S.UNLIMITED}
    for p in plan:
        ft = S.frozen_trial(CFG, p, 0.0, 0.0)
        assert ("f" in ft.params) == (p["f_mode"] == S.FINITE)
    for sign in (1.0, -1.0):                    # an objective that favours unlimited, then one that avoids it
        seen = set()
        tl = _told(plan, sign)
        for n in range(8, 16):
            p = S.propose(CFG, tl, n)
            S.validate(CFG, p)
            assert (p["f"] is None) == (p["f_mode"] == S.UNLIMITED)
            seen.add(p["f_mode"])
            x, y = R.cheap_objective(p)
            tl.append({"params": p, "X": sign * x, "Y": sign * y})
        assert seen <= {S.FINITE, S.UNLIMITED} and seen


# ------------------------------------------------------------------------------------------------ ledger cycle
def _env(tmp_path, monkeypatch, label="r"):
    cfg = copy.deepcopy(CFG)
    cfg["run"] = {"root": str(tmp_path), "run_label": label}
    cp = tmp_path / f"cfg_{label}.json"
    cp.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(C, "CONFIG", cp)
    sha = C.sha_file(cp)
    trials = [R.new_trial(i, p, "lhs") for i, p in enumerate(S.lhs_plan(cfg))]
    C.jwrite({"config_sha256": sha}, C.run_dir(cfg) / "plan.json")
    R.save_ledger(cfg, {"version": R.LEDGER_VERSION, "config_sha256": sha, "trials": trials,
                        "budget": {"grants": [{"n": 8, "reason": "test"}]}})
    return cfg


def _fake_schedule(order=1, fail_once=None):
    """Writes the nine fold results of every scheduled unit from the cheap objective (per fold: value + k / 100)."""
    state = {"failed": False}

    def schedule(cfg, led, only=None, log=None):
        by = {t["number"]: t for t in led["trials"]}
        for n, k in (only or [])[::order]:
            if fail_once is not None and not state["failed"] and n == fail_once and k == 4:
                state["failed"] = True
                raise KeyboardInterrupt("interrupted between the proposal and its result")
            x, y = R.cheap_objective(S.from_record(by[n]["params"]))
            C.jwrite({"complete": True, "oracle": {"log_equity_ratio": x + k / 100, "pnl_usdc": 1.0},
                      "student": {"log_equity_ratio": y - k / 100, "pnl_usdc": -1.0, "fees": 1.0, "openings": 2}},
                     C.fold_dir(cfg, by[n]["teacher_id"], k) / "student" / "result.json")
        R.tell_ready(cfg, led, lambda m: None)
        return {"failed": [], "seconds": 0.0}
    return schedule


def _names(cfg):
    led = R.load_ledger(cfg)
    return [(t["name"], t["state"], t["origin"], json.dumps(t["params"], sort_keys=True), t["X"], t["Y"])
            for t in led["trials"]]


def test_budget_of_eight_then_a_pending_ninth_proposal_and_continuation(tmp_path, monkeypatch):
    cfg = _env(tmp_path, monkeypatch, "a")
    monkeypatch.setattr(R, "schedule", _fake_schedule())
    assert R.run(cfg, log=lambda m: None) == 0
    led = R.load_ledger(cfg)
    assert [t["state"] for t in led["trials"]] == [R.COMPLETE] * 8 + [R.PENDING]
    t8 = led["trials"][8]
    assert t8["origin"] == "tpe" and t8["sampler"]["model_based"] and t8["X"] is None and t8["Y"] is None
    assert not (C.trial_dir(cfg, t8["teacher_id"])).exists()               # no expensive evaluation of the ninth
    pend = json.dumps(t8["params"], sort_keys=True)
    assert R.run(cfg, log=lambda m: None) == 0                             # a second run changes nothing
    assert len(R.load_ledger(cfg)["trials"]) == 9
    led["budget"]["grants"].append({"n": 2, "reason": "test continuation"})
    R.save_ledger(cfg, led)
    assert R.run(cfg, log=lambda m: None) == 0
    led = R.load_ledger(cfg)
    assert [t["state"] for t in led["trials"]] == [R.COMPLETE] * 10 + [R.PENDING]
    assert json.dumps(led["trials"][8]["params"], sort_keys=True) == pend  # the pending proposal was taken first
    assert R.n_evaluated(led) == 10 and R.authorised(led) == 10
    import optuna
    st = optuna.load_study(study_name=cfg["protocol_version"],
                           storage=f"sqlite:///{(C.run_dir(cfg) / 'optuna.db').as_posix()}")
    assert [t.values for t in st.get_trials()] == [[t["X"], t["Y"]] for t in led["trials"][:10]]


def test_restart_and_worker_order_do_not_change_proposals(tmp_path, monkeypatch):
    def full(label, **kw):
        cfg = _env(tmp_path, monkeypatch, label)
        led = R.load_ledger(cfg)
        led["budget"]["grants"].append({"n": 3, "reason": "test"})
        R.save_ledger(cfg, led)
        monkeypatch.setattr(R, "schedule", _fake_schedule(**kw))
        try:
            R.run(cfg, log=lambda m: None)
        except KeyboardInterrupt:
            before = _names(cfg)
            assert before[9][1] == R.RUNNING                               # the proposal survived the interruption
            assert R.run(cfg, log=lambda m: None) == 0
            assert _names(cfg)[9][3] == before[9][3]                       # ... and was not drawn again
        return _names(cfg)
    a = full("b")
    assert len(a) == 12 and a[-1][1] == R.PENDING
    assert full("c", order=-1) == a                                        # units finished in another order
    assert full("d", fail_once=9) == a                                     # interrupted between ask and tell


def test_results_are_told_in_trial_order_and_a_gap_is_never_a_zero(tmp_path, monkeypatch):
    cfg = _env(tmp_path, monkeypatch, "e")
    led = R.load_ledger(cfg)
    for n in (1, 2):                                                       # trials 1 and 2 finished, trial 0 not
        for k in range(9):
            C.jwrite({"complete": True, "oracle": {"log_equity_ratio": 0.1, "pnl_usdc": 1.0},
                      "student": {"log_equity_ratio": -0.2, "pnl_usdc": -1.0, "fees": 1.0, "openings": 2}},
                     C.fold_dir(cfg, led["trials"][n]["teacher_id"], k) / "student" / "result.json")
    for k in range(8):                                                     # trial 0: eight of nine folds
        C.jwrite({"complete": True, "oracle": {"log_equity_ratio": 0.3, "pnl_usdc": 1.0},
                  "student": {"log_equity_ratio": -0.5, "pnl_usdc": -1.0, "fees": 1.0, "openings": 2}},
                 C.fold_dir(cfg, led["trials"][0]["teacher_id"], k) / "student" / "result.json")
    assert R.trial_result(cfg, led["trials"][0], write=False) is None
    assert R.tell_ready(cfg, led, lambda m: None) == 0 and R.told(led) == []
    with pytest.raises(RuntimeError):
        R.propose_next(cfg, led, lambda m: None)                           # a proposal needs every trial told
    r = R.trial_result(cfg, led["trials"][1], write=False)
    assert r["X"] == pytest.approx(0.1) and r["Y"] == pytest.approx(-0.2) and r["student_positive_folds"] == 0


def test_identical_proposal_reuses_the_result_without_a_new_evaluation(tmp_path, monkeypatch):
    cfg = _env(tmp_path, monkeypatch, "f")
    monkeypatch.setattr(R, "schedule", _fake_schedule())
    R.run(cfg, log=lambda m: None)
    led = R.load_ledger(cfg)
    led["trials"] = led["trials"][:8]
    first = S.from_record(led["trials"][3]["params"])
    monkeypatch.setattr(S, "propose", lambda cfg, told, n, spy=None: (spy.update(
        model_based=True, n_told=len(told), random_calls=0) if spy is not None else None) or first)
    tr = R.propose_next(cfg, led, lambda m: None)
    assert tr["state"] == R.COMPLETE and tr["reused_from"] == "t03" and tr["X"] == led["trials"][3]["X"]
    assert R.n_evaluated(led) == 8


# ------------------------------------------------------------------------------------------------ selection
def test_selection_uses_the_frozen_pareto_rule_and_reports_all_negative_Y():
    led = {"trials": [dict(R.new_trial(i, p, "lhs"), state=R.COMPLETE, X=x, Y=y) for i, (p, x, y) in enumerate(
        zip(S.lhs_plan(CFG), [3.0, 2.0, 1.0, 0.5, 2.5, 0.2, 0.1, 1.5], [-0.9, -0.3, -0.1, -0.5, -0.8, -0.05, -0.2,
                                                                       -0.6]))]}
    sel = R.selection(CFG, led)
    assert sel["all_Y_negative"] and set(sel["front"]) == {"t00", "t01", "t02", "t04", "t05"}
    assert sel["selected"] in sel["front"] and sel["flat"] == {"X": 0.0, "Y": 0.0}
    from trilevel_v1 import pareto
    assert sel["selected"] == pareto.select(sel["ids"], np.array(sel["X"]), np.array(sel["Y"]))["selected"]


# ------------------------------------------------------------------------------------------------ inner calendar
def test_inner_calendar_lies_inside_the_outer_training():
    e = F.inner_edges(43200, 326231, 6)
    assert e[0] == 43200 and e[-1] == 326231 and len(e) == 7
    d = np.diff(e)
    assert len(set(d[1:])) == 1 and 0 <= d[0] - d[1] < 6

    class Dev:
        n = 9000
        ohlcv = {"valid": np.ones(9000, bool)}
        available = np.ones(9000, bool)
    Dev.ohlcv["valid"][::97] = False
    cfg = copy.deepcopy(CFG)
    cfg["features"]["inner_cv"]["sample"].update(train=300, val=100)
    L = 6000
    q = np.full((L, 3), 1 / 3, np.float32)
    t = F.fold_teacher(cfg, Dev, "xo_test", 4, q, 600, "k")
    assert len(t.folds) == 5 and not t.mask[L:].any() and not t.mask[:600].any()
    for f in t.folds:
        a, b = f["val_block"]
        assert f["train"].max() < a <= f["val"].min() and f["val"].max() < b <= L
        assert len(f["train"]) == 300 and len(f["val"]) == 100 and t.mask[f["train"]].all() and t.mask[f["val"]].all()
    t2 = F.fold_teacher(cfg, Dev, "xo_other_teacher", 4, q, 600, "k2")
    assert all(np.array_equal(a["train"], b["train"]) and np.array_equal(a["val"], b["val"])
               for a, b in zip(t.folds, t2.folds))                        # the same rows for every teacher of a fold
    t3 = F.fold_teacher(cfg, Dev, "xo_test", 5, q, 600, "k")
    assert not all(np.array_equal(a["train"], b["train"]) for a, b in zip(t.folds, t3.folds))


def test_v5_config_keeps_the_plain_metric_and_replaces_only_data_and_calendar():
    c5 = F.v5_config(CFG)
    base = json.loads((C.ROOT / CFG["features"]["v5_config"]).read_text(encoding="utf-8"))
    for k in ("loss", "reference", "correction", "score"):
        assert c5[k] == base[k]
    assert c5["flow"]["order"] == base["flow"]["order"] and c5["flow"]["optimizer"] == base["flow"]["optimizer"]
    assert c5["flow"]["n_generations"] == 2 and CFG["features"]["budget_per_study"] == 64
    assert c5["base"]["schema_version"] == "base-2.1-mc" and c5["base"]["repair_seed"] == 37
    assert c5["cv"]["sample"] == {"train": 8192, "val": 2048, "seed": 37, "rule": CFG["features"]["inner_cv"][
        "sample"]["rule"]}


# ------------------------------------------------------------------------------------------------ student side
def test_unavailable_decisions_repeat_the_previous_one():
    carry = _student_fn("carry_unavailable")
    s = np.array([1, -1, 0, 1, 1, -1], np.int8)
    assert np.array_equal(carry(s, np.ones(6, bool)), s)
    av = np.array([False, True, False, False, True, False])
    assert carry(s, av).tolist() == [0, -1, -1, -1, 1, 1]


def _student_fn(name):
    """A pure function of extopt/student.py without importing torch."""
    src = (C.HERE / "student.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"np": np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "student.py", "exec"), ns)
    return ns[name]


def test_student_settings_are_common_and_fixed():
    s = CFG["student"]
    assert (s["epochs"], s["lr_horizon_epochs"], s["seed"]) == (3, 15, 37)
    assert s["recipe"] == {"family": "GRU", "L": 16, "width": 456, "depth": 2, "size": "L", "id": "GRU__W16__L"}
    src = (C.HERE / "student.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    run_fold = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_fold")
    calls = [n for n in ast.walk(run_fold) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "epoch"]
    assert len(calls) == 1 and isinstance(calls[0].args[1], ast.Constant) and calls[0].args[1].value is None
    # the executor of the Student gets no parameter of the teacher: evaluate_prediction(grids, period, rows, sides, ...)
    ev = next(n for n in ast.walk(run_fold) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and n.func.attr == "evaluate_prediction")
    assert not {a.id for a in ast.walk(ev) if isinstance(a, ast.Name)} & {"p", "K", "h", "ref_tr"}


# ------------------------------------------------------------------------------------------------ separation
def test_no_module_of_the_flow_reads_the_216_archive():
    """Only the explicit check in run.run_checks may look at the registry (to assert the ids are NOT in it)."""
    banned = ("soft_targets", "soft_oracle_family", "target_eng.family", "from ..target_eng import family")
    for f in ("space.py", "common.py", "teacher.py", "features.py", "student.py"):
        src = (C.HERE / f).read_text(encoding="utf-8")
        code = "\n".join(l for l in src.splitlines() if not l.strip().startswith("#"))
        tree = ast.parse(code)
        mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)] + \
               [a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names]
        assert not [m for m in mods if any(b.split(".")[-1] == m.split(".")[-1] for b in ("soft_targets", "family"))], f
        assert "load_registry" not in code and not any(b in code for b in banned[1:]), f
    ids = {S.teacher_id(p) for p in S.lhs_plan(CFG)}
    assert all(i.startswith("xo_") and "__tau" not in i for i in ids)


def test_config_records_agreed_proposed_and_execution_separately():
    assert CFG["frozen_before_results"] and CFG["budget"]["full_evaluations"] == 8 and CFG["startup"]["n"] == 8
    assert CFG["sampler"]["n_startup_trials"] == 8 and CFG["seed"] == 37
    assert set(CFG["provenance"]) == {"agreed_with_user", "proposed_first_run_settings_of_the_instruction",
                                      "execution_details"}
    assert CFG["calendar"]["development_end"] == "2026-08-01T00:00:00Z" and CFG["replay"]["equity0"] == 10000.0
    assert Path(C.ROOT / CFG["student"]["recipe_copy"]).exists()


def test_coordinator_excludes_a_second_writer_and_releases_after_error(tmp_path):
    cfg = copy.deepcopy(CFG)
    cfg["run"] = {"root": str(tmp_path), "run_label": "locked"}
    with pytest.raises(ValueError, match="interruption"):
        with C.coordinator_lock(cfg):
            with pytest.raises(RuntimeError, match="another coordinator"):
                with C.coordinator_lock(cfg):
                    pytest.fail("two coordinators acquired the run")
            raise ValueError("interruption")
    with C.coordinator_lock(cfg):
        pass


def test_checkpoint_epoch_timing_survives_resume():
    seconds = _student_fn("epoch_seconds")
    assert seconds({"train_seconds": 3.0, "validation_seconds": 0.0}) == 3.0
    assert seconds({"train_seconds": 3.0, "validation_seconds": 0.0, "epoch_seconds_total": 3.2}) == 3.2


def test_selective_market_filters_holdout_and_reproduces_funding_rules(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    import polars as pl
    from trilevel_v1 import base_features as bf, base_pipeline as bp
    from trilevel_v1.extopt.market import load_development
    start = datetime(2026, 7, 31, 23, 50, tzinfo=timezone.utc)
    end = start + timedelta(minutes=10)
    ts = [start + timedelta(minutes=k) for k in range(11)]
    bd = tmp_path / "bars" / "date=2026-07-31"
    bd.mkdir(parents=True)
    prices = np.arange(100.0, 111.0)
    b = {"minute_start": ts, "status": ["trades"] * 5 + ["missing"] * 2 + ["trades"] * 4,
         "quality": ["valid"] * 11, **{k: prices for k in ("open", "high", "low", "close", "volume_btc",
                                                               "taker_buy_volume_btc", "trade_count")}}
    pl.DataFrame(b).with_columns(pl.col("trade_count").cast(pl.Int64)).write_parquet(bd / "part-0.parquet")
    # A holdout partition that cannot be read: selection must not open it.
    hd = tmp_path / "bars" / "date=2026-08-01"
    hd.mkdir()
    (hd / "part-0.parquet").write_bytes(b"not parquet")
    st = [int(ts[k].timestamp() * 1000) for k in (1, 7, 9, 10)]
    pl.DataFrame({"time": st, "funding_rate_f64": [0.001] * 4}).write_parquet(tmp_path / "funding.parquet")
    od = tmp_path / "oracle"
    od.mkdir()
    pl.DataFrame({"time": [start, start + timedelta(minutes=8, seconds=30), end],
                  "oracle_px": [900.0, 999.0, 12345.0]}).write_parquet(od / "asset_ctxs_20260731.parquet")
    (od / "asset_ctxs_20260801.parquet").write_bytes(b"not parquet")
    monkeypatch.setattr(bp, "bar_root", lambda cfg: tmp_path / "bars")
    monkeypatch.setattr(bf, "load_config", lambda: {"input": {
        "funding_file": str(tmp_path / "funding.parquet"), "oracle_dir": str(od)}})
    m = load_development({"periods": {"history_start": start.isoformat(), "holdout_start": end.isoformat()}})
    assert len(m) == 10 and int(m.t_ns[-1]) < int(end.timestamp() * 1e9)
    assert len(m.settle_ns) == 3 and (m.settle_ns < int(end.timestamp() * 1e9)).all()
    assert m.ref_px.tolist() == [900.0, 104.0, 999.0]
    assert m.ref_src.tolist() == [0, 1, 0] and m.ref_after_gap.tolist() == [False, True, False]


def test_prediction_verifier_checks_both_file_and_content_without_torch(tmp_path):
    import hashlib
    import polars as pl
    from trilevel_v1.extopt.student import read_prediction_checked
    rows, scores, sides = np.arange(3, dtype=np.int64), np.eye(3, dtype=np.float32), np.array([0, 1, -1], np.int8)
    p = tmp_path / "pred.parquet"
    pl.DataFrame({"decision_row": rows, "score_flat": scores[:, 0], "score_long": scores[:, 1],
                  "score_short": scores[:, 2], "target_side": sides}).write_parquet(p)
    h = hashlib.sha256()
    for a in (rows, scores, sides):
        h.update(a.tobytes())
    m = {"file_sha256": C.sha_file(p), "sha256": h.hexdigest()}
    got = read_prediction_checked(p, m)
    assert all(np.array_equal(a, b) for a, b in zip(got, (rows, scores, sides)))
    with pytest.raises(RuntimeError, match="content"):
        read_prediction_checked(p, dict(m, sha256="wrong"))
    with pytest.raises(RuntimeError, match="file"):
        read_prediction_checked(p, dict(m, file_sha256="wrong"))


def test_plan_recovers_interruption_before_initial_ledger_write(tmp_path, monkeypatch):
    cfg = _env(tmp_path, monkeypatch, "recover")
    p = C.run_dir(cfg) / "plan.json"
    plan = C.jread(p)
    plan.update(t=C.now(), start_plan=[S.record(t) for t in S.lhs_plan(cfg)], budget={"full_evaluations": 8})
    C.jwrite(plan, p)
    R.ledger_path(cfg).unlink()
    assert R.make_plan(cfg, log=lambda m: None) == plan
    led = R.load_ledger(cfg)
    assert R.authorised(led) == 8 and len(led["trials"]) == 8
    assert [t["params"] for t in led["trials"]] == plan["start_plan"]


def test_resume_refuses_unrecorded_source_changes(tmp_path, monkeypatch):
    cfg = _env(tmp_path, monkeypatch, "source")
    path = C.run_dir(cfg) / "plan.json"
    plan = C.jread(path)
    plan["code_hash"] = "frozen"
    C.jwrite(plan, path)
    monkeypatch.setattr(C, "code_hash", lambda: "frozen")
    R.require_plan(cfg)
    monkeypatch.setattr(C, "code_hash", lambda: "changed")
    with pytest.raises(SystemExit, match="amendment"):
        R.require_plan(cfg)
    C.jwrite({"original_code_hash": "frozen", "current_code_hash": "changed"},
             C.run_dir(cfg) / "plan_amendments.json")
    R.require_plan(cfg)


def _prefix_dev(n):
    from test_feature_generators_soft_v5 import synth_dev
    d, close = synth_dev(n)
    out = object.__new__(F.ExtDev)
    for key in ("n", "ohlcv", "base_names", "base_x", "cols", "data_key"):
        setattr(out, key, getattr(d, key))
    out.repair_seed = 37
    out.available = np.ones(n, bool)
    out.available_at = np.arange(1, n + 1, dtype=np.int64) * C.NS_MIN
    return out, close


def test_future_values_and_late_repair_cannot_change_studies_or_selected_features(tmp_path):
    from test_feature_generators_soft_v5 import seq_cfg
    from trilevel_v1.featgen import metric5, select5
    c5, n = seq_cfg(tmp_path)
    d, close = _prefix_dev(n + 1000)
    # The last synthetic gap of training is repaired only after the outer cutoff.
    d.ohlcv["valid"][n - 1] = False
    d.available[n - 1] = False
    d.available_at[n - 1] = (n + 2) * C.NS_MIN
    changed = copy.deepcopy(d)
    changed.base_x[n - 1:] += 123.0
    for a in changed.cols.values():
        a[n - 1:] *= 1.37
    changed.data_key = "different_whole_development_fingerprint"
    a, b = d.prefix(n, n * C.NS_MIN), changed.prefix(n, n * C.NS_MIN)
    assert a.n == b.n == n
    assert np.isnan(a.base_x[-1]).all() and np.isnan(b.base_x[-1]).all()
    assert np.array_equal(a.base_x, b.base_x, equal_nan=True)
    assert all(np.array_equal(a.cols[k], b.cols[k], equal_nan=True) for k in a.cols)
    # Soft targets come only from training, held fixed while validation and its file identity change.
    cc = np.where(np.isfinite(close[:n]), close[:n], np.nanmean(close[:n]))
    ma = np.r_[np.full(30, np.nan), np.convolve(cc, np.ones(31) / 31, "valid")]
    sig = np.nan_to_num(np.log(cc / ma))
    q = np.column_stack([np.full(n, 0.2), 0.4 + 0.4 * np.tanh(50 * sig), 0.4 - 0.4 * np.tanh(50 * sig)])
    q = (q / q.sum(1, keepdims=True)).astype(np.float32).astype(np.float64)
    teacher = metric5.Teacher.from_arrays("causal_prefix", q, a.ohlcv["valid"], c5)
    runs = []
    for label, view, workers in (("before", a, 2), ("after", b, 3)):
        output = dict(c5["output"], features=str(tmp_path / label / "feature_files"))
        seq = select5.Sequence("causal_prefix", view, dict(c5, output=output), tmp_path / label, workers=workers, budget=8,
                               n_generations=2, teacher=teacher, log=lambda m: None)
        if label == "after":
            seq.store = F.MemoryFeatureStore()
        runs.append(seq.run())
        seq.base_plus(runs[-1]["accepted"])
    assert list((tmp_path / "before" / "feature_files").glob("*.parquet"))
    assert not (tmp_path / "after" / "feature_files").exists()
    assert all(r["status"] == "COMPLETE" for r in runs)
    assert runs[0]["accepted"] == runs[1]["accepted"]
    assert [(s["study_key"], s["decision"], s["best_score"]) for s in runs[0]["steps"]] == \
           [(s["study_key"], s["decision"], s["best_score"]) for s in runs[1]["steps"]]
    for step in (s["step"] for s in runs[0]["steps"]):
        x = C.jread(tmp_path / "before" / "studies" / f"{step}.json")
        y = C.jread(tmp_path / "after" / "studies" / f"{step}.json")
        assert x["seed"] == y["seed"] and x["shifts"] == y["shifts"]
        assert [b["proposals"] for b in x["batches"]] == [b["proposals"] for b in y["batches"]]
        assert {k: e["score"] for k, e in x["evals"].items()} == {k: e["score"] for k, e in y["evals"].items()}


def test_all_nine_generators_have_identical_known_prefixes():
    from trilevel_v1.featgen import gen3, opt4
    d, _ = _prefix_dev(4000)
    gcfg = gen3.config()
    order = F.v5_config(CFG)["flow"]["order"]
    assert len(order) == 9
    for family in order:
        params = opt4.shared_start(family, gcfg, 37, 1)[0]["params"]
        full = gen3.make(family, params).run(d.cols)
        prefix = gen3.make(family, params).run({k: a[:3000] for k, a in d.cols.items()})
        assert np.array_equal(full[:3000], prefix, equal_nan=True), family


def test_validation_extension_preserves_known_training_features(tmp_path, monkeypatch):
    from trilevel_v1.featgen import gen3, metric5, opt4, select5
    d, _ = _prefix_dev(4000)
    d.available_at[2999] = 3002 * C.NS_MIN
    d.available[2999] = False
    prefix = d.prefix(3000, 3000 * C.NS_MIN)
    params = opt4.shared_start("MA", gen3.config(), 37, 1)[0]["params"]
    cols = gen3.column_names("MA", params)
    store = select5.FeatureStore5(tmp_path / "training", prefix.data_key)
    expected = store.get("MA", params, prefix.cols)
    path = store.path("MA", params)
    sel = {"accepted": [{"family": "MA", "params": params, "columns": cols, "store_file": str(path),
                          "store_sha256": C.sha_file(path)}],
           "unavailable_at_train_end_rows": [2999], "final_columns": d.base_names + cols}
    cfg = copy.deepcopy(CFG)
    cfg["run"] = {"root": str(tmp_path), "run_label": "extend"}
    def init(self, cfg):
        self.__dict__.update(copy.deepcopy(d.__dict__))
    monkeypatch.setattr(F.ExtDev, "__init__", init)
    X, names, sources = F.assemble(cfg, sel, d.base_names, d.base_x, 4000, return_sources=True)
    assert X.shape == (4000, len(names)) and names == sel["final_columns"]
    assert np.array_equal(X[:2999, -len(cols):], expected[:2999], equal_nan=True)
    assert sources[0]["known_training_prefix_equal"]
    assert sources[0]["evaluation_values_sha256"] == F.values_sha256(X[:, -len(cols):])
    assert "evaluation_file" not in sources[0]
    assert not (tmp_path / "feature_store_eval").exists()     # extension is never written to disk

    block = select5.BasePlusColumns(prefix.base_x, prefix.base_names)
    block.append(expected, cols)
    sel.update(generation_rows=prefix.n, train_utc=[None, datetime.fromtimestamp(3000 * 60, UTC).isoformat()],
               data_key=prefix.data_key, final_base_plus_hash=metric5.sha([block.names, block.hashes]))
    path.unlink()
    cfg["features"]["persist_selected_columns"] = False
    regenerated, regenerated_names, sources = F.assemble(cfg, sel, d.base_names, d.base_x, 4000,
                                                          return_sources=True, market_data=d)
    np.testing.assert_array_equal(regenerated.view(np.uint64), X.view(np.uint64))
    assert regenerated_names == names
    assert sources[0]["evaluation_values_sha256"] == F.values_sha256(X[:, -len(cols):])
    assert not path.exists()
    sel["final_base_plus_hash"] = "wrong"
    with pytest.raises(RuntimeError, match="regenerated BASE\\+ differs"):
        F.assemble(cfg, sel, d.base_names, d.base_x, 4000, market_data=d)


@pytest.mark.skipif(not (C.ROOT / CFG["run"]["root"] / CFG["run"]["run_label"] / "first_fold.json").exists(),
                    reason="requires the measured real first fold (development data only)")
def test_real_dynamic_fold_labels_ignore_every_market_value_after_train_end(tmp_path, monkeypatch):
    from trilevel_v1.extopt.market import DevGrid
    from trilevel_v1.target_eng import soft_targets
    # A registry access would fail this test. The dynamic flow must not require the archive.
    def forbidden(*args, **kwargs):
        raise AssertionError("216 archive is unavailable in this test")
    monkeypatch.setattr(soft_targets, "load_registry", forbidden)
    cfg = C.load_config()
    led = R.load_ledger(cfg)
    tr = led["trials"][0]
    p, tid = S.from_record(tr["params"]), tr["teacher_id"]
    fold = C.folds(cfg)[0]
    grid = DevGrid(C.expanding_config(cfg))
    ref, _ = T.fold_references(cfg, grid, p, fold, 1, compute=False)
    original = T.load_labels(cfg, tid, 0)
    tc = C.jread(C.ROOT / "configs/target_engineering_soft_position_v1.json")
    outcfg = copy.deepcopy(cfg)
    outcfg["run"] = {"root": str(tmp_path), "run_label": "horizon"}
    a = T.fold_labels(outcfg, grid, p, tid, fold, ref, tc, force=True, log=lambda m: None)
    assert np.array_equal(a["q"], original["q"])
    te = grid.row(fold["train"][1])
    m = copy.copy(grid.m)
    for field in ("open", "high", "low", "close", "volume_btc"):
        values = getattr(grid.m, field).copy()
        values[te:] *= 1.37
        setattr(m, field, values)
    grid.m = m
    b = T.fold_labels(outcfg, grid, p, tid, fold, ref, tc, force=True, log=lambda m: None)
    assert np.array_equal(a["q"], b["q"])
    assert a["manifest"]["key"] == b["manifest"]["key"] == original["manifest"]["key"]
