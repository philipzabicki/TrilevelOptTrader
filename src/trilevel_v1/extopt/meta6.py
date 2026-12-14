"""Meta-study v6: stage 1 searched by SQN directly (docs/meta6_plan.md, configs/meta6_v1.json).

Per trial (Oracle parameters f mode, f, h_min, tau, W; the v5 space):
  prepare   exact Oracle path over the data range without the holdout (shared v5 references, cached by (K, h);
            a missing path is solved in this child with the configured threads) -> soft labels of the trial;
  seed run  for each search seed, in its own process: the rounds feature selector (featgen.rounds6, v5 metric) on the
            meta-study calendar (inner folds = the 3 validation months) -> BASE+ -> the meta-study Student (GRU,
            dense checkpoints, CE patience stop) trained once per fold keeping every checkpoint -> hlsim replay of every
            (checkpoint, theta) pair on the fold's 2 ES weeks -> pair with the highest SQN among pairs with a close
            -> replay of that pair on the validation month -> SQN of the trades of the 3 validation months together;
  tell      trial value = mean SQN of the seeds; any inadmissible seed -> -1 (user 2026-12-14); labels refused -> -1.
Start: the top 5 of v5 by SQN (meta5_pnl_v2), then 20 Latin-hypercube points, then TPE (the v5 sampler).

Result-neutral overlap: the seeds of a trial run at the same time; startup trials (parameters known in advance) are
prepared and run ahead; a TPE trial is proposed only after every earlier trial is told (as v5). Each seed run is a
pure function of (Oracle parameters, seed): scheduling, threads and process count never change a value.

The v5 modules are not edited. In the seed-run process two v5 helpers are configured, not changed: the PnL engine's
environment loader returns the execution model of the meta5_pnl_v2 runs (configs/meta6_v1.json execution_model), and
the decision-time -> feature-row map is built from the meta-study grid directly (the same object meta5_pnl builds).

    python -m trilevel_v1.extopt.meta6 --plan | --status
    python -m trilevel_v1.extopt.meta6 --run --start --total N      (first start: user-approved budget)
    python -m trilevel_v1.extopt.meta6 --run [--total N]            (resume / grant more)
    python -m trilevel_v1.extopt.meta6 --final                      (top 5 x the extra seeds)
    python -m trilevel_v1.extopt.meta6 --check-v5 t70 --seed 38     (reproduce a stored meta5_pnl_v2 seed run)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import common as C, run as R, space as S

CONFIG = C.ROOT / os.environ.get("TRILEVEL_META6_CONFIG", "configs/meta6_v1.json")   # test runs: another file
MODULE = "trilevel_v1.extopt.meta6"
FEE = C.ROOT / "src" / "hlhist" / "fee_schedule_history.json"
VERSION = "meta6-1.0"


def own() -> dict:
    return C.jread(CONFIG)


def log(msg: str) -> None:
    C.log(msg)


# ------------------------------------------------------------------------------------------------ config
def config() -> dict:
    """The meta-study v5 config with the v6 run directory (exact references shared with v5)."""
    from . import meta5 as M
    o = own()
    cfg = M.config()
    cfg["protocol_version"] = o["protocol_version"]
    cfg["run"] = {k: v for k, v in o["run"].items() if not k.startswith("_")}
    return cfg


def oracle_hash() -> str:
    from ..students import v2common as V
    return V.code_hash(V.MOD_TEACHER)


def require_oracle_hash() -> None:
    h = oracle_hash()
    if h != own()["oracle_code_hash"]:
        raise RuntimeError(f"Oracle code hash {h} != {own()['oracle_code_hash']}: the fee schedule must be in the byte "
                           "form of the v5 references (run through the coordinator)")


@contextmanager
def fee_crlf():
    """Fee schedule in CRLF bytes while the study runs (the v5 references were keyed with them); LF afterwards."""
    raw = FEE.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    try:
        FEE.write_bytes(lf.replace(b"\n", b"\r\n"))
        require_oracle_hash()
        yield
    finally:
        FEE.write_bytes(lf)


def calendar(cfg: dict) -> dict:
    from . import meta5 as M
    return M.calendar(cfg)


def selector_settings() -> dict:
    o = own()["selector"]
    sel = dict(C.jread(C.ROOT / o["bakeoff_config"])["selectors_for_real_tests"][o["name"]])
    if sel.get("mode") != "rounds" or int(sel["top_k"]) != int(o["top_k"]):
        raise ValueError("selector settings differ from the agreed rounds selector")
    if float(sel["threshold_chosen"]) != float(o["threshold"]):
        raise ValueError("selector threshold differs from the agreed value")
    return {"mode": "rounds", "reference": sel.get("reference") or {}, "correction": sel.get("correction") or {},
            "top_k": int(o["top_k"]), "threshold": float(o["threshold"])}


def pnl_rules() -> dict:
    o = own()["objective"]
    pc = C.jread(C.ROOT / o["pnl_config"])
    return {"theta_grid": [float(v) for v in pc["theta_grid"]], "min_closes": int(pc["rules"]["min_closes"]),
            "measure": o["measure"], "inadmissible_value": float(o["inadmissible_value"])}


def execution_model() -> dict:
    return {k: v for k, v in own()["execution_model"].items() if not k.startswith("_") and k != "source"}


# execution model of the meta5_pnl_v2 runs (taker env before 7c08f67): used only by the reproduction check
CAL_V2 = {"exec_model": "cal", "exec_cal": "configs/rl_exec_table_hyb_v1.json", "exec_variant": "central",
          "exec_beyond_best": "replay_depth",
          "exec_simple": {"_comment": "not used in this study (spread + slippage baseline of the pilot)",
                          "half_spread_bps": 0.0467, "slip_bps": 1.0}}


def hlsim_files() -> dict:
    """The simulator build the seed runs import (prepended to PYTHONPATH) and the fill-curve table, by sha256."""
    d = C.ROOT / own()["execution"]["hlsim_pylib"] / "hlsim"
    out = {C.rel(f): C.sha_file(f) for f in sorted(d.glob("*.pyd"))}
    if not out:
        raise FileNotFoundError(f"{d}: hlsim build missing (rust/hlsim -> maturin build)")
    if execution_model().get("exec_model") == "curve":
        t = C.ROOT / "data" / "results" / "fillcurve" / "curve_table_v1.json"
        out[C.rel(t)] = C.sha_file(t)
    return out


# ------------------------------------------------------------------------------------------------ startup / plan
def seed_trials(cfg: dict) -> list[dict]:
    s = own()["startup"]["seed_trials"]
    m = C.jread(C.ROOT / s["measures"])
    rank = m["rank"][s["measure"]]
    names = sorted(rank, key=lambda n: rank[n])[:int(s["n"])]
    vals = {x["name"]: x["m"][s["measure"]]["value"] for x in m["trials"]}
    led = C.jread(C.ROOT / s["ledger"])
    by = {t["name"]: t for t in led["trials"]}
    out = []
    for n in names:
        p = S.from_record(by[n]["params"])
        S.validate(cfg, p)
        out.append({"origin": "seed", "source_study": s["study"], "source_trial": n,
                    "source_score": float(vals[n]), "params": S.record(p)})
    return out


def startup(cfg: dict) -> list[dict]:
    cands = seed_trials(cfg)
    lh = own()["startup"]["latin_hypercube"]
    lcfg = dict(cfg, seed=int(lh["seed"]), startup={"n": int(lh["n"])})
    pts = S.lhs_plan(lcfg)
    if not S.lhs_coverage(lcfg, pts)["ok"]:
        raise RuntimeError("incomplete Latin hypercube")
    seen = {S.teacher_id(S.from_record(c["params"])) for c in cands}
    for p in pts:
        S.validate(cfg, p)
        if S.teacher_id(p) in seen:
            raise ValueError("a Latin-hypercube point repeats a seed trial")
        seen.add(S.teacher_id(p))
        cands.append({"origin": "lhs", "params": S.record(p)})
    return cands


def code_files() -> list[Path]:
    src = C.ROOT / "src" / "trilevel_v1"
    return [Path(__file__), src / "featgen" / "rounds6.py", src / "extopt" / "meta5_pnl.py",
            src / "extopt" / "meta5_pnl_measures.py", src / "rl" / "data.py", src / "rl" / "env.py",
            src / "rl" / "cont_action.py", src / "rl" / "ppo_eval.py", src / "rl" / "hpo_data.py",
            src / "rl" / "ppo_data.py", src / "rl" / "ppo_n155.py"]


def plan(cfg: dict, saved_startup=None) -> dict:
    from . import meta5 as M
    o = own()
    base = M.plan(cfg, [])                       # v5 parts that define data, labels, selector metric and Student
    keep = ("calendar", "oracle_space", "oracle_terminal", "feature_order", "generations",
            "feature_budget_per_generator", "feature_sample", "generator_config_hash", "excluded_ma_kinds", "student",
            "student_checkpoints", "labels_refused_rule", "student_training", "seed", "equity0", "inputs")
    st = startup(cfg) if saved_startup is None else saved_startup
    code = dict(base["code"])
    code.pop("driver")
    code["meta5_driver"] = C.sha_file(Path(M.__file__))
    code.update(hlsim_files())
    code.update({C.rel(p): C.sha_file(p) for p in code_files()})
    rl_inputs = ["configs/rl_env_taker_tpsl_v1.json", "configs/rl_exec_table_hyb_v1.json",
                 "configs/rl_ppo_n155_study_v2.json", "configs/rl_t136_ppo_cont_v1.json"]
    return {"protocol_version": o["protocol_version"], "driver_version": VERSION,
            "objective": pnl_rules(), "seeds": o["seeds"], "startup": st, "startup_evaluations": len(st),
            "selector": selector_settings(), "execution_model": execution_model(), "final": o["final"],
            **({"sampler_amendments": o["sampler_amendments"]} if o.get("sampler_amendments") else {}),
            **({"tell_amendments": o["tell_amendments"]} if o.get("tell_amendments") else {}),
            **({"technical_amendments": o["technical_amendments"]} if o.get("technical_amendments") else {}),
            "oracle_code_hash": o["oracle_code_hash"], **{k: base[k] for k in keep},
            "v6_inputs": {p: C.sha_file(C.ROOT / p) for p in
                          [C.rel(CONFIG), own()["selector"]["bakeoff_config"], o["objective"]["pnl_config"],
                           o["startup"]["seed_trials"]["measures"], *rl_inputs]},
            "code": code}


def require_plan(cfg: dict, start: bool = False) -> dict:
    path = C.run_dir(cfg) / "plan.json"
    old = C.jread(path)
    if old is None:
        if not start:
            raise RuntimeError("use --start to authorise the new study")
        old = plan(cfg)
        C.jwrite(old, path)
        return old
    if old != plan(cfg, old["startup"]):
        raise RuntimeError("the current code or config differs from the saved study plan")
    return old


def initial_ledger(spec: dict) -> dict:
    trials = []
    for n, c in enumerate(spec["startup"]):
        extra = {k: c[k] for k in ("source_study", "source_trial", "source_score") if k in c}
        trials.append(R.new_trial(n, S.from_record(c["params"]), c["origin"], extra or None))
    return {"protocol_version": spec["protocol_version"], "objective": "mean SQN of the search seeds",
            "plan_key": C.sha_obj(spec), "trials": trials, "budget": {"grants": []}}


# ------------------------------------------------------------------------------------------------ paths
def trial_dir(cfg: dict, tid: str) -> Path:
    return C.trial_dir(cfg, tid)


def seed_dir(cfg: dict, tid: str, seed: int) -> Path:
    return C.run_dir(cfg) / "runs" / tid / f"s{int(seed)}"


def prepared(cfg: dict, tid: str) -> dict | None:
    return C.jread(trial_dir(cfg, tid) / "prepared.json")


def seed_result(cfg: dict, tid: str, seed: int) -> dict | None:
    r = C.jread(seed_dir(cfg, tid, seed) / "result.json")
    return r if r and r.get("complete") else None


def trial_value(results: list[dict], rules: dict) -> tuple[float, bool]:
    """Mean SQN of the seeds; any inadmissible seed -> the inadmissible value (user 2026-12-14)."""
    if any(not r["admissible"] for r in results):
        return float(rules["inadmissible_value"]), False
    return float(np.mean([r["value"] for r in results])), True


# ------------------------------------------------------------------------------------------------ prepare (child)
def prepare(name: str) -> None:
    """Exact Oracle path (solved here when missing) and the soft labels of one trial."""
    from . import market5, meta5 as M, teacher as T
    require_oracle_hash()
    cfg = config()
    cfg["execution"]["solver_threads"] = int(own()["execution"]["oracle_threads"])
    tr = next(t for t in R.load_ledger(cfg)["trials"] if t["name"] == name)
    tid = tr["teacher_id"]
    with C.file_lock(trial_dir(cfg, tid) / "prepare.lock", wait=True):
        if prepared(cfg, tid):
            return
        p = S.from_record(tr["params"])
        grid = market5.Grid()
        t0 = time.perf_counter()
        cached = M.oracle_reference(cfg, grid, p, compute=False) is not None
        rt = M.oracle_reference(cfg, grid, p)
        t_or = time.perf_counter() - t0
        cal = calendar(cfg)
        period = {"fold": M.SLOT, "train": [grid.history_ns, grid.holdout_ns], "train_utc": cal["oracle_utc"],
                  "valid_utc": []}
        t1 = time.perf_counter()
        rec = {"teacher_id": tid, "params": tr["params"], "oracle_cached": cached, "oracle_s": round(t_or, 1),
               "oracle": {"K": rt.get("K"), "n_trades": rt.get("n_trades"), "status": rt.get("status"),
                          "source_sha256": rt["source_sha256"]}}
        try:
            lab = T.fold_labels(cfg, grid, p, tid, period, rt, C.jread(M.TARGET_CONFIG))
            rec.update(labels_key=lab["manifest"]["key"], rows=int(lab["q"].shape[0]), labels_refused=None)
        except RuntimeError as e:
            if ": labels refused (" not in str(e):
                raise
            rec.update(labels_key=None, rows=None, labels_refused=str(e))
        rec.update(labels_s=round(time.perf_counter() - t1, 1), t=C.now())
        C.jwrite(rec, trial_dir(cfg, tid) / "prepared.json")
    log(f"{name}: prepared (Oracle {'cached' if cached else f'solved {t_or:.0f} s'}"
        + (f", labels refused" if rec["labels_refused"] else "") + ")")


# ------------------------------------------------------------------------------------------------ selection
class SelectionContext:
    """featgen.rounds6 context on the meta-study calendar: the selection uses the labelled range [0, L) (rows before
    the holdout), inner folds validating the 3 months before the holdout (the edges of meta5.build_inputs)."""

    def __init__(self, cfg, grid, data, tid, q, labels_key, workers, gc, log=print):
        from ..featgen import select5
        from . import meta5 as M
        self.cfg, self.grid, self.data, self.tid, self.q, self.labels_key = cfg, grid, data, tid, q, labels_key
        self.warm, self.L = int(grid.warm), int(q.shape[0])
        cal = calendar(cfg)
        self.edges = [self.warm, *(grid.row(M.ns(f["valid_utc"][0])) for f in cal["folds"]), self.L]
        if self.edges[-2] >= self.L:
            raise RuntimeError("the last validation month must lie inside the labelled range")
        self.end_ns = int(grid.holdout_ns)
        self.workers, self.gc, self.log = int(workers), gc, log
        self.order = select5.load_config()["flow"]["order"]
        self.budget = dict(cfg["features"]["budget_per_study"])
        self._dev = None

    def selection_dev(self):
        if self._dev is None:
            self._dev = self.data.prefix(self.L, self.end_ns)
        return self._dev

    def teacher(self, dev, sample_seed: int):
        from . import features as F
        cfg = copy.deepcopy(self.cfg)
        cfg["features"]["inner_cv"] = dict(cfg["features"]["inner_cv"],
                                           sample=dict(cfg["features"]["inner_cv"]["sample"], seed=int(sample_seed)))
        return F.fold_teacher(cfg, dev, self.tid, 0, self.q, self.warm, self.labels_key, edges=self.edges)

    def v5(self, sel: dict, seed: int) -> dict:
        from ..featgen import selbake
        from . import features as F
        c5 = selbake.v5_cfg(F.v5_config(self.cfg), sel.get("reference"), sel.get("correction"))
        c5["score"] = dict(c5["score"], base_seed=int(seed))
        c5["flow"] = dict(c5["flow"], optimizer=dict(c5["flow"]["optimizer"], base_seed=int(seed)))
        return c5


def base_plus(ctx: SelectionContext, accepted: list[dict]) -> tuple[np.ndarray, list[str]]:
    """BASE25 + the accepted configurations' columns on the selection rows (generated in memory, as in the
    selection: causal generators on the input known at the holdout start)."""
    from ..featgen import gen3
    dev = ctx.selection_dev()
    parts, names = [np.asarray(dev.base_x, np.float64)], list(dev.base_names)
    for a in accepted:
        Z = np.ascontiguousarray(gen3.make(a["family"], a["params"]).run(dev.cols), dtype=np.float64)
        cols = gen3.column_names(a["family"], a["params"])
        if list(cols) != list(a["columns"]) or Z.shape != (dev.n, len(cols)):
            raise RuntimeError("generated columns differ from the selection record")
        parts.append(Z)
        names += list(cols)
    return np.ascontiguousarray(np.column_stack(parts)), names


# ------------------------------------------------------------------------------------------------ Student
def train_fold_all(cfg, grid, data, X, names, q, fold, seed: int, device) -> dict:
    """meta5.train_fold with the training seed given, keeping the scores of every checkpoint on [ES start, validation
    end) (the training loop of meta5_pnl.retrain_fold, without the comparison with a stored run)."""
    import torch
    from ..students.market_only import prep
    from ..students.market_only.es import Stepper, make_optimizer, run_pass, run_validation, _sync
    from ..students.market_only.predict import predict_scores
    from ..students.market_only.train import SOFT, TrainData, build
    from . import meta5 as M, student as ST
    from .next_student import training_rows
    rule = M.checkpoint_rule(cfg)
    recipe, tcfg = ST.recipe_of(cfg), C.expanding_config(cfg)["training"]
    L, Lw, seed, B = int(q.shape[0]), int(recipe["L"]), int(seed), int(tcfg["batch"])
    e0, v0, v1 = grid.row(M.ns(fold["es_utc"][0])), grid.row(M.ns(fold["valid_utc"][0])), \
        grid.row(M.ns(fold["valid_utc"][1]))
    rows = training_rows(grid, data, e0, Lw)
    pp = prep.fit(X[:e0], rows)
    scaler_sha = prep.to_json(pp, names)["sha"]
    cuda = str(device).startswith("cuda")
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    d = TrainData(prep.apply(X[:v1], pp), rows, q[rows], device, target_kind=SOFT)
    es_rows = M._score_rows(grid, data, e0, v0, L)
    spe = math.ceil(d.n / B)
    total = rule["max_epochs"] * spe
    warm = math.ceil(float(tcfg.get("warmup_share", 0.05)) * total)
    model = build(recipe, d.n_feat, seed, device)
    mode = tcfg["step_mode"] if (cuda or tcfg["step_mode"] != "device_fused") else "sync_foreach"
    st = Stepper(model, d, Lw, tcfg, mode, total, warm, int(tcfg.get("microbatch_start", B)),
                 opt=make_optimizer(model, tcfg["optimizer"], mode, cuda), log=lambda *a, **k: None)
    model.train(True)
    hist, ckpts, best, bad, step, perm_t, stop = [], [], None, 0, 0, None, "max_epochs"
    for e, at, label in M.checkpoint_steps(rule, spe):
        while step < at:
            ep = step // spe + 1
            if perm_t is None or perm_t[0] != ep:
                perm_t = (ep, torch.as_tensor(np.random.default_rng([seed, ep]).permutation(d.n), device=device))
            off = step - (ep - 1) * spe
            n = min(at, ep * spe) - step
            step += run_pass(st, perm_t[1][off * B:], step, ep, [], n_steps=n)["steps"]
        _sync(cuda)
        s = run_validation(model, lambda m: predict_scores(m, d.X, es_rows), cuda)
        ce = float(M._soft_ce(s, q[es_rows]).mean())
        if not math.isfinite(ce):
            raise FloatingPointError(f"early-stopping CE at checkpoint {label} is not finite")
        sc = run_validation(model, lambda m: np.concatenate([predict_scores(m, d.X, np.arange(e0 - 2, v0)),
                                                             predict_scores(m, d.X, np.arange(v0, min(v1, L)))]),
                            cuda)
        model.train(True)
        improved = best is None or ce < best
        hist.append({"checkpoint": label, "epoch": e, "step": step, "early_stopping_ce": ce, "improved": improved})
        ckpts.append({"checkpoint": label, "step": step, "scores": np.asarray(sc, np.float32)})
        if improved:
            best, bad = ce, 0
        else:
            bad += 1
            if bad >= rule["patience_checkpoints"]:
                stop = "patience"
                break
    # rows0 = e0 - 2: with the 200 ms observation delay the first decision (00:00) sees the minute closing at 23:59
    return {"e0": e0, "v0": v0, "v1": v1, "rows0": e0 - 2, "checkpoints": ckpts, "history": hist, "stop": stop,
            "steps_per_epoch": spe, "scaler_sha": scaler_sha, "n_training_rows": int(len(rows))}


# ------------------------------------------------------------------------------------------------ PnL / SQN
def pnl_engine(over: dict | None = None):
    """Configure the meta5_pnl engine in this process: environment = the PPO taker env with the execution model of
    the meta5_pnl_v2 runs; decision time -> feature row from the meta-study grid. Returns the meta5_pnl module."""
    from . import market5, meta5_pnl as MP         # first: it fixes the PPO study config of ppo_n155
    from ..rl import env as E, ppo_n155 as B
    if Path(B.CFG).as_posix() != "configs/rl_ppo_n155_study_v2.json":
        raise RuntimeError(f"PPO config {B.CFG}: expected the study v2 config of meta5_pnl_v2")
    over = execution_model() if over is None else over
    exec_keys = ("exec_model", "exec_cal", "exec_variant", "exec_beyond_best", "exec_simple", "exec_curve",
                 "_exec_comment")
    if getattr(E.load_config, "_meta6", False) is False:
        orig = E.load_config

        def load_config(path, exec_variant=None):
            if Path(path).name != "rl_env_taker_tpsl_v1.json":
                return orig(path, exec_variant)
            cfg = json.loads(Path(path).read_text(encoding="utf-8"))
            env = {k: v for k, v in cfg["env"].items() if k not in exec_keys}
            env.update(copy.deepcopy(over))
            cfg["env"] = env
            if exec_variant is not None:
                cfg["env"]["exec_variant"] = exec_variant
            missing = [k for k, v in cfg["env"].items() if v is None]
            if missing:
                raise ValueError(f"config {path}: undecided keys (null): {missing}")
            cfg["env"] = E.resolve_exec(cfg["env"])
            return cfg
        load_config._meta6 = True
        E.load_config = load_config
    if MP._ROWS is None:
        g = market5.Grid()
        MP._ROWS = B.Rows(np.asarray(g.t_ns, np.int64) + 60 * 10**9)
    return MP


def choose_pair(es_closes, es_trades: np.ndarray, pairs: np.ndarray, min_closes: int):
    """The pair with the highest SQN on the ES weeks among pairs with >= min_closes closes and a finite SQN; ties ->
    earlier checkpoint, then smaller theta (meta5_pnl_measures.evaluate, measure trade_t)."""
    from . import meta5_pnl_measures as PM
    best, bkey = None, None
    for i in range(len(pairs)):
        if es_closes[i] < min_closes:
            continue
        v = PM.m_trade_t(PM.trades_of_pair(es_trades, i))
        if not np.isfinite(v):
            continue
        key = (v, -pairs[i][0], -pairs[i][1])
        if bkey is None or key > bkey:
            best, bkey = i, key
    return (None, None) if best is None else (best, float(bkey[0]))


def pooled_sqn(trade_lists: list[np.ndarray]) -> float | None:
    from . import meta5_pnl_measures as PM
    v = PM.m_trade_t(np.concatenate(trade_lists)) if trade_lists else float("nan")
    return float(v) if np.isfinite(v) else None


def score_fold(MP, st: dict, fold_k: int, rules: dict, threads: int) -> dict:
    """ES replay of every (checkpoint, theta) pair, choice by SQN, validation replay of the chosen pair."""
    from ..rl import ppo_n155 as B
    thetas = rules["theta_grid"]
    fold_b = next(x for x in B.folds() if x["id"] == fold_k)
    ev = {kk: B.segment(v) for kk, v in B.eval_periods(fold_b).items()}
    P = [MP.probs(c["scores"]) for c in st["checkpoints"]]
    pairs = np.array([[i, th] for i in range(len(P)) for th in thetas], np.float64)
    t0 = time.perf_counter()
    es, _, es_tr = MP.replay_many(ev["es"], P, st["rows0"], thetas, threads=threads, want_series=True)
    t_es = time.perf_counter() - t0
    es_closes = np.array([x["closes"] for x in es])
    ci, sqn_es = choose_pair(es_closes, es_tr, pairs, rules["min_closes"])
    rec = {"fold": fold_k, "segments": {k: [v["start"], v["end"]] for k, v in ev.items()},
           "checkpoints": [c["checkpoint"] for c in st["checkpoints"]], "history": st["history"], "stop": st["stop"],
           "scaler_sha": st["scaler_sha"], "n_pairs": int(len(pairs)), "es_replay_s": round(t_es, 1),
           "es_pairs_with_close": int((es_closes >= rules["min_closes"]).sum())}
    arrays = {"pairs": pairs, "es_trades": es_tr, "es_closes": es_closes,
              "es_pnl": np.array([x["pnl_usd"] for x in es]), "es_fees": np.array([x["fees_usd"] for x in es])}
    if ci is None:
        rec.update(chosen=None, admissible=False, reason="no (checkpoint, theta) with a close and an SQN on ES")
        return {"rec": rec, "arrays": arrays, "val_trades": None}
    i, j = divmod(ci, len(thetas))
    t1 = time.perf_counter()
    va, _, va_tr = MP.replay_many(ev["val"], [P[i]], st["rows0"], [thetas[j]], threads=threads, want_series=True)
    va = va[0]
    vt = va_tr[va_tr[:, 0] == 0, 4] if len(va_tr) else np.zeros(0)
    ok = va["closes"] >= rules["min_closes"]
    rec.update(chosen={"pair": int(ci), "checkpoint": st["checkpoints"][i]["checkpoint"], "ci": int(i),
                       "theta": float(thetas[j]), "es_sqn": sqn_es, "es_pnl_usd": float(es[ci]["pnl_usd"]),
                       "es_closes": int(es[ci]["closes"])},
               val={k: va[k] for k in ("pnl_usd", "closes", "fees_usd", "funding_usd", "equity_end") if k in va},
               val_trades=int(len(vt)), val_replay_s=round(time.perf_counter() - t1, 1), admissible=bool(ok),
               reason=None if ok else "no close in the validation month")
    arrays["val_trades"] = va_tr
    return {"rec": rec, "arrays": arrays, "val_trades": vt}


# ------------------------------------------------------------------------------------------------ seed run (child)
def seed_run(name: str, seed: int, device: str = "cuda") -> dict:
    import torch
    from hlhist.array_cache import write_npz
    from ..featgen import rounds6
    from . import market5, meta5 as M, teacher as T
    require_oracle_hash()
    C.high_qos()
    cfg = config()
    o = own()
    tr = next(t for t in R.load_ledger(cfg)["trials"] if t["name"] == name)
    tid = tr["teacher_id"]
    d = seed_dir(cfg, tid, seed)
    old = seed_result(cfg, tid, seed)
    if old:
        return old
    d.mkdir(parents=True, exist_ok=True)
    pr = prepared(cfg, tid)
    if not pr or pr.get("labels_refused"):
        raise RuntimeError(f"{name}: not prepared or labels refused")
    t_all = time.perf_counter()
    grid, data, gc = market5.Grid(), M.ExtDev5(cfg), M.generator_config(cfg)
    lab = T.load_labels(cfg, tid, M.SLOT)
    if lab is None or lab["manifest"]["key"] != pr["labels_key"]:
        raise RuntimeError(f"{name}: labels differ from the prepared record")
    q = lab["q"]
    ex = o["execution"]
    ctx = SelectionContext(cfg, grid, data, tid, q, lab["manifest"]["key"], int(ex["selector_workers"]), gc,
                           log=lambda *a: print(*a, flush=True))
    sel = selector_settings()
    sd = d / "selection"
    rec = C.jread(sd / "rounds.json")
    t0 = time.perf_counter()
    if not (rec and rec.get("complete")):
        if sd.exists():                                   # rounds6 does not resume: keep the partial run aside
            sd.rename(d / f"selection.partial-{time.strftime('%Y%m%dT%H%M%S')}")
        rec = rounds6.run_rounds(ctx, sel, int(seed), sd)
    t_sel = time.perf_counter() - t0
    X, names = base_plus(ctx, rec["accepted"])
    MP = pnl_engine()
    rules = pnl_rules()
    folds, vts = [], []
    timing = {"selection_s": round(t_sel, 1), "train_s": 0.0, "replay_s": 0.0}
    for f in calendar(cfg)["folds"]:
        k = int(f["fold"])
        t1 = time.perf_counter()
        st = train_fold_all(cfg, grid, data, X, names, q, f, int(seed), torch.device(device))
        t_tr = time.perf_counter() - t1
        t2 = time.perf_counter()
        sf = score_fold(MP, st, k, rules, int(ex["replay_threads"]))
        timing["train_s"] += round(t_tr, 1)
        timing["replay_s"] += round(time.perf_counter() - t2, 1)
        if not write_npz(d / f"fold{k}.npz", sf["arrays"]):
            raise RuntimeError("disk full: the fold arrays are a result, not a cache")
        sf["rec"]["train_s"] = round(t_tr, 1)
        folds.append(sf["rec"])
        c = sf["rec"]["chosen"]
        log(f"{name} s{seed} fold {k}: " + ("no admissible pair on ES" if c is None else
            f"{c['checkpoint']} theta {c['theta']} (ES SQN {c['es_sqn']:+.2f}) -> val {sf['rec']['val']['pnl_usd']:+.1f}"
            f" USDC, {sf['rec']['val_trades']} trades") + f" | train {t_tr:.0f} s")
        if not sf["rec"]["admissible"]:
            break
        vts.append(sf["val_trades"])
    adm = len(folds) == len(calendar(cfg)["folds"]) and all(x["admissible"] for x in folds)
    value = pooled_sqn(vts) if adm else None
    adm = adm and value is not None
    res = {"name": name, "teacher_id": tid, "seed": int(seed), "params": tr["params"], "value": value,
           "admissible": adm, "folds": folds, "selection": {"accepted": len(rec["accepted"]),
                                                            "columns": len(names), "rounds": len(rec["rounds"]),
                                                            "stop": rec.get("stop"), "timing": rec.get("timing")},
           "timing": {**timing, "total_s": round(time.perf_counter() - t_all, 1)}, "driver": VERSION,
           "complete": True, "t": C.now()}
    C.jwrite(res, d / "result.json")
    log(f"{name} s{seed}: SQN {value if value is None else round(value, 4)} (admissible {adm}) | "
        f"selection {t_sel:.0f} s, {len(rec['accepted'])} configurations")
    return res


# ------------------------------------------------------------------------------------------------ coordinator
def child_env(kind: str) -> dict:
    ex = own()["execution"]
    nt = str(ex["oracle_threads"] if kind == "prepare" else ex["numba_threads_seed_run"])
    env = dict(os.environ)
    env.update(PYTHONPATH=os.pathsep.join([str(C.ROOT / ex["hlsim_pylib"]), "src"]), PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", NUMBA_NUM_THREADS=nt,
               OMP_NUM_THREADS=nt, POLARS_MAX_THREADS=nt, OPENBLAS_NUM_THREADS="1",
               TRILEVEL_RL_DATA=str(C.ROOT / ex["rl_data"]))
    return env


class Lanes:
    """Child processes: one prepare (Oracle path + labels) at a time, up to `seed_runs` seed runs."""

    def __init__(self, cfg: dict):
        self.cfg, self.ex = cfg, own()["execution"]
        self.prep = None
        self.runs: dict = {}
        self.logs = C.run_dir(cfg) / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)

    def _start(self, kind: str, args: list[str], tag: str):
        py = C.ROOT / self.ex["python_cpu" if kind == "prepare" else "python_seed_run"]
        fh = open(self.logs / f"{tag}.log", "a", encoding="utf-8")
        p = subprocess.Popen([str(py), "-m", MODULE, *args], cwd=C.ROOT, env=child_env(kind), stdout=fh,
                             stderr=subprocess.STDOUT)
        return p, fh

    def poll(self) -> None:
        fin = []
        if self.prep is not None and self.prep[1].poll() is not None:
            fin.append((f"prepare {self.prep[0]}", self.prep[1], self.prep[2]))
            self.prep = None
        for key, (p, fh) in list(self.runs.items()):
            if p.poll() is not None:
                fin.append((f"seed run {key[0]} s{key[1]}", p, fh))
                del self.runs[key]
        for what, p, fh in fin:
            fh.close()
            if p.returncode != 0:
                raise RuntimeError(f"{what} ended with exit code {p.returncode} (log in {self.logs})")

    def busy(self) -> bool:
        return self.prep is not None or bool(self.runs)

    def prepare(self, name: str, tid: str) -> bool:
        if self.prep is not None:
            return False
        p, fh = self._start("prepare", ["--prepare", name], f"{name}_prepare")
        self.prep = (name, p, fh)
        log(f"{name}: Oracle path / labels in a child process")
        return True

    def seed(self, name: str, tid: str, seed: int) -> bool:
        key = (tid, int(seed))
        if key in self.runs:
            return True
        if len(self.runs) >= int(self.ex["seed_runs"]):
            return False
        p, fh = self._start("seed", ["--seed-run", name, "--seed", str(seed)], f"{name}_s{seed}")
        self.runs[key] = (p, fh)
        log(f"{name}: seed run {seed} started")
        return True

    def stop(self) -> None:
        for x in ([self.prep[1:]] if self.prep else []) + list(self.runs.values()):
            if x[0].poll() is None:
                x[0].terminate()
            x[1].close()


def tell_ready(cfg: dict, led: dict, rules: dict, seeds: list[int]) -> bool:
    changed = False
    for t in led["trials"]:
        if t["state"] == R.COMPLETE:
            continue
        pr = prepared(cfg, t["teacher_id"])
        if pr is None:
            continue
        if pr.get("labels_refused"):
            t.update(state=R.COMPLETE, Y=float(rules["inadmissible_value"]), X=None, told_at=C.now(),
                     labels_refused=pr["labels_refused"], seeds=None)
            log(f"{t['name']}: labels refused -> {t['Y']}")
            changed = True
            continue
        rs = [seed_result(cfg, t["teacher_id"], s) for s in seeds]
        if any(r is None for r in rs):
            continue
        y, adm = trial_value(rs, rules)
        t.update(state=R.COMPLETE, Y=y, X=None, told_at=C.now(), admissible=adm,
                 seeds={str(r["seed"]): r["value"] for r in rs})
        p = t["params"]
        log(f"{t['name']} ({t['origin']}): value {y:+.4f} | seeds " + ", ".join(
            f"s{r['seed']} {'-' if r['value'] is None else format(r['value'], '+.3f')}" for r in rs)
            + f" | f {p.get('f')} h_min {p['h_min']} tau {p['tau']:.3g} W {p['W']}")
        changed = True
    return changed


def sampler_amendment(number: int) -> dict | None:
    """The sampler amendment in force for proposal `number` (configs/meta6_v1.json sampler_amendments), or None for
    the plan's sampler (Optuna TPE defaults, as v5)."""
    am = [a for a in own().get("sampler_amendments", []) if int(number) >= int(a["from_trial"])]
    return max(am, key=lambda a: int(a["from_trial"])) if am else None


@contextmanager
def tpe_sampler(number: int):
    """Proposal `number` with the sampler in force for it: before an amendment space.make_sampler unchanged; from
    the amendment on the same seed (space.sampler_seed) with the amended TPE options."""
    a = sampler_amendment(number)
    if a is None:
        yield None
        return
    orig = S.make_sampler

    def make(cfg_, n):
        import warnings
        import optuna
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return optuna.samplers.TPESampler(seed=S.sampler_seed(cfg_, n),
                                              n_startup_trials=int(cfg_["sampler"]["n_startup_trials"]),
                                              multivariate=bool(a["multivariate"]), group=bool(a["group"]))
    S.make_sampler = make
    try:
        yield a
    finally:
        S.make_sampler = orig


def tell_amendment(number: int) -> dict | None:
    """The rule in force for how proposal `number` tells inadmissible trials to TPE (configs/meta6_v1.json
    tell_amendments), or None: the stored value (inadmissible_value -1) as before."""
    am = [a for a in own().get("tell_amendments", []) if int(number) >= int(a["from_trial"])]
    return max(am, key=lambda a: int(a["from_trial"])) if am else None


def inadmissible(t: dict) -> bool:
    return t.get("admissible") is False or bool(t.get("labels_refused"))


def tpe_history(trials: list[dict], number: int) -> list[dict]:
    """What proposal `number` tells TPE: student_objective.history of the told trials; from a tell amendment
    ("worst_admissible_minus") every inadmissible trial is told as the worst admissible value among these told trials
    minus the margin, recomputed at each proposal. Stored values stay as they are."""
    from . import student_objective as SO
    told = [t for t in trials if t["state"] == R.COMPLETE]
    h = SO.history({"trials": told})
    a = tell_amendment(number)
    if a is None:
        return h
    if a["rule"] != "worst_admissible_minus":
        raise ValueError(f"unknown tell rule {a['rule']}")
    adm = [SO.objective_value(t) for t in told if not inadmissible(t)]
    if not adm:
        raise ValueError("no admissible trial to anchor the inadmissible value")
    worst = min(adm) - float(a["margin"])
    return [dict(item, Y=worst) if inadmissible(t) else item for t, item in zip(told, h)]


def replay_proposal(cfg: dict, trials: list[dict], number: int) -> dict:
    """Proposal `number` recomputed from the trials before it (all told at that time), as a parameter record."""
    from . import student_objective as SO
    before = trials[:number]
    if any(t["state"] != R.COMPLETE for t in before):
        raise ValueError("a proposal is made only after every earlier trial is told")
    with tpe_sampler(number):
        p = SO.propose(cfg, tpe_history(before, number), number, exclude={t["teacher_id"] for t in before})
    return S.record(p)


def check_proposals(cfg: dict, led: dict) -> dict:
    """Every stored TPE proposal is reproduced by the current code (with the sampler in force for it)."""
    out = {}
    for t in led["trials"]:
        if t["origin"] == "tpe":
            out[t["name"]] = replay_proposal(cfg, led["trials"], t["number"]) == t["params"]
    return {"trials": out, "all_equal": all(out.values())}


def propose(cfg: dict, led: dict) -> None:
    from . import student_objective as SO
    used = {t["teacher_id"] for t in led["trials"]}
    n = len(led["trials"])
    ta = tell_amendment(n)
    with tpe_sampler(n) as am:
        if ta is None:
            t = SO.next_trial(cfg, led, exclude=used)
        else:                                       # student_objective.next_trial with the amended told values
            import optuna
            p = SO.propose(cfg, tpe_history(led["trials"], n), n, exclude=used)
            info = {"objective": SO.OBJECTIVE, "optuna": optuna.__version__, "sampler_seed": S.sampler_seed(cfg, n),
                    "n_told": n}
            if "objective_policy" in led:
                info["objective_policy"] = led["objective_policy"]
            t = R.new_trial(n, p, "tpe", {"sampler": info})
    t["sampler"]["objective"] = led["objective"]
    if am is not None:
        t["sampler"]["amendment"] = {k: am[k] for k in ("from_trial", "multivariate", "group")}
    if ta is not None:
        adm = [SO.objective_value(x) for x in led["trials"] if x["state"] == R.COMPLETE and not inadmissible(x)]
        t["sampler"]["tell_amendment"] = {"from_trial": ta["from_trial"], "rule": ta["rule"], "margin": ta["margin"],
                                          "inadmissible_told_as": min(adm) - float(ta["margin"])}
    led["trials"].append(t)
    R.save_ledger(cfg, led)
    log(f"{t['name']}: TPE proposal {t['params']}")


def keep_awake() -> None:
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def run(start: bool = False, total: int | None = None) -> None:
    C.high_qos()
    keep_awake()
    cfg = config()
    rules = pnl_rules()
    seeds = [int(s) for s in own()["seeds"]["search"]]
    with C.coordinator_lock(cfg), fee_crlf():
        spec = require_plan(cfg, start)
        led = R.load_ledger(cfg)
        if led is None:
            led = initial_ledger(spec)
            R.save_ledger(cfg, led)
        if led["plan_key"] != C.sha_obj(spec):
            raise RuntimeError("ledger belongs to another plan")
        if total is not None:
            if total < R.authorised(led):
                raise ValueError("the total cannot shrink")
            if total > R.authorised(led):
                led["budget"]["grants"].append({"n": total - R.authorised(led), "reason": "user grant", "t": C.now()})
                R.save_ledger(cfg, led)
        if R.authorised(led) == 0:
            raise RuntimeError("no approved budget: start with --total N (the user approves N)")
        lanes = Lanes(cfg)
        try:
            while True:
                lanes.poll()
                if tell_ready(cfg, led, rules, seeds):
                    R.save_ledger(cfg, led)
                    publish(cfg, led)
                n_done, n_auth = R.n_evaluated(led), R.authorised(led)
                if n_done >= n_auth and not lanes.busy():
                    break
                if all(t["state"] == R.COMPLETE for t in led["trials"]) and len(led["trials"]) < n_auth:
                    propose(cfg, led)
                for t in led["trials"]:
                    if t["state"] == R.COMPLETE or t["number"] >= n_auth:
                        continue
                    pr = prepared(cfg, t["teacher_id"])
                    if pr is None:
                        lanes.prepare(t["name"], t["teacher_id"])
                        continue
                    if pr.get("labels_refused"):
                        continue
                    for s in seeds:
                        if seed_result(cfg, t["teacher_id"], s) is None:
                            if lanes.seed(t["name"], t["teacher_id"], s) and t["state"] == R.PENDING:
                                t["state"] = R.RUNNING
                                R.save_ledger(cfg, led)
                time.sleep(3)
        finally:
            lanes.stop()
        publish(cfg, led)
        log(f"{R.n_evaluated(led)}/{R.authorised(led)} trials complete")


def amend() -> dict:
    """Record a sampler amendment of configs/meta6_v1.json in the saved plan (coordinator stopped). Allowed changes:
    the new amendment entry (from the next proposal on), the config file hash and this driver's hash. Stored trials,
    their proposals and values stay; every stored TPE proposal must replay with the amended code."""
    cfg = config()
    with C.coordinator_lock(cfg), fee_crlf():          # the saved plan was keyed inside fee_crlf
        path = C.run_dir(cfg) / "plan.json"
        old = C.jread(path)
        led = R.load_ledger(cfg)
        if old is None or led is None or led["plan_key"] != C.sha_obj(old):
            raise RuntimeError("no saved plan / ledger of this run")
        new = plan(cfg, old["startup"])
        diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        if not set(diff) <= {"code", "v6_inputs", "sampler_amendments", "tell_amendments", "technical_amendments"}:
            raise RuntimeError(f"the amendment would change more than the sampler: {diff}")
        me, cf = C.rel(Path(__file__)), C.rel(CONFIG)
        if [k for k in set(old["code"]) | set(new["code"]) if old["code"].get(k) != new["code"].get(k)] not in ([], [me]):
            raise RuntimeError("code other than the driver changed")
        if [k for k in set(old["v6_inputs"]) | set(new["v6_inputs"])
                if old["v6_inputs"].get(k) != new["v6_inputs"].get(k)] not in ([], [cf]):
            raise RuntimeError("inputs other than the v6 config changed")
        added = []
        for key in ("sampler_amendments", "tell_amendments", "technical_amendments"):
            oa, na = old.get(key, []), new.get(key, [])
            if na[:len(oa)] != oa:
                raise RuntimeError(f"stored {key} changed")
            added += [(key, a) for a in na[len(oa):]]
        if len(added) != 1:
            raise RuntimeError("exactly one new amendment must be appended")
        kind, a = added[0]
        na = [a]
        if kind == "technical_amendments":
            # execution settings that never change a value (worker counts): the seed runs read them when they start,
            # so they apply from the first trial whose seed runs have not started (state PENDING)
            if set(a["execution"]) - {"selector_workers", "numba_threads_seed_run", "replay_threads"}:
                raise RuntimeError(f"not a technical setting: {sorted(a['execution'])}")
            if {k: own()["execution"][k] for k in a["execution"]} != a["execution"]:
                raise RuntimeError("the config execution block differs from the technical amendment")
            pend = [t["number"] for t in led["trials"] if t["state"] == R.PENDING]
            first = min(pend) if pend else len(led["trials"])
            if any(t["state"] != R.COMPLETE for t in led["trials"][:first]) and pend:
                raise RuntimeError("a trial before the first pending one is still running")
            if int(a["from_trial"]) != first:
                raise RuntimeError(f"the technical amendment must start at t{first:02d}")
        elif int(na[-1]["from_trial"]) != len(led["trials"]):
            raise RuntimeError(f"the amendment must start at the next proposal t{len(led['trials']):02d}")
        chk = check_proposals(cfg, led)
        if not chk["all_equal"]:
            raise RuntimeError(f"stored TPE proposals do not replay: {chk}")
        rec = {"t": C.now(), "amendment": na[-1], "old_plan_key": led["plan_key"], "new_plan_key": C.sha_obj(new),
               "changed": diff, "trials_at_amendment": len(led["trials"]), "proposal_replay": chk}
        ap = C.run_dir(cfg) / "plan_amendments.json"
        C.jwrite((C.jread(ap) or []) + [rec], ap)
        C.jwrite(old, C.run_dir(cfg) / f"plan_before_amendment{len(C.jread(ap))}.json")
        C.jwrite(new, path)
        led.setdefault("plan_key_history", []).append({"plan_key": led["plan_key"], "until": C.now()})
        led["plan_key"] = C.sha_obj(new)
        R.save_ledger(cfg, led)
    return rec


def ranked(led: dict) -> list[dict]:
    return sorted([t for t in led["trials"] if t["state"] == R.COMPLETE], key=lambda t: (-t["Y"], t["number"]))


def publish(cfg: dict, led: dict) -> None:
    best = ranked(led)
    C.jwrite({"meta_study": own()["protocol_version"], "objective": led["objective"],
              "selected": best[0]["name"] if best else None, "n_complete": len(best),
              "trials": [{k: t.get(k) for k in ("name", "origin", "teacher_id", "params", "state", "Y", "seeds",
                                                "admissible", "labels_refused", "source_trial", "source_score")}
                         for t in led["trials"]]}, C.run_dir(cfg) / "configurations.json")


def final() -> None:
    """Top N by search value: the extra seeds; final value = mean SQN over the search + extra seeds, any
    inadmissible seed -> -1 (user 2026-12-14)."""
    C.high_qos()
    keep_awake()
    cfg = config()
    o, rules = own(), pnl_rules()
    allseeds = [int(s) for s in o["seeds"]["search"]] + [int(s) for s in o["seeds"]["final_extra"]]
    with C.coordinator_lock(cfg), fee_crlf():
        spec = require_plan(cfg)
        led = R.load_ledger(cfg)
        if led["plan_key"] != C.sha_obj(spec) or R.n_evaluated(led) < R.authorised(led) \
                or any(t["state"] != R.COMPLETE for t in led["trials"][:R.authorised(led)]):
            raise RuntimeError("the search is not finished")
        top = ranked(led)[:int(o["final"]["top"])]
        lanes = Lanes(cfg)
        try:
            while True:
                lanes.poll()
                todo = [(t, s) for t in top for s in allseeds if seed_result(cfg, t["teacher_id"], s) is None]
                if not todo and not lanes.busy():
                    break
                for t, s in todo:
                    lanes.seed(t["name"], t["teacher_id"], s)
                time.sleep(3)
        finally:
            lanes.stop()
        rows = []
        for t in top:
            rs = [seed_result(cfg, t["teacher_id"], s) for s in allseeds]
            y, adm = trial_value(rs, rules)
            rows.append({"name": t["name"], "params": t["params"], "search_value": t["Y"], "final_value": y,
                         "admissible": adm, "seeds": {str(r["seed"]): r["value"] for r in rs}})
        rows.sort(key=lambda r: -r["final_value"])
        C.jwrite({"seeds": allseeds, "rule": "mean SQN over all seeds; any inadmissible seed -> "
                  f"{rules['inadmissible_value']}", "leader": rows[0]["name"], "trials": rows, "t": C.now()},
                 C.run_dir(cfg) / "final.json")
        log("final: " + " | ".join(f"{r['name']} {r['final_value']:+.3f}" for r in rows))


def status() -> dict:
    cfg = config()
    led = R.load_ledger(cfg)
    if led is None:
        return {"protocol": own()["protocol_version"], "state": "NOT_STARTED"}
    best = ranked(led)
    lead = best[0] if best else None
    return {"protocol": own()["protocol_version"], "complete": R.n_evaluated(led), "authorised": R.authorised(led),
            "running": [t["name"] for t in led["trials"] if t["state"] == R.RUNNING],
            "leader": None if lead is None else {"name": lead["name"], "value": lead["Y"], "seeds": lead.get("seeds"),
                                                  "params": {k: lead["params"].get(k) for k in
                                                             ("f_mode", "f", "h_min", "tau", "W")}},
            "top5": [(t["name"], round(t["Y"], 4)) for t in best[:5]]}


# ------------------------------------------------------------------------------------------------ check
def check_v5(name: str, seed: int, device: str = "cuda") -> dict:
    """Reproduce a stored seed run of meta5_sqn_seeds_v1 rescored by meta5_pnl_v2 with this module's training,
    engine configuration and SQN choice: early-stopping history, ES PnL / closes of every pair, the chosen pairs and
    the SQN value of reports/meta5_pnl_v2/seeds.json (the stored feature selection of that run is used)."""
    import torch
    from . import features as F, leaderfit5 as LF, market5, meta5 as M, meta5_pnl_measures as PM, teacher as T
    require_oracle_hash()
    LF.use(str(C.ROOT / "configs" / "meta5_sqn_seeds_v1.json"))
    cfg5 = M.config()
    tr = next(t for t in C.jread(M.directory(cfg5) / "trials.json")["trials"] if t["name"] == name)
    LF.SEED = int(seed)                 # run directory and selector sample of the seed run (no other override)
    lfc = LF.config(dict(tr))
    tid = tr["teacher_id"]
    sel = F.load_selected(lfc, tid, M.SLOT)
    lab = T.load_labels(lfc, tid, M.SLOT)
    grid, data = market5.Grid(), M.ExtDev5(cfg5)
    X, names, _ = F.assemble(lfc, sel, data.base_names, data.base_x, int(sel["generation_rows"]),
                             return_sources=True, market_data=data)
    MP = pnl_engine(CAL_V2)
    rules = pnl_rules()
    stored_dir = Path(os.environ.get("TRILEVEL_META5_PNL_V2_DIR", str(C.ROOT / "data/results/trilevel/meta5_pnl_v2"))) \
        / "meta5_sqn_seeds_v1" / name / f"s{seed}"
    out, vts, adm = {"name": name, "seed": seed, "folds": []}, [], True
    for f in calendar(cfg5)["folds"]:
        k = int(f["fold"])
        stored = C.jread(M.fold_path(lfc, tid, k) / "student.json")
        st = train_fold_all(cfg5, grid, data, X, names, lab["q"], f, int(seed), torch.device(device))
        hist_eq = [(h["checkpoint"], h["early_stopping_ce"]) for h in st["history"]] == \
                  [(h["checkpoint"], h["early_stopping_ce"]) for h in stored["history"]]
        z = np.load(stored_dir / f"fold{k}.npz")
        sf = score_fold(MP, st, k, rules, 6)
        a = sf["arrays"]
        fr = {"fold": k, "history_equal": hist_eq, "es_pnl_equal": bool(np.array_equal(a["es_pnl"], z["es_pnl"])),
              "es_closes_equal": bool(np.array_equal(a["es_closes"], z["es_closes"])),
              "es_trades_equal": bool(np.array_equal(a["es_trades"], z["es_trades"])),
              "chosen": sf["rec"]["chosen"]}
        if sf["rec"]["chosen"] is not None:
            ci = sf["rec"]["chosen"]["pair"]
            fr["val_pnl_equal"] = bool(sf["rec"]["val"]["pnl_usd"] == z["val_pnl"][ci])
            fr["val_trades_equal"] = bool(np.array_equal(sf["val_trades"], PM.trades_of_pair(z["val_trades"], ci)))
        out["folds"].append(fr)
        log(json.dumps(fr))
        if not sf["rec"]["admissible"]:
            adm = False
            break
        vts.append(sf["val_trades"])
    out["value"] = pooled_sqn(vts) if adm else None
    ref = C.jread(C.ROOT / "reports" / "meta5_pnl_v2" / "seeds.json")[name]["by_seed"][str(seed)]["value"]
    out["reference_value"] = ref
    out["value_equal"] = out["value"] == ref
    out["all_equal"] = out["value_equal"] and all(
        all(v for k_, v in fr.items() if k_.endswith("_equal")) for fr in out["folds"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--status", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--final", action="store_true")
    g.add_argument("--prepare")
    g.add_argument("--seed-run")
    g.add_argument("--check-v5")
    g.add_argument("--amend", action="store_true", help="record a new sampler amendment of the config")
    g.add_argument("--check-proposals", action="store_true")
    ap.add_argument("--start", action="store_true")
    ap.add_argument("--total", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.plan:
        print(json.dumps(plan(config()), indent=1, default=str))
    elif a.status:
        print(json.dumps(status(), indent=1))
    elif a.run:
        run(a.start, a.total)
    elif a.final:
        final()
    elif a.amend:
        print(json.dumps(amend(), indent=1))
    elif a.check_proposals:
        cfg = config()
        r = check_proposals(cfg, R.load_ledger(cfg))
        print(json.dumps(r, indent=1))
        return 0 if r["all_equal"] else 3
    elif a.prepare:
        prepare(a.prepare)
        C.exit_worker(0)
    elif a.seed_run:
        if a.seed is None:
            raise SystemExit("--seed-run needs --seed")
        seed_run(a.seed_run, a.seed)
        C.exit_worker(0)
    else:
        if a.seed is None:
            raise SystemExit("--check-v5 needs --seed")
        r = check_v5(a.check_v5, a.seed)
        print(json.dumps(r, indent=1, default=str))
        if a.out:
            C.jwrite(r, Path(a.out))
        C.exit_worker(0 if r["all_equal"] else 3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
