"""Stages of the window study (rl_window_hpo_v1): plan freeze, training + evaluation of a run, screening (16 startup +
16 TPE), runoff, final training and holdout test. CLI in trilevel_v1.rl.hpo."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from . import data as rldata
from . import hpo_data as HD

STUDY = rldata.RL_ROOT / "runs" / "window_hpo_v1"
REPORT = Path("reports/rl_window_hpo_v1")
_FEAT: dict = {}


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _jw(obj, p: Path) -> None:
    from hlhist.io import atomic_write_json
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(obj, p)


def _sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------- runtime
def device():
    """CUDA device; HPO_GPU_FRACTION (parallel workers) caps this process's share of the GPU memory so that an
    oversized micro-batch raises out-of-memory (and is halved) instead of spilling into system memory."""
    import os
    import torch
    if not torch.cuda.is_available():
        return torch.device("cpu")
    if not _FEAT.get("frac_set"):
        f = os.environ.get("HPO_GPU_FRACTION")
        if f:
            torch.cuda.set_per_process_memory_fraction(float(f))
        _FEAT["frac_set"] = True
    return torch.device("cuda")


def threads() -> int:
    import os
    return int(os.environ.get("HPO_THREADS", "14"))


def feature_source():
    from . import features2 as F2
    if "fs" not in _FEAT:
        _FEAT["fs"] = F2.FeatureSource()
    return _FEAT["fs"]


def block_table(cfg: dict, block: str):
    """(FeatureSource, standardised table on the device) of a block ("final" for the final training / holdout)."""
    import torch
    fs = feature_source()
    if _FEAT.get("block") != block:
        _FEAT.pop("X", None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        pp = fs.fit_scaler(*HD.scaler_range(cfg, block))
        sp = STUDY / "scalers" / f"{block}.json"
        if not sp.exists():
            from trilevel_v1.students.market_only import prep
            _jw({**prep.to_json(pp, fs.names), "range_utc": pp["range_utc"]}, sp)
        _FEAT["X"] = torch.from_numpy(fs.standardised(pp)).to(device())
        _FEAT["block"] = block
        _FEAT["scaler_sha"] = pp["sha"]
    return fs, _FEAT["X"]


def plan() -> dict:
    p = STUDY / "plan.json"
    if not p.exists():
        raise FileNotFoundError("plan.json missing: run `freeze` first")
    return _j(p)


def micro_for(params: dict) -> int:
    """Starting micro-batch (halved on CUDA OOM; the gradient of a 4096 minibatch does not depend on it)."""
    import os
    W, fam = int(params["window"]), params["family"]
    if fam == "mlp":
        m = 4096 if W <= 32 else 2048
    else:
        m = 4096 if W <= 16 else 2048 if W <= 32 else 1024
    if os.environ.get("HPO_GPU_FRACTION") and W > 16:
        m //= 2      # two processes share the card: stay well below the cap (Windows spills instead of failing)
    return m


# ------------------------------------------------------------------------------------------------ freeze
def startup_configs(cfg: dict) -> list[dict]:
    rp, sp = cfg["research_parameters"], cfg["search_space"]
    rng = np.random.default_rng(37)
    out = []
    for fam in sp["family"]:
        for W in rp["startup"]["windows"][fam]:
            if fam == "mlp" and W == 1:
                out.append(dict(rp["startup"]["current_mlp"]))
                continue
            c = {"family": fam, "window": int(W), "width": int(rng.choice(sp["width"][fam]))}
            lo, hi = np.log(sp["lr"]["low"]), np.log(sp["lr"]["high"])
            c["lr"] = float(np.exp(rng.uniform(lo, hi)))
            c["gamma"] = float(rng.choice(sp["gamma"]))
            c["entropy_coeff"] = float(rng.choice(sp["entropy_coeff"]))
            if fam == "mlp":
                c["mlp_layers"] = int(rng.choice(sp["mlp_layers"]))
            elif fam == "gru":
                c["gru_layers"] = int(rng.choice(sp["gru_layers"]))
            elif fam == "tcn":
                c["tcn_kernel"] = int(rng.choice(sp["tcn_kernel"]))
            else:
                c["transformer_blocks"] = int(rng.choice(sp["transformer_blocks"]))
                c["transformer_heads"] = int(sp["transformer_heads"])
            out.append(c)
    return out


def freeze(force: bool = False, bench: dict | None = None) -> dict:
    cfg = HD.load_cfg()
    fs_meta = _j(rldata.RL_ROOT / "features2" / "meta.json")
    frags = HD.train_fragments(cfg)
    fr_meta = {}
    for f in frags:
        m = _j(rldata.RL_ROOT / "fragments" / f["name"] / "meta.json")
        fr_meta[f["name"]] = {"start": f["start"], "end": f["end"], "sha256": m["sha256"], "counts": m["counts"]}
    segs = {}
    for b in ("feb", "apr", "jul"):
        segs[b] = []
        for sgm in HD.segments(cfg, b):
            m = _j(rldata.RL_ROOT / "fragments" / sgm["name"] / "meta.json")
            segs[b].append({**sgm, "fragment_sha256": m["sha256"], "counts": m["counts"]})
    p = {"schema": "rl-window-hpo-plan-1.0", "config": str(HD.CFG).replace("\\", "/"),
         "config_sha256": _sha_file(HD.CFG),
         "features": {"sha256": fs_meta["sha256"], "x_sha256": fs_meta["x_sha256"], "n_columns": fs_meta["n_columns"],
                      "trials": fs_meta["trials"]},
         "train_fragments": fr_meta,
         "block_fragments": {b: HD.block_fragments(cfg, frags, b) for b in ("feb", "apr", "jul", "final")},
         "segments": segs, "segments_holdout": HD.segments(cfg, "holdout"),
         "excluded_days": {b: HD.excluded_days(cfg["blocks"][b]["start"], cfg["blocks"][b]["end"])
                           for b in ("feb", "apr", "jul", "holdout")},
         "startup": [{"name": f"s{i:02d}", **c} for i, c in enumerate(startup_configs(cfg))],
         "seeds": {"screening": [37], "runoff": [37, 38, 39], "final": [37, 38, 39]},
         "budgets": cfg["research_parameters"]["budget_iterations"],
         "precision": {"mode": "bf16", "detail": "torch.autocast(cuda, bfloat16) for every forward pass in rollouts "
                       "and updates; TF32 matmul / cuDNN allowed; parameters, Adam state, logits, values, GAE and "
                       "accounting in float32 / float64. One setting for every trial (technical, chosen from the "
                       "throughput check before the study)."},
         "micro_batch": "start: MLP 4096 (W <= 32) / 2048; sequence families 4096 (W <= 16) / 2048 (W <= 32) / 1024; "
                        "halved on CUDA out-of-memory; the 4096 minibatch gradient does not depend on it",
         "criterion": "block result = sum_segments ln(E_end/100) / total days (exhausted -> ln(1/100) / days); trial "
                      "= mean over blocks (screening) / over blocks x seeds (runoff, per budget); ties -> earlier",
         "bench": bench,
         "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
         "frozen_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    dst = STUDY / "plan.json"
    if dst.exists() and not force:
        old = _j(dst)
        skip = ("frozen_utc", "git_head", "bench")
        if {k: v for k, v in old.items() if k not in skip} != {k: v for k, v in p.items() if k not in skip}:
            raise RuntimeError("plan.json exists with different content (use --force only before any training)")
        return old
    _jw(p, dst)
    _jw(p, REPORT / "plan.json")
    return p


# ----------------------------------------------------------------------------------------- run / evaluate
def run_dir(stage: str, name: str, block: str, seed: int) -> Path:
    return STUDY / stage / name / f"{block}_s{seed}"


def train_and_eval(cfg: dict, params: dict, block: str, seed: int, d: Path, target: int, ckpts: list[int],
                   resume: Path | None = None, threads: int | None = None, log=print, evaluate: bool = True) -> dict:
    """Train (resumable) to `target` iterations with full-state checkpoints at `ckpts`, then evaluate every
    checkpoint not evaluated yet on the block (central). Records in d/run.json."""
    import torch
    from . import hpo_train as HT
    d.mkdir(parents=True, exist_ok=True)
    rp = d / "run.json"
    rec = _j(rp) if rp.exists() else {"params": params, "block": block, "seed": seed, "checkpoints": {}, "evals": {}}
    if rec["params"] != params:
        raise RuntimeError(f"{d}: different params recorded")
    missing = [c for c in ckpts if str(c) not in rec["checkpoints"]]
    if missing:
        fs, X = block_table(cfg, block)
        tr = HT.Trainer(cfg, params, block, seed, d, fs, X, threads=threads or globals()["threads"](), micro=micro_for(params),
                        device=device(), log=log, precision=plan()["precision"]["mode"])
        own = sorted((int(k) for k, v in rec["checkpoints"].items() if v["resumable"]), reverse=True)
        src = resume
        if own:
            c0 = rec["checkpoints"][str(own[0])]
            src = Path(c0["from_screening"]) if "from_screening" in c0 else d / c0["path"]
        if src is not None:
            tr.load(src)
            rec.setdefault("resumed", []).append({"from": str(src), "iteration": tr.it})
            log(json.dumps({"resumed_from": str(src), "iteration": tr.it}))
        t0 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        recs = tr.train(target, [c for c in ckpts if c > tr.it])
        for r in recs:
            rec["checkpoints"][str(r["iteration"])] = r
        import polars as pl
        from hlhist.io import atomic_write_parquet
        if tr.metrics:
            atomic_write_parquet(pl.DataFrame(tr.metrics), d / f"metrics_{tr.it:04d}.parquet")
        rec.setdefault("train", []).append({
            "to_iteration": tr.it, "decisions": tr.decisions, "wall_s": round(time.perf_counter() - t0, 1),
            "micro_final": tr.micro,
            "cuda_max_alloc_gb": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0,
            "steps_per_s_median": float(np.median([m["steps_per_s"] for m in tr.metrics])) if tr.metrics else None,
            "scaler_sha": _FEAT.get("scaler_sha")})
        _jw(rec, rp)
        del tr
        torch.cuda.empty_cache()
    if evaluate:
        for c in ckpts:
            key = str(c)
            if key in rec["evals"] or key not in rec["checkpoints"]:
                continue
            ck = rec["checkpoints"][key]
            path = Path(ck["from_screening"]) if "from_screening" in ck else d / ck["path"]
            rec["evals"][key] = evaluate_ckpt(cfg, block, path, "central", d / f"eval_{c:04d}_central.npz")
            _jw(rec, rp)
            log(json.dumps({"run": str(d.relative_to(STUDY)), "ckpt": c, "score": rec["evals"][key]["score"],
                            "pnl_usd": rec["evals"][key]["pnl_usd"]}))
    return rec


def evaluate_ckpt(cfg: dict, block: str, ckpt: Path, variant: str, curve_path: Path | None = None) -> dict:
    from . import hpo_eval as EV
    from . import hpo_models as HM
    from .hpo_train import load_eval_actor
    fs, X = block_table(cfg, "final" if block == "holdout" else block)
    actor, _ = load_eval_actor(ckpt, HM.FeatureWindow(X), device())
    t0 = time.perf_counter()
    r = EV.evaluate_block(cfg, block, [actor], fs, variant, threads=threads(), device=device())[0]
    if curve_path is not None:
        np.savez_compressed(curve_path, **{s["segment"]: s["equity_curve"] for s in r["segments"]})
    out = EV.strip_curves(r)
    out["eval_s"] = round(time.perf_counter() - t0, 1)
    out["variant"] = variant
    return out


# ------------------------------------------------------------------------------------------------ screening
def suggest(trial, sp: dict) -> dict:
    fam = trial.suggest_categorical("family", sp["family"])
    c = {"family": fam, "window": int(trial.suggest_categorical(f"{fam}_window", sp["window"][fam])),
         "width": int(trial.suggest_categorical(f"{fam}_width", sp["width"][fam]))}
    if fam == "mlp":
        c["mlp_layers"] = int(trial.suggest_categorical("mlp_layers", sp["mlp_layers"]))
    elif fam == "gru":
        c["gru_layers"] = int(trial.suggest_categorical("gru_layers", sp["gru_layers"]))
    elif fam == "tcn":
        c["tcn_kernel"] = int(trial.suggest_categorical("tcn_kernel", sp["tcn_kernel"]))
    else:
        c["transformer_blocks"] = int(trial.suggest_categorical("transformer_blocks", sp["transformer_blocks"]))
        c["transformer_heads"] = int(sp["transformer_heads"])
    c["lr"] = float(trial.suggest_float("lr", sp["lr"]["low"], sp["lr"]["high"], log=True))
    c["gamma"] = float(trial.suggest_categorical("gamma", sp["gamma"]))
    c["entropy_coeff"] = float(trial.suggest_categorical("entropy_coeff", sp["entropy_coeff"]))
    return c


def optuna_params(c: dict) -> dict:
    fam = c["family"]
    d = {"family": fam, f"{fam}_window": c["window"], f"{fam}_width": c["width"], "lr": c["lr"], "gamma": c["gamma"],
         "entropy_coeff": c["entropy_coeff"]}
    for k in ("mlp_layers", "gru_layers", "tcn_kernel", "transformer_blocks"):
        if k in c:
            d[k] = c[k]
    return d


def canon(c: dict) -> dict:
    """Comparable form of a configuration (the same keys whatever produced it)."""
    keys = ["family", "window", "width", "lr", "gamma", "entropy_coeff"]
    keys += {"mlp": ["mlp_layers"], "gru": ["gru_layers"], "tcn": ["tcn_kernel"],
             "transformer": ["transformer_blocks", "transformer_heads"]}[c["family"]]
    return {k: c[k] for k in keys}


def screening_trial(cfg: dict, name: str, params: dict, log=print) -> dict:
    bud = cfg["research_parameters"]["budget_iterations"]["screening"]
    scores, pnl = {}, {}
    for block in ("feb", "apr"):
        rec = train_and_eval(cfg, params, block, 37, run_dir("screening", name, block, 37), bud, [bud], log=log)
        scores[block] = rec["evals"][str(bud)]["score"]
        pnl[block] = rec["evals"][str(bud)]["pnl_usd"]
    return {"name": name, "params": params, "block_scores": scores, "block_pnl_usd": pnl,
            "score": float(np.mean(list(scores.values())))}


def screening(startup_only: str | None = None, log=print) -> None:
    import optuna
    cfg = HD.load_cfg()
    pl_ = plan()
    sp = cfg["search_space"]
    led_p = STUDY / "screening" / "ledger.json"
    if startup_only is not None:          # optional parallel workers for the 16 fixed startup configurations
        k, n = map(int, startup_only.split("/"))
        for i, c in enumerate(pl_["startup"]):
            if i % n == k:
                r = screening_trial(cfg, f"s{i:02d}", canon(c), log=log)
                log(json.dumps({"trial": r["name"], "score": r["score"], "block_scores": r["block_scores"]}))
        return
    (STUDY / "screening").mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{(STUDY / 'screening' / 'optuna.db').as_posix()}"
    sampler = optuna.samplers.TPESampler(seed=37, multivariate=True, group=True, n_startup_trials=16)
    study = optuna.create_study(study_name="window_hpo_v1", storage=storage, sampler=sampler, direction="maximize",
                                load_if_exists=True)
    if len(study.trials) == 0:
        for c in pl_["startup"]:
            study.enqueue_trial(optuna_params(canon(c)))
    led = _j(led_p) if led_p.exists() else {"trials": {}}
    while True:
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if len(done) >= 32:
            break
        running = [t for t in study.trials if t.state == optuna.trial.TrialState.RUNNING]
        trial = optuna.trial.Trial(study, running[0]._trial_id) if running else study.ask()
        params = canon(suggest(trial, sp))
        name = f"s{trial.number:02d}"
        if trial.number < 16 and params != canon(pl_["startup"][trial.number]):
            raise RuntimeError(f"{name}: optuna startup params {params} differ from the plan")
        log(json.dumps({"trial": name, "params": params}))
        r = screening_trial(cfg, name, params, log=log)
        led["trials"][name] = {**r, "number": trial.number, "origin": "startup" if trial.number < 16 else "tpe",
                               "told_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
        _jw(led, led_p)
        study.tell(trial, r["score"])
        log(json.dumps({"trial": name, "score": r["score"], "block_scores": r["block_scores"]}))


# --------------------------------------------------------------------------------------------------- runoff
def screening_ledger() -> dict:
    return _j(STUDY / "screening" / "ledger.json")["trials"]


def runoff_selection(cfg: dict) -> list[dict]:
    """8 configurations: the best of each family (screening score, ties -> earlier trial), then the next best by rank."""
    led = screening_ledger()
    if len(led) < 32:
        raise RuntimeError(f"screening has {len(led)} / 32 trials")
    ranked = sorted(led.values(), key=lambda r: (-r["score"], r["number"]))
    sel, seen = [], set()
    for fam in cfg["search_space"]["family"]:
        best = next((r for r in ranked if r["params"]["family"] == fam), None)
        if best is not None:
            sel.append({**best, "why": f"best {fam}"})
            seen.add(best["name"])
    for r in ranked:
        if len(sel) >= 8:
            break
        if r["name"] not in seen:
            sel.append({**r, "why": "rank"})
            seen.add(r["name"])
    return sel


def runoff_tasks(cfg: dict, sel: list[dict]) -> list[tuple]:
    out = []
    for r in sel:
        for block in ("feb", "apr", "jul"):
            for seed in (37, 38, 39):
                out.append((r["name"], r["params"], block, seed))
    return out


def runoff(worker: str | None = None, log=print, select_only: bool = False) -> None:
    cfg = HD.load_cfg()
    bud = cfg["research_parameters"]["budget_iterations"]
    sel_p = STUDY / "runoff" / "selection.json"
    if sel_p.exists():
        sel = _j(sel_p)["selected"]
    else:
        sel = runoff_selection(cfg)
        _jw({"selected": sel, "rule": "best screening score of each family, then the next best by rank (ties -> "
                                      "earlier trial)", "fixed_utc": dt.datetime.now(dt.timezone.utc).isoformat()},
            sel_p)
    if select_only:
        log(json.dumps({"runoff_selection": [(r["name"], r["why"], r["score"]) for r in sel]}))
        return
    tasks = runoff_tasks(cfg, sel)
    k, n = (0, 1) if worker is None else map(int, worker.split("/"))
    for i, (name, params, block, seed) in enumerate(tasks):
        if i % n != k:
            continue
        d = run_dir("runoff", name, block, seed)
        resume = None
        if seed == 37 and block in ("feb", "apr"):
            sd = run_dir("screening", name, block, 37)
            srec = _j(sd / "run.json")
            c = srec["checkpoints"][str(bud["screening"])]
            if not c["resumable"]:
                raise RuntimeError(f"{sd}: screening checkpoint not resumable")
            resume = sd / c["path"]
            rp = d / "run.json"
            if not rp.exists():      # the screening checkpoint and its evaluation are the 12 M point of this run
                d.mkdir(parents=True, exist_ok=True)
                _jw({"params": params, "block": block, "seed": seed,
                     "checkpoints": {str(bud["screening"]): {**c, "from_screening": str(resume)}},
                     "evals": {str(bud["screening"]): srec["evals"][str(bud["screening"])]}}, rp)
        log(json.dumps({"runoff_task": i, "trial": name, "block": block, "seed": seed}))
        train_and_eval(cfg, params, block, seed, d, bud["runoff"], bud["runoff_checkpoints"], resume=resume, log=log)


def runoff_table(cfg: dict) -> dict:
    bud = cfg["research_parameters"]["budget_iterations"]
    sel = _j(STUDY / "runoff" / "selection.json")["selected"]
    rows = []
    for name, params, block, seed in runoff_tasks(cfg, sel):
        rp = run_dir("runoff", name, block, seed) / "run.json"
        rec = _j(rp) if rp.exists() else {"evals": {}}
        for c in bud["runoff_checkpoints"]:
            e = rec["evals"].get(str(c))
            rows.append({"trial": name, "family": params["family"], "window": params["window"], "block": block,
                         "seed": seed, "iterations": c, "decisions": c * cfg["research_parameters"]["decisions_per_iteration"],
                         "score": None if e is None else e["score"], "pnl_usd": None if e is None else e["pnl_usd"]})
    agg = {}
    for r in rows:
        agg.setdefault((r["trial"], r["iterations"]), []).append(r["score"])
    order = {s["name"]: i for i, s in enumerate(sel)}
    cand = []
    for (t, it), v in agg.items():
        complete = all(x is not None for x in v) and len(v) == 9
        cand.append({"trial": t, "iterations": it, "mean_score": float(np.mean(v)) if complete else None,
                     "n": sum(x is not None for x in v), "complete": complete})
    done = [c for c in cand if c["complete"]]
    winner = None
    if len(done) == len(cand):
        winner = max(done, key=lambda c: (c["mean_score"], -order[c["trial"]], -c["iterations"]))
    return {"rows": rows, "candidates": sorted(cand, key=lambda c: (order[c["trial"]], c["iterations"])),
            "winner": winner}


def runoff_robustness(log=print) -> None:
    """Adverse calibration of every runoff configuration at its own best budget (central mean over blocks x seeds)."""
    cfg = HD.load_cfg()
    tab = runoff_table(cfg)
    if tab["winner"] is None:
        raise RuntimeError("runoff incomplete")
    best = {}
    for c in tab["candidates"]:
        if c["trial"] not in best or c["mean_score"] > best[c["trial"]]["mean_score"]:
            best[c["trial"]] = c
    sel = _j(STUDY / "runoff" / "selection.json")["selected"]
    for name, params, block, seed in runoff_tasks(cfg, sel):
        it = best[name]["iterations"]
        d = run_dir("runoff", name, block, seed)
        rec = _j(d / "run.json")
        key = f"{it}_adverse"
        if key in rec["evals"]:
            continue
        c = rec["checkpoints"][str(it)]
        path = Path(c["from_screening"]) if "from_screening" in c else d / c["path"]
        rec["evals"][key] = evaluate_ckpt(cfg, block, path, "adverse")
        _jw(rec, d / "run.json")
        log(json.dumps({"adverse": str(d.relative_to(STUDY)), "it": it, "score": rec["evals"][key]["score"]}))


# ---------------------------------------------------------------------------------------------- final
def final(log=print, worker: str | None = None) -> None:
    cfg = HD.load_cfg()
    tab = runoff_table(cfg)
    w = tab["winner"]
    if w is None:
        raise RuntimeError("runoff incomplete: no winner")
    fz = STUDY / "final" / "frozen_choice.json"
    sel = {s["name"]: s for s in _j(STUDY / "runoff" / "selection.json")["selected"]}
    if not fz.exists():
        _jw({"trial": w["trial"], "params": sel[w["trial"]]["params"], "iterations": w["iterations"],
             "decisions": w["iterations"] * cfg["research_parameters"]["decisions_per_iteration"],
             "runoff_mean_score": w["mean_score"], "fixed_utc": dt.datetime.now(dt.timezone.utc).isoformat()}, fz)
    ch = _j(fz)
    k, n = (0, 1) if worker is None else map(int, worker.split("/"))
    for i, seed in enumerate((37, 38, 39)):
        if i % n != k:
            continue
        train_and_eval(cfg, ch["params"], "final", seed, run_dir("final", ch["trial"], "final", seed),
                       ch["iterations"], [ch["iterations"]], log=log, evaluate=False)
