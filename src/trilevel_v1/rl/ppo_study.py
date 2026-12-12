"""Local PPO study on t136 signals (configs/rl_ppo_study_v1.json).

    python -m trilevel_v1.rl.ppo_study plan              # freeze plan.json (space, startup, calibration, constants)
    python -m trilevel_v1.rl.ppo_study worker --id k     # job loop (several workers share the GPU); resumable
    python -m trilevel_v1.rl.ppo_study status [--json]   # readable state, no writes
    python -m trilevel_v1.rl.ppo_study bench             # light / heavy configuration timing (bench.json)

Stages (every decision is written to a file before the stage that uses it starts):
  A  12 calibration configurations to 6 021 120 decisions (replays at 2 / 4 / 6 M); the other 20 startup
     configurations to 2 007 040
  B  screening threshold (decisions/screening_threshold.json): 2 M when the three best calibration configurations at
     6 M are all in the upper half of the 2 M ranking, otherwise 4 M (then the 20 are resumed to 4 M)
  C  Optuna study: the 32 startup results at the threshold told first, then 64 conditional-TPE trials trained to the
     threshold (workers ask in parallel, constant liar)
  D  12 more configurations (best screening score of the 84 non-calibration ones) resumed to 6 M
  E  finalists: the 8 best admissible full-budget configurations (zero-close rule) retrained from scratch on seeds 38
     and 39 to 6 M
Run directory data/rl/runs/ppo_study_v1; one directory per (trial, seed) with full-state checkpoints at the
thresholds and one replay record per threshold.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import itertools
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from . import data as rldata
from . import ppo_data as D
from . import ppo_space as S

OUT = rldata.RL_ROOT / "runs" / "ppo_study_v1"
REPORT = Path("reports/rl_ppo_study_v1")
THR = (2007040, 4014080, 6021120)
FULL = THR[-1]
N_TPE = 64
N_STARTUP = 32
CODE = ["src/trilevel_v1/rl/ppo_study.py", "src/trilevel_v1/rl/ppo_train.py", "src/trilevel_v1/rl/ppo_nets.py",
        "src/trilevel_v1/rl/ppo_space.py", "src/trilevel_v1/rl/ppo_eval.py", "src/trilevel_v1/rl/ppo_data.py",
        "src/trilevel_v1/rl/ppo_checks.py", "src/trilevel_v1/rl/cont_action.py", "src/trilevel_v1/rl/hpo_train.py",
        "rust/hlsim/src/engine.rs", "rust/hlsim/src/lib.rs"]


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _jo(p):
    p = Path(p)
    return _j(p) if p.exists() else None


def _jw(obj, p: Path) -> None:
    from hlhist.io import atomic_write_json
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(obj, p)


def _sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@contextlib.contextmanager
def lock(name: str = "ledger", timeout: float = 600.0):
    """Exclusive cross-process lock (O_EXCL lock file; a stale lock older than timeout is broken)."""
    p = OUT / f".{name}.lock"
    t0 = time.time()
    while True:
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {now()}".encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - p.stat().st_mtime > timeout:
                    p.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            if time.time() - t0 > 3 * timeout:
                raise TimeoutError(f"lock {p}")
            time.sleep(0.2)
    try:
        yield
    finally:
        p.unlink(missing_ok=True)


# ================================================================================================= plan
def model_size(cfg: dict) -> dict:
    from . import cont_action as CA
    a = S.net_size(cfg["actor"], out=sum(CA.sizes(_cont_spec())))
    c = S.net_size(cfg["critic"], out=1)
    return {"actor": a, "critic": c, "total": a + c}


def _cont_spec() -> dict:
    from . import cont_action as CA
    return CA.spec(D.env_cfg())


def calibration_selection(startup: list[dict]) -> dict:
    """12 calibration configurations, chosen before any result (technical_choices.calibration_rule)."""
    by_fam = {f: [] for f in S.FAMILIES}
    for i, x in enumerate(startup):
        by_fam[x["config"]["actor"]["family"]].append((x["size"]["total"], i))
    choice_sets = []
    for f in S.FAMILIES:
        r = [i for _, i in sorted(by_fam[f])]
        if len(r) != 8:
            raise RuntimeError("expected 8 startup configurations per actor family")
        choice_sets.append([(a, b, c) for a in r[0:3] for b in r[3:5] for c in r[5:8]])
    best = None
    for combo in itertools.product(*choice_sets):
        ids = [i for t in combo for i in t]
        pairs = [tuple(startup[i]["pair"]) for i in ids]
        if len(set(pairs)) != 12:
            continue
        crit = [p[1] for p in pairs]
        if any(crit.count(f) != 3 for f in S.FAMILIES):
            continue
        if best is None or ids < best:
            best = ids
    if best is None:
        raise RuntimeError("no calibration selection satisfies the rule")
    return {"trials": [f"s{i:02d}" for i in best],
            "detail": [{"trial": f"s{i:02d}", "pair": startup[i]["pair"], "size_total": startup[i]["size"]["total"],
                        "role": ("small", "middle", "large")[k % 3]} for k, i in enumerate(best)],
            "rule": D.scfg()["technical_choices"]["calibration_rule"]}


def plan(force: bool = False) -> dict:
    import hlsim
    st = S.startup()
    for x in st:
        x["size"] = model_size(x["config"])
    cal = calibration_selection(st)
    frags = D.train_fragments()
    env = D.env_cfg()
    chk = _jo(OUT / "checks.json")
    if not chk or not chk.get("all_passed"):
        raise RuntimeError("checks.json missing or not all passed: run ppo_checks first")
    seg = D.segments()
    pyd = next(x for x in Path(hlsim.__file__).parent.iterdir() if x.suffix == ".pyd")
    p = {"schema": "rl-ppo-study-plan-1.0", "config": str(D.CFG).replace("\\", "/"), "config_sha256": _sha_file(D.CFG),
         "code_sha256": {f: _sha_file(f) for f in CODE}, "hlsim_sha256": _sha_file(pyd),
         "env_config": env, "train_fragments": frags, "n_train_fragments": len(frags),
         "segments": seg, "segments_in_training_range": {
             s["name"]: any(f.startswith("btc_202607") for f in frags) for s in seg},
         "thresholds": list(THR), "space": S.describe(),
         "startup": [{"trial": f"s{i:02d}", "pair": x["pair"], "draw": x["draw"], "config": x["config"],
                      "optuna_params": x["params"], "size": x["size"]} for i, x in enumerate(st)],
         "calibration": cal,
         "schedule": {"episode_decisions": 60, "visit_slots": 1024, "pair_slots": 2048,
                      "visits_by_threshold": {str(t): -(-t // (60 * 1024)) for t in THR}},
         "tpe": {"sampler": "optuna.samplers.TPESampler(seed=37, multivariate=True, group=True, constant_liar=True, "
                            "n_startup_trials=32)", "trials": N_TPE, "study_name": "ppo_study_v1"},
         "seeds": {"study": 37, "finalists": [38, 39]},
         "objective": "sum of net PnL (USDC) of the deterministic July replays (segments above), higher better; ties "
                      "-> earlier trial number",
         "checks_sha256": _sha_file(OUT / "checks.json"),
         "bench": _jo(OUT / "bench.json"),
         "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
         "frozen_utc": now()}
    dst = OUT / "plan.json"
    if dst.exists() and not force:
        old = _j(dst)
        skip = ("frozen_utc", "git_head", "bench", "checks_sha256")
        if {k: v for k, v in old.items() if k not in skip} != {k: v for k, v in p.items() if k not in skip}:
            raise RuntimeError("plan.json exists with different content")
        return old
    if force and (OUT / "runs").exists() and any((OUT / "runs").iterdir()):
        raise RuntimeError("plan.json cannot be replaced after training started")
    _jw(p, dst)
    _jw(p, REPORT / "plan.json")
    return p


def the_plan() -> dict:
    return _j(OUT / "plan.json")


# ================================================================================================ ledger
def ledger() -> dict:
    return _jo(OUT / "ledger.json") or {"trials": {}, "jobs": {}, "tpe_asked": 0, "events": []}


def save_ledger(L: dict) -> None:
    _jw(L, OUT / "ledger.json")


def run_dir(trial: str, seed: int) -> Path:
    return OUT / "runs" / trial / f"s{seed}"


def run_rec(trial: str, seed: int) -> dict:
    return _jo(run_dir(trial, seed) / "run.json") or {"evals": {}, "checkpoints": {}}


def score(trial: str, seed: int, T: int):
    e = run_rec(trial, seed)["evals"].get(str(T))
    return None if e is None else e["pnl_usd"]


def trial_config(L: dict, trial: str) -> dict:
    return L["trials"][trial]["config"]


def startup_trials() -> list[str]:
    return [x["trial"] for x in the_plan()["startup"]]


def calibration_trials() -> list[str]:
    return the_plan()["calibration"]["trials"]


def ranked(names: list[str], key) -> list[str]:
    num = lambda n: int(n[1:])  # noqa: E731
    return sorted(names, key=lambda n: (-key(n), num(n)))


# ----------------------------------------------------------------------------------------- decisions
def screening_decision() -> dict | None:
    p = OUT / "decisions" / "screening_threshold.json"
    if p.exists():
        return _j(p)
    cal = calibration_trials()
    if any(score(t, 37, T) is None for t in cal for T in THR):
        return None
    sc = {T: {t: score(t, 37, T) for t in cal} for T in THR}
    r = {T: ranked(cal, lambda n, T=T: sc[T][n]) for T in THR}
    top3 = r[FULL][:3]
    upper = r[THR[0]][:6]
    ok = all(t in upper for t in top3)
    from scipy.stats import spearmanr
    rho = {f"{a}_vs_{b}": float(spearmanr([sc[a][t] for t in cal], [sc[b][t] for t in cal]).statistic)
           for a, b in ((THR[0], FULL), (THR[1], FULL), (THR[0], THR[1]))}
    d = {"threshold": THR[0] if ok else THR[1], "rule": D.scfg()["user_decisions"]["study"]["screening_threshold_rule"],
         "top3_at_6M": top3, "upper_half_at_2M": upper, "condition_met": ok,
         "ranking": {str(T): [{"trial": t, "pnl_usd": sc[T][t]} for t in r[T]] for T in THR},
         "spearman": rho, "fixed_utc": now()}
    _jw(d, p)
    return d


def full_selection(L: dict) -> dict | None:
    p = OUT / "decisions" / "full_budget_selection.json"
    if p.exists():
        return _j(p)
    d = screening_decision()
    names = [n for n, t in L["trials"].items() if t.get("screen_score") is not None]
    if d is None or len(names) < N_STARTUP + N_TPE:
        return None
    cal = set(calibration_trials())
    rest = ranked([n for n in names if n not in cal], lambda n: L["trials"][n]["screen_score"])
    sel = {"calibration": sorted(cal), "by_screening": rest[:12], "threshold": d["threshold"],
           "rule": D.scfg()["technical_choices"]["screening_selection"], "fixed_utc": now(),
           "screening_ranking": [{"trial": n, "score": L["trials"][n]["screen_score"]} for n in rest]}
    _jw(sel, p)
    return sel


def finalists(L: dict) -> dict | None:
    p = OUT / "decisions" / "finalists.json"
    if p.exists():
        return _j(p)
    sel = full_selection(L)
    if sel is None:
        return None
    full = sel["calibration"] + sel["by_screening"]
    recs = {t: run_rec(t, 37)["evals"].get(str(FULL)) for t in full}
    if any(v is None for v in recs.values()):
        return None
    adm = [t for t in full if recs[t]["closes"] >= 1]
    order = ranked(full, lambda n: recs[n]["pnl_usd"])
    fin = [t for t in order if t in adm][:8]
    out = {"finalists": fin, "rule": D.scfg()["technical_choices"]["zero_close_rule"],
           "full_budget_ranking": [{"trial": t, "pnl_usd": recs[t]["pnl_usd"], "closes": recs[t]["closes"],
                                    "admissible": t in adm} for t in order],
           "n_admissible": len(adm), "fixed_utc": now()}
    _jw(out, p)
    return out


# ============================================================================================ jobs
def next_job(L: dict) -> dict | None:
    """Next unclaimed job in the fixed stage order, or None (nothing claimable now)."""
    claimed = {k for k, v in L["jobs"].items() if v.get("state") == "running"}
    done = {k for k, v in L["jobs"].items() if v.get("state") == "done"}

    def job(trial, seed, target):
        k = f"{trial}/s{seed}@{target}"
        if k in claimed or k in done:
            return None
        return {"key": k, "kind": "train", "trial": trial, "seed": seed, "target": target}

    cal = calibration_trials()
    st = startup_trials()
    for t in cal:                                            # A
        j = job(t, 37, FULL)
        if j:
            return j
    for t in st:
        if t not in cal:
            j = job(t, 37, THR[0])
            if j:
                return j
    d = screening_decision()
    if d is None:
        return None
    thr = d["threshold"]
    if thr != THR[0]:                                        # B
        for t in st:
            if t not in cal:
                j = job(t, 37, thr)
                if j:
                    return j
    if not all(f"{t}/s37@{thr}" in done or (t in cal and f"{t}/s37@{FULL}" in done) for t in st):
        return None
    # C: a TPE trial whose job was released (its worker died) is resumed before asking for a new one
    for name, t in sorted(L["trials"].items(), key=lambda x: int(x[0][1:])):
        if t.get("origin") == "tpe" and "told_utc" not in t:
            j = job(name, 37, thr)
            if j:
                return {**j, "optuna_number": t["optuna_number"]}
    if L.get("tpe_asked", 0) < N_TPE:                         # C
        return {"key": f"tpe#{L.get('tpe_asked', 0)}", "kind": "tpe", "target": thr}
    sel = full_selection(L)                                  # D
    if sel is None:
        return None
    for t in sel["by_screening"]:
        j = job(t, 37, FULL)
        if j:
            return j
    fin = finalists(L)                                       # E
    if fin is None:
        return None
    for t in fin["finalists"]:
        for s in (38, 39):
            j = job(t, s, FULL)
            if j:
                return j
    return None


def all_done(L: dict) -> bool:
    fin = _jo(OUT / "decisions" / "finalists.json")
    if fin is None:
        return False
    return all(L["jobs"].get(f"{t}/s{s}@{FULL}", {}).get("state") == "done" for t in fin["finalists"] for s in (38, 39))


# ======================================================================================== optuna
def study():
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = optuna.storages.RDBStorage(f"sqlite:///{(OUT / 'optuna.db').as_posix()}",
                                         engine_kwargs={"connect_args": {"timeout": 120}})
    sampler = optuna.samplers.TPESampler(seed=37, multivariate=True, group=True, constant_liar=True,
                                         n_startup_trials=N_STARTUP)
    return optuna.create_study(study_name="ppo_study_v1", storage=storage, sampler=sampler, direction="maximize",
                               load_if_exists=True)


def tell_startup(L: dict, thr: int, log=print) -> None:
    """The 32 startup configurations told first (enqueued with their plan parameters, score at the threshold)."""
    stdy = study()
    if len(stdy.trials) >= N_STARTUP:
        return
    if len(stdy.trials):
        raise RuntimeError("optuna study partially initialised")
    for x in the_plan()["startup"]:
        stdy.enqueue_trial(x["optuna_params"])
        t = stdy.ask()
        if S.canon(S.suggest(t)) != S.canon(x["config"]):
            raise RuntimeError(f"{x['trial']}: optuna parameters do not reproduce the plan configuration")
        sc = L["trials"][x["trial"]]["screen_score"]
        stdy.tell(t, sc)
        L["trials"][x["trial"]]["optuna_number"] = t.number
    log(json.dumps({"optuna_startup_told": N_STARTUP, "threshold": thr}))


def ask_tpe(L: dict, log=print) -> tuple[str, dict, int]:
    import optuna
    stdy = study()
    known = {S.canon(t["config"]) for t in L["trials"].values()}
    while True:
        t = stdy.ask()
        cfg = S.suggest(t)
        if S.canon(cfg) not in known:
            break
        stdy.tell(t, state=optuna.trial.TrialState.FAIL)
        L["events"].append({"duplicate_proposal": t.number, "utc": now()})
        log(json.dumps({"duplicate_proposal": t.number}))
    name = f"t{N_STARTUP + L['tpe_asked']:02d}"
    L["tpe_asked"] += 1
    L["trials"][name] = {"config": cfg, "origin": "tpe", "optuna_number": t.number, "asked_utc": now(),
                         "size": model_size(cfg)}
    return name, cfg, t.number


def tell_tpe(number: int, value: float) -> None:
    stdy = study()
    stdy.tell(number, value)


# ========================================================================================= worker
class Runtime:
    """Per-process inputs (table per seed on the GPU, rows, environment, fragments)."""

    def __init__(self, log=print):
        import torch
        self.torch = torch
        self.log = log
        self.dev = torch.device("cuda")
        frac = os.environ.get("PPO_GPU_FRACTION")
        if frac:
            torch.cuda.set_per_process_memory_fraction(float(frac))
        torch.set_num_threads(int(os.environ.get("PPO_TORCH_THREADS", "2")))
        self.threads = int(os.environ.get("PPO_ENGINE_THREADS", "8"))
        self.rows = D.Rows()
        self.env = D.env_cfg()
        self.frags = D.train_fragments()
        self.segs = D.segments()
        self._tab = {}

    def tab(self, seed: int):
        from . import ppo_nets as PN
        if seed not in self._tab:
            self._tab.clear()
            self.torch.cuda.empty_cache()
            Z, info = D.signal_table(seed, self.rows)
            self._tab[seed] = (PN.SignalTable(self.torch.from_numpy(Z).to(self.dev)), info)
        return self._tab[seed]


def train_job(rt: Runtime, trial: str, cfg: dict, seed: int, target: int, worker: str, log=print) -> dict:
    """Train (resuming from the highest own checkpoint) to target, replay at every threshold reached."""
    import polars as pl
    from hlhist.io import atomic_write_parquet
    from . import ppo_eval as EV
    from . import ppo_train as T
    d = run_dir(trial, seed)
    d.mkdir(parents=True, exist_ok=True)
    rp = d / "run.json"
    rec = _jo(rp) or {"trial": trial, "seed": seed, "config": cfg, "checkpoints": {}, "evals": {}, "train": []}
    if S.canon(rec["config"]) != S.canon(cfg):
        raise RuntimeError(f"{d}: different configuration recorded")
    tab, info = rt.tab(seed)
    rec["table"] = info
    todo = [T_ for T_ in THR if T_ <= target]
    # resume
    have = sorted(int(k) for k in rec["checkpoints"])
    tr = None
    if any(T_ not in have for T_ in todo):
        tr = T.Trainer(cfg, seed, d, tab, rt.rows, rt.env, rt.frags, rt.threads, rt.dev, log=log, n_dev=rt.rows.n_dev)
        if have:
            src = d / rec["checkpoints"][str(have[-1])]["path"]
            tr.load(src)
            rec.setdefault("resumed", []).append({"from": src.name, "decisions": tr.decisions, "utc": now()})
            log(json.dumps({"resumed": f"{trial}/s{seed}", "decisions": tr.decisions}))
    for T_ in todo:
        if str(T_) not in rec["checkpoints"]:
            rt.torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            tm0 = dict(tr.timing)
            m0 = len(tr.metrics)
            r = tr.train_to(T_, {T_: d / f"ckpt_{T_}.pt"})[0]
            wall = time.perf_counter() - t0
            rec["checkpoints"][str(T_)] = r
            if len(tr.metrics) > m0:
                atomic_write_parquet(pl.DataFrame(tr.metrics[m0:]), d / f"metrics_{T_}.parquet")
            rec["train"].append({"to": T_, "wall_s": round(wall, 1), "worker": worker,
                                 **{k: round(tr.timing[k] - tm0.get(k, 0.0), 2) for k in tr.timing},
                                 "micro_final": tr.micro, "updates": tr.updates,
                                 "cuda_max_alloc_gb": rt.torch.cuda.max_memory_allocated() / 2**30,
                                 "decisions_per_s": round((T_ - (T_ if not tr.metrics else 0)) / 1, 1) if False else
                                 round((tr.metrics[-1]["decisions"] - (tr.metrics[m0]["decisions"] - tr.metrics[m0]["steps"] * tr.B)) / wall, 1)})
            _jw(rec, rp)
        if str(T_) not in rec["evals"]:
            t0 = time.perf_counter()
            e = EV.evaluate_ckpt(d / rec["checkpoints"][str(T_)]["path"], tab, rt.segs, rt.env, rt.rows, rt.dev,
                                 threads=4)
            e["worker"] = worker
            rec["evals"][str(T_)] = e
            _jw(rec, rp)
            log(json.dumps({"replay": f"{trial}/s{seed}@{T_}", "pnl_usd": round(e["pnl_usd"], 4),
                            "closes": e["closes"], "liquidations": e["liquidations"], "eval_s": e["eval_s"]}))
    if tr is not None:
        tr._markets.clear()
        del tr
        rt.torch.cuda.empty_cache()
    return rec


def heartbeat(worker: str, job: dict | None, extra: dict | None = None) -> None:
    _jw({"worker": worker, "pid": os.getpid(), "job": job, "utc": now(), **(extra or {})},
        OUT / "workers" / f"{worker}.json")


def worker(wid: str, log=print) -> None:
    from trilevel_v1.featgen.campaign4 import high_qos
    high_qos()
    if not (OUT / "plan.json").exists():
        raise RuntimeError("plan.json missing")
    rt = Runtime(log=log)
    idle = 0
    while True:
        with lock():
            L = ledger()
            # stale claims of this worker id (a restarted worker) are released
            for k, v in L["jobs"].items():
                if v.get("state") == "running" and v.get("worker") == wid:
                    v["state"] = "released"
            if all_done(L):
                save_ledger(L)
                heartbeat(wid, None, {"state": "finished"})
                log(json.dumps({"worker": wid, "finished": now()}))
                return
            j = next_job(L)
            if j is not None and j["kind"] == "tpe":
                thr = j["target"]
                tell_startup(L, thr, log=log)
                name, cfg, number = ask_tpe(L, log=log)
                j = {"key": f"{name}/s37@{thr}", "kind": "train", "trial": name, "seed": 37, "target": thr,
                     "optuna_number": number}
            if j is not None:
                L["jobs"][j["key"]] = {"state": "running", "worker": wid, "started_utc": now(), **j}
                cfg = trial_config(L, j["trial"]) if j["trial"] in L["trials"] else None
                if cfg is None:
                    x = next(x for x in the_plan()["startup"] if x["trial"] == j["trial"])
                    L["trials"][j["trial"]] = {"config": x["config"], "origin": "startup", "size": x["size"],
                                               "calibration": j["trial"] in calibration_trials()}
                    cfg = x["config"]
            save_ledger(L)
        if j is None:
            heartbeat(wid, None, {"state": "waiting"})
            idle += 1
            time.sleep(30 if idle < 20 else 60)
            continue
        idle = 0
        heartbeat(wid, j, {"state": "running"})
        log(json.dumps({"worker": wid, "job": j["key"], "t": now()}))
        t0 = time.perf_counter()
        rec = train_job(rt, j["trial"], cfg, j["seed"], j["target"], wid, log=log)
        with lock():
            L = ledger()
            jj = L["jobs"][j["key"]]
            jj.update(state="done", finished_utc=now(), wall_s=round(time.perf_counter() - t0, 1))
            tr = L["trials"][j["trial"]]
            tr.setdefault("evals", {})[f"s{j['seed']}"] = {k: {kk: v[kk] for kk in ("pnl_usd", "closes", "liquidations",
                                                                                     "fees_usd", "turnover_usd")}
                                                          for k, v in rec["evals"].items()}
            d = screening_decision() if j["seed"] == 37 else None
            if d is not None and j["seed"] == 37:
                for name, t in L["trials"].items():
                    s_ = score(name, 37, d["threshold"])
                    if s_ is not None:
                        t["screen_score"] = s_
            if "optuna_number" in j:
                tell_tpe(j["optuna_number"], score(j["trial"], 37, j["target"]))
                tr["told_utc"] = now()
            save_ledger(L)


# ========================================================================================= status
def status(as_json: bool = False) -> dict:
    L = ledger()
    p = _jo(OUT / "plan.json")
    jobs = L["jobs"]
    run = [v for v in jobs.values() if v.get("state") == "running"]
    done = [v for v in jobs.values() if v.get("state") == "done"]
    dec = 0
    for t in (OUT / "runs").glob("*/s*/run.json") if (OUT / "runs").exists() else []:
        r = _j(t)
        dec += max([int(k) for k in r["checkpoints"]] or [0])
    wk = {}
    for f in (OUT / "workers").glob("*.json") if (OUT / "workers").exists() else []:
        wk[f.stem] = _j(f)
    sd = _jo(OUT / "decisions" / "screening_threshold.json")
    fs = _jo(OUT / "decisions" / "full_budget_selection.json")
    fn = _jo(OUT / "decisions" / "finalists.json")
    trials = L["trials"]
    best = sorted(((t.get("screen_score"), n) for n, t in trials.items() if t.get("screen_score") is not None),
                  key=lambda x: (-x[0], int(x[1][1:])))[:5]
    out = {"plan": bool(p), "jobs_done": len(done), "jobs_running": [v["key"] for v in run],
           "configurations": len(trials), "tpe_asked": L.get("tpe_asked", 0),
           "decisions_checkpointed": dec, "screening_threshold": sd and sd["threshold"],
           "full_budget_selection": fs and fs["by_screening"], "finalists": fn and fn["finalists"],
           "top5_screening": best, "workers": {k: {"state": v.get("state"), "job": (v.get("job") or {}).get("key"),
                                                    "utc": v["utc"]} for k, v in wk.items()},
           "finished": all_done(L)}
    if not as_json:
        print(f"PPO study ppo_study_v1  ({now()[:19]} UTC)")
        print(f"  configurations: {out['configurations']} / 96   TPE asked: {out['tpe_asked']} / 64")
        print(f"  jobs done: {out['jobs_done']}   running: {', '.join(out['jobs_running']) or '-'}")
        print(f"  decisions in checkpoints: {dec:,}")
        print(f"  screening threshold: {out['screening_threshold'] or 'not decided yet'}")
        print(f"  12 more to full budget: {out['full_budget_selection'] or '-'}")
        print(f"  finalists: {out['finalists'] or '-'}")
        print("  top screening (July PnL USDC): " + ", ".join(f"{n} {s:+.2f}" for s, n in best))
        for k, v in out["workers"].items():
            print(f"  worker {k}: {v['state']} {v['job'] or ''} (heartbeat {v['utc'][11:19]})")
        print(f"  finished: {out['finished']}")
    return out


# ========================================================================================== bench
def bench(log=print) -> dict:
    """Light and heavy configuration: rollout collection, network updates and replay, alone (one process)."""
    import torch
    from . import ppo_eval as EV
    from . import ppo_train as T
    rt = Runtime(log=log)
    tab, _ = rt.tab(37)
    light = {"actor": {"family": "mlp", "window": 1, "units": [64], "act": "tanh"},
             "critic": {"family": "mlp", "window": 1, "units": [64], "act": "tanh"}}
    heavy = {"actor": {"family": "transformer", "window": 120, "blocks": 2, "width": 192, "heads": 8, "ffn": 4,
                       "head_layers": 1, "head_units": 256, "head_act": "gelu"},
             "critic": {"family": "gru", "window": 120, "layers": 2, "hidden": 192, "head_layers": 1,
                        "head_units": 256, "head_act": "gelu"}}
    ppo = {"lr_actor": 3e-4, "lr_critic": 3e-4, "gamma": 0.999, "gae_lambda": 0.95, "entropy_coef": 0.01,
           "clip_epsilon": 0.2, "critic_loss": "smooth_l1", "critic_coef": 1.0, "value_clip": None, "num_envs": 1024,
           "rollout_len": 60, "ppo_epochs": 4, "minibatch": 4096, "adv_norm": "both", "grad_clip": 1.0,
           "weight_decay": 0.0, "optimizer": "adam", "beta1": 0.9, "beta2": 0.999, "adam_eps": 1e-8}
    res = {}
    cases = {"light_B1024_H60_E4": (light, {}), "light_B128_H16_E1": (light, {"num_envs": 128, "rollout_len": 16,
                                                                             "ppo_epochs": 1, "minibatch": 512}),
             "light_B2048_H240_E8": (light, {"num_envs": 2048, "rollout_len": 240, "ppo_epochs": 8, "minibatch": 8192}),
             "heavy_B1024_H60_E4": (heavy, {}), "heavy_B2048_H240_E8": (heavy, {"num_envs": 2048, "rollout_len": 240,
                                                                                "ppo_epochs": 8, "minibatch": 8192})}
    for name, (net, upd) in cases.items():
        P = {**net, "ppo": {**ppo, **upd}}
        B, H = P["ppo"]["num_envs"], P["ppo"]["rollout_len"]
        N = B * H * max(2, 245760 // (B * H))
        d = OUT / "tmp" / "bench" / name
        d.mkdir(parents=True, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        tr = T.Trainer(P, 37, d, tab, rt.rows, rt.env, rt.frags, rt.threads, rt.dev, log=log, n_dev=rt.rows.n_dev)
        tr.train_to(B * H, {})                    # warm-up (first markets, cuDNN, allocator)
        t0 = time.perf_counter()
        tm0 = dict(tr.timing)
        tr.train_to(N, {N: d / "c.pt"})
        wall = time.perf_counter() - t0
        tm = {k: round(tr.timing[k] - tm0[k], 2) for k in tr.timing}
        t1 = time.perf_counter()
        e = EV.evaluate_ckpt(d / "c.pt", tab, rt.segs, rt.env, rt.rows, rt.dev, threads=4)
        res[name] = {"decisions": N - B * H, "wall_s": round(wall, 2), "decisions_per_s": round((N - B * H) / wall, 1),
                     **tm, "micro": tr.micro, "cuda_max_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                     "rss_gb": round(tr.proc.memory_info().rss / 2**30, 2), "replay_s": round(time.perf_counter() - t1, 1),
                     "replay_steps": e["steps"], "est_hours_6M_train": round(FULL / ((N - B * H) / wall) / 3600, 2)}
        log(json.dumps({"bench": name, **res[name]}))
        del tr
        torch.cuda.empty_cache()
    _jw({"cases": res, "engine_threads": rt.threads, "utc": now(),
         "gpu": torch.cuda.get_device_name(0)}, OUT / "bench.json")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.ppo_study")
    ap.add_argument("cmd", choices=["plan", "worker", "status", "bench"])
    ap.add_argument("--id", default="w0")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    log = lambda m: print(m, flush=True)  # noqa: E731
    if a.cmd == "plan":
        p = plan()
        print(json.dumps({"calibration": p["calibration"]["trials"], "n_train_fragments": p["n_train_fragments"],
                          "segments_in_training_range": p["segments_in_training_range"]}, indent=1))
    elif a.cmd == "worker":
        worker(a.id, log=log)
    elif a.cmd == "status":
        s = status(as_json=a.json)
        if a.json:
            print(json.dumps(s, indent=1))
    elif a.cmd == "bench":
        from trilevel_v1.featgen.campaign4 import high_qos
        high_qos()
        bench(log=log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
