"""Sequential soft feature selection v5 (docs/feature_generators_soft_v5_contract.md §7-§9; instruction 2026-11-14
sections 9, 10, 12, 13).

    for each soft_teacher_id:
        S = BASE25
        for generation = 1..n_generations:
            for generator in the fixed order:
                freeze S; F0 / D_X per fold (cached by the real S / teacher / fold / metric parameters)
                new study (teacher, generation, generator, hash S, metric): TPE until `budget` unique valid
                evaluations of the common CV score; choose max over EMPTY_ADD (score 0) and the valid evaluations
                (tie with 0 -> EMPTY_ADD); a winning configuration adds its whole output set Z to S

Evaluator: one thread pool (the only Python-level parallelism; numba kernels release the GIL): a generation task per
configuration, then one task per fold; results are assembled in the main thread and told to TPE in proposal order
after the batch is closed (worker count never changes proposals or results). Checkpoints (atomic JSON): the study
(batches with proposals written BEFORE evaluation, finished evaluations, status) and the sequence (steps, decisions,
accepted configurations, S hashes). A restart replays the stored batches through TPE (proposal keys compared)."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import gen3, metric5, opt4, tpe3

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "configs" / "feature_generators_soft_v5.json"
STUDY5_VERSION = "study5-1.0"
SEQ5_VERSION = "seq5-1.0"
UTC = timezone.utc
FEATGEN_DIR = Path(__file__).resolve().parent
V5_SCORE_MODULES = ("gbdt5.py", "metric5.py", "select5.py", "gen3.py", "indicators.py", "profiles.py", "registry.py",
                    "ma.py", "state.py", "opt4.py", "tpe3.py")


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def gen_config() -> dict:
    return gen3.config()


def module_hash() -> str:
    h = hashlib.sha1()
    for m in sorted(V5_SCORE_MODULES):
        h.update(m.encode())
        h.update((FEATGEN_DIR / m).read_bytes().replace(b"\r\n", b"\n"))
    from trilevel_v1 import base25
    h.update(Path(base25.__file__).read_bytes().replace(b"\r\n", b"\n"))
    from hlhist.array_cache import v5_module_hash
    return v5_module_hash(h.hexdigest()[:16])


def atomic_json(obj, path: Path) -> None:
    from hlhist.io import atomic_write_json
    atomic_write_json(obj, Path(path))


def now() -> str:
    return datetime.now(UTC).isoformat()


def high_qos() -> None:
    """Opt out of Windows EcoQoS for this compute process (featgen.campaign4.high_qos)."""
    try:
        from .campaign4 import high_qos as hq
        hq()
    except Exception:   # non-Windows / API missing: recorded by the caller's log only
        pass


# ------------------------------------------------------------------------------------------------ features
class FeatureStore5:
    """Target-independent generated columns on the development rows (Parquet, float64), keyed by data key + generator
    canonical form (semantics included). Used for the accepted configurations (BASE+), not for every candidate."""

    def __init__(self, root: Path, data_key: str):
        self.root = Path(root)
        self.data_key = data_key

    def path(self, family, params) -> Path:
        k = metric5.sha({"data": self.data_key, "canonical": gen3.canonical(family, params), "dtype": "float64",
                         "anchor_row": 0})
        return self.root / f"{family}_{gen3.key(family, params)}_{k}.parquet"

    def get(self, family, params, cols: dict) -> np.ndarray:
        p = self.path(family, params)
        names = gen3.column_names(family, params)
        if p.exists():
            df = pl.read_parquet(p)
            if df.columns != names or df.height != cols["close"].shape[0]:
                raise RuntimeError(f"feature store entry {p.name} does not match its spec")
            return df.to_numpy().astype(np.float64)
        x = gen3.make(family, params).run(cols)
        p.parent.mkdir(parents=True, exist_ok=True)
        from hlhist.io import atomic_write_parquet
        atomic_write_parquet(pl.DataFrame({n: x[:, j] for j, n in enumerate(names)}), p)
        return x


# ------------------------------------------------------------------------------------------------ evaluator
class Evaluator:
    """Parallel evaluation of configurations on one Stage: generation task, then one task per fold."""

    def __init__(self, stage: metric5.Stage, cols: dict, pool: ThreadPoolExecutor, workers: int, log=print):
        self.stage = stage
        self.cols = cols
        self.pool = pool
        self.workers = workers
        self.log = log
        self.inflight = max(2, workers // 2)      # configurations generated at once (bounds RAM of Z)

    def _gen(self, family, params):
        t0 = time.perf_counter()
        Z = np.ascontiguousarray(gen3.make(family, params).run(self.cols), dtype=np.float64)
        return Z, time.perf_counter() - t0

    def run(self, items: list[dict], on_config=None) -> dict:
        """items [{key, family, params}] -> {key: record}; record = metric5 assemble + timings, or an error."""
        out: dict = {}
        queue = list(items)
        gens: dict = {}
        folds: dict = {}
        parts: dict = {}
        meta: dict = {}
        t_batch = time.perf_counter()
        nf = len(self.stage.folds)
        while queue or gens or folds:
            while queue and len(gens) + len({k for k in parts}) < self.inflight:
                it = queue.pop(0)
                meta[it["key"]] = {"t0": time.perf_counter()}
                gens[self.pool.submit(self._gen, it["family"], it["params"])] = it
            done, _ = wait(list(gens) + list(folds), return_when=FIRST_COMPLETED)
            for f in done:
                if f in gens:
                    it = gens.pop(f)
                    k = it["key"]
                    try:
                        Z, tg = f.result()
                    except Exception as ex:
                        out[k] = {"status": "GENERATOR_ERROR", "error": repr(ex)[:500],
                                  "trace": traceback.format_exc()[-1500:], "score": None}
                        if on_config:
                            on_config(k, out[k])
                        continue
                    meta[k].update(gen_s=tg, z_columns=int(Z.shape[1]))
                    nonfinite = int(np.isinf(Z).sum())
                    meta[k]["z_inf_values"] = nonfinite
                    parts[k] = []
                    for fi in range(nf):
                        folds[self.pool.submit(self.stage.evaluate_fold, fi, Z)] = k
                else:
                    k = folds.pop(f)
                    try:
                        parts[k].append(f.result())
                    except Exception as ex:
                        parts.pop(k, None)
                        out[k] = {"status": "EVAL_ERROR", "error": repr(ex)[:500],
                                  "trace": traceback.format_exc()[-1500:], "score": None}
                        for ff in [x for x, kk in folds.items() if kk == k]:
                            folds.pop(ff)
                        if on_config:
                            on_config(k, out[k])
                        continue
                    if len(parts[k]) == nf:
                        r = self.stage.assemble(parts.pop(k))
                        r.update(meta[k])
                        r["seconds"] = time.perf_counter() - meta[k]["t0"]
                        r.pop("t0", None)
                        out[k] = r
                        if on_config:
                            on_config(k, r)
        return {"records": out, "wall_s": time.perf_counter() - t_batch}


# ------------------------------------------------------------------------------------------------ study
def study_seed(base_seed: int, identity: dict) -> int:
    h = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).digest()
    return tpe3._seed(int(base_seed), int.from_bytes(h[:4], "little"))


def run_study(stage: metric5.Stage, evaluator: Evaluator, family: str, identity: dict, budget: int, path: Path,
              cfg: dict, gcfg: dict, log=print, stop_flag=None) -> dict:
    """TPE study until `budget` unique valid evaluations; checkpointed / resumable; returns the study record with the
    decision (EMPTY_ADD or the winning configuration)."""
    path = Path(path)
    opt = cfg["flow"]["optimizer"]
    tcfg = dict(gcfg)
    tcfg["optimizers"] = dict(gcfg["optimizers"], shared_start=int(opt["n_startup"]),
                              tpe=dict(gcfg["optimizers"]["tpe"], n_startup=int(opt["n_startup"]),
                                       batch=int(opt["batch"])))
    seed = study_seed(int(opt["base_seed"]), identity)
    key = metric5.sha({"identity": identity, "scope": stage.scope, "seed": seed, "budget": int(budget),
                       "tpe": tcfg["optimizers"]["tpe"], "space": gcfg["domains"]["families"][family],
                       "fixed": gcfg["domains"].get("fixed", {}).get(family, {}), "version": STUDY5_VERSION})
    if path.exists():
        rec = json.loads(path.read_text())
        if rec["study_key"] != key:
            raise RuntimeError(f"{path}: study key {rec['study_key']} != {key}: refusing to mix")
        if rec["status"] == "COMPLETE":
            return rec
    else:
        rec = {"study_key": key, "version": STUDY5_VERSION, "identity": identity, "family": family, "seed": seed,
               "budget": int(budget), "scope": stage.scope, "metric_key": stage.key, "f0_key": stage.f0_key,
               "base_plus_hash": stage.bp_hash, "x_columns": stage.kx, "shifts": stage.shifts,
               "shift_material": stage.shift_material, "L_control": stage.L_control, "n_eval": stage.n_eval,
               "stage_folds": stage.summary()["folds"], "batches": [], "evals": {}, "status": "RUNNING",
               "wall_s": 0.0, "sessions": 0, "workers": [], "created_at": now()}
    rec["sessions"] += 1
    rec["workers"].append(evaluator.workers)
    t_sess = time.perf_counter()
    wall0 = float(rec["wall_s"])
    last = [time.perf_counter()]

    def save(force=False):
        if force or time.perf_counter() - last[0] > 5.0:
            rec["wall_s"] = wall0 + time.perf_counter() - t_sess
            atomic_json(rec, path)
            last[0] = time.perf_counter()

    m = opt4.make("tpe", family, tcfg, seed)
    pending = None
    for b in rec["batches"]:
        props = m.propose()
        if [p["key"] for p in props] != [p["key"] for p in b["proposals"]]:
            raise RuntimeError(f"{path}: replay of batch {b['b']} proposes other configurations")
        if b["status"] == "TOLD":
            m.tell(props, b["values"])
        else:
            pending = (b, props)

    def n_valid():
        return sum(1 for e in rec["evals"].values() if e.get("score") is not None)
    stall = float(opt["stall_factor"])
    while True:
        if stop_flag is not None and stop_flag.is_set():
            rec["status"] = "PARTIAL"
            save(True)
            return rec
        if n_valid() >= budget and pending is None:
            break
        n_prop = sum(len(x["proposals"]) for x in rec["batches"])
        if pending is None and n_prop >= stall * budget:
            rec["status"] = "STALLED"
            rec["stalled"] = {"proposals": n_prop, "n_valid": n_valid(), "budget": budget, "factor": stall,
                              "reason": "stall factor x budget proposals without reaching the budget of unique valid "
                                        "evaluations"}
            save(True)
            return rec
        if pending is None:
            t0 = time.perf_counter()
            props = m.propose()
            b = {"b": len(rec["batches"]), "proposals": [{k: p[k] for k in ("key", "raw", "params", "reject", "mode",
                                                                              "number") if k in p} for p in props],
                 "status": "PENDING", "propose_s": time.perf_counter() - t0}
            rec["batches"].append(b)
            save(True)                                       # the plan of the batch is stored before evaluation
            pending = (b, props)
        b, props = pending
        earlier = {k for k, e in rec["evals"].items() if e["batch"] < b["b"]}
        nv0 = sum(1 for k in earlier if rec["evals"][k].get("score") is not None)
        cands, seen = [], set()
        for p in props:
            if p["reject"] or p["key"] in earlier or p["key"] in seen:
                continue
            seen.add(p["key"])
            cands.append(p)
        order = {p["key"]: len(earlier) + i for i, p in enumerate(cands)}
        over = []
        while True:
            sel, cnt = [], nv0
            for p in cands:
                if cnt >= budget:
                    break
                sel.append(p)
                e = rec["evals"].get(p["key"])
                cnt += 1 if (e is None or e.get("score") is not None) else 0
            over = [p["key"] for p in cands[len(sel):]]
            need = [p for p in sel if p["key"] not in rec["evals"]]
            if not need:
                break

            def on_config(k, r, b=b):
                rec["evals"][k] = dict(compact(r), order=order[k], batch=b["b"],
                                       params=next(p["params"] for p in props if p["key"] == k), t_done=now())
                save()
            res = evaluator.run([{"key": p["key"], "family": family, "params": p["params"]} for p in need],
                                on_config=on_config)
            b.setdefault("eval_wall_s", []).append(res["wall_s"])
        if over:
            b["over_budget"] = over
            b["status"] = "CLOSED_BUDGET"
            pending = None
            save(True)
            break
        values = [None if p["reject"] else rec["evals"].get(p["key"], {}).get("score") for p in props]
        m.tell(props, values)
        b.update(status="TOLD", values=values,
                 duplicates=sum(1 for p in props if not p["reject"] and p["key"] not in order),
                 rejected=sum(1 for p in props if p["reject"]))
        pending = None
        save(True)
    rec["decision"] = decide(rec)
    rec["status"] = "COMPLETE"
    rec["n_valid"] = n_valid()
    rec["completed_at"] = now()
    save(True)
    return rec


def compact(r: dict) -> dict:
    keep = ("status", "score", "s", "penalty", "L", "L_control", "dL", "mean_ce", "mean_ce_control", "n_eval",
            "folds", "z_cols_used", "gen_s", "z_columns", "seconds", "fold_seconds", "error", "z_inf_values")
    return {k: r[k] for k in keep if k in r}


def decide(rec: dict) -> dict:
    """max over EMPTY_ADD (score 0) and the valid evaluations; tie with 0 -> EMPTY_ADD; ties among configurations ->
    earliest unique evaluation (proposal order)."""
    ok = [(k, e) for k, e in rec["evals"].items() if e.get("score") is not None]
    if not ok:
        return {"choice": "EMPTY_ADD", "reason": "no valid evaluation", "best_score": None}
    k, e = max(ok, key=lambda ke: (ke[1]["score"], -ke[1]["order"]))
    if e["score"] > 0.0:
        return {"choice": "CONFIG", "key": k, "params": e["params"], "score": e["score"], "s": e["s"],
                "z_columns": e.get("z_columns"), "best_score": e["score"]}
    return {"choice": "EMPTY_ADD", "reason": "best valid score <= 0", "best_score": e["score"], "best_key": k}


# ------------------------------------------------------------------------------------------------ sequence
class BasePlusColumns:
    """Append-only column blocks for Stage. A column is fingerprinted once per sequence session."""

    def __init__(self, base: np.ndarray, names: list[str]):
        self.n_rows = base.shape[0]
        self.columns: list[np.ndarray] = []
        self.names: list[str] = []
        self.hashes: list[str] = []
        self.append(base, names)

    @property
    def shape(self) -> tuple[int, int]:
        return self.n_rows, len(self.columns)

    def append(self, block: np.ndarray, names: list[str]) -> None:
        if block.shape != (self.n_rows, len(names)):
            raise ValueError("BASE+ block shape differs from its grid or columns")
        block = np.asarray(block, dtype=np.float64)
        columns = [block[:, j] for j in range(block.shape[1])]
        hashes = [metric5.col_hash(column) for column in columns]
        self.columns.extend(columns)
        self.names.extend(names)
        self.hashes.extend(hashes)

    def __getitem__(self, index):
        rows, col = index
        return self.columns[col][rows]


class Sequence:
    """Two (configurable) generations over the fixed generator order for one teacher; resumable."""

    def __init__(self, sid: str, dev: metric5.SoftDev, cfg: dict, out: Path, workers: int, budget: int | dict[str, int],
                 n_generations: int | None = None, log=print, registry: dict | None = None,
                 teacher: metric5.Teacher | None = None, *, generator_cfg: dict | None = None):
        self.sid = sid
        self.dev = dev
        self.cfg = cfg
        self.gcfg = gen_config() if generator_cfg is None else generator_cfg
        self.generator_config_hash = None if generator_cfg is None else metric5.sha(generator_cfg)
        self.out = Path(out)
        self.workers = int(workers)
        self.budget = {k: int(v) for k, v in budget.items()} if isinstance(budget, dict) else int(budget)
        self.ng = int(n_generations or cfg["flow"]["n_generations"])
        self.log = log
        self.teacher = teacher or metric5.Teacher(sid, dev, cfg, registry=registry)
        self.store = FeatureStore5(ROOT / cfg["output"]["features"], dev.data_key)
        self.cache = ROOT / cfg["output"]["cache"]
        self.state_path = self.out / "sequence.json"
        self._block_keys: tuple = ()
        self._blocks: BasePlusColumns | None = None

    def _feature_block(self, a):
        z = self.store.get(a["family"], a["params"], self.dev.cols)
        if z.shape[1] != len(a["columns"]):
            raise RuntimeError(f"accepted {a['key']}: {z.shape[1]} columns != {len(a['columns'])}")
        return z

    def _x(self, accepted):
        parts, names = [self.dev.base_x], list(self.dev.base_names)
        for a in accepted:
            parts.append(self._feature_block(a))
            names += list(a["columns"])
        return np.ascontiguousarray(np.column_stack(parts)), names

    def base_plus(self, accepted) -> BasePlusColumns:
        """Load missing accepted blocks, or rebuild when asked for a different prefix."""
        keys = tuple((a["family"], a["key"], tuple(a["columns"])) for a in accepted)
        if self._blocks is None or keys[:len(self._block_keys)] != self._block_keys:
            self._blocks = BasePlusColumns(self.dev.base_x, list(self.dev.base_names))
            self._block_keys = ()
        for a, key in zip(accepted[len(self._block_keys):], keys[len(self._block_keys):]):
            self._blocks.append(self._feature_block(a), a["columns"])
            self._block_keys += (key,)
        return self._blocks

    def run(self, stop_flag=None) -> dict:
        cfg = self.cfg
        order = cfg["flow"]["order"]
        ident = {"cfg": metric5.sha({k: cfg[k] for k in ("mode", "teacher", "base", "cv", "loss", "reference",
                                                       "correction", "score", "flow")}),
                 "teacher": self.teacher.signature, "budget": self.budget, "generations": self.ng,
                 "order": order, "version": SEQ5_VERSION}
        if self.generator_config_hash is not None:
            ident["generator_cfg"] = self.generator_config_hash
        if self.state_path.exists():
            seq = json.loads(self.state_path.read_text())
            if seq["identity"] != ident:
                raise RuntimeError(f"{self.state_path}: identity differs from the current run: refusing to mix")
        else:
            seq = {"identity": ident, "soft_teacher_id": self.sid, "steps": [], "accepted": [], "status": "RUNNING",
                   "created_at": now(), "module_hash": module_hash(), "data_key": self.dev.data_key}
        seq.setdefault("module_hash_sessions", []).append(module_hash())
        pool = ThreadPoolExecutor(max_workers=self.workers)
        stage = None
        try:
            for g in range(1, self.ng + 1):
                for fam in order:
                    sk = f"g{g}_{fam}"
                    if any(s["step"] == sk and s["status"] == "COMPLETE" for s in seq["steps"]):
                        continue
                    base_plus = self.base_plus(seq["accepted"])
                    if stage is None or stage.names != base_plus.names:
                        stage = metric5.Stage(self.teacher, base_plus, base_plus.names, cfg, cache_dir=self.cache,
                                              x_hashes=list(base_plus.hashes), log=self.log, pool=pool)
                    identity = {"teacher": self.sid, "generation": g, "generator": fam,
                                "base_plus_hash": stage.bp_hash, "metric_key": stage.key}
                    stage.set_shifts({"base_seed": int(cfg["score"]["base_seed"]), "generation": g,
                                      "generator": fam})
                    ev = Evaluator(stage, self.dev.cols, pool, self.workers, log=self.log)
                    t0 = time.perf_counter()
                    bud = self.budget if isinstance(self.budget, int) else int(self.budget[fam])
                    rec = run_study(stage, ev, fam, identity, bud, self.out / "studies" / f"{sk}.json", cfg,
                                    self.gcfg, log=self.log, stop_flag=stop_flag)
                    if rec["status"] != "COMPLETE":
                        seq["status"] = rec["status"]
                        atomic_json(seq, self.state_path)
                        return seq
                    d = rec["decision"]
                    step = {"step": sk, "generation": g, "generator": fam, "study_key": rec["study_key"],
                            "base_plus_hash_before": stage.bp_hash, "x_columns_before": stage.kx,
                            "decision": d["choice"], "best_score": d.get("best_score"), "n_valid": rec["n_valid"],
                            "duplicates": sum(b.get("duplicates", 0) for b in rec["batches"]),
                            "rejected": sum(b.get("rejected", 0) for b in rec["batches"]),
                            "failed": sum(1 for e in rec["evals"].values() if e.get("score") is None),
                            "study_wall_s": rec["wall_s"], "stage_timing": stage.timing,
                            "session_s": time.perf_counter() - t0, "status": "COMPLETE", "t": now()}
                    if d["choice"] == "CONFIG":
                        cols = gen3.column_names(fam, d["params"])
                        acc = {"generation": g, "generator": fam, "family": fam, "key": d["key"],
                               "params": d["params"], "columns": cols, "score": d["score"], "s": d["s"],
                               "study_key": rec["study_key"], "base_plus_hash_before": stage.bp_hash}
                        seq["accepted"].append(acc)
                        step["accepted_key"] = d["key"]
                        step["columns_added"] = len(cols)
                    else:
                        step["columns_added"] = 0
                    seq["steps"] = [s for s in seq["steps"] if s["step"] != sk] + [step]
                    atomic_json(seq, self.state_path)
                    if d["choice"] == "CONFIG":
                        from hlhist.array_cache import retire_npz
                        retire_npz(self.cache, stage.f0_key, log=self.log)
                    self.log(f"{self.sid} {sk}: {d['choice']} best {d.get('best_score')} "
                             f"(+{step['columns_added']} cols, study {rec['wall_s']:.0f}s)")
            seq["status"] = "COMPLETE"
            seq["completed_at"] = now()
            atomic_json(seq, self.state_path)
            if stage is not None:
                from hlhist.array_cache import retire_npz
                retire_npz(self.cache, stage.f0_key, log=self.log)
            return seq
        finally:
            pool.shutdown(wait=True)
