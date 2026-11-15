"""Market trial of the rule-witness gain on the frozen pool of 72 configurations (instruction
TRILEVELOPTTRADER_PROBA_METRYKI_NA_72_KONFIGURACJACH.md; config configs/feature_rule_gain_trial_v1.json).

Inputs are taken from the previous comparison (featgen/mcmp_real.py): its plan.json / samples.npz (pool, subset,
teachers, contexts, masks, fold samples, shifts), the repaired input and BASE25 `base-2.1-mc` (repair seed 37) and
the feature store. Nothing of that plan is changed; this module writes its own plan (before the first evaluation)
and its own bank under data/results/featgen/rule_gain_trial (git-ignored):

    plan.json                        identifiers of inputs / samples, adapter, controls, planned counts
    bank/<variant>.jsonl             one line per teacher / context / item with the per-fold sums (resumable)
    timing/prep.jsonl                preparation of every fold context (X and q part, shared by all items)
    reference.json, costs.json, checks.json

Every item of a (teacher, context, sample, fold) starts from the identical BASE+ and the identical minutes; the
result of one item never changes another. No TPE / search / selection, no Student."""
from __future__ import annotations

import gc
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np

from . import gen3, mcmp, rwg, rwg_adapter

ROOT = mcmp.ROOT
CONFIG = ROOT / "configs" / "feature_rule_gain_trial_v1.json"
VERSION = "rwg-trial-1.0"


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def out_root(cfg=None) -> Path:
    cfg = cfg or load_config()
    return ROOT / cfg["output"]["root"]


# ------------------------------------------------------------------------------------------------ fold context
def split_rows(train: np.ndarray, val: np.ndarray) -> dict:
    """Discovery = first half of the time-sorted train sample, estimation = the rest (even), validation as stored."""
    tr = np.sort(np.asarray(train, np.int64))
    na = tr.size // 2
    b = tr[na:]
    if b.size % 2:
        b = b[:-1]
    return {"a": tr[:na], "b": b, "c": np.asarray(val, np.int64)}


class FoldCtx:
    """One (context X, teacher q, fold sample): adapter of X, X part and q part of the engine, shifted rows."""

    def __init__(self, X: np.ndarray, names: list[str], q: np.ndarray, fold: dict, shifts: list[int],
                 categorical=("day_of_week",)):
        t0 = time.perf_counter()
        self.fold = int(fold["fold"])
        r = split_rows(fold["train"], fold["val"])
        self.a, self.b, self.c = r["a"], r["b"], r["c"]
        self.shifts = [int(d) for d in shifts]
        self.srows = [mcmp.shifted_rows(self.c, fold["a"], fold["n_val"], d) for d in self.shifts]
        Xa = X[self.a]
        self.ax = rwg_adapter.Adapter(Xa, names, categorical)
        Xb, Xc = X[self.b], X[self.c]
        self.x_new_missing = self.ax.new_missing(Xb) + self.ax.new_missing(Xc)
        t1 = time.perf_counter()
        xp = rwg.XPrep(self.ax.transform(Xa), self.ax.transform(Xb), self.ax.transform(Xc))
        t2 = time.perf_counter()
        self.qp = rwg.QPrep(xp, np.ascontiguousarray(q[self.a]), np.ascontiguousarray(q[self.b]),
                            np.ascontiguousarray(q[self.c]))
        xp.D0a = xp.D0b = xp.D0c = None                       # only the enriched designs are needed from here on
        t3 = time.perf_counter()
        self.timing = {"fold": self.fold, "adapter_s": t1 - t0, "x_s": t2 - t1, "q_s": t3 - t2,
                       "x_encoded": self.ax.k, "design_columns": self.qp.design_columns,
                       "rows": [int(self.a.size), int(self.b.size), int(self.c.size)],
                       "x_adapter": dict(self.ax.stats), "x_new_missing": int(self.x_new_missing)}

    def eval(self, Z: np.ndarray, znames: list[str], categorical=()) -> dict:
        """One block Z (raw columns on the full minute grid) on this fold."""
        Za = Z[self.a]
        az = rwg_adapter.Adapter(Za, znames, categorical)
        ns = len(self.srows)
        if az.k == 0:
            st = "EMPTY_Z" if Z.shape[1] == 0 else "NO_TRAIN_VARIATION"
            return {"fold": self.fold, "status": st, "n": int(self.c.size), "g_sum": [0.0] * (ns + 1),
                    "g_mean": [0.0] * (ns + 1), "rules": 0, "z_adapter": dict(az.stats)}
        Zb, Zc = Z[self.b], Z[self.c]
        Zs = [Z[s] for s in self.srows]
        r = rwg.evaluate(self.qp, az.transform(Za), az.transform(Zb), az.transform(Zc),
                         [az.transform(z) for z in Zs])
        ru = r["rule"]
        ru["z_names"] = [az.names[i] for i in ru["z"]]
        ru["x_name"] = None if ru["x"] is None else self.ax.names[ru["x"]]
        r.update(fold=self.fold, z_encoded=az.k, z_adapter=dict(az.stats),
                 z_new_missing=int(az.new_missing(Zb) + az.new_missing(Zc) + sum(az.new_missing(z) for z in Zs)))
        return r


# ------------------------------------------------------------------------------------------------ market inputs
def col_hashes(M: np.ndarray, start: int) -> list[int]:
    return [hash(np.ascontiguousarray(M[start:, j]).tobytes()) for j in range(M.shape[1])]


class Market:
    """Inputs of the previous comparison, read without modification."""

    def __init__(self, cfg: dict):
        from . import mcmp_real, select5
        self.cfg = cfg
        self.old_cfg = mcmp.load_config()
        self.old_root = mcmp_real.out_root(self.old_cfg)
        self.old = json.loads((self.old_root / "plan.json").read_text())
        if self.old["plan_key"] != cfg["source_plan"]["plan_key"]:
            raise RuntimeError("the stored comparison plan is not the plan named in the config")
        self.warmup = int(self.old_cfg["cv"]["warmup_minutes"])
        t0 = time.perf_counter()
        self.data = mcmp_real.RealData(cfg["repair_seed"])
        self.load_s = time.perf_counter() - t0
        if self.data.data_key != cfg["source_plan"]["data_key_main"]:
            raise RuntimeError("repaired input / BASE25-mc differ from the stored plan (data key)")
        self.v5cfg = select5.load_config()
        self.samples = mcmp_real.load_samples(self.old_root)
        self._folds_from = mcmp_real.folds_from
        self.n = self.data.n
        self._t = {}
        self.cmap = {c["key"]: c for c in self.old["pool"]["candidates"]}
        self.categorical = tuple(self.old_cfg["encoding"]["categorical"])

    def teacher(self, sid: str):
        if sid not in self._t:
            t = self.data.teacher(sid, self.v5cfg)
            if t.mask_hash != self.old["teachers"][sid]["mask_hash"]:
                raise RuntimeError(f"{sid}: evaluation mask differs from the stored plan")
            self._t[sid] = t
        return self._t[sid]

    def q(self, sid: str) -> np.ndarray:
        return self.teacher(sid).q

    def context(self, sid: str, cxid: str) -> dict:
        return next(c for c in self.old["teachers"][sid]["contexts"] if c["id"] == cxid)

    def X(self, sid: str, cxid: str):
        cx = self.context(sid, cxid)
        parts = [self.data.base_x] + [self.data.gen(c["family"], c["params"]) for c in cx["configs"]]
        X = np.ascontiguousarray(np.column_stack(parts))
        names = list(self.data.base_names) + [n for c in cx["configs"]
                                              for n in gen3.column_names(c["family"], c["params"])]
        if X.shape[1] != cx["columns"]:
            raise RuntimeError(f"{sid} {cxid}: {X.shape[1]} columns != plan {cx['columns']}")
        return X, names

    def Z(self, family: str, params: dict):
        return (np.ascontiguousarray(self.data.gen(family, params), dtype=np.float64),
                gen3.column_names(family, params))

    def folds(self, sid: str, seed: int, size: str) -> list[dict]:
        return self._folds_from(self.old, self.samples, sid, seed, size)

    def shifts(self, sid: str, cxid: str) -> dict:
        return {int(k): v for k, v in self.old["teachers"][sid]["shifts"][cxid].items()}

    def block_ids(self) -> list[tuple]:
        return [(sid, cx["id"]) for sid in self.old["teachers"] for cx in self.old["teachers"][sid]["contexts"]]


# ------------------------------------------------------------------------------------------------ controls
def repr_picks(names: list[str], eligible: list[int], draws: int) -> list[list[int]]:
    out = []
    for d in range(draws):
        rng = mcmp.rng_from({"rule": "rwg-ctl-repr-1.0", "columns": sorted(names), "draw": d})
        out.append([int(eligible[i]) for i in rng.choice(len(eligible), 3, replace=False)])
    return out


def noise_block(proc: str, block: int, n: int, k: int = 28) -> np.ndarray:
    """Noise independent of q and of the market; `arday` / `ar98` are stationary AR(1) processes per column."""
    rng = mcmp.rng_from({"rule": "rwg-ctl-noise-1.0", "process": proc, "block": int(block)})
    e = rng.standard_normal((n, k))
    if proc == "iid":
        return e
    from scipy.signal import lfilter
    phi = {"ar98": 0.98, "arday": 0.5 ** (1.0 / 1440.0)}[proc]
    e[1:] *= math.sqrt(1.0 - phi * phi)
    return np.ascontiguousarray(lfilter([1.0], [1.0, -phi], e, axis=0))


class _Last:
    """One-entry cache (noise blocks / candidate arrays are large and used by consecutive items)."""

    def __init__(self, fn):
        self.fn, self.key, self.val = fn, None, None

    def __call__(self, *key):
        if key != self.key:
            self.val = None
            self.val = self.fn(*key)
            self.key = key
        return self.val


# ------------------------------------------------------------------------------------------------ plan
def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def make_plan(log=print, market: Market | None = None) -> dict:
    """Everything fixed before the first market evaluation; verifies the stored inputs against their manifests."""
    from hlhist.io import atomic_write_json
    cfg = load_config()
    root = out_root(cfg)
    pf = root / "plan.json"
    if pf.exists():
        return json.loads(pf.read_text())
    root.mkdir(parents=True, exist_ok=True)
    m = market or Market(cfg)
    old = m.old
    sp = cfg["source_plan"]
    sha_s = mcmp.sha({k: mcmp.sha(v.tolist()) for k, v in sorted(m.samples.items())})
    if sha_s != old["samples_sha"]:
        raise RuntimeError("samples.npz differs from the stored plan")
    fam = {}
    for c in old["pool"]["candidates"]:
        fam[c["family"]] = fam.get(c["family"], 0) + 1
    if fam != sp["expected_pool"]:
        raise RuntimeError(f"pool {fam} != expected {sp['expected_pool']}")
    ctl = cfg["controls"]
    teachers, picks = {}, {}
    for sid in cfg["teachers"]:
        tp = old["teachers"][sid]
        t = m.teacher(sid)
        cols = [c["columns"] for c in tp["contexts"]]
        if cols != sp["expected_context_columns"][sid]:
            raise RuntimeError(f"{sid}: context columns {cols} != expected")
        teachers[sid] = {"mask_hash": t.mask_hash, "evaluated_minutes": int(t.mask.sum()), "edges": tp["edges"],
                         "contexts": [{"id": c["id"], "columns": c["columns"],
                                       "configs": [[x["family"], x["key"]] for x in c["configs"]]}
                                      for c in tp["contexts"]],
                         "shifts": tp["shifts"]}
        for cx in tp["contexts"]:
            X, names = m.X(sid, cx["id"])
            W = X[m.warmup:]
            elig = [j for j, nm in enumerate(names) if nm not in m.categorical
                    and np.isfinite(W[:, j]).all() and W[:, j].min() < W[:, j].max()]
            pk = repr_picks(names, elig, int(ctl["representation"]["draws"]))
            picks[f"{sid}|{cx['id']}"] = {"eligible": len(elig), "columns_sha": mcmp.sha(sorted(names)),
                                         "draws": [[names[j] for j in p] for p in pk]}
            del X, W
            gc.collect()
    subset = old["pool"]["subset"]
    fams = old["pool"]["candidates"]
    fixed = []
    for f in sp["expected_pool"]:
        fixed.append(next(k for k in subset if m.cmap[k]["family"] == f))
    members = {sid: [[c["family"], c["key"], c["params"], c["columns"]]
                     for c in old["teachers"][sid]["contexts"][-1]["configs"]] for sid in cfg["teachers"]}
    nb = len(m.block_ids())
    n_noise = len(ctl["noise"]["processes"]) * len(ctl["noise"]["widths"]) * int(ctl["noise"]["blocks"])
    n_width = len(fixed) * (len(ctl["width"]["duplication"])
                            + len(ctl["width"]["noise_padding"]) * int(ctl["width"]["padding_draws"]))
    counts = {"main_configurations": len(fams) * nb, "main_fold_scores": len(fams) * nb * 5,
              "main_values": len(fams) * nb * 5 * 4,
              "repeat_configurations": {v: len(subset) * nb for v in ("seed38", "seed39", "large")},
              "ctl_repr": 4 * int(ctl["representation"]["draws"]) * nb, "ctl_noise": n_noise * nb,
              "ctl_width": n_width * nb, "ctl_members": sum(len(v) for v in members.values()) * 3}
    plan = {"version": VERSION, "engine": rwg.VERSION, "adapter": rwg_adapter.VERSION,
            "config": "configs/feature_rule_gain_trial_v1.json", "config_sha": mcmp.sha(cfg),
            "source": {"plan_key": old["plan_key"], "samples_sha": sha_s, "data_key": m.data.data_key,
                       "pool_plan_key": old["pool"]["source_plan_key"], "reference_commit": sp["reference_commit"],
                       "head_commit_at_plan": git_head(), "inputs_checked": True},
            "warmup": m.warmup, "rows": int(m.n), "teachers": teachers,
            "pool": [{"family": c["family"], "key": c["key"], "params": c["params"], "columns": c["columns"]}
                     for c in fams],
            "subset": subset, "variants": cfg["variants"],
            "controls": {"repr_picks": picks, "fixed_candidates": fixed, "context_members": members,
                         "noise": ctl["noise"], "width": ctl["width"]},
            "counts": counts, "created_at": _now(), "written_before_results": True}
    plan["plan_key"] = mcmp.sha({k: plan[k] for k in ("engine", "adapter", "config_sha", "source", "teachers", "pool",
                                                       "subset", "variants", "controls")})
    atomic_write_json(plan, pf)
    log(f"rule-gain trial plan {plan['plan_key']} written (source plan {old['plan_key']})")
    return plan


def _now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


# ------------------------------------------------------------------------------------------------ bank
def bank_path(root: Path, v: str) -> Path:
    return root / "bank" / f"{v}.jsonl"


def bank_read(root: Path, v: str) -> list[dict]:
    p = bank_path(root, v)
    if not p.exists():
        return []
    seen = {}
    for line in p.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:                 # a line cut by an interruption: recomputed on resume
            continue
        seen[(r["teacher"], r["context"], r["config"])] = r
    return list(seen.values())


def bank_done(root: Path, v: str) -> set:
    return {(r["teacher"], r["context"], r["config"]) for r in bank_read(root, v)}


def bank_append(root: Path, v: str, recs: list[dict]) -> None:
    p = bank_path(root, v)
    p.parent.mkdir(parents=True, exist_ok=True)
    cut = p.exists() and p.stat().st_size > 0 and not p.read_bytes().endswith(b"\n")
    with open(p, "a", encoding="utf-8") as fh:
        if cut:                                      # a line cut by an interruption must not swallow the next record
            fh.write("\n")
        for r in recs:
            fh.write(json.dumps(r) + "\n")
        fh.flush()


# ------------------------------------------------------------------------------------------------ runner
class Trial:
    """Shared fold contexts of one sample (seed, size) + evaluation of items; `src` gives X / q / folds / shifts."""

    def __init__(self, src, root: Path, plan: dict, log=print):
        self.src, self.root, self.plan, self.log = src, root, plan, log
        self.sample = None
        self.blocks = {}

    def block(self, sid: str, cxid: str, sample: tuple) -> dict:
        if sample != self.sample:
            self.blocks.clear()
            gc.collect()
            self.sample = sample
        key = (sid, cxid)
        if key not in self.blocks:
            t0 = time.perf_counter()
            X, names = self.src.X(sid, cxid)
            t1 = time.perf_counter()
            q = self.src.q(sid)
            sh = self.src.shifts(sid, cxid)
            folds = [FoldCtx(X, names, q, f, sh[f["fold"]], self.src.categorical)
                     for f in self.src.folds(sid, *sample)]
            t2 = time.perf_counter()
            pk = self.plan["controls"]["repr_picks"].get(f"{sid}|{cxid}", {"draws": []})
            need = sorted({n for d in pk["draws"] for n in d})
            blk = {"teacher": sid, "context": cxid, "columns": int(X.shape[1]), "names": names, "folds": folds,
                   "xhash": set(col_hashes(X, self.src.warmup)),
                   "ctl": {n: np.ascontiguousarray(X[:, names.index(n)]) for n in need}}
            self.blocks[key] = blk
            with open(self._prep_file(), "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"teacher": sid, "context": cxid, "columns": blk["columns"],
                                     "seed": sample[0], "size": sample[1], "context_build_s": t1 - t0,
                                     "folds_s": t2 - t1, "folds": [f.timing for f in folds], "t": _now()}) + "\n")
            del X
            gc.collect()
        return self.blocks[key]

    def _prep_file(self) -> Path:
        p = self.root / "timing" / "prep.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def eval_item(self, blk: dict, item: dict, variant: str) -> dict:
        per, tz, te = [], 0.0, 0.0
        zc = None
        in_x = None
        for fc in blk["folds"]:
            t0 = time.perf_counter()
            Z, zn = item["z"](blk, fc)
            t1 = time.perf_counter()
            per.append(fc.eval(Z, zn))
            te += time.perf_counter() - t1
            tz += t1 - t0
            zc = int(Z.shape[1])
            if in_x is None and item.get("static", True):
                in_x = sum(1 for h in col_hashes(Z, self.src.warmup) if h in blk["xhash"])
        rec = {"variant": variant, "teacher": blk["teacher"], "context": blk["context"],
               "context_columns": blk["columns"], "config": item["id"], "family": item["family"],
               "kind": item["kind"], "z_columns": zc, "columns_in_x": in_x,
               "in_context": bool(item.get("in_context", {}).get((blk["teacher"], blk["context"]), False)),
               "folds": per, "eval_s": te, "make_s": tz, **item.get("meta", {}), **rwg.combine(per)}
        return rec

    def run(self, variant: str, items: list[dict], sample: tuple, stop_after: int | None = None) -> int:
        done = bank_done(self.root, variant)
        n_new = 0
        t0 = time.perf_counter()
        for it in items:
            ids = [b for b in self.src.block_ids() if it.get("teachers") is None or b[0] in it["teachers"]]
            need = [b for b in ids if (b[0], b[1], it["id"]) not in done]
            if not need:
                continue
            recs = [self.eval_item(self.block(sid, cx, sample), it, variant) for sid, cx in need]
            bank_append(self.root, variant, recs)
            n_new += len(recs)
            if stop_after is not None and n_new >= stop_after:
                raise KeyboardInterrupt("stopped for the resume test")
        self.log(f"  {variant}: {n_new} new evaluations in {time.perf_counter() - t0:.1f}s "
                 f"({len(bank_done(self.root, variant))} in the bank)")
        return n_new


# ------------------------------------------------------------------------------------------------ items
def items_pool(m: Market, keys: list[str]) -> list[dict]:
    zl = _Last(lambda k: m.Z(m.cmap[k]["family"], m.cmap[k]["params"]))
    inctx = {k: {(sid, cx["id"]): any(x["key"] == k for x in cx["configs"])
                 for sid in m.old["teachers"] for cx in m.old["teachers"][sid]["contexts"]} for k in keys}
    return [{"id": k, "family": m.cmap[k]["family"], "kind": "pool", "in_context": inctx[k],
             "z": (lambda blk, fc, k=k: zl(k))} for k in keys]


def items_repr(plan: dict) -> list[dict]:
    def make(kind, d):
        def z(blk, fc):
            names = plan["controls"]["repr_picks"][f"{blk['teacher']}|{blk['context']}"]["draws"][d]
            cols = [blk["ctl"][n] for n in names]
            ms = [rwg_adapter.center_scale(c[fc.a])[:2] for c in cols]
            sg = [np.where(c > m_, 1.0, -1.0) for c, (m_, _) in zip(cols, ms)]
            if kind == "copy":
                out = cols[0]
            elif kind == "square":
                out = ((cols[0] - ms[0][0]) / ms[0][1]) ** 2
            elif kind == "sign2":
                out = sg[0] * sg[1]
            else:
                out = sg[0] * sg[1] * sg[2]
            return out[:, None], [f"{kind}_d{d}"]
        return z
    return [{"id": f"{kind}_d{d}", "family": "CTL_REPR", "kind": kind, "static": False, "meta": {"draw": d},
             "z": make(kind, d)}
            for d in range(len(next(iter(plan["controls"]["repr_picks"].values()))["draws"]))
            for kind in ("copy", "square", "sign2", "sign3")]


def items_noise(plan: dict, n: int) -> list[dict]:
    nz = plan["controls"]["noise"]
    nb = _Last(lambda proc, b: noise_block(proc, b, n, int(nz["columns"])))
    out = []
    for proc in nz["processes"]:
        for b in range(int(nz["blocks"])):
            for w in nz["widths"]:
                out.append({"id": f"{proc}_w{w}_b{b}", "family": "CTL_NOISE", "kind": proc,
                            "meta": {"width": w, "block": b},
                            "z": (lambda blk, fc, proc=proc, b=b, w=w:
                                  (nb(proc, b)[:, :w], [f"noise{i}" for i in range(w)]))})
    return out


def items_width(plan: dict, m: Market) -> list[dict]:
    wd = plan["controls"]["width"]
    n = m.n
    nb = _Last(lambda b: noise_block("iid", b, n, int(plan["controls"]["noise"]["columns"])))
    zc = {k: m.Z(m.cmap[k]["family"], m.cmap[k]["params"]) for k in plan["controls"]["fixed_candidates"]}
    out = []
    for k in plan["controls"]["fixed_candidates"]:
        for r in wd["duplication"]:
            out.append({"id": f"{k}_dup{r}", "family": "CTL_WIDTH", "kind": "dup",
                        "meta": {"base": k, "base_family": m.cmap[k]["family"], "factor": r},
                        "z": (lambda blk, fc, k=k, r=r: (np.tile(zc[k][0], (1, r)),
                                                        [f"{nm}@{i}" for i in range(r) for nm in zc[k][1]]))})
    for d in range(int(wd["padding_draws"])):
        for k in plan["controls"]["fixed_candidates"]:
            for w in wd["noise_padding"]:
                out.append({"id": f"{k}_pad{w}_d{d}", "family": "CTL_WIDTH", "kind": "pad",
                            "meta": {"base": k, "base_family": m.cmap[k]["family"], "noise_columns": w, "draw": d},
                            "z": (lambda blk, fc, k=k, w=w, d=d:
                                  (np.column_stack([zc[k][0], nb(d)[:, :w]]),
                                   zc[k][1] + [f"noise{i}" for i in range(w)]))})
    return out


def items_members(plan: dict, m: Market) -> list[dict]:
    out = []
    for sid, mem in plan["controls"]["context_members"].items():
        zl = _Last(lambda f, key, sid=sid: m.Z(f, next(p for ff, kk, p, _ in plan["controls"]["context_members"][sid]
                                                         if (ff, kk) == (f, key))))
        for f, key, params, cols in mem:
            inctx = {(sid, cx["id"]): [f, key] in cx["configs"] for cx in plan["teachers"][sid]["contexts"]}
            out.append({"id": f"member_{f}_{key}", "family": f, "kind": "member", "teachers": [sid],
                        "in_context": inctx, "meta": {"key": key},
                        "z": (lambda blk, fc, f=f, key=key, zl=zl: zl(f, key))})
    return out


STEPS = ("main", "repeat", "controls")


def run(steps=STEPS, log=print) -> dict:
    cfg = load_config()
    root = out_root(cfg)
    t0 = time.perf_counter()
    m = Market(cfg)
    plan = make_plan(log=log, market=m)
    tr = Trial(m, root, plan, log=log)
    keys = [c["key"] for c in plan["pool"]]
    cs = cfg["controls"]["sample"]
    if "main" in steps:
        v = cfg["variants"]["main"]
        tr.run("main", items_pool(m, keys), (v["seed"], v["size"]))
    if "controls" in steps:
        smp = (cs["seed"], cs["size"])
        tr.run("ctl_repr", items_repr(plan), smp)
        tr.run("ctl_members", items_members(plan, m), smp)
        tr.run("ctl_width", items_width(plan, m), smp)
        tr.run("ctl_noise", items_noise(plan, m.n), smp)
    if "repeat" in steps:
        for vn in ("seed38", "seed39", "large"):
            v = cfg["variants"][vn]
            tr.run(vn, items_pool(m, plan["subset"]), (v["seed"], v["size"]))
    return {"wall_s": time.perf_counter() - t0, "data_load_s": m.load_s}


def one(sid: str, cxid: str, key: str, variant: str = "main", log=print) -> dict:
    """One evaluation from scratch (fresh inputs, only this teacher / context / configuration), compared with the
    bank record when present. Nothing is written to the bank."""
    cfg = load_config()
    root = out_root(cfg)
    t0 = time.perf_counter()
    m = Market(cfg)
    plan = make_plan(log=log, market=m)
    v = cfg["variants"][variant]
    tr = Trial(m, root / "scratch", plan, log=log)
    rec = tr.eval_item(tr.block(sid, cxid, (v["seed"], v["size"])), items_pool(m, [key])[0], variant)
    wall = time.perf_counter() - t0
    ref = next((r for r in bank_read(root, variant) if (r["teacher"], r["context"], r["config"]) == (sid, cxid, key)),
               None)
    same = None if ref is None else bool(ref["G"] == rec["G"] and ref["score"] == rec["score"] and
                                         [f["g_sum"] for f in ref["folds"]] == [f["g_sum"] for f in rec["folds"]])
    return {"teacher": sid, "context": cxid, "config": key, "variant": variant, "wall_s": wall, "G": rec["G"],
            "score": rec["score"], "eval_s": rec["eval_s"], "bank_present": ref is not None, "equals_bank": same}
