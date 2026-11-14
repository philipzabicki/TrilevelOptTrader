"""Real-data part of the experimental metric comparison (instruction 2026-11-14 NAPRAWA_LUK section 12): the fixed pool
of 72 configurations (24 MA / ADX / RP of the v5 sensitivity plan), 2 teachers x 3 frozen contexts (BASE25 on the
repaired input, prefixes of the historical v5 pilot sequences closest to 75 / 150 columns, all values recomputed on
the repaired input), method A, method B (main settings, 432 cases each), the v5 diagnostic on BASE25 (144 cases),
the 18-configuration subset variants (sampling seeds, parameters one at a time, larger sample, repair seeds) and the
full-fold-5 scaling measurement. No TPE / GA / search; nothing is selected; no Student is touched.

Layout (git-ignored): <root>/plan.json + samples.npz (written before the first evaluation), bank/<variant>.jsonl
(one line per variant / teacher / context / configuration with the per-fold losses or statistics), timing/*.json."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np

from . import gen3, mcmp, metric5, select5

ROOT = mcmp.ROOT
SEED_MAIN = 37


def out_root(cfg=None) -> Path:
    cfg = cfg or mcmp.load_config()
    return ROOT / cfg["output"]["root"]


# ------------------------------------------------------------------------------------------------ variants
def variants(cfg: dict) -> dict:
    a, b, sv = cfg["method_a"], cfg["method_b"], cfg["subset_variants"]
    A = {"method": "A", "k": a["k"], "alpha": a["alpha"], "pseudo": a["prior_pseudocount"], "seed": SEED_MAIN,
         "size": "main", "repair": SEED_MAIN}
    B = {"method": "B", "dx": b["x_components"], "dxz": b["xz_components"], "ridge": b["ridge_rel"],
         "seed": SEED_MAIN, "size": "main", "repair": SEED_MAIN}
    v = {"A_main": dict(A, scope="all"), "B_main": dict(B, scope="all"),
         "v5_base": {"method": "v5", "seed": SEED_MAIN, "size": "main", "repair": SEED_MAIN, "scope": "all",
                     "contexts": ["ctx25"]}}
    for s in sv["seeds"]:
        v[f"A_seed{s}"] = dict(A, seed=s, scope="subset")
        v[f"B_seed{s}"] = dict(B, seed=s, scope="subset")
    for k in sv["a_k"]:
        v[f"A_k{k}"] = dict(A, k=k, scope="subset")
    for d in b["sensitivity"]["x_components"]:
        v[f"B_dx{d}"] = dict(B, dx=d, scope="subset")
    for d in b["sensitivity"]["xz_components"]:
        v[f"B_dxz{d}"] = dict(B, dxz=d, scope="subset")
    for r in b["sensitivity"]["ridge_rel"]:
        v[f"B_ridge{r:g}"] = dict(B, ridge=r, scope="subset")
    if sv["large_sample"]:
        v["A_large"] = dict(A, size="large", scope="subset")
        v["B_large"] = dict(B, size="large", scope="subset")
    for s in sv["repair_seeds"]:
        v[f"A_repair{s}"] = dict(A, repair=s, scope="subset")
        v[f"B_repair{s}"] = dict(B, repair=s, scope="subset")
    return v


# ------------------------------------------------------------------------------------------------ data
class RealData:
    def __init__(self, repair_seed: int):
        from trilevel_v1 import base25mc
        self.repair_seed = int(repair_seed)
        self.ohlcv = base25mc.load_ohlcv_mc(repair_seed)
        self.base_names, self.base_x, self.bmeta = base25mc.load(repair_seed)
        if not np.array_equal(self.bmeta["minute_start_ns"], self.ohlcv["minute_start_ns"]):
            raise RuntimeError("BASE25-mc grid != repaired OHLCV grid")
        self.n = self.base_x.shape[0]
        self.cols = {k: self.ohlcv[k] for k in ("open", "high", "low", "close", "volume")}
        self.data_key = mcmp.sha({"repair_view": self.ohlcv["repair_view_key"], "base": self.bmeta["base_key"],
                                  "rows": int(self.n)})
        cfg = mcmp.load_config()
        self.store = select5.FeatureStore5(ROOT / cfg["output"]["features"], self.data_key)

    def gen(self, family, params) -> np.ndarray:
        return self.store.get(family, params, self.cols)

    def teacher(self, sid: str, v5cfg: dict) -> metric5.Teacher:
        return metric5.Teacher(sid, self, v5cfg)


def pilot_accepted(sid: str) -> list[dict]:
    q = json.loads((ROOT / "data/results/featgen/soft_v5/pilot" / sid / "sequence.json").read_text())
    order = [s["step"] for s in q["steps"]]
    acc = sorted(q["accepted"], key=lambda a: order.index(f"g{a['generation']}_{a['generator']}"))
    return acc


def contexts_for(sid: str, targets=(25, 75, 150)) -> list[dict]:
    acc = pilot_accepted(sid)
    cum = [25]
    for a in acc:
        cum.append(cum[-1] + len(a["columns"]))
    out = [{"id": "ctx25", "target": 25, "configs": [], "columns": 25}]
    for t in targets[1:]:
        best = min(range(len(cum)), key=lambda i: (abs(cum[i] - t), cum[i]))
        out.append({"id": f"ctx{t}", "target": t, "columns": cum[best],
                    "configs": [{"family": a["family"], "key": a["key"], "params": a["params"],
                                 "generation": a["generation"], "columns": len(a["columns"])} for a in acc[:best]]})
    return out


def pool(cfg: dict) -> dict:
    p = json.loads((ROOT / "data/results/featgen/soft_v5/sensitivity/plan.json").read_text())
    from . import sens5
    rep = sens5.plan(select5.load_config(), select5.gen_config())
    if rep["plan_key"] != p["plan_key"]:
        raise RuntimeError("the v5 sensitivity pool is not reproduced by sens5.plan")
    cands = []
    for fam in cfg["pool"]["families"]:
        for c in p["configs"][fam]:
            cands.append({"family": fam, "key": c["key"], "params": c["params"],
                          "columns": len(gen3.column_names(fam, c["params"]))})
    subset = []
    for fi, fam in enumerate(cfg["pool"]["families"]):
        fam_c = [c["key"] for c in cands if c["family"] == fam]
        perm = np.random.default_rng(np.random.SeedSequence([37, 20261114, fi])).permutation(len(fam_c))
        subset += [fam_c[i] for i in perm[:int(cfg["pool"]["subset_per_family"])]]
    return {"candidates": cands, "subset": subset, "source_plan_key": p["plan_key"], "reproduced": True}


# ------------------------------------------------------------------------------------------------ plan
def make_plan(log=print) -> dict:
    """Everything fixed before the first evaluation: pool, subset, contexts, samples, shifts, variants."""
    from hlhist.io import atomic_write_json
    cfg = mcmp.load_config()
    v5cfg = select5.load_config()
    root = out_root(cfg)
    root.mkdir(parents=True, exist_ok=True)
    pf = root / "plan.json"
    if pf.exists():
        return json.loads(pf.read_text())
    data = RealData(SEED_MAIN)
    pl_ = pool(cfg)
    vs = variants(cfg)
    sizes = {"main": (cfg["sampling"]["train"], cfg["sampling"]["val"]),
             "large": (cfg["sampling"]["large_train"], cfg["sampling"]["large_val"])}
    samples = {}
    teachers = {}
    for sid in cfg["teachers"]:
        t = data.teacher(sid, v5cfg)
        ctxs = contexts_for(sid, cfg["contexts"]["targets"])
        combos = sorted({(v["seed"], v["size"]) for v in vs.values()})
        fold_info = {}
        for seed, size in combos:
            folds = mcmp.make_folds(t.mask, t.edges, *sizes[size], seed, sid)
            for f in folds:
                samples[f"{sid}|{seed}|{size}|{f['fold']}|train"] = f["train"]
                samples[f"{sid}|{seed}|{size}|{f['fold']}|val"] = f["val"]
            fold_info[f"{seed}|{size}"] = [{k: f[k] for k in ("fold", "a", "b", "n_val", "train_allowed",
                                                                "val_allowed")} | {"train": int(f["train"].size),
                                                                                   "val": int(f["val"].size)}
                                           for f in folds]
        main_folds = mcmp.make_folds(t.mask, t.edges, *sizes["main"], SEED_MAIN, sid)
        shifts = {c["id"]: {str(k): v for k, v in mcmp.shift_plan(main_folds, sid, c["id"]).items()} for c in ctxs}
        in_ctx = {c["id"]: [k for k in [cc["key"] for cc in c["configs"]] if k in [x["key"] for x in pl_["candidates"]]]
                  for c in ctxs}
        teachers[sid] = {"mask_hash": t.mask_hash, "evaluated_minutes": int(t.mask.sum()),
                         "edges": [int(x) for x in t.edges], "contexts": ctxs, "shifts": shifts, "folds": fold_info,
                         "candidates_in_context": in_ctx}
    np.savez_compressed(root / "samples.npz", **samples)
    plan = {"version": mcmp.VERSION, "config": "configs/feature_metric_comparison_v1.json",
            "config_sha": mcmp.sha(cfg), "pool": pl_, "teachers": teachers, "variants": vs,
            "data_key_main": data.data_key, "samples_file": "samples.npz",
            "samples_sha": mcmp.sha({k: mcmp.sha(v.tolist()) for k, v in sorted(samples.items())}),
            "created_at": select5.now(), "written_before_results": True}
    plan["plan_key"] = mcmp.sha({k: plan[k] for k in ("config_sha", "pool", "teachers", "variants", "samples_sha")})
    atomic_write_json(plan, pf)
    log(f"metric comparison plan {plan['plan_key']} written")
    return plan


def load_samples(root: Path) -> dict:
    with np.load(root / "samples.npz") as z:
        return {k: z[k] for k in z.files}


def folds_from(plan, samples, sid, seed, size) -> list[dict]:
    out = []
    for fi in plan["teachers"][sid]["folds"][f"{seed}|{size}"]:
        k = fi["fold"]
        out.append({"fold": k, "a": fi["a"], "b": fi["b"], "n_val": fi["n_val"],
                    "train": samples[f"{sid}|{seed}|{size}|{k}|train"], "val": samples[f"{sid}|{seed}|{size}|{k}|val"]})
    return out


# ------------------------------------------------------------------------------------------------ bank
def bank_done(root: Path, vname: str) -> set:
    p = root / "bank" / f"{vname}.jsonl"
    if not p.exists():
        return set()
    return {(r["teacher"], r["context"], r["config"]) for r in map(json.loads, p.read_text().splitlines())}


def bank_append(root: Path, vname: str, recs: list[dict]) -> None:
    p = root / "bank" / f"{vname}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")
        fh.flush()


def bank_read(root: Path, vname: str) -> list[dict]:
    p = root / "bank" / f"{vname}.jsonl"
    if not p.exists():
        return []
    seen = {}
    for r in map(json.loads, p.read_text().splitlines()):
        seen[(r["teacher"], r["context"], r["config"])] = r
    return list(seen.values())


# ------------------------------------------------------------------------------------------------ run
def run(vnames: list[str] | None = None, log=print) -> dict:
    cfg = mcmp.load_config()
    v5cfg = select5.load_config()
    root = out_root(cfg)
    plan = make_plan(log=log)
    samples = load_samples(root)
    vs = plan["variants"]
    vnames = vnames or list(vs)
    cands = plan["pool"]["candidates"]
    subset = set(plan["pool"]["subset"])
    timing_f = root / "timing" / "blocks.jsonl"
    timing_f.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    for rep in sorted({vs[v]["repair"] for v in vnames}):
        group = [v for v in vnames if vs[v]["repair"] == rep]
        need = {v: bank_done(root, v) for v in group}
        todo_any = False
        for v in group:
            sc = [c for c in cands if vs[v]["scope"] == "all" or c["key"] in subset]
            ctxs = vs[v].get("contexts")
            n_need = sum(1 for sid in plan["teachers"] for cx in plan["teachers"][sid]["contexts"]
                         if not ctxs or cx["id"] in ctxs for c in sc if (sid, cx["id"], c["key"]) not in need[v])
            todo_any |= n_need > 0
        if not todo_any:
            continue
        data = RealData(rep)
        log(f"repair seed {rep}: data key {data.data_key}")
        tg = time.perf_counter()
        use = [c for c in cands if any(vs[v]["scope"] == "all" for v in group) or c["key"] in subset]
        Zc = {c["key"]: np.ascontiguousarray(data.gen(c["family"], c["params"]), dtype=np.float64) for c in use}
        log(f"  candidates generated / loaded: {len(Zc)} in {time.perf_counter() - tg:.0f}s")
        for sid in plan["teachers"]:
            tp = plan["teachers"][sid]
            teacher = data.teacher(sid, v5cfg)
            if teacher.mask_hash != tp["mask_hash"]:
                raise RuntimeError(f"{sid}: evaluation mask differs from the plan")
            q = teacher.q
            for cx in tp["contexts"]:
                parts = [data.base_x] + [data.gen(c["family"], c["params"]) for c in cx["configs"]]
                X = np.ascontiguousarray(np.column_stack(parts))
                names = list(data.base_names) + [n for c in cx["configs"]
                                                 for n in gen3.column_names(c["family"], c["params"])]
                if X.shape[1] != cx["columns"]:
                    raise RuntimeError(f"{sid} {cx['id']}: {X.shape[1]} columns != plan {cx['columns']}")
                shifts = {int(k): v for k, v in tp["shifts"][cx["id"]].items()}
                in_ctx = set(tp["candidates_in_context"][cx["id"]])
                # group the variants of this block by their sample (seed, size)
                blk = {}
                for v in group:
                    vv = vs[v]
                    if vv.get("contexts") and cx["id"] not in vv["contexts"]:
                        continue
                    sc = [c["key"] for c in cands if vv["scope"] == "all" or c["key"] in subset]
                    miss = [k for k in sc if (sid, cx["id"], k) not in need[v]]
                    if miss:
                        blk.setdefault((vv["seed"], vv["size"]), {})[v] = miss
                for (seed, size), vmiss in blk.items():
                    folds = folds_from(plan, samples, sid, seed, size)
                    keys = sorted({k for m in vmiss.values() for k in m})
                    _run_block(root, data, sid, q, teacher, cx, X, names, folds, shifts, seed, size, vmiss, keys,
                               Zc, cands, in_ctx, vs, v5cfg, timing_f, log)
                    for v, m in vmiss.items():
                        need[v] |= {(sid, cx["id"], k) for k in m}
                del X
                gc.collect()
        del Zc, data
        gc.collect()
    return {"wall_s": time.perf_counter() - t_all}


def _run_block(root, data, sid, q, teacher, cx, X, names, folds, shifts, seed, size, vmiss, keys, Zc, cands,
               in_ctx, vs, v5cfg, timing_f, log):
    cmap = {c["key"]: c for c in cands}
    t0 = time.perf_counter()
    per = {(v, k): [] for v, m in vmiss.items() for k in m}
    secs = {(v, k): 0.0 for v, m in vmiss.items() for k in m}
    prep_t = []
    nm = [v for v in vmiss if vs[v]["method"] in ("A", "B")]
    if nm:
        for f in folds:
            tf = time.perf_counter()
            prep = mcmp.FoldPrep(X, names, q, f, shifts[f["fold"]])
            for v in nm:                                    # fold preparation shared by the candidates
                vv = vs[v]
                if vv["method"] == "A":
                    prep.prep_a(vv["k"], vv["alpha"], vv["pseudo"])
                else:
                    prep.prep_b(vv["dx"], vv["ridge"], vv["seed"], f"{sid}|{cx['id']}")
            prep_t.append({"fold": f["fold"], "prepare_s": time.perf_counter() - tf, **prep.timing})
            for k in keys:
                vk = [v for v in nm if k in vmiss[v]]
                if not vk:
                    continue
                tz = time.perf_counter()
                Z = Zc[k]
                zc = prep.z_coords(Z, gen3.column_names(cmap[k]["family"], cmap[k]["params"]))
                tz = time.perf_counter() - tz
                for v in vk:
                    vv = vs[v]
                    t1 = time.perf_counter()
                    if vv["method"] == "A":
                        r = prep.eval_a(zc, vv["k"], vv["alpha"], vv["pseudo"])
                    else:
                        r = prep.eval_b(zc, vv["dx"], vv["dxz"], vv["ridge"], vv["seed"], f"{sid}|{cx['id']}", k)
                    secs[(v, k)] += time.perf_counter() - t1 + tz / len(vk)
                    per[(v, k)].append(dict(r, fold=f["fold"]))
            del prep
            gc.collect()
    recs = {v: [] for v in vmiss}
    for v in nm:
        for k in vmiss[v]:
            pf = per[(v, k)]
            comb = mcmp.combine_a(pf) if vs[v]["method"] == "A" else mcmp.combine_b(pf)
            recs[v].append({"variant": v, "teacher": sid, "context": cx["id"], "context_columns": X.shape[1],
                            "config": k, "family": cmap[k]["family"], "z_columns": cmap[k]["columns"],
                            "in_context": k in in_ctx, "folds": pf, "seconds": secs[(v, k)], **comb})
    v5v = [v for v in vmiss if vs[v]["method"] == "v5"]
    if v5v:
        tf = time.perf_counter()
        st = mcmp.v5_stage(sid, q, teacher.mask, folds, shifts, X, names, v5cfg, log=lambda *a: None)
        prep_t.append({"v5_prepare_s": time.perf_counter() - tf, "v5_timing": st.timing})
        L_f0 = float(sum(f["L_f0"] for f in st.folds))
        for v in v5v:
            for k in vmiss[v]:
                t1 = time.perf_counter()
                r = st.evaluate(Zc[k])
                recs[v].append({"variant": v, "teacher": sid, "context": cx["id"], "context_columns": X.shape[1],
                                "config": k, "family": cmap[k]["family"], "z_columns": cmap[k]["columns"],
                                "in_context": k in in_ctx, "seconds": time.perf_counter() - t1, "status": r["status"],
                                "score": r["score"], "raw": None if r["s"] is None else r["s"][0],
                                "penalty": r["penalty"], "s": r["s"], "L": r["L"], "L_control": r["L_control"],
                                "L_f0": L_f0, "n_eval": r["n_eval"], "folds": r["folds"],
                                "z_cols_used": r["z_cols_used"]})
    for v, rr in recs.items():
        bank_append(root, v, rr)
    with open(timing_f, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"teacher": sid, "context": cx["id"], "columns": int(X.shape[1]), "seed": seed,
                             "size": size, "variants": {v: len(m) for v, m in vmiss.items()},
                             "repair": data.repair_seed, "wall_s": time.perf_counter() - t0, "folds": prep_t,
                             "t": select5.now()}) + "\n")
    log(f"  {sid} {cx['id']} ({X.shape[1]} cols) seed {seed} {size}: "
        + ", ".join(f"{v} {len(m)}" for v, m in vmiss.items()) + f" in {time.perf_counter() - t0:.0f}s")
