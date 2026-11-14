"""Sensitivity of the v5 ranking to the depth of the auxiliary correction trees (instruction 2026-11-14 section 11).

Two central teachers x MA / ADX / RP x 24 configurations frozen before any evaluation (opt4.shared_start(generator,
cfg, 37, 24): the existing deterministic draw of the space; RP always the four horizons) x correction depth {2, 3, 4}
(always 8 trees, 32 bins; both corrections of a pair the same depth; F0 unchanged). S = BASE25. The same folds, mask
and shifts for every capacity (the shift seed does not contain the depth). Z of a configuration is generated once and
shared by the teachers and the capacities. Not a gate: the pilot depth stays 3."""
from __future__ import annotations

import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np

from . import gen3, metric5, opt4, select5


def plan(cfg: dict, gcfg: dict) -> dict:
    s = cfg["sensitivity"]
    cfgs = {}
    for fam in s["generators"]:
        ps = opt4.shared_start(fam, gcfg, int(cfg["score"]["base_seed"]), int(s["configs_per_generator"]))
        cfgs[fam] = [{"key": p["key"], "params": p["params"]} for p in ps]
    return {"teachers": s["teachers"], "generators": s["generators"], "depths": s["depths"], "configs": cfgs,
            "plan_key": metric5.sha({"cfg": s, "configs": cfgs})}


def run(out: Path, workers: int = 16, log=print) -> dict:
    from . import common
    cfg = select5.load_config()
    gcfg = select5.gen_config()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pl_ = plan(cfg, gcfg)
    pf = out / "plan.json"
    if pf.exists() and json.loads(pf.read_text())["plan_key"] != pl_["plan_key"]:
        raise RuntimeError("sensitivity plan differs from the stored one")
    select5.atomic_json(pl_, pf)                                   # configurations frozen before any evaluation
    resf = out / "results.json"
    res = json.loads(resf.read_text()) if resf.exists() else {"plan_key": pl_["plan_key"], "evals": {}, "stages": {}}
    meter = common.PeakRSS()
    dev = metric5.SoftDev()
    pool = ThreadPoolExecutor(max_workers=workers)
    stages = {}
    t_all = time.perf_counter()
    try:
        for sid in pl_["teachers"]:
            teacher = metric5.Teacher(sid, dev, cfg)
            for d in pl_["depths"]:
                cc = dict(cfg["correction"], depth=int(d))
                t0 = time.perf_counter()
                st = metric5.Stage(teacher, dev.base_x, dev.base_names, cfg, cache_dir=select5.ROOT /
                                   cfg["output"]["cache"], correction=cc, log=log, pool=pool)
                stages[(sid, d)] = st
                res["stages"][f"{sid}|d{d}"] = {"prepare_s": time.perf_counter() - t0, "timing": st.timing,
                                                "L_control": st.L_control, "n_eval": st.n_eval,
                                                "control_splits": [f["control_splits"] for f in st.folds]}
        for fam in pl_["generators"]:
            for (sid, d), st in stages.items():
                st.set_shifts({"base_seed": int(cfg["score"]["base_seed"]), "generation": "sensitivity",
                               "generator": fam})
            sh = {f"{sid}": st.shifts for (sid, d), st in stages.items() if d == 3}
            res.setdefault("shifts", {})[fam] = sh
            for c in pl_["configs"][fam]:
                todo = [(sid, d) for (sid, d) in stages if f"{fam}|{c['key']}|{sid}|d{d}" not in res["evals"]]
                if not todo:
                    continue
                tg = time.perf_counter()
                Z = np.ascontiguousarray(gen3.make(fam, c["params"]).run(dev.cols), dtype=np.float64)
                gen_s = time.perf_counter() - tg
                futs = {}
                for (sid, d) in todo:
                    st = stages[(sid, d)]
                    futs[(sid, d)] = [pool.submit(st.evaluate_fold, i, Z) for i in range(len(st.folds))]
                for (sid, d), fl in futs.items():
                    wait(fl)
                    parts = [f.result() for f in fl]
                    r = stages[(sid, d)].assemble(parts)
                    r["cpu_s"] = float(sum(p["seconds"] for p in parts))
                    r["gen_s"] = gen_s
                    r["z_columns"] = int(Z.shape[1])
                    res["evals"][f"{fam}|{c['key']}|{sid}|d{d}"] = select5.compact(r) | {"cpu_s": r["cpu_s"]}
                select5.atomic_json(res, resf)
                del Z
            log(f"sensitivity {fam}: {len([k for k in res['evals'] if k.startswith(fam)])} evaluations")
    finally:
        pool.shutdown()
    res["wall_s"] = time.perf_counter() - t_all
    res["peak_rss_gb"] = meter.gb()
    meter.stop()
    res["status"] = "COMPLETE" if len(res["evals"]) == sum(len(v) for v in pl_["configs"].values()) * \
        len(pl_["teachers"]) * len(pl_["depths"]) else "INCOMPLETE"
    select5.atomic_json(res, resf)
    return res


# ------------------------------------------------------------------------------------------------ analysis
def _rank(x):
    """Average ranks (ties share the mean rank)."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = _rank(a), _rank(b)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return None                                    # degenerate ranking (constant scores): no correlation
    return float(np.corrcoef(ra, rb)[0, 1])


def analyse(out: Path) -> dict:
    out = Path(out)
    pl_ = json.loads((out / "plan.json").read_text())
    res = json.loads((out / "results.json").read_text())
    ev = res["evals"]
    rows = []
    for fam in pl_["generators"]:
        for sid in pl_["teachers"]:
            sc = {d: np.array([ev[f"{fam}|{c['key']}|{sid}|d{d}"]["score"] for c in pl_["configs"][fam]], float)
                  for d in pl_["depths"]}
            s0 = {d: np.array([ev[f"{fam}|{c['key']}|{sid}|d{d}"]["s"][0] for c in pl_["configs"][fam]], float)
                  for d in pl_["depths"]}
            pen = {d: np.array([ev[f"{fam}|{c['key']}|{sid}|d{d}"]["penalty"] for c in pl_["configs"][fam]], float)
                   for d in pl_["depths"]}
            cpu = {d: float(np.sum([ev[f"{fam}|{c['key']}|{sid}|d{d}"]["cpu_s"] for c in pl_["configs"][fam]]))
                   for d in pl_["depths"]}
            r = {"generator": fam, "teacher": sid}
            for a, b in ((2, 3), (3, 4), (2, 4)):
                r[f"spearman_d{a}_d{b}"] = spearman(sc[a], sc[b])
                ta = set(np.argsort(-sc[a], kind="stable")[:6])
                tb = set(np.argsort(-sc[b], kind="stable")[:6])
                r[f"top6_overlap_d{a}_d{b}"] = len(ta & tb)
                r[f"sign_changes_d{a}_d{b}"] = int(np.sum(np.sign(sc[a]) != np.sign(sc[b])))
            for d in pl_["depths"]:
                r[f"ties_d{d}"] = int(len(sc[d]) - len(np.unique(sc[d])))
                r[f"zero_scores_d{d}"] = int(np.sum(sc[d] == 0))
                r[f"positive_d{d}"] = int(np.sum(sc[d] > 0))
                r[f"median_s0_d{d}"] = float(np.median(s0[d]))
                r[f"median_penalty_d{d}"] = float(np.median(pen[d]))
                r[f"max_score_d{d}"] = float(np.max(sc[d]))
                r[f"cpu_s_d{d}"] = cpu[d]
                r[f"degenerate_d{d}"] = bool(np.all(sc[d] == sc[d][0]))
            rows.append(r)
    summ = {"rows": rows, "wall_s": res.get("wall_s"), "peak_rss_gb": res.get("peak_rss_gb"),
            "stages": res["stages"], "status": res.get("status"), "n_evals": len(ev)}
    select5.atomic_json(summ, out / "analysis.json")
    return summ
