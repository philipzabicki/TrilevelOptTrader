"""Market part of the generator-metric choice experiment (instruction TRILEVELOPTTRADER_WYBOR_METRYKI_GENERATOROW.md;
config configs/feature_metric_choice_v1.json). Inputs are those of the previous trial (rwg_real.Market: repaired
minutes, base-2.1-mc, stored samples / shifts / contexts / pool), read without modification.

Layout under data/results/featgen/metric_choice (git-ignored):
    plan.json                    frozen before the first evaluation: sources, layout of periods and blocks, items,
                                 numerical check of the known-answer construction (truth signs, valid masses)
    bank/controls.jsonl          one line per teacher / context / realisation / scenario / feature / method
    bank/market.jsonl            one line per teacher / item / method / mode (sampled, dense)
    days/<part>/<unit>.npz       per-day sums of the minute contributions of every record of the unit
    cache/                       v5 base fits (F0), keyed by the target identifier, fold, train and validation rows
    costs.json
A unit (controls: teacher x context x realisation; market: teacher x item) is written at once and never recomputed
on resume. Nothing is selected; no TPE / search / Student."""
from __future__ import annotations

import gc
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import mch, mcmp, metric5, rwg, rwg_real

ROOT = mcmp.ROOT
CONFIG = ROOT / "configs" / "feature_metric_choice_v1.json"
METHODS = ("rwg", "v5")


def load_config(path: Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def out_root(cfg=None) -> Path:
    cfg = cfg or load_config()
    return ROOT / cfg["output"]["root"]


# ------------------------------------------------------------------------------------------------ shared inputs
class Lab:
    def __init__(self, cfg: dict | None = None, root: Path | None = None):
        self.cfg = cfg or load_config()
        self.root = root or out_root(self.cfg)
        self.m = rwg_real.Market(rwg_real.load_config())
        self.ns = self.m.data.ohlcv["minute_start_ns"]
        self.n = self.m.n
        self.v5cfg = self.m.v5cfg
        self.zero_tol = float(self.v5cfg["score"]["control_loss_zero_mean_ce"])
        self.pool = ThreadPoolExecutor(max_workers=8)
        self.cache = self.root / "cache"
        self.sample = (self.cfg["sample"]["seed"], self.cfg["sample"]["size"])
        self._blk = (None, None)
        self._proc = (None, None)
        self.scen = self.cfg["known_answer"]["scenarios"]
        self.w = float(self.cfg["known_answer"]["mix_weight"])

    def block(self, sid: str, cxid: str) -> dict:
        if self._blk[0] == (sid, cxid):
            return self._blk[1]
        self._blk = (None, None)
        gc.collect()
        t0 = time.perf_counter()
        X, names = self.m.X(sid, cxid)
        t1 = time.perf_counter()
        folds = self.m.folds(sid, *self.sample)
        sh = self.m.shifts(sid, cxid)
        mask = self.m.teacher(sid).mask
        bs = self.cfg["bootstrap"]
        days = [mch.Periods(self.ns[f["a"]:f["b"]], "day") for f in folds]
        weeks = [mch.Periods(self.ns[f["a"]:f["b"]], "week") for f in folds]
        t2 = time.perf_counter()
        rf = [mch.RwgFold(X, names, f, sh[f["fold"]], self.m.categorical) for f in folds]
        t3 = time.perf_counter()
        blk = {"teacher": sid, "context": cxid, "X": X, "names": names,
               "xh": [metric5.col_hash(X[:, j]) for j in range(X.shape[1])], "folds": folds,
               "shifts": [sh[f["fold"]] for f in folds], "days": days, "weeks": weeks, "rwg": rf,
               "dense": [np.flatnonzero(mask[f["a"]:f["b"]]) + f["a"] for f in folds],
               "boots": {L: mch.Boot([d.full for d in days], L, int(bs["replicates"]), bs["rule"])
                         for L in (int(bs["length_days"]), int(bs["sensitivity_length_days"]))},
               "min_blocks": int(bs["min_blocks"]),
               "time": {"context_build_s": t1 - t0, "rwg_x_prep_s": t3 - t2}}
        self._blk = ((sid, cxid), blk)
        return blk

    def processes(self, r: int):
        if self._proc[0] != r:
            rule = self.cfg["known_answer"]["process"]["rule"]
            self._proc = (r, tuple(mch.ar_sign({"rule": rule, "real": int(r), "role": role}, self.n)
                                   for role in ("sig", "ctl")))
        return self._proc[1]

    def regimes(self, r: int, fold: int, per: mch.Periods) -> dict:
        rg = self.cfg["known_answer"]["regimes"]
        nf = int(per.full.sum())
        return {p: mch.regime_minor(nf, float(s), int(rg["segment_days"]),
                                    mcmp.rng_from({"rule": rg["rule"], "real": int(r), "fold": int(fold), "part": p}))
                for p, s in rg["parts"].items()}

    def amplitude(self, sc: dict, per: mch.Periods, reg: dict) -> np.ndarray:
        v = sc["val"]
        if "part" not in v:
            return mch.block_amplitude(per, None, v["a"], v["a"])
        return mch.block_amplitude(per, reg[v["part"]], v["major"], v["minor"])

    def summarize(self, blk: dict, gs: list, rows: list | None = None) -> tuple:
        """gs: per fold the minute contributions of the true minutes; rows: per fold the rows (default: the sample)."""
        td, tw = [], []
        for fi, g in enumerate(gs):
            rr = (blk["rwg"][fi].c if rows is None else rows[fi]) - blk["folds"][fi]["a"]
            d, w = blk["days"][fi], blk["weeks"][fi]
            td.append((*d.table(rr, g), d.full))
            tw.append((*w.table(rr, g), w.full))
        return mch.summarize(td, tw, blk["boots"], blk["min_blocks"]), td


def day_arrays(td: list) -> dict:
    return {"sum": np.concatenate([t[0] for t in td]), "cnt": np.concatenate([t[1] for t in td]),
            "full": np.concatenate([t[2] for t in td]),
            "fold": np.concatenate([np.full(t[0].size, i + 1) for i, t in enumerate(td)])}


# ------------------------------------------------------------------------------------------------ bank
def bank_read(root: Path, name: str) -> dict:
    p = root / "bank" / f"{name}.jsonl"
    out = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[r["key"]] = r
    return out


def bank_append(root: Path, name: str, recs: list) -> None:
    p = root / "bank" / f"{name}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    cut = p.exists() and p.stat().st_size > 0 and not p.read_bytes().endswith(b"\n")
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(("\n" if cut else "") + "".join(json.dumps(r) + "\n" for r in recs))
        fh.flush()


def units_done(root: Path, name: str, expected) -> set:
    cnt = {}
    for r in bank_read(root, name).values():
        cnt[r["unit"]] = cnt.get(r["unit"], 0) + 1
    return {u for u, c in cnt.items() if c >= expected(u)}


def save_days(root: Path, part: str, unit: str, arrays: dict) -> None:
    p = root / "days" / part / f"{unit}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(p)


def load_days(root: Path, part: str, unit: str) -> dict:
    with np.load(root / "days" / part / f"{unit}.npz") as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------------------------ known answer
def truth_unit(lab: Lab, blk: dict, q0: np.ndarray, r: int, rows: list | None = None) -> dict:
    """Method-independent truth of every scenario for realisation r on the given rows (default: the fold samples)."""
    ka = lab.cfg["known_answer"]
    out = {}
    for sc in lab.scen:
        cs = {"c1": sc["train"], "c05": sc["train"] / 2.0} if sc["train"] else {"frozen": ka["null_frozen_c"]}
        gs = {k: [] for k in cs}
        ga = []
        for fi, f in enumerate(blk["folds"]):
            c = blk["rwg"][fi].c if rows is None else rows[fi]
            amp = lab.amplitude(sc, blk["days"][fi], lab.regimes(r, f["fold"], blk["days"][fi]))[c - f["a"]]
            ga.append(amp)
            for k, cv in cs.items():
                gs[k].append(mch.truth_rows(q0[c], amp, cv))
        rec = {}
        for k in cs:
            st, _ = lab.summarize(blk, gs[k], rows)
            rec[k] = {"freq_diff_pp": st["day"]["freq_diff_pp"], "balance": st["day"]["balance"],
                      "pos": st["day"]["pos"], "neg": st["day"]["neg"], "zero": st["day"]["zero"], "n": st["day"]["n"],
                      "week_freq_diff_pp": st["week"]["freq_diff_pp"],
                      "fold_freq_diff_pp": [x["freq_diff_pp"] for x in st["folds"]]}
        sa, _ = lab.summarize(blk, ga, rows)
        rec["share_days_agree"] = sa["day"]["share_pos"]
        rec["share_days_opposite"] = sa["day"]["share_neg"]
        out[sc["id"]] = rec
    return out


def run_control_unit(lab: Lab, sid: str, cxid: str, r: int, dense: bool = False) -> tuple:
    """All scenarios of one realisation on one teacher / context. dense = the same train samples and fits, the
    contributions on all allowed minutes of every validation block instead of the stored 2048-minute samples."""
    blk = lab.block(sid, cxid)
    unit = f"{sid}|{cxid}|r{r}"
    if dense and "rwg_dense" not in blk:
        blk["rwg_dense"] = [mch.RwgFold(blk["X"], blk["names"], f, blk["shifts"][i], lab.m.categorical,
                                        val_rows=blk["dense"][i]) for i, f in enumerate(blk["folds"])]
    rows = blk["dense"] if dense else None
    q0 = mch.q_mix(lab.m.q(sid), lab.w)
    zs, zc = lab.processes(r)
    feats = {"sig": zs[:, None], "ctl": zc[:, None]}
    classes = {}
    for sc in lab.scen:
        classes.setdefault(sc["train"], []).append(sc)
    acc = {}
    tm = {"rwg_q_prep_s": 0.0, "v5_prep_s": 0.0, "rwg_eval_s": 0.0, "v5_eval_s": 0.0, "v5_f0_cached": 0, "v5_folds": 0}
    for A, scs in classes.items():
        q_tr = mch.q_shift(q0, A, zs) if A else q0
        tid = f"syn|w{lab.w:g}|A{A:g}|" + (f"r{r}" if A else "null")
        for fi, f in enumerate(blk["folds"]):
            rf = blk["rwg_dense" if dense else "rwg"][fi]
            c = rf.c
            reg = lab.regimes(r, f["fold"], blk["days"][fi])
            qvs = [mch.q_shift(q0[c], lab.amplitude(sc, blk["days"][fi], reg)[c - f["a"]], zs[c]) for sc in scs]
            qp = rf.target(q_tr)
            v5 = mch.V5Fold(blk["X"], blk["names"], blk["xh"], q_tr, f, blk["shifts"][fi], lab.v5cfg, tid,
                            lab.cache, lab.pool, val_rows=None if rows is None else rows[fi])
            tm["rwg_q_prep_s"] += qp.prep_s
            tm["v5_prep_s"] += v5.prep_s
            tm["v5_f0_cached"] += int(v5.f0_cached)
            tm["v5_folds"] += 1
            for fn, Z in feats.items():
                t0 = time.perf_counter()
                r1 = rf.eval(qp, Z, [fn], extra_Qc=qvs)
                t1 = time.perf_counter()
                r5 = v5.eval(Z, qvs)
                tm["rwg_eval_s"] += t1 - t0
                tm["v5_eval_s"] += time.perf_counter() - t1
                for si, sc in enumerate(scs):
                    a1 = acc.setdefault((sc["id"], fn, "rwg"), {"g": [], "pf": [], "info": []})
                    gs = r1["extra"][si]
                    a1["g"].append(gs[0])
                    a1["pf"].append({"n": r1["n"], "status": r1["status"], "g_sum": [float(g.sum()) for g in gs]})
                    a1["info"].append(None if "rule" not in r1 else
                                      {"kind": r1["rule"]["kind"], "x": r1["rule"]["x_name"], "temper": r1["temper"],
                                       "amp": r1["amp"]})
                    a5 = acc.setdefault((sc["id"], fn, "v5"), {"g": [], "pf": [], "info": []})
                    rs = r5["res"][si]
                    a5["g"].append(rs["g"])
                    a5["pf"].append({"n": r5["n"], "L_control": rs["L_control"], "L": rs["L"]})
                    a5["info"].append({"start_tree": r5["start_tree"], "z_splits": r5["z_splits"]})
    truth = truth_unit(lab, blk, q0, r, rows)
    recs, arrays = [], {}
    for (sid_, fn, meth), a in acc.items():
        st, td = lab.summarize(blk, a["g"], rows)
        nat = rwg.combine(a["pf"]) if meth == "rwg" else mch.combine_v5(a["pf"], lab.zero_tol)
        da = day_arrays(td)
        arrays[f"{sid_}|{fn}|{meth}"] = da["sum"]
        for k in ("cnt", "full", "fold"):
            arrays.setdefault(k, da[k])
        rec = {"key": f"{unit}|{sid_}|{fn}|{meth}", "unit": unit, "teacher": sid, "context": cxid, "real": r,
               "scenario": sid_, "feature": fn, "method": meth,
               "native": {k: nat.get(k) for k in ("G", "s", "raw", "penalty", "score", "n_eval", "status")},
               "fold_native": a["pf"], "info": a["info"], **st}
        if fn == "sig":
            rec["truth"] = truth[sid_]
        recs.append(rec)
    recs[0]["timing"] = dict(tm, **blk["time"])
    return unit, recs, arrays


def control_units(cfg: dict) -> list:
    ka = cfg["known_answer"]
    out = []
    for cx, n in ((cfg["contexts"]["main"], ka["realizations"]), (cfg["contexts"]["wide"], ka["realizations_wide"])):
        for sid in cfg["teachers"]:
            out += [(sid, cx, r) for r in range(int(n))]
    return out


def run_controls(log=print, limit: int | None = None) -> int:
    cfg = load_config()
    lab = Lab(cfg)
    require_plan(lab.root)
    per_unit = len(lab.scen) * 2 * len(METHODS)
    done = units_done(lab.root, "controls", lambda u: per_unit)
    n = 0
    for sid, cx, r in control_units(cfg):
        if f"{sid}|{cx}|r{r}" in done:
            continue
        t0 = time.perf_counter()
        unit, recs, arrays = run_control_unit(lab, sid, cx, r)
        save_days(lab.root, "controls", unit.replace("|", "__"), arrays)
        bank_append(lab.root, "controls", recs)
        n += 1
        log(f"  controls {sid[:8]} {cx} r{r}: {len(recs)} records in {time.perf_counter() - t0:.1f}s")
        if limit is not None and n >= limit:
            break
    return n


SUPPLEMENT = {"bank": "controls_dense", "context": "ctx25", "realizations": 6}


def run_controls_dense(log=print) -> int:
    """Supplement added AFTER the sampled control results were seen (not part of the frozen plan; reported
    separately): the first 6 realisations on BASE25 with the contributions on all allowed validation minutes -
    whether a denser validation changes the recognition of the frequency when the answer is known."""
    cfg = load_config()
    lab = Lab(cfg)
    require_plan(lab.root)
    per_unit = len(lab.scen) * 2 * len(METHODS)
    done = units_done(lab.root, SUPPLEMENT["bank"], lambda u: per_unit)
    n = 0
    for sid in cfg["teachers"]:
        for r in range(SUPPLEMENT["realizations"]):
            if f"{sid}|{SUPPLEMENT['context']}|r{r}" in done:
                continue
            t0 = time.perf_counter()
            unit, recs, arrays = run_control_unit(lab, sid, SUPPLEMENT["context"], r, dense=True)
            save_days(lab.root, SUPPLEMENT["bank"], unit.replace("|", "__"), arrays)
            bank_append(lab.root, SUPPLEMENT["bank"], recs)
            n += 1
            log(f"  dense controls {sid[:8]} r{r}: {len(recs)} records in {time.perf_counter() - t0:.1f}s")
    return n


# ------------------------------------------------------------------------------------------------ market
def market_items(lab: Lab) -> list:
    cfg = lab.cfg
    m = lab.m
    mk = cfg["market"]
    keys = list(m.old["pool"]["subset"])
    win = []
    for sid in cfg["teachers"]:
        for k in mk["previous_report_winners"][sid].values():
            if k not in win:
                win.append(k)
    items = [{"id": k, "family": m.cmap[k]["family"], "kind": "pool", "in_subset": k in keys,
              "winner_of": [s for s in cfg["teachers"] if k in mk["previous_report_winners"][s].values()],
              "z": (lambda k=k: m.Z(m.cmap[k]["family"], m.cmap[k]["params"]))}
             for k in keys + [k for k in win if k not in keys]]
    for r in range(int(cfg["known_answer"]["realizations"])):
        for j, role in enumerate(("sig", "ctl")):
            items.append({"id": f"sign_{role}_r{r}", "family": "NOISE_SIGN", "kind": "sign", "width": 1,
                          "z": (lambda r=r, j=j, role=role: (lab.processes(r)[j][:, None], [role]))})
    nz = mk["noise_reference"]["arday"]
    last = rwg_real._Last(lambda b: rwg_real.noise_block("arday", b, lab.n, 28))
    for b in range(int(nz["blocks"])):
        for w in nz["widths"]:
            items.append({"id": f"arday_w{w}_b{b}", "family": "NOISE_ARDAY", "kind": "arday", "width": int(w),
                          "z": (lambda b=b, w=w: (np.ascontiguousarray(last(b)[:, :w]),
                                                  [f"noise{i}" for i in range(w)]))})
    return items


def _old_banks(lab: Lab) -> tuple:
    rroot = rwg_real.out_root()
    from . import mcmp_real
    b1 = {(r["teacher"], r["context"], r["config"]): r for r in rwg_real.bank_read(rroot, "main")}
    b5 = {(r["teacher"], r["context"], r["config"]): r for r in mcmp_real.bank_read(lab.m.old_root, "v5_base")}
    return b1, b5


def run_market(log=print, limit: int | None = None) -> int:
    cfg = load_config()
    lab = Lab(cfg)
    require_plan(lab.root)
    cx = cfg["market"]["context"]
    done = units_done(lab.root, "market", lambda u: 4)
    b1, b5 = _old_banks(lab)
    items = market_items(lab)
    n = 0
    for sid in cfg["teachers"]:
        todo = [it for it in items if f"{sid}|{it['id']}" not in done]
        if not todo:
            continue
        blk = lab.block(sid, cx)
        q = lab.m.q(sid)
        X, names = blk["X"], blk["names"]
        t0 = time.perf_counter()
        st = {"sampled": [], "dense": []}
        for fi, f in enumerate(blk["folds"]):
            for mode, vr in (("sampled", None), ("dense", blk["dense"][fi])):
                rf = blk["rwg"][fi] if vr is None else mch.RwgFold(X, names, f, blk["shifts"][fi],
                                                                   lab.m.categorical, val_rows=vr)
                v5 = mch.V5Fold(X, names, blk["xh"], q, f, blk["shifts"][fi], lab.v5cfg, "orig", lab.cache,
                                lab.pool, val_rows=vr)
                st[mode].append((rf, rf.target(q), v5))
        idx = [np.searchsorted(blk["dense"][fi], blk["rwg"][fi].c) for fi in range(len(blk["folds"]))]
        prep = {mode: {"rwg_x_s": sum(s[0].prep_s for s in st[mode]), "rwg_q_s": sum(s[1].prep_s for s in st[mode]),
                       "v5_s": sum(s[2].prep_s for s in st[mode]),
                       "v5_f0_cached": sum(int(s[2].f0_cached) for s in st[mode])} for mode in st}
        log(f"  market {sid[:8]}: stages ready in {time.perf_counter() - t0:.1f}s {json.dumps(prep)}")
        for it in todo:
            Z, zn = it["z"]()
            unit = f"{sid}|{it['id']}"
            recs, arrays, rowsg = [], {}, {}
            for mode in ("sampled", "dense"):
                rows = None if mode == "sampled" else blk["dense"]
                g = {"rwg": [], "v5": []}
                pf = {"rwg": [], "v5": []}
                info = {"rwg": [], "v5": []}
                sec = {"rwg": 0.0, "v5": 0.0}
                for rf, qp, v5 in st[mode]:
                    t1 = time.perf_counter()
                    r1 = rf.eval(qp, Z, zn)
                    t2 = time.perf_counter()
                    r5 = v5.eval(Z)
                    sec["rwg"] += t2 - t1
                    sec["v5"] += time.perf_counter() - t2
                    g["rwg"].append(r1["g_rows"])
                    pf["rwg"].append({"n": r1["n"], "status": r1["status"], "g_sum": r1["g_sum"]})
                    info["rwg"].append(None if "rule" not in r1 else
                                       {"kind": r1["rule"]["kind"], "z": r1["rule"]["z_names"],
                                        "x": r1["rule"]["x_name"], "temper": r1["temper"]})
                    rs = r5["res"][0]
                    g["v5"].append(rs["g"])
                    pf["v5"].append({"n": r5["n"], "L_control": rs["L_control"], "L": rs["L"]})
                    info["v5"].append({"start_tree": r5["start_tree"], "z_splits": r5["z_splits"]})
                rowsg[mode] = g
                for meth in METHODS:
                    stt, td = lab.summarize(blk, g[meth], rows)
                    nat = rwg.combine(pf[meth]) if meth == "rwg" else mch.combine_v5(pf[meth], lab.zero_tol)
                    da = day_arrays(td)
                    arrays[f"{mode}|{meth}"] = da["sum"]
                    arrays[f"{mode}|cnt"] = da["cnt"]
                    for k in ("full", "fold"):
                        arrays.setdefault(k, da[k])
                    rec = {"key": f"{unit}|{meth}|{mode}", "unit": unit, "teacher": sid, "context": cx,
                           "item": it["id"], "family": it["family"], "kind": it["kind"], "z_columns": int(Z.shape[1]),
                           "in_subset": it.get("in_subset"), "winner_of": it.get("winner_of"), "method": meth,
                           "mode": mode, "eval_s": sec[meth],
                           "native": {k: nat.get(k) for k in ("G", "s", "raw", "penalty", "score", "n_eval",
                                                              "status", "L", "L_control")},
                           "fold_native": pf[meth], "info": info[meth],
                           "rows_sum_minus_native": float(sum(float(x.sum()) for x in g[meth])
                                                          - (sum(p["g_sum"][0] for p in pf[meth]) if meth == "rwg"
                                                             else sum(p["L_control"] - p["L"][0] for p in pf[meth]))),
                           **stt}
                    if mode == "sampled" and it["kind"] == "pool":
                        if meth == "rwg":
                            o = b1.get((sid, cx, it["id"]))
                            rec["bank"] = None if o is None else {
                                "equal": bool(o["G"] == nat["G"] and o["score"] == nat["score"] and
                                              [x["g_sum"] for x in o["folds"]] == [x["g_sum"] for x in pf[meth]]),
                                "max_abs_diff": float(max(abs(a - b) for a, b in zip(o["G"], nat["G"])))}
                        else:
                            o = b5.get((sid, cx, it["id"]))
                            rec["bank"] = None if o is None else {
                                "equal": bool(o["L"] == nat["L"] and o["L_control"] == nat["L_control"]
                                              and o["score"] == nat["score"]),
                                "max_abs_diff": float(max(abs(a - b) for a, b in zip(o["s"], nat["s"])))}
                    recs.append(rec)
            for meth in METHODS:                      # the sample is a subset of the dense rows: identical minutes
                d = max(float(np.max(np.abs(rowsg["dense"][meth][fi][idx[fi]] - rowsg["sampled"][meth][fi])))
                        for fi in range(len(idx)))
                for rec in recs:
                    if rec["method"] == meth:
                        rec["sampled_vs_dense_rows_max_abs_diff"] = d
            recs[0]["prep"] = prep
            save_days(lab.root, "market", unit.replace("|", "__"), arrays)
            bank_append(lab.root, "market", recs)
            n += 1
            if limit is not None and n >= limit:
                return n
        log(f"  market {sid[:8]}: {len(todo)} items done ({time.perf_counter() - t0:.0f}s)")
    return n


# ------------------------------------------------------------------------------------------------ costs
def run_costs(log=print) -> dict:
    """Measured times of both methods for one configuration per family, on BASE25 and on the 149-column contexts:
    shared preparation (no cache) and evaluation of the candidate (five folds x true + three shifts)."""
    from hlhist.io import atomic_write_json
    from . import common
    import os
    cfg = load_config()
    lab = Lab(cfg)
    require_plan(lab.root)
    meter = common.PeakRSS()
    m = lab.m
    fixed = []
    for fam in ("MA", "ADX", "RP"):
        fixed.append(next(k for k in m.old["pool"]["subset"] if m.cmap[k]["family"] == fam))
    out = {"machine": {"logical_cpus": os.cpu_count(), "processes": 1,
                       "threads_env": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                                      "NUMBA_NUM_THREADS")}},
           "sample": "8192 train / 2048 validation rows per fold; dense = all allowed validation minutes",
           "fixed_candidates": fixed, "rows": []}
    Zs = {k: m.Z(m.cmap[k]["family"], m.cmap[k]["params"]) for k in fixed}
    for sid in cfg["teachers"]:
        for cx in cfg["costs"]["contexts"]:
            blk = lab.block(sid, cx)
            q = m.q(sid)
            X, names = blk["X"], blk["names"]
            for mode in (("sampled", "dense") if cx == cfg["market"]["context"] else ("sampled",)):
                tp = {"rwg_x_s": 0.0, "rwg_q_s": 0.0, "v5_s": 0.0}
                st = []
                for fi, f in enumerate(blk["folds"]):
                    vr = None if mode == "sampled" else blk["dense"][fi]
                    rf = mch.RwgFold(X, names, f, blk["shifts"][fi], m.categorical, val_rows=vr)
                    qp = rf.target(q)
                    v5 = mch.V5Fold(X, names, blk["xh"], q, f, blk["shifts"][fi], lab.v5cfg, "orig", None, lab.pool,
                                    val_rows=vr)
                    tp["rwg_x_s"] += rf.prep_s
                    tp["rwg_q_s"] += qp.prep_s
                    tp["v5_s"] += v5.prep_s
                    st.append((rf, qp, v5))
                for k in fixed:
                    Z, zn = Zs[k]
                    best = {"rwg": [], "v5": []}
                    for _ in range(3):
                        t0 = time.perf_counter()
                        for rf, qp, _v in st:
                            rf.eval(qp, Z, zn)
                        t1 = time.perf_counter()
                        for _rf, _qp, v5 in st:
                            v5.eval(Z)
                        best["rwg"].append(t1 - t0)
                        best["v5"].append(time.perf_counter() - t1)
                    out["rows"].append({"teacher": sid, "context": cx, "columns": int(X.shape[1]), "mode": mode,
                                        "config": k, "family": m.cmap[k]["family"], "z_columns": int(Z.shape[1]),
                                        "prep": tp, "eval_rwg_s": float(np.median(best["rwg"])),
                                        "eval_v5_s": float(np.median(best["v5"])),
                                        "val_rows": int(sum(s[0].c.size for s in st))})
                log(f"  costs {sid[:8]} {cx} {mode}: prep {json.dumps({k: round(v, 2) for k, v in tp.items()})}")
                del st
                gc.collect()
    out["peak_rss_gb"] = meter.gb()
    meter.stop()
    atomic_write_json(out, lab.root / "costs.json")
    return out


# ------------------------------------------------------------------------------------------------ plan
def require_plan(root: Path) -> dict:
    p = root / "plan.json"
    if not p.exists():
        raise RuntimeError("run --plan first (the plan is frozen before the first evaluation)")
    plan = json.loads(p.read_text())
    if not plan["known_answer_check"]["ok"]:
        raise RuntimeError("the known-answer construction failed its check; methods are not run")
    if plan["config_sha"] != mcmp.sha(load_config()):
        raise RuntimeError("the config changed after the plan was frozen (new plan / output root required)")
    return plan


def make_plan(log=print) -> dict:
    from hlhist.io import atomic_write_json
    cfg = load_config()
    root = out_root(cfg)
    pf = root / "plan.json"
    if pf.exists():
        return json.loads(pf.read_text())
    root.mkdir(parents=True, exist_ok=True)
    lab = Lab(cfg, root)
    m = lab.m
    ka = cfg["known_answer"]
    rplan = json.loads((rwg_real.out_root() / "plan.json").read_text())
    if rplan["plan_key"] != cfg["source_trial"]["rwg_plan_key"] or m.old["plan_key"] != \
            cfg["source_trial"]["comparison_plan_key"]:
        raise RuntimeError("stored plans of the previous trial differ from the config")
    amax = max(max(abs(sc["val"].get(k, 0.0)) for k in ("a", "major", "minor")) for sc in lab.scen)
    amax = max(amax, max(sc["train"] for sc in lab.scen))
    layout, check, bad = {}, {}, []
    for sid in cfg["teachers"]:
        blk = lab.block(sid, cfg["contexts"]["main"])
        t = m.teacher(sid)
        q = m.q(sid)
        q0 = mch.q_mix(q, lab.w)
        ok = t.mask
        qmin0, q0min = float(q[ok].min()), float(q0[ok].min())
        layout[sid] = {"folds": [{"fold": f["fold"], "a": f["a"], "b": f["b"],
                                  "full_days": int(d.full.sum()), "partial_days": int((~d.full).sum()),
                                  "full_weeks": int(w.full.sum()), "partial_weeks": int((~w.full).sum()),
                                  "allowed_minutes": int(blk["dense"][i].size)}
                                 for i, (f, d, w) in enumerate(zip(blk["folds"], blk["days"], blk["weeks"]))],
                       "blocks": {str(L): b.nb for L, b in blk["boots"].items()},
                       "q_min_original": qmin0, "q0_min": q0min, "q_test_min_bound": q0min - amax,
                       "mass_error_max": float(np.abs(q0[ok].sum(1) - q[ok].sum(1)).max())}
        if q0min - amax < 0 or amax > ka["max_abs_amplitude"] + 1e-15:
            bad.append(f"{sid}: masses not valid without clipping")
        rows = {}
        for r in range(int(ka["realizations"])):
            for mode, rr in (("sample", None), ("dense", blk["dense"])):
                tr = truth_unit(lab, blk, q0, r, rr)
                for sc in lab.scen:
                    e = sc["expect"]
                    for ck, v in tr[sc["id"]].items():
                        if not isinstance(v, dict):
                            continue
                        rows.setdefault((sc["id"], mode, ck), []).append((v["freq_diff_pp"], v["balance"]))
                        if ck == "frozen":
                            continue
                        if e["freq"] in (1, -1) and np.sign(v["freq_diff_pp"]) != e["freq"]:
                            bad.append(f"{sid} {sc['id']} r{r} {mode} {ck}: frequency sign {v['freq_diff_pp']}")
                        if e["balance"] in (1, -1) and np.sign(v["balance"]) != e["balance"]:
                            bad.append(f"{sid} {sc['id']} r{r} {mode} {ck}: balance sign {v['balance']}")
        check[sid] = [{"scenario": s, "rows": mode, "correction": ck,
                       "freq_diff_pp_min": float(min(x[0] for x in v)), "freq_diff_pp_max": float(max(x[0] for x in v)),
                       "balance_min": float(min(x[1] for x in v)), "balance_max": float(max(x[1] for x in v))}
                      for (s, mode, ck), v in rows.items()]
        log(f"plan {sid[:8]}: truth of {len(lab.scen)} scenarios x {ka['realizations']} realisations checked")
    items = [{k: v for k, v in it.items() if k != "z"} for it in market_items(lab)]
    plan = {"version": mch.VERSION, "engines": {"rwg": rwg.VERSION, "v5": metric5.METRIC5_VERSION},
            "config": "configs/feature_metric_choice_v1.json", "config_sha": mcmp.sha(cfg),
            "source": {"rwg_plan_key": rplan["plan_key"], "comparison_plan_key": m.old["plan_key"],
                       "samples_sha": m.old["samples_sha"], "data_key": m.data.data_key,
                       "v5_config_sha": mcmp.sha(lab.v5cfg), "head_commit_at_plan": rwg_real.git_head()},
            "layout": layout, "market_items": items,
            "control_units": [list(u) for u in control_units(cfg)],
            "counts": {"control_units": len(control_units(cfg)),
                       "control_records": len(control_units(cfg)) * len(lab.scen) * 2 * len(METHODS),
                       "market_units": len(items) * len(cfg["teachers"]),
                       "market_records": len(items) * len(cfg["teachers"]) * 4},
            "known_answer_check": {"ok": not bad, "failures": bad[:50], "n_failures": len(bad), "truth": check},
            "created_at": rwg_real._now(), "written_before_results": True}
    plan["plan_key"] = mcmp.sha({k: plan[k] for k in ("config_sha", "source", "layout", "market_items",
                                                       "control_units")})
    atomic_write_json(plan, pf)
    log(f"metric choice plan {plan['plan_key']} written; known-answer check ok={not bad} ({len(bad)} failures)")
    return plan
