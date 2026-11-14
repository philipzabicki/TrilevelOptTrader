"""Analyses, small tables and figures of the experimental metric comparison (reports/metric_comparison/,
reports/feature_metric_comparison_20261114.md). Rank correlations are Spearman with average ranks (sens5.spearman);
'top-6' = the six highest scores (stable order). No metric is selected here."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import mcmp, mcmp_real, mcmp_synth
from .sens5 import spearman

ROOT = mcmp.ROOT
OUT = ROOT / "reports" / "metric_comparison"
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED = "#0b0b0b", "#52514e"
FAM = ("MA", "ADX", "RP")
CTX = ("ctx25", "ctx75", "ctx150")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def topk(keys, sc, k=6):
    o = np.argsort(-np.asarray(sc, float), kind="stable")
    return {keys[i] for i in o[:k]}


def load_bank(root, plan):
    return {v: {(r["teacher"], r["context"], r["config"]): r for r in mcmp_real.bank_read(root, v)}
            for v in plan["variants"]}


def _f(x):
    return None if x is None else float(x)


# ------------------------------------------------------------------------------------------------ real
def main_summary(bank, plan) -> list[dict]:
    rows = []
    for v in ("A_main", "B_main", "v5_base"):
        for sid in plan["teachers"]:
            for cx in CTX:
                for fam in FAM + ("all",):
                    rr = [r for (t, c, k), r in bank[v].items() if t == sid and c == cx and
                          (fam == "all" or r["family"] == fam)]
                    if not rr:
                        continue
                    sc = np.array([r["score"] for r in rr if r.get("score") is not None], float)
                    raw = np.array([r["raw"] for r in rr if r.get("raw") is not None], float)
                    pen = np.array([r["penalty"] for r in rr if r.get("penalty") is not None], float)
                    rows.append({"method": v, "teacher": sid.split("__")[0], "context": cx, "family": fam,
                                 "n": len(rr), "positive_score": int((sc > 0).sum()), "positive_raw": int((raw > 0).sum()),
                                 "median_raw": float(np.median(raw)), "median_penalty": float(np.median(pen)),
                                 "median_score": float(np.median(sc)), "max_score": float(sc.max()),
                                 "min_score": float(sc.min()),
                                 "penalty_removes_positive": int(((raw > 0) & (sc <= 0)).sum())})
    return rows


def method_agreement(bank, plan) -> list[dict]:
    out = []
    pairs = (("A_main", "B_main"), ("A_main", "v5_base"), ("B_main", "v5_base"))
    for a, b in pairs:
        for sid in plan["teachers"]:
            for cx in CTX:
                for fam in FAM:
                    ks = [k for (t, c, k), r in bank[a].items() if t == sid and c == cx and r["family"] == fam
                          and (t, c, k) in bank[b]]
                    if len(ks) < 3:
                        continue
                    x = [bank[a][(sid, cx, k)]["score"] for k in ks]
                    y = [bank[b][(sid, cx, k)]["score"] for k in ks]
                    out.append({"pair": f"{a} vs {b}", "teacher": sid.split("__")[0], "context": cx, "family": fam,
                                "n": len(ks), "spearman": spearman(x, y),
                                "top6_common": len(topk(ks, x) & topk(ks, y))})
    return out


def stability(bank, plan) -> list[dict]:
    sub = plan["pool"]["subset"]
    out = []
    for v, vv in plan["variants"].items():
        if vv["scope"] != "subset":
            continue
        base = "A_main" if vv["method"] == "A" else "B_main"
        for sid in plan["teachers"]:
            for cx in CTX:
                ks = [k for k in sub if (sid, cx, k) in bank[v] and (sid, cx, k) in bank[base]]
                if len(ks) < 3:
                    continue
                x = [bank[base][(sid, cx, k)]["score"] for k in ks]
                y = [bank[v][(sid, cx, k)]["score"] for k in ks]
                xr = [bank[base][(sid, cx, k)]["raw"] for k in ks]
                yr = [bank[v][(sid, cx, k)]["raw"] for k in ks]
                fam_sp = []
                for fam in FAM:
                    kf = [i for i, k in enumerate(ks) if bank[v][(sid, cx, k)]["family"] == fam]
                    s = spearman([x[i] for i in kf], [y[i] for i in kf])
                    if s is not None:
                        fam_sp.append(s)
                out.append({"variant": v, "base": base, "teacher": sid.split("__")[0], "context": cx, "n": len(ks),
                            "spearman_18": spearman(x, y), "spearman_raw_18": spearman(xr, yr),
                            "spearman_within_family_mean": float(np.mean(fam_sp)) if fam_sp else None,
                            "top6_common_of_18": len(topk(ks, x) & topk(ks, y)),
                            "sign_agreement": float(np.mean([(a > 0) == (b > 0) for a, b in zip(x, y)])),
                            "positive_base": int(sum(a > 0 for a in x)), "positive_variant": int(sum(b > 0 for b in y)),
                            "median_score_base": float(np.median(x)), "median_score_variant": float(np.median(y))})
    return out


def v5_f0(bank) -> dict:
    rr = list(bank["v5_base"].values())
    n_ctrl = sum(1 for r in rr if r["L"][0] < r["L_control"])
    n_ctrl_not_f0 = sum(1 for r in rr if r["L"][0] < r["L_control"] and r["L"][0] > r["L_f0"])
    return {"cases": len(rr), "candidate_below_control": n_ctrl,
            "below_control_but_above_f0": n_ctrl_not_f0,
            "control_above_f0_cases": sum(1 for r in rr if r["L_control"] > r["L_f0"]),
            "by_teacher": {t: {"L_f0": next(r["L_f0"] for r in rr if r["teacher"] == t),
                               "L_control": next(r["L_control"] for r in rr if r["teacher"] == t),
                               "n_eval": next(r["n_eval"] for r in rr if r["teacher"] == t)}
                           for t in sorted({r["teacher"] for r in rr})}}


def width_effect(bank) -> list[dict]:
    out = []
    for v in ("A_main", "B_main", "v5_base"):
        for cx in CTX:
            rr = [r for (t, c, k), r in bank[v].items() if c == cx]
            if not rr:
                continue
            w = [r["z_columns"] for r in rr]
            out.append({"method": v, "context": cx, "n": len(rr),
                        "spearman_raw_vs_columns": spearman([r["raw"] for r in rr], w),
                        "spearman_penalty_vs_columns": spearman([r["penalty"] for r in rr], w),
                        "spearman_score_vs_columns": spearman([r["score"] for r in rr], w),
                        **{f"median_score_{f}": float(np.median([r["score"] for r in rr if r["family"] == f]))
                           for f in FAM}})
    return out


def costs(root) -> dict:
    tf = root / "timing" / "blocks.jsonl"
    blocks = [json.loads(x) for x in tf.read_text().splitlines()] if tf.exists() else []
    out = []
    for b in blocks:
        prep = [f.get("prepare_s") for f in b["folds"] if "prepare_s" in f]
        out.append({"teacher": b["teacher"].split("__")[0], "context": b["context"], "columns": b["columns"],
                    "seed": b["seed"], "size": b["size"], "repair": b["repair"], "variants": b["variants"],
                    "wall_s": b["wall_s"], "fold_prepare_s_sum": float(sum(p for p in prep if p is not None)),
                    "v5_prepare_s": next((f["v5_prepare_s"] for f in b["folds"] if "v5_prepare_s" in f), None)})
    return {"blocks": out}


def per_case_seconds(bank) -> list[dict]:
    out = []
    for v in bank:
        for cx in CTX:
            for fam in FAM:
                s = [r["seconds"] for (t, c, k), r in bank[v].items() if c == cx and r["family"] == fam]
                if s:
                    out.append({"variant": v, "context": cx, "family": fam, "n": len(s),
                                "median_s": float(np.median(s)), "sum_s": float(np.sum(s))})
    return out


def a_baseline(bank, plan, root) -> list[dict]:
    """L_X of method A against the CE of the train soft prior alone (same validation samples): does the k-NN
    estimate in X beat the constant prior? (diagnostic of the reference of method A)."""
    from trilevel_v1 import base25mc  # noqa: F401 (data path consistency)
    cfg = mcmp.load_config()
    samples = mcmp_real.load_samples(root)
    out = []
    data = None
    for sid in plan["teachers"]:
        if data is None:
            data = mcmp_real.RealData(37)
        t = data.teacher(sid, __import__("trilevel_v1.featgen.select5", fromlist=["x"]).load_config())
        Lp = 0.0
        for f in mcmp_real.folds_from(plan, samples, sid, 37, "main"):
            pr = mcmp.soft_prior(t.q[f["train"]], cfg["method_a"]["prior_pseudocount"])
            Lp += float(-(t.q[f["val"]] * np.log(pr)).sum())
        for cx in CTX:
            rr = [r for (tt, c, k), r in bank["A_main"].items() if tt == sid and c == cx]
            if rr:
                LX = rr[0]["L_X"]
                out.append({"teacher": sid.split("__")[0], "context": cx, "L_X_knn": LX, "L_prior": Lp,
                            "knn_gain_over_prior": (Lp - LX) / Lp,
                            "median_L_shift_gain": float(np.median([max(r["s"][1:]) for r in rr]))})
    return out


# ------------------------------------------------------------------------------------------------ figures
def fig_synth(an, path):
    plt = _plt()
    cases = [c for c, *_ in mcmp_synth.CASES]
    fig, axs = plt.subplots(3, 1, figsize=(13, 9), sharex=True, constrained_layout=True)
    cols = {5: C1, 25: C2, 75: C3, 150: C4}
    for ax, m in zip(axs, ("A", "B", "v5")):
        for w, col in cols.items():
            g = [x for x in an["groups"] if x["method"] == m and x["width"] == w]
            if not g:
                continue
            y = np.array([[np.nan if x["cases"][c]["mean"] is None else x["cases"][c]["mean"] for c in cases]
                          for x in g])
            mk = {"iid": "o", "persistent": "s"}
            for gi, x in enumerate(g):
                ax.plot(np.arange(len(cases)) + (list(cols).index(w) - 1.5) * 0.15, y[gi], mk[x["regime"]],
                        color=col, markersize=4, label=f"X width {w} ({x['regime']})")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_ylabel({"A": "score_A (CE units)", "B": "score_B (dependence)", "v5": "score v5"}[m])
        ax.set_title({"A": "Method A: soft k-NN log gain", "B": "Method B: conditional kernel score",
                      "v5": "v5 tree metric (diagnostic)"}[m], loc="left")
    axs[0].legend(ncol=4, fontsize=7, frameon=False)
    axs[-1].set_xticks(np.arange(len(cases)), cases, rotation=60, ha="right")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_real(bank, plan, path):
    plt = _plt()
    fig, axs = plt.subplots(3, 1, figsize=(12, 8.5), constrained_layout=True)
    tcol = {list(plan["teachers"])[0]: C1, list(plan["teachers"])[1]: C2}
    for ax, v in zip(axs, ("A_main", "B_main", "v5_base")):
        pos = 0
        ticks, labs = [], []
        for cx in CTX:
            for fam in FAM:
                rr = [r for (t, c, k), r in bank[v].items() if c == cx and r["family"] == fam]
                if not rr:
                    continue
                for j, (sid, col) in enumerate(tcol.items()):
                    y = [r["score"] for r in rr if r["teacher"] == sid]
                    ax.plot(np.full(len(y), pos + (j - 0.5) * 0.3), y, "o", color=col, markersize=3, alpha=0.8,
                            label=sid.split("__")[0] if (pos == 0) else None)
                ticks.append(pos)
                labs.append(f"{fam}\n{cx}")
                pos += 1
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xticks(ticks, labs, fontsize=7)
        if v == "B_main":
            ax.set_yscale("symlog", linthresh=0.01)          # a few very negative scores (shift normalisation)
        ax.set_title(v + (" (symlog axis)" if v == "B_main" else ""), loc="left")
        ax.legend(frameon=False, fontsize=7)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_stability(st, path):
    plt = _plt()
    vs = sorted({r["variant"] for r in st}, key=lambda v: (v[0], v))
    fig, ax = plt.subplots(figsize=(11, 3.6), constrained_layout=True)
    for i, v in enumerate(vs):
        y = [r["spearman_18"] for r in st if r["variant"] == v and r["spearman_18"] is not None]
        col = C1 if v.startswith("A") else C2
        ax.plot(np.full(len(y), i), y, "o", color=col, markersize=4, alpha=0.8)
        if y:
            ax.plot([i - 0.3, i + 0.3], [np.median(y)] * 2, color=INK, linewidth=1.5)
    ax.set_xticks(range(len(vs)), vs, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Spearman vs main (18 configs)")
    ax.set_ylim(-1.05, 1.05)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_title("Rank stability of the subset (dots = teacher x context, bar = median; blue A, orange B)", loc="left")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def md_table(rows, cols, fmt=None) -> str:
    fmt = fmt or {}
    s = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        cells = []
        for c in cols:
            x = r.get(c)
            if isinstance(x, float):
                cells.append(fmt.get(c, "{:.4g}").format(x))
            else:
                cells.append("" if x is None else str(x))
        s += "| " + " | ".join(cells) + " |\n"
    return s


def run(log=print) -> dict:
    from hlhist.io import atomic_write_json
    import polars as pl
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = mcmp.load_config()
    root = mcmp_real.out_root(cfg)
    plan = json.loads((root / "plan.json").read_text())
    bank = load_bank(root, plan)
    res = {"plan_key": plan["plan_key"], "counts": {v: len(b) for v, b in bank.items()}}
    res["main_summary"] = main_summary(bank, plan)
    res["method_agreement"] = method_agreement(bank, plan)
    res["stability"] = stability(bank, plan)
    res["width"] = width_effect(bank)
    res["v5_f0"] = v5_f0(bank) if bank["v5_base"] else None
    res["a_baseline"] = a_baseline(bank, plan, root) if bank["A_main"] else None
    res["costs"] = costs(root)
    res["per_case_seconds"] = per_case_seconds(bank)
    sc = root / "scaling" / "results.json"
    res["scaling"] = json.loads(sc.read_text()) if sc.exists() else None
    syn = root / "synthetic"
    an = mcmp_synth.analyse(syn) if (syn / "results.jsonl").exists() else None
    res["synthetic"] = {k: [{kk: g[kk] for kk in g if kk != "cases"} for g in an["groups"]] for k in ("groups",)} \
        if an else None
    atomic_write_json(res, OUT / "metric_comparison_summary.json")
    for name in ("main_summary", "method_agreement", "stability", "width", "per_case_seconds"):
        if res[name]:
            pl.DataFrame(res[name]).write_csv(OUT / f"{name}.csv")
    allrec = []
    for v, b in bank.items():
        for r in b.values():
            allrec.append({k: r.get(k) for k in ("variant", "teacher", "context", "context_columns", "config", "family",
                                                 "z_columns", "status", "raw", "penalty", "score", "seconds")})
    if allrec:
        pl.DataFrame(allrec).write_csv(OUT / "cases.csv")
    if an:
        rows = []
        for g in an["groups"]:
            rows.append({k: g[k] for k in ("method", "regime", "width", "null_positive_share_raw",
                                           "null_positive_share", "positive_detected_share", "weak_monotone_seeds",
                                           "signal_above_null_share", "width_premium_max", "xor_detected_seeds",
                                           "pair_gt_single_seeds", "timevar_below_const_seeds", "degenerate_ok")})
            for c, *_ in mcmp_synth.CASES:
                pass
        pl.DataFrame(rows).write_csv(OUT / "synthetic_summary.csv")
        cases = []
        for g in an["groups"]:
            for c, d in g["cases"].items():
                cases.append({"method": g["method"], "regime": g["regime"], "width": g["width"], "case": c,
                              "mean": d["mean"], "sd": d["sd"],
                              "mean_raw": None if any(x is None for x in d["raw"]) else float(np.mean(d["raw"])),
                              "mean_penalty": None if any(x is None for x in d["penalty"]) else float(np.mean(d["penalty"]))})
        pl.DataFrame(cases).write_csv(OUT / "synthetic_cases.csv")
        fig_synth(an, OUT / "metric_synthetic.png")
    if bank["A_main"] or bank["B_main"]:
        fig_real(bank, plan, OUT / "metric_real_scores.png")
    if res["stability"]:
        fig_stability(res["stability"], OUT / "metric_stability.png")
    log("metric comparison tables / figures written")
    return res
