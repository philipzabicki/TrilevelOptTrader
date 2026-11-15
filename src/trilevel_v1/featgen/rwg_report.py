"""Small tables of the rule-witness trial (reports/rule_gain_trial): main scores, fold / shift values, rankings,
controls, repeatability, background agreement, costs. Polars for the tabular output; no selection is made here."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from . import mcmp, rwg_real

ROOT = mcmp.ROOT
CTX = ("ctx25", "ctx75", "ctx150")
FAMS = ("MA", "ADX", "RP")
WIDTH = {"MA": 1, "ADX": 5, "RP": 28}


def spearman(x, y):
    """Pearson correlation of average ranks; None (UNDEFINED) when either vector is constant."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def top(keys, scores, k):
    return [keys[i] for i in sorted(range(len(keys)), key=lambda i: (-scores[i], keys[i]))[:k]]


def se0(r) -> float:
    """Naive standard error of G_0 from the minute contributions (independence assumed: a lower bound in time series)."""
    n = r["n_eval"]
    s2 = sum(f.get("g_sq", [0.0])[0] for f in r["folds"])
    return math.sqrt(max(s2 / n - r["raw"] ** 2, 0.0) / n)


def rule_text(f) -> str:
    if "rule" not in f:
        return f["status"]
    ru = f["rule"]
    z = " * ".join(n.split("_", 2)[-1] if n.count("_") >= 2 else n for n in ru["z_names"])
    return z + (f" * sign({ru['x_name']})" if ru["x_name"] else "")


def _same_rule(a: dict, b: dict, k: int) -> bool:
    """Same rule in a widened block: the duplicated / padded block keeps the base columns first (per raw column)."""
    if "rule" not in a or "rule" not in b:
        return a.get("status") == b.get("status")
    strip = lambda n: n.split("@")[0]
    return (a["rule"]["kind"] == b["rule"]["kind"] and a["rule"]["x_name"] == b["rule"]["x_name"]
            and [strip(n) for n in a["rule"]["z_names"]] == [strip(n) for n in b["rule"]["z_names"]])


def run(log=print) -> dict:
    cfg = rwg_real.load_config()
    root = rwg_real.out_root(cfg)
    out = ROOT / cfg["output"]["reports"]
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text())
    pool = {c["key"]: c for c in plan["pool"]}
    sids = list(plan["teachers"])
    short = {s: s.split("__")[0] for s in sids}
    B = {v: rwg_real.bank_read(root, v) for v in ("main", "seed38", "seed39", "large", "ctl_repr", "ctl_noise",
                                                  "ctl_width", "ctl_members")}
    main = {(r["teacher"], r["context"], r["config"]): r for r in B["main"]}
    S = {"plan_key": plan["plan_key"], "source_plan_key": plan["source"]["plan_key"],
         "counts": {"main_configurations": len(main), "main_fold_scores": sum(len(r["folds"]) for r in main.values()),
                    "main_values": sum(len(f["g_sum"]) for r in main.values() for f in r["folds"]),
                    **{v: len(B[v]) for v in B if v != "main"}}}

    # ---- main scores + fold values
    rows, frows = [], []
    for r in B["main"]:
        fs = [f["g_mean"][0] - max(0.0, *f["g_mean"][1:]) for f in r["folds"]]
        rows.append({"teacher": short[r["teacher"]], "context": r["context"], "context_columns": r["context_columns"],
                     "family": r["family"], "config": r["config"], "z_columns": r["z_columns"],
                     "columns_in_base_plus": r["columns_in_x"], "config_in_context": r["in_context"],
                     "G0": r["G"][0], "G1": r["G"][1], "G2": r["G"][2], "G3": r["G"][3], "penalty": r["penalty"],
                     "score": r["score"], "se_G0_naive": se0(r), "folds_G0_positive": sum(f["g_mean"][0] > 0 for f in r["folds"]),
                     "folds_score_positive": sum(x > 0 for x in fs), "status": r["status"],
                     "params": json.dumps(pool[r["config"]]["params"], sort_keys=True)})
        for f in r["folds"]:
            frows.append({"teacher": short[r["teacher"]], "context": r["context"], "family": r["family"],
                          "config": r["config"], "fold": f["fold"], "n": f["n"], "g0": f["g_mean"][0],
                          "g1": f["g_mean"][1], "g2": f["g_mean"][2], "g3": f["g_mean"][3],
                          "rule_kind": f.get("rule", {}).get("kind", ""), "rule": rule_text(f),
                          "rules_tried": f["rules"], "temper": f.get("temper"), "h_source": f.get("h_source", ""),
                          "amp_max_abs": max(abs(a) for a in f["amp"]) if "amp" in f else 0.0})
    pl.DataFrame(rows).sort(["teacher", "context_columns", "family", "score"], descending=[False, False, False, True]) \
        .write_csv(out / "main_scores.csv", float_precision=8)
    pl.DataFrame(frows).write_csv(out / "fold_values.csv", float_precision=8)

    # ---- noise reference per teacher / context / process / width
    noise = {}
    for r in B["ctl_noise"]:
        noise.setdefault((r["teacher"], r["context"], r["kind"], r["width"]), []).append(r)
    nrows = []
    for (sid, cx, proc, w), rs in sorted(noise.items()):
        s = np.array([r["score"] for r in rs])
        raw = np.array([r["raw"] for r in rs])
        nrows.append({"teacher": short[sid], "context": cx, "process": proc, "width": w, "blocks": len(rs),
                      "score_mean": s.mean(), "score_sd": s.std(ddof=1), "score_min": s.min(), "score_max": s.max(),
                      "score_positive": int((s > 0).sum()), "G0_mean": raw.mean(), "G0_sd": raw.std(ddof=1),
                      "G0_positive": int((raw > 0).sum()), "G0_max": raw.max(),
                      "penalty_mean": float(np.mean([r["penalty"] for r in rs])),
                      "rules_tried": int(np.median([f["rules"] for r in rs for f in r["folds"]]))})
    pl.DataFrame(nrows).write_csv(out / "controls_noise.csv", float_precision=8)
    nmax = {}                                                    # largest noise score of the same width, any process
    for (sid, cx, proc, w), rs in noise.items():
        k = (sid, cx, w)
        nmax[k] = max(nmax.get(k, -1e9), max(r["score"] for r in rs))

    # ---- ranking per teacher / context / family
    rk = []
    for sid in sids:
        for cx in CTX:
            for fam in FAMS:
                g = sorted([r for r in B["main"] if (r["teacher"], r["context"], r["family"]) == (sid, cx, fam)],
                           key=lambda r: (-r["score"], r["config"]))
                s = np.array([r["score"] for r in g])
                w1, w2 = g[0], g[1]
                d = [(a["g_mean"][0] - max(0.0, *a["g_mean"][1:])) - (b["g_mean"][0] - max(0.0, *b["g_mean"][1:]))
                     for a, b in zip(w1["folds"], w2["folds"])]
                nm = nmax.get((sid, cx, WIDTH[fam]))
                rk.append({"teacher": short[sid], "context": cx, "family": fam, "positive": int((s > 0).sum()),
                           "positive_G0": sum(r["raw"] > 0 for r in g), "median": float(np.median(s)),
                           "min": float(s.min()), "winner": w1["config"], "winner_score": w1["score"],
                           "winner_G0": w1["raw"], "winner_penalty": w1["penalty"], "winner_se_G0_naive": se0(w1),
                           "winner_folds_G0": " ".join(f"{f['g_mean'][0]:+.5f}" for f in w1["folds"]),
                           "winner_folds_positive": sum(f["g_mean"][0] > 0 for f in w1["folds"]),
                           "second": w2["config"], "second_score": w2["score"], "gap": w1["score"] - w2["score"],
                           "folds_winner_above_second": sum(x > 0 for x in d),
                           "noise_max_same_width": nm,
                           "winner_above_noise_max": None if nm is None else bool(w1["score"] > nm),
                           "configs_above_noise_max": None if nm is None else int((s > nm).sum())})
    pl.DataFrame(rk).write_csv(out / "ranking.csv", float_precision=8)

    # ---- representation controls
    rp = []
    for r in B["ctl_repr"]:
        names = plan["controls"]["repr_picks"][f"{r['teacher']}|{r['context']}"]["draws"][r["draw"]]
        k = {"copy": 1, "square": 1, "sign2": 2, "sign3": 3}[r["kind"]]
        best = max(x["score"] for x in B["main"] if (x["teacher"], x["context"]) == (r["teacher"], r["context"]))
        rp.append({"teacher": short[r["teacher"]], "context": r["context"], "kind": r["kind"], "draw": r["draw"],
                   "columns": " | ".join(names[:k]), "G0": r["raw"], "penalty": r["penalty"], "score": r["score"],
                   "temper_median": float(np.median([f.get("temper", 0.0) for f in r["folds"]])),
                   "best_real_score_same_context": best})
    pl.DataFrame(rp).sort(["teacher", "context", "kind", "draw"]).write_csv(out / "controls_repr.csv", float_precision=8)

    # ---- width controls
    wr = []
    for r in B["ctl_width"]:
        base = main[(r["teacher"], r["context"], r["base"])]
        wr.append({"teacher": short[r["teacher"]], "context": r["context"], "base_family": r["base_family"],
                   "base": r["base"], "variant": f"dup{r['factor']}" if r["kind"] == "dup" else f"pad{r['noise_columns']}",
                   "draw": r.get("draw"), "z_columns": r["z_columns"], "score": r["score"], "G0": r["raw"],
                   "base_score": base["score"], "base_G0": base["raw"], "delta_score": r["score"] - base["score"],
                   "same_rule_folds": sum(_same_rule(a, b, base["z_columns"])
                                          for a, b in zip(r["folds"], base["folds"]))})
    pl.DataFrame(wr).sort(["teacher", "context", "base_family", "variant", "draw"]) \
        .write_csv(out / "controls_width.csv", float_precision=8)

    # ---- context members
    mb = [{"teacher": short[r["teacher"]], "family": r["family"], "config": r["key"], "context": r["context"],
           "z_columns": r["z_columns"], "in_context": r["in_context"], "columns_in_base_plus": r["columns_in_x"],
           "G0": r["raw"], "penalty": r["penalty"], "score": r["score"],
           "temper_max": float(max(f.get("temper", 0.0) for f in r["folds"]))} for r in B["ctl_members"]]
    pl.DataFrame(mb).sort(["teacher", "config", "context"]).write_csv(out / "controls_members.csv", float_precision=8)

    # ---- repeatability on the subset
    rep = []
    subset = plan["subset"]
    for vn in ("seed38", "seed39", "large"):
        alt = {(r["teacher"], r["context"], r["config"]): r for r in B[vn]}
        for sid in sids:
            for cx in CTX:
                for fam in FAMS:
                    ks = [k for k in subset if pool[k]["family"] == fam]
                    if not all((sid, cx, k) in alt for k in ks):
                        continue
                    a = [main[(sid, cx, k)]["score"] for k in ks]
                    b = [alt[(sid, cx, k)]["score"] for k in ks]
                    rho = spearman(a, b)
                    d = np.array(b) - np.array(a)
                    rep.append({"variant": vn, "teacher": short[sid], "context": cx, "family": fam,
                                "spearman": rho, "status": "OK" if rho is not None else "UNDEFINED",
                                "top3_common": len(set(top(ks, a, 3)) & set(top(ks, b, 3))),
                                "winner_same": top(ks, a, 1) == top(ks, b, 1),
                                "sign_agree": int(sum((x > 0) == (y > 0) for x, y in zip(a, b))),
                                "mean_abs_diff": float(np.abs(d).mean()), "max_abs_diff": float(np.abs(d).max()),
                                "sd_main_scores": float(np.std(a, ddof=1)), "main_range": float(max(a) - min(a))})
    pl.DataFrame(rep).write_csv(out / "repeat.csv", float_precision=8)
    rpc = [{"variant": vn, "teacher": short[r["teacher"]], "context": r["context"], "family": r["family"],
            "config": r["config"], "score": r["score"], "G0": r["raw"],
            "main_score": main[(r["teacher"], r["context"], r["config"])]["score"]}
           for vn in ("seed38", "seed39", "large") for r in B[vn]]
    pl.DataFrame(rpc).write_csv(out / "repeat_scores.csv", float_precision=8)

    # ---- background: stored A / B / v5 (rank agreement within a family only)
    from . import mcmp_real
    old_root = mcmp_real.out_root()
    bg = []
    for meth in ("A_main", "B_main", "v5_base"):
        old = {(r["teacher"], r["context"], r["config"]): r for r in mcmp_real.bank_read(old_root, meth)}
        for sid in sids:
            for cx in CTX:
                for fam in FAMS:
                    ks = [c["key"] for c in plan["pool"] if c["family"] == fam]
                    if not all((sid, cx, k) in old and old[(sid, cx, k)].get("score") is not None for k in ks):
                        continue
                    a = [main[(sid, cx, k)]["score"] for k in ks]
                    b = [old[(sid, cx, k)]["score"] for k in ks]
                    bg.append({"method": meth, "teacher": short[sid], "context": cx, "family": fam,
                               "spearman": spearman(a, b), "top3_common": len(set(top(ks, a, 3)) & set(top(ks, b, 3))),
                               "winner_same": top(ks, a, 1) == top(ks, b, 1)})
    pl.DataFrame(bg).write_csv(out / "background.csv", float_precision=6)

    # ---- reference cases (prototype = port)
    ref = json.loads((root / "reference.json").read_text())
    agg = {}
    for c in ref["cases"]:
        agg.setdefault((c["suite"], c["regime"], c["case"]), []).append(c)
    rr = [{"suite": su, "regime": rg, "case": cs, "seeds": len(v),
           "raw_median": float(np.median([c["port_raw"] for c in v])),
           "score_median": float(np.median([c["port_score"] for c in v])),
           "score_min": float(min(c["port_score"] for c in v)), "score_max": float(max(c["port_score"] for c in v)),
           "reference_score_median": float(np.median([c["ref_score"] for c in v])),
           "rule_kinds": "/".join(sorted({c["port_rule"]["kind"] for c in v})),
           "temper_median": float(np.median([c["temper"] for c in v]))} for (su, rg, cs), v in agg.items()]
    pl.DataFrame(rr).write_csv(out / "reference_cases.csv", float_precision=8)

    # ---- example: the winner of the group with the largest winning score, in all contexts of both teachers
    bestg = max(rk, key=lambda r: r["winner_score"])
    k = bestg["winner"]
    ex = {"config": k, "family": pool[k]["family"], "params": pool[k]["params"], "chosen_by": "largest winning score "
          "of a teacher x context x family group", "group": {x: bestg[x] for x in ("teacher", "context", "family")},
          "results": [{"teacher": short[sid], "context": cx, "context_columns": main[(sid, cx, k)]["context_columns"],
                       "G": main[(sid, cx, k)]["G"], "score": main[(sid, cx, k)]["score"],
                       "rank_in_family": 1 + sum(1 for c in plan["pool"] if c["family"] == pool[k]["family"]
                                                 and main[(sid, cx, c["key"])]["score"] > main[(sid, cx, k)]["score"]),
                       "folds_G0": [f["g_mean"][0] for f in main[(sid, cx, k)]["folds"]],
                       "rules": [rule_text(f) for f in main[(sid, cx, k)]["folds"]]}
                      for sid in sids for cx in CTX]}
    (out / "example.json").write_text(json.dumps(ex, indent=1), encoding="utf-8")

    cp = root / "costs.json"
    if cp.exists():
        (out / "costs.json").write_text(json.dumps(json.loads(cp.read_text()), indent=1), encoding="utf-8")
    S.update(reference={"cases": ref["n_cases"], "max_abs_diff": ref["max_abs_diff"], "ok": ref["ok"],
                        "mismatches": len(ref["rule_or_h_mismatches"])},
             main_positive=int(sum(r["score"] > 0 for r in B["main"])),
             main_positive_G0=int(sum(r["raw"] > 0 for r in B["main"])),
             main_columns_in_base_plus=int(sum((r["columns_in_x"] or 0) > 0 for r in B["main"])),
             new_missing={"x": int(sum(f["x_new_missing"] for p in map(json.loads, (root / "timing" / "prep.jsonl")
                                                                        .read_text().splitlines()) for f in p["folds"])),
                          "z_main": int(sum(f.get("z_new_missing", 0) for r in B["main"] for f in r["folds"]))},
             ranking=rk, example=ex)
    (out / "summary.json").write_text(json.dumps(S, indent=1), encoding="utf-8")
    log(f"report tables written to {out}")
    return S
