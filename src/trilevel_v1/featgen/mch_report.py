"""Small tables and the figure of the generator-metric choice experiment (reports/metric_choice). Applies the
comparison order frozen in configs/feature_metric_choice_v1.json; nothing is selected or gated here. Polars for the
tabular output."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from . import mch, mch_real, mcmp

ROOT = mcmp.ROOT
SHORT = {"f0.25_h0__tau0.001__W15__tev2": "f0.25_h0", "funl_h0__tau0.001__W15__tev2": "funl_h0"}
WORD = {1: mch.HELPS, -1: mch.HARMS, 0: mch.OPEN}
F_SC = ("F70w", "F30w", "F70s", "F30s")
C_SC = ("CAw", "CBw", "CAs")


def _sgn(x) -> int:
    return 0 if x is None else int(np.sign(x))


def _mean(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


# ------------------------------------------------------------------------------------------------ controls
def control_tables(recs: list, cfg: dict) -> tuple:
    scen = {s["id"]: s for s in cfg["known_answer"]["scenarios"]}
    grp = {}
    for r in recs:
        grp.setdefault((r["teacher"], r["context"], r["scenario"], r["feature"], r["method"]), []).append(r)
    truth = {(r["teacher"], r["context"], r["real"], r["scenario"]): r["truth"] for r in recs if "truth" in r}
    rows = []
    for (sid, cx, sc, fn, me), rr in sorted(grp.items()):
        rr = sorted(rr, key=lambda r: r["real"])
        e = scen[sc]["expect"] if fn == "sig" else {"freq": 0, "balance": 0}
        tf = [(truth[(sid, cx, r["real"], sc)].get("c1") or {}).get("freq_diff_pp", 0.0) if fn == "sig" else 0.0
              for r in rr]
        err = [r["day"]["freq_diff_pp"] - t for r, t in zip(rr, tf)]
        v = [r["verdict"] for r in rr]
        vs = [r["verdict_strict"] for r in rr]
        rows.append({
            "teacher": SHORT[sid], "context": cx, "scenario": sc, "feature": fn, "method": me, "n": len(rr),
            "expect_freq": e["freq"], "expect_balance": e["balance"],
            "truth_freq_diff_pp": _mean(tf),
            "freq_diff_pp_mean": _mean([r["day"]["freq_diff_pp"] for r in rr]),
            "freq_diff_pp_min": min(r["day"]["freq_diff_pp"] for r in rr),
            "freq_diff_pp_max": max(r["day"]["freq_diff_pp"] for r in rr),
            "freq_err_pp_mean": _mean(err), "freq_abs_err_pp_mean": _mean([abs(x) for x in err]),
            "week_freq_diff_pp_mean": _mean([r["week"]["freq_diff_pp"] for r in rr]),
            "helps": v.count(mch.HELPS), "harms": v.count(mch.HARMS), "unresolved": v.count(mch.OPEN),
            "strict_helps": vs.count(mch.HELPS), "strict_harms": vs.count(mch.HARMS),
            "strict_unresolved": vs.count(mch.OPEN), "block_sensitive": sum(r["block_sensitive"] for r in rr),
            "balance_mean": _mean([r["day"]["balance"] for r in rr]),
            "balance_pos": sum(r["day"]["balance"] > 0 for r in rr),
            "balance_neg": sum(r["day"]["balance"] < 0 for r in rr),
            "balance_ci_pos": sum(r["balance_sign_ci"] > 0 for r in rr),
            "balance_ci_neg": sum(r["balance_sign_ci"] < 0 for r in rr),
            "score_mean": _mean([r["native"]["score"] for r in rr]),
            "score_median": float(np.median([r["native"]["score"] for r in rr])),
            "score_pos": sum(r["native"]["score"] > 0 for r in rr),
            "raw_pos": sum(r["native"]["raw"] > 0 for r in rr),
            "days_zero_mean": _mean([r["day"]["zero"] for r in rr]),
            "abs_day_effect_median": _mean([r["day"]["abs_q50"] for r in rr]),
            "share_days_below_1e-5": _mean([r["day"]["near_zero"]["1e-05"] for r in rr]),
            "share_days_below_1e-4": _mean([r["day"]["near_zero"]["0.0001"] for r in rr])})
    # ---- per realisation indicators of the frozen comparison order
    by = {(r["teacher"], r["context"], r["real"], r["scenario"], r["feature"], r["method"]): r for r in recs}
    per = []
    for (sid, cx, real) in sorted({(r["teacher"], r["context"], r["real"]) for r in recs}):
        for me in mch_real.METHODS:
            g = lambda sc, fn="sig": by[(sid, cx, real, sc, fn, me)]
            d = {"teacher": SHORT[sid], "context": cx, "real": real, "method": me}
            for tag, scs in (("w", ("F70w", "F30w")), ("s", ("F70s", "F30s")), ("all", F_SC)):
                ok = [g(s)["verdict"] == WORD[scen[s]["expect"]["freq"]] for s in scs]
                wrong = [g(s)["verdict"] == WORD[-scen[s]["expect"]["freq"]] for s in scs]
                d[f"freq_correct_{tag}"] = float(np.mean(ok))
                d[f"freq_wrong_{tag}"] = float(np.mean(wrong))
                d[f"freq_unresolved_{tag}"] = float(np.mean([g(s)["verdict"] == mch.OPEN for s in scs]))
                d[f"freq_correct_strict_{tag}"] = float(np.mean(
                    [g(s)["verdict_strict"] == WORD[scen[s]["expect"]["freq"]] for s in scs]))
                d[f"freq_sign_point_{tag}"] = float(np.mean(
                    [_sgn(g(s)["day"]["freq_diff_pp"]) == scen[s]["expect"]["freq"] for s in scs]))
                d[f"freq_abs_err_pp_{tag}"] = float(np.mean(
                    [abs(g(s)["day"]["freq_diff_pp"] - truth[(sid, cx, real, s)]["c1"]["freq_diff_pp"]) for s in scs]))
            for tag, scs in (("w", ("F50w",)), ("s", ("F50s",))):
                d[f"f50_declared_{tag}"] = float(np.mean([g(s)["verdict"] != mch.OPEN for s in scs]))
            d["null_false_helps"] = float(np.mean([g("N", f)["verdict"] == mch.HELPS for f in ("sig", "ctl")]))
            d["null_harms"] = float(np.mean([g("N", f)["verdict"] == mch.HARMS for f in ("sig", "ctl")]))
            d["null_balance_ci_pos"] = float(np.mean([g("N", f)["balance_sign_ci"] > 0 for f in ("sig", "ctl")]))
            d["null_balance_ci_neg"] = float(np.mean([g("N", f)["balance_sign_ci"] < 0 for f in ("sig", "ctl")]))
            ns = [g("N", f)["native"]["score"] for f in ("sig", "ctl")]
            d["null_nonempty_add"] = float(max(ns) > 0)
            d["null_score_tie"] = float(ns[0] == ns[1])
            d["ctl_false_helps"] = float(np.mean([g(s, "ctl")["verdict"] == mch.HELPS for s in scen if s != "N"]))
            d["ctl_harms"] = float(np.mean([g(s, "ctl")["verdict"] == mch.HARMS for s in scen if s != "N"]))
            for s in C_SC:
                e = scen[s]["expect"]
                r = g(s)
                fp, bp = _sgn(r["day"]["freq_diff_pp"]) == e["freq"], _sgn(r["day"]["balance"]) == e["balance"]
                d[f"both_point_{s}"] = float(fp and bp)
                d[f"freq_point_{s}"] = float(fp)
                d[f"balance_point_{s}"] = float(bp)
                d[f"both_ci_{s}"] = float(r["verdict"] == WORD[e["freq"]] and r["balance_sign_ci"] == e["balance"])
                d[f"balance_ci_{s}"] = float(r["balance_sign_ci"] == e["balance"])
                d[f"freq_ci_{s}"] = float(r["verdict"] == WORD[e["freq"]])
            d["both_point_all"] = float(np.mean([d[f"both_point_{s}"] for s in C_SC]))
            d["both_ci_all"] = float(np.mean([d[f"both_ci_{s}"] for s in C_SC]))
            for s in ("Pw", "Ps"):
                a, b = g(s)["native"]["score"], g(s, "ctl")["native"]["score"]
                d[f"sig_above_ctl_{s}"] = float(a > b)
                d[f"sig_tie_ctl_{s}"] = float(a == b)
                d[f"sig_score_pos_{s}"] = float(a > 0)
                d[f"sig_helps_{s}"] = float(g(s)["verdict"] == mch.HELPS)
                d[f"sig_balance_ci_pos_{s}"] = float(g(s)["balance_sign_ci"] > 0)
            d["strong_above_weak"] = float(g("Ps")["native"]["score"] > g("Pw")["native"]["score"])
            for s in ("Rw", "Rs"):
                r = g(s)
                d[f"rev_harms_{s}"] = float(r["verdict"] == mch.HARMS)
                d[f"rev_helps_{s}"] = float(r["verdict"] == mch.HELPS)
                d[f"rev_balance_neg_{s}"] = float(r["day"]["balance"] < 0)
                d[f"rev_balance_ci_neg_{s}"] = float(r["balance_sign_ci"] < 0)
                d[f"rev_score_below_ctl_{s}"] = float(r["native"]["score"] < g(s, "ctl")["native"]["score"])
                d[f"rev_score_pos_{s}"] = float(r["native"]["score"] > 0)
            per.append(d)
    # ---- method means and paired differences (bootstrap of realisations)
    keys = [k for k in per[0] if k not in ("teacher", "context", "real", "method")]
    pr = cfg["comparison_rule"]["paired_uncertainty"]
    scoring = []
    for (t, cx) in sorted({(d["teacher"], d["context"]) for d in per}):
        a = sorted([d for d in per if (d["teacher"], d["context"], d["method"]) == (t, cx, "rwg")],
                   key=lambda d: d["real"])
        b = sorted([d for d in per if (d["teacher"], d["context"], d["method"]) == (t, cx, "v5")],
                   key=lambda d: d["real"])
        n = len(a)
        rng = mcmp.rng_from({"rule": "mchoice-pair-1.0", "teacher": t, "context": cx})
        idx = rng.integers(0, n, (10000, n))
        for k in keys:
            x, y = np.array([d[k] for d in a]), np.array([d[k] for d in b])
            dd = (x - y)[idx].mean(axis=1)
            scoring.append({"teacher": t, "context": cx, "metric": k, "realizations": n, "rwg": float(x.mean()),
                            "v5": float(y.mean()), "diff_rwg_minus_v5": float((x - y).mean()),
                            "diff_ci_lo": float(np.percentile(dd, 2.5)), "diff_ci_hi": float(np.percentile(dd, 97.5)),
                            "rwg_only": int(((x > y)).sum()), "v5_only": int((y > x).sum())})
    _ = pr
    return rows, per, scoring


# ------------------------------------------------------------------------------------------------ market
def market_tables(recs: list, root: Path) -> tuple:
    by = {(r["teacher"], r["item"], r["method"], r["mode"]): r for r in recs}
    items, dense = [], []
    for (sid, it, me, mode), r in sorted(by.items()):
        d, n = r["day"], r["native"]
        items.append({"teacher": SHORT[sid], "item": it, "family": r["family"], "kind": r["kind"],
                      "z_columns": r["z_columns"], "in_subset": r["in_subset"],
                      "winner_of": ",".join(SHORT[s] for s in (r["winner_of"] or [])), "method": me, "mode": mode,
                      "score": n["score"], "raw": n["raw"], "penalty": n["penalty"], "n_eval": n["n_eval"],
                      "days": d["n"], "pos": d["pos"], "neg": d["neg"], "zero": d["zero"],
                      "skipped_partial": d["skipped_partial"], "skipped_empty": d["skipped_empty"],
                      "freq_diff_pp": d["freq_diff_pp"], "freq_ci7_lo": r["ci"]["7"]["freq"][0],
                      "freq_ci7_hi": r["ci"]["7"]["freq"][1], "freq_ci14_lo": r["ci"]["14"]["freq"][0],
                      "freq_ci14_hi": r["ci"]["14"]["freq"][1], "verdict": r["verdict"],
                      "verdict_strict": r["verdict_strict"], "balance": d["balance"],
                      "balance_ci7_lo": r["ci"]["7"]["balance"][0], "balance_ci7_hi": r["ci"]["7"]["balance"][1],
                      "median_day": d["median"], "mean_gain_pos": d["mean_gain_pos"],
                      "mean_loss_neg": d["mean_loss_neg"], "abs_day_q50": d["abs_q50"],
                      "share_days_below_1e-5": d["near_zero"]["1e-05"],
                      "share_days_below_1e-4": d["near_zero"]["0.0001"],
                      "weeks": r["week"]["n"], "week_pos": r["week"]["pos"], "week_neg": r["week"]["neg"],
                      "week_freq_diff_pp": r["week"]["freq_diff_pp"],
                      "fold_freq_diff_pp": "/".join(f"{x['freq_diff_pp']:.0f}" for x in r["folds"]),
                      "fold_balance": "/".join(f"{x['balance']:.2e}" for x in r["folds"]),
                      "bank_equal": (r.get("bank") or {}).get("equal"), "eval_s": r["eval_s"]})
    for (sid, it) in sorted({(r["teacher"], r["item"]) for r in recs}):
        z = mch_real.load_days(root, "market", f"{sid}__{it}")
        full = z["full"]
        for me in mch_real.METHODS:
            s, dn = by[(sid, it, me, "sampled")], by[(sid, it, me, "dense")]
            both = full & (z["sampled|cnt"] > 0) & (z["dense|cnt"] > 0)
            es = np.sign(z[f"sampled|{me}"][both] / z["sampled|cnt"][both])
            ed = np.sign(z[f"dense|{me}"][both] / z["dense|cnt"][both])
            dense.append({"teacher": SHORT[sid], "item": it, "family": s["family"], "kind": s["kind"],
                          "z_columns": s["z_columns"], "method": me, "days_both": int(both.sum()),
                          "days_sign_changed": int((es != ed).sum()),
                          "share_sign_changed": float((es != ed).mean()),
                          "freq_diff_pp_sampled": s["day"]["freq_diff_pp"], "freq_diff_pp_dense": dn["day"]["freq_diff_pp"],
                          "freq_diff_change_pp": s["day"]["freq_diff_pp"] - dn["day"]["freq_diff_pp"],
                          "verdict_sampled": s["verdict"], "verdict_dense": dn["verdict"],
                          "balance_sampled": s["day"]["balance"], "balance_dense": dn["day"]["balance"],
                          "score_sampled": s["native"]["score"], "score_dense": dn["native"]["score"],
                          "eval_s_sampled": s["eval_s"], "eval_s_dense": dn["eval_s"],
                          "minutes_sampled": s["day"]["minutes"], "minutes_dense": dn["day"]["minutes"]})
    return items, dense


def noise_table(items: list) -> list:
    out = []
    grp = {}
    for r in items:
        if r["kind"] != "pool":
            grp.setdefault((r["teacher"], r["kind"], r["z_columns"], r["method"], r["mode"]), []).append(r)
    for (t, kind, w, me, mode), rr in sorted(grp.items()):
        fd = np.array([r["freq_diff_pp"] for r in rr])
        sc = np.array([r["score"] for r in rr])
        out.append({"teacher": t, "kind": kind, "z_columns": w, "method": me, "mode": mode, "n": len(rr),
                    "helps": sum(r["verdict"] == mch.HELPS for r in rr),
                    "harms": sum(r["verdict"] == mch.HARMS for r in rr),
                    "unresolved": sum(r["verdict"] == mch.OPEN for r in rr),
                    "freq_diff_pp_mean": float(fd.mean()), "freq_diff_pp_min": float(fd.min()),
                    "freq_diff_pp_max": float(fd.max()), "freq_diff_pp_sd": float(fd.std()),
                    "score_mean": float(sc.mean()), "score_sd": float(sc.std()), "score_max": float(sc.max()),
                    "score_pos": int((sc > 0).sum()),
                    "balance_mean": float(np.mean([r["balance"] for r in rr])),
                    "days_zero_mean": float(np.mean([r["zero"] for r in rr]))})
    return out


# ------------------------------------------------------------------------------------------------ figure
def figure(root: Path, rep: Path, cfg: dict, examples: list, log=print) -> None:
    """Daily effect and its running sum for two configurations with the opposite relation between frequency and
    balance (explicit known-answer examples), both methods; data in figure_data.json."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = rep.parent / "feature_metric_choice_20261115_figs"
    figs.mkdir(parents=True, exist_ok=True)
    data = []
    fig, axes = plt.subplots(4, 2, figsize=(11, 9), sharex=True)
    colp, coln = "#2a78b5", "#c8553d"
    for ci, ex in enumerate(examples):
        z = mch_real.load_days(root, "controls", f"{ex['teacher']}__{ex['context']}__r{ex['real']}")
        ok = z["full"] & (z["cnt"] > 0)
        x = np.arange(int(ok.sum()))
        bounds = np.flatnonzero(np.diff(z["fold"][ok]) != 0) + 0.5
        for mi, me in enumerate(mch_real.METHODS):
            s = z[f"{ex['scenario']}|sig|{me}"][ok]
            e = s / z["cnt"][ok]
            cum = np.cumsum(s)
            a0, a1 = axes[2 * ci, mi], axes[2 * ci + 1, mi]
            a0.bar(x, e, width=1.0, color=np.where(e > 0, colp, coln), linewidth=0)
            a0.axhline(0, color="#444", linewidth=0.6)
            a1.plot(x, cum, color="#333", linewidth=1.3)
            a1.axhline(0, color="#444", linewidth=0.6)
            for b in bounds:
                a0.axvline(b, color="#bbb", linewidth=0.6, linestyle=":")
                a1.axvline(b, color="#bbb", linewidth=0.6, linestyle=":")
            pos, neg = int((e > 0).sum()), int((e < 0).sum())
            a0.set_title(f"{ex['scenario']} · {'RWG' if me == 'rwg' else 'v5'}: dni dodatnie {pos}, ujemne {neg}; "
                         f"suma {cum[-1]:+.2f} nat", fontsize=9, loc="left")
            a0.set_ylabel("efekt dnia\n[nat / min]", fontsize=8)
            a1.set_ylabel("suma narastająca\n[nat]", fontsize=8)
            for a in (a0, a1):
                a.tick_params(labelsize=7)
                for sp in ("top", "right"):
                    a.spines[sp].set_visible(False)
            data.append({"example": ex, "method": me, "day_effect": [float(v) for v in e],
                         "cumulative_sum": [float(v) for v in cum], "days_pos": pos, "days_neg": neg})
    for a in axes[-1]:
        a.set_xlabel("kolejne pełne doby UTC ocenianych walidacji (linie kropkowane = granice foldów)", fontsize=8)
    fig.suptitle("Dzienny wpływ cechy i jego narastająca suma — przykłady kontrolne o przeciwnych znakach częstości "
                 "i bilansu\n" + ";  ".join(ex["label"] for ex in examples), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("png", "svg"):
        fig.savefig(figs / f"daily_effect_conflict.{ext}", dpi=140)
    plt.close(fig)
    (figs / "figure_data.json").write_text(json.dumps(data), encoding="utf-8")
    log(f"figure written to {figs}")


# ------------------------------------------------------------------------------------------------ run
def run(log=print) -> dict:
    cfg = mch_real.load_config()
    root = mch_real.out_root(cfg)
    rep = ROOT / cfg["output"]["reports"]
    rep.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text())
    crecs = list(mch_real.bank_read(root, "controls").values())
    mrecs = list(mch_real.bank_read(root, "market").values())
    rows, per, scoring = control_tables(crecs, cfg)
    pl.DataFrame(rows).write_csv(rep / "controls_summary.csv")
    pl.DataFrame(per).write_csv(rep / "controls_per_realization.csv")
    pl.DataFrame(scoring).write_csv(rep / "controls_scoring.csv")
    sup = mch_real.SUPPLEMENT
    drecs = list(mch_real.bank_read(root, sup["bank"]).values())
    if drecs:                                     # supplement after the sampled results: all validation minutes
        d_rows, _, d_sc = control_tables(drecs, cfg)
        same = [r for r in crecs if r["context"] == sup["context"] and r["real"] < sup["realizations"]]
        _, _, s_sc = control_tables(same, cfg)
        pl.DataFrame(d_rows).write_csv(rep / "controls_dense_summary.csv")
        pl.DataFrame([dict(x, rows="dense") for x in d_sc] + [dict(x, rows="sampled") for x in s_sc]
                     ).write_csv(rep / "controls_dense_scoring.csv")
    items, dense = market_tables(mrecs, root)
    pl.DataFrame(items, infer_schema_length=None).write_csv(rep / "market_items.csv")
    pl.DataFrame(dense).write_csv(rep / "market_dense_vs_sample.csv")
    pl.DataFrame(noise_table(items)).write_csv(rep / "market_noise.csv")
    pl.DataFrame([{"teacher": SHORT[s], **r} for s, v in plan["known_answer_check"]["truth"].items() for r in v]
                 ).write_csv(rep / "truth_check.csv")
    pool = [r for r in mrecs if r["kind"] == "pool" and r["mode"] == "sampled"]
    checks = {
        "plan_key": plan["plan_key"], "known_answer_check_ok": plan["known_answer_check"]["ok"],
        "control_records": len(crecs), "control_records_planned": plan["counts"]["control_records"],
        "market_records": len(mrecs), "market_records_planned": plan["counts"]["market_records"],
        "bank_agreement": {me: {"compared": sum(1 for r in pool if r["method"] == me and r.get("bank")),
                                "equal": sum(1 for r in pool if r["method"] == me and (r.get("bank") or {}).get("equal")),
                                "max_abs_diff": max([(r["bank"] or {}).get("max_abs_diff", 0.0) for r in pool
                                                     if r["method"] == me and r.get("bank")] or [None])}
                           for me in mch_real.METHODS},
        "rows_sum_minus_native_max_abs": {me: max(abs(r["rows_sum_minus_native"]) for r in mrecs
                                                  if r["method"] == me) for me in mch_real.METHODS},
        "sampled_vs_dense_rows_max_abs_diff": {me: max(r["sampled_vs_dense_rows_max_abs_diff"] for r in mrecs
                                                       if r["method"] == me) for me in mch_real.METHODS},
        "controls_rows_sum_vs_native": _control_sum_check(crecs, root)}
    (rep / "checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    if (root / "costs.json").exists():
        (rep / "costs.json").write_text((root / "costs.json").read_text(), encoding="utf-8")
    tm = [r["timing"] for r in crecs if "timing" in r]
    ctime = {}
    for r in crecs:
        if "timing" in r:
            ctime.setdefault(r["context"], []).append(r["timing"])
    (rep / "controls_timing.json").write_text(json.dumps(
        {cx: {k: float(np.mean([t[k] for t in v])) for k in v[0]} | {"units": len(v)} for cx, v in ctime.items()},
        indent=1), encoding="utf-8")
    _ = tm
    t0 = cfg["teachers"][1]
    figure(root, rep, cfg, [
        {"teacher": t0, "context": "ctx25", "real": 0, "scenario": "CAs",
         "label": "CAs: 70% dni +0,014, 30% dni −0,035"},
        {"teacher": t0, "context": "ctx25", "real": 0, "scenario": "CBw",
         "label": "CBw: 70% dni −0,004, 30% dni +0,035"}], log=log)
    log(f"tables written to {rep}: {len(crecs)} control records, {len(mrecs)} market records")
    return checks


def _control_sum_check(crecs: list, root: Path) -> dict:
    """Day sums (all periods, partial included) against the native raw value of every control record."""
    worst = {me: 0.0 for me in mch_real.METHODS}
    cache = {}
    for r in crecs:
        u = r["unit"].replace("|", "__")
        if u not in cache:
            cache.clear()
            cache[u] = mch_real.load_days(root, "controls", u)
        tot = float(cache[u][f"{r['scenario']}|{r['feature']}|{r['method']}"].sum())
        if r["method"] == "rwg":
            nat = sum(f["g_sum"][0] for f in r["fold_native"])
        else:
            nat = sum(f["L_control"] - f["L"][0] for f in r["fold_native"])
        worst[r["method"]] = max(worst[r["method"]], abs(tot - nat))
    return worst
