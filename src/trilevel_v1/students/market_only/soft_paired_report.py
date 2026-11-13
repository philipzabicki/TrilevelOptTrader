"""Tables, figures and figure data of the paired hard vs soft comparison (student_soft_target_paired_v2).

Reads the saved artefacts only (plan, reconstruction, predictions manifest, q_val manifests, compare files); nothing
is trained, predicted or executed here. Missing pieces stay null with a status, never 0. Aggregation per Oracle:
9 paired differences soft - hard (equal mean over folds, median, sd, range, counts); never one winner over both."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json

from .. import common as C
from . import paired_metrics as PM
from . import soft_paired as SPP

STAMP = "20261113"
NAME = f"student_soft_target_paired_comparison_{STAMP}"
HARD_C, SOFT_C, MUTED, INK, GRID = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#e4e3df"
_j = SPP._j

# (key, getter path, better) of the per-variant scalar metrics
METRICS = [
    ("J", ("J",), "lower"), ("L_position", ("metrics_summary", "L_position"), "lower"),
    ("F1_TOL5", ("metrics_summary", "F1_TOL5"), "higher"), ("precision_TOL5", ("metrics_summary", "precision_TOL5"), "higher"),
    ("recall_TOL5", ("metrics_summary", "recall_TOL5"), "higher"), ("events_pred", ("metrics_summary", "events_pred"), "info"),
    ("extra_TOL5", ("metrics_summary", "extra_TOL5"), "lower"), ("missed_TOL5", ("metrics_summary", "missed_TOL5"), "lower"),
    ("error_rows", ("metrics_summary", "error_rows"), "lower"),
    ("nll_hard", ("prob", "all", "nll"), "lower"), ("brier_hard", ("prob", "all", "brier"), "lower"),
    ("ce_q", ("prob", "all", "ce_q"), "lower"), ("kl_q", ("prob", "all", "kl_q"), "lower"), ("d_b", ("prob", "all", "d_b"), "lower"),
    ("kl_q_near", ("prob", "near_change_le15", "kl_q"), "lower"), ("kl_q_far", ("prob", "far_from_change", "kl_q"), "lower"),
    ("nll_hard_near", ("prob", "near_change_le15", "nll"), "lower"), ("nll_hard_far", ("prob", "far_from_change", "nll"), "lower"),
    ("G", ("G", "G"), "higher"), ("G_per_day", ("G_per_day",), "higher"),
]
LEDGER = [
    ("pnl_usdc", ("economics", "pnl_usdc"), "higher"), ("equity_final", ("economics", "equity_final"), "higher"),
    ("max_drawdown_close", ("economics", "max_drawdown_close"), "higher"), ("fees", ("economics", "fees"), "lower"),
    ("funding", ("economics", "funding"), "higher"), ("turnover_usdc", ("economics", "turnover_usdc"), "lower"),
    ("openings", ("economics", "openings"), "info"), ("closes_real", ("economics", "closes_real"), "info"),
    ("reversals", ("economics", "reversals"), "info"), ("refused_rows", ("economics", "refused_rows"), "info"),
    ("minutes_to_equity_le_50pct", ("drawdown_times", "le_0.5"), "higher"),
    ("minutes_to_equity_le_10pct", ("drawdown_times", "le_0.1"), "higher"),
    ("mean_equity_over_equity0", ("drawdown_times", "mean_equity_over_equity0"), "higher"),
    ("share_correct_LONG_min", ("segments_raw", "LONG", "minute_pooled", "share_correct"), "higher"),
    ("share_correct_SHORT_min", ("segments_raw", "SHORT", "minute_pooled", "share_correct"), "higher"),
    ("share_correct_FLAT_min", ("segments_raw", "FLAT", "minute_pooled", "share_correct"), "higher"),
    ("seg_mean_share_correct_LONG", ("segments_raw", "LONG", "segment_mean", "share_correct"), "higher"),
    ("seg_mean_share_correct_SHORT", ("segments_raw", "SHORT", "segment_mean", "share_correct"), "higher"),
    ("seg_mean_longest_correct_LONG", ("segments_raw", "LONG", "segment_mean", "longest_correct_over_length"), "higher"),
    ("seg_mean_longest_correct_SHORT", ("segments_raw", "SHORT", "segment_mean", "longest_correct_over_length"), "higher"),
    ("changes_inside_per_1000_LONG", ("segments_raw", "LONG", "minute_pooled", "student_changes_inside_per_1000_min"), "lower"),
    ("changes_inside_per_1000_SHORT", ("segments_raw", "SHORT", "minute_pooled", "student_changes_inside_per_1000_min"), "lower"),
    ("opposite_share_LONG", ("segments_raw", "LONG", "minute_pooled", "opposite_share"), "lower"),
    ("opposite_share_SHORT", ("segments_raw", "SHORT", "minute_pooled", "opposite_share"), "lower"),
    ("flat_exposure_share", ("segments_raw", "FLAT", "minute_pooled", "directional_exposure_share"), "lower"),
    ("lag_tol5_median", ("lags_raw", "5", "lags", "median"), "info"),
    ("lag_tol5_mean_abs", ("lags_raw", "5", "lags", "mean_abs"), "info"),
    ("lag_tol15_matched", ("lags_raw", "15", "matched"), "higher"),
]


def _get(d, path):
    for p in path:
        if d is None:
            return None
        d = d.get(p) if isinstance(d, dict) else None
    return d


def collect(pc) -> dict:
    plan = _j(pc.pd / "plan.json")
    man = _j(pc.pd / "predictions_manifest.json")
    idx = _j(pc.pd / "compare_index.json")
    if plan is None or man is None or idx is None:
        raise RuntimeError("plan / predictions manifest / compare index missing (run the earlier stages)")
    recon, rows, cmp_all, qv = {}, [], {}, {}
    for o in SPP.APPROVED_ORACLES:
        r = _j(pc.hd / o / "reconstruction.json")
        recon[o] = r
        cmp_all[o] = {}
        for k in range(SPP.N_FOLDS):
            c = _j(pc.pd / "compare" / o / f"fold{k}.json")
            cmp_all[o][k] = c
            qm = _j(SPP.qval_dir(pc, o, k) / "manifest.json")
            qv[f"{o}/fold{k}"] = {"complete": bool(qm and qm.get("complete")), "soft_share": qm.get("soft_share") if qm else None,
                                  "n_events": qm.get("n_events") if qm else None, "seconds_joint": qm.get("seconds_joint") if qm else None,
                                  "gate": qm["export_gate"]["status"] if qm else "MISSING"}
            for vid, v in c["variants"].items():
                row = {"oracle": o, "fold": k, "valid_utc": c["valid_utc"], "variant": vid, "arm": v["variant"]["arm"],
                       "epoch": v["variant"]["epoch"], "roles": "+".join(v["variant"]["roles"]), "ledger": v["variant"]["ledger"],
                       "J_from_predictions_equals_recorded": v["J_from_predictions_equals_recorded"],
                       "raw_vs_executed_rows_differ": v["raw_vs_executed_rows_differ"]}
                for key, path, _ in METRICS + LEDGER:
                    row[key] = _get(v, path)
                row["G_status"] = v["G"]["status"]
                row["reference_G"] = c["reference_G"]["G"]
                row["reference_pnl_usdc"] = c["reference_economics"]["economics"]["pnl_usdc"]
                row["block_days"] = c["block_days"]
                rows.append(row)
    return {"plan": plan, "manifest": man, "index": idx, "recon": recon, "rows": rows, "compare": cmp_all, "q_val": qv}


def summaries(col: dict) -> dict:
    """Per Oracle and comparison: paired soft - hard of every metric (direction labelled)."""
    out = {}
    rows = col["rows"]
    for o in SPP.APPROVED_ORACLES:
        out[o] = {}
        by = {(r["fold"], r["variant"]): r for r in rows if r["oracle"] == o}
        for pn, (h, s) in SPP.pairs(o).items():
            mets = METRICS + (LEDGER if pn in ("A", "B") else [])
            d = {}
            for key, _, better in mets:
                hv = [by[(k, h)][key] for k in range(SPP.N_FOLDS)]
                sv = [by[(k, s)][key] for k in range(SPP.N_FOLDS)]
                d[key] = PM.paired(hv, sv, "lower" if better == "info" else better)
                d[key]["direction"] = better
            if pn in ("A", "B"):
                ds = [col["compare"][o][k]["pairs"][pn].get("decisions") for k in range(SPP.N_FOLDS)]
                if all(x is not None for x in ds):
                    d["decisions"] = {
                        "A_mean_all_rows": [x["A"]["mean_all_rows"] for x in ds],
                        "A_sum": [x["A"]["sum"] for x in ds],
                        "changed_share": [x["changed"]["share"] for x in ds],
                        "corrections": [x["categories"]["correction_hard_wrong_soft_correct"]["minutes"] for x in ds],
                        "regressions": [x["categories"]["regression_hard_correct_soft_wrong"]["minutes"] for x in ds],
                        "long_short_swap": [x["changed"]["long_short_swap"] for x in ds],
                        "flat_to_direction": [x["changed"]["flat_to_direction"] for x in ds],
                        "direction_to_flat": [x["changed"]["direction_to_flat"] for x in ds],
                        "identity_ok": all(x["A"]["identity_delta_R_equals_minus_mean_A"] for x in ds)}
            out[o][pn] = {"hard": h, "soft": s, "metrics": d}
    return out


# ------------------------------------------------------------------------------------------------ figures
def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)


def _save(fig, d: Path, name: str) -> list:
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in ("png", "svg"):
        p = d / f"{name}.{ext}"
        fig.savefig(p, dpi=150 if ext == "png" else None, bbox_inches="tight")
        out.append(p.name)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return out


def figures(col: dict, summ: dict, d: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = col["rows"]
    files, data = {}, {}
    folds = np.arange(SPP.N_FOLDS)
    lab = {"f0.25_h0": "f0.25_h0 (rzadki)", "funl_h0": "funl_h0 (gęsty)"}

    def val(o, vid, key):
        by = {(r["fold"], r["variant"]): r for r in rows if r["oracle"] == o}
        return np.array([np.nan if by[(k, vid)][key] is None else by[(k, vid)][key] for k in folds], float)

    # 1. paired J (A) and delta J per fold (A, B)
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.4))
    data["paired_J"] = {}
    for i, o in enumerate(SPP.APPROVED_ORACLES):
        (h, s), (_, sb) = SPP.pairs(o)["A"], SPP.pairs(o)["B"]
        jh, js, jb = val(o, h, "J"), val(o, s, "J"), val(o, sb, "J")
        ax = axs[0, i]
        for k in folds:
            ax.plot([k - 0.12, k + 0.12], [jh[k], js[k]], color=MUTED, lw=0.8)
        ax.scatter(folds - 0.12, jh, s=30, color=HARD_C, label=f"hard (epoka {h.split('ep')[1]})", zorder=3)
        ax.scatter(folds + 0.12, js, s=30, color=SOFT_C, label=f"soft (epoka {s.split('ep')[1]})", zorder=3)
        ax.set_title(f"{lab[o]}: J walidacji, porównanie A", fontsize=9, color=INK)
        ax.set_xticks(folds)
        ax.set_xlabel("fold", fontsize=8)
        ax.set_ylabel("J (niżej = lepiej)", fontsize=8)
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
        ax = axs[1, i]
        ax.bar(folds - 0.18, js - jh, width=0.34, color=SOFT_C, label=f"A: soft ep{s.split('ep')[1]} − hard ep{h.split('ep')[1]}")
        ax.bar(folds + 0.18, jb - jh, width=0.34, color=SOFT_C, alpha=0.45, hatch="//", edgecolor=SOFT_C,
               label=f"B: soft ep{sb.split('ep')[1]} − hard ep{h.split('ep')[1]}")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(folds)
        ax.set_xlabel("fold", fontsize=8)
        ax.set_ylabel("ΔJ soft − hard (< 0: soft lepszy)", fontsize=8)
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
        data["paired_J"][o] = {"hard": jh.tolist(), "soft_A": js.tolist(), "soft_B": jb.tolist()}
    fig.tight_layout()
    files["paired_J"] = _save(fig, d, "paired_J")

    # 2. J and KL over the common epochs + A points
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.4))
    data["epoch_curves"] = {}
    for i, o in enumerate(SPP.APPROVED_ORACLES):
        Eh, Es = SPP.HARD_EPOCHS[o], SPP.SOFT_SELECTED[o]
        ep = np.arange(1, Eh + 1)
        dd = {}
        for j, (key, yl) in enumerate((("J", "J (niżej = lepiej)"), ("kl_q", "KL(q_val‖p) [nat] (niżej = lepiej)"))):
            ax = axs[j, i]
            for arm, colr in (("hard", HARD_C), ("soft", SOFT_C)):
                m = np.array([np.nanmean(val(o, f"{arm}_ep{e}", key)) for e in ep])
                lo = np.array([np.nanmin(val(o, f"{arm}_ep{e}", key)) for e in ep])
                hi = np.array([np.nanmax(val(o, f"{arm}_ep{e}", key)) for e in ep])
                ax.fill_between(ep, lo, hi, color=colr, alpha=0.12, lw=0)
                ax.plot(ep, m, color=colr, lw=2, marker="o", ms=5, label=f"{arm}: średnia 9 foldów (pas: min–max)")
                dd[f"{arm}_{key}_mean"] = m.tolist()
            sa = np.nanmean(val(o, f"soft_ep{Es}", key))
            ax.scatter([Es], [sa], marker="D", s=50, color=SOFT_C, edgecolor=INK, zorder=4, label=f"soft epoka {Es} (A)")
            ax.scatter([Eh], [np.nanmean(val(o, f"hard_ep{Eh}", key))], marker="D", s=50, color=HARD_C, edgecolor=INK,
                       zorder=4, label=f"hard epoka {Eh} (A, B)")
            dd[f"soft_A_{key}_mean"] = float(sa)
            ax.set_xlabel("epoka", fontsize=8)
            ax.set_ylabel(yl, fontsize=8)
            ax.set_xticks(sorted(set(ep.tolist() + [Es])))
            ax.set_title(f"{lab[o]}: {key} po wspólnych epokach", fontsize=9, color=INK)
            ax.legend(fontsize=6.5, frameon=False)
            _style(ax)
        data["epoch_curves"][o] = dd
    fig.tight_layout()
    files["epoch_curves"] = _save(fig, d, "epoch_curves")

    # 3. P / R / F1 vs tolerance
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.4))
    data["tolerance"] = {}
    for i, o in enumerate(SPP.APPROVED_ORACLES):
        (h, s), (_, sb) = SPP.pairs(o)["A"], SPP.pairs(o)["B"]
        dd = {}
        for j, met in enumerate(("precision", "recall", "f1")):
            ax = axs[i, j]
            for vid, colr, ls, nm in ((h, HARD_C, "-", f"hard ep{h.split('ep')[1]}"),
                                      (s, SOFT_C, "-", f"soft ep{s.split('ep')[1]} (A)"),
                                      (sb, SOFT_C, "--", f"soft ep{sb.split('ep')[1]} (B)")):
                if vid == s and pn_same(s, sb):
                    continue
                cur = np.array([[c[met] for c in col["compare"][o][k]["variants"][vid]["event_curves_raw"]] for k in folds])
                ax.plot(PM.TOLERANCES, cur.mean(0), color=colr, ls=ls, lw=2, label=nm)
                dd[f"{vid}_{met}"] = cur.mean(0).tolist()
            ax.axvline(5, color=MUTED, lw=0.8, ls=":")
            ax.text(5.2, ax.get_ylim()[1] * 0.95, "TOL5", fontsize=7, color=MUTED, va="top")
            ax.set_xlabel("tolerancja [min]", fontsize=8)
            ax.set_ylabel(f"{met} (średnia 9 foldów)", fontsize=8)
            ax.set_title(f"{lab[o]}: {met}", fontsize=9, color=INK)
            ax.legend(fontsize=7, frameon=False)
            _style(ax)
        data["tolerance"][o] = dd
    fig.tight_layout()
    files["tolerance_curves"] = _save(fig, d, "tolerance_curves")

    # 4. decisions: categories + A profile around reference changes
    cats = ("both_correct", "correction_hard_wrong_soft_correct", "regression_hard_correct_soft_wrong",
            "both_wrong_same_class", "both_wrong_different_class")
    cat_lab = ("oba trafiają", "poprawka soft", "regresja soft", "oba błędne, ta sama klasa", "oba błędne, różne klasy")
    cat_col = ("#c9c7c0", SOFT_C, HARD_C, "#8a8984", "#4a4946")
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.6))
    data["decisions"] = {}
    for i, o in enumerate(SPP.APPROVED_ORACLES):
        ax = axs[0, i]
        dd = {}
        for pi, pn in enumerate(("A", "B")):
            sh = np.zeros(len(cats))
            for k in folds:
                dc = col["compare"][o][k]["pairs"][pn].get("decisions")
                if dc is None:
                    continue
                sh += np.array([dc["categories"][c]["minutes"] for c in cats]) / dc["minutes"]
            sh /= SPP.N_FOLDS
            left = 0.0
            for ci in range(len(cats)):
                ax.barh(pi, sh[ci], left=left, color=cat_col[ci], edgecolor="white", lw=1,
                        label=cat_lab[ci] if pi == 0 else None)
                if sh[ci] > 0.08:
                    ax.text(left + sh[ci] / 2, pi, f"{100 * sh[ci]:.1f}%", ha="center", va="center", fontsize=7,
                            color="white" if ci in (1, 2, 4) else INK)
                left += sh[ci]
            dd[pn] = sh.tolist()
        hA, sA = SPP.pairs(o)["A"]
        hB, sB = SPP.pairs(o)["B"]
        ax.set_yticks([0, 1])
        ax.set_yticklabels([f"A: {hA} → {sA}", f"B: {hB} → {sB}"], fontsize=8)
        ax.set_xlabel("udział minut (średnia 9 foldów; względem twardej referencji)", fontsize=8)
        ax.set_title(f"{lab[o]}: decyzje argmax hard → soft", fontsize=9, color=INK)
        ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.25))
        _style(ax)
        ax = axs[1, i]
        prof = [col["compare"][o][k]["pairs"]["A"].get("event_profile") for k in folds]
        if all(p is not None for p in prof):
            dgrid = np.array(prof[0]["d"])
            cnt = np.array([p["count"] for p in prof], float)
            w = cnt.sum(0)
            hc = (np.array([p["hard_correct"] for p in prof]) * cnt).sum(0) / np.maximum(w, 1)
            scc = (np.array([p["soft_correct"] for p in prof]) * cnt).sum(0) / np.maximum(w, 1)
            qh = (np.array([p["q_of_hard_argmax"] for p in prof]) * cnt).sum(0) / np.maximum(w, 1)
            qs = (np.array([p["q_of_soft_argmax"] for p in prof]) * cnt).sum(0) / np.maximum(w, 1)
            ax.plot(dgrid, hc, color=HARD_C, lw=2, label="hard: zgodność z twardą referencją")
            ax.plot(dgrid, scc, color=SOFT_C, lw=2, label="soft: zgodność z twardą referencją")
            ax.plot(dgrid, qh, color=HARD_C, lw=1.4, ls="--", label="hard: masa q_val wybranej klasy")
            ax.plot(dgrid, qs, color=SOFT_C, lw=1.4, ls="--", label="soft: masa q_val wybranej klasy")
            ax.axvline(0, color=MUTED, lw=0.8, ls=":")
            dd["profile"] = {"d": dgrid.tolist(), "hard_correct": hc.tolist(), "soft_correct": scc.tolist(),
                             "q_hard": qh.tolist(), "q_soft": qs.tolist(), "events": int(sum(p["events"] for p in prof)),
                             "unique_minutes": int(sum(p["unique_minutes"] for p in prof))}
            ax.set_title(f"{lab[o]}: wokół zmian referencji (A; {dd['profile']['events']} zmian, "
                         f"{dd['profile']['unique_minutes']} unikalnych minut)", fontsize=8.5, color=INK)
        ax.set_xlabel("minuta etykiety − minuta zmiany referencji [min]", fontsize=8)
        ax.set_ylabel("udział / średnia masa", fontsize=8)
        ax.legend(fontsize=6.5, frameon=False)
        _style(ax)
        data["decisions"][o] = dd
    fig.tight_layout()
    files["decisions"] = _save(fig, d, "decisions")

    # 5. continuity of the correct position (A)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    data["continuity"] = {}
    for i, o in enumerate(SPP.APPROVED_ORACLES):
        ax = axs[i]
        h, s = SPP.pairs(o)["A"]
        keys = [("share_correct_LONG_min", "LONG: minuty poprawne"), ("share_correct_SHORT_min", "SHORT: minuty poprawne"),
                ("seg_mean_longest_correct_LONG", "LONG: najdł. poprawny / odcinek"),
                ("seg_mean_longest_correct_SHORT", "SHORT: najdł. poprawny / odcinek"),
                ("opposite_share_LONG", "LONG: pozycja przeciwna"), ("opposite_share_SHORT", "SHORT: pozycja przeciwna")]
        x = np.arange(len(keys))
        hv = [np.nanmean(val(o, h, kk)) for kk, _ in keys]
        sv = [np.nanmean(val(o, s, kk)) for kk, _ in keys]
        ax.bar(x - 0.18, hv, 0.34, color=HARD_C, label=f"hard ep{h.split('ep')[1]}")
        ax.bar(x + 0.18, sv, 0.34, color=SOFT_C, label=f"soft ep{s.split('ep')[1]}")
        ax.set_xticks(x)
        ax.set_xticklabels([nm for _, nm in keys], rotation=25, ha="right", fontsize=7)
        ax.set_ylabel("udział (średnia 9 foldów)", fontsize=8)
        ax.set_title(f"{lab[o]}: ciągłość poprawnej pozycji (A)", fontsize=9, color=INK)
        ax.legend(fontsize=7, frameon=False)
        _style(ax)
        data["continuity"][o] = {"keys": [kk for kk, _ in keys], "hard": hv, "soft": sv}
    fig.tight_layout()
    files["continuity"] = _save(fig, d, "continuity")

    # 6. paired PnL and G (A, B)
    fig, axs = plt.subplots(2, 2, figsize=(11, 6.4))
    data["economics"] = {}
    for i, o in enumerate(SPP.APPROVED_ORACLES):
        (h, s), (_, sb) = SPP.pairs(o)["A"], SPP.pairs(o)["B"]
        dd = {}
        for j, (key, yl) in enumerate((("pnl_usdc", "PnL netto bloku [USDC] (start 10 000)"),
                                       ("G_per_day", "G ciągły v2 na dobę [log] (wyżej = lepiej)"))):
            ax = axs[j, i]
            a, b, c = val(o, h, key), val(o, s, key), val(o, sb, key)
            ax.scatter(folds - 0.2, a, color=HARD_C, s=28, label=f"hard ep{h.split('ep')[1]}", zorder=3)
            ax.scatter(folds, b, color=SOFT_C, s=28, label=f"soft ep{s.split('ep')[1]} (A)", zorder=3)
            ax.scatter(folds + 0.2, c, facecolor="white", edgecolor=SOFT_C, s=28, label=f"soft ep{sb.split('ep')[1]} (B)", zorder=3)
            ax.axhline(0, color=INK, lw=0.8)
            if key == "pnl_usdc":
                ax.axhline(-10000, color=MUTED, lw=0.8, ls=":")
            ax.set_xticks(folds)
            ax.set_xlabel("fold (osobny rachunek, start 10 000 USDC)", fontsize=8)
            ax.set_ylabel(yl, fontsize=8)
            ax.set_title(f"{lab[o]}: {key}", fontsize=9, color=INK)
            ax.legend(fontsize=7, frameon=False)
            _style(ax)
            dd[key] = {"hard": a.tolist(), "soft_A": b.tolist(), "soft_B": c.tolist()}
        data["economics"][o] = dd
    fig.tight_layout()
    files["economics"] = _save(fig, d, "economics")

    # 7. equity paths of every fold (A arms + B soft), per Oracle small multiples
    import polars as pl
    for o in SPP.APPROVED_ORACLES:
        (h, s), (_, sb) = SPP.pairs(o)["A"], SPP.pairs(o)["B"]
        fig, axs = plt.subplots(3, 3, figsize=(11, 7.5), sharey=True)
        for k in folds:
            ax = axs.flat[k]
            for vid, colr, ls in ((h, HARD_C, "-"), (s, SOFT_C, "-"), (sb, SOFT_C, "--")):
                if vid == s and pn_same(s, sb):
                    continue
                ev = _j(C.ROOT / col["manifest"]["predictions"][f"{o}/fold{k}/{vid}"]["eval_json"])
                eq = pl.read_parquet(C.ROOT / ev["files"]["equity"])["equity"].to_numpy()
                t = np.arange(len(eq)) / 1440.0
                ax.plot(t[::30], np.maximum(eq[::30], 1e-2), color=colr, ls=ls, lw=1.2)   # every 30th minute (file size)
            ax.set_yscale("log")
            ax.set_title(f"fold {k} ({col['compare'][o][k]['valid_utc'][0][:10]})", fontsize=8, color=INK)
            ax.axhline(1e4, color=MUTED, lw=0.6, ls=":")
            _style(ax)
            if k % 3 == 0:
                ax.set_ylabel("equity [USDC, log]", fontsize=8)
            if k >= 6:
                ax.set_xlabel("doba bloku", fontsize=8)
        from matplotlib.lines import Line2D
        fig.legend([Line2D([], [], color=HARD_C), Line2D([], [], color=SOFT_C), Line2D([], [], color=SOFT_C, ls="--")],
                   [f"hard ep{h.split('ep')[1]}", f"soft ep{s.split('ep')[1]} (A)", f"soft ep{sb.split('ep')[1]} (B)"],
                   loc="upper center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.965))
        fig.suptitle(f"{lab[o]}: ścieżki equity każdego bloku walidacji (osobne rachunki)", fontsize=9, y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        files[f"equity_{o}"] = _save(fig, d, f"equity_{o.replace('.', 'p')}")
    return {"files": files, "data": data}


def pn_same(a, b) -> bool:
    return a == b


# ------------------------------------------------------------------------------------------------ tables
def _f(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, float) and not np.isfinite(x):
        return "—"
    if isinstance(x, (int, np.integer)):
        return f"{int(x)}"
    return f"{x:.{nd}f}"


def tables_md(col: dict, summ: dict) -> str:
    L = ["# Tabele: porównanie sparowane hard vs soft (student_soft_target_paired_v2)", "",
         "Wygenerowane z zapisanych artefaktów (`soft_paired_report.py`). Różnice = soft − hard; kierunek korzyści w "
         "kolumnie „lepiej”. Średnia = równa średnia 9 foldów. Foldy: soft lepszy / gorszy / remis.", ""]
    L += ["## Rekonstrukcja hard", "", "| Oracle | fold | epoka | J stare | J nowe | metryki | ślad treningu |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for o in SPP.APPROVED_ORACLES:
        r = col["recon"][o]
        for k in range(SPP.N_FOLDS):
            au = r["folds"][str(k)]["audit"]
            for m in au["old_metrics"]["per_epoch"]:
                L.append(f"| {o} | {k} | {m['epoch']} | {m['J_old']!r} | {m['J_new']!r} | "
                         f"{'identyczne' if m['identical'] else str(len(m['differences'])) + ' różnic'} | "
                         f"{au['training_trace']['status']} |")
    L.append("")
    for o in SPP.APPROVED_ORACLES:
        for pn in ("A", "B"):
            s = summ[o][pn]
            L += [f"## {o} — porównanie {pn}: {s['hard']} vs {s['soft']}", "",
                  "| metryka | lepiej | hard (śr.) | soft (śr.) | Δ śr. | Δ mediana | Δ sd | Δ min | Δ max | soft lepszy / gorszy / remis |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for key, d in s["metrics"].items():
                if key == "decisions":
                    continue
                nd = 2 if key in ("pnl_usdc", "equity_final", "fees", "funding", "turnover_usdc") else 5
                cnt = "—" if d["direction"] == "info" else f"{d['folds_soft_better']} / {d['folds_soft_worse']} / {d['folds_tie']}"
                L.append(f"| {key} | {d['direction']} | {_f(d['hard_mean'], nd)} | {_f(d['soft_mean'], nd)} | "
                         f"{_f(d['diff_mean'], nd)} | {_f(d['diff_median'], nd)} | {_f(d['diff_sd'], nd)} | "
                         f"{_f(d['diff_min'], nd)} | {_f(d['diff_max'], nd)} | {cnt}" + (f" (brak {d['n_missing']})" if d['n_missing'] else "") + " |")
            dc = s["metrics"].get("decisions")
            if dc:
                L += ["", "| fold | A średnio (wszystkie minuty) | udział zmienionych | poprawki | regresje | LONG↔SHORT | FLAT→kier. | kier.→FLAT |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- |"]
                for k in range(SPP.N_FOLDS):
                    L.append(f"| {k} | {dc['A_mean_all_rows'][k]:.5f} | {dc['changed_share'][k]:.4f} | {dc['corrections'][k]} | "
                             f"{dc['regressions'][k]} | {dc['long_short_swap'][k]} | {dc['flat_to_direction'][k]} | "
                             f"{dc['direction_to_flat'][k]} |")
                L.append(f"\nTożsamość ΔR_q = −mean(A) we wszystkich foldach: {dc['identity_ok']}.")
            L.append("")
        cur = [pn for pn in summ[o] if pn.startswith("B_curve")]
        L += [f"## {o} — krzywe wspólnych epok (B)", "", "| epoka | J hard | J soft | KL hard | KL soft | G/doba hard | G/doba soft |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for pn in cur:
            m = summ[o][pn]["metrics"]
            L.append(f"| {pn.split('ep')[1]} | {_f(m['J']['hard_mean'], 5)} | {_f(m['J']['soft_mean'], 5)} | "
                     f"{_f(m['kl_q']['hard_mean'], 5)} | {_f(m['kl_q']['soft_mean'], 5)} | {_f(m['G_per_day']['hard_mean'], 4)} | "
                     f"{_f(m['G_per_day']['soft_mean'], 4)} |")
        L.append("")
    return "\n".join(L) + "\n"


def build_report(pc) -> dict:
    import polars as pl
    col = collect(pc)
    summ = summaries(col)
    rep = C.ROOT / "reports"
    figd = rep / f"{NAME}_figs"
    fg = figures(col, summ, figd)
    atomic_write_json(fg["data"], figd / "figure_data.json")
    table = {"protocol_version": pc.cfg["protocol_version"], "rows": col["rows"], "summaries": summ, "q_val": col["q_val"],
             "reconstruction": {o: {"status_counts": col["recon"][o]["status_counts"],
                                    "folds": {k: {"status": v["audit"]["status"],
                                                  "trace": v["audit"]["training_trace"]["status"],
                                                  "inputs_ok": v["audit"]["inputs_recipe_schedule"]["ok"],
                                                  "metrics_ok": v["audit"]["old_metrics"]["ok"]}
                                              for k, v in col["recon"][o]["folds"].items()}}
                                for o in SPP.APPROVED_ORACLES},
             "hashes": {"before": col["index"]["hashes_unchanged_before"], "after": col["index"]["hashes_unchanged_after"]},
             "figures": fg["files"]}
    atomic_write_json(table, rep / f"{NAME}_table.json")
    flat = [{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()} for r in col["rows"]]
    pl.DataFrame(flat, infer_schema_length=None).write_csv(rep / f"{NAME}_table.csv")
    (rep / f"{NAME}_tables.md").write_text(tables_md(col, summ), encoding="utf-8")
    return table
