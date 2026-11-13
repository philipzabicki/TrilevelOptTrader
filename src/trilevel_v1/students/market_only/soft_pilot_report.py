"""Machine table, tables markdown and figures of the soft-target Student pilot (student_soft_target_pilot_v1).

Reads the saved artefacts only (plan, label manifests, soft calibration, evaluations, hard-baseline audit); nothing
is trained or predicted here. Hard economics that are not available are written as null with a status, never 0."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json

from .. import common as C
from .. import v2common as V
from . import soft_pilot as SPL

STAMP = "20261113"
HARD_C, SOFT_C, MUTED, INK = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b"
METRICS = ("J", "L_position", "F1_TOL5", "precision_TOL5", "recall_TOL5", "matched_TOL5", "missed_TOL5", "extra_TOL5",
           "events_ref", "events_pred", "error_rows", "rows")
ECON = ("pnl_usdc", "equity_final", "max_drawdown_close", "fees", "funding", "turnover_usdc", "openings",
        "closes_real", "reversals", "refused_rows", "open_side_at_end")


def _j(p):
    return SPL._j(p)


def collect(ctx) -> dict:
    rd = SPL.run_dir(ctx.cfg)
    plan = _j(rd / "plan.json")
    rows, curves, summary, audits = [], {}, {}, {}
    for o in SPL.APPROVED_ORACLES:
        od = rd / "oracles" / o
        cal = _j(od / "calibration.json")
        hb = _j(od / "hard_baseline_audit.json")
        if cal is None or hb is None:
            raise RuntimeError(f"{o}: calibration / hard audit missing (run --fit / --evaluate)")
        audits[o] = hb
        hcal = _j(C.ROOT / ctx.cfg["hard_baseline"]["run"] / "oracles" / o / "calibration.json")
        curves[o] = {"hard_means": hb["stopping"]["means"], "hard_folds": hcal["curves_J"],
                     "hard_selected": hb["selected_epoch"], "soft_means": cal["stopping"]["means"],
                     "soft_folds": cal["curves_J"], "soft_selected": cal["selected_epoch"]}
        pm = {(m["oracle"], m["fold"]): m for m in plan["models"]}
        for k in range(SPL.N_FOLDS):
            m = pm[(o, k)]
            lm = _j(rd / "labels" / o / f"fold{k}" / "manifest.json")
            ev = _j(od / "evaluation" / f"fold{k}" / "valid.json")
            hf = next(f for f in hb["folds"] if f["fold"] == k)
            base = {"oracle": o, "fold": k, "train_utc": m["train_utc"], "valid_utc": m["valid_utc"],
                    "train_rows": m["support_rows"], "validation_rows": m["validation_rows"],
                    "n_features": m["n_features"], "params": m["params"]}
            hv = hf["validation_selected_epoch"]
            hard = dict(base, arm="hard", target="hard_indices (refit_20261112 cache)",
                        selected_epoch=hb["selected_epoch"], stop_epoch=hb["stopping"]["epochs_common"],
                        baseline_source=hf["artifacts"]["source"], J_status=hb["J_status"],
                        economics_status=hb["economics_status"],
                        **{x: hv[x] for x in METRICS}, J_executed=None, raw_vs_executed_rows_differ=None,
                        **{x: None for x in ECON}, prediction_sha256=None,
                        label_key=None, soft_share=None)
            ms, e = ev["metrics_summary"], ev["economics"]
            soft = dict(base, arm="soft", target="soft_probabilities (joint v2, tau 0.001, +-15)",
                        selected_epoch=cal["selected_epoch"], stop_epoch=cal["stopping"]["epochs_common"],
                        baseline_source="new fit (this pilot)", J_status="COMPUTED", economics_status="AVAILABLE",
                        **{x: ms[x] for x in METRICS}, J_executed=ev["metrics_executed"]["J"],
                        raw_vs_executed_rows_differ=ev["raw_vs_executed_rows_differ"], **{x: e[x] for x in ECON},
                        prediction_sha256=ev["prediction"]["sha256"],
                        J_recomputed_equals_recorded=ev.get("J_recomputed_equals_recorded"),
                        label_key=lm["key"], soft_share=lm["support_stats"]["soft_share"],
                        ref_pnl_usdc=ev["reference_economics"]["economics"]["pnl_usdc"],
                        ref_fees=ev["reference_economics"]["economics"]["fees"],
                        ref_openings=ev["reference_economics"]["economics"]["openings"],
                        check_ok=ev["status"] == "COMPLETE")
            rows += [hard, soft]
        hs = [r for r in rows if r["oracle"] == o and r["arm"] == "hard"]
        ss = [r for r in rows if r["oracle"] == o and r["arm"] == "soft"]
        s = {}
        for x in ("J", "L_position", "F1_TOL5", "precision_TOL5", "recall_TOL5", "events_pred", "extra_TOL5",
                  "matched_TOL5", "missed_TOL5"):
            a = np.array([r[x] for r in hs], float)
            b = np.array([r[x] for r in ss], float)
            d = b - a
            s[x] = {"hard_mean": float(a.mean()), "soft_mean": float(b.mean()), "diff_mean": float(d.mean()),
                    "diff_sd": float(d.std(ddof=1)), "diff_min": float(d.min()), "diff_max": float(d.max()),
                    "folds_soft_lower": int((d < 0).sum()), "folds_soft_higher": int((d > 0).sum()),
                    "folds_equal": int((d == 0).sum())}
        s["soft_economics"] = {x: {"mean_per_block": float(np.mean([r[x] for r in ss])),
                                   "sum_of_9_independent_blocks": float(np.sum([r[x] for r in ss]))}
                               for x in ("pnl_usdc", "fees", "funding", "turnover_usdc", "openings", "reversals")}
        s["soft_blocks_with_positive_pnl"] = int(sum(r["pnl_usdc"] > 0 for r in ss))
        s["hard_economics"] = {"status": audits[o]["economics_status"], "reason": audits[o].get("economics_reason")}
        s["selected_epoch"] = {"hard": audits[o]["selected_epoch"], "soft": curves[o]["soft_selected"]}
        s["mean_J_selected"] = {"hard": audits[o]["stopping"]["best"], "soft": float(min(curves[o]["soft_means"]))}
        s["new_fold_epochs_soft"] = int(cal["new_fold_epochs"])
        s["soft_train_wall_s"] = cal["seconds"]["train_wall"]
        summary[o] = s
    return {"rows": rows, "curves": curves, "summary": summary, "audits": audits, "plan": plan}


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors="#52514e", labelsize=8)
    ax.grid(axis="y", color="#e6e5e1", linewidth=0.6)
    ax.set_axisbelow(True)


def figures(res: dict, out: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True, exist_ok=True)
    files = []
    O = SPL.APPROVED_ORACLES
    # 1 common J curves
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), facecolor="#fcfcfb")
    for ax, o in zip(axs, O):
        c = res["curves"][o]
        for arm, col in (("hard", HARD_C), ("soft", SOFT_C)):
            for f in c[f"{arm}_folds"]:
                ax.plot(range(1, len(f) + 1), f, color=col, alpha=0.18, linewidth=1)
            mm = c[f"{arm}_means"]
            ax.plot(range(1, len(mm) + 1), mm, color=col, linewidth=2, marker="o", markersize=4,
                    label=f"{arm}: średnia 9 foldów")
            E = c[f"{arm}_selected"]
            ax.plot([E], [mm[E - 1]], marker="o", markersize=9, markerfacecolor="none", markeredgecolor=col,
                    markeredgewidth=2)
            ax.annotate(f"{arm} E={E}", (E, mm[E - 1]), textcoords="offset points", xytext=(6, 6), fontsize=8,
                        color=INK)
        ax.set_title(o, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("epoka", fontsize=8, color="#52514e")
        ax.set_ylabel("walidacyjne J (niżej = lepiej)", fontsize=8, color="#52514e")
        _style(ax)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Wspólne krzywe J (cienkie linie: foldy; kółko: wybrana wspólna epoka)", fontsize=10, x=0.01,
                 ha="left", color=INK)
    fig.tight_layout()
    p = out / "j_curves.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    files.append(p.name)
    # 2 paired J per fold, 3 changes, 4 economics
    rows = res["rows"]

    def arm(o, a, x):
        return [r[x] for r in rows if r["oracle"] == o and r["arm"] == a]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), facecolor="#fcfcfb")
    for ax, o in zip(axs, O):
        h, s = arm(o, "hard", "J"), arm(o, "soft", "J")
        x = np.arange(SPL.N_FOLDS)
        for i in x:
            ax.plot([i, i], [h[i], s[i]], color="#c9c8c3", linewidth=1.5, zorder=1)
        ax.scatter(x, h, color=HARD_C, s=36, zorder=2, label="hard (wspólna epoka hard)", edgecolor="#fcfcfb")
        ax.scatter(x, s, color=SOFT_C, s=36, zorder=3, label="soft (wspólna epoka soft)", edgecolor="#fcfcfb")
        ax.set_xticks(x)
        ax.set_xlabel("fold", fontsize=8, color="#52514e")
        ax.set_ylabel("walidacyjne J", fontsize=8, color="#52514e")
        ax.set_title(o, fontsize=10, color=INK, loc="left")
        _style(ax)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Sparowane J per fold (niżej = lepiej)", fontsize=10, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    p = out / "paired_j.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    files.append(p.name)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), facecolor="#fcfcfb")
    for ax, o in zip(axs, O):
        x = np.arange(SPL.N_FOLDS)
        w = 0.38
        ax.bar(x - w / 2, arm(o, "hard", "extra_TOL5"), w, color=HARD_C, label="hard: dodatkowe zmiany (TOL5)")
        ax.bar(x + w / 2, arm(o, "soft", "extra_TOL5"), w, color=SOFT_C, label="soft: dodatkowe zmiany (TOL5)")
        ax.scatter(x, arm(o, "soft", "events_ref"), color=INK, marker="_", s=160, zorder=3,
                   label="zmiany referencji")
        ax.set_xticks(x)
        ax.set_xlabel("fold", fontsize=8, color="#52514e")
        ax.set_ylabel("liczba zmian pozycji", fontsize=8, color="#52514e")
        ax.set_title(o, fontsize=10, color=INK, loc="left")
        _style(ax)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Dodatkowe zmiany pozycji względem referencji walidacji", fontsize=10, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    p = out / "extra_changes.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    files.append(p.name)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), facecolor="#fcfcfb")
    for ax, o in zip(axs, O):
        x = np.arange(SPL.N_FOLDS)
        w = 0.38
        ax.bar(x - w / 2, arm(o, "soft", "pnl_usdc"), w, color=SOFT_C, label="soft: PnL netto bloku [USDC]")
        ax.bar(x + w / 2, [-v for v in arm(o, "soft", "fees")], w, color="#f2a685", label="soft: −opłaty [USDC]")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.text(0.99, 0.04, "hard: NOT_AVAILABLE (brak wag / predykcji wybranej epoki)", transform=ax.transAxes,
                ha="right", fontsize=7.5, color=HARD_C)
        ax.set_xticks(x)
        ax.set_xlabel("fold (każdy blok od FLAT / 10 000 USDC)", fontsize=8, color="#52514e")
        ax.set_ylabel("USDC", fontsize=8, color="#52514e")
        ax.set_title(o, fontsize=10, color=INK, loc="left")
        _style(ax)
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("Ekonomia walidacji soft (hard niedostępny — nie zero)", fontsize=10, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    p = out / "economics_soft.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    files.append(p.name)
    return files


def _f(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def tables_md(res: dict) -> str:
    L = ["<!-- generated by trilevel_v1.students.market_only.soft_pilot_report (do not edit by hand) -->", ""]
    for o in SPL.APPROVED_ORACLES:
        s = res["summary"][o]
        L += [f"### {o}", "",
              f"Wspólna epoka: hard {s['selected_epoch']['hard']} (średnie J {s['mean_J_selected']['hard']:.6f}), "
              f"soft {s['selected_epoch']['soft']} (średnie J {s['mean_J_selected']['soft']:.6f}); nowe fold-epoki "
              f"soft {s['new_fold_epochs_soft']}.", "",
              "| fold | walidacja | J hard | J soft | Δ J | L_pos hard | L_pos soft | F1 hard | F1 soft | zmiany ref | "
              "zmiany pred hard | zmiany pred soft | dodatkowe hard | dodatkowe soft | J wyk. soft | PnL soft | "
              "opłaty soft | otwarcia soft |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        hs = [r for r in res["rows"] if r["oracle"] == o and r["arm"] == "hard"]
        ss = [r for r in res["rows"] if r["oracle"] == o and r["arm"] == "soft"]
        for h, q in zip(hs, ss):
            L.append(f"| {h['fold']} | {h['valid_utc'][0][:10]} | {h['J']:.4f} | {q['J']:.4f} | {q['J'] - h['J']:+.4f} | "
                     f"{h['L_position']:.4f} | {q['L_position']:.4f} | {h['F1_TOL5']:.4f} | {q['F1_TOL5']:.4f} | "
                     f"{h['events_ref']} | {h['events_pred']} | {q['events_pred']} | {h['extra_TOL5']} | "
                     f"{q['extra_TOL5']} | {q['J_executed']:.4f} | {q['pnl_usdc']:.2f} | {q['fees']:.2f} | "
                     f"{q['openings']} |")
        L += ["", "| metryka | średnia hard | średnia soft | średnia Δ (soft − hard) | sd Δ | min Δ | max Δ | "
                  "foldy soft niżej / wyżej / równo |", "|---|---:|---:|---:|---:|---:|---:|---|"]
        for x in ("J", "L_position", "F1_TOL5", "precision_TOL5", "recall_TOL5", "events_pred", "extra_TOL5",
                  "matched_TOL5", "missed_TOL5"):
            v = s[x]
            nd = 4 if x in ("J", "L_position", "F1_TOL5", "precision_TOL5", "recall_TOL5") else 1
            L.append(f"| {x} | {v['hard_mean']:.{nd}f} | {v['soft_mean']:.{nd}f} | {v['diff_mean']:+.{nd}f} | "
                     f"{v['diff_sd']:.{nd}f} | {v['diff_min']:+.{nd}f} | {v['diff_max']:+.{nd}f} | "
                     f"{v['folds_soft_lower']} / {v['folds_soft_higher']} / {v['folds_equal']} |")
        e = s["soft_economics"]
        L += ["", f"Ekonomia soft (9 niezależnych bloków, każdy od FLAT / 10 000 USDC): średni PnL bloku "
                  f"{e['pnl_usdc']['mean_per_block']:.2f} USDC, suma PnL 9 bloków {e['pnl_usdc']['sum_of_9_independent_blocks']:.2f} "
                  f"USDC (suma niezależnie restartowanych rachunków, nie ciągły portfel), średnie opłaty bloku "
                  f"{e['fees']['mean_per_block']:.2f} USDC, średnio otwarć {e['openings']['mean_per_block']:.1f}; bloki "
                  f"z dodatnim PnL: {s['soft_blocks_with_positive_pnl']}/9. Ekonomia hard: "
                  f"**{s['hard_economics']['status']}**.", ""]
    return "\n".join(L) + "\n"


def build_report(ctx) -> dict:
    import polars as pl
    res = collect(ctx)
    rd = SPL.run_dir(ctx.cfg)
    figs = figures(res, C.ROOT / "reports" / f"student_soft_target_pilot_{STAMP}_figs")
    tab = {"t": V.now(), "kind": "soft_target_pilot_table", "protocol_version": ctx.cfg["protocol_version"],
           "rows": res["rows"], "summary": res["summary"],
           "hard_economics_note": "null hard economics = NOT_AVAILABLE (see summary[*].hard_economics), never zero",
           "figures": figs}
    atomic_write_json(tab, rd / "pilot_table.json")
    atomic_write_json(tab, C.ROOT / "reports" / f"student_soft_target_pilot_{STAMP}_table.json")
    flat = [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in res["rows"]]
    pl.DataFrame(flat, infer_schema_length=None).write_csv(C.ROOT / "reports" / f"student_soft_target_pilot_{STAMP}_table.csv")
    md = tables_md(res)
    (C.ROOT / "reports" / f"student_soft_target_pilot_{STAMP}_tables.md").write_text(md, encoding="utf-8")
    V.log(f"report: table / tables / {len(figs)} figures written")
    return tab
