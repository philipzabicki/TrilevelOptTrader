"""Report of the neural f4_h120 campaign (reports/neural_students_f4_h120_20261111.md), tables (CSV) and figures,
rebuilt from the artefacts only (nothing is recomputed). The signal rule is evaluated exactly as frozen in the plan."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl

from .. import common as C

REPORT = C.ROOT / "reports" / "neural_students_f4_h120_20261111.md"
TABLES = C.ROOT / "reports" / "tables"
FIG = C.ROOT / "reports" / "figures" / "neural_students_f4_h120"
NOTES = C.ROOT / "reports" / "neural_students_f4_h120_notes.md"
TARGETS = ("T1_POSITION", "T2_ADVANTAGE", "T3_SOFT_PREFERENCE")
FAMS = ("MLP", "TCN", "GRU", "PATCH_TRANSFORMER")


def _j(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _row(rec: dict) -> dict:
    m, e, b = rec["metrics"], rec["economics"], rec.get("budget") or {}
    return {"J": m["J"], "L_position": m["L_position"], "accuracy": m["accuracy"], "F1_TOL5": m["tol5"]["f1"],
            "P_TOL5": m["tol5"]["precision"], "R_TOL5": m["tol5"]["recall"], "F1_EXACT": m["exact"]["f1"],
            "matched_TOL5": m["tol5"]["matched"], "events_student": m["events_student"], "events_ref": m["events_ref"],
            "missed_TOL5": m["missed_tol5"], "extra_TOL5": m["extra_tol5"],
            "recall_FLAT": (m.get("recall") or {}).get("FLAT"), "recall_LONG": (m.get("recall") or {}).get("LONG"),
            "recall_SHORT": (m.get("recall") or {}).get("SHORT"),
            "openings": e["openings"], "reversals": e.get("reversals"), "K_used_share": b.get("used_share"),
            "K_exhausted_day": b.get("day"), "flat_share_after_K": b.get("flat_share_after"),
            "pnl_usdc": e["pnl_usdc"], "mdd": e["max_drawdown_close"], "fees": e["fees"], "funding": e["funding"],
            "exposure_share": e.get("exposure_share_minutes"), "turnover_x": e.get("turnover_over_equity0")}


def collect(rd: Path) -> dict:
    plan = _j(rd / "plan.json") or {}
    prep = _j(rd / "prep" / "prepare.json") or {}
    sel = _j(rd / "selection.json")
    A = []
    for sp in plan.get("selection_specs", []):
        fd = rd / "A" / "fits" / sp["id"]
        tr = _j(fd / "train.json")
        for e in (3, 6, 12):
            r = _j(fd / f"val_ep{e}.json")
            if not r:
                continue
            A.append(dict({"id": sp["id"], "target": sp["target"], "family": sp["family"], "L": sp["L"],
                           "size": sp["size"], "width": sp["width"], "params": sp["params"], "epoch": e,
                           "gflop_window": sp["flops_per_window"] / 1e9, "status": r["status"],
                           "forced_native": len(r["native_check"].get("forced_rows", [])),
                           "train_seconds": tr["seconds_total"] if tr else None,
                           "samples_per_s": float(np.mean([x["samples_per_s"] for x in tr["epochs"]])) if tr else None,
                           "peak_vram_gb": max(x["peak_vram_gb"] for x in tr["epochs"]) if tr else None,
                           "loss_last_pass": tr["epochs"][-1]["mean_loss"] if tr else None,
                           "diag_loss_eval": (tr["diag"].get(str(e)) or {}).get("loss_eval") if tr else None,
                           "diag_loss_train": (tr["diag"].get(str(e)) or {}).get("loss_train") if tr else None,
                           "teacher_state_agreement": (tr["diag"].get(str(e)) or {}).get(
                               "teacher_state_action_agreement") if tr else None}, **_row(r)))
    ctrlA = {}
    for cid in ("LGBM15_T1_POSITION", "LGBM15_T2_ADVANTAGE", "CONST_FLAT", "CONST_LONG", "CONST_SHORT"):
        r = _j(rd / "A" / "controls" / cid / "val.json")
        if r:
            ctrlA[cid] = dict(_row(r), status=r["status"])
    B = []
    if sel:
        from .stages import b_file_tag, final_specs
        for sp in final_specs(sel, plan):
            fd = rd / "B" / "fits" / sp["id"]
            tr = _j(fd / "train.json")
            for tag in ("train", "bench"):
                r = _j(fd / f"{b_file_tag(tag)}.json")
                if r:
                    B.append(dict({"id": sp["id"], "target": sp["target"], "family": sp["family"], "L": sp["L"],
                                   "size": sp["size"], "seed": sp["seed"], "epoch": sp["epoch"], "split": tag,
                                   "status": r["status"], "forced_native": len(r["native_check"].get("forced_rows", [])),
                                   "train_seconds": tr["seconds_total"] if tr else None,
                                   "teacher_state_agreement": (tr["diag"].get(str(sp["epoch"])) or {}).get(
                                       "teacher_state_action_agreement") if tr else None,
                                   "diag_loss_eval": (tr["diag"].get(str(sp["epoch"])) or {}).get("loss_eval")
                                   if tr else None}, **_row(r)))
    ctrlB = {}
    for cid in ("LGBM15_T1_POSITION", "LGBM15_T2_ADVANTAGE", "CONST_FLAT", "CONST_LONG", "CONST_SHORT"):
        for tag in ("train", "bench"):
            r = _j(rd / "B" / "controls" / cid / f"{tag}.json")
            if r:
                ctrlB[f"{cid}/{tag}"] = dict(_row(r), status=r["status"])
    saved = _j(rd / "B" / "saved_models.json") or {}
    return {"plan": plan, "prep": prep, "sel": sel, "A": A, "ctrlA": ctrlA, "B": B, "ctrlB": ctrlB, "saved": saved,
            "smoke": _j(rd / "smoke" / "smoke.json"), "progress": _j(rd / "progress.json"),
            "complete": (rd / "campaign_complete.json").exists()}


def control_bench_id(cid: str) -> str:
    return f"{cid}/bench"


def signal(d: dict) -> dict:
    """The frozen signal rule (plan rule / config evaluation.signal_rule)."""
    sel = d["sel"]
    if not sel:
        return {"status": "TECHNICAL_INCOMPLETE", "reason": "stage A not finished"}
    mc = sel["main_candidate"]
    rows = [r for r in d["B"] if r["split"] == "bench" and r["target"] == mc["target"] and r["family"] == mc["family"]]
    ctl = d["ctrlB"].get(control_bench_id(sel["control_L1"]["id"]))
    if len(rows) < 3 or ctl is None:
        return {"status": "TECHNICAL_INCOMPLETE", "reason": "main candidate seeds or control missing on the benchmark"}
    J = np.array([r["J"] for r in rows])
    Lp = np.array([r["L_position"] for r in rows])
    F = np.array([r["F1_TOL5"] for r in rows])
    hit = np.array([r["matched_TOL5"] for r in rows])
    medJ, medL, medF = float(np.median(J)), float(np.median(Lp)), float(np.median(F))
    c1 = medJ <= ctl["J"] - 0.02
    c2 = medL <= ctl["L_position"] + 1e-12 and (1 - medF) <= (1 - ctl["F1_TOL5"]) + 1e-12
    c3 = int(((J < ctl["J"]) & (hit > 0)).sum()) >= 2
    return {"status": "COMPLETE_WITH_SIGNAL" if (c1 and c2 and c3) else "COMPLETE_NO_SIGNAL",
            "main": f"{mc['target']} / {mc['family']} (L={mc['L']}, {mc['size']}, pass {mc['epoch']})",
            "control": sel["control_L1"]["id"], "control_J": ctl["J"], "control_L_position": ctl["L_position"],
            "control_F1_TOL5": ctl["F1_TOL5"], "median_J": medJ, "median_L_position": medL, "median_F1_TOL5": medF,
            "seeds_J": J.tolist(), "seeds_matched_TOL5": hit.tolist(), "J_drop_ge_0.02": c1,
            "components_not_worse": c2, "two_of_three_seeds": c3}


def _fmt(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _md(df: pl.DataFrame, cols, nd=4) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    data = [df.get_column(c).to_list() for c in cols]
    for r in zip(*data):
        out.append("| " + " | ".join(_fmt(v, nd) for v in r) + " |")
    return "\n".join(out)


def figures(d: dict, rd: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    out = []
    # learning curves of every selection fit, one panel per target, colour by family, dashed = S
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    cols = {"MLP": "#4C72B0", "TCN": "#DD8452", "GRU": "#55A868", "PATCH_TRANSFORMER": "#C44E52"}
    for ax, t in zip(axs, TARGETS):
        for sp in d["plan"].get("selection_specs", []):
            if sp["target"] != t:
                continue
            tr = _j(rd / "A" / "fits" / sp["id"] / "train.json")
            if not tr:
                continue
            ep = [x["epoch"] for x in tr["epochs"]]
            ls = [x["mean_loss"] for x in tr["epochs"]]
            ax.plot(ep, ls, color=cols[sp["family"]], ls="--" if sp["size"] == "S" else "-", lw=0.6 + sp["L"] / 600,
                    alpha=0.8)
        ax.set_title(f"{t}: mean training loss per pass")
        ax.set_xlabel("pass")
        ax.set_yscale("log")
    for f_, c in cols.items():
        axs[0].plot([], [], color=c, label=f_)
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    p = FIG / "learning_curves.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    out.append(p)
    # window / size effect on the validation J (best checkpoint)
    if d["A"]:
        A = pl.DataFrame(d["A"])
        best = A.group_by(["target", "family", "L", "size"]).agg(pl.col("J").min()).sort(["target", "family", "L"])
        fig, axs = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
        for ax, t in zip(axs, TARGETS):
            for fam in FAMS:
                for size in ("S", "L"):
                    s = best.filter((pl.col("target") == t) & (pl.col("family") == fam) & (pl.col("size") == size))
                    if s.height:
                        ax.plot(s["L"].to_list(), s["J"].to_list(), marker="o", color=cols[fam],
                                ls="--" if size == "S" else "-", label=f"{fam} {size}")
            for cid, c in d["ctrlA"].items():
                ax.axhline(c["J"], color="grey", lw=0.6, ls=":")
            ax.set_xscale("log", base=2)
            ax.set_title(f"{t}: validation J (best checkpoint) vs window")
            ax.set_xlabel("L (minutes)")
        axs[0].set_ylabel("J (lower is better); dotted = L=1 controls")
        axs[0].legend(fontsize=7)
        fig.tight_layout()
        p = FIG / "window_size_validation_J.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        out.append(p)
    # equity and matched / missed reference changes of the main candidate (seed 37) on the whole benchmark
    sel = d["sel"]
    if sel:
        mc = sel["main_candidate"]
        from .stages import spec_id
        fd = rd / "B" / "fits" / spec_id(mc["target"], mc["family"], mc["L"], mc["size"], 37, "full")
        if (fd / "bench_equity_hourly.parquet").exists():
            eq = pl.read_parquet(fd / "bench_equity_hourly.parquet")
            dec = pl.read_parquet(fd / "bench_decisions.parquet")
            st = dec["side_student"].to_numpy().astype(np.int64)
            ref_e = None
            try:
                from ...oracle_action_targets import reference_states  # noqa: F401
            except Exception:
                pass
            fig, axs = plt.subplots(2, 1, figsize=(16, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
            axs[0].plot(eq["row"].to_numpy() / 1440, eq["equity"].to_numpy(), lw=0.8, label="Student (seed 37)")
            ctl = d["ctrlB"]
            axs[0].set_ylabel("equity USDC (mtm_v2)")
            axs[0].set_title(f"main candidate {mc['target']} / {mc['family']} L={mc['L']} {mc['size']}: benchmark")
            axs[1].plot(np.arange(len(st)) / 1440, st, lw=0.5, drawstyle="steps-post", label="Student side")
            rs = _ref_side_bench(rd)
            if rs is not None:
                axs[1].plot(np.arange(len(rs)) / 1440, rs * 0.9, lw=0.5, drawstyle="steps-post", alpha=0.7,
                            label="Oracle side (x0.9)")
                mt = _match_marks(rs, st)
                axs[1].scatter(mt["hit"] / 1440, np.full(len(mt["hit"]), 1.15), s=8, color="g", label="matched (TOL5)")
                axs[1].scatter(mt["miss"] / 1440, np.full(len(mt["miss"]), -1.15), s=4, color="r", label="missed")
            axs[1].set_xlabel("days from 2026-08-01")
            axs[1].legend(fontsize=7, ncol=4)
            axs[0].legend(fontsize=8)
            fig.tight_layout()
            p = FIG / "main_candidate_benchmark.png"
            fig.savefig(p, dpi=110)
            plt.close(fig)
            out.append(p)
    return [str(Path(p).relative_to(C.ROOT)).replace("\\", "/") for p in out]


def _ref_side_bench(rd: Path):
    p = rd / "prep" / "reference_side_benchmark.npy"
    return np.load(p) if p.exists() else None


def _match_marks(ref_s, st_s, tol=5):
    from .. import tp_metrics as MT
    mins = np.arange(len(ref_s))
    rt, rty = MT.events(ref_s, mins)
    stt, stty = MT.events(st_s, mins)
    hit, miss = [], []
    for ty in np.unique(rty):
        a = np.sort(rt[rty == ty])
        b = list(np.sort(stt[stty == ty]))
        j = 0
        for x in a:
            while j < len(b) and b[j] < x - tol:
                j += 1
            if j < len(b) and abs(b[j] - x) <= tol:
                hit.append(x)
                j += 1
            else:
                miss.append(x)
    return {"hit": np.array(hit), "miss": np.array(miss)}


def build(cfg: dict, rd: Path) -> str:
    d = collect(rd)
    TABLES.mkdir(parents=True, exist_ok=True)
    lines = []
    sig = signal(d)
    if d["A"]:
        pl.DataFrame(d["A"]).write_csv(TABLES / "neural_students_f4_h120_selection_180.csv")
    if d["B"]:
        pl.DataFrame(d["B"]).write_csv(TABLES / "neural_students_f4_h120_final_36.csv")
    ctl_rows = [dict(id=k, **v) for k, v in {**{f"{k}/val": v for k, v in d["ctrlA"].items()}, **d["ctrlB"]}.items()]
    if ctl_rows:
        pl.DataFrame(ctl_rows).write_csv(TABLES / "neural_students_f4_h120_controls.csv")
    figs = figures(d, rd) if d["plan"] else []
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=C.ROOT).stdout.strip()
    status = sig["status"] if d["complete"] else "TECHNICAL_INCOMPLETE (campaign running)"
    lines.append("# Mocni Studenci neuronowi — jeden Oracle f4_h120 (2026-11-11)\n")
    lines.append(f"Status: **{status}**. Kampania `{rd.name}`, config `configs/neural_students_f4_h120_20261111.json`, "
                 f"kontrakt [`docs/neural_students_contract.md`](../docs/neural_students_contract.md). "
                 f"Benchmark sierpień–listopad był wcześniej oglądany — porównanie, nie ślepy test; walidacja "
                 f"czerwiec–lipiec jest rozwojowa (BASE+ wybrany na developmencie z czerwcem / lipcem).\n")
    if NOTES.exists():
        lines.append(NOTES.read_text(encoding="utf-8").strip() + "\n")
    lines.append("## Reguła sygnału (zamrożona przed benchmarkiem)\n")
    lines.append("```\n" + json.dumps(sig, indent=1) + "\n```\n")
    # periods
    pr = d["prep"]
    if pr:
        lines.append("## Dane, okresy, referencje\n")
        rows = []
        for p, v in pr["periods"].items():
            rows.append({"period": p, "start": v["start"], "end_excl": v["end_exclusive"], "rows": v["rows"], "K": v["K"],
                         "ref_trades": v["reference_trades"], "ref_changes": v["reference_changes"],
                         "ref_log_growth": v["reference_log_growth"], "ref_open_at_end": v["reference_open_at_end"],
                         "executor_reproduces": v["executor_reproduces_reference"], "source": v["reference_source"]})
        lines.append(_md(pl.DataFrame(rows), list(rows[0].keys()), 3) + "\n")
        for h in ("selection", "full"):
            c = pr[f"trainset_{h}"]
            lines.append(f"- Wsparcie `{h}`: {c['support_rows']} minut uczących, wymuszony KEEP {c['forced_keep_rows']} "
                         f"({c['forced_keep_share']:.1%} minut [warm, L−1]), niekompletne Q {c['eligible_incomplete_rows']}, "
                         f"s = {c['A_scale_s']:.6g}, klasy T1 {c['T1_class_rows']}, akcje referencji "
                         f"{c['ref_action_rows']}, legalne alternatywy {c['legal_alternatives_hist']}, średnia entropia "
                         f"p_oracle {c['p3_entropy_mean']:.3f}, argmax A = akcja referencji {c['teacher_argmax_equals_ref_action']:.4f}.")
        st = pr.get("selection_table", {})
        lines.append(f"- Nowa tabela akcji selekcji: {st.get('queries')} zapytań, statusy {st.get('query_status')}, "
                     f"{st.get('seconds_total', 0):.0f} s, kontrola replayem ok {st.get('replay_sample_ok')}.\n")
    # stage A
    if d["A"]:
        A = pl.DataFrame(d["A"])
        lines.append(f"## Etap A — {A['id'].n_unique()}/60 fitów, {A.height}/180 ocen walidacji\n")
        lines.append("Pełna tabela: `reports/tables/neural_students_f4_h120_selection_180.csv`.\n")
        bestA = (A.sort(["J", "L_position"]).group_by(["target", "family", "L", "size"], maintain_order=True).first()
                 .sort(["target", "family", "size", "L"]))
        lines.append("### Najlepszy checkpoint każdej konfiguracji (walidacja)\n")
        lines.append(_md(bestA, ["target", "family", "L", "size", "params", "epoch", "J", "L_position", "F1_TOL5",
                                 "matched_TOL5", "events_student", "events_ref", "openings", "teacher_state_agreement",
                                 "pnl_usdc"]) + "\n")
        lines.append("### Wpływ okna przy stałym rozmiarze (najlepszy checkpoint, J walidacji)\n")
        piv = []
        for (t, fam, size), g in bestA.filter(pl.col("family") != "MLP").group_by(["target", "family", "size"]):
            r = {"target": t, "family": fam, "size": size}
            for L in (64, 256, 1024):
                s = g.filter(pl.col("L") == L)
                r[f"J_L{L}"] = float(s["J"][0]) if s.height else None
            piv.append(r)
        piv = pl.DataFrame(piv).sort(["target", "family", "size"])
        lines.append(_md(piv, list(piv.columns)) + "\n")
        lines.append("### Kontrole L = 1 na walidacji\n")
        cA = pl.DataFrame([dict(id=k, **v) for k, v in d["ctrlA"].items()]) if d["ctrlA"] else None
        if cA is not None:
            lines.append(_md(cA, ["id", "J", "L_position", "F1_TOL5", "matched_TOL5", "events_student", "events_ref",
                                  "openings", "pnl_usdc"]) + "\n")
        lines.append("### Koszt obliczeń (etap A)\n")
        cost = (A.group_by(["family", "L", "size"]).agg(pl.col("params").first(), pl.col("gflop_window").first(),
                                                         pl.col("train_seconds").mean(), pl.col("samples_per_s").mean(),
                                                         pl.col("peak_vram_gb").max()).sort(["family", "L", "size"]))
        lines.append(_md(cost, list(cost.columns), 3) + "\n")
    if d["sel"]:
        s = d["sel"]
        lines.append("## Wybór (zamrożony przed benchmarkiem)\n")
        lines.append(f"`selection.json` sha256 `{s['sha256']}`, zamrożony {s['frozen_at']}. Główny kandydat: "
                     f"**{s['main_candidate']['target']} / {s['main_candidate']['family']}** (L={s['main_candidate']['L']}, "
                     f"{s['main_candidate']['size']}, przejście {s['main_candidate']['epoch']}, J walidacji "
                     f"{s['main_candidate']['validation']['J']:.4f}). Kontrola L = 1: **{s['control_L1']['id']}** "
                     f"(J walidacji {s['control_L1']['J']:.4f}).\n")
        sdf = pl.DataFrame([dict(target=x["target"], family=x["family"], size=x["size"], L=x["L"], params=x["params"],
                                 epoch=x["epoch"], **x["validation"]) for x in s["selected"]])
        lines.append(_md(sdf, list(sdf.columns)) + "\n")
    if d["B"]:
        B = pl.DataFrame(d["B"])
        lines.append(f"## Etap B — {B.filter(pl.col('split') == 'bench')['id'].n_unique()}/36 fitów końcowych\n")
        lines.append("Pełna tabela: `reports/tables/neural_students_f4_h120_final_36.csv`.\n")
        for tag, title in (("train", "Własny replay całego developmentu po rozgrzewce (K_cal, start FLAT / 10 000)"),
                           ("bench", "Benchmark sierpień–listopad (K_eval)")):
            sb = B.filter(pl.col("split") == tag).sort(["target", "family", "seed"])
            lines.append(f"### {title}\n")
            lines.append(_md(sb, ["target", "family", "L", "size", "epoch", "seed", "J", "L_position", "F1_TOL5",
                                  "matched_TOL5", "events_student", "events_ref", "openings", "K_used_share",
                                  "pnl_usdc", "mdd"]) + "\n")
            med = (sb.group_by(["target", "family"]).agg([pl.col(c).median() for c in
                                                          ("J", "L_position", "F1_TOL5", "matched_TOL5", "openings",
                                                           "pnl_usdc")]).sort(["target", "family"]))
            lines.append("Mediany trzech seedów:\n\n" + _md(med, list(med.columns)) + "\n")
        cb = [dict(id=k, **v) for k, v in d["ctrlB"].items()]
        if cb:
            lines.append("### Kontrole (pełny development) i zapisane modele\n")
            lines.append(_md(pl.DataFrame(cb), ["id", "J", "L_position", "F1_TOL5", "matched_TOL5", "events_student",
                                                "events_ref", "openings", "pnl_usdc", "mdd"]) + "\n")
        sv = [dict(id=k, **_row(v)) for k, v in d["saved"].items()]
        if sv:
            lines.append("Zapisane modele zamkniętej serii (inny protokół wsparcia / wag; replay treningowy obejmuje "
                         "czerwiec–lipiec):\n")
            lines.append(_md(pl.DataFrame(sv), ["id", "J", "L_position", "F1_TOL5", "matched_TOL5", "events_student",
                                                "events_ref", "openings", "pnl_usdc"]) + "\n")
    if figs:
        lines.append("## Wykresy\n")
        for f in figs:
            lines.append(f"![{Path(f).stem}](../{f})\n")
    if d["smoke"]:
        lines.append(f"## Test techniczny (nie wynik kampanii)\n\nsmoke ok: {d['smoke']['ok']} "
                     f"({len(d['smoke']['cases'])} przypadków, podzbiór {d['smoke']['subset_rows']} wierszy).\n")
    pg = d["progress"] or {}
    lines.append("## Wykonanie\n")
    lines.append(f"- Postęp: {pg.get('nn_fits_done')}/96 fitów NN, szacowany pozostały czas treningu "
                 f"{_fmt(pg.get('estimated_remaining_training_hours'), 1)} h (stan {pg.get('t')}).")
    env = d["plan"].get("environment", {})
    lines.append(f"- Środowisko: torch {env.get('torch')}, CUDA {env.get('cuda')}, cuDNN {env.get('cudnn')}, GPU "
                 f"{env.get('gpu')}, lock `requirements-nn.lock.txt`; plan code key `{d['plan'].get('code_key')}`, "
                 f"git przy zamrożeniu `{d['plan'].get('git_head')}`, raport z `{head}`.")
    lines.append("- Uruchomienie / wznowienie: `scripts/run_neural_students.ps1 -Run` (status bez przełącznika, raport "
                 "`-Report`, testy `-Tests`). Wyniki: `data/results/students/neural_f4_h120/" + rd.name + "/`.\n")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(REPORT)
