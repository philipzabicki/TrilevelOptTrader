"""Reports of BASE25 / RAW, the correction-depth sensitivity and the v5 pilot (+ family plan) with small tables and
figures (reports/, reports/soft_v5/). Static matplotlib figures; palette = the validated reference categorical order
(blue, orange, aqua) with the reference surface / ink colours."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import select5

ROOT = select5.ROOT
REP = ROOT / "reports"
FIG = REP / "soft_v5"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
DATE = "20261114"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 9, "lines.linewidth": 1.2})
    return plt


def _fmt(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, float):
        if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e6):
            return f"{x:.3e}"
        return f"{x:.{nd}f}"
    return str(x)


def _table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for r in rows:
        out.append("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
    return "\n".join(out)


def _csv(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


# ------------------------------------------------------------------------------------------------ BASE25 / RAW
def base_report(log=print) -> Path | None:
    from trilevel_v1 import base25, base25_check
    root = base25.output_root()
    if not (root / "checks.json").exists():
        return None
    chk = json.loads((root / "checks.json").read_text())
    man = json.loads((root / "manifest.json").read_text())
    raw, df = base25_check.raw_summary()
    select5.atomic_json(raw, root / "raw_summary.json")
    plt = _plt()
    FIG.mkdir(parents=True, exist_ok=True)
    import polars as pl
    d = df.with_columns(day=pl.col("minute_start").dt.date())
    cand = (pl.col("status") == "trades") & (pl.col("quality") == "valid")
    daily = d.group_by("day").agg(close=pl.col("close").filter(cand).last(),
                                  vol=pl.col("volume_btc").filter(cand).sum(),
                                  trades=pl.col("trade_count").filter(cand).sum(),
                                  share=(pl.col("taker_buy_volume_btc_e8").filter(cand).sum()
                                         / pl.col("volume_btc_e8").filter(cand).sum()),
                                  gaps=(~cand).sum()).sort("day")
    x = daily["day"].to_numpy()
    fig, ax = plt.subplots(4, 1, figsize=(9, 9), sharex=True)
    ax[0].plot(x, daily["close"].to_numpy(), color=C1)
    ax[0].set_ylabel("close (USDC), last of day")
    ax[0].set_title("BTC perpetual, development 2025-03-22 .. 2026-08-01 (daily view of 1m candles)", loc="left")
    ax[1].plot(x, daily["vol"].to_numpy(), color=C1)
    ax[1].set_yscale("log")
    ax[1].set_ylabel("volume BTC / day (log)")
    ax2 = ax[2]
    ax2.plot(x, daily["share"].to_numpy(), color=C1)
    ax2.axhline(0.5, color=INK2, lw=0.8, ls="--")
    ax2.set_ylabel("taker-buy share of volume")
    ax[3].bar(x, daily["gaps"].to_numpy(), color=C2, width=1.0)
    ax[3].set_ylabel("missing minutes / day")
    fig.tight_layout()
    fig.savefig(FIG / "raw_daily.png", dpi=130)
    plt.close(fig)
    # distributions of skewed raw inputs (log axes), 1m candle minutes
    c = df.filter(cand)
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.8))
    for a, col, lab in zip(ax, ("volume_btc", "trade_count", "liq_book_volume_btc", "n_liq_book"),
                           ("volume BTC / min", "trades / min", "liq. on book BTC / min (>0)", "liq. fills / min (>0)")):
        v = c[col].cast(pl.Float64).to_numpy()
        v = v[np.isfinite(v) & (v > 0)]
        a.hist(np.log10(v), bins=60, color=C1)
        a.set_xlabel(f"log10 {lab}")
        a.set_yscale("log")
    ax[0].set_ylabel("minutes (log)")
    fig.tight_layout()
    fig.savefig(FIG / "raw_distributions.png", dpi=130)
    plt.close(fig)
    imb = c.select(((2 * pl.col("taker_buy_volume_btc_e8") - pl.col("volume_btc_e8")) / pl.col("volume_btc_e8"))
                   .alias("i")).filter(pl.col("i").is_finite())["i"].to_numpy()
    fig, a = plt.subplots(figsize=(5, 2.8))
    a.hist(imb, bins=80, color=C1)
    a.set_xlabel("taker imbalance (V_buy - V_sell) / V, 1m")
    a.set_ylabel("minutes")
    fig.tight_layout()
    fig.savefig(FIG / "raw_imbalance.png", dpi=130)
    plt.close(fig)
    g = chk["gaps"]
    rows = [{"column": k, **v} for k, v in g["columns"].items()]
    irows = [{"interval": k, "buckets_with_missing_minute": v["buckets_with_missing_minute"],
              "rows_null_gap": v["rows_null_from_gap_buckets"],
              "rows_null_per_missing_minute": v["rows_null_from_gap_per_missing_minute"],
              "null_share_gap": v["null_share_vs_missing_minute_share"][0],
              "missing_minute_share": v["null_share_vs_missing_minute_share"][1]} for k, v in g["intervals"].items()]
    rr = [{"column": k, **v} for k, v in raw["columns"].items()]
    _csv(rows, FIG / "base25_htf_nulls.csv")
    _csv(rr, FIG / "raw_summary.csv")
    nm = man["null_counts"]
    L = [f"# BASE25 (`base-2.0`) i surowe wejścia — development do 2026-08-01 ({DATE})", "",
         "Kontrakt: [docs/base_features_v2_contract.md](../docs/base_features_v2_contract.md); config "
         "`configs/base_features_v2.json`; dane `data/results/base/base-2.0` (poza gitem); instrukcja "
         "`TRILEVELOPTTRADER_BASE25_SOFT_CE_CV_GENERATORS_V5_20261114.md` §4, §5, §15.", "",
         "## 1. Wynik", "",
         f"- Zakres {man['range']['start']} … {man['range']['end_exclusive']} (wyłącznie), **{man['range']['rows']}** "
         f"minut, {man['partitions']} partycji dziennych; code id `{man['code_id']}`, git `{man['git_head']}`.",
         f"- Kolumny: **{len(man['feature_columns'])}** = 15 z `base-1.0` (ta sama kolejność) + 10 HTF; techniczne: "
         f"{', '.join(man['technical_columns'])}.",
         f"- Kontrole (`checks.json` ok = **{chk['ok']}**): stare 15 kolumn = `base-1.0` bitowo: "
         f"{chk['old15_vs_base_1_0']['ok']}; HTF = niezależna referencja Polars: "
         f"{chk['htf_vs_independent_reference']['ok']} (maks. |różnica| "
         f"{max(v.get('max_abs_diff', 0) for v in chk['htf_vs_independent_reference']['columns'].values())}); "
         f"zapis = batch jednym wywołaniem: {chk['stored_vs_batch_one_call']['ok']}; porcje 2/7/50/497 z round-trip "
         f"stanu: {all(c['ok'] and c['end_state_equal'] for c in chk['chunkings'])}; pojedyncze minuty z "
         f"{chk['incremental_per_row']['restarts']} restartami: {chk['incremental_per_row']['ok']}; prefiks: "
         f"{all(p['ok'] for p in chk['prefix_invariance'])}; audyt luk: {g['ok']}.",
         f"- Build {man['last_build'].get('wall_s')} s (497 dni); batch jednym wywołaniem {chk['batch_one_call_s']} s.",
         "", "## 2. Luki i dostępność cech HTF", "",
         f"Development ma **{g['missing_or_invalid_minutes']}** brakujących minut (`source_gap`; brak minut bez "
         f"transakcji) w {g['gap_runs']} ciągach, najdłuższy {g['longest_gap']['minutes']} min od "
         f"{g['longest_gap']['start']}. Pełny zamrożony zakres (do 2026-11-03) ma 362 minuty luk; development jest jego "
         "prefiksem (liczebność zmierzona, nie przepisana).", "",
         "Null w nowych kolumnach rozbity na powód (początkowy niepełny koszyk vs koszyk z luką):", "",
         _table(rows, ["column", "null", "null_initial", "null_gap_bucket", "null_no_trade_bucket", "null_share"]),
         "", "Wpływ pojedynczych brakujących minut na interwały (odsetek null HTF ≠ odsetek luk 1m):", "",
         _table(irows, ["interval", "buckets_with_missing_minute", "rows_null_gap", "rows_null_per_missing_minute",
                        "null_share_gap", "missing_minute_share"]), "",
         f"Jedna brakująca minuta unieważnia cały koszyk, a jego null trwa przez cały następny interwał: w 1D "
         f"{g['intervals']['1d']['buckets_with_missing_minute']} dób z co najmniej jedną luką daje "
         f"{100 * g['intervals']['1d']['null_share_vs_missing_minute_share'][0]:.1f}% minut z null przy "
         f"{100 * g['intervals']['1d']['null_share_vs_missing_minute_share'][1]:.3f}% brakujących minut 1m. "
         "Wiersze nie są usuwane z selekcji z tego powodu — drzewa mają osobny bin braków.", "",
         "Pozostałe null (całe 25 kolumn):", "",
         _table([{"column": k, "null": v} for k, v in nm.items()], ["column", "null"]), "",
         "## 3. Semantyka braków w generatorach (bez zmian)", "",
         "Wskaźniki (MA, MACD, BB, KC, ADX, STOCH, CHAIKIN) pomijają niepoprawne świece i zachowują stan; VP w czasie "
         "braku nie aktualizuje się i nie zanika; RP zanika z czasem i nic nie dodaje. Wynik w brakującej minucie = NaN. "
         "Miara czasu periodów i definicje zaniku bez zmian.", "",
         "## 4. Surowe wejścia (minuty świec kanonicznych; luki nie są zerami)", "",
         f"Maska: {raw['mask']}; {raw['candle_minutes']} minut świec, {raw['non_candle_minutes']} minut bez świecy. "
         "Kopie e8 i metadane nie są osobnymi cechami (`liq_book_volume_btc` = e8 / 1e8).", "",
         _table(rr, ["column", "count", "missing", "zeros", "min", "p01", "p05", "p50", "p95", "p99", "max", "mean",
                     "std"]), "",
         f"Udział kupna agresora w wolumenie: średnia {raw['taker_buy_share']['mean']:.4f}, p05 "
         f"{raw['taker_buy_share']['p05']:.3f}, p50 {raw['taker_buy_share']['p50']:.3f}, p95 "
         f"{raw['taker_buy_share']['p95']:.3f}.", "",
         "![dzienny przegląd](soft_v5/raw_daily.png)", "", "![rozkłady](soft_v5/raw_distributions.png)", "",
         "![imbalance](soft_v5/raw_imbalance.png)", "",
         "Analiza wejścia — bez wybierania cech po wynikach strategii. Tabele: `reports/soft_v5/raw_summary.csv`, "
         "`reports/soft_v5/base25_htf_nulls.csv`."]
    p = REP / f"base25_raw_{DATE}.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"report {p}")
    return p


# ------------------------------------------------------------------------------------------------ sensitivity
def sensitivity_report(log=print) -> Path | None:
    from . import sens5
    d = ROOT / select5.load_config()["output"]["root"] / "sensitivity"
    if not (d / "results.json").exists():
        return None
    a = sens5.analyse(d)
    pl_ = json.loads((d / "plan.json").read_text())
    res = json.loads((d / "results.json").read_text())
    ev = res["evals"]
    plt = _plt()
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4))
    cols = {"MA": C1, "ADX": C2, "RP": C3}
    marks = {pl_["teachers"][0]: "o", pl_["teachers"][1]: "^"}
    for ax, (da, db) in zip(axs, ((2, 3), (3, 4))):
        allv = []
        for fam in pl_["generators"]:
            for sid in pl_["teachers"]:
                xa = [ev[f"{fam}|{c['key']}|{sid}|d{da}"]["score"] for c in pl_["configs"][fam]]
                xb = [ev[f"{fam}|{c['key']}|{sid}|d{db}"]["score"] for c in pl_["configs"][fam]]
                allv += xa + xb
                ax.scatter(xa, xb, s=22, color=cols[fam], marker=marks[sid], alpha=0.85, edgecolor=SURF, lw=0.6,
                           label=f"{fam} · {sid.split('__')[0]}")
        lo, hi = min(allv), max(allv)
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls="--")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_xlabel(f"score, correction depth {da}")
        ax.set_ylabel(f"score, correction depth {db}")
    axs[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Score of the same 24 configurations per generator and teacher at two correction depths", x=0.01,
                 ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "sensitivity_scatter.png", dpi=130)
    plt.close(fig)
    rows = a["rows"]
    fig, ax = plt.subplots(figsize=(7, 3))
    labels = [f"{r['generator']}·{r['teacher'].split('__')[0]}" for r in rows]
    xs = np.arange(len(rows))
    for i, (dd, cc) in enumerate(zip((2, 3, 4), (C1, C2, C3))):
        ax.bar(xs + (i - 1) * 0.27, [r[f"cpu_s_d{dd}"] for r in rows], width=0.25, color=cc, label=f"depth {dd}")
    ax.set_xticks(xs, labels, fontsize=7)
    ax.set_ylabel("CPU s, 24 evaluations (5 folds)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "sensitivity_cost.png", dpi=130)
    plt.close(fig)
    _csv(rows, FIG / "sensitivity_summary.csv")
    st = a["stages"]
    srows = [{"stage": k, "prepare_s": v["prepare_s"], "f0_s": v["timing"]["f0_s"], "control_s": v["timing"]["control_s"],
              "f0_cached_folds": len(v["timing"]["f0_cached"]), "mean_ce_control": v["L_control"] / v["n_eval"]}
             for k, v in st.items()]
    show = ["generator", "teacher", "spearman_d2_d3", "spearman_d3_d4", "spearman_d2_d4", "top6_overlap_d2_d3",
            "top6_overlap_d3_d4", "sign_changes_d2_d3", "sign_changes_d3_d4"]
    show2 = ["generator", "teacher"] + [f"{m}_d{dd}" for dd in (2, 3, 4) for m in ("positive", "zero_scores", "ties")]
    show3 = ["generator", "teacher"] + [f"{m}_d{dd}" for dd in (2, 3, 4) for m in ("median_s0", "median_penalty",
                                                                                     "max_score")]
    degen = [f"{r['generator']}·{r['teacher']} d{dd}" for r in rows for dd in (2, 3, 4) if r[f"degenerate_d{dd}"]]
    L = [f"# Wrażliwość rankingu v5 na głębokość korekty ({DATE})", "",
         "Kontrakt: [docs/feature_generators_soft_v5_contract.md](../docs/feature_generators_soft_v5_contract.md) "
         "§1, §4–§5; config `configs/feature_generators_soft_v5.json` (`sensitivity`); instrukcja §11. Dane: "
         "`data/results/featgen/soft_v5/sensitivity/` (plan zamrożony przed oceną, wyniki, analiza).", "",
         "## 1. Zakres", "",
         f"Nauczyciele {', '.join(pl_['teachers'])}; S = BASE25; MA / ADX / RP × 24 konfiguracje "
         "(`opt4.shared_start(…, 37, 24)`, wspólne dla nauczycieli i pojemności; RP zawsze 4 horyzonty); głębokość "
         "D_X / D_XZ ∈ {2, 3, 4}, zawsze 8 drzew i 32 biny, F0 stałe. Te same foldy, maski i przesunięcia dla "
         f"wszystkich pojemności. Ocen: **{a['n_evals']}** (144 zestawy × 3), status **{a['status']}**, czas całości "
         f"{_fmt(a['wall_s'], 0)} s, szczyt RSS {_fmt(a['peak_rss_gb'], 2)} GB.", "",
         "## 2. Zgodność rankingów", "", _table(rows, show), "",
         "Spearman ze średnimi rangami (remisy dzielą rangę); dla stałych wyników — „—” (degeneracja, bez sztucznej "
         f"korelacji). Zdegenerowane rankingi: {', '.join(degen) if degen else 'brak'}.", "",
         "## 3. Remisy, zera, znaki", "", _table(rows, show2), "",
         "Score = 0 oznacza zwykle kandydata identycznego z kontrolą (żadna kolumna Z nie wygrywa podziału) — "
         "naturalne remisy przy EMPTY_ADD.", "", "## 4. Rozkład s_0 i kary", "", _table(rows, show3), "",
         "## 5. Koszt", "", _table(srows, ["stage", "prepare_s", "f0_s", "control_s", "f0_cached_folds",
                                          "mean_ce_control"]), "",
         "Referencja F0 jest wspólna dla pojemności (cache po kluczu bez parametrów korekty): liczona raz na "
         "nauczyciela.", "", "![score](soft_v5/sensitivity_scatter.png)", "", "![koszt](soft_v5/sensitivity_cost.png)",
         "", "## 6. Interpretacja i granice", "",
         "Próba bada wyłącznie wpływ głębokości korekty na ranking i znak score; nie dowodzi neutralności metryki ani "
         "optymalności F0 i nie jest bramką przyjmowania konfiguracji. Domyślna głębokość pilota pozostaje 3. Bez "
         "rozszerzeń na inne architektury, liczby drzew i budżety. Tabela: `reports/soft_v5/sensitivity_summary.csv`."]
    p = REP / f"soft_v5_sensitivity_{DATE}.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"report {p}")
    return p


# ------------------------------------------------------------------------------------------------ pilot
def pilot_report(log=print) -> Path | None:
    from .run5 import pilot_status, teacher_dir
    from trilevel_v1.target_eng import soft_targets as stg
    cfg = select5.load_config()
    st = pilot_status(cfg)
    rows, srows = [], []
    for sid in cfg["pilot"]["teachers"]:
        d = teacher_dir(cfg, sid)
        if not (d / "sequence.json").exists():
            continue
        seq = json.loads((d / "sequence.json").read_text())
        p = stg.parse_id(sid)
        for s in seq["steps"]:
            rec = json.loads((d / "studies" / f"{s['step']}.json").read_text())
            dec = rec["decision"]
            best_key = dec.get("key") or dec.get("best_key")
            be = rec["evals"].get(best_key, {}) if best_key else {}
            r = {"teacher": p["source_oracle_id"], "tau": p["tau"], "W": p["W"], "generation": s["generation"],
                 "generator": s["generator"], "x_before": s["x_columns_before"],
                 "x_after": s["x_columns_before"] + s["columns_added"], "valid": rec["n_valid"],
                 "duplicates": s["duplicates"], "rejected": s["rejected"], "failed": s["failed"],
                 "decision": s["decision"], "best_score": dec.get("best_score"),
                 "best_s0": (be.get("s") or [None])[0], "best_penalty": be.get("penalty"),
                 "mean_ce_control": rec["L_control"] / rec["n_eval"],
                 "best_mean_ce": (be.get("mean_ce") or [None])[0], "added": s["columns_added"],
                 "study_s": rec["wall_s"], "prep_s": s["stage_timing"].get("prepare_s"),
                 "f0_s": s["stage_timing"].get("f0_s"), "best_params": json.dumps(be.get("params"))}
            rows.append(r)
            for f in be.get("folds", []):
                srows.append({"teacher": p["source_oracle_id"], "step": s["step"], "fold": f["fold"],
                              "L_control": f["L_control"], "L0": f["L"][0], "L1": f["L"][1], "L2": f["L"][2],
                              "L3": f["L"][3], "s0_fold": f["s0_fold"], "start_tree": f["start_tree"]})
    if not rows:
        return None
    _csv(rows, FIG / "pilot_studies.csv")
    _csv(srows, FIG / "pilot_best_per_fold.csv")
    select5.atomic_json({"rows": rows, "folds": srows, "status": st}, FIG / "pilot_studies.json")
    plan_p = ROOT / cfg["output"]["root"] / "family_plan" / "plan.json"
    plan = json.loads(plan_p.read_text()) if plan_p.exists() else None
    ver = {}
    sel = {}
    res = {}
    for sid in cfg["pilot"]["teachers"]:
        d = teacher_dir(cfg, sid)
        if (d / "verification.json").exists():
            ver[sid] = json.loads((d / "verification.json").read_text())
        if (d / "selected_features.json").exists():
            sel[sid] = json.loads((d / "selected_features.json").read_text())
        if (d / "resources.json").exists():
            res[sid] = json.loads((d / "resources.json").read_text())
    vfy = ROOT / cfg["output"]["root"] / "verify.json"
    vj = json.loads(vfy.read_text()) if vfy.exists() else None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for i, (sid, cc) in enumerate(zip(cfg["pilot"]["teachers"], (C1, C2))):
        rr = [r for r in rows if r["teacher"] == stg.parse_id(sid)["source_oracle_id"]]
        xs = np.arange(len(rr)) + (i - 0.5) * 0.38
        ax.bar(xs, [r["best_score"] or 0 for r in rr], width=0.36, color=cc,
               label=stg.parse_id(sid)["source_oracle_id"])
        ax.set_xticks(np.arange(len(rr)), [f"g{r['generation']} {r['generator']}" for r in rr], rotation=60,
                      fontsize=7)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("best score of the study")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "pilot_best_scores.png", dpi=130)
    plt.close(fig)
    show = ["teacher", "generation", "generator", "x_before", "x_after", "valid", "duplicates", "rejected", "failed",
            "decision", "best_score", "best_s0", "best_penalty", "mean_ce_control", "best_mean_ce", "study_s", "prep_s"]
    L = [f"# Pilot selekcji cech soft v5 — 2 nauczycieli × 2 generacje × 9 generatorów × 64 ({DATE})", "",
         "Kontrakt: [docs/feature_generators_soft_v5_contract.md](../docs/feature_generators_soft_v5_contract.md); "
         "config `configs/feature_generators_soft_v5.json`; instrukcja `TRILEVELOPTTRADER_BASE25_SOFT_CE_CV_"
         "GENERATORS_V5_20261114.md` §12. Dane: `data/results/featgen/soft_v5/pilot/<id>/`.", "",
         "## 1. Status", "",
         f"Pilot **{st['status']}**: {st['studies_complete']}/{st['studies_expected']} study, "
         f"{sum(t['valid_evaluations'] for t in st['teachers'].values())} poprawnych unikalnych ocen."
         + "".join(f" {k}: {v['status']}, weryfikacja {v['verification_ok']}." for k, v in st['teachers'].items()), "",
         "COMPLETE opisuje wykonanie zakresu; nie oznacza wartości tradingowej i nie wskazuje najlepszego nauczyciela. "
         "Wyniki v5 nie są bezpośrednio porównywalne z v4.", "",
         "## 2. Study (per nauczyciel, generacja, generator)", "", _table(rows, show), "",
         "`x_before/x_after` = liczba kolumn BASE+ przed / po; `best_*` = najlepsza poprawna ocena study (także gdy "
         "wygrywa EMPTY_ADD); średnie CE na ocenianych minutach pięciu walidacji. Parametry zwycięzców, CE per fold: "
         "`reports/soft_v5/pilot_studies.csv`, `reports/soft_v5/pilot_best_per_fold.csv`.", "",
         "![najlepsze score](soft_v5/pilot_best_scores.png)", ""]
    for sid, s in sel.items():
        L += [f"### Wybrane konfiguracje — {sid}", "",
              f"Końcowy BASE+: **{s['n_columns']}** kolumn (25 BASE25 + {s['n_columns'] - 25}), hash "
              f"`{s['final_base_plus_hash']}`.", ""]
        L += [_table([{"generation": a["generation"], "generator": a["generator"], "key": a["key"],
                       "columns": len(a["columns"]), "score": a["score"], "s0": a["s"][0],
                       "params": json.dumps(a["params"])} for a in s["accepted"]],
                     ["generation", "generator", "key", "columns", "score", "s0", "params"]), ""]
    L += ["## 3. Weryfikacja", ""]
    for sid, v in ver.items():
        L.append(f"- {sid}: ok = **{v['ok']}** (study {v['studies_ok']}, łańcuch hashy S {v['base_plus_chain_ok']}, "
                 f"stany generatorów {v['states_ok']}, Parquet BASE+ {v['base_plus_parquet_ok']}, ponowna ocena "
                 f"ostatniej przyjętej konfiguracji od zera bez cache F0: {v['rescore_ok']}"
                 + (f" ({v['rescore']['recorded']} vs {v['rescore']['recomputed']})" if v.get("rescore") else "") + ").")
    if vj:
        L += ["", f"- Rodzina 216: adresowalnych {vj['family']['addressable']}/216, unikalnych {vj['family']['unique_ids']},"
              f" błędnych {len(vj['family']['bad'])}; integralność plików z `verify.json` rodziny (ok = "
              f"{vj['family']['family_verify_ok']}) reużyta; podłączenie do sterownika sprawdzone dla 3 id (bez fitów).",
              f"- Historyczne artefakty v4 / rodziny / base-1.0 niezmienione: {vj['historical']['ok']}; stara metryka "
              f"odmawia soft: {vj['legacy_refuses_soft']}."]
    L += ["", "## 4. Czasy i zasoby", ""]
    for sid, r in res.items():
        L.append(f"- {sid}: szczyt RSS procesu {_fmt(r.get('peak_rss_gb'), 2)} GB, sesje "
                 + "; ".join(f"{x['workers']} workerów, sekwencja {x['sequence_s']:.0f} s, finalizacja "
                             f"{_fmt(x['finalize_s'], 0)} s" for x in r["sessions"]) + ".")
    L += ["", "Dwa procesy równolegle (po jednym na nauczyciela), po 10 workerów (wątki: generacja + foldy) i 10 "
          "wątków Numba dla F0; 20 wątków logicznych CPU (i7-13650HX), 64 GB RAM. GPU nieużywane: jądra korekt są "
          "małe, sekwencyjne po drzewach i ograniczone dostępem do histogramów; wariant GPU nie był mierzony "
          "(nieweryfikowany)."]
    if plan:
        cm = plan["cost_model"]
        L += ["", "## 5. Plan pełnej rodziny (PREPARED_NOT_RUN)", "",
              f"`data/results/featgen/soft_v5/family_plan/plan.json` (klucz `{plan['plan_key']}`): "
              f"{plan['studies']} study (216 × 2 × 9), budżety n = max(64, 8·⌊300·przepustowość/8⌋):", "",
              _table([{"generator": g, "throughput_evals_s": plan["throughput_evals_per_s"][g],
                       "budget": plan["budgets"][g]} for g in plan["order"]],
                     ["generator", "throughput_evals_s", "budget"]), "",
              f"Ocen łącznie {plan['evaluations_total']}. Model kosztu: przygotowanie referencji "
              f"{cm['prep_s_vs_kx']['intercept_s']:.1f} s + {cm['prep_s_vs_kx']['slope_s_per_column']:.2f} s × kolumny "
              f"BASE+; propozycje TPE rosnące z liczbą prób; finalizacja {cm['finalize_s_per_teacher']:.0f} s. "
              f"Na nauczyciela ≈ {cm['per_teacher_s'] / 3600:.2f} h; przy {cm['concurrent_processes']} procesach "
              f"równolegle cała rodzina ≈ **{cm['total_wall_h']:.0f} h ({cm['total_wall_days']:.1f} dni)**. Start "
              "wyłącznie jawną przyszłą decyzją: " + f"`{plan['start_command']}`."]
    # observations (diagnostics, not gates; no change of the agreed design)
    acc = [r for r in rows if r["decision"] == "CONFIG"]
    small = [r for r in acc if (r["best_score"] or 0) < 1e-4]
    fd = []
    for sid in cfg["pilot"]["teachers"]:
        d = teacher_dir(cfg, sid)
        rec = json.loads((d / "studies" / "g1_RP.json").read_text())
        for f in rec["stage_folds"]:
            fd.append({"teacher": stg.parse_id(sid)["source_oracle_id"], "fold": f["fold"],
                       "train_mean_ce_f0": f["L_train_f0"] / f["train_rows"],
                       "train_mean_ce_control": f["L_train_control"] / f["train_rows"],
                       "val_mean_ce_f0": f["L_f0"] / f["val_rows"], "val_mean_ce_control": f["mean_ce_control"]})
    L += ["", "## 6. Obserwacje i ograniczenia (diagnostyka, nie bramki)", "",
          f"- Przyjęto konfigurację w {len(acc)}/{len(rows)} study; w {len(small)} z nich najlepszy score < 1e−4. "
          "Reguła (maksimum z EMPTY_ADD = 0, bez veta) jest zgodna z decyzją; maksimum z 64 ocen jest obciążone "
          "selekcją, a kara przesunięć ogranicza je tylko częściowo. Czy wprowadzić próg lub inną regułę — decyzja "
          "użytkownika (nie wprowadzono).",
          "- F0 (150 rund na offsecie in-sample) dopasowuje train znacznie lepiej niż walidację; korekty D_X uczone "
          "na residuach in-sample F0 często pogarszają CE walidacji względem samego F0 (S = BASE25, g1_RP):", "",
          _table(fd, ["teacher", "fold", "train_mean_ce_f0", "train_mean_ce_control", "val_mean_ce_f0",
                      "val_mean_ce_control"]), "",
          "  To skutek zadanej konstrukcji (F0 i korekty na tym samym train, bez bloku C); score mierzy przyrost "
          "kandydata ponad tę kontrolę. Zmiana (np. offset OOF albo mniej rund F0) wymagałaby decyzji użytkownika.",
          "- Cechy 1D są null w ok. 14% minut z powodu 69 dób z co najmniej jedną brakującą minutą (raport BASE25).",
          "- Nauczyciele są pełnego developmentu (`fixed_teacher_feature_cv_v1`): etykiety foldu znają przyszłość do "
          "2026-08-01; to jawny tryb porównania cech, nie walidacja bez przecieku nadzoru.",
          "- GPU nie było testowane; brak deklaracji przyspieszenia GPU."]
    L += ["", "## 7. Odtworzenie i wznowienie", "",
          "- Cały skończony przepływ: `scripts/run_feature_selection_soft.ps1` (bez argumentów; kroki wznawiają się i "
          "pomijają gotowe).", "- Sam pilot: `-Pilot` (dwa procesy; przerwany study wznawia się z checkpointu partii, "
          "sekwencja z `sequence.json`).", "- Status: `-Status`; weryfikacja `-Verify`; plan `-Plan`; raporty `-Report`.",
          "- Dowolny z 216 nauczycieli: `-Teacher <id> -PlanFile <plan.json>` (tylko z przygotowanym planem)."]
    p = REP / f"soft_v5_pilot_{DATE}.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"report {p}")
    return p


def write_all(log=print):
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (base_report, sensitivity_report, pilot_report):
        try:
            f(log=log)
        except Exception as ex:
            log(f"report {f.__name__} failed: {ex!r}")
            raise
