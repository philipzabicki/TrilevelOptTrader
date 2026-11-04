"""reports/oracle_family_characterization.md + tables/figures of the Oracle family (data-driven, no Students)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_text

from . import oracle_common as oc
from . import oracle_family as of

NAME = "oracle_family"


def _mult(r):
    e = r["objective"] / 1e4
    return f"{e:.3g}×" if e < 1e4 else f"{e:.2e}×"


def _pct(r):
    x = r["objective"] / 1e4 - 1
    return f"{100 * x:+.1f}%" if abs(x) < 100 else f"{100 * x:+.2e}%"


def _money(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:,.0f}" if abs(x) < 1e7 else f"{x:.3e}"


def _h(x):
    return "—" if x is None else (f"{x:.0f}" if x >= 10 else f"{x:.1f}")


def load_points(period_dir: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(period_dir.glob("point_*.json"))]


def _sort(rows):
    return sorted(rows, key=lambda r: (math.inf if r["f"] is None else r["f"], r["h_eff"]))


def _path_hash(per_dir: Path, r) -> str:
    b = pl.read_parquet(per_dir / f"trades_{r['pair_key']}.parquet").select(
        ["entry_idx", "exit_idx", "side"]).to_numpy().tobytes()
    return hashlib.sha256(b).hexdigest()[:12]


def main_table(rows, title_period) -> str:
    hdr = ("| punkt (aliasy) | f/dobę | K | h_min (efekt.) | status | N | N/dobę | N/K | hold p10/med/p90 [min] | "
           "przy h_min | mnożnik E/E0 | zwrot | log(E/E0)* | prowizje | funding | ekspozycja | MDD | replay |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    out = []
    for r in rows:
        R = r["replay"]
        al = ", ".join(a for a in r.get("aliases", []) if a != r["point_id"])
        name = r["point_id"] + (f" ({al})" if al else "")
        f = "unlimited" if r["f"] is None else f"{r['f']:g}"
        K = "—" if r["K"] is None else str(r["K"])
        util = "—" if r["util_N_over_K"] is None else f"{r['util_N_over_K']:.2f}"
        cons = r["compare"].get("consistent")
        rep = "OK" if cons else ("q≠ (wyjaśn.)" if r["compare"].get("same_actions") and
                                 r["compare"].get("q_mismatch", 0) == r["compare"].get("q_mismatch_explained") else
                                 str(cons))
        out.append(f"| {name} | {f} | {K} | {r['h_min']} ({r['h_eff']}) | {r['status']} | {r['n_trades']} | "
                   f"{r['trades_per_day']:.2f} | {util} | {_h(r.get('hold_p10_min'))}/{_h(r.get('hold_median_min'))}/"
                   f"{_h(r.get('hold_p90_min'))} | {'—' if r.get('near_hmin_share') is None else f'{100 * r['near_hmin_share']:.0f}%'} | "
                   f"{_mult(r)} | {_pct(r)} | {0 if r['log_opt'] is None else r['log_opt']:.3f} | "
                   f"{_money(R['fees'])} | {_money(R['funding'])} | {100 * R['exposure_frac']:.0f}% | "
                   f"{100 * R['max_drawdown_close']:.1f}% | {rep} |")
    return hdr + "\n".join(out) + "\n"


EPS_V1_NOTE = ("> **Historyczna jednostka epsilon** (`terminal_equity_fraction_v1`: E ≥ (1−ε)·E*). Bieżąca definicja "
               "`relative_log_growth_v2` (G_min = (1−ε)·G*) i przeliczone maski/świadkowie: "
               "[oracle_epsilon_log_growth_correction.md](oracle_epsilon_log_growth_correction.md). Wartości ε w tej "
               "sekcji nie są wartościami ε v2.\n")


def write_report(cfg: dict, m=None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rep_dir, fig_dir, tab_dir = oc.report_dirs(NAME)
    fam = oc.results_root() / "family"
    reg = json.loads((fam / "registry.json").read_text(encoding="utf-8"))
    key_c = Path(reg["period"]["data_hash"] + "_" + reg["period"]["code_hash"])
    cal_dir = fam / "calibration" / key_c
    cal = _sort([r for r in load_points(cal_dir)])
    alias_c = {p["point_id"]: p["aliases"] for p in reg["points"]}
    full_dirs = sorted((fam / "full").glob("*/full_manifest.json"), key=lambda p: p.stat().st_mtime)
    full_dir = full_dirs[-1].parent if full_dirs else None
    full = _sort(load_points(full_dir)) if full_dir else []
    fman = json.loads((full_dir / "full_manifest.json").read_text(encoding="utf-8")) if full_dir else {}
    for r in cal:
        r["aliases"] = alias_c.get(r["point_id"], [])
    for r in full:
        r["aliases"] = alias_c.get(r["point_id"], [])
    # tables
    for name, rows in (("calibration", cal), ("full", full)):
        if rows:
            flat = [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} |
                    {f"replay_{k}": v for k, v in r["replay"].items()} |
                    {"replay_consistent": r["compare"].get("consistent"),
                     "q_mismatch": r["compare"].get("q_mismatch"), "final_rel_diff": r["compare"].get(
                         "final_equity_rel_diff"), "aliases": ";".join(r.get("aliases", []))} for r in rows]
            pl.DataFrame(flat, infer_schema_length=None).write_csv(tab_dir / f"points_{name}.csv")
    # equivalent optimal paths
    eq = {}
    for name, rows, d in (("calibration", cal, cal_dir), ("full", full, full_dir)):
        groups = {}
        for r in rows:
            groups.setdefault(_path_hash(d, r), []).append(
                r["point_id"] + (" (ścieżka dolnej granicy BOUNDS_ONLY)" if r["status"] == "BOUNDS_ONLY" else ""))
        eq[name] = [g for g in groups.values() if len(g) > 1]
    # path disagreement matrix (full, else calibration)
    base_rows, base_dir, base_name = (full, full_dir, "full") if full else (cal, cal_dir, "calibration")
    per_hz = None
    if m is not None:
        per_hz = of.Period(m, base_name, cfg["periods"][base_name]).hz
    dis = None
    if per_hz is not None:
        base_rows = [r for r in base_rows if r["f"] != 0]          # FLAT control would only compress the scale
        pos = {r["point_id"]: of.positions(per_hz, of.load_trades(type("P", (), {"dir": base_dir})(), r))
               for r in base_rows}
        ids = [r["point_id"] for r in base_rows]
        dis = np.array([[np.mean(pos[a] != pos[b]) for b in ids] for a in ids])
        pl.DataFrame({"point": ids} | {b: dis[:, j] for j, b in enumerate(ids)}).write_csv(
            tab_dir / f"position_disagreement_{base_name}.csv")
    # audit
    audit = None
    if full_dir and (full_dir / "audit_action_values.parquet").exists():
        audit = pl.read_parquet(full_dir / "audit_action_values.parquet")
        audit.drop([c for c in audit.columns if c.startswith("_")]).write_csv(tab_dir / "audit_action_values.csv")
        asum = json.loads((full_dir / "audit_summary.json").read_text(encoding="utf-8"))
        pl.DataFrame(asum["witnesses"], infer_schema_length=None).write_csv(tab_dir / "epsilon_witnesses.csv")
        if asum["local_global"]:
            pl.DataFrame(asum["local_global"], infer_schema_length=None).write_csv(tab_dir / "local_vs_global.csv")
    else:
        asum = None
    figs = _figures(plt, fig_dir, cal, full, dis, base_rows, audit, asum)
    txt = _text(cfg, reg, cal, full, fman, eq, dis, base_rows, base_name, audit, asum, figs, full_dir)
    out = rep_dir / "oracle_family_characterization.md"
    atomic_write_text(txt, out)
    atomic_write_json({"registry": reg, "full_manifest": fman, "equivalent_paths": eq,
                       "git_commit": oc.git_commit(), "deps": oc.deps()}, tab_dir / "manifest.json")
    return out


def _figures(plt, fig_dir, cal, full, dis, base_rows, audit, asum) -> list[str]:
    names = []
    # 1 optimum vs actual frequency per h_min
    f, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, rows, title in ((axes[0], cal, "kalibracja"), (axes[1], full, "pełny zakres")):
        byh = {}
        for r in rows:
            if r["f"] == 0 or r["status"] not in ("EXACT", "BOUNDS_ONLY"):
                continue
            byh.setdefault(r["h_eff"], []).append(r)
        for h, rs in sorted(byh.items()):
            rs = sorted(rs, key=lambda r: r["trades_per_day"])
            ax.plot([r["trades_per_day"] for r in rs], [r["log_opt"] for r in rs], "o-", label=f"h_min={h} min")
            for r in rs:
                if r["status"] == "BOUNDS_ONLY":
                    b = r["bounds"]
                    ax.plot([r["trades_per_day"]] * 2, [math.log(b["lower_objective"] / 1e4),
                                                         math.log(b["upper_objective"] / 1e4)], "k:", lw=1)
                if r["f"] is None:
                    ax.annotate("unl", (r["trades_per_day"], r["log_opt"]), fontsize=7)
        ax.set_xscale("log")
        ax.set_xlabel("faktyczna liczba transakcji / dobę (log)")
        ax.set_ylabel("log(E*/E0) (pomocniczo; nie procent)")
        ax.set_title(f"Optimum hindsight vs częstotliwość — {title}")
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
    f.text(0.01, 0.01, "Hindsight z reinwestowaniem, bez limitów płynności; kropkowane: przedział BOUNDS_ONLY.",
           fontsize=8)
    f.tight_layout(rect=(0, 0.03, 1, 1))
    f.savefig(fig_dir / "01_optimum_vs_frequency.png", dpi=110)
    plt.close(f)
    names.append("01_optimum_vs_frequency.png")
    # 2 hold distributions
    rows = [r for r in (full or cal) if r["n_trades"] and r["status"] in ("EXACT", "BOUNDS_ONLY")]
    f, ax = plt.subplots(figsize=(13, 5))
    for i, r in enumerate(rows):
        ax.plot([i, i], [r["hold_p10_min"], r["hold_p90_min"]], color="tab:blue", lw=2)
        ax.plot([i, i], [r["hold_p25_min"], r["hold_p75_min"]], color="tab:blue", lw=6, alpha=.5)
        ax.plot(i, r["hold_median_min"], "ko", ms=4)
        ax.plot(i, r["h_eff"], "r_", ms=12)
    ax.set_xticks(range(len(rows)), [r["point_id"] + (" (LB)" if r["status"] == "BOUNDS_ONLY" else "") for r in rows],
                  rotation=70, fontsize=7)
    ax.set_yscale("log")
    ax.set_ylabel("hold [min]")
    f.text(0.01, 0.01, "Pasek: p10–p90, gruby: p25–p75, kropka: mediana, czerwona kreska: h_min efektywne; "
           "(LB) = ścieżka dolnej granicy punktu BOUNDS_ONLY.", fontsize=8)
    ax.set_title("Rozkłady czasu utrzymania — " + ("pełny zakres" if full else "kalibracja"))
    ax.grid(alpha=.3)
    f.tight_layout(rect=(0, 0.04, 1, 1))
    f.savefig(fig_dir / "02_hold_distributions.png", dpi=110)
    plt.close(f)
    names.append("02_hold_distributions.png")
    # 3 constraint activity + path similarity
    f, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax = axes[0]
    rs = [r for r in (full or cal) if r["f"] not in (0,) and r["n_trades"]]
    xs = [math.log10(r["K"]) if r["K"] else 5.2 for r in rs]
    ys = [math.log10(r["h_eff"]) for r in rs]
    util = [r["util_N_over_K"] if r["util_N_over_K"] is not None else 0.0 for r in rs]
    sc = ax.scatter(xs, ys, c=util, s=[30 + 300 * (r["near_hmin_share"] or 0) for r in rs], cmap="viridis",
                    vmin=0, vmax=1, edgecolors="k")
    for r, x, y in zip(rs, xs, ys):
        ax.annotate(r["point_id"], (x, y), fontsize=6, xytext=(3, 3), textcoords="offset points")
    plt.colorbar(sc, ax=ax, label="wykorzystanie budżetu N/K (unlimited: 0)")
    ax.set_xlabel("log10 K (unlimited po prawej)")
    ax.set_ylabel("log10 h_min efektywne [min]")
    ax.set_title("Aktywność ograniczeń (wielkość: udział holdów przy h_min)")
    ax.grid(alpha=.3)
    ax = axes[1]
    if dis is not None:
        im = ax.imshow(dis, cmap="magma_r", vmin=0, vmax=max(0.5, float(dis.max())))
        ids = [r["point_id"] for r in base_rows]
        ax.set_xticks(range(len(ids)), ids, rotation=90, fontsize=6)
        ax.set_yticks(range(len(ids)), ids, fontsize=6)
        plt.colorbar(im, ax=ax, label="udział minut z inną pozycją")
        ax.set_title("Podobieństwo ścieżek optimum")
    f.tight_layout()
    f.savefig(fig_dir / "03_constraint_activity_similarity.png", dpi=110)
    plt.close(f)
    names.append("03_constraint_activity_similarity.png")
    # 4 action values + freedom vs epsilon
    if audit is not None and len(audit):
        f, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        ax = axes[0]
        a = audit.filter(pl.col("legal") & ~pl.col("is_reference_action"))
        cfgs = a["config"].unique(maintain_order=True).to_list()
        acts = ["open_long", "open_short", "close", "reverse"]
        for ci, c in enumerate(cfgs):
            sub = a.filter(pl.col("config") == c)
            for ai, act in enumerate(acts):
                v = sub.filter(pl.col("action") == act)["delta_log"].to_numpy()
                v = v[np.isfinite(v)]
                if len(v):
                    ax.scatter(np.full(len(v), ci + (ai - 1.5) * 0.15), np.maximum(v, -2), s=12,
                               label=act if ci == 0 else None, color=f"C{ai}")
        ax.set_xticks(range(len(cfgs)), cfgs, rotation=30, fontsize=8)
        ax.axhline(0, color="k", lw=.8)
        for eps, ls in ((0.001, ":"), (0.01, "--"), (0.05, "-.")):
            ax.axhline(math.log1p(-eps), color="gray", ls=ls, lw=.8)
        ax.set_ylabel("Δlog Q względem czekaj/utrzymuj (obcięte do −2)")
        ax.set_title("Wartości alternatywnych akcji w audytowanych stanach")
        ax.legend(fontsize=7)
        ax.grid(alpha=.3)
        ax = axes[1]
        w = pl.DataFrame(asum["witnesses"], infer_schema_length=None)
        for c in w["config"].unique(maintain_order=True).to_list():
            sub = w.filter(pl.col("config") == c).unique("epsilon").sort("epsilon")
            ax.plot([max(e, 1e-4) for e in sub["epsilon"].to_list()], sub["n_admissible_alternatives"].to_list(),
                    "o-", label=c)
        ax.set_xscale("log")
        ax.set_xlabel("epsilon (0 rysowane jako 1e-4)")
        ax.set_ylabel("dopuszczalne alternatywy wśród audytowanych (stany na referencji)")
        ax.set_title("Wzrost swobody z epsilon (próbka audytowa, nie całe drzewo)")
        ax.legend(fontsize=7)
        ax.grid(alpha=.3)
        f.tight_layout()
        f.savefig(fig_dir / "04_action_values_epsilon.png", dpi=110)
        plt.close(f)
        names.append("04_action_values_epsilon.png")
    return names


def _text(cfg, reg, cal, full, fman, eq, dis, base_rows, base_name, audit, asum, figs, full_dir) -> str:
    P = []
    a = P.append
    a("# Rodzina Oracle (f, h_min, epsilon) — charakterystyka\n")
    a("Raport generowany: `python -m hlhist oracle-family --stage report` (dane z `data/results/oracle_v1/family/`, "
      "poza gitem). Kontrakt: [docs/oracle_family_contract.md](../docs/oracle_family_contract.md), config: "
      "`configs/oracle_family.json`.\n")
    a("**Oracle** = offline generator znający całą przyszłość analizowanego okresu (nie cenowy oracle Hyperliquid). "
      "Wszystkie liczby to diagnostyka hindsight z reinwestowaniem, bez limitów płynności i market impact; "
      "nie są wynikiem OOS ani oceną modelu. Studentów, cech, BASE i testu modeli w tym etapie nie ma.\n")
    a("`log(E/E0)*` to pomocnicza miara numeryczna (logarytm mnożnika kapitału), nie procent.\n")
    a("## 1. Zakres i okresy\n")
    cp = reg["period"]
    a(f"- Kalibracja (dobór siatki): `[{cp['period_start']}, {cp['period_end']})`, D = {cp['days_D']:.4f} doby, "
      f"{cp['minutes']} minut, koniec etykiet (terminal) {cp['label_end_time']}; dane `{cp['data_version']}` "
      f"(hash {cp['data_hash']}), katalog wyników kod {cp['code_hash']}.")
    if cp.get("code_hash_note"):
        a(f"  - Uwaga o hashu kodu kalibracji: {cp['code_hash_note']}")
    if fman:
        fp = fman["period"]
        a(f"- Pełna diagnostyka (po zamrożeniu rejestru {fman['registry_frozen_at']}): `[{fp['period_start']}, "
          f"{fp['period_end']})`, D = {fp['days_D']:.4f} doby, {fp['minutes']} minut, terminal "
          f"{fp['label_end_time']}; dane `{fp['data_version']}` (hash {fp['data_hash']}), kod {fp['code_hash']}.")
    a("- Okres 2026-08-01–11-03 był wcześniej użyty jako test końcowy populacji Oracle V1 i pokazany opisowo w "
      "etapach 3–4; tu nie wpływa na siatkę (kalibracja kończy się 2026-08-01).\n")
    a("## 2. Kalibracja: szkielet i adaptacyjne zagęszczanie\n")
    a(f"Powód zatrzymania: **{reg['stop_reason']}**; unikalnych par (K, h_eff): {len(reg['points'])} "
      f"(limit {cfg['budget']['max_unique_pairs_calibration']}); kontrola f=0 osobno. Czas kalibracji "
      f"{reg['seconds'] / 60:.1f} min.\n")
    a(main_table(cal, "kalibracja"))
    a("\nHistoria punktów (kolejność obliczeń):\n")
    a("| punkt | pochodzenie | wynik |\n|---|---|---|")
    for h in reg["history"]:
        a(f"| {h['point']} | {h['origin']} | {h['result']} |")
    a("")
    for rd in reg["rounds"]:
        a(f"\nRunda {rd['round']}: przyjęte {rd['accepted'] or '—'}\n")
        a("| oś | a | b | wynik różnicy | rozbieżność pozycji | propozycja | powód |\n|---|---|---|---|---|---|---|")
        for p in rd["proposals"]:
            a(f"| {p['axis']} | {p['a']} | {p['b']} | {p['score']:.2f} | {p['position_disagreement']:.3f} | "
              f"{p.get('proposal') or '—'} | {p['reason']} |")
    a("")
    if full:
        a("## 3. Pełna diagnostyka zamrożonego rejestru\n")
        a(main_table(full, "pełny"))
        bo = [r for r in full + cal if r["status"] == "BOUNDS_ONLY"]
        if bo:
            a("\n**Punkty poza budżetem warstw (BOUNDS_ONLY)** — optimum nie jest policzone dokładnie; podane są "
              "granice. Tabela główna pokazuje dla nich ścieżkę dolnej granicy (wykonalną, po replayu).\n")
            a("| okres | punkt | K | dolna granica log | źródło | górna granica log | źródło | luka log |\n"
              "|---|---|---|---|---|---|---|---|")
            for r in bo:
                b = r["bounds"]
                a(f"| {r['period']} | {r['point_id']} | {r['K']} | {math.log(b['lower_objective'] / 1e4):.3f} | "
                  f"{b['lower_source']} | {math.log(b['upper_objective'] / 1e4):.3f} | {b['upper_source']} | "
                  f"{b['log_gap']:.3f} |")
        a("")
    a("## 4. Wpływ i nakładanie się ograniczeń\n")
    a(_interactions(cal, full))
    a("\n**Równoważne ścieżki optimum** (identyczne transakcje mimo innych parametrów): " +
      ("; ".join(f"{k}: " + ", ".join("{" + ", ".join(g) + "}" for g in v) for k, v in eq.items() if v) or "brak") +
      ". Aliasy parametryczne (ta sama para K, h_eff) są wymienione w nawiasach w tabelach. Identyczna referencja "
      "nie dowodzi identycznych Q ani zbiorów near-optimal.\n")
    a("## 5. Wartości akcji i epsilon (audyt próbkowany)\n")
    a(EPS_V1_NOTE)
    if audit is not None:
        a(_audit_text(audit, asum))
    else:
        a("Audyt nie został jeszcze uruchomiony.\n")
    a("## 6. Poprawność solvera\n")
    a(_solver_text(cal, full))
    a("## 7. Zasoby\n")
    a(_resources(cal, full, full_dir, asum))
    a("## 8. Wykresy\n")
    for fn in figs:
        a(f"![{fn}](figures/oracle_family/{fn})\n")
    a("## 9. Ograniczenia i następne kroki\n")
    a("- Epsilon w konwencji pilota (względna strata końcowego kapitału wobec E* tej samej pary) — jednostka do "
      "potwierdzenia przez użytkownika.\n- Audyt Q/epsilon jest próbkowany (skończona lista stanów), nie obejmuje "
      "całego drzewa stanów; przejścia zbioru dopuszczalnych alternatyw są obserwowane, nie kompletne.\n"
      "- Punkty BOUNDS_ONLY wymagają większego budżetu obliczeń (koszt O(K·N log N)).\n"
      "- Wybór docelowych (f, h_min, epsilon) oraz wykorzystanie wartości akcji przez Studenta to osobne, "
      "jeszcze nieuzgodnione zadania; w tym etapie nie wybrano żadnego zwycięzcy.\n")
    return "\n".join(P) + "\n"


def _interactions(cal, full) -> str:
    rows = full or cal
    by = {(r["f"], r["h_eff"]): r for r in rows if r["status"] == "EXACT"}
    out = ["| para | N/K | niewykorzystany budżet | udział holdów przy h_min | nasycenie (K ≥ N_unl) | N_unl przy tym h |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        if r["f"] in (0,):
            continue
        out.append(f"| {r['point_id']} | {'—' if r['util_N_over_K'] is None else f'{r['util_N_over_K']:.2f}'} | "
                   f"{'—' if r['unused_budget'] is None else r['unused_budget']} | "
                   f"{'—' if r.get('near_hmin_share') is None else f'{100 * r['near_hmin_share']:.0f}%'} | "
                   f"{'tak' if r['saturated'] else 'nie'} | {r['unlimited_trades']} |")
    return "\n".join(out) + "\n"


def _audit_text(audit, asum) -> str:
    out = []
    n = len(audit)
    leg = audit.filter(pl.col("legal"))
    rd = leg["replay_rel_diff"].to_numpy()
    out.append(f"Audytowane wiersze (stan × akcja): {n}, legalne {len(leg)}; stany na referencji i poza nią "
               f"(FLAT/LONG/SHORT, różne wejścia i pozostałe budżety). Każda legalna akcja została przeprowadzona "
               f"pełnym replayem (prefiks + akcja + optymalna kontynuacja): maks. |replay/Q − 1| = "
               f"{np.nanmax(rd):.2e}.\n")
    ill = audit.filter(~pl.col("legal")).group_by("reason").len().sort("len", descending=True)
    out.append("Nielegalne akcje (maska + powód): " + ", ".join(f"{r['reason']} ×{r['len']}" for r in ill.to_dicts())
               + ".\n")
    cnt = audit.group_by(["config", "on_reference", "state_side"]).len().sort(["config", "on_reference", "state_side"])
    out.append("| konfiguracja | na referencji | strona stanu | wiersze |\n|---|---|---|---|")
    for r in cnt.to_dicts():
        out.append(f"| {r['config']} | {r['on_reference']} | {r['state_side']} | {r['len']} |")
    if "off_ref_kind" in audit.columns:
        kinds = audit.filter(~pl.col("on_reference")).unique(["config", "state"]).group_by("off_ref_kind").len()
        out.append("\nStany poza referencją: odstępstwo `off_reference_shift_minutes` przed punktem audytu, optymalna "
                   "kontynuacja, a potem najpóźniejsza decyzja ≤ punktu audytu, w której pozycja lub wejście różni się od "
                   "referencji (sama inna gotówka po powrocie na ścieżkę daje w trybie unlimited te same Δlog). Rodzaje: " +
                   ", ".join(f"{r['off_ref_kind']} ×{r['len']}" for r in kinds.to_dicts()) + ".")
    out.append("\nΔlog liczone względem akcji czekaj/utrzymuj w tym samym stanie; Δlog = 0 przy innej akcji oznacza "
               "dokładny remis (przy ε = 0 obie są dopuszczalne).\n")
    out.append("\nPrzykłady (pierwszy stan poza referencją każdej konfiguracji):\n")
    out.append("| konf. | stan | czas decyzji | pozycja | wejście | budżet | akcja | legalna/powód | Q [USDC] | Δlog vs czekaj/utrzymuj | efekt |\n"
               "|---|---|---|---|---|---|---|---|---|---|---|")
    for c in audit["config"].unique(maintain_order=True).to_list():
        sub = audit.filter((pl.col("config") == c) & ~pl.col("on_reference"))
        if not len(sub):
            continue
        st = sub["state"][0]
        for r in sub.filter(pl.col("state") == st).to_dicts():
            out.append(f"| {c} | {st} | {r['decision_time']} | {r['state_side']} | {r['state_entry']} | "
                       f"{'∞' if r['budget_left'] is None else r['budget_left']} | {r['action']} | "
                       f"{'tak' if r['legal'] else 'nie: ' + r['reason']} | {_money(r['Q'])} | "
                       f"{'—' if r['delta_log'] is None or not np.isfinite(r['delta_log']) else f'{r['delta_log']:+.4f}'} | "
                       f"{'—' if r['rel_effect'] is None or not np.isfinite(r['rel_effect']) else f'{100 * r['rel_effect']:+.2f}%'} |")
    out.append("\n**Świadkowie epsilon** (reguła W1/W2 z configu; E_min stałe dla całej ścieżki):\n")
    out.append("| konf. | ε | E* | E_min | dopuszczalne / audytowane alternatywy | świadek | decyzja | akcja | wynik replay | strata vs E* | luka log | próg dotrzymany | f/h_min OK |\n"
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for w in asum["witnesses"]:
        out.append(f"| {w['config']} | {w['epsilon']} | {_money(w['E_star'])} | {_money(w['E_min'])} | "
                   f"{w['n_admissible_alternatives']}/{w['n_audited_alternatives']} | {w['witness']} | "
                   f"{w.get('t', '—')} | {w.get('action', '—')} | {_money(w.get('replay_final'))} | "
                   f"{'—' if 'rel_loss_vs_E_star' not in w else f'{100 * w['rel_loss_vs_E_star']:.4f}%'} | "
                   f"{'—' if 'log_gap' not in w else f'{w['log_gap']:.2e}'} | "
                   f"{'—' if 'admissible_exact' not in w else ('tak' if w['admissible_exact'] else ('w tol. arytm.' if w['admissible_replay'] else 'NIE'))} | "
                   f"{w.get('f_hmin_ok', '—')} |")
    lg = asum["local_global"]
    out.append(f"\nLokalnie dopuszczalne, globalnie niedopuszczalne odstępstwa wykryte w audycie: {len(lg)} "
               "(strata ≤ ε względem najlepszej akcji w danym stanie, ale Q < E_min po wcześniejszym odstępstwie W1). "
               "Test jednostkowy pokazuje ten mechanizm na kontrolowanym przykładzie.\n")
    if lg:
        out.append("| konf. | ε | 1. odstępstwo | decyzja | akcja | strata lokalna | strata globalna |\n|---|---|---|---|---|---|---|")
        for x in lg[:12]:
            out.append(f"| {x['config']} | {x['epsilon']} | {x['first_deviation_action']}@{x['first_deviation_t']} | "
                       f"{x['t']} | {x['action']} | {100 * x['local_loss']:.4f}% | {100 * x['global_loss']:.4f}% |")
    return "\n".join(out) + "\n"


def _solver_text(cal, full) -> str:
    rows = [r for r in cal + full if r["n_trades"]]
    cons = sum(1 for r in rows if r["compare"].get("consistent"))
    qm = [(r["period"], r["point_id"], r["compare"].get("q_mismatch"), r["compare"].get("q_mismatch_explained"),
           r["compare"].get("equity_at_first_q_mismatch"), r["compare"].get("final_equity_rel_diff")) for r in rows
          if r["compare"].get("q_mismatch")]
    out = [f"- Algorytm: warstwowy dokładny DP po liczbie otwarć (opis w kontrakcie §6), status `EXACT` w modelu "
           f"float64; `BOUNDS_ONLY` dla punktów poza budżetem warstw; brak przycinania, kwantyzacji q i beam search.",
           f"- Solver vs replay (wspólna księgowość): {cons}/{len(rows)} punktów spójnych w tolerancji 1e-9 "
           "(akcje identyczne, q dokładne lub różnice wyjaśnione granicą lota przy ogromnym kapitale)."]
    if qm:
        out.append("- Różnice q (stan historyczny z audytu V1: pojedyncze loty/ulp przy kapitale > ~5e11 USDC, kolejność "
                   "sumowania):\n\n| okres | punkt | q≠ | wyjaśnione | equity przy 1. różnicy | rel. różnica końca |\n"
                   "|---|---|---|---|---|---|\n" + "\n".join(
                       f"| {p} | {i} | {a} | {b} | {_money(c)} | {d:.1e} |" for p, i, a, b, c, d in qm))
    out.append("- Testy (`tests/test_oracle_family.py`): optimum = niezależny pełny przegląd dla K ∈ {0,1,2,3,∞} i "
               "h_min ∈ {0..3}; Q każdej akcji = przegląd po wymuszeniu akcji (stany na i poza referencją, "
               "FLAT/LONG/SHORT, różne budżety); monotoniczność w K i h_min; f=0 = FLAT; odwrócenie = jedno otwarcie; "
               "h_min w czasie przez luki i na końcu; ε: E* niezmienne, zbiory rosnące, remisy przy ε=0; suma "
               "lokalnych odstępstw łamie globalne ε i reguła globalna to wykrywa; wątki/segmenty/zrzut "
               "checkpointów/wznowienie identyczne; duże liczby.")
    return "\n".join(out) + "\n\n"


def _resources(cal, full, full_dir, asum) -> str:
    out = ["Szczyt RAM = skumulowany szczyt zestawu roboczego procesu w chwili zapisu punktu (obejmuje dane rynku "
           "i wcześniejsze punkty tego samego procesu).\n",
           "| okres | punkt | warstwy | wątki | stop | solver [s] | replay [s] | szczyt RAM procesu [MB] |",
           "|---|---|---|---|---|---|---|---|"]
    for r in cal + full:
        s = r["solver"]
        out.append(f"| {r['period']} | {r['point_id']} | {s.get('layers', '—')} | {s.get('threads', '—')} | "
                   f"{s.get('stop', '—')} | {r['solve_seconds']:.1f} | {r['replay_seconds']:.1f} | {r['peak_mb']:.0f} |")
    root = oc.results_root() / "family"
    size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) / 1e6
    out.append(f"\nRozmiar wyników na dysku (`data/results/oracle_v1/family`, poza gitem): {size:.0f} MB. "
               "Podczas kalibracji maszynę współdzieliły procesy użytkownika (CPU ~100%, nie zatrzymywane), co "
               "zawyża jej czasy; pełny zakres i audyt liczyły się przy częściowym obciążeniu (LoadPercentage 16–65% łącznie z przebiegiem); kalibracja i pełny zakres na 8 wątkach, audyt f1_h30 na 14, pozostałe audyty na 8. Wznowienie: "
               "ponowne uruchomienie tej samej komendy czyta gotowe punkty (`point_*.json`) i audyty "
               "(`audit_*.json`) z katalogu klucza danych+kodu.")
    if asum is not None and full_dir is not None:
        secs = []
        for p in full_dir.glob("audit_*.json"):
            if p.name == "audit_summary.json":
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            secs.append(f"{d['config']} {d['seconds'] / 60:.1f} min")
        out.append("\nAudyt Q/epsilon: " + ", ".join(secs) + ".")
    return "\n".join(out) + "\n\n"
