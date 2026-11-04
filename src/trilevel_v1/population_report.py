"""reports/oracle_population_oos.md + figures for the Oracle V1 family experiment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_json, atomic_write_text

from . import oracle_common as oc
from .oracle_reports import _f, _table

NAME = "oracle_population"


def _dir_size_gb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e9


def _test_context(cfg: dict) -> dict:
    """FLAT / LONG / SHORT holds on the test window in the identical contract (context, not selection)."""
    from .market import horizon
    from .oracle_solver import TRADE_DTYPE
    from .population import load_market_cache
    from .replay import replay
    root = oc.results_root() / "cache"
    mdir = sorted(root.glob("market_*"))[-1]
    m = load_market_cache(mdir)
    f = next(x for x in cfg["calendar"]["folds"] if x["role"] == "final_test")
    i0, i1 = m.index_of(oc.iso_to_ns(f["start"])), m.index_of(oc.iso_to_ns(f["end"]))
    hz = horizon(m.slice(i0, i1))
    first = int(np.flatnonzero(hz.exe)[0])
    out = {}
    for name, s in (("HOLD_LONG", 1), ("HOLD_SHORT", -1)):
        out[name] = replay(hz, np.array([(first, hz.L + 1, s, True)], dtype=TRADE_DTYPE)).summary
    out["FLAT"] = replay(hz, np.zeros(0, dtype=TRADE_DTYPE)).summary
    return out


def figures(agg: dict, test: dict | None, fig: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    made = []
    rows = [r for r in agg["rows"] if r["status"] == "complete"]
    if not rows:
        return made
    sel = agg.get("selection", {})
    front = set(sel.get("front", []))
    f, ax = plt.subplots(figsize=(9.5, 6.2))
    for r in rows:
        on = r["oracle_id"] in front
        ax.scatter(r["X"], r["Y"], s=70 if on else 40, color="#1f4e79" if on else "#7f7f7f", zorder=3)
        ax.scatter(r["X"], r["Y_base"], s=40, facecolors="none", edgecolors="#c0504d", zorder=2)
        ax.plot([r["X"], r["X"]], [r["Y_base"], r["Y"]], color="#c0504d", lw=0.6, alpha=0.6)
        ax.annotate(r["oracle_id"], (r["X"], r["Y"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
    fr = sorted([r for r in rows if r["oracle_id"] in front], key=lambda r: r["X"])
    ax.plot([r["X"] for r in fr], [r["Y"] for r in fr], color="#1f4e79", lw=1.0, label="front Pareto (Student po feature-fit)")
    if sel.get("knee"):
        k = next(r for r in rows if r["oracle_id"] == sel["knee"])
        ax.scatter(k["X"], k["Y"], marker="*", s=260, color="#f79646", zorder=4, label=f"kolano: {sel['knee']}")
    ax.axhline(0, color="black", lw=0.7, ls=":", label="FLAT (Y = 0, zero kosztów)")
    ax.scatter([], [], facecolors="none", edgecolors="#c0504d", label="baseline Student na BASE")
    ax.set_xlabel("X: hindsight Oracle na oknie walidacyjnym, średnie log(E/E0)")
    ax.set_ylabel("Y: causalny Student OOS (walidacja), średnie log(E/E0)")
    ax.set_title("Populacja Oracle(φ) → własne cechy ψ(φ) → własny Student θ(φ): walidacja (model selection)")
    ax.legend(fontsize=8, loc="best")
    f.tight_layout()
    f.savefig(fig / "01_population_xy.png", dpi=110)
    plt.close(f)
    made.append("01_population_xy.png")

    folds = [p["fold_id"] for p in agg["per_fold"] if p.get("status") == "complete"]
    folds = sorted(set(folds))
    f, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.8 / max(len(folds), 1)
    for j, fd in enumerate(folds):
        vals = [next((p["Y"] for p in agg["per_fold"] if p["oracle_id"] == r["oracle_id"] and p["fold_id"] == fd
                      and p.get("status") == "complete"), np.nan) for r in rows]
        ax.bar(np.arange(len(rows)) + (j - (len(folds) - 1) / 2) * w, vals, width=w, label=fd)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(np.arange(len(rows)), [r["oracle_id"] for r in rows], rotation=30, fontsize=8)
    ax.set_ylabel("Student log(E/E0) na foldzie")
    ax.set_title("Stabilność między foldami (osobne konta 10 000 USDC na fold)")
    ax.legend(fontsize=8)
    f.tight_layout()
    f.savefig(fig / "02_population_folds.png", dpi=110)
    plt.close(f)
    made.append("02_population_folds.png")
    return made


def write_report(out_root: Path, cfg: dict, rk: str) -> None:
    rep, fig, tab = oc.report_dirs(NAME)
    agg = json.loads((out_root / "aggregate.json").read_text(encoding="utf-8"))
    sel_p = out_root / "selection.json"
    sel = json.loads(sel_p.read_text(encoding="utf-8")) if sel_p.exists() else None
    test = None
    if sel:
        tp = out_root / f"{sel['selected']}__T" / "result.json"
        if tp.exists():
            test = json.loads(tp.read_text(encoding="utf-8"))
    rows = agg["rows"]
    comp = [r for r in rows if r["status"] == "complete"]
    flat_rows = [{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in rows]
    pl.DataFrame(flat_rows, infer_schema_length=None).write_csv(tab / "population_validation.csv")
    pf = [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in p.items()} for p in agg["per_fold"]]
    pl.DataFrame(pf, infer_schema_length=None).write_csv(tab / "population_per_fold.csv")
    figs = figures(agg, test, fig)
    ctx = _test_context(cfg) if test else None
    from datetime import datetime, timezone
    atomic_write_json({"name": NAME, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "run_key": rk, "run_key_parts": "population-config hash _ contract hash _ code hash _ data hash",
                       "code_commit": oc.git_commit(), "deps": oc.deps(), "deps_hash": oc.deps_hash(),
                       "config": {"oracle_population.json": oc.config_hash("oracle_population.json"),
                                  "oracle_v1.json": oc.config_hash("oracle_v1.json")},
                       "results_dir": str(out_root), "selection": sel, "test_status": test.get("status") if test else None,
                       "disk_gb": _dir_size_gb(out_root),
                       "command": "scripts/run_oracle_v1.ps1 -Stage validate|test|report"
                       }, out_root / "manifest.json")
    if test and test.get("status") == "complete":
        T = test["student"]["Y"]
        pl.DataFrame([{"path": "Student " + test["oracle_id"], **{k: T[k] for k in ("equity_final", "log_return",
                                                                                    "n_trades", "fees", "funding",
                                                                                    "max_drawdown_close")}}]
                     + [{"path": k, **{kk: v[kk] for kk in ("equity_final", "log_return", "n_trades", "fees", "funding",
                                                            "max_drawdown_close")}} for k, v in ctx.items()]
                     ).write_csv(tab / "final_test.csv")
    folds = [f for f in cfg["calendar"]["folds"]]
    L = []
    L.append("# Populacja Oracle V1 — osobne cechy i Studenci, Pareto i kolano (walidacja + test końcowy)\n")
    L.append(f"Run key `{rk}` · kod `{oc.git_commit()}` · polecenie: `hlhist oracle-population`. Konfiguracja "
             f"zamrożona przed wynikami walidacji: `configs/oracle_population.json`; kontrakt: "
             f"[docs/oracle_v1_contract.md](../docs/oracle_v1_contract.md); audyt solvera: "
             f"[oracle_v1_solver_audit.md](oracle_v1_solver_audit.md).\n")
    L.append("Przepływ każdego kandydata: `Oracle(φ) → własny feature-fit ψ(φ) → własny Student θ(φ) → replay "
             "ekonomiczny OOS`. Wspólne: RAW, mały BASE, kontrakt wykonania, kalendarz, budżet i reguły oceny. Wynik "
             "na foldach walidacyjnych służy do **wyboru modelu (model selection)**, nie jest niezależnym testem.\n")
    L.append("## 1. Status\n")
    n_reg = len(cfg["oracles"])
    L.append(f"- Kandydaci w rejestrze: {n_reg}; z kompletnym pipeline'em na wszystkich foldach walidacyjnych: "
             f"{len(comp)}; pozostałe: " + (", ".join(f"{r['oracle_id']} ({r['status']})" for r in rows
                                                       if r["status"] != "complete") or "brak") + ".")
    if sel:
        L.append(f"- Wybór zamrożony {sel['frozen_at']}: **{sel['selected']}** (reguła: {sel['rule']}; status kolana: "
                 f"{sel['knee_status']}; front: {', '.join(sel['front'])}).")
    else:
        L.append("- Wybór niezamrożony (walidacja niekompletna) — test końcowy nie został uruchomiony.")
    if test:
        L.append(f"- Test końcowy ({test['fold_id']}, {folds[-1]['start'][:10]} – {folds[-1]['end'][:10]}): "
                 f"status `{test['status']}`, uruchomiony raz z zamrożonego wyboru.")
    L.append("- Okres testu nie brał udziału w żadnym wyborze; jego ścieżka cenowa była jednak pokazana opisowo w "
             "etapach 3–4 (profil OHLCV, benchmark HOLD), więc nie jest „nigdy nieoglądany”.\n")
    L.append("## 2. Kalendarz, rejestr, ochrona przed przeciekiem\n")
    L.append(_table([{"f": f["fold_id"], "r": f["role"], "s": f["start"], "e": f["end"]} for f in folds],
                    ["f", "r", "s", "e"], ["fold", "rola", "start (UTC)", "koniec (wył.)"]))
    L.append("\n- Trening rozszerzany od 2025-03-22 10:48 do startu foldu; walidacja wewnętrzna = ostatnie 30 dni "
             "treningu. Oracle jest regenerowany na każdym dozwolonym prefiksie z własnym zamknięciem terminalnym: "
             "etykiety inner-train z horyzontu kończącego się na starcie inner-val, etykiety treningu końcowego i "
             "punktacji inner-val z horyzontu kończącego się na starcie foldu. Żadna ścieżka globalna nie jest cięta; "
             "`label_dependency_end` każdej etykiety ≤ start ocenianego okna, więc dodatkowy purge nie jest potrzebny.")
    L.append("- Cechy są causalne (tylko świece ≤ t i settlementy ≤ koniec minuty t; okno przerywa luka). Selekcja "
             "cech, liczba iteracji modelu i próg τ są dobierane wyłącznie na inner-train/inner-val danego foldu.")
    L.append("- Każde okno oceny to osobne konto 10 000 USDC (start FLAT, zamknięcie terminalne na końcu okna); "
             "foldy uśredniane w log(E/E0), nie sumowane jako jeden rachunek.")
    L.append(f"- Rejestr ({n_reg}): " + ", ".join(f"`{o['oracle_id']}`" for o in cfg["oracles"]) + ". Seed 37 "
             "(brak wcześniejszej konwencji), seed zadania z trwałego identyfikatora (oracle, fold). Krok 5 "
             "(tolerancje/near-optimal) nie był uruchamiany.\n")
    L.append("## 3. Wyniki walidacji (średnie z foldów V1–V4)\n")
    L.append("X — hindsight Oracle na oknie foldu (replay ekonomiczny); Y — causalny Student po własnym feature-fit; "
             "Y_BASE — Student na samym BASE z targetem tego samego Oracle'a. Wszystkie w log(E/E0) na koncie "
             "10 000 USDC; FLAT = 0 (zero kosztów).\n")
    L.append(_table(comp, ["oracle_id", "X", "Y", "Y_base", "Y_minus_base", "Y_std", "Y_positive_folds", "Y_trades",
                           "Y_mdd", "Y_fees", "Y_funding", "Y_turnover", "Y_exposure", "X_trades"],
                    ["oracle", "X hindsight", "Y Student", "Y BASE", "Y − BASE", "σ(Y) foldy", "foldy Y>0",
                     "transakcje Studenta", "MDD Studenta", "prowizje [USDC]", "funding [USDC]", "obrót ×E0",
                     "ekspozycja", "transakcje Oracle'a"]))
    L.append("\nCechy wybrane przez feature-fit (osobno dla każdego Oracle'a i foldu):\n")
    L.append(_table([{"o": r["oracle_id"], **{f: ", ".join(r["features"][f]) or "—" for f in r["features"]},
                      "pg": r["probe_gain"]} for r in comp],
                    ["o"] + [f["fold_id"] for f in folds if f["role"] == "validation"] + ["pg"],
                    ["oracle"] + [f["fold_id"] for f in folds if f["role"] == "validation"] + ["śr. zysk probe [nat]"]))
    if agg.get("probe_relation"):
        pr = agg["probe_relation"]
        L.append(f"\nRelacja taniego probe do jakości końcowej (Spearman po {pr['n']} parach oracle×fold): zysk probe vs "
                 f"zysk logloss pełnego LightGBM na inner-val: {_f(pr['spearman_probe_gain_vs_full_model_logloss_gain'])}; "
                 f"zysk probe vs przyrost Y (OOS, ekonomiczny): {_f(pr['spearman_probe_gain_vs_Y_minus_base'])}. "
                 "Score probe nie jest zyskiem strategii.\n")
    L.append("![XY](figures/oracle_population/01_population_xy.png)\n")
    L.append("![Foldy](figures/oracle_population/02_population_folds.png)\n")
    L.append("## 4. Pareto i kolano\n")
    if "selection" in agg:
        s = agg["selection"]
        L.append(f"Front (max X i max Y): {', '.join(s['front'])}. Reguła z configu: min-max na punktach frontu, "
                 f"odległość od odcinka łączącego skrajne punkty, próg 0,05. Wynik: **{s['status']}**"
                 + (f", kolano `{s['knee']}`" if s.get("knee") else "") + f"; wybór: `{s['selected']}` ({s['rule']}).\n")
        if s.get("distances"):
            L.append("Odległości punktów frontu: " + ", ".join(f"{k} {v:.3f}" for k, v in s["distances"].items()) + "\n")
        sens = agg.get("sensitivity", {})
        L.append(_table([{"v": k, "f": ", ".join(v["front"]), "k": v.get("knee") or "—", "s": v["status"]}
                         for k, v in sens.items()], ["v", "f", "k", "s"], ["wariant wrażliwości", "front", "kolano",
                                                                            "status"]))
        L.append("\nKolano nie gwarantuje dodatniej rentowności: porównaj Y z FLAT (0).\n")
    L.append("## 5. Test końcowy\n")
    if test and test.get("status") == "complete":
        T = test["student"]["Y"]
        L.append(f"Wybrany pipeline `{test['oracle_id']}` dopasowany zamrożoną procedurą na oknie przed testem "
                 f"(cechy: {', '.join(test['student']['features'])}; τ = {test['student']['tau']}; iteracje "
                 f"{test['student']['best_iter']}), uruchomiony raz na {folds[-1]['start'][:10]} – {folds[-1]['end'][:10]}.\n")
        rows_t = [{"p": f"Student {test['oracle_id']}", **T}, {"p": f"Student BASE {test['oracle_id']}",
                                                                **test["baseline"]["Y"]},
                  {"p": f"Oracle {test['oracle_id']} (hindsight)", **test["X_oracle"]}] + \
                 [{"p": k + " (ten sam kontrakt)", **v} for k, v in ctx.items()]
        L.append(_table(rows_t, ["p", "equity_final", "log_return", "net_return", "n_trades", "fees", "funding",
                                 "max_drawdown_close", "exposure_frac"],
                        ["ścieżka", "equity końcowe", "log(E/E0)", "stopa netto", "transakcje", "prowizje", "funding",
                         "max DD", "ekspozycja"]))
        L.append("")
    elif test:
        L.append(f"Status testu: `{test['status']}` — {test.get('error')}\n")
    else:
        L.append("Nie uruchomiono (brak zamrożonego wyboru).\n")
    L.append("## 6. Zasoby\n")
    per = [p for p in agg["per_fold"] if p.get("status") == "complete"]
    if per:
        secs = [p["task_seconds"] for p in per]
        rss = [p["peak_rss_mb"] for p in per if p.get("peak_rss_mb")]
        L.append(f"- Zadania walidacyjne: {len(per)}; czas zadania mediana {np.median(secs):.0f} s (min {min(secs):.0f}, "
                 f"max {max(secs):.0f}); szczyt pamięci procesu mediana {np.median(rss):.0f} MB (max {max(rss):.0f} MB)"
                 f"; równolegle {cfg['resources']['max_parallel_tasks']} procesów (spawn) × ≤3 wątki LightGBM.")
    L.append(f"- Wyniki na dysku (Parquet/JSON, poza git): {_dir_size_gb(out_root):.2f} GB w `{out_root}`; cache cech i "
             f"tablic rynku: {_dir_size_gb(oc.results_root() / 'cache'):.2f} GB.")
    L.append("- GPU nie używane: LightGBM CPU na ~1e5 wierszy × ≤14 cech trenuje się w sekundach; wariant GPU "
             "niezweryfikowany (brak pomiaru).\n")
    if comp:
        worse = [r["oracle_id"] for r in comp if r["Y_minus_base"] < 0]
        neg = [r["oracle_id"] for r in comp if r["Y"] < 0]
        taus = [t for r in comp for t in r["tau"].values()]
        L.append("## 7. Wnioski z danych\n")
        L.append(f"- Y < 0 (gorzej niż FLAT) dla {len(neg)} z {len(comp)} kandydatów; żaden Student nie ma dodatniego "
                 "wyniku na żadnym foldzie — dominują prowizje przy setkach–tysiącach transakcji miesięcznie. Kolano "
                 "wskazuje kompromis na froncie, nie rentowną strategię.")
        L.append(f"- Feature-fit pogorszył Y względem BASE u {len(worse)} z {len(comp)} kandydatów, mimo że poprawił "
                 "logloss: proxy (logloss) jest zgodne z pełnym modelem, ale nie z wynikiem ekonomicznym (§3).")
        L.append(f"- τ wybrane na inner-val: {sorted(set(taus))} — wartość na górnej granicy zamrożonej siatki we "
                 f"{sum(t == max(cfg['student']['tau_grid']) for t in taus)} z {len(taus)} zadań. Siatka ogranicza "
                 "regułę wykonania; nie została zmieniona po zobaczeniu wyników (rozszerzenie = nowy, osobno "
                 "zadeklarowany eksperyment).\n")
    L.append("## 8. Ograniczenia i pozostałe zadania\n")
    L.append("- Student to prosty, porównywalny LightGBM z regułą progową; brak histerezy i modeli sekwencyjnych "
             "(ESN, interwały) — świadomie poza pierwszym przebiegiem.")
    L.append("- Wyniki zależą od kontraktu (taker tier 0, wykonanie na open, brak płynności) i od 4 miesięcznych "
             "foldów walidacyjnych; mała liczba foldów ogranicza wnioski o stabilności.")
    L.append("- Krok 5 rodziny Oracle'ów (tolerancje wejścia/wyjścia, near-optimal) i kombinacje ograniczeń: nieuruchomione.")
    L.append(f"\nFigury: {', '.join(figs)}. Tabele: `reports/tables/oracle_population/`.")
    atomic_write_text("\n".join(L) + "\n", rep / "oracle_population_oos.md")
