"""Report of the window study: reports/rl_window_hpo_v1.md + small tables / charts in reports/rl_window_hpo_v1/.

    python -m trilevel_v1.rl.hpo report

Works on a partial study (missing stages are reported as not done)."""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np

from . import hpo_data as HD
from .hpo_run import REPORT, STUDY, _j, _jw

OUT_MD = Path("reports/rl_window_hpo_v1.md")
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]      # categorical slots 1-3 (validated reference palette)
FLAT_C = "#52514e"


def _f(x, n=4):
    return "–" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def _pct(x):
    return "–" if x is None else f"{100 * x:.2f}%"


def screening_rows() -> list[dict]:
    p = STUDY / "screening" / "ledger.json"
    led = _j(p)["trials"] if p.exists() else {}
    rows = []
    for name in sorted(led, key=lambda n: led[n]["number"]):
        r = led[name]
        rows.append({"trial": name, "origin": r["origin"], **r["params"], "feb": r["block_scores"]["feb"],
                     "apr": r["block_scores"]["apr"], "score": r["score"], "pnl_feb": r["block_pnl_usd"]["feb"],
                     "pnl_apr": r["block_pnl_usd"]["apr"]})
    # also startup trials finished by workers but not yet told to Optuna
    plan = _j(STUDY / "plan.json")
    for c in plan["startup"]:
        if c["name"] in led:
            continue
        sc = {}
        for b in ("feb", "apr"):
            rp = STUDY / "screening" / c["name"] / f"{b}_s37" / "run.json"
            if rp.exists():
                e = _j(rp)["evals"].get("196")
                if e:
                    sc[b] = e
        if len(sc) == 2:
            rows.append({"trial": c["name"], "origin": "startup", **{k: v for k, v in c.items() if k != "name"},
                         "feb": sc["feb"]["score"], "apr": sc["apr"]["score"],
                         "score": (sc["feb"]["score"] + sc["apr"]["score"]) / 2,
                         "pnl_feb": sc["feb"]["pnl_usd"], "pnl_apr": sc["apr"]["pnl_usd"]})
    return rows


def arch_window_table(rows: list[dict]) -> str:
    fams = ["mlp", "gru", "tcn", "transformer"]
    Ws = [1, 8, 16, 32, 64, 128]
    best = {}
    for r in rows:
        k = (r["family"], r["window"])
        if k not in best or r["score"] > best[k]["score"]:
            best[k] = r
    out = ["| architektura \\ W | " + " | ".join(str(w) for w in Ws) + " |", "|---|" + "---:|" * len(Ws)]
    for f in fams:
        cells = []
        for w in Ws:
            b = best.get((f, w))
            cells.append("–" if b is None else f"{b['score']:+.4f} ({b['trial']})")
        out.append(f"| {f} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def chart_holdout(res: dict, variant: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cur = np.load(STUDY / "holdout" / f"curves_{variant}.npz")
    segs = res["segments"]
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=130)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    names = res["policies"]
    offset = 0
    ticks = []
    for si, sg in enumerate(segs):
        n = len(cur[f"{names[0]}__{sg['name']}"])
        x = np.arange(offset, offset + n) / 1440.0
        for k, nm in enumerate(names):
            y = cur[f"{nm}__{sg['name']}"]
            if nm == "FLAT":
                ax.plot(x, y, color=FLAT_C, lw=1.5, ls="--", label=nm if si == 0 else None)
            else:
                ax.plot(x, y, color=SERIES[k % 3], lw=2, label=nm if si == 0 else None)
        ticks.append((offset / 1440.0, sg["start"][5:10]))
        if si:
            ax.axvline(offset / 1440.0, color="#d9d8d4", lw=1)
        offset += n
    for k, nm in enumerate(names):
        last = segs[-1]["name"]
        y = cur[f"{nm}__{last}"][-1]
        ax.annotate(nm, (offset / 1440.0, y), xytext=(4, 0), textcoords="offset points", fontsize=8,
                    color="#52514e", va="center")
    ax.set_xticks([t for t, _ in ticks], [lab for _, lab in ticks], fontsize=8, color="#52514e")
    ax.set_ylabel("kapitał netto [USDC] (każdy odcinek od 100)", fontsize=9, color="#52514e")
    ax.set_xlabel("dni oceny (odcinki holdoutu złożone obok siebie; pionowe linie = przerwy w danych)", fontsize=9,
                  color="#52514e")
    ax.grid(axis="y", color="#ecebe8", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper left")
    ax.set_title(f"Holdout: kapitał zamrożonych polityk i FLAT ({variant})", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def narrative(a, plan: dict) -> None:
    R = Path("reports")
    # data fix
    fr = _j(R / "rl_trades_dedup" / "fragments.json")
    cal = _j(R / "rl_trades_dedup" / "calibration.json")
    a("## 1. Naprawa deduplikacji transakcji\n")
    a("Starsze rekordy `node_trades` mają pusty `tid` (i numer bloku). `unique(tid)` zostawiało z całego zakresu jedną "
      "taką transakcję. Wspólne `rl.data.order_trades` (używane przez `data.load_trades` i "
      "`execmodel.load_trades_any`) zachowuje każdy rekord bez `tid` w kolejności pliku, deduplikuje tylko prawdziwe "
      "`tid` i zachowuje porządek (blok, seq, tid) + stabilne sortowanie po czasie. Test: "
      "`tests/test_rl_trades_dedup.py` (rekordy bez `tid` z tym samym czasem, powtórzony niepusty `tid`).\n")
    a("| fragment | transakcje przed | po | minuty bez transakcji przed | po | z 10 080 |")
    a("|---|---:|---:|---:|---:|---:|")
    for r in fr["rows"]:
        if not r["identical"]:
            a(f"| {r['fragment']} | {r['trades_before']:,} | {r['trades_after']:,} | {r['empty_minutes_before']:,} | "
              f"{r['empty_minutes_after']:,} | {r['minutes']:,} |")
    a(f"\nPozostałe {sum(r['identical'] for r in fr['rows'])} fragmentów: identyczne tablice transakcji przed i po. "
      f"Dni kalibracji i kontroli modelu wykonania ({len(cal['rows'])}): "
      f"{'identyczne wiersze i kolejność' if cal['all_identical'] else 'RÓŻNICE'} — poprawka nie zmieniła danych "
      "kalibracji (wszystkie te dni pochodzą z `node_fills` / `node_fills_by_block`, które mają `tid`). Trzy fragmenty "
      "przebudowano (`reports/rl_trades_dedup/rebuild.json`). Wcześniejsze badania RL trenowały na tych trzech "
      "tygodniach z pustym przepływem transakcji.\n")
    # trials + features
    t2 = _j(R / "rl_window_hpo_v1" / "trials_top2.json")
    fm = _j(R / "rl_window_hpo_v1" / "features_manifest.json")
    a("## 2. Triale, naprawa MC v2 i wspólny zestaw cech\n")
    a(f"Ranking Studenta (`Y` = log stosunku kapitału Studenta w lipcowym replayu po kosztach, ta sama podstawa dla "
      f"wszystkich triali) po odrzuceniu {len(t2['excluded_zero_oracle'])} triali z dokładnie zerowym zwrotem Oracle'a "
      f"({', '.join(t2['excluded_zero_oracle'])}):\n")
    a("| miejsce | trial | wynik Studenta Y | zwrot Oracle'a X |")
    a("|---:|---|---:|---:|")
    for t in t2["top"]:
        a(f"| {t['rank']} | {t['trial']} | {t['student_Y']:+.5f} | {t['oracle_july_X']:+.5f} |")
    a(f"\nUstalone przed budową cech ({t2['fixed_utc'][:19]} UTC, `reports/rl_window_hpo_v1/trials_top2.json`).\n")
    nb = sum(1 for p in fm["provenance"] if p["source"] == "BASE25")
    per = {}
    for c in fm["configurations"]:
        per.setdefault(c["trials"][0]["trial"], 0)
        per[c["trials"][0]["trial"]] += len(c["columns"])
    shared = sum(1 for c in fm["configurations"] if len(c["trials"]) > 1)
    dv = fm["data_version"]
    a(f"Tabela cech `rl-features-2.0`: {fm['rows']:,} minut × **{fm['n_columns']} kolumn** "
      f"({fm['range_utc'][0][:16]} → {fm['range_utc'][1][:16]}): BASE25 `{dv['base_schema']}` raz ({nb}), "
      + ", ".join(f"{k}: {v}" for k, v in per.items())
      + f". Konfiguracji wspólnych dla obu triali: {shared} (każdy generator ma w t221 i t68 inne parametry, więc "
      f"zachowano obie wersje). Naprawa `{dv['repair_version']}` (widok `{dv['repair_view_key']}`), flagi "
      f"`synthetic` w tabeli i diagnostyce ({fm['checks']['synthetic_rows']} minut), nigdy na wejściu polityki. "
      "Kontrole: prefiks developmentu BASE25 identyczny z zapisanym `base-2.2-mc`; każda kolumna generatora na "
      "pełnym zakresie ma prefiks identyczny z przebiegiem tylko na developmencie; ten sam potok odtwarza bitowo "
      "wszystkie 33 kolumny v1 obu Studentów. Manifest z kolejnością i pochodzeniem każdej kolumny: "
      "`reports/rl_window_hpo_v1/features_manifest.json`. Standaryzacja: osobny skaler na danych treningowych każdego "
      "bloku, w treningu końcowym na całym okresie przed holdoutem (`data/rl/runs/window_hpo_v1/scalers/`).\n")
    # observation / replay
    a("## 3. Obserwacja i ciągły replay\n")
    a("- Wejście polityki: okno `W` kolejnych minut gotowych cech (wiersze r−W+1…r tabeli, r = ostatni wiersz dostępny "
      "w chwili obserwacji, decyzja − 200 ms) + 24 pola własnego konta, pozycji i SL/TP. `episode_progress` usunięte. "
      "Okno budowane po indeksie na GPU z jednej kopii tabeli; rollout zapisuje tylko r. Okno sięga przed start "
      "epizodu i przed początek fragmentu.\n"
      "- Testy (`tests/test_rl_window_hpo.py`): kolejne minuty od najstarszej do najnowszej; ta sama chwila w "
      "fragmencie tygodniowym i w fragmencie ciągłej oceny daje identyczne okno i konto; wejście i wszystkie maski "
      "identyczne w wariantach wykonania central / adverse / simple; pozycja otwarta przed północą (granica pliku "
      "dziennego i godzinowego `l2Book`) zamyka się przez SL/TP po niej na jednym rachunku.\n"
      "- Ocena: jeden rachunek od 100 USDC na wspólny odcinek bloku, kapitał, pozycja, dźwignia i SL/TP "
      "przechodzą przez granice godzin, dni i plików; koniec odcinka = wycena mtm_v2. Zlecenie, którego dane nie "
      "pozwalają wykonać, nie jest wykonane i jest liczone (`data_limit_continue`), rachunek trwa. Trening: epizody "
      "1 h (bieżąca konfiguracja, wspólna dla wszystkich triali).\n")
    a("Wspólne odcinki (z samego pokrycia mark/oracle, przed oceną polityk; reguła: doba z luką mark > 1 h lub "
      "bez mark na brzegu doby jest wyłączona):\n")
    for b, segs in plan["segments"].items():
        a(f"- {b}: " + ", ".join(f"{s['start'][:10]} → {s['end'][:10]}" for s in segs)
          + f" ({sum(s['days'] for s in segs):.0f} dni); wyłączone: {plan['excluded_days'][b]['all'] or 'brak'}")
    a(f"- holdout: " + ", ".join(f"{s['start'][:10]} → {s['end'][:10]}" for s in plan["segments_holdout"])
      + f" ({sum(s['days'] for s in plan['segments_holdout']):.0f} z 94 dni; pliki `asset_ctxs` od połowy "
      "września są w archiwum obcięte, więc mark brakuje przez większość doby)")
    a("\nLuki S3 `l2Book` (np. 16–17 lipca 2026) nie dzielą odcinków: model wykonania wycenia wtedy z ostatniej "
      "transakcji (migawka starsza niż 1 s), a reszta poza najlepszym poziomem jest anulowana jako brak danych o "
      "głębokości. Odcinek zaczynający się w luce dostaje jako stan początkowy arkusza ostatnią wcześniejszą migawkę.\n")
    # dense mark
    v = _j(R / "rl_window_hpo_v1" / "densemark" / "verify.json")["days"]
    c = _j(R / "rl_window_hpo_v1" / "densemark" / "compare.json")
    a("## 4. SL/TP na gęstszym mark (Tardis `derivative_ticker`)\n")
    a(f"Pobrano 19 bezpłatnych dni (1. dzień miesiąca 2025-05 … 2026-11; dni holdoutu tylko do testu końcowego). "
      f"Weryfikacja na {len(v)} dniach developmentu: `timestamp` = `local_timestamp` (czas odbioru, wiadomość "
      f"activeAssetCtx nie ma czasu giełdy), mediana odstępu wierszy "
      f"{np.median([d['gap_s']['median'] for d in v]):.2f} s, mark zmienia się średnio co "
      f"{np.median([d['mark_change_interval_s']['median'] for d in v]):.1f} s (mediana), "
      f"{min(d['mark_valid_share'] for d in v) * 100:.0f}% poprawnych wartości, maks. luka "
      f"{max(d['gap_s']['max'] for d in v):.0f} s. Minutowy mark archiwum równa się pierwszej wartości Tardis po "
      f"hh:mm:00 w {np.median([d['archive_vs_first_tardis_at_or_after']['share_equal'] for d in v]) * 100:.0f}% minut "
      f"(ostatniej przed: {np.median([d['archive_vs_last_tardis_at_or_before']['share_equal'] for d in v]) * 100:.0f}%), "
      "czyli migawka archiwum jest robiona chwilę po pełnej minucie.\n")
    g = c["all_days"]
    a(f"Porównanie ({g['episodes']:,} epizodów: starty co 30 min, 6 h, long i short, 5 × 5 progów SL/TP, dźwignia 5, "
      "100% siły nabywczej; te same pozycje, progi, arkusz, transakcje i model wykonania; różni się tylko seria mark — "
      "gęsta Tardis vs ta sama seria odczytana raz na minutę):\n")
    a("| wyjście | gęsty: wyjścia | minutowy ta sama noga | pominięte | druga noga | opóźnienie mediana / średnia [s] | "
      "cena wyjścia minutowy − gęsty [bp, na korzyść pozycji] | Δ PnL / epizod [USD] |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|")
    for k, x in g["groups"].items():
        a(f"| {k} | {x['dense_exits']} | {x['minute_same_leg']} | {x['minute_missed']} | {x['minute_other_leg']} | "
          f"{x['delay_s']['median']:.0f} / {x['delay_s']['mean']:.0f} | {x['exit_px_diff_bp']['mean']:+.2f} | "
          f"{x['pnl_diff_usd_per_episode']['mean']:+.4f} |")
    a(f"\nŁącznie Δ PnL (minutowy − gęsty) {g['pnl_diff_usd_per_episode_all']['mean']:+.4f} USD na epizod; udział "
      f"epizodów z wyjściem {g['dense_exit_share'] * 100:.1f}% vs {g['minute_exit_share'] * 100:.1f}%. Siatka jest "
      "symetryczna (long z SL=a, TP=b ↔ short z SL=b, TP=a), stąd lustrzane wiersze. Mark archiwum vs Tardis co "
      f"minutę: ten sam rodzaj wyjścia w {g['archive_vs_tardis_minute']['same_exit_kind_share'] * 100:.1f}% epizodów. "
      "Pełna historia ma tylko minutowy mark, więc HPO liczono na nim; finalistów porównano też na dniach z gęstym "
      "mark, a w holdoucie wariant `dense_mixed` podstawia gęsty mark w dostępnych dniach.\n")
    b = _j(R / "rl_window_hpo_v1" / "bench.json")
    a("## 5. Przepustowość i VRAM przed startem (W = 128, najcięższe ustawienia)\n")
    a("| rodzina | W | wariant | decyzje/s | VRAM maks. [GB] |")
    a("|---|---:|---|---:|---:|")
    for r in b["rows"]:
        a(f"| {r['family']} | {r['W']} | {r['precision']} {r.get('variant', '')} | {r['steps_per_s']:,} | "
          f"{_f(r.get('cuda_max_alloc_gb'), 2)} |")
    a("\n" + " ".join(b["notes"]) + "\n")


def main() -> None:
    cfg = HD.load_cfg()
    REPORT.mkdir(parents=True, exist_ok=True)
    plan = _j(STUDY / "plan.json")
    L = []
    a = L.append
    rows = screening_rows()
    _jw({"rows": rows}, REPORT / "screening.json")
    a("# RL BTC-PERP: okno historii × architektura × PPO na ciągłym replayu (rl_window_hpo_v1)\n")
    a(f"Plan zamrożony {plan['frozen_utc']} (commit `{plan['git_head'][:7]}`), config `{plan['config']}` "
      f"(sha256 `{plan['config_sha256'][:12]}…`). Duże pliki: `data/rl/runs/window_hpo_v1/` worktree.\n")
    narrative(a, plan)
    # ---- screening
    a("## Przesiew (32 konfiguracje, seed 37, 12 M decyzji na blok, luty + kwiecień 2026)\n")
    a(f"Ukończone: {len(rows)} / 32. Wynik = średnie dzienne tempo wzrostu kapitału ln(E/100)/dni, FLAT = 0, "
      f"wyczerpanie kapitału = ln(1/100)/dni bloku.\n")
    a("Najlepszy wynik w komórce architektura × okno (trial w nawiasie):\n")
    a(arch_window_table(rows) + "\n")
    a("| trial | źródło | rodzina | W | szer. | lr | γ | entropia | luty | kwiecień | wynik | PnL luty | PnL kwiecień |")
    a("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(rows, key=lambda r: -r["score"]):
        a(f"| {r['trial']} | {r['origin']} | {r['family']} | {r['window']} | {r['width']} | {r['lr']:.2e} | "
          f"{r['gamma']} | {r['entropy_coeff']} | {r['feb']:+.4f} | {r['apr']:+.4f} | {r['score']:+.4f} | "
          f"{r['pnl_feb']:+.2f} | {r['pnl_apr']:+.2f} |")
    a("")
    # ---- runoff
    sp = STUDY / "runoff" / "selection.json"
    if sp.exists():
        from .hpo_run import runoff_table
        tab = runoff_table(cfg)
        _jw(tab, REPORT / "runoff.json")
        a("## Dogrywka (8 konfiguracji × luty / kwiecień / lipiec × seedy 37–39, do 24 M)\n")
        for s in _j(sp)["selected"]:
            a(f"- {s['name']} ({s['params']['family']} W{s['params']['window']}): {s['why']}, przesiew {s['score']:+.4f}")
        a("\n| trial | budżet (mln decyzji) | średni wynik (9) | n |")
        a("|---|---:|---:|---:|")
        for c in tab["candidates"]:
            a(f"| {c['trial']} | {c['iterations'] * 61440 / 1e6:.1f} | {_f(c['mean_score'])} | {c['n']} |")
        if tab["winner"]:
            w = tab["winner"]
            a(f"\n**Zwycięzca:** {w['trial']} przy {w['iterations'] * 61440 / 1e6:.1f} M decyzji, średnio "
              f"{w['mean_score']:+.5f} na dobę.\n")
        a("Wyniki per blok i seed (najlepszy budżet każdej konfiguracji) w `reports/rl_window_hpo_v1/runoff.json`.\n")
    dp = STUDY / "runoff" / "dense_days.json"
    if dp.exists():
        d = _j(dp)["rows"]
        _jw({"rows": d}, REPORT / "dense_days.json")
        a("### Finaliści na dniach z gęstym mark (1. dzień bloku, rachunek dzienny od 100 USDC)\n")
        a("| trial | mark archiwum (min) | Tardis co minutę | Tardis gęsty |")
        a("|---|---:|---:|---:|")
        by = {}
        for r in d:
            by.setdefault(r["trial"], {}).setdefault(r["variant"], []).append(r["log_growth"])
        for t, v in by.items():
            a(f"| {t} | " + " | ".join(_f(float(np.mean(v.get(x, [np.nan]))), 5) for x in ("archive", "minute", "dense")) + " |")
        a("")
    # ---- holdout
    hp = STUDY / "holdout" / "results.json"
    if hp.exists():
        res = _j(hp)
        ch = _j(STUDY / "final" / "frozen_choice.json")
        a("## Trening końcowy i holdout\n")
        a(f"Zamrożone: {ch['trial']} {json.dumps(ch['params'])}, {ch['decisions'] / 1e6:.1f} M decyzji, seedy 37–39, "
          f"trening od zera na całym okresie przed 2026-08-01.\n")
        a(f"Odcinki holdoutu (wspólne dla wszystkich polityk, z pokrycia mark): "
          + ", ".join(f"{s['start'][:10]}→{s['end'][:10]}" for s in res["segments"])
          + f" ({sum(s['days'] for s in res['segments']):.0f} dni).\n")
        for variant, v in res["variants"].items():
            a(f"### Wariant `{variant}`\n")
            a("| polityka | wynik / doba | PnL USDC | maks. obsunięcie | obrót USD | opłaty | likwidacje | SL | TP | "
              "niewykonania (dane) | DEPTH_NO_DATA |")
            a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for n, x in v.items():
                sg = x["segments"]
                a(f"| {n} | {x['score']:+.5f} | {x['pnl_usd']:+.2f} | {_pct(max(s['max_drawdown'] for s in sg))} | "
                  f"{sum(s['turnover_usd'] for s in sg):,.0f} | {sum(s['fees_usd'] for s in sg):.2f} | "
                  f"{sum(s['liquidations'] for s in sg)} | {sum(s['sl_exits'] for s in sg)} | "
                  f"{sum(s['tp_exits'] for s in sg)} | {sum(s['data_limited_steps'] for s in sg)} | "
                  f"{sum(s['depth_no_data_orders'] for s in sg)} |")
            rl = [v[n]["score"] for n in v if n != "FLAT"]
            a(f"\nŚrednia trzech polityk: {np.mean(rl):+.5f} / doba (FLAT 0).\n")
            png = REPORT / f"holdout_equity_{variant}.png"
            chart_holdout(res, variant, png)
            a(f"![holdout {variant}](rl_window_hpo_v1/{png.name})\n")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(OUT_MD)
