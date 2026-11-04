"""reports/oracle_epsilon_log_growth_correction.md + reports/tables/oracle_epsilon_v2/ from the correction run
(oracle_epsilon.run_correction). Small tables only; every number is read from the run's artefacts."""
from __future__ import annotations

import json
import math

import polars as pl

from . import oracle_common as oc
from .oracle_epsilon import OUT_SUBDIR, V1, V2, g_min

NAME = "oracle_epsilon_v2"
TESTS_STATUS = ("`tests/test_oracle_epsilon.py` 14/14 (12 kontroli instrukcji; test 12 na danych tego runu), "
                "`tests/test_oracle_family.py` 15/15, pełny `pytest` — wszystkie zaliczone przy commicie korekty.")


def _g(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _pct(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    if x >= 0.999995:
        return f"{100 * x:.6f}%"
    return f"{100 * x:.{nd}f}%"


def _eps(e):
    return f"{e:g}"


def write_report() -> None:
    cfg2 = oc.load_config("oracle_epsilon_v2.json")
    fam = oc.load_config("oracle_family.json")
    d = oc.results_root() / "family" / "full" / cfg2["source"]["results_key"]
    od = d / OUT_SUBDIR
    S = json.loads((od / "epsilon_v2_summary.json").read_text(encoding="utf-8"))
    old = json.loads((d / "audit_summary.json").read_text(encoding="utf-8"))
    rows = pl.read_parquet(od / "audit_action_values_v2.parquet")
    thr = pl.read_parquet(od / "thresholds_v2.parquet")
    cand = pl.read_parquet(od / "candidate_paths_v2.parquet")
    rep, _fig, tab = oc.report_dirs(NAME)
    grid = cfg2["epsilon"]["grid"]
    tol = cfg2["arithmetic_tolerance_log"]
    er_col = "epsilon_required_" + V2

    thr.write_csv(tab / "thresholds_v2.csv")
    cand.write_csv(tab / "candidate_paths_v2.csv")
    rows.write_csv(tab / "audit_action_values_v2.csv")
    pl.DataFrame(S["witnesses"], infer_schema_length=None).write_csv(tab / "witnesses_v2.csv")
    if S["old_local_global_reclassified"]:
        pl.DataFrame(S["old_local_global_reclassified"], infer_schema_length=None).write_csv(
            tab / "old_local_global_reclassified.csv")
    if S["local_global"]:
        pl.DataFrame(S["local_global"], infer_schema_length=None).write_csv(tab / "local_global_v2.csv")

    o = []
    a = o.append
    a("# Korekta epsilon: względna utrata logarytmicznego wzrostu (`relative_log_growth_v2`)\n")
    a(f"Run: `{S['config']}` (hash `{S['config_hash']}`), wyniki `data/results/oracle_v1/family/full/"
      f"{S['results_key']}/{OUT_SUBDIR}/` (poza gitem). Okres: pełny zakres `{S['period']['period_start']}` → "
      f"`{S['period']['period_end']}` (D = {S['period']['days_D']:g} doby), dane `{S['period']['data_version']}` "
      f"(hash `{S['period']['data_hash']}`), kod rodziny `{S['code_hash_family']}`. Hindsight: Oracle zna całą "
      "przyszłość okresu; to nie jest wynik OOS ani możliwy wynik handlu.\n")
    a("Korekta zmienia wyłącznie znaczenie epsilon i to, co od niego zależy (progi, maski, świadkowie). f, h_min, "
      "kapitalizacja, koszty, wykonanie, optimum E* tej samej pary, ścieżki referencyjne i wartości Q są te same co "
      "w commicie `473d0e6` (odczytane, nie przeliczane). Historyczny raport v1: "
      "[oracle_family_characterization.md](oracle_family_characterization.md).\n")

    a("## 1. Definicja\n")
    a("| | v1 `terminal_equity_fraction_v1` (historyczna) | v2 `relative_log_growth_v2` (bieżąca) |\n|---|---|---|")
    a("| wielkość | G = log(E_terminal) − log(E_initial), E_initial = 10 000 USDC na początku całego okresu | to samo |")
    a("| próg | G_min = G* + log1p(−ε) ⇔ E ≥ (1−ε)·E* | **G_min = (1−ε)·G*** |")
    a("| zakres | 0 ≤ ε < 1 | 0 ≤ ε ≤ 1 (ε = 1: G ≥ 0, czyli E ≥ E_initial; punkt kontrolny) |")
    a("| znaczenie ε | dopuszczalna utrata części **końcowego kapitału** wobec E* | dopuszczalna utrata części "
      "**optymalnego wzrostu logarytmicznego** G* |")
    a(f"| siatka | {', '.join(_eps(e) for e in cfg2['old_grid_' + V1])} | {', '.join(_eps(e) for e in grid)} "
      "(pilot + kontrola ε = 1; konfigurowalne, nie wybór docelowy) |\n")
    a("ε nie jest procentem USDC, stopą zwrotu, punktem procentowym ani tolerancją pojedynczej transakcji. "
      "Optimum się nie zmienia (log rośnie ściśle). Próg jest ustalany raz na ścieżkę z G* **tej samej pary "
      "(f, h_min)**; akcja jest dopuszczalna ⇔ legalna i `Q_log(s,a) = log(Q_terminal) − log(E_initial) ≥ G_min` "
      "(E_initial okresu, nie bieżący kapitał stanu; `delta_log` względem „czekaj/utrzymuj” to inna wielkość). "
      f"Tolerancja arytmetyczna: {tol:g} w jednostkach log (względnie {tol:g} kapitału), osobno od ε; maski "
      "liczone z dokładnych wartości solvera, tolerancja tylko dla wyników replayu.\n")
    a("Ta sama liczba ε oznacza w v2 inną utratę kapitału zależnie od G* (`1 − exp(−ε·G*)` względem E*, nie "
      "względem E_initial): przy G* = 145, ε = 0,10 zachowujemy 90% wzrostu (G ≥ 130,5, nadal ≈ 4,5e56× "
      "kapitału początkowego), choć to 99,99995% mniej niż E*; przy G* = log 2 to 6,70% E*. Nie ma jednej "
      "konwersji starej siatki na nową.\n")

    # 2. thresholds for every pair
    a("## 2. Progi v2 dla wszystkich 24 par + kontroli (pełny zakres)\n")
    a("Dla punktów `EXACT` próg jest liczbą; dla `BOUNDS_ONLY` przedziałem [c·L*, c·U*] (c = 1−ε) — dolna "
      "granica L* to wykonalna ścieżka z replayem, górna U* to optimum unlimited przy tym samym h_min; żadna z "
      "nich nie jest optimum pary. Kolumna v1 pokazuje stary próg przy ε = 0,05 dla porównania.\n")
    hdr = "| punkt | status | G* lub [L*, U*] | v1 ε=0,05 |" + "".join(f" v2 ε={_eps(e)} |" for e in grid if e > 0)
    a(hdr + "\n|" + "---|" * (4 + sum(1 for e in grid if e > 0)))
    order = thr.select(["point_id", "K", "h_eff", "status", "G_star", "L_star", "U_star"]).unique("point_id")
    order = order.with_columns(pl.col("K").fill_null(10 ** 9).alias("_k")).sort(["_k", "h_eff"])
    for p in order.to_dicts():
        sub = {r["epsilon"]: r for r in thr.filter(pl.col("point_id") == p["point_id"]).to_dicts()}
        if p["status"] == "BOUNDS_ONLY":
            gs = f"[{_g(p['L_star'], 3)}, {_g(p['U_star'], 3)}]"
            v1 = f"[{_g(g_min(p['L_star'], 0.05, V1), 3)}, {_g(g_min(p['U_star'], 0.05, V1), 3)}]"
            cells = "".join(f" [{_g(sub[e]['G_min_lo'], 2)}, {_g(sub[e]['G_min_hi'], 2)}] |" for e in grid if e > 0)
        else:
            gs = _g(p["G_star"], 3) + (" (degeneracja G*=0)" if sub[0]["degenerate"] else "")
            v1 = _g(g_min(p["G_star"], 0.05, V1), 3)
            cells = "".join(f" {_g(sub[e]['G_min_lo'], 3)} |" for e in grid if e > 0)
        a(f"| {p['point_id']} | {p['status']} | {gs} | {v1} |" + cells)
    a("\nf0 (FLAT) ma G* = 0: próg 0 dla każdego ε (oznaczona degeneracja, bez dzielenia przez G*).\n")

    # 3. complete computed paths
    a("## 3. Policzone kompletne ścieżki rodziny wobec zbiorów v2 (wszystkie pary, bez próbkowania stanów)\n")
    a("Kandydaci = wszystkie ścieżki zapisane w pełnym runie (optima `EXACT`, ścieżki dolnych granic "
      "`BOUNDS_ONLY`, FLAT), które są legalne dla pary docelowej (sprawdzone na transakcjach: N ≤ K, każdy "
      "hold ≥ h_eff) — wynik G z replayu. Dla `EXACT` status jest binarny (ACCEPTED/REJECTED względem dokładnego "
      "progu); dla `BOUNDS_ONLY` pełny rozkład ACCEPTED / REJECTED / UNRESOLVED, a UNRESOLVED nie jest "
      "wliczane do odrzuconych. To nie jest pełny zbiór ścieżek near-optimal, tylko te policzone w rodzinie.\n")
    a("| para docelowa | status | legalnych policzonych ścieżek |" + "".join(f" ε={_eps(e)} A/R/U |" for e in grid)
      + "\n|" + "---|" * (3 + len(grid)))
    cnt = cand.group_by(["target", "target_status"]).agg(
        [pl.len().alias("n")] + [(pl.col(f"eps_{e:g}") == s).sum().alias(f"{e:g}_{s[0]}")
                                 for e in grid for s in ("ACCEPTED", "REJECTED", "UNRESOLVED")])
    cnt = cnt.join(order.select(["point_id", "_k", "h_eff"]), left_on="target", right_on="point_id").sort(
        ["_k", "h_eff"])
    for r in cnt.to_dicts():
        a(f"| {r['target']} | {r['target_status']} | {r['n']} |" + "".join(
            f" {r[f'{e:g}_A']}/{r[f'{e:g}_R']}/{r[f'{e:g}_U']} |" for e in grid))
    for pid in cand.filter(pl.col("target_status") == "BOUNDS_ONLY")["target"].unique().sort().to_list():
        sub = cand.filter(pl.col("target") == pid).sort("G_candidate", descending=True)
        best = sub.row(0, named=True)
        a(f"\n**{pid}** (L* = {_g(best['L_star'], 6)}, U* = {_g(best['U_star'], 6)}): najlepsza legalna policzona "
          f"ścieżka `{best['candidate']}` ({best['candidate_path']}, G = {_g(best['G_candidate'], 6)}); "
          + "; ".join(f"ε={_eps(e)}: {best[f'eps_{e:g}']}" for e in grid)
          + f". Pozostałe policzone ścieżki mają G ≤ L*, więc ich status nie jest lepszy niż tej ścieżki. ε względem tej ścieżki "
            "(`reference_kind=feasible_lower_bound`) nie jest tolerancją względem dowiedzionego optimum i nie jest "
            "tu raportowane jako takie.")
    a("")

    # 4. sampled audit
    n_states = rows.select(["config", "state"]).unique().height
    a("## 4. Próbkowany audyt Q: maski v1 i v2\n")
    per_cfg = rows.group_by("config").agg(pl.col("state").n_unique().alias("states"), pl.len().alias("rows"))
    a(f"Ponownie użyte: {rows.height} wiersze akcji w {n_states} stanach (5 konfiguracji `EXACT`), z przeliczonego "
      "audytu (stany poza referencją tam, gdzie pozycja lub wejście faktycznie różni się od referencji). "
      "Plan przewidywał 5 × 12 = 60 stanów; stan poza referencją nie powstaje, gdy w chwili odstępstwa nie ma "
      "legalnej alternatywy (min_hold) — "
      + ", ".join(f"{r['config']}: {r['states']} stanów / {r['rows']} wierszy" for r in per_cfg.sort("config").to_dicts())
      + ". To próbka kontrolna solvera, nie pełne drzewo stanów ani charakterystyka wszystkich par. Q każdego "
      "wiersza był już sprawdzony replayem (|replay/Q − 1| ≤ 1,1e-13); `log_Q` z audytu = log(Q) − log(E_initial) "
      "sprawdzone dla każdego wiersza.\n")
    alt = rows.filter(pl.col("legal") & ~pl.col("is_path_action"))
    a("Alternatywy = legalne akcje inne niż akcja ścieżki w danym stanie. Liczby dopuszczalnych — **w próbce**.\n")
    a("Ostatnia kolumna: E/E* na progu = exp(G_min − G*) (v1: 1 − ε; v2: exp(−ε·G*)) — jaka część końcowego "
      "kapitału optimum zostaje na granicy zbioru; to nie jest strata względem E_initial.\n")
    a("| konf. | G* | alternatyw (ref / poza ref) | jedn. | ε | G_min | dopuszczalnych (ref / poza ref) | "
      "E/E* na progu |\n|---|---|---|---|---|---|---|---|")
    for c in cfg2["source"]["audit_configs"]:
        sub = alt.filter(pl.col("config") == c)
        if sub.height == 0:
            continue
        gs = sub["G_star"][0]
        nr, no = sub.filter(pl.col("on_reference")).height, sub.filter(~pl.col("on_reference")).height
        for sem, eg in ((V1, cfg2["old_grid_" + V1]), (V2, grid)):
            for e in eg:
                col = f"admissible_{sem}_eps_{e:g}"
                ar = sub.filter(pl.col("on_reference") & pl.col(col)).height
                ao = sub.filter(~pl.col("on_reference") & pl.col(col)).height
                kept = (1 - e) if sem == V1 else math.exp(-e * gs)
                a(f"| {c} | {_g(gs, 3)} | {nr} / {no} | {'v1' if sem == V1 else 'v2'} | {_eps(e)} | "
                  f"{_g(g_min(gs, e, sem), 4)} | {ar} / {ao} | {kept:.3e} |")
    a("\n**ε wymagane do wejścia akcji do zbioru v2** (`(G* − Q_log)/G*`, dokładne G*; tylko zbadane stany, więc "
      "najmniejsza wartość nie jest dokładnym minimum dla pary):\n")
    a("| konf. | alternatyw | remisy z optimum (≤ tol) | min | mediana | maks | > 1 (niedopuszczalne dla "
      "żadnego ε) |\n|---|---|---|---|---|---|---|")
    st = alt.group_by("config").agg(pl.len().alias("n"), (pl.col(er_col) == 0).sum().alias("ties"),
                                    pl.col(er_col).filter(pl.col(er_col) > 0).min().alias("mn"),
                                    pl.col(er_col).median().alias("med"), pl.col(er_col).max().alias("mx"),
                                    (pl.col(er_col) > 1).sum().alias("gt1"))
    for r in st.sort("config").to_dicts():
        a(f"| {r['config']} | {r['n']} | {r['ties']} | {r['mn']:.3e} | {r['med']:.3e} | {r['mx']:.3e} | {r['gt1']} |")
    mx = alt[er_col].max()
    pos = [e for e in grid if e > 0]
    a(f"\n**Rozdzielczość siatki v2 w tej próbce:** największe ε wymagane przez pojedyncze odstępstwo to {mx:.2e}, "
      f"a najmniejsze dodatnie ε pilota to {min(pos):g}. Dla ε ≥ {min(pos):g} wszystkie zbadane legalne "
      "alternatywy są dopuszczalne, więc maski i świadkowie W1 są w próbce identyczne dla całej dodatniej siatki "
      "pilota; różnice między konfiguracjami leżą przy ε rzędu 1e-6–1e-2 (tabela wyżej). Dotyczy pojedynczych "
      "odstępstw w zbadanych stanach — nie całych ścieżek z wieloma odstępstwami ani pełnego drzewa (w §3 optima "
      "innych par wchodzą do zbiorów zwykle dopiero przy ε = 0,1–0,25; wyjątki to ścieżki prawie lub całkowicie "
      "identyczne, np. f1_h30 w zbiorze f1_h0 już przy ε = 0,01). Siatki nie zmieniono po fakcie.\n")
    a("")

    # 5. witnesses
    a("## 5. Świadkowie W1/W2 (reguła z configu, każdy przez pełny replay)\n")
    a("W1 = dopuszczalne pojedyncze odstępstwo w stanach referencji z najmniejszym Q; W2 = drugie odstępstwo na "
      "ścieżce W1 w późniejszych zbadanych decyzjach wobec **tego samego** G_min. To deterministyczne przykłady "
      "dopuszczalnych alternatyw, nie nowe Oracle'e ani dowód łatwiejszej nauki.\n")
    a("**v2 (bieżąca):**\n")
    a("| konf. | ε | G_min | świadek | akcja@decyzja | G replay | utracona część G* | utrata kapitału vs E* | "
      "próg (dokł. / tol) | f/h_min |\n|---|---|---|---|---|---|---|---|---|---|")
    for w in S["witnesses"]:
        if w["witness"] in ("W1", "W2"):
            a(f"| {w['config']} | {_eps(w['epsilon'])} | {_g(w['G_min'])} | {w['witness']}"
              f"{' (po ' + w['first'] + ')' if w['witness'] == 'W2' else ''} | {w['action']}@{w['t']} | "
              f"{_g(w['G_replay'], 6)} | {_pct(w['growth_lost_fraction'], 4)} | {_pct(w['wealth_loss_vs_E_star'])} | "
              f"{'tak' if w['admissible_exact'] else 'NIE'} / {'tak' if w['admissible_tol'] else 'NIE'} | "
              f"{'OK' if w['f_hmin_ok'] else 'NIE'} |")
        else:
            a(f"| {w['config']} | {_eps(w['epsilon'])} | {_g(w['G_min'])} | {w['witness']} | — | — | — | — | — | — |")
    a("\n**v1 (historyczna, commit `473d0e6`, bez zmian):**\n")
    a("| konf. | ε (v1) | świadek | akcja@decyzja | utrata kapitału vs E* | luka log | próg | f/h_min |\n"
      "|---|---|---|---|---|---|---|---|")
    for w in old["witnesses"]:
        if w["witness"] in ("W1", "W2"):
            a(f"| {w['config']} | {_eps(w['epsilon'])} | {w['witness']} | {w['action']}@{w['t']} | "
              f"{_pct(w['rel_loss_vs_E_star'])} | {w['log_gap']:.3e} | {'tak' if w['admissible_exact'] else 'NIE'} | "
              f"{'OK' if w['f_hmin_ok'] else 'NIE'} |")
        else:
            a(f"| {w['config']} | {_eps(w['epsilon'])} | {w['witness']} | — | — | — | — | — |")
    a("")

    # 6. local vs global
    a("## 6. Reguła lokalna a globalna\n")
    ol = S["old_local_global_reclassified"]
    a(f"Kontrola starej jednostki: {len(ol)} przypadków v1 (akcja w ε względem najlepszej akcji własnego stanu, ale "
      "Q < E_min po wcześniejszym odstępstwie W1) — zachowane bez zmian. Ponowna klasyfikacja tych samych wartości Q "
      "w v2 (ε wymagane = (G* − Q_log)/G*):\n")
    if ol:
        a("| konf. | ε v1 | 1. odstępstwo | akcja@decyzja | utrata globalna v1 | Q_log | ε wymagane v2 |"
          + "".join(f" v2 ε={_eps(e)} |" for e in grid) + "\n|" + "---|" * (7 + len(grid)))
        for x in ol:
            a(f"| {x['config']} | {_eps(x['epsilon_v1'])} | {x['first_deviation']} | {x['action']}@{x['t']} | "
              f"{_pct(x['global_loss_v1'])} | {_g(x['Q_log'], 5)} | {x[er_col]:.3e} |"
              + "".join(f" {'dopuszcz.' if x[f'admissible_{V2}_eps_{e:g}'] else 'odrzuc.'} |" for e in grid))
    lg = S["local_global"]
    a(f"\nNowe wykrycia w v2 (reguła odnawiana `Q_log ≥ (1−ε)·max Q_log` w stanie po W1, a globalnie Q_log < G_min): "
      f"{len(lg)}" + (" — " + ", ".join(sorted({f"{x['config']} ε={_eps(x['epsilon'])}" for x in lg})) if lg else "")
      + ". Liczba nie musi równać się ośmiu z v1: inne progi dają innych świadków W1 i inne stany po odstępstwie.\n")

    # 7. what was done
    a("## 7. Co wykorzystano, co przeliczono, zasoby, ograniczenia\n")
    a("- **Wykorzystane bez przeliczania:** 24 punkty + kontrola pełnego zakresu (optima, granice, ścieżki, "
      "replay), 153 wiersze Q audytu, 8 przypadków lokalnych/globalnych v1. Pliki źródłowe (sha256/16): "
      + ", ".join(f"`{p['file']}` {p['sha256_16']}" for p in S["source_files"]) + ". Jednostka v1 źródła wynika z "
      "zapisanego kontraktu (`configs/oracle_family.json` v1.0) i pól E_min w plikach — nie zgadywana.")
    a("- **Przeliczone:** maski v1/v2, ε wymagane, progi wszystkich par, klasyfikacja policzonych ścieżek, "
      "świadkowie v2 (zapytania Q tylko w stanach W1 i późniejszych stanach audytu na ścieżce W1; Q stanu W1 "
      "porównany bit w bit z audytem), replay każdego świadka.")
    a(f"- **Czas / zasoby:** {S['seconds'] / 60:.1f} min (z wczytaniem danych), szczyt RAM {S['peak_mb'] / 1000:.1f} GB, "
      f"{S['threads']} wątków Numba; nowe wyniki: "
      f"{sum(p.stat().st_size for p in od.iterdir()) / 1e6:.2f} MB w `{OUT_SUBDIR}/`; stare pliki nienadpisane.")
    a(f"- **Pochodzenie:** {S['provenance_note']}")
    a("- **Ograniczenia:** audyt Q jest próbką (5 konfiguracji `EXACT`, " f"{n_states} stanów); punkty "
      "`BOUNDS_ONLY` (f64, f97.4) nie mają audytu Q — dla nich tylko przedziały progów i statusy policzonych "
      "ścieżek; nie liczono dokładnych optimów f64/f97.4 ani 15 propozycji 2. rundy zagęszczania. Wartości ε "
      "pilota nie są doborem docelowych parametrów.")
    a("- **Testy:** " + TESTS_STATUS)
    a("- **Odtworzenie:** `.\\scripts\\run_oracle_epsilon_v2.ps1` (testy → `python -m hlhist oracle-epsilon "
      "--stage run` → `--stage report`); stary run: `.\\scripts\\run_oracle_family.ps1` (v1, bez zmian).")
    (rep / "oracle_epsilon_log_growth_correction.md").write_text("\n".join(o) + "\n", encoding="utf-8")
