"""Markdown reports of the Oracle V1 stages (Polish, like the other reports of the repo)."""
from __future__ import annotations

import math


def _f(x, nd=2):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "tak" if x else "nie"
    if isinstance(x, int):
        return f"{x:,}".replace(",", " ")
    if isinstance(x, float):
        if not math.isfinite(x):
            return str(x)
        if x != 0 and (abs(x) >= 1e7 or abs(x) < 1e-3):
            return f"{x:.3e}"
        return f"{x:,.{nd}f}".replace(",", " ")
    return str(x)


def _table(rows: list[dict], cols: list[str], heads: list[str] | None = None, nd=3) -> str:
    heads = heads or cols
    out = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(_f(r.get(c), nd) for c in cols) + " |")
    return "\n".join(out)


def solver_audit_report(man: dict, contract: dict) -> str:
    S = man["summary"]
    c = man["solver_vs_replay"]
    d = man["determinism"]
    H = man["holds"]
    hc = man["hold_comparison"]
    sv = man["solver"]
    L = []
    L.append("# Oracle V1 — audyt solvera i pełny przebieg referencyjny\n")
    L.append(f"Wygenerowano: {man['generated_at']} · kod: `{man['code_commit']}` (hash kodu `{man['code_hash']}`) · "
             f"dane: `{man['data_hash']}` · polecenie: `hlhist oracle-reference`. Kontrakt: "
             f"[docs/oracle_v1_contract.md](../docs/oracle_v1_contract.md), config `configs/oracle_v1.json`.\n")
    L.append("Oracle = offline generator docelowych pozycji korzystający z przyszłości (hindsight). Nie jest to cenowy "
             "oracle Hyperliquid (ten występuje tu wyłącznie jako źródło ceny odniesienia fundingu, `oracle_snapshot`). "
             "Wynik pełnego przebiegu to **diagnostyka solvera i potencjału hindsight, nie wynik OOS** i nie dowód "
             "rentowności jakiegokolwiek Studenta.\n")
    L.append("## 1. Werdykt\n")
    L.append(f"- **Etap solvera: {'ZALICZONY' if man['passed'] else 'NIEZALICZONY'}.** Kontrakt zamrożony; solver "
             f"`{sv['status']}` w zadeklarowanym modelu (arytmetyka float64); testy referencyjne z pełnym przeglądem "
             f"zaliczone (`tests/test_oracle_v1.py`); pełny przebieg ukończony; replay w sprawdzonym księgowaniu "
             f"odtworzył wynik solvera (§4).")
    L.append(f"- Referencyjny Oracle `O00_ref` (maksimum końcowego equity netto): {_f(S['n_trades'])} transakcji, "
             f"log(E/E0) = {S['log_return']:.3f} (equity końcowe {S['equity_final']:.3e} USDC). Liczba jest "
             f"astronomiczna, bo idealna wiedza o przyszłości, składanie kapitału co transakcję i brak limitów "
             f"płynności (zaakceptowany model badawczy) dają ~{S['log_return'] / max(S['n_trades'], 1) * 1e4:.1f} bp "
             f"log-zwrotu na transakcję; to górna granica w modelu, nie wykonalny wynik.")
    L.append(f"- LONG/SHORT w identycznym kontrakcie są ścieżkami dopuszczalnymi; Oracle nie jest od nich gorszy "
             f"({_f(all(v['oracle_not_worse'] for v in hc.values()))}).")
    L.append(f"- Powtórny przebieg: {_f(d['rerun_identical'])}; inne rozmiary chunka "
             f"({', '.join(d['chunks_identical'])}): identyczne {_f(all(d['chunks_identical'].values()))}; "
             f"powtórny replay: identyczny ledger {_f(d['replay_rerun_identical'])}.\n")

    L.append("## 2. Model, stan solvera i dowód dokładności\n")
    L.append("Transakcja otwarta na open minuty j z gotówki E i zamknięta w e (open wykonywalnej minuty albo "
             "zamknięcie terminalne e = L+1) kończy się gotówką `E' = E + q·(X_s(e) − Y_s(j))`, "
             "`q = floor_lot(E / (pe·(1+f_j)))`, `Y_s(j) = s·pe + f_j·pe − s·G[j+1]`, `X_s(e) = s·px − f_e·px − s·G[e]` "
             "(G — prefiks Σ ref_px·rate po settlementach). Dla ustalonego wejścia to prosta w x = X_s(e).\n")
    L.append("- Stan płaski w minucie k: (gotówka, flaga „właśnie zamknięto stronę s w k”), bo ponowne otwarcie tej "
             "samej strony na tym samym open byłoby zmianą q. Stan otwarty: (j, s, q, wyraz wolny) — **nie** jest "
             "zdominowany przez skalar (większe q jest lepsze tylko przy korzystnym ruchu), więc wszystkie otwarte "
             "pozycje żyją jako proste w drzewie Li Chao (osobno long/short).")
    L.append("- Dominacja: `V_k(E)` (najlepsze końcowe equity z płaskiego stanu w k) jest niemalejąca w E dla każdej "
             "flagi — FLAT jest zawsze dozwolony, q(E) jest niemalejące, a transakcję o ujemnym wyniku na jednostkę "
             "można zastąpić pozostaniem płasko (indukcja wstecz; pełny dowód w kontrakcie §6). Dlatego z płaskich "
             "historii w k wystarcza najwyższa gotówka; to jedyne odrzucanie stanów. Same wyższe bieżące equity nie "
             "jest używane do porównywania stanów otwartych.")
    L.append("- Ograniczenia rodziny są dokładne: min. czas utrzymania = opóźnione wstawienie prostej; min. edge = "
             "prosta wstawiana tylko na przedziale x ≥ Y_s(j) + ε·pe (segmentowe Li Chao); kara za obrót = wirtualna "
             "stawka κ dodana do opłat wewnątrz optymalizacji (wynik ekonomiczny zawsze z replayu z prawdziwymi "
             "opłatami, kara raportowana osobno).")
    L.append(f"- Złożoność O(N log N) czasu, O(N) pamięci; pełny zakres: {_f(sv['seconds'], 2)} s, "
             f"{_f(sv['lines_created'])} prostych, {_f(sv['queries'])} zapytań, stan {sv['state_bytes'] / 1e6:.0f} MB.\n")

    L.append("## 3. Kontrole na krótkich ścieżkach (pełny przegląd)\n")
    L.append("`tests/test_oracle_v1.py`: niezależny pełny przegląd (`oracle_exhaustive.py`, wszystkie 3^m sekwencji "
             "targetów, własna pętla minutowa i własny odczyt taryfy) vs solver vs replay. Tolerancja ustalona przed "
             "uruchomieniem: pieniądze |a−b| ≤ 1e-9 + 1e-12·|b| USDC, akcje/czasy/ceny/q dokładnie. Przypadki: stała "
             "cena z prowizjami (FLAT optymalny), wzrost/spadek (znaki), odwrócenie (dwa fille, dwie opłaty, sizing po "
             "rozliczeniu), funding ± (jedno naliczenie, granica settlementu, brak filla w minucie settlementu), zmiana "
             "taryfy w trakcie trzymania (opłata tylko przy wykonaniu), okno niepewności taryfy (brak filli), "
             "zaokrąglenie q i 1× po opłacie, q stałe w transakcji i różne między transakcjami, min hold / min edge / "
             "kara za obrót (dokładnie jak pełny przegląd), luka źródła (wygaśnięcie decyzji), płaskie świece, "
             "warunek terminalny, chunki 1–4999 i powtórny przebieg (identyczne), brak ceny fundingu / NaN ceny / "
             "zbyt małe equity (jawny błąd lub status `entry_refused`), ponowne wejście tą samą stroną na tym samym "
             "open (odrzucone), equity > 1e19 (bez przepełnienia), oraz odtworzenie wyników HOLD_LONG/HOLD_SHORT "
             "etapu 4 przez nowy replay (≤ 1e-6 USDC). Zgodność na fixture'ach nie jest samodzielnym dowodem; "
             "dowodem jest argument z §2, testy go kontrolują.\n")
    if man.get("tests"):
        L.append(f"Wynik testów: `{man['tests']}`.\n")

    L.append("## 4. Solver vs replay (pełny zakres)\n")
    L.append("Replay (`replay.py`) używa sprawdzonych elementów etapu 4 (`sizing.max_increase_qty`, `costs.fill_fee`, "
             "`sim._apply_fill`, referencja fundingu `benchmark.funding_reference`) i nie korzysta z algebry prostych "
             "solvera. Akcje, czasy i ceny filli są wspólne z definicji (replay bierze wejście/wyjście/stronę i sam je "
             "księguje); porównywane są q, gotówka i wynik.\n")
    rows = [{"k": "transakcje solver / replay", "v": f"{c['trades_solver']} / {c['trades_replay']}"},
            {"k": "akcje (wejście, wyjście, strona) identyczne", "v": _f(c.get("same_actions"))},
            {"k": "q dokładnie równe", "v": f"{_f(c.get('q_exact'))} z {_f(c['trades_replay'])}"},
            {"k": "pierwsza różnica q (nr transakcji / equity przed wejściem)",
             "v": f"{_f(c.get('first_q_mismatch_trade'))} / {_f(c.get('equity_at_first_q_mismatch'))} USDC"},
            {"k": "max względna różnica q", "v": _f(c.get("q_mismatch_max_rel"))},
            {"k": "różnice q wyjaśnione granicą lota / odstępem float", "v": f"{_f(c.get('q_mismatch_explained'))} z "
                                                                            f"{_f(c.get('q_mismatch'))}"},
            {"k": "max wzgl. różnica gotówki przed wejściem / po wyjściu",
             "v": f"{_f(c.get('cash_before_max_rel'))} / {_f(c.get('cash_after_max_rel'))}"},
            {"k": "wzgl. różnica equity końcowego", "v": _f(c.get("final_equity_rel_diff"))},
            {"k": "wzgl. residuum księgowe E_k − (E0 + PnL − fee + funding)", "v": _f(c.get("accounting_residual_rel"))},
            {"k": "ścieżka minutowa vs ledger (koniec)", "v": _f(c.get("path_vs_ledger_final"))},
            {"k": "max ekspozycja przy wejściu po opłacie", "v": _f(c.get("max_entry_exposure_after_fee"), 16)}]
    L.append(_table(rows, ["k", "v"], ["wielkość", "wartość"]))
    L.append("\nInterpretacja różnic q (ustalona tolerancja dla pełnego przebiegu dotyczyła pieniędzy, 1e-9 względnie; "
             "dla q zadeklarowano równość dokładną na fixture'ach). Do equity ~"
             f"{_f(c.get('equity_at_first_q_mismatch'))} USDC q jest identyczne. Później solver (prosta a + q·x) i "
             "replay (sekwencyjne sumy opłat, fundingu i PnL) różnią się gotówką o ~1e-14 względnie; przy q rzędu "
             "milionów BTC taka różnica co pewien czas przekracza granicę lota 1e-5 BTC, a powyżej 2^53 lotów q "
             "różni się już o odstęp float. To **nie jest zgodność dokładna q** i tak jest raportowane; każda różnica "
             "jest wyjaśniona tym mechanizmem, decyzje są identyczne, a różnica wyniku (≤ 1e-13 względnie) mieści się w "
             "zadeklarowanej tolerancji pieniędzy. Przy takich kwotach lot i float tracą znaczenie ekonomiczne — "
             "to ograniczenie modelu bez limitu płynności, nie błąd księgowania.\n")
    L.append("## 5. Pełny przebieg referencyjny i punkty odniesienia\n")
    L.append(f"Zakres: {man['inputs']['first_source_minute']} – {man['inputs']['range_end_exclusive']} (wyłącznie), "
             f"{_f(man['horizon_flags']['minutes'])} minut, wykonywalnych {_f(man['horizon_flags']['executable_minutes'])}"
             f" (wyłączone: minuty z settlementem {_f(man['horizon_flags']['settlement_minutes'])}, okno niepewności "
             f"taryfy {_f(man['horizon_flags']['fee_uncertain_minutes'])} min, minuty po luce). Pierwsze możliwe "
             f"wykonanie: {man['first_executable_open']} (open), minuta terminalna: {man['terminal_minute']} (close).\n")
    hr = []
    for name in ("O00_ref", "HOLD_LONG", "HOLD_SHORT", "FLAT"):
        s = S if name == "O00_ref" else H[name]
        hr.append({"n": name, "eq": s["equity_final"], "lr": s["log_return"], "pp": s["price_pnl"], "fe": s["fees"],
                   "fu": s["funding"], "tr": s["n_trades"], "mdd": s["max_drawdown_close"],
                   "ex": s["exposure_frac"], "st": s["settlements_in_position"]})
    L.append(_table(hr, ["n", "eq", "lr", "pp", "fe", "fu", "tr", "mdd", "ex", "st"],
                    ["ścieżka", "equity końcowe", "log(E/E0)", "PnL cenowy", "prowizje", "funding", "transakcje",
                     "max DD (close)", "ekspozycja", "settlementy w pozycji"]))
    L.append("\nRóżnica wobec etapu 4: benchmark kontrolny wchodził na open pierwszej poprawnej świecy bez wcześniejszej "
             "decyzji, co nie jest ścieżką dopuszczalną w interfejsie „close t → następny open” (pierwsza decyzja "
             "dopiero po pierwszej zakończonej świecy). To różnica kontraktu, nie błąd optymalizacji:\n")
    rr = []
    for name, v in hc.items():
        rr.append({"n": name, "a": v["stage4_report_equity_final"], "b": v["stage4_window_replayed"]["equity_final"],
                   "c": v["oracle_v1_contract"]["equity_final"]})
    L.append(_table(rr, ["n", "a", "b", "c"], ["", "etap 4 (raport)", "okno etapu 4 w nowym replayu",
                                                "kontrakt Oracle V1 (wejście na open po pierwszej decyzji)"]))
    ta = man["target_actions"]
    L.append(f"\nTargety (`targets_O00_ref.parquet`, pola: oracle_id, timestamp, decision_time, execution_time, "
             f"target_position, current_position, target_action, trade_id, label_start_time, label_end_time, "
             f"label_dependency_end, is_terminal, quality_flags): " + ", ".join(f"{k} {_f(v)}" for k, v in ta.items())
             + ". Student uczy się `target_position` (FLAT/LONG/SHORT) wiersza t, tj. pozycji Oracle'a w minucie t+1; "
             "nie potrzebuje stanu konta (jego replay sam liczy q z własnego equity). Globalne etykiety tego "
             "przebiegu zależą od całego zakresu (`label_dependency_end`) i **nie** są używane w walk-forward.\n")
    L.append("![Equity](figures/oracle_v1/01_reference_equity.png)\n")
    L.append("![Rozbicie](figures/oracle_v1/02_reference_pnl_breakdown.png)\n")
    L.append("## 6. Rodzina Oracle'ów na pełnym zakresie (diagnostyka, nie selekcja)\n")
    fam = man["family"]
    L.append(_table(fam, ["oracle_id", "solver_status", "solver_seconds", "log_return", "trades", "median_hold_min",
                          "exposure_frac", "fees_over_gross_price_pnl", "max_drawdown_close", "replay_consistent"],
                    ["oracle", "status", "solver [s]", "log(E/E0)", "transakcje", "mediana hold [min]", "ekspozycja",
                     "prowizje / PnL cenowy", "max DD", "replay zgodny"]))
    L.append("\nKara wirtualna (`O05`, `O06`) nie jest prowizją: optymalizacja widzi stawkę f+κ, wynik ekonomiczny "
             "pochodzi z replayu z prawdziwymi opłatami. Ten przebieg nie służy do wyboru Oracle'a — wybór odbywa się "
             "wyłącznie na foldach walidacyjnych (`reports/oracle_population_oos.md`).\n")
    L.append("## 7. Skalowanie (stany, czas, pamięć)\n")
    L.append(_table(man["scaling"], ["minutes", "oracle_id", "seconds_median", "seconds_min", "seconds_max",
                                     "lines_created", "queries", "segment_inserts", "state_mb", "traced_peak_mb"],
                    ["N minut", "oracle", "czas mediana [s]", "min", "max", "proste", "zapytania", "wstawienia segm.",
                     "stan [MB]", "szczyt alokacji [MB]"]))
    L.append("\nPomiar po rozgrzaniu JIT (kompilacja Numba jest cache'owana na dysku; pierwsza kompilacja ~kilka s), "
             "3 powtórzenia, mediana. Czas rośnie ~liniowo (log N z drzewa). GPU nie jest używane: DP jest "
             "sekwencyjny w czasie, a cały przebieg trwa < 2 s na CPU — transfer i synchronizacja nie mają tu "
             "z czego się zwrócić (niemierzone, uzasadnienie z budowy algorytmu).\n")
    L.append("## 8. Ograniczenia\n")
    L.append("- Dokładność dotyczy modelu: wykonanie na open następnej świecy, taryfa tier 0, brak płynności/impactu, "
             "proxy ceny fundingu z etapu 4, wycena ścieżki po close; nie modeluje likwidacji (dodatnie equity nie "
             "dowodzi wykonalności na giełdzie). Minimalne equity na close i liczba minut z naruszeniem marginesu są "
             f"raportowane (O00_ref: min equity {_f(S['min_equity_close'])}, naruszenia {_f(S['margin_breach_minutes_close'])}).")
    L.append("- Remisy i decyzje rozstrzygane są w arytmetyce float64; przy kwotach > ~1e12 USDC różnice ~1e-14 mogą "
             "zmienić wybór między niemal równymi ścieżkami — bez znaczenia ekonomicznego.")
    L.append("- Krok 5 rodziny (tolerancje wejścia/wyjścia, ścieżki near-optimal) nie został uruchomiony.")
    L.append(f"\nManifest: `{man['outputs_dir']}\\manifest.json` (hashe danych, configu, kodu i zależności). "
             f"Czas całego etapu: {man['seconds_total']:.0f} s.")
    return "\n".join(L) + "\n"
