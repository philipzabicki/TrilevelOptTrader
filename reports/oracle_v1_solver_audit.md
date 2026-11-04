# Oracle V1 — audyt solvera i pełny przebieg referencyjny

Wygenerowano: 2026-11-04T04:09:02+00:00 · kod: `ce83232+uncommitted-src` (hash kodu `94c046cdc9bd11ad`) · dane: `615f4b7bd27e989d` · polecenie: `hlhist oracle-reference`. Kontrakt: [docs/oracle_v1_contract.md](../docs/oracle_v1_contract.md), config `configs/oracle_v1.json`.

Oracle = offline generator docelowych pozycji korzystający z przyszłości (hindsight). Nie jest to cenowy oracle Hyperliquid (ten występuje tu wyłącznie jako źródło ceny odniesienia fundingu, `oracle_snapshot`). Wynik pełnego przebiegu to **diagnostyka solvera i potencjału hindsight, nie wynik OOS** i nie dowód rentowności jakiegokolwiek Studenta.

## 1. Werdykt

- **Etap solvera: ZALICZONY.** Kontrakt zamrożony; solver `EXACT` w zadeklarowanym modelu (arytmetyka float64); testy referencyjne z pełnym przeglądem zaliczone (`tests/test_oracle_v1.py`); pełny przebieg ukończony; replay w sprawdzonym księgowaniu odtworzył wynik solvera (§4).
- Referencyjny Oracle `O00_ref` (maksimum końcowego equity netto): 84 381 transakcji, log(E/E0) = 145.355 (equity końcowe 1.339e+67 USDC). Liczba jest astronomiczna, bo idealna wiedza o przyszłości, składanie kapitału co transakcję i brak limitów płynności (zaakceptowany model badawczy) dają ~17.2 bp log-zwrotu na transakcję; to górna granica w modelu, nie wykonalny wynik.
- LONG/SHORT w identycznym kontrakcie są ścieżkami dopuszczalnymi; Oracle nie jest od nich gorszy (tak).
- Powtórny przebieg: tak; inne rozmiary chunka (256, 4096, 65536): identyczne tak; powtórny replay: identyczny ledger tak.

## 2. Model, stan solvera i dowód dokładności

Transakcja otwarta na open minuty j z gotówki E i zamknięta w e (open wykonywalnej minuty albo zamknięcie terminalne e = L+1) kończy się gotówką `E' = E + q·(X_s(e) − Y_s(j))`, `q = floor_lot(E / (pe·(1+f_j)))`, `Y_s(j) = s·pe + f_j·pe − s·G[j+1]`, `X_s(e) = s·px − f_e·px − s·G[e]` (G — prefiks Σ ref_px·rate po settlementach). Dla ustalonego wejścia to prosta w x = X_s(e).

- Stan płaski w minucie k: (gotówka, flaga „właśnie zamknięto stronę s w k”), bo ponowne otwarcie tej samej strony na tym samym open byłoby zmianą q. Stan otwarty: (j, s, q, wyraz wolny) — **nie** jest zdominowany przez skalar (większe q jest lepsze tylko przy korzystnym ruchu), więc wszystkie otwarte pozycje żyją jako proste w drzewie Li Chao (osobno long/short).
- Dominacja: `V_k(E)` (najlepsze końcowe equity z płaskiego stanu w k) jest niemalejąca w E dla każdej flagi — FLAT jest zawsze dozwolony, q(E) jest niemalejące, a transakcję o ujemnym wyniku na jednostkę można zastąpić pozostaniem płasko (indukcja wstecz; pełny dowód w kontrakcie §6). Dlatego z płaskich historii w k wystarcza najwyższa gotówka; to jedyne odrzucanie stanów. Same wyższe bieżące equity nie jest używane do porównywania stanów otwartych.
- Ograniczenia rodziny są dokładne: min. czas utrzymania = opóźnione wstawienie prostej; min. edge = prosta wstawiana tylko na przedziale x ≥ Y_s(j) + ε·pe (segmentowe Li Chao); kara za obrót = wirtualna stawka κ dodana do opłat wewnątrz optymalizacji (wynik ekonomiczny zawsze z replayu z prawdziwymi opłatami, kara raportowana osobno).
- Złożoność O(N log N) czasu, O(N) pamięci; pełny zakres: 0.86 s, 1 671 028 prostych, 1 671 030 zapytań, stan 212 MB.

## 3. Kontrole na krótkich ścieżkach (pełny przegląd)

`tests/test_oracle_v1.py`: niezależny pełny przegląd (`oracle_exhaustive.py`, wszystkie 3^m sekwencji targetów, własna pętla minutowa i własny odczyt taryfy) vs solver vs replay. Tolerancja ustalona przed uruchomieniem: pieniądze |a−b| ≤ 1e-9 + 1e-12·|b| USDC, akcje/czasy/ceny/q dokładnie. Przypadki: stała cena z prowizjami (FLAT optymalny), wzrost/spadek (znaki), odwrócenie (dwa fille, dwie opłaty, sizing po rozliczeniu), funding ± (jedno naliczenie, granica settlementu, brak filla w minucie settlementu), zmiana taryfy w trakcie trzymania (opłata tylko przy wykonaniu), okno niepewności taryfy (brak filli), zaokrąglenie q i 1× po opłacie, q stałe w transakcji i różne między transakcjami, min hold / min edge / kara za obrót (dokładnie jak pełny przegląd), luka źródła (wygaśnięcie decyzji), płaskie świece, warunek terminalny, chunki 1–4999 i powtórny przebieg (identyczne), brak ceny fundingu / NaN ceny / zbyt małe equity (jawny błąd lub status `entry_refused`), ponowne wejście tą samą stroną na tym samym open (odrzucone), equity > 1e19 (bez przepełnienia), oraz odtworzenie wyników HOLD_LONG/HOLD_SHORT etapu 4 przez nowy replay (≤ 1e-6 USDC). Zgodność na fixture'ach nie jest samodzielnym dowodem; dowodem jest argument z §2, testy go kontrolują.

## 4. Solver vs replay (pełny zakres)

Replay (`replay.py`) używa sprawdzonych elementów etapu 4 (`sizing.max_increase_qty`, `costs.fill_fee`, `sim._apply_fill`, referencja fundingu `benchmark.funding_reference`) i nie korzysta z algebry prostych solvera. Akcje, czasy i ceny filli są wspólne z definicji (replay bierze wejście/wyjście/stronę i sam je księguje); porównywane są q, gotówka i wynik.

| wielkość | wartość |
|---|---|
| transakcje solver / replay | 84381 / 84381 |
| akcje (wejście, wyjście, strona) identyczne | tak |
| q dokładnie równe | 14 685 z 84 381 |
| pierwsza różnica q (nr transakcji / equity przed wejściem) | 10 913 / 5.306e+11 USDC |
| max względna różnica q | 1.976e-12 |
| różnice q wyjaśnione granicą lota / odstępem float | 69 696 z 69 696 |
| max wzgl. różnica gotówki przed wejściem / po wyjściu | 6.206e-14 / 6.206e-14 |
| wzgl. różnica equity końcowego | 5.351e-14 |
| wzgl. residuum księgowe E_k − (E0 + PnL − fee + funding) | 7.826e-16 |
| ścieżka minutowa vs ledger (koniec) | 0.00 |
| max ekspozycja przy wejściu po opłacie | 1.0000000000000004 |

Interpretacja różnic q (ustalona tolerancja dla pełnego przebiegu dotyczyła pieniędzy, 1e-9 względnie; dla q zadeklarowano równość dokładną na fixture'ach). Do equity ~5.306e+11 USDC q jest identyczne. Później solver (prosta a + q·x) i replay (sekwencyjne sumy opłat, fundingu i PnL) różnią się gotówką o ~1e-14 względnie; przy q rzędu milionów BTC taka różnica co pewien czas przekracza granicę lota 1e-5 BTC, a powyżej 2^53 lotów q różni się już o odstęp float. To **nie jest zgodność dokładna q** i tak jest raportowane; każda różnica jest wyjaśniona tym mechanizmem, decyzje są identyczne, a różnica wyniku (≤ 1e-13 względnie) mieści się w zadeklarowanej tolerancji pieniędzy. Przy takich kwotach lot i float tracą znaczenie ekonomiczne — to ograniczenie modelu bez limitu płynności, nie błąd księgowania.

## 5. Pełny przebieg referencyjny i punkty odniesienia

Zakres: 2025-03-22 10:48:00+00:00 – 2026-11-03 00:00:00+00:00 (wyłącznie), 850 392 minut, wykonywalnych 835 514 (wyłączone: minuty z settlementem 14 173, okno niepewności taryfy 240 min, minuty po luce). Pierwsze możliwe wykonanie: 2025-03-22T10:51:00Z (open), minuta terminalna: 2026-11-02T23:59:00Z (close).

| ścieżka | equity końcowe | log(E/E0) | PnL cenowy | prowizje | funding | transakcje | max DD (close) | ekspozycja | settlementy w pozycji |
|---|---|---|---|---|---|---|---|---|---|
| O00_ref | 1.339e+67 | 145.355 | 2.118e+67 | 7.792e+66 | 5.963e+61 | 84 381 | -0.005 | 1.000 | 14 168 |
| HOLD_LONG | 7 638.623 | -0.269 | -898.325 | 7.592 | -1 455.459 | 1 | -0.602 | 1.000 | 14 173 |
| HOLD_SHORT | 12 346.192 | 0.211 | 898.325 | 7.592 | 1 455.459 | 1 | -0.485 | 1.000 | 14 173 |
| FLAT | 10 000.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0 |

Różnica wobec etapu 4: benchmark kontrolny wchodził na open pierwszej poprawnej świecy bez wcześniejszej decyzji, co nie jest ścieżką dopuszczalną w interfejsie „close t → następny open” (pierwsza decyzja dopiero po pierwszej zakończonej świecy). To różnica kontraktu, nie błąd optymalizacji:

|  | etap 4 (raport) | okno etapu 4 w nowym replayu | kontrakt Oracle V1 (wejście na open po pierwszej decyzji) |
|---|---|---|---|
| HOLD_LONG | 7 642.013 | 7 642.013 | 7 638.623 |
| HOLD_SHORT | 12 342.799 | 12 342.799 | 12 346.192 |

Targety (`targets_O00_ref.parquet`, pola: oracle_id, timestamp, decision_time, execution_time, target_position, current_position, target_action, trade_id, label_start_time, label_end_time, label_dependency_end, is_terminal, quality_flags): entry 129, exit 129, flat 252, hold 765 630, reverse 84 252. Student uczy się `target_position` (FLAT/LONG/SHORT) wiersza t, tj. pozycji Oracle'a w minucie t+1; nie potrzebuje stanu konta (jego replay sam liczy q z własnego equity). Globalne etykiety tego przebiegu zależą od całego zakresu (`label_dependency_end`) i **nie** są używane w walk-forward.

![Equity](figures/oracle_v1/01_reference_equity.png)

![Rozbicie](figures/oracle_v1/02_reference_pnl_breakdown.png)

## 6. Rodzina Oracle'ów na pełnym zakresie (diagnostyka, nie selekcja)

| oracle | status | solver [s] | log(E/E0) | transakcje | mediana hold [min] | ekspozycja | prowizje / PnL cenowy | max DD | replay zgodny |
|---|---|---|---|---|---|---|---|---|---|
| O00_ref | EXACT | 0.863 | 145.355 | 84 381 | 6.000 | 1.000 | 0.368 | -0.005 | tak |
| O01_hold5 | EXACT | 0.626 | 131.162 | 59 619 | 10.000 | 0.978 | 0.323 | -0.018 | tak |
| O02_hold15 | EXACT | 0.642 | 104.674 | 31 810 | 21.000 | 0.954 | 0.253 | -0.017 | tak |
| O03_hold60 | EXACT | 0.613 | 66.468 | 10 161 | 72.000 | 0.945 | 0.144 | -0.020 | tak |
| O04_hold240 | EXACT | 0.624 | 37.388 | 2 725 | 274.000 | 0.950 | 0.073 | -0.035 | tak |
| O05_vfee5bp | EXACT | 0.625 | 125.849 | 33 400 | 14.000 | 0.999 | 0.208 | -0.005 | tak |
| O06_vfee20bp | EXACT | 0.591 | 75.252 | 7 678 | 58.000 | 0.999 | 0.090 | -0.006 | tak |
| O07_edge25bp | EXACT | 2.242 | 106.809 | 23 438 | 19.000 | 0.873 | 0.172 | -0.006 | tak |
| O08_edge100bp | EXACT | 2.317 | 49.648 | 3 558 | 110.000 | 0.860 | 0.062 | -0.010 | tak |

Kara wirtualna (`O05`, `O06`) nie jest prowizją: optymalizacja widzi stawkę f+κ, wynik ekonomiczny pochodzi z replayu z prawdziwymi opłatami. Ten przebieg nie służy do wyboru Oracle'a — wybór odbywa się wyłącznie na foldach walidacyjnych (`reports/oracle_population_oos.md`).

## 7. Skalowanie (stany, czas, pamięć)

| N minut | oracle | czas mediana [s] | min | max | proste | zapytania | wstawienia segm. | stan [MB] | szczyt alokacji [MB] |
|---|---|---|---|---|---|---|---|---|---|
| 10 000 | O00_ref | 0.014 | 0.013 | 0.014 | 19 646 | 19 648 | 0 | 2.497 | 3.022 |
| 10 000 | O08_edge100bp | 0.090 | 0.088 | 0.100 | 19 646 | 19 648 | 15 976 | 2.497 | 2.951 |
| 50 000 | O00_ref | 0.068 | 0.056 | 0.084 | 98 276 | 98 278 | 0 | 12.572 | 15.777 |
| 50 000 | O08_edge100bp | 0.584 | 0.572 | 0.627 | 98 276 | 98 278 | 97 353 | 12.572 | 14.594 |
| 100 000 | O00_ref | 0.106 | 0.099 | 0.147 | 196 068 | 196 070 | 0 | 25.048 | 31.085 |
| 100 000 | O08_edge100bp | 0.980 | 0.947 | 1.001 | 196 068 | 196 070 | 194 491 | 25.048 | 28.988 |
| 200 000 | O00_ref | 0.266 | 0.231 | 0.281 | 392 338 | 392 340 | 0 | 49.929 | 61.170 |
| 200 000 | O08_edge100bp | 1.979 | 1.937 | 2.027 | 392 338 | 392 340 | 391 908 | 49.929 | 57.682 |
| 400 000 | O00_ref | 0.457 | 0.409 | 0.467 | 785 524 | 785 526 | 0 | 100.211 | 122.955 |
| 400 000 | O08_edge100bp | 4.226 | 4.037 | 4.365 | 785 524 | 785 526 | 785 093 | 100.211 | 115.767 |
| 850 392 | O00_ref | 1.025 | 0.954 | 1.076 | 1 671 028 | 1 671 030 | 0 | 212.076 | 260.099 |
| 850 392 | O08_edge100bp | 9.105 | 8.986 | 9.154 | 1 671 028 | 1 671 030 | 1 670 337 | 212.076 | 245.045 |

Pomiar po rozgrzaniu JIT (kompilacja Numba jest cache'owana na dysku; pierwsza kompilacja ~kilka s), 3 powtórzenia, mediana. Czas rośnie ~liniowo (log N z drzewa). GPU nie jest używane: DP jest sekwencyjny w czasie, a cały przebieg trwa < 2 s na CPU — transfer i synchronizacja nie mają tu z czego się zwrócić (niemierzone, uzasadnienie z budowy algorytmu).

## 8. Ograniczenia

- Dokładność dotyczy modelu: wykonanie na open następnej świecy, taryfa tier 0, brak płynności/impactu, proxy ceny fundingu z etapu 4, wycena ścieżki po close; nie modeluje likwidacji (dodatnie equity nie dowodzi wykonalności na giełdzie). Minimalne equity na close i liczba minut z naruszeniem marginesu są raportowane (O00_ref: min equity 9 996.62, naruszenia 0).
- Remisy i decyzje rozstrzygane są w arytmetyce float64; przy kwotach > ~1e12 USDC różnice ~1e-14 mogą zmienić wybór między niemal równymi ścieżkami — bez znaczenia ekonomicznego.
- Krok 5 rodziny (tolerancje wejścia/wyjścia, ścieżki near-optimal) nie został uruchomiony.

Manifest: `D:\Cloud\filips19\github\TrilevelOptTrader\data\results\oracle_v1\reference\615f4b7bd27e989d_0817f9c27a2bbbc2\manifest.json` (hashe danych, configu, kodu i zależności). Czas całego etapu: 111 s.
