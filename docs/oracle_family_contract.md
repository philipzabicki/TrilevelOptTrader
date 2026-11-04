# Rodzina Oracle (f, h_min, epsilon) — kontrakt (2026-11-04)

Config: [`configs/oracle_family.json`](../configs/oracle_family.json). Kod: `src/trilevel_v1/oracle_budget.py`
(solver z budżetem, wartości akcji), `oracle_family.py` (kalibracja, pełna diagnostyka, audyt),
`oracle_family_report.py`; testy `tests/test_oracle_family.py`. Raport:
[`reports/oracle_family_characterization.md`](../reports/oracle_family_characterization.md). Skrypt:
`scripts/run_oracle_family.ps1`. Korekta epsilon (bieżąca jednostka, 2026-11-04):
[`configs/oracle_epsilon_v2.json`](../configs/oracle_epsilon_v2.json), `src/trilevel_v1/oracle_epsilon.py`,
`tests/test_oracle_epsilon.py`, `scripts/run_oracle_epsilon_v2.ps1`, raport
[`reports/oracle_epsilon_log_growth_correction.md`](../reports/oracle_epsilon_log_growth_correction.md).

Zakres: wyłącznie solver i charakterystyka rodziny Oracle'ów. **Bez** Studentów, modeli ML, probe'ów, cech,
feature-fit, BASE, ESN, RL, strojenia progów wykonania i testów końcowych modeli. Ta instrukcja zastępuje zakres
wykonawczy `..._ORACLE_V1_PARETO_20261104.md`; tamten kod i wyniki (populacja, Pareto, test) zostają jako
historyczne i nie są kontynuowane.

Pochodzenie reguł: **[U]** uzgodnione z użytkownikiem (instrukcja rodziny); **[E4]** etap 4 / wcześniejsze
decyzje użytkownika; **[N]** decyzja implementacyjna etapu Oracle V1 (zgłoszona, nie historyczne wymaganie
użytkownika — tu nie zmieniana); **[P]** konwencja pilota tej instrukcji (do potwierdzenia, nie decyzja stała).

## 1. Oracle

- Offline „Mastermind” znający całą przyszłość **do końca analizowanego okresu**: ceny, prowizje, funding;
  maksymalizuje końcowy kapitał netto w zadeklarowanym modelu wykonania **[U]**.
- Bez ograniczonego look-ahead H, kroczących okien i maksymalnego czasu pozycji. Chunk/segment/blok obliczeń jest
  techniczny: nie zamyka pozycji, nie resetuje budżetu, nie wyznacza granicy wiedzy **[U]**.
- Nie mylić z cenowym oracle Hyperliquid (tylko źródło ceny odniesienia fundingu).

## 2. Dane i kontrakt wykonania (bez zmian)

- `market-2_parser2.0_cls2.1`, `[2025-03-22 10:48, 2026-11-03 00:00)`, 850 392 minuty, 88 płaskich świec bez
  zmian; bez nowego pozyskiwania, AWS/S3, handlu i napraw świec **[E4]**.
- 10 000 USDC, LONG/SHORT/FLAT, jedna pozycja, ≤1× przy wejściu po opłacie i zaokrągleniu (lot 1e-5 BTC), q
  stałe do pełnego wyjścia, bez dokładania, rebalansowania i redukcji przy dryfie; prowizje i funding
  w modelu, płynność i impact pominięte **[E4]**.
- Reguły wykonania z [docs/oracle_v1_contract.md](oracle_v1_contract.md) §2–3 obowiązują bez zmian, w tym decyzje
  **[N]**: decyzja po close t, fill na open t+1 tylko gdy minuta jest wykonywalna (inaczej decyzja wygasa); brak
  filli w minucie settlementu fundingu i w oknie niepewności taryfy 2025-05-05 02:00–06:00; taryfa taker tier 0
  bez awansu; zakaz ponownego wejścia tą samą stroną na open wyjścia; zamknięcie terminalne po close minuty L
  (czas = koniec minuty L). Fill nigdy po high/low — wiedza o przyszłości tego nie zmienia.
- Wspólna księgowość: `replay.py` (elementy etapu 4). Każda prezentowana ścieżka (referencja, dolna granica,
  świadek epsilon, ścieżka z audytu Q) przechodzi przez replay.

## 3. Osie rodziny **[U]**

| Parametr | Definicja |
| --- | --- |
| f | maksymalny budżet otwarć: `K = floor(f · D)`, `D = (period_end − period_start) / 86400 s` (czas kalendarzowy, luki nie skracają D); liczy się nowe otwarcie: odwrócenie = jedno nowe otwarcie (dwie prowizje), samo zamknięcie nie zużywa slotu; budżet maksymalny (bez wymuszania, codziennej aktywności, resetu o północy); `f = 0` = kontrola FLAT; brak limitu = osobny tryb `unlimited` |
| h_min | `exit_execution_time − entry_execution_time ≥ h_min` minut rzeczywistego czasu (siatka minut jest ciągła, luki to wiersze), także dla odwrócenia i zamknięcia terminalnego (czas L+1); otwarcie, którego nie da się legalnie zamknąć do końca okresu, jest niedopuszczalne (`j + h_min ≤ L + 1`), hold na końcu nie jest skracany |
| epsilon | dopuszczalna utrata części optymalnego **logarytmicznego wzrostu** G* tej samej pary (K, h_min): `G_min = (1−ε)·G*` — §5 (`relative_log_growth_v2`); stara jednostka v1 (część końcowego kapitału) — §5h, historyczna |

- Przy kontrakcie wykonania najwcześniejsze wyjście to następny open, więc `h_min = 0` i `h_min = 1` są tym
  samym ograniczeniem (alias, liczone raz; raport podaje `h_eff = max(1, h_min)`) **[N, wynika z §2]**.
- Różne f mogą dać to samo K — jedno obliczenie, zachowane identyfikatory (aliasy). Dla innego okresu K jest
  przeliczane z jego D.
- Nie są osiami: minimalny zysk transakcji, sztuczna taryfa, kara za obrót, parametry Studenta.

## 4. Solver z budżetem K i h_min (dokładny)

Algebra jak w Oracle V1: transakcja otwarta w j z gotówki E i zamknięta w e daje
`E' = E + q·(X_s(e) − Y_s(j))`, `q = floor_lot(E / (pe·(1+f_j)))` — prosta o nachyleniu q w x = X_s(e).

**Stan.** Bez budżetu wystarcza najwyższa gotówka stanu płaskiego (dowód monotoniczności V(E) — kontrakt V1 §6).
Z budżetem stan płaski to (gotówka, pozostałe otwarcia): historia z większą gotówką, ale mniejszym pozostałym
budżetem nie dominuje. Dokładny stan jest warstwowy: warstwa k = historie z **co najwyżej** k otwarciami
(liczonymi od startu zapytania). W obrębie warstwy dominacja „najwyższa gotówka” jest ważna z tego samego
powodu co w V1 (ten sam pozostały budżet ≥ K − k, V monotoniczne w E przy ustalonym budżecie: FLAT zawsze
dozwolone, q(E) niemalejące, transakcję o ujemnym wyniku na jednostkę można zastąpić czekaniem — co nie zużywa
budżetu). Między warstwami nic nie jest przycinane.

```
bf_k[t]   = max(bf_{k-1}[t], bf_k[t-1], cv_k[long,t], cv_k[short,t])     stan płaski po fillach na open t
cv_k[s,t] = max(cv_{k-1}[s,t], max po prostych warstwy k w x = X_s(t))   zamknięcie strony s na open t
prosta warstwy k otwierana w j z bf_{k-1}[j-1] (z FLAT) albo cv_{k-1}[-s,j] (odwrócenie na tym samym open)
prosta staje się „zamykalna” od t = j + h_eff (opóźnione wstawienie do drzewa Li Chao)
```

Pozycje otwarte nie są dominowane przez skalar (wyższe q pomaga tylko przy korzystnym ruchu), więc wszystkie
pozostają jako proste w drzewie Li Chao warstwy (zapytanie = dokładne maksimum po wszystkich wejściach).

- Koszt O(K·N log N), pamięć O(N) na przechowywaną warstwę. Forward trzyma checkpointy co C ≈ √K warstw
  (powyżej limitu RAM zrzucane do plików .npy i usuwane po rekonstrukcji); rekonstrukcja przelicza segment C
  warstw dokładnie tą samą arytmetyką (kontrola: ostatnia warstwa segmentu = forward bit w bit).
- Równoległość: wavefront po warstwach — warstwa i liczy blok czasu b w kroku i+b, gdy warstwa i−1 skończyła
  blok b; zależności rekurencji są zachowane dokładnie (warstwa czyta tylko wartości niższej warstwy z minut ≤
  bieżącej). Wynik identyczny dla dowolnej liczby wątków, rozmiaru segmentu i zrzutu checkpointów (testy).
- Wczesne zakończenie, nadal dokładne: (a) warstwa niczego nie poprawia → wszystkie wyższe są identyczne;
  (b) wartość warstwy osiąga optimum unlimited tego samego startu i h_min (górna granica osiągnięta);
  (c) jeśli optimum unlimited ma N ≤ K otwarć, jest optimum z budżetem (wykonalne + górna granica).
- Remisy: wyższa wartość; niższa warstwa (co najwyżej mniej otwarć); przeniesienie stanu (wcześniej); zamknięcie
  long przed short; proste: wcześniejsze wejście; źródło wejścia: FLAT przed odwróceniem. W trybie unlimited
  bez zmian względem V1 (wartość, potem mniej transakcji).
- Statusy: `EXACT` (powyższy algorytm, float64); `TRIVIAL_FLAT` (K=0); `INFEASIBLE` (brak legalnej
  kontynuacji); `BOUNDS_ONLY` — punkt wymagający więcej niż `max_layers_per_point` warstw (config): podana
  **dolna granica** = najlepsza znana wykonalna ścieżka (dokładny punkt z K' ≤ K i h' ≥ h albo optimum
  unlimited przy h'' ≥ h z N ≤ K), przeprowadzona przez replay, oraz **górna granica** = optimum unlimited przy
  tym samym h_min. Nigdy nie jest przedstawiany jako optimum.
- Nie jest to „unlimited minus najmniej zyskowne transakcje” ani przesuwanie wyjść po fakcie: K i h_min działają
  w optymalizacji (test: optimum K=1 nie jest transakcją ścieżki unlimited).

## 5. Epsilon — względna utrata logarytmicznego wzrostu (`relative_log_growth_v2`, bieżąca) **[U]**

Instrukcja `TRILEVELOPTTRADER_KOREKTA_EPSILON_LOG_GROWTH_PO_ZAKONCZENIU_20261104.md`; config
`configs/oracle_epsilon_v2.json`; kod `oracle_epsilon.py` (poza hashem kodu rodziny — nie zmienia wyników punktów).

- `G = log(E_terminal) − log(E_initial)`, E_initial = kapitał na początku całego okresu (także dla zapytań ze
  środka okresu); `G* = max G` po legalnych ścieżkach tej samej pary (f, h_min), okresu, danych, kosztów i E_initial.
- `0 ≤ ε ≤ 1`, `G_min = (1 − ε)·G*`, ścieżka dopuszczalna ⇔ legalna i `G_terminal ≥ G_min`. ε = 0: tylko optima
  (z remisami); ε = 1: punkt kontrolny `G ≥ 0` (nie dowolnie stratna ścieżka). Pilot: 0, 0.01, 0.05, 0.10, 0.25
  (+1 kontrolnie), konfigurowalne; nie jest to wybór docelowych parametrów pod Studenta.
- ε to nie procent USDC, stopa zwrotu, punkt procentowy ani tolerancja pojedynczej transakcji. Odpowiadająca
  utrata kapitału względem E* to `1 − exp(−ε·G*)` — zależna od pary i okresu (brak jednej konwersji z v1);
  raport nie przedstawia jej jako straty względem E_initial.
- Przypadki brzegowe: G* = 0 (w tolerancji) → próg 0 dla każdego ε, oznaczona degeneracja, bez dzielenia;
  G* < 0 mimo dopuszczalnego FLAT → błąd referencji (nie abs, nie odwracanie nierówności); niedodatni kapitał
  nie ma skończonego G i nie jest świadkiem. `growth_regret_fraction = (G* − G)/G*` tylko dla G* > 0.
- Porównania w logarytmach (bez `exp(G*)`); tolerancja arytmetyczna 1e-9 w jednostkach log, oddzielna od ε
  (maski z dokładnych wartości solvera, tolerancja dla replayu).
- `BOUNDS_ONLY` (L* ≤ G* ≤ U*): próg jest przedziałem `[c·L*, c·U*]`, c = 1−ε. Kompletna legalna ścieżka:
  ACCEPTED ⇔ G ≥ c·U*, REJECTED ⇔ G < c·L*, inaczej UNRESOLVED. Akcja z Q ∈ [L_Q, U_Q]: ACCEPTED ⇔ L_Q ≥ c·U*
  i istnieje świadek za L_Q; REJECTED ⇔ U_Q < c·L*. Legalność przechowywana osobno; UNRESOLVED nigdy nie jest
  false/zero/brakiem alternatywy. Ani L*, ani środek przedziału, ani wynik unlimited innej pary nie zastępuje G*.
  ε względem najlepszej znalezionej ścieżki tylko jako `reference_kind=feasible_lower_bound`.
- Wersjonowanie: pole `epsilon_semantics` (`terminal_equity_fraction_v1` | `relative_log_growth_v2`) w configach,
  manifestach, eksportach i nazwach kolumn; historyczne ε = 0.05 nie jest nowym ε = 0.05; brak jednostki →
  rozstrzygnąć z kontraktu runu albo oznaczyć niejednoznaczność. Stare artefakty bez zmian w miejscu.

## 5h. Epsilon v1 — konwencja pilota (HISTORYCZNA, `terminal_equity_fraction_v1`, commit `473d0e6`)

- Dla pary (K, h_min) optimum E* > 0. Epsilon to względna utrata **końcowego kapitału** wobec E*:
  `0 ≤ ε < 1`, `E_terminal ≥ (1 − ε)·E*` ⇔ `L_terminal ≥ L* + log1p(−ε)`, `L = log(E/E0)`.
  Przykład: E* = 20 000, ε = 0,01 dopuszcza ≥ 19 800 USDC (nie 1% kapitału początkowego, nie 1 p.p. zwrotu).
- ε nie zmienia E* (jedno optimum na parę; brak ponownej maksymalizacji per ε) i definiuje zbiór
  dopuszczalnych gorszych alternatyw. Przy ogromnym E* raport podaje względny ubytek i lukę logarytmiczną.
- Tolerancja arytmetyczna (replay vs solver, względnie 1e-9) jest oddzielna od ε; przy ε = 0 dopuszczalne są
  dokładne remisy optimum. Raport rozróżnia „próg dotrzymany dokładnie” i „w tolerancji arytmetycznej”.
- Porównania wyłącznie w tym samym okresie, kosztach i kapitalizacji.

## 6. Wartości alternatywnych akcji

`Q_T(s, a)` = największy osiągalny końcowy kapitał po wykonaniu a teraz i optymalnej kontynuacji do T.
Stan decyzji s (po close minuty t; fill akcji na open t+1): pozycja, q, czas wejścia, gotówka (przed wejściem
dla pozycji otwartej), zużyte otwarcia. Kontynuacja respektuje pozostały budżet, h_min od rzeczywistego wejścia,
q, koszty i cały kontrakt (`oracle_budget.action_values`).

| Stan | Akcja odniesienia | Oceniane akcje |
| --- | --- | --- |
| FLAT | `wait` (bez filla na open t+1) | `open_long`, `open_short` |
| LONG/SHORT | `hold` (bez wyjścia na open t+1) | `close`, `reverse` |

- Wymuszenie jest rzeczywiste: stan po akcji staje się startem kontynuacji od open t+2 (dla pozycji otwartej
  z jej q/czasem wejścia; budżet pomniejszony o otwarcie). „Czekaj/utrzymuj” dotyczy tylko bieżącej decyzji.
- Akcje nielegalne: maska + powód (`fill_not_executable`, `budget_exhausted`, `min_hold`,
  `no_legal_exit_before_end`, `zero_qty`), bez wartości (NaN), nigdy zero.
- Eksport: Q, `log_Q = log(Q/E0)`, `delta_log = log Q_a − log Q_ref`, `rel_effect = expm1(delta_log)`.
- Wybór stanów audytu to kontrola solvera, nie projekt datasetu ML ani próbkowania treningowego.

## 7. Tolerancja globalna a lokalna

- Dla ścieżki obowiązuje stały próg `G_min = (1−ε)·G*` (v2; w historycznym v1 `E_min = (1−ε)·E*`). Przy
  ustalonym prefiksie i jego stanie s akcja jest globalnie dopuszczalna ⇔ istnieje legalna kontynuacja z wynikiem
  ≥ progu ⇔ (dokładne Q) `Q_log_T(s,a) = log(Q_T) − log(E_initial) ≥ G_min` (`oracle_epsilon.admissible`; v1:
  `oracle_budget.global_admissible`). ε nie jest odnawiany przy każdej decyzji ani po odstępstwie; po przejściu
  do nowego stanu Q liczone z jego cash, q, czasem wejścia i budżetem, wobec tego samego G_min.
- Po zmianie prefiksu ocena jest liczona od nowa z jego stanu; masek różnych prefiksów się nie łączy.
- Każdy świadek near-optimal przechodzi pełny replay; sprawdzane: warunek ε, N ≤ K, h_min.
- Solver jest dokładny (Q = rzeczywiście znaleziona kontynuacja), więc zbiór dopuszczalnych akcji w audycie jest
  certyfikowany względem E* — z wyjątkiem punktów BOUNDS_ONLY, które w audycie nie występują.

## 8. Okresy i wiedza o przyszłości

- Kalibracja siatki: `[2025-03-22 10:48, 2026-08-01)` — część rozwojowa przed historycznym testem końcowym
  (`configs/oracle_population.json`). Oracle zna ten okres do końca (terminal = koniec kalibracji).
- Po zamrożeniu rejestru: pełny zakres jako diagnostyka hindsight; siatki nie aktualizuje się na jego podstawie.
- Manifesty: `period_start`, `period_end`, `label_end_time`, wersja i hash danych, hash kodu, rola
  (kalibracja / pełna diagnostyka). To nie jest OOS ani niezależna ewaluacja modelu. Okres 2026-08-01–11-03 był
  już użyty jako test populacji V1.
- W przyszłym treningu końcem okresu Oracle'a będzie cutoff treningowy — to osobne zadanie.

## 9. Siatka pilota i adaptacyjne zagęszczanie **[P]**

Siatka jest narzędziem rozpoznania, nie wyborem parametrów. Plan prowizoryczny: f ∈ {0.25, 1, 4, 16, 64,
unlimited} (+ f=0 kontrola), h_min ∈ {0, 5, 30, 120, 480}, ε ∈ {0, 0.001, 0.01, 0.05}. Szkielet: wszystkie f
przy h_min = 0, wszystkie h_min przy unlimited, pary (1, 30) i (4, 120); wspólne punkty liczone raz. Limit
kalibracji: 24 unikalne pary (K, h_eff). Reguły (miara różnicy sąsiadów, środki geometryczne, deduplikacja,
nasycenie unlimited, priorytet z pokryciem całego zakresu, zatrzymanie) — `configs/oracle_family.json`
`adaptation`; cała historia propozycji w `registry.json` i raporcie. ε nakładane na policzone wartości i
świadków, bez mnożenia optymalizacji. Rozróżniane: duplikat parametryczny (to samo K, h_eff), ta sama ścieżka
optimum, ta sama rodzina alternatyw (identyczna referencja nie dowodzi identycznych Q).

To charakterystyka Oracle'ów, nie optymalizacja (f, h_min, ε) pod użyteczność Studenta; bez wyboru zwycięzcy.

## 10. Artefakty i wznowienie

- `data/results/oracle_v1/family/<okres>/<data_hash>_<code_hash>/`: `point_K*_h*.json` (metryki, status,
  porównanie z replayem), `trades_*.parquet`, `ledger_*.parquet`, `registry.json`, `full_manifest.json`,
  `audit_*.json`, `audit_action_values.parquet`, `audit_summary.json` — poza gitem.
- Wznowienie: ta sama komenda czyta gotowe punkty/audyty; klucz = dane + kod (+ okres, K, h_eff w nazwie;
  jednostka ε w configu). Korekta v2 zapisuje wyłącznie do podkatalogu
  `epsilon_relative_log_growth_v2/` tego samego klucza (`audit_action_values_v2.parquet`, `thresholds_v2.parquet`,
  `candidate_paths_v2.parquet`, `epsilon_v2_summary.json`); pliki v1 nie są nadpisywane. Checkpointy warstw są stanem technicznym jednego obliczenia (usuwane po nim).
- `reports/oracle_family_characterization.md`, `reports/tables/oracle_family/`, `reports/figures/oracle_family/`.
