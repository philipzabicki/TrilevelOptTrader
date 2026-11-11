# Ostatni test M1: jedna dodatkowa kolumna budżetu (2026-11-11)

Run `b804298894fa` (`data/results/students/position_budget_final/b804298894fa/`), config `configs/student_position_budget_final_20261111.json`, kontrakt `docs/student_position_budget_final_contract.md`. Źródło: pilot targetów `b686c9f350af` (kod `1e96e0b`, raport `2ce77c0`) — tylko odczyt; to nowy test z własnym run id, nie wznowienie zegara pilota.

**Status serii: `CLOSED_NO_REPAIR`** — seria eksperymentów z targetami / imitacją jest zakończona.

## Rozstrzygnięcie według zamrożonej reguły

| Oracle | okres | nowy vs M1_POSITION | nowy vs L2_SAVED | sygnał naprawy imitacji |
|---|---|---|---|---|
| f0.5_h0 | train | WORSE | WORSE_J_TRADE_OFF | – |
| f0.5_h0 | eval | SIGNAL | WORSE | nie |
| f4_h120 | train | TRADE_OFF | SIGNAL | – |
| f4_h120 | eval | TRADE_OFF | WORSE_J_TRADE_OFF | nie |

Reguła (bez zmian): SIGNAL = spadek J ≥ 0,02 i żaden składnik (L_position, 1 − F1_TOL5) gorszy, tolerancja 1e-12. Sygnał naprawy imitacji = SIGNAL względem obu kontroli na okresie oceny oraz trafione zmiany TOL5 > 0. Okres oceny 2026-08-01…2026-11-03 był już oglądany (ponowne użycie za zgodą) — to porównanie, nie niezależny test.

## Tabela

| Oracle | okres | model | J | L_pos | recall F/L/S | F1 EXACT | F1 TOL5 | traf./pomin./dod. | otwarcia | wyczerpanie K (dzień) | FLAT po K | PnL USDC |
|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|
| f0.5_h0 | train | L2_SAVED | 0.7575 | 0.5150 | 0.455 / 0.000 / 1.000 | 0.0000 | 0.0000 | 0/238/1 | 1 | – | – | +4455.91 |
| f0.5_h0 | train | M1_POSITION | 0.8089 | 0.6256 | 0.983 / 0.033 / 0.107 | 0.0040 | 0.0079 | 2/236/266 | 248 | 16.38 | 0.856 | -3054.38 |
| f0.5_h0 | train | M1_POSITION_BUDGET | 0.8514 | 0.7062 | 0.845 / 0.031 / 0.005 | 0.0000 | 0.0034 | 1/237/350 | 248 | 14.05 | 0.999 | -956.56 |
| f0.5_h0 | train | CONTROL_FLAT | 0.8333 | 0.6667 | 1.000 / 0.000 / 0.000 | 0.0000 | 0.0000 | 0/238/0 | 0 | – | – | +0.00 |
| f0.5_h0 | train | CONTROL_HOLD_LONG | 0.8333 | 0.6667 | 0.000 / 1.000 / 0.000 | 0.0000 | 0.0000 | 0/238/1 | 1 | – | – | -3964.97 |
| f0.5_h0 | train | CONTROL_HOLD_SHORT | 0.8333 | 0.6667 | 0.000 / 0.000 / 1.000 | 0.0000 | 0.0000 | 0/238/1 | 1 | – | – | +3957.97 |
| f0.5_h0 | eval | L2_SAVED | 0.6825 | 0.3651 | 0.832 / 0.574 / 0.498 | 0.0000 | 0.0000 | 0/49/2 | 2 | – | – | +5298.94 |
| f0.5_h0 | eval | M1_POSITION | 0.9194 | 0.8387 | 0.367 / 0.001 / 0.116 | 0.0000 | 0.0000 | 0/49/63 | 47 | 2.54 | 0.879 | -537.52 |
| f0.5_h0 | eval | M1_POSITION_BUDGET | 0.8784 | 0.7568 | 0.730 / 0.000 / 0.000 | 0.0000 | 0.0000 | 0/49/48 | 47 | 0.76 | 1.000 | -556.79 |
| f0.5_h0 | eval | CONTROL_FLAT | 0.8333 | 0.6667 | 1.000 / 0.000 / 0.000 | 0.0000 | 0.0000 | 0/49/0 | 0 | – | – | +0.00 |
| f0.5_h0 | eval | CONTROL_HOLD_LONG | 0.8333 | 0.6666 | 0.000 / 1.000 / 0.000 | 0.0000 | 0.0000 | 0/49/1 | 1 | – | – | +1933.57 |
| f0.5_h0 | eval | CONTROL_HOLD_SHORT | 0.8333 | 0.6666 | 0.000 / 0.000 / 1.000 | 0.0000 | 0.0000 | 0/49/1 | 1 | – | – | -1942.57 |
| f4_h120 | train | L2_SAVED | 0.8334 | 0.6669 | 0.000 / 0.000 / 0.999 | 0.0000 | 0.0000 | 0/2158/1 | 1 | – | – | +3938.86 |
| f4_h120 | train | M1_POSITION | 0.7977 | 0.6067 | 0.698 / 0.246 / 0.236 | 0.0000 | 0.0114 | 24/2134/2047 | 1986 | 196.12 | 1.000 | -8535.80 |
| f4_h120 | train | M1_POSITION_BUDGET | 0.7949 | 0.6078 | 0.696 / 0.247 / 0.234 | 0.0000 | 0.0181 | 38/2120/2000 | 1986 | 195.79 | 0.999 | -8154.15 |
| f4_h120 | train | CONTROL_FLAT | 0.8333 | 0.6667 | 1.000 / 0.000 / 0.000 | 0.0000 | 0.0000 | 0/2158/0 | 0 | – | – | +0.00 |
| f4_h120 | train | CONTROL_HOLD_LONG | 0.8333 | 0.6667 | 0.000 / 1.000 / 0.000 | 0.0000 | 0.0000 | 0/2158/1 | 1 | – | – | -3964.97 |
| f4_h120 | train | CONTROL_HOLD_SHORT | 0.8333 | 0.6667 | 0.000 / 0.000 / 1.000 | 0.0000 | 0.0000 | 0/2158/1 | 1 | – | – | +3957.97 |
| f4_h120 | eval | L2_SAVED | 0.8171 | 0.6342 | 0.098 / 1.000 / 0.000 | 0.0000 | 0.0000 | 0/436/1 | 1 | – | – | +2013.73 |
| f4_h120 | eval | M1_POSITION | 0.8232 | 0.6513 | 0.563 / 0.262 / 0.221 | 0.0000 | 0.0049 | 2/434/386 | 376 | 39.57 | 0.998 | -2732.05 |
| f4_h120 | eval | M1_POSITION_BUDGET | 0.8230 | 0.6534 | 0.563 / 0.263 / 0.213 | 0.0000 | 0.0073 | 3/433/380 | 376 | 39.01 | 0.990 | -2950.05 |
| f4_h120 | eval | CONTROL_FLAT | 0.8333 | 0.6667 | 1.000 / 0.000 / 0.000 | 0.0000 | 0.0000 | 0/436/0 | 0 | – | – | +0.00 |
| f4_h120 | eval | CONTROL_HOLD_LONG | 0.8333 | 0.6666 | 0.000 / 1.000 / 0.000 | 0.0000 | 0.0000 | 0/436/1 | 1 | – | – | +1933.57 |
| f4_h120 | eval | CONTROL_HOLD_SHORT | 0.8333 | 0.6666 | 0.000 / 0.000 / 1.000 | 0.0000 | 0.0000 | 0/436/1 | 1 | – | – | -1942.57 |

train = własny przebieg na kalibracji po rozgrzewce (start FLAT / 10 000 USDC, K_calibration), porównanie z referencją kalibracyjną — zachowanie na danych uczących, nie walidacja. eval = własny przebieg na okresie oceny (K_eval), referencja `eval`. Kontrole stałe na eval z pilota (ponownie użyte).
Pełna tabela: `reports/tables/student_position_budget_final_20261111.csv`.

## Kontrole techniczne

- **f0.5_h0**: źródło ok tak (M1 eval trades = zapisane tak, metryki = zapisane tak; L2 eval trades = zapisane tak, metryki tak; etykiety M1 odtwarzają trening zapisanego modelu tak); jedyna różnica wejścia = dodatkowa kolumna tak (wiersze 671831, kształt [671831, 43] → [671831, 44]); parametry = zapisany M1 tak; zapis/odczyt modelu ok tak.
  - train: kernel vs biblioteka max |Δ| 0.000, argmax = żądania tak, ścieżka żądań → te same transakcje tak i log tak, budżet = własne konto tak (różny od referencji w 670462 z 671831 decyzji), księgowanie vs kernel 0.000.
  - eval: kernel vs biblioteka max |Δ| 0.000, argmax = żądania tak, ścieżka żądań → te same transakcje tak i log tak, budżet = własne konto tak (różny od referencji w 134147 z 135359 decyzji), księgowanie vs kernel 0.000.
- **f4_h120**: źródło ok tak (M1 eval trades = zapisane tak, metryki = zapisane tak; L2 eval trades = zapisane tak, metryki tak; etykiety M1 odtwarzają trening zapisanego modelu tak); jedyna różnica wejścia = dodatkowa kolumna tak (wiersze 671831, kształt [671831, 57] → [671831, 58]); parametry = zapisany M1 tak; zapis/odczyt modelu ok tak.
  - train: kernel vs biblioteka max |Δ| 0.000, argmax = żądania tak, ścieżka żądań → te same transakcje tak i log tak, budżet = własne konto tak (różny od referencji w 670847 z 671831 decyzji), księgowanie vs kernel 0.000.
  - eval: kernel vs biblioteka max |Δ| 0.000, argmax = żądania tak, ścieżka żądań → te same transakcje tak i log tak, budżet = własne konto tak (różny od referencji w 135009 z 135359 decyzji), księgowanie vs kernel 0.000.

## Koszt i odtworzenie

- sesja 1: 169.6 s, szczyt RSS 2.2 GB, wątki 16, kompletna tak; per Oracle: f0.5_h0 68.9 s, f4_h120 100.0 s
- sesja 2: 15.9 s, szczyt RSS 2.9 GB, wątki 16, kompletna tak; per Oracle: f0.5_h0 8.1 s, f4_h120 7.0 s
- f0.5_h0: fit 13.7 s, własny replay kernel train / eval 12.5 / 2.4 s.
- f4_h120: fit 21.3 s, własny replay kernel train / eval 23.3 / 4.5 s.
- Plan: kod `bdf91dd0d7239fdb`, git `e93d599`, zapytań do Oracle'a: 0, nowych fitów: 2.
- Odtworzenie: `scripts/run_student_position_budget_final.ps1 -Run` (kompletne części są pomijane, modele nie są trenowane ponownie); status: skrypt bez przełączników; raport: `-Report`.

<!-- manual:start -->
## Odpowiedzi (pierwszy ekran)

**1. Czy jedna kolumna poprawiła M1 i czy nowy model pobił L2 w imitacji?**

- **f0.5_h0 — formalnie tak względem M1, ale to tylko poprawa pozycji. L2 nie został pobity.** Na okresie oceny J spadło z
  0,9194 do 0,8784, a błąd pozycji z 0,839 do 0,757. F1_TOL5 pozostało 0 w obu modelach, więc reguła daje SIGNAL vs
  M1. Poprawa nie pochodzi jednak z rozłożenia budżetu ani z trafiania zmian. Nowy model trafia 0 z 49 zmian Oracle'a i
  wyczerpuje K_eval jeszcze szybciej: w dniu 0,76 zamiast 2,54. Potem przez 100% minut stoi na FLAT. Wzrósł recall FLAT
  (0,367 → 0,730), a recall LONG/SHORT spadł do 0. Względem L2_SAVED wynik jest gorszy (J 0,878 vs 0,683).
- **f4_h120 — nie.** Względem M1 to kompromis (TRADE_OFF): J 0,8232 → 0,8230, trafione zmiany 2 → 3 z 436, F1_TOL5
  0,0049 → 0,0073, ale błąd pozycji 0,651 → 0,653. Względem L2_SAVED J jest gorsze (0,8230 vs 0,8171). Budżet zużywany
  jest w tym samym tempie: dzień wyczerpania 39,0 vs 39,6.
- **Sygnał naprawy imitacji (poprawa wobec obu kontroli plus rzeczywiste trafienia): brak dla obu Oracle'i →
  `CLOSED_NO_REPAIR`.**

**3. Czy poprawa występuje już na własnym treningu?** (własne konto od końca rozgrzewki, nie klasyfikacja na stanach
nauczyciela)

- **f0.5_h0: nie.** Na treningu nowy model jest gorszy od M1 (J 0,851 vs 0,809) i od stałej pozycji (0,833). Na stanach
  nauczyciela jego ważona trafność wynosiła 0,916 (M1: 0,906), ale we własnym przebiegu wyczerpał K_calibration=248 w
  dniu 14 z ok. 466 i do końca stał na FLAT (99,9% minut). Ten wariant nie opanował zadania już na treningu.
  Polepszenie na okresie oceny wynika z wcześniejszego osiadania na FLAT, nie z nauczenia się Oracle'a.
- **f4_h120: minimalnie.** Oba M1 są na treningu lepsze od stałej pozycji (J 0,798 / 0,795 vs 0,833), a kolumna dała
  mały kompromis: trafienia 24 → 38 z 2158, F1_TOL5 0,011 → 0,018, przy nieco większym błędzie pozycji. Oba wyczerpują
  K w ok. 196. dniu i potem stoją na FLAT. Na okresie oceny ta przewaga prawie zanika (J ≈ 0,823; stała pozycja 0,833).
  W tym wariancie mała poprawa treningowa nie przeniosła się.
- L2_SAVED na treningu robi jedno wejście, tak jak na ocenie (J 0,758 / 0,833). Jego trajektoria treningowa jest
  bitowo równa rolloutowi z pilota własnych stanów `fa6a529c82f0`.

**Gdzie pojawia się ograniczenie.** Dla f0.5_h0 model słabo radzi sobie zarówno na treningu, jak i na okresie oceny,
więc ten sposób uczenia nie opanował zadania już na treningu. Dla f4_h120 jest niewielka poprawa na treningu, która
nie przeniosła się na okres oceny. W żadnym z Oracle'i informacja o budżecie nie spowolniła zużywania K: na f0.5_h0
przyspieszyła je, na f4_h120 tempo się nie zmieniło. Model z tą kolumną nadal żąda zmian pozycji wtedy, gdy wskazują
na to cechy rynku, a sama kolumna nie nauczyła go rozkładać otwarć w czasie. Nie jest to dowód jednej fundamentalnej
przyczyny: wynik dotyczy tego modelu, targetu i treningu.

**4. Werdykt zamykający.** `CLOSED_NO_REPAIR`. Dodanie `ctx_budget_rate` do M1 nie naprawiło imitacji Oracle'a na
żadnym z dwóch Oracle'i. Jedyny formalny SIGNAL (f0.5_h0 vs M1) to poprawa zgodności pozycji przez wcześniejsze
pozostawanie na FLAT, bez trafionych zmian i gorsza niż L2. Seria eksperymentów z targetami / imitacją jest zakończona.
Rzeczywisty koszt: 170 s obliczeń (fity 13,7 s i 21,3 s, własne replaye nowych modeli 12,5 / 2,4 s i 23,3 / 4,5 s),
RSS próbkowany po każdym Oracle'u ≤ 2,2 GB, 0 zapytań do Oracle'a, 2 fity. Druga sesja w tabeli kosztów to sprawdzenie
wznowienia (16 s: odczyt i kontrole, nic nie trenowane ani nie przeliczane ponownie).

## Bilans wcześniejszych pytań (na podstawie istniejących raportów)

| Wcześniejsze pytanie | Co faktycznie już ustalono | Granica wniosku |
|---|---|---|
| Czy Oracle także wykonywał tak mało zmian jak L2? | Nie: na ocenie 49/436 zmian Oracle'a wobec 2/1 zmian L2. | Zmiany pozycji nie są tym samym co liczba otwarć; odpowiednio K_eval=47/376. |
| Czy spadek błędu przewag oznacza odtwarzanie decyzji? | W tych wynikach nie: BASE+ zmniejszyło treningowy MSE LGBM-15 o ok. 59%/22%, a L2 nie trafiało zmian Oracle'a w TOL5. | To strata treningowa na stanach nauczyciela, nie uniwersalny dowód przeciw regresji. |
| Czy fikcyjne zamknięcie na końcu powodowało słabe zachowanie? | Dla dwóch badanych Oracle'ów nie wyjaśnia problemu: po MTM targety kalibracji były bitowo równe, zmiany wyceny modeli były niewielkie. | Stary terminal został poprawiony niezależnie od skuteczności Studentów. |
| Czy pi0 pomogło? | W dwóch kompletnych parach nie poprawiło PnL i nadal wykonywało jedno wejście. | Nie jest to test każdej klasyfikacji/rankingu; f16 nie zostało ukończone. |
| Czy własne stany zmieniły zachowanie? | Tak, otwarcia wzrosły z 2 do 45 i z 1 do 107, lecz PnL spadł. | Jedna runda; dla f4 tylko 349 stanów ze stronniczej czasowo części. Nie wykazano naprawy imitacji ani nie obalono całego DAgger. |
| Czy Student/model lub wykonawca w ogóle potrafią dokonywać wyjść i zmian? | Tak: nowe polityki wykonują dziesiątki/setki zmian; wykonawca odtwarza referencję (także w trybie modelu z tego testu: ścieżka żądań daje te same transakcje). | Więcej zmian nie oznacza właściwych zmian; kontrole nie dowodzą braku każdego możliwego błędu kodu. |
| Czy pięć nowych sposobów naprawiło imitację? | Nie w sprawdzonej macierzy: żaden nie spełnił reguły poprawy względem L2. M2 trafiło jednak 3/17 zmian, więc poprawiło jedną składową kosztem drugiej. | Negatywny wynik konkretnych konfiguracji nie dowodzi nieskuteczności wszystkich wariantów danego podejścia. |
| Czy pomocniczy koszt zwlekania pomógł M4? | Nie: wszystkie 512 stanów i 1536 wartości kompletne, J 0.865 wobec kontroli 0.837. | Jedna mała sieć, jeden współczynnik, jeden Oracle. |
| Czy optymalizacja trajektorii M5 poprawiła zachowanie? | Treningowe J spadło 0.8545→0.8312; na ocenie pogorszyło się 0.935→0.954. | Nawet końcowy trening był bliski stałej kontroli J≈0.8333; nie wykazano dobrego opanowania nauczyciela na treningu. |
| Czy brak budget_rate jest główną przyczyną porażki pozycyjnego targetu? | **Nie w tym teście.** Identyczny M1 z `ctx_budget_rate` z własnego konta nie spowolnił zużycia K (f0.5_h0 szybciej: dzień 0,76 vs 2,54; f4_h120: 39,0 vs 39,6), trafił najwyżej 3 zmiany i nie pobił L2 na żadnym Oracle'u. Formalny SIGNAL vs M1 na f0.5_h0 = poprawa pozycji przez wcześniejszy FLAT, 0 trafień; na treningu f0.5_h0 nowy model gorszy od M1 i od stałej pozycji. | Jedna kolumna, jeden model (LGBM-15, te same wagi i target), dwa Oracle'e. Nie wyklucza, że inna forma informacji o budżecie lub inny target by pomogły — tego nie badano. |
| Czy znaleźliśmy dominującą przyczynę problemu lub skuteczny sposób uczenia? | Nie. Po tym teście nadal brak skutecznego sposobu imitacji w sprawdzonych konfiguracjach. Potwierdzone objawy: L2 trzyma jedną pozycję; polityki pozycji wyczerpują K i osiadają na FLAT; na treningu M1 tylko nieznacznie (f4_h120) albo wcale (f0.5_h0 z kolumną budżetu) przewyższa stałą pozycję. | Wykluczone są konkretne rozwiązania, nie mamy pełnej diagnozy. Nierozstrzygnięte pozostają m.in. rozdzielenie wpływu wag i targetu, wpływ pojemności modeli i zakres informacji nieobecnej w cechach. |
| Czy front Pareto dał praktyczny wybór Oracle'a z dobrze naśladującym Studentem? | Fronty i kolana zostały policzone, ale nie wskazały takiej pary. Dobre Y prostych LGBM mogło pochodzić z utrzymania jednej pozycji. | Formalnie policzony front ekonomiczny nie jest dowodem, że Student nauczył się zachowania danego Oracle'a. |

Źródła: `reports/simple_students_v1_20261110.md`, `reports/simple_students_v2_pilot_20261110.md`,
`reports/l2_own_states_pilot_20261111.md`, `reports/student_target_pilot_20261111.md` i niniejszy raport.

Seria targetów / imitacji jest zamknięta decyzją użytkownika.
<!-- manual:end -->
