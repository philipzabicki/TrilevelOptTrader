# L2 uczony również na własnych stanach — pilot 30 minut (kontrakt, 2026-11-11)

Instrukcja `TRILEVELOPTTRADER_L2_WLASNE_STANY_30MIN_20261111.md`. Config (zamrożony przed wynikami):
[`configs/l2_own_states_pilot.json`](../configs/l2_own_states_pilot.json). Kod: `src/trilevel_v1/students/ownstates.py`
(rollout, plan próbki, zapytania, watchdog, refit, replay) i `report_own.py`. Testy: `tests/test_l2_own_states.py`
(+ istniejące `tests/test_mtm_terminal.py`, `tests/test_students_v2.py`). Skrypt `scripts/run_l2_own_states.ps1`.
Raport [`reports/l2_own_states_pilot_20261111.md`](../reports/l2_own_states_pilot_20261111.md). Wyniki (poza gitem)
`data/results/students/l2_own_states/<run_id>/`.

Kontrakt dotyczy wyłącznie tego nowego runu. Wyniki v1 / v2 (w tym B `PARTIAL_BUDGET_LIMIT`, C `SKIPPED_B_PARTIAL`)
pozostają historyczne i nie są zmieniane; wyczerpany limit nauczyciela B v2 nie jest otwierany ponownie, brakujące
wyceny f16 nie są wznawiane.

## 1. Zakres i zgoda

- Oracle'e `f0.5_h0`, `f4_h120` (stała kolejność), tylko ich zamrożone BASE+ (kampania `d511f4fafd7e`, stany
  generatorów kontynuowane przez 1 sierpnia bez resetu).
- Model i punkt odniesienia: zapisany L2 (LightGBM-15, trzy głowy CLOSE / TO_LONG / TO_SHORT, KEEP = 0) z etapu B v2
  (run `107aab04d0db`). Nowy model **L2_own_states** różni się wyłącznie danymi treningowymi i ich wagami źródłowymi.
- Jedna runda, do 1000 stanów na Oracle'a, jeden refit na Oracle'a; brak drugiego rolloutu, kolejnych rund, HPO,
  nowych modeli / Oracle'i, ponownego fitu generatorów i handlu live.
- Instrukcja znosi dla tego runu bramkę C v2 („B kompletne i mediana pi0 − L2 > 0”); nie wymaga domknięcia f16.
- Priorytet: PnL netto holdoutu w semantyce `mtm_v2`. Ujemny PnL jest poprawnym wynikiem.

## 2. Czas, holdout, semantyka

Calibration 2025-03-22 10:48 … 2026-08-01 (istniejąca partycja, własne K_calibration: 248 dla f0.5_h0, 1986 dla
f4_h120); rozgrzewka = pierwsze 43 200 minut (bez przykładów); trening i zbieranie stanów … 2026-08-01; ocena
2026-08-01 … 2026-11-03 (94 dni, FLAT / 10 000 USDC, K_eval 47 / 376). Holdout był oglądany i jest użyty ponownie za
zgodą użytkownika — **ocena porównawcza, nie niezależny test**. Żadne zapytanie Oracle'a ani fit nie widzi danych
≥ 2026-08-01; na holdoucie brak etykiet, poprawek nauczyciela i aktualizacji modelu. `mtm_v2` bez zmian: koniec okresu
to wycena (close[L]), bez zamknięcia i bez hipotetycznej opłaty; h_min wiąże tylko rzeczywiste zamknięcia /
odwrócenia.

## 3. Rollout i stan Studenta

Baseline prowadzi własne konto na calibration: FLAT / 10 000 na początku, wymuszone KEEP w wierszach t < 43 200 (fill na
open ≤ 43 200 zablokowany), potem decyduje sam (niezmieniony kernel `policy.run_policy`), K_calibration globalny.
Stan przykładu = stan **przed** bieżącą akcją po należnych fillach (`oracle_action_targets.reference_states` listy
transakcji Studenta), sprawdzany bitowo z logiem kernela (strona, wykorzystany budżet, gotówka, hold, kody
legalności po rozgrzewce). Zapisywane: czas, side, q, entry_idx, cash, used / remaining K, pozostały hold, kontekst.

## 4. Próbka (zamrożona przed zapytaniami)

Kandydaci: wiersze po rozgrzewce z t + 1 ≤ L, KEEP legalne i co najmniej jedna legalna alternatywa. Seed 37 +
crc32(oracle_id). 500 stanów równomiernie po osi czasu (losowy offset), 250 z otwartym LONG i 250 z otwartym SHORT
(round robin po 16 warstwach: kwartyle wieku pozycji × 4 równe odcinki czasu, permutacja w warstwie), duplikaty
pominięte, wolne miejsca z pierwszej reguły, maks. 1000; mniej kandydatów → wszyscy. Kolejność: van der Corput w
strumieniach (równomierne + uzupełnienie, LONG, SHORT), przeplot U, L, U, S; pierwsze 32 stany = próbka kosztu (część
planu). Plan stanów i zapytań (`sample_plan.parquet`, `query_plan.parquet`, `sample_plan.json`) zapisany przed
pierwszym zapytaniem. To celowo dobrana mieszanka do uczenia, nie bezstronna próba do pomiaru PnL.

## 5. Wyceny

Dla każdego stanu: KEEP i każde inne legalne działanie, wymuszone teraz, potem optimum Oracle'a do końca calibration
(`mtm_v2`) z odziedziczonymi cash / q / entry / hold / remaining K (`oracle_action_targets._query_of` na stanie
Studenta). Bez kopiowania Q z wiersza nauczyciela i bez `Q_ref = G*`. Silnik: `oracle_bnb.run_queries` na granicach
`oracle_relaxed` z pasmem warstw wokół **pozostałego budżetu Studenta** r_S(t) (f0.5_h0: wszystkie warstwy 0..K;
f4_h120: −352 / +32); poza pasmem ważne, luźniejsze granice (warstwa powyżej / Lagrange) — wynik nadal dokładny,
liczba zapytań poza pasmem raportowana. Zapytanie, w którym pozostały budżet r0 ≥ maksymalnej liczby otwarć możliwej do końca
(fill ≤ L co ≥ h_eff), ma wartość bez limitu (budżet nie może wiązać) i jest liczone na granicach `unlimited`
(K = None) — dokładna redukcja, wybór zapisany w zamrożonym planie (kolumna `engine`), test vs pełny przegląd. Kryterium dokładności jak w zweryfikowanym kontrakcie nauczyciela: status
OK, wartość > 0, log(hi / lo) ≤ 1e-9; inaczej INTERVAL / ERROR / TIMEOUT / PENDING (nigdy target). Q i różnice w
float64. Cache tylko dla identycznego pełnego klucza (stan + scope + kod); w planie duplikaty liczone raz.

Stan wchodzi do fitu tylko z kompletem dokładnych ocen KEEP i wszystkich legalnych działań. Target
A(s, a) = Q_log(s, a) − Q_log(s, KEEP); nielegalne = null.

## 6. Mieszanina 50 / 50 i refit

N_H = wiersze nauczyciela baseline'u (z k ≥ 1), N_S = kompletne własne stany, k_i = liczba targetów poza KEEP.
w_H = 0,5 / k_i, w_S = 0,5 · (N_H / N_S) / k_i; suma wag = N_H / 2 na źródło, łącznie N_H (jak baseline z 1/k), bez
normalizacji per głowa. Kontekst nauczyciela z referencji nauczyciela, własnych stanów — z konta Studenta. N_S = 0 →
`NO_COMPLETE_OWN_STATES` (bez refitu). Parametry LightGBM = zapisane parametry baseline'u (sprawdzane), fit od zera raz
na Oracle'a; kontrola: ta sama ścieżka fitu na samym H z wagami 1/k odtwarza drzewa zapisanego baseline'u.

## 7. Limity (trwałe)

1800 s czasu produkcyjnego łącznie i 32 GB RAM całego drzewa procesów; po 900 s na Oracle'a (pierwszy nie zużywa
czasu drugiego), 120 s rezerwy na refit / ocenę / zapis w oknie każdego Oracle'a; do 2000 stanów i 6000 prób wycen
(z nieudanymi i retry). Porcje ≤ 16 zapytań, timeout porcji ≤ 60 s (i ≤ pozostałe okno); watchdog w procesie
nadzorującym zabija drzewo workera (timeout porcji, termin Oracle'a, zegar, RAM), przerwana porcja = próby ze
statusem TIMEOUT / KILLED; jedna ponowna próba na zapytanie po pierwszym przebiegu (overflow: lista żywych pozycji
32 768; porcje po 4); po pierwszym przekroczeniu timeoutu porcji retry danego Oracle'a kończy się (każde zabicie to
restart workera ≈ 2,5 min dla f4_h120). Zegar kumulowany po wznowieniach i nigdy nie otwierany ponownie; zmiana kodu lub configu po zamrożeniu planu =
nowy run. Statusy: `COMPLETE` (cała zamrożona próbka kompletna), `PARTIAL_SAMPLE` (model na mniejszym N_S),
`PARTIAL_BUDGET_LIMIT` (brak modelu z powodu limitu), `NO_COMPLETE_OWN_STATES`, `CHECK_FAILED`, `ERROR`.
