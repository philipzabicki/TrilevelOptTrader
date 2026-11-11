# Ostatni test M1: jedna dodatkowa informacja o budżecie — kontrakt (2026-11-11)

Instrukcja: `TRILEVELOPTTRADER_OSTATNI_TEST_M1_BUDGET_20261111.md`. Config `configs/student_position_budget_final_20261111.json`,
kod `src/trilevel_v1/students/pb_final.py` (+ tryb modelu we wspólnym wykonawcy `tp_exec._run_core` / `execute_model`,
`soft.compile_multiclass(..., n_class)`), testy `tests/test_position_budget_final.py`, skrypt
`scripts/run_student_position_budget_final.ps1`, raport `reports/student_position_budget_final_20261111.md`, tabela
`reports/tables/student_position_budget_final_20261111.csv`, wyniki `data/results/students/position_budget_final/<run_id>/`
(poza Git).

## 1. Zakres zamknięty

- Dokładnie dwa nowe fity: `M1_POSITION_BUDGET` dla `f0.5_h0` i `f4_h120`. Kontrole `M1_POSITION` i `L2_SAVED` są
  zapisanymi modelami pilota targetów `b686c9f350af` (kod `1e96e0b`, raport `2ce77c0`) i v2 `107aab04d0db` — bez
  ponownego fitu. Zero zapytań do Oracle'a, bez regeneracji Q, granic, referencji i cech.
- To jest **ostatni** test serii targetów / imitacji. Po nim seria jest zamknięta niezależnie od wyniku: bez kolejnych
  ablation, wag, progów, HPO, własnych stanów, większych modeli i rozszerzenia na rodzinę. Wynik dodatni też nie
  upoważnia do dalszej kampanii.
- Bez limitów minut (decyzja użytkownika: koszt ogranicza mały zakres, nie arbitralne przerwanie). Zegar, limity etapów
  i run pilota nie są przenoszone ani otwierane. Rzeczywiste błędy zatrzymują przebieg; każda ukończona część jest
  atomowym plikiem i jest pomijana przy wznowieniu (modele nie są trenowane ponownie).

## 2. Jedna nowa kolumna

`ctx_budget_rate(t) = (K − used_openings(t)) / max((n_period − t)/1440, 1/1440)` — definicja `policy.run_policy` (L2),
te same indeksy i jednostki. `used_openings(t)` = otwarcia wykonane na openach ≤ t (odwrócenie zużywa jeden slot);
t = bezwzględny wiersz siatki okresu; n_period = wiersze całego okresu (kalibracja łącznie z miesiącem rozgrzewki).
Bez przycinania i normalizacji; po wyczerpaniu K wartość 0.

- **Trening:** kolumny = rynkowy BASE+ M1 w tej samej kolejności + ostatnia `ctx_budget_rate` ze stanu kalibracyjnej
  referencji przed decyzją t (`reference_states(...)["used"]`, K_calibration). Wiersze, etykiety, wagi = M1
  (`tp_labels.position_labels`, wiersze [warm, L−1], wszystkie, nie tylko wiersze decyzji L2). Brak innych pól konta.
- **Własny replay:** wartość z rzeczywistych wcześniejszych otwarć Studenta (`tp_exec._run_core`, `use_model`),
  w każdej decyzji. Funkcja nie dostaje referencji. Każdy wariant ma własne konto.

## 3. Ten sam M1

LightGBM multiclass CE, 3 klasy, 500 iteracji, 15 liści, max_depth 4, lr 0,03, min_data_in_leaf 1000, λ2 10, λ1 0,
max_bin 63, seed 37 i seedy pochodne, deterministic, force_row_wise, bez baggingu / feature_fraction / early stopping
(`tp_models.lgbm_params` + `fit_multiclass` z configu pilota; równość parametrów z zapisanym M1 sprawdzana). Decyzja:
pierwszy argmax FLAT, LONG, SHORT; własna strona → KEEP; nielegalne żądanie → KEEP bez zastępstwa.

## 4. Ocena

- **train:** własne konto od końca rozgrzewki (FLAT / 10 000, K_calibration, bez slotów w rozgrzewce), porównanie z
  oryginalną referencją kalibracyjną na wierszach [warm, L]. L2_SAVED: `ownstates.rollout` (kernel L2 bez zmian, fille
  w rozgrzewce zablokowane), M1: zapisane predykcje → wykonawca z `warm_keep`. Kontrole stałe FLAT / LONG / SHORT.
  To zachowanie na danych uczących, nie walidacja.
- **eval:** start FLAT / 10 000 na 2026-08-01, K_eval, referencja `eval`, bez wymuszonego zamknięcia (`mtm_v2`). Okres
  oglądany (ponowne użycie za zgodą) — porównanie, nie niezależny test. Zapisane M1 / L2: transakcje i metryki
  odtworzone i porównane bitowo z wynikiem pilota.
- Metryki: niezmienione `tp_metrics.imitation` (L_position, accuracy, recall klas = 1 − błąd klasy, EXACT / TOL5,
  J = 0,5·L_position + 0,5·(1 − F1_TOL5), trafione / pominięte / dodatkowe), otwarcia / wyjścia / odwrócenia, dzień
  wyczerpania K (od startu konta) i udział FLAT po nim, PnL / MDD / opłaty / funding (tylko raportowane).

## 5. Rozstrzygnięcie (zamrożone)

- Efekt kolumny: `tp_report.verdict` (SIGNAL = spadek J ≥ 0,02 i żaden składnik gorszy, tol. 1e-12; inaczej
  SMALL_IMPROVEMENT / TRADE_OFF / NO_CHANGE / WORSE_J_TRADE_OFF / WORSE) nowy vs M1_POSITION.
- Sygnał naprawy imitacji per Oracle: na eval SIGNAL vs M1_POSITION **i** vs L2_SAVED **i** trafione zmiany TOL5 > 0.
- Status: `CLOSED_NO_REPAIR` / `CLOSED_SIGNAL_ONE_ORACLE` / `CLOSED_SIGNAL_BOTH_ORACLES`; niekompletne lub technicznie
  błędne porównanie = `TECHNICAL_INCOMPLETE` (nie wynik naukowy).

## 6. Kontrole

Wiersze / y / w / kolumny rynkowe = M1 (hashe, etykiety odtwarzają zapisaną dokładność in-sample M1); budżet treningowy
= `state_left / rem` tabeli nauczyciela; ręczny przykład budżetu (wejście, odwrócenie, wyczerpanie, indeks po
rozgrzewce); kernel vs `Booster.predict(raw_score)` na własnych stanach (1e-12 + 1e-10·|ref|) i ten sam argmax; zapis /
odczyt modelu; zalogowane żądania przez ścieżkę żądań tego samego wykonawcy → te same transakcje i log (jeden
wykonawca, jedna księgowość `replay.py`); budżet w logu = własne konto; brak decyzji w rozgrzewce; h_min i otwarta
pozycja na końcu (testy).

## 7. Zmiana wspólnego wykonawcy

`tp_exec.run_position` deleguje do `_run_core` (jedna pętla legalności / filli). Tryb modelu liczy żądanie w pętli; poza
tym ścieżka jest identyczna. Na danych rzeczywistych zapisany M1 przez nową ścieżkę daje bitowo zapisane transakcje
pilota. Zmiana modułu zmienia klucz kodu planu pilota `b686c9f350af`, więc `tp_run --run` tamtego runu odmawia
(i tak nic by nie liczył — zegar FINISHED); jego wyniki i status są nienaruszone.
