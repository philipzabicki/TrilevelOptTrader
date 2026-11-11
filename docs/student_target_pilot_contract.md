# Pilot: pięć sposobów uczenia na wyniku Oracle'a — imitacja (kontrakt, 2026-11-11)

Instrukcja `TRILEVELOPTTRADER_TARGETY_IMITACJA_PILOT_45MIN_20261111.md`. Config (zamrożony przed wynikami):
[`configs/student_target_pilot_20261111.json`](../configs/student_target_pilot_20261111.json). Kod:
`src/trilevel_v1/students/tp_exec.py` (wspólny wykonawca), `tp_metrics.py` (jeden moduł metryk), `tp_labels.py`
(etykiety / wagi / próbka M4), `tp_models.py` (modele i straty), `tp_run.py` (nadzorca, etapy, zegar), `tp_report.py`.
Testy `tests/test_student_target_pilot.py`. Skrypt `scripts/run_student_target_pilot.ps1`. Raport
[`reports/student_target_pilot_20261111.md`](../reports/student_target_pilot_20261111.md), tabela
`reports/tables/student_target_pilot_20261111.csv`. Wyniki (poza gitem) `data/results/students/target_pilot/<run_id>/`.

## 1. Zakres i nadrzędne uzgodnienia

- Cel: czy zmiana reprezentacji targetu lub sposobu uczenia poprawia **odtwarzanie zachowania istniejącego
  Oracle'a**. Główne kryterium tego pilota to imitacja; PnL jest raportowany, nigdy nie służy do wyboru konfiguracji,
  bramek ani checkpointu M5. W zakresie tego pilota zastępuje to zapisy AGENTS.md wskazujące PnL jako główne kryterium.
- Oracle zna całą przyszłość i zakłada idealną dalszą kontynuację — to prawidłowa definicja nauczyciela. Bez zmian:
  f, h_min, K, optymalna referencja, długość wiedzy Oracle'a, koszty, lewar, dane, feature-fit, wycena (`mtm_v2`),
  okresy. Bez kroczącego Oracle'a, siatki decyzji, nowego ε i bez kolejnej rundy pilota własnych stanów.
- Macierz (zamrożona): f0.5_h0 — L2_SAVED, M1_POSITION, M2_ACTION_RANK, M3_NEXT_EVENT, M4_DELAY_AUX, M4_CONTROL,
  M5_ROLLOUT, M5_CONTROL; f4_h120 — L2_SAVED, M1, M2, M3. Bez BASE, nowych seedów, HPO, innych Oracle'i.
- Okres 2026-08-01 … 2026-11-03 był oglądany: wynik to porównanie na oglądanym okresie, nie niezależny test.

## 2. Dane, referencje, etykiety

Trening `[2025-04-21 10:48, 2026-08-01)` (po 43 200 minutach rozgrzewki cech), kalibracyjna referencja v2
`ref_calibration_<o>` (optymalizowana tylko do 1 sierpnia; nigdy prefiks `full`). Ocena `[2026-08-01, 2026-11-03)`
względem `ref_eval_<o>` (FLAT / 10 000, K_eval). K_calibration / K_eval / h_min: f0.5_h0 248 / 47 / 0, f4_h120
1986 / 376 / 120 (sprawdzane z planem v1, partycją nauczyciela i referencjami przy zamrożeniu planu). BASE+ każdego
Oracle'a z kampanii `d511f4fafd7e`, stany przez 1 sierpnia bez resetu.

Stan referencji w wierszu t = `oracle_action_targets.reference_states` (fille na open ≤ t). Etykiety (nigdy cechy):

- `p*_t` = strona referencji w wierszu t + 1 (po fillu decyzji z close t), wiersze t ∈ [warm, L − 1]; wiersze utrzymania
  bez alternatywy też (kierunek znany). Wagi M1: każdy maksymalny odcinek stałej `p*` ma równą masę (1 / n_j, średnia 1).
- `a*_t` = akcja referencji na wierszach decyzyjnych tabeli nauczyciela v2 z ≥ 2 legalnymi akcjami; sprawdzone:
  legalność, status `EXACT_REFERENCE`, wszystkie legalne Q_log ≤ G* + 1e-9. Grupy wag M2: każda rzeczywista zmiana
  osobno, każdy blok KEEP między zmianami osobno; w = 1 / (użyte wiersze grupy), średnia 1.
- M3: `d_t` = minuty do najbliższej decyzji zmiany (0 = zmiana w t); klasy NOW / SOON5 / SOON15 / SOON60 / NONE60;
  tylko wiersze z pełnymi 60 minutami w decyzjach kalibracji (koniec danych = cenzurowanie, nie zdarzenie); wagi
  czasu 1 / liczność klasy (obecnej), strona następnego zdarzenia (po fillu) na wierszach d ≤ 60, każde zdarzenie
  równa masa.
- Wiersze = minuty (siatki ciągłe, sprawdzane w przygotowaniu); L = n − 1 w obu okresach.

## 3. Wspólny wykonawca

`tp_exec.run_position` (Numba) z legalnością identyczną z `policy.run_policy` (te same `_open_reason` / `_qty`,
kody powodów; test równości z wektorowym `oracle_action_targets.legality`): żądana strona = własna → KEEP; FLAT w
pozycji → CLOSE; inna strona → otwarcie / odwrócenie; nielegalna zmiana → KEEP z zapisanym powodem (nigdy legalny
CLOSE zamiast nielegalnego odwrócenia). M2 = `policy.run_policy_soft` (legalny argmax 4 logitów z kontekstem L2
własnego konta, remisy KEEP, CLOSE, TO_LONG, TO_SHORT). Każda minuta, fill na open t + 1, bez siatki, cooldownu i
wymuszania liczby transakcji. Księgowanie `replay.py` (`mtm_v2`, bez zamknięcia na końcu i fikcyjnej prowizji);
gotówka kernela = kontrola krzyżowa. Odtworzenie referencji z `p*` przez wykonawcę daje dokładnie jej transakcje
(kontrola przygotowania na obu okresach).

## 4. Modele

- **M1**: LightGBM multiclass CE (3 klasy, 500 iteracji = 1500 drzew), tylko rynkowy BASE+, wagi odcinków; nastawy
  lgbm15 v1 z nadpisaniem (15 liści, głębokość 4, lr 0,03, min_data_in_leaf 1000, λ2 10, λ1 0, max_bin 63, seed 37,
  deterministic, force_row_wise, bez baggingu / feature_fraction, bez early stopping).
- **M2**: LightGBM 4 logity (375 iteracji = 1500 drzew), własny objective
  `ell = mean_{a legalne ≠ a*} softplus(z_a − z_a*)`, gradienty +p / −p, diagonalne hessiany p(1 − p) (przybliżenie
  pełnego hessianu pary), suma / liczba porównań, wagi w gradientach; nielegalne 0. Wejście: BASE+ + kontekst L2
  (is_long, is_short, hold_left, budget_rate) — w treningu z referencji, w ocenie z własnego konta. Nie jest to pi0.
- **M3**: LightGBM czasu (5 klas, 200 iteracji) i strony (3 klasy, 166 iteracji), BASE+; reguła: argmax czasu = NOW
  → argmax strony jako żądana pozycja, inaczej KEEP.
- **M4 / M4_CONTROL** (f0.5_h0): sieć NumPy float64, tanh(32) współdzielona, 3 logity pozycji + 3 wyjścia D; Xavier
  seed 37, Adam (0,001; 0,9; 0,999; 1e-8), clip normy 5, L2 wag 1e-4 (0,5·λ·ΣW²), 3 epoki, partia 4096, przetasowanie
  seed 37, partia pomocnicza 64 (cykliczna, stała permutacja, bez zużycia RNG głównych partii). L = Σ w·CE / B +
  λ·L_aux, λ = 0,1 (M4) / 0 (kontrola; identyczna kolejność partii — test). `u_d = log1p(D_d / b_d)`,
  `b_d = max(q90(D_d > 0), 1e-9)`; L_aux = średnia po aktywnych horyzontach z ważonego MSE (równy udział przedziałów
  czasu próbki).
- **M5 / M5_CONTROL** (f0.5_h0): liniowe 3 wyniki na standaryzowanym BASE+. Kontrola: ważona regresja softmax
  (wagi M1), L2 α = 1e-4 bez biasów, L-BFGS od zera, maxiter 100, gtol 1e-8 (sklearn nie jest zainstalowany w venv;
  deterministyczny L-BFGS zastępuje przykładowy SGDClassifier). M5: antytetyczna ES — 12 generacji × 32, σ = 0,25·s0
  (gen. 1–6) / 0,10·s0 (7–12), s0 = max(RMS(θ kontroli po wycentrowaniu), 0,1), elita 8, środek = 0,5·stary +
  0,5·średnia elity, ponowne centrowanie; oceniany każdy środek; ≤ 416 pełnych przebiegów; najlepszy wg treningowego
  J (remisy: L_position, mniej nadmiarowych zdarzeń, starszy indeks), kontrola = kandydat 0. Fitness = własny pełny
  przebieg treningowy (FLAT / 10 000 po rozgrzewce, K_calibration bez resetu) vs oryginalna referencja kalibracyjna.
  Generacja startuje tylko, jeśli zmieści się w czasie etapu minus 60 s rezerwy (inaczej `BUDGET_STOPPED`).

## 5. M4 — koszt zwlekania

`D_t(d) = G*_log − Q_log(KEEP przez d minut, potem optimum Oracle'a do końca kalibracji)`, d ∈ {5, 15, 60}, ze stanu
referencji (q, gotówka, wiek pozycji, niewykorzystane K przeniesione; bez resetu K; bez opłaty za czekanie). Zapytanie
`oracle_bnb` kind 0 / 2 z `t0 = t + 1 + d` (d = 1 to zapytanie KEEP z `_query_of`; test vs pełny przegląd z fundingiem
i budżetem). Gdy referencja sama nie składa zleceń w decyzjach t … t + d − 1, ograniczone optimum = G* dokładnie
(D = 0 bez zapytania, status `EXACT_REFERENCE`). Próbka zamrożona w `plan.json` / `m4_sample_plan.parquet` przed
zapytaniami: 8 równych przedziałów kwalifikujących się wierszy (t + 61 ≤ L), w każdym do 32 unikalnych wierszy
z {zmiana + offset, offset ∈ {0, −5, −15, −60}} (permutacja seed 37), reszta równomiernie po czasie; nigdy według D.
Granice relaksacji wszystkich warstw 0..K. Partie ≤ 8 zapytań, timeout 20 s, zapis po każdej partii, watchdog;
≤ 6144 pierwszych prób + 2048 ponowień (ponowienie raz, overflow / timeout, lista żywych 32 768), łącznie ≤ 8192.
Dokładne tylko: status OK, wartość > 0, log(hi / lo) ≤ 1e-9; reszta = status i maska (nigdy D = 0). Ujemne D w
granicach 1e-9 zerowane z zapisem, poza nimi = błąd. < 128 kompletnych stanów lub < 5 z 8 przedziałów →
`INSUFFICIENT_LABELS`; częściowe → `PARTIAL_LABELS`. Na holdoucie D nie jest liczone ani podawane modelowi.

## 6. Metryki (jeden moduł `tp_metrics`)

Na każdej minucie okresu (wiersze ≤ L), strona po fillach na open tej minuty, własny replay Studenta vs referencja:
`L_position` = średnia po klasach referencji obecnych z udziału minut, w których Student ma inną stronę; dokładność
minut dodatkowo. Zdarzenia = przejścia strony między kolejnymi minutami (odwrócenie = jedno przejście, typ (przed, po));
bez końcowego CLOSE. Dopasowanie jeden-do-jednego per typ, dwa wskaźniki (maksymalne dla symetrycznego okna; test vs
pełne dopasowanie dwudzielne): EXACT (ta sama minuta), TOL5 (≤ 5 minut); precision / recall / F1, opóźnienie podpisane,
pominięte / nadmiarowe. F1 = 1 gdy brak zdarzeń po obu stronach, 0 gdy po jednej. `J = 0,5·L_position +
0,5·(1 − F1_TOL5)`. Sygnał względem L2_SAVED: ΔJ ≤ −0,02 i żaden składnik gorszy (1e-12); M4 także vs M4_CONTROL,
M5 vs M5_CONTROL. Fitness M5 używa tego samego modułu na wierszach od końca rozgrzewki.

## 7. Budżet i wykonanie

2700 s zegara całego drzewa procesów i 32 GiB RAM, kumulowane po wznowieniach, nigdy nie otwierane ponownie.
Etapy ze stałymi limitami (bez przenoszenia oszczędności): przygotowanie 300 s, M1–M3 450 s na Oracle'a, M4 600 s
(≤ 360 s granice + zapytania), M5 600 s, dokończenie 300 s. Nadzorca (`tp_run.supervise`) w osobnym procesie nalicza
czas etapu z `inflight.json` i zabija drzewo workera przy limicie zegara, RAM, etapu lub timeoucie partii; zabity etap =
`BUDGET_STOPPED`, pozostałe etapy działają dalej. Domyślne CLI = status; `--run` uruchamia / wznawia tylko niewyczerpany
plan; po limicie lub ukończeniu „budget not reopened”. Zmiana kodu / configu po zamrożeniu planu = nowy pod-run
z pozostałym wspólnym limitem. Statusy wariantów: `COMPLETE`, `INVALID` (błąd techniczny / kontrola — nie zła
skuteczność metody), `INSUFFICIENT_LABELS`, `BUDGET_STOPPED`, `NOT_RUN`.

Przed zamrożeniem: testy jednostkowe i jeden techniczny smoke (scratch, ≤ 90 s, ≤ 6 zapytań), poza zegarem
produkcyjnym; raportowane osobno.
