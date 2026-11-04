# Populacja Oracle V1 — osobne cechy i Studenci, Pareto i kolano (walidacja + test końcowy)

Run key `1237614e8145f18e_41f7afa2_2045955360cca84e_615f4b7bd27e989d` · kod `ce83232+uncommitted-src` · polecenie: `hlhist oracle-population`. Konfiguracja zamrożona przed wynikami walidacji: `configs/oracle_population.json`; kontrakt: [docs/oracle_v1_contract.md](../docs/oracle_v1_contract.md); audyt solvera: [oracle_v1_solver_audit.md](oracle_v1_solver_audit.md).

Przepływ każdego kandydata: `Oracle(φ) → własny feature-fit ψ(φ) → własny Student θ(φ) → replay ekonomiczny OOS`. Wspólne: RAW, mały BASE, kontrakt wykonania, kalendarz, budżet i reguły oceny. Wynik na foldach walidacyjnych służy do **wyboru modelu (model selection)**, nie jest niezależnym testem.

## 1. Status

- Kandydaci w rejestrze: 9; z kompletnym pipeline'em na wszystkich foldach walidacyjnych: 9; pozostałe: brak.
- Wybór zamrożony 2026-11-04T04:25:00+00:00: **O07_edge25bp** (reguła: knee; status kolana: knee; front: O00_ref, O07_edge25bp, O08_edge100bp).
- Test końcowy (T, 2026-08-01 – 2026-11-03): status `complete`, uruchomiony raz z zamrożonego wyboru.
- Okres testu nie brał udziału w żadnym wyborze; jego ścieżka cenowa była jednak pokazana opisowo w etapach 3–4 (profil OHLCV, benchmark HOLD), więc nie jest „nigdy nieoglądany”.

## 2. Kalendarz, rejestr, ochrona przed przeciekiem

| fold | rola | start (UTC) | koniec (wył.) |
|---|---|---|---|
| V1 | validation | 2026-04-01T00:00:00Z | 2026-05-01T00:00:00Z |
| V2 | validation | 2026-05-01T00:00:00Z | 2026-06-01T00:00:00Z |
| V3 | validation | 2026-06-01T00:00:00Z | 2026-07-01T00:00:00Z |
| V4 | validation | 2026-07-01T00:00:00Z | 2026-08-01T00:00:00Z |
| T | final_test | 2026-08-01T00:00:00Z | 2026-11-03T00:00:00Z |

- Trening rozszerzany od 2025-03-22 10:48 do startu foldu; walidacja wewnętrzna = ostatnie 30 dni treningu. Oracle jest regenerowany na każdym dozwolonym prefiksie z własnym zamknięciem terminalnym: etykiety inner-train z horyzontu kończącego się na starcie inner-val, etykiety treningu końcowego i punktacji inner-val z horyzontu kończącego się na starcie foldu. Żadna ścieżka globalna nie jest cięta; `label_dependency_end` każdej etykiety ≤ start ocenianego okna, więc dodatkowy purge nie jest potrzebny.
- Cechy są causalne (tylko świece ≤ t i settlementy ≤ koniec minuty t; okno przerywa luka). Selekcja cech, liczba iteracji modelu i próg τ są dobierane wyłącznie na inner-train/inner-val danego foldu.
- Każde okno oceny to osobne konto 10 000 USDC (start FLAT, zamknięcie terminalne na końcu okna); foldy uśredniane w log(E/E0), nie sumowane jako jeden rachunek.
- Rejestr (9): `O00_ref`, `O01_hold5`, `O02_hold15`, `O03_hold60`, `O04_hold240`, `O05_vfee5bp`, `O06_vfee20bp`, `O07_edge25bp`, `O08_edge100bp`. Seed 37 (brak wcześniejszej konwencji), seed zadania z trwałego identyfikatora (oracle, fold). Krok 5 (tolerancje/near-optimal) nie był uruchamiany.

## 3. Wyniki walidacji (średnie z foldów V1–V4)

X — hindsight Oracle na oknie foldu (replay ekonomiczny); Y — causalny Student po własnym feature-fit; Y_BASE — Student na samym BASE z targetem tego samego Oracle'a. Wszystkie w log(E/E0) na koncie 10 000 USDC; FLAT = 0 (zero kosztów).

| oracle | X hindsight | Y Student | Y BASE | Y − BASE | σ(Y) foldy | foldy Y>0 | transakcje Studenta | MDD Studenta | prowizje [USDC] | funding [USDC] | obrót ×E0 | ekspozycja | transakcje Oracle'a |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O00_ref | 6.902 | -1.085 | -0.469 | -0.616 | 0.657 | 0 | 1 248.750 | -0.583 | 6 055.137 | -0.089 | 1 345.586 | 0.048 | 4 131.750 |
| O01_hold5 | 6.306 | -1.818 | -0.714 | -1.105 | 0.398 | 0 | 2 070.250 | -0.824 | 8 416.615 | -0.411 | 1 870.359 | 0.076 | 3 017.000 |
| O02_hold15 | 5.104 | -2.559 | -1.477 | -1.082 | 0.240 | 0 | 2 892.500 | -0.921 | 9 387.496 | -0.002 | 2 086.110 | 0.129 | 1 635.250 |
| O03_hold60 | 3.291 | -2.432 | -1.377 | -1.055 | 0.057 | 0 | 2 708.500 | -0.912 | 9 186.856 | 0.138 | 2 041.524 | 0.181 | 529.000 |
| O04_hold240 | 1.840 | -0.945 | -0.098 | -0.847 | 0.232 | 0 | 998.250 | -0.601 | 5 678.003 | -0.306 | 1 261.778 | 0.077 | 140.250 |
| O05_vfee5bp | 5.942 | -3.128 | -2.449 | -0.679 | 0.374 | 0 | 3 548.000 | -0.953 | 9 742.499 | -0.048 | 2 165.000 | 0.199 | 1 611.250 |
| O06_vfee20bp | 3.494 | -2.124 | -1.914 | -0.210 | 0.204 | 0 | 2 331.250 | -0.878 | 8 727.587 | -0.376 | 1 939.464 | 0.185 | 361.250 |
| O07_edge25bp | 4.989 | -0.908 | -0.236 | -0.672 | 0.395 | 0 | 1 044.000 | -0.566 | 5 860.721 | 0.058 | 1 302.382 | 0.050 | 1 111.000 |
| O08_edge100bp | 2.264 | -0.160 | -0.063 | -0.097 | 0.258 | 0 | 171.000 | -0.122 | 1 181.419 | -0.409 | 262.538 | 0.009 | 166.750 |

Cechy wybrane przez feature-fit (osobno dla każdego Oracle'a i foldu):

| oracle | V1 | V2 | V3 | V4 | śr. zysk probe [nat] |
|---|---|---|---|---|---|
| O00_ref | ret_2, rng_15, ret_3, ret_120 | ret_3, rng_15, rng_60, ret_2 | ema_10, ret_2, rng_60, ret_3 | ret_3, ema_10, ret_2, ret_720 | 0.013 |
| O01_hold5 | ret_3, rng_15, ret_2 | ret_3, rng_15, ema_120, ret_2 | ema_10, ret_2, rng_15, ret_3 | ret_3, ema_10, ret_2, rng_15 | 0.015 |
| O02_hold15 | rng_15, ret_30, rvr_15_240, ret_10 | rng_15, ret_30, ret_10, rng_60 | rng_15, ret_30, ema_10, ret_2 | rng_15, ret_30, ema_10, ret_3 | 0.018 |
| O03_hold60 | rng_60, ret_120, fund_last, ret_10 | rng_60, ret_120, rng_1440 | rng_60, rvr_5_60, rng_15, ret_30 | rng_60, ret_720 | 0.035 |
| O04_hold240 | rng_240, ema_480, rng_60 | rng_240, ema_480, rvr_60_1440 | rng_240, ema_30, rvr_60_1440, ema_480 | rng_240, fund_last, ema_120, ema_480 | 0.037 |
| O05_vfee5bp | rng_15, ret_3, ret_2, ema_30 | rng_60, ema_10, rng_15, ret_120 | rng_60, ema_30, rng_15, ret_2 | ema_10, ret_2, ema_30, rng_15 | 0.016 |
| O06_vfee20bp | rng_60, rng_15 | rng_60, rng_1440, ret_240, ema_120 | ema_480, ema_120, rng_60, ema_30 | rng_60, ema_30, rng_15 | 0.022 |
| O07_edge25bp | rng_60, rng_15, ret_3 | rng_60, ema_10, ret_2 | rng_60, ema_30, ret_120, ret_10 | rng_60, rng_15, ret_3, ema_30 | 0.017 |
| O08_edge100bp | rng_60, ema_120, rng_15, rvr_15_240 | rng_240, ret_120, ret_3, rng_1440 | ema_480, ema_120, flow_60 | rng_60, ema_120, ema_480, ret_10 | 0.031 |

Relacja taniego probe do jakości końcowej (Spearman po 36 parach oracle×fold): zysk probe vs zysk logloss pełnego LightGBM na inner-val: 0.95; zysk probe vs przyrost Y (OOS, ekonomiczny): 0.00. Score probe nie jest zyskiem strategii.

![XY](figures/oracle_population/01_population_xy.png)

![Foldy](figures/oracle_population/02_population_folds.png)

## 4. Pareto i kolano

Front (max X i max Y): O00_ref, O07_edge25bp, O08_edge100bp. Reguła z configu: min-max na punktach frontu, odległość od odcinka łączącego skrajne punkty, próg 0,05. Wynik: **knee**, kolano `O07_edge25bp`; wybór: `O07_edge25bp` (knee).

Odległości punktów frontu: O00_ref 0.000, O07_edge25bp 0.157, O08_edge100bp 0.000

| wariant wrażliwości | front | kolano | status |
|---|---|---|---|
| zscore | O00_ref, O07_edge25bp, O08_edge100bp | O07_edge25bp | knee |
| simple_returns | O00_ref, O07_edge25bp, O08_edge100bp | O07_edge25bp | knee |
| fold_V1 | O00_ref, O08_edge100bp | — | degenerate_front_2_points |
| leave_out_V1 | O00_ref, O07_edge25bp, O08_edge100bp | O07_edge25bp | knee |
| fold_V2 | O00_ref, O07_edge25bp, O08_edge100bp | O07_edge25bp | knee |
| leave_out_V2 | O00_ref, O08_edge100bp | — | degenerate_front_2_points |
| fold_V3 | O00_ref, O08_edge100bp | — | degenerate_front_2_points |
| leave_out_V3 | O00_ref, O07_edge25bp, O08_edge100bp | O07_edge25bp | knee |
| fold_V4 | O00_ref, O07_edge25bp, O08_edge100bp | O07_edge25bp | knee |
| leave_out_V4 | O00_ref, O07_edge25bp, O08_edge100bp | O07_edge25bp | knee |

Kolano nie gwarantuje dodatniej rentowności: porównaj Y z FLAT (0).

## 5. Test końcowy

Wybrany pipeline `O07_edge25bp` dopasowany zamrożoną procedurą na oknie przed testem (cechy: ret_1, ret_5, ret_15, ret_60, rv_15, rv_60, range_1, volz_60, tod_sin, tod_cos, rng_60, ret_1440, rng_15, ema_10; τ = 0.8; iteracje 69), uruchomiony raz na 2026-08-01 – 2026-11-03.

| ścieżka | equity końcowe | log(E/E0) | stopa netto | transakcje | prowizje | funding | max DD | ekspozycja |
|---|---|---|---|---|---|---|---|---|
| Student O07_edge25bp | 136.868 | -4.291 | -0.986 | 4 809 | 9 880.893 | -2.064 | -0.986 | 0.096 |
| Student BASE O07_edge25bp | 829.078 | -2.490 | -0.917 | 2 764 | 9 320.817 | -2.060 | -0.917 | 0.047 |
| Oracle O07_edge25bp (hindsight) | 2.415e+09 | 12.395 | 241 503.515 | 2 797 | 5.034e+08 | -168 428.355 | -0.004 | 0.867 |
| HOLD_LONG (ten sam kontrakt) | 11 928.075 | 0.176 | 0.193 | 1 | 9.993 | -278.094 | -0.138 | 1.000 |
| HOLD_SHORT (ten sam kontrakt) | 8 051.939 | -0.217 | -0.195 | 1 | 9.993 | 278.094 | -0.382 | 1.000 |
| FLAT (ten sam kontrakt) | 10 000.000 | 0.000 | 0.000 | 0 | 0.000 | 0.000 | 0.000 | 0.000 |

## 6. Zasoby

- Zadania walidacyjne: 36; czas zadania mediana 117 s (min 85, max 133); szczyt pamięci procesu mediana 494 MB (max 516 MB); równolegle 6 procesów (spawn) × ≤3 wątki LightGBM.
- Wyniki na dysku (Parquet/JSON, poza git): 0.06 GB w `D:\Cloud\filips19\github\TrilevelOptTrader\data\results\oracle_v1\population\1237614e8145f18e_41f7afa2_2045955360cca84e_615f4b7bd27e989d`; cache cech i tablic rynku: 0.17 GB.
- GPU nie używane: LightGBM CPU na ~1e5 wierszy × ≤14 cech trenuje się w sekundach; wariant GPU niezweryfikowany (brak pomiaru).

## 7. Wnioski z danych

- Y < 0 (gorzej niż FLAT) dla 9 z 9 kandydatów; żaden Student nie ma dodatniego wyniku na żadnym foldzie — dominują prowizje przy setkach–tysiącach transakcji miesięcznie. Kolano wskazuje kompromis na froncie, nie rentowną strategię.
- Feature-fit pogorszył Y względem BASE u 9 z 9 kandydatów, mimo że poprawił logloss: proxy (logloss) jest zgodne z pełnym modelem, ale nie z wynikiem ekonomicznym (§3).
- τ wybrane na inner-val: [0.8] — wartość na górnej granicy zamrożonej siatki we 36 z 36 zadań. Siatka ogranicza regułę wykonania; nie została zmieniona po zobaczeniu wyników (rozszerzenie = nowy, osobno zadeklarowany eksperyment).

## 8. Ograniczenia i pozostałe zadania

- Student to prosty, porównywalny LightGBM z regułą progową; brak histerezy i modeli sekwencyjnych (ESN, interwały) — świadomie poza pierwszym przebiegiem.
- Wyniki zależą od kontraktu (taker tier 0, wykonanie na open, brak płynności) i od 4 miesięcznych foldów walidacyjnych; mała liczba foldów ogranicza wnioski o stabilności.
- Krok 5 rodziny Oracle'ów (tolerancje wejścia/wyjścia, near-optimal) i kombinacje ograniczeń: nieuruchomione.

Figury: 01_population_xy.png, 02_population_folds.png. Tabele: `reports/tables/oracle_population/`.
