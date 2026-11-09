# Generatory cech v4 — wyniki: ocena z trzema przesunięciami, koszty, kolejność, optymalizatory

Commit bazowy `8d3aead`, metryka `setgain-shift4-1.0/setgain-3.0/adv-sq-minute-1.0/ref-hgb-3.0/corr-hist-3.0`, config v4.0. Kontrakt: [`docs/feature_generators_contract.md`](../docs/feature_generators_contract.md) §18–§24. Szczegóły: [koszty](feature_generators_v4_costs.md), [stan i wydajność](feature_generators_v4_status_20261109.md), [eksport](featgen_v4_export/).

## Wnioski prostym językiem

- **Co jest wolne:** najdroższe pełne oceny to RP (1.73 s na ocenę przy 8 workerach) i VP (0.94 s), najtańsze MA (0.21 s). Kolejność od najwolniejszego: RP > VP > ADX > MACD > CHAIKIN > KC > BB > STOCH > MA. Czas VP i RP to głównie generator (cztery horyzonty) plus biny 28 kolumn × 4 warianty; dla prostych wskaźników dominują korekty, z których duża część jest dokładnie odtwarzana z kontroli.
- **Ile konfiguracji mieści się w czasie** (jedno study na 8 workerach, mediana obu Oracle'i, bez narzutu optymalizatora; równoległe study dają 1,3–1,6× więcej): przy 30 min na generator i BASE: RP ≈ 1050, VP ≈ 1953, ADX ≈ 3841, MACD ≈ 6148, CHAIKIN ≈ 7279, KC ≈ 7283, BB ≈ 7200, STOCH ≈ 7819, MA ≈ 8937. 10 min daje około 1/3, a 60 min około 2× tyle (tabela w raporcie kosztów, także dla większego BASE+).
- **Która metoda jest lepsza: brak rozstrzygnięcia.** Porównanie optymalizatorów wstrzymano na polecenie użytkownika po 9 pełnych study (f4_h0, seed 37: MA, MACD, BB × 3 metody) i jednym przerwanym; jeden seed nie wystarcza do wniosku. Stan, pomiary wydajności (CPU, równoległe study, RAM, GPU) i mniejszy plan: [raport statusu](feature_generators_v4_status_20261109.md).
- **Gdzie brakuje dowodów:** rekomendacja metody per generator; większy BASE+ w porównaniu metod; drugi Oracle w porównaniu metod. score_v4 może być dopasowany do trzech stałych przesunięć (rozkład kontroli na szumie niżej).

## Kontrole score_v4 na danych development (BASE)

| Oracle | kontrola | n | udział score_v4 > 0 | mediana | p90 | max |
| --- | --- | --- | --- | --- | --- | --- |
| f4_h0 | copies_exact | 15 | 0% | 0 | 0 | 0 |
| f4_h0 | copies_set | 15 | 0% | 0 | 0 | 0 |
| f4_h0 | noise_iid_single | 30 | 0% | 0 | 0 | 0 |
| f4_h0 | noise_iid_set28 | 8 | 0% | 0 | 0 | 0 |
| f4_h0 | random_walk_single | 15 | 0% | -0.005753 | -0.003351 | -0.001889 |
| f4_h0 | random_walk_set28 | 6 | 17% | -0.008789 | -0.002848 | 0.002128 |
| f4_h0 | shifted_base_set | 6 | 0% | -0.004563 | -0.002129 | -0.00107 |
| f4_h120 | copies_exact | 15 | 0% | 0 | 0 | 0 |
| f4_h120 | copies_set | 15 | 0% | 0 | 0 | 0 |
| f4_h120 | noise_iid_single | 30 | 0% | 0 | 0 | 0 |
| f4_h120 | noise_iid_set28 | 8 | 0% | 0 | 0 | 0 |
| f4_h120 | random_walk_single | 15 | 13% | -0.008392 | -2.35e-04 | 0.002591 |
| f4_h120 | random_walk_set28 | 6 | 17% | -0.01511 | 2.96e-04 | 0.002656 |
| f4_h120 | shifted_base_set | 6 | 17% | -0.003189 | 6.21e-05 | 7.33e-04 |

- f4_h0: znana zależność (score_v4 przy szumie k = 0,5 … 32): 0.5: 0.1728, 1: 0.06587, 2: 0.01378, 4: 4.12e-04, 8: 0, 16: 0, 32: 0; monotoniczna: True. Kopie BASE: s0 zawsze 0 (True), maks. score_v4 kopii 0 (≤ 0 z konstrukcji). Powtórzenie identyczne: True.
- f4_h120: znana zależność (score_v4 przy szumie k = 0,5 … 32): 0.5: 0.2254, 1: 0.1226, 2: 0.03943, 4: 0.009422, 8: 2.44e-04, 16: 0, 32: 0; monotoniczna: True. Kopie BASE: s0 zawsze 0 (True), maks. score_v4 kopii 0 (≤ 0 z konstrukcji). Powtórzenie identyczne: True.

Nie wymagam, żeby każda losowa kolumna miała score_v4 ≤ 0. Pokazuję rozkład. Dodatni score_v4 szumu oznacza, że w tej skończonej próbie s0 przewyższył wszystkie trzy przesunięte oceny; optymalizator przeszukujący setki konfiguracji może trafić taki układ. Dlatego dochodzi potwierdzenie z innymi przesunięciami na innym bloku.

## Testy

`tests/test_featgen_v4.py`: wzór score_v4 i znak dla minimalizacji (GA), generator uruchamiany raz na konfigurację, a cztery oceny dotyczą tego samego zestawu; przesunięcie całej grupy bez zmiany BASE+/targetów/masek; stałe przesunięcia między kandydatami i metodami, osobne dla potwierdzenia; powtarzalność, ujemne wyniki bez obcinania, brak premii przy s1..s3 < 0; rozdzielenie zakresów cache (Oracle, BASE+, referencja/metryka, przesunięcia); restart w połowie partii i w trakcie czterech wariantów daje te same parametry i score (trzy metody); pełne 28 kolumn RP; brak odczytu danych od 2026-08-01; szybka korekta i binning bitowo równe v3.

## Czego ten etap nie robi

- Nie trenuje Studentów, nie liczy PnL i nie handluje. score_v4 nie jest wynikiem tradingowym.
- Nie uruchamia sekwencyjnego fitu 25 Oracle'i. Config `fit_v4` zawiera kolejność i budżety 10/30/60 min z pomiaru kosztów; metody per generator czekają na porównanie. Sterownik `featgen/search4.py` istnieje, ale nie był uruchamiany ani testowany.
- Nie czyta holdoutu (2026-08-01 … teraz). Wyniki v3 z odczytem holdoutu pozostają nieobowiązujące.