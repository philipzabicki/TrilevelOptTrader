# Generatory cech v4 — kampania zestawów cech per Oracle (`d511f4fafd7e`)

Instrukcja: `TRILEVELOPTTRADER_KAMPANIA_ZESTAWY_CECH_PER_ORACLE_20261109.md`. Specyfikacje i linki: commit `d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6`. Kontrakt §25, config `fit_v4.campaign`, kod `featgen/campaign4.py`, `search4.py`, `study4.py`.

## 1. Wynik: 25 zestawów

Kampania zamknięta: 216/216 etapów (24 Oracle'e × 9 generatorów), 202 800/202 800 poprawnych ocen, 72 etapy przyjęte
(cały zestaw kolumn generatora), 144 pominięte regułą (float64 ranking i potwierdzenie > 0), 0 niestosowalnych; kontrola
`f0_h0` = BASE. Wszystkie 24 zestawy po fitowaniu przeszły kontrole §4; manifest `complete = true`. Dodane kolumny:
od 1 (funl_h240: KC) do 72 (f97.4_h0); RP przyjęty u 19 z 24 Oracle'i.

| Oracle | Status | Przyjęte generatory (kolejność) | Pominięte | BASE | Dodane | Razem | Czas etapów [h] | Weryfikacja | Specyfikacja |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| f0.25_h0 | FITTED | RP → BB | VP, ADX, MACD, CHAIKIN, KC, STOCH, MA | 15 | 29 | 44 | 3.75 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f0.25_h0/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f0.25_h0/stages.csv) |
| f0.5_h0 | FITTED | RP | VP, ADX, MACD, CHAIKIN, KC, BB, STOCH, MA | 15 | 28 | 43 | 3.75 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f0.5_h0/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f0.5_h0/stages.csv) |
| f13.4_h30 | FITTED | RP → MACD → KC | VP, ADX, CHAIKIN, BB, STOCH, MA | 15 | 31 | 46 | 3.53 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f13.4_h30/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f13.4_h30/stages.csv) |
| f16_h0 | FITTED | RP → VP → ADX → MACD → KC → STOCH | CHAIKIN, BB, MA | 15 | 65 | 80 | 4.22 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f16_h0/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f16_h0/stages.csv) |
| f1_h0 | FITTED | RP | VP, ADX, MACD, CHAIKIN, KC, BB, STOCH, MA | 15 | 28 | 43 | 11.39 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f1_h0/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f1_h0/stages.csv) |
| f1_h30 | FITTED | RP → MA | VP, ADX, MACD, CHAIKIN, KC, BB, STOCH | 15 | 29 | 44 | 3.95 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f1_h30/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f1_h30/stages.csv) |
| f2.37_h30 | FITTED | RP → ADX | VP, MACD, CHAIKIN, KC, BB, STOCH, MA | 15 | 33 | 48 | 4.03 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f2.37_h30/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f2.37_h30/stages.csv) |
| f2_h0 | FITTED | RP → KC | VP, ADX, MACD, CHAIKIN, BB, STOCH, MA | 15 | 29 | 44 | 4.02 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f2_h0/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f2_h0/stages.csv) |
| f32_h0 | FITTED | RP → VP → ADX → MACD | CHAIKIN, KC, BB, STOCH, MA | 15 | 55 | 70 | 11.22 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f32_h0/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f32_h0/stages.csv) |
| f4_h0 | FITTED | RP → CHAIKIN → KC → STOCH | VP, ADX, MACD, BB, MA | 15 | 32 | 47 | 3.98 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f4_h0/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f4_h0/stages.csv) |
| f4_h120 | FITTED | VP → ADX → KC | RP, MACD, CHAIKIN, BB, STOCH, MA | 15 | 42 | 57 | 11.15 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f4_h120/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f4_h120/stages.csv) |
| f5.64_h30 | FITTED | RP → VP → ADX | MACD, CHAIKIN, KC, BB, STOCH, MA | 15 | 61 | 76 | 3.99 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f5.64_h30/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f5.64_h30/stages.csv) |
| f6.01_h120 | FITTED | RP → ADX | VP, MACD, CHAIKIN, KC, BB, STOCH, MA | 15 | 33 | 48 | 3.50 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f6.01_h120/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f6.01_h120/stages.csv) |
| f64_h0 | FITTED | RP → VP → ADX → MACD → BB → STOCH → MA | CHAIKIN, KC | 15 | 66 | 81 | 3.42 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f64_h0/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f64_h0/stages.csv) |
| f8_h0 | FITTED | RP | VP, ADX, MACD, CHAIKIN, KC, BB, STOCH, MA | 15 | 28 | 43 | 3.33 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f8_h0/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f8_h0/stages.csv) |
| f97.4_h0 | FITTED | RP → VP → ADX → MACD → KC | CHAIKIN, BB, STOCH, MA | 15 | 72 | 87 | 2.40 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f97.4_h0/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f97.4_h0/stages.csv) |
| funl_h0 | FITTED | RP → VP → ADX → MACD → STOCH → MA | CHAIKIN, KC, BB | 15 | 65 | 80 | 2.74 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h0/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h0/stages.csv) |
| funl_h12 | FITTED | RP → VP → ADX → MACD → STOCH | CHAIKIN, KC, BB, MA | 15 | 56 | 71 | 2.72 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h12/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h12/stages.csv) |
| funl_h120 | FITTED | VP → STOCH | RP, ADX, MACD, CHAIKIN, KC, BB, MA | 15 | 21 | 36 | 2.36 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h120/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h120/stages.csv) |
| funl_h240 | FITTED | KC | RP, VP, ADX, MACD, CHAIKIN, BB, STOCH, MA | 15 | 1 | 16 | 2.46 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h240/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h240/stages.csv) |
| funl_h30 | FITTED | RP → VP → ADX → MACD | CHAIKIN, KC, BB, STOCH, MA | 15 | 71 | 86 | 2.68 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h30/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h30/stages.csv) |
| funl_h480 | FITTED | RP → VP | ADX, MACD, CHAIKIN, KC, BB, STOCH, MA | 15 | 56 | 71 | 2.65 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h480/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h480/stages.csv) |
| funl_h5 | FITTED | ADX → MACD → BB | RP, VP, CHAIKIN, KC, STOCH, MA | 15 | 8 | 23 | 2.61 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h5/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h5/stages.csv) |
| funl_h60 | FITTED | MACD | RP, VP, ADX, CHAIKIN, KC, BB, STOCH, MA | 15 | 2 | 17 | 2.47 | OK | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h60/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/funl_h60/stages.csv) |
| f0_h0 | CONTROL_FLAT_BASE | — | (kontrola) | 15 | 0 | 15 | – | n/d (kontrola: BASE) | [json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f0_h0/selected_features.json) · [etapy](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/oracles/f0_h0/stages.csv) |

Kontrola `f0_h0`: K = 0, zero legalnych akcji poza KEEP na wszystkich wierszach calibration → zestaw BASE bez wyszukiwania (specyfikacja wskazuje wspólne BASE i jego stan, bez kopii danych).

## 2. Budżet wykonany per generator

| Generator | Budżet / Oracle | Oracle'e z pełnym budżetem | Poprawne oceny (suma) | Duplikaty | Odrzucone | Błędy generatora | Przyjęty u | Pominięty u |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RP | 170 | 24/24 | 4080 | 0 | 0 | 0 | 19 | 5 |
| VP | 320 | 24/24 | 7680 | 0 | 0 | 0 | 11 | 13 |
| ADX | 630 | 24/24 | 15120 | 0 | 0 | 0 | 12 | 12 |
| MACD | 1000 | 24/24 | 24000 | 3 | 1 | 0 | 10 | 14 |
| CHAIKIN | 1180 | 24/24 | 28320 | 19 | 0 | 0 | 1 | 23 |
| KC | 1200 | 24/24 | 28800 | 85 | 0 | 0 | 7 | 17 |
| BB | 1200 | 24/24 | 28800 | 64 | 0 | 0 | 3 | 21 |
| STOCH | 1290 | 24/24 | 30960 | 42 | 0 | 0 | 6 | 18 |
| MA | 1460 | 24/24 | 35040 | 3741 | 0 | 0 | 3 | 21 |

Poprawne oceny razem (wszystkie przebiegi): **202800** (plan: 8450 × 24 = 202800). Pełna macierz Oracle × generator: [stages_all.csv](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/stages_all.csv).

Techniczne powtórki: przejścia na cpu-f64 w tej kampanii: 0; maks. liczba sesji jednego study: 1 (sesja > 1 = wznowienie po przerwie, bez ponownych ocen).

Wyniki w paśmie tolerancji wokół zera: 54 wartości zwycięzców etapów; 51 to dokładne 0 (kolumny kandydata nie weszły do żadnego drzewa korekty → score 0, etap pominięty regułą > 0), niezerowe: f97.4_h0 CHAIKIN confirm -5.03e-06; funl_h240 ADX confirm -5.08e-07; funl_h5 CHAIKIN confirm -2.14e-07 (wszystkie w pominiętych etapach; żaden przyjęty generator nie leży w paśmie zera).

## 3. Czas, wykonanie, zasoby

Sesje kampanii `d511f4fafd7e`: 3; od 2026-11-10T00:40:46Z do 2026-11-10T15:02:07Z: czas ścienny **14.36 h**, w tym przerwy systemowe 7.18 h → czas pracy **7.17 h**. Czasy etapów w tabeli §1 są pomniejszone o przerwy.

- Przerwa: system sleep / hibernate (Windows Kernel-Power 42 'Application API' -> resume from hibernate), 2026-11-10T01:32:04Z – 2026-11-10T08:43:03Z (7.18 h): all four processes suspended; one batch per active study shows ~25 880 s; no error, no lost evaluation; keep-awake process (SetThreadExecutionState ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED) started 2026-11-10 ~09:50 local for the rest of the run.

| Sesja | Start | Procesy × wątki × Oracle'e | EcoQoS wyłączone | Czas [h] | Kody wyjścia |
| --- | --- | --- | --- | ---: | --- |
| 1 | 2026-11-10T00:40:46 | 4 × 5 × 3 | True | 14.35 | [0, 0, 0, 0] |
| 2 | 2026-11-10T12:03:43 | 2 × 10 × 4 | True | 2.75 | [0, 0] |
| 3 | 2026-11-10T15:02:50 | 4 × 5 × 3 | True | 0.00 | [0, 0, 0, 0] |

Pomiar startowy (ta sama praca RP pierwszych Oracle'i):

| Sesja | Ustawienie | Oceny RP/s | CPU % |
| --- | --- | ---: | ---: |
| A0 | 1 process x 20 threads x 8 Oracles, GIL-holding ma/profiles kernels | 0.5 | 48 |
| A | 1 x 20 x 8, nogil kernels | 0.5 | 48 |
| B | 4 processes x 5 threads x 2 Oracles | 0.5 | 48 |
| burn | pure Numba nogil burn 30 s, 20 threads | after ~5 s only the 8 E-cores at 100%, P-cores ~30% (EcoQoS of a background-started process); with ProcessPowerThrottling off: 100% on all 20 CPUs, 2.4x work |  |
| C | 1 x 20 x 8 + high_qos | 1.65 | 97 |
| D | 4 x 5 x 2 + high_qos | 1.75 | 99 |

## 4. Kontrole

| Kontrola | Zaliczone |
| --- | ---: |
| schema | 24/24 |
| rows | 24/24 |
| unique_names | 24/24 |
| row_key | 24/24 |
| time_grid | 24/24 |
| no_holdout_rows | 24/24 |
| base_equal | 24/24 |
| float64 | 24/24 |
| reproduce_columns | 24/24 |
| final_states | 24/24 |
| state_continuation | 24/24 |
| spec_table_sha256 | 24/24 |
| odczyt holdoutu (targety tylko calibration, OHLCV/BASE tylko < 2026-08-01) | BRAK |

Manifest: [manifest.json](https://github.com/philipzabicki/TrilevelOptTrader/blob/d909e9c475d6ecba141d4bc4b8d2f611aa6b40c6/reports/featgen_v4_campaign/d511f4fafd7e/manifest.json) (complete = True).

## 5. Lokalne artefakty (poza Gitem)

- katalog kampanii: `D:\Cloud\filips19\github\TrilevelOptTrader\data\results\featgen\v4\campaigns\d511f4fafd7e`
- tabela per Oracle: `D:\Cloud\filips19\github\TrilevelOptTrader\data\results\featgen\v4\campaigns\d511f4fafd7e\oracles\<oracle>\features_development.parquet`
- stany generatorów: `D:\Cloud\filips19\github\TrilevelOptTrader\data\results\featgen\v4\campaigns\d511f4fafd7e\oracles\<oracle>\generators_state\*.npz`; stan BASE na końcu development: `D:\Cloud\filips19\github\TrilevelOptTrader\data\results\featgen\v4\campaigns\d511f4fafd7e\shared\base_state_dev_end.json`
- checkpointy study: `D:\Cloud\filips19\github\TrilevelOptTrader\data\results\featgen\v4\campaigns\d511f4fafd7e\oracles\<oracle>\stage<i>_<gen>_<exec>.json`

## 6. Komendy

Wznowienie (dokończy brakujące etapy / eksporty, sprawdza zgodność planu przed pominięciem gotowych):

    PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.campaign4 --run

Odtworzenie gotowego zestawu z jego specyfikacji (bez wyszukiwania, porównanie z zapisaną tabelą):

    PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.campaign4 --reproduce f4_h0 [--out plik.parquet]

## 8. Co ograniczało szybkość i co ją poprawiło

| Ograniczenie (zmierzone) | Działanie | Efekt |
| --- | --- | --- |
| Proces uruchomiony z sesji w tle: Windows EcoQoS po ~5 s obciążenia przypinał wątki do 8 rdzeni E (P-rdzenie ~30%, CPU ~48%) | `campaign4.high_qos()`: `SetProcessInformation(ProcessPowerThrottling, EXECUTION_SPEED off)` w każdym procesie | RP 0,5 → 1,7 oceny/s; CPU 96–100% przez całą kampanię |
| Kernele `ma.py` / `profiles.py` / `reference.py` bez `nogil` (generatory w wątkach szeregowo pod GIL) | `nogil=True` (wyjścia, stany i F0 bitowo równe: 71 konfiguracji, F0 f4_h0) | warunek skalowania na wątkach (sam w sobie bez zysku, dopóki działał EcoQoS) |
| Python/numpy trzymające GIL w wariancie (~30% czasu RP) i zapytania TPE (~1–1,6 s/partię przy ~1400 próbach) | 4 procesy × 5 wątków × 3 Oracle'e zamiast 1 × 20 × 8 (dynamiczny przydział przez pliki-zamki) | RP 1,65 → 1,75 oceny/s; TPE innych Oracle'i nie blokuje oceny |
| hist-f32: 2/8 zwycięzców RP poza tolerancją (przeskoki podziałów przy ujemnych s2/s3), każdy = powtórka etapu | kampania w `cpu-f64` (weryfikacja/powrót zostają w kodzie) | brak powtórek; oczekiwany czas hist-f32 byłby ~1,21 × cpu-f64 |
| Uśpienie systemu 01:32–08:43Z (żądanie aplikacji) | proces podtrzymujący (`SetThreadExecutionState`) do końca kampanii | po wybudzeniu praca kontynuowana bez strat (checkpointy), bez kolejnych przerw |
| GPU | nie użyte: zmierzony wcześniej histogram GPU ma niższą przepustowość niż współbieżne CPU, a kompletnej ścieżki drzew na GPU nie ma (port poza zakresem instrukcji) | GPU wykorzystanie ~1–10% (inne aplikacje) |

Tempo po wszystkich poprawkach: RP ~1,9, VP ~2–3, ADX ~4,6, MACD…MA ~8–11 poprawnych ocen/s (cała maszyna). RAM: wolne
min. ~39 GB z 64 GB (12 aktywnych Oracle'i + wspólne OHLCV/BASE tylko do odczytu); bez swapowania.

## 9. Odstępstwa i incydenty (jawnie)

- **Plany zastąpione przed właściwym startem**: `1c8d67f56d16` (kernele z GIL) i `303a2a92f47e` (hist-f32 + pomiar
  zasobów) — tylko pomiar startowy, żaden etap nie został przeniesiony (`SUPERSEDED.json` w ich katalogach).
- **Poprawka A1** (`amendments.json`): `data.load_targets` przyjmuje `K = null` (Oracle'e `funl_*`, budżet
  nieograniczony). 8 Oracle'i `funl_*` padło przy wczytaniu kontekstu, przed jakąkolwiek oceną; żadna ocena ani
  decyzja Oracle'i ograniczonych się nie zmienia. `funl_*` policzone w sesji 2 tej samej kampanii po poprawce.
- **Błędny katalog** `de2c52fe137e`: pierwsze uruchomienie sesji 2 przeliczyło campaign_id z nowego hasha kodu
  (~9 min RP dla `funl_*`); zatrzymane, oznaczone `DISCARDED.json`, nieużyte. Naprawa: kampania ładuje swój
  `plan.json` po `fit_v4.campaign.campaign_id`, zmiana kodu score tylko przez zapisaną poprawkę.
- **`resources.json`**: współbieżne sesje 1 i 2 nadpisały wpis sesji 2; odtworzony z logów (`repair`).
- Kontekst `budget_rate` dla `funl_*`: `state_left` = −1 (wartownik „bez limitu”) → `budget_rate = −1/pozostałe dni`;
  to wejście metryki z istniejącego kontraktu, nie cecha zestawu (nie eksportowane).
- Czasy `work_s` ocen ADX pierwszej fali zawierają uśpienie systemu (zegar monotoniczny biegnie podczas
  hibernacji); nie wpływa to na wyniki, tylko na statystyki czasu.
- Duplikaty kanoniczne (nie zużywają budżetu): MA 3741, KC 85, BB 64, STOCH 42, CHAIKIN 19, MACD 3; odrzucone
  propozycje: 1 (MACD, identyczne gałęzie); błędy generatorów: 0; etapy `STALLED`: 0; przejścia na cpu-f64: 0 (kampania liczona w cpu-f64).

## 10. Zastrzeżenia

- Zestawy są wynikiem selekcji wewnętrznej metryki (score_v4) na development; nie mają potwierdzonej wartości tradingowej ani gwarancji globalnego optimum. Holdout pozostaje zamknięty.
- Targety każdego Oracle'a zależą od przyszłości do końca calibration (z definicji Oracle'a); bloki są kontrolą stabilności wyszukiwania, nie niezależnym testem.

