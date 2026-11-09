# Generatory cech v3 — TPE i metryka całych zestawów: pilot techniczny (development)

Wygenerowano z checkpointów (`featgen/report3.py`) na commicie bazowym `bb64ee5` (plus zmiany tego zadania). Config [`configs/feature_generators.json`](../configs/feature_generators.json) v3.0 (hash `c47cf6f94d8bb25c`), kod v3 `06194d13893b1a03`, metryka `setgain-3.0/adv-sq-minute-1.0/ref-hgb-3.0/corr-hist-3.0`. Kontrakt: [`docs/feature_generators_contract.md`](../docs/feature_generators_contract.md) §11–§17. Kontrole metryki: [`feature_generators_metric_v3_controls.md`](feature_generators_metric_v3_controls.md). Eksport prób: [`featgen_v3_pilot_export/`](featgen_v3_pilot_export/) (CSV + `manifest.json` z hashami).

## 0. Status w skrócie

- **f4_h0**: przebieg `COMPLETE`; 1152 unikalnych ocen; przyjęte (technicznie, prowizorycznie): MA (1 kol.), MACD (2 kol.), BB (1 kol.), STOCH (1 kol.), CHAIKIN (2 kol.), RP (28 kol.).
  - Uwaga: RP przyjęte technicznie, ale techniczna kontrola przesunięć dała p_emp 0.50 (repliki M_b 0, 0.001511, 0.002004 przy s 0.001785). Pełna reguła z kalibracją odrzuciłaby ten zestaw w tej postaci; 3 repliki to jednak tylko rozdzielczość 1/4.
- **f4_h120**: przebieg `COMPLETE`; 1152 unikalnych ocen; przyjęte (technicznie, prowizorycznie): MA (1 kol.), STOCH (1 kol.), CHAIKIN (2 kol.).
- **COMPLETE oznacza wyłącznie wykonanie zadeklarowanego przebiegu.** Osobno:
  - *sprawdzenie metryki*: testy jednostkowe i kontrole na danych (raport kontroli) — wyniki niżej i w raporcie kontroli; to sprawdzenie zachowania, nie dowód, że metryka mierzy „informację”;
  - *kalibracja progu*: **niewykonana**. Tło pełnego wyszukiwania liczono technicznie: 3 repliki dla RP przy f4_h0, rozdzielczość 1/4. Pełny tryb B = 39 nie był uruchamiany, więc akceptacje mają status `ACCEPTED_TECHNICAL`;
  - *gotowość dużej kampanii*: konfiguracja i koszt są niżej (§7). Kampanii nie uruchamiano.
- Nie jest to wybór cech Studenta, test na holdoucie ani potwierdzenie rentowności. Holdout (2026-08-01 … teraz) nie był czytany: tylko tabela `calibration` i wiersze OHLCV/BASE sprzed 2026-08-01.

## 1. Co mierzy wynik

- Strata `adv-sq-minute-1.0`: L_i = (1/k_i)·Σ_{a legalne} (F−y)², równa waga minut, wiersze bez legalnej akcji nie-KEEP poza maską. Target bez zmian: y = Q_log(a) − Q_log(KEEP).
- F0 = deterministyczny hist_gbdt (64 biny, głębokość 4, 150 rund, lr 0,1, bez losowania) na X = [BASE+, kontekst C], dopasowany na R i zamrożony. Kontrola D_X i kandydat D_XZ to 8 drzew o głębokości 3 na 32 binach, lr 0,1, λ 1, min. 2000 minut w liściu, krok ≤ 0,01. Obie korekty mają identyczny budżet i reguły; różnią się wyłącznie dostępem do Z.
- Role bloków: ranking 1 to R 0–1 → C 2 → V 3; ranking 2 to R 0–2 → C 3 → V 4; potwierdzenie to R 0–3 → C 4 → V 5 (nie trafia do TPE ani do rankingu).
- score = (ΣL_kontrola − ΣL_kandydat)/ΣL_kontrola po V3+V4. Wynik 0,03 oznacza 3% mniej błędu niż korekta kontrolna w tej ocenie, a nie PnL. To przyrostowa użyteczność dla tej klasy korekt, nie dowód informacji niewyprowadzalnej z X.
- Kandydat to cała konfiguracja generatora: wszystkie wyjścia, a dla VP/RP 4 horyzonty (28 kolumn przy domyślnym neighbor_bins). Po akceptacji cały zestaw wchodzi do BASE+.

## 2. Generatory i przestrzenie TPE

Optymalizator: Optuna 5.0.0 `TPESampler(multivariate=True, group=True, constant_liar=True, n_ei_candidates=24, n_startup_trials=32)`. Partie po 8 prób, do 8 wątków, seed 37 (sampler partii b etapu s: `SeedSequence([37, s, b])`), budżet 128 unikalnych poprawnych konfiguracji na generator i Oracle (limit techniczny). Pierwsze 32 prób z zakończonym wynikiem to losowanie startowe samego samplera, dalej propozycje TPE. Każdy generator ma nowe study; nic nie przechodzi między generatorami ani Oracle'ami.

| Etap | Generator | Plik / klasa | Przestrzeń TPE | Kolumny konfiguracji |
| --- | --- | --- | --- | --- |
| 0 | MA | `indicators.MADIST` | 3 param.: ma_period [2, 2000] log; kategorie ma_type, source | 1 |
| 1 | MACD | `indicators.MACD` | 8 param.: fast_period [2, 1000] log, slow_period [2, 2000] log, signal_period [2, 2000] log; kategorie fast_source, slow_source, fast_ma_type, slow_ma_type, signal_ma_type | 2 |
| 2 | BB | `indicators.BB` | 6 param.: ma_period [2, 2000] log, std_ma_period [2, 2000] log; kategorie ma_type, ma_source, std_ma_type, std_source | 1 |
| 3 | KC | `indicators.KC` | 5 param.: ma_period [2, 2000] log, atr_period [2, 2000] log; kategorie ma_type, atr_ma_type, source | 1 |
| 4 | ADX | `indicators.ADX` | 8 param.: atr_period [2, 2000] log, posDM_period [2, 2000] log, negDM_period [2, 2000] log, adx_period [2, 2000] log; kategorie ma_type_atr, ma_type_posDM, ma_type_negDM, ma_type_adx | 5 |
| 5 | STOCH | `indicators.STOCH` | 6 param.: fastK_period [2, 1000] log, slowK_period [1, 2000] log, slowD_period [2, 2000] log; kategorie slowK_ma_type, slowD_ma_type; warunkowy slowK_ma_type | 1 |
| 6 | CHAIKIN | `indicators.CHAIKIN` | 4 param.: fast_period [2, 1000] log, slow_period [2, 2000] log; kategorie fast_ma_type, slow_ma_type | 2 |
| 7 | VP | `gen3.VolumeProfile4 (4 × profiles.VolumeProfile)` | 20 param.: wspólne neighbor_bins; per horyzont half_life, local_window, min_sigma, sigma_divisor, step; `all` bez zaniku | 4 × (2·neighbor_bins + 3) = 20/28/36 |
| 8 | RP | `gen3.ReactionProfile4 (4 × profiles.ReactionProfile)` | 9 param.: wspólne bin_size, neighbor_bins (+ stałe wick_power, distance_power, min_reaction_strength); per horyzont half_life, local_window; `all` bez zaniku | 28 |

VP: wspólne neighbor_bins; per horyzont step [1, 400] log, local_window [1, 8], sigma_divisor [2, 8], min_sigma [0,5, 10], half_life short [30, 4320], medium [4321, 21600], long [21601, 200000] (log). RP: wspólne bin_size [1, 200] log i neighbor_bins [0, 6]; wick_power = distance_power = 1 i min_reaction_strength = 0 jak w źródle; per horyzont local_window [4, 128] i half_life short [30, 720], medium [721, 10080], long [10081, 200000] (log). Rozłączne zakresy zachowują znaczenie nazw horyzontów; `all` ma zawsze zanik 1. Zgodność pakietu ze źródłem (domyślne VP 1440/10080/43200/all, RP 60/3600/20000/all oraz wariant z innymi parametrami per horyzont) jest bitowa: `tests/test_featgen_v3.py::test_vp_rp_package_equals_source_all_horizons`.

## 3.1 Oracle f4_h0 — sekwencja etapów

Czas etapu obejmuje F0 (jeśli nie było w cache), study, potwierdzenie i ewentualne repliki przesunięć. „Plan” to budżet unikalnych poprawnych konfiguracji; „prop.” to wszystkie propozycje samplera, także duplikaty i propozycje ponad budżet w ostatniej partii.

| Etap | Gen. | Plan / wykonane unikalne | Losowe / TPE | Duplikaty / odrzucone / błędy | Kolumny Z | BASE+ przed → po | Czas etapu [s] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | MA | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 1 | 18 → 19 | 76.15 |
| 1 | MACD | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 2 | 19 → 21 | 139.3 |
| 2 | BB | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 1 | 21 → 22 | 131.6 |
| 3 | KC | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 1 | 22 → 22 | 104.7 |
| 4 | ADX | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 5 | 22 → 22 | 144.9 |
| 5 | STOCH | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 1 | 22 → 23 | 78.58 |
| 6 | CHAIKIN | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 2 | 23 → 25 | 109.7 |
| 7 | VP | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 28 (4 horyzonty) | 25 → 25 | 173.2 |
| 8 | RP | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 28 (4 horyzonty) | 25 → 53 | 797.4 |

| Etap | Gen. | L kontrola V3 / V4 | L kandydat V3 / V4 | score V3 / V4 | score | potwierdzenie V5 | tło (repliki) | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | MA | 1.58167 / 1.69191 | 1.48967 / 1.55603 | 0.05816 / 0.08031 | **0.06961** | 0.08606 | brak | `ACCEPTED_TECHNICAL` |
| 1 | MACD | 1.45869 / 1.5334 | 1.44058 / 1.50157 | 0.01242 / 0.02075 | **0.01669** | 0.002756 | brak | `ACCEPTED_TECHNICAL` |
| 2 | BB | 1.47301 / 1.50624 | 1.46818 / 1.48046 | 0.003279 / 0.01711 | **0.01027** | 0.004012 | brak | `ACCEPTED_TECHNICAL` |
| 3 | KC | 1.41444 / 1.47044 | 1.40764 / 1.46892 | 0.004801 / 0.001033 | **0.002881** | -0.00534 | brak | `SKIPPED` |
| 4 | ADX | 1.41444 / 1.47044 | 1.40227 / 1.46893 | 0.008602 / 0.001031 | **0.004743** | -0.0002556 | brak | `SKIPPED` |
| 5 | STOCH | 1.41444 / 1.47044 | 1.40509 / 1.45802 | 0.006607 / 0.008446 | **0.007544** | 0.0002213 | brak | `ACCEPTED_TECHNICAL` |
| 6 | CHAIKIN | 1.38157 / 1.41267 | 1.38024 / 1.41267 | 0.0009627 / 0 | **0.000476** | 0.007639 | brak | `ACCEPTED_TECHNICAL` |
| 7 | VP | 1.36075 / 1.42439 | 1.35918 / 1.41947 | 0.001155 / 0.003454 | **0.002331** | -0.0003382 | brak | `SKIPPED` |
| 8 | RP | 1.36075 / 1.42439 | 1.3602 / 1.41998 | 0.0004078 / 0.003101 | **0.001785** | 0.00597 | p_emp 0.50, M_b 0, 0.001511, 0.002004 (techn.) | `ACCEPTED_TECHNICAL` |

Najlepsze konfiguracje (kanoniczne parametry; dla przyjętych cały zestaw kolumn wszedł do BASE+):

- **0 MA** (`fbbf6fc23edc1fc7`, próba #121, ACCEPTED_TECHNICAL; s > 0, confirmation > 0 (no full background calibration: provisional)): `{"ma_period": 212, "ma_type": "KAMA", "source": "close"}`; kolumny Z użyte przez korektę w V3/V4: log_close_over_ma.
- **1 MACD** (`ad962049192a8613`, próba #84, ACCEPTED_TECHNICAL; s > 0, confirmation > 0 (no full background calibration: provisional)): `{"fast_ma_type": "ALMA", "fast_period": 753, "fast_source": "hlc3", "signal_ma_type": "NW_EPAN", "signal_period": 1121, "slow_ma_type": "VWMA", "slow_period": 634, "slow_source": "open"}`; kolumny Z użyte przez korektę w V3/V4: hist, line.
- **2 BB** (`7d3aee3cd80e1705`, próba #92, ACCEPTED_TECHNICAL; s > 0, confirmation > 0 (no full background calibration: provisional)): `{"ma_period": 1633, "ma_source": "high", "ma_type": "HMA", "std_ma_period": 239, "std_ma_type": "VIDYA", "std_source": "low"}`; kolumny Z użyte przez korektę w V3/V4: z.
- **3 KC** (`c2fee12e814e7c39`, próba #102, SKIPPED; confirmation score -0.005340449648930085 not > 0): `{"atr_ma_type": "VIDYA", "atr_period": 14, "ma_period": 1485, "ma_type": "DEMA", "source": "high"}`; kolumny Z użyte przez korektę w V3/V4: z.
- **4 ADX** (`b2ec7d31930d1bec`, próba #102, SKIPPED; confirmation score -0.00025556254765249603 not > 0): `{"adx_period": 1247, "atr_period": 12, "ma_type_adx": "NW_BIW", "ma_type_atr": "EMA", "ma_type_negDM": "HAMMING", "ma_type_posDM": "HAMMING", "negDM_period": 256, "posDM_period": 70}`; kolumny Z użyte przez korektę w V3/V4: adx.
- **5 STOCH** (`feb6a04aad509189`, próba #84, ACCEPTED_TECHNICAL; s > 0, confirmation > 0 (no full background calibration: provisional)): `{"fastK_period": 830, "slowD_ma_type": "NW_BIW", "slowD_period": 1359, "slowK_ma_type": "VIDYA", "slowK_period": 271}`; kolumny Z użyte przez korektę w V3/V4: kd.
- **6 CHAIKIN** (`32544934ffece709`, próba #32, ACCEPTED_TECHNICAL; s > 0, confirmation > 0 (no full background calibration: provisional)): `{"fast_ma_type": "NW_GAUSS", "fast_period": 523, "slow_ma_type": "NW_BIW", "slow_period": 679}`; kolumny Z użyte przez korektę w V3/V4: osc_rel.
- **7 VP** (`f60e9fd7af4733f7`, próba #49, SKIPPED; confirmation score -0.0003381946916538379 not > 0): `{"all_local_window": 5, "all_min_sigma": 3.2900652800737413, "all_sigma_divisor": 2.4421048537373795, "all_step": 366, "long_half_life": 28533, "long_local_window": 5, "long_min_sigma": 0.6763899453169537, "long_sigma_divisor": 2.277982541974646, "long_step": 2, "medium_half_life": 17450, "medium_local_window": 7, "medium_min_sigma": 0.6231143623926639, "medium_sigma_divisor": 3.5530403411442872, "medium_step": 2, "neighbor_bins": 2, "short_half_life": 285, "short_local_window": 5, "short_min_sigma": 0.7833029131628229, "short_sigma_divisor": 3.3739448763117577, "short_step": 126}`; kolumny Z użyte przez korektę w V3/V4: all_current_bin_volume_share_of_local_peak, all_current_bin_volume_share_of_local_window, all_local_above_below_volume_log_ratio, all_log_density_ratio_to_current_bin_minus_1, all_log_density_ratio_to_current_bin_plus_2, short_log_density_ratio_to_current_bin_plus_1.
- **8 RP** (`f48a070d301a2222`, próba #91, ACCEPTED_TECHNICAL; s > 0, confirmation > 0 (no full background calibration: provisional)): `{"all_local_window": 14, "bin_size": 186, "distance_power": 1.0, "long_half_life": 39540, "long_local_window": 21, "medium_half_life": 9690, "medium_local_window": 96, "min_reaction_strength": 0.0, "neighbor_bins": 1.1201326268837875, "short_half_life": 125, "short_local_window": 113, "wick_power": 1.0}`; kolumny Z użyte przez korektę w V3/V4: all_imbalance, all_resistance_above, all_resistance_below, all_resistance_center_dist, all_support_above, all_support_below, all_support_center_dist, long_imbalance, long_resistance_above, long_resistance_below, long_resistance_center_dist, long_support_below, long_support_center_dist, medium_imbalance, medium_resistance_center_dist, medium_support_above, medium_support_below, medium_support_center_dist, short_resistance_above, short_resistance_below, short_resistance_center_dist, short_support_center_dist.

## 3.2 Oracle f4_h120 — sekwencja etapów

Czas etapu obejmuje F0 (jeśli nie było w cache), study, potwierdzenie i ewentualne repliki przesunięć. „Plan” to budżet unikalnych poprawnych konfiguracji; „prop.” to wszystkie propozycje samplera, także duplikaty i propozycje ponad budżet w ostatniej partii.

| Etap | Gen. | Plan / wykonane unikalne | Losowe / TPE | Duplikaty / odrzucone / błędy | Kolumny Z | BASE+ przed → po | Czas etapu [s] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | MA | 128 / 128 (prop. 136) | 32 / 99 | 3 / 0 / 0 | 1 | 18 → 19 | 52.46 |
| 1 | MACD | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 2 | 19 → 19 | 112.2 |
| 2 | BB | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 1 | 19 → 19 | 101.2 |
| 3 | KC | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 1 | 19 → 19 | 66.24 |
| 4 | ADX | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 5 | 19 → 19 | 101.5 |
| 5 | STOCH | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 1 | 19 → 20 | 65.04 |
| 6 | CHAIKIN | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 2 | 20 → 22 | 85.84 |
| 7 | VP | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 28 (4 horyzonty) | 22 → 22 | 136 |
| 8 | RP | 128 / 128 (prop. 128) | 32 / 96 | 0 / 0 / 0 | 28 (4 horyzonty) | 22 → 22 | 198.2 |

| Etap | Gen. | L kontrola V3 / V4 | L kandydat V3 / V4 | score V3 / V4 | score | potwierdzenie V5 | tło (repliki) | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | MA | 5.77447 / 4.33497 | 5.71408 / 4.20505 | 0.01046 / 0.02997 | **0.01883** | 0.01849 | brak | `ACCEPTED_TECHNICAL` |
| 1 | MACD | 5.64646 / 4.1821 | 5.60783 / 4.10349 | 0.006841 / 0.0188 | **0.01193** | -0.004464 | brak | `SKIPPED` |
| 2 | BB | 5.64646 / 4.1821 | 5.60278 / 4.13713 | 0.007736 / 0.01075 | **0.00902** | -0.01017 | brak | `SKIPPED` |
| 3 | KC | 5.64646 / 4.1821 | 5.57666 / 4.1821 | 0.01236 / 0 | **0.007101** | 0 | brak | `SKIPPED` |
| 4 | ADX | 5.64646 / 4.1821 | 5.54252 / 4.10951 | 0.01841 / 0.01736 | **0.01796** | -0.01452 | brak | `SKIPPED` |
| 5 | STOCH | 5.64646 / 4.1821 | 5.63968 / 4.1821 | 0.001201 / 0 | **0.0006897** | 0.004593 | brak | `ACCEPTED_TECHNICAL` |
| 6 | CHAIKIN | 5.73612 / 4.08992 | 5.69341 / 4.08992 | 0.007447 / -5.678e-08 | **0.004347** | 0.004159 | brak | `ACCEPTED_TECHNICAL` |
| 7 | VP | 5.72645 / 3.96476 | 5.7174 / 3.95072 | 0.00158 / 0.003541 | **0.002382** | -0.001152 | brak | `SKIPPED` |
| 8 | RP | 5.72645 / 3.96476 | 5.67041 / 3.90567 | 0.009786 / 0.0149 | **0.01188** | -0.008405 | brak | `SKIPPED` |

Najlepsze konfiguracje (kanoniczne parametry; dla przyjętych cały zestaw kolumn wszedł do BASE+):

- **0 MA** (`88965cd84714d732`, próba #98, ACCEPTED_TECHNICAL; s > 0, confirmation > 0 (no full background calibration: provisional)): `{"ma_period": 54, "ma_type": "T3", "source": "open"}`; kolumny Z użyte przez korektę w V3/V4: log_close_over_ma.
- **1 MACD** (`1b32f9d165a6456e`, próba #31, SKIPPED; confirmation score -0.004463608166770454 not > 0): `{"fast_ma_type": "LINREG", "fast_period": 162, "fast_source": "hlcc4", "signal_ma_type": "VIDYA", "signal_period": 673, "slow_ma_type": "T3", "slow_period": 787, "slow_source": "open"}`; kolumny Z użyte przez korektę w V3/V4: hist, line.
- **2 BB** (`6e5d26f229ed7f8f`, próba #109, SKIPPED; confirmation score -0.010166276638819145 not > 0): `{"ma_period": 1314, "ma_source": "open", "ma_type": "EMA", "std_ma_period": 905, "std_ma_type": "TRIMA", "std_source": "hlc3"}`; kolumny Z użyte przez korektę w V3/V4: z.
- **3 KC** (`e39404fcf46fe6c4`, próba #103, SKIPPED; confirmation score 0.0 not > 0): `{"atr_ma_type": "VIDYA", "atr_period": 259, "ma_period": 1107, "ma_type": "FBA", "source": "hlcc4"}`; kolumny Z użyte przez korektę w V3/V4: z.
- **4 ADX** (`b1e8b16ccd7406b1`, próba #122, SKIPPED; confirmation score -0.014521558631146712 not > 0): `{"adx_period": 75, "atr_period": 65, "ma_type_adx": "VIDYA", "ma_type_atr": "TRIMA", "ma_type_negDM": "SWMA", "ma_type_posDM": "VIDYA", "negDM_period": 73, "posDM_period": 234}`; kolumny Z użyte przez korektę w V3/V4: adx, di_spread, di_spread_prev.
- **5 STOCH** (`912c616481936d77`, próba #93, ACCEPTED_TECHNICAL; s > 0, confirmation > 0 (no full background calibration: provisional)): `{"fastK_period": 67, "slowD_ma_type": "NW_EPAN", "slowD_period": 25, "slowK_ma_type": "HAMMING", "slowK_period": 701}`; kolumny Z użyte przez korektę w V3/V4: kd.
- **6 CHAIKIN** (`8e4c80a783565187`, próba #90, ACCEPTED_TECHNICAL; s > 0, confirmation > 0 (no full background calibration: provisional)): `{"fast_ma_type": "SWMA", "fast_period": 420, "slow_ma_type": "ALMA", "slow_period": 467}`; kolumny Z użyte przez korektę w V3/V4: osc_rel, osc_rel_diff.
- **7 VP** (`839eae551be4a536`, próba #24, SKIPPED; confirmation score -0.0011516528700724984 not > 0): `{"all_local_window": 4, "all_min_sigma": 1.3581262224689634, "all_sigma_divisor": 2.821771263594974, "all_step": 2, "long_half_life": 52661, "long_local_window": 8, "long_min_sigma": 6.467050378654168, "long_sigma_divisor": 4.814861011762456, "long_step": 8, "medium_half_life": 12880, "medium_local_window": 8, "medium_min_sigma": 9.482382173268629, "medium_sigma_divisor": 4.409311242335932, "medium_step": 198, "neighbor_bins": 2, "short_half_life": 1486, "short_local_window": 6, "short_min_sigma": 2.067461365507431, "short_sigma_divisor": 2.401288044497762, "short_step": 72}`; kolumny Z użyte przez korektę w V3/V4: medium_local_above_below_volume_log_ratio, medium_log_density_ratio_to_current_bin_minus_1, medium_log_density_ratio_to_current_bin_plus_2.
- **8 RP** (`4792976ee683b51a`, próba #102, SKIPPED; confirmation score -0.008405450052519532 not > 0): `{"all_local_window": 32, "bin_size": 177, "distance_power": 1.0, "long_half_life": 15526, "long_local_window": 36, "medium_half_life": 8595, "medium_local_window": 118, "min_reaction_strength": 0.0, "neighbor_bins": 1.3519630913485656, "short_half_life": 184, "short_local_window": 110, "wick_power": 1.0}`; kolumny Z użyte przez korektę w V3/V4: all_imbalance, all_resistance_above, all_resistance_below, all_support_below, all_support_center_dist, long_resistance_above, long_resistance_center_dist, long_support_above, long_support_center_dist, medium_resistance_above, medium_resistance_below, medium_resistance_center_dist, medium_support_center_dist, short_resistance_center_dist, short_support_center_dist.

## 4. Kontrola całego wyszukiwania (przesunięcia, techniczna)

f4_h0, etap 8 RP: 3 repliki pełnego wyszukiwania TPE (128 unikalnych konfiguracji każda), wspólne przesunięcie wszystkich 28 kolumn Z o o_b wierszy dev (kołowo, maska NaN przesuwa się z wartościami), X, targety i maski stałe.

| Replika | Przesunięcie [wiersze] | M_b (max score repliki) | unikalne / duplikaty | czas [s] |
| --- | --- | --- | --- | --- |
| 0 | 381487 | 0 | 128 / 0 | 232.3 |
| 1 | 437220 | 0.001511 | 128 / 0 | 177.7 |
| 2 | 470159 | 0.002004 | 128 / 0 | 169.1 |

Wynik rzeczywisty s = 0.001785; p_emp = (1 + #{M_b ≥ s})/(B + 1) = 0.500, rozdzielczość 0.25. To test działania i kosztu, nie kalibracja progu (pełny tryb: B = 39, α = 0.05).

Konfiguracja: `shift_control.technical` = 3 repliki dla RP przy f4_h0.

## 5. TPE a losowanie z perturbacjami (ta sama metryka, ten sam budżet unikalnych ocen)

Losowanie z perturbacjami w stylu v2, przeskalowane do budżetu TPE: 80 losowych, potem 2 rundy po 8 najlepszych × 3 perturbacje (log-normalne σ 0.35, kategorie z p 0.15). Ta sama referencja i metryka etapu co study TPE.

| Oracle / generator | Metoda | najlepszy po 32 / 64 / 96 / 128 unikalnych | unikalne | czas ścienny ocen [s] | w tym ask/tell [s] |
| --- | --- | --- | --- | --- | --- |
| f4_h0 / MA | TPE | 0.06282 / 0.06761 / 0.0696 / 0.06961 | 128 | 38.09 | 1.17 |
| f4_h0 / MA | losowe + perturbacje | 0.05917 / 0.07068 / 0.07068 / 0.07235 | 128 | 21.61 | — |
| f4_h0 / VP | TPE | 0.001455 / 0.002331 / 0.002331 / 0.002331 | 128 | 125.7 | 5.55 |
| f4_h0 / VP | losowe + perturbacje | 0.004223 / 0.004223 / 0.004223 / 0.004223 | 128 | 90.94 | — |

W tym pilocie po 128 unikalnych ocenach: MA: TPE 0.06961 vs losowe + perturbacje 0.07235; VP: TPE 0.002331 vs losowe + perturbacje 0.004223. TPE nie dał tu lepszego maksimum niż losowanie z perturbacjami. Czas ścienny TPE jest dłuższy, bo partie po 8 prób synchronizują wątki i dochodzi ask/tell, a losowanie ocenia całe fazy naraz (80 i po 24 konfiguracje).

Porównanie dotyczy jednego Oracle'a, jednego seeda i dwóch generatorów. Nie dowodzi przewagi żadnej metody, zbieżności ani optimum globalnego. Nie porównuję wyników nowej metryki ze starym stumpem.

## 6. Koszt (pomiar)

Maszyna: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel / 20 logical CPUs; Python 3.14.5, NumPy 2.5.4, Numba 0.68.1, Optuna 5.0.0. Etap 0 f4_h0 (X = 18 kolumn). Komenda: `PYTHONPATH=src .venv/Scripts/python.exe benchmarks/featgen_v3_bench.py` → `data/results/featgen/v3_bench.json`.

- Referencja F0 (3 schematy, zimno): 34.3 s; z cache 0.0 s. Kody X: 0.65 s. Korekty kontrolne D_X (3 schematy): 1.20 s.
- Ocena jednej konfiguracji (mediana 2 powtórzeń po rozgrzaniu JIT, 1 wątek):

| Konfiguracja | kolumny | generator [s] | metryka (2 schematy) [s] | razem [s] |
| --- | --- | --- | --- | --- |
| MA_KAMA367 | 1 | 0.08 | 0.94 | 1.02 |
| MACD | 2 | 0.07 | 0.97 | 1.07 |
| ADX | 5 | 0.16 | 1.19 | 1.39 |
| VP_source_default | 28 | 1.85 | 2.84 | 4.83 |
| RP_source_default | 28 | 4.57 | 2.63 | 7.33 |
| VP_step1 | 28 | 6.51 | 2.88 | 9.51 |
| RP_bin1 | 28 | 4.77 | 2.57 | 7.47 |

- Partia 8 konfiguracji, czas ścienny przy 1/4/8 wątkach: MA 10.0/4.4/3.0 s, VP 48.4/15.3/9.9 s, RP 60.4/16.1/12.0 s.
- TPE ask/tell dla 128 prób VP (16 partii, sampler odtwarzany co partię): 5.8 s.
- Szczyt RSS benchmarku: 2.71 GB. GPU: nieużywane i niemierzone. Praca na kandydata to histogramy na około 110 tys. minut × (X + Z) kolumn uint8; równoległość jest po kandydatach (wątki, kernele Numba `nogil`). Wariant GPU nie został zaimplementowany ani zweryfikowany.

- Pilot f4_h0: koszty sumaryczne {"io_context": 0.448, "reference": 233.081, "control": 12.675, "generate": 5396.75, "metric": 2972.667}; szczyt RSS 3.903 GB; czas sesji 1756.2 s.
- Pilot f4_h120: koszty sumaryczne {"io_context": 0.91, "reference": 102.3, "control": 8.544, "generate": 2533.327, "metric": 1149.79}; szczyt RSS 3.758 GB; czas sesji 919.78 s.

## 7. Duża kampania (nie uruchamiana)

Konfiguracja gotowa w configu (`campaign`): wszystkie Oracle'e rejestru, 10000 unikalnych konfiguracji na generator, kalibracja B = 39 replik. Szacunek z pomiaru (8 wątków, X = 18 kolumn; przy większym BASE+ koszt metryki rośnie liniowo z liczbą kolumn): 0.38 s na prosty generator, 1.23 s na VP, 1.50 s na RP na konfigurację → około 14.9 h na Oracle bez kalibracji. Kalibracja B = 39 pełnych replik mnoży koszt etapu 40-krotnie, czyli około 597 h na Oracle. Ponadto przy 10 000 prób TPE (Optuna, sampler odtwarzany co partię) koszt ask/tell rośnie z liczbą prób i wymaga osobnego pomiaru.
(Jednowątkowo jedna ocena trwa: prosty 1.02 s, VP 4.83 s, RP 7.33 s.) Zmiana budżetu z 128 na 10 000 wymaga ponownego rozliczenia efektu wyszukiwania (kalibracja przy tym budżecie).

## 8. Ograniczenia przybliżonej metryki (zapisane osobno, niezależnie od zaliczonych testów)

- Referencja F0 i małe korekty to jedna klasa modeli (płytkie drzewa histogramowe). Wynik oznacza przyrostową użyteczność Z dla tej klasy przy tej referencji, a nie informację niewyprowadzalną z X. Złożone przekształcenia BASE+, których F0 i D_X nie uchwyciły, mogą dawać kandydatowi zasługę.
- Kontrola D_X ogranicza przypisywanie Z zasługi za samo „dopasowanie referencji na znanych danych”, ale nie daje idealnego warunkowania ani informacji wzajemnej.
- Płytkie zachłanne drzewa (głębokość 3, 8 drzew) nie gwarantują wykrycia czystych interakcji typu XOR. Ograniczenie jest zmierzone w raporcie kontroli, nie zaliczone przez samo ustawienie głębokości.
- Bloki V3, V4 i V5 to development. Target zależy od przyszłości do końca calibration, a potwierdzenie V5 jest używane wielokrotnie w adaptacyjnej sekwencji, więc nie stanowi niezależnego testu końcowego.
- Wybór maksimum ze 128 konfiguracji zawyża score. Bez pełnej kalibracji tła (B = 39) akceptacje są techniczne i prowizoryczne. p_emp z 3 replik ma rozdzielczość 0,25 i nie jest testem statystycznym, a przesunięcia kołowe tylko przybliżają tło dla autokorelacji niestacjonarnego rynku.
- Strata kwadratowa odtwarza znak i wielkość przewag w jednostkach logarytmicznych. Nie optymalizuje tradingu Studenta; ciężkie ogony są raportowane (udział top 1% minut w stracie), nie przycinane.
- Kontekst C (stan ścieżki referencyjnej Oracle'a) niesie wiedzę z przyszłości i jest potrzebny do interpretacji targetu. Nie jest cechą rynkową Studenta.
- Wartości korekty (lr 0,1, λ 1, 2000 minut, krok 0,01) i referencji zapisano przed wynikami. Inne wartości to inna wersja metryki; nie wolno porównywać wyników między wersjami w jednym study.

## 9. Dane i holdout

- Czytane: OHLCV i BASE wiersze [0, 715 032) (do 2026-08-01) oraz tabela targetów `calibration`. `data.load_targets` odmawia innego okresu; test `test_featgen_v3_search` sprawdza, że przebieg czyta tylko `calibration`.
- Holdout 2026-08-01 … teraz pozostaje nienaruszony i nieprzesunięty. Wcześniejsze wyniki z odczytem holdoutu (pilot 2026-11-08) są nieobowiązujące; ich ponowne dopasowanie na development to osobne zadanie, nieuruchamiane tutaj.
- Bloki wewnętrzne development służą do oceny stabilności wyszukiwania. Nie są niezależnym testem: target każdej minuty zależy od przyszłości do końca calibration, a embargo 1440 min tej zależności nie usuwa.

