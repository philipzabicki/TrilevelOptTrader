> **HISTORYCZNY (pilot 2026-11-08).** Zastąpiony instrukcją 2026-11-09: LightGBM jako arbiter i ocena decyzji nie były uzgodnione, a walidacja 2026-08-01 … 2026-09-15 leży w zarejestrowanym holdoucie. Bieżący stan: [feature_generators_correction_20261109.md](feature_generators_correction_20261109.md). Faktyczna konfiguracja tego pilota per generator i runda (lista losowa, liczności, finaliści, przyjęte grupy) oraz próby sekwencyjnej: [feature_generators_pilot_configuration.md](feature_generators_pilot_configuration.md). Wybór tego pilota korzystał z holdoutu, więc nie jest obowiązujący i wymaga powtórzenia fitów/selekcji wyłącznie na development (nie uruchomiono).

# Generatory cech — pilot selekcji pseudo boost gain

Stan: 2026-11-09 00:11. Commit kodu: `4052ee8` (+ zmiany tego etapu, patrz git log). Config `configs/feature_generators.json` (hash `52ded72b1d55b0c1`). Kontrakt: [docs/feature_generators_contract.md](../docs/feature_generators_contract.md). Uruchomienie: `scripts/run_feature_selection.ps1` (bez argumentów).

Sprzęt: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel, Python 3.14.5, LightGBM CPU (16 wątków), Numba nopython; GPU nieużywane (§6).

**Zakres: pilot.** Pełne wyszukiwanie nie zostało wykonane; poprawa ekonomiczna nie jest potwierdzona (strata proxy i OOF to nie zysk strategii).

## Oracle `f4_h0` — status **COMPLETE** (all planned rounds finalized)

K (dev) = 1986, h_min = 0, G* (dev, log) = 39.1138; targety dev sha256 `cac0bb033ba7…`, full `65e376ae5526…`; BASE `base-1.0` (`2ecefe76dc1a52ea`); świece `market-2_parser2.0_cls2.1`; kod featgen `65964e28a8d47f4d`; semantyka {'ma': 'ma-2.0', 'indicators': 'ind-2.0', 'vp': 'vp-2.0', 'rp': 'rp-2.0', 'loss': 'adv-sq-1.0', 'probe': 'stump-hist-1.0'}.

Foldy: burn-in 43200 min, granice bloków [43200, 155172, 267144, 379116, 491088, 603060, 715032], embargo 1440 min, wiersze decyzyjne na blok [109732, 109976, 110066, 110077, 110076, 110070]. Ocenionych kandydatów: 783. Peak RSS: 1.834 GB. Koszty [s]: {'io_context': 0.637, 'generate': 178.125, 'probe': 30.638, 'model_fit_predict': 235.528, 'validation': 5.069}.

### Runda 1: FINALIZED (baseline `cbc894789cf205ad`)

Baseline OOF (bloki 1–5): strata 17.7, RMSE 0.00401, średni regret 4.66e-06, zerowy regret 0.997, udział akcji ≠ KEEP 0, switch AUC 0.759, pair order acc 0.996, minut przełączenia 1591.

| Rodzina | kandydaci | OK | odrzucone rozgrzewką | błąd generatora | kolumn | duplikaty / zdegenerowane | mediana generacji [s] | mediana probe [s] | najlepszy score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MA | 48 | 45 | 3 | 0 | 45 | 0 / 0 | 0.0519 | 0.0362 | 0.0703 |
| MACD | 24 | 24 | 0 | 0 | 48 | 0 / 0 | 0.141 | 0.0713 | 0.0754 |
| BB | 48 | 45 | 3 | 0 | 45 | 0 / 0 | 0.12 | 0.0385 | 0.0774 |
| KC | 48 | 47 | 1 | 0 | 47 | 0 / 0 | 0.105 | 0.0388 | 0.0708 |
| ADX | 9 | 8 | 1 | 0 | 40 | 0 / 0 | 1.02 | 0.201 | 0.037 |
| STOCH | 48 | 45 | 3 | 0 | 45 | 0 / 0 | 0.138 | 0.034 | 0.049 |
| CHAIKIN | 24 | 21 | 3 | 0 | 42 | 0 / 0 | 0.125 | 0.0739 | 0.012 |
| VP | 6 | 6 | 0 | 0 | 40 | 0 / 0 | 0.164 | 0.269 | 0.0854 |
| RP | 6 | 6 | 0 | 0 | 42 | 0 / 0 | 0.846 | 0.273 | 0.0658 |

| Rola | Rodzina | klucz | proxy score | OOF poprawa | bloki lepsze | switch AUC | pair acc | regret | parametry |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| finalist | VP | `0d279dbbacb8ef81` | 0.0854 | 0.133 | 5/5 | 0.806 | 0.997 | 4.66e-06 | `{"step":47,"half_life":215,"local_window":8,"neighbor_bins":3,"sigma_divisor":2.4729,"min_sigma":7.6749}` |
| finalist | BB | `eeb0be6e84c13da6` | 0.0774 | 0.0976 | 5/5 | 0.823 | 0.996 | 4.66e-06 | `{"ma_type":"KAMA","ma_period":534,"ma_source":"hlc3","std_ma_type":"FBA","std_ma_period":3,"std_source":"hlcc4"}` |
| finalist | BB | `e541d26460b18f7d` | 0.0764 | 0.0942 | 5/5 | 0.812 | 0.996 | 4.66e-06 | `{"ma_type":"KAMA","ma_period":658,"ma_source":"hlcc4","std_ma_type":"NW_GAUSS","std_ma_period":2,"std_source":"hlcc4"}` |
| finalist | MACD | `52b496281e9fd335` | 0.0754 | 0.103 | 5/5 | 0.836 | 0.996 | 4.66e-06 | `{"fast_source":"hlcc4","slow_source":"low","fast_period":6,"slow_period":28,"signal_period":17,"fast_ma_type":"HAMMING","slow_ma_type":"VIDYA","signal_ma_type":"FWMA"}` |
| finalist | KC | `e1e89042a4b9c5f7` | 0.0708 | 0.0746 | 5/5 | 0.792 | 0.996 | 4.66e-06 | `{"ma_type":"HAMMING","ma_period":252,"atr_ma_type":"FWMA","atr_period":11,"source":"close"}` |
| finalist | MA | `d4713416dceada13` | 0.0703 | 0.0765 | 5/5 | 0.821 | 0.996 | 4.66e-06 | `{"ma_type":"HAMMING","ma_period":166,"source":"hl2"}` |
| finalist | MACD | `49e2442c4ea9063c` | 0.0701 | 0.0714 | 5/5 | 0.785 | 0.996 | 4.66e-06 | `{"fast_source":"hlc3","slow_source":"low","fast_period":5,"slow_period":411,"signal_period":14,"fast_ma_type":"TRIMA","slow_ma_type":"NW_BIW","signal_ma_type":"HMA"}` |
| finalist | MA | `c511e83d7991659a` | 0.0696 | 0.0737 | 5/5 | 0.796 | 0.996 | 4.66e-06 | `{"ma_type":"RMA","ma_period":134,"source":"hlc3"}` |
| control | KC | `3e2545649495cb61` | -1.08e-04 | 0.0027 | 3/5 | 0.78 | 0.996 | 4.66e-06 | `{"ma_type":"T3","ma_period":2,"atr_ma_type":"EMA","atr_period":26,"source":"close"}` |
| control | MA | `230de30f947ec9fd` | -1.23e-04 | 0.00621 | 2/5 | 0.772 | 0.996 | 4.66e-06 | `{"ma_type":"ALMA","ma_period":2,"source":"hlc3"}` |

Zaakceptowano `0d279dbbacb8ef81`.

### Runda 2: FINALIZED (baseline `7a3db9aedd66a96a`)

Baseline OOF (bloki 1–5): strata 15.3, RMSE 0.00373, średni regret 4.66e-06, zerowy regret 0.997, udział akcji ≠ KEEP 0, switch AUC 0.806, pair order acc 0.997, minut przełączenia 1591.

| Rodzina | kandydaci | OK | odrzucone rozgrzewką | błąd generatora | kolumn | duplikaty / zdegenerowane | mediana generacji [s] | mediana probe [s] | najlepszy score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MA | 48 | 48 | 0 | 0 | 48 | 0 / 0 | 0.0559 | 0.038 | 0.00383 |
| MACD | 24 | 24 | 0 | 0 | 48 | 0 / 0 | 0.149 | 0.07 | 0.00277 |
| BB | 48 | 44 | 4 | 0 | 44 | 0 / 2 | 0.134 | 0.0432 | 0.0014 |
| KC | 48 | 45 | 3 | 0 | 45 | 0 / 1 | 0.112 | 0.0439 | 0.00155 |
| ADX | 9 | 9 | 0 | 0 | 45 | 0 / 0 | 0.732 | 0.237 | 6.49e-04 |
| STOCH | 48 | 45 | 3 | 0 | 45 | 0 / 0 | 0.153 | 0.0418 | 0.00118 |
| CHAIKIN | 24 | 22 | 2 | 0 | 44 | 0 / 0 | 0.229 | 0.0946 | 3.02e-04 |
| VP | 6 | 6 | 0 | 0 | 44 | 0 / 0 | 0.28 | 0.37 | 9.01e-04 |
| RP | 6 | 6 | 0 | 0 | 42 | 0 / 0 | 1.19 | 0.316 | 0.00583 |

| Rola | Rodzina | klucz | proxy score | OOF poprawa | bloki lepsze | switch AUC | pair acc | regret | parametry |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| finalist | RP | `858f1bac5a4b956a` | 0.00583 | 0.015 | 4/5 | 0.841 | 0.996 | 4.66e-06 | `{"bin_size":53,"half_life":56,"local_window":119,"neighbor_bins":3.36}` |
| finalist | RP | `31b07b616455aac0` | 0.0041 | 0.0192 | 5/5 | 0.844 | 0.997 | 4.66e-06 | `{"bin_size":48,"half_life":31,"local_window":115,"neighbor_bins":2.7731}` |
| finalist | MA | `226a49cf61fd0f56` | 0.00383 | 0.00807 | 4/5 | 0.843 | 0.997 | 4.66e-06 | `{"ma_type":"MGD","ma_period":14,"source":"high"}` |
| finalist | MA | `684814d29531e75f` | 0.00328 | 0.00542 | 4/5 | 0.843 | 0.997 | 4.66e-06 | `{"ma_type":"VWMA","ma_period":34,"source":"hlc3"}` |
| finalist | MACD | `5cbd5b2da0f35013` | 0.00277 | 0.0121 | 5/5 | 0.838 | 0.997 | 4.66e-06 | `{"fast_source":"ohlc4","slow_source":"hlc3","fast_period":6,"slow_period":85,"signal_period":1732,"fast_ma_type":"FWMA","slow_ma_type":"KAMA","signal_ma_type":"WMA"}` |
| finalist | MACD | `ad791b2bd0b25d71` | 0.00249 | 0.0037 | 3/5 | 0.827 | 0.996 | 4.66e-06 | `{"fast_source":"close","slow_source":"hl2","fast_period":387,"slow_period":264,"signal_period":24,"fast_ma_type":"FBA","slow_ma_type":"NW_BIW","signal_ma_type":"NW_GAUSS"}` |
| finalist | KC | `bcdccbeef33bba01` | 0.00155 | 0.00448 | 4/5 | 0.819 | 0.997 | 4.66e-06 | `{"ma_type":"KAMA","ma_period":31,"atr_ma_type":"VIDYA","atr_period":5,"source":"close"}` |
| finalist | KC | `42aae8e3cf5685cc` | 0.00153 | 0.00432 | 4/5 | 0.825 | 0.997 | 4.66e-06 | `{"ma_type":"KAMA","ma_period":27,"atr_ma_type":"ALMA","atr_period":3,"source":"high"}` |
| control | BB | `e6648d53b9aaeb67` | -0.00474 | -4.20e-05 | 3/5 | 0.801 | 0.997 | 4.66e-06 | `{"ma_type":"SMA","ma_period":525,"ma_source":"open","std_ma_type":"ALMA","std_ma_period":8,"std_source":"open"}` |
| control | KC | `236b8885077d38ef` | -0.00554 | -7.92e-05 | 1/5 | 0.802 | 0.997 | 4.66e-06 | `{"ma_type":"RMA","ma_period":194,"atr_ma_type":"NW_GAUSS","atr_period":2,"source":"low"}` |

Zaakceptowano `31b07b616455aac0`.

### Runda 3: FINALIZED (baseline `2899841867d3c252`)

Baseline OOF (bloki 1–5): strata 15, RMSE 0.0037, średni regret 4.66e-06, zerowy regret 0.997, udział akcji ≠ KEEP 0, switch AUC 0.844, pair order acc 0.997, minut przełączenia 1591.

| Rodzina | kandydaci | OK | odrzucone rozgrzewką | błąd generatora | kolumn | duplikaty / zdegenerowane | mediana generacji [s] | mediana probe [s] | najlepszy score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MA | 48 | 47 | 1 | 0 | 47 | 0 / 0 | 0.0577 | 0.0414 | 4.82e-04 |
| MACD | 24 | 22 | 2 | 0 | 44 | 0 / 0 | 0.257 | 0.0774 | 3.69e-04 |
| BB | 48 | 46 | 2 | 0 | 46 | 0 / 0 | 0.136 | 0.0425 | 2.01e-04 |
| KC | 48 | 47 | 1 | 0 | 47 | 0 / 1 | 0.152 | 0.0469 | 0.00351 |
| ADX | 9 | 9 | 0 | 0 | 45 | 0 / 0 | 1.5 | 0.23 | 5.02e-06 |
| STOCH | 48 | 45 | 3 | 0 | 45 | 0 / 0 | 0.149 | 0.038 | 2.74e-04 |
| CHAIKIN | 24 | 22 | 2 | 0 | 44 | 0 / 0 | 0.138 | 0.0781 | 1.21e-04 |
| VP | 6 | 6 | 0 | 0 | 40 | 0 / 0 | 0.116 | 0.289 | 0.00178 |
| RP | 6 | 6 | 0 | 0 | 42 | 0 / 0 | 0.194 | 0.296 | 5.70e-04 |

| Rola | Rodzina | klucz | proxy score | OOF poprawa | bloki lepsze | switch AUC | pair acc | regret | parametry |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| finalist | KC | `ba30b163024d881f` | 0.00351 | 1.43e-04 | 3/5 | 0.837 | 0.996 | 4.66e-06 | `{"ma_type":"LINREG","ma_period":958,"atr_ma_type":"SMA","atr_period":91,"source":"close"}` |
| finalist | VP | `642b4215287cb151` | 0.00178 | 0.00461 | 4/5 | 0.843 | 0.997 | 4.66e-06 | `{"step":40,"half_life":761,"local_window":1,"neighbor_bins":3,"sigma_divisor":3.0642,"min_sigma":9.433}` |
| finalist | VP | `fc59edd809201bfb` | 0.00127 | 0.0128 | 5/5 | 0.83 | 0.997 | 4.66e-06 | `{"step":174,"half_life":354,"local_window":7,"neighbor_bins":2,"sigma_divisor":7.5934,"min_sigma":1.0952}` |
| finalist | KC | `24c5ba58f6afb6b6` | 6.39e-04 | 0.00315 | 3/5 | 0.844 | 0.997 | 4.66e-06 | `{"ma_type":"TEMA","ma_period":15,"atr_ma_type":"SMA","atr_period":686,"source":"open"}` |
| finalist | RP | `5d616bc657adb3fd` | 5.70e-04 | -0.00268 | 4/5 | 0.836 | 0.997 | 4.66e-06 | `{"bin_size":3,"half_life":126,"local_window":70,"neighbor_bins":4.5773}` |
| finalist | MA | `267d7c312c3764b0` | 4.82e-04 | 0.00704 | 4/5 | 0.841 | 0.997 | 4.66e-06 | `{"ma_type":"SWMA_INV","ma_period":11,"source":"hlcc4"}` |
| finalist | MA | `f26bbcdc8451ef66` | 4.36e-04 | 0.00756 | 4/5 | 0.86 | 0.997 | 4.66e-06 | `{"ma_type":"VIDYA","ma_period":17,"source":"hl2"}` |
| finalist | RP | `594a13b79966bd50` | 4.04e-04 | 0.00276 | 3/5 | 0.835 | 0.997 | 4.66e-06 | `{"bin_size":2,"half_life":160,"local_window":105,"neighbor_bins":1.7803}` |
| control | BB | `56887554a870dc48` | -7.99e-05 | -1.39e-04 | 2/5 | 0.846 | 0.997 | 4.66e-06 | `{"ma_type":"HAMMING","ma_period":6,"ma_source":"hlcc4","std_ma_type":"ALMA","std_ma_period":124,"std_source":"low"}` |
| control | MA | `99238206d34b778b` | -0.00187 | -0.0069 | 2/5 | 0.843 | 0.996 | 4.66e-06 | `{"ma_type":"MGD","ma_period":62,"source":"hlcc4"}` |

Zaakceptowano `fc59edd809201bfb`.

### Proxy vs pełny model

Sprawdzonych pełnym modelem: 30 (finaliści 24, kontrolni 6). Spearman(proxy, poprawa OOF) = 0.851 (wszyscy), 0.832 (finaliści); zgodność znaku 0.90. Fałszywie dodatnie (proxy > 0, OOF ≤ 0): 1; fałszywie ujemne (proxy ≤ 0, OOF > próg): 2. Kontrola poprawy decyzji: metryki decyzji przy progu KEEP są zwykle niezmienione (model nie przewiduje dodatniej przewagi), diagnostyki `switch_auc` / `pair_order_acc` pokazują, czy ranking akcji się poprawia.

### Szum samej kontroli pełnym modelem

Baseline rundy 1 (bez kandydata) przeuczony z innymi seedami LightGBM i porównany z baseline'em seed 37 jak kandydat: seed 38: 0.00173 (2/5 bloków); seed 39: 0.00682 (3/5 bloków); seed 40: 0.0055 (4/5 bloków). Maks. |pozorna poprawa| = 0.00682 — próg akceptacji z configu (0.002, ≥ 3/5 bloków) leży **poniżej** tego szumu (ustalony przed pomiarem; nie zmieniany po fakcie, patrz wnioski).

### Zaakceptowane cechy (kolejność rund) i koszt live

| Runda | Rodzina | klucz | kolumny | rozgrzewka [min] | OOF poprawa | µs / świeca (live, ten sam kod) | stan [B] | parametry |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | VP | `0d279dbbacb8ef81` | 9 | 4285 | 0.133 | 2.4 | 34056 | `{"step":47,"half_life":215,"local_window":8,"neighbor_bins":3,"sigma_divisor":2.4729,"min_sigma":7.6749}` |
| 2 | RP | `31b07b616455aac0` | 7 | 618 | 0.0192 | 3.6 | 133368 | `{"bin_size":48,"half_life":31,"local_window":115,"neighbor_bins":2.7731}` |
| 3 | VP | `fc59edd809201bfb` | 7 | 7056 | 0.0128 | 2.3 | 9208 | `{"step":174,"half_life":354,"local_window":7,"neighbor_bins":2,"sigma_divisor":7.5934,"min_sigma":1.0952}` |

Łącznie live: 8.3 µs na świecę (narzut Pythona dominuje; kernel ≪ 1 µs), stan 172.5 KiB — bez przechowywania historii świec.

### Walidacja (raz): uczenie na dev, ocena na pełnym okresie 2026-08-01 … 2026-09-15

Wiersze: uczenie 329999, walidacja 63697. Zakres był wcześniej pokazywany opisowo (kontrola deweloperska, nie test).

| Wariant | strata | RMSE | strata predykcji 0 | regret | zerowy regret | ≠ KEEP | switch AUC | pair acc | regret na minutach przełączenia | ε=0 akcept. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BASE + stan | 1.84 | 0.0038 | 14.8 | 3.27e-06 | 0.998 | 0 | 0.861 | 0.998 | 0.00149 | 0.998 |
| BASE + stan + zaakceptowane | 1.55 | 0.00348 | 14.8 | 3.27e-06 | 0.998 | 0 | 0.913 | 0.998 | 0.00149 | 0.998 |

Względna poprawa straty walidacyjnej: 0.158.

## Oracle `f4_h120` — status **COMPLETE** (all planned rounds finalized)

K (dev) = 1986, h_min = 120, G* (dev, log) = 36.2521; targety dev sha256 `ed212cb96150…`, full `16e7ae23990b…`; BASE `base-1.0` (`2ecefe76dc1a52ea`); świece `market-2_parser2.0_cls2.1`; kod featgen `65964e28a8d47f4d`; semantyka {'ma': 'ma-2.0', 'indicators': 'ind-2.0', 'vp': 'vp-2.0', 'rp': 'rp-2.0', 'loss': 'adv-sq-1.0', 'probe': 'stump-hist-1.0'}.

Foldy: burn-in 43200 min, granice bloków [43200, 155172, 267144, 379116, 491088, 603060, 715032], embargo 1440 min, wiersze decyzyjne na blok [109732, 109976, 110066, 110077, 110076, 110070]. Ocenionych kandydatów: 783. Peak RSS: 1.972 GB. Koszty [s]: {'io_context': 0.776, 'model_fit_predict': 193.871, 'generate': 284.147, 'probe': 47.603, 'validation': 3.018}.

### Runda 1: FINALIZED (baseline `7b64cefffe447423`)

Baseline OOF (bloki 1–5): strata 57.6, RMSE 0.00886, średni regret 5.97e-06, zerowy regret 0.996, udział akcji ≠ KEEP 2.85e-04, switch AUC 0.544, pair order acc 0.969, minut przełączenia 1843.

| Rodzina | kandydaci | OK | odrzucone rozgrzewką | błąd generatora | kolumn | duplikaty / zdegenerowane | mediana generacji [s] | mediana probe [s] | najlepszy score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MA | 48 | 45 | 3 | 0 | 45 | 0 / 0 | 0.0581 | 0.0409 | 0.0183 |
| MACD | 24 | 24 | 0 | 0 | 48 | 0 / 0 | 0.148 | 0.0809 | 0.0179 |
| BB | 48 | 45 | 3 | 0 | 45 | 0 / 0 | 0.152 | 0.0426 | 0.0117 |
| KC | 48 | 47 | 1 | 0 | 47 | 0 / 0 | 0.115 | 0.04 | 0.0124 |
| ADX | 9 | 8 | 1 | 0 | 40 | 0 / 0 | 1.09 | 0.209 | 0.0153 |
| STOCH | 48 | 45 | 3 | 0 | 45 | 0 / 0 | 0.143 | 0.0339 | 0.014 |
| CHAIKIN | 24 | 21 | 3 | 0 | 42 | 0 / 0 | 0.124 | 0.0771 | 0.00185 |
| VP | 6 | 6 | 0 | 0 | 40 | 0 / 0 | 0.184 | 0.296 | 0.0115 |
| RP | 6 | 6 | 0 | 0 | 42 | 0 / 0 | 0.794 | 0.261 | 0.00833 |

| Rola | Rodzina | klucz | proxy score | OOF poprawa | bloki lepsze | switch AUC | pair acc | regret | parametry |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| finalist | MA | `41805b7dc6dfa094` | 0.0183 | 0.0146 | 4/5 | 0.602 | 0.975 | 1.52e-05 | `{"ma_type":"LINREG","ma_period":179,"source":"close"}` |
| finalist | MACD | `dedaf5eaf11137b7` | 0.0179 | 0.0273 | 5/5 | 0.591 | 0.974 | 7.49e-06 | `{"fast_source":"hlcc4","slow_source":"close","fast_period":167,"slow_period":17,"signal_period":8,"fast_ma_type":"LINREG","slow_ma_type":"HMA","signal_ma_type":"WMA"}` |
| finalist | MA | `3f2f74dbb6d07470` | 0.0173 | 0.0208 | 4/5 | 0.647 | 0.972 | 8.85e-06 | `{"ma_type":"KAMA","ma_period":48,"source":"high"}` |
| finalist | MACD | `4f66172ce6ec2528` | 0.0169 | 0.00513 | 4/5 | 0.637 | 0.967 | 1.33e-05 | `{"fast_source":"hlc3","slow_source":"hlcc4","fast_period":116,"slow_period":3,"signal_period":35,"fast_ma_type":"NW_GAUSS","slow_ma_type":"MGD","signal_ma_type":"NW_GAUSS"}` |
| finalist | ADX | `1549d6c4ff536720` | 0.0153 | -0.00349 | 3/5 | 0.566 | 0.97 | 8.99e-06 | `{"atr_period":79,"posDM_period":581,"negDM_period":11,"adx_period":155,"ma_type_atr":"ALMA","ma_type_posDM":"ALMA","ma_type_negDM":"SWMA_INV","ma_type_adx":"KAMA"}` |
| finalist | ADX | `cae1b883e4bf79c0` | 0.0147 | 0.0112 | 3/5 | 0.577 | 0.967 | 7.89e-06 | `{"atr_period":5,"posDM_period":539,"negDM_period":104,"adx_period":281,"ma_type_atr":"NW_COS","ma_type_posDM":"FWMA","ma_type_negDM":"NW_EPAN","ma_type_adx":"SWMA"}` |
| finalist | STOCH | `8a8739764be79746` | 0.014 | 0.0428 | 5/5 | 0.606 | 0.973 | 9.37e-06 | `{"fastK_period":59,"slowK_period":3,"slowD_period":338,"slowK_ma_type":"FBA","slowD_ma_type":"TEMA"}` |
| finalist | STOCH | `e72a729254016ce8` | 0.0129 | 0.0479 | 5/5 | 0.616 | 0.974 | 6.01e-06 | `{"fastK_period":300,"slowK_period":7,"slowD_period":41,"slowK_ma_type":"VIDYA","slowD_ma_type":"EMA"}` |
| control | MA | `0ee98a43bdf87640` | -6.12e-04 | 0.0152 | 4/5 | 0.547 | 0.972 | 4.92e-06 | `{"ma_type":"HMA","ma_period":5,"source":"open"}` |
| control | STOCH | `56723abce312da5d` | -0.00125 | 0.0886 | 3/5 | 0.524 | 0.966 | 6.95e-06 | `{"fastK_period":962,"slowK_period":711,"slowD_period":21,"slowK_ma_type":"SWMA","slowD_ma_type":"HMA"}` |

Zaakceptowano `e72a729254016ce8`.

### Runda 2: FINALIZED (baseline `2802a76d44fb2af9`)

Baseline OOF (bloki 1–5): strata 54.9, RMSE 0.00864, średni regret 6.01e-06, zerowy regret 0.996, udział akcji ≠ KEEP 5.29e-04, switch AUC 0.616, pair order acc 0.974, minut przełączenia 1843.

| Rodzina | kandydaci | OK | odrzucone rozgrzewką | błąd generatora | kolumn | duplikaty / zdegenerowane | mediana generacji [s] | mediana probe [s] | najlepszy score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MA | 48 | 48 | 0 | 0 | 48 | 0 / 0 | 0.0603 | 0.0397 | 0.00611 |
| MACD | 24 | 24 | 0 | 0 | 48 | 0 / 0 | 0.199 | 0.0755 | 0.0109 |
| BB | 48 | 44 | 4 | 0 | 44 | 0 / 2 | 0.128 | 0.0401 | 0.00211 |
| KC | 48 | 45 | 3 | 0 | 45 | 0 / 1 | 0.104 | 0.04 | 0.00299 |
| ADX | 9 | 9 | 0 | 0 | 45 | 0 / 0 | 0.632 | 0.205 | 0.0269 |
| STOCH | 48 | 45 | 3 | 0 | 45 | 0 / 0 | 0.131 | 0.0367 | 0.00414 |
| CHAIKIN | 24 | 22 | 2 | 0 | 44 | 0 / 0 | 0.173 | 0.0782 | 7.36e-04 |
| VP | 6 | 6 | 0 | 0 | 44 | 0 / 0 | 0.234 | 0.334 | 0.00436 |
| RP | 6 | 6 | 0 | 0 | 42 | 0 / 0 | 0.943 | 0.272 | 0.00957 |

| Rola | Rodzina | klucz | proxy score | OOF poprawa | bloki lepsze | switch AUC | pair acc | regret | parametry |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| finalist | ADX | `c6744f270b5c993f` | 0.0269 | -0.0196 | 4/5 | 0.607 | 0.976 | 1.09e-05 | `{"atr_period":40,"posDM_period":185,"negDM_period":28,"adx_period":737,"ma_type_atr":"SWMA_INV","ma_type_posDM":"FBA","ma_type_negDM":"FWMA","ma_type_adx":"RMA"}` |
| finalist | MACD | `4b4c08b7d907a0c6` | 0.0109 | 0.0838 | 2/5 | 0.615 | 0.96 | 2.58e-05 | `{"fast_source":"high","slow_source":"open","fast_period":548,"slow_period":172,"signal_period":48,"fast_ma_type":"SMA","slow_ma_type":"HMA","signal_ma_type":"DEMA"}` |
| finalist | MACD | `f309e532cf2270f4` | 0.01 | 0.0863 | 3/5 | 0.617 | 0.959 | 2.63e-05 | `{"fast_source":"open","slow_source":"hlc3","fast_period":587,"slow_period":212,"signal_period":19,"fast_ma_type":"EMA","slow_ma_type":"HMA","signal_ma_type":"T3"}` |
| finalist | RP | `858f1bac5a4b956a` | 0.00957 | 0.0112 | 3/5 | 0.633 | 0.968 | 6.13e-06 | `{"bin_size":53,"half_life":56,"local_window":119,"neighbor_bins":3.36}` |
| finalist | RP | `31b07b616455aac0` | 0.00929 | 0.0212 | 4/5 | 0.641 | 0.968 | 6.63e-06 | `{"bin_size":48,"half_life":31,"local_window":115,"neighbor_bins":2.7731}` |
| finalist | MA | `ce73490dca36864c` | 0.00611 | 0.0615 | 2/5 | 0.628 | 0.96 | 2.52e-05 | `{"ma_type":"ALMA","ma_period":1620,"source":"hl2"}` |
| finalist | ADX | `e01339b5c9b4cabc` | 0.00567 | -0.0183 | 3/5 | 0.613 | 0.969 | 8.83e-06 | `{"atr_period":218,"posDM_period":5,"negDM_period":136,"adx_period":77,"ma_type_atr":"HAMMING","ma_type_posDM":"NW_EPAN","ma_type_negDM":"SWMA_INV","ma_type_adx":"SWMA_INV"}` |
| finalist | MA | `1849c5656bc029a7` | 0.00475 | 0.0661 | 3/5 | 0.62 | 0.961 | 2.23e-05 | `{"ma_type":"GMA","ma_period":1053,"source":"ohlc4"}` |
| control | MA | `188467d43dfdaa7c` | -0.00345 | -0.057 | 1/5 | 0.631 | 0.961 | 2.12e-05 | `{"ma_type":"ALMA","ma_period":567,"source":"hl2"}` |
| control | KC | `38d771c522c6cbf6` | -0.00505 | -0.0374 | 2/5 | 0.617 | 0.97 | 1.43e-05 | `{"ma_type":"WMA","ma_period":108,"atr_ma_type":"SMA","atr_period":1147,"source":"close"}` |

Zaakceptowano `f309e532cf2270f4`.

### Runda 3: FINALIZED (baseline `2549e8081458d5d7`)

Baseline OOF (bloki 1–5): strata 50.1, RMSE 0.00826, średni regret 2.63e-05, zerowy regret 0.994, udział akcji ≠ KEEP 0.00232, switch AUC 0.617, pair order acc 0.959, minut przełączenia 1843.

| Rodzina | kandydaci | OK | odrzucone rozgrzewką | błąd generatora | kolumn | duplikaty / zdegenerowane | mediana generacji [s] | mediana probe [s] | najlepszy score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MA | 48 | 47 | 1 | 0 | 47 | 0 / 0 | 0.0538 | 0.0363 | 0.00454 |
| MACD | 24 | 22 | 2 | 0 | 44 | 0 / 0 | 0.226 | 0.071 | 0.00287 |
| BB | 48 | 46 | 2 | 0 | 46 | 0 / 0 | 0.112 | 0.0382 | 0.00183 |
| KC | 48 | 47 | 1 | 0 | 47 | 0 / 1 | 0.116 | 0.038 | 0.00188 |
| ADX | 9 | 9 | 0 | 0 | 45 | 0 / 0 | 1.4 | 0.216 | 0.00592 |
| STOCH | 48 | 45 | 3 | 0 | 45 | 0 / 0 | 0.151 | 0.0377 | 0.00585 |
| CHAIKIN | 24 | 22 | 2 | 0 | 44 | 0 / 0 | 0.126 | 0.0734 | 4.53e-04 |
| VP | 6 | 6 | 0 | 0 | 40 | 0 / 0 | 0.092 | 0.273 | 0.00137 |
| RP | 6 | 6 | 0 | 0 | 42 | 0 / 0 | 0.193 | 0.302 | 0.00122 |

| Rola | Rodzina | klucz | proxy score | OOF poprawa | bloki lepsze | switch AUC | pair acc | regret | parametry |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| finalist | ADX | `be1d330945b90d13` | 0.00592 | 0.0222 | 5/5 | 0.638 | 0.965 | 2.54e-05 | `{"atr_period":169,"posDM_period":6,"negDM_period":15,"adx_period":808,"ma_type_atr":"NW_BIW","ma_type_posDM":"RMA","ma_type_negDM":"SMA","ma_type_adx":"NW_COS"}` |
| finalist | STOCH | `51697ea0aa8d42d0` | 0.00585 | 0.00577 | 3/5 | 0.621 | 0.961 | 1.84e-05 | `{"fastK_period":183,"slowK_period":1474,"slowD_period":910,"slowK_ma_type":"HAMMING","slowD_ma_type":"TEMA"}` |
| finalist | MA | `3099cca238ac44b8` | 0.00454 | 0.0088 | 5/5 | 0.649 | 0.962 | 3.02e-05 | `{"ma_type":"KAMA","ma_period":10,"source":"ohlc4"}` |
| finalist | MACD | `ada2ad95ff8e75b0` | 0.00287 | 0.0191 | 4/5 | 0.635 | 0.962 | 3.16e-05 | `{"fast_source":"ohlc4","slow_source":"hlcc4","fast_period":103,"slow_period":960,"signal_period":1530,"fast_ma_type":"HAMMING","slow_ma_type":"DEMA","signal_ma_type":"KAMA"}` |
| finalist | MACD | `1c4ce2e78cb70c5f` | 0.00276 | 0.011 | 3/5 | 0.655 | 0.962 | 2.02e-05 | `{"fast_source":"hl2","slow_source":"close","fast_period":3,"slow_period":216,"signal_period":22,"fast_ma_type":"HAMMING","slow_ma_type":"WMA","signal_ma_type":"TRIMA"}` |
| finalist | KC | `3730a5b1dc8996b2` | 0.00188 | 0.0113 | 5/5 | 0.637 | 0.961 | 3.23e-05 | `{"ma_type":"T3","ma_period":10,"atr_ma_type":"NW_EPAN","atr_period":32,"source":"hlcc4"}` |
| finalist | KC | `2771dd25f6ea3c12` | 0.00186 | 0.0114 | 5/5 | 0.642 | 0.959 | 2.74e-05 | `{"ma_type":"KAMA","ma_period":8,"atr_ma_type":"NW_BIW","atr_period":1488,"source":"ohlc4"}` |
| finalist | BB | `91af4074b36f49d6` | 0.00183 | 0.0161 | 5/5 | 0.643 | 0.962 | 2.53e-05 | `{"ma_type":"T3","ma_period":11,"ma_source":"hl2","std_ma_type":"NW_EPAN","std_ma_period":17,"std_source":"open"}` |
| control | STOCH | `bc65541153babc48` | -1.24e-04 | 0.00218 | 4/5 | 0.624 | 0.959 | 2.53e-05 | `{"fastK_period":211,"slowK_period":4,"slowD_period":5,"slowK_ma_type":"KAMA","slowD_ma_type":"TEMA"}` |
| control | MACD | `2347972f2c20aa78` | -0.00892 | 0.0105 | 4/5 | 0.614 | 0.959 | 3.13e-05 | `{"fast_source":"close","slow_source":"hlc3","fast_period":514,"slow_period":454,"signal_period":2,"fast_ma_type":"ALMA","slow_ma_type":"WMA","signal_ma_type":"SMA"}` |

Zaakceptowano `be1d330945b90d13`.

### Proxy vs pełny model

Sprawdzonych pełnym modelem: 30 (finaliści 24, kontrolni 6). Spearman(proxy, poprawa OOF) = 0.177 (wszyscy), -0.0087 (finaliści); zgodność znaku 0.77. Fałszywie dodatnie (proxy > 0, OOF ≤ 0): 3; fałszywie ujemne (proxy ≤ 0, OOF > próg): 4. Kontrola poprawy decyzji: metryki decyzji przy progu KEEP są zwykle niezmienione (model nie przewiduje dodatniej przewagi), diagnostyki `switch_auc` / `pair_order_acc` pokazują, czy ranking akcji się poprawia.

### Szum samej kontroli pełnym modelem

Baseline rundy 1 (bez kandydata) przeuczony z innymi seedami LightGBM i porównany z baseline'em seed 37 jak kandydat: seed 38: -0.00377 (2/5 bloków); seed 39: -0.0127 (3/5 bloków); seed 40: 0.00439 (3/5 bloków). Maks. |pozorna poprawa| = 0.0127 — próg akceptacji z configu (0.002, ≥ 3/5 bloków) leży **poniżej** tego szumu (ustalony przed pomiarem; nie zmieniany po fakcie, patrz wnioski).

### Zaakceptowane cechy (kolejność rund) i koszt live

| Runda | Rodzina | klucz | kolumny | rozgrzewka [min] | OOF poprawa | µs / świeca (live, ten sam kod) | stan [B] | parametry |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | STOCH | `e72a729254016ce8` | 1 | 1607 | 0.0479 | 15.6 | 9840 | `{"fastK_period":300,"slowK_period":7,"slowD_period":41,"slowK_ma_type":"VIDYA","slowD_ma_type":"EMA"}` |
| 2 | MACD | `f309e532cf2270f4` | 2 | 3535 | 0.0863 | 14.2 | 3016 | `{"fast_source":"open","slow_source":"hlc3","fast_period":587,"slow_period":212,"signal_period":19,"fast_ma_type":"EMA","slow_ma_type":"HMA","signal_ma_type":"T3"}` |
| 3 | ADX | `be1d330945b90d13` | 5 | 979 | 0.0222 | 36.5 | 16016 | `{"atr_period":169,"posDM_period":6,"negDM_period":15,"adx_period":808,"ma_type_atr":"NW_BIW","ma_type_posDM":"RMA","ma_type_negDM":"SMA","ma_type_adx":"NW_COS"}` |

Łącznie live: 66.3 µs na świecę (narzut Pythona dominuje; kernel ≪ 1 µs), stan 28.2 KiB — bez przechowywania historii świec.

### Walidacja (raz): uczenie na dev, ocena na pełnym okresie 2026-08-01 … 2026-09-15

Wiersze: uczenie 329999, walidacja 63697. Zakres był wcześniej pokazywany opisowo (kontrola deweloperska, nie test).

| Wariant | strata | RMSE | strata predykcji 0 | regret | zerowy regret | ≠ KEEP | switch AUC | pair acc | regret na minutach przełączenia | ε=0 akcept. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BASE + stan | 6.25 | 0.00827 | 14.2 | 3.01e-06 | 0.997 | 0 | 0.695 | 0.989 | 0.00114 | 0.997 |
| BASE + stan + zaakceptowane | 6.12 | 0.00819 | 14.2 | 4.61e-06 | 0.997 | 4.24e-04 | 0.778 | 0.992 | 0.00114 | 0.997 |

Względna poprawa straty walidacyjnej: 0.0208.

## Benchmark (pomiar)

`benchmarks/featgen_bench.py`: pełny szereg 850 392 minut, konfiguracja reprezentatywna rodziny, mediana z 5 (ciepło), zimny start = nowy proces z pustym `NUMBA_CACHE_DIR` (kompilacja).

| Rodzina (konfiguracja) | zimny 1. wywołanie [s] | generacja [s] mediana [min–max] | ns / świeca | kolumn | probe wszystkich kolumn [s] |
| --- | --- | --- | --- | --- | --- |
| MA | 4.04 | 0.025 [0.024–0.026] | 29 | 1 | 0.028 |
| MA_FIR2000 | 0.00 | 2.606 [2.355–2.758] | 3065 | 1 | 0.025 |
| MACD | 0.00 | 0.046 [0.039–0.049] | 54 | 2 | 0.076 |
| BB | 0.00 | 0.081 [0.075–0.093] | 95 | 1 | 0.032 |
| KC | 0.17 | 0.037 [0.037–0.039] | 44 | 1 | 0.032 |
| ADX | 0.00 | 0.103 [0.097–0.117] | 121 | 5 | 0.200 |
| STOCH | 0.31 | 0.147 [0.133–0.163] | 173 | 1 | 0.040 |
| CHAIKIN | 0.09 | 0.065 [0.064–0.066] | 77 | 2 | 0.084 |
| VP | 0.56 | 0.113 [0.110–0.134] | 133 | 7 | 0.300 |
| RP | 0.63 | 0.629 [0.569–0.685] | 740 | 7 | 0.232 |

Zimny start łącznie ≈ 5.8 s (głównie jedna kompilacja dyspozytora MA przy pierwszym wywołaniu); później cache Numba. Peak RSS procesu benchmarku 0.707 GB. VRAM: nieużywany.

| Oracle | kandydaci | czas ścienny [s] | generacja [s] | probe [s] | modele (OOF baseline + kontrole) [s] | walidacja [s] | I/O [s] | kandydaci / s (screening) | peak RSS [GB] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| f4_h0 | 783 | 464 | 178 | 30.6 | 236 | 5.07 | 0.637 | 3.75 | 1.83 |
| f4_h120 | 783 | 547 | 284 | 47.6 | 194 | 3.02 | 0.776 | 2.36 | 1.97 |

**Szacunek pełnego wyszukiwania.** Przestrzeń parametrów jest praktycznie nieprzeliczalna (np. MACD: 8² źródeł × 1000 × 2000 × 2000 okresów × 25² × 22 rodzajów ≈ 3,5·10¹⁵ konfiguracji), więc przeszukanie całości nie jest celem. Koszt zmierzony: ~0.27 s na kandydata (generacja + probe, 1 proces) i ~79 s na rundę modeli (baseline + 10 kontroli). Etapowe wyszukiwanie np. 20 rund × 2000 kandydatów ≈ 3.4 h na Oracle w jednym procesie; screening jest niezależny po kandydatach, więc pula procesów (spawn, np. 8 × 2 wątki) skróciłaby go kilkukrotnie (niezmierzone). 25 Oracle'i × okresy mnożą koszt; magazyn cech jest współdzielony.

## Wnioski i ograniczenia

- **f4_h0:** ranking proxy przewiduje poprawę pełnego modelu (Spearman i zgodność znaku w tabeli), zaakceptowane grupy (VP, RP, VP) poprawiają stratę OOF i walidacyjną oraz `switch_auc`. Decyzje przy progu KEEP nie zmieniają się: model nigdy nie przewiduje dodatniej przewagi, a KEEP jest optymalny w ~99,7% minut stanu referencyjnego. To wynik o jakości ocen akcji, nie o lepszych decyzjach.
- **f4_h120: wynik negatywny dla proxy.** Ranking proxy nie przewiduje poprawy pełnego modelu (Spearman ≈ 0 wśród finalistów, fałszywie dodatnie i ujemne), a sama kontrola pełnym modelem ma szum rzędu ±1,3% (seed). Target ma cięższe ogony (RMSE ~2× f4_h0); strata kwadratowa jest zdominowana przez nieliczne minuty, stump z |δ| ≤ 0,01 i min. 2000 wierszy ich nie oddaje. **Selekcja dla tego Oracle'a nie jest gotowa.** Zaakceptowane cechy poprawiają walidację tylko o ~2%, a regret walidacyjny lekko rośnie.
- **Próg akceptacji poniżej szumu** (0,2% vs zmierzone 0,7–1,3%). Rekomendacja na kolejną wersję configu (decyzja użytkownika, nowy katalog przebiegu): próg względem zmierzonego szumu (np. ≥ 2× maks. rozrzut seedów) i ≥ 4/5 bloków albo uśrednianie kontroli po kilku seedach; dla celów o ciężkich ogonach rozważyć inną stratę (np. Huber na przewagach lub wagi minut przełączenia) — to zmiana kontraktu straty, nie wprowadzona po fakcie.
- Foldy wewnętrzne są deweloperskie (target zna przyszłość do końca okresu); walidacja na pełnym okresie po 2026-08-01 jest jedynym podziałem bez przecieku etykiet, ale ten zakres był wcześniej oglądany.
- Stan warunkujący pochodzi z referencji Oracle'a (wiedza z przyszłości); przyrosty są warunkowe względem niego, nie dla Studenta w jego własnym stanie.
- Pilot obejmuje 2 z 25 Oracle'i, 3 rundy, 261 kandydatów na rundę; VP/RP z `half_life ≤ 2160`; MAMA i rodziny `tindicators` nieprzeniesione; GPU nieużyte (koszt dominuje generacja O(n) i LightGBM na CPU).

