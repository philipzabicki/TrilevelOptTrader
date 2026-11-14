# Pilot selekcji cech soft v5 — 2 nauczycieli × 2 generacje × 9 generatorów × 64 (20261114)

Kontrakt: [docs/feature_generators_soft_v5_contract.md](../docs/feature_generators_soft_v5_contract.md); config `configs/feature_generators_soft_v5.json`; instrukcja `TRILEVELOPTTRADER_BASE25_SOFT_CE_CV_GENERATORS_V5_20261114.md` §12. Dane: `data/results/featgen/soft_v5/pilot/<id>/`.

## 1. Status

Pilot **COMPLETE**: 36/36 study, 2304 poprawnych unikalnych ocen. f0.25_h0__tau0.001__W15__tev2: COMPLETE, weryfikacja True. funl_h0__tau0.001__W15__tev2: COMPLETE, weryfikacja True.

COMPLETE opisuje wykonanie zakresu; nie oznacza wartości tradingowej i nie wskazuje najlepszego nauczyciela. Wyniki v5 nie są bezpośrednio porównywalne z v4.

## 2. Study (per nauczyciel, generacja, generator)

| teacher | generation | generator | x_before | x_after | valid | duplicates | rejected | failed | decision | best_score | best_s0 | best_penalty | mean_ce_control | best_mean_ce | study_s | prep_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| f0.25_h0 | 1 | RP | 25 | 53 | 64 | 0 | 0 | 0 | CONFIG | 0.0459 | 0.0459 | 0.0000 | 1.0671 | 1.0181 | 101.9283 | 1.6561 |
| f0.25_h0 | 1 | VP | 53 | 73 | 64 | 0 | 0 | 0 | CONFIG | 0.0047 | 0.0084 | 0.0037 | 1.0885 | 1.0793 | 76.0776 | 43.5942 |
| f0.25_h0 | 1 | ADX | 73 | 78 | 64 | 0 | 0 | 0 | CONFIG | 0.0045 | 0.0073 | 0.0028 | 1.0851 | 1.0772 | 48.5412 | 55.1235 |
| f0.25_h0 | 1 | MACD | 78 | 80 | 64 | 0 | 0 | 0 | CONFIG | 0.0025 | 0.0029 | 3.729e-04 | 1.0525 | 1.0495 | 51.9586 | 55.7155 |
| f0.25_h0 | 1 | CHAIKIN | 80 | 82 | 64 | 0 | 0 | 0 | CONFIG | 0.0032 | 0.0035 | 2.538e-04 | 1.0512 | 1.0476 | 46.9074 | 58.6686 |
| f0.25_h0 | 1 | KC | 82 | 83 | 64 | 0 | 0 | 0 | CONFIG | 0.0022 | 0.0031 | 9.566e-04 | 1.0560 | 1.0527 | 43.9754 | 63.1977 |
| f0.25_h0 | 1 | BB | 83 | 83 | 64 | 0 | 0 | 0 | EMPTY_ADD | 0.0000 | 0.0000 | 0.0000 | 1.0478 | 1.0478 | 16.1735 | 59.5061 |
| f0.25_h0 | 1 | STOCH | 83 | 84 | 64 | 0 | 0 | 0 | CONFIG | 1.112e-04 | 1.112e-04 | 0.0000 | 1.0478 | 1.0476 | 25.2076 | 59.5061 |
| f0.25_h0 | 1 | MA | 84 | 85 | 64 | 1 | 0 | 0 | CONFIG | 0.0022 | 0.0040 | 0.0018 | 1.0554 | 1.0512 | 38.5323 | 58.3185 |
| f0.25_h0 | 2 | RP | 85 | 113 | 64 | 0 | 0 | 0 | CONFIG | 0.0075 | 0.0104 | 0.0029 | 1.0587 | 1.0478 | 129.9311 | 58.4444 |
| f0.25_h0 | 2 | VP | 113 | 149 | 64 | 0 | 0 | 0 | CONFIG | 0.0013 | 0.0037 | 0.0025 | 1.0629 | 1.0589 | 109.8775 | 77.3495 |
| f0.25_h0 | 2 | ADX | 149 | 154 | 64 | 0 | 0 | 0 | CONFIG | 0.0020 | 0.0080 | 0.0061 | 1.0461 | 1.0377 | 70.2809 | 93.7654 |
| f0.25_h0 | 2 | MACD | 154 | 156 | 64 | 0 | 0 | 0 | CONFIG | 4.803e-04 | 0.0054 | 0.0049 | 1.0574 | 1.0518 | 47.3763 | 100.6489 |
| f0.25_h0 | 2 | CHAIKIN | 156 | 158 | 64 | 0 | 0 | 0 | CONFIG | 3.687e-04 | 0.0049 | 0.0045 | 1.0076 | 1.0027 | 64.4227 | 103.1711 |
| f0.25_h0 | 2 | KC | 158 | 159 | 64 | 0 | 0 | 0 | CONFIG | 8.856e-06 | 9.728e-04 | 9.640e-04 | 1.0239 | 1.0229 | 28.8476 | 108.6570 |
| f0.25_h0 | 2 | BB | 159 | 160 | 64 | 0 | 0 | 0 | CONFIG | 5.945e-05 | 1.494e-04 | 8.992e-05 | 1.0240 | 1.0239 | 28.4307 | 106.1606 |
| f0.25_h0 | 2 | STOCH | 160 | 160 | 64 | 0 | 0 | 0 | EMPTY_ADD | 0.0000 | 0.0000 | 0.0000 | 1.0236 | 1.0236 | 27.8472 | 113.4164 |
| f0.25_h0 | 2 | MA | 160 | 161 | 64 | 0 | 0 | 0 | CONFIG | 0.0014 | 0.0029 | 0.0015 | 1.0236 | 1.0206 | 28.0958 | 113.4164 |
| funl_h0 | 1 | RP | 25 | 53 | 64 | 0 | 0 | 0 | CONFIG | 0.0036 | 0.0036 | 0.0000 | 0.6574 | 0.6550 | 100.8587 | 1.7250 |
| funl_h0 | 1 | VP | 53 | 81 | 64 | 0 | 0 | 0 | CONFIG | 0.0015 | 0.0015 | 0.0000 | 0.6524 | 0.6514 | 96.2504 | 45.3076 |
| funl_h0 | 1 | ADX | 81 | 86 | 64 | 0 | 0 | 0 | CONFIG | 0.0028 | 0.0028 | 0.0000 | 0.6504 | 0.6485 | 79.0916 | 61.6003 |
| funl_h0 | 1 | MACD | 86 | 88 | 64 | 0 | 0 | 0 | CONFIG | 0.0014 | 0.0014 | 0.0000 | 0.6470 | 0.6460 | 69.6426 | 63.0484 |
| funl_h0 | 1 | CHAIKIN | 88 | 90 | 64 | 0 | 0 | 0 | CONFIG | 2.593e-04 | 2.593e-04 | 0.0000 | 0.6454 | 0.6453 | 65.4429 | 66.5522 |
| funl_h0 | 1 | KC | 90 | 91 | 64 | 0 | 0 | 0 | CONFIG | 7.723e-04 | 7.723e-04 | 0.0000 | 0.6454 | 0.6449 | 62.1270 | 65.6723 |
| funl_h0 | 1 | BB | 91 | 92 | 64 | 0 | 0 | 0 | CONFIG | 3.903e-04 | 3.903e-04 | 0.0000 | 0.6436 | 0.6434 | 59.1046 | 67.2250 |
| funl_h0 | 1 | STOCH | 92 | 93 | 64 | 0 | 0 | 0 | CONFIG | 3.324e-04 | 3.341e-04 | 1.708e-06 | 0.6429 | 0.6427 | 56.9809 | 65.2550 |
| funl_h0 | 1 | MA | 93 | 94 | 64 | 0 | 0 | 0 | CONFIG | 2.995e-04 | 3.267e-04 | 2.725e-05 | 0.6429 | 0.6427 | 59.3377 | 67.8433 |
| funl_h0 | 2 | RP | 94 | 122 | 64 | 0 | 0 | 0 | CONFIG | 1.000e-05 | 1.000e-05 | 0.0000 | 0.6428 | 0.6428 | 133.5574 | 68.3292 |
| funl_h0 | 2 | VP | 122 | 142 | 64 | 0 | 0 | 0 | CONFIG | 9.702e-05 | 1.139e-04 | 1.686e-05 | 0.6426 | 0.6426 | 133.8826 | 82.9199 |
| funl_h0 | 2 | ADX | 142 | 147 | 64 | 0 | 0 | 0 | CONFIG | 1.600e-04 | 1.600e-04 | 0.0000 | 0.6426 | 0.6425 | 107.3495 | 101.7729 |
| funl_h0 | 2 | MACD | 147 | 149 | 64 | 0 | 0 | 0 | CONFIG | 3.118e-04 | 3.118e-04 | 0.0000 | 0.6427 | 0.6425 | 94.7394 | 98.3562 |
| funl_h0 | 2 | CHAIKIN | 149 | 151 | 64 | 0 | 0 | 0 | CONFIG | 1.544e-04 | 2.057e-04 | 5.135e-05 | 0.6423 | 0.6421 | 77.3378 | 108.5317 |
| funl_h0 | 2 | KC | 151 | 152 | 64 | 0 | 0 | 0 | CONFIG | 1.528e-04 | 1.624e-04 | 9.692e-06 | 0.6422 | 0.6420 | 66.9902 | 96.4696 |
| funl_h0 | 2 | BB | 152 | 153 | 64 | 0 | 0 | 0 | CONFIG | 7.605e-05 | 7.605e-05 | 0.0000 | 0.6420 | 0.6420 | 47.9490 | 83.6713 |
| funl_h0 | 2 | STOCH | 153 | 154 | 64 | 0 | 0 | 0 | CONFIG | 2.152e-04 | 2.152e-04 | 0.0000 | 0.6422 | 0.6421 | 62.8559 | 80.9462 |
| funl_h0 | 2 | MA | 154 | 155 | 64 | 2 | 0 | 0 | CONFIG | 5.447e-05 | 8.614e-05 | 3.167e-05 | 0.6418 | 0.6418 | 50.2625 | 85.5550 |

`x_before/x_after` = liczba kolumn BASE+ przed / po; `best_*` = najlepsza poprawna ocena study (także gdy wygrywa EMPTY_ADD); średnie CE na ocenianych minutach pięciu walidacji. Parametry zwycięzców, CE per fold: `reports/soft_v5/pilot_studies.csv`, `reports/soft_v5/pilot_best_per_fold.csv`.

![najlepsze score](soft_v5/pilot_best_scores.png)

### Wybrane konfiguracje — f0.25_h0__tau0.001__W15__tev2

Końcowy BASE+: **161** kolumn (25 BASE25 + 136), hash `9299e79937b89abe`.

| generation | generator | key | columns | score | s0 | params |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | RP | 3c66b6de53ef3687 | 28 | 0.0459 | 0.0459 | {"all_local_window": 109, "bin_size": 152, "distance_power": 1.0, "long_half_life": 20065, "long_local_window": 101, "medium_half_life": 6943, "medium_local_window": 33, "min_reaction_strength": 0.0, "neighbor_bins": 0.2645161128664138, "short_half_life": 54, "short_local_window": 43, "wick_power": 1.0} |
| 1 | VP | 5b5337ece0e43b55 | 20 | 0.0047 | 0.0084 | {"all_local_window": 1, "all_min_sigma": 7.143883747787569, "all_sigma_divisor": 6.199729179949268, "all_step": 87, "long_half_life": 21604, "long_local_window": 2, "long_min_sigma": 9.67762496333293, "long_sigma_divisor": 6.829493431228876, "long_step": 169, "medium_half_life": 6222, "medium_local_window": 8, "medium_min_sigma": 3.248225358587198, "medium_sigma_divisor": 2.6064500455807846, "medium_step": 197, "neighbor_bins": 1, "short_half_life": 3665, "short_local_window": 2, "short_min_sigma": 9.00861498141713, "short_sigma_divisor": 4.284562365875932, "short_step": 72} |
| 1 | ADX | cea464149d86b28d | 5 | 0.0045 | 0.0073 | {"adx_period": 6, "atr_period": 4, "ma_type_adx": "FWMA", "ma_type_atr": "SWMA", "ma_type_negDM": "SWMA_INV", "ma_type_posDM": "VIDYA", "negDM_period": 618, "posDM_period": 29} |
| 1 | MACD | db36e81a301b9b4d | 2 | 0.0025 | 0.0029 | {"fast_ma_type": "SMA", "fast_period": 385, "fast_source": "close", "signal_ma_type": "TRIMA", "signal_period": 30, "slow_ma_type": "FBA", "slow_period": 56, "slow_source": "hl2"} |
| 1 | CHAIKIN | 9ab1b51a6c53b0cc | 2 | 0.0032 | 0.0035 | {"fast_ma_type": "T3", "fast_period": 458, "slow_ma_type": "LINREG", "slow_period": 272} |
| 1 | KC | e69b2795cdd8cf92 | 1 | 0.0022 | 0.0031 | {"atr_ma_type": "TRIMA", "atr_period": 954, "ma_period": 1131, "ma_type": "EMA", "source": "hlc3"} |
| 1 | STOCH | 0795519c46b723ff | 1 | 1.112e-04 | 1.112e-04 | {"fastK_period": 789, "slowD_ma_type": "T3", "slowD_period": 57, "slowK_ma_type": "NW_EPAN", "slowK_period": 1174} |
| 1 | MA | 51df2aedf807fa19 | 1 | 0.0022 | 0.0040 | {"ma_period": 170, "ma_type": "VIDYA", "source": "hlc3"} |
| 2 | RP | d74e618169079a3b | 28 | 0.0075 | 0.0104 | {"all_local_window": 54, "bin_size": 90, "distance_power": 1.0, "long_half_life": 15112, "long_local_window": 78, "medium_half_life": 927, "medium_local_window": 120, "min_reaction_strength": 0.0, "neighbor_bins": 3.7887868408323198, "short_half_life": 566, "short_local_window": 22, "wick_power": 1.0} |
| 2 | VP | 876021a4d57052c5 | 36 | 0.0013 | 0.0037 | {"all_local_window": 1, "all_min_sigma": 4.2092822474647935, "all_sigma_divisor": 7.169092526783051, "all_step": 14, "long_half_life": 94359, "long_local_window": 1, "long_min_sigma": 4.40338977095162, "long_sigma_divisor": 5.855052558566853, "long_step": 114, "medium_half_life": 7154, "medium_local_window": 6, "medium_min_sigma": 1.1687569557249118, "medium_sigma_divisor": 5.708573013157616, "medium_step": 226, "neighbor_bins": 3, "short_half_life": 65, "short_local_window": 7, "short_min_sigma": 7.787618956267913, "short_sigma_divisor": 4.75399077831789, "short_step": 393} |
| 2 | ADX | 0b77d51454607593 | 5 | 0.0020 | 0.0080 | {"adx_period": 12, "atr_period": 2, "ma_type_adx": "NW_BIW", "ma_type_atr": "SWMA", "ma_type_negDM": "RMA", "ma_type_posDM": "VIDYA", "negDM_period": 1118, "posDM_period": 23} |
| 2 | MACD | 7e3962c3d5dbb8bc | 2 | 4.803e-04 | 0.0054 | {"fast_ma_type": "GMA", "fast_period": 184, "fast_source": "low", "signal_ma_type": "VIDYA", "signal_period": 8, "slow_ma_type": "T3", "slow_period": 380, "slow_source": "hlcc4"} |
| 2 | CHAIKIN | c2363435902eab28 | 2 | 3.687e-04 | 0.0049 | {"fast_ma_type": "EMA", "fast_period": 29, "slow_ma_type": "NW_GAUSS", "slow_period": 907} |
| 2 | KC | 5b12fc002d507353 | 1 | 8.856e-06 | 9.728e-04 | {"atr_ma_type": "VIDYA", "atr_period": 1036, "ma_period": 94, "ma_type": "DEMA", "source": "close"} |
| 2 | BB | 83c224e2a36dc551 | 1 | 5.945e-05 | 1.494e-04 | {"ma_period": 1105, "ma_source": "hlcc4", "ma_type": "VIDYA", "std_ma_period": 20, "std_ma_type": "EMA", "std_source": "hlc3"} |
| 2 | MA | 59f3077da9c8dc9c | 1 | 0.0014 | 0.0029 | {"ma_period": 1616, "ma_type": "SMA", "source": "high"} |

### Wybrane konfiguracje — funl_h0__tau0.001__W15__tev2

Końcowy BASE+: **155** kolumn (25 BASE25 + 130), hash `f82a6d822260f768`.

| generation | generator | key | columns | score | s0 | params |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | RP | 3ee20a528b17e689 | 28 | 0.0036 | 0.0036 | {"all_local_window": 13, "bin_size": 15, "distance_power": 1.0, "long_half_life": 25751, "long_local_window": 87, "medium_half_life": 4225, "medium_local_window": 20, "min_reaction_strength": 0.0, "neighbor_bins": 5.195363166942731, "short_half_life": 34, "short_local_window": 60, "wick_power": 1.0} |
| 1 | VP | 3f0a543407dd373e | 28 | 0.0015 | 0.0015 | {"all_local_window": 7, "all_min_sigma": 2.7837202845632962, "all_sigma_divisor": 5.498910326699262, "all_step": 139, "long_half_life": 64745, "long_local_window": 5, "long_min_sigma": 3.72359381035612, "long_sigma_divisor": 3.074199035385999, "long_step": 45, "medium_half_life": 4771, "medium_local_window": 4, "medium_min_sigma": 9.47738036648569, "medium_sigma_divisor": 6.659772128612002, "medium_step": 358, "neighbor_bins": 2, "short_half_life": 30, "short_local_window": 8, "short_min_sigma": 2.3925858154067305, "short_sigma_divisor": 2.8562483537551353, "short_step": 8} |
| 1 | ADX | 5925e52172ad0aa3 | 5 | 0.0028 | 0.0028 | {"adx_period": 179, "atr_period": 1229, "ma_type_adx": "EMA", "ma_type_atr": "FWMA", "ma_type_negDM": "NW_EPAN", "ma_type_posDM": "NW_BIW", "negDM_period": 8, "posDM_period": 4} |
| 1 | MACD | 110e4b9d44155d59 | 2 | 0.0014 | 0.0014 | {"fast_ma_type": "WMA", "fast_period": 399, "fast_source": "hlc3", "signal_ma_type": "NW_GAUSS", "signal_period": 17, "slow_ma_type": "T3", "slow_period": 3, "slow_source": "low"} |
| 1 | CHAIKIN | 825c744a856bc4dd | 2 | 2.593e-04 | 2.593e-04 | {"fast_ma_type": "NW_EPAN", "fast_period": 3, "slow_ma_type": "ALMA", "slow_period": 101} |
| 1 | KC | d714a7801f1a4717 | 1 | 7.723e-04 | 7.723e-04 | {"atr_ma_type": "EMA", "atr_period": 40, "ma_period": 5, "ma_type": "SWMA", "source": "open"} |
| 1 | BB | 9c80fb89e1c50633 | 1 | 3.903e-04 | 3.903e-04 | {"ma_period": 70, "ma_source": "open", "ma_type": "ALMA", "std_ma_period": 184, "std_ma_type": "NW_GAUSS", "std_source": "hlcc4"} |
| 1 | STOCH | 5cd9d18d56f77993 | 1 | 3.324e-04 | 3.341e-04 | {"fastK_period": 73, "slowD_ma_type": "SWMA", "slowD_period": 21, "slowK_ma_type": "NW_GAUSS", "slowK_period": 3} |
| 1 | MA | 7a4722f0e74683f6 | 1 | 2.995e-04 | 3.267e-04 | {"ma_period": 21, "ma_type": "HMA", "source": "low"} |
| 2 | RP | 9f48d44735339bb7 | 28 | 1.000e-05 | 1.000e-05 | {"all_local_window": 18, "bin_size": 70, "distance_power": 1.0, "long_half_life": 11208, "long_local_window": 22, "medium_half_life": 1658, "medium_local_window": 15, "min_reaction_strength": 0.0, "neighbor_bins": 0.6523829211811989, "short_half_life": 108, "short_local_window": 55, "wick_power": 1.0} |
| 2 | VP | 0fecf3a8e81f0af9 | 20 | 9.702e-05 | 1.139e-04 | {"all_local_window": 4, "all_min_sigma": 9.15356699543681, "all_sigma_divisor": 4.390294322504402, "all_step": 351, "long_half_life": 148130, "long_local_window": 6, "long_min_sigma": 2.065992976626616, "long_sigma_divisor": 6.363694871512161, "long_step": 35, "medium_half_life": 5358, "medium_local_window": 1, "medium_min_sigma": 7.412192989167647, "medium_sigma_divisor": 7.3142874828376385, "medium_step": 325, "neighbor_bins": 1, "short_half_life": 38, "short_local_window": 1, "short_min_sigma": 0.8530852765743149, "short_sigma_divisor": 2.785367921748834, "short_step": 42} |
| 2 | ADX | b5da76d0d4427b8c | 5 | 1.600e-04 | 1.600e-04 | {"adx_period": 10, "atr_period": 1240, "ma_type_adx": "TRIMA", "ma_type_atr": "FBA", "ma_type_negDM": "EMA", "ma_type_posDM": "SMA", "negDM_period": 19, "posDM_period": 2} |
| 2 | MACD | 2317d5baaf20a0f6 | 2 | 3.118e-04 | 3.118e-04 | {"fast_ma_type": "FWMA", "fast_period": 47, "fast_source": "ohlc4", "signal_ma_type": "FWMA", "signal_period": 6, "slow_ma_type": "SWMA", "slow_period": 2, "slow_source": "close"} |
| 2 | CHAIKIN | fdc2bbcd342a178e | 2 | 1.544e-04 | 2.057e-04 | {"fast_ma_type": "WMA", "fast_period": 117, "slow_ma_type": "DEMA", "slow_period": 139} |
| 2 | KC | f286672faa5990e8 | 1 | 1.528e-04 | 1.624e-04 | {"atr_ma_type": "RMA", "atr_period": 11, "ma_period": 33, "ma_type": "TEMA", "source": "low"} |
| 2 | BB | 0d6da4cbdd3c69d2 | 1 | 7.605e-05 | 7.605e-05 | {"ma_period": 63, "ma_source": "close", "ma_type": "VWMA", "std_ma_period": 39, "std_ma_type": "NW_COS", "std_source": "hlcc4"} |
| 2 | STOCH | d8b43cbf4a7e5e71 | 1 | 2.152e-04 | 2.152e-04 | {"fastK_period": 28, "slowD_ma_type": "DEMA", "slowD_period": 1445, "slowK_ma_type": "SWMA", "slowK_period": 9} |
| 2 | MA | bb14bf2ed6603aa4 | 1 | 5.447e-05 | 8.614e-05 | {"ma_period": 6, "ma_type": "TEMA", "source": "close"} |

## 3. Weryfikacja

- f0.25_h0__tau0.001__W15__tev2: ok = **True** (study True, łańcuch hashy S True, stany generatorów True, Parquet BASE+ True, ponowna ocena ostatniej przyjętej konfiguracji od zera bez cache F0: True (0.0014246431014352942 vs 0.0014246431014352942)).
- funl_h0__tau0.001__W15__tev2: ok = **True** (study True, łańcuch hashy S True, stany generatorów True, Parquet BASE+ True, ponowna ocena ostatniej przyjętej konfiguracji od zera bez cache F0: True (5.4474335899794654e-05 vs 5.4474335899794654e-05)).

- Rodzina 216: adresowalnych 216/216, unikalnych 216, błędnych 0; integralność plików z `verify.json` rodziny (ok = True) reużyta; podłączenie do sterownika sprawdzone dla 3 id (bez fitów).
- Historyczne artefakty v4 / rodziny / base-1.0 niezmienione: True; stara metryka odmawia soft: True.

## 4. Czasy i zasoby

- f0.25_h0__tau0.001__W15__tev2: szczyt RSS procesu 5.70 GB, sesje 10 workerów, sekwencja 2175 s, finalizacja 172 s.
- funl_h0__tau0.001__W15__tev2: szczyt RSS procesu 6.38 GB, sesje 10 workerów, sekwencja 2762 s, finalizacja 166 s.

Dwa procesy równolegle (po jednym na nauczyciela), po 10 workerów (wątki: generacja + foldy) i 10 wątków Numba dla F0; 20 wątków logicznych CPU (i7-13650HX), 64 GB RAM. GPU nieużywane: jądra korekt są małe, sekwencyjne po drzewach i ograniczone dostępem do histogramów; wariant GPU nie był mierzony (nieweryfikowany).

## 5. Plan pełnej rodziny (PREPARED_NOT_RUN)

`data/results/featgen/soft_v5/family_plan/plan.json` (klucz `996aa1624b2e91f0`): 3888 study (216 × 2 × 9), budżety n = max(64, 8·⌊300·przepustowość/8⌋):

| generator | throughput_evals_s | budget |
| --- | --- | --- |
| RP | 0.5647 | 168 |
| VP | 0.6308 | 184 |
| ADX | 0.8683 | 256 |
| MACD | 1.0876 | 320 |
| CHAIKIN | 0.9936 | 296 |
| KC | 1.2562 | 376 |
| BB | 1.8190 | 544 |
| STOCH | 1.7406 | 520 |
| MA | 1.4855 | 440 |

Ocen łącznie 1340928. Model kosztu: przygotowanie referencji 14.6 s + 0.55 s × kolumny BASE+; propozycje TPE rosnące z liczbą prób; finalizacja 169 s. Na nauczyciela ≈ 1.95 h; przy 2 procesach równolegle cała rodzina ≈ **211 h (8.8 dni)**. Start wyłącznie jawną przyszłą decyzją: `scripts/run_feature_selection_soft.ps1 -Family -PlanFile data/results/featgen/soft_v5/family_plan/plan.json`.

## 6. Obserwacje i ograniczenia (diagnostyka, nie bramki)

- Przyjęto konfigurację w 34/36 study; w 6 z nich najlepszy score < 1e−4. Reguła (maksimum z EMPTY_ADD = 0, bez veta) jest zgodna z decyzją; maksimum z 64 ocen jest obciążone selekcją, a kara przesunięć ogranicza je tylko częściowo. Czy wprowadzić próg lub inną regułę — decyzja użytkownika (nie wprowadzono).
- F0 (150 rund na offsecie in-sample) dopasowuje train znacznie lepiej niż walidację; korekty D_X uczone na residuach in-sample F0 często pogarszają CE walidacji względem samego F0 (S = BASE25, g1_RP):

| teacher | fold | train_mean_ce_f0 | train_mean_ce_control | val_mean_ce_f0 | val_mean_ce_control |
| --- | --- | --- | --- | --- | --- |
| f0.25_h0 | 1 | 0.0682 | 0.0658 | 1.0801 | 1.0944 |
| f0.25_h0 | 2 | 0.1574 | 0.1537 | 1.3960 | 1.4101 |
| f0.25_h0 | 3 | 0.2634 | 0.2595 | 0.9658 | 0.9738 |
| f0.25_h0 | 4 | 0.3327 | 0.3275 | 0.8791 | 0.8784 |
| f0.25_h0 | 5 | 0.3962 | 0.3923 | 0.9774 | 0.9789 |
| funl_h0 | 1 | 0.6306 | 0.6301 | 0.6506 | 0.6507 |
| funl_h0 | 2 | 0.6350 | 0.6348 | 0.6598 | 0.6597 |
| funl_h0 | 3 | 0.6427 | 0.6425 | 0.6628 | 0.6627 |
| funl_h0 | 4 | 0.6462 | 0.6460 | 0.6573 | 0.6573 |
| funl_h0 | 5 | 0.6487 | 0.6486 | 0.6568 | 0.6567 |

  To skutek zadanej konstrukcji (F0 i korekty na tym samym train, bez bloku C); score mierzy przyrost kandydata ponad tę kontrolę. Zmiana (np. offset OOF albo mniej rund F0) wymagałaby decyzji użytkownika.
- Cechy 1D są null w ok. 14% minut z powodu 69 dób z co najmniej jedną brakującą minutą (raport BASE25).
- Nauczyciele są pełnego developmentu (`fixed_teacher_feature_cv_v1`): etykiety foldu znają przyszłość do 2026-08-01; to jawny tryb porównania cech, nie walidacja bez przecieku nadzoru.
- GPU nie było testowane; brak deklaracji przyspieszenia GPU.

## 7. Odtworzenie i wznowienie

- Cały skończony przepływ: `scripts/run_feature_selection_soft.ps1` (bez argumentów; kroki wznawiają się i pomijają gotowe).
- Sam pilot: `-Pilot` (dwa procesy; przerwany study wznawia się z checkpointu partii, sekwencja z `sequence.json`).
- Status: `-Status`; weryfikacja `-Verify`; plan `-Plan`; raporty `-Report`.
- Dowolny z 216 nauczycieli: `-Teacher <id> -PlanFile <plan.json>` (tylko z przygotowanym planem).
