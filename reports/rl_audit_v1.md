# Audyt wejścia PPO: badanie skali nagrody (rl_reward_scale_v1)

Wygenerowane przez `python -m trilevel_v1.rl.audit` z kodu i plików, których użył trening (`data/rl/runs/reward_scale_v1`). Nic nie było ponownie trenowane. Holdout (od 2026-08-01) nie był czytany.

## Najważniejsze ustalenia

- **Zgodność obserwacji:** kolejność pól w silniku Rust, w `env.obs_names` i w `obs_names` zapisanych w każdym z 6 wybranych checkpointów jest identyczna (188 pól). Rozmiar `obs_dim` checkpointów jest równy D środowiska.
- **Brak transakcji:** btc_20250506_7d (10078 z 10078 minut), btc_20250513_7d (10078 z 10078 minut), btc_20250520_7d (8074 z 10078 minut). Źródło transakcji zaczyna się 2025-05-20. W tych minutach replay nie zjada księgi transakcjami, a koszyki modelu wykonania zależne od transakcji (odległość najlepszej ceny od ostatniej transakcji, liczba transakcji od snapshotu) nie mają danych. Fragmenty te dostały normalną liczbę iteracji PPO.
- **Luki L2 w oknie silnika:** łącznie 14082 z 453443 minut. Najwięcej w btc_20251111_7d (5130 min), btc_20251104_7d (3929 min), btc_20251230_7d (387 min).
- **Koszt wykonania w luce L2:** silnik wycenia wykonanie ze starego snapshotu. W pomiarze koszt względem mark wyszedł btc_20251111_7d: 0.09 bp na świeżym, 0.04 bp na starym snapshocie; btc_20251104_7d: 0.13 bp na świeżym, 0.04 bp na starym snapshocie; btc_20251230_7d: 0.07 bp na świeżym, 0.11 bp na starym snapshocie; btc_20260210_7d: 0.16 bp na świeżym, 0.09 bp na starym snapshocie. Nie ma ucięcia `data_limited`.
- **Długie braki snapshotów na brzegach fragmentów** (np. 16–21.10.2025, 21–23.10.2025, 25.11.2025) leżą poza oknem silnika. Nie były symulowane, a fragmenty mają mniej minut używalnych.
- **Minuty syntetyczne w cechach:** 254 (naprawa Monte Carlo v1). Wszystkie mają późną dostępność: obserwacja używa wtedy wcześniejszego wiersza cech, co widać w `feat_row_age_min`.

## 1. Obserwacja: pola w dokładnej kolejności

Wektor `observation` ma typ float32 i kształt [B, 188]. Ustawienia: `policy_input` = `account`, `action_set` = `taker_tpsl`, obserwacja z opóźnieniem 200 ms przed decyzją, jedna decyzja co 60 s.

- **Indeksy 0–18 (konto):** silnik Rust, `fill_obs_account`. Kolejność jest zgodna z `env.OBS_NAMES_ACCOUNT`, co sprawdza `assert_eq!(k, OBS_ACCOUNT)`.
- **Indeksy 19–24 (SL/TP):** silnik Rust, `OBS_TPSL`.
- **Dalsze indeksy:** wiersz cech t221 znany w chwili obserwacji (`FeatureTable.lookup`), ustandaryzowany skalerem kalibracji t221. Ostatnie pole to `feat_row_age_min`.
- **Wartości nieskończone i NaN:** silnik zamienia je na 0. Braki w cechach uzupełnia mediana skalera przed standaryzacją.

Statystyki pochodzą z jednej partii kolektora: B = 8, T = 70, polityka z wybranego checkpointu, fragment treningowy btc_20250520_7d.

| index | name | block | min | max | mean | zero_share |
|---|---|---|---|---|---|---|
| 0 | pos_notional_rel | account (engine, delayed obs_delay_ms) | -2.516 | 0.9829 | -0.7896 | 0.08 |
| 1 | entry_bps_vs_mark | account (engine, delayed obs_delay_ms) | -79.09 | 25.2 | -7.294 | 0.09 |
| 2 | margin_rel | account (engine, delayed obs_delay_ms) | 0 | 0.8795 | 0.4657 | 0.08 |
| 3 | upnl_rel | account (engine, delayed obs_delay_ms) | -0.00657 | 0.003637 | -0.0003852 | 0.09 |
| 4 | equity_ret | account (engine, delayed obs_delay_ms) | -0.008041 | 0.005389 | -0.0003335 | 0.07 |
| 5 | leverage_rel | account (engine, delayed obs_delay_ms) | 0.025 | 0.5 | 0.08531 | 0.00 |
| 6 | free_rel | account (engine, delayed obs_delay_ms) | 0.1198 | 1.004 | 0.5344 | 0.00 |
| 7 | liq_px_bps_vs_mark | account (engine, delayed obs_delay_ms) | -1.008e+04 | 9827 | 5121 | 0.08 |
| 8 | n_orders | account (engine, delayed obs_delay_ms) | 0 | 0 | 0 | 1.00 |
| 9 | bid_order_on | account (engine, delayed obs_delay_ms) | 0 | 0 | 0 | 1.00 |
| 10 | bid_order_bps_vs_mark | account (engine, delayed obs_delay_ms) | 0 | 0 | 0 | 1.00 |
| 11 | bid_order_rem_log1p | account (engine, delayed obs_delay_ms) | 0 | 0 | 0 | 1.00 |
| 12 | ask_order_on | account (engine, delayed obs_delay_ms) | 0 | 0 | 0 | 1.00 |
| 13 | ask_order_bps_vs_mark | account (engine, delayed obs_delay_ms) | 0 | 0 | 0 | 1.00 |
| 14 | ask_order_rem_log1p | account (engine, delayed obs_delay_ms) | 0 | 0 | 0 | 1.00 |
| 15 | episode_progress | account (engine, delayed obs_delay_ms) | 0 | 0.9667 | 0.416 | 0.06 |
| 16 | liquidated_this_step | account (engine, delayed obs_delay_ms) | 0 | 0 | 0 | 1.00 |
| 17 | last_reject_code | account (engine, delayed obs_delay_ms) | 0 | 3 | 0.1179 | 0.96 |
| 18 | n_fills_this_step | account (engine, delayed obs_delay_ms) | 0 | 3 | 0.1018 | 0.90 |
| 19 | sl_on | SL / TP (engine) | 0 | 1 | 0.7821 | 0.22 |
| 20 | sl_bps_vs_mark | SL / TP (engine) | -286 | 258.5 | 67.03 | 0.22 |
| 21 | tp_on | SL / TP (engine) | 0 | 1 | 0.7964 | 0.20 |
| 22 | tp_bps_vs_mark | SL / TP (engine) | -252.1 | 250.1 | -58.88 | 0.20 |
| 23 | sl_fired_since_obs | SL / TP (engine) | 0 | 0 | 0 | 1.00 |
| 24 | tp_fired_since_obs | SL / TP (engine) | 0 | 1 | 0.003571 | 1.00 |
| 25 | log_return_1m | t221 BASE25 (base-2.1-mc seed 37), standardised | -4.332 | 6.437 | 0.002507 | 0.00 |
| 26 | candle_body_log_return | t221 BASE25 (base-2.1-mc seed 37), standardised | -4.316 | 6.422 | 0.004741 | 0.00 |
| 27 | candle_range_relative | t221 BASE25 (base-2.1-mc seed 37), standardised | -0.8492 | 5.44 | -0.04789 | 0.00 |
| 28 | candle_body_pressure | t221 BASE25 (base-2.1-mc seed 37), standardised | -1.388 | 1.386 | 0.008197 | 0.00 |
| 29 | candle_close_location | t221 BASE25 (base-2.1-mc seed 37), standardised | -1.269 | 1.228 | -0.00507 | 0.00 |
| 30 | log_volume_btc | t221 BASE25 (base-2.1-mc seed 37), standardised | -1.591 | 3.352 | 0.3284 | 0.00 |
| 31 | log_volume_change_1m | t221 BASE25 (base-2.1-mc seed 37), standardised | -2.605 | 3.126 | -0.008692 | 0.00 |
| 32 | signed_candle_streak | t221 BASE25 (base-2.1-mc seed 37), standardised | -3.443 | 3.009 | 0.02126 | 0.00 |
| 33 | time_of_day_sin | t221 BASE25 (base-2.1-mc seed 37), standardised | -1.413 | 1.374 | 0.2286 | 0.00 |
| 34 | time_of_day_cos | t221 BASE25 (base-2.1-mc seed 37), standardised | -1.411 | 1.24 | -0.08071 | 0.00 |
| 35 | day_of_week | t221 BASE25 (base-2.1-mc seed 37), standardised | -0.9967 | 1.501 | 0.3148 | 0.00 |
| 36 | log_trade_count_1m | t221 BASE25 (base-2.1-mc seed 37), standardised | -1.698 | 3.205 | 0.2652 | 0.00 |
| 37 | taker_imbalance_1m | t221 BASE25 (base-2.1-mc seed 37), standardised | -1.6 | 1.513 | -0.1113 | 0.00 |
| 38 | last_known_funding_rate | t221 BASE25 (base-2.1-mc seed 37), standardised | -1.633 | 5.501 | 1.747 | 0.00 |
| 39 | time_to_next_funding_seconds | t221 BASE25 (base-2.1-mc seed 37), standardised | -1.703 | 1.704 | -0.04323 | 0.00 |
| 40 | htf_body_log_return_5m | t221 BASE25 (base-2.1-mc seed 37), standardised | -4.377 | 3.359 | 0.03479 | 0.00 |
| 41 | htf_range_log_5m | t221 BASE25 (base-2.1-mc seed 37), standardised | -0.9904 | 6.021 | 0.003409 | 0.00 |
| 42 | htf_body_log_return_15m | t221 BASE25 (base-2.1-mc seed 37), standardised | -3.578 | 4.413 | 0.1161 | 0.00 |
| 43 | htf_range_log_15m | t221 BASE25 (base-2.1-mc seed 37), standardised | -0.8596 | 3.663 | 0.1665 | 0.00 |
| 44 | htf_body_log_return_1h | t221 BASE25 (base-2.1-mc seed 37), standardised | -4.286 | 2.306 | -0.2897 | 0.00 |
| 45 | htf_range_log_1h | t221 BASE25 (base-2.1-mc seed 37), standardised | -0.7344 | 3.101 | 0.2952 | 0.00 |
| 46 | htf_body_log_return_4h | t221 BASE25 (base-2.1-mc seed 37), standardised | -1.834 | 1.157 | -0.1907 | 0.00 |
| 47 | htf_range_log_4h | t221 BASE25 (base-2.1-mc seed 37), standardised | -0.8016 | 1.395 | 0.1243 | 0.00 |
| 48 | htf_body_log_return_1d | t221 BASE25 (base-2.1-mc seed 37), standardised | -1.872 | 1.29 | 0.07961 | 0.00 |
| 49 | htf_range_log_1d | t221 BASE25 (base-2.1-mc seed 37), standardised | -0.4057 | 0.9348 | 0.07957 | 0.00 |
| 50 | rp_c39589c79ba53959_short_support_below | t221 generator RP c39589c79ba53959, standardised | -0.4705 | 5.32 | 0.2427 | 0.00 |
| 51 | rp_c39589c79ba53959_short_resistance_above | t221 generator RP c39589c79ba53959, standardised | -0.4492 | 3.322 | 0.2562 | 0.00 |
| 52 | rp_c39589c79ba53959_short_support_above | t221 generator RP c39589c79ba53959, standardised | -0.3802 | 6.575 | 0.1906 | 0.00 |
| 53 | rp_c39589c79ba53959_short_resistance_below | t221 generator RP c39589c79ba53959, standardised | -0.3734 | 3.495 | 0.264 | 0.00 |
| 54 | rp_c39589c79ba53959_short_imbalance | t221 generator RP c39589c79ba53959, standardised | -4.542 | 3.517 | 0.03748 | 0.00 |
| 55 | rp_c39589c79ba53959_short_support_center_dist | t221 generator RP c39589c79ba53959, standardised | -1.613 | 1.955 | 0.2036 | 0.00 |
| 56 | rp_c39589c79ba53959_short_resistance_center_dist | t221 generator RP c39589c79ba53959, standardised | -1.447 | 2.812 | 0.2198 | 0.00 |
| 57 | rp_c39589c79ba53959_medium_support_below | t221 generator RP c39589c79ba53959, standardised | -0.7423 | 2.261 | 0.2355 | 0.00 |
| 58 | rp_c39589c79ba53959_medium_resistance_above | t221 generator RP c39589c79ba53959, standardised | -0.7558 | 1.211 | 0.1536 | 0.00 |
| 59 | rp_c39589c79ba53959_medium_support_above | t221 generator RP c39589c79ba53959, standardised | -0.7823 | 2.336 | -0.02307 | 0.00 |
| 60 | rp_c39589c79ba53959_medium_resistance_below | t221 generator RP c39589c79ba53959, standardised | -0.7472 | 0.9882 | -0.02705 | 0.00 |
| 61 | rp_c39589c79ba53959_medium_imbalance | t221 generator RP c39589c79ba53959, standardised | -2.813 | 1.74 | 0.06108 | 0.00 |
| 62 | rp_c39589c79ba53959_medium_support_center_dist | t221 generator RP c39589c79ba53959, standardised | -2.087 | 1.264 | 0.03014 | 0.00 |
| 63 | rp_c39589c79ba53959_medium_resistance_center_dist | t221 generator RP c39589c79ba53959, standardised | -0.9521 | 2.214 | 0.0838 | 0.00 |
| 64 | rp_c39589c79ba53959_long_support_below | t221 generator RP c39589c79ba53959, standardised | -0.9397 | -0.09826 | -0.6372 | 0.00 |
| 65 | rp_c39589c79ba53959_long_resistance_above | t221 generator RP c39589c79ba53959, standardised | -0.927 | -0.1574 | -0.5999 | 0.00 |
| 66 | rp_c39589c79ba53959_long_support_above | t221 generator RP c39589c79ba53959, standardised | -1.002 | -0.07356 | -0.7051 | 0.00 |
| 67 | rp_c39589c79ba53959_long_resistance_below | t221 generator RP c39589c79ba53959, standardised | -0.769 | -0.3321 | -0.5747 | 0.00 |
| 68 | rp_c39589c79ba53959_long_imbalance | t221 generator RP c39589c79ba53959, standardised | -0.9887 | 0.688 | 0.08663 | 0.00 |
| 69 | rp_c39589c79ba53959_long_support_center_dist | t221 generator RP c39589c79ba53959, standardised | -1.711 | 3.095 | 0.3358 | 0.00 |
| 70 | rp_c39589c79ba53959_long_resistance_center_dist | t221 generator RP c39589c79ba53959, standardised | -3.581 | 3.309 | -0.7386 | 0.00 |
| 71 | rp_c39589c79ba53959_all_support_below | t221 generator RP c39589c79ba53959, standardised | -1.087 | -0.8364 | -1.008 | 0.00 |
| 72 | rp_c39589c79ba53959_all_resistance_above | t221 generator RP c39589c79ba53959, standardised | -1.122 | -0.7347 | -0.9702 | 0.00 |
| 73 | rp_c39589c79ba53959_all_support_above | t221 generator RP c39589c79ba53959, standardised | -1.138 | -0.7346 | -1.014 | 0.00 |
| 74 | rp_c39589c79ba53959_all_resistance_below | t221 generator RP c39589c79ba53959, standardised | -1.008 | -0.7803 | -0.9397 | 0.00 |
| 75 | rp_c39589c79ba53959_all_imbalance | t221 generator RP c39589c79ba53959, standardised | -0.3616 | 0.3044 | -0.007077 | 0.00 |
| 76 | rp_c39589c79ba53959_all_support_center_dist | t221 generator RP c39589c79ba53959, standardised | -2.369 | 2.982 | 0.1699 | 0.00 |
| 77 | rp_c39589c79ba53959_all_resistance_center_dist | t221 generator RP c39589c79ba53959, standardised | -3.825 | 2.47 | -1.233 | 0.00 |
| 78 | vp_16f07dd6b28f7446_short_log_density_ratio_to_current_bin_minus_2 | t221 generator VP 16f07dd6b28f7446, standardised | -1.256 | 0.79 | 0.321 | 0.00 |
| 79 | vp_16f07dd6b28f7446_short_log_density_ratio_to_current_bin_minus_1 | t221 generator VP 16f07dd6b28f7446, standardised | -2.527 | 0.8556 | 0.2409 | 0.00 |
| 80 | vp_16f07dd6b28f7446_short_log_density_ratio_to_current_bin_plus_1 | t221 generator VP 16f07dd6b28f7446, standardised | -0.6205 | 1.428 | 0.2359 | 0.00 |
| 81 | vp_16f07dd6b28f7446_short_log_density_ratio_to_current_bin_plus_2 | t221 generator VP 16f07dd6b28f7446, standardised | -3.478 | 1.31 | 0.122 | 0.00 |
| 82 | vp_16f07dd6b28f7446_short_local_above_below_volume_log_ratio | t221 generator VP 16f07dd6b28f7446, standardised | -1.115 | 2.275 | -0.003653 | 0.00 |
| 83 | vp_16f07dd6b28f7446_short_current_bin_volume_share_of_local_window | t221 generator VP 16f07dd6b28f7446, standardised | -1.87 | 1.206 | -0.3155 | 0.00 |
| 84 | vp_16f07dd6b28f7446_short_current_bin_volume_share_of_local_peak | t221 generator VP 16f07dd6b28f7446, standardised | -2.913 | 0.8077 | -0.04207 | 0.00 |
| 85 | vp_16f07dd6b28f7446_medium_log_density_ratio_to_current_bin_minus_2 | t221 generator VP 16f07dd6b28f7446, standardised | -3.672 | 6.26 | -0.07561 | 0.00 |
| 86 | vp_16f07dd6b28f7446_medium_log_density_ratio_to_current_bin_minus_1 | t221 generator VP 16f07dd6b28f7446, standardised | -4.693 | 4.52 | -0.08693 | 0.00 |
| 87 | vp_16f07dd6b28f7446_medium_log_density_ratio_to_current_bin_plus_1 | t221 generator VP 16f07dd6b28f7446, standardised | -6.603 | 5.562 | -0.0233 | 0.00 |
| 88 | vp_16f07dd6b28f7446_medium_log_density_ratio_to_current_bin_plus_2 | t221 generator VP 16f07dd6b28f7446, standardised | -4.047 | 2.091 | -0.031 | 0.00 |
| 89 | vp_16f07dd6b28f7446_medium_local_above_below_volume_log_ratio | t221 generator VP 16f07dd6b28f7446, standardised | -3.95 | 4.135 | 0.04413 | 0.00 |
| 90 | vp_16f07dd6b28f7446_medium_current_bin_volume_share_of_local_window | t221 generator VP 16f07dd6b28f7446, standardised | -4.411 | 8.644 | 0.09524 | 0.00 |
| 91 | vp_16f07dd6b28f7446_medium_current_bin_volume_share_of_local_peak | t221 generator VP 16f07dd6b28f7446, standardised | -7.05 | 0.7856 | 0.2055 | 0.00 |
| 92 | vp_16f07dd6b28f7446_long_log_density_ratio_to_current_bin_minus_2 | t221 generator VP 16f07dd6b28f7446, standardised | -4.704 | 7.012 | -0.1686 | 0.00 |
| 93 | vp_16f07dd6b28f7446_long_log_density_ratio_to_current_bin_minus_1 | t221 generator VP 16f07dd6b28f7446, standardised | -7.374 | 7.078 | -0.1032 | 0.00 |
| 94 | vp_16f07dd6b28f7446_long_log_density_ratio_to_current_bin_plus_1 | t221 generator VP 16f07dd6b28f7446, standardised | -4.75 | 6.04 | -0.1396 | 0.00 |
| 95 | vp_16f07dd6b28f7446_long_log_density_ratio_to_current_bin_plus_2 | t221 generator VP 16f07dd6b28f7446, standardised | -3.433 | 4.286 | -0.1373 | 0.00 |
| 96 | vp_16f07dd6b28f7446_long_local_above_below_volume_log_ratio | t221 generator VP 16f07dd6b28f7446, standardised | -2.688 | 2.135 | 0.04874 | 0.00 |
| 97 | vp_16f07dd6b28f7446_long_current_bin_volume_share_of_local_window | t221 generator VP 16f07dd6b28f7446, standardised | -2.614 | 4.711 | 0.02692 | 0.00 |
| 98 | vp_16f07dd6b28f7446_long_current_bin_volume_share_of_local_peak | t221 generator VP 16f07dd6b28f7446, standardised | -3.203 | 1.473 | -0.5455 | 0.00 |
| 99 | vp_16f07dd6b28f7446_all_log_density_ratio_to_current_bin_minus_2 | t221 generator VP 16f07dd6b28f7446, standardised | -0.762 | 1.183 | 0.1735 | 0.00 |
| 100 | vp_16f07dd6b28f7446_all_log_density_ratio_to_current_bin_minus_1 | t221 generator VP 16f07dd6b28f7446, standardised | -0.757 | 1.367 | 0.1855 | 0.00 |
| 101 | vp_16f07dd6b28f7446_all_log_density_ratio_to_current_bin_plus_1 | t221 generator VP 16f07dd6b28f7446, standardised | -1.407 | 0.4804 | -0.01067 | 0.00 |
| 102 | vp_16f07dd6b28f7446_all_log_density_ratio_to_current_bin_plus_2 | t221 generator VP 16f07dd6b28f7446, standardised | -2.325 | 0.426 | -0.2336 | 0.00 |
| 103 | vp_16f07dd6b28f7446_all_local_above_below_volume_log_ratio | t221 generator VP 16f07dd6b28f7446, standardised | -2.461 | 0.3536 | -0.4653 | 0.00 |
| 104 | vp_16f07dd6b28f7446_all_current_bin_volume_share_of_local_window | t221 generator VP 16f07dd6b28f7446, standardised | -1.864 | 3.775 | 0.3706 | 0.00 |
| 105 | vp_16f07dd6b28f7446_all_current_bin_volume_share_of_local_peak | t221 generator VP 16f07dd6b28f7446, standardised | -2.194 | 1.325 | -0.2052 | 0.00 |
| 106 | adx_8e9908cd60f46607_adx | t221 generator ADX 8e9908cd60f46607, standardised | -0.9765 | 1.785 | 0.2768 | 0.00 |
| 107 | adx_8e9908cd60f46607_di_spread | t221 generator ADX 8e9908cd60f46607, standardised | -1.959 | 3.093 | 0.283 | 0.00 |
| 108 | adx_8e9908cd60f46607_di_spread_prev | t221 generator ADX 8e9908cd60f46607, standardised | -1.959 | 3.093 | 0.2866 | 0.00 |
| 109 | adx_8e9908cd60f46607_d_plus_di | t221 generator ADX 8e9908cd60f46607, standardised | -11.03 | 2.874 | -0.001309 | 0.00 |
| 110 | adx_8e9908cd60f46607_d_minus_di | t221 generator ADX 8e9908cd60f46607, standardised | -7.868 | 2.634 | 0.009592 | 0.00 |
| 111 | macd_0eec9262213f1fdd_hist | t221 generator MACD 0eec9262213f1fdd, standardised | -1.844 | 5.106 | -0.1752 | 0.00 |
| 112 | macd_0eec9262213f1fdd_line | t221 generator MACD 0eec9262213f1fdd, standardised | -1.929 | 5.351 | -0.1687 | 0.00 |
| 113 | chaikin_d4d5fd81efe8d45d_osc_rel | t221 generator CHAIKIN d4d5fd81efe8d45d, standardised | -1.354 | 1.327 | 0.1188 | 0.00 |
| 114 | chaikin_d4d5fd81efe8d45d_osc_rel_diff | t221 generator CHAIKIN d4d5fd81efe8d45d, standardised | -4.651 | 4.457 | -0.01811 | 0.00 |
| 115 | kc_1e87a9d27e1abb16_z | t221 generator KC 1e87a9d27e1abb16, standardised | -2.938 | 3.936 | -0.00352 | 0.00 |
| 116 | bb_3621d0314587cb6e_z | t221 generator BB 3621d0314587cb6e, standardised | -1.968 | 2.288 | 0.09602 | 0.00 |
| 117 | stoch_4e1be0e2dc91a262_kd | t221 generator STOCH 4e1be0e2dc91a262, standardised | -1.947 | 2.646 | 0.4339 | 0.00 |
| 118 | ma_1095ca1c0b5ba84b_log_close_over_ma | t221 generator MA 1095ca1c0b5ba84b, standardised | -5.818 | 3.198 | 0.084 | 0.00 |
| 119 | rp_2fe2893665903f2c_short_support_below | t221 generator RP 2fe2893665903f2c, standardised | -0.6526 | 4.515 | 0.01688 | 0.00 |
| 120 | rp_2fe2893665903f2c_short_resistance_above | t221 generator RP 2fe2893665903f2c, standardised | -0.6223 | 3.43 | 0.1749 | 0.00 |
| 121 | rp_2fe2893665903f2c_short_support_above | t221 generator RP 2fe2893665903f2c, standardised | -0.552 | 5.501 | 0.01738 | 0.00 |
| 122 | rp_2fe2893665903f2c_short_resistance_below | t221 generator RP 2fe2893665903f2c, standardised | -0.5387 | 3.053 | 0.1251 | 0.00 |
| 123 | rp_2fe2893665903f2c_short_imbalance | t221 generator RP 2fe2893665903f2c, standardised | -4.069 | 2.588 | -0.05202 | 0.00 |
| 124 | rp_2fe2893665903f2c_short_support_center_dist | t221 generator RP 2fe2893665903f2c, standardised | -1.48 | 3.555 | 0.4614 | 0.00 |
| 125 | rp_2fe2893665903f2c_short_resistance_center_dist | t221 generator RP 2fe2893665903f2c, standardised | -1.361 | 3.544 | 0.193 | 0.00 |
| 126 | rp_2fe2893665903f2c_medium_support_below | t221 generator RP 2fe2893665903f2c, standardised | -0.5244 | 0.4282 | 0.09802 | 0.00 |
| 127 | rp_2fe2893665903f2c_medium_resistance_above | t221 generator RP 2fe2893665903f2c, standardised | -0.9312 | 1.162 | 0.04022 | 0.00 |
| 128 | rp_2fe2893665903f2c_medium_support_above | t221 generator RP 2fe2893665903f2c, standardised | -1.058 | 1.203 | -0.2591 | 0.00 |
| 129 | rp_2fe2893665903f2c_medium_resistance_below | t221 generator RP 2fe2893665903f2c, standardised | -0.5429 | 0.8706 | 0.1771 | 0.00 |
| 130 | rp_2fe2893665903f2c_medium_imbalance | t221 generator RP 2fe2893665903f2c, standardised | -1.292 | 1.246 | 0.2289 | 0.00 |
| 131 | rp_2fe2893665903f2c_medium_support_center_dist | t221 generator RP 2fe2893665903f2c, standardised | -0.5275 | 1.924 | 0.6331 | 0.00 |
| 132 | rp_2fe2893665903f2c_medium_resistance_center_dist | t221 generator RP 2fe2893665903f2c, standardised | -1.709 | 2.59 | -0.2465 | 0.00 |
| 133 | rp_2fe2893665903f2c_long_support_below | t221 generator RP 2fe2893665903f2c, standardised | -0.8856 | 0.1405 | -0.5617 | 0.00 |
| 134 | rp_2fe2893665903f2c_long_resistance_above | t221 generator RP 2fe2893665903f2c, standardised | -1.047 | 0.09969 | -0.5291 | 0.00 |
| 135 | rp_2fe2893665903f2c_long_support_above | t221 generator RP 2fe2893665903f2c, standardised | -1.17 | 0.1751 | -0.7106 | 0.00 |
| 136 | rp_2fe2893665903f2c_long_resistance_below | t221 generator RP 2fe2893665903f2c, standardised | -0.7487 | 0.1382 | -0.4088 | 0.00 |
| 137 | rp_2fe2893665903f2c_long_imbalance | t221 generator RP 2fe2893665903f2c, standardised | -0.8954 | 1.026 | 0.2227 | 0.00 |
| 138 | rp_2fe2893665903f2c_long_support_center_dist | t221 generator RP 2fe2893665903f2c, standardised | -1.137 | 2.556 | 0.4056 | 0.00 |
| 139 | rp_2fe2893665903f2c_long_resistance_center_dist | t221 generator RP 2fe2893665903f2c, standardised | -2.951 | 2.488 | -0.6409 | 0.00 |
| 140 | rp_2fe2893665903f2c_all_support_below | t221 generator RP 2fe2893665903f2c, standardised | -1.262 | -0.8866 | -1.097 | 0.00 |
| 141 | rp_2fe2893665903f2c_all_resistance_above | t221 generator RP 2fe2893665903f2c, standardised | -1.303 | -0.9592 | -1.148 | 0.00 |
| 142 | rp_2fe2893665903f2c_all_support_above | t221 generator RP 2fe2893665903f2c, standardised | -1.335 | -0.9508 | -1.221 | 0.00 |
| 143 | rp_2fe2893665903f2c_all_resistance_below | t221 generator RP 2fe2893665903f2c, standardised | -1.102 | -0.9028 | -1.015 | 0.00 |
| 144 | rp_2fe2893665903f2c_all_imbalance | t221 generator RP 2fe2893665903f2c, standardised | -0.1947 | 0.3418 | 0.02585 | 0.00 |
| 145 | rp_2fe2893665903f2c_all_support_center_dist | t221 generator RP 2fe2893665903f2c, standardised | -0.6091 | 1.892 | 0.6565 | 0.00 |
| 146 | rp_2fe2893665903f2c_all_resistance_center_dist | t221 generator RP 2fe2893665903f2c, standardised | -2.82 | 1.655 | -1.299 | 0.00 |
| 147 | vp_8bb993ab515acdea_short_log_density_ratio_to_current_bin_minus_2 | t221 generator VP 8bb993ab515acdea, standardised | -2.518 | 0.8097 | 0.2965 | 0.00 |
| 148 | vp_8bb993ab515acdea_short_log_density_ratio_to_current_bin_minus_1 | t221 generator VP 8bb993ab515acdea, standardised | -5.092 | 0.9251 | 0.1812 | 0.00 |
| 149 | vp_8bb993ab515acdea_short_log_density_ratio_to_current_bin_plus_1 | t221 generator VP 8bb993ab515acdea, standardised | -0.6723 | 1.107 | 0.1844 | 0.00 |
| 150 | vp_8bb993ab515acdea_short_log_density_ratio_to_current_bin_plus_2 | t221 generator VP 8bb993ab515acdea, standardised | -1.045 | 1.04 | 0.3698 | 0.00 |
| 151 | vp_8bb993ab515acdea_short_local_above_below_volume_log_ratio | t221 generator VP 8bb993ab515acdea, standardised | -1.075 | 3.62 | 0.01407 | 0.00 |
| 152 | vp_8bb993ab515acdea_short_current_bin_volume_share_of_local_window | t221 generator VP 8bb993ab515acdea, standardised | -1.675 | 0.7067 | -0.3178 | 0.00 |
| 153 | vp_8bb993ab515acdea_short_current_bin_volume_share_of_local_peak | t221 generator VP 8bb993ab515acdea, standardised | -2.621 | 0.7882 | -0.08667 | 0.00 |
| 154 | vp_8bb993ab515acdea_medium_log_density_ratio_to_current_bin_minus_2 | t221 generator VP 8bb993ab515acdea, standardised | -2.048 | 2.742 | 0.01337 | 0.00 |
| 155 | vp_8bb993ab515acdea_medium_log_density_ratio_to_current_bin_minus_1 | t221 generator VP 8bb993ab515acdea, standardised | -2.338 | 3.418 | -0.04126 | 0.00 |
| 156 | vp_8bb993ab515acdea_medium_log_density_ratio_to_current_bin_plus_1 | t221 generator VP 8bb993ab515acdea, standardised | -2.63 | 1.857 | 0.008062 | 0.00 |
| 157 | vp_8bb993ab515acdea_medium_log_density_ratio_to_current_bin_plus_2 | t221 generator VP 8bb993ab515acdea, standardised | -1.801 | 1.092 | 0.0606 | 0.00 |
| 158 | vp_8bb993ab515acdea_medium_local_above_below_volume_log_ratio | t221 generator VP 8bb993ab515acdea, standardised | -1.337 | 2.02 | 0.07279 | 0.00 |
| 159 | vp_8bb993ab515acdea_medium_current_bin_volume_share_of_local_window | t221 generator VP 8bb993ab515acdea, standardised | -1.725 | 2.132 | -0.2798 | 0.00 |
| 160 | vp_8bb993ab515acdea_medium_current_bin_volume_share_of_local_peak | t221 generator VP 8bb993ab515acdea, standardised | -1.763 | 1.625 | 0.1302 | 0.00 |
| 161 | vp_8bb993ab515acdea_long_log_density_ratio_to_current_bin_minus_2 | t221 generator VP 8bb993ab515acdea, standardised | -10.28 | 12.73 | -0.0805 | 0.00 |
| 162 | vp_8bb993ab515acdea_long_log_density_ratio_to_current_bin_minus_1 | t221 generator VP 8bb993ab515acdea, standardised | -9.928 | 7.777 | -0.04222 | 0.00 |
| 163 | vp_8bb993ab515acdea_long_log_density_ratio_to_current_bin_plus_1 | t221 generator VP 8bb993ab515acdea, standardised | -14.25 | 14.41 | -0.1493 | 0.00 |
| 164 | vp_8bb993ab515acdea_long_log_density_ratio_to_current_bin_plus_2 | t221 generator VP 8bb993ab515acdea, standardised | -8.931 | 2.357 | -0.1993 | 0.00 |
| 165 | vp_8bb993ab515acdea_long_local_above_below_volume_log_ratio | t221 generator VP 8bb993ab515acdea, standardised | -4.872 | 4.767 | -0.03593 | 0.00 |
| 166 | vp_8bb993ab515acdea_long_current_bin_volume_share_of_local_window | t221 generator VP 8bb993ab515acdea, standardised | -3.506 | 13.49 | 0.1784 | 0.00 |
| 167 | vp_8bb993ab515acdea_long_current_bin_volume_share_of_local_peak | t221 generator VP 8bb993ab515acdea, standardised | -8.169 | 0.911 | -0.1221 | 0.00 |
| 168 | vp_8bb993ab515acdea_all_log_density_ratio_to_current_bin_minus_2 | t221 generator VP 8bb993ab515acdea, standardised | -1.453 | 1.31 | 0.08655 | 0.00 |
| 169 | vp_8bb993ab515acdea_all_log_density_ratio_to_current_bin_minus_1 | t221 generator VP 8bb993ab515acdea, standardised | -2.817 | 2.472 | -0.01301 | 0.00 |
| 170 | vp_8bb993ab515acdea_all_log_density_ratio_to_current_bin_plus_1 | t221 generator VP 8bb993ab515acdea, standardised | -1.243 | 1.332 | 0.06299 | 0.00 |
| 171 | vp_8bb993ab515acdea_all_log_density_ratio_to_current_bin_plus_2 | t221 generator VP 8bb993ab515acdea, standardised | -1.542 | 0.7945 | 0.07996 | 0.00 |
| 172 | vp_8bb993ab515acdea_all_local_above_below_volume_log_ratio | t221 generator VP 8bb993ab515acdea, standardised | -2.964 | 0.9377 | -0.4496 | 0.00 |
| 173 | vp_8bb993ab515acdea_all_current_bin_volume_share_of_local_window | t221 generator VP 8bb993ab515acdea, standardised | -2.143 | 4.575 | 0.04876 | 0.00 |
| 174 | vp_8bb993ab515acdea_all_current_bin_volume_share_of_local_peak | t221 generator VP 8bb993ab515acdea, standardised | -2.445 | 1.564 | -0.4621 | 0.00 |
| 175 | adx_9adb17f5e72c56e1_adx | t221 generator ADX 9adb17f5e72c56e1, standardised | -0.3798 | 1.803 | 0.5367 | 0.00 |
| 176 | adx_9adb17f5e72c56e1_di_spread | t221 generator ADX 9adb17f5e72c56e1, standardised | -4.837 | 1.591 | 0.1961 | 0.00 |
| 177 | adx_9adb17f5e72c56e1_di_spread_prev | t221 generator ADX 9adb17f5e72c56e1, standardised | -4.837 | 1.591 | 0.2047 | 0.00 |
| 178 | adx_9adb17f5e72c56e1_d_plus_di | t221 generator ADX 9adb17f5e72c56e1, standardised | -7.54 | 1.738 | 0.1403 | 0.00 |
| 179 | adx_9adb17f5e72c56e1_d_minus_di | t221 generator ADX 9adb17f5e72c56e1, standardised | -2.463 | 8.717 | 0.03969 | 0.00 |
| 180 | macd_f920f61d804d2e3e_hist | t221 generator MACD f920f61d804d2e3e, standardised | -7.456 | 2.432 | -0.2296 | 0.00 |
| 181 | macd_f920f61d804d2e3e_line | t221 generator MACD f920f61d804d2e3e, standardised | -3.401 | 1.681 | 0.003603 | 0.00 |
| 182 | chaikin_e39e863d505b6854_osc_rel | t221 generator CHAIKIN e39e863d505b6854, standardised | -0.1149 | 1.113 | 0.264 | 0.00 |
| 183 | chaikin_e39e863d505b6854_osc_rel_diff | t221 generator CHAIKIN e39e863d505b6854, standardised | -4.281 | 1.804 | -0.0804 | 0.00 |
| 184 | bb_811c9ebe15dd6f14_z | t221 generator BB 811c9ebe15dd6f14, standardised | -2.779 | 4.649 | 0.04189 | 0.00 |
| 185 | stoch_ced363d2a006dba9_kd | t221 generator STOCH ced363d2a006dba9, standardised | -1.624 | 1.263 | 0.1314 | 0.00 |
| 186 | ma_de2aa47fb460ca7c_log_close_over_ma | t221 generator MA de2aa47fb460ca7c, standardised | -6.751 | 2.636 | -0.02538 | 0.00 |
| 187 | feat_row_age_min | feature row age (minutes since the row's minute start) | 0.9967 | 0.9967 | 0.9967 | 0.00 |

## 2. Tensory i maski

### reset()

| key | shape | dtype |
|---|---|---|
| action_mask | [8, 10] | bool |
| done | [8, 1] | bool |
| lev_mask | [8, 7] | bool |
| observation | [8, 188] | float32 |
| sl_mask | [8, 7] | bool |
| terminated | [8, 1] | bool |
| tp_mask | [8, 7] | bool |
| truncated | [8, 1] | bool |

### Jedna partia kolektora [B, T] (wymiar czasu nazwany `time`, z niej liczone jest GAE)

| key | shape | dtype |
|---|---|---|
| action | [8, 70, 4] | int64 |
| action_log_prob | [8, 70] | float32 |
| action_mask | [8, 70, 10] | bool |
| collector/traj_ids | [8, 70] | int64 |
| done | [8, 70, 1] | bool |
| lev_logits | [8, 70, 7] | float32 |
| lev_mask | [8, 70, 7] | bool |
| logits | [8, 70, 10] | float32 |
| next/action_mask | [8, 70, 10] | bool |
| next/done | [8, 70, 1] | bool |
| next/lev_mask | [8, 70, 7] | bool |
| next/observation | [8, 70, 188] | float32 |
| next/reward | [8, 70, 1] | float32 |
| next/sl_mask | [8, 70, 7] | bool |
| next/terminated | [8, 70, 1] | bool |
| next/tp_mask | [8, 70, 7] | bool |
| next/truncated | [8, 70, 1] | bool |
| observation | [8, 70, 188] | float32 |
| sl_logits | [8, 70, 7] | float32 |
| sl_mask | [8, 70, 7] | bool |
| terminated | [8, 70, 1] | bool |
| tp_logits | [8, 70, 7] | float32 |
| tp_mask | [8, 70, 7] | bool |
| truncated | [8, 70, 1] | bool |

### Maski

Każdy element akcji ma osobną maskowaną kategorię (`FactoredMaskedCategorical`). `log_prob` i entropia są sumą po czterech elementach. Maska zależy od własnego konta i ceny mark. Element zlecenia jest wyceniany przy bieżącej dźwigni, nie przy dźwigni wybranej w tej samej akcji. Kolumna `true_share` to odsetek kroków partii, w których element był dozwolony.

| element | index | meaning | true_share |
|---|---|---|---|
| order (action[...,0], action_mask) | 0 | keep (no order) | 1.000 |
| order (action[...,0], action_mask) | 1 | close the whole position (taker IOC) | 0.921 |
| order (action[...,0], action_mask) | 2 | IOC taker buy, size 0.1 x max size at the current leverage | 0.738 |
| order (action[...,0], action_mask) | 3 | IOC taker buy, size 0.25 x max size at the current leverage | 1.000 |
| order (action[...,0], action_mask) | 4 | IOC taker buy, size 0.5 x max size at the current leverage | 1.000 |
| order (action[...,0], action_mask) | 5 | IOC taker buy, size 1 x max size at the current leverage | 1.000 |
| order (action[...,0], action_mask) | 6 | IOC taker sell, size 0.1 x max size at the current leverage | 0.507 |
| order (action[...,0], action_mask) | 7 | IOC taker sell, size 0.25 x max size at the current leverage | 0.921 |
| order (action[...,0], action_mask) | 8 | IOC taker sell, size 0.5 x max size at the current leverage | 0.988 |
| order (action[...,0], action_mask) | 9 | IOC taker sell, size 1 x max size at the current leverage | 1.000 |
| leverage (action[...,1], lev_mask) | 0 | target leverage 1x | 0.691 |
| leverage (action[...,1], lev_mask) | 1 | target leverage 2x | 0.859 |
| leverage (action[...,1], lev_mask) | 2 | target leverage 3x | 1.000 |
| leverage (action[...,1], lev_mask) | 3 | target leverage 5x | 1.000 |
| leverage (action[...,1], lev_mask) | 4 | target leverage 10x | 1.000 |
| leverage (action[...,1], lev_mask) | 5 | target leverage 20x | 1.000 |
| leverage (action[...,1], lev_mask) | 6 | target leverage 40x | 1.000 |
| stop loss (action[...,2], sl_mask) | 0 | keep the current trigger | 1.000 |
| stop loss (action[...,2], sl_mask) | 1 | cancel the trigger | 0.782 |
| stop loss (action[...,2], sl_mask) | 2 | set stop loss at 15 bp from the mark | 1.000 |
| stop loss (action[...,2], sl_mask) | 3 | set stop loss at 30 bp from the mark | 1.000 |
| stop loss (action[...,2], sl_mask) | 4 | set stop loss at 60 bp from the mark | 1.000 |
| stop loss (action[...,2], sl_mask) | 5 | set stop loss at 120 bp from the mark | 1.000 |
| stop loss (action[...,2], sl_mask) | 6 | set stop loss at 250 bp from the mark | 1.000 |
| take profit (action[...,3], tp_mask) | 0 | keep the current trigger | 1.000 |
| take profit (action[...,3], tp_mask) | 1 | cancel the trigger | 0.796 |
| take profit (action[...,3], tp_mask) | 2 | set take profit at 15 bp from the mark | 1.000 |
| take profit (action[...,3], tp_mask) | 3 | set take profit at 30 bp from the mark | 1.000 |
| take profit (action[...,3], tp_mask) | 4 | set take profit at 60 bp from the mark | 1.000 |
| take profit (action[...,3], tp_mask) | 5 | set take profit at 120 bp from the mark | 1.000 |
| take profit (action[...,3], tp_mask) | 6 | set take profit at 250 bp from the mark | 1.000 |

## 3. Aktor i krytyk z checkpointów

Architektura jest taka sama we wszystkich 6 wybranych checkpointach. Wydruk pochodzi z `data/rl/runs/reward_scale_v1/usd/s39/ckpt_005038080.pt`.

```
ProbabilisticActor(
    module=ModuleList(
      (0): TensorDictModule(
          module=PolicyNet(
            (net): Sequential(
              (0): LayerNorm((188,), eps=1e-05, elementwise_affine=True, bias=True)
              (1): Linear(in_features=188, out_features=128, bias=True)
              (2): Tanh()
              (3): Linear(in_features=128, out_features=128, bias=True)
              (4): Tanh()
              (5): Linear(in_features=128, out_features=31, bias=True)
            )
          ),
          in_keys=['observation'],
          out_keys=['logits', 'lev_logits', 'sl_logits', 'tp_logits'])
      (1): SafeProbabilisticModule(
          in_keys=['logits', 'action_mask', 'lev_logits', 'lev_mask', 'sl_logits', 'sl_mask', 'tp_logits', 'tp_mask'],
          out_keys=['action', 'action_log_prob'],
          distribution_class=<class 'trilevel_v1.rl.train.FactoredMaskedCategorical'>, 
          distribution_kwargs={}),
          default_interaction_type=deterministic),
          num_samples=None))
    ),
    in_keys=['observation', 'action_mask', 'lev_mask', 'sl_mask', 'tp_mask'],
    out_keys=['logits', 'lev_logits', 'sl_logits', 'tp_logits', 'action', 'action_log_prob'])
```

```
ValueOperator(
    module=ValueNet(
      (net): Sequential(
        (0): LayerNorm((188,), eps=1e-05, elementwise_affine=True, bias=True)
        (1): Linear(in_features=188, out_features=128, bias=True)
        (2): Tanh()
        (3): Linear(in_features=128, out_features=128, bias=True)
        (4): Tanh()
        (5): Linear(in_features=128, out_features=1, bias=True)
      )
    ),
    in_keys=['observation'],
    out_keys=['state_value'])
```

Kształty parametrów aktora:

```
module.0.module.net.0.weight: [188]
module.0.module.net.0.bias: [188]
module.0.module.net.1.weight: [128, 188]
module.0.module.net.1.bias: [128]
module.0.module.net.3.weight: [128, 128]
module.0.module.net.3.bias: [128]
module.0.module.net.5.weight: [31, 128]
module.0.module.net.5.bias: [31]
```

Kształty parametrów krytyka:

```
module.net.0.weight: [188]
module.net.0.bias: [188]
module.net.1.weight: [128, 188]
module.net.1.bias: [128]
module.net.3.weight: [128, 128]
module.net.3.bias: [128]
module.net.5.weight: [1, 128]
module.net.5.bias: [1]
```

| run | checkpoint | obs_dim | n_actions | n_leverages | n_sl/n_tp | hidden | actor params | critic params |
|---|---|---|---|---|---|---|---|---|
| scale_1e-4/s37 | ckpt_025006080.pt | 188 | 10 | 7 | 7/7 | 128 | 45079 | 41209 |
| scale_1e-4/s38 | ckpt_015052800.pt | 188 | 10 | 7 | 7/7 | 128 | 45079 | 41209 |
| scale_1e-4/s39 | ckpt_060026880.pt | 188 | 10 | 7 | 7/7 | 128 | 45079 | 41209 |
| usd/s37 | ckpt_005038080.pt | 188 | 10 | 7 | 7/7 | 128 | 45079 | 41209 |
| usd/s38 | ckpt_010014720.pt | 188 | 10 | 7 | 7/7 | 128 | 45079 | 41209 |
| usd/s39 | ckpt_005038080.pt | 188 | 10 | 7 | 7/7 | 128 | 45079 | 41209 |

## 4. Mapa luk w danych użytych przez PPO

Zakres: 38 fragmentów treningowych i 9 walidacyjnych z `plan.json`. Liczby dotyczą minut fragmentu w oknie silnika (`HlMarket.t_start`–`t_end`, czyli od pierwszego do ostatniego snapshotu). Epizody zaczynają się tylko w tym oknie. Minuty poza nim (`outside`) nie były nigdy symulowane. Kryteria:

- **luka L2:** minuta, której fragment leży ponad 30 s po ostatnim snapshocie;
- **brak transakcji:** minuta bez żadnej transakcji w `tr_t`;
- **brak mark:** minuta bez rekordu asset ctx;
- **funding:** brakujące godziny rozliczenia;
- **syntetyczne cechy:** minuta odtworzona przez Monte Carlo (`synthetic`, repair v1, seed 37);
- **późna naprawa:** `row_available_at` > `decision_time`;
- **NaN:** komórki cech przed imputacją medianą.

Kolumna `iters` podaje iteracje PPO na fragmencie: suma po 6 przebiegach / minimum na przebieg.

| fragment | split | min | outside | L2 gaps>30s | L2 gap min | L2 max gap s | trades | min w/o trades | min w/o mark | funding h missing | synthetic min | late repair | NaN rows | iters |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| btc_20250506_7d | train | 10078 | 2 | 1 | 3 | 181 | 1 | 10078 | 2 | 0 | 3 | 3 | 384 | 176/24 |
| btc_20250513_7d | train | 10078 | 2 | 1 | 4 | 244 | 1 | 10078 | 1 | 0 | 4 | 4 | 5 | 176/24 |
| btc_20250520_7d | train | 10078 | 2 | 1 | 10 | 612 | 553199 | 8074 | 8 | 0 | 11 | 11 | 28 | 166/24 |
| btc_20250527_7d | train | 10078 | 2 | 1 | 7 | 372 | 2646812 | 4 | 1 | 0 | 4 | 4 | 0 | 192/32 |
| btc_20250603_7d | train | 10078 | 2 | 39 | 184 | 3282 | 2024853 | 48 | 19 | 0 | 48 | 48 | 0 | 176/24 |
| btc_20250610_7d | train | 10078 | 2 | 16 | 90 | 1092 | 2436970 | 4 | 1 | 0 | 4 | 4 | 0 | 176/24 |
| btc_20250617_7d | train | 10078 | 2 | 8 | 21 | 327 | 3103456 | 15 | 1 | 0 | 15 | 15 | 0 | 160/24 |
| btc_20250624_7d | train | 10078 | 2 | 10 | 24 | 604 | 1932752 | 16 | 8 | 0 | 16 | 16 | 0 | 176/24 |
| btc_20250701_7d | train | 10078 | 2 | 15 | 35 | 727 | 1747400 | 2 | 1 | 1 | 2 | 2 | 0 | 166/24 |
| btc_20250708_7d | train | 10078 | 2 | 19 | 42 | 483 | 2758150 | 10 | 5 | 0 | 10 | 10 | 468 | 192/32 |
| btc_20250715_7d | train | 10078 | 2 | 6 | 32 | 1340 | 2910447 | 23 | 20 | 0 | 23 | 23 | 1 | 166/24 |
| btc_20250722_7d | train | 10078 | 2 | 49 | 151 | 609 | 2240274 | 87 | 10 | 0 | 41 | 41 | 4 | 192/32 |
| btc_20250729_7d | train | 10078 | 2 | 4 | 22 | 376 | 2270539 | 5 | 2 | 0 | 5 | 5 | 6 | 192/32 |
| btc_20250805_7d | train | 10078 | 2 | 5 | 24 | 405 | 1915324 | 2 | 0 | 0 | 2 | 2 | 0 | 192/32 |
| btc_20250812_7d | train | 10078 | 2 | 3 | 11 | 232 | 1967645 | 2 | 1 | 0 | 2 | 2 | 44 | 144/24 |
| btc_20250819_7d | train | 10078 | 2 | 2 | 16 | 746 | 2107495 | 10 | 9 | 0 | 10 | 10 | 7 | 192/32 |
| btc_20250826_7d | train | 10078 | 2 | 2 | 5 | 128 | 1966385 | 2 | 0 | 0 | 2 | 2 | 291 | 192/32 |
| btc_20250902_7d | train | 10078 | 2 | 1 | 2 | 124 | 1620468 | 3 | 0 | 0 | 3 | 3 | 0 | 160/24 |
| btc_20250909_7d | train | 10078 | 2 | 1 | 2 | 123 | 1537774 | 2 | 1 | 0 | 2 | 2 | 0 | 192/32 |
| btc_20250916_7d | train | 10078 | 2 | 1 | 3 | 149 | 1615636 | 1 | 0 | 0 | 1 | 1 | 0 | 176/24 |
| btc_20250923_7d | train | 10078 | 2 | 2 | 11 | 518 | 1630178 | 2 | 0 | 0 | 2 | 2 | 0 | 192/32 |
| btc_20250930_7d | train | 10078 | 2 | 0 | 0 | 0 | 2413345 | 0 | 0 | 0 | 0 | 0 | 315 | 160/24 |
| btc_20251007_7d | train | 10078 | 2 | 2 | 5 | 146 | 3767163 | 4 | 0 | 0 | 4 | 4 | 4 | 144/24 |
| btc_20251014_7d | train | 3479 | 6601 | 0 | 0 | 0 | 3557745 | 0 | 0 | 0 | 0 | 0 | 0 | 176/24 |
| btc_20251021_7d | train | 7198 | 2882 | 1 | 2 | 139 | 3218718 | 2 | 0 | 0 | 2 | 2 | 0 | 192/32 |
| btc_20251028_7d | train | 10078 | 2 | 44 | 125 | 400 | 3630994 | 2 | 0 | 0 | 2 | 2 | 0 | 192/32 |
| btc_20251104_7d | train | 10077 | 3 | 1550 | 3929 | 984 | 4164773 | 2 | 1 | 0 | 2 | 2 | 17 | 160/24 |
| btc_20251111_7d | train | 9415 | 665 | 1784 | 5130 | 1413 | 4720957 | 2 | 0 | 0 | 2 | 2 | 32 | 176/24 |
| btc_20251125_7d | train | 8638 | 1442 | 3 | 9 | 173 | 3188840 | 2 | 0 | 0 | 2 | 2 | 0 | 176/24 |
| btc_20251202_7d | train | 10078 | 2 | 2 | 5 | 131 | 3301318 | 2 | 0 | 0 | 2 | 2 | 0 | 176/24 |
| btc_20251209_7d | train | 10078 | 2 | 1 | 3 | 133 | 2771780 | 0 | 0 | 0 | 0 | 0 | 0 | 176/24 |
| btc_20251216_7d | train | 10078 | 2 | 2 | 8 | 252 | 2778352 | 3 | 1 | 0 | 3 | 3 | 0 | 176/24 |
| btc_20251223_7d | train | 10078 | 2 | 32 | 193 | 385 | 1843641 | 0 | 0 | 0 | 0 | 0 | 0 | 176/24 |
| btc_20251230_7d | train | 10078 | 2 | 55 | 387 | 1750 | 1907696 | 3 | 0 | 0 | 3 | 3 | 0 | 192/32 |
| btc_20260106_7d | train | 10078 | 2 | 53 | 315 | 389 | 2094768 | 0 | 0 | 0 | 0 | 0 | 0 | 192/32 |
| btc_20260113_7d | train | 10078 | 2 | 40 | 249 | 381 | 2635757 | 3 | 1 | 0 | 3 | 3 | 28 | 176/24 |
| btc_20260120_7d | train | 10078 | 2 | 50 | 307 | 382 | 2955200 | 3 | 0 | 0 | 3 | 3 | 0 | 160/24 |
| btc_20260127_7d | train | 10078 | 2 | 49 | 299 | 383 | 4488581 | 3 | 0 | 0 | 3 | 3 | 17 | 192/32 |
| btc_20260203_7d | validation | 10078 | 2 | 48 | 264 | 389 | 4727745 | 1 | 0 | 0 | 1 | 1 | 68 | - |
| btc_20260210_7d | validation | 10078 | 2 | 58 | 325 | 379 | 2615082 | 2 | 0 | 0 | 2 | 2 | 0 | - |
| btc_20260217_7d | validation | 10078 | 2 | 49 | 303 | 382 | 2723240 | 3 | 0 | 0 | 3 | 3 | 0 | - |
| btc_20260224_7d | validation | 10078 | 2 | 42 | 254 | 382 | 4046997 | 2 | 0 | 0 | 2 | 2 | 0 | - |
| btc_20260303_7d | validation | 10078 | 2 | 50 | 307 | 379 | 4191203 | 0 | 0 | 0 | 0 | 0 | 0 | - |
| btc_20260310_7d | validation | 10078 | 2 | 53 | 325 | 382 | 3752405 | 2 | 0 | 0 | 2 | 2 | 0 | - |
| btc_20260317_7d | validation | 10078 | 2 | 50 | 308 | 382 | 3885931 | 3 | 0 | 0 | 3 | 3 | 2 | - |
| btc_20260324_7d | validation | 10078 | 2 | 47 | 294 | 380 | 3493098 | 0 | 0 | 0 | 0 | 0 | 0 | - |
| btc_20260331_1d | validation | 1438 | 2 | 7 | 37 | 372 | 748371 | 0 | 0 | 0 | 0 | 0 | 0 | - |

Razem w oknach silnika 47 fragmentów (poza oknami: 11677 minut):

| usable minutes | l2_snapshot_gap | no_trades | no_mark_ctx | feature_synthetic | feature_late_repair | nan_rows |
|---|---|---|---|---|---|---|
| 453443 | 14082 | 28512 | 93 | 254 | 254 | 1721 |

Kolumny cech z NaN przed imputacją (suma komórek):

| column | nan_cells |
|---|---|
| rp_c39589c79ba53959_short_resistance_center_dist | 895 |
| rp_c39589c79ba53959_medium_resistance_center_dist | 744 |
| rp_c39589c79ba53959_short_support_center_dist | 639 |
| rp_c39589c79ba53959_long_resistance_center_dist | 598 |
| rp_c39589c79ba53959_all_resistance_center_dist | 598 |
| rp_c39589c79ba53959_medium_support_center_dist | 370 |
| rp_2fe2893665903f2c_short_resistance_center_dist | 113 |
| rp_2fe2893665903f2c_short_support_center_dist | 85 |
| rp_c39589c79ba53959_long_support_center_dist | 74 |
| rp_c39589c79ba53959_all_support_center_dist | 67 |
| rp_2fe2893665903f2c_medium_resistance_center_dist | 49 |
| rp_2fe2893665903f2c_long_resistance_center_dist | 49 |
| rp_2fe2893665903f2c_all_resistance_center_dist | 49 |
| rp_2fe2893665903f2c_medium_support_center_dist | 23 |
| rp_2fe2893665903f2c_long_support_center_dist | 23 |
| rp_2fe2893665903f2c_all_support_center_dist | 23 |

### Zachowanie silnika w luce L2 (pomiar)

Losowe dozwolone akcje: B = 256, 2 epizody na środowisko, na 4 fragmentach z największą liczbą minut luki. Porównanie kroków ze zleceniem, gdy snapshot przy przyjściu zlecenia był starszy niż 30 s, z krokami ze świeżym snapshotem.

- **Wycena w luce:** silnik dalej wycenia wykonanie z ostatniego snapshotu i transakcji po nim. Tabela kalibracji nie ma górnej granicy wieku (`max_age_s` null).
- **Głębia:** poziomy replayu poza najlepszym są używane tylko do 6 s wieku (`depth_max_age_s`). Starsza głębia daje `depth_stale`.
- **Kontrola danych:** `data_limited` kończy epizod jako ucięcie danych.

| fragment | snapshot | orders | data_limited | depth_stale | cost bps vs mark | median arrival age s |
|---|---|---|---|---|---|---|
| btc_20251111_7d | fresh | 17340 | 0.000 | 0.000 | 0.09 | 0 |
| btc_20251111_7d | stale_gt30s | 9802 | 0.000 | 0.000 | 0.04 | 94 |
| btc_20251104_7d | fresh | 20430 | 0.000 | 0.000 | 0.13 | 0 |
| btc_20251104_7d | stale_gt30s | 6721 | 0.000 | 0.000 | 0.04 | 84 |
| btc_20251230_7d | fresh | 26292 | 0.000 | 0.000 | 0.07 | 0 |
| btc_20251230_7d | stale_gt30s | 887 | 0.000 | 0.000 | 0.11 | 232 |
| btc_20260210_7d | fresh | 26456 | 0.000 | 0.000 | 0.16 | 0 |
| btc_20260210_7d | stale_gt30s | 710 | 0.000 | 0.000 | 0.09 | 170 |

Przedziały flagowanych minut: `reports/rl_audit_v1/gap_intervals.parquet`. Podsumowanie fragmentów: `gaps.json`. Obserwacja, tensory i maski: `observation.json`. Checkpointy: `checkpoints.json`.

