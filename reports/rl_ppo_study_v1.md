# PPO na sygnałach t136 z nową likwidacją — lokalne badanie (`ppo_study_v1`)

Stan na 2026-12-05T03:24 UTC; badanie zakończone. Holdout (od 2026-08-01) przez całe badanie zamknięty: dane treningowe i replaye kończą się przed 2026-08-01.

## Najważniejsze

- Najlepszy finalista po średniej z trzech ziaren: **t67** (tpe), średni lipcowy PnL **+76.84 USDC** na koncie 100 USDC, najgorsze ziarno +0.00, dodatnie ziarna 2/3. FLAT (brak handlu) = 0,00 USDC.
- Zamknięcia finalistów (wszystkie gotowe replaye pełnego budżetu): decyzją agenta 1, przez SL / TP 53, odwrócenia 1.
- Lipcowe replaye (2026-07-01 → 2026-08-01) leżą **wewnątrz okresu treningu** (fragmenty do 2026-08-01). To porównanie konfiguracji na danych, które PPO widziało w treningu, a nie wynik poza próbą.
- Próg przesiewu: 4,014,080 decyzji. Ranking po 2 mln słabo przewidywał wynik po 6 mln (Spearman -0.54); 4 mln zgadzało się lepiej (+0.74), ale 11 z 12 konfiguracji kalibracyjnych miało po 6 mln dokładnie 0 USDC (brak pozycji), więc ta zgodność opiera się głównie na remisach.

## Liczby

- unikalne konfiguracje: **96** (startowe 32, TPE 64)
- treningi (konfiguracja × ziarno): **112** (ziarno 37: 96, 38: 8, 39: 8); zadań treningowych ukończonych: 144; replayów lipca: 264
- decyzje środowiska zapisane w checkpointach: **529,858,560**
- czas ścienny: od 2026-12-04T08:37 do 2026-12-05T03:24 UTC = **18.8 h** (3 workery na jednym GPU)
- suma czasu treningu po workerach 41.6 h: zbieranie rolloutów 7.2 h, aktualizacje sieci 34.3 h, GAE 0.07 h; replaye 13.3 h

## Lider TPE a lider prób startowych

Wynik przesiewu = lipcowy PnL ziarna 37 po 4 mln decyzji. Wynik po pełnym budżecie = ziarno 37 po 6 mln.

| kryterium | lider startowy | PnL | zamknięcia | lider TPE | PnL | zamknięcia |
|---|---|---|---|---|---|---|
| przesiew (4 mln) | s31 | +22.60 | 0 | t59 | +144.50 | 1 |
| przesiew, ≥ 1 zamknięcie | s27 | +11.96 | 5 | t59 | +144.50 | 1 |
| pełny budżet (6 mln) | s00 | +0.00 | 0 | t59 | +287.55 | 7 |
| pełny budżet, ≥ 1 zamknięcie | s03 | -2.64 | 4 | t59 | +287.55 | 7 |

Wśród finalistów (średnia z trzech ziaren): najlepszy startowy s03 +14.78 USDC; najlepszy z TPE t67 +76.84 USDC.

- lider TPE (przesiew, ≥ 1 zamknięcie) **t59**: aktor Transformer 2 bl.×192 h8 FFN2×, okno 2 min; krytyk Transformer 1 bl.×64 h2 FFN2× + głowa 34 silu, okno 13 min; parametrów 623,912 / 43,173. PPO: lr aktor 2.99e-05 / krytyk 3.70e-04; γ 0.99299; λ 0.921; entropia 8.82e-04; clip 0.067; strata krytyka smooth_l1 × 0.58; przycinanie wartości wył.; 256 środowisk × 16 kroków; 8 epok × minibatch 1024; normalizacja przewag both; przycinanie gradientu 3.27; adam β1 0.806 β2 0.9903 eps 1.1e-06 wd 0.0e+00.
- lider startowy (przesiew, ≥ 1 zamknięcie) **s27**: aktor TCN 3 bl.×32 k5, okno 2 min; krytyk Transformer 2 bl.×32 h2 FFN4× + głowa 46 gelu, okno 14 min; parametrów 21,512 / 31,453. PPO: lr aktor 7.17e-04 / krytyk 1.97e-05; γ 0.99987; λ 0.908; entropia 2.08e-04; clip 0.084; strata krytyka smooth_l1 × 0.26; przycinanie wartości wył.; 256 środowisk × 60 kroków; 6 epok × minibatch 512; normalizacja przewag minibatch; przycinanie gradientu wył.; adam β1 0.817 β2 0.9995 eps 7.1e-06 wd 0.0e+00.

## Wybór progu przesiewu (zapisany przed TPE)

Reguła: 2 M if the three best calibration configurations at 6 M are all in the upper half of the 2 M ranking; otherwise 4 M and the rank agreement between 4 M and 6 M is reported; decision written before TPE starts

Trzy najlepsze konfiguracje kalibracyjne po 6 mln: s00, s01, s04; górna połowa po 2 mln: s03, s01, s04, s05, s06, s09. Warunek niespełniony → próg **4,014,080**. Zgodność rankingów (Spearman): 2 mln vs 6 mln -0.536, 4 mln vs 6 mln +0.739, 2 mln vs 4 mln -0.593.

Słabość: 11 z 12 konfiguracji kalibracyjnych nie otworzyło po 6 mln żadnej pozycji (PnL 0,00), więc „top 3” po 6 mln wynika głównie z reguły remisu (wcześniejsza próba). Ta decyzja jest słabo poparta danymi.

| kalibracja | PnL 2 mln | PnL 4 mln | PnL 6 mln | zamknięcia 6 mln |
|---|---|---|---|---|
| s01 | +2.06 | +0.00 | +0.00 | 0 |
| s03 | +34.70 | -9.11 | -2.64 | 4 |
| s00 | -0.85 | +0.13 | +0.00 | 0 |
| s06 | +0.00 | +0.00 | +0.00 | 0 |
| s05 | +0.00 | +0.00 | +0.00 | 0 |
| s04 | +0.00 | +0.00 | +0.00 | 0 |
| s26 | +0.00 | +0.00 | +0.00 | 0 |
| s09 | +0.00 | +0.00 | +0.00 | 0 |
| s11 | -1.46 | +0.00 | +0.00 | 0 |
| s14 | +0.00 | +0.00 | +0.00 | 0 |
| s28 | -8.18 | +0.00 | +0.00 | 0 |
| s15 | +0.00 | +0.00 | +0.00 | 0 |

## Pełny budżet (24 konfiguracje) i reguła zerowych zamknięć

Reguła: a full-budget configuration is admissible when its seed-37 full-budget July replays have at least one close in total. Dopuszczonych: **8**; do finału idzie do 8 najlepszych.

| konfiguracja | pochodzenie | PnL 4 mln | zamkn. 4 mln | PnL 6 mln | zamkn. 6 mln | dopuszczona |
|---|---|---|---|---|---|---|
| t59 | TPE | +144.50 | 1 | +287.55 | 7 | tak |
| t56 | TPE | +91.22 | 2 | +95.89 | 0 | nie |
| t55 | TPE | +90.35 | 19 | +86.16 | 12 | tak |
| t69 | TPE | +45.10 | 0 | +82.77 | 0 | nie |
| t73 | TPE | +44.04 | 0 | +58.51 | 0 | nie |
| t60 | TPE | +56.11 | 0 | +51.78 | 1 | tak |
| t67 | TPE | +80.35 | 2 | +47.93 | 2 | tak |
| t80 | TPE | +74.63 | 1 | +36.07 | 1 | tak |
| t62 | TPE | +43.58 | 1 | +21.68 | 3 | tak |
| t75 | TPE | +54.30 | 0 | +14.93 | 0 | nie |
| t70 | TPE | +67.08 | 0 | +6.95 | 2 | tak |
| s00 | kalibracja | +0.13 | 0 | +0.00 | 0 | nie |
| s01 | kalibracja | +0.00 | 0 | +0.00 | 0 | nie |
| s04 | kalibracja | +0.00 | 0 | +0.00 | 0 | nie |
| s05 | kalibracja | +0.00 | 0 | +0.00 | 0 | nie |
| s06 | kalibracja | +0.00 | 0 | +0.00 | 0 | nie |
| s09 | kalibracja | +0.00 | 0 | +0.00 | 0 | nie |
| s11 | kalibracja | +0.00 | 0 | +0.00 | 0 | nie |
| s14 | kalibracja | +0.00 | 0 | +0.00 | 0 | nie |
| s15 | kalibracja | +0.00 | 0 | +0.00 | 0 | nie |
| s26 | kalibracja | +0.00 | 0 | +0.00 | 0 | nie |
| s28 | kalibracja | +0.00 | 0 | +0.00 | 0 | nie |
| t83 | TPE | +46.92 | 1 | +0.00 | 0 | nie |
| s03 | kalibracja | -9.11 | 0 | -2.64 | 4 | tak |

## Finaliści: trzy ziarna, pełny budżet 6 021 120 decyzji, lipcowe replaye

Ziarno 37 pochodzi z badania; ziarna 38 i 39 to treningi od zera z tą samą konfiguracją. FLAT = 0,00 USDC. Sharpe i Sortino z dziennych zwrotów × √365.

| konfiguracja | średni PnL | najgorsze ziarno | 37 | 38 | 39 | prowizje | obrót | zamknięcia | likwidacje | czas w pozycji | Sharpe | Sortino |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t67 | **+76.84** | +0.00 | +47.93 | +182.59 | +0.00 | 3.69 | 8,208 | 1.7 | 0.0 | 59.7% | +3.84 | +7.48 |
| t59 | **+65.98** | -89.60 | +287.55 | +0.00 | -89.60 | 4.06 | 9,022 | 2.7 | 0.3 | 29.0% | -0.12 | +14.84 |
| t80 | **+34.35** | +5.49 | +36.07 | +61.48 | +5.49 | 1.48 | 3,295 | 2.7 | 0.0 | 16.2% | +4.50 | +17.68 |
| t62 | **+25.94** | +5.86 | +21.68 | +50.26 | +5.86 | 2.88 | 6,402 | 1.0 | 0.0 | 96.1% | +2.93 | +6.08 |
| s03 | **+14.78** | -2.64 | -2.64 | +7.35 | +39.62 | 0.43 | 952 | 1.3 | 0.0 | 100.0% | +3.59 | +9.45 |
| t55 | **+12.53** | -50.55 | +86.16 | +1.99 | -50.55 | 4.60 | 10,227 | 6.0 | 0.3 | 90.7% | +1.84 | +3.38 |
| t70 | **+7.50** | +0.00 | +6.95 | +15.56 | +0.00 | 1.12 | 2,478 | 1.3 | 0.0 | 20.5% | +1.41 | +2.42 |
| t60 | **-14.31** | -97.31 | +51.78 | +2.62 | -97.31 | 1.74 | 3,868 | 1.3 | 0.3 | 46.9% | -1.31 | +1.05 |

Wartości prowizji, obrotu, zamknięć, likwidacji, czasu w pozycji, Sharpe i Sortino to średnie z trzech ziaren; pełne wartości każdego ziarna są w `reports/rl_ppo_study_v1/finalists.json`.

| konfiguracja | ziarno | PnL | prowizje | obrót | zamknięcia (agent / SL-TP) | odwrócenia | likwidacje (rynek / skarbiec / luka) | czas w pozycji | Sharpe | Sortino |
|---|---|---|---|---|---|---|---|---|---|---|
| t67 | 37 | +47.93 | 3.88 | 8,621 | 2 (0 / 2) | 0 | 0 (0 / 0 / 0) | 85.4% | +2.77 | +5.30 |
| t67 | 38 | +182.59 | 7.20 | 16,004 | 3 (0 / 3) | 0 | 0 (0 / 0 / 0) | 93.6% | +4.90 | +9.67 |
| t67 | 39 | +0.00 | 0.00 | 0 | 0 (0 / 0) | 0 | 0 (0 / 0 / 0) | 0.0% | – | – |
| t59 | 37 | +287.55 | 10.09 | 22,417 | 7 (0 / 7) | 0 | 0 (0 / 0 / 0) | 33.9% | +6.12 | +36.18 |
| t59 | 38 | +0.00 | 0.00 | 0 | 0 (0 / 0) | 0 | 0 (0 / 0 / 0) | 0.0% | – | – |
| t59 | 39 | -89.60 | 2.09 | 4,650 | 1 (0 / 1) | 0 | 1 (1 / 0 / 0) | 52.9% | -6.35 | -6.50 |
| t80 | 37 | +36.07 | 0.78 | 1,732 | 1 (0 / 1) | 0 | 0 (0 / 0 / 0) | 4.5% | +5.02 | – |
| t80 | 38 | +61.48 | 1.18 | 2,616 | 1 (0 / 1) | 0 | 0 (0 / 0 / 0) | 37.6% | +4.81 | +27.11 |
| t80 | 39 | +5.49 | 2.49 | 5,537 | 6 (0 / 6) | 0 | 0 (0 / 0 / 0) | 6.5% | +3.67 | +8.26 |
| t62 | 37 | +21.68 | 7.52 | 16,713 | 3 (0 / 3) | 0 | 0 (0 / 0 / 0) | 95.6% | +2.27 | +3.21 |
| t62 | 38 | +50.26 | 0.74 | 1,635 | 0 (0 / 0) | 0 | 0 (0 / 0 / 0) | 98.0% | +5.54 | +13.49 |
| t62 | 39 | +5.86 | 0.39 | 859 | 0 (0 / 0) | 0 | 0 (0 / 0 / 0) | 94.6% | +0.99 | +1.53 |
| s03 | 37 | -2.64 | 0.94 | 2,096 | 4 (0 / 4) | 0 | 0 (0 / 0 / 0) | 99.9% | -1.00 | -1.41 |
| s03 | 38 | +7.35 | 0.05 | 116 | 0 (0 / 0) | 0 | 0 (0 / 0 / 0) | 100.0% | +5.98 | +15.18 |
| s03 | 39 | +39.62 | 0.29 | 644 | 0 (0 / 0) | 0 | 0 (0 / 0 / 0) | 100.0% | +5.81 | +14.57 |
| t55 | 37 | +86.16 | 9.38 | 20,848 | 12 (0 / 12) | 0 | 0 (0 / 0 / 0) | 77.2% | +5.68 | +9.87 |
| t55 | 38 | +1.99 | 0.58 | 1,293 | 6 (0 / 6) | 0 | 0 (0 / 0 / 0) | 97.2% | +0.75 | +1.42 |
| t55 | 39 | -50.55 | 3.84 | 8,539 | 0 (0 / 0) | 0 | 1 (1 / 0 / 0) | 97.8% | -0.92 | -1.15 |
| t70 | 37 | +6.95 | 1.36 | 3,023 | 2 (0 / 2) | 0 | 0 (0 / 0 / 0) | 25.8% | +1.15 | +1.48 |
| t70 | 38 | +15.56 | 1.98 | 4,411 | 2 (0 / 2) | 0 | 0 (0 / 0 / 0) | 35.7% | +1.67 | +3.37 |
| t70 | 39 | +0.00 | 0.00 | 0 | 0 (0 / 0) | 0 | 0 (0 / 0 / 0) | 0.0% | – | – |
| t60 | 37 | +51.78 | 1.51 | 3,366 | 1 (0 / 1) | 0 | 0 (0 / 0 / 0) | 23.0% | +3.68 | +9.62 |
| t60 | 38 | +2.62 | 2.28 | 5,068 | 2 (1 / 1) | 1 | 0 (0 / 0 / 0) | 83.4% | +0.90 | +1.43 |
| t60 | 39 | -97.31 | 1.43 | 3,170 | 1 (0 / 1) | 0 | 1 (1 / 0 / 0) | 34.3% | -8.52 | -7.90 |

## Likwidacje w replayach

We wszystkich 264 lipcowych replayach: replayów z likwidacją 11, likwidacji 16; zleceń likwidacyjnych wykonanych na rynku 16, przejęć przez skarbiec 0, luk przez zero (przybliżenie ADL) 0, niedobór (bad debt) 0.00 USDC.

| konfiguracja | ziarno | po | PnL | likwidacje | rynek | skarbiec | luka |
|---|---|---|---|---|---|---|---|
| s03 | 39 | 2 mln | -67.85 | 1 | 1 | 0 | 0 |
| t32 | 37 | 4 mln | -60.48 | 1 | 1 | 0 | 0 |
| t37 | 37 | 2 mln | -160.83 | 4 | 4 | 0 | 0 |
| t43 | 37 | 2 mln | -34.59 | 1 | 1 | 0 | 0 |
| t55 | 38 | 4 mln | -89.33 | 2 | 2 | 0 | 0 |
| t55 | 39 | 4 mln | -69.60 | 2 | 2 | 0 | 0 |
| t55 | 39 | 6 mln | -50.55 | 1 | 1 | 0 | 0 |
| t59 | 39 | 6 mln | -89.60 | 1 | 1 | 0 | 0 |
| t60 | 39 | 6 mln | -97.31 | 1 | 1 | 0 | 0 |
| t88 | 37 | 2 mln | -61.19 | 1 | 1 | 0 | 0 |
| t93 | 37 | 4 mln | -81.50 | 1 | 1 | 0 | 0 |

## Dane: wspólny harmonogram fragmentów

Trening używa 67 fragmentów całego okresu przed holdoutem. Każda konfiguracja dostaje te same fragmenty w tej samej kolejności i z tymi samymi kwotami decyzji; liczba środowisk i długość rolloutu zmieniają tylko sposób zbierania danych.

| próg | odwiedzin fragmentów | różnych fragmentów | rozkład krótkiej (128 środowisk) = długiej (2048) |
|---|---|---|---|
| 2,007,040 | 34 | 34 | tak |
| 4,014,080 | 66 | 66 | tak |
| 6,021,120 | 98 | 67 | tak |

Na poziomie pojedynczych minut przy 2 mln różni się 25,600 decyzji: decisions inside the partially served pair at the threshold fall on different episode slots of the same two fragments (slot = hour episode with a fixed seed). Pełny rozkład na fragmenty: `checks.json` → `schedule`.

Rozkład po 6 mln (decyzje na fragment, identyczny dla krótkiej i długiej konfiguracji):

| fragment | decyzje | fragment | decyzje | fragment | decyzje |
|---|---|---|---|---|---|
| btc_20250506_7d | 61,440 | btc_20250513_7d | 122,880 | btc_20250520_7d | 61,440 |
| btc_20250527_7d | 61,440 | btc_20250603_7d | 122,880 | btc_20250610_7d | 61,440 |
| btc_20250617_7d | 122,880 | btc_20250624_7d | 122,880 | btc_20250701_7d | 61,440 |
| btc_20250708_7d | 122,880 | btc_20250715_7d | 61,440 | btc_20250722_7d | 61,440 |
| btc_20250729_7d | 122,880 | btc_20250805_7d | 61,440 | btc_20250812_7d | 122,880 |
| btc_20250819_7d | 61,440 | btc_20250826_7d | 61,440 | btc_20250902_7d | 122,880 |
| btc_20250909_7d | 61,440 | btc_20250916_7d | 122,880 | btc_20250923_7d | 122,880 |
| btc_20250930_7d | 61,440 | btc_20251007_7d | 122,880 | btc_20251014_7d | 61,440 |
| btc_20251021_7d | 61,440 | btc_20251028_7d | 122,880 | btc_20251104_7d | 61,440 |
| btc_20251111_7d | 122,880 | btc_20251125_7d | 122,880 | btc_20251202_7d | 61,440 |
| btc_20251209_7d | 122,880 | btc_20251216_7d | 61,440 | btc_20251223_7d | 61,440 |
| btc_20251230_7d | 122,880 | btc_20260106_7d | 61,440 | btc_20260113_7d | 122,880 |
| btc_20260120_7d | 61,440 | btc_20260127_5d | 61,440 | btc_20260201_7d | 122,880 |
| btc_20260208_7d | 61,440 | btc_20260215_7d | 122,880 | btc_20260222_7d | 122,880 |
| btc_20260301_7d | 61,440 | btc_20260308_7d | 122,880 | btc_20260315_7d | 61,440 |
| btc_20260322_7d | 61,440 | btc_20260329_3d | 122,880 | btc_20260401_7d | 61,440 |
| btc_20260408_7d | 122,880 | btc_20260415_7d | 61,440 | btc_20260422_7d | 61,440 |
| btc_20260429_2d | 122,880 | btc_20260501_7d | 61,440 | btc_20260508_7d | 122,880 |
| btc_20260515_7d | 122,880 | btc_20260522_7d | 61,440 | btc_20260529_1d | 122,880 |
| btc_20260531_7d | 61,440 | btc_20260607_7d | 61,440 | btc_20260614_7d | 122,880 |
| btc_20260621_7d | 61,440 | btc_20260628_3d | 122,880 | btc_20260701_7d | 122,880 |
| btc_20260709_7d | 61,440 | btc_20260716_7d | 122,880 | btc_20260723_7d | 61,440 |
| btc_20260730_2d | 61,440 |  |  |  |  |

## Czas i zasoby

Pomiar przed badaniem (jeden proces): 

| konfiguracja | decyzji/s | zbieranie [s] | aktualizacje [s] | replay [s] |
|---|---|---|---|---|
| light_B1024_H60_E4 | 32,540 | 3.22 | 2.42 | 58.5 |
| light_B128_H16_E1 | 12,386 | 13.61 | 5.85 | 54.3 |
| light_B2048_H240_E8 | 36,023 | 7.2 | 6.43 | 55.6 |
| heavy_B1024_H60_E4 | 2,044 | 7.61 | 82.48 | 82.8 |
| heavy_B2048_H240_E8 | 1,010 | 18.68 | 468.09 | 51.8 |

W badaniu: 3 workery, każdy z limitem 0.307 pamięci GPU i 6 wątkami silnika. Zbieranie rolloutów (silnik Rust) i aktualizacje sieci (GPU, bf16) liczone osobno w `run.json` każdego treningu.

## Zmiany i zdarzenia w trakcie

- `001_value_bootstrap_oom.json`: worker w2 stopped with CUDA out of memory in the critic forward that bootstraps V(next observation) at the end of a rollout (no-grad, micro 8192, GPU memory cap 0.307 per worker); the update already halved the micro-batch on OOM, this forward did not Zmiana: the same halving of the micro-batch on OOM (retry of the same chunked no-grad forward) Wpływ: none on the sampled configurations, schedule or seeds; only the chunk size of a no-grad forward for runs that hit the memory cap (micro-batch also used by later updates, which do not change the minibatch gradient); runs that never hit OOM are unaffected
- `002_resume_released_tpe.json`: next_job in stage C only asked Optuna for new trials; TPE trials whose job was released by a dead worker (t44, t45, t46) were never resumed and would have stayed RUNNING in Optuna and blocked the full-budget selection (needs 96 screened configurations). Zmiana: src/trilevel_v1/rl/ppo_study.py next_job: before asking for a new TPE trial, resume any TPE trial without told_utc whose job is not running/done, with its stored optuna_number. Wpływ: none: trials keep their sampled configuration and Optuna number; training resumes from the last checkpoint (bitwise-equal resume check) or from scratch with the same seed; no new trial is sampled until released ones are resumed.
  Zdarzenie: 2026-12-04 13:24:53 UTC (14:24:53 local): NVIDIA driver reset (nvlddmkm event 13 'Graphics SM Warp Exception: Illegal Instruction Encoding', then event 153). All three workers died at once with different CUDA errors (illegal memory access, illegal instruction, device assert). GPU memory clock 9001 MHz vs reported max 8001 MHz, MSI Afterburner running: likely unstable overclock; settings left unchanged (user's decision).

## Kontrole przed startem

- likwidacja (pełne, częściowe, ponowienie, skarbiec, luka, saldo wolne, suma nagród): zaliczona
- replay = środowisko treningowe: zaliczona
- przesunięcie czasu i dostępność sygnałów: zaliczona
- sieci (kolejność sekwencji, przyczynowość): zaliczona
- harmonogram danych: zaliczona
- wznawianie bit w bit: zaliczona
- każdy parametr wpływa na trening: zaliczona
- smoke test (różne rodziny aktora i krytyka, odtworzenie aktora z checkpointu): zaliczona

## Ścieżki

- raport: `reports/rl_ppo_study_v1.md`, tabele `reports/rl_ppo_study_v1/` (trials.json, finalists.json, plan.json)
- badanie: `D:\Cloud\filips19\github\TrilevelOptTrader-rlp\data\rl\runs\ppo_study_v1` (plan.json, ledger.json, decisions/, amendments/, logs/)
- Optuna: `D:\Cloud\filips19\github\TrilevelOptTrader-rlp\data\rl\runs\ppo_study_v1\optuna.db` (study SQLite)
- checkpointy: `D:\Cloud\filips19\github\TrilevelOptTrader-rlp\data\rl\runs\ppo_study_v1\runs/<konfiguracja>/s<ziarno>/ckpt_<decyzje>.pt` (+ metrics_*.parquet, run.json)
- kod: worktree `TrilevelOptTrader-rlp`, gałąź `rl/ppo-study-v1` (bez commita)
