# HPO MLP z niezależnymi parametrami warstw na targetach t68 (rl_mlp_oracle_v4)

Polecenie użytkownika z 2026-11-28. Gałąź `study/mlp-oracle-v4`, worktree `TrilevelOptTrader-mlp4`, start z `study/mlp-oracle-v3` (`9fc3b70`), bez push i merge. Config `configs/rl_mlp_oracle_v4.json` oddziela ustalenia użytkownika od szczegółów technicznych zapisanych przed pierwszą próbą. Kod `src/trilevel_v1/rl/mlp_oracle4.py`, raport `mlp_oracle4_report.py`, launcher `scripts/run_rl_mlp_oracle4.ps1`, testy `tests/test_rl_mlp_oracle4.py`.

**Okres selekcji ekonomicznej: [2026-08-01 00:00, 2026-11-03 00:00) UTC.** Każdą próbę oceniono replayem na tym okresie, a jej wynik wpływał na kolejne propozycje TPE. Wynik zwycięzcy jest więc wynikiem selekcji na tym okresie, nie testem poza próbą. Okres był też oglądany we wcześniejszych study. Cechy t68 wybrano w v4 z użyciem etykiet, a etykiety t68 pochodzą ze ścieżki Oracle'a na całym developmencie (jak w v1–v3).

## Wyniki w skrócie

- **100 prób** (0–24 losowe, 25–99 TPE), każda na seedach 37, 38, 39 (300 treningów). Cel: średni PnL netto trzech replayów od 10 000 USDC.
- **Zwycięzca: próba 46** (tpe): średni PnL 1 933.57 USDC, najgorszy seed 1 933.57 USDC (seedy 37 / 38 / 39: 1 933.57 / 1 933.57 / 1 933.57). Średnie opłaty 4.50 USDC, średnio 1 transakcji.
- **Próba 82 z v3** (poza budżetem, ten sam protokół): średni PnL -9 951.83 USDC, najgorszy -9 964.45 USDC. Seed 37 odtworzył zapisany wynik v3 bitowo (`ok = True`).
- **FLAT**: PnL 0.00 USDC, opłaty 0.00, 0 transakcji. Średnim PnL FLAT pokonało **31/100** prób, na wszystkich trzech seedach **29/100**. Średnim PnL próbę 82 pokonało 90/100 prób.
- **Remis na szczycie:** 28 prób ma dokładnie ten sam średni PnL 1 933.57 USDC (próby 46, 47, 48, 49, 51, 52, 54, 57, 62, 64, 68, 71, 75, 79, 80, 81, 84, 85, 86, 88, 90, 91, 92, 94, 95, 96, 97, 98). Zwycięzcą jest najwcześniejsza z nich według reguły remisu. W 28/28 z nich wszystkie trzy modele przewidują LONG na każdym wierszu decyzji: jedno otwarcie LONG na open drugiej minuty i trzymanie do końca okresu (wycena mtm_v2, bez wymuszonego zamknięcia). To jest stała pozycja LONG, nie strategia zależna od cech; jej PnL wynika z ruchu ceny BTC w okresie selekcji ekonomicznej, a TPE zbiegło do tego obszaru od próby 46.

## 1. Dane, receptura i kontrola

- **Wiersze treningu:** 671831 wierszy developmentu (zakres 43200–715030, etykieta t + 1 przed 2026-08-01), jak model końcowy v3. Wokół zmian 2354 / poza 669477, wagi wierszy 142.6999 / 0.501758 (N / 2n). Odtworzonych minut w treningu 315, traktowanych jak pozostałe. Komórek NaN 5574, uzupełnianych medianą skalera.
- **Skaler** dopasowany wyłącznie na tych wierszach, wspólny dla wszystkich prób i seedów: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\scalers\development.json` (sha256 `7c84927accc4caec…`, równy plikowi skalera modelu końcowego v3).
- **Receptura v3:** batch 256, rozgrzewka liniowa przez ceil(5% kroków epoki) do lr próby, potem lr stałe, przycinanie normy gradientu przy 12.917593278884889 (pełna precyzja z `plan.json` v3, źródło `selection.json` v2), 1 epoka, AdamW (0.9, 0.999, 1e-8). CUDA float32, TF32 i AMP wyłączone, algorytmy deterministyczne. Mikrobatche nie były potrzebne.
- **Replay:** siatka rynku 135360 minut, 135359 wierszy decyzji; argmax surowych logitów, wykonanie na open t + 1, własny rachunek od FLAT i 10 000 USDC, księgowanie mtm_v2 (jak holdout v3). Predykcję zapisano z sha256 przed wykonaniem i sprawdzono po nim.
- **Sampler:** dla próby k `TPESampler(n_startup_trials=25, seed=37 + k)`, kierunek maximize, pozostałe ustawienia domyślne Optuny 5.0.0. Kolejność propozycji: n_layers; dla każdej warstwy szerokość, aktywacja, dropout wył./wł., p (tylko gdy wł., 0–0,30); historia, lr, weight decay.
- Maks. zajętość VRAM 2.44 GB; łączny czas 300 seedów 1.12 h.

Kontrola przed study (poza budżetem, poza bazą Optuny i ledgerem): seed 37 próby 82 w kodzie v4 trenuje ten sam model co model końcowy v3.

| sprawdzenie | wynik |
|---|---|
| weights_equal | True |
| scaler_file_equal | True |
| steps_equal | True |
| train_loss_equal | True |
| prediction_sha_equal | True |
| pnl_equal | True |
| fees_equal | True |
| trades_equal | True |
| reversals_equal | True |
| ok | True |

## 2. Sto prób (okres selekcji ekonomicznej)

Architektura: warstwy ukryte w kolejności, `szerokość aktywacja do p` (dropout włączony) lub `—` (bez modułu Dropout). PnL netto w USDC po kosztach na rachunku 10 000 USDC. Opłaty, transakcje i odwrócenia LONG↔SHORT podano dla seedów 37 / 38 / 39. Pełna tabela: `reports/rl_mlp_oracle_v4/trials.csv`.

| próba | źródło | architektura | H | lr | wd | PnL s37 | PnL s38 | PnL s39 | **średnia** | najgorszy | opłaty | transakcje | odwrócenia | miejsce |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | losowa | 484 silu — · 768 silu — · 988 relu do 0.279 · 67 silu do 0.100 · 498 gelu do 0.179 · 56 relu — · 19 silu — | 91 | 0.000486 | 0.000654 | -9 906.07 | -9 722.21 | -9 646.06 | **-9 758.11** | -9 906.07 | 10 144.85 / 10 115.76 / 9 816.45 | 5251 / 4192 / 3900 | 5250 / 3968 / 3880 | 65 |
| 1 | losowa | 883 relu — · 406 silu do 0.261 · 550 silu do 0.288 | 103 | 0.000286 | 0.000158 | -9 640.26 | -9 885.00 | -9 833.62 | **-9 786.30** | -9 885.00 | 9 695.91 / 9 793.32 / 9 947.74 | 3918 / 4982 / 4711 | 3912 / 4954 / 4660 | 67 |
| 2 | losowa | 821 relu — · 491 gelu — · 434 gelu do 0.258 · 64 relu do 0.181 | 19 | 0.000599 | 5.63e-06 | -9 921.26 | -9 960.46 | -9 809.56 | **-9 897.09** | -9 960.46 | 10 175.76 / 10 041.10 / 9 838.75 | 5511 / 6329 / 4298 | 5450 / 5904 / 4071 | 79 |
| 3 | losowa | 71 relu do 0.187 · 799 gelu — · 43 relu — | 21 | 0.000461 | 0.000478 | -9 848.24 | -9 769.12 | -9 767.58 | **-9 794.98** | -9 848.24 | 10 185.88 / 10 452.34 / 10 379.25 | 4707 / 4342 / 4412 | 4671 / 4167 / 4341 | 68 |
| 4 | losowa | 62 relu — · 690 relu — | 39 | 0.000514 | 1.9e-06 | -9 935.72 | -9 890.24 | -9 960.23 | **-9 928.73** | -9 960.23 | 10 212.75 / 10 234.63 / 9 870.80 | 5867 / 5189 / 6213 | 5698 / 5187 / 5760 | 86 |
| 5 | losowa | 975 relu — · 889 gelu — · 230 silu — | 35 | 0.000801 | 3.61e-06 | -9 780.14 | -9 846.18 | -9 804.11 | **-9 810.14** | -9 846.18 | 9 701.40 / 9 937.62 / 10 093.06 | 4266 / 4793 / 4422 | 4258 / 4467 / 4218 | 70 |
| 6 | losowa | 630 silu — | 65 | 0.00011 | 0.000861 | -9 962.14 | -9 973.66 | -9 967.11 | **-9 967.64** | -9 973.66 | 10 159.54 / 9 817.54 / 9 941.91 | 6464 / 6705 / 6479 | 6254 / 6162 / 6304 | 94 |
| 7 | losowa | 121 relu — · 428 silu — · 130 gelu — · 231 relu — · 686 relu do 0.031 · 220 silu — | 62 | 0.000122 | 0.000699 | -9 735.08 | -9 851.35 | -9 644.04 | **-9 743.49** | -9 851.35 | 10 205.39 / 9 813.91 / 9 674.55 | 4329 / 4644 / 3889 | 4178 / 4133 / 3870 | 63 |
| 8 | losowa | 570 silu — · 180 silu do 0.141 · 639 gelu — · 530 silu do 0.246 · 91 relu do 0.122 · 860 silu — · 749 gelu do 0.223 | 15 | 0.00184 | 1.85e-06 | -9 998.34 | 1 933.57 | -9 897.24 | **-5 987.34** | -9 998.34 | 10 057.54 / 4.50 / 9 932.08 | 9761 / 1 / 4999 | 9760 / 0 / 4998 | 48 |
| 9 | losowa | 656 gelu — · 460 relu do 0.224 · 890 silu do 0.011 · 318 gelu — · 326 gelu — · 988 gelu do 0.294 | 3 | 0.00219 | 1.71e-06 | -9 996.47 | -9 995.21 | -9 996.99 | **-9 996.22** | -9 996.99 | 10 475.16 / 10 602.16 / 10 352.03 | 9245 / 8525 / 9055 | 9244 / 8524 / 9054 | 100 |
| 10 | losowa | 999 relu — | 50 | 0.0011 | 9.7e-06 | -9 975.00 | -9 919.44 | -9 993.54 | **-9 962.66** | -9 993.54 | 10 133.20 / 9 689.41 / 10 081.39 | 6709 / 5331 / 8247 | 6577 / 5318 / 8190 | 93 |
| 11 | losowa | 915 silu do 0.134 | 66 | 0.000337 | 2.81e-06 | -9 916.16 | -9 920.63 | -9 964.03 | **-9 933.61** | -9 964.03 | 10 271.49 / 9 904.67 / 10 240.96 | 5438 / 5418 / 6344 | 5322 / 5349 / 6241 | 90 |
| 12 | losowa | 265 relu — · 228 gelu — · 825 silu do 0.094 | 85 | 0.00111 | 0.00592 | -9 923.10 | -9 940.29 | -9 924.87 | **-9 929.42** | -9 940.29 | 10 343.18 / 9 884.70 / 10 002.28 | 5579 / 5789 / 5666 | 5578 / 5640 / 5500 | 88 |
| 13 | losowa | 246 gelu — · 794 relu — · 997 relu — · 410 silu do 0.016 | 40 | 0.000121 | 5.24e-06 | -9 919.94 | -9 928.92 | -9 851.35 | **-9 900.07** | -9 928.92 | 9 875.48 / 10 056.32 / 9 793.76 | 5386 / 5610 / 4769 | 4888 / 5258 / 4696 | 80 |
| 14 | losowa | 61 gelu — · 407 relu do 0.075 · 429 gelu — · 777 relu do 0.239 · 893 silu do 0.213 | 51 | 0.00198 | 1.19e-06 | -9 982.15 | -9 947.43 | -9 997.15 | **-9 975.58** | -9 997.15 | 10 056.71 / 10 867.76 / 10 003.49 | 6987 / 5907 / 9426 | 6986 / 5906 / 9424 | 96 |
| 15 | losowa | 42 gelu — · 985 relu do 0.125 · 791 gelu do 0.114 · 111 silu — · 831 relu — · 765 gelu do 0.006 | 55 | 0.000118 | 9.79e-05 | -9 883.24 | -9 948.58 | -9 803.11 | **-9 878.31** | -9 948.58 | 9 555.59 / 10 139.67 / 9 719.59 | 4948 / 6030 / 4413 | 4862 / 5743 / 4412 | 76 |
| 16 | losowa | 582 silu do 0.079 · 498 relu do 0.111 · 577 relu — · 587 gelu do 0.259 · 921 silu do 0.248 · 727 silu — | 86 | 0.000249 | 0.00293 | -9 818.86 | -9 875.06 | -9 815.07 | **-9 836.33** | -9 875.06 | 10 009.08 / 9 812.59 / 9 766.10 | 4670 / 4962 / 4496 | 4660 / 4294 / 4487 | 71 |
| 17 | losowa | 382 gelu — · 780 relu — · 790 gelu do 0.299 | 37 | 0.000179 | 5.03e-06 | -9 810.24 | -9 793.82 | -9 908.47 | **-9 837.51** | -9 908.47 | 10 003.64 / 9 963.60 / 10 273.25 | 4654 / 4377 / 5367 | 4358 / 4226 / 5066 | 72 |
| 18 | losowa | 996 silu do 0.012 | 14 | 0.00136 | 1.61e-06 | -9 942.27 | -9 998.21 | -9 993.58 | **-9 978.02** | -9 998.21 | 9 755.04 / 9 561.30 / 10 790.50 | 5577 / 9725 / 8533 | 5452 / 9601 / 8256 | 97 |
| 19 | losowa | 352 relu — · 478 relu do 0.029 · 669 gelu do 0.221 · 735 silu do 0.219 · 1015 silu — · 955 silu do 0.176 · 173 relu do 0.039 | 4 | 0.000182 | 0.00741 | -9 995.51 | -9 977.00 | -9 976.27 | **-9 982.93** | -9 995.51 | 9 985.02 / 10 490.36 / 10 185.79 | 8701 / 7051 / 6866 | 8200 / 6430 / 6734 | 99 |
| 20 | losowa | 248 silu do 0.275 | 63 | 0.000424 | 1.94e-06 | -9 836.93 | -9 857.08 | -9 914.06 | **-9 869.36** | -9 914.06 | 10 357.39 / 9 935.21 / 10 211.44 | 4725 / 4615 / 5420 | 4686 / 4287 / 5391 | 75 |
| 21 | losowa | 471 silu do 0.112 · 839 relu do 0.234 · 318 relu — | 34 | 0.000706 | 0.000164 | -9 950.63 | -9 959.17 | -9 877.84 | **-9 929.22** | -9 959.17 | 9 842.33 / 9 902.66 / 10 147.22 | 5747 / 6170 / 5060 | 5674 / 5748 / 4966 | 87 |
| 22 | losowa | 175 relu — · 585 gelu — · 470 relu — · 304 relu — · 958 relu do 0.193 · 986 silu — · 556 silu do 0.136 | 47 | 0.00081 | 0.000487 | -9 967.69 | -9 952.74 | -9 940.57 | **-9 953.67** | -9 967.69 | 9 754.78 / 10 028.04 / 9 452.68 | 6243 / 5817 / 5419 | 6242 / 5812 / 5418 | 91 |
| 23 | losowa | 204 gelu — · 26 silu — · 1017 gelu do 0.191 | 77 | 0.000131 | 0.000212 | -9 937.49 | -9 865.85 | -9 907.22 | **-9 903.52** | -9 937.49 | 9 244.62 / 10 003.36 / 9 899.29 | 5521 / 4863 / 5198 | 5255 / 4520 / 4922 | 81 |
| 24 | losowa | 198 silu do 0.189 · 323 silu — · 495 relu do 0.214 · 56 silu — · 548 silu do 0.137 · 59 silu do 0.231 | 111 | 0.00128 | 1.48e-05 | -9 933.25 | -9 631.46 | -9 739.90 | **-9 768.20** | -9 933.25 | 10 024.83 / 9 909.12 / 9 706.81 | 5401 / 3969 / 3983 | 5400 / 3968 / 3982 | 66 |
| 25 | TPE | 457 silu — · 166 silu — · 66 gelu — · 243 silu do 0.115 · 569 relu do 0.035 · 49 relu — · 972 gelu — | 38 | 0.00126 | 5.8e-05 | -9 944.10 | -9 977.04 | -9 983.14 | **-9 968.10** | -9 983.14 | 9 877.52 / 10 375.67 / 10 127.32 | 5753 / 6936 / 6993 | 5752 / 6935 / 6992 | 95 |
| 26 | TPE | 593 silu — · 90 silu do 0.170 · 196 gelu — · 975 relu do 0.121 · 28 gelu do 0.079 · 373 relu — · 115 silu — | 100 | 0.00106 | 3.05e-05 | -9 903.64 | -9 873.88 | -9 956.60 | **-9 911.37** | -9 956.60 | 9 401.08 / 9 422.79 / 10 037.89 | 4843 / 4657 / 6079 | 4842 / 4656 / 6078 | 83 |
| 27 | TPE | 17 relu — · 268 silu — · 674 gelu — · 516 silu — · 16 relu do 0.136 · 275 relu — | 78 | 0.000271 | 0.000136 | -9 940.10 | -9 982.88 | -9 963.66 | **-9 962.21** | -9 982.88 | 9 776.50 / 10 015.27 / 9 908.80 | 5824 / 6957 / 6317 | 5823 / 6710 / 6191 | 92 |
| 28 | TPE | 69 relu — · 616 silu do 0.298 · 331 gelu — · 194 silu do 0.006 · 628 gelu do 0.001 | 83 | 0.000273 | 0.000775 | -9 915.17 | -9 911.49 | -9 951.42 | **-9 926.03** | -9 951.42 | 9 475.67 / 10 021.10 / 9 634.03 | 5347 / 5438 / 5946 | 5041 / 5116 / 5584 | 85 |
| 29 | TPE | 532 silu — · 134 silu — · 923 relu — · 451 relu — · 256 relu do 0.145 · 274 silu — | 55 | 0.00225 | 1.52e-06 | -9 934.66 | -9 961.80 | -9 878.89 | **-9 925.12** | -9 961.80 | 9 908.77 / 10 174.86 / 10 131.67 | 5653 / 6079 / 4877 | 5652 / 6078 / 4876 | 84 |
| 30 | TPE | 641 silu — · 1018 silu — · 686 gelu — · 178 silu do 0.118 · 708 gelu do 0.076 · 473 relu — · 1004 gelu — | 1 | 0.00267 | 1.05e-05 | -9 998.67 | -9 661.03 | -9 999.23 | **-9 886.31** | -9 999.23 | 9 946.46 / 11 671.09 / 10 172.31 | 10339 / 3927 / 11172 | 10338 / 3926 / 11171 | 78 |
| 31 | TPE | 45 silu do 0.279 · 299 silu — · 121 relu do 0.187 · 27 silu — · 452 silu do 0.141 · 56 silu do 0.082 | 107 | 0.00156 | 2.11e-05 | -9 494.13 | -9 580.51 | -9 400.34 | **-9 491.66** | -9 580.51 | 9 519.74 / 10 190.57 / 9 709.30 | 3175 / 3523 / 3201 | 3174 / 3522 / 3200 | 55 |
| 32 | TPE | 25 silu do 0.294 · 285 silu — · 135 relu do 0.157 · 37 silu — · 375 relu do 0.177 · 21 silu — | 95 | 0.00212 | 5.64e-05 | -9 139.64 | -9 372.96 | -8 882.38 | **-9 131.66** | -9 372.96 | 9 941.89 / 9 368.50 / 8 924.68 | 2995 / 2943 / 2347 | 2994 / 2942 / 2346 | 52 |
| 33 | TPE | 20 silu do 0.299 · 332 silu — · 124 relu do 0.133 · 18 silu — · 334 relu do 0.097 · 142 silu — | 99 | 0.00207 | 3.93e-06 | -9 507.43 | -9 167.59 | -9 509.24 | **-9 394.75** | -9 509.24 | 9 519.65 / 8 790.95 / 9 708.92 | 3371 / 2721 / 3355 | 3370 / 2720 / 3354 | 53 |
| 34 | TPE | 191 silu do 0.298 · 319 silu — · 131 relu do 0.151 · 16 silu — · 371 relu do 0.109 | 86 | 0.00205 | 2.17e-05 | -9 902.36 | 1 933.57 | -9 810.98 | **-5 926.59** | -9 902.36 | 9 915.51 / 4.50 / 9 609.68 | 5181 / 1 / 4331 | 5180 / 0 / 4330 | 46 |
| 35 | TPE | 25 silu do 0.300 · 356 silu — · 257 relu do 0.130 · 121 silu — · 215 relu do 0.096 · 515 silu — · 597 gelu do 0.296 | 108 | 0.00252 | 1.85e-06 | -9 338.00 | -9 996.49 | -9 575.81 | **-9 636.77** | -9 996.49 | 10 678.94 / 9 869.83 / 9 370.12 | 3225 / 8766 / 3659 | 3224 / 8765 / 3658 | 57 |
| 36 | TPE | 87 silu do 0.246 · 202 silu — · 138 relu do 0.153 · 19 silu — · 375 relu do 0.094 · 186 silu — | 91 | 0.00109 | 6.18e-06 | -9 520.76 | -9 350.33 | -9 578.48 | **-9 483.19** | -9 578.48 | 9 331.74 / 9 215.45 / 9 977.78 | 3373 / 2995 / 3444 | 3372 / 2994 / 3440 | 54 |
| 37 | TPE | 179 silu do 0.246 · 354 silu do 0.000 · 359 relu do 0.084 · 995 gelu — · 148 relu do 0.113 | 96 | 0.00158 | 6.97e-05 | -9 890.81 | -9 681.21 | -9 683.69 | **-9 751.90** | -9 890.81 | 9 708.23 / 9 739.91 / 10 077.88 | 4928 / 3745 / 3967 | 4927 / 3744 / 3966 | 64 |
| 38 | TPE | 219 silu do 0.298 · 255 silu — · 164 relu do 0.160 · 706 silu — · 376 relu — · 687 silu — | 75 | 0.00185 | 1.37e-05 | -9 926.69 | -9 762.45 | -9 519.69 | **-9 736.28** | -9 926.69 | 9 644.41 / 9 884.49 / 9 153.96 | 5417 / 4233 / 3327 | 5416 / 4232 / 3326 | 61 |
| 39 | TPE | 77 silu do 0.231 · 96 silu do 0.173 · 23 relu do 0.052 · 856 silu — · 134 relu do 0.294 | 98 | 0.000725 | 1.44e-06 | -9 692.89 | -9 812.05 | -9 585.67 | **-9 696.87** | -9 812.05 | 9 809.83 / 10 114.44 / 9 596.08 | 3889 / 4565 / 3521 | 3888 / 4564 / 3520 | 60 |
| 40 | TPE | 66 silu do 0.256 · 196 silu — · 276 relu do 0.146 · 172 silu — · 293 relu do 0.168 | 84 | 0.00158 | 9.1e-06 | -9 917.83 | -9 557.45 | -9 935.09 | **-9 803.46** | -9 935.09 | 9 764.22 / 9 600.16 / 10 481.49 | 5245 / 3365 / 5595 | 5244 / 3364 / 5594 | 69 |
| 41 | TPE | 45 silu do 0.225 · 208 silu — · 98 relu do 0.161 · 19 silu — · 432 relu do 0.107 · 167 silu — | 64 | 0.00225 | 8.35e-06 | -9 720.65 | -9 595.23 | -9 894.16 | **-9 736.68** | -9 894.16 | 9 414.43 / 9 325.60 / 10 286.49 | 3933 / 3469 / 5079 | 3932 / 3468 / 5078 | 62 |
| 42 | TPE | 30 silu do 0.266 · 293 silu — · 206 relu do 0.117 · 135 silu — · 375 relu do 0.069 · 158 silu — | 93 | 0.00137 | 3.09e-06 | -9 826.68 | -9 477.49 | -9 782.96 | **-9 695.71** | -9 826.68 | 9 914.37 / 9 425.88 / 10 161.59 | 4499 / 3177 / 4295 | 4498 / 3176 / 4294 | 59 |
| 43 | TPE | 52 silu do 0.297 · 363 silu — · 159 relu do 0.182 · 16 silu — · 197 relu do 0.111 | 97 | 0.00246 | 6.27e-05 | -9 197.52 | 1 933.57 | 1 933.57 | **-1 776.79** | -9 197.52 | 10 633.20 / 4.50 / 4.50 | 2880 / 1 / 1 | 2879 / 0 / 0 | 37 |
| 44 | TPE | 69 silu do 0.298 · 373 silu — · 63 silu do 0.194 · 106 silu — · 192 relu do 0.121 · 830 gelu — · 585 relu do 0.295 | 117 | 0.00199 | 6.76e-06 | -9 954.55 | -4 750.19 | -8 136.39 | **-7 613.71** | -9 954.55 | 9 770.30 / 7 193.11 / 8 360.23 | 5917 / 935 / 1895 | 5916 / 934 / 1894 | 50 |
| 45 | TPE | 105 silu — · 392 silu — · 58 silu do 0.188 · 97 silu — · 144 relu do 0.119 · 849 gelu — · 650 relu do 0.285 | 102 | 0.00268 | 6.73e-06 | -8 641.42 | 1 933.57 | -9 949.68 | **-5 552.51** | -9 949.68 | 8 527.87 / 4.50 / 10 065.78 | 2062 / 1 / 5936 | 2061 / 0 / 5935 | 44 |
| 46 | TPE | 94 silu do 0.209 · 522 gelu — · 20 silu do 0.232 · 98 silu — · 133 relu do 0.125 | 100 | 0.00261 | 3.26e-05 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 1 |
| 47 | TPE | 105 silu — · 515 gelu — · 33 silu do 0.243 · 295 gelu — · 109 relu do 0.153 · 873 gelu do 0.116 · 775 relu do 0.211 | 117 | 0.00289 | 5.58e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 2 |
| 48 | TPE | 152 silu — · 539 gelu — · 17 silu do 0.240 · 322 gelu — · 86 relu — · 606 gelu do 0.121 | 112 | 0.00224 | 3.38e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 3 |
| 49 | TPE | 132 silu — · 529 gelu — · 17 silu do 0.238 · 294 gelu — · 85 relu — · 588 gelu do 0.121 · 771 relu do 0.201 | 109 | 0.0028 | 3.07e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 4 |
| 50 | TPE | 200 silu — · 546 gelu — · 33 silu do 0.252 · 315 gelu — · 69 relu — · 562 gelu do 0.123 · 818 relu do 0.182 | 115 | 0.00209 | 2.14e-06 | 1 933.57 | 1 933.57 | -8 832.65 | **-1 655.17** | -8 832.65 | 4.50 / 4.50 / 8 877.13 | 1 / 1 / 2379 | 0 / 0 / 2378 | 34 |
| 51 | TPE | 136 silu — · 547 gelu — · 27 silu do 0.247 · 336 gelu — · 60 relu — · 580 gelu do 0.122 · 831 relu do 0.180 | 118 | 0.00212 | 1.6e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 5 |
| 52 | TPE | 129 silu — · 545 gelu — · 21 silu do 0.242 · 351 gelu — · 78 relu — · 606 gelu do 0.121 · 826 relu do 0.181 | 119 | 0.0026 | 1.48e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 6 |
| 53 | TPE | 137 silu — · 666 gelu — · 85 silu do 0.245 · 395 gelu — · 91 relu — · 616 gelu do 0.114 | 117 | 0.00158 | 1.82e-06 | -9 942.75 | -9 935.59 | 1 933.57 | **-5 981.59** | -9 942.75 | 10 353.22 / 10 365.98 / 4.50 | 5587 / 5724 / 1 | 5586 / 5723 / 0 | 47 |
| 54 | TPE | 270 silu — · 530 gelu — · 17 silu do 0.232 · 255 gelu — · 94 relu — · 629 gelu do 0.122 | 116 | 0.00182 | 5.93e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 7 |
| 55 | TPE | 178 silu — · 701 gelu — · 16 silu do 0.261 · 384 gelu — · 51 relu — · 441 gelu do 0.132 | 100 | 0.00248 | 2.51e-06 | 1 933.57 | 1 933.57 | -8 301.37 | **-1 478.08** | -8 301.37 | 4.50 / 4.50 / 8 539.34 | 1 / 1 / 2025 | 0 / 0 / 2024 | 33 |
| 56 | TPE | 89 silu — · 459 gelu — · 89 silu do 0.272 · 366 gelu — · 133 relu — · 610 gelu do 0.076 · 830 relu do 0.178 | 108 | 0.00148 | 1.45e-06 | -9 731.85 | -9 938.32 | -9 906.50 | **-9 858.89** | -9 938.32 | 9 529.14 / 10 330.09 / 10 596.22 | 3967 / 5863 / 5194 | 3966 / 5862 / 5193 | 74 |
| 57 | TPE | 62 silu — · 603 gelu — · 65 silu do 0.231 · 279 gelu — · 100 relu — · 550 gelu do 0.164 · 862 relu do 0.198 | 93 | 0.00273 | 1.9e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 8 |
| 58 | TPE | 194 silu — · 547 gelu — · 183 silu do 0.282 · 463 gelu — · 230 gelu — · 400 gelu do 0.079 · 719 relu do 0.153 | 114 | 0.00287 | 1.09e-05 | -7 151.47 | -8 721.24 | -7 603.40 | **-7 825.37** | -8 721.24 | 9 020.28 / 10 781.41 / 6 011.57 | 1522 / 2507 / 1381 | 1521 / 2506 / 1380 | 51 |
| 59 | TPE | 247 silu — · 440 gelu — · 97 silu do 0.213 · 359 gelu — · 171 silu — · 711 gelu do 0.167 | 120 | 0.00255 | 1.74e-06 | -9 206.83 | 1 933.57 | 1 933.57 | **-1 779.90** | -9 206.83 | 8 982.78 / 4.50 / 4.50 | 2697 / 1 / 1 | 2696 / 0 / 0 | 38 |
| 60 | TPE | 66 silu — · 655 gelu — · 50 silu do 0.242 · 335 gelu — · 60 relu — · 656 gelu do 0.099 | 107 | 0.00223 | 2.02e-06 | 1 933.57 | 1 933.57 | -6 967.99 | **-1 033.62** | -6 967.99 | 4.50 / 4.50 / 7 440.14 | 1 / 1 / 1294 | 0 / 0 / 1293 | 32 |
| 61 | TPE | 148 silu — · 520 gelu — · 17 silu do 0.229 · 298 gelu — · 100 relu — · 784 gelu do 0.140 · 431 relu do 0.238 | 99 | 0.00204 | 4.09e-06 | 1 933.57 | -8 326.17 | -6 576.22 | **-4 322.94** | -8 326.17 | 4.50 / 8 053.69 / 6 259.27 | 1 / 2023 / 1151 | 0 / 2022 / 1150 | 43 |
| 62 | TPE | 297 silu — · 508 gelu — · 20 silu do 0.264 · 251 gelu — · 18 relu — · 618 gelu do 0.133 · 906 relu do 0.115 | 117 | 0.00221 | 1.24e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 9 |
| 63 | TPE | 115 silu — · 568 gelu — · 94 silu do 0.236 · 227 gelu — · 116 relu — · 527 gelu do 0.105 | 109 | 0.00168 | 5.17e-06 | -9 979.48 | -9 699.62 | -9 880.79 | **-9 853.30** | -9 979.48 | 9 772.27 / 9 564.40 / 9 996.84 | 6560 / 3787 / 5005 | 6559 / 3786 / 5004 | 73 |
| 64 | TPE | 250 silu — · 737 gelu — · 54 silu do 0.208 · 420 gelu — · 67 relu — · 747 gelu do 0.149 | 102 | 0.00253 | 7.21e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 10 |
| 65 | TPE | 16 silu — · 623 gelu — · 220 silu do 0.251 · 256 gelu — · 164 relu — · 907 gelu do 0.107 · 750 relu do 0.226 | 108 | 0.00233 | 5.93e-06 | -9 997.46 | -9 996.69 | -9 942.28 | **-9 978.81** | -9 997.46 | 10 291.57 / 9 379.79 / 10 020.05 | 9392 / 8833 / 5693 | 9391 / 8832 / 5692 | 98 |
| 66 | TPE | 90 silu — · 481 gelu — · 106 silu do 0.292 · 202 gelu — · 54 silu — · 665 gelu do 0.071 | 118 | 0.00269 | 3.77e-06 | 1 933.57 | -9 687.04 | 1 933.57 | **-1 939.97** | -9 687.04 | 4.50 / 9 391.40 / 4.50 | 1 / 3763 / 1 | 0 / 3762 / 0 | 39 |
| 67 | TPE | 112 silu — · 525 gelu — · 166 silu do 0.223 · 503 gelu do 0.287 · 251 gelu — · 595 gelu do 0.123 · 920 relu do 0.092 | 106 | 0.00295 | 1.7e-06 | -9 758.14 | 1 933.57 | -3 602.46 | **-3 809.01** | -9 758.14 | 9 202.71 / 4.50 / 1 970.54 | 3971 / 1 / 315 | 3970 / 0 / 314 | 42 |
| 68 | TPE | 216 silu — · 581 gelu — · 57 silu do 0.271 · 337 gelu — · 17 relu — · 504 gelu do 0.188 · 708 relu do 0.194 | 119 | 0.00176 | 5.7e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 11 |
| 69 | TPE | 280 silu — · 427 gelu — · 16 silu do 0.211 · 278 relu — · 99 relu — · 450 gelu do 0.042 · 451 relu do 0.238 | 115 | 0.00168 | 3.17e-06 | -9 801.19 | 1 933.57 | 1 933.57 | **-1 978.02** | -9 801.19 | 9 588.40 / 4.50 / 4.50 | 4173 / 1 / 1 | 4172 / 0 / 0 | 41 |
| 70 | TPE | 28 silu — · 646 gelu — · 77 silu do 0.239 · 436 gelu — · 178 relu — · 804 gelu do 0.152 · 801 relu do 0.158 | 119 | 0.00252 | 3.68e-06 | 1 883.90 | 1 933.57 | 1 933.57 | **1 917.01** | 1 883.90 | 75.64 / 4.50 / 4.50 | 7 / 1 / 1 | 6 / 0 / 0 | 29 |
| 71 | TPE | 141 silu — · 598 gelu — · 50 silu do 0.226 · 287 gelu — · 102 relu — · 551 gelu do 0.203 | 111 | 0.00265 | 1.59e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 12 |
| 72 | TPE | 95 silu — · 553 gelu — · 81 silu do 0.231 · 216 gelu — · 87 relu — · 573 gelu do 0.156 · 880 relu do 0.202 | 107 | 0.00199 | 7.46e-06 | 1 933.57 | -9 106.25 | -9 505.03 | **-5 559.24** | -9 505.03 | 4.50 / 12 064.70 / 9 414.78 | 1 / 2947 / 3347 | 0 / 2946 / 3346 | 45 |
| 73 | TPE | 195 silu — · 489 gelu — · 129 silu do 0.253 · 161 gelu — · 130 relu — · 638 gelu do 0.096 | 113 | 0.0028 | 4.39e-06 | -9 995.61 | -9 874.35 | 1 881.79 | **-5 996.05** | -9 995.61 | 10 335.79 / 10 098.85 / 73.57 | 8899 / 5033 / 7 | 8898 / 5032 / 6 | 49 |
| 74 | TPE | 125 silu — · 615 gelu — · 64 silu do 0.207 · 273 gelu do 0.058 · 41 relu — · 490 relu do 0.127 | 106 | 0.00296 | 4.96e-06 | 1 933.57 | -8 853.28 | 1 933.57 | **-1 662.05** | -8 853.28 | 4.50 / 8 062.53 / 4.50 | 1 / 2287 / 1 | 0 / 2286 / 0 | 35 |
| 75 | TPE | 46 silu — · 523 gelu — · 44 silu do 0.264 · 334 gelu — · 217 relu — · 707 gelu do 0.142 · 850 relu do 0.208 | 95 | 0.00242 | 1.77e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 13 |
| 76 | TPE | 26 silu — · 454 gelu — · 139 silu do 0.240 · 591 gelu — · 157 silu — · 903 gelu do 0.277 · 937 relu do 0.256 | 99 | 0.00297 | 4.73e-06 | 1 933.57 | 1 933.57 | -1 913.26 | **651.29** | -1 913.26 | 4.50 / 4.50 / 4 546.35 | 1 / 1 / 463 | 0 / 0 / 462 | 30 |
| 77 | TPE | 199 silu — · 710 gelu do 0.066 · 112 silu do 0.220 · 239 relu — · 83 gelu — · 383 gelu do 0.112 | 113 | 0.00216 | 2.65e-06 | -9 649.57 | -9 855.04 | -9 481.64 | **-9 662.08** | -9 855.04 | 8 781.03 / 9 965.03 / 8 389.70 | 3493 / 4599 / 3093 | 3492 / 4598 / 3092 | 58 |
| 78 | TPE | 110 silu — · 594 gelu — · 158 silu do 0.278 · 365 gelu — · 286 relu — · 564 relu do 0.054 | 117 | 0.00226 | 1.41e-05 | -9 851.53 | -9 913.28 | -9 954.71 | **-9 906.51** | -9 954.71 | 9 848.14 / 10 365.76 / 9 877.63 | 4709 / 5463 / 5824 | 4708 / 5462 / 5823 | 82 |
| 79 | TPE | 35 silu — · 417 relu — · 40 silu do 0.251 · 470 gelu — · 105 relu — · 673 gelu do 0.168 · 783 relu do 0.173 | 114 | 0.00291 | 6.98e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 14 |
| 80 | TPE | 166 silu — · 478 gelu — · 78 silu — · 315 gelu do 0.174 · 129 relu — · 1018 gelu do 0.094 · 669 relu do 0.201 | 92 | 0.00286 | 1.68e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 15 |
| 81 | TPE | 209 silu — · 509 gelu — · 16 silu do 0.263 · 253 gelu — · 16 relu — · 635 gelu do 0.134 · 895 relu do 0.124 | 104 | 0.00186 | 1.46e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 16 |
| 82 | TPE | 231 silu — · 550 gelu — · 38 silu do 0.200 · 75 gelu — · 44 relu — · 586 gelu do 0.117 · 876 relu do 0.080 | 119 | 0.00277 | 2.17e-06 | 1 933.57 | -8 943.76 | 1 933.57 | **-1 692.21** | -8 943.76 | 4.50 / 9 065.17 / 4.50 | 1 / 2443 / 1 | 0 / 2442 / 0 | 36 |
| 83 | TPE | 231 silu — · 631 gelu — · 105 silu do 0.233 · 405 gelu — · 66 relu — · 527 gelu do 0.131 · 791 silu — | 100 | 0.00251 | 2.47e-06 | 1 933.57 | 1 053.05 | -1 942.57 | **348.02** | -1 942.57 | 4.50 / 911.21 / 4.50 | 1 / 87 / 1 | 0 / 86 / 0 | 31 |
| 84 | TPE | 89 silu — · 505 gelu — · 38 silu do 0.221 · 160 gelu — · 187 relu — · 616 gelu do 0.119 · 960 relu do 0.118 | 120 | 0.00291 | 1.58e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 17 |
| 85 | TPE | 291 silu — · 570 gelu — · 17 silu do 0.246 · 268 gelu — · 760 relu — · 739 gelu do 0.157 · 863 relu do 0.170 | 114 | 0.00224 | 2.48e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 18 |
| 86 | TPE | 152 silu — · 673 gelu — · 73 silu do 0.266 · 299 relu — · 18 relu do 0.218 · 463 gelu do 0.138 · 751 relu do 0.261 | 120 | 0.00236 | 1.14e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 19 |
| 87 | TPE | 125 silu — · 534 gelu do 0.196 · 109 silu do 0.013 · 195 gelu — · 120 relu — · 536 relu do 0.184 · 669 silu do 0.216 | 120 | 0.00257 | 4.87e-06 | -9 776.13 | 1 933.57 | 1 933.57 | **-1 969.66** | -9 776.13 | 10 258.78 / 4.50 / 4.50 | 4289 / 1 / 1 | 4288 / 0 / 0 | 40 |
| 88 | TPE | 17 silu — · 604 relu — · 73 silu do 0.176 · 348 gelu — · 75 relu do 0.248 · 342 gelu do 0.086 · 1023 relu do 0.149 | 118 | 0.00268 | 1.34e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 20 |
| 89 | TPE | 181 silu — · 468 gelu — · 146 silu do 0.254 · 137 gelu — · 146 relu — · 414 gelu do 0.109 · 930 gelu — | 111 | 0.00167 | 3.06e-06 | -9 922.26 | -9 908.96 | -9 964.03 | **-9 931.75** | -9 964.03 | 9 994.56 / 10 170.74 / 10 511.84 | 5421 / 5184 / 6501 | 5420 / 5183 / 6500 | 89 |
| 90 | TPE | 93 silu — · 501 gelu — · 189 silu — · 235 gelu — · 41 relu — · 688 gelu do 0.128 · 837 relu do 0.008 | 114 | 0.00295 | 3.28e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 21 |
| 91 | TPE | 228 silu — · 743 gelu — · 50 silu do 0.202 · 425 gelu — · 69 relu — · 737 gelu do 0.147 · 764 silu — | 120 | 0.00259 | 6.36e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 22 |
| 92 | TPE | 302 silu — · 568 gelu — · 41 silu do 0.216 · 382 gelu — · 78 relu — · 759 gelu do 0.159 · 706 gelu do 0.193 | 120 | 0.00243 | 1.07e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 23 |
| 93 | TPE | 143 silu — · 400 gelu — · 63 silu do 0.233 · 314 gelu — · 113 relu — · 633 gelu do 0.140 | 106 | 0.00209 | 2.07e-06 | -9 624.11 | -9 883.13 | -9 318.51 | **-9 608.58** | -9 883.13 | 8 567.21 / 11 086.33 / 8 894.05 | 3457 / 5221 / 3013 | 3456 / 5220 / 3012 | 56 |
| 94 | TPE | 169 silu — · 839 gelu — · 116 silu do 0.245 · 399 gelu — · 41 relu do 0.159 · 584 gelu do 0.117 · 918 relu do 0.233 | 110 | 0.00268 | 2.7e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 24 |
| 95 | TPE | 245 silu — · 824 gelu — · 89 silu do 0.229 · 548 gelu — · 158 gelu — · 644 gelu do 0.173 · 972 relu do 0.217 | 110 | 0.00231 | 4.57e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 25 |
| 96 | TPE | 149 silu — · 896 gelu — · 16 gelu do 0.256 · 368 gelu — · 194 silu — · 908 gelu do 0.100 · 809 relu — | 120 | 0.0019 | 3.81e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 26 |
| 97 | TPE | 118 silu — · 766 gelu — · 37 silu do 0.290 · 285 gelu — · 59 relu do 0.050 · 869 gelu do 0.148 · 628 gelu do 0.072 | 103 | 0.00229 | 1.82e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 27 |
| 98 | TPE | 245 silu — · 922 gelu — · 63 silu do 0.217 · 423 gelu do 0.183 · 90 relu — · 490 gelu do 0.206 · 202 relu do 0.137 | 111 | 0.00254 | 1.11e-06 | 1 933.57 | 1 933.57 | 1 933.57 | **1 933.57** | 1 933.57 | 4.50 / 4.50 / 4.50 | 1 / 1 / 1 | 0 / 0 / 0 | 28 |
| 99 | TPE | 54 silu — · 447 gelu do 0.299 · 88 silu do 0.272 · 492 relu — · 144 relu — · 607 gelu do 0.126 · 718 silu do 0.187 | 120 | 0.00176 | 2.3e-06 | -9 981.88 | -9 868.04 | -9 787.75 | **-9 879.22** | -9 981.88 | 10 631.96 / 9 711.04 / 9 560.78 | 7149 / 4765 / 4353 | 7148 / 4764 / 4352 | 77 |

## 3. Zwycięzca (próba 46), próba 82 z v3 i FLAT na tych samych seedach

Udział czasu to udział minut okresu w pozycji po wykonaniu (pozycja po open minuty). Δ to PnL zwycięzcy minus PnL próby 82 na tym samym seedzie.

| model | seed | PnL USDC | opłaty | funding | transakcje | otwarcia | odwrócenia | czas FLAT / LONG / SHORT | Δ vs t82 |
|---|---|---|---|---|---|---|---|---|---|
| próba 46 | 37 | 1 933.57 | 4.50 | -278.09 | 1 | 1 | 0 | 0.000 / 1.000 / 0.000 | +11883.94 |
| próba 46 | 38 | 1 933.57 | 4.50 | -278.09 | 1 | 1 | 0 | 0.000 / 1.000 / 0.000 | +11874.23 |
| próba 46 | 39 | 1 933.57 | 4.50 | -278.09 | 1 | 1 | 0 | 0.000 / 1.000 / 0.000 | +11898.02 |
| próba 46 | **średnia** | **1 933.57** | 4.50 | | 1 | | 0 | 0.000 / 1.000 / 0.000 | |
| próba 82 (v3) | 37 | -9 950.37 | 9 981.67 | -0.82 | 5743 | 5743 | 5742 | 0.000 / 0.436 / 0.564 | — |
| próba 82 (v3) | 38 | -9 940.66 | 9 711.28 | 1.31 | 5421 | 5421 | 5420 | 0.000 / 0.448 / 0.552 | — |
| próba 82 (v3) | 39 | -9 964.45 | 10 482.58 | -1.05 | 6339 | 6339 | 6338 | 0.000 / 0.460 / 0.540 | — |
| próba 82 (v3) | **średnia** | **-9 951.83** | 10 058.51 | | 5834 | | 5833 | 0.000 / 0.448 / 0.552 | |
| FLAT | — | 0.00 | 0.00 | 0.00 | 0 | 0 | 0 | 1.000 / 0.000 / 0.000 | |

Zwycięzca ma wyższy PnL niż próba 82 na 3/3 seedach; średnia różnica +11885.40 USDC. Względem FLAT: 3/3 seedów zwycięzcy powyżej FLAT.

## 4. Dokładna architektura zwycięzcy (próba 46, cfg `19440495ebab07ab`)

Wejście: 100 kolejnych wektorów 354 cech (wiersze t − 99 … t, bieżąca świeca ostatnia), sklejone chronologicznie, standaryzowane skalerem developmentu: 35400 wejść. Parametrów 3403371. AdamW lr 0.0026071825424054777, weight decay 3.258646759651692e-05.

| warstwa | Linear | aktywacja | dropout | p |
|---|---|---|---|---|
| 1 | 35400 → 94 | silu | wł. | 0.20935419279920112 |
| 2 | 94 → 522 | gelu | wył. (brak modułu) | 0.0 |
| 3 | 522 → 20 | silu | wł. | 0.23239692704056464 |
| 4 | 20 → 98 | silu | wył. (brak modułu) | 0.0 |
| 5 | 98 → 133 | relu | wł. | 0.1250910411444049 |
| głowica | 133 → 3 | — (logity FLAT, LONG, SHORT) | — | — |

Parametry Optuny (ledger): `{"n_layers": 5, "width_0": 94, "act_0": "silu", "dropout_0": "on", "dropout_p_0": 0.20935419279920112, "width_1": 522, "act_1": "gelu", "dropout_1": "off", "width_2": 20, "act_2": "silu", "dropout_2": "on", "dropout_p_2": 0.23239692704056464, "width_3": 98, "act_3": "silu", "dropout_3": "off", "width_4": 133, "act_4": "relu", "dropout_4": "on", "dropout_p_4": 0.1250910411444049, "history": 100, "lr": 0.0026071825424054777, "weight_decay": 3.258646759651692e-05}`

## 5. Ścieżki

- Run: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4`. Plan zamrożony przed kontrolą i pierwszą próbą: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\plan.json`.
- **Baza Optuny:** `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\optuna.db` (study `rl_mlp_oracle_v4`). Ledger 100 prób: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\ledger.json`. Zwycięzca: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\winner.json`. FLAT: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\flat.json`. Próba 82: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\reference_t82.json` (modele w `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\reference_t82`).
- **Skaler** (wspólny): `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\scalers\development.json`.
- Każdy seed: `runs\<cfg_id>\s<seed>\` z `result.json`, `ckpt.pt` (wagi), `prediction.parquet` (surowe logity float32, prawdopodobieństwa i strona na wszystkich wierszach decyzji okresu), `trades.parquet`, `equity_hourly.parquet`, `grad_norms.parquet`.
- **Zwycięzca, trzy seedy:**
  - seed 37: checkpoint `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\runs\19440495ebab07ab\s37\ckpt.pt` (sha256 `2838bf5dee2e5925…`), predykcje `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\runs\19440495ebab07ab\s37\prediction.parquet` (sha256 `1b503fabd4485b39…`), skaler `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\scalers\development.json`
  - seed 38: checkpoint `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\runs\19440495ebab07ab\s38\ckpt.pt` (sha256 `73a9e24a675cc3c6…`), predykcje `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\runs\19440495ebab07ab\s38\prediction.parquet` (sha256 `738f7fa05805df68…`), skaler `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\scalers\development.json`
  - seed 39: checkpoint `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\runs\19440495ebab07ab\s39\ckpt.pt` (sha256 `73197c1fbdcc8ced…`), predykcje `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\runs\19440495ebab07ab\s39\prediction.parquet` (sha256 `e8db8db9d63eabd2…`), skaler `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4\scalers\development.json`
- Tabela: `reports\rl_mlp_oracle_v4\trials.csv`.
