# Nowe HPO MLP na targetach t68 (rl_mlp_oracle_v3)

Polecenie użytkownika z 2026-11-28. Gałąź `study/mlp-oracle-v3`, worktree `TrilevelOptTrader-mlp3`, start z `study/mlp-oracle-v2` (`4362c88`), bez push i merge. Config `configs/rl_mlp_oracle_v3.json` oddziela ustalenia użytkownika od szczegółów technicznych zapisanych przed pierwszą próbą. Kod `src/trilevel_v1/rl/mlp_oracle3.py`, raport `mlp_oracle3_report.py`, launcher `scripts/run_rl_mlp_oracle3.ps1`, testy `tests/test_rl_mlp_oracle3.py`.

**Zastrzeżenie (jak w v1 i v2).** Cechy t221 i t68 wybrano w v4 na wierszach do 2026-06-02, z użyciem etykiet. Etykiety t68 pochodzą ze ścieżki Oracle'a na całym developmencie i mogą zależeć od cen do 2026-08-01. Maj–lipiec nie są więc niezależną walidacją. Holdout był oglądany we wcześniejszych study; jego wynik jest testem zamrożonego modelu, nie ślepym ani niezależnym testem.

## Wyniki w skrócie

- **100 prób** (0–24 losowe, 25–99 TPE), seed treningowy 37. Najlepsza próba to **82** (tpe): średni wynik 50/50 0.7843. Stały rozkład ma średnio 0.8375, a osobny MLP t68 z v2 0.8111.
- Średnio stały rozkład pokonało **28/100** prób, a we wszystkich trzech miesiącach **10/100**. Średnio osobny MLP t68 z v2 pokonało 9/100 prób.
- **Zwycięzca po seedach 37/38/39: próba 82** (tpe): 6 × 33, relu/gelu/relu/gelu/silu/relu, historia 4 min, dropout 0.2788, lr 0.00216, weight decay 0.00302. Średnia z 9 komórek wynosi 0.7939. Średnia przewaga nad stałym rozkładem po 9 komórkach to +0.0436, a nad MLP v2 +0.0172.
- **Holdout [2026-08-01, 2026-11-03)**, zamrożony model: PnL po kosztach -9 950.37 USDC na rachunku 10 000 USDC. Opłaty 9 981.67 USDC, funding -0.82 USDC, 5743 transakcji. J nie liczono, bo nie ma ścieżki Oracle'a po 2026-08-01.

## 1. Dane, kontrola i receptura

- **Kontrola przed study** (poza budżetem, poza bazą Optuny i ledgerem): kod v3 ponownie wytrenował osobny MLP t68 z v2 (architektura triala 39, receptura v2, seed 37) na maju, czerwcu i lipcu. Wyniki 50/50, obie składowe, wagi, pliki skalerów, wynik stałego rozkładu i replay były identyczne bitowo w 3/3 miesiącach (`ok = True`).
- **Wiersze.** Kwalifikuje się 671831 wierszy developmentu, czyli każdy wiersz z wsparciem etykiety i etykietą t + 1 w developmencie. Pochodzenie świecy nie wyklucza żadnego wiersza. Komórek NaN w wierszach kwalifikujących się jest 5574; uzupełnia je mediana ze skalera bloku, jak w v2. Target to pełne q t68 (sha256 treści `594fa8f81e314c79…`, równe v2), cechy features2 (sha256 `1147e674ac7dd3ba…`).
- **Receptura v2:** batch 256, liniowa rozgrzewka przez ceil(5% kroków epoki) do lr próby, potem lr stałe, przycinanie normy gradientu przy 12.91759328 (z `selection.json` v2), 1 epoka, AdamW (0.9, 0.999, 1e-8). CUDA float32, TF32 i AMP wyłączone, algorytmy deterministyczne. Okna składane z tabeli cech per batch. Mikrobatche nie były potrzebne; maks. zajętość VRAM w study: 4.19 GB.
- **Sampler:** jak w v1, dla próby k `TPESampler(n_startup_trials=25, seed=37 + k)` z pozostałymi ustawieniami domyślnymi Optuny 5.0.0. Próby 0–24 pochodzą z jego losowego startu, 25–99 z TPE.

| blok | trening | walidacja | trening wokół / poza | walidacja wokół / poza | stały rozkład FLAT / LONG / SHORT |
|---|---|---|---|---|---|
| 2026-05 | 539351 | 44640 | 1870 / 537481 | 99 / 44541 | 0.0296 / 0.5091 / 0.4612 |
| 2026-06 | 583991 | 43200 | 1969 / 582022 | 242 / 42958 | 0.0305 / 0.5018 / 0.4677 |
| 2026-07 | 627191 | 44640 | 2211 / 624980 | 143 / 44497 | 0.0319 / 0.4986 / 0.4696 |

Odniesienia per miesiąc. Wynik 50/50 i składowe liczono na tych samych minutach. PnL to replay argmax na rachunku 10 000 USDC po kosztach.

| miesiąc | odniesienie | 50/50 | CE wokół | CE poza | PnL USDC | opłaty | transakcje | J |
|---|---|---|---|---|---|---|---|---|
| 2026-05 | stały rozkład | 0.8685 | 0.9926 | 0.7445 | -381.92 | 4.50 | 1 | 0.8333 |
| 2026-05 | osobny MLP t68 v2 | 0.8022 | 1.0054 | 0.5991 | -4 999.85 | 5 099.29 | 762 | 0.7611 |
| 2026-06 | stały rozkład | 0.8442 | 0.9325 | 0.7559 | -2 088.96 | 4.50 | 1 | 0.8333 |
| 2026-06 | osobny MLP t68 v2 | 0.8144 | 1.0117 | 0.6171 | -6 821.48 | 6 230.79 | 1123 | 0.7496 |
| 2026-07 | stały rozkład | 0.7998 | 0.8427 | 0.7568 | 618.74 | 4.50 | 1 | 0.8333 |
| 2026-07 | osobny MLP t68 v2 | 0.8167 | 0.9253 | 0.7081 | -4 840.56 | 5 524.06 | 815 | 0.7737 |

## 2. Sto prób HPO (seed 37)

Wynik to CE 50/50 na surowych predykcjach (mniej = lepiej). Δ to wynik stałego rozkładu minus wynik próby; wartość dodatnia oznacza, że MLP jest lepszy. Pełna tabela ze składowymi, PnL, opłatami, transakcjami i J każdego miesiąca: `reports/rl_mlp_oracle_v3/trials.csv`.

| próba | źródło | warstwy × szer. | aktywacje | dropout | hist. | lr | wd | maj | cz. | lip. | średnia | Δ maj / cz. / lip. | miejsce |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | losowa | 7 × 484 | silu/silu/silu/silu/relu/silu/gelu | 0.109 | 97 | 0.00271 | 2.15e-05 | 0.8363 | 0.8426 | 0.8037 | **0.8275** | +0.0323 / +0.0016 / -0.0040 | 20 |
| 1 | losowa | 3 × 883 | relu/relu/silu | 0.132 | 58 | 0.00192 | 0.000131 | 1.1604 | 1.1159 | 1.5844 | **1.2869** | -0.2919 / -0.2717 / -0.7847 | 85 |
| 2 | losowa | 4 × 821 | relu/relu/gelu/relu | 0.248 | 114 | 0.000847 | 1.02e-05 | 1.6464 | 1.3766 | 1.8355 | **1.6195** | -0.7779 / -0.5324 / -1.0358 | 94 |
| 3 | losowa | 3 × 71 | relu/silu/silu | 0.180 | 98 | 0.00111 | 1.29e-06 | 1.1850 | 0.9158 | 1.8074 | **1.3027** | -0.3165 / -0.0716 / -1.0077 | 86 |
| 4 | losowa | 2 × 62 | relu/silu | 0.275 | 51 | 0.00031 | 1.36e-05 | 1.0450 | 1.0932 | 1.0143 | **1.0508** | -0.1765 / -0.2490 / -0.2145 | 76 |
| 5 | losowa | 3 × 975 | relu/silu/gelu | 0.291 | 100 | 0.000206 | 5.34e-06 | 1.3942 | 1.3515 | 1.5966 | **1.4474** | -0.5256 / -0.5073 / -0.7969 | 89 |
| 6 | losowa | 1 × 630 | silu | 0.258 | 80 | 0.00063 | 1.31e-06 | 2.4771 | 2.8530 | 2.6886 | **2.6729** | -1.6086 / -2.0088 / -1.8888 | 99 |
| 7 | losowa | 6 × 121 | relu/relu/silu/relu/gelu/relu | 0.191 | 17 | 0.000476 | 0.00313 | 1.1960 | 1.0206 | 1.1140 | **1.1102** | -0.3275 / -0.1764 / -0.3143 | 80 |
| 8 | losowa | 7 × 570 | silu/relu/silu/gelu/silu/relu/relu | 0.144 | 30 | 0.000374 | 0.00189 | 1.7864 | 1.2123 | 1.4690 | **1.4892** | -0.9178 / -0.3681 / -0.6692 | 92 |
| 9 | losowa | 6 × 656 | gelu/relu/relu/silu/relu/relu | 0.011 | 36 | 0.000118 | 3.08e-05 | 2.3377 | 1.2608 | 1.7833 | **1.7939** | -1.4691 / -0.4166 / -0.9836 | 96 |
| 10 | losowa | 1 × 999 | relu | 0.240 | 78 | 0.00041 | 0.000667 | 2.1885 | 2.0107 | 2.0593 | **2.0862** | -1.3199 / -1.1665 / -1.2595 | 97 |
| 11 | losowa | 1 × 915 | silu | 0.097 | 104 | 0.000458 | 0.000156 | 2.5682 | 2.0145 | 2.7323 | **2.4383** | -1.6997 / -1.1703 / -1.9325 | 98 |
| 12 | losowa | 3 × 265 | relu/relu/gelu | 0.150 | 54 | 0.00153 | 0.0024 | 1.4071 | 1.1737 | 1.1617 | **1.2475** | -0.5385 / -0.3295 / -0.3620 | 84 |
| 13 | losowa | 4 × 246 | gelu/relu/relu/silu | 0.273 | 68 | 0.000291 | 0.00357 | 1.1697 | 1.1633 | 1.2502 | **1.1944** | -0.3012 / -0.3191 / -0.4504 | 82 |
| 14 | losowa | 5 × 61 | gelu/relu/relu/gelu/relu | 0.088 | 54 | 0.000123 | 0.00104 | 1.0753 | 0.9560 | 1.1088 | **1.0467** | -0.2068 / -0.1118 / -0.3091 | 74 |
| 15 | losowa | 6 × 42 | gelu/silu/relu/gelu/silu/silu | 0.114 | 12 | 0.000302 | 4.58e-05 | 1.0129 | 0.9435 | 0.8883 | **0.9482** | -0.1443 / -0.0993 / -0.0885 | 64 |
| 16 | losowa | 6 × 582 | silu/gelu/relu/silu/silu/silu | 0.170 | 68 | 0.000595 | 0.000269 | 1.1848 | 1.2142 | 1.9791 | **1.4594** | -0.3163 / -0.3700 / -1.1794 | 90 |
| 17 | losowa | 3 × 382 | gelu/relu/relu | 0.121 | 23 | 0.00136 | 0.000293 | 1.6301 | 0.9821 | 1.4721 | **1.3614** | -0.7616 / -0.1379 / -0.6723 | 87 |
| 18 | losowa | 1 × 996 | silu | 0.086 | 104 | 0.000115 | 2.71e-06 | 1.6831 | 1.5168 | 1.8698 | **1.6899** | -0.8146 / -0.6726 / -1.0700 | 95 |
| 19 | losowa | 7 × 352 | relu/relu/relu/gelu/silu/silu/relu | 0.006 | 40 | 0.000679 | 0.000961 | 1.4238 | 1.4652 | 1.5401 | **1.4764** | -0.5552 / -0.6210 / -0.7403 | 91 |
| 20 | losowa | 1 × 248 | silu | 0.164 | 97 | 0.00227 | 0.000123 | 4.4889 | 5.8621 | 10.5561 | **6.9691** | -3.6204 / -5.0179 / -9.7564 | 100 |
| 21 | losowa | 3 × 471 | silu/silu/gelu | 0.114 | 20 | 0.000644 | 0.00132 | 1.5638 | 1.2285 | 1.4217 | **1.4046** | -0.6952 / -0.3843 / -0.6219 | 88 |
| 22 | losowa | 7 × 175 | relu/silu/gelu/silu/relu/relu/relu | 0.231 | 31 | 0.0024 | 0.00171 | 0.9674 | 0.8751 | 0.8440 | **0.8955** | -0.0988 / -0.0309 / -0.0443 | 56 |
| 23 | losowa | 3 × 204 | gelu/relu/silu | 0.262 | 41 | 0.00292 | 3.36e-06 | 0.9307 | 0.7942 | 1.4387 | **1.0545** | -0.0621 / +0.0500 / -0.6389 | 78 |
| 24 | losowa | 6 × 198 | silu/gelu/gelu/gelu/gelu/silu | 0.214 | 5 | 0.000488 | 2.95e-05 | 1.3571 | 0.8728 | 1.3604 | **1.1968** | -0.4886 / -0.0286 / -0.5606 | 83 |
| 25 | TPE | 6 × 401 | silu/silu/gelu/silu/relu/gelu | 0.139 | 61 | 0.00281 | 2.03e-05 | 1.0041 | 0.8496 | 0.8069 | **0.8868** | -0.1355 / -0.0054 / -0.0072 | 54 |
| 26 | TPE | 7 × 548 | silu/silu/gelu/silu/relu/gelu/gelu | 0.028 | 102 | 0.00237 | 1.22e-05 | 1.3177 | 1.1479 | 1.0844 | **1.1834** | -0.4491 / -0.3037 / -0.2847 | 81 |
| 27 | TPE | 7 × 127 | relu/silu/gelu/silu/relu/gelu/silu | 0.212 | 23 | 0.00195 | 0.000673 | 0.8387 | 0.8467 | 0.9500 | **0.8785** | +0.0298 / -0.0025 / -0.1502 | 51 |
| 28 | TPE | 6 × 486 | silu/silu/gelu/silu/relu/gelu | 0.146 | 48 | 0.00171 | 6.37e-06 | 1.0776 | 1.4059 | 2.3587 | **1.6141** | -0.2090 / -0.5617 / -1.5590 | 93 |
| 29 | TPE | 6 × 398 | silu/silu/silu/silu/relu/gelu | 0.134 | 104 | 0.00213 | 1.61e-06 | 0.9561 | 1.1595 | 0.8145 | **0.9767** | -0.0875 / -0.3153 / -0.0147 | 68 |
| 30 | TPE | 6 × 598 | silu/silu/gelu/silu/relu/gelu | 0.097 | 56 | 0.00225 | 3.43e-05 | 1.0535 | 0.8658 | 0.9781 | **0.9658** | -0.1850 / -0.0216 / -0.1783 | 66 |
| 31 | TPE | 7 × 188 | relu/silu/gelu/silu/relu/gelu/silu | 0.158 | 21 | 0.00194 | 0.00664 | 1.1907 | 0.8591 | 1.0263 | **1.0253** | -0.3221 / -0.0149 / -0.2265 | 73 |
| 32 | TPE | 7 × 184 | relu/silu/gelu/silu/relu/relu/gelu | 0.263 | 27 | 0.00249 | 0.00168 | 0.8267 | 0.9328 | 0.7996 | **0.8530** | +0.0418 / -0.0886 / +0.0002 | 37 |
| 33 | TPE | 7 × 262 | relu/silu/gelu/silu/relu/gelu/gelu | 0.284 | 9 | 0.00152 | 0.000883 | 0.9850 | 0.8537 | 1.3338 | **1.0575** | -0.1165 / -0.0095 / -0.5340 | 79 |
| 34 | TPE | 6 × 340 | relu/gelu/gelu/silu/relu/gelu | 0.297 | 23 | 0.00221 | 0.00386 | 0.8348 | 0.8528 | 0.9441 | **0.8773** | +0.0337 / -0.0086 / -0.1443 | 50 |
| 35 | TPE | 7 × 310 | relu/gelu/gelu/silu/relu/relu/gelu | 0.242 | 10 | 0.00211 | 0.00628 | 0.9695 | 0.8331 | 0.8532 | **0.8853** | -0.1010 / +0.0111 / -0.0534 | 53 |
| 36 | TPE | 6 × 194 | relu/gelu/silu/relu/relu/silu | 0.272 | 23 | 0.00289 | 0.000516 | 0.8233 | 0.8359 | 0.7586 | **0.8060** | +0.0452 / +0.0083 / +0.0411 | 7 |
| 37 | TPE | 5 × 259 | relu/gelu/silu/relu/gelu | 0.298 | 32 | 0.00232 | 0.00955 | 0.8377 | 0.8864 | 1.4247 | **1.0496** | +0.0309 / -0.0422 / -0.6250 | 75 |
| 38 | TPE | 6 × 94 | relu/gelu/silu/relu/relu/silu | 0.288 | 28 | 0.00155 | 0.000381 | 0.8909 | 0.7883 | 0.8888 | **0.8560** | -0.0223 / +0.0559 / -0.0890 | 39 |
| 39 | TPE | 7 × 130 | relu/gelu/silu/relu/relu/silu/gelu | 0.293 | 12 | 0.0018 | 0.00259 | 0.8417 | 0.9058 | 0.8617 | **0.8697** | +0.0269 / -0.0616 / -0.0619 | 46 |
| 40 | TPE | 5 × 149 | relu/gelu/silu/relu/relu | 0.289 | 6 | 0.00232 | 0.000129 | 0.7949 | 0.9246 | 1.0249 | **0.9148** | +0.0736 / -0.0804 / -0.2252 | 60 |
| 41 | TPE | 7 × 139 | relu/gelu/silu/relu/relu/silu/gelu | 0.282 | 1 | 0.00155 | 0.00154 | 0.8940 | 0.7964 | 1.2782 | **0.9895** | -0.0254 / +0.0478 / -0.4784 | 69 |
| 42 | TPE | 7 × 68 | relu/gelu/silu/relu/relu/silu/gelu | 0.273 | 25 | 0.00192 | 0.00562 | 0.8230 | 0.7969 | 0.9600 | **0.8600** | +0.0455 / +0.0473 / -0.1602 | 42 |
| 43 | TPE | 6 × 229 | relu/gelu/silu/relu/relu/silu | 0.290 | 27 | 0.00116 | 0.00844 | 0.9350 | 0.8567 | 1.3670 | **1.0529** | -0.0665 / -0.0125 / -0.5672 | 77 |
| 44 | TPE | 7 × 91 | relu/gelu/silu/relu/relu/silu/gelu | 0.242 | 18 | 0.00128 | 0.00171 | 0.9861 | 0.8471 | 0.9089 | **0.9140** | -0.1176 / -0.0029 / -0.1092 | 59 |
| 45 | TPE | 6 × 146 | relu/gelu/silu/relu/relu/silu | 0.255 | 25 | 0.00194 | 0.00336 | 0.8484 | 0.9026 | 1.0454 | **0.9321** | +0.0202 / -0.0584 / -0.2456 | 62 |
| 46 | TPE | 6 × 194 | relu/gelu/silu/relu/gelu/silu | 0.262 | 41 | 0.00158 | 0.00527 | 0.9503 | 0.8173 | 1.0273 | **0.9316** | -0.0818 / +0.0269 / -0.2276 | 61 |
| 47 | TPE | 7 × 160 | relu/gelu/silu/relu/relu/silu/gelu | 0.291 | 28 | 0.00112 | 0.00128 | 0.9517 | 0.8781 | 1.1724 | **1.0007** | -0.0831 / -0.0339 / -0.3726 | 70 |
| 48 | TPE | 6 × 181 | relu/gelu/silu/relu/gelu/silu | 0.273 | 21 | 0.00261 | 0.000352 | 0.8431 | 0.8929 | 0.9196 | **0.8852** | +0.0254 / -0.0487 / -0.1198 | 52 |
| 49 | TPE | 6 × 185 | relu/gelu/silu/relu/relu/relu | 0.287 | 34 | 0.00283 | 0.00257 | 1.0706 | 0.8336 | 0.8211 | **0.9085** | -0.2020 / +0.0106 / -0.0214 | 57 |
| 50 | TPE | 7 × 59 | relu/gelu/silu/relu/silu/silu/gelu | 0.284 | 26 | 0.00176 | 0.00488 | 0.8381 | 0.8386 | 0.8446 | **0.8404** | +0.0304 / +0.0056 / -0.0448 | 30 |
| 51 | TPE | 7 × 70 | relu/gelu/silu/relu/silu/silu/gelu | 0.282 | 45 | 0.00135 | 0.00215 | 0.8619 | 0.8083 | 0.8347 | **0.8350** | +0.0067 / +0.0359 / -0.0349 | 27 |
| 52 | TPE | 7 × 63 | relu/gelu/silu/relu/silu/silu/gelu | 0.243 | 49 | 0.00244 | 0.00125 | 0.8297 | 0.8457 | 0.8435 | **0.8396** | +0.0388 / -0.0015 / -0.0437 | 29 |
| 53 | TPE | 6 × 16 | relu/gelu/silu/relu/silu/relu | 0.271 | 14 | 0.00193 | 0.00156 | 0.8449 | 0.8356 | 0.7890 | **0.8231** | +0.0237 / +0.0086 / +0.0108 | 17 |
| 54 | TPE | 6 × 37 | relu/gelu/silu/relu/silu/silu | 0.255 | 22 | 0.00123 | 0.00412 | 0.8573 | 0.8164 | 0.8529 | **0.8422** | +0.0113 / +0.0278 / -0.0532 | 31 |
| 55 | TPE | 5 × 153 | relu/gelu/silu/relu/silu | 0.288 | 21 | 0.0019 | 0.00381 | 0.9303 | 0.8161 | 0.8738 | **0.8734** | -0.0617 / +0.0281 / -0.0740 | 48 |
| 56 | TPE | 7 × 19 | relu/gelu/silu/relu/silu/silu/gelu | 0.264 | 8 | 0.00118 | 0.00127 | 0.8948 | 0.8096 | 0.7817 | **0.8287** | -0.0263 / +0.0346 / +0.0181 | 23 |
| 57 | TPE | 7 × 41 | relu/gelu/silu/relu/silu/relu/gelu | 0.283 | 23 | 0.0022 | 0.000728 | 0.8104 | 0.7833 | 0.8181 | **0.8040** | +0.0581 / +0.0609 / -0.0183 | 5 |
| 58 | TPE | 7 × 102 | relu/gelu/silu/gelu/silu/relu/gelu | 0.297 | 10 | 0.00244 | 0.00044 | 0.8339 | 0.7914 | 0.8660 | **0.8304** | +0.0346 / +0.0528 / -0.0663 | 25 |
| 59 | TPE | 7 × 31 | relu/gelu/silu/gelu/silu/relu/silu | 0.299 | 5 | 0.00155 | 0.00285 | 0.9006 | 0.7929 | 0.7888 | **0.8274** | -0.0320 / +0.0513 / +0.0109 | 19 |
| 60 | TPE | 6 × 30 | relu/gelu/silu/gelu/silu/relu | 0.291 | 12 | 0.00194 | 0.000997 | 0.8216 | 0.8209 | 0.8142 | **0.8189** | +0.0469 / +0.0233 / -0.0145 | 13 |
| 61 | TPE | 7 × 31 | relu/gelu/silu/gelu/silu/relu/silu | 0.274 | 16 | 0.00223 | 0.00124 | 0.8344 | 0.8006 | 0.8341 | **0.8230** | +0.0341 / +0.0436 / -0.0343 | 16 |
| 62 | TPE | 6 × 50 | relu/gelu/silu/gelu/silu/relu | 0.287 | 6 | 0.00186 | 0.000511 | 0.8537 | 0.7982 | 0.8896 | **0.8472** | +0.0149 / +0.0460 / -0.0899 | 35 |
| 63 | TPE | 7 × 28 | relu/gelu/silu/gelu/silu/relu/silu | 0.248 | 17 | 0.00195 | 0.000876 | 0.8925 | 0.7871 | 0.8052 | **0.8283** | -0.0239 / +0.0571 / -0.0055 | 22 |
| 64 | TPE | 7 × 51 | relu/relu/relu/gelu/silu/relu/silu | 0.263 | 3 | 0.00276 | 0.00111 | 0.8457 | 0.8003 | 0.8817 | **0.8426** | +0.0228 / +0.0439 / -0.0819 | 32 |
| 65 | TPE | 6 × 28 | relu/gelu/silu/gelu/silu/relu | 0.291 | 12 | 0.00241 | 0.00201 | 0.8352 | 0.8147 | 0.7855 | **0.8118** | +0.0334 / +0.0295 / +0.0143 | 10 |
| 66 | TPE | 6 × 39 | relu/gelu/silu/gelu/silu/relu | 0.272 | 22 | 0.00209 | 0.00139 | 0.8420 | 0.7887 | 0.7820 | **0.8042** | +0.0266 / +0.0555 / +0.0177 | 6 |
| 67 | TPE | 6 × 68 | relu/gelu/silu/gelu/silu/relu | 0.282 | 10 | 0.00295 | 0.00116 | 0.8792 | 0.8654 | 0.8268 | **0.8571** | -0.0107 / -0.0212 / -0.0270 | 40 |
| 68 | TPE | 6 × 20 | relu/gelu/silu/gelu/silu/relu | 0.276 | 17 | 0.00171 | 0.00388 | 0.8844 | 0.8253 | 0.7921 | **0.8339** | -0.0158 / +0.0189 / +0.0076 | 26 |
| 69 | TPE | 6 × 129 | relu/gelu/silu/gelu/silu/relu | 0.292 | 10 | 0.00231 | 0.00197 | 0.9096 | 0.8388 | 1.1567 | **0.9684** | -0.0410 / +0.0054 / -0.3569 | 67 |
| 70 | TPE | 6 × 131 | relu/gelu/relu/gelu/silu/relu | 0.254 | 11 | 0.00204 | 0.000545 | 0.9190 | 0.8632 | 0.9592 | **0.9138** | -0.0504 / -0.0190 / -0.1595 | 58 |
| 71 | TPE | 7 × 23 | relu/gelu/silu/gelu/silu/relu/silu | 0.256 | 6 | 0.00227 | 0.00243 | 0.7985 | 0.8175 | 0.7802 | **0.7987** | +0.0701 / +0.0267 / +0.0196 | 3 |
| 72 | TPE | 7 × 51 | relu/gelu/silu/gelu/silu/relu/silu | 0.293 | 19 | 0.00145 | 0.00166 | 0.8384 | 0.7663 | 0.8019 | **0.8022** | +0.0302 / +0.0779 / -0.0021 | 4 |
| 73 | TPE | 6 × 101 | relu/gelu/silu/gelu/silu/relu | 0.275 | 20 | 0.00266 | 0.00227 | 0.8880 | 0.8748 | 0.9038 | **0.8889** | -0.0195 / -0.0306 / -0.1040 | 55 |
| 74 | TPE | 6 × 46 | relu/gelu/silu/gelu/silu/relu | 0.236 | 14 | 0.00232 | 0.00195 | 0.8708 | 0.7745 | 0.9726 | **0.8726** | -0.0022 / +0.0697 / -0.1729 | 47 |
| 75 | TPE | 7 × 183 | relu/gelu/silu/gelu/silu/relu/silu | 0.286 | 17 | 0.00191 | 0.00122 | 1.0698 | 0.8316 | 1.1267 | **1.0094** | -0.2013 / +0.0126 / -0.3270 | 72 |
| 76 | TPE | 7 × 28 | relu/gelu/silu/gelu/silu/relu/silu | 0.283 | 26 | 0.0027 | 0.00325 | 0.8546 | 0.8117 | 0.7956 | **0.8206** | +0.0139 / +0.0325 / +0.0042 | 14 |
| 77 | TPE | 6 × 17 | relu/relu/silu/gelu/silu/relu | 0.274 | 20 | 0.00277 | 0.00159 | 0.8991 | 0.8430 | 0.8006 | **0.8476** | -0.0306 / +0.0012 / -0.0009 | 36 |
| 78 | TPE | 6 × 50 | relu/gelu/silu/gelu/silu/relu | 0.292 | 18 | 0.00244 | 0.00419 | 0.8459 | 0.8064 | 0.7962 | **0.8162** | +0.0227 / +0.0378 / +0.0035 | 11 |
| 79 | TPE | 7 × 109 | relu/gelu/silu/gelu/silu/relu/silu | 0.271 | 9 | 0.00199 | 0.00201 | 0.8818 | 0.8294 | 1.3048 | **1.0054** | -0.0133 / +0.0148 / -0.5051 | 71 |
| 80 | TPE | 6 × 30 | relu/gelu/relu/gelu/silu/relu | 0.289 | 17 | 0.00296 | 0.00325 | 0.8177 | 0.8011 | 0.8012 | **0.8067** | +0.0509 / +0.0431 / -0.0015 | 8 |
| 81 | TPE | 6 × 57 | relu/gelu/relu/gelu/silu/relu | 0.264 | 11 | 0.00212 | 0.00721 | 0.7785 | 0.8195 | 0.9323 | **0.8434** | +0.0901 / +0.0247 / -0.1326 | 34 |
| 82 | TPE | 6 × 33 | relu/gelu/relu/gelu/silu/relu | 0.279 | 4 | 0.00216 | 0.00302 | 0.7951 | 0.7738 | 0.7840 | **0.7843** | +0.0734 / +0.0704 / +0.0157 | 1 |
| 83 | TPE | 6 × 77 | relu/gelu/relu/gelu/silu/relu | 0.289 | 1 | 0.00249 | 0.00191 | 0.8900 | 0.8253 | 0.8937 | **0.8697** | -0.0215 / +0.0189 / -0.0940 | 45 |
| 84 | TPE | 6 × 83 | relu/gelu/relu/gelu/gelu/relu | 0.300 | 23 | 0.00242 | 0.0081 | 0.8369 | 0.8339 | 0.8576 | **0.8428** | +0.0317 / +0.0103 / -0.0579 | 33 |
| 85 | TPE | 6 × 135 | relu/gelu/relu/gelu/silu/relu | 0.299 | 15 | 0.00178 | 0.00352 | 0.8739 | 0.8804 | 0.8701 | **0.8748** | -0.0053 / -0.0362 / -0.0704 | 49 |
| 86 | TPE | 6 × 35 | relu/gelu/relu/gelu/silu/relu | 0.277 | 28 | 0.0022 | 0.000903 | 0.8173 | 0.7928 | 0.8555 | **0.8219** | +0.0512 / +0.0514 / -0.0558 | 15 |
| 87 | TPE | 6 × 50 | relu/gelu/relu/gelu/silu/relu | 0.287 | 29 | 0.00277 | 0.00502 | 0.8312 | 0.8221 | 0.7977 | **0.8170** | +0.0373 / +0.0221 / +0.0020 | 12 |
| 88 | TPE | 7 × 61 | relu/relu/relu/gelu/silu/relu/silu | 0.292 | 17 | 0.00198 | 0.00054 | 0.8471 | 0.8317 | 0.8005 | **0.8264** | +0.0214 / +0.0125 / -0.0007 | 18 |
| 89 | TPE | 6 × 22 | relu/gelu/relu/gelu/gelu/relu | 0.266 | 12 | 0.00252 | 0.00284 | 0.9353 | 0.8359 | 0.8377 | **0.8696** | -0.0667 / +0.0083 / -0.0380 | 44 |
| 90 | TPE | 6 × 124 | relu/gelu/relu/gelu/silu/relu | 0.286 | 13 | 0.00247 | 0.00567 | 0.8181 | 0.8959 | 0.8507 | **0.8549** | +0.0504 / -0.0517 / -0.0509 | 38 |
| 91 | TPE | 6 × 72 | relu/gelu/relu/gelu/silu/relu | 0.263 | 3 | 0.00266 | 0.00187 | 0.8084 | 0.8215 | 0.8027 | **0.8108** | +0.0601 / +0.0227 / -0.0029 | 9 |
| 92 | TPE | 6 × 75 | relu/gelu/relu/gelu/silu/relu | 0.287 | 19 | 0.00164 | 0.00131 | 0.9245 | 0.7881 | 0.8684 | **0.8603** | -0.0559 / +0.0561 / -0.0686 | 43 |
| 93 | TPE | 6 × 71 | relu/gelu/relu/gelu/silu/relu | 0.291 | 20 | 0.0023 | 0.00351 | 0.8434 | 0.8789 | 1.0981 | **0.9401** | +0.0252 / -0.0347 / -0.2983 | 63 |
| 94 | TPE | 6 × 78 | relu/gelu/relu/gelu/silu/relu | 0.294 | 19 | 0.00295 | 0.0031 | 0.8577 | 0.8269 | 0.8227 | **0.8358** | +0.0109 / +0.0173 / -0.0230 | 28 |
| 95 | TPE | 6 × 71 | relu/gelu/relu/gelu/silu/gelu | 0.260 | 20 | 0.00233 | 0.00108 | 0.8404 | 0.7881 | 0.8587 | **0.8290** | +0.0281 / +0.0561 / -0.0589 | 24 |
| 96 | TPE | 6 × 43 | relu/gelu/silu/gelu/silu/relu | 0.277 | 2 | 0.00295 | 0.0033 | 0.8622 | 0.8354 | 0.8779 | **0.8585** | +0.0063 / +0.0088 / -0.0782 | 41 |
| 97 | TPE | 7 × 52 | relu/gelu/silu/gelu/silu/relu/relu | 0.250 | 4 | 0.00229 | 0.00208 | 0.8241 | 0.7996 | 1.2505 | **0.9580** | +0.0445 / +0.0446 / -0.4507 | 65 |
| 98 | TPE | 6 × 55 | relu/gelu/silu/gelu/silu/relu | 0.294 | 11 | 0.0027 | 0.00319 | 0.8857 | 0.7961 | 0.8012 | **0.8277** | -0.0171 / +0.0481 / -0.0015 | 21 |
| 99 | TPE | 6 × 19 | relu/gelu/relu/gelu/silu/relu | 0.274 | 9 | 0.00241 | 0.00125 | 0.8102 | 0.7875 | 0.7713 | **0.7897** | +0.0584 / +0.0567 / +0.0284 | 2 |

## 3. Finaliści (seedy 37, 38, 39)

Pięć najlepszych prób według wartości z seedu 37 oceniono dodatkowo na seedach 38 i 39 w tych samych blokach. Wyniki seedu 37 pochodzą z study. Zwycięzcę wybrano według średniej z 3 seedów × 3 miesięcy (przy remisie wcześniejsza próba). Kalibracji nie liczono; nie wpływa na wybór.

| próba | źródło | konfiguracja | seed 37 | seed 38 | seed 39 | średnia 9 | Δ stały (śr.) | Δ MLP v2 (śr.) |
|---|---|---|---|---|---|---|---|---|
| 82 **←** | tpe | 6 × 33, relu/gelu/relu/gelu/silu/relu, H 4, do 0.279, lr 0.00216, wd 0.00302 | 0.7843 | 0.8074 | 0.7899 | **0.7939** | +0.0436 | +0.0172 |
| 71 | tpe | 7 × 23, relu/gelu/silu/gelu/silu/relu/silu, H 6, do 0.256, lr 0.00227, wd 0.00243 | 0.7987 | 0.7952 | 0.8032 | **0.7991** | +0.0384 | +0.0120 |
| 99 | tpe | 6 × 19, relu/gelu/relu/gelu/silu/relu, H 9, do 0.274, lr 0.00241, wd 0.00125 | 0.7897 | 0.8363 | 0.7959 | **0.8073** | +0.0302 | +0.0038 |
| 57 | tpe | 7 × 41, relu/gelu/silu/relu/silu/relu/gelu, H 23, do 0.283, lr 0.0022, wd 0.000728 | 0.8040 | 0.8280 | 0.8155 | **0.8158** | +0.0217 | -0.0047 |
| 72 | tpe | 7 × 51, relu/gelu/silu/gelu/silu/relu/silu, H 19, do 0.293, lr 0.00145, wd 0.00166 | 0.8022 | 0.8544 | 0.8377 | **0.8314** | +0.0061 | -0.0203 |

Komórki finalistów. Δ stały to wynik stałego rozkładu minus wynik modelu, Δ v2 to wynik osobnego MLP t68 z v2 minus wynik modelu; dodatnia wartość oznacza lepszy model. J liczono względem wycinka ścieżki t68 z całego developmentu dla surowej serii argmax; PnL dotyczy replayu tego modelu na jego miesiącu.

| próba | seed | miesiąc | 50/50 | CE wokół | CE poza | Δ stały | Δ MLP v2 | PnL USDC | opłaty | transakcje | J |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 82 | 37 | 2026-05 | 0.7951 | 0.9781 | 0.6122 | +0.0734 | +0.0071 | -8 342.45 | 8 550.64 | 2041 | 0.7721 |
| 82 | 37 | 2026-06 | 0.7738 | 0.9346 | 0.6130 | +0.0704 | +0.0406 | -7 608.16 | 7 451.32 | 1483 | 0.7470 |
| 82 | 37 | 2026-07 | 0.7840 | 0.8630 | 0.7051 | +0.0157 | +0.0326 | -7 698.30 | 7 484.00 | 1581 | 0.7752 |
| 82 | 38 | 2026-05 | 0.8108 | 0.9445 | 0.6772 | +0.0577 | -0.0086 | -8 262.24 | 8 859.69 | 2031 | 0.7625 |
| 82 | 38 | 2026-06 | 0.7819 | 0.9127 | 0.6511 | +0.0623 | +0.0325 | -8 942.54 | 8 452.49 | 2271 | 0.7664 |
| 82 | 38 | 2026-07 | 0.8294 | 0.8507 | 0.8081 | -0.0296 | -0.0127 | -7 471.84 | 7 937.69 | 1575 | 0.7859 |
| 82 | 39 | 2026-05 | 0.8300 | 1.0180 | 0.6419 | +0.0386 | -0.0277 | -7 364.01 | 7 817.27 | 1556 | 0.7660 |
| 82 | 39 | 2026-06 | 0.7844 | 0.9045 | 0.6643 | +0.0598 | +0.0300 | -9 076.06 | 8 740.16 | 2441 | 0.7564 |
| 82 | 39 | 2026-07 | 0.7555 | 0.8143 | 0.6967 | +0.0442 | +0.0612 | -8 308.77 | 8 181.81 | 1957 | 0.7807 |
| 99 | 37 | 2026-05 | 0.8102 | 0.9860 | 0.6344 | +0.0584 | -0.0079 | -7 316.29 | 7 063.39 | 1415 | 0.7637 |
| 99 | 37 | 2026-06 | 0.7875 | 0.9298 | 0.6452 | +0.0567 | +0.0269 | -7 459.38 | 8 167.93 | 1521 | 0.7512 |
| 99 | 37 | 2026-07 | 0.7713 | 0.8583 | 0.6844 | +0.0284 | +0.0453 | -6 150.04 | 5 486.41 | 939 | 0.7801 |
| 99 | 38 | 2026-05 | 0.8969 | 1.0788 | 0.7149 | -0.0283 | -0.0946 | -7 704.42 | 7 296.19 | 1489 | 0.8274 |
| 99 | 38 | 2026-06 | 0.7905 | 0.9204 | 0.6606 | +0.0537 | +0.0239 | -8 060.68 | 7 957.68 | 1689 | 0.7560 |
| 99 | 38 | 2026-07 | 0.8215 | 0.8245 | 0.8185 | -0.0217 | -0.0048 | -6 698.41 | 6 584.65 | 1191 | 0.8015 |
| 99 | 39 | 2026-05 | 0.8125 | 0.9784 | 0.6466 | +0.0560 | -0.0103 | -7 959.12 | 8 392.41 | 1864 | 0.7681 |
| 99 | 39 | 2026-06 | 0.8071 | 0.9528 | 0.6615 | +0.0371 | +0.0073 | -7 728.34 | 8 922.23 | 1805 | 0.7589 |
| 99 | 39 | 2026-07 | 0.7680 | 0.8240 | 0.7120 | +0.0317 | +0.0486 | -6 835.21 | 7 508.65 | 1343 | 0.7872 |
| 71 | 37 | 2026-05 | 0.7985 | 0.9982 | 0.5987 | +0.0701 | +0.0038 | -7 373.34 | 7 615.03 | 1499 | 0.7595 |
| 71 | 37 | 2026-06 | 0.8175 | 0.9816 | 0.6534 | +0.0267 | -0.0031 | -7 047.79 | 6 923.54 | 1261 | 0.7471 |
| 71 | 37 | 2026-07 | 0.7802 | 0.8707 | 0.6896 | +0.0196 | +0.0365 | -6 160.14 | 5 992.87 | 1033 | 0.7773 |
| 71 | 38 | 2026-05 | 0.8031 | 0.9746 | 0.6315 | +0.0655 | -0.0008 | -8 109.73 | 8 455.59 | 1858 | 0.7603 |
| 71 | 38 | 2026-06 | 0.8009 | 0.9131 | 0.6887 | +0.0433 | +0.0135 | -9 311.51 | 8 106.64 | 2549 | 0.7763 |
| 71 | 38 | 2026-07 | 0.7817 | 0.8339 | 0.7295 | +0.0181 | +0.0350 | -6 601.15 | 7 658.43 | 1305 | 0.7790 |
| 71 | 39 | 2026-05 | 0.8168 | 0.9934 | 0.6402 | +0.0517 | -0.0146 | -7 240.47 | 7 591.58 | 1513 | 0.7611 |
| 71 | 39 | 2026-06 | 0.7898 | 0.9618 | 0.6179 | +0.0544 | +0.0246 | -7 836.39 | 8 109.55 | 1721 | 0.7479 |
| 71 | 39 | 2026-07 | 0.8031 | 0.8803 | 0.7258 | -0.0033 | +0.0136 | -7 596.89 | 7 289.77 | 1541 | 0.7837 |
| 72 | 37 | 2026-05 | 0.8384 | 1.0656 | 0.6111 | +0.0302 | -0.0361 | -7 488.70 | 7 297.75 | 1479 | 0.7616 |
| 72 | 37 | 2026-06 | 0.7663 | 0.9209 | 0.6117 | +0.0779 | +0.0481 | -5 878.73 | 5 374.27 | 895 | 0.7506 |
| 72 | 37 | 2026-07 | 0.8019 | 0.8842 | 0.7195 | -0.0021 | +0.0148 | -4 505.42 | 4 690.72 | 695 | 0.7819 |
| 72 | 38 | 2026-05 | 0.8094 | 0.9406 | 0.6783 | +0.0591 | -0.0072 | -7 882.92 | 8 141.50 | 1811 | 0.7823 |
| 72 | 38 | 2026-06 | 0.7968 | 0.9077 | 0.6858 | +0.0474 | +0.0176 | -7 511.21 | 7 850.58 | 1557 | 0.7685 |
| 72 | 38 | 2026-07 | 0.9569 | 0.9290 | 0.9849 | -0.1572 | -0.1403 | -5 552.07 | 5 336.90 | 869 | 0.7837 |
| 72 | 39 | 2026-05 | 0.7965 | 0.9627 | 0.6304 | +0.0720 | +0.0057 | -7 207.50 | 7 048.72 | 1413 | 0.7739 |
| 72 | 39 | 2026-06 | 0.8011 | 0.9509 | 0.6514 | +0.0431 | +0.0133 | -7 267.77 | 7 572.34 | 1433 | 0.7694 |
| 72 | 39 | 2026-07 | 0.9153 | 0.9118 | 0.9188 | -0.1155 | -0.0986 | -5 197.14 | 4 970.44 | 785 | 0.7780 |
| 57 | 37 | 2026-05 | 0.8104 | 0.9714 | 0.6494 | +0.0581 | -0.0082 | -6 066.76 | 5 999.25 | 1008 | 0.7598 |
| 57 | 37 | 2026-06 | 0.7833 | 0.9317 | 0.6350 | +0.0609 | +0.0311 | -6 831.67 | 6 627.90 | 1185 | 0.7499 |
| 57 | 37 | 2026-07 | 0.8181 | 0.8834 | 0.7528 | -0.0183 | -0.0014 | -6 449.06 | 6 447.79 | 1143 | 0.7808 |
| 57 | 38 | 2026-05 | 0.8492 | 0.9976 | 0.7009 | +0.0193 | -0.0470 | -7 677.95 | 8 313.10 | 1681 | 0.7740 |
| 57 | 38 | 2026-06 | 0.8145 | 0.9540 | 0.6749 | +0.0297 | -0.0001 | -5 699.07 | 6 049.52 | 925 | 0.7525 |
| 57 | 38 | 2026-07 | 0.8204 | 0.8584 | 0.7824 | -0.0206 | -0.0037 | -6 526.58 | 6 298.75 | 1157 | 0.7889 |
| 57 | 39 | 2026-05 | 0.8178 | 1.0051 | 0.6305 | +0.0508 | -0.0155 | -7 226.09 | 7 048.10 | 1362 | 0.7709 |
| 57 | 39 | 2026-06 | 0.8268 | 0.9309 | 0.7226 | +0.0175 | -0.0124 | -7 695.12 | 8 542.54 | 1723 | 0.7830 |
| 57 | 39 | 2026-07 | 0.8019 | 0.8724 | 0.7314 | -0.0022 | +0.0147 | -5 274.54 | 4 457.89 | 717 | 0.7836 |

## 4. Model końcowy i holdout

Zwycięską konfigurację (próba 82) wytrenowano od zera na wszystkich 671831 kwalifikujących się wierszach developmentu (etykiety do wiersza 715031, ostatnia minuta przed 2026-08-01). Użyto seedu 37 i 1 epoki: 2625 kroków, w tym 132 kroków rozgrzewki. Przycięto 0.30% kroków, a średnia ważona strata treningowa wyniosła 0.7904. Skaler dopasowano do tych samych wierszy. Zamrożono wagi, skaler, kolejność 354 cech i konfigurację (sha256 wag `57af53771db3f4a9…`).

Replay na holdoucie: argmax predykcji, wykonanie na open t + 1, własny rachunek od FLAT i 10 000 USDC, księgowanie mtm_v2. Predykcję zapisano z sha256 przed wykonaniem i sprawdzono po nim.

| okres | PnL USDC | PnL % | opłaty | funding | transakcje | otwarcia | odwrócenia | udział FLAT / LONG / SHORT | J |
|---|---|---|---|---|---|---|---|---|---|
| 2026-08-01 – 2026-11-03 | -9 950.37 | -99.50 | 9 981.67 | -0.82 | 5743 | 5743 | 5742 | 0.000 / 0.436 / 0.564 | — (brak ścieżki) |

Development: PnL po kosztach to replaye modeli bloków na ich miesiącach (trening tylko sprzed miesiąca). Model końcowy widział cały development, więc jego replay na developmencie nie byłby oceną poza próbą. Nie jest raportowany.

| zwycięzca, seed | miesiąc | PnL USDC | opłaty | transakcje | J |
|---|---|---|---|---|---|
| 37 | 2026-05 | -8 342.45 | 8 550.64 | 2041 | 0.7721 |
| 37 | 2026-06 | -7 608.16 | 7 451.32 | 1483 | 0.7470 |
| 37 | 2026-07 | -7 698.30 | 7 484.00 | 1581 | 0.7752 |
| 38 | 2026-05 | -8 262.24 | 8 859.69 | 2031 | 0.7625 |
| 38 | 2026-06 | -8 942.54 | 8 452.49 | 2271 | 0.7664 |
| 38 | 2026-07 | -7 471.84 | 7 937.69 | 1575 | 0.7859 |
| 39 | 2026-05 | -7 364.01 | 7 817.27 | 1556 | 0.7660 |
| 39 | 2026-06 | -9 076.06 | 8 740.16 | 2441 | 0.7564 |
| 39 | 2026-07 | -8 308.77 | 8 181.81 | 1957 | 0.7807 |

## 5. Ścieżki

- Run: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3`. Plan zamrożony przed kontrolą i pierwszą próbą: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3\plan.json`. Kontrola v2: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3\check.json` (modele kontrolne w `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3\check`).
- Baza Optuny: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3\optuna.db` (study `rl_mlp_oracle_v3`). Ledger 100 prób: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3\ledger.json`. Stały rozkład: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3\priors.json`. Skalery bloków: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3\scalers`.
- Każdy model bloku: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3\runs\<cfg_id>\s<seed>\<miesiąc>\`. Katalog zawiera `result.json`, `ckpt.pt` (wagi), `valid_logits.parquet` (surowe logity i prawdopodobieństwa na wierszach walidacji), `prediction.parquet` (wiersze replayu), `grad_norms.parquet`.
- Finaliści: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3\finalists.json`. Modele czerwcowe finalistów mają dodatkowo `july_logits_from_june.parquet`, czyli logity na lipcowych wierszach walidacji ze skalerem bloku czerwcowego. Wraz z `valid_logits.parquet` z czerwca pozwalają powtórzyć test mieszanki ze stałym rozkładem bez treningu.
  - próba 82: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3\runs\3a1c8015f48c355b`
  - próba 99: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3\runs\1458046ef35cf3a2`
  - próba 71: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3\runs\6bfa377ba98fb307`
  - próba 72: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3\runs\09c5457c8742a557`
  - próba 57: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3\runs\3f703be6d5f40e9d`
- Model zamrożony: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp3\data\rl\runs\mlp_oracle_v3\final` (`weights.pt`, `scaler.json`, `config.json`, `manifest.json`). Holdout: `holdout.json`, `holdout_prediction.parquet`, `holdout_trades.parquet`, `holdout_equity_hourly.parquet`.
- Tabele: `reports\rl_mlp_oracle_v3\trials.csv`, `reports\rl_mlp_oracle_v3\finalists.csv`.
