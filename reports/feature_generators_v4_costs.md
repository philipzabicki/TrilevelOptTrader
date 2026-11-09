# Generatory cech v4 — koszt pełnej oceny wszystkich generatorów, kolejność i budżety

Wygenerowano z `data/results/featgen/v4/cost/cost.json` (`featgen/report4.py`), commit bazowy `8d3aead`. Metryka `setgain-shift4-1.0/setgain-3.0/adv-sq-minute-1.0/ref-hgb-3.0/corr-hist-3.0`. Config [`configs/feature_generators.json`](../configs/feature_generators.json) v4.0 (`measurement`). Komenda: `PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.cost4` (w łańcuchu `scripts/run_feature_selection.ps1`).

Sprzęt: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel, 14 rdzeni fizycznych / 20 logicznych, RAM 68.4 GB, Windows-11-10.0.26300-SP0. Python 3.14.5, NumPy 2.5.4, Numba 0.68.1, Polars 2.1.0, Optuna 5.0.0, pymoo 0.6.2. GPU obecne: NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB, 621.14; **GPU nieużywane w tych próbach** (brak implementacji GPU oceny v4; osobny mikropomiar histogramu: [raport statusu](feature_generators_v4_status_20261109.md) §3.4).

## 1. Co jest mierzone

- **Pełna ocena v4 jednej konfiguracji** = generator uruchomiony raz (cały zestaw wyjść; VP/RP cztery horyzonty) + cztery oceny tego samego zestawu: s0 na właściwych minutach i s1, s2, s3 na kolumnach przesuniętych wspólnie o trzy stałe odległości. Każda ocena dopasowuje własną małą korektę kandydata na swojej części C (biny z tej części) i ocenia ją na V. F0 i korekta kontrolna są wspólne i liczone raz na etap.
- Próba 10 i próba 100 to osobne, zimne przebiegi: każda konfiguracja jest generowana i oceniana od zera, bez gotowego score i bez zapisanej macierzy Z. Próba 100 liczy całą pracę, łącznie z pierwszymi 10.
- Równoległość: jedna pula wątków (`workers` = 8), zadanie „generator” na konfigurację, a po nim cztery zadania „wariant”. Kernele Numba zwalniają GIL i działają jednowątkowo, bez zagnieżdżonych pul Numba/BLAS.
- **Koszt jednej ukończonej oceny w rzeczywistym wykonaniu równoległym** = czas ścienny próby / liczba ocen. Na tej podstawie ustalana jest kolejność i budżety. Kolumny `praca` to suma czasów zadań jednej konfiguracji (generator + 4 warianty); nie dzielę jej przez liczbę rdzeni.
- Próbki: po 100 poprawnych, unikalnych konfiguracji na generator. Pierwsze 10 to hiperkostka łacińska z 10 punktami, kolejne 90 — z 90 punktami. Okresy są losowane w skali log, kategorie w zbalansowanych cyklach. Seed 37, zapisane przed wynikami: [`featgen_v4_export/samples.json`](featgen_v4_export/samples.json).

## 2. Przypadki i przygotowanie etapu

| Przypadek | Kolumny X (BASE+ + C) | hash BASE+ | Przygotowanie zimne [s] | w tym F0 ×3 [s] | kody X [s] | kontrola [s] | ślad kontroli [s] | przesunięcia (ranking / potwierdzenie) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| f4_h0/BASE | 18 | `243b32339f53942a` | 40.50 | 35.99 | 0.60 | 1.26 | 1.16 | [640471, 563875, 566394] / [311218, 441085, 553210] |
| f4_h0/BASEPLUS_V3 | 53 | `17eba1cbefa841b3` | 88.08 | 61.99 | 1.38 | 3.08 | 2.70 | [200789, 165853, 435662] / [385010, 542307, 151712] |
| f4_h120/BASE | 18 | `3543b9b123a4bc78` | 28.49 | 25.14 | 0.35 | 0.85 | 0.79 | [121499, 424383, 343792] / [354393, 119097, 370504] |
| f4_h120/BASEPLUS_V3 | 22 | `965511fe4a69ee6c` | 37.31 | 27.06 | 0.45 | 1.04 | 0.94 | [406043, 75808, 538255] / [473450, 97038, 388792] |

- f4_h0/BASEPLUS_V3: BASE + techniczny zestaw v3 tego samego Oracle'a: MA `fbbf6fc23edc1fc7` (1 kol.), MACD `ad962049192a8613` (2 kol.), BB `7d3aee3cd80e1705` (1 kol.), STOCH `feb6a04aad509189` (1 kol.), CHAIKIN `32544934ffece709` (2 kol.), RP `f48a070d301a2222` (28 kol.). To wejście techniczne większego przypadku, a nie zatwierdzony zestaw v4.
- f4_h120/BASEPLUS_V3: BASE + techniczny zestaw v3 tego samego Oracle'a: MA `88965cd84714d732` (1 kol.), STOCH `912c616481936d77` (1 kol.), CHAIKIN `8e4c80a783565187` (2 kol.). To wejście techniczne większego przypadku, a nie zatwierdzony zestaw v4.

Czas „ślad kontroli” w pierwszym przypadku zawiera ładowanie/kompilację kerneli (JIT). Pomiar JIT jest w §3. F0 policzono od zera, w pustym cache, a później jest ono reużywane z cache, gdy wszystkie rzeczywiste wejścia są identyczne.

## 3. JIT (osobne procesy)

| Generator | pierwsza ocena, pusty cache Numba [s] | druga ocena [s] | pierwsza ocena, ciepły cache [s] | druga [s] |
| --- | --- | --- | --- | --- |
| MA | 20.33 | 2.71 | 2.67 | 2.62 |
| MACD | 4.14 | 4.14 | 3.94 | 3.98 |
| BB | 0.99 | 0.99 | 0.94 | 0.95 |
| KC | 1.51 | 1.15 | 1.14 | 1.12 |
| ADX | 3.76 | 3.78 | 3.68 | 3.72 |
| STOCH | 4.22 | 3.52 | 3.40 | 3.41 |
| CHAIKIN | 2.10 | 1.85 | 1.84 | 1.82 |
| VP | 11.76 | 10.43 | 10.46 | 10.47 |
| RP | 11.65 | 9.78 | 9.87 | 9.87 |

Budowa przypadku (z kompilacją kerneli metryki): pusty cache 21.52 s, ciepły cache 2.21 s. Cały proces: 122 s / 79.14 s. Pierwsza ocena generatora w procesie zawiera kompilację lub ładowanie jego kerneli. W próbach 10/100 JIT był już rozgrzany, bo każdy przypadek zaczyna się od zbudowania etapu.

## 4. Koszt wszystkich generatorów (8 workerów)

Czasy w sekundach. „/ocena” = czas ścienny próby / liczba ocen; „oc./s” = ukończone unikalne oceny na sekundę. „praca” = generator + 4 warianty jednej konfiguracji (mediana / średnia / p90 / max). „gen”, „s0” i „s1–s3” to mediany czasów zadań. Kolumna „RSS” to szczyt pamięci procesu w czasie próby.

| Przypadek | Gen. | Próba | ściennie | /ocena | oc./s | praca med / śr / p90 / max | gen | s0 | s1+s2+s3 | latencja med | kol. Z med | RSS [GB] | bezczynność | drzewa z kontroli |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| f4_h0/BASE | MA | 10 | 3.09 | 0.309 | 3.24 | 1.49 / 1.84 / 2.89 / 4.20 | 0.14 | 0.51 | 0.81 | 1.57 | 1 | 1.13 | 26% | 65% |
| f4_h0/BASE | MA | 100 | 23.77 | 0.238 | 4.21 | 1.44 / 1.70 / 2.17 / 6.64 | 0.10 | 0.51 | 0.80 | 1.91 | 1 | 1.18 | 10% | 65% |
| f4_h0/BASE | MACD | 10 | 4.99 | 0.499 | 2.01 | 2.37 / 3.01 / 5.35 / 6.42 | 0.47 | 0.54 | 1.06 | 2.41 | 2 | 1.28 | 24% | 50% |
| f4_h0/BASE | MACD | 100 | 33.41 | 0.334 | 2.99 | 2.13 / 2.58 / 4.49 / 8.37 | 0.33 | 0.55 | 1.15 | 2.90 | 2 | 1.36 | 3% | 50% |
| f4_h0/BASE | BB | 10 | 4.75 | 0.475 | 2.11 | 1.62 / 2.44 / 5.16 / 5.42 | 0.20 | 0.49 | 0.67 | 1.77 | 1 | 1.21 | 36% | 66% |
| f4_h0/BASE | BB | 100 | 28.84 | 0.288 | 3.47 | 1.55 / 2.05 / 3.71 / 6.73 | 0.19 | 0.51 | 0.75 | 2.31 | 1 | 1.27 | 11% | 71% |
| f4_h0/BASE | KC | 10 | 4.58 | 0.458 | 2.18 | 1.65 / 2.26 / 3.98 / 5.25 | 0.33 | 0.40 | 0.69 | 1.78 | 1 | 1.28 | 38% | 75% |
| f4_h0/BASE | KC | 100 | 28.27 | 0.283 | 3.54 | 1.66 / 2.14 / 4.17 / 6.05 | 0.24 | 0.50 | 0.74 | 2.33 | 1 | 1.37 | 5% | 69% |
| f4_h0/BASE | ADX | 10 | 6.62 | 0.662 | 1.51 | 3.94 / 4.22 / 7.10 / 8.03 | 1.44 | 0.66 | 1.40 | 4.04 | 5 | 1.71 | 20% | 49% |
| f4_h0/BASE | ADX | 100 | 52.55 | 0.526 | 1.90 | 3.43 / 4.08 / 6.89 / 9.55 | 1.18 | 0.68 | 1.39 | 5.06 | 5 | 1.90 | 3% | 52% |
| f4_h0/BASE | STOCH | 10 | 7.36 | 0.736 | 1.36 | 1.55 / 2.41 / 3.92 / 8.38 | 0.34 | 0.46 | 0.72 | 1.49 | 1 | 1.35 | 59% | 69% |
| f4_h0/BASE | STOCH | 100 | 26.35 | 0.264 | 3.79 | 1.56 / 2.00 / 3.36 / 8.69 | 0.29 | 0.48 | 0.75 | 2.21 | 1 | 1.37 | 5% | 75% |
| f4_h0/BASE | CHAIKIN | 10 | 3.12 | 0.312 | 3.20 | 1.93 / 2.29 / 3.75 / 4.02 | 0.29 | 0.53 | 1.00 | 2.02 | 2 | 1.27 | 8% | 56% |
| f4_h0/BASE | CHAIKIN | 100 | 29.50 | 0.295 | 3.39 | 1.98 / 2.31 / 3.76 / 7.12 | 0.26 | 0.53 | 0.97 | 2.71 | 2 | 1.32 | 2% | 62% |
| f4_h0/BASE | VP | 10 | 11.24 | 1.124 | 0.89 | 7.70 / 8.22 / 9.98 / 10.88 | 1.54 | 1.61 | 4.71 | 7.37 | 28 | 3.20 | 8% | 31% |
| f4_h0/BASE | VP | 100 | 108 | 1.081 | 0.93 | 8.31 / 8.44 / 10.73 / 12.29 | 1.72 | 1.73 | 4.82 | 10.40 | 28 | 4.19 | 2% | 31% |
| f4_h0/BASE | RP | 10 | 18.83 | 1.883 | 0.53 | 14.24 / 14.43 / 16.97 / 17.33 | 8.21 | 1.65 | 4.63 | 13.64 | 28 | 3.00 | 4% | 8% |
| f4_h0/BASE | RP | 100 | 184 | 1.836 | 0.54 | 14.58 / 14.49 / 17.59 / 20.47 | 8.30 | 1.68 | 4.75 | 19.87 | 28 | 3.73 | 1% | 10% |
| f4_h0/BASEPLUS_V3 | MA | 10 | 2.92 | 0.292 | 3.42 | 1.34 / 1.66 / 2.65 / 3.67 | 0.10 | 0.34 | 0.87 | 1.41 | 1 | 1.28 | 29% | 94% |
| f4_h0/BASEPLUS_V3 | MA | 100 | 25.28 | 0.253 | 3.96 | 1.42 / 1.84 / 3.03 / 7.14 | 0.11 | 0.38 | 0.93 | 2.06 | 1 | 1.36 | 9% | 87% |
| f4_h0/BASEPLUS_V3 | MACD | 10 | 5.32 | 0.532 | 1.88 | 3.18 / 3.30 / 5.22 / 6.89 | 0.49 | 0.43 | 1.17 | 3.01 | 2 | 1.43 | 22% | 75% |
| f4_h0/BASEPLUS_V3 | MACD | 100 | 36.20 | 0.362 | 2.76 | 2.19 / 2.80 / 5.23 / 8.93 | 0.34 | 0.47 | 1.13 | 3.19 | 2 | 1.52 | 3% | 78% |
| f4_h0/BASEPLUS_V3 | BB | 10 | 4.49 | 0.449 | 2.23 | 1.29 / 2.20 / 4.50 / 5.20 | 0.21 | 0.25 | 0.73 | 1.59 | 1 | 1.36 | 39% | 98% |
| f4_h0/BASEPLUS_V3 | BB | 100 | 27.62 | 0.276 | 3.62 | 1.45 / 1.95 / 3.54 / 6.39 | 0.20 | 0.30 | 0.83 | 2.11 | 1 | 1.41 | 11% | 96% |
| f4_h0/BASEPLUS_V3 | KC | 10 | 4.53 | 0.453 | 2.21 | 1.40 / 2.16 / 3.78 / 5.24 | 0.33 | 0.27 | 0.79 | 1.56 | 1 | 1.46 | 40% | 98% |
| f4_h0/BASEPLUS_V3 | KC | 100 | 27.96 | 0.280 | 3.58 | 1.52 / 2.13 / 3.98 / 6.13 | 0.25 | 0.32 | 0.79 | 2.36 | 1 | 1.53 | 5% | 92% |
| f4_h0/BASEPLUS_V3 | ADX | 10 | 6.29 | 0.629 | 1.59 | 3.88 / 4.02 / 6.76 / 7.31 | 1.44 | 0.42 | 1.18 | 3.99 | 5 | 1.77 | 20% | 89% |
| f4_h0/BASEPLUS_V3 | ADX | 100 | 53.34 | 0.533 | 1.87 | 3.77 / 4.15 / 6.95 / 10.55 | 1.18 | 0.49 | 1.34 | 5.19 | 5 | 2.08 | 3% | 83% |
| f4_h0/BASEPLUS_V3 | STOCH | 10 | 7.88 | 0.788 | 1.27 | 1.49 / 2.51 / 3.92 / 10.03 | 0.32 | 0.30 | 0.82 | 1.39 | 1 | 1.41 | 60% | 90% |
| f4_h0/BASEPLUS_V3 | STOCH | 100 | 26.23 | 0.262 | 3.81 | 1.46 / 1.98 / 3.25 / 10.32 | 0.31 | 0.30 | 0.82 | 2.25 | 1 | 1.49 | 5% | 95% |
| f4_h0/BASEPLUS_V3 | CHAIKIN | 10 | 3.18 | 0.318 | 3.14 | 2.05 / 2.37 / 4.00 / 4.43 | 0.28 | 0.40 | 1.07 | 2.17 | 2 | 1.40 | 7% | 85% |
| f4_h0/BASEPLUS_V3 | CHAIKIN | 100 | 29.78 | 0.298 | 3.36 | 1.84 / 2.31 / 3.95 / 7.31 | 0.25 | 0.35 | 1.05 | 2.71 | 2 | 1.49 | 3% | 89% |
| f4_h0/BASEPLUS_V3 | VP | 10 | 11.75 | 1.175 | 0.85 | 8.35 / 8.68 / 10.79 / 11.25 | 1.51 | 1.88 | 5.18 | 7.99 | 28 | 3.35 | 7% | 62% |
| f4_h0/BASEPLUS_V3 | VP | 100 | 112 | 1.124 | 0.89 | 8.65 / 8.78 / 11.21 / 13.01 | 1.75 | 1.81 | 5.25 | 11.14 | 28 | 4.37 | 2% | 63% |
| f4_h0/BASEPLUS_V3 | RP | 10 | 22.01 | 2.201 | 0.45 | 16.79 / 16.61 / 19.54 / 19.59 | 8.78 | 2.03 | 5.89 | 15.42 | 28 | 3.12 | 6% | 21% |
| f4_h0/BASEPLUS_V3 | RP | 100 | 201 | 2.011 | 0.50 | 15.91 / 15.86 / 18.75 / 21.90 | 8.21 | 1.99 | 5.85 | 21.03 | 28 | 3.89 | 1% | 23% |
| f4_h120/BASE | MA | 10 | 2.79 | 0.279 | 3.59 | 0.87 / 1.21 / 2.14 / 3.45 | 0.10 | 0.22 | 0.54 | 0.88 | 1 | 1.26 | 46% | 78% |
| f4_h120/BASE | MA | 100 | 17.41 | 0.174 | 5.74 | 0.88 / 1.15 / 1.60 / 5.79 | 0.10 | 0.22 | 0.53 | 1.23 | 1 | 1.31 | 17% | 76% |
| f4_h120/BASE | MACD | 10 | 4.70 | 0.470 | 2.13 | 1.73 / 2.37 / 4.65 / 5.57 | 0.47 | 0.28 | 0.72 | 1.71 | 2 | 1.35 | 37% | 60% |
| f4_h120/BASE | MACD | 100 | 25.95 | 0.260 | 3.85 | 1.43 / 1.95 / 3.91 / 7.67 | 0.31 | 0.31 | 0.74 | 2.15 | 2 | 1.40 | 6% | 59% |
| f4_h120/BASE | BB | 10 | 4.38 | 0.438 | 2.29 | 0.99 / 1.86 / 4.34 / 4.80 | 0.21 | 0.18 | 0.45 | 1.13 | 1 | 1.24 | 47% | 86% |
| f4_h120/BASE | BB | 100 | 21.98 | 0.220 | 4.55 | 0.95 / 1.47 / 3.13 / 6.00 | 0.19 | 0.18 | 0.48 | 1.52 | 1 | 1.29 | 16% | 86% |
| f4_h120/BASE | KC | 10 | 4.38 | 0.438 | 2.28 | 1.15 / 1.78 / 3.42 / 4.81 | 0.32 | 0.19 | 0.46 | 1.17 | 1 | 1.35 | 49% | 83% |
| f4_h120/BASE | KC | 100 | 21.87 | 0.219 | 4.57 | 1.09 / 1.59 / 3.44 / 5.54 | 0.25 | 0.19 | 0.48 | 1.62 | 1 | 1.42 | 9% | 82% |
| f4_h120/BASE | ADX | 10 | 6.17 | 0.617 | 1.62 | 2.84 / 3.34 / 6.16 / 6.97 | 1.45 | 0.32 | 0.91 | 2.99 | 5 | 1.70 | 32% | 68% |
| f4_h120/BASE | ADX | 100 | 42.10 | 0.421 | 2.38 | 2.49 / 3.13 / 5.84 / 8.63 | 1.17 | 0.33 | 0.84 | 3.97 | 5 | 1.93 | 7% | 70% |
| f4_h120/BASE | STOCH | 10 | 7.52 | 0.752 | 1.33 | 1.03 / 1.94 / 3.21 / 8.24 | 0.33 | 0.19 | 0.47 | 0.98 | 1 | 1.34 | 68% | 80% |
| f4_h120/BASE | STOCH | 100 | 20.36 | 0.204 | 4.91 | 1.01 / 1.50 / 2.70 / 8.34 | 0.30 | 0.18 | 0.48 | 1.64 | 1 | 1.41 | 8% | 86% |
| f4_h120/BASE | CHAIKIN | 10 | 2.42 | 0.242 | 4.13 | 1.31 / 1.63 / 2.93 / 3.37 | 0.28 | 0.19 | 0.65 | 1.44 | 2 | 1.28 | 16% | 69% |
| f4_h120/BASE | CHAIKIN | 100 | 21.20 | 0.212 | 4.72 | 1.26 / 1.65 / 2.93 / 6.15 | 0.25 | 0.19 | 0.68 | 1.92 | 2 | 1.39 | 3% | 76% |
| f4_h120/BASE | VP | 10 | 8.49 | 0.849 | 1.18 | 5.88 / 6.09 / 7.17 / 8.52 | 1.55 | 1.15 | 3.25 | 5.51 | 28 | 2.90 | 10% | 51% |
| f4_h120/BASE | VP | 100 | 79.95 | 0.799 | 1.25 | 6.09 / 6.21 / 8.19 / 9.88 | 1.74 | 1.10 | 3.23 | 8.04 | 28 | 3.86 | 3% | 47% |
| f4_h120/BASE | RP | 10 | 18.07 | 1.807 | 0.55 | 13.83 / 13.89 / 16.71 / 17.03 | 8.89 | 1.22 | 3.81 | 13.85 | 28 | 2.95 | 4% | 7% |
| f4_h120/BASE | RP | 100 | 160 | 1.597 | 0.63 | 12.68 / 12.60 / 16.09 / 17.88 | 8.20 | 1.08 | 3.30 | 17.66 | 28 | 3.43 | 1% | 7% |
| f4_h120/BASEPLUS_V3 | MA | 10 | 2.88 | 0.288 | 3.47 | 0.80 / 1.21 / 2.21 / 3.75 | 0.09 | 0.16 | 0.50 | 0.83 | 1 | 1.12 | 48% | 81% |
| f4_h120/BASEPLUS_V3 | MA | 100 | 17.41 | 0.174 | 5.74 | 0.80 / 1.14 / 1.56 / 5.92 | 0.10 | 0.17 | 0.52 | 1.20 | 1 | 1.23 | 18% | 81% |
| f4_h120/BASEPLUS_V3 | MACD | 10 | 4.86 | 0.486 | 2.06 | 1.74 / 2.42 / 4.69 / 5.90 | 0.51 | 0.23 | 0.67 | 1.74 | 2 | 1.32 | 38% | 68% |
| f4_h120/BASEPLUS_V3 | MACD | 100 | 26.68 | 0.267 | 3.75 | 1.51 / 1.97 / 3.99 / 7.94 | 0.32 | 0.29 | 0.68 | 2.15 | 2 | 1.41 | 8% | 66% |
| f4_h120/BASEPLUS_V3 | BB | 10 | 4.47 | 0.447 | 2.24 | 0.81 / 1.80 / 4.23 / 4.89 | 0.21 | 0.15 | 0.45 | 1.00 | 1 | 1.23 | 50% | 98% |
| f4_h120/BASEPLUS_V3 | BB | 100 | 21.63 | 0.216 | 4.62 | 0.89 / 1.42 / 3.14 / 5.90 | 0.20 | 0.15 | 0.48 | 1.46 | 1 | 1.28 | 18% | 96% |
| f4_h120/BASEPLUS_V3 | KC | 10 | 4.44 | 0.444 | 2.25 | 0.94 / 1.68 / 3.17 / 4.86 | 0.33 | 0.15 | 0.45 | 1.04 | 1 | 1.34 | 53% | 98% |
| f4_h120/BASEPLUS_V3 | KC | 100 | 21.27 | 0.213 | 4.70 | 1.00 / 1.53 / 3.46 / 5.67 | 0.25 | 0.15 | 0.47 | 1.62 | 1 | 1.40 | 10% | 93% |
| f4_h120/BASEPLUS_V3 | ADX | 10 | 6.27 | 0.627 | 1.60 | 2.83 / 3.33 / 6.28 / 6.94 | 1.45 | 0.27 | 0.82 | 2.91 | 5 | 1.76 | 34% | 76% |
| f4_h120/BASEPLUS_V3 | ADX | 100 | 43.07 | 0.431 | 2.32 | 2.47 / 3.20 / 5.96 / 8.62 | 1.17 | 0.29 | 0.84 | 4.24 | 5 | 1.90 | 7% | 75% |
| f4_h120/BASEPLUS_V3 | STOCH | 10 | 7.48 | 0.748 | 1.34 | 0.98 / 1.90 / 3.34 / 8.10 | 0.33 | 0.16 | 0.50 | 0.99 | 1 | 1.31 | 68% | 91% |
| f4_h120/BASEPLUS_V3 | STOCH | 100 | 19.59 | 0.196 | 5.10 | 0.97 / 1.43 / 2.72 / 8.09 | 0.29 | 0.15 | 0.47 | 1.54 | 1 | 1.39 | 8% | 93% |
| f4_h120/BASEPLUS_V3 | CHAIKIN | 10 | 2.41 | 0.241 | 4.15 | 1.17 / 1.59 / 2.86 / 3.34 | 0.30 | 0.20 | 0.63 | 1.41 | 2 | 1.31 | 17% | 80% |
| f4_h120/BASEPLUS_V3 | CHAIKIN | 100 | 20.79 | 0.208 | 4.81 | 1.16 / 1.61 / 2.75 / 6.21 | 0.24 | 0.19 | 0.64 | 1.88 | 2 | 1.37 | 3% | 82% |
| f4_h120/BASEPLUS_V3 | VP | 10 | 8.30 | 0.830 | 1.20 | 5.72 / 6.04 / 7.16 / 8.56 | 1.54 | 1.15 | 3.18 | 5.62 | 28 | 2.89 | 9% | 57% |
| f4_h120/BASEPLUS_V3 | VP | 100 | 79.22 | 0.792 | 1.26 | 6.09 / 6.15 / 8.09 / 9.77 | 1.73 | 1.10 | 3.18 | 7.97 | 28 | 3.89 | 3% | 55% |
| f4_h120/BASEPLUS_V3 | RP | 10 | 17.25 | 1.725 | 0.58 | 13.19 / 13.18 / 16.14 / 16.26 | 8.80 | 1.09 | 3.32 | 13.28 | 28 | 2.69 | 4% | 12% |
| f4_h120/BASEPLUS_V3 | RP | 100 | 162 | 1.616 | 0.62 | 12.90 / 12.73 / 16.20 / 18.34 | 8.57 | 1.06 | 3.31 | 17.71 | 28 | 3.47 | 1% | 13% |

„drzewa z kontroli” to udział drzew korekty kandydata odtworzonych dokładnie z kontroli, bo żadna kolumna Z nie wygrała podziału. Dla słabych lub przesuniętych zestawów to dokładna oszczędność obliczeń (wynik bitowo równy v3).

## 5. Jeden wątek a 8 workerów (próba 10, BASE)

| Przypadek | Gen. | 1 worker: ściennie / ocena | 8 workerów: ściennie / ocena | przyspieszenie |
| --- | --- | --- | --- | --- |
| f4_h0/BASE | MA | 15.95 / 1.595 | 3.09 / 0.309 | 5.2× |
| f4_h0/BASE | MACD | 29.50 / 2.950 | 4.99 / 0.499 | 5.9× |
| f4_h0/BASE | BB | 23.77 / 2.377 | 4.75 / 0.475 | 5.0× |
| f4_h0/BASE | KC | 21.07 / 2.107 | 4.58 / 0.458 | 4.6× |
| f4_h0/BASE | ADX | 41.40 / 4.140 | 6.62 / 0.662 | 6.3× |
| f4_h0/BASE | STOCH | 22.24 / 2.224 | 7.36 / 0.736 | 3.0× |
| f4_h0/BASE | CHAIKIN | 20.30 / 2.030 | 3.12 / 0.312 | 6.5× |
| f4_h0/BASE | VP | 74.75 / 7.475 | 11.24 / 1.124 | 6.6× |
| f4_h0/BASE | RP | 105 / 10.503 | 18.83 / 1.883 | 5.6× |
| f4_h120/BASE | MA | 10.64 / 1.064 | 2.79 / 0.279 | 3.8× |
| f4_h120/BASE | MACD | 23.06 / 2.306 | 4.70 / 0.470 | 4.9× |
| f4_h120/BASE | BB | 17.93 / 1.793 | 4.38 / 0.438 | 4.1× |
| f4_h120/BASE | KC | 16.79 / 1.679 | 4.38 / 0.438 | 3.8× |
| f4_h120/BASE | ADX | 33.77 / 3.377 | 6.17 / 0.617 | 5.5× |
| f4_h120/BASE | STOCH | 18.36 / 1.836 | 7.52 / 0.752 | 2.4× |
| f4_h120/BASE | CHAIKIN | 15.38 / 1.538 | 2.42 / 0.242 | 6.4× |
| f4_h120/BASE | VP | 56.80 / 5.680 | 8.49 / 0.849 | 6.7× |
| f4_h120/BASE | RP | 90.82 / 9.082 | 18.07 / 1.807 | 5.0× |

## 6. Skalowanie liczby workerów (f4_h0, BASE, próba 10)

| Gen. | 1 | 4 | 8 | 12 | 16 | [s / ocena] |
| --- | --- | --- | --- | --- | --- | --- |
| MA | 1.595 | 0.407 | 0.309 | 0.352 | 0.369 | |
| ADX | 4.140 | 1.107 | 0.662 | 0.743 | 0.765 | |
| VP | 7.475 | 1.945 | 1.124 | 1.104 | 1.125 | |
| RP | 10.503 | 2.676 | 1.883 | 2.000 | 1.973 | |

Wniosek o liczbie workerów jest w §8. Próba 10 jest krótka: końcówka partii (mniej zadań niż workerów) zaniża zysk przy 12–16 workerach. Rdzenie wydajnościowe i energooszczędne mają różną szybkość.

## 7. Korzyść cache (f4_h0, BASE, próba 10)

| Gen. | zimno [s] | z Z w pamięci (bez generatora) [s] | oszczędność | cache wyniku (trafienia / czas) | wyniki identyczne | rozmiar Z [MB] |
| --- | --- | --- | --- | --- | --- | --- |
| MA | 2.98 | 1.99 | 33% | 10 / 0.01 ms | True | 57 |
| MACD | 4.83 | 2.36 | 51% | 10 / 0.01 ms | True | 114 |
| BB | 4.59 | 1.91 | 58% | 10 / 0.00 ms | True | 57 |
| KC | 4.41 | 1.91 | 57% | 10 / 0.00 ms | True | 57 |
| ADX | 6.50 | 3.10 | 52% | 10 / 0.01 ms | True | 286 |
| STOCH | 7.42 | 1.91 | 74% | 10 / 0.01 ms | True | 57 |
| CHAIKIN | 3.11 | 2.44 | 21% | 10 / 0.00 ms | True | 114 |
| VP | 11.18 | 8.69 | 22% | 10 / 0.01 ms | True | 1602 |
| RP | 19.40 | 8.81 | 55% | 10 / 0.01 ms | True | 1602 |

Cache Z oszczędza tylko czas generatora; cztery oceny i tak trzeba policzyć. Cache wyniku (ten sam zakres: Oracle, BASE+, referencja, metryka, przesunięcia) eliminuje ocenę całkowicie; w badaniu metod używam go tylko w obrębie jednego study (duplikaty kanoniczne).

## 8. Kolejność: od najdroższego do najtańszego

Reguła (zapisana w configu przed analizą jakości): koszt = czas ścienny próby 100 / 100 przy 8 workerach. Dla każdego generatora liczę medianę z czterech przypadków (2 Oracle × BASE/BASE+), sortuję malejąco, a remisy rozstrzyga stały identyfikator generatora.

| Pozycja | Gen. | f4_h0/BASE | f4_h0/BASEPLUS_V3 | f4_h120/BASE | f4_h120/BASEPLUS_V3 | mediana [s/ocena] |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | RP | 1.836 | 2.011 | 1.597 | 1.616 | **1.726** |
| 2 | VP | 1.081 | 1.124 | 0.799 | 0.792 | **0.940** |
| 3 | ADX | 0.526 | 0.533 | 0.421 | 0.431 | **0.478** |
| 4 | MACD | 0.334 | 0.362 | 0.260 | 0.267 | **0.300** |
| 5 | CHAIKIN | 0.295 | 0.298 | 0.212 | 0.208 | **0.254** |
| 6 | KC | 0.283 | 0.280 | 0.219 | 0.213 | **0.249** |
| 7 | BB | 0.288 | 0.276 | 0.220 | 0.216 | **0.248** |
| 8 | STOCH | 0.264 | 0.262 | 0.204 | 0.196 | **0.233** |
| 9 | MA | 0.238 | 0.253 | 0.174 | 0.174 | **0.206** |

Kolejność w poszczególnych przypadkach:

- f4_h0/BASE: RP > VP > ADX > MACD > CHAIKIN > BB > KC > STOCH > MA
- f4_h0/BASEPLUS_V3: RP > VP > ADX > MACD > CHAIKIN > KC > BB > STOCH > MA
- f4_h120/BASE: RP > VP > ADX > MACD > BB > KC > CHAIKIN > STOCH > MA
- f4_h120/BASEPLUS_V3: RP > VP > ADX > MACD > BB > KC > CHAIKIN > STOCH > MA

Stabilność: pozycje w przypadkach: RP 1–1, VP 2–2, ADX 3–3, MACD 4–4, CHAIKIN 5–7, KC 6–7, BB 5–7, STOCH 8–8, MA 9–9. Niestabilne (przesunięcie ≥ 2 pozycji między przypadkami): CHAIKIN, BB; kolejność tych generatorów to wariant, a nie precyzyjny ranking. Wariant alternatywny: kolejność z przypadków BASE+ (bliższa późniejszym etapom).

## 9. Budżety konfiguracji przy podobnym czasie na generator (propozycje, nie polecenie uruchomienia)

n(T) = (T − przygotowanie etapu − jedna ocena potwierdzenia) / (c + o). c = zmierzony koszt jednej ukończonej oceny przy równoległym wykonaniu (próba 100); o = czas proponowania i aktualizacji optymalizatora na ocenę, zmierzony w porównaniu metod dla metody rekomendowanej (mediana); przygotowanie = I/O + BASE+ + kody X + kontrola + ślad (F0 z cache). Podstawą jest przepustowość, nie suma czasów workerów.

**BASE** (n konfiguracji na generator; mediana z obu Oracle'i):

| Gen. | c [s] | o [s] | 10 min | 30 min | 60 min | RSS [GB] |
| --- | --- | --- | --- | --- | --- | --- |
| RP | 1.716 | 0.000 | 347 | 1050 | 2104 | 3.73 |
| VP | 0.940 | 0.000 | 647 | 1953 | 3912 | 4.19 |
| ADX | 0.473 | 0.000 | 1274 | 3841 | 7691 | 1.93 |
| MACD | 0.297 | 0.000 | 2040 | 6148 | 12310 | 1.40 |
| CHAIKIN | 0.254 | 0.000 | 2416 | 7279 | 14574 | 1.39 |
| KC | 0.251 | 0.000 | 2417 | 7283 | 14582 | 1.42 |
| BB | 0.254 | 0.000 | 2390 | 7200 | 14416 | 1.29 |
| STOCH | 0.234 | 0.000 | 2595 | 7819 | 15654 | 1.41 |
| MA | 0.206 | 0.000 | 2966 | 8937 | 17894 | 1.31 |

**BASEPLUS_V3** (n konfiguracji na generator; mediana z obu Oracle'i):

| Gen. | c [s] | o [s] | 10 min | 30 min | 60 min | RSS [GB] |
| --- | --- | --- | --- | --- | --- | --- |
| RP | 1.814 | 0.000 | 324 | 993 | 1998 | 3.89 |
| VP | 0.958 | 0.000 | 626 | 1917 | 3854 | 4.37 |
| ADX | 0.482 | 0.000 | 1222 | 3740 | 7518 | 2.08 |
| MACD | 0.314 | 0.000 | 1898 | 5805 | 11665 | 1.52 |
| CHAIKIN | 0.253 | 0.000 | 2382 | 7282 | 14632 | 1.49 |
| KC | 0.246 | 0.000 | 2413 | 7380 | 14831 | 1.53 |
| BB | 0.246 | 0.000 | 2403 | 7350 | 14770 | 1.41 |
| STOCH | 0.229 | 0.000 | 2600 | 7950 | 15974 | 1.49 |
| MA | 0.213 | 0.000 | 2830 | 8649 | 17378 | 1.36 |

Czas całej sekwencji 9 generatorów ≈ 9·T + przygotowania 9 etapów (6.99 s mediana na etap, z F0 z cache; zimne F0 dla nowego BASE+ kosztuje dodatkowo czas z §2). Wychodzi około 1 h 30 min, 4 h 30 min lub 9 h na Oracle'a dla T = 10/30/60 min, przy 8 workerach i RAM jak w kolumnie RSS. Dla 25 Oracle'i to 25× więcej przy pracy sekwencyjnej. Tańsze generatory dostają więcej konfiguracji wyłącznie z mierzonego kosztu; nie dodaję mnożnika „każdy następny dwa razy więcej”. W rzeczywistym fitowaniu BASE+ rośnie, a koszt oceny rośnie z liczbą kolumn X (różnica BASE → BASE+ w §4). Prognozę etapu można zaktualizować z jego BASE+; zmianę trzeba zapisać, a cel optymalizacji pozostaje bez zmian.
