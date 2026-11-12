# Studenci per Oracle — plan i kosztorys (protokół student_family_refit_v1)

Receptura: GRU__W16__L (szerokość 456, 2 warstwy). Właściwe Oracle'e: 24, kontrola CONST_FLAT: f0_h0. Końcowe fity: 24.
Foldy: 9 (pierwsza walidacja 2025-11-04T00:00:00Z, ostatnia ['2026-07-02T00:00:00Z', '2026-08-01T00:00:00Z']).
Koszt solvera: 7.47e-08 s / (warstwa × wiersz) (mediana referencji foldów f4_h120); GPU: 22.5 µs / (wiersz × epoka) GRU W16 L etapu 1 (57 cech).

| Oracle | rola | cechy | parametry | ref. foldów brak / 18 | szac. CPU foldów | ref. developmentu | ref. holdoutu | kalibracja |
|---|---|---:|---:|---:|---:|---|---|---|
| f0_h0 | CONST_FLAT | 15 | — | 18 | 0.0 min | cache/reuse | reuse | CONST_FLAT (no network) |
| f4_h120 | ORACLE | 57 | 2031179 | 0 | 0.0 min | cache/reuse | reuse | reuse stage-1 curves if fully compatible |
| f0.25_h0 | ORACLE | 44 | 2013395 | 18 | 0.5 min | cache/reuse | reuse | new 9-fold common calibration |
| funl_h0 | ORACLE | 80 | 2062643 | 18 | 0.6 min | cache/reuse | reuse | new 9-fold common calibration |
| funl_h12 | ORACLE | 71 | 2050331 | 18 | 0.6 min | cache/reuse | reuse | new 9-fold common calibration |
| funl_h120 | ORACLE | 36 | 2002451 | 18 | 0.6 min | cache/reuse | reuse | new 9-fold common calibration |
| funl_h240 | ORACLE | 16 | 1975091 | 18 | 0.6 min | cache/reuse | reuse | new 9-fold common calibration |
| funl_h30 | ORACLE | 86 | 2070851 | 18 | 0.6 min | cache/reuse | reuse | new 9-fold common calibration |
| funl_h480 | ORACLE | 71 | 2050331 | 18 | 0.6 min | cache/reuse | reuse | new 9-fold common calibration |
| funl_h5 | ORACLE | 23 | 1984667 | 18 | 0.6 min | cache/reuse | reuse | new 9-fold common calibration |
| funl_h60 | ORACLE | 17 | 1976459 | 18 | 0.6 min | cache/reuse | reuse | new 9-fold common calibration |
| f0.5_h0 | ORACLE | 43 | 2012027 | 18 | 1.0 min | cache/reuse | reuse | new 9-fold common calibration |
| f1_h0 | ORACLE | 43 | 2012027 | 18 | 2.0 min | cache/reuse | reuse | new 9-fold common calibration |
| f1_h30 | ORACLE | 44 | 2013395 | 18 | 2.0 min | cache/reuse | reuse | new 9-fold common calibration |
| f2_h0 | ORACLE | 44 | 2013395 | 18 | 4.1 min | cache/reuse | reuse | new 9-fold common calibration |
| f2.37_h30 | ORACLE | 48 | 2018867 | 18 | 4.9 min | cache/reuse | reuse | new 9-fold common calibration |
| f4_h0 | ORACLE | 47 | 2017499 | 18 | 8.2 min | cache/reuse | reuse | new 9-fold common calibration |
| f5.64_h30 | ORACLE | 76 | 2057171 | 18 | 11.5 min | cache/reuse | reuse | new 9-fold common calibration |
| f6.01_h120 | ORACLE | 48 | 2018867 | 18 | 12.3 min | cache/reuse | reuse | new 9-fold common calibration |
| f8_h0 | ORACLE | 43 | 2012027 | 18 | 16.4 min | cache/reuse | reuse | new 9-fold common calibration |
| f13.4_h30 | ORACLE | 46 | 2016131 | 18 | 27.4 min | cache/reuse | reuse | new 9-fold common calibration |
| f16_h0 | ORACLE | 80 | 2062643 | 18 | 32.8 min | cache/reuse | reuse | new 9-fold common calibration |
| f32_h0 | ORACLE | 70 | 2048963 | 18 | 65.5 min | cache/reuse | reuse | new 9-fold common calibration |
| f64_h0 | ORACLE | 81 | 2064011 | 18 | 131.1 min | cache/reuse | reuse | new 9-fold common calibration |
| f97.4_h0 | ORACLE | 87 | 2072219 | 18 | 199.5 min | LICZYĆ (43 min) | LICZYĆ w fazie B (1.5 min) | new 9-fold common calibration |

CPU (przed treningiem GPU danego Oracle'a, nigdy równolegle): referencje foldów ≈ 8.74 h, development ≈ 0.72 h; faza B (holdout) ≈ 1.5 min.

| scenariusz GPU | nowe modele foldów | nowe epoki foldów | czas GPU |
|---|---:|---:|---:|
| stop_after_4_select_1 | 207 | 828 | 2.46 h |
| stop_after_6_select_3 | 207 | 1242 | 3.84 h |
| cap_15 | 207 | 3105 | 10.36 h |

Scenariusze: wspólny stopping po 4 epokach z wyborem 1 (jak f4_h120), po 6 z wyborem 3, pułap 15 (15 epok kalibracji i 15 epok końcowego fitu). Liczba cech zmienia głównie projekcję wejścia GRU — koszt przeskalowany tylko liczbą wierszy. Szacunek, nie limit czasu.
