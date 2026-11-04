# Korekta epsilon: względna utrata logarytmicznego wzrostu (`relative_log_growth_v2`)

Run: `configs/oracle_epsilon_v2.json` (hash `229b4ab6e61630a8`), wyniki `data/results/oracle_v1/family/full/615f4b7bd27e989d_6a7e67a71486a96b/epsilon_relative_log_growth_v2/` (poza gitem). Okres: pełny zakres `2025-03-22T10:48:00Z` → `2026-11-03T00:00:00Z` (D = 590.55 doby), dane `market-2_parser2.0_cls2.1` (hash `615f4b7bd27e989d`), kod rodziny `6a7e67a71486a96b`. Hindsight: Oracle zna całą przyszłość okresu; to nie jest wynik OOS ani możliwy wynik handlu.

Korekta zmienia wyłącznie znaczenie epsilon i to, co od niego zależy (progi, maski, świadkowie). f, h_min, kapitalizacja, koszty, wykonanie, optimum E* tej samej pary, ścieżki referencyjne i wartości Q są te same co w commicie `473d0e6` (odczytane, nie przeliczane). Historyczny raport v1: [oracle_family_characterization.md](oracle_family_characterization.md).

## 1. Definicja

| | v1 `terminal_equity_fraction_v1` (historyczna) | v2 `relative_log_growth_v2` (bieżąca) |
|---|---|---|
| wielkość | G = log(E_terminal) − log(E_initial), E_initial = 10 000 USDC na początku całego okresu | to samo |
| próg | G_min = G* + log1p(−ε) ⇔ E ≥ (1−ε)·E* | **G_min = (1−ε)·G*** |
| zakres | 0 ≤ ε < 1 | 0 ≤ ε ≤ 1 (ε = 1: G ≥ 0, czyli E ≥ E_initial; punkt kontrolny) |
| znaczenie ε | dopuszczalna utrata części **końcowego kapitału** wobec E* | dopuszczalna utrata części **optymalnego wzrostu logarytmicznego** G* |
| siatka | 0, 0.001, 0.01, 0.05 | 0, 0.01, 0.05, 0.1, 0.25, 1 (pilot + kontrola ε = 1; konfigurowalne, nie wybór docelowy) |

ε nie jest procentem USDC, stopą zwrotu, punktem procentowym ani tolerancją pojedynczej transakcji. Optimum się nie zmienia (log rośnie ściśle). Próg jest ustalany raz na ścieżkę z G* **tej samej pary (f, h_min)**; akcja jest dopuszczalna ⇔ legalna i `Q_log(s,a) = log(Q_terminal) − log(E_initial) ≥ G_min` (E_initial okresu, nie bieżący kapitał stanu; `delta_log` względem „czekaj/utrzymuj” to inna wielkość). Tolerancja arytmetyczna: 1e-09 w jednostkach log (względnie 1e-09 kapitału), osobno od ε; maski liczone z dokładnych wartości solvera, tolerancja tylko dla wyników replayu.

Ta sama liczba ε oznacza w v2 inną utratę kapitału zależnie od G* (`1 − exp(−ε·G*)` względem E*, nie względem E_initial): przy G* = 145, ε = 0,10 zachowujemy 90% wzrostu (G ≥ 130,5, nadal ≈ 4,5e56× kapitału początkowego), choć to 99,99995% mniej niż E*; przy G* = log 2 to 6,70% E*. Nie ma jednej konwersji starej siatki na nową.

## 2. Progi v2 dla wszystkich 24 par + kontroli (pełny zakres)

Dla punktów `EXACT` próg jest liczbą; dla `BOUNDS_ONLY` przedziałem [c·L*, c·U*] (c = 1−ε) — dolna granica L* to wykonalna ścieżka z replayem, górna U* to optimum unlimited przy tym samym h_min; żadna z nich nie jest optimum pary. Kolumna v1 pokazuje stary próg przy ε = 0,05 dla porównania.

| punkt | status | G* lub [L*, U*] | v1 ε=0,05 | v2 ε=0.01 | v2 ε=0.05 | v2 ε=0.1 | v2 ε=0.25 | v2 ε=1 |
|---|---|---|---|---|---|---|---|---|
| f0_h0 | TRIVIAL_FLAT | 0.000 (degeneracja G*=0) | -0.051 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| f0.25_h0 | EXACT | 11.673 | 11.622 | 11.556 | 11.090 | 10.506 | 8.755 | 0.000 |
| f0.5_h0 | EXACT | 16.653 | 16.602 | 16.487 | 15.820 | 14.988 | 12.490 | 0.000 |
| f1_h0 | EXACT | 23.440 | 23.388 | 23.205 | 22.268 | 21.096 | 17.580 | 0.000 |
| f1_h30 | EXACT | 23.424 | 23.373 | 23.190 | 22.253 | 21.081 | 17.568 | 0.000 |
| f2_h0 | EXACT | 32.650 | 32.599 | 32.324 | 31.018 | 29.385 | 24.488 | 0.000 |
| f2.37_h30 | EXACT | 35.195 | 35.144 | 34.843 | 33.435 | 31.676 | 26.396 | 0.000 |
| f4_h0 | EXACT | 45.114 | 45.063 | 44.663 | 42.858 | 40.603 | 33.836 | 0.000 |
| f4_h120 | EXACT | 41.776 | 41.725 | 41.358 | 39.687 | 37.598 | 31.332 | 0.000 |
| f5.64_h30 | EXACT | 51.683 | 51.632 | 51.166 | 49.099 | 46.515 | 38.762 | 0.000 |
| f6.01_h120 | EXACT | 47.356 | 47.304 | 46.882 | 44.988 | 42.620 | 35.517 | 0.000 |
| f8_h0 | EXACT | 61.384 | 61.332 | 60.770 | 58.314 | 55.245 | 46.038 | 0.000 |
| f13.4_h30 | EXACT | 71.593 | 71.542 | 70.877 | 68.014 | 64.434 | 53.695 | 0.000 |
| f16_h0 | EXACT | 81.787 | 81.736 | 80.970 | 77.698 | 73.609 | 61.341 | 0.000 |
| f32_h0 | EXACT | 105.775 | 105.724 | 104.717 | 100.486 | 95.197 | 79.331 | 0.000 |
| f64_h0 | BOUNDS_ONLY | [110.853, 145.355] | [110.802, 145.303] | [109.74, 143.90] | [105.31, 138.09] | [99.77, 130.82] | [83.14, 109.02] | [0.00, 0.00] |
| f97.4_h0 | BOUNDS_ONLY | [127.558, 145.355] | [127.507, 145.303] | [126.28, 143.90] | [121.18, 138.09] | [114.80, 130.82] | [95.67, 109.02] | [0.00, 0.00] |
| funl_h0 | EXACT | 145.355 | 145.303 | 143.901 | 138.087 | 130.819 | 109.016 | 0.000 |
| funl_h5 | EXACT | 131.162 | 131.110 | 129.850 | 124.604 | 118.045 | 98.371 | 0.000 |
| funl_h12 | EXACT | 110.853 | 110.802 | 109.745 | 105.310 | 99.768 | 83.140 | 0.000 |
| funl_h30 | EXACT | 85.190 | 85.139 | 84.338 | 80.930 | 76.671 | 63.892 | 0.000 |
| funl_h60 | EXACT | 66.468 | 66.416 | 65.803 | 63.144 | 59.821 | 49.851 | 0.000 |
| funl_h120 | EXACT | 50.466 | 50.415 | 49.961 | 47.943 | 45.419 | 37.849 | 0.000 |
| funl_h240 | EXACT | 37.388 | 37.336 | 37.014 | 35.518 | 33.649 | 28.041 | 0.000 |
| funl_h480 | EXACT | 27.755 | 27.703 | 27.477 | 26.367 | 24.979 | 20.816 | 0.000 |

f0 (FLAT) ma G* = 0: próg 0 dla każdego ε (oznaczona degeneracja, bez dzielenia przez G*).

## 3. Policzone kompletne ścieżki rodziny wobec zbiorów v2 (wszystkie pary, bez próbkowania stanów)

Kandydaci = wszystkie ścieżki zapisane w pełnym runie (optima `EXACT`, ścieżki dolnych granic `BOUNDS_ONLY`, FLAT), które są legalne dla pary docelowej (sprawdzone na transakcjach: N ≤ K, każdy hold ≥ h_eff) — wynik G z replayu. Dla `EXACT` status jest binarny (ACCEPTED/REJECTED względem dokładnego progu); dla `BOUNDS_ONLY` pełny rozkład ACCEPTED / REJECTED / UNRESOLVED, a UNRESOLVED nie jest wliczane do odrzuconych. To nie jest pełny zbiór ścieżek near-optimal, tylko te policzone w rodzinie.

| para docelowa | status | legalnych policzonych ścieżek | ε=0 A/R/U | ε=0.01 A/R/U | ε=0.05 A/R/U | ε=0.1 A/R/U | ε=0.25 A/R/U | ε=1 A/R/U |
|---|---|---|---|---|---|---|---|---|
| f0_h0 | TRIVIAL_FLAT | 1 | 1/0/0 | 1/0/0 | 1/0/0 | 1/0/0 | 1/0/0 | 1/0/0 |
| f0.25_h0 | EXACT | 2 | 1/1/0 | 1/1/0 | 1/1/0 | 1/1/0 | 1/1/0 | 2/0/0 |
| f0.5_h0 | EXACT | 3 | 1/2/0 | 1/2/0 | 1/2/0 | 1/2/0 | 1/2/0 | 3/0/0 |
| f1_h0 | EXACT | 5 | 1/4/0 | 2/3/0 | 2/3/0 | 2/3/0 | 2/3/0 | 5/0/0 |
| f1_h30 | EXACT | 4 | 1/3/0 | 1/3/0 | 1/3/0 | 1/3/0 | 1/3/0 | 4/0/0 |
| f2_h0 | EXACT | 6 | 1/5/0 | 1/5/0 | 1/5/0 | 1/5/0 | 1/5/0 | 6/0/0 |
| f2.37_h30 | EXACT | 6 | 1/5/0 | 1/5/0 | 1/5/0 | 1/5/0 | 2/4/0 | 6/0/0 |
| f4_h0 | EXACT | 10 | 1/9/0 | 1/9/0 | 1/9/0 | 2/8/0 | 3/7/0 | 10/0/0 |
| f4_h120 | EXACT | 3 | 1/2/0 | 1/2/0 | 1/2/0 | 1/2/0 | 1/2/0 | 3/0/0 |
| f5.64_h30 | EXACT | 9 | 1/8/0 | 1/8/0 | 1/8/0 | 1/8/0 | 2/7/0 | 9/0/0 |
| f6.01_h120 | EXACT | 5 | 1/4/0 | 1/4/0 | 1/4/0 | 1/4/0 | 3/2/0 | 5/0/0 |
| f8_h0 | EXACT | 14 | 1/13/0 | 1/13/0 | 1/13/0 | 1/13/0 | 3/11/0 | 14/0/0 |
| f13.4_h30 | EXACT | 12 | 1/11/0 | 1/11/0 | 1/11/0 | 1/11/0 | 1/11/0 | 12/0/0 |
| f16_h0 | EXACT | 17 | 1/16/0 | 1/16/0 | 1/16/0 | 1/16/0 | 3/14/0 | 17/0/0 |
| f32_h0 | EXACT | 20 | 1/19/0 | 1/19/0 | 1/19/0 | 1/19/0 | 3/17/0 | 20/0/0 |
| f64_h0 | BOUNDS_ONLY | 22 | 0/20/2 | 0/20/2 | 0/19/3 | 0/19/3 | 2/18/2 | 22/0/0 |
| f97.4_h0 | BOUNDS_ONLY | 23 | 0/22/1 | 0/22/1 | 0/22/1 | 0/22/1 | 3/19/1 | 23/0/0 |
| funl_h0 | EXACT | 25 | 1/24/0 | 1/24/0 | 1/24/0 | 2/23/0 | 5/20/0 | 25/0/0 |
| funl_h5 | EXACT | 18 | 1/17/0 | 1/17/0 | 2/16/0 | 2/16/0 | 4/14/0 | 18/0/0 |
| funl_h12 | EXACT | 16 | 2/14/0 | 2/14/0 | 2/14/0 | 2/14/0 | 3/13/0 | 16/0/0 |
| funl_h30 | EXACT | 14 | 1/13/0 | 1/13/0 | 1/13/0 | 1/13/0 | 3/11/0 | 14/0/0 |
| funl_h60 | EXACT | 9 | 1/8/0 | 1/8/0 | 1/8/0 | 1/8/0 | 2/7/0 | 9/0/0 |
| funl_h120 | EXACT | 6 | 1/5/0 | 1/5/0 | 1/5/0 | 2/4/0 | 3/3/0 | 6/0/0 |
| funl_h240 | EXACT | 3 | 1/2/0 | 1/2/0 | 1/2/0 | 1/2/0 | 1/2/0 | 3/0/0 |
| funl_h480 | EXACT | 2 | 1/1/0 | 1/1/0 | 1/1/0 | 1/1/0 | 1/1/0 | 2/0/0 |

**f64_h0** (L* = 110.853039, U* = 145.354516): najlepsza legalna policzona ścieżka `f64_h0` (lower-bound path, G = 110.853039); ε=0: UNRESOLVED; ε=0.01: UNRESOLVED; ε=0.05: UNRESOLVED; ε=0.1: UNRESOLVED; ε=0.25: ACCEPTED; ε=1: ACCEPTED. Pozostałe policzone ścieżki mają G ≤ L*, więc ich status nie jest lepszy niż tej ścieżki. ε względem tej ścieżki (`reference_kind=feasible_lower_bound`) nie jest tolerancją względem dowiedzionego optimum i nie jest tu raportowane jako takie.

**f97.4_h0** (L* = 127.558032, U* = 145.354516): najlepsza legalna policzona ścieżka `f97.4_h0` (lower-bound path, G = 127.558032); ε=0: UNRESOLVED; ε=0.01: UNRESOLVED; ε=0.05: UNRESOLVED; ε=0.1: UNRESOLVED; ε=0.25: ACCEPTED; ε=1: ACCEPTED. Pozostałe policzone ścieżki mają G ≤ L*, więc ich status nie jest lepszy niż tej ścieżki. ε względem tej ścieżki (`reference_kind=feasible_lower_bound`) nie jest tolerancją względem dowiedzionego optimum i nie jest tu raportowane jako takie.

## 4. Próbkowany audyt Q: maski v1 i v2

Ponownie użyte: 153 wiersze akcji w 51 stanach (5 konfiguracji `EXACT`), z przeliczonego audytu (stany poza referencją tam, gdzie pozycja lub wejście faktycznie różni się od referencji). Plan przewidywał 5 × 12 = 60 stanów; stan poza referencją nie powstaje, gdy w chwili odstępstwa nie ma legalnej alternatywy (min_hold) — f0.25_h0: 12 stanów / 36 wierszy, f1_h30: 12 stanów / 36 wierszy, funl_h0: 12 stanów / 36 wierszy, funl_h120: 7 stanów / 21 wierszy, funl_h480: 8 stanów / 24 wierszy. To próbka kontrolna solvera, nie pełne drzewo stanów ani charakterystyka wszystkich par. Q każdego wiersza był już sprawdzony replayem (|replay/Q − 1| ≤ 1,1e-13); `log_Q` z audytu = log(Q) − log(E_initial) sprawdzone dla każdego wiersza.

Alternatywy = legalne akcje inne niż akcja ścieżki w danym stanie. Liczby dopuszczalnych — **w próbce**.

Ostatnia kolumna: E/E* na progu = exp(G_min − G*) (v1: 1 − ε; v2: exp(−ε·G*)) — jaka część końcowego kapitału optimum zostaje na granicy zbioru; to nie jest strata względem E_initial.

| konf. | G* | alternatyw (ref / poza ref) | jedn. | ε | G_min | dopuszczalnych (ref / poza ref) | E/E* na progu |
|---|---|---|---|---|---|---|---|
| funl_h0 | 145.355 | 12 / 12 | v1 | 0 | 145.3545 | 0 / 0 | 1.000e+00 |
| funl_h0 | 145.355 | 12 / 12 | v1 | 0.001 | 145.3535 | 4 / 2 | 9.990e-01 |
| funl_h0 | 145.355 | 12 / 12 | v1 | 0.01 | 145.3445 | 12 / 11 | 9.900e-01 |
| funl_h0 | 145.355 | 12 / 12 | v1 | 0.05 | 145.3032 | 12 / 12 | 9.500e-01 |
| funl_h0 | 145.355 | 12 / 12 | v2 | 0 | 145.3545 | 0 / 0 | 1.000e+00 |
| funl_h0 | 145.355 | 12 / 12 | v2 | 0.01 | 143.9010 | 12 / 12 | 2.337e-01 |
| funl_h0 | 145.355 | 12 / 12 | v2 | 0.05 | 138.0868 | 12 / 12 | 6.977e-04 |
| funl_h0 | 145.355 | 12 / 12 | v2 | 0.1 | 130.8191 | 12 / 12 | 4.868e-07 |
| funl_h0 | 145.355 | 12 / 12 | v2 | 0.25 | 109.0159 | 12 / 12 | 1.653e-16 |
| funl_h0 | 145.355 | 12 / 12 | v2 | 1 | 0.0000 | 12 / 12 | 7.470e-64 |
| funl_h120 | 50.466 | 4 / 2 | v1 | 0 | 50.4660 | 0 / 0 | 1.000e+00 |
| funl_h120 | 50.466 | 4 / 2 | v1 | 0.001 | 50.4650 | 0 / 2 | 9.990e-01 |
| funl_h120 | 50.466 | 4 / 2 | v1 | 0.01 | 50.4559 | 3 / 2 | 9.900e-01 |
| funl_h120 | 50.466 | 4 / 2 | v1 | 0.05 | 50.4147 | 4 / 2 | 9.500e-01 |
| funl_h120 | 50.466 | 4 / 2 | v2 | 0 | 50.4660 | 0 / 0 | 1.000e+00 |
| funl_h120 | 50.466 | 4 / 2 | v2 | 0.01 | 49.9613 | 4 / 2 | 6.037e-01 |
| funl_h120 | 50.466 | 4 / 2 | v2 | 0.05 | 47.9427 | 4 / 2 | 8.019e-02 |
| funl_h120 | 50.466 | 4 / 2 | v2 | 0.1 | 45.4194 | 4 / 2 | 6.431e-03 |
| funl_h120 | 50.466 | 4 / 2 | v2 | 0.25 | 37.8495 | 4 / 2 | 3.317e-06 |
| funl_h120 | 50.466 | 4 / 2 | v2 | 1 | 0.0000 | 4 / 2 | 1.210e-22 |
| funl_h480 | 27.755 | 8 / 4 | v1 | 0 | 27.7547 | 0 / 0 | 1.000e+00 |
| funl_h480 | 27.755 | 8 / 4 | v1 | 0.001 | 27.7537 | 0 / 0 | 9.990e-01 |
| funl_h480 | 27.755 | 8 / 4 | v1 | 0.01 | 27.7447 | 5 / 2 | 9.900e-01 |
| funl_h480 | 27.755 | 8 / 4 | v1 | 0.05 | 27.7034 | 8 / 4 | 9.500e-01 |
| funl_h480 | 27.755 | 8 / 4 | v2 | 0 | 27.7547 | 0 / 0 | 1.000e+00 |
| funl_h480 | 27.755 | 8 / 4 | v2 | 0.01 | 27.4772 | 8 / 4 | 7.576e-01 |
| funl_h480 | 27.755 | 8 / 4 | v2 | 0.05 | 26.3670 | 8 / 4 | 2.496e-01 |
| funl_h480 | 27.755 | 8 / 4 | v2 | 0.1 | 24.9792 | 8 / 4 | 6.232e-02 |
| funl_h480 | 27.755 | 8 / 4 | v2 | 0.25 | 20.8160 | 8 / 4 | 9.696e-04 |
| funl_h480 | 27.755 | 8 / 4 | v2 | 1 | 0.0000 | 8 / 4 | 8.837e-13 |
| f0.25_h0 | 11.673 | 12 / 12 | v1 | 0 | 11.6732 | 0 / 0 | 1.000e+00 |
| f0.25_h0 | 11.673 | 12 / 12 | v1 | 0.001 | 11.6722 | 0 / 0 | 9.990e-01 |
| f0.25_h0 | 11.673 | 12 / 12 | v1 | 0.01 | 11.6631 | 0 / 0 | 9.900e-01 |
| f0.25_h0 | 11.673 | 12 / 12 | v1 | 0.05 | 11.6219 | 8 / 7 | 9.500e-01 |
| f0.25_h0 | 11.673 | 12 / 12 | v2 | 0 | 11.6732 | 0 / 0 | 1.000e+00 |
| f0.25_h0 | 11.673 | 12 / 12 | v2 | 0.01 | 11.5564 | 12 / 12 | 8.898e-01 |
| f0.25_h0 | 11.673 | 12 / 12 | v2 | 0.05 | 11.0895 | 12 / 12 | 5.579e-01 |
| f0.25_h0 | 11.673 | 12 / 12 | v2 | 0.1 | 10.5058 | 12 / 12 | 3.112e-01 |
| f0.25_h0 | 11.673 | 12 / 12 | v2 | 0.25 | 8.7549 | 12 / 12 | 5.403e-02 |
| f0.25_h0 | 11.673 | 12 / 12 | v2 | 1 | 0.0000 | 12 / 12 | 8.519e-06 |
| f1_h30 | 23.424 | 12 / 12 | v1 | 0 | 23.4238 | 0 / 0 | 1.000e+00 |
| f1_h30 | 23.424 | 12 / 12 | v1 | 0.001 | 23.4228 | 0 / 0 | 9.990e-01 |
| f1_h30 | 23.424 | 12 / 12 | v1 | 0.01 | 23.4138 | 3 / 2 | 9.900e-01 |
| f1_h30 | 23.424 | 12 / 12 | v1 | 0.05 | 23.3725 | 12 / 12 | 9.500e-01 |
| f1_h30 | 23.424 | 12 / 12 | v2 | 0 | 23.4238 | 0 / 0 | 1.000e+00 |
| f1_h30 | 23.424 | 12 / 12 | v2 | 0.01 | 23.1896 | 12 / 12 | 7.912e-01 |
| f1_h30 | 23.424 | 12 / 12 | v2 | 0.05 | 22.2526 | 12 / 12 | 3.100e-01 |
| f1_h30 | 23.424 | 12 / 12 | v2 | 0.1 | 21.0814 | 12 / 12 | 9.610e-02 |
| f1_h30 | 23.424 | 12 / 12 | v2 | 0.25 | 17.5679 | 12 / 12 | 2.863e-03 |
| f1_h30 | 23.424 | 12 / 12 | v2 | 1 | 0.0000 | 12 / 12 | 6.717e-11 |

**ε wymagane do wejścia akcji do zbioru v2** (`(G* − Q_log)/G*`, dokładne G*; tylko zbadane stany, więc najmniejsza wartość nie jest dokładnym minimum dla pary):

| konf. | alternatyw | remisy z optimum (≤ tol) | min | mediana | maks | > 1 (niedopuszczalne dla żadnego ε) |
|---|---|---|---|---|---|---|
| f0.25_h0 | 24 | 0 | 2.132e-03 | 3.876e-03 | 8.219e-03 | 0 |
| f1_h30 | 24 | 0 | 1.280e-04 | 7.345e-04 | 1.948e-03 | 0 |
| funl_h0 | 24 | 0 | 2.693e-06 | 8.832e-06 | 7.526e-05 | 0 |
| funl_h120 | 6 | 0 | 1.496e-05 | 4.954e-05 | 2.944e-04 | 0 |
| funl_h480 | 12 | 0 | 7.057e-05 | 2.786e-04 | 1.489e-03 | 0 |

**Rozdzielczość siatki v2 w tej próbce:** największe ε wymagane przez pojedyncze odstępstwo to 8.22e-03, a najmniejsze dodatnie ε pilota to 0.01. Dla ε ≥ 0.01 wszystkie zbadane legalne alternatywy są dopuszczalne, więc maski i świadkowie W1 są w próbce identyczne dla całej dodatniej siatki pilota; różnice między konfiguracjami leżą przy ε rzędu 1e-6–1e-2 (tabela wyżej). Dotyczy pojedynczych odstępstw w zbadanych stanach — nie całych ścieżek z wieloma odstępstwami ani pełnego drzewa (w §3 optima innych par wchodzą do zbiorów zwykle dopiero przy ε = 0,1–0,25; wyjątki to ścieżki prawie lub całkowicie identyczne, np. f1_h30 w zbiorze f1_h0 już przy ε = 0,01). Siatki nie zmieniono po fakcie.


## 5. Świadkowie W1/W2 (reguła z configu, każdy przez pełny replay)

W1 = dopuszczalne pojedyncze odstępstwo w stanach referencji z najmniejszym Q; W2 = drugie odstępstwo na ścieżce W1 w późniejszych zbadanych decyzjach wobec **tego samego** G_min. To deterministyczne przykłady dopuszczalnych alternatyw, nie nowe Oracle'e ani dowód łatwiejszej nauki.

**v2 (bieżąca):**

| konf. | ε | G_min | świadek | akcja@decyzja | G replay | utracona część G* | utrata kapitału vs E* | próg (dokł. / tol) | f/h_min |
|---|---|---|---|---|---|---|---|---|---|
| funl_h0 | 0 | 145.3545 | none among audited reference alternatives | — | — | — | — | — | — |
| funl_h0 | 0.01 | 143.9010 | W1 | reverse@824878 | 145.352279 | 0.0015% | 0.22% | tak / tak | OK |
| funl_h0 | 0.01 | 143.9010 | W2: none | — | — | — | — | — | — |
| funl_h0 | 0.05 | 138.0868 | W1 | reverse@824878 | 145.352279 | 0.0015% | 0.22% | tak / tak | OK |
| funl_h0 | 0.05 | 138.0868 | W2: none | — | — | — | — | — | — |
| funl_h0 | 0.1 | 130.8191 | W1 | reverse@824878 | 145.352279 | 0.0015% | 0.22% | tak / tak | OK |
| funl_h0 | 0.1 | 130.8191 | W2: none | — | — | — | — | — | — |
| funl_h0 | 0.25 | 109.0159 | W1 | reverse@824878 | 145.352279 | 0.0015% | 0.22% | tak / tak | OK |
| funl_h0 | 0.25 | 109.0159 | W2: none | — | — | — | — | — | — |
| funl_h0 | 1 | 0.0000 | W1 | reverse@824878 | 145.352279 | 0.0015% | 0.22% | tak / tak | OK |
| funl_h0 | 1 | 0.0000 | W2: none | — | — | — | — | — | — |
| funl_h120 | 0 | 50.4660 | none among audited reference alternatives | — | — | — | — | — | — |
| funl_h120 | 0.01 | 49.9613 | W1 | reverse@85038 | 50.451093 | 0.0294% | 1.47% | tak / tak | OK |
| funl_h120 | 0.01 | 49.9613 | W2 (po reverse@85038) | reverse@765350 | 50.447476 | 0.0366% | 1.83% | tak / tak | OK |
| funl_h120 | 0.05 | 47.9427 | W1 | reverse@85038 | 50.451093 | 0.0294% | 1.47% | tak / tak | OK |
| funl_h120 | 0.05 | 47.9427 | W2 (po reverse@85038) | reverse@765350 | 50.447476 | 0.0366% | 1.83% | tak / tak | OK |
| funl_h120 | 0.1 | 45.4194 | W1 | reverse@85038 | 50.451093 | 0.0294% | 1.47% | tak / tak | OK |
| funl_h120 | 0.1 | 45.4194 | W2 (po reverse@85038) | reverse@765350 | 50.447476 | 0.0366% | 1.83% | tak / tak | OK |
| funl_h120 | 0.25 | 37.8495 | W1 | reverse@85038 | 50.451093 | 0.0294% | 1.47% | tak / tak | OK |
| funl_h120 | 0.25 | 37.8495 | W2 (po reverse@85038) | reverse@765350 | 50.447476 | 0.0366% | 1.83% | tak / tak | OK |
| funl_h120 | 1 | 0.0000 | W1 | reverse@85038 | 50.451093 | 0.0294% | 1.47% | tak / tak | OK |
| funl_h120 | 1 | 0.0000 | W2 (po reverse@85038) | reverse@765350 | 50.447476 | 0.0366% | 1.83% | tak / tak | OK |
| funl_h480 | 0 | 27.7547 | none among audited reference alternatives | — | — | — | — | — | — |
| funl_h480 | 0.01 | 27.4772 | W1 | open_short@425194 | 27.735838 | 0.0680% | 1.87% | tak / tak | OK |
| funl_h480 | 0.01 | 27.4772 | W2 (po open_short@425194) | open_long@824878 | 27.720451 | 0.1234% | 3.37% | tak / tak | OK |
| funl_h480 | 0.05 | 26.3670 | W1 | open_short@425194 | 27.735838 | 0.0680% | 1.87% | tak / tak | OK |
| funl_h480 | 0.05 | 26.3670 | W2 (po open_short@425194) | open_long@824878 | 27.720451 | 0.1234% | 3.37% | tak / tak | OK |
| funl_h480 | 0.1 | 24.9792 | W1 | open_short@425194 | 27.735838 | 0.0680% | 1.87% | tak / tak | OK |
| funl_h480 | 0.1 | 24.9792 | W2 (po open_short@425194) | open_long@824878 | 27.720451 | 0.1234% | 3.37% | tak / tak | OK |
| funl_h480 | 0.25 | 20.8160 | W1 | open_short@425194 | 27.735838 | 0.0680% | 1.87% | tak / tak | OK |
| funl_h480 | 0.25 | 20.8160 | W2 (po open_short@425194) | open_long@824878 | 27.720451 | 0.1234% | 3.37% | tak / tak | OK |
| funl_h480 | 1 | 0.0000 | W1 | open_short@425194 | 27.735838 | 0.0680% | 1.87% | tak / tak | OK |
| funl_h480 | 1 | 0.0000 | W2 (po open_short@425194) | open_long@824878 | 27.720451 | 0.1234% | 3.37% | tak / tak | OK |
| f0.25_h0 | 0 | 11.6732 | none among audited reference alternatives | — | — | — | — | — | — |
| f0.25_h0 | 0.01 | 11.5564 | W1 | reverse@85038 | 11.603140 | 0.5999% | 6.76% | tak / tak | OK |
| f0.25_h0 | 0.01 | 11.5564 | W2 (po reverse@85038) | reverse@255116 | 11.556516 | 0.9993% | 11.01% | tak / tak | OK |
| f0.25_h0 | 0.05 | 11.0895 | W1 | reverse@85038 | 11.603140 | 0.5999% | 6.76% | tak / tak | OK |
| f0.25_h0 | 0.05 | 11.0895 | W2 (po reverse@85038) | reverse@765350 | 11.533206 | 1.1990% | 13.06% | tak / tak | OK |
| f0.25_h0 | 0.1 | 10.5058 | W1 | reverse@85038 | 11.603140 | 0.5999% | 6.76% | tak / tak | OK |
| f0.25_h0 | 0.1 | 10.5058 | W2 (po reverse@85038) | reverse@765350 | 11.533206 | 1.1990% | 13.06% | tak / tak | OK |
| f0.25_h0 | 0.25 | 8.7549 | W1 | reverse@85038 | 11.603140 | 0.5999% | 6.76% | tak / tak | OK |
| f0.25_h0 | 0.25 | 8.7549 | W2 (po reverse@85038) | reverse@765350 | 11.533206 | 1.1990% | 13.06% | tak / tak | OK |
| f0.25_h0 | 1 | 0.0000 | W1 | reverse@85038 | 11.603140 | 0.5999% | 6.76% | tak / tak | OK |
| f0.25_h0 | 1 | 0.0000 | W2 (po reverse@85038) | reverse@765350 | 11.533206 | 1.1990% | 13.06% | tak / tak | OK |
| f1_h30 | 0 | 23.4238 | none among audited reference alternatives | — | — | — | — | — | — |
| f1_h30 | 0.01 | 23.1896 | W1 | reverse@255116 | 23.391543 | 0.1378% | 3.18% | tak / tak | OK |
| f1_h30 | 0.01 | 23.1896 | W2 (po reverse@255116) | reverse@425194 | 23.365214 | 0.2502% | 5.69% | tak / tak | OK |
| f1_h30 | 0.05 | 22.2526 | W1 | reverse@255116 | 23.391543 | 0.1378% | 3.18% | tak / tak | OK |
| f1_h30 | 0.05 | 22.2526 | W2 (po reverse@255116) | reverse@425194 | 23.365214 | 0.2502% | 5.69% | tak / tak | OK |
| f1_h30 | 0.1 | 21.0814 | W1 | reverse@255116 | 23.391543 | 0.1378% | 3.18% | tak / tak | OK |
| f1_h30 | 0.1 | 21.0814 | W2 (po reverse@255116) | reverse@425194 | 23.365214 | 0.2502% | 5.69% | tak / tak | OK |
| f1_h30 | 0.25 | 17.5679 | W1 | reverse@255116 | 23.391543 | 0.1378% | 3.18% | tak / tak | OK |
| f1_h30 | 0.25 | 17.5679 | W2 (po reverse@255116) | reverse@425194 | 23.365214 | 0.2502% | 5.69% | tak / tak | OK |
| f1_h30 | 1 | 0.0000 | W1 | reverse@255116 | 23.391543 | 0.1378% | 3.18% | tak / tak | OK |
| f1_h30 | 1 | 0.0000 | W2 (po reverse@255116) | reverse@425194 | 23.365214 | 0.2502% | 5.69% | tak / tak | OK |

**v1 (historyczna, commit `473d0e6`, bez zmian):**

| konf. | ε (v1) | świadek | akcja@decyzja | utrata kapitału vs E* | luka log | próg | f/h_min |
|---|---|---|---|---|---|---|---|
| funl_h0 | 0 | none among audited reference alternatives | — | — | — | — | — |
| funl_h0 | 0.001 | W1 | close@765350 | 0.09% | -8.998e-04 | tak | OK |
| funl_h0 | 0.001 | W2: none | — | — | — | — | — |
| funl_h0 | 0.01 | W1 | reverse@824878 | 0.22% | -2.237e-03 | tak | OK |
| funl_h0 | 0.01 | W2: none | — | — | — | — | — |
| funl_h0 | 0.05 | W1 | reverse@824878 | 0.22% | -2.237e-03 | tak | OK |
| funl_h0 | 0.05 | W2: none | — | — | — | — | — |
| funl_h120 | 0 | none among audited reference alternatives | — | — | — | — | — |
| funl_h120 | 0.001 | none among audited reference alternatives | — | — | — | — | — |
| funl_h120 | 0.01 | W1 | close@85038 | 0.69% | -6.936e-03 | tak | OK |
| funl_h120 | 0.01 | W2 | close@765350 | 0.83% | -8.319e-03 | tak | OK |
| funl_h120 | 0.05 | W1 | reverse@85038 | 1.47% | -1.486e-02 | tak | OK |
| funl_h120 | 0.05 | W2 | reverse@765350 | 1.83% | -1.848e-02 | tak | OK |
| funl_h480 | 0 | none among audited reference alternatives | — | — | — | — | — |
| funl_h480 | 0.001 | none among audited reference alternatives | — | — | — | — | — |
| funl_h480 | 0.01 | W1 | reverse@255116 | 0.78% | -7.841e-03 | tak | OK |
| funl_h480 | 0.01 | W2 | open_short@824878 | 0.98% | -9.800e-03 | tak | OK |
| funl_h480 | 0.05 | W1 | open_short@425194 | 1.87% | -1.887e-02 | tak | OK |
| funl_h480 | 0.05 | W2 | open_long@824878 | 3.37% | -3.426e-02 | tak | OK |
| f0.25_h0 | 0 | none among audited reference alternatives | — | — | — | — | — |
| f0.25_h0 | 0.001 | none among audited reference alternatives | — | — | — | — | — |
| f0.25_h0 | 0.01 | none among audited reference alternatives | — | — | — | — | — |
| f0.25_h0 | 0.05 | W1 | reverse@595272 | 4.90% | -5.022e-02 | tak | OK |
| f0.25_h0 | 0.05 | W2: none | — | — | — | — | — |
| f1_h30 | 0 | none among audited reference alternatives | — | — | — | — | — |
| f1_h30 | 0.001 | none among audited reference alternatives | — | — | — | — | — |
| f1_h30 | 0.01 | W1 | close@765350 | 0.98% | -9.829e-03 | tak | OK |
| f1_h30 | 0.01 | W2: none | — | — | — | — | — |
| f1_h30 | 0.05 | W1 | reverse@255116 | 3.18% | -3.227e-02 | tak | OK |
| f1_h30 | 0.05 | W2 | reverse@824878 | 4.73% | -4.849e-02 | tak | OK |

## 6. Reguła lokalna a globalna

Kontrola starej jednostki: 8 przypadków v1 (akcja w ε względem najlepszej akcji własnego stanu, ale Q < E_min po wcześniejszym odstępstwie W1) — zachowane bez zmian. Ponowna klasyfikacja tych samych wartości Q w v2 (ε wymagane = (G* − Q_log)/G*):

| konf. | ε v1 | 1. odstępstwo | akcja@decyzja | utrata globalna v1 | Q_log | ε wymagane v2 | v2 ε=0 | v2 ε=0.01 | v2 ε=0.05 | v2 ε=0.1 | v2 ε=0.25 | v2 ε=1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| funl_h120 | 0.01 | close@85038 | reverse@765350 | 1.05% | 50.45540 | 2.091e-04 | odrzuc. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. |
| funl_h480 | 0.01 | reverse@255116 | open_long@425194 | 1.05% | 27.74417 | 3.797e-04 | odrzuc. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. |
| f0.25_h0 | 0.05 | reverse@595272 | close@765350 | 8.15% | 11.58819 | 7.279e-03 | odrzuc. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. |
| f0.25_h0 | 0.05 | reverse@595272 | close@824878 | 7.76% | 11.59238 | 6.921e-03 | odrzuc. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. |
| f1_h30 | 0.01 | close@765350 | close@824878 | 1.80% | 23.40570 | 7.735e-04 | odrzuc. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. |
| f1_h30 | 0.05 | reverse@255116 | reverse@425194 | 5.69% | 23.36521 | 2.502e-03 | odrzuc. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. |
| f1_h30 | 0.05 | reverse@255116 | reverse@595272 | 5.67% | 23.36546 | 2.492e-03 | odrzuc. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. |
| f1_h30 | 0.05 | reverse@255116 | reverse@765350 | 5.00% | 23.37248 | 2.192e-03 | odrzuc. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. | dopuszcz. |

Nowe wykrycia w v2 (reguła odnawiana `Q_log ≥ (1−ε)·max Q_log` w stanie po W1, a globalnie Q_log < G_min): 4 — f0.25_h0 ε=0.01. Liczba nie musi równać się ośmiu z v1: inne progi dają innych świadków W1 i inne stany po odstępstwie.

## 7. Co wykorzystano, co przeliczono, zasoby, ograniczenia

- **Wykorzystane bez przeliczania:** 24 punkty + kontrola pełnego zakresu (optima, granice, ścieżki, replay), 153 wiersze Q audytu, 8 przypadków lokalnych/globalnych v1. Pliki źródłowe (sha256/16): `audit_funl_h0.json` 183551f8885dc7e7, `audit_funl_h120.json` b25ed73ef5d69b9e, `audit_funl_h480.json` f7b8d66de680d0bf, `audit_f0.25_h0.json` f03f36ea705649d3, `audit_f1_h30.json` 9c931864c461f780. Jednostka v1 źródła wynika z zapisanego kontraktu (`configs/oracle_family.json` v1.0) i pól E_min w plikach — nie zgadywana.
- **Przeliczone:** maski v1/v2, ε wymagane, progi wszystkich par, klasyfikacja policzonych ścieżek, świadkowie v2 (zapytania Q tylko w stanach W1 i późniejszych stanach audytu na ścieżce W1; Q stanu W1 porównany bit w bit z audytem), replay każdego świadka.
- **Czas / zasoby:** 4.8 min (z wczytaniem danych), szczyt RAM 3.2 GB, 14 wątków Numba; nowe wyniki: 0.08 MB w `epsilon_relative_log_growth_v2/`; stare pliki nienadpisane.
- **Pochodzenie:** full-range points and the re-run Q audit (off-reference states where position or entry differ) were written with family code hash 6a7e67a71486a96b = the current hash; the calibration directory key 83014e76cf223ba4 is the hash at the start of the calibration run (definition of the hashed file list changed during the run, solver logic unchanged; 7 points re-solved bit-identical, final_code_reverification.json). This correction reads only the full-range artefacts; no calibration cache is reused.
- **Ograniczenia:** audyt Q jest próbką (5 konfiguracji `EXACT`, 51 stanów); punkty `BOUNDS_ONLY` (f64, f97.4) nie mają audytu Q — dla nich tylko przedziały progów i statusy policzonych ścieżek; nie liczono dokładnych optimów f64/f97.4 ani 15 propozycji 2. rundy zagęszczania. Wartości ε pilota nie są doborem docelowych parametrów.
- **Testy:** `tests/test_oracle_epsilon.py` 14/14 (12 kontroli instrukcji; test 12 na danych tego runu), `tests/test_oracle_family.py` 15/15, pełny `pytest` — wszystkie zaliczone przy commicie korekty.
- **Odtworzenie:** `.\scripts\run_oracle_epsilon_v2.ps1` (testy → `python -m hlhist oracle-epsilon --stage run` → `--stage report`); stary run: `.\scripts\run_oracle_family.ps1` (v1, bez zmian).
