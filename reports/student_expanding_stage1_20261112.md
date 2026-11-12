# Student z rynku — expanding, etap 1: 4 konfiguracje × 9 foldów (2026-11-12)

Protokół `student_expanding_v1` ([kontrakt §11](../docs/student_expanding_performance_contract.md)), config `configs/student_expanding_v1.json` (`stages.stage1`), instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE1_EXPANDING_20261112.md` v1. Wyniki: `data/results/students/expanding/compare/stage1_20261112/` (`plan.json`, `config_snapshot.json`, `comparison.json`, `times.json`, `fold*/<model>/train.json`, `best.pt` / `last.pt` — wagi poza Git). Tabela maszynowa: [student_expanding_stage1_20261112.csv](student_expanding_stage1_20261112.csv).

Kod etapu: commit `1d97ac8deb8318a957437440920094073bdcb26c` (gałąź `perf/polars-numba`, zmiany w śledzonych plikach przy starcie: 0); config sha256 `1dae5628e1b0ac8d…`; uruchomień (wznowień) procesu: 1.

**Status: COMPLETE — 36/36 fitów.** Lider etapu 1 jest liderem tylko wśród tych czterech konfiguracji; to nie jest zwycięzca całego porównania. Kampania zatrzymana po raporcie: bez etapu 2, refitu, holdoutu, PnL i rodziny.

## 1. Zastrzeżenia

- Etap nie czytał holdoutu (2026-08-01 …): tylko siatka developmentu (`DevGrid`, `load_base(dev_only=True)`).
- Specyfikację BASE+ f4_h120 (57 kolumn) wybrano wcześniej na developmencie zawierającym te bloki walidacji: to porównanie sieci na zamrożonym zestawie cech, **nie** niezależna walidacja całej selekcji cech.
- Holdout był historycznie oglądany i nie staje się ponownie ślepym testem.
- Dziewięć foldów ma wspólny początek treningu — nie są to niezależne historie; zdarzeń nie łączono przez granice foldów (każdy blok walidacji osobno, od FLAT).
- J = 0,5·L_position + 0,5·(1 − F1_TOL5); PnL nie był liczony ani używany.

## 2. Modele i wejścia

| model | historia | parametry | szerokość | wejście `forward(x)` |
|---|---:|---:|---:|---|
| MLP__W1__L | 1 min | 1 981 955 | 344 | okno rynku (B, 1, 57): 15 BASE + VP 36 + ADX 5 + KC 1 |
| TCN__W16__L | 16 min | 2 021 107 | 328 | okno rynku (B, 16, 57): 15 BASE + VP 36 + ADX 5 + KC 1 |
| GRU__W16__L | 16 min | 2 031 179 | 456 | okno rynku (B, 16, 57): 15 BASE + VP 36 + ADX 5 + KC 1 |
| TRANSFORMER__W16__L | 16 min | 1 988 227 | 200 | okno rynku (B, 16, 57): 15 BASE + VP 36 + ADX 5 + KC 1 |

Brak parametrów / stanu Oracle'a, konta, pozycji, budżetu i poprzednich predykcji. Etykiety: pozycja referencji f4_h120 (mtm_v2) po fillu na open t+1; referencja treningowa każdego foldu zna przyszłość tylko do końca treningu foldu, walidacyjna liczona osobno na bloku od FLAT.

## 3. Ranking (średnie J walidacji po 9 foldach)

| # | model | średnie J | sd | min | max | śr. L_position | śr. F1_TOL5 | parametry |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | GRU__W16__L | **0.7725** | 0.0089 | 0.7624 | 0.7900 | 0.5578 | 0.0129 | 2 031 179 |
| 2 | TRANSFORMER__W16__L | **0.7753** | 0.0071 | 0.7633 | 0.7879 | 0.5666 | 0.0159 | 1 988 227 |
| 3 | MLP__W1__L | **0.7763** | 0.0076 | 0.7654 | 0.7906 | 0.5636 | 0.0110 | 1 981 955 |
| 4 | TCN__W16__L | **0.7830** | 0.0115 | 0.7619 | 0.7987 | 0.5831 | 0.0172 | 2 021 107 |

Reguła remisów (bez zmian): niższe średnie L_position → wyższe średnie F1_TOL5 → mniej parametrów → krótsze okno → stabilny identyfikator.

### Obserwacje (fakty z artefaktów, bez nowych prób)

- Różnica średniego J lidera i drugiej konfiguracji: 0.0029 przy sd po foldach 0.0089 / 0.0071; liczba foldów wygranych: GRU__W16__L 5, TRANSFORMER__W16__L 2, MLP__W1__L 1, TCN__W16__L 1. Foldy mają wspólny początek treningu, więc nie są niezależnymi powtórzeniami — różnic nie należy czytać jako testu istotności.
- Najlepsza epoka = 1 w 23 z 36 fitów; strata treningowa spada szybko (np. ~0,62 → ~0,13 w 4 epokach), a J walidacji zwykle rośnie od 2. epoki — przeuczenie względem bloku walidacji pojawia się wcześnie. Zatrzymanie po 1. epoce oznacza też, że harmonogram LR (warm-up 5 % z 15 epok, cosinus) był wtedy jeszcze na początku; to cecha zatwierdzonej procedury, nie zmieniano jej.
- F1_TOL5 jest bliskie zera dla wszystkich (śr. 0.0110 … 0.0172): modele zmieniają pozycję 11–36× częściej niż referencja (precision 0.002–0.014), więc J ≈ 0,5·L_position + ~0,5 i ranking wyznacza głównie L_position.

## 4. J po foldach (okresy walidacji)

| fold | walidacja (UTC) | MLP__W1__L | TCN__W16__L | GRU__W16__L | TRANSFORMER__W16__L | najlepszy w foldzie |
|---:|---|---:|---:|---:|---:|---|
| 0 | 2025-11-04 → 2025-12-04 | 0.7756 | 0.7987 | 0.7668 | 0.7765 | GRU__W16__L |
| 1 | 2025-12-04 → 2026-01-03 | 0.7741 | 0.7809 | 0.7796 | 0.7757 | MLP__W1__L |
| 2 | 2026-01-03 → 2026-02-02 | 0.7679 | 0.7619 | 0.7624 | 0.7699 | TCN__W16__L |
| 3 | 2026-02-02 → 2026-03-04 | 0.7654 | 0.7708 | 0.7625 | 0.7633 | GRU__W16__L |
| 4 | 2026-03-04 → 2026-04-03 | 0.7754 | 0.7846 | 0.7698 | 0.7757 | GRU__W16__L |
| 5 | 2026-04-03 → 2026-05-03 | 0.7785 | 0.7848 | 0.7778 | 0.7828 | GRU__W16__L |
| 6 | 2026-05-03 → 2026-06-02 | 0.7906 | 0.7949 | 0.7900 | 0.7879 | TRANSFORMER__W16__L |
| 7 | 2026-06-02 → 2026-07-02 | 0.7758 | 0.7796 | 0.7736 | 0.7716 | TRANSFORMER__W16__L |
| 8 | 2026-07-02 → 2026-08-01 | 0.7836 | 0.7906 | 0.7697 | 0.7746 | GRU__W16__L |

## 5. Wszystkie pary model × fold

Zmiany pozycji TOL5: trafione / pominięte / dodatkowe względem referencji walidacji; błędne minuty = dokładna liczba minut z inną pozycją niż referencja (z wierszy bloku). L_position to błąd zbalansowany po klasach referencji (średnia z błędów FLAT / LONG / SHORT; rzadki FLAT waży tyle co LONG), dlatego nie równa się udziałowi błędnych minut.

| fold | model | J | L_pos | F1 | prec | rec | zm. ref / pred | traf. / pom. / dod. | błędne min / wiersze | najl. ep. | epoki | powód | czas |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | MLP__W1__L | 0.7756 | 0.5609 | 0.0098 | 0.005 | 0.149 | 148 / 4360 | 22 / 126 / 4338 | 15 718 / 43 200 | 1 | 4 | patience 3 exhausted | 0.3 min |
| 0 | TCN__W16__L | 0.7987 | 0.6072 | 0.0097 | 0.005 | 0.095 | 148 / 2732 | 14 / 134 / 2718 | 19 390 / 43 200 | 1 | 4 | patience 3 exhausted | 0.7 min |
| 0 | GRU__W16__L | 0.7668 | 0.5456 | 0.0119 | 0.006 | 0.074 | 148 / 1697 | 11 / 137 / 1686 | 14 694 / 43 200 | 1 | 4 | patience 3 exhausted | 0.4 min |
| 0 | TRANSFORMER__W16__L | 0.7765 | 0.5595 | 0.0066 | 0.003 | 0.061 | 148 / 2597 | 9 / 139 / 2588 | 15 633 / 43 200 | 1 | 4 | patience 3 exhausted | 0.9 min |
| 1 | MLP__W1__L | 0.7741 | 0.5576 | 0.0094 | 0.005 | 0.162 | 142 / 4742 | 23 / 119 / 4719 | 15 078 / 43 200 | 1 | 4 | patience 3 exhausted | 0.3 min |
| 1 | TCN__W16__L | 0.7809 | 0.5863 | 0.0245 | 0.013 | 0.197 | 142 / 2141 | 28 / 114 / 2113 | 16 977 / 43 200 | 3 | 6 | patience 3 exhausted | 1.2 min |
| 1 | GRU__W16__L | 0.7796 | 0.5697 | 0.0105 | 0.006 | 0.077 | 142 / 1961 | 11 / 131 / 1950 | 16 017 / 43 200 | 1 | 4 | patience 3 exhausted | 0.5 min |
| 1 | TRANSFORMER__W16__L | 0.7757 | 0.5679 | 0.0166 | 0.009 | 0.141 | 142 / 2269 | 20 / 122 / 2249 | 15 693 / 43 200 | 2 | 5 | patience 3 exhausted | 1.3 min |
| 2 | MLP__W1__L | 0.7679 | 0.5487 | 0.0129 | 0.007 | 0.207 | 140 / 4339 | 29 / 111 / 4310 | 16 218 / 43 200 | 1 | 4 | patience 3 exhausted | 0.4 min |
| 2 | TCN__W16__L | 0.7619 | 0.5446 | 0.0207 | 0.011 | 0.186 | 140 / 2367 | 26 / 114 / 2341 | 15 947 / 43 200 | 1 | 4 | patience 3 exhausted | 0.9 min |
| 2 | GRU__W16__L | 0.7624 | 0.5361 | 0.0113 | 0.006 | 0.071 | 140 / 1625 | 10 / 130 / 1615 | 14 350 / 43 200 | 1 | 4 | patience 3 exhausted | 0.6 min |
| 2 | TRANSFORMER__W16__L | 0.7699 | 0.5538 | 0.0140 | 0.007 | 0.129 | 140 / 2439 | 18 / 122 / 2421 | 15 932 / 43 200 | 1 | 4 | patience 3 exhausted | 1.2 min |
| 3 | MLP__W1__L | 0.7654 | 0.5412 | 0.0105 | 0.005 | 0.191 | 136 / 4839 | 26 / 110 / 4813 | 14 121 / 43 200 | 1 | 4 | patience 3 exhausted | 0.4 min |
| 3 | TCN__W16__L | 0.7708 | 0.5579 | 0.0162 | 0.008 | 0.191 | 136 / 3070 | 26 / 110 / 3044 | 15 728 / 43 200 | 1 | 4 | patience 3 exhausted | 0.9 min |
| 3 | GRU__W16__L | 0.7625 | 0.5471 | 0.0222 | 0.012 | 0.206 | 136 / 2384 | 28 / 108 / 2356 | 16 185 / 43 200 | 3 | 6 | patience 3 exhausted | 1.0 min |
| 3 | TRANSFORMER__W16__L | 0.7633 | 0.5423 | 0.0157 | 0.008 | 0.169 | 136 / 2786 | 23 / 113 / 2763 | 16 359 / 43 200 | 2 | 5 | patience 3 exhausted | 1.6 min |
| 4 | MLP__W1__L | 0.7754 | 0.5662 | 0.0154 | 0.008 | 0.231 | 143 / 4137 | 33 / 110 / 4104 | 16 672 / 43 200 | 2 | 5 | patience 3 exhausted | 0.6 min |
| 4 | TCN__W16__L | 0.7846 | 0.5893 | 0.0202 | 0.011 | 0.182 | 143 / 2433 | 26 / 117 / 2407 | 18 991 / 43 200 | 7 | 10 | patience 3 exhausted | 2.7 min |
| 4 | GRU__W16__L | 0.7698 | 0.5465 | 0.0069 | 0.004 | 0.042 | 143 / 1596 | 6 / 137 / 1590 | 15 166 / 43 200 | 1 | 4 | patience 3 exhausted | 0.7 min |
| 4 | TRANSFORMER__W16__L | 0.7757 | 0.5602 | 0.0089 | 0.005 | 0.084 | 143 / 2568 | 12 / 131 / 2556 | 15 946 / 43 200 | 1 | 4 | patience 3 exhausted | 1.4 min |
| 5 | MLP__W1__L | 0.7785 | 0.5645 | 0.0074 | 0.004 | 0.109 | 147 / 4162 | 16 / 131 / 4146 | 16 006 / 43 200 | 1 | 4 | patience 3 exhausted | 0.5 min |
| 5 | TCN__W16__L | 0.7848 | 0.5863 | 0.0168 | 0.009 | 0.150 | 147 / 2475 | 22 / 125 / 2453 | 18 481 / 43 200 | 1 | 4 | patience 3 exhausted | 1.2 min |
| 5 | GRU__W16__L | 0.7778 | 0.5599 | 0.0044 | 0.002 | 0.027 | 147 / 1680 | 4 / 143 / 1676 | 16 092 / 43 200 | 1 | 4 | patience 3 exhausted | 0.8 min |
| 5 | TRANSFORMER__W16__L | 0.7828 | 0.5879 | 0.0223 | 0.012 | 0.156 | 147 / 1913 | 23 / 124 / 1890 | 18 972 / 43 200 | 5 | 8 | patience 3 exhausted | 3.2 min |
| 6 | MLP__W1__L | 0.7906 | 0.5989 | 0.0176 | 0.009 | 0.239 | 138 / 3609 | 33 / 105 / 3576 | 17 978 / 43 200 | 4 | 7 | patience 3 exhausted | 1.0 min |
| 6 | TCN__W16__L | 0.7949 | 0.6070 | 0.0173 | 0.009 | 0.123 | 138 / 1830 | 17 / 121 / 1813 | 18 460 / 43 200 | 4 | 7 | patience 3 exhausted | 2.3 min |
| 6 | GRU__W16__L | 0.7900 | 0.6052 | 0.0252 | 0.014 | 0.152 | 138 / 1531 | 21 / 117 / 1510 | 19 135 / 43 200 | 3 | 6 | patience 3 exhausted | 1.2 min |
| 6 | TRANSFORMER__W16__L | 0.7879 | 0.5917 | 0.0160 | 0.009 | 0.116 | 138 / 1867 | 16 / 122 / 1851 | 17 720 / 43 200 | 2 | 5 | patience 3 exhausted | 2.1 min |
| 7 | MLP__W1__L | 0.7758 | 0.5603 | 0.0087 | 0.005 | 0.129 | 139 / 3991 | 18 / 121 / 3973 | 15 356 / 43 200 | 1 | 4 | patience 3 exhausted | 0.6 min |
| 7 | TCN__W16__L | 0.7796 | 0.5767 | 0.0175 | 0.009 | 0.187 | 139 / 2836 | 26 / 113 / 2810 | 16 817 / 43 200 | 1 | 4 | patience 3 exhausted | 1.4 min |
| 7 | GRU__W16__L | 0.7736 | 0.5601 | 0.0128 | 0.007 | 0.108 | 139 / 2199 | 15 / 124 / 2184 | 15 521 / 43 200 | 1 | 4 | patience 3 exhausted | 0.9 min |
| 7 | TRANSFORMER__W16__L | 0.7716 | 0.5611 | 0.0178 | 0.010 | 0.144 | 139 / 2105 | 20 / 119 / 2085 | 16 095 / 43 200 | 2 | 5 | patience 3 exhausted | 2.3 min |
| 8 | MLP__W1__L | 0.7836 | 0.5739 | 0.0068 | 0.004 | 0.099 | 141 / 3970 | 14 / 127 / 3956 | 16 308 / 43 200 | 1 | 4 | patience 3 exhausted | 0.7 min |
| 8 | TCN__W16__L | 0.7906 | 0.5929 | 0.0118 | 0.006 | 0.092 | 141 / 2071 | 13 / 128 / 2058 | 17 203 / 43 200 | 1 | 4 | patience 3 exhausted | 1.5 min |
| 8 | GRU__W16__L | 0.7697 | 0.5499 | 0.0106 | 0.006 | 0.064 | 141 / 1563 | 9 / 132 / 1554 | 14 991 / 43 200 | 1 | 4 | patience 3 exhausted | 0.9 min |
| 8 | TRANSFORMER__W16__L | 0.7746 | 0.5745 | 0.0253 | 0.014 | 0.191 | 141 / 1993 | 27 / 114 / 1966 | 17 124 / 43 200 | 4 | 7 | patience 3 exhausted | 3.4 min |

Fity zakończone na pułapie 15 epok: 0. Dojście do pułapu nie jest dowodem zakończonego uczenia; fitów nie przedłużano.
Pominięte kroki (NaN/inf): 0; zdarzenia OOM: 0.

## 6. Krzywe: J walidacji i diagnostyczna strata treningowa (CE, średnia z kroków epoki)

| fold | model | J walidacji po epokach (* = nowe najlepsze) | strata treningowa po epokach |
|---:|---|---|---|
| 0 | MLP__W1__L | 0.7756* 0.7999 0.8068 0.8063 | 0.6161 0.3547 0.1960 0.1299 |
| 0 | TCN__W16__L | 0.7987* 0.8018 0.8040 0.8005 | 0.5201 0.1666 0.0792 0.0504 |
| 0 | GRU__W16__L | 0.7668* 0.7839 0.7890 0.7926 | 0.6230 0.3656 0.1514 0.0726 |
| 0 | TRANSFORMER__W16__L | 0.7765* 0.8007 0.7998 0.8030 | 0.5953 0.3142 0.1725 0.1048 |
| 1 | MLP__W1__L | 0.7741* 0.7962 0.7943 0.7973 | 0.6222 0.3892 0.2159 0.1420 |
| 1 | TCN__W16__L | 0.7877* 0.7914 0.7809* 0.7811 0.7903 0.7925 | 0.5285 0.1825 0.0878 0.0562 0.0396 0.0288 |
| 1 | GRU__W16__L | 0.7796* 0.7848 0.7849 0.7874 | 0.6214 0.3965 0.1693 0.0780 |
| 1 | TRANSFORMER__W16__L | 0.7790* 0.7757* 0.7758 0.7788 0.7798 | 0.6003 0.3533 0.2047 0.1269 0.0857 |
| 2 | MLP__W1__L | 0.7679* 0.7751 0.7815 0.7812 | 0.6240 0.3859 0.2140 0.1410 |
| 2 | TCN__W16__L | 0.7619* 0.7740 0.7900 0.7794 | 0.5282 0.1790 0.0864 0.0553 |
| 2 | GRU__W16__L | 0.7624* 0.7763 0.7760 0.7729 | 0.6269 0.3987 0.1689 0.0773 |
| 2 | TRANSFORMER__W16__L | 0.7699* 0.7788 0.7815 0.7758 | 0.6025 0.3499 0.2063 0.1300 |
| 3 | MLP__W1__L | 0.7654* 0.7708 0.7723 0.7783 | 0.6171 0.3757 0.2075 0.1395 |
| 3 | TCN__W16__L | 0.7708* 0.7774 0.7750 0.7772 | 0.5212 0.1787 0.0873 0.0565 |
| 3 | GRU__W16__L | 0.7711* 0.7666* 0.7625* 0.7637 0.7758 0.7792 | 0.6208 0.3731 0.1542 0.0726 0.0439 0.0302 |
| 3 | TRANSFORMER__W16__L | 0.7692* 0.7633* 0.7770 0.7802 0.7852 | 0.5939 0.3486 0.2085 0.1321 0.0901 |
| 4 | MLP__W1__L | 0.7843* 0.7754* 0.7851 0.7870 0.7846 | 0.6273 0.3797 0.2105 0.1419 0.1076 |
| 4 | TCN__W16__L | 0.7868* 0.7867* 0.7868 0.7856* 0.7953 0.7892 0.7846* 0.7910 0.7884 0.7935 | 0.5296 0.1846 0.0919 0.0596 0.0434 0.0324 0.0244 0.0182 0.0135 0.0095 |
| 4 | GRU__W16__L | 0.7698* 0.7736 0.7752 0.7791 | 0.6299 0.3864 0.1626 0.0780 |
| 4 | TRANSFORMER__W16__L | 0.7757* 0.7758 0.7779 0.7785 | 0.6065 0.3653 0.2130 0.1335 |
| 5 | MLP__W1__L | 0.7785* 0.7877 0.7870 0.7878 | 0.6327 0.3845 0.2082 0.1426 |
| 5 | TCN__W16__L | 0.7848* 0.7863 0.7947 0.7964 | 0.5350 0.1865 0.0932 0.0610 |
| 5 | GRU__W16__L | 0.7778* 0.7843 0.7902 0.7793 | 0.6334 0.3946 0.1607 0.0771 |
| 5 | TRANSFORMER__W16__L | 0.7897* 0.7899 0.7872* 0.7876 0.7828* 0.7870 0.7888 0.7917 | 0.6127 0.3790 0.2189 0.1348 0.0927 0.0667 0.0497 0.0366 |
| 6 | MLP__W1__L | 0.8021* 0.7961* 0.7932* 0.7906* 0.7960 0.7962 0.7922 | 0.6297 0.3767 0.2052 0.1387 0.1054 0.0835 0.0665 |
| 6 | TCN__W16__L | 0.8043* 0.7960* 0.8053 0.7949* 0.8029 0.8072 0.7994 | 0.5318 0.1843 0.0924 0.0614 0.0451 0.0342 0.0259 |
| 6 | GRU__W16__L | 0.7938* 0.7946 0.7900* 0.7990 0.7992 0.7968 | 0.6325 0.3788 0.1526 0.0742 0.0452 0.0313 |
| 6 | TRANSFORMER__W16__L | 0.8007* 0.7879* 0.7900 0.7959 0.7926 | 0.6135 0.3779 0.2156 0.1327 0.0910 |
| 7 | MLP__W1__L | 0.7758* 0.7791 0.7897 0.7869 | 0.6351 0.3731 0.2002 0.1363 |
| 7 | TCN__W16__L | 0.7796* 0.7865 0.7806 0.7830 | 0.5334 0.1807 0.0925 0.0626 |
| 7 | GRU__W16__L | 0.7736* 0.7821 0.7937 0.7933 | 0.6400 0.3808 0.1530 0.0747 |
| 7 | TRANSFORMER__W16__L | 0.7805* 0.7716* 0.7897 0.7806 0.7780 | 0.6181 0.3760 0.2153 0.1340 0.0922 |
| 8 | MLP__W1__L | 0.7836* 0.7881 0.7980 0.7944 | 0.6345 0.3703 0.2002 0.1389 |
| 8 | TCN__W16__L | 0.7906* 0.7913 0.7966 0.7908 | 0.5323 0.1838 0.0952 0.0642 |
| 8 | GRU__W16__L | 0.7697* 0.7867 0.7876 0.7990 | 0.6386 0.3797 0.1503 0.0733 |
| 8 | TRANSFORMER__W16__L | 0.7791* 0.7791* 0.7790* 0.7746* 0.7868 0.7892 0.7753 | 0.6201 0.3787 0.2100 0.1297 0.0888 0.0644 0.0484 |

## 7. Metryki treningowe najlepszych wag (pełny zakres uczący foldu)

| fold | model | J | L_pos | F1 | błędne min / wiersze | zm. ref / pred | traf. / pom. / dod. |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | MLP__W1__L | 0.7039 | 0.4239 | 0.0162 | 55 604 / 283 032 | 861 / 23157 | 195 / 666 / 22962 |
| 0 | TCN__W16__L | 0.5934 | 0.2336 | 0.0467 | 28 082 / 283 032 | 861 / 8730 | 224 / 637 / 8506 |
| 0 | GRU__W16__L | 0.7160 | 0.4513 | 0.0193 | 61 331 / 283 032 | 861 / 8896 | 94 / 767 / 8802 |
| 0 | TRANSFORMER__W16__L | 0.6804 | 0.3876 | 0.0268 | 49 033 / 283 032 | 861 / 12399 | 178 / 683 / 12221 |
| 1 | MLP__W1__L | 0.7258 | 0.4646 | 0.0129 | 71 625 / 326 232 | 1020 / 28363 | 190 / 830 / 28173 |
| 1 | TCN__W16__L | 0.3185 | 0.0414 | 0.4044 | 5 814 / 326 232 | 1020 / 3184 | 850 / 170 / 2334 |
| 1 | GRU__W16__L | 0.7298 | 0.4749 | 0.0153 | 75 469 / 326 232 | 1020 / 10723 | 90 / 930 / 10633 |
| 1 | TRANSFORMER__W16__L | 0.5926 | 0.2449 | 0.0598 | 29 537 / 326 232 | 1020 / 9816 | 324 / 696 / 9492 |
| 2 | MLP__W1__L | 0.7181 | 0.4509 | 0.0147 | 78 357 / 369 432 | 1159 / 31709 | 241 / 918 / 31468 |
| 2 | TCN__W16__L | 0.6177 | 0.2802 | 0.0448 | 39 267 / 369 432 | 1159 / 12772 | 312 / 847 / 12460 |
| 2 | GRU__W16__L | 0.7288 | 0.4736 | 0.0159 | 84 879 / 369 432 | 1159 / 14038 | 121 / 1038 / 13917 |
| 2 | TRANSFORMER__W16__L | 0.6996 | 0.4209 | 0.0216 | 67 816 / 369 432 | 1159 / 17992 | 207 / 952 / 17785 |
| 3 | MLP__W1__L | 0.7235 | 0.4614 | 0.0144 | 86 955 / 412 632 | 1291 / 37418 | 278 / 1013 / 37140 |
| 3 | TCN__W16__L | 0.6229 | 0.2893 | 0.0435 | 42 180 / 412 632 | 1291 / 14631 | 346 / 945 / 14285 |
| 3 | GRU__W16__L | 0.4129 | 0.0892 | 0.2635 | 13 169 / 412 632 | 1291 / 5677 | 918 / 373 / 4759 |
| 3 | TRANSFORMER__W16__L | 0.5782 | 0.2194 | 0.0631 | 38 416 / 412 632 | 1291 / 12881 | 447 / 844 / 12434 |
| 4 | MLP__W1__L | 0.6019 | 0.2553 | 0.0516 | 44 377 / 455 832 | 1466 / 25803 | 703 / 763 / 25100 |
| 4 | TCN__W16__L | 0.1055 | 0.0080 | 0.7970 | 1 930 / 455 832 | 1466 / 2140 | 1437 / 29 / 703 |
| 4 | GRU__W16__L | 0.7260 | 0.4662 | 0.0142 | 103 835 / 455 832 | 1466 / 16361 | 127 / 1339 / 16234 |
| 4 | TRANSFORMER__W16__L | 0.7047 | 0.4269 | 0.0176 | 87 848 / 455 832 | 1466 / 21993 | 206 / 1260 / 21787 |
| 5 | MLP__W1__L | 0.7257 | 0.4646 | 0.0132 | 112 097 / 499 032 | 1603 / 44429 | 303 / 1300 / 44126 |
| 5 | TCN__W16__L | 0.6154 | 0.2784 | 0.0477 | 54 175 / 499 032 | 1603 / 17856 | 464 / 1139 / 17392 |
| 5 | GRU__W16__L | 0.7307 | 0.4775 | 0.0161 | 117 772 / 499 032 | 1603 / 19103 | 167 / 1436 / 18936 |
| 5 | TRANSFORMER__W16__L | 0.3247 | 0.0433 | 0.3938 | 9 534 / 499 032 | 1603 / 5304 | 1360 / 243 / 3944 |
| 6 | MLP__W1__L | 0.4783 | 0.1181 | 0.1615 | 20 157 / 542 232 | 1750 / 14966 | 1350 / 400 / 13616 |
| 6 | TCN__W16__L | 0.2804 | 0.0310 | 0.4702 | 8 172 / 542 232 | 1750 / 4868 | 1556 / 194 / 3312 |
| 6 | GRU__W16__L | 0.4047 | 0.0788 | 0.2694 | 16 932 / 542 232 | 1750 / 7655 | 1267 / 483 / 6388 |
| 6 | TRANSFORMER__W16__L | 0.5983 | 0.2540 | 0.0575 | 54 869 / 542 232 | 1750 / 15564 | 498 / 1252 / 15066 |
| 7 | MLP__W1__L | 0.7138 | 0.4417 | 0.0140 | 125 291 / 585 432 | 1891 / 45442 | 331 / 1560 / 45111 |
| 7 | TCN__W16__L | 0.6142 | 0.2770 | 0.0485 | 64 072 / 585 432 | 1891 / 20484 | 543 / 1348 / 19941 |
| 7 | GRU__W16__L | 0.7221 | 0.4603 | 0.0161 | 136 789 / 585 432 | 1891 / 21632 | 189 / 1702 / 21443 |
| 7 | TRANSFORMER__W16__L | 0.5906 | 0.2380 | 0.0567 | 61 290 / 585 432 | 1891 / 17393 | 547 / 1344 / 16846 |
| 8 | MLP__W1__L | 0.7223 | 0.4589 | 0.0143 | 136 950 / 628 632 | 2020 / 53451 | 397 / 1623 / 53054 |
| 8 | TCN__W16__L | 0.6123 | 0.2690 | 0.0444 | 67 195 / 628 632 | 2020 / 21145 | 514 / 1506 / 20631 |
| 8 | GRU__W16__L | 0.7280 | 0.4767 | 0.0208 | 147 627 / 628 632 | 2020 / 24404 | 275 / 1745 / 24129 |
| 8 | TRANSFORMER__W16__L | 0.3868 | 0.0577 | 0.2840 | 17 069 / 628 632 | 2020 / 8676 | 1519 / 501 / 7157 |

## 8. Foldy: liczności i referencje

| fold | trening (UTC) | wiersze uczące | FLAT / LONG / SHORT | K tren. | K wal. |
|---:|---|---:|---|---:|---:|
| 0 | 2025-04-21T10:48 → 2025-11-04 | 283 031 | 7 104 / 145 303 / 130 624 | 906 | 120 |
| 1 | 2025-04-21T10:48 → 2025-12-04 | 326 231 | 7 488 / 167 792 / 150 951 | 1026 | 120 |
| 2 | 2025-04-21T10:48 → 2026-01-03 | 369 431 | 8 818 / 191 459 / 169 154 | 1146 | 120 |
| 3 | 2025-04-21T10:48 → 2026-02-02 | 412 631 | 9 155 / 212 447 / 191 029 | 1266 | 120 |
| 4 | 2025-04-21T10:48 → 2026-03-04 | 455 831 | 11 640 / 237 665 / 206 526 | 1386 | 120 |
| 5 | 2025-04-21T10:48 → 2026-04-03 | 499 031 | 12 257 / 258 287 / 228 487 | 1506 | 120 |
| 6 | 2025-04-21T10:48 → 2026-05-03 | 542 231 | 13 844 / 282 234 / 246 153 | 1626 | 120 |
| 7 | 2025-04-21T10:48 → 2026-06-02 | 585 431 | 15 339 / 302 761 / 267 331 | 1746 | 120 |
| 8 | 2025-04-21T10:48 → 2026-07-02 | 628 631 | 15 186 / 321 915 / 291 530 | 1866 | 120 |

## 9. Czas i cache

- Dane (siatka + cechy + audyt): 1.1 min.
- Referencje: 8.2 min — policzone 18, z cache 0 z 18 (ostatni start procesu; cache `data/results/students/expanding/references/`).
- Przygotowanie foldów (etykiety, preprocessing, host→GPU): 0.2 min łącznie (ostatni start).
- Fity (suma zapisanych epok): 42.0 min — trening 40.5 min, walidacja + podpróbka 1.4 min, zapisy 0.1 min, pełne J treningu najlepszych wag 2.7 min.
- Zegar ostatniego startu procesu: 54.4 min (2026-11-12T14:53:58.368622+00:00 → 2026-11-12T15:48:20.684895+00:00).
- Kosztorys przed startem (profil `data/results/students/expanding/profile/20261112_p1/profile.json`): 1 h 06 min (E = 6) … 2 h 14 min (E = 15); średnio zrealizowano 4.83 epoki / fit.

| model | suma czasu 9 fitów | epoki łącznie | s / epokę (średnio na fit) | pomiar / profil | szczyt VRAM |
|---|---:|---:|---:|---:|---:|
| MLP__W1__L | 5.0 min | 40 | 7.5 | 1.17 | 0.27 GB |
| TCN__W16__L | 12.8 min | 47 | 16.3 | 1.02 | 0.62 GB |
| GRU__W16__L | 6.9 min | 40 | 10.3 | 1.08 | 1.00 GB |
| TRANSFORMER__W16__L | 17.4 min | 47 | 22.2 | 1.12 | 0.89 GB |

## 10. Poprawione ETA dalszych etapów (szacunek, nic nie uruchomiono)

Profil przeskalowany medianą stosunku pomiar / profil etapu 1 (1.10); 9 foldów; „średnio” = 4.83 epoki / fit jak w etapie 1, „pułap” = 15.

| zakres (niezatwierdzony) | konfiguracje | fity | średnio | pułap |
|---|---|---:|---:|---:|
| pozostałe L (W32 / W64) | TCN__W32__L, TCN__W64__L, GRU__W32__L, GRU__W64__L, TRANSFORMER__W32__L, TRANSFORMER__W64__L | 54 | 2 h 56 min | 9 h 07 min |
| wszystkie S | MLP__W1__S, TCN__W16__S, TCN__W32__S, TCN__W64__S, GRU__W16__S, GRU__W32__S, GRU__W64__S, TRANSFORMER__W16__S, TRANSFORMER__W32__S, TRANSFORMER__W64__S | 90 | 2 h 35 min | 8 h 02 min |

Referencje dziewięciu foldów są w cache i nie będą liczone ponownie w kolejnych etapach (te same granice, klucz kodu nauczyciela, K, h).
