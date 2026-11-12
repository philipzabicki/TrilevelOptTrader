# Student z rynku — expanding, etap 2: W32 (27 fitów) + wspólna tabela 7 konfiguracji (2026-11-12)

Protokół `student_expanding_v1` ([kontrakt §12](../docs/student_expanding_performance_contract.md)), config `configs/student_expanding_v1.json` (`stages.stage2`), instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE2_EXPANDING_20261112.md` v1. Raport etapu 1 bez zmian: [student_expanding_stage1_20261112.md](student_expanding_stage1_20261112.md).

- Etap 2: `data/results/students/expanding/compare/stage2_20261112/` (`plan.json`, `config_snapshot.json`, `comparison.json`, `comparison_joint.json`, `times.json`, `fold*/<model>/train.json`; wagi poza Git), kod `30f3c4e316dd3a5a6bdf4ea6bd14f1fa5d648bf3` (zmiany w śledzonych plikach przy starcie: 0), config sha256 `d35d54127608f2aa…`, startów procesu: 1.
- Etap 1 (odczyt, bez ponownego fitu i inferencji): `data/results/students/expanding/compare/stage1_20261112/`, kod `1d97ac8deb8318a957437440920094073bdcb26c`, config sha256 `1dae5628e1b0ac8d…` (inny pełny hash wynika z dopisania zgody etapu 2).
- Tabela maszynowa (63 wiersze model × fold, z etapem i ścieżką artefaktu): [student_expanding_stage2_20261112.csv](student_expanding_stage2_20261112.csv).

**Status: COMPLETE — 27/27 nowych fitów; wspólne zestawienie 7 konfiguracji / 63 par model–fold.** Lider po etapie 2 jest liderem tylko siedmiu sprawdzonych konfiguracji, nie zwycięzcą całego zaplanowanego porównania. Kampania zatrzymana po raporcie: bez etapu 3, W64, S, refitu, holdoutu, PnL i rodziny.

## 1. Zastrzeżenia

- Etap nie czytał holdoutu (2026-08-01 …): tylko siatka developmentu (`DevGrid`). Historycznie oglądany holdout nie staje się ślepym testem.
- Cechy BASE+ f4_h120 (57 kolumn) wybrano wcześniej na developmencie obejmującym te walidacje — to porównanie sieci na zamrożonym zestawie cech, nie niezależna walidacja całej selekcji cech.
- Foldy mają wspólny początek treningu: nie są niezależnymi powtórzeniami; zdarzeń nie łączono przez granice bloków. Odstęp średnich przy osobnych sd nie jest testem istotności — porównania poniżej są w parach (ten sam fold).
- J = 0,5·L_position + 0,5·(1 − F1_TOL5); L_position = błąd zbalansowany po klasach. PnL nie był liczony.

## 2. Zgodność etapów (sprawdzona przez `joint_comparison`)

- Granice 9 foldów, podpisy wejść foldów (cechy, kolumny, preprocessing, wiersze / etykiety, referencje treningowa i walidacyjna: klucz, K, h, cel), stopping, ustawienia uczenia (`training`), nauczyciel i tryb kroku — identyczne w obu etapach; każdy `train.json` kompletny, a jego podpis zgodny z foldem, stoppingiem i recepturą.
- Jedyna zmiana: okno 32 zamiast 16 minut (TCN / GRU / TRANSFORMER; ta sama szerokość i reguła głębokości).

## 3. Modele i wejścia

| model | etap | historia | parametry | szerokość | głębokość | pole recepcyjne / tokeny | wejście `forward(x)` |
|---|---|---:|---:|---:|---:|---:|---|
| MLP__W1__L | 1 | 1 min | 1 981 955 | 344 | 4 | 1 | okno (B, 1, 57): 15 BASE + VP 36 + ADX 5 + KC 1 |
| GRU__W16__L | 1 | 16 min | 2 031 179 | 456 | 2 | 16 | okno (B, 16, 57): 15 BASE + VP 36 + ADX 5 + KC 1 |
| GRU__W32__L | 2 | 32 min | 2 031 179 | 456 | 2 | 32 | okno (B, 32, 57): 15 BASE + VP 36 + ADX 5 + KC 1 |
| TCN__W16__L | 1 | 16 min | 2 021 107 | 328 | 3 | 29 | okno (B, 16, 57): 15 BASE + VP 36 + ADX 5 + KC 1 |
| TCN__W32__L | 2 | 32 min | 1 957 987 | 280 | 4 | 61 | okno (B, 32, 57): 15 BASE + VP 36 + ADX 5 + KC 1 |
| TRANSFORMER__W16__L | 1 | 16 min | 1 988 227 | 200 | 4 | 16 | okno (B, 16, 57): 15 BASE + VP 36 + ADX 5 + KC 1 |
| TRANSFORMER__W32__L | 2 | 32 min | 1 991 427 | 200 | 4 | 32 | okno (B, 32, 57): 15 BASE + VP 36 + ADX 5 + KC 1 |

Brak parametrów / stanu Oracle'a, konta, pozycji, budżetu, poprzednich predykcji i ich proxy. Etykiety: pozycja referencji f4_h120 (mtm_v2) po fillu na open t+1; referencja treningowa foldu zna przyszłość tylko do końca treningu foldu, walidacyjna osobno na bloku od FLAT. Scaler / imputer od zera na wierszach uczących foldu; modele W32 od zera w każdym foldzie (bez wag W16 i innych foldów).

| fold | trening (UTC) | walidacja (UTC) | wiersze uczące | wiersze walidacji | FLAT / LONG / SHORT (tren.) | K tren. / wal. | zmiany ref. w walidacji |
|---:|---|---|---:|---:|---|---:|---:|
| 0 | 2025-04-21T10:48 → 2025-11-04 | 2025-11-04 → 2025-12-04 | 283 031 | 43 200 | 7 104 / 145 303 / 130 624 | 906 / 120 | 148 |
| 1 | 2025-04-21T10:48 → 2025-12-04 | 2025-12-04 → 2026-01-03 | 326 231 | 43 200 | 7 488 / 167 792 / 150 951 | 1026 / 120 | 142 |
| 2 | 2025-04-21T10:48 → 2026-01-03 | 2026-01-03 → 2026-02-02 | 369 431 | 43 200 | 8 818 / 191 459 / 169 154 | 1146 / 120 | 140 |
| 3 | 2025-04-21T10:48 → 2026-02-02 | 2026-02-02 → 2026-03-04 | 412 631 | 43 200 | 9 155 / 212 447 / 191 029 | 1266 / 120 | 136 |
| 4 | 2025-04-21T10:48 → 2026-03-04 | 2026-03-04 → 2026-04-03 | 455 831 | 43 200 | 11 640 / 237 665 / 206 526 | 1386 / 120 | 143 |
| 5 | 2025-04-21T10:48 → 2026-04-03 | 2026-04-03 → 2026-05-03 | 499 031 | 43 200 | 12 257 / 258 287 / 228 487 | 1506 / 120 | 147 |
| 6 | 2025-04-21T10:48 → 2026-05-03 | 2026-05-03 → 2026-06-02 | 542 231 | 43 200 | 13 844 / 282 234 / 246 153 | 1626 / 120 | 138 |
| 7 | 2025-04-21T10:48 → 2026-06-02 | 2026-06-02 → 2026-07-02 | 585 431 | 43 200 | 15 339 / 302 761 / 267 331 | 1746 / 120 | 139 |
| 8 | 2025-04-21T10:48 → 2026-07-02 | 2026-07-02 → 2026-08-01 | 628 631 | 43 200 | 15 186 / 321 915 / 291 530 | 1866 / 120 | 141 |

## 4. Ranking 7 konfiguracji (średnie J walidacji po 9 foldach)

| # | model | etap | średnie J | sd | min | max | śr. L_position | śr. F1_TOL5 | parametry |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | GRU__W16__L | 1 | **0.772467** | 0.0089 | 0.7624 | 0.7900 | 0.557797 | 0.012864 | 2 031 179 |
| 2 | GRU__W32__L | 2 | **0.772853** | 0.0110 | 0.7514 | 0.7932 | 0.565626 | 0.019919 | 2 031 179 |
| 3 | TRANSFORMER__W16__L | 1 | **0.775325** | 0.0071 | 0.7633 | 0.7879 | 0.566553 | 0.015902 | 1 988 227 |
| 4 | MLP__W1__L | 1 | **0.776312** | 0.0076 | 0.7654 | 0.7906 | 0.563577 | 0.010952 | 1 981 955 |
| 5 | TRANSFORMER__W32__L | 2 | **0.779905** | 0.0109 | 0.7591 | 0.7964 | 0.577989 | 0.018180 | 1 991 427 |
| 6 | TCN__W32__L | 2 | **0.781189** | 0.0144 | 0.7547 | 0.7971 | 0.581005 | 0.018627 | 1 957 987 |
| 7 | TCN__W16__L | 1 | **0.782968** | 0.0115 | 0.7619 | 0.7987 | 0.583124 | 0.017188 | 2 021 107 |

Reguła remisów (bez zmian): niższe średnie L_position → wyższe średnie F1_TOL5 → mniej parametrów → krótsze okno → stabilny identyfikator.

Foldy wygrane (najniższe J w foldzie wśród 7): GRU__W16__L 4, GRU__W32__L 1, MLP__W1__L 1, TCN__W32__L 1, TRANSFORMER__W16__L 1, TRANSFORMER__W32__L 1.

## 5. J każdego modelu w każdym foldzie

| fold | GRU__W16__L (1) | GRU__W32__L (2) | TRANSFORMER__W16__L (1) | MLP__W1__L (1) | TRANSFORMER__W32__L (2) | TCN__W32__L (2) | TCN__W16__L (1) | najlepszy |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 0.7668 | 0.7690 | 0.7765 | 0.7756 | 0.7887 | 0.7891 | 0.7987 | GRU__W16__L |
| 1 | 0.7796 | 0.7748 | 0.7757 | 0.7741 | 0.7755 | 0.7934 | 0.7809 | MLP__W1__L |
| 2 | 0.7624 | 0.7680 | 0.7699 | 0.7679 | 0.7591 | 0.7678 | 0.7619 | TRANSFORMER__W32__L |
| 3 | 0.7625 | 0.7514 | 0.7633 | 0.7654 | 0.7693 | 0.7547 | 0.7708 | GRU__W32__L |
| 4 | 0.7698 | 0.7711 | 0.7757 | 0.7754 | 0.7827 | 0.7835 | 0.7846 | GRU__W16__L |
| 5 | 0.7778 | 0.7790 | 0.7828 | 0.7785 | 0.7841 | 0.7889 | 0.7848 | GRU__W16__L |
| 6 | 0.7900 | 0.7932 | 0.7879 | 0.7906 | 0.7964 | 0.7971 | 0.7949 | TRANSFORMER__W16__L |
| 7 | 0.7736 | 0.7745 | 0.7716 | 0.7758 | 0.7792 | 0.7672 | 0.7796 | TCN__W32__L |
| 8 | 0.7697 | 0.7749 | 0.7746 | 0.7836 | 0.7842 | 0.7891 | 0.7906 | GRU__W16__L |

Źródło każdej komórki: `<katalog etapu>/fold<k>/<model>/train.json` (`best_validation`), ścieżki w CSV.

## 6. W32 względem W16 w tej samej architekturze i tym samym foldzie

Δ = W32 − W16 (ujemne ΔJ = poprawa). Rozbicie: ΔJ = 0,5·ΔL_position − 0,5·ΔF1_TOL5 (dokładne). Remis = identyczne J.

| architektura | śr. ΔJ | lepsze / gorsze / remisy | śr. 0,5·ΔL_pos | śr. −0,5·ΔF1 | ΔJ min … max | Σ trafione W16 → W32 | Σ zmiany pred. W16 → W32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TCN | -0.001779 | 5 / 4 / 0 | -0.001059 | -0.000720 | -0.0162 … +0.0125 | 198 → 203 | 21 955 → 20 155 |
| GRU | +0.000387 | 2 / 7 / 0 | +0.003914 | -0.003527 | -0.0111 … +0.0056 | 115 → 158 | 16 236 → 14 955 |
| TRANSFORMER | +0.004579 | 2 / 7 / 0 | +0.005718 | -0.001139 | -0.0108 … +0.0122 | 168 → 199 | 20 537 → 21 027 |

| fold | arch. | J W16 | J W32 | ΔJ | 0,5·ΔL_pos | −0,5·ΔF1 | błędne min W16 → W32 (z wierszy) | trafione W16 → W32 | zmiany pred. W16 → W32 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | GRU | 0.7668 | 0.7690 | +0.0021 | +0.0024 | -0.0003 | 14 694 → 14 993 (43 200) | 11 → 12 | 1 697 → 1 762 |
| 1 | GRU | 0.7796 | 0.7748 | -0.0048 | -0.0025 | -0.0024 | 16 017 → 15 657 (43 200) | 11 → 14 | 1 961 → 1 701 |
| 2 | GRU | 0.7624 | 0.7680 | +0.0056 | +0.0161 | -0.0105 | 14 350 → 17 324 (43 200) | 10 → 26 | 1 625 → 1 471 |
| 3 | GRU | 0.7625 | 0.7514 | -0.0111 | -0.0092 | -0.0019 | 16 185 → 15 574 (43 200) | 28 → 27 | 2 384 → 1 943 |
| 4 | GRU | 0.7698 | 0.7711 | +0.0013 | +0.0112 | -0.0098 | 15 166 → 17 062 (43 200) | 6 → 23 | 1 596 → 1 589 |
| 5 | GRU | 0.7778 | 0.7790 | +0.0012 | +0.0028 | -0.0017 | 16 092 → 16 561 (43 200) | 4 → 7 | 1 680 → 1 666 |
| 6 | GRU | 0.7900 | 0.7932 | +0.0031 | +0.0079 | -0.0048 | 19 135 → 20 097 (43 200) | 21 → 26 | 1 531 → 1 361 |
| 7 | GRU | 0.7736 | 0.7745 | +0.0008 | +0.0011 | -0.0003 | 15 521 → 15 458 (43 200) | 15 → 14 | 2 199 → 1 940 |
| 8 | GRU | 0.7697 | 0.7749 | +0.0052 | +0.0053 | -0.0001 | 14 991 → 15 880 (43 200) | 9 → 9 | 1 563 → 1 522 |
| 0 | TCN | 0.7987 | 0.7891 | -0.0096 | -0.0088 | -0.0009 | 19 390 → 17 921 (43 200) | 14 → 14 | 2 732 → 2 301 |
| 1 | TCN | 0.7809 | 0.7934 | +0.0125 | +0.0100 | +0.0025 | 16 977 → 18 135 (43 200) | 28 → 24 | 2 141 → 2 311 |
| 2 | TCN | 0.7619 | 0.7678 | +0.0059 | +0.0054 | +0.0004 | 15 947 → 17 733 (43 200) | 26 → 20 | 2 367 → 1 875 |
| 3 | TCN | 0.7708 | 0.7547 | -0.0162 | -0.0127 | -0.0035 | 15 728 → 16 635 (43 200) | 26 → 37 | 3 070 → 3 052 |
| 4 | TCN | 0.7846 | 0.7835 | -0.0011 | -0.0010 | -0.0001 | 18 991 → 18 775 (43 200) | 26 → 22 | 2 433 → 2 007 |
| 5 | TCN | 0.7848 | 0.7889 | +0.0041 | +0.0058 | -0.0017 | 18 481 → 18 999 (43 200) | 22 → 22 | 2 475 → 2 042 |
| 6 | TCN | 0.7949 | 0.7971 | +0.0023 | -0.0004 | +0.0027 | 18 460 → 18 404 (43 200) | 17 → 13 | 1 830 → 2 043 |
| 7 | TCN | 0.7796 | 0.7672 | -0.0124 | -0.0083 | -0.0041 | 16 817 → 17 976 (43 200) | 26 → 35 | 2 836 → 2 580 |
| 8 | TCN | 0.7906 | 0.7891 | -0.0014 | +0.0004 | -0.0018 | 17 203 → 17 826 (43 200) | 13 → 16 | 2 071 → 1 944 |
| 0 | TRANSFORMER | 0.7765 | 0.7887 | +0.0122 | +0.0179 | -0.0056 | 15 633 → 18 199 (43 200) | 9 → 26 | 2 597 → 2 766 |
| 1 | TRANSFORMER | 0.7757 | 0.7755 | -0.0002 | +0.0051 | -0.0053 | 15 693 → 16 639 (43 200) | 20 → 31 | 2 269 → 2 135 |
| 2 | TRANSFORMER | 0.7699 | 0.7591 | -0.0108 | -0.0038 | -0.0070 | 15 932 → 16 661 (43 200) | 18 → 29 | 2 439 → 1 941 |
| 3 | TRANSFORMER | 0.7633 | 0.7693 | +0.0060 | +0.0048 | +0.0011 | 16 359 → 14 875 (43 200) | 23 → 20 | 2 786 → 2 827 |
| 4 | TRANSFORMER | 0.7757 | 0.7827 | +0.0070 | +0.0107 | -0.0037 | 15 946 → 17 452 (43 200) | 12 → 22 | 2 568 → 2 572 |
| 5 | TRANSFORMER | 0.7828 | 0.7841 | +0.0013 | -0.0027 | +0.0041 | 18 972 → 18 479 (43 200) | 23 → 18 | 1 913 → 2 388 |
| 6 | TRANSFORMER | 0.7879 | 0.7964 | +0.0085 | +0.0089 | -0.0004 | 17 720 → 18 635 (43 200) | 16 → 17 | 1 867 → 1 882 |
| 7 | TRANSFORMER | 0.7716 | 0.7792 | +0.0075 | +0.0066 | +0.0010 | 16 095 → 16 440 (43 200) | 20 → 20 | 2 105 → 2 385 |
| 8 | TRANSFORMER | 0.7746 | 0.7842 | +0.0096 | +0.0040 | +0.0056 | 17 124 → 16 966 (43 200) | 27 → 16 | 1 993 → 2 131 |

## 7. Nowe modele względem MLP W1 L i dotychczasowego lidera GRU W16 L (te same foldy)

| model | ref. | śr. ΔJ (model − ref.) | lepsze / gorsze / remisy | ΔJ min … max |
|---|---|---:|---:|---:|
| GRU__W32__L | GRU__W16__L | +0.000387 | 2 / 7 / 0 | -0.0111 … +0.0056 |
| GRU__W32__L | MLP__W1__L | -0.003459 | 5 / 4 / 0 | -0.0140 … +0.0025 |
| TRANSFORMER__W32__L | GRU__W16__L | +0.007438 | 2 / 7 / 0 | -0.0041 … +0.0219 |
| TRANSFORMER__W32__L | MLP__W1__L | +0.003592 | 1 / 8 / 0 | -0.0087 … +0.0131 |
| TCN__W32__L | GRU__W16__L | +0.008723 | 2 / 7 / 0 | -0.0078 … +0.0223 |
| TCN__W32__L | MLP__W1__L | +0.004877 | 3 / 6 / 0 | -0.0107 … +0.0193 |

GRU W16 L (etap 1): średnie J 0.7724665.

## 8. Zmiany pozycji: odzyskane zmiany referencji i nadmiar zmian predykcji (suma 9 bloków)

Zmiany referencji liczone raz na fold (identyczne dla wszystkich modeli): łącznie **1274** w 9 blokach walidacji. Precision = trafione / zmiany predykcji, recall = trafione / zmiany referencji (sumy bloków, dopasowanie ±5 minut w obrębie bloku). Zgodność pozycji = 1 − błędne minuty / wiersze.

| model | etap | zmiany pred. | pred. / ref. | trafione | pominięte | dodatkowe | precision | recall | błędne min / wiersze | zgodność pozycji |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRU__W16__L | 1 | 16 236 | 12.7 | 115 | 1159 | 16 121 | 0.0071 | 0.0903 | 142 151 / 388 800 | 0.6344 |
| GRU__W32__L | 2 | 14 955 | 11.7 | 158 | 1116 | 14 797 | 0.0106 | 0.1240 | 148 606 / 388 800 | 0.6178 |
| TRANSFORMER__W16__L | 1 | 20 537 | 16.1 | 168 | 1106 | 20 369 | 0.0082 | 0.1319 | 149 474 / 388 800 | 0.6156 |
| MLP__W1__L | 1 | 38 149 | 29.9 | 214 | 1060 | 37 935 | 0.0056 | 0.1680 | 143 455 / 388 800 | 0.6310 |
| TRANSFORMER__W32__L | 2 | 21 027 | 16.5 | 199 | 1075 | 20 828 | 0.0095 | 0.1562 | 154 346 / 388 800 | 0.6030 |
| TCN__W32__L | 2 | 20 155 | 15.8 | 203 | 1071 | 19 952 | 0.0101 | 0.1593 | 162 404 / 388 800 | 0.5823 |
| TCN__W16__L | 1 | 21 955 | 17.2 | 198 | 1076 | 21 757 | 0.0090 | 0.1554 | 157 994 / 388 800 | 0.5936 |

## 9. Wszystkie pary model × fold

| fold | model | etap | J | L_pos | F1 | prec | rec | zm. ref / pred | traf. / pom. / dod. | błędne min / wiersze | najl. ep. | epoki | powód |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | GRU__W16__L | 1 | 0.7668 | 0.5456 | 0.0119 | 0.006 | 0.074 | 148 / 1697 | 11 / 137 / 1686 | 14 694 / 43 200 | 1 | 4 | patience 3 exhausted |
| 0 | MLP__W1__L | 1 | 0.7756 | 0.5609 | 0.0098 | 0.005 | 0.149 | 148 / 4360 | 22 / 126 / 4338 | 15 718 / 43 200 | 1 | 4 | patience 3 exhausted |
| 0 | TCN__W16__L | 1 | 0.7987 | 0.6072 | 0.0097 | 0.005 | 0.095 | 148 / 2732 | 14 / 134 / 2718 | 19 390 / 43 200 | 1 | 4 | patience 3 exhausted |
| 0 | TRANSFORMER__W16__L | 1 | 0.7765 | 0.5595 | 0.0066 | 0.003 | 0.061 | 148 / 2597 | 9 / 139 / 2588 | 15 633 / 43 200 | 1 | 4 | patience 3 exhausted |
| 0 | GRU__W32__L | 2 | 0.7690 | 0.5505 | 0.0126 | 0.007 | 0.081 | 148 / 1762 | 12 / 136 / 1750 | 14 993 / 43 200 | 1 | 4 | patience 3 exhausted |
| 0 | TCN__W32__L | 2 | 0.7891 | 0.5896 | 0.0114 | 0.006 | 0.095 | 148 / 2301 | 14 / 134 / 2287 | 17 921 / 43 200 | 1 | 4 | patience 3 exhausted |
| 0 | TRANSFORMER__W32__L | 2 | 0.7887 | 0.5952 | 0.0178 | 0.009 | 0.176 | 148 / 2766 | 26 / 122 / 2740 | 18 199 / 43 200 | 1 | 4 | patience 3 exhausted |
| 1 | GRU__W16__L | 1 | 0.7796 | 0.5697 | 0.0105 | 0.006 | 0.077 | 142 / 1961 | 11 / 131 / 1950 | 16 017 / 43 200 | 1 | 4 | patience 3 exhausted |
| 1 | MLP__W1__L | 1 | 0.7741 | 0.5576 | 0.0094 | 0.005 | 0.162 | 142 / 4742 | 23 / 119 / 4719 | 15 078 / 43 200 | 1 | 4 | patience 3 exhausted |
| 1 | TCN__W16__L | 1 | 0.7809 | 0.5863 | 0.0245 | 0.013 | 0.197 | 142 / 2141 | 28 / 114 / 2113 | 16 977 / 43 200 | 3 | 6 | patience 3 exhausted |
| 1 | TRANSFORMER__W16__L | 1 | 0.7757 | 0.5679 | 0.0166 | 0.009 | 0.141 | 142 / 2269 | 20 / 122 / 2249 | 15 693 / 43 200 | 2 | 5 | patience 3 exhausted |
| 1 | GRU__W32__L | 2 | 0.7748 | 0.5647 | 0.0152 | 0.008 | 0.099 | 142 / 1701 | 14 / 128 / 1687 | 15 657 / 43 200 | 1 | 4 | patience 3 exhausted |
| 1 | TCN__W32__L | 2 | 0.7934 | 0.6063 | 0.0196 | 0.010 | 0.169 | 142 / 2311 | 24 / 118 / 2287 | 18 135 / 43 200 | 5 | 8 | patience 3 exhausted |
| 1 | TRANSFORMER__W32__L | 2 | 0.7755 | 0.5782 | 0.0272 | 0.015 | 0.218 | 142 / 2135 | 31 / 111 / 2104 | 16 639 / 43 200 | 6 | 9 | patience 3 exhausted |
| 2 | GRU__W16__L | 1 | 0.7624 | 0.5361 | 0.0113 | 0.006 | 0.071 | 140 / 1625 | 10 / 130 / 1615 | 14 350 / 43 200 | 1 | 4 | patience 3 exhausted |
| 2 | MLP__W1__L | 1 | 0.7679 | 0.5487 | 0.0129 | 0.007 | 0.207 | 140 / 4339 | 29 / 111 / 4310 | 16 218 / 43 200 | 1 | 4 | patience 3 exhausted |
| 2 | TCN__W16__L | 1 | 0.7619 | 0.5446 | 0.0207 | 0.011 | 0.186 | 140 / 2367 | 26 / 114 / 2341 | 15 947 / 43 200 | 1 | 4 | patience 3 exhausted |
| 2 | TRANSFORMER__W16__L | 1 | 0.7699 | 0.5538 | 0.0140 | 0.007 | 0.129 | 140 / 2439 | 18 / 122 / 2421 | 15 932 / 43 200 | 1 | 4 | patience 3 exhausted |
| 2 | GRU__W32__L | 2 | 0.7680 | 0.5683 | 0.0323 | 0.018 | 0.186 | 140 / 1471 | 26 / 114 / 1445 | 17 324 / 43 200 | 3 | 6 | patience 3 exhausted |
| 2 | TCN__W32__L | 2 | 0.7678 | 0.5555 | 0.0199 | 0.011 | 0.143 | 140 / 1875 | 20 / 120 / 1855 | 17 733 / 43 200 | 4 | 7 | patience 3 exhausted |
| 2 | TRANSFORMER__W32__L | 2 | 0.7591 | 0.5461 | 0.0279 | 0.015 | 0.207 | 140 / 1941 | 29 / 111 / 1912 | 16 661 / 43 200 | 4 | 7 | patience 3 exhausted |
| 3 | GRU__W16__L | 1 | 0.7625 | 0.5471 | 0.0222 | 0.012 | 0.206 | 136 / 2384 | 28 / 108 / 2356 | 16 185 / 43 200 | 3 | 6 | patience 3 exhausted |
| 3 | MLP__W1__L | 1 | 0.7654 | 0.5412 | 0.0105 | 0.005 | 0.191 | 136 / 4839 | 26 / 110 / 4813 | 14 121 / 43 200 | 1 | 4 | patience 3 exhausted |
| 3 | TCN__W16__L | 1 | 0.7708 | 0.5579 | 0.0162 | 0.008 | 0.191 | 136 / 3070 | 26 / 110 / 3044 | 15 728 / 43 200 | 1 | 4 | patience 3 exhausted |
| 3 | TRANSFORMER__W16__L | 1 | 0.7633 | 0.5423 | 0.0157 | 0.008 | 0.169 | 136 / 2786 | 23 / 113 / 2763 | 16 359 / 43 200 | 2 | 5 | patience 3 exhausted |
| 3 | GRU__W32__L | 2 | 0.7514 | 0.5288 | 0.0260 | 0.014 | 0.199 | 136 / 1943 | 27 / 109 / 1916 | 15 574 / 43 200 | 3 | 6 | patience 3 exhausted |
| 3 | TCN__W32__L | 2 | 0.7547 | 0.5326 | 0.0232 | 0.012 | 0.272 | 136 / 3052 | 37 / 99 / 3015 | 16 635 / 43 200 | 1 | 4 | patience 3 exhausted |
| 3 | TRANSFORMER__W32__L | 2 | 0.7693 | 0.5520 | 0.0135 | 0.007 | 0.147 | 136 / 2827 | 20 / 116 / 2807 | 14 875 / 43 200 | 1 | 4 | patience 3 exhausted |
| 4 | GRU__W16__L | 1 | 0.7698 | 0.5465 | 0.0069 | 0.004 | 0.042 | 143 / 1596 | 6 / 137 / 1590 | 15 166 / 43 200 | 1 | 4 | patience 3 exhausted |
| 4 | MLP__W1__L | 1 | 0.7754 | 0.5662 | 0.0154 | 0.008 | 0.231 | 143 / 4137 | 33 / 110 / 4104 | 16 672 / 43 200 | 2 | 5 | patience 3 exhausted |
| 4 | TCN__W16__L | 1 | 0.7846 | 0.5893 | 0.0202 | 0.011 | 0.182 | 143 / 2433 | 26 / 117 / 2407 | 18 991 / 43 200 | 7 | 10 | patience 3 exhausted |
| 4 | TRANSFORMER__W16__L | 1 | 0.7757 | 0.5602 | 0.0089 | 0.005 | 0.084 | 143 / 2568 | 12 / 131 / 2556 | 15 946 / 43 200 | 1 | 4 | patience 3 exhausted |
| 4 | GRU__W32__L | 2 | 0.7711 | 0.5688 | 0.0266 | 0.014 | 0.161 | 143 / 1589 | 23 / 120 / 1566 | 17 062 / 43 200 | 2 | 5 | patience 3 exhausted |
| 4 | TCN__W32__L | 2 | 0.7835 | 0.5874 | 0.0205 | 0.011 | 0.154 | 143 / 2007 | 22 / 121 / 1985 | 18 775 / 43 200 | 2 | 5 | patience 3 exhausted |
| 4 | TRANSFORMER__W32__L | 2 | 0.7827 | 0.5817 | 0.0162 | 0.009 | 0.154 | 143 / 2572 | 22 / 121 / 2550 | 17 452 / 43 200 | 1 | 4 | patience 3 exhausted |
| 5 | GRU__W16__L | 1 | 0.7778 | 0.5599 | 0.0044 | 0.002 | 0.027 | 147 / 1680 | 4 / 143 / 1676 | 16 092 / 43 200 | 1 | 4 | patience 3 exhausted |
| 5 | MLP__W1__L | 1 | 0.7785 | 0.5645 | 0.0074 | 0.004 | 0.109 | 147 / 4162 | 16 / 131 / 4146 | 16 006 / 43 200 | 1 | 4 | patience 3 exhausted |
| 5 | TCN__W16__L | 1 | 0.7848 | 0.5863 | 0.0168 | 0.009 | 0.150 | 147 / 2475 | 22 / 125 / 2453 | 18 481 / 43 200 | 1 | 4 | patience 3 exhausted |
| 5 | TRANSFORMER__W16__L | 1 | 0.7828 | 0.5879 | 0.0223 | 0.012 | 0.156 | 147 / 1913 | 23 / 124 / 1890 | 18 972 / 43 200 | 5 | 8 | patience 3 exhausted |
| 5 | GRU__W32__L | 2 | 0.7790 | 0.5656 | 0.0077 | 0.004 | 0.048 | 147 / 1666 | 7 / 140 / 1659 | 16 561 / 43 200 | 1 | 4 | patience 3 exhausted |
| 5 | TCN__W32__L | 2 | 0.7889 | 0.5978 | 0.0201 | 0.011 | 0.150 | 147 / 2042 | 22 / 125 / 2020 | 18 999 / 43 200 | 4 | 7 | patience 3 exhausted |
| 5 | TRANSFORMER__W32__L | 2 | 0.7841 | 0.5825 | 0.0142 | 0.008 | 0.122 | 147 / 2388 | 18 / 129 / 2370 | 18 479 / 43 200 | 1 | 4 | patience 3 exhausted |
| 6 | GRU__W16__L | 1 | 0.7900 | 0.6052 | 0.0252 | 0.014 | 0.152 | 138 / 1531 | 21 / 117 / 1510 | 19 135 / 43 200 | 3 | 6 | patience 3 exhausted |
| 6 | MLP__W1__L | 1 | 0.7906 | 0.5989 | 0.0176 | 0.009 | 0.239 | 138 / 3609 | 33 / 105 / 3576 | 17 978 / 43 200 | 4 | 7 | patience 3 exhausted |
| 6 | TCN__W16__L | 1 | 0.7949 | 0.6070 | 0.0173 | 0.009 | 0.123 | 138 / 1830 | 17 / 121 / 1813 | 18 460 / 43 200 | 4 | 7 | patience 3 exhausted |
| 6 | TRANSFORMER__W16__L | 1 | 0.7879 | 0.5917 | 0.0160 | 0.009 | 0.116 | 138 / 1867 | 16 / 122 / 1851 | 17 720 / 43 200 | 2 | 5 | patience 3 exhausted |
| 6 | GRU__W32__L | 2 | 0.7932 | 0.6210 | 0.0347 | 0.019 | 0.188 | 138 / 1361 | 26 / 112 / 1335 | 20 097 / 43 200 | 4 | 7 | patience 3 exhausted |
| 6 | TCN__W32__L | 2 | 0.7971 | 0.6061 | 0.0119 | 0.006 | 0.094 | 138 / 2043 | 13 / 125 / 2030 | 18 404 / 43 200 | 1 | 4 | patience 3 exhausted |
| 6 | TRANSFORMER__W32__L | 2 | 0.7964 | 0.6096 | 0.0168 | 0.009 | 0.123 | 138 / 1882 | 17 / 121 / 1865 | 18 635 / 43 200 | 2 | 5 | patience 3 exhausted |
| 7 | GRU__W16__L | 1 | 0.7736 | 0.5601 | 0.0128 | 0.007 | 0.108 | 139 / 2199 | 15 / 124 / 2184 | 15 521 / 43 200 | 1 | 4 | patience 3 exhausted |
| 7 | MLP__W1__L | 1 | 0.7758 | 0.5603 | 0.0087 | 0.005 | 0.129 | 139 / 3991 | 18 / 121 / 3973 | 15 356 / 43 200 | 1 | 4 | patience 3 exhausted |
| 7 | TCN__W16__L | 1 | 0.7796 | 0.5767 | 0.0175 | 0.009 | 0.187 | 139 / 2836 | 26 / 113 / 2810 | 16 817 / 43 200 | 1 | 4 | patience 3 exhausted |
| 7 | TRANSFORMER__W16__L | 1 | 0.7716 | 0.5611 | 0.0178 | 0.010 | 0.144 | 139 / 2105 | 20 / 119 / 2085 | 16 095 / 43 200 | 2 | 5 | patience 3 exhausted |
| 7 | GRU__W32__L | 2 | 0.7745 | 0.5624 | 0.0135 | 0.007 | 0.101 | 139 / 1940 | 14 / 125 / 1926 | 15 458 / 43 200 | 1 | 4 | patience 3 exhausted |
| 7 | TCN__W32__L | 2 | 0.7672 | 0.5601 | 0.0257 | 0.014 | 0.252 | 139 / 2580 | 35 / 104 / 2545 | 17 976 / 43 200 | 2 | 5 | patience 3 exhausted |
| 7 | TRANSFORMER__W32__L | 2 | 0.7792 | 0.5742 | 0.0158 | 0.008 | 0.144 | 139 / 2385 | 20 / 119 / 2365 | 16 440 / 43 200 | 1 | 4 | patience 3 exhausted |
| 8 | GRU__W16__L | 1 | 0.7697 | 0.5499 | 0.0106 | 0.006 | 0.064 | 141 / 1563 | 9 / 132 / 1554 | 14 991 / 43 200 | 1 | 4 | patience 3 exhausted |
| 8 | MLP__W1__L | 1 | 0.7836 | 0.5739 | 0.0068 | 0.004 | 0.099 | 141 / 3970 | 14 / 127 / 3956 | 16 308 / 43 200 | 1 | 4 | patience 3 exhausted |
| 8 | TCN__W16__L | 1 | 0.7906 | 0.5929 | 0.0118 | 0.006 | 0.092 | 141 / 2071 | 13 / 128 / 2058 | 17 203 / 43 200 | 1 | 4 | patience 3 exhausted |
| 8 | TRANSFORMER__W16__L | 1 | 0.7746 | 0.5745 | 0.0253 | 0.014 | 0.191 | 141 / 1993 | 27 / 114 / 1966 | 17 124 / 43 200 | 4 | 7 | patience 3 exhausted |
| 8 | GRU__W32__L | 2 | 0.7749 | 0.5606 | 0.0108 | 0.006 | 0.064 | 141 / 1522 | 9 / 132 / 1513 | 15 880 / 43 200 | 1 | 4 | patience 3 exhausted |
| 8 | TCN__W32__L | 2 | 0.7891 | 0.5936 | 0.0153 | 0.008 | 0.113 | 141 / 1944 | 16 / 125 / 1928 | 17 826 / 43 200 | 4 | 7 | patience 3 exhausted |
| 8 | TRANSFORMER__W32__L | 2 | 0.7842 | 0.5825 | 0.0141 | 0.008 | 0.113 | 141 / 2131 | 16 / 125 / 2115 | 16 966 / 43 200 | 1 | 4 | patience 3 exhausted |

Etap 2: najlepsza epoka = 1 w 14 z 27 fitów; średnio 5.19 epoki / fit; zatrzymane przez pułap 15 epok: 0. Pominięte kroki NaN/inf: 0; OOM: 0.

## 10. Krzywe nowych fitów: J walidacji i diagnostyczna strata treningowa (CE)

| fold | model | J walidacji po epokach (* = nowe najlepsze) | strata treningowa po epokach |
|---:|---|---|---|
| 0 | TCN__W32__L | 0.7891* 0.7991 0.8023 0.7966 | 0.4957 0.1390 0.0608 0.0379 |
| 0 | GRU__W32__L | 0.7690* 0.7892 0.7874 0.7896 | 0.6171 0.3125 0.1048 0.0494 |
| 0 | TRANSFORMER__W32__L | 0.7887* 0.8044 0.7967 0.8002 | 0.5584 0.2137 0.0982 0.0626 |
| 1 | TCN__W32__L | 0.8010* 0.7938* 0.7936* 0.8013 0.7934* 0.7974 0.7994 0.7952 | 0.5047 0.1546 0.0678 0.0421 0.0297 0.0216 0.0158 0.0116 |
| 1 | GRU__W32__L | 0.7748* 0.7814 0.7859 0.7858 | 0.6156 0.3432 0.1135 0.0506 |
| 1 | TRANSFORMER__W32__L | 0.7784* 0.7849 0.7803 0.7774* 0.7776 0.7755* 0.7788 0.7791 0.7779 | 0.5634 0.2331 0.1090 0.0673 0.0481 0.0369 0.0274 0.0211 0.0158 |
| 2 | TCN__W32__L | 0.7730* 0.7763 0.7713* 0.7678* 0.7797 0.7812 0.7833 | 0.5053 0.1492 0.0675 0.0421 0.0304 0.0228 0.0166 |
| 2 | GRU__W32__L | 0.7688* 0.7696 0.7680* 0.7725 0.7782 0.7842 | 0.6218 0.3469 0.1189 0.0512 0.0322 0.0228 |
| 2 | TRANSFORMER__W32__L | 0.7637* 0.7648 0.7688 0.7591* 0.7685 0.7629 0.7707 | 0.5705 0.2420 0.1147 0.0712 0.0502 0.0378 0.0291 |
| 3 | TCN__W32__L | 0.7547* 0.7783 0.7818 0.7863 | 0.4960 0.1471 0.0671 0.0427 |
| 3 | GRU__W32__L | 0.7684* 0.7552* 0.7514* 0.7524 0.7798 0.7760 | 0.6152 0.3223 0.1064 0.0486 0.0311 0.0225 |
| 3 | TRANSFORMER__W32__L | 0.7693* 0.7799 0.7775 0.7800 | 0.5635 0.2386 0.1141 0.0724 |
| 4 | TCN__W32__L | 0.7964* 0.7835* 0.7898 0.7927 0.7993 | 0.5065 0.1506 0.0705 0.0455 0.0326 |
| 4 | GRU__W32__L | 0.7713* 0.7711* 0.7746 0.7776 0.7844 | 0.6241 0.3351 0.1147 0.0535 0.0340 |
| 4 | TRANSFORMER__W32__L | 0.7827* 0.7843 0.7857 0.7846 | 0.5744 0.2593 0.1249 0.0772 |
| 5 | TCN__W32__L | 0.7896* 0.7905 0.7911 0.7889* 0.8012 0.7935 0.7943 | 0.5111 0.1541 0.0723 0.0465 0.0338 0.0252 0.0189 |
| 5 | GRU__W32__L | 0.7790* 0.7807 0.7992 0.7879 | 0.6271 0.3390 0.1109 0.0526 |
| 5 | TRANSFORMER__W32__L | 0.7841* 0.7857 0.7919 0.7934 | 0.5795 0.2646 0.1273 0.0782 |
| 6 | TCN__W32__L | 0.7971* 0.8068 0.8079 0.7999 | 0.5081 0.1498 0.0712 0.0470 |
| 6 | GRU__W32__L | 0.7965* 0.7972 0.7983 0.7932* 0.8022 0.8005 0.8004 | 0.6266 0.3253 0.1048 0.0498 0.0327 0.0236 0.0183 |
| 6 | TRANSFORMER__W32__L | 0.7974* 0.7964* 0.8096 0.8074 0.8040 | 0.5831 0.2744 0.1305 0.0803 0.0566 |
| 7 | TCN__W32__L | 0.7850* 0.7672* 0.7805 0.7884 0.7817 | 0.5104 0.1530 0.0733 0.0485 0.0356 |
| 7 | GRU__W32__L | 0.7745* 0.7814 0.7865 0.7852 | 0.6345 0.3325 0.1091 0.0503 |
| 7 | TRANSFORMER__W32__L | 0.7792* 0.7817 0.7890 0.7841 | 0.5874 0.2778 0.1328 0.0816 |
| 8 | TCN__W32__L | 0.7897* 0.7912 0.7989 0.7891* 0.7905 0.7990 0.7926 | 0.5091 0.1504 0.0739 0.0495 0.0361 0.0273 0.0208 |
| 8 | GRU__W32__L | 0.7749* 0.7836 0.7943 0.7856 | 0.6324 0.3265 0.1056 0.0508 |
| 8 | TRANSFORMER__W32__L | 0.7842* 0.7920 0.7942 0.7917 | 0.5892 0.2829 0.1338 0.0810 |

## 11. Metryki treningowe najlepszych wag nowych fitów (pełny zakres uczący foldu)

| fold | model | J | L_pos | F1 | błędne min / wiersze | zm. ref / pred | traf. / pom. / dod. |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | TCN__W32__L | 0.5693 | 0.1949 | 0.0562 | 23 245 / 283 032 | 861 / 7499 | 235 / 626 / 7264 |
| 0 | GRU__W32__L | 0.7094 | 0.4410 | 0.0222 | 58 180 / 283 032 | 861 / 8220 | 101 / 760 / 8119 |
| 0 | TRANSFORMER__W32__L | 0.6101 | 0.2633 | 0.0431 | 35 484 / 283 032 | 861 / 10603 | 247 / 614 / 10356 |
| 1 | TCN__W32__L | 0.1267 | 0.0179 | 0.7644 | 1 800 / 326 232 | 1020 / 1578 | 993 / 27 / 585 |
| 1 | GRU__W32__L | 0.7236 | 0.4634 | 0.0162 | 70 132 / 326 232 | 1020 / 9817 | 88 / 932 / 9729 |
| 1 | TRANSFORMER__W32__L | 0.1507 | 0.0113 | 0.7099 | 2 358 / 326 232 | 1020 / 1758 | 986 / 34 / 772 |
| 2 | TCN__W32__L | 0.1552 | 0.0137 | 0.7033 | 2 672 / 369 432 | 1159 / 1986 | 1106 / 53 / 880 |
| 2 | GRU__W32__L | 0.3555 | 0.0644 | 0.3535 | 9 099 / 369 432 | 1159 / 3679 | 855 / 304 / 2824 |
| 2 | TRANSFORMER__W32__L | 0.2381 | 0.0302 | 0.5540 | 4 200 / 369 432 | 1159 / 2682 | 1064 / 95 / 1618 |
| 3 | TCN__W32__L | 0.5871 | 0.2367 | 0.0624 | 36 504 / 412 632 | 1291 / 12237 | 422 / 869 / 11815 |
| 3 | GRU__W32__L | 0.3323 | 0.0518 | 0.3872 | 8 719 / 412 632 | 1291 / 3802 | 986 / 305 / 2816 |
| 3 | TRANSFORMER__W32__L | 0.6675 | 0.3746 | 0.0395 | 57 388 / 412 632 | 1291 / 16967 | 361 / 930 / 16606 |
| 4 | TCN__W32__L | 0.4111 | 0.0639 | 0.2416 | 13 940 / 455 832 | 1466 / 6215 | 928 / 538 / 5287 |
| 4 | GRU__W32__L | 0.5228 | 0.1730 | 0.1274 | 31 301 / 455 832 | 1466 / 8318 | 623 / 843 / 7695 |
| 4 | TRANSFORMER__W32__L | 0.6554 | 0.3453 | 0.0345 | 63 656 / 455 832 | 1466 / 18891 | 351 / 1115 / 18540 |
| 5 | TCN__W32__L | 0.2239 | 0.0200 | 0.5721 | 4 922 / 499 032 | 1603 / 3728 | 1525 / 78 / 2203 |
| 5 | GRU__W32__L | 0.7205 | 0.4605 | 0.0195 | 109 614 / 499 032 | 1603 / 17311 | 184 / 1419 / 17127 |
| 5 | TRANSFORMER__W32__L | 0.6495 | 0.3306 | 0.0315 | 73 511 / 499 032 | 1603 / 21100 | 358 / 1245 / 20742 |
| 6 | TCN__W32__L | 0.6061 | 0.2604 | 0.0482 | 51 293 / 542 232 | 1750 / 15508 | 416 / 1334 / 15092 |
| 6 | GRU__W32__L | 0.2198 | 0.0340 | 0.5945 | 6 362 / 542 232 | 1750 / 3535 | 1571 / 179 / 1964 |
| 6 | TRANSFORMER__W32__L | 0.5054 | 0.1412 | 0.1304 | 31 518 / 542 232 | 1750 / 11943 | 893 / 857 / 11050 |
| 7 | TCN__W32__L | 0.4024 | 0.0568 | 0.2520 | 17 437 / 585 432 | 1891 / 8815 | 1349 / 542 / 7466 |
| 7 | GRU__W32__L | 0.7158 | 0.4494 | 0.0178 | 130 288 / 585 432 | 1891 / 19122 | 187 / 1704 / 18935 |
| 7 | TRANSFORMER__W32__L | 0.6575 | 0.3491 | 0.0342 | 91 874 / 585 432 | 1891 / 24396 | 449 / 1442 / 23947 |
| 8 | TCN__W32__L | 0.2204 | 0.0165 | 0.5756 | 6 840 / 628 632 | 2020 / 4519 | 1882 / 138 / 2637 |
| 8 | GRU__W32__L | 0.7207 | 0.4640 | 0.0225 | 140 428 / 628 632 | 2020 / 22946 | 281 / 1739 / 22665 |
| 8 | TRANSFORMER__W32__L | 0.6739 | 0.3784 | 0.0306 | 105 523 / 628 632 | 2020 / 27288 | 449 / 1571 / 26839 |

## 12. Czas, cache i zasoby (etap 2)

- Dane (siatka + cechy + audyt): 1.8 s.
- Referencje: 1.6 s — z cache 18 / 18, policzone 0 (ten sam katalog i klucz co etap 1).
- Przygotowanie foldów (etykiety, preprocessing, host→GPU): 13.0 s.
- Fity (suma zapisanych epok): 54.1 min — trening 51.1 min, walidacja 3.0 min, zapisy 4.0 s, pełne J treningu najlepszych wag 5.4 min.
- Zegar ostatniego startu procesu: 59.9 min (2026-11-12T16:15:06.581294+00:00 → 2026-11-12T17:15:01.068516+00:00).
- Kosztorys przed startem (tylko 27 fitów W32 L; profil przeskalowany stosunkiem pomiar / profil tej samej architektury W16): ok. 0,96 h fitów przy 4,83 epoki / fit … 2,99 h przy pułapie; surowy profil w logu 1 h 27 min (E = 6, ze stałą referencji 1062 s) … 3 h 03 min (E = 15).

| model | suma czasu 9 fitów | epoki łącznie | s / epokę (średnio) | pomiar / profil | szczyt VRAM |
|---|---:|---:|---:|---:|---:|
| TCN__W32__L | 18.0 min | 51 | 21.1 | 1.13 | 0.87 GB |
| GRU__W32__L | 10.3 min | 44 | 14.0 | 1.03 | 1.65 GB |
| TRANSFORMER__W32__L | 25.9 min | 45 | 34.5 | 0.84 | 1.53 GB |

## 13. Poprawione ETA późniejszych etapów (szacunek, nic nie uruchomiono)

Profil przeskalowany medianą stosunku pomiar / profil 7 wykonanych konfiguracji (1.08); 9 foldów; „średnio” = 4.98 epoki / fit (63 fity), „pułap” = 15; referencje z cache.

| zakres (niezatwierdzony) | konfiguracje | fity | średnio | pułap |
|---|---|---:|---:|---:|
| W64 L | TCN__W64__L, GRU__W64__L, TRANSFORMER__W64__L | 27 | 1 h 59 min | 5 h 59 min |
| S | MLP__W1__S, TCN__W16__S, TCN__W32__S, TCN__W64__S, GRU__W16__S, GRU__W32__S, GRU__W64__S, TRANSFORMER__W16__S, TRANSFORMER__W32__S, TRANSFORMER__W64__S | 90 | 2 h 37 min | 7 h 53 min |

## 14. Czy okno 32 pomaga? (opis faktów, bez nowego progu uznania)

- **TCN**: średnie ΔJ -0.001779 (W32 lepsze w 5, gorsze w 4, remis 0 z 9 foldów); część pozycyjna -0.001059, część zdarzeń -0.000720; trafione zmiany referencji 198 → 203 (z 1274), zmiany predykcji 21 955 → 20 155; błędne minuty 157 994 → 162 404.
- **GRU**: średnie ΔJ +0.000387 (W32 lepsze w 2, gorsze w 7, remis 0 z 9 foldów); część pozycyjna +0.003914, część zdarzeń -0.003527; trafione zmiany referencji 115 → 158 (z 1274), zmiany predykcji 16 236 → 14 955; błędne minuty 142 151 → 148 606.
- **TRANSFORMER**: średnie ΔJ +0.004579 (W32 lepsze w 2, gorsze w 7, remis 0 z 9 foldów); część pozycyjna +0.005718, część zdarzeń -0.001139; trafione zmiany referencji 168 → 199 (z 1274), zmiany predykcji 20 537 → 21 027; błędne minuty 149 474 → 154 346.

Średnio W32 obniża J w 1 z 3 architektur (TCN). Lider 7 konfiguracji: **GRU__W16__L** (etap 1), średnie J 0.7724665; różnica względem GRU W16 L: +0.0000000. Foldy nie są niezależne, a różnice są rzędu rozrzutu po foldach — to opis, nie test istotności; lider nie jest zwycięzcą całego porównania.
