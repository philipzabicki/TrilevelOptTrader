# Student z rynku — expanding: końcowe podsumowanie porównania L (etapy 1–4, 10 konfiguracji × 9 foldów) (2026-11-12)

Protokół `student_expanding_v1` ([kontrakt §11–§14](../docs/student_expanding_performance_contract.md)), config `configs/student_expanding_v1.json`, instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE4_EXPANDING_20261112.md` v1. Notatki etapów: [1](student_expanding_stage1_20261112.md), [2](student_expanding_stage2_20261112.md), [3](student_expanding_stage3_20261112.md), [4](student_expanding_stage4_20261112.md).

**Status: COMPLETE — 81 istniejących + 9 nowych fitów; zestawienie 10 konfiguracji / 90 unikalnych par model–fold.** Źródło prawdy: `train.json` / `inputs.json` / `plan.json` czterech katalogów (ranking: `data/results/students/expanding/compare/stage4_20261112/comparison_final.json`, wybór: `selected_recipe.json`); tabela maszynowa (90 wierszy, etap, ścieżka źródła, pełna precyzja, krzywe): [student_expanding_summary_20261112.csv](student_expanding_summary_20261112.csv). CSV etapu 2 zawiera też etap 1 — nie był sumowany; każda para występuje dokładnie raz. Kopie małych plików maszynowych w Git: [student_expanding_summary_20261112_comparison_final.json](student_expanding_summary_20261112_comparison_final.json), [student_expanding_summary_20261112_selected_recipe.json](student_expanding_summary_20261112_selected_recipe.json).

## 1. Zwycięska konfiguracja (ustalona reguła: najniższe średnie J po 9 foldach)

**GRU W16 L** (`GRU__W16__L`, etap 1): 2 031 179 parametrów, szerokość 456, głębokość 2; średnie J **0.7724665** (sd 0.0089, min 0.7624, max 0.7900); śr. L_position 0.557797, śr. F1_TOL5 0.012864.

J zwycięzcy w foldach 0–8: 0.7668, 0.7796, 0.7624, 0.7625, 0.7698, 0.7778, 0.7900, 0.7736, 0.7697.

Przewaga nad drugą konfiguracją `GRU__W32__L` (0.7728532): **0.0003866** średniego J; w parach foldów zwycięzca lepszy w 7, gorszy w 2, remis w 0 z 9 (ΔJ druga − zwycięzca: -0.0111 … +0.0056). Foldy mają wspólny początek treningu — to nie jest test istotności.

Receptura zapisana w `data/results/students/expanding/compare/stage4_20261112/selected_recipe.json`: rodzina / okno / rozmiar / specyfikacja sieci, ustawienia uczenia i stoppingu, cechy, etykiety, reguła foldów, źródła. To **wybór sposobu budowy Studenta**, nie gotowy model końcowy: żaden checkpoint foldu nie zastępuje fitu na całym developmencie; sposób refitu i ewentualny holdout to późniejsze, osobno zatwierdzane zadania.

## 2. Ranking 10 konfiguracji

| # | model | etap | historia | parametry | szer. | głęb. | średnie J | sd | min | max | śr. L_position | śr. F1_TOL5 | Δ do zwycięzcy |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | GRU__W16__L | 1 | 16 | 2 031 179 | 456 | 2 | **0.7724665** | 0.0089 | 0.7624 | 0.7900 | 0.557797 | 0.012864 | +0.0000000 |
| 2 | GRU__W32__L | 2 | 32 | 2 031 179 | 456 | 2 | **0.7728532** | 0.0110 | 0.7514 | 0.7932 | 0.565626 | 0.019919 | +0.0003866 |
| 3 | GRU__W64__L | 3 | 64 | 2 031 179 | 456 | 2 | **0.7741524** | 0.0091 | 0.7619 | 0.7908 | 0.566606 | 0.018301 | +0.0016858 |
| 4 | TRANSFORMER__W16__L | 1 | 16 | 1 988 227 | 200 | 4 | **0.7753252** | 0.0071 | 0.7633 | 0.7879 | 0.566553 | 0.015902 | +0.0028587 |
| 5 | MLP__W1__L | 1 | 1 | 1 981 955 | 344 | 4 | **0.7763125** | 0.0076 | 0.7654 | 0.7906 | 0.563577 | 0.010952 | +0.0038459 |
| 6 | TRANSFORMER__W64__L | 4 | 64 | 1 997 827 | 200 | 4 | **0.7786233** | 0.0139 | 0.7574 | 0.7999 | 0.577592 | 0.020345 | +0.0061568 |
| 7 | TRANSFORMER__W32__L | 2 | 32 | 1 991 427 | 200 | 4 | **0.7799046** | 0.0109 | 0.7591 | 0.7964 | 0.577989 | 0.018180 | +0.0074380 |
| 8 | TCN__W32__L | 2 | 32 | 1 957 987 | 280 | 4 | **0.7811891** | 0.0144 | 0.7547 | 0.7971 | 0.581005 | 0.018627 | +0.0087225 |
| 9 | TCN__W16__L | 1 | 16 | 2 021 107 | 328 | 3 | **0.7829681** | 0.0115 | 0.7619 | 0.7987 | 0.583124 | 0.017188 | +0.0105015 |
| 10 | TCN__W64__L | 3 | 64 | 2 038 915 | 256 | 5 | **0.7838463** | 0.0146 | 0.7532 | 0.7989 | 0.588300 | 0.020608 | +0.0113798 |

Sortowanie pełnej precyzji; remisy (bez zmian): niższe średnie L_position → wyższe średnie F1_TOL5 → mniej parametrów → krótsze okno → stabilny identyfikator. Foldy wygrane (najniższe J w foldzie wśród 10): GRU__W16__L 3, GRU__W64__L 2, GRU__W32__L 1, TCN__W32__L 1, TCN__W64__L 1, TRANSFORMER__W16__L 1.

## 3. J każdej konfiguracji w każdym foldzie

| fold | walidacja (UTC) | zm. ref. | GRU__W16__L | GRU__W32__L | GRU__W64__L | TRANSFORMER__W16__L | MLP__W1__L | TRANSFORMER__W64__L | TRANSFORMER__W32__L | TCN__W32__L | TCN__W16__L | TCN__W64__L | najlepszy |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 2025-11-04 → 2025-12-04 | 148 | 0.7668 | 0.7690 | 0.7709 | 0.7765 | 0.7756 | 0.7825 | 0.7887 | 0.7891 | 0.7987 | 0.7989 | GRU__W16__L |
| 1 | 2025-12-04 → 2026-01-03 | 142 | 0.7796 | 0.7748 | 0.7741 | 0.7757 | 0.7741 | 0.7752 | 0.7755 | 0.7934 | 0.7809 | 0.7840 | GRU__W64__L |
| 2 | 2026-01-03 → 2026-02-02 | 140 | 0.7624 | 0.7680 | 0.7673 | 0.7699 | 0.7679 | 0.7574 | 0.7591 | 0.7678 | 0.7619 | 0.7532 | TCN__W64__L |
| 3 | 2026-02-02 → 2026-03-04 | 136 | 0.7625 | 0.7514 | 0.7619 | 0.7633 | 0.7654 | 0.7575 | 0.7693 | 0.7547 | 0.7708 | 0.7671 | GRU__W32__L |
| 4 | 2026-03-04 → 2026-04-03 | 143 | 0.7698 | 0.7711 | 0.7700 | 0.7757 | 0.7754 | 0.7789 | 0.7827 | 0.7835 | 0.7846 | 0.7883 | GRU__W16__L |
| 5 | 2026-04-03 → 2026-05-03 | 147 | 0.7778 | 0.7790 | 0.7804 | 0.7828 | 0.7785 | 0.7809 | 0.7841 | 0.7889 | 0.7848 | 0.7947 | GRU__W16__L |
| 6 | 2026-05-03 → 2026-06-02 | 138 | 0.7900 | 0.7932 | 0.7908 | 0.7879 | 0.7906 | 0.7999 | 0.7964 | 0.7971 | 0.7949 | 0.7925 | TRANSFORMER__W16__L |
| 7 | 2026-06-02 → 2026-07-02 | 139 | 0.7736 | 0.7745 | 0.7836 | 0.7716 | 0.7758 | 0.7882 | 0.7792 | 0.7672 | 0.7796 | 0.7855 | TCN__W32__L |
| 8 | 2026-07-02 → 2026-08-01 | 141 | 0.7697 | 0.7749 | 0.7684 | 0.7746 | 0.7836 | 0.7871 | 0.7842 | 0.7891 | 0.7906 | 0.7905 | GRU__W64__L |

## 4. Co daje historia? (te same foldy, Δ = dłuższe − krótsze okno; ujemne ΔJ = poprawa)

Rozbicie dokładne: ΔJ = 0,5·ΔL_position − 0,5·ΔF1_TOL5. Liczby foldów: lepsze / gorsze / remisy (z 9).

| rodzina | porównanie | śr. ΔJ | lepsze / gorsze / remisy | śr. 0,5·ΔL_pos | śr. −0,5·ΔF1 | ΔJ min … max |
|---|---|---:|---:|---:|---:|---:|
| TCN | W32 − W16 | -0.001779 | 5 / 4 / 0 | -0.001059 | -0.000720 | -0.0162 … +0.0125 |
| TCN | W64 − W32 | +0.002657 | 3 / 6 / 0 | +0.003648 | -0.000990 | -0.0146 … +0.0183 |
| TCN | W64 − W16 | +0.000878 | 4 / 5 / 0 | +0.002588 | -0.001710 | -0.0087 … +0.0100 |
| GRU | W32 − W16 | +0.000387 | 2 / 7 / 0 | +0.003914 | -0.003527 | -0.0111 … +0.0056 |
| GRU | W64 − W32 | +0.001299 | 5 / 4 / 0 | +0.000490 | +0.000809 | -0.0064 … +0.0105 |
| GRU | W64 − W16 | +0.001686 | 3 / 6 / 0 | +0.004404 | -0.002718 | -0.0055 … +0.0100 |
| TRANSFORMER | W32 − W16 | +0.004579 | 2 / 7 / 0 | +0.005718 | -0.001139 | -0.0108 … +0.0122 |
| TRANSFORMER | W64 − W32 | -0.001281 | 6 / 3 / 0 | -0.000198 | -0.001083 | -0.0117 … +0.0090 |
| TRANSFORMER | W64 − W16 | +0.003298 | 4 / 5 / 0 | +0.005519 | -0.002221 | -0.0125 … +0.0166 |

| rodzina | szerokość / głębokość W16 → W32 → W64 | parametry W16 → W32 → W64 | śr. J W16 → W32 → W64 |
|---|---|---|---|
| TCN | 328 / 3 → 280 / 4 → 256 / 5 | 2 021 107 → 1 957 987 → 2 038 915 | 0.782968 → 0.781189 → 0.783846 |
| GRU | 456 / 2 → 456 / 2 → 456 / 2 | 2 031 179 → 2 031 179 → 2 031 179 | 0.772467 → 0.772853 → 0.774152 |
| TRANSFORMER | 200 / 4 → 200 / 4 → 200 / 4 | 1 988 227 → 1 991 427 → 1 997 827 | 0.775325 → 0.779905 → 0.778623 |

**TCN:** głębokość wynika z reguły pola recepcyjnego, a szerokość z budżetu ~2 mln parametrów, więc wraz z oknem zmienia się cała sieć (W16: głębokość 3, szerokość 328; W64: głębokość 5, szerokość 256). Porównanie gotowych konfiguracji TCN nie izoluje samej długości historii. GRU i TRANSFORMER zachowują recepturę (inna tylko długość sekwencji; szerokość GRU dopasowana do budżetu parametrów).

### Modele sekwencyjne względem kontroli MLP W1 L (te same foldy; Δ = model − MLP)

| model | śr. ΔJ | lepsze / gorsze / remisy | śr. 0,5·ΔL_pos | śr. −0,5·ΔF1 | ΔJ min … max |
|---|---:|---:|---:|---:|---:|
| GRU__W16__L | -0.003846 | 8 / 1 / 0 | -0.002890 | -0.000956 | -0.0139 … +0.0055 |
| GRU__W32__L | -0.003459 | 5 / 4 / 0 | +0.001024 | -0.004484 | -0.0140 … +0.0025 |
| GRU__W64__L | -0.002160 | 6 / 3 / 0 | +0.001514 | -0.003674 | -0.0151 … +0.0078 |
| TRANSFORMER__W16__L | -0.000987 | 4 / 5 / 0 | +0.001488 | -0.002475 | -0.0090 … +0.0043 |
| TRANSFORMER__W64__L | +0.002311 | 2 / 7 / 0 | +0.007007 | -0.004696 | -0.0105 … +0.0124 |
| TRANSFORMER__W32__L | +0.003592 | 1 / 8 / 0 | +0.007206 | -0.003614 | -0.0087 … +0.0131 |
| TCN__W32__L | +0.004877 | 3 / 6 / 0 | +0.008714 | -0.003837 | -0.0107 … +0.0193 |
| TCN__W16__L | +0.006656 | 1 / 8 / 0 | +0.009773 | -0.003118 | -0.0059 … +0.0231 |
| TCN__W64__L | +0.007534 | 1 / 8 / 0 | +0.012362 | -0.004828 | -0.0147 … +0.0233 |

### J w foldach według okna (te same foldy)

| fold | TCN W16 | TCN W32 | TCN W64 | GRU W16 | GRU W32 | GRU W64 | TRANSFORMER W16 | TRANSFORMER W32 | TRANSFORMER W64 | MLP W1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.7987 | 0.7891 | 0.7989 | 0.7668 | 0.7690 | 0.7709 | 0.7765 | 0.7887 | 0.7825 | 0.7756 |
| 1 | 0.7809 | 0.7934 | 0.7840 | 0.7796 | 0.7748 | 0.7741 | 0.7757 | 0.7755 | 0.7752 | 0.7741 |
| 2 | 0.7619 | 0.7678 | 0.7532 | 0.7624 | 0.7680 | 0.7673 | 0.7699 | 0.7591 | 0.7574 | 0.7679 |
| 3 | 0.7708 | 0.7547 | 0.7671 | 0.7625 | 0.7514 | 0.7619 | 0.7633 | 0.7693 | 0.7575 | 0.7654 |
| 4 | 0.7846 | 0.7835 | 0.7883 | 0.7698 | 0.7711 | 0.7700 | 0.7757 | 0.7827 | 0.7789 | 0.7754 |
| 5 | 0.7848 | 0.7889 | 0.7947 | 0.7778 | 0.7790 | 0.7804 | 0.7828 | 0.7841 | 0.7809 | 0.7785 |
| 6 | 0.7949 | 0.7971 | 0.7925 | 0.7900 | 0.7932 | 0.7908 | 0.7879 | 0.7964 | 0.7999 | 0.7906 |
| 7 | 0.7796 | 0.7672 | 0.7855 | 0.7736 | 0.7745 | 0.7836 | 0.7716 | 0.7792 | 0.7882 | 0.7758 |
| 8 | 0.7906 | 0.7891 | 0.7905 | 0.7697 | 0.7749 | 0.7684 | 0.7746 | 0.7842 | 0.7871 | 0.7836 |

## 5. Zgodność pozycji czy trafianie zmian? (suma 9 bloków walidacji)

Zmiany referencji liczone raz na fold (identyczne dla wszystkich modeli foldu): łącznie **1274** w 9 blokach (nie 10 × tyle). Śr. L_position i śr. F1_TOL5 = średnie po foldach (jak w J). Precision / recall poniżej to **diagnostyka z sum zdarzeń** (trafione / zmiany predykcji, trafione / zmiany referencji; ±5 min w obrębie bloku), nie definicja J. L_position jest zbalansowany po klasach, więc jego poprawa nie musi oznaczać mniej błędnych minut — błędne minuty podane dokładnie.

| model | śr. L_pos | śr. F1 | prec. (sumy) | recall (sumy) | trafione | pominięte | dodatkowe | zmiany pred. | pred. / ref. | błędne min / wiersze | zgodność pozycji |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRU__W16__L | 0.5578 | 0.0129 | 0.0071 | 0.0903 | 115 | 1159 | 16 121 | 16 236 | 12.7 | 142 151 / 388 800 | 0.6344 |
| GRU__W32__L | 0.5656 | 0.0199 | 0.0106 | 0.1240 | 158 | 1116 | 14 797 | 14 955 | 11.7 | 148 606 / 388 800 | 0.6178 |
| GRU__W64__L | 0.5666 | 0.0183 | 0.0099 | 0.1170 | 149 | 1125 | 14 879 | 15 028 | 11.8 | 147 769 / 388 800 | 0.6199 |
| TRANSFORMER__W16__L | 0.5666 | 0.0159 | 0.0082 | 0.1319 | 168 | 1106 | 20 369 | 20 537 | 16.1 | 149 474 / 388 800 | 0.6156 |
| MLP__W1__L | 0.5636 | 0.0110 | 0.0056 | 0.1680 | 214 | 1060 | 37 935 | 38 149 | 29.9 | 143 455 / 388 800 | 0.6310 |
| TRANSFORMER__W64__L | 0.5776 | 0.0203 | 0.0107 | 0.1617 | 206 | 1068 | 18 999 | 19 205 | 15.1 | 160 677 / 388 800 | 0.5867 |
| TRANSFORMER__W32__L | 0.5780 | 0.0182 | 0.0095 | 0.1562 | 199 | 1075 | 20 828 | 21 027 | 16.5 | 154 346 / 388 800 | 0.6030 |
| TCN__W32__L | 0.5810 | 0.0186 | 0.0101 | 0.1593 | 203 | 1071 | 19 952 | 20 155 | 15.8 | 162 404 / 388 800 | 0.5823 |
| TCN__W16__L | 0.5831 | 0.0172 | 0.0090 | 0.1554 | 198 | 1076 | 21 757 | 21 955 | 17.2 | 157 994 / 388 800 | 0.5936 |
| TCN__W64__L | 0.5883 | 0.0206 | 0.0108 | 0.1782 | 227 | 1047 | 20 772 | 20 999 | 16.5 | 166 339 / 388 800 | 0.5722 |

Zwycięzca: 0,5·śr. L_position = 0.2789, 0,5·(1 − śr. F1) = 0.4936 — J wyznacza głównie składnik pozycyjny; zmiany predykcji 12.7× liczniejsze niż zmiany referencji.

## 6. Przebieg uczenia (z zapisów; stopping bez zmian)

| model | śr. epoki | najlepsza epoka (1 / 2 / 3 / ≥4) | powód: patience / pułap | pominięte kroki | śr. J tren. najl. wag | śr. J wal. | śr. błędne min tren. / wiersze |
|---|---:|---:|---:|---:|---:|---:|---:|
| GRU__W16__L | 4.44 | 7 / 0 / 2 / 0 | 9 / 0 | 0 | 0.6554 | 0.7725 | 757 803 / 4 102 488 |
| GRU__W32__L | 4.89 | 5 / 1 / 2 / 1 | 9 / 0 | 0 | 0.5578 | 0.7729 | 564 123 / 4 102 488 |
| GRU__W64__L | 4.78 | 7 / 0 / 0 / 2 | 9 / 0 | 0 | 0.5811 | 0.7742 | 638 789 / 4 102 488 |
| TRANSFORMER__W16__L | 5.22 | 3 / 4 / 0 / 2 | 9 / 0 | 0 | 0.5729 | 0.7753 | 415 412 / 4 102 488 |
| MLP__W1__L | 4.44 | 7 / 1 / 0 / 1 | 9 / 0 | 0 | 0.6793 | 0.7763 | 731 413 / 4 102 488 |
| TRANSFORMER__W64__L | 5.22 | 3 / 3 / 2 / 1 | 9 / 0 | 0 | 0.3846 | 0.7786 | 144 625 / 4 102 488 |
| TRANSFORMER__W32__L | 5.00 | 6 / 1 / 0 / 2 | 9 / 0 | 0 | 0.5342 | 0.7799 | 465 512 / 4 102 488 |
| TCN__W32__L | 5.67 | 3 / 2 / 0 / 4 | 9 / 0 | 0 | 0.3669 | 0.7812 | 158 653 / 4 102 488 |
| TCN__W16__L | 5.22 | 6 / 0 / 1 / 2 | 9 / 0 | 0 | 0.4867 | 0.7830 | 310 887 / 4 102 488 |
| TCN__W64__L | 4.89 | 5 / 2 / 0 / 2 | 9 / 0 | 0 | 0.4136 | 0.7838 | 197 815 / 4 102 488 |

Średnie krzywe po foldach (epoka k: średnia z fitów, które ją wykonały; n = liczba fitów). J walidacji liczone na pełnym bloku po każdej epoce; diagnostyczna CE = CE stałej podpróbki treningowej 8192 wierszy po epoce (walidacyjna CE nie jest zapisywana per epoka). Pełne krzywe każdej z 90 par: CSV.

| model | J walidacji: epoka 1, 2, 3, … (n) | diagnostyczna CE (podpróbka tren.) |
|---|---|---|
| GRU__W16__L | 0.7738 (9) 0.7814 (9) 0.7832 (9) 0.7851 (9) 0.7875 (2) 0.7880 (2) | 0.5200 0.2295 0.0909 0.0461 0.0324 0.0223 |
| GRU__W32__L | 0.7752 (9) 0.7788 (9) 0.7828 (9) 0.7811 (9) 0.7862 (4) 0.7869 (3) 0.8004 (1) | 0.4953 0.1710 0.0611 0.0286 0.0236 0.0155 0.0121 |
| GRU__W64__L | 0.7761 (9) 0.7814 (9) 0.7879 (9) 0.7847 (9) 0.7782 (2) 0.7916 (2) 0.7843 (2) 0.7709 (1) | 0.4674 0.1066 0.0383 0.0219 0.0159 0.0141 0.0125 0.0092 |
| TRANSFORMER__W16__L | 0.7800 (9) 0.7803 (9) 0.7842 (9) 0.7839 (9) 0.7842 (6) 0.7881 (2) 0.7820 (2) 0.7917 (1) | 0.4479 0.2434 0.1247 0.0777 0.0522 0.0381 0.0254 0.0195 |
| MLP__W1__L | 0.7786 (9) 0.7854 (9) 0.7898 (9) 0.7900 (9) 0.7903 (2) 0.7962 (1) 0.7922 (1) | 0.4969 0.2423 0.1417 0.0986 0.0763 0.0614 0.0442 |
| TRANSFORMER__W64__L | 0.7823 (9) 0.7836 (9) 0.7844 (9) 0.7858 (9) 0.7901 (6) 0.7943 (3) 0.8027 (1) 0.8065 (1) | 0.2269 0.0681 0.0403 0.0291 0.0228 0.0184 0.0114 0.0090 |
| TRANSFORMER__W32__L | 0.7809 (9) 0.7860 (9) 0.7882 (9) 0.7864 (9) 0.7834 (3) 0.7692 (2) 0.7747 (2) 0.7791 (1) 0.7779 (1) | 0.3584 0.1352 0.0667 0.0384 0.0294 0.0182 0.0157 0.0109 0.0094 |
| TCN__W32__L | 0.7862 (9) 0.7874 (9) 0.7908 (9) 0.7901 (9) 0.7909 (6) 0.7928 (4) 0.7924 (4) 0.7952 (1) | 0.2270 0.0765 0.0392 0.0239 0.0181 0.0136 0.0101 0.0036 |
| TCN__W16__L | 0.7850 (9) 0.7879 (9) 0.7904 (9) 0.7877 (9) 0.7961 (3) 0.7963 (3) 0.7920 (2) 0.7910 (1) 0.7884 (1) 0.7935 (1) | 0.2655 0.0964 0.0526 0.0337 0.0241 0.0164 0.0127 0.0059 0.0047 0.0029 |
| TCN__W64__L | 0.7857 (9) 0.7905 (9) 0.7939 (9) 0.7914 (9) 0.7958 (4) 0.8012 (2) 0.7944 (2) | 0.1901 0.0527 0.0272 0.0188 0.0148 0.0091 0.0073 |

### Krzywe zwycięzcy w każdym foldzie

| fold | J walidacji po epokach (* = nowe najlepsze) | diagnostyczna CE | strata treningowa (śr. kroków) |
|---:|---|---|---|
| 0 | 0.7668* 0.7839 0.7890 0.7926 | 0.5043 0.2086 0.0857 0.0391 | 0.6230 0.3656 0.1514 0.0726 |
| 1 | 0.7796* 0.7848 0.7849 0.7874 | 0.5202 0.2436 0.0823 0.0420 | 0.6214 0.3965 0.1693 0.0780 |
| 2 | 0.7624* 0.7763 0.7760 0.7729 | 0.5268 0.2640 0.0959 0.0484 | 0.6269 0.3987 0.1689 0.0773 |
| 3 | 0.7711* 0.7666* 0.7625* 0.7637 0.7758 0.7792 | 0.5090 0.2372 0.0903 0.0504 0.0316 0.0238 | 0.6208 0.3731 0.1542 0.0726 0.0439 0.0302 |
| 4 | 0.7698* 0.7736 0.7752 0.7791 | 0.5252 0.2339 0.1039 0.0428 | 0.6299 0.3864 0.1626 0.0780 |
| 5 | 0.7778* 0.7843 0.7902 0.7793 | 0.5304 0.2286 0.1014 0.0574 | 0.6334 0.3946 0.1607 0.0771 |
| 6 | 0.7938* 0.7946 0.7900* 0.7990 0.7992 0.7968 | 0.5184 0.2315 0.0873 0.0544 0.0331 0.0207 | 0.6325 0.3788 0.1526 0.0742 0.0452 0.0313 |
| 7 | 0.7736* 0.7821 0.7937 0.7933 | 0.5220 0.2103 0.0916 0.0411 | 0.6400 0.3808 0.1530 0.0747 |
| 8 | 0.7697* 0.7867 0.7876 0.7990 | 0.5235 0.2073 0.0796 0.0397 | 0.6386 0.3797 0.1503 0.0733 |

Fity zatrzymane przez pułap 15 epok: 0; najlepsza epoka = 1 w 52 z 90 fitów; pominięte kroki NaN/inf: 0; OOM: 0.

## 7. Koszt całego porównania

| etap | konfiguracje | fity | epoki | start → koniec (UTC) | zegar | fity (suma) | pełne J tren. | referencje (cache) | dane + przyg. foldów | szczyt VRAM | startów | kod |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | MLP__W1__L, TCN__W16__L, GRU__W16__L, TRANSFORMER__W16__L | 36 | 174 | 2026-11-12T14:53 → 15:48 | 54.4 min | 42.0 min | 2.7 min | 0/18 (8.2 min) | 1.3 min | 1.00 GB | 1 | `1d97ac8` |
| 2 | TCN__W32__L, GRU__W32__L, TRANSFORMER__W32__L | 27 | 140 | 2026-11-12T16:15 → 17:15 | 59.9 min | 54.1 min | 5.4 min | 18/18 (1.6 s) | 14.8 s | 1.65 GB | 1 | `30f3c4e` |
| 3 | TCN__W64__L, GRU__W64__L | 18 | 87 | 2026-11-12T17:54 → 18:39 | 44.2 min | 39.0 min | 4.9 min | 18/18 (1.6 s) | 15.1 s | 2.93 GB | 1 | `9daf7ba` |
| 4 | TRANSFORMER__W64__L | 9 | 47 | 2026-11-12T19:47 → 21:03 | 1 h 16 min | 1 h 10 min | 5.0 min | 18/18 (1.6 s) | 16.2 s | 2.82 GB | 1 | `8019b42` |

- Suma zegarów czterech etapów (obliczenia): **3 h 54 min**; od startu etapu 1 do końca etapu 4 minęło 6 h 09 min, z czego 2 h 14 min to przerwy między etapami (raporty, zgody, przygotowanie kolejnych etapów) — nie są kosztem obliczeń.
- Fity łącznie: 3 h 25 min (90 fitów, 448 epok, śr. 4.98 / fit).
- Referencje: 18 plików (9 foldów × trening / walidacja) w cache `data/results/students/expanding/references/`; w etapie 1 policzone 18, w etapach 2–4 wyłącznie z cache — nie doliczano ich ponownie jako generacji.
- Parametry modeli: 1,95–2,04 mln (rozmiar L), szczyt VRAM ≤ 2.93 GB; sprzęt / backend / `.venv-nn` bez zmian (`device_fused`, bf16).
- Testy (przed startem etapu 4): 79 passed, 2 skipped (tests/test_student_expanding.py + test_student_market_only.py + test_perf_policy.py, commit 8019b42).

## 8. Ograniczenia jakości i interpretacji

- Imitacja pozostaje słaba: najlepsze średnie J 0.7725; F1_TOL5 wszystkich konfiguracji 0.0110–0.0206, a modele zmieniają pozycję wielokrotnie częściej niż referencja. Zwycięzca jest najlepszy według ustalonej reguły, nie „dobry” w sensie absolutnym; reguły zwycięstwa nie zmieniano.
- Różnice średnich J są rzędu rozrzutu po foldach; foldy współdzielą początek treningu i nie są niezależnymi historiami — porównania w parach foldów, bez testu istotności.
- 57 cech (15 BASE + VP 36 + ADX 5 + KC 1) wybrano wcześniej na developmencie zawierającym te bloki walidacji: protokół nie jest niezależną walidacją selekcji cech.
- Holdout (od 2026-08-01) nie był wczytywany; był historycznie oglądany i nie jest niezależny. J nie jest PnL; wynik dotyczy jednego nauczyciela f4_h120 i nie dowodzi użyteczności żadnej rodziny Oracle'ów.
- Brak replik inicjalizacji (jedna konfiguracja RNG): część różnic może wynikać z losowości uczenia.

## 9. Zgodność źródeł (sprawdzona przez `expanding.final_comparison`)

- Cztery jawne źródła; każde COMPLETE (status / plan / comparison); każdy `train.json` kompletny; brak duplikatów i braków par; 10 konfiguracji = suma list zatwierdzonych etapów.
- Identyczne granice foldów, podpisy wejść foldu (cechy, kolumny, preprocessing, wiersze / etykiety, referencje treningowa i walidacyjna), stopping, `training`, nauczyciel, tryb kroku; podpis każdego fitu zgodny z foldem, stoppingiem i recepturą (rodzina, okno, szerokość), liczba parametrów zgodna ze specyfikacją.
- Snapshot configu każdego etapu równy bieżącemu configowi w sekcjach danych / cech / etykiet / foldów / uczenia / stoppingu / wyboru (pełne hashe plików różnią się tylko z powodu kolejnych zgód etapów).

| etap | katalog | kod (pierwszy start) | config sha256 (pierwszy start) | snapshot sha256 |
|---|---|---|---|---|
| 1 | `data/results/students/expanding/compare/stage1_20261112/` | `1d97ac8deb8318a957437440920094073bdcb26c` | `1dae5628e1b0ac8d…` | `1dae5628e1b0ac8d…` |
| 2 | `data/results/students/expanding/compare/stage2_20261112/` | `30f3c4e316dd3a5a6bdf4ea6bd14f1fa5d648bf3` | `d35d54127608f2aa…` | `d35d54127608f2aa…` |
| 3 | `data/results/students/expanding/compare/stage3_20261112/` | `9daf7babfc8f8f8dbce76243b93e12fcb3243a41` | `d264fce4ab19a75b…` | `d264fce4ab19a75b…` |
| 4 | `data/results/students/expanding/compare/stage4_20261112/` | `8019b42bcc5520ca1a83dc22ec4f48aab2b0ca64` | `3800682d288756a3…` | `3800682d288756a3…` |

Kampania zatrzymana po tym raporcie: bez refitu, holdoutu, PnL, rozmiaru S i rodziny Oracle'ów.
