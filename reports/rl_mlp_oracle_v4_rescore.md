# Ponowna ocena prób v4 wybranych przez stary cel TPE: wynik zamkniętych pozycji i twarda reguła zamknięć

Polecenie użytkownika z 2026-11-28. Gałąź `study/mlp-oracle-v4-rescore` (worktree `TrilevelOptTrader-mlp4r`) od `study/mlp-oracle-v4` `4ff6524`, bez merge. Kod: `src/trilevel_v1/rl/closed_score.py` (punktacja i reguła dopuszczalności), `mlp_oracle4_rescore.py` (przeliczenie), `mlp_oracle4_rescore_report.py` (ten raport); testy `tests/test_rl_closed_score.py`. Bez treningu i bez nowego HPO.

**To jest ponowna ocena prób zaproponowanych przez stary cel TPE** (średni PnL mtm_v2 z wyceną otwartej pozycji). Kolejne propozycje TPE w v4 zależały od starego wyniku, więc zbiór 100 prób nie jest próbą optymalizacji nowego celu. Okres oceny to nadal okres selekcji ekonomicznej v4, **[2026-08-01 00:00, 2026-11-03 00:00) UTC**, oglądany już wcześniej. To nie jest test poza próbą.

## Wyniki w skrócie

- Odtworzenie: **303/303** seedów (100 prób × 3 + próba 82 z v3 × 3) dokładnie odtwarza zapisane transakcje i wyniki v4, także FLAT.
- **Dopuszczalnych prób: 52/100** (każdy z seedów 37, 38, 39 ma ≥ 1 rzeczywiste zamknięcie). Niedopuszczalnych 48: 28 bez zamknięć na wszystkich trzech seedach, 20 z naruszeniem na jednym lub dwóch seedach.
- **FLAT pobiło 0/52 dopuszczalnych prób.** FLAT ma wynik księgowy 0.00 USDC i 0 zamknięć, więc sam jest niedopuszczalny. Porównanie z FLAT dotyczy jego wyniku księgowego.
- **Prowadzi po korekcie: próba 73** (tpe), średni wynik **-5 734.31 USDC** (seedy 37 / 38 / 39: -9 995.60 / -9 873.34 / 2 666.01; zamknięcia 8898 / 5032 / 6). Według starego celu była na miejscu 49 (-5 996.05 USDC). Prowadzi wśród prób ze stratą. To nie jest model do wdrożenia.
- Stary zwycięzca, próba 46, i cała grupa 28 prób z remisem 1 933.57 USDC to stała pozycja LONG bez zamknięcia. Po korekcie mają −282.59 USDC na seed (opłata wejścia 4.50 i funding −278.09) i są niedopuszczalne.
- **Próba 82 z v3** (poza budżetem): dopuszczalna, średnio **-9 952.56 USDC** (stary wynik -9 951.83). Wśród dopuszczalnych prób v4 zajęłaby miejsce 43 z 53.
- Najwyższy wynik księgowy wśród niedopuszczalnych ma próba 70 (829.67 USDC). Służy tylko do diagnostyki i nie wchodzi do rankingu.

## 1. Reguła punktacji

Koniec okresu zostawia ostatnią pozycję otwartą (mtm_v2, bez wymuszonego zamknięcia). Wynik jednego replayu:

```
  zrealizowany PnL ceny zamkniętych pozycji (przed opłatami i fundingiem)
− wszystkie faktycznie pobrane opłaty (wejście każdej pozycji, także otwartej; wyjście zamkniętych)
+ funding netto zamkniętych pozycji
+ min(0, funding netto ostatniej otwartej pozycji)
```

- Zamknięcie liczy się tylko wtedy, gdy wynika z decyzji modelu i zostało wykonane w okresie. Należą tu wyjście do FLAT (`fill_exit`) i zamknięcie starej strony przy odwróceniu (`fill_reverse_close`). Nowa strona po odwróceniu jest osobną pozycją. W mtm_v2 nie ma zamknięć terminalnych (sprawdzane).
- Zmiana ceny otwartej pozycji wnosi zero, także gdy jest ujemna. Jej funding netto to suma zaksięgowanych obciążeń i uznań od wejścia do końca okresu. Liczy się tylko część ujemna.
- Pola ledgera (`replay.trades`): `realized` to PnL ceny samego wyjścia (`sim._apply_fill`; opłata księgowana osobno). `entry_fee` / `exit_fee` to pobrane kwoty. `funding` to suma wycenionych przepływów ściśle między wejściem a wyjściem albo końcem okresu. Żadne z nich nie jest polem netto, więc opłaty ani funding nie są odejmowane dwa razy. Opłata wejścia jest odejmowana raz.
- Kontrole na każdym seedzie (tolerancja 1e-06 USDC, ustalona przed przeliczeniem): suma opłat, fundingu, PnL zrealizowanego i niezrealizowanego jest zgodna z podsumowaniem replayu. Tożsamość: wynik = PnL mtm_v2 − niezrealizowany PnL otwartej − max(0, jej funding).

**Twarda reguła zamknięć.** Próba jest dopuszczalna, gdy każdy z seedów 37, 38 i 39 ma co najmniej jedno rzeczywiste zamknięcie. Wynikiem dopuszczalnej próby jest średnia z trzech seedów (remis → wcześniejsza próba). Próba z naruszeniem jest **niedopuszczalna**, bez miejsca i poniżej każdej dopuszczalnej, także stratnej. Cały okres we FLAT i jedno otwarcie do końca dostają tę samą karę. Wynik księgowy zostaje do diagnostyki. Dla kolejnego study reguła jest zapisana jako ograniczenie Optuny (`closed_score.set_optuna_constraint`: `Trial.set_constraint("min_closes", 1 − min zamknięć)`, dopuszczalne ≤ 0). Odczytują je TPE i `Study.best_trial` w Optunie 5.0.0. `constraints_func` jest w tej wersji przestarzałe. Test sprawdza, że próba z najwyższą wartością i zerem zamknięć nie zostaje `best_trial`.

## 2. Przeliczenie i kontrola odtworzenia

Zapisane `trades.parquet` i `result.json` mają transakcje i sumy replayu, ale nie rozbijają PnL ceny, opłat i fundingu na pozycje. Dlatego każdy seed odtworzono z zapisanej predykcji. Sha256 predykcji sprawdzono z `result.json`. Strony to argmax z zapisu, a wykonanie i księgowanie przeszło przez kod v4 bez zmian (`evaluate.execute`, `replay.py` mtm_v2, ta sama siatka rynku). Każdy seed musiał dokładnie odtworzyć zapisane wejścia, wyjścia, strony i flagi terminalne oraz PnL, opłaty, funding, liczbę transakcji, otwarcia, zamknięcia i odwrócenia. Tak było na 303/303 seedach i FLAT. Odrzucenia wykonawcy, czyli żądania nielegalne w danej minucie i zastąpione KEEP, należą do wykonania v4 i są takie same jak w zapisie. Czas przeliczenia 66 s na CPU, bez treningu.

## 3. Próby 46, 70, 76, 83 i próba 82 z v3

Kwoty w USDC na rachunku 10 000. Kolumna „funding otwartej” podaje sumę, a w nawiasie część wliczoną (min(0, ·)). Niezrealizowany PnL otwartej pozycji pokazano tylko do diagnostyki.

### Próba 46 (tpe)

Stary średni PnL 1 933.57 (miejsce 1). Status: **niedopuszczalna**; seedy bez zamknięcia: 37, 38, 39; wynik księgowy (diagnostyka) -282.59.

| seed | stary PnL (mtm_v2) | **nowy wynik** | zamknięcia | otwarcia | opłaty | funding zamkniętych | funding otwartej (liczony) | PnL ceny zamkniętych | otwarta na końcu | niezrealizowany (nieliczony) |
|---|---|---|---|---|---|---|---|---|---|---|
| 37 | 1 933.57 | **-282.59** | 0 | 1 | 4.50 | 0.00 | -278.09 (-278.09) | 0.00 | LONG | 2 216.16 |
| 38 | 1 933.57 | **-282.59** | 0 | 1 | 4.50 | 0.00 | -278.09 (-278.09) | 0.00 | LONG | 2 216.16 |
| 39 | 1 933.57 | **-282.59** | 0 | 1 | 4.50 | 0.00 | -278.09 (-278.09) | 0.00 | LONG | 2 216.16 |

### Próba 70 (tpe)

Stary średni PnL 1 917.01 (miejsce 29). Status: **niedopuszczalna**; seedy bez zamknięcia: 38, 39; wynik księgowy (diagnostyka) 829.67.

| seed | stary PnL (mtm_v2) | **nowy wynik** | zamknięcia | otwarcia | opłaty | funding zamkniętych | funding otwartej (liczony) | PnL ceny zamkniętych | otwarta na końcu | niezrealizowany (nieliczony) |
|---|---|---|---|---|---|---|---|---|---|---|
| 37 | 1 883.90 | **3 054.20** | 6 | 7 | 75.64 | -195.95 | -80.47 (-80.47) | 3 406.26 | LONG | -1 170.30 |
| 38 | 1 933.57 | **-282.59** | 0 | 1 | 4.50 | 0.00 | -278.09 (-278.09) | 0.00 | LONG | 2 216.16 |
| 39 | 1 933.57 | **-282.59** | 0 | 1 | 4.50 | 0.00 | -278.09 (-278.09) | 0.00 | LONG | 2 216.16 |

### Próba 76 (tpe)

Stary średni PnL 651.29 (miejsce 30). Status: **niedopuszczalna**; seedy bez zamknięcia: 37, 38; wynik księgowy (diagnostyka) -620.08.

| seed | stary PnL (mtm_v2) | **nowy wynik** | zamknięcia | otwarcia | opłaty | funding zamkniętych | funding otwartej (liczony) | PnL ceny zamkniętych | otwarta na końcu | niezrealizowany (nieliczony) |
|---|---|---|---|---|---|---|---|---|---|---|
| 37 | 1 933.57 | **-282.59** | 0 | 1 | 4.50 | 0.00 | -278.09 (-278.09) | 0.00 | LONG | 2 216.16 |
| 38 | 1 933.57 | **-282.59** | 0 | 1 | 4.50 | 0.00 | -278.09 (-278.09) | 0.00 | LONG | 2 216.16 |
| 39 | -1 913.26 | **-1 295.06** | 462 | 463 | 4 546.35 | -181.58 | -49.35 (-49.35) | 3 482.22 | LONG | -618.21 |

### Próba 83 (tpe)

Stary średni PnL 348.02 (miejsce 31). Status: **niedopuszczalna**; seedy bez zamknięcia: 37, 39; wynik księgowy (diagnostyka) 553.76.

| seed | stary PnL (mtm_v2) | **nowy wynik** | zamknięcia | otwarcia | opłaty | funding zamkniętych | funding otwartej (liczony) | PnL ceny zamkniętych | otwarta na końcu | niezrealizowany (nieliczony) |
|---|---|---|---|---|---|---|---|---|---|---|
| 37 | 1 933.57 | **-282.59** | 0 | 1 | 4.50 | 0.00 | -278.09 (-278.09) | 0.00 | LONG | 2 216.16 |
| 38 | 1 053.05 | **1 948.37** | 86 | 87 | 911.21 | -195.41 | -67.40 (-67.40) | 3 122.39 | LONG | -895.32 |
| 39 | -1 942.57 | **-4.50** | 0 | 1 | 4.50 | 0.00 | 278.09 (0.00) | 0.00 | SHORT | -2 216.16 |

### Próba 82 z v3 (poza budżetem, protokół v4)

Stary średni PnL -9 951.83. Status: **dopuszczalna**, wynik -9 952.56.

| seed | stary PnL (mtm_v2) | **nowy wynik** | zamknięcia | otwarcia | opłaty | funding zamkniętych | funding otwartej (liczony) | PnL ceny zamkniętych | otwarta na końcu | niezrealizowany (nieliczony) |
|---|---|---|---|---|---|---|---|---|---|---|
| 37 | -9 950.37 | **-9 951.06** | 5742 | 5743 | 9 981.67 | -0.82 | 0.00 (0.00) | 31.43 | SHORT | 0.69 |
| 38 | -9 940.66 | **-9 941.60** | 5420 | 5421 | 9 711.28 | 1.30 | 0.01 (0.00) | -231.62 | SHORT | 0.94 |
| 39 | -9 964.45 | **-9 965.01** | 6338 | 6339 | 10 482.58 | -1.06 | 0.00 (0.00) | 518.62 | SHORT | 0.56 |

Próba 82 z v3 nie jest próbą 82 z ledgera v4. Próba 82 v4 jest niedopuszczalna (seedy bez zamknięcia: 37, 39) i jest w tabeli pełnej.

## 4. Wszystkie próby

Miejsce nowe nadano tylko dopuszczalnym próbom. Pełna tabela per seed, z opłatami i fundingiem, jest w `reports/rl_mlp_oracle_v4_rescore/seeds.csv`.

| próba | źródło | stary PnL s37 / s38 / s39 | stary średni | stare miejsce | nowy s37 / s38 / s39 | zamknięcia | opłaty (śr.) | status | **nowy wynik** | nowe miejsce |
|---|---|---|---|---|---|---|---|---|---|---|
| 73 | tpe | -9 995.61 / -9 874.35 / 1 881.79 | -5 996.05 | 49 | -9 995.60 / -9 873.34 / 2 666.01 | 8898 / 5032 / 6 | 6 836.07 | dopuszczalna | **-5 734.31** | 1 |
| 44 | tpe | -9 954.55 / -4 750.19 / -8 136.39 | -7 613.71 | 50 | -9 955.09 / -4 605.46 / -8 164.40 | 5916 / 934 / 1894 | 8 441.21 | dopuszczalna | **-7 574.99** | 2 |
| 58 | tpe | -7 151.47 / -8 721.24 / -7 603.40 | -7 825.37 | 51 | -7 151.39 / -8 710.81 / -7 657.20 | 1521 / 2506 / 1380 | 8 604.42 | dopuszczalna | **-7 839.80** | 3 |
| 32 | tpe | -9 139.64 / -9 372.96 / -8 882.38 | -9 131.66 | 52 | -9 152.18 / -9 383.58 / -8 898.44 | 2994 / 2942 / 2346 | 9 411.69 | dopuszczalna | **-9 144.73** | 4 |
| 33 | tpe | -9 507.43 / -9 167.59 / -9 509.24 | -9 394.75 | 53 | -9 516.52 / -9 181.59 / -9 518.57 | 3370 / 2720 / 3354 | 9 339.84 | dopuszczalna | **-9 405.56** | 5 |
| 36 | tpe | -9 520.76 / -9 350.33 / -9 578.48 | -9 483.19 | 54 | -9 528.86 / -9 362.75 / -9 584.52 | 3372 / 2994 / 3443 | 9 508.32 | dopuszczalna | **-9 492.04** | 6 |
| 31 | tpe | -9 494.13 / -9 580.51 / -9 400.34 | -9 491.66 | 55 | -9 501.86 / -9 586.92 / -9 411.61 | 3174 / 3522 / 3200 | 9 806.54 | dopuszczalna | **-9 500.13** | 7 |
| 93 | tpe | -9 624.11 / -9 883.13 / -9 318.51 | -9 608.58 | 56 | -9 629.36 / -9 881.49 / -9 332.18 | 3456 / 5220 / 3012 | 9 515.86 | dopuszczalna | **-9 614.34** | 8 |
| 35 | tpe | -9 338.00 / -9 996.49 / -9 575.81 | -9 636.77 | 57 | -9 329.05 / -9 996.44 / -9 583.21 | 3224 / 8765 / 3658 | 9 972.97 | dopuszczalna | **-9 636.23** | 9 |
| 77 | tpe | -9 649.57 / -9 855.04 / -9 481.64 | -9 662.08 | 58 | -9 655.29 / -9 857.20 / -9 491.33 | 3492 / 4598 / 3092 | 9 045.26 | dopuszczalna | **-9 667.94** | 10 |
| 42 | tpe | -9 826.68 / -9 477.49 / -9 782.96 | -9 695.71 | 59 | -9 829.24 / -9 486.00 / -9 786.56 | 4498 / 3176 / 4294 | 9 833.95 | dopuszczalna | **-9 700.60** | 11 |
| 39 | tpe | -9 692.89 / -9 812.05 / -9 585.67 | -9 696.87 | 60 | -9 698.55 / -9 813.83 / -9 593.65 | 3888 / 4564 / 3520 | 9 840.12 | dopuszczalna | **-9 702.01** | 12 |
| 41 | tpe | -9 720.65 / -9 595.23 / -9 894.16 | -9 736.68 | 62 | -9 724.70 / -9 602.65 / -9 896.10 | 3932 / 3468 / 5078 | 9 675.51 | dopuszczalna | **-9 741.15** | 13 |
| 38 | tpe | -9 926.69 / -9 762.45 / -9 519.69 | -9 736.28 | 61 | -9 928.11 / -9 766.45 / -9 529.39 | 5416 / 4232 / 3326 | 9 560.95 | dopuszczalna | **-9 741.32** | 14 |
| 7 | random | -9 735.08 / -9 851.35 / -9 644.04 | -9 743.49 | 63 | -9 746.11 / -9 851.54 / -9 652.47 | 4328 / 4643 / 3888 | 9 897.95 | dopuszczalna | **-9 750.04** | 15 |
| 37 | tpe | -9 890.81 / -9 681.21 / -9 683.69 | -9 751.90 | 64 | -9 892.48 / -9 687.93 / -9 690.07 | 4927 / 3744 / 3966 | 9 842.01 | dopuszczalna | **-9 756.83** | 16 |
| 0 | random | -9 906.07 / -9 722.21 / -9 646.06 | -9 758.11 | 65 | -9 907.75 / -9 722.33 / -9 653.08 | 5250 / 4191 / 3899 | 10 025.68 | dopuszczalna | **-9 761.06** | 17 |
| 24 | random | -9 933.25 / -9 631.46 / -9 739.90 | -9 768.20 | 66 | -9 934.23 / -9 632.91 / -9 744.16 | 5400 / 3968 / 3982 | 9 880.25 | dopuszczalna | **-9 770.43** | 18 |
| 1 | random | -9 640.26 / -9 885.00 / -9 833.62 | -9 786.30 | 67 | -9 657.59 / -9 884.85 / -9 841.73 | 3917 / 4981 / 4710 | 9 812.32 | dopuszczalna | **-9 794.72** | 19 |
| 3 | random | -9 848.24 / -9 769.12 / -9 767.58 | -9 794.98 | 68 | -9 851.35 / -9 773.79 / -9 772.79 | 4706 / 4341 / 4411 | 10 339.15 | dopuszczalna | **-9 799.31** | 20 |
| 40 | tpe | -9 917.83 / -9 557.45 / -9 935.09 | -9 803.46 | 69 | -9 918.17 / -9 565.28 / -9 935.40 | 5244 / 3364 / 5594 | 9 948.62 | dopuszczalna | **-9 806.28** | 21 |
| 5 | random | -9 780.14 / -9 846.18 / -9 804.11 | -9 810.14 | 70 | -9 784.83 / -9 849.59 / -9 804.20 | 4265 / 4792 / 4421 | 9 910.69 | dopuszczalna | **-9 812.87** | 22 |
| 16 | random | -9 818.86 / -9 875.06 / -9 815.07 | -9 836.33 | 71 | -9 822.39 / -9 875.06 / -9 818.78 | 4669 / 4962 / 4495 | 9 862.59 | dopuszczalna | **-9 838.74** | 23 |
| 17 | random | -9 810.24 / -9 793.82 / -9 908.47 | -9 837.51 | 72 | -9 812.02 / -9 798.59 / -9 910.24 | 4653 / 4376 / 5366 | 10 080.16 | dopuszczalna | **-9 840.28** | 24 |
| 63 | tpe | -9 979.48 / -9 699.62 / -9 880.79 | -9 853.30 | 73 | -9 979.76 / -9 705.03 / -9 883.02 | 6559 / 3786 / 5004 | 9 777.83 | dopuszczalna | **-9 855.93** | 25 |
| 56 | tpe | -9 731.85 / -9 938.32 / -9 906.50 | -9 858.89 | 74 | -9 736.97 / -9 938.15 / -9 906.47 | 3966 / 5862 / 5193 | 10 151.82 | dopuszczalna | **-9 860.53** | 26 |
| 20 | random | -9 836.93 / -9 857.08 / -9 914.06 | -9 869.36 | 75 | -9 840.08 / -9 857.11 / -9 915.71 | 4724 / 4614 / 5419 | 10 168.01 | dopuszczalna | **-9 870.97** | 27 |
| 15 | random | -9 883.24 / -9 948.58 / -9 803.11 | -9 878.31 | 76 | -9 883.80 / -9 949.52 / -9 806.91 | 4947 / 6029 / 4412 | 9 804.95 | dopuszczalna | **-9 880.08** | 28 |
| 99 | tpe | -9 981.88 / -9 868.04 / -9 787.75 | -9 879.22 | 77 | -9 981.75 / -9 870.47 / -9 791.86 | 7148 / 4764 / 4352 | 9 967.93 | dopuszczalna | **-9 881.36** | 29 |
| 30 | tpe | -9 998.67 / -9 661.03 / -9 999.23 | -9 886.31 | 78 | -9 998.68 / -9 646.44 / -9 999.20 | 10338 / 3926 / 11171 | 10 596.62 | dopuszczalna | **-9 881.44** | 30 |
| 2 | random | -9 921.26 / -9 960.46 / -9 809.56 | -9 897.09 | 79 | -9 922.93 / -9 960.46 / -9 812.06 | 5510 / 6329 / 4297 | 10 018.54 | dopuszczalna | **-9 898.48** | 31 |
| 13 | random | -9 919.94 / -9 928.92 / -9 851.35 | -9 900.07 | 80 | -9 921.81 / -9 929.74 / -9 854.23 | 5385 / 5609 / 4768 | 9 908.52 | dopuszczalna | **-9 901.92** | 32 |
| 23 | random | -9 937.49 / -9 865.85 / -9 907.22 | -9 903.52 | 81 | -9 938.53 / -9 865.91 / -9 907.85 | 5520 / 4862 / 5197 | 9 715.76 | dopuszczalna | **-9 904.09** | 33 |
| 78 | tpe | -9 851.53 / -9 913.28 / -9 954.71 | -9 906.51 | 82 | -9 854.69 / -9 914.78 / -9 954.70 | 4708 / 5462 / 5823 | 10 030.51 | dopuszczalna | **-9 908.06** | 34 |
| 26 | tpe | -9 903.64 / -9 873.88 / -9 956.60 | -9 911.37 | 83 | -9 905.14 / -9 875.95 / -9 957.23 | 4842 / 4656 / 6078 | 9 620.59 | dopuszczalna | **-9 912.77** | 35 |
| 29 | tpe | -9 934.66 / -9 961.80 / -9 878.89 | -9 925.12 | 84 | -9 935.35 / -9 962.38 / -9 880.66 | 5652 / 6078 / 4876 | 10 071.77 | dopuszczalna | **-9 926.13** | 36 |
| 28 | tpe | -9 915.17 / -9 911.49 / -9 951.42 | -9 926.03 | 85 | -9 916.00 / -9 911.49 / -9 952.23 | 5346 / 5438 / 5945 | 9 710.27 | dopuszczalna | **-9 926.57** | 37 |
| 21 | random | -9 950.63 / -9 959.17 / -9 877.84 | -9 929.22 | 87 | -9 951.26 / -9 959.18 / -9 880.45 | 5746 / 6169 / 5059 | 9 964.07 | dopuszczalna | **-9 930.30** | 38 |
| 4 | random | -9 935.72 / -9 890.24 / -9 960.23 | -9 928.73 | 86 | -9 936.94 / -9 892.92 / -9 961.07 | 5866 / 5188 / 6212 | 10 106.06 | dopuszczalna | **-9 930.31** | 39 |
| 12 | random | -9 923.10 / -9 940.29 / -9 924.87 | -9 929.42 | 88 | -9 924.43 / -9 941.63 / -9 926.27 | 5578 / 5788 / 5665 | 10 076.72 | dopuszczalna | **-9 930.78** | 40 |
| 89 | tpe | -9 922.26 / -9 908.96 / -9 964.03 | -9 931.75 | 89 | -9 923.41 / -9 910.71 / -9 964.02 | 5420 / 5183 / 6500 | 10 225.71 | dopuszczalna | **-9 932.72** | 41 |
| 11 | random | -9 916.16 / -9 920.63 / -9 964.03 | -9 933.61 | 90 | -9 917.64 / -9 922.09 / -9 964.64 | 5437 / 5417 / 6343 | 10 139.04 | dopuszczalna | **-9 934.79** | 42 |
| 22 | random | -9 967.69 / -9 952.74 / -9 940.57 | -9 953.67 | 91 | -9 968.33 / -9 953.68 / -9 941.89 | 6242 / 5816 / 5418 | 9 745.17 | dopuszczalna | **-9 954.63** | 43 |
| 27 | tpe | -9 940.10 / -9 982.88 / -9 963.66 | -9 962.21 | 92 | -9 941.27 / -9 982.88 / -9 964.39 | 5823 / 6956 / 6316 | 9 900.19 | dopuszczalna | **-9 962.85** | 44 |
| 10 | random | -9 975.00 / -9 919.44 / -9 993.54 | -9 962.66 | 93 | -9 975.47 / -9 920.83 / -9 993.66 | 6708 / 5330 / 8246 | 9 968.00 | dopuszczalna | **-9 963.32** | 45 |
| 6 | random | -9 962.14 / -9 973.66 / -9 967.11 | -9 967.64 | 94 | -9 962.73 / -9 973.67 / -9 967.78 | 6463 / 6704 / 6478 | 9 973.00 | dopuszczalna | **-9 968.06** | 46 |
| 25 | tpe | -9 944.10 / -9 977.04 / -9 983.14 | -9 968.10 | 95 | -9 945.18 / -9 977.10 / -9 983.48 | 5752 / 6935 / 6992 | 10 126.84 | dopuszczalna | **-9 968.59** | 47 |
| 14 | random | -9 982.15 / -9 947.43 / -9 997.15 | -9 975.58 | 96 | -9 982.43 / -9 946.71 / -9 997.16 | 6986 / 5906 / 9425 | 10 309.32 | dopuszczalna | **-9 975.43** | 48 |
| 18 | random | -9 942.27 / -9 998.21 / -9 993.58 | -9 978.02 | 97 | -9 943.59 / -9 998.25 / -9 993.71 | 5576 / 9724 / 8532 | 10 035.61 | dopuszczalna | **-9 978.51** | 49 |
| 65 | tpe | -9 997.46 / -9 996.69 / -9 942.28 | -9 978.81 | 98 | -9 997.47 / -9 996.70 / -9 943.31 | 9391 / 8832 / 5692 | 9 897.14 | dopuszczalna | **-9 979.16** | 50 |
| 19 | random | -9 995.51 / -9 977.00 / -9 976.27 | -9 982.93 | 99 | -9 995.58 / -9 977.01 / -9 976.74 | 8700 / 7050 / 6865 | 10 220.39 | dopuszczalna | **-9 983.11** | 51 |
| 9 | random | -9 996.47 / -9 995.21 / -9 996.99 | -9 996.22 | 100 | -9 996.47 / -9 995.21 / -9 997.02 | 9244 / 8524 / 9054 | 10 476.45 | dopuszczalna | **-9 996.24** | 52 |
| 8 | random | -9 998.34 / 1 933.57 / -9 897.24 | -5 987.34 | 48 | -9 998.34 / -282.59 / -9 898.67 | 9760 / 0 / 4998 | 6 664.70 | niedopuszczalna | **—** | — |
| 34 | tpe | -9 902.36 / 1 933.57 / -9 810.98 | -5 926.59 | 46 | -9 901.04 / -282.59 / -9 814.26 | 5180 / 0 / 4330 | 6 509.89 | niedopuszczalna | **—** | — |
| 43 | tpe | -9 197.52 / 1 933.57 / 1 933.57 | -1 776.79 | 37 | -9 201.64 / -282.59 / -282.59 | 2879 / 0 / 0 | 3 547.40 | niedopuszczalna | **—** | — |
| 45 | tpe | -8 641.42 / 1 933.57 / -9 949.68 | -5 552.51 | 44 | -8 645.46 / -282.59 / -9 949.57 | 2061 / 0 / 5935 | 6 199.38 | niedopuszczalna | **—** | — |
| 46 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 1 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 47 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 2 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 48 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 3 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 49 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 4 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 50 | tpe | 1 933.57 / 1 933.57 / -8 832.65 | -1 655.17 | 34 | -282.59 / -282.59 / -8 849.96 | 0 / 0 / 2378 | 2 962.04 | niedopuszczalna | **—** | — |
| 51 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 5 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 52 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 6 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 53 | tpe | -9 942.75 / -9 935.59 / 1 933.57 | -5 981.59 | 47 | -9 943.51 / -9 935.59 / -282.59 | 5586 / 5723 / 0 | 6 907.90 | niedopuszczalna | **—** | — |
| 54 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 7 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 55 | tpe | 1 933.57 / 1 933.57 / -8 301.37 | -1 478.08 | 33 | -282.59 / -282.59 / -8 334.12 | 0 / 0 / 2024 | 2 849.45 | niedopuszczalna | **—** | — |
| 57 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 8 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 59 | tpe | -9 206.83 / 1 933.57 / 1 933.57 | -1 779.90 | 38 | -9 219.64 / -282.59 / -282.59 | 2696 / 0 / 0 | 2 997.26 | niedopuszczalna | **—** | — |
| 60 | tpe | 1 933.57 / 1 933.57 / -6 967.99 | -1 033.62 | 32 | -282.59 / -282.59 / -6 976.38 | 0 / 0 / 1293 | 2 483.04 | niedopuszczalna | **—** | — |
| 61 | tpe | 1 933.57 / -8 326.17 / -6 576.22 | -4 322.94 | 43 | -282.59 / -8 358.74 / -6 641.55 | 0 / 2022 / 1150 | 4 772.49 | niedopuszczalna | **—** | — |
| 62 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 9 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 64 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 10 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 66 | tpe | 1 933.57 / -9 687.04 / 1 933.57 | -1 939.97 | 39 | -282.59 / -9 692.66 / -282.59 | 0 / 3762 / 0 | 3 133.47 | niedopuszczalna | **—** | — |
| 67 | tpe | -9 758.14 / 1 933.57 / -3 602.46 | -3 809.01 | 42 | -9 762.83 / -282.59 / -4 035.20 | 3970 / 0 / 314 | 3 725.92 | niedopuszczalna | **—** | — |
| 68 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 11 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 69 | tpe | -9 801.19 / 1 933.57 / 1 933.57 | -1 978.02 | 41 | -9 804.62 / -282.59 / -282.59 | 4172 / 0 / 0 | 3 199.13 | niedopuszczalna | **—** | — |
| 70 | tpe | 1 883.90 / 1 933.57 / 1 933.57 | 1 917.01 | 29 | 3 054.20 / -282.59 / -282.59 | 6 / 0 / 0 | 28.21 | niedopuszczalna | **—** | — |
| 71 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 12 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 72 | tpe | 1 933.57 / -9 106.25 / -9 505.03 | -5 559.24 | 45 | -282.59 / -9 088.00 / -9 513.49 | 0 / 2946 / 3346 | 7 161.32 | niedopuszczalna | **—** | — |
| 74 | tpe | 1 933.57 / -8 853.28 / 1 933.57 | -1 662.05 | 35 | -282.59 / -8 869.25 / -282.59 | 0 / 2286 / 0 | 2 690.51 | niedopuszczalna | **—** | — |
| 75 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 13 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 76 | tpe | 1 933.57 / 1 933.57 / -1 913.26 | 651.29 | 30 | -282.59 / -282.59 / -1 295.06 | 0 / 0 / 462 | 1 518.45 | niedopuszczalna | **—** | — |
| 79 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 14 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 80 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 15 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 81 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 16 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 82 | tpe | 1 933.57 / -8 943.76 / 1 933.57 | -1 692.21 | 36 | -282.59 / -8 951.99 / -282.59 | 0 / 2442 / 0 | 3 024.72 | niedopuszczalna | **—** | — |
| 83 | tpe | 1 933.57 / 1 053.05 / -1 942.57 | 348.02 | 31 | -282.59 / 1 948.37 / -4.50 | 0 / 86 / 0 | 306.73 | niedopuszczalna | **—** | — |
| 84 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 17 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 85 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 18 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 86 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 19 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 87 | tpe | -9 776.13 / 1 933.57 / 1 933.57 | -1 969.66 | 40 | -9 780.31 / -282.59 / -282.59 | 4288 / 0 / 0 | 3 422.59 | niedopuszczalna | **—** | — |
| 88 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 20 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 90 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 21 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 91 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 22 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 92 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 23 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 94 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 24 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 95 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 25 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 96 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 26 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 97 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 27 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |
| 98 | tpe | 1 933.57 / 1 933.57 / 1 933.57 | 1 933.57 | 28 | -282.59 / -282.59 / -282.59 | 0 / 0 / 0 | 4.50 | niedopuszczalna | **—** | — |

## 5. Ścieżki

- Przeliczenie (lokalnie, poza Git): `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4r\data\rl\runs\mlp_oracle_v4_rescore\rescore.json` z rozbiciem każdego seeda i kontrolami odtworzenia; log `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4r\data\rl\runs\mlp_oracle_v4_rescore\logs`.
- Źródło (tylko odczyt): run v4 `D:\Cloud\filips19\github\TrilevelOptTrader-mlp4\data\rl\runs\mlp_oracle_v4`, ledger sha256 `19d44d87d83868e9…`. Predykcje, transakcje i checkpointy zostają lokalnie.
- Ponowienie: `python -m trilevel_v1.rl.mlp_oracle4_rescore run`, potem `report` (venv `.venv-rl`, `PYTHONPATH=src`).
