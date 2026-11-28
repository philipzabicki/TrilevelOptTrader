# Nowe HPO MLP z poprawioną punktacją (rl_mlp_oracle_v5)

Polecenie użytkownika z 2026-11-28. Gałąź `study/mlp-oracle-v5` (worktree `TrilevelOptTrader-mlp5`) od `study/mlp-oracle-v4-rescore` `fe8a545`, bez merge. Kod `src/trilevel_v1/rl/mlp_oracle5.py` (study), `mlp_oracle5_report.py` (ten raport), punktacja `closed_score.py` z gałęzi rescore bez zmian; konfiguracja `configs/rl_mlp_oracle_v5.json`, launcher `scripts/run_rl_mlp_oracle5.ps1`, testy `tests/test_rl_mlp_oracle5.py` i `tests/test_rl_closed_score.py`.

**Okres [2026-08-01 00:00, 2026-11-03 00:00) UTC jest okresem selekcji ekonomicznej.** Każda próba jest na nim oceniana, a jej wynik steruje kolejnymi propozycjami TPE. Wyniki opisują wybór na tym okresie, nie test poza próbą; okres był też oglądany we wcześniejszych study.

## Wyniki w skrócie

- Wykonano **103 konfiguracji × 3 seedy = 309 treningów** od zera: 3 próby startowe (v4 73, 44, 58; poza budżetem), 25 losowych, 75 TPE. Łączny czas prób 1.14 h.
- **Dopuszczalnych: 83/103** (≥ 1 rzeczywiste zamknięcie na każdym z seedów 37, 38, 39); w budżecie 100 nowych prób: 80/100. Niedopuszczalnych 20.
- **Żadna dopuszczalna konfiguracja nie pobiła FLAT (0 USDC) średnio** (0 z 83).
- Na poszczególnych seedach wynik > 0 USDC miało: seed 37: 0, seed 38: 0, seed 39: 1 dopuszczalnych konfiguracji; na wszystkich trzech naraz: 0.
- FLAT na tym okresie: wynik 0.00 USDC, 0 zamknięć, więc według reguły sam byłby niedopuszczalny; służy jako benchmark 0 USDC.
- **Lider: próba 0** (v4 trial 73), średni wynik **-5 734.31 USDC**, seedy 37 / 38 / 39: -9 995.60 / -9 873.34 / 2 666.01, najgorszy -9 995.60, zamknięcia 8898 / 5032 / 6. Optuna `best_trial` = 0 (zgodne). To wybór na okresie selekcji, nie model do wdrożenia.
- Najlepsza z budżetu 100 nowych prób: próba 80 (tpe), -6 989.50 USDC.

## 1. Protokół

- **Próby 0–2:** dokładne konfiguracje prób v4 73, 44, 58 (parametry w pełnej precyzji z ledgera v4, zapisane w konfiguracji), wstawione `enqueue_trial` do nowej bazy i wykonane zwykłą ścieżką triala. Poza budżetem, ale ich świeże wyniki i ograniczenia są w historii TPE. Z v4 wzięto tylko hiperparametry.
- **Próby 3–27:** `RandomSampler(seed=37 + numer)`. **Próby 28–102:** to samo study załadowane z `TPESampler(n_startup_trials=0, seed=37 + numer)`, dopiero po ukończeniu wszystkich 28 ocen; dokładnie 75 propozycji.
- Każda konfiguracja: trzy treningi od zera (seedy 37, 38, 39), pipeline v4 bez zmian: 354 cechy, pełne q t68, skaler / NaN RP / wagi straty z developmentu sprzed 2026-08-01 (plik skalera identyczny z v4, sha `7c84927a…`), jedna epoka, AdamW, batch 256, rozgrzewka 5%, clip 12.917593278884889, CUDA float32 bez AMP i TF32, miękka CE 50/50 w oknach ±5 min.
- Replay każdego seeda na okresie selekcji, osobny rachunek 10 000 USDC od FLAT, egzekucja v4, argmax surowych logitów, wykonanie na open t+1, ostatnia pozycja otwarta. Wynik seeda = `closed_score.seed_score` (PnL ceny zamkniętych − wszystkie opłaty + funding zamkniętych + min(0, funding otwartej)); kontrola zgodności z księgowaniem v4 na każdym seedzie.
- Przed `trial_score` i `tell` (także po wznowieniu) sprawdzane jest, że są dokładnie trzy kompletne wyniki seedów 37, 38, 39 tej konfiguracji. Ograniczenie `min_closes` zapisuje `closed_score.set_optuna_constraint` przed `tell` we wszystkich fazach; Optuna dostaje średnią trzech seedów. Testy ścieżki launchera (`drive`): niekompletna próba nie jest zakończona, a próba bez zamknięcia z wyższym wynikiem nie wygrywa z dopuszczalną stratną.

## 2. Próby startowe 73, 44, 58 wobec skorygowanej tabeli v4

„v4 po korekcie” = wynik tej samej konfiguracji i seeda z ponownej oceny v4 (`rescore.json`, ta sama punktacja). „predykcja = v4” porównuje sha256 pliku predykcji z zapisanym wynikiem seeda w v4; „wagi = v4” porównuje wszystkie tensory `state_dict` i metadane checkpointu. Sha256 samych plików `ckpt.pt` różni się przy każdym `torch.save`, bo archiwum zawiera losowy `.data/serialization_id` (sprawdzone: poza nim i odwołującym się do niego `data.pkl` archiwa są identyczne), więc nie jest miarą zgodności wag.

### Próba 0 = v4 próba 73

v4 po korekcie: dopuszczalna, średnio -5 734.31. v5: **dopuszczalna**, średnio **-5 734.31**, miejsce 1.

| seed | v4 po korekcie | **v5 (świeży trening)** | zamknięcia v4 / v5 | opłaty v4 / v5 | funding v4 / v5 | predykcja = v4 | wagi = v4 |
|---|---|---|---|---|---|---|---|
| 37 | -9 995.60 | **-9 995.60** | 8898 / 8898 | 10 335.79 / 10 335.79 | -7.96 / -7.96 | tak | tak |
| 38 | -9 873.34 | **-9 873.34** | 5032 / 5032 | 10 098.85 / 10 098.85 | -9.90 / -9.90 | tak | tak |
| 39 | 2 666.01 | **2 666.01** | 6 / 6 | 73.57 / 73.57 | -276.50 / -276.50 | tak | tak |

Rozbieżności: brak — wynik, zamknięcia, opłaty, funding, sha256 predykcji oraz tensory i metadane wag są identyczne jak w v4.

### Próba 1 = v4 próba 44

v4 po korekcie: dopuszczalna, średnio -7 574.99. v5: **dopuszczalna**, średnio **-7 574.99**, miejsce 4.

| seed | v4 po korekcie | **v5 (świeży trening)** | zamknięcia v4 / v5 | opłaty v4 / v5 | funding v4 / v5 | predykcja = v4 | wagi = v4 |
|---|---|---|---|---|---|---|---|
| 37 | -9 955.09 | **-9 955.09** | 5916 / 5916 | 9 770.30 / 9 770.30 | -10.30 / -10.30 | tak | tak |
| 38 | -4 605.46 | **-4 605.46** | 934 / 934 | 7 193.11 / 7 193.11 | -171.85 / -171.85 | tak | tak |
| 39 | -8 164.40 | **-8 164.40** | 1894 / 1894 | 8 360.23 / 8 360.23 | 20.08 / 20.08 | tak | tak |

Rozbieżności: brak — wynik, zamknięcia, opłaty, funding, sha256 predykcji oraz tensory i metadane wag są identyczne jak w v4.

### Próba 2 = v4 próba 58

v4 po korekcie: dopuszczalna, średnio -7 839.80. v5: **dopuszczalna**, średnio **-7 839.80**, miejsce 5.

| seed | v4 po korekcie | **v5 (świeży trening)** | zamknięcia v4 / v5 | opłaty v4 / v5 | funding v4 / v5 | predykcja = v4 | wagi = v4 |
|---|---|---|---|---|---|---|---|
| 37 | -7 151.39 | **-7 151.39** | 1521 / 1521 | 9 020.28 / 9 020.28 | -124.17 / -124.17 | tak | tak |
| 38 | -8 710.81 | **-8 710.81** | 2506 / 2506 | 10 781.41 / 10 781.41 | -97.45 / -97.45 | tak | tak |
| 39 | -7 657.20 | **-7 657.20** | 1380 / 1380 | 6 011.57 / 6 011.57 | 89.93 / 89.93 | tak | tak |

Rozbieżności: brak — wynik, zamknięcia, opłaty, funding, sha256 predykcji oraz tensory i metadane wag są identyczne jak w v4.

Wszystkie dziewięć seedów odtwarza v4 bit w bit: ten sam kod treningu (`mlp_oracle4.Run`), te same wiersze, skaler, kolejność próbek (`default_rng([seed, 1])`) i inicjalizacja (`torch.manual_seed`), deterministyczne algorytmy CUDA bez TF32. Świeży trening nie zmienił więc ich wyników.

## 3. Lider: próba 0 (v4 trial 73)

cfg_id `8aaf35f48c2e637d`  historia **113** min  lr **0.002801376989149905**  weight decay **4.389546283378118e-06**  parametrów 8 087 124. Wejście: 354 cechy × historia, głowica liniowa → 3 logity (FLAT, LONG, SHORT).

| warstwa | szerokość | aktywacja | dropout | p |
|---|---|---|---|---|
| 0 | 195 | silu | nie | 0.0 |
| 1 | 489 | gelu | nie | 0.0 |
| 2 | 129 | silu | tak | 0.25258269202462147 |
| 3 | 161 | gelu | nie | 0.0 |
| 4 | 130 | relu | nie | 0.0 |
| 5 | 638 | gelu | tak | 0.09612703466491496 |

| seed | wynik | zamknięcia | otwarcia | odwrócenia | czas FLAT / LONG / SHORT | opłaty | funding zamkniętych | funding otwartej (liczony) | otwarta na końcu | PnL mtm_v2 (diagnostyka) |
|---|---|---|---|---|---|---|---|---|---|---|
| 37 | **-9 995.60** | 8898 | 8899 | 8898 | 0.0% / 71.3% / 28.7% | 10 335.79 | -7.96 | -0.00 (-0.00) | LONG | -9 995.61 |
| 38 | **-9 873.34** | 5032 | 5033 | 5032 | 0.0% / 56.1% / 43.9% | 10 098.85 | -9.89 | -0.01 (-0.01) | LONG | -9 874.35 |
| 39 | **2 666.01** | 6 | 7 | 6 | 0.0% / 100.0% / 0.0% | 73.57 | -202.14 | -74.37 (-74.37) | LONG | 1 881.79 |

Średnia lidera łączy różne zachowania seedów. Dodatni wynik ma tylko seed 39 (6 zamknięć, LONG przez 100.0% czasu). Seedy 37, 38 tracą prawie cały kapitał na opłatach przy tysiącach zmian pozycji. Dopuszczalność wymaga tylko jednego zamknięcia na seed, więc prawie stały LONG z kilkoma zamknięciami ją spełnia.

Checkpointy (`ckpt.pt`) i surowe predykcje (`prediction.parquet`, logity float32) trzech seedów lidera: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp5\data\rl\runs\mlp_oracle_v5\runs\8aaf35f48c2e637d\s37`, `D:\Cloud\filips19\github\TrilevelOptTrader-mlp5\data\rl\runs\mlp_oracle_v5\runs\8aaf35f48c2e637d\s38`, `D:\Cloud\filips19\github\TrilevelOptTrader-mlp5\data\rl\runs\mlp_oracle_v5\runs\8aaf35f48c2e637d\s39`.

## 4. Fazy

| faza | próby | dopuszczalne | najlepsza dopuszczalna | średnio > 0 |
|---|---|---|---|---|
| v4_start | 3 | 3 | 0 (-5 734.31) | 0 |
| random | 25 | 24 | 7 (-9 750.04) | 0 |
| tpe | 75 | 56 | 80 (-6 989.50) | 0 |

Niedopuszczalne: 7 bez zamknięć na wszystkich trzech seedach, 13 z naruszeniem na jednym lub dwóch seedach.

## 5. Wszystkie konfiguracje

Kolejność: dopuszczalne według wyniku, potem niedopuszczalne według numeru (bez miejsca; ich średnia to wynik księgowy, tylko diagnostyka). Opłaty i funding: średnio na seed; funding = suma netto zamkniętych i otwartej (w wyniku liczona tylko ujemna część otwartej). Pełna tabela per seed: `reports/rl_mlp_oracle_v5/seeds.csv`.

| miejsce | próba | pochodzenie | wynik s37 / s38 / s39 | **średnia** | najgorszy | opłaty | funding | zamknięcia | status |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | v4 trial 73 | -9 995.60 / -9 873.34 / 2 666.01 | **-5 734.31** | -9 995.60 | 6 836.07 | -98.12 | 8898 / 5032 / 6 | dopuszczalna |
| 2 | 80 | tpe | -9 980.65 / -1 193.31 / -9 794.52 | **-6 989.50** | -9 980.65 | 7 641.91 | -73.36 | 7057 / 382 / 4126 | dopuszczalna |
| 3 | 96 | tpe | -9 654.97 / -4 221.68 / -8 839.07 | **-7 571.90** | -9 654.97 | 8 913.90 | -61.55 | 3712 / 830 / 2684 | dopuszczalna |
| 4 | 1 | v4 trial 44 | -9 955.09 / -4 605.46 / -8 164.40 | **-7 574.99** | -9 955.09 | 8 441.21 | -54.02 | 5916 / 934 / 1894 | dopuszczalna |
| 5 | 2 | v4 trial 58 | -7 151.39 / -8 710.81 / -7 657.20 | **-7 839.80** | -8 710.81 | 8 604.42 | -43.90 | 1521 / 2506 / 1380 | dopuszczalna |
| 6 | 54 | tpe | -9 812.03 / -4 591.45 / -9 901.50 | **-8 101.66** | -9 901.50 | 8 813.31 | -47.27 | 4094 / 956 / 5192 | dopuszczalna |
| 7 | 65 | tpe | -9 787.77 / -5 887.95 / -9 954.79 | **-8 543.51** | -9 954.79 | 9 648.99 | -53.83 | 4284 / 1320 / 5986 | dopuszczalna |
| 8 | 86 | tpe | -8 892.70 / -9 056.81 / -9 041.34 | **-8 996.95** | -9 056.81 | 10 004.74 | -29.49 | 2662 / 2762 / 2712 | dopuszczalna |
| 9 | 91 | tpe | -9 891.42 / -8 453.87 / -8 912.82 | **-9 086.04** | -9 891.42 | 9 517.83 | -11.43 | 5220 / 2098 / 2416 | dopuszczalna |
| 10 | 64 | tpe | -9 516.19 / -8 477.41 / -9 318.04 | **-9 103.88** | -9 516.19 | 10 090.10 | -52.89 | 3280 / 2296 / 2958 | dopuszczalna |
| 11 | 62 | tpe | -9 416.38 / -8 613.88 / -9 556.94 | **-9 195.73** | -9 556.94 | 9 676.21 | -20.63 | 3388 / 2165 / 3430 | dopuszczalna |
| 12 | 78 | tpe | -9 915.17 / -8 472.80 / -9 527.47 | **-9 305.15** | -9 915.17 | 8 767.31 | 23.00 | 4988 / 1854 / 3368 | dopuszczalna |
| 13 | 61 | tpe | -9 607.77 / -8 769.86 / -9 616.04 | **-9 331.22** | -9 616.04 | 9 747.72 | -9.06 | 3654 / 2298 / 3728 | dopuszczalna |
| 14 | 48 | tpe | -9 883.31 / -8 186.58 / -9 953.20 | **-9 341.03** | -9 953.20 | 9 985.64 | -44.55 | 4872 / 2078 / 5802 | dopuszczalna |
| 15 | 89 | tpe | -9 230.50 / -9 666.26 / -9 294.88 | **-9 397.21** | -9 666.26 | 8 982.71 | 17.30 | 2936 / 3462 / 2838 | dopuszczalna |
| 16 | 63 | tpe | -9 084.47 / -9 447.20 / -9 683.82 | **-9 405.16** | -9 683.82 | 9 755.42 | -8.98 | 2906 / 3254 / 3784 | dopuszczalna |
| 17 | 85 | tpe | -9 532.08 / -9 488.74 / -9 240.44 | **-9 420.42** | -9 532.08 | 9 610.52 | -4.13 | 3564 / 3224 / 2938 | dopuszczalna |
| 18 | 102 | tpe | -9 174.15 / -9 412.62 / -9 765.44 | **-9 450.74** | -9 765.44 | 9 806.59 | -20.88 | 2676 / 3286 / 4070 | dopuszczalna |
| 19 | 32 | tpe | -9 516.37 / -9 296.60 / -9 616.34 | **-9 476.43** | -9 616.34 | 10 119.38 | 1.37 | 3412 / 2886 / 3766 | dopuszczalna |
| 20 | 72 | tpe | -9 390.15 / -9 422.51 / -9 630.05 | **-9 480.91** | -9 630.05 | 10 089.86 | -15.05 | 3020 / 3362 / 3786 | dopuszczalna |
| 21 | 69 | tpe | -9 850.82 / -9 408.40 / -9 217.53 | **-9 492.25** | -9 850.82 | 8 890.29 | 19.47 | 4202 / 3036 / 2728 | dopuszczalna |
| 22 | 34 | tpe | -9 912.93 / -9 004.42 / -9 605.30 | **-9 507.55** | -9 912.93 | 9 447.59 | -25.66 | 5112 / 2400 / 3632 | dopuszczalna |
| 23 | 92 | tpe | -9 736.97 / -9 857.29 / -9 025.20 | **-9 539.82** | -9 857.29 | 9 494.20 | -13.34 | 3939 / 4548 / 2460 | dopuszczalna |
| 24 | 42 | tpe | -9 802.86 / -9 473.42 / -9 481.30 | **-9 585.86** | -9 802.86 | 9 724.12 | 0.65 | 4336 / 3204 / 3163 | dopuszczalna |
| 25 | 66 | tpe | -9 727.88 / -9 424.63 / -9 639.63 | **-9 597.38** | -9 727.88 | 9 686.65 | 4.05 | 4022 / 3080 / 3772 | dopuszczalna |
| 26 | 93 | tpe | -9 446.24 / -9 557.04 / -9 852.74 | **-9 618.67** | -9 852.74 | 9 480.54 | -14.60 | 3012 / 3392 / 4646 | dopuszczalna |
| 27 | 98 | tpe | -9 658.39 / -9 771.99 / -9 436.21 | **-9 622.20** | -9 771.99 | 10 047.07 | -3.59 | 3924 / 4192 / 3282 | dopuszczalna |
| 28 | 35 | tpe | -9 414.34 / -9 719.97 / -9 821.35 | **-9 651.88** | -9 821.35 | 9 300.32 | 20.04 | 2906 / 3776 / 4282 | dopuszczalna |
| 29 | 55 | tpe | -9 342.11 / -9 919.97 / -9 731.11 | **-9 664.40** | -9 919.97 | 9 792.14 | -1.83 | 2786 / 5720 / 3860 | dopuszczalna |
| 30 | 79 | tpe | -9 730.98 / -9 721.56 / -9 569.04 | **-9 673.86** | -9 730.98 | 9 744.98 | 3.55 | 3978 / 3884 / 3522 | dopuszczalna |
| 31 | 97 | tpe | -9 316.55 / -9 868.60 / -9 865.95 | **-9 683.70** | -9 868.60 | 9 833.91 | 11.59 | 3018 / 4796 / 4920 | dopuszczalna |
| 32 | 43 | tpe | -9 878.19 / -9 500.29 / -9 714.84 | **-9 697.77** | -9 878.19 | 9 665.03 | 2.49 | 4808 / 3478 / 3862 | dopuszczalna |
| 33 | 59 | tpe | -9 910.89 / -9 939.92 / -9 253.38 | **-9 701.40** | -9 939.92 | 10 312.42 | -26.77 | 5295 / 5549 / 2990 | dopuszczalna |
| 34 | 81 | tpe | -9 752.91 / -9 825.66 / -9 540.79 | **-9 706.45** | -9 825.66 | 10 013.55 | 9.72 | 4208 / 4442 / 3504 | dopuszczalna |
| 35 | 94 | tpe | -9 667.31 / -9 654.38 / -9 809.22 | **-9 710.30** | -9 809.22 | 10 527.65 | -29.53 | 3710 / 4000 / 4472 | dopuszczalna |
| 36 | 73 | tpe | -9 809.35 / -9 934.57 / -9 415.30 | **-9 719.74** | -9 934.57 | 9 729.08 | 9.06 | 4254 / 5488 / 3288 | dopuszczalna |
| 37 | 71 | tpe | -9 848.41 / -9 662.02 / -9 706.93 | **-9 739.12** | -9 848.41 | 9 915.26 | 4.79 | 4492 / 3752 / 3874 | dopuszczalna |
| 38 | 7 | random | -9 746.11 / -9 851.54 / -9 652.47 | **-9 750.04** | -9 851.54 | 9 897.95 | 16.60 | 4328 / 4643 / 3888 | dopuszczalna |
| 39 | 29 | tpe | -9 871.37 / -9 921.94 / -9 469.04 | **-9 754.12** | -9 921.94 | 10 055.21 | -23.13 | 4910 / 5326 / 3266 | dopuszczalna |
| 40 | 41 | tpe | -9 930.08 / -9 855.27 / -9 482.04 | **-9 755.79** | -9 930.08 | 10 017.96 | -4.06 | 5704 / 4494 / 3262 | dopuszczalna |
| 41 | 68 | tpe | -9 618.50 / -9 799.66 / -9 887.91 | **-9 768.69** | -9 887.91 | 9 624.72 | -2.10 | 3448 / 4368 / 4942 | dopuszczalna |
| 42 | 24 | random | -9 934.23 / -9 632.91 / -9 744.16 | **-9 770.43** | -9 934.23 | 9 880.25 | -2.89 | 5400 / 3968 / 3982 | dopuszczalna |
| 43 | 70 | tpe | -9 852.90 / -9 793.73 / -9 667.68 | **-9 771.44** | -9 852.90 | 9 374.49 | 6.98 | 4384 / 4298 / 3724 | dopuszczalna |
| 44 | 95 | tpe | -9 722.88 / -9 992.20 / -9 648.01 | **-9 787.70** | -9 992.20 | 9 610.12 | 3.85 | 4038 / 7826 / 3500 | dopuszczalna |
| 45 | 53 | tpe | -9 918.57 / -9 685.61 / -9 791.09 | **-9 798.42** | -9 918.57 | 10 188.02 | -9.77 | 5312 / 4052 / 4318 | dopuszczalna |
| 46 | 3 | random | -9 851.35 / -9 773.79 / -9 772.79 | **-9 799.31** | -9 851.35 | 10 339.15 | 13.31 | 4706 / 4341 / 4411 | dopuszczalna |
| 47 | 31 | tpe | -9 598.94 / -9 900.18 / -9 900.65 | **-9 799.92** | -9 900.65 | 9 471.74 | 16.08 | 3560 / 5142 / 5120 | dopuszczalna |
| 48 | 101 | tpe | -9 761.02 / -9 975.87 / -9 668.29 | **-9 801.73** | -9 975.87 | 9 547.42 | -0.25 | 4010 / 6618 / 3534 | dopuszczalna |
| 49 | 76 | tpe | -9 753.84 / -9 932.31 / -9 725.51 | **-9 803.89** | -9 932.31 | 9 965.10 | 6.32 | 3994 / 5599 / 4098 | dopuszczalna |
| 50 | 5 | random | -9 784.83 / -9 849.59 / -9 804.20 | **-9 812.87** | -9 849.59 | 9 910.69 | 11.51 | 4265 / 4792 / 4421 | dopuszczalna |
| 51 | 26 | random | -9 784.74 / -9 805.32 / -9 917.13 | **-9 835.73** | -9 917.13 | 10 108.01 | 1.09 | 4440 / 4252 / 5503 | dopuszczalna |
| 52 | 51 | tpe | -9 765.93 / -9 936.10 / -9 812.73 | **-9 838.26** | -9 936.10 | 10 014.10 | -12.18 | 4244 / 5517 / 4260 | dopuszczalna |
| 53 | 16 | random | -9 822.39 / -9 875.06 / -9 818.78 | **-9 838.74** | -9 875.06 | 9 862.59 | 9.34 | 4669 / 4962 / 4495 | dopuszczalna |
| 54 | 17 | random | -9 812.02 / -9 798.59 / -9 910.24 | **-9 840.28** | -9 910.24 | 10 080.16 | 8.89 | 4653 / 4376 / 5366 | dopuszczalna |
| 55 | 39 | tpe | -9 765.96 / -9 917.38 / -9 895.26 | **-9 859.53** | -9 917.38 | 9 878.26 | 7.53 | 4254 / 5590 / 5227 | dopuszczalna |
| 56 | 67 | tpe | -9 821.21 / -9 924.72 / -9 857.00 | **-9 867.64** | -9 924.72 | 9 834.93 | 3.11 | 4326 / 5360 / 4794 | dopuszczalna |
| 57 | 20 | random | -9 840.08 / -9 857.11 / -9 915.71 | **-9 870.97** | -9 915.71 | 10 168.01 | 2.19 | 4724 / 4614 / 5419 | dopuszczalna |
| 58 | 60 | tpe | -9 981.15 / -9 969.74 / -9 668.67 | **-9 873.18** | -9 981.15 | 9 728.96 | 6.60 | 6756 / 6483 / 3752 | dopuszczalna |
| 59 | 87 | tpe | -9 905.49 / -9 854.29 / -9 876.22 | **-9 878.67** | -9 905.49 | 10 145.27 | -19.12 | 5202 / 4729 / 4682 | dopuszczalna |
| 60 | 15 | random | -9 883.80 / -9 949.52 / -9 806.91 | **-9 880.08** | -9 949.52 | 9 804.95 | 14.40 | 4947 / 6029 / 4412 | dopuszczalna |
| 61 | 88 | tpe | -9 839.79 / -9 966.43 / -9 855.49 | **-9 887.24** | -9 966.43 | 10 412.86 | -7.05 | 4650 / 6202 / 4811 | dopuszczalna |
| 62 | 13 | random | -9 921.81 / -9 929.74 / -9 854.23 | **-9 901.92** | -9 929.74 | 9 908.52 | 6.32 | 5385 / 5609 / 4768 | dopuszczalna |
| 63 | 30 | tpe | -9 962.39 / -9 897.61 / -9 849.86 | **-9 903.29** | -9 962.39 | 9 897.82 | 6.01 | 6290 / 4958 / 4784 | dopuszczalna |
| 64 | 23 | random | -9 938.53 / -9 865.91 / -9 907.85 | **-9 904.09** | -9 938.53 | 9 715.76 | 10.10 | 5520 / 4862 / 5197 | dopuszczalna |
| 65 | 36 | tpe | -9 912.85 / -9 886.34 / -9 940.39 | **-9 913.19** | -9 940.39 | 9 957.22 | 4.28 | 5211 / 5054 / 5803 | dopuszczalna |
| 66 | 40 | tpe | -9 897.27 / -9 918.18 / -9 957.68 | **-9 924.38** | -9 957.68 | 10 144.79 | 1.56 | 5192 / 5195 / 6186 | dopuszczalna |
| 67 | 21 | random | -9 951.26 / -9 959.18 / -9 880.45 | **-9 930.30** | -9 959.18 | 9 964.07 | 4.02 | 5746 / 6169 / 5059 | dopuszczalna |
| 68 | 4 | random | -9 936.94 / -9 892.92 / -9 961.07 | **-9 930.31** | -9 961.07 | 10 106.06 | 7.76 | 5866 / 5188 / 6212 | dopuszczalna |
| 69 | 12 | random | -9 924.43 / -9 941.63 / -9 926.27 | **-9 930.78** | -9 941.63 | 10 076.72 | -0.64 | 5578 / 5788 / 5665 | dopuszczalna |
| 70 | 99 | tpe | -9 972.24 / -9 853.17 / -9 978.56 | **-9 934.66** | -9 978.56 | 10 613.45 | -31.07 | 6508 / 4828 / 6646 | dopuszczalna |
| 71 | 11 | random | -9 917.64 / -9 922.09 / -9 964.64 | **-9 934.79** | -9 964.64 | 10 139.04 | -3.26 | 5437 / 5417 / 6343 | dopuszczalna |
| 72 | 45 | tpe | -9 927.66 / -9 948.11 / -9 951.03 | **-9 942.27** | -9 951.03 | 10 301.55 | -4.73 | 5634 / 5747 / 6020 | dopuszczalna |
| 73 | 90 | tpe | -9 986.71 / -9 991.31 / -9 859.29 | **-9 945.77** | -9 991.31 | 9 800.18 | -3.06 | 7386 / 8203 / 4636 | dopuszczalna |
| 74 | 22 | random | -9 968.33 / -9 953.68 / -9 941.89 | **-9 954.63** | -9 968.33 | 9 745.17 | 4.19 | 6242 / 5816 / 5418 | dopuszczalna |
| 75 | 10 | random | -9 975.47 / -9 920.83 / -9 993.66 | **-9 963.32** | -9 993.66 | 9 968.00 | -1.15 | 6708 / 5330 / 8246 | dopuszczalna |
| 76 | 6 | random | -9 962.73 / -9 973.67 / -9 967.78 | **-9 968.06** | -9 973.67 | 9 973.00 | 4.96 | 6463 / 6704 / 6478 | dopuszczalna |
| 77 | 100 | tpe | -9 967.37 / -9 984.88 / -9 973.33 | **-9 975.19** | -9 984.88 | 9 581.19 | 3.73 | 5916 / 7199 / 6688 | dopuszczalna |
| 78 | 14 | random | -9 982.43 / -9 946.71 / -9 997.16 | **-9 975.43** | -9 997.16 | 10 309.32 | -18.86 | 6986 / 5906 / 9425 | dopuszczalna |
| 79 | 18 | random | -9 943.59 / -9 998.25 / -9 993.71 | **-9 978.51** | -9 998.25 | 10 035.61 | 0.91 | 5576 / 9724 / 8532 | dopuszczalna |
| 80 | 19 | random | -9 995.58 / -9 977.01 / -9 976.67 | **-9 983.09** | -9 995.58 | 10 223.96 | 2.93 | 8700 / 7050 / 6888 | dopuszczalna |
| 81 | 27 | random | -9 994.27 / -9 988.84 / -9 980.41 | **-9 987.84** | -9 994.27 | 10 038.24 | 1.39 | 8450 / 7513 / 6793 | dopuszczalna |
| 82 | 9 | random | -9 996.47 / -9 995.21 / -9 997.02 | **-9 996.24** | -9 997.02 | 10 476.45 | -16.25 | 9244 / 8524 / 9054 | dopuszczalna |
| 83 | 25 | random | -9 995.38 / -9 995.31 / -9 998.57 | **-9 996.42** | -9 998.57 | 10 026.62 | -1.52 | 8603 / 8341 / 10382 | dopuszczalna |
| — | 8 | random | -9 998.34 / -282.59 / -9 898.67 | **-6 726.53** | -9 998.34 | 6 664.70 | -94.70 | 9760 / 0 / 4998 | niedopuszczalna |
| — | 28 | tpe | -282.59 / -282.59 / -282.59 | **-282.59** | -282.59 | 4.50 | -278.09 | 0 / 0 / 0 | niedopuszczalna |
| — | 33 | tpe | -282.59 / -282.59 / -282.59 | **-282.59** | -282.59 | 4.50 | -278.09 | 0 / 0 / 0 | niedopuszczalna |
| — | 37 | tpe | -282.59 / -7 855.72 / -282.59 | **-2 806.97** | -7 855.72 | 2 812.49 | -196.22 | 0 / 1696 / 0 | niedopuszczalna |
| — | 38 | tpe | -9 993.99 / -8 470.95 / -282.59 | **-6 249.18** | -9 993.99 | 6 748.08 | -124.49 | 8294 / 2279 / 0 | niedopuszczalna |
| — | 44 | tpe | -282.59 / -282.59 / -282.59 | **-282.59** | -282.59 | 4.50 | -278.09 | 0 / 0 / 0 | niedopuszczalna |
| — | 46 | tpe | 1 312.06 / -9 921.95 / -282.59 | **-2 964.16** | -9 921.95 | 3 487.59 | -168.95 | 130 / 5104 / 0 | niedopuszczalna |
| — | 47 | tpe | -9 431.86 / -282.59 / -282.59 | **-3 332.35** | -9 431.86 | 2 921.66 | -172.59 | 3076 / 0 / 0 | niedopuszczalna |
| — | 49 | tpe | -282.59 / -282.59 / -282.59 | **-282.59** | -282.59 | 4.50 | -278.09 | 0 / 0 / 0 | niedopuszczalna |
| — | 50 | tpe | -282.59 / -282.59 / -7 211.13 | **-2 592.10** | -7 211.13 | 3 185.43 | -225.73 | 0 / 0 / 1622 | niedopuszczalna |
| — | 52 | tpe | -282.59 / -282.59 / -282.59 | **-282.59** | -282.59 | 4.50 | -278.09 | 0 / 0 / 0 | niedopuszczalna |
| — | 56 | tpe | -9 837.73 / -5 218.57 / -282.59 | **-5 112.96** | -9 837.73 | 5 769.08 | -135.74 | 4540 / 1070 / 0 | niedopuszczalna |
| — | 57 | tpe | -9 727.13 / -282.59 / -9 495.09 | **-6 501.61** | -9 727.13 | 6 143.24 | -80.96 | 3886 / 0 / 3156 | niedopuszczalna |
| — | 58 | tpe | -282.59 / -282.59 / -282.59 | **-282.59** | -282.59 | 4.50 | -278.09 | 0 / 0 / 0 | niedopuszczalna |
| — | 74 | tpe | -9 897.59 / -8 883.32 / -282.59 | **-6 354.50** | -9 897.59 | 6 275.97 | -76.86 | 5064 / 2568 / 0 | niedopuszczalna |
| — | 75 | tpe | -282.59 / -9 729.43 / -282.59 | **-3 431.54** | -9 729.43 | 3 230.16 | -182.89 | 0 / 3930 / 0 | niedopuszczalna |
| — | 77 | tpe | -9 197.55 / -282.59 / -282.59 | **-3 254.25** | -9 197.55 | 3 101.00 | -182.63 | 2766 / 0 / 0 | niedopuszczalna |
| — | 82 | tpe | -282.59 / -9 176.46 / -9 782.00 | **-6 413.69** | -9 782.00 | 6 588.89 | -92.91 | 0 / 2832 / 4308 | niedopuszczalna |
| — | 83 | tpe | -9 978.79 / -9 832.64 / -282.59 | **-6 698.01** | -9 978.79 | 6 595.96 | -89.92 | 6982 / 4336 / 0 | niedopuszczalna |
| — | 84 | tpe | -282.59 / -282.59 / -282.59 | **-282.59** | -282.59 | 4.50 | -278.09 | 0 / 0 / 0 | niedopuszczalna |

## 6. Ścieżki (lokalnie, poza Git)

- Baza Optuny: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp5\data\rl\runs\mlp_oracle_v5\optuna.db` (study `rl_mlp_oracle_v5`).
- Ledger: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp5\data\rl\runs\mlp_oracle_v5\ledger.json`; zwycięzca: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp5\data\rl\runs\mlp_oracle_v5\winner.json`; plan zamrożony przed pierwszą próbą: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp5\data\rl\runs\mlp_oracle_v5\plan.json` (2026-11-28T19:47:56.725384+00:00); FLAT: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp5\data\rl\runs\mlp_oracle_v5\flat.json`; skaler `D:\Cloud\filips19\github\TrilevelOptTrader-mlp5\data\rl\runs\mlp_oracle_v5\scalers\development.json`.
- Wyniki per seed, checkpointy i surowe predykcje wszystkich prób: `D:\Cloud\filips19\github\TrilevelOptTrader-mlp5\data\rl\runs\mlp_oracle_v5\runs/<cfg_id>/s<seed>/`.
- Ponowienie / wznowienie: `scripts/run_rl_mlp_oracle5.ps1 -Stage study`, raport `-Stage report`.
