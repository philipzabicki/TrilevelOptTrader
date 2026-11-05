# Oracle — oceny akcji dla całego szeregu (targety)

Raport generowany: `python -m hlhist oracle-targets --stage report` (dane w `data/results/oracle_targets/`, poza gitem). Kontrakt: [docs/oracle_action_targets_contract.md](../docs/oracle_action_targets_contract.md), config `configs/oracle_action_targets.json`. Oracle = offline generator znający całą przyszłość okresu (nie cenowy oracle Hyperliquid). Bez Studentów, cech, BASE i modeli.

## 1. Status etapu: **PARTIAL**

- full: partycje 23/25, brakujące: f64_h0, f97.4_h0; kontrole wszystkich zapisanych wierszy: OK, partycje niekompletne (luki obliczeń): f16_h0, f32_h0
- calibration: partycje 23/25, brakujące: f64_h0, f97.4_h0; kontrole wszystkich zapisanych wierszy: OK, partycje niekompletne (luki obliczeń): f16_h0, f32_h0
- Braki obliczeń (ERROR / PENDING / INTERVAL / BASELINE_INFEASIBLE) we wszystkich zapisanych partycjach: 553414.
- Etap jest ukończony dopiero, gdy tabela istnieje dla całego szeregu i rejestru obu okresów, a legalne akcje nie mają braków obliczeń; inaczej status PARTIAL z listą braków (instrukcja §13).

## 2. Co jest targetem

- Wiersz = (okres, Oracle, minuta t). Stan konta to stan **referencyjnej ścieżki tego Oracle'a** po fillach na openach ≤ t (decyzja po close t, fill na open t+1); `state_source = oracle_reference`. Następny wiersz zawsze pochodzi z referencji, nie z hipotetycznej kontynuacji.
- Akcje: KEEP (FLAT: czekaj; LONG/SHORT: utrzymaj), CLOSE (zamknij; nie dotyczy FLAT), TO_LONG / TO_SHORT (otwórz z FLAT albo odwróć: zamknięcie + nowe otwarcie, dwie prowizje, jedno otwarcie z budżetu; nie dotyczy własnej strony — brak dokładania). KEEP wymusza brak zmiany tylko na open t+1.
- `Q_log(t,a) = max log(E_T / E_initial)` po legalnych kontynuacjach po wymuszeniu a (E_initial = 10 000 USDC na początku okresu, T = koniec okresu, ten sam budżet K całego okresu — tylko niewykorzystane sloty, h_min od rzeczywistego wejścia, q z lotem, prowizje, funding, zamknięcie terminalne).
- **Target: `target_delta_log(t,a) = Q_log(t,a) − Q_log(t,KEEP)`** — przewaga końcowego wyniku po a nad wynikiem po pozostawieniu pozycji bez zmian, przy optymalnej dalszej grze w obu przypadkach. KEEP = 0. `100·expm1(target)` = procent różnicy końcowego kapitału względem KEEP (nie od bieżącego equity).
- ε (`relative_log_growth_v2`) nie zmienia Q ani targetu: maska ε to `Q_log ≥ (1−ε)·G*` (G* w manifeście partycji); kolumna `*_eps_req = (G* − Q_log)/G*`. Akcje spoza ε zostają w tabeli z ujemnym targetem.

## 3. Pokrycie per okres i Oracle

Kolumny: wiersze oczekiwane = minuty źródłowego szeregu okresu; zapisane; decyzje / bez wykonalnego filla na t+1 (tylko KEEP) / granica okresu (`BOUNDARY_NO_DECISION`); kompletne = wszystkie legalne akcje wiersza mają dokładne Q i target; poprawne targety per akcja; braki obliczeń; referencja; czas i RAM.

### full

| Oracle | K | h_eff | oczek. | zapisane | decyzje | bez filla | granica | kompletne | targety KEEP / CLOSE / TO_LONG / TO_SHORT | nielegalne (min_hold / budżet / brak filla / brak wyjścia) | braki obl. | referencja | G* (log) | czas [s] | RAM szczyt [GB] | tabela [MB] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f0_h0 | 0 | 1 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 0 / 0 / 0 | 0 / 1671028 / 29754 / 0 | 0 | TRIVIAL_FLAT | 0.0000 | 1 | 1.7 | 20 |
| funl_h0 | ∞ | 1 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 835 141 / 420 239 / 415 648 | 0 / 0 / 29754 / 0 | 0 | EXACT | 145.3545 | 1177 | 1.9 | 67 |
| funl_h5 | ∞ | 5 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 582 539 / 312 391 / 307 328 | 468762 / 0 / 29754 / 8 | 0 | EXACT | 131.1617 | 815 | 1.9 | 57 |
| funl_h12 | ∞ | 12 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 399 185 / 236 813 / 233 363 | 801652 / 0 / 29754 / 15 | 0 | EXACT | 110.8530 | 655 | 1.9 | 49 |
| funl_h30 | ∞ | 30 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 260 677 / 174 284 / 175 449 | 1060578 / 0 / 29754 / 40 | 0 | EXACT | 85.1898 | 817 | 1.9 | 42 |
| funl_h60 | ∞ | 60 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 200 934 / 144 197 / 147 888 | 1177942 / 0 / 29754 / 67 | 0 | EXACT | 66.4678 | 820 | 1.9 | 39 |
| funl_h120 | ∞ | 120 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 169 090 / 125 891 / 131 641 | 1244280 / 0 / 29754 / 126 | 0 | EXACT | 50.4660 | 727 | 1.9 | 37 |
| funl_h240 | ∞ | 240 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 153 868 / 115 449 / 121 944 | 1279626 / 0 / 29754 / 141 | 0 | EXACT | 37.3878 | 524 | 1.9 | 36 |
| funl_h480 | ∞ | 480 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 138 651 / 109 886 / 112 721 | 1309604 / 0 / 29754 / 166 | 0 | EXACT | 27.7547 | 434 | 1.7 | 35 |
| f0.25_h0 | 147 | 1 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 814 593 / 409 861 / 424 612 | 0 / 21962 / 29754 / 0 | 0 | EXACT | 11.6732 | 317 | 7.5 | 59 |
| f0.5_h0 | 295 | 1 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 827 134 / 398 696 / 439 462 | 0 / 5736 / 29754 / 0 | 0 | EXACT | 16.6531 | 423 | 9.1 | 60 |
| f1_h0 | 590 | 1 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 830 901 / 380 891 / 457 798 | 0 / 1438 / 29754 / 0 | 0 | EXACT | 23.4395 | 498 | 10.2 | 60 |
| f1_h30 | 590 | 30 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 813 583 / 373 058 / 449 371 | 33606 / 1410 / 29754 / 0 | 0 | EXACT | 23.4238 | 425 | 10.2 | 59 |
| f2_h0 | 1181 | 1 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 832 154 / 387 969 / 449 467 | 0 / 1438 / 29754 / 0 | 0 | EXACT | 32.6502 | 642 | 10.7 | 60 |
| f2.37_h30 | 1399 | 30 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 791 166 / 377 249 / 421 489 | 79714 / 1410 / 29754 / 0 | 0 | EXACT | 35.1951 | 600 | 10.7 | 58 |
| f4_h0 | 2362 | 1 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 831 853 / 400 510 / 437 227 | 0 / 1438 / 29754 / 0 | 0 | EXACT | 45.1142 | 889 | 10.8 | 60 |
| f4_h120 | 2362 | 120 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 536 646 / 266 570 / 314 667 | 552410 / 735 / 29754 / 0 | 0 | EXACT | 41.7758 | 847 | 10.8 | 49 |
| f5.64_h30 | 3330 | 30 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 735 568 / 350 326 / 394 476 | 189834 / 824 / 29754 / 0 | 0 | EXACT | 51.6831 | 1039 | 10.9 | 57 |
| f6.01_h120 | 3549 | 120 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 385 183 / 213 261 / 242 188 | 829994 / 402 / 29754 / 0 | 0 | EXACT | 47.3556 | 1062 | 10.9 | 44 |
| f8_h0 | 4724 | 1 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 833 759 / 399 596 / 437 215 | 0 / 458 / 29754 / 0 | 0 | EXACT | 61.3836 | 1286 | 10.9 | 61 |
| f13.4_h30 | 7913 | 30 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 850 391 | 850 391 / 595 806 / 302 907 / 320 874 | 451084 / 357 / 29754 / 0 | 0 | EXACT | 71.5934 | 1362 | 10.9 | 52 |
| f16_h0 | 9448 | 1 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 849 967 | 850 321 / 833 298 / 409 989 / 426 859 | 0 / 386 / 29754 / 0 | 426 | EXACT | 81.7874 | 651 | 10.9 | 61 |
| f32_h0 | 18897 | 1 | 850 392 | 850 392 | 835 514 | 14 877 | 1 | 709 970 | 846 241 / 697 513 / 347 278 / 348 621 | 0 / 125 / 29754 / 0 | 276700 | EXACT | 105.7748 | 6809 | 9.7 | 57 |

### calibration

| Oracle | K | h_eff | oczek. | zapisane | decyzje | bez filla | granica | kompletne | targety KEEP / CLOSE / TO_LONG / TO_SHORT | nielegalne (min_hold / budżet / brak filla / brak wyjścia) | braki obl. | referencja | G* (log) | czas [s] | RAM szczyt [GB] | tabela [MB] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f0_h0 | 0 | 1 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 0 / 0 / 0 | 0 / 1404908 / 25154 / 0 | 0 | TRIVIAL_FLAT | 0.0000 | 1 | 7.5 | 17 |
| funl_h0 | ∞ | 1 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 702 102 / 352 937 / 349 869 | 0 / 0 / 25154 / 0 | 0 | EXACT | 128.0351 | 1418 | 1.7 | 57 |
| funl_h5 | ∞ | 5 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 483 969 / 260 214 / 256 457 | 404260 / 0 / 25154 / 8 | 0 | EXACT | 115.1405 | 953 | 1.7 | 49 |
| funl_h12 | ∞ | 12 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 328 568 / 196 226 / 193 351 | 686748 / 0 / 25154 / 15 | 0 | EXACT | 97.1263 | 804 | 1.7 | 42 |
| funl_h30 | ∞ | 30 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 213 827 / 144 299 / 144 985 | 901786 / 0 / 25154 / 11 | 0 | EXACT | 74.3584 | 1020 | 1.7 | 36 |
| funl_h60 | ∞ | 60 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 166 087 / 119 584 / 123 174 | 996010 / 0 / 25154 / 53 | 0 | EXACT | 57.9240 | 1041 | 1.7 | 33 |
| funl_h120 | ∞ | 120 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 139 837 / 104 763 / 110 170 | 1050122 / 0 / 25154 / 16 | 0 | EXACT | 43.9338 | 953 | 1.7 | 32 |
| funl_h240 | ∞ | 240 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 128 647 / 97 917 / 100 744 | 1077584 / 0 / 25154 / 16 | 0 | EXACT | 32.4305 | 693 | 1.7 | 30 |
| funl_h480 | ∞ | 480 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 116 825 / 94 453 / 94 907 | 1098662 / 0 / 25154 / 61 | 0 | EXACT | 24.0155 | 420 | 7.5 | 30 |
| f0.25_h0 | 124 | 1 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 686 248 / 339 983 / 363 442 | 0 / 15235 / 25154 / 0 | 0 | EXACT | 10.1365 | 238 | 7.5 | 51 |
| f0.5_h0 | 248 | 1 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 690 774 / 332 747 / 379 537 | 0 / 1850 / 25154 / 0 | 0 | EXACT | 14.4277 | 463 | 6.8 | 51 |
| f1_h0 | 496 | 1 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 699 992 / 325 308 / 377 758 | 0 / 1850 / 25154 / 0 | 0 | EXACT | 20.2983 | 535 | 7.9 | 51 |
| f1_h30 | 496 | 30 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 685 922 / 317 588 / 371 297 | 28280 / 1821 / 25154 / 0 | 0 | EXACT | 20.2856 | 466 | 7.9 | 51 |
| f2_h0 | 993 | 1 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 697 163 / 340 486 / 365 409 | 0 / 1850 / 25154 / 0 | 0 | EXACT | 28.2980 | 733 | 8.4 | 52 |
| f2.37_h30 | 1176 | 30 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 662 798 / 321 954 / 351 311 | 67024 / 1821 / 25154 / 0 | 0 | EXACT | 30.5141 | 705 | 8.5 | 50 |
| f4_h0 | 1986 | 1 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 699 433 / 343 049 / 361 566 | 0 / 860 / 25154 / 0 | 0 | EXACT | 39.1138 | 1294 | 8.6 | 51 |
| f4_h120 | 1986 | 120 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 453 106 / 225 204 / 261 417 | 464438 / 743 / 25154 / 0 | 0 | EXACT | 36.2521 | 1255 | 8.6 | 43 |
| f5.64_h30 | 2800 | 30 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 616 476 / 299 062 / 328 941 | 159598 / 831 / 25154 / 0 | 0 | EXACT | 44.8377 | 1570 | 8.6 | 49 |
| f6.01_h120 | 2984 | 120 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 324 243 / 179 683 / 202 775 | 697794 / 413 / 25154 / 0 | 0 | EXACT | 41.1361 | 1432 | 8.6 | 38 |
| f8_h0 | 3972 | 1 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 700 018 / 342 509 / 361 851 | 0 / 530 / 25154 / 0 | 0 | EXACT | 53.2610 | 2520 | 8.6 | 52 |
| f13.4_h30 | 6653 | 30 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 715 031 | 715 031 / 501 017 / 255 768 / 268 401 | 379220 / 502 / 25154 / 0 | 0 | EXACT | 62.2137 | 1931 | 8.6 | 45 |
| f16_h0 | 7944 | 1 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 714 665 | 714 977 / 700 897 / 344 834 / 358 218 | 0 / 530 / 25154 / 0 | 375 | EXACT | 71.0435 | 3888 | 8.9 | 52 |
| f32_h0 | 15889 | 1 | 715 032 | 715 032 | 702 454 | 12 577 | 1 | 575 384 | 711 292 / 565 000 / 282 922 / 280 401 | 0 / 133 / 25154 / 0 | 275913 | EXACT | 92.0198 | 9591 | 8.5 | 48 |

## 4. Referencje i statusy dokładności

- 22 punkty z dokładnym optimum etapu rodziny: referencje z plików punktów (pełny okres: klucz `615f4b7bd27e989d_6a7e67a71486a96b`; kalibracja: `92ba48aab3a8c1d7_83014e76cf223ba4` — klucz = hash kodu na starcie kalibracji, zgodnie z notatką rejestru). Dla każdej partycji akcje referencyjne w próbce mają Q = G* z wyszukiwania (tabela weryfikacji niżej).
- f64_h0 i f97.4_h0 (dawniej BOUNDS_ONLY): **dokładne optimum policzone tym samym wyszukiwaniem** (od startu okresu, bez certyfikowanego ogona, ze śledzeniem ścieżki), przeprowadzone przez replay; zapis w katalogu targetów (`reference_<oracle>.parquet/json`); stare pliki punktów BOUNDS_ONLY pozostają bez zmian jako historyczne.

| okres | Oracle | stara dolna granica (log) | nowe G* (log) | stara górna granica (log) | N transakcji | K | replay rel. | czas relaksacji / wyszukiwania [s] |
|---|---|---|---|---|---|---|---|---|

Statusy Q: `EXACT_REFERENCE` (akcja referencyjna na dokładnej ścieżce optymalnej: Q = G*), `EXACT` (wartość z wyszukiwania; certyfikowany przedział ≤ 1e-09 w log; zapisywana dolna granica), `NONE` (akcja nielegalna / nie dotyczy / granica), `INTERVAL` / `ERROR` / `PENDING` / `BASELINE_INFEASIBLE` (braki — nigdy zero; w tym przebiegu liczone w kolumnie braków).

## 5. Rozkłady target_delta_log

Kwantyle po wszystkich poprawnych targetach danej akcji (bez KEEP, który jest 0 z definicji; akcja referencyjna ma target ≥ 0, alternatywy zwykle < 0). Zero oznacza dokładny remis z KEEP.

### full

| Oracle | akcja | n | min | p1 | p5 | p25 | p50 | p75 | p95 | p99 | max | udział > 0 | udział = 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| funl_h0 | CLOSE | 835 141 | -0.0245 | -0.0024 | -0.0016 | -9.680e-04 | -6.990e-04 | -3.654e-04 | 3.068e-04 | 0.0011 | 0.0365 | 9.8% | 0.31% |
| funl_h0 | TO_LONG | 420 239 | -0.0498 | -0.0048 | -0.0032 | -0.0019 | -0.0014 | -7.317e-04 | 6.059e-04 | 0.0022 | 0.0740 | 9.9% | 0.14% |
| funl_h0 | TO_SHORT | 415 648 | -0.0487 | -0.0049 | -0.0032 | -0.0019 | -0.0014 | -7.291e-04 | 6.192e-04 | 0.0022 | 0.0330 | 10.0% | 0.14% |
| funl_h5 | CLOSE | 582 539 | -0.0308 | -0.0030 | -0.0017 | -9.612e-04 | -6.826e-04 | -3.498e-04 | 2.682e-04 | 9.509e-04 | 0.0341 | 9.6% | 0.35% |
| funl_h5 | TO_LONG | 312 391 | -0.1251 | -0.0090 | -0.0052 | -0.0026 | -0.0016 | -7.669e-04 | 5.171e-04 | 0.0019 | 0.0716 | 9.6% | 0.04% |
| funl_h5 | TO_SHORT | 307 328 | -0.0771 | -0.0090 | -0.0052 | -0.0026 | -0.0016 | -7.515e-04 | 5.430e-04 | 0.0019 | 0.0284 | 9.9% | 0.04% |
| funl_h12 | CLOSE | 399 185 | -0.0338 | -0.0044 | -0.0024 | -0.0011 | -7.447e-04 | -3.895e-04 | 2.184e-04 | 8.942e-04 | 0.0325 | 8.5% | 0.33% |
| funl_h12 | TO_LONG | 236 813 | -0.1416 | -0.0140 | -0.0077 | -0.0034 | -0.0019 | -8.864e-04 | 3.280e-04 | 0.0016 | 0.0700 | 7.8% | 0.11% |
| funl_h12 | TO_SHORT | 233 363 | -0.0776 | -0.0136 | -0.0075 | -0.0033 | -0.0018 | -8.638e-04 | 3.492e-04 | 0.0016 | 0.0276 | 8.1% | 0.10% |
| funl_h30 | CLOSE | 260 677 | -0.0587 | -0.0073 | -0.0041 | -0.0018 | -9.463e-04 | -5.162e-04 | 1.159e-04 | 8.020e-04 | 0.0314 | 6.6% | 0.23% |
| funl_h30 | TO_LONG | 174 284 | -0.1256 | -0.0216 | -0.0120 | -0.0051 | -0.0026 | -0.0012 | 2.815e-05 | 0.0012 | 0.0689 | 5.4% | 0.01% |
| funl_h30 | TO_SHORT | 175 449 | -0.0893 | -0.0220 | -0.0120 | -0.0049 | -0.0026 | -0.0012 | 3.539e-05 | 0.0013 | 0.0177 | 5.4% | 0.01% |
| funl_h60 | CLOSE | 200 934 | -0.0990 | -0.0108 | -0.0060 | -0.0026 | -0.0014 | -7.204e-04 | -1.225e-05 | 6.737e-04 | 0.0314 | 4.7% | 0.19% |
| funl_h60 | TO_LONG | 144 197 | -0.2003 | -0.0314 | -0.0177 | -0.0073 | -0.0037 | -0.0016 | -1.855e-04 | 9.208e-04 | 0.0713 | 3.5% | 0.09% |
| funl_h60 | TO_SHORT | 147 888 | -0.1178 | -0.0315 | -0.0171 | -0.0069 | -0.0035 | -0.0016 | -2.094e-04 | 8.634e-04 | 0.0138 | 3.4% | 0.08% |
| funl_h120 | CLOSE | 169 090 | -0.0692 | -0.0138 | -0.0086 | -0.0040 | -0.0022 | -0.0011 | -1.900e-04 | 4.971e-04 | 0.0315 | 2.9% | 0.10% |
| funl_h120 | TO_LONG | 125 891 | -0.1423 | -0.0439 | -0.0250 | -0.0105 | -0.0053 | -0.0023 | -4.763e-04 | 5.242e-04 | 0.0690 | 2.1% | 0.00% |
| funl_h120 | TO_SHORT | 131 641 | -0.1106 | -0.0432 | -0.0236 | -0.0100 | -0.0051 | -0.0024 | -5.056e-04 | 4.841e-04 | 0.0274 | 2.0% | 0.00% |
| funl_h240 | CLOSE | 153 868 | -0.0700 | -0.0207 | -0.0127 | -0.0062 | -0.0034 | -0.0018 | -4.414e-04 | 2.554e-04 | 0.0309 | 1.7% | 0.04% |
| funl_h240 | TO_LONG | 115 449 | -0.1958 | -0.0622 | -0.0367 | -0.0163 | -0.0084 | -0.0037 | -8.374e-04 | 9.560e-05 | 0.0684 | 1.2% | 0.00% |
| funl_h240 | TO_SHORT | 121 944 | -0.1569 | -0.0737 | -0.0375 | -0.0151 | -0.0077 | -0.0035 | -8.816e-04 | 5.532e-05 | 0.0136 | 1.1% | 0.00% |
| funl_h480 | CLOSE | 138 651 | -0.0507 | -0.0275 | -0.0177 | -0.0087 | -0.0049 | -0.0027 | -7.973e-04 | -1.108e-05 | 0.0292 | 1.0% | 0.02% |
| funl_h480 | TO_LONG | 109 886 | -0.2071 | -0.0828 | -0.0522 | -0.0244 | -0.0120 | -0.0054 | -0.0014 | -2.916e-04 | 0.0643 | 0.6% | 0.00% |
| funl_h480 | TO_SHORT | 112 721 | -0.1978 | -0.0892 | -0.0512 | -0.0228 | -0.0109 | -0.0049 | -0.0014 | -2.795e-04 | 0.0649 | 0.6% | 0.00% |
| f0.25_h0 | CLOSE | 814 593 | -0.0979 | -0.0468 | -0.0427 | -0.0374 | -0.0304 | -0.0213 | -0.0101 | -0.0049 | 0.0274 | 0.0% | 0.00% |
| f0.25_h0 | TO_LONG | 409 861 | -0.1102 | -0.0866 | -0.0830 | -0.0738 | -0.0600 | -0.0410 | -0.0179 | -0.0079 | 0.0649 | 0.0% | 0.00% |
| f0.25_h0 | TO_SHORT | 424 612 | -0.1195 | -0.0884 | -0.0857 | -0.0762 | -0.0613 | -0.0402 | -0.0175 | -0.0076 | 0.0101 | 0.0% | 0.00% |
| f0.5_h0 | CLOSE | 827 134 | -0.0450 | -0.0291 | -0.0281 | -0.0246 | -0.0203 | -0.0145 | -0.0069 | -0.0033 | 0.0282 | 0.0% | 0.00% |
| f0.5_h0 | TO_LONG | 398 696 | -0.0987 | -0.0588 | -0.0561 | -0.0499 | -0.0412 | -0.0288 | -0.0130 | -0.0059 | 0.0657 | 0.0% | 0.00% |
| f0.5_h0 | TO_SHORT | 439 462 | -0.0902 | -0.0596 | -0.0572 | -0.0503 | -0.0413 | -0.0289 | -0.0132 | -0.0061 | 0.0136 | 0.0% | 0.00% |
| f1_h0 | CLOSE | 830 901 | -0.0396 | -0.0205 | -0.0197 | -0.0172 | -0.0143 | -0.0105 | -0.0049 | -0.0023 | 0.0365 | 0.1% | 0.00% |
| f1_h0 | TO_LONG | 380 891 | -0.0702 | -0.0407 | -0.0391 | -0.0350 | -0.0294 | -0.0215 | -0.0101 | -0.0047 | 0.0740 | 0.1% | 0.00% |
| f1_h0 | TO_SHORT | 457 798 | -0.0796 | -0.0414 | -0.0398 | -0.0349 | -0.0286 | -0.0203 | -0.0092 | -0.0040 | 0.0136 | 0.1% | 0.00% |
| f1_h30 | CLOSE | 813 583 | -0.0871 | -0.0204 | -0.0196 | -0.0171 | -0.0142 | -0.0104 | -0.0049 | -0.0023 | 0.0290 | 0.1% | 0.00% |
| f1_h30 | TO_LONG | 373 058 | -0.2013 | -0.0507 | -0.0423 | -0.0353 | -0.0293 | -0.0213 | -0.0099 | -0.0045 | 0.0665 | 0.1% | 0.00% |
| f1_h30 | TO_SHORT | 449 371 | -0.1335 | -0.0498 | -0.0424 | -0.0351 | -0.0285 | -0.0202 | -0.0091 | -0.0039 | 0.0136 | 0.1% | 0.00% |
| f2_h0 | CLOSE | 832 154 | -0.0335 | -0.0150 | -0.0139 | -0.0122 | -0.0100 | -0.0074 | -0.0035 | -0.0014 | 0.0365 | 0.1% | 0.00% |
| f2_h0 | TO_LONG | 387 969 | -0.0615 | -0.0297 | -0.0277 | -0.0246 | -0.0205 | -0.0150 | -0.0071 | -0.0030 | 0.0740 | 0.2% | 0.00% |
| f2_h0 | TO_SHORT | 449 467 | -0.0674 | -0.0304 | -0.0281 | -0.0246 | -0.0200 | -0.0144 | -0.0066 | -0.0026 | 0.0330 | 0.1% | 0.00% |
| f2.37_h30 | CLOSE | 791 166 | -0.0834 | -0.0135 | -0.0125 | -0.0109 | -0.0089 | -0.0065 | -0.0030 | -0.0012 | 0.0314 | 0.2% | 0.00% |
| f2.37_h30 | TO_LONG | 377 249 | -0.1771 | -0.0380 | -0.0293 | -0.0227 | -0.0183 | -0.0130 | -0.0060 | -0.0024 | 0.0689 | 0.2% | 0.00% |
| f2.37_h30 | TO_SHORT | 421 489 | -0.0984 | -0.0379 | -0.0293 | -0.0226 | -0.0181 | -0.0129 | -0.0057 | -0.0022 | 0.0136 | 0.2% | 0.00% |
| f4_h0 | CLOSE | 831 853 | -0.0291 | -0.0112 | -0.0097 | -0.0084 | -0.0069 | -0.0050 | -0.0022 | -7.886e-04 | 0.0365 | 0.3% | 0.01% |
| f4_h0 | TO_LONG | 400 510 | -0.0527 | -0.0213 | -0.0193 | -0.0170 | -0.0140 | -0.0101 | -0.0045 | -0.0017 | 0.0740 | 0.3% | 0.00% |
| f4_h0 | TO_SHORT | 437 227 | -0.0586 | -0.0232 | -0.0195 | -0.0170 | -0.0138 | -0.0098 | -0.0042 | -0.0014 | 0.0330 | 0.3% | 0.00% |
| f4_h120 | CLOSE | 536 646 | -0.0977 | -0.0146 | -0.0092 | -0.0064 | -0.0051 | -0.0036 | -0.0015 | -4.205e-04 | 0.0303 | 0.4% | 0.01% |
| f4_h120 | TO_LONG | 266 570 | -0.2104 | -0.0517 | -0.0323 | -0.0173 | -0.0117 | -0.0075 | -0.0029 | -7.716e-04 | 0.0678 | 0.4% | 0.00% |
| f4_h120 | TO_SHORT | 314 667 | -0.1350 | -0.0492 | -0.0296 | -0.0160 | -0.0111 | -0.0070 | -0.0027 | -7.872e-04 | 0.0173 | 0.4% | 0.00% |
| f5.64_h30 | CLOSE | 735 568 | -0.0834 | -0.0087 | -0.0075 | -0.0064 | -0.0052 | -0.0037 | -0.0015 | -4.457e-04 | 0.0314 | 0.4% | 0.01% |
| f5.64_h30 | TO_LONG | 350 326 | -0.1771 | -0.0302 | -0.0208 | -0.0143 | -0.0110 | -0.0076 | -0.0032 | -8.717e-04 | 0.0689 | 0.5% | 0.00% |
| f5.64_h30 | TO_SHORT | 394 476 | -0.0947 | -0.0293 | -0.0201 | -0.0138 | -0.0105 | -0.0072 | -0.0029 | -8.673e-04 | 0.0177 | 0.4% | 0.00% |
| f6.01_h120 | CLOSE | 385 183 | -0.0692 | -0.0139 | -0.0086 | -0.0043 | -0.0033 | -0.0022 | -8.330e-04 | -5.037e-05 | 0.0315 | 0.9% | 0.03% |
| f6.01_h120 | TO_LONG | 213 261 | -0.1423 | -0.0472 | -0.0282 | -0.0132 | -0.0081 | -0.0047 | -0.0015 | -1.550e-04 | 0.0690 | 0.8% | 0.02% |
| f6.01_h120 | TO_SHORT | 242 188 | -0.1350 | -0.0434 | -0.0256 | -0.0125 | -0.0077 | -0.0045 | -0.0015 | -1.909e-04 | 0.0274 | 0.7% | 0.01% |
| f8_h0 | CLOSE | 833 759 | -0.0260 | -0.0074 | -0.0067 | -0.0058 | -0.0047 | -0.0033 | -0.0014 | -3.259e-04 | 0.0365 | 0.6% | 0.01% |
| f8_h0 | TO_LONG | 399 596 | -0.0500 | -0.0148 | -0.0134 | -0.0116 | -0.0096 | -0.0068 | -0.0029 | -6.519e-04 | 0.0740 | 0.6% | 0.00% |
| f8_h0 | TO_SHORT | 437 215 | -0.0524 | -0.0148 | -0.0134 | -0.0115 | -0.0092 | -0.0064 | -0.0026 | -6.378e-04 | 0.0330 | 0.5% | 0.00% |
| f13.4_h30 | CLOSE | 595 806 | -0.0834 | -0.0075 | -0.0045 | -0.0035 | -0.0027 | -0.0018 | -6.297e-04 | 1.258e-04 | 0.0314 | 1.3% | 0.04% |
| f13.4_h30 | TO_LONG | 302 907 | -0.1765 | -0.0252 | -0.0155 | -0.0087 | -0.0061 | -0.0038 | -0.0012 | 2.438e-04 | 0.0689 | 1.3% | 0.02% |
| f13.4_h30 | TO_SHORT | 320 874 | -0.0912 | -0.0241 | -0.0148 | -0.0083 | -0.0058 | -0.0037 | -0.0012 | 1.981e-04 | 0.0177 | 1.2% | 0.02% |
| f16_h0 | CLOSE | 833 298 | -0.0245 | -0.0054 | -0.0046 | -0.0039 | -0.0031 | -0.0021 | -7.905e-04 | 5.777e-05 | 0.0365 | 1.1% | 0.03% |
| f16_h0 | TO_LONG | 409 989 | -0.0498 | -0.0108 | -0.0093 | -0.0078 | -0.0063 | -0.0044 | -0.0016 | 1.316e-04 | 0.0740 | 1.1% | 0.01% |
| f16_h0 | TO_SHORT | 426 859 | -0.0487 | -0.0108 | -0.0093 | -0.0078 | -0.0062 | -0.0042 | -0.0015 | 8.817e-05 | 0.0330 | 1.1% | 0.01% |
| f32_h0 | CLOSE | 697 513 | -0.0245 | -0.0040 | -0.0033 | -0.0026 | -0.0021 | -0.0014 | -3.927e-04 | 3.988e-04 | 0.0365 | 2.1% | 0.05% |
| f32_h0 | TO_LONG | 347 278 | -0.0498 | -0.0081 | -0.0065 | -0.0052 | -0.0042 | -0.0028 | -7.976e-04 | 7.853e-04 | 0.0740 | 2.0% | 0.03% |
| f32_h0 | TO_SHORT | 348 621 | -0.0487 | -0.0081 | -0.0065 | -0.0052 | -0.0041 | -0.0027 | -7.579e-04 | 8.231e-04 | 0.0330 | 2.2% | 0.04% |

### calibration

| Oracle | akcja | n | min | p1 | p5 | p25 | p50 | p75 | p95 | p99 | max | udział > 0 | udział = 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| funl_h0 | CLOSE | 702 102 | -0.0239 | -0.0025 | -0.0016 | -9.747e-04 | -6.982e-04 | -3.595e-04 | 3.278e-04 | 0.0011 | 0.0365 | 10.2% | 0.31% |
| funl_h0 | TO_LONG | 352 937 | -0.0498 | -0.0049 | -0.0032 | -0.0019 | -0.0014 | -7.196e-04 | 6.505e-04 | 0.0022 | 0.0740 | 10.2% | 0.15% |
| funl_h0 | TO_SHORT | 349 869 | -0.0411 | -0.0050 | -0.0032 | -0.0020 | -0.0014 | -7.170e-04 | 6.591e-04 | 0.0023 | 0.0330 | 10.3% | 0.16% |
| funl_h5 | CLOSE | 483 969 | -0.0241 | -0.0030 | -0.0018 | -9.704e-04 | -6.830e-04 | -3.447e-04 | 2.866e-04 | 9.904e-04 | 0.0341 | 9.9% | 0.35% |
| funl_h5 | TO_LONG | 260 214 | -0.1251 | -0.0093 | -0.0054 | -0.0026 | -0.0016 | -7.594e-04 | 5.552e-04 | 0.0020 | 0.0716 | 10.1% | 0.00% |
| funl_h5 | TO_SHORT | 256 457 | -0.0771 | -0.0093 | -0.0053 | -0.0026 | -0.0016 | -7.432e-04 | 5.751e-04 | 0.0020 | 0.0284 | 10.3% | 0.00% |
| funl_h12 | CLOSE | 328 568 | -0.0338 | -0.0045 | -0.0025 | -0.0011 | -7.503e-04 | -3.856e-04 | 2.357e-04 | 9.295e-04 | 0.0325 | 8.9% | 0.32% |
| funl_h12 | TO_LONG | 196 226 | -0.1416 | -0.0144 | -0.0079 | -0.0035 | -0.0019 | -8.862e-04 | 3.605e-04 | 0.0017 | 0.0700 | 8.1% | 0.06% |
| funl_h12 | TO_SHORT | 193 351 | -0.0776 | -0.0139 | -0.0077 | -0.0034 | -0.0019 | -8.599e-04 | 3.770e-04 | 0.0017 | 0.0153 | 8.4% | 0.05% |
| funl_h30 | CLOSE | 213 827 | -0.0587 | -0.0075 | -0.0042 | -0.0018 | -9.738e-04 | -5.173e-04 | 1.352e-04 | 8.373e-04 | 0.0314 | 6.8% | 0.25% |
| funl_h30 | TO_LONG | 144 299 | -0.1256 | -0.0224 | -0.0124 | -0.0053 | -0.0027 | -0.0012 | 4.844e-05 | 0.0013 | 0.0689 | 5.4% | 0.09% |
| funl_h30 | TO_SHORT | 144 985 | -0.0889 | -0.0227 | -0.0124 | -0.0050 | -0.0026 | -0.0012 | 6.279e-05 | 0.0013 | 0.0127 | 5.5% | 0.09% |
| funl_h60 | CLOSE | 166 087 | -0.0990 | -0.0110 | -0.0062 | -0.0027 | -0.0015 | -7.395e-04 | -8.217e-06 | 6.986e-04 | 0.0314 | 4.8% | 0.18% |
| funl_h60 | TO_LONG | 119 584 | -0.2003 | -0.0327 | -0.0184 | -0.0076 | -0.0038 | -0.0017 | -1.796e-04 | 9.479e-04 | 0.0713 | 3.5% | 0.07% |
| funl_h60 | TO_SHORT | 123 174 | -0.1178 | -0.0316 | -0.0178 | -0.0072 | -0.0036 | -0.0017 | -2.107e-04 | 8.934e-04 | 0.0128 | 3.5% | 0.06% |
| funl_h120 | CLOSE | 139 837 | -0.0692 | -0.0141 | -0.0088 | -0.0041 | -0.0023 | -0.0011 | -1.900e-04 | 5.125e-04 | 0.0315 | 3.0% | 0.10% |
| funl_h120 | TO_LONG | 104 763 | -0.1423 | -0.0467 | -0.0261 | -0.0110 | -0.0055 | -0.0024 | -4.874e-04 | 5.352e-04 | 0.0690 | 2.2% | 0.00% |
| funl_h120 | TO_SHORT | 110 170 | -0.1106 | -0.0422 | -0.0242 | -0.0103 | -0.0052 | -0.0024 | -5.153e-04 | 5.013e-04 | 0.0127 | 2.0% | 0.00% |
| funl_h240 | CLOSE | 128 647 | -0.0700 | -0.0208 | -0.0130 | -0.0064 | -0.0035 | -0.0018 | -4.477e-04 | 2.581e-04 | 0.0309 | 1.7% | 0.04% |
| funl_h240 | TO_LONG | 97 917 | -0.1958 | -0.0654 | -0.0380 | -0.0167 | -0.0087 | -0.0039 | -9.126e-04 | 8.740e-05 | 0.0684 | 1.2% | 0.00% |
| funl_h240 | TO_SHORT | 100 744 | -0.1569 | -0.0660 | -0.0370 | -0.0154 | -0.0078 | -0.0035 | -8.748e-04 | 7.925e-05 | 0.0128 | 1.1% | 0.00% |
| funl_h480 | CLOSE | 116 825 | -0.0507 | -0.0278 | -0.0182 | -0.0090 | -0.0052 | -0.0028 | -8.178e-04 | -1.244e-05 | 0.0292 | 1.0% | 0.02% |
| funl_h480 | TO_LONG | 94 453 | -0.2071 | -0.0849 | -0.0541 | -0.0254 | -0.0124 | -0.0057 | -0.0015 | -3.165e-04 | 0.0643 | 0.6% | 0.00% |
| funl_h480 | TO_SHORT | 94 907 | -0.1978 | -0.0798 | -0.0505 | -0.0234 | -0.0111 | -0.0049 | -0.0014 | -2.645e-04 | 0.0649 | 0.6% | 0.00% |
| f0.25_h0 | CLOSE | 686 248 | -0.0659 | -0.0446 | -0.0430 | -0.0379 | -0.0312 | -0.0227 | -0.0110 | -0.0053 | 0.0274 | 0.0% | 0.00% |
| f0.25_h0 | TO_LONG | 339 983 | -0.1022 | -0.0871 | -0.0842 | -0.0755 | -0.0623 | -0.0437 | -0.0200 | -0.0086 | 0.0649 | 0.0% | 0.00% |
| f0.25_h0 | TO_SHORT | 363 442 | -0.1269 | -0.0893 | -0.0869 | -0.0773 | -0.0629 | -0.0430 | -0.0159 | -0.0071 | 0.0101 | 0.0% | 0.00% |
| f0.5_h0 | CLOSE | 690 774 | -0.0457 | -0.0355 | -0.0293 | -0.0255 | -0.0212 | -0.0152 | -0.0074 | -0.0035 | 0.0282 | 0.0% | 0.00% |
| f0.5_h0 | TO_LONG | 332 747 | -0.0860 | -0.0715 | -0.0580 | -0.0516 | -0.0429 | -0.0299 | -0.0128 | -0.0061 | 0.0657 | 0.0% | 0.00% |
| f0.5_h0 | TO_SHORT | 379 537 | -0.0916 | -0.0693 | -0.0586 | -0.0515 | -0.0420 | -0.0287 | -0.0134 | -0.0061 | 0.0127 | 0.0% | 0.00% |
| f1_h0 | CLOSE | 699 992 | -0.0421 | -0.0215 | -0.0205 | -0.0181 | -0.0150 | -0.0110 | -0.0052 | -0.0024 | 0.0365 | 0.1% | 0.00% |
| f1_h0 | TO_LONG | 325 308 | -0.0708 | -0.0429 | -0.0410 | -0.0368 | -0.0311 | -0.0226 | -0.0107 | -0.0047 | 0.0740 | 0.1% | 0.00% |
| f1_h0 | TO_SHORT | 377 758 | -0.0799 | -0.0435 | -0.0416 | -0.0366 | -0.0301 | -0.0217 | -0.0100 | -0.0044 | 0.0127 | 0.1% | 0.00% |
| f1_h30 | CLOSE | 685 922 | -0.0871 | -0.0214 | -0.0205 | -0.0180 | -0.0149 | -0.0109 | -0.0051 | -0.0023 | 0.0290 | 0.1% | 0.00% |
| f1_h30 | TO_LONG | 317 588 | -0.2014 | -0.0522 | -0.0442 | -0.0371 | -0.0309 | -0.0225 | -0.0105 | -0.0046 | 0.0665 | 0.1% | 0.00% |
| f1_h30 | TO_SHORT | 371 297 | -0.1348 | -0.0519 | -0.0442 | -0.0368 | -0.0299 | -0.0215 | -0.0099 | -0.0044 | 0.0127 | 0.1% | 0.00% |
| f2_h0 | CLOSE | 697 163 | -0.0421 | -0.0149 | -0.0142 | -0.0125 | -0.0103 | -0.0075 | -0.0035 | -0.0014 | 0.0365 | 0.1% | 0.00% |
| f2_h0 | TO_LONG | 340 486 | -0.0622 | -0.0296 | -0.0282 | -0.0251 | -0.0207 | -0.0151 | -0.0070 | -0.0029 | 0.0740 | 0.1% | 0.00% |
| f2_h0 | TO_SHORT | 365 409 | -0.0682 | -0.0302 | -0.0286 | -0.0252 | -0.0207 | -0.0147 | -0.0065 | -0.0025 | 0.0330 | 0.1% | 0.00% |
| f2.37_h30 | CLOSE | 662 798 | -0.0834 | -0.0139 | -0.0129 | -0.0112 | -0.0093 | -0.0068 | -0.0031 | -0.0012 | 0.0314 | 0.2% | 0.00% |
| f2.37_h30 | TO_LONG | 321 954 | -0.1771 | -0.0388 | -0.0303 | -0.0235 | -0.0189 | -0.0136 | -0.0061 | -0.0024 | 0.0689 | 0.2% | 0.00% |
| f2.37_h30 | TO_SHORT | 351 311 | -0.1192 | -0.0391 | -0.0301 | -0.0234 | -0.0187 | -0.0132 | -0.0056 | -0.0021 | 0.0127 | 0.2% | 0.00% |
| f4_h0 | CLOSE | 699 433 | -0.0293 | -0.0106 | -0.0098 | -0.0086 | -0.0070 | -0.0051 | -0.0023 | -8.071e-04 | 0.0365 | 0.3% | 0.01% |
| f4_h0 | TO_LONG | 343 049 | -0.0564 | -0.0212 | -0.0196 | -0.0173 | -0.0143 | -0.0103 | -0.0047 | -0.0017 | 0.0740 | 0.3% | 0.00% |
| f4_h0 | TO_SHORT | 361 566 | -0.0590 | -0.0215 | -0.0198 | -0.0173 | -0.0141 | -0.0099 | -0.0042 | -0.0015 | 0.0330 | 0.3% | 0.00% |
| f4_h120 | CLOSE | 453 106 | -0.0977 | -0.0147 | -0.0094 | -0.0066 | -0.0052 | -0.0036 | -0.0015 | -4.358e-04 | 0.0303 | 0.4% | 0.01% |
| f4_h120 | TO_LONG | 225 204 | -0.2104 | -0.0544 | -0.0342 | -0.0179 | -0.0122 | -0.0079 | -0.0031 | -8.247e-04 | 0.0678 | 0.4% | 0.00% |
| f4_h120 | TO_SHORT | 261 417 | -0.1124 | -0.0472 | -0.0302 | -0.0166 | -0.0114 | -0.0072 | -0.0027 | -7.916e-04 | 0.0127 | 0.4% | 0.00% |
| f5.64_h30 | CLOSE | 616 476 | -0.0834 | -0.0091 | -0.0077 | -0.0066 | -0.0053 | -0.0037 | -0.0016 | -4.596e-04 | 0.0314 | 0.4% | 0.01% |
| f5.64_h30 | TO_LONG | 299 062 | -0.1771 | -0.0324 | -0.0215 | -0.0146 | -0.0113 | -0.0078 | -0.0033 | -9.179e-04 | 0.0689 | 0.5% | 0.00% |
| f5.64_h30 | TO_SHORT | 328 941 | -0.0933 | -0.0297 | -0.0207 | -0.0142 | -0.0108 | -0.0072 | -0.0029 | -8.505e-04 | 0.0127 | 0.4% | 0.00% |
| f6.01_h120 | CLOSE | 324 243 | -0.0692 | -0.0140 | -0.0087 | -0.0044 | -0.0034 | -0.0023 | -8.406e-04 | -5.465e-05 | 0.0315 | 0.9% | 0.02% |
| f6.01_h120 | TO_LONG | 179 683 | -0.1423 | -0.0492 | -0.0292 | -0.0136 | -0.0084 | -0.0049 | -0.0017 | -1.680e-04 | 0.0690 | 0.8% | 0.01% |
| f6.01_h120 | TO_SHORT | 202 775 | -0.1124 | -0.0431 | -0.0265 | -0.0130 | -0.0080 | -0.0046 | -0.0015 | -1.868e-04 | 0.0127 | 0.8% | 0.01% |
| f8_h0 | CLOSE | 700 018 | -0.0262 | -0.0076 | -0.0069 | -0.0060 | -0.0048 | -0.0034 | -0.0014 | -3.366e-04 | 0.0365 | 0.6% | 0.01% |
| f8_h0 | TO_LONG | 342 509 | -0.0505 | -0.0154 | -0.0138 | -0.0120 | -0.0099 | -0.0070 | -0.0029 | -6.606e-04 | 0.0740 | 0.6% | 0.00% |
| f8_h0 | TO_SHORT | 361 851 | -0.0528 | -0.0154 | -0.0139 | -0.0120 | -0.0096 | -0.0066 | -0.0027 | -6.507e-04 | 0.0330 | 0.5% | 0.00% |
| f13.4_h30 | CLOSE | 501 017 | -0.0834 | -0.0078 | -0.0047 | -0.0036 | -0.0028 | -0.0019 | -6.428e-04 | 1.281e-04 | 0.0314 | 1.3% | 0.03% |
| f13.4_h30 | TO_LONG | 255 768 | -0.1765 | -0.0262 | -0.0160 | -0.0090 | -0.0063 | -0.0040 | -0.0013 | 2.501e-04 | 0.0689 | 1.3% | 0.01% |
| f13.4_h30 | TO_SHORT | 268 401 | -0.0897 | -0.0246 | -0.0153 | -0.0086 | -0.0060 | -0.0038 | -0.0012 | 2.094e-04 | 0.0127 | 1.3% | 0.01% |
| f16_h0 | CLOSE | 700 897 | -0.0239 | -0.0055 | -0.0047 | -0.0040 | -0.0032 | -0.0022 | -8.041e-04 | 5.848e-05 | 0.0365 | 1.1% | 0.02% |
| f16_h0 | TO_LONG | 344 834 | -0.0498 | -0.0111 | -0.0095 | -0.0080 | -0.0065 | -0.0045 | -0.0016 | 1.391e-04 | 0.0740 | 1.1% | 0.00% |
| f16_h0 | TO_SHORT | 358 218 | -0.0482 | -0.0112 | -0.0095 | -0.0080 | -0.0064 | -0.0043 | -0.0015 | 9.175e-05 | 0.0330 | 1.1% | 0.00% |
| f32_h0 | CLOSE | 565 000 | -0.0239 | -0.0042 | -0.0034 | -0.0027 | -0.0021 | -0.0014 | -3.998e-04 | 4.179e-04 | 0.0365 | 2.1% | 0.05% |
| f32_h0 | TO_LONG | 282 922 | -0.0498 | -0.0084 | -0.0067 | -0.0054 | -0.0043 | -0.0028 | -8.172e-04 | 8.165e-04 | 0.0740 | 2.1% | 0.02% |
| f32_h0 | TO_SHORT | 280 401 | -0.0451 | -0.0084 | -0.0067 | -0.0054 | -0.0043 | -0.0028 | -7.668e-04 | 8.646e-04 | 0.0330 | 2.2% | 0.02% |

## 6. Przykładowe rzeczywiste wiersze

Pełny eksport: `reports/tables/oracle_action_targets/example_rows.csv` (FLAT, LONG, SHORT, wejście, wyjście, odwrócenie, ograniczenia). `%` = 100·expm1(target): o ile procent końcowy kapitał po akcji różni się od końcowego kapitału po KEEP (obie dalej optymalnie).

| Oracle | przypadek | t | stan | akcja ref. | KEEP | CLOSE | TO_LONG | TO_SHORT |
|---|---|---|---|---|---|---|---|---|
| funl_h0 | FLAT, czekanie (ref KEEP) | 6730 | FLAT | KEEP | +0.00e+00 (+0.000%) | not_applicable | -1.95e-04 (-0.020%) | -5.04e-04 (-0.050%) |
| funl_h0 | FLAT, wejście SHORT (ref TO_SHORT) | 3753 | FLAT | TO_SHORT | +0.00e+00 (+0.000%) | not_applicable | -7.12e-04 (-0.071%) | +1.13e-05 (+0.001%) |
| funl_h0 | LONG, utrzymanie (ref KEEP) | 1442 | LONG od t=1442, q=0.1237, hold jeszcze 0 min | KEEP | +0.00e+00 (+0.000%) | -7.15e-04 (-0.071%) | not_applicable | -1.43e-03 (-0.143%) |
| funl_h0 | LONG, odwrócenie (ref TO_SHORT) | 1458 | LONG od t=1442, q=0.1237, hold jeszcze 0 min | TO_SHORT | +0.00e+00 (+0.000%) | +1.78e-04 (+0.018%) | not_applicable | +3.57e-04 (+0.036%) |
| funl_h0 | SHORT, utrzymanie (ref KEEP) | 1440 | SHORT od t=1437, q=0.1236, hold jeszcze 0 min | KEEP | +0.00e+00 (+0.000%) | -1.21e-04 (-0.012%) | -2.38e-04 (-0.024%) | not_applicable |
| funl_h0 | SHORT, odwrócenie (ref TO_LONG) | 1441 | SHORT od t=1437, q=0.1236, hold jeszcze 0 min | TO_LONG | +0.00e+00 (+0.000%) | +1.32e-04 (+0.013%) | +2.64e-04 (+0.026%) | not_applicable |
| funl_h0 | brak wykonalnego filla na t+1 | 1451 | LONG od t=1442, q=0.1237, hold jeszcze 0 min | KEEP | +0.00e+00 (+0.000%) | fill_not_executable | not_applicable | fill_not_executable |
| funl_h0 | granica okresu | 850391 | FLAT | KEEP | boundary_no_decision | boundary_no_decision | boundary_no_decision | boundary_no_decision |
| f1_h30 | FLAT, czekanie (ref KEEP) | 18913 | FLAT | KEEP | +0.00e+00 (+0.000%) | not_applicable | -1.74e-02 (-1.723%) | -2.79e-03 (-0.279%) |
| f1_h30 | FLAT, wejście LONG (ref TO_LONG) | 18962 | FLAT | TO_LONG | +0.00e+00 (+0.000%) | not_applicable | +2.55e-03 (+0.256%) | -3.52e-02 (-3.455%) |
| f1_h30 | FLAT, wejście SHORT (ref TO_SHORT) | 215241 | FLAT | TO_SHORT | +0.00e+00 (+0.000%) | not_applicable | -2.31e-02 (-2.286%) | +9.57e-11 (+0.000%) |
| f1_h30 | LONG, utrzymanie (ref KEEP) | 1440 | LONG od t=768, q=0.1195, hold jeszcze 0 min | KEEP | +0.00e+00 (+0.000%) | -1.97e-02 (-1.949%) | not_applicable | -4.30e-02 (-4.206%) |
| f1_h30 | LONG, wyjście (ref CLOSE) | 18912 | LONG od t=18761, q=0.2293, hold jeszcze 0 min | CLOSE | +0.00e+00 (+0.000%) | +5.02e-05 (+0.005%) | not_applicable | -4.06e-04 (-0.041%) |
| f1_h30 | LONG, odwrócenie (ref TO_SHORT) | 3092 | LONG od t=768, q=0.1195, hold jeszcze 0 min | TO_SHORT | +0.00e+00 (+0.000%) | +4.80e-04 (+0.048%) | not_applicable | +9.43e-04 (+0.094%) |
| f1_h30 | SHORT, utrzymanie (ref KEEP) | 3122 | SHORT od t=3093, q=0.1194, hold jeszcze 0 min | KEEP | +0.00e+00 (+0.000%) | -1.57e-02 (-1.559%) | -3.16e-02 (-3.110%) | not_applicable |
| f1_h30 | SHORT, odwrócenie (ref TO_LONG) | 4132 | SHORT od t=3093, q=0.1194, hold jeszcze 0 min | TO_LONG | +0.00e+00 (+0.000%) | +2.22e-04 (+0.022%) | +4.57e-04 (+0.046%) | not_applicable |
| f1_h30 | pozycja w min_hold (CLOSE nielegalne) | 3093 | SHORT od t=3093, q=0.1194, hold jeszcze 29 min | KEEP | +0.00e+00 (+0.000%) | min_hold | min_hold | not_applicable |
| f1_h30 | budżet wyczerpany | 850140 | FLAT | KEEP | +0.00e+00 (+0.000%) | not_applicable | budget_exhausted | budget_exhausted |
| f1_h30 | brak wykonalnego filla na t+1 | 1451 | LONG od t=768, q=0.1195, hold jeszcze 0 min | KEEP | +0.00e+00 (+0.000%) | fill_not_executable | not_applicable | fill_not_executable |
| f1_h30 | granica okresu | 850391 | FLAT | KEEP | boundary_no_decision | boundary_no_decision | boundary_no_decision | boundary_no_decision |

Czytanie: np. dla LONG w trakcie trzymania KEEP = 0 (akcja referencyjna, jej Q = G*), CLOSE < 0 o tyle, ile końcowego wyniku traci wcześniejsze zamknięcie przy optymalnej dalszej grze; `min_hold` oznacza, że zamknięcie jest jeszcze nielegalne (brak wartości, nie zero).

## 7. Weryfikacja

- Testy: `tests/test_oracle_targets.py` 11/11 (forced actions vs the exhaustive reference, batch search vs oracle_budget.action_values, KEEP = 0 / signs / maximum = G*, h_min / budget / CLOSE vs KEEP / flip fees, gaps never zero, threads / chunks / resume, calibration cutoff, keys and huge amounts, reference reconstruction); full `pytest` 147 passed (2026-11-05, after the run).
- Zgodność z dotychczasowym API (oracle_budget.action_values) na zapisanych stanach audytu rodziny: 153 wierszy w 51 sytuacjach (funl_h0, funl_h120, funl_h480, f0.25_h0, f1_h30); jednostka: `log_Q = log(Q/E0)`, te same stany (gotówka, q, wejście, budżet); maks. |Q_batch/Q_API − 1| = 0.0e+00 (wyszukiwanie bez certyfikowanego ogona).
- Próbka replayów: 29 wylosowanych akcji bez weryfikacji (przeszukiwanie ze ścieżką też się przepełnia; w tabeli status ERROR): full/f32_h0 t=8 KEEP, full/f32_h0 t=23210 KEEP, full/f32_h0 t=252 KEEP, full/f32_h0 t=9 CLOSE, full/f32_h0 t=9 TO_LONG, full/f32_h0 t=2 TO_LONG, full/f32_h0 t=248417 KEEP, full/f32_h0 t=85773 CLOSE, full/f32_h0 t=18978 CLOSE, full/f32_h0 t=89253 CLOSE, full/f32_h0 t=93546 CLOSE, full/f32_h0 t=253657 CLOSE, full/f32_h0 t=92505 CLOSE, full/f32_h0 t=34446 CLOSE, full/f32_h0 t=8 TO_SHORT, full/f32_h0 t=252 TO_LONG, full/f32_h0 t=125142 KEEP, calibration/f32_h0 t=8 KEEP, calibration/f32_h0 t=3284 KEEP, calibration/f32_h0 t=252 KEEP, calibration/f32_h0 t=9 CLOSE, calibration/f32_h0 t=9 TO_LONG, calibration/f32_h0 t=2 TO_LONG, calibration/f32_h0 t=237390 KEEP, calibration/f32_h0 t=124247 TO_LONG, calibration/f32_h0 t=222641 TO_SHORT, calibration/f32_h0 t=105651 CLOSE, calibration/f32_h0 t=8 TO_SHORT, calibration/f32_h0 t=252 TO_LONG.
- Replay deterministycznej próbki wymuszonych akcji (wejście, wyjście, odwrócenie, utrzymanie, czekanie, najbardziej ujemny i najmniejszy niezerowy target, losowe): 1032 ścieżek (prefiks referencji + akcja + optymalna kontynuacja z wyszukiwania) przez wspólny replay; niezgodności: 0; maks. |replay/Q − 1| = 4.7e-13; maks. |log Q_tabela − log Q_dokładne| = 1.0e-10 (certyfikowany ogon).
- Akcja referencyjna: 171 kontroli Q(akcja ref.) = G* z wyszukiwania; maks. |log różnicy| = 0.0e+00.
- Kontrole wszystkich zapisanych wierszy (full): schemat, unikalność i kompletność klucza wobec kalendarza, maski, stosowalność akcji, wiersze graniczne, KEEP = 0, skończoność, max Q = G* i akcja referencyjna w maksimum, stan, czasy, cutoff okresu: wszystkie OK; suma naruszeń 0 (partycje zapisane; brakujące partycje są osobno w §1 i §8a).
- Kontrole wszystkich zapisanych wierszy (calibration): schemat, unikalność i kompletność klucza wobec kalendarza, maski, stosowalność akcji, wiersze graniczne, KEEP = 0, skończoność, max Q = G* i akcja referencyjna w maksimum, stan, czasy, cutoff okresu: wszystkie OK; suma naruszeń 0 (partycje zapisane; brakujące partycje są osobno w §1 i §8a).

## 8. Zasoby, wydajność, wznowienie

- Czas łącznie 15.8 h (relaksacja wsteczna 1.8 h, wyszukiwanie 13.3 h; 50 112 149 zapytań), szczyt RAM procesu 10.9 GB, tabele 2.19 GB (Parquet zstd, poza gitem); suma czasów partycji, przebiegi częściowo równoległe (10 + 6 + 4 wątki) — przebiegi i limity w §8a.
- Algorytm (kontrakt §4): relaksacja bez zaokrąglenia lota (wsteczny DP warstwowy po budżecie, drzewa Li Chao, wavefront po warstwach, pasmo warstw wokół referencji) daje górne granice; dokładne Q każdego zapytania liczy przycinane przeszukiwanie w przód w arytmetyce solvera (dominacja płaskich stanów per warstwa, dominacja liniowa pozycji, przeskok bloków po maksimach blokowych). Wartości identyczne z solverem dla dowolnej liczby wątków i porcji (testy).
- Postęp i wznowienie: zapytania w porcjach z atomowymi checkpointami (`_ckpt/<oracle>/chunk_*.npy`, hash zbioru zapytań); gotowe partycje są czytane z dysku; log `data/results/oracle_targets/v1/logs/`.

## 8a. Luki obliczeń i przebieg

- **BLOCKED** full/f64_h0: brak dokładnej referencji (powód niżej)
- **BLOCKED** full/f97.4_h0: brak dokładnej referencji (powód niżej)
- **BLOCKED** calibration/f64_h0: brak dokładnej referencji (powód niżej)
- **BLOCKED** calibration/f97.4_h0: brak dokładnej referencji (powód niżej)
- Powód BLOCKED (f64_h0, f97.4_h0 (both periods)): exact reference search from the period start overflows (run_path cap 8192; retry ran at 4096); the designed retry at 32768 was skipped by user decision 2026-11-05 15:00 given f32 evidence (most early queries overflow at any cap)

Zapytania bez wyniku (`ERROR` = przepełnienie przeszukiwania; Q i target = null, nigdy 0) — wiersze decyzji z lukami według czasu od początku okresu (udział wśród minut danego przedziału):

| okres | Oracle | zapytania ERROR | wiersze z luką | zakres decision_idx | udział wierszy z luką w dniach 0–90 / 90–180 / 180–365 / 365+ |
|---|---|---|---|---|---|
| full | f16_h0 | 426 | 424 | 216 509–442 513 | 0.0% / 0.0% / 0.1% / 0.0% |
| full | f32_h0 | 276 700 | 140 421 | 2–637 847 | 98.1% / 9.3% / 0.4% / 0.1% |
| calibration | f16_h0 | 375 | 366 | 215 058–414 454 | 0.0% / 0.1% / 0.1% / 0.0% |
| calibration | f32_h0 | 275 913 | 139 647 | 2–463 851 | 98.1% / 9.4% / 0.2% / 0.0% |

Limity przeszukiwania (`search.max_live_positions` / ponowna próba) per wywołanie przebiegu (`data/results/oracle_targets/v1/run_notes.json`). Limit decyduje tylko o tym, czy zapytanie kończy się `EXACT`, czy `ERROR`; wartość `EXACT` od limitu nie zależy.

- `logs/run_full_calibration_part1.log` (kod `10c64ecef0ce8b19`, limity [4096, 32768]): full: f0..f13.4_h30 (21); f16_h0 main pass; stopped 2026-11-05 09:2x: retry of 426 f16 overflows at 32768 ran 7 h without finishing (no checkpoint/progress in the retry)
- `logs/run_full_calibration.log (part2 copy)` (kod `10c64ecef0ce8b19`, limity [4096, 4096]): full: f16_h0 (426 queries ERROR); stopped 11:5x: f32_h0 first chunk >2 h (most early queries overflow at ~8 thread-s each)
- `logs/run_verify_migration.log` (kod `a66f781559cda44d`, limity [4096, 4096]): full+calibration: f0_h0, funl_h480, f0.25_h0 (recomputed; full ones bit-equal to the old hash, see full/*/migration.json)
- `logs/run_calibration_stored.log` (kod `a66f781559cda44d`, limity [4096, 4096]): calibration: 22 oracles with stored references
- `logs/run_f32.log` (kod `a66f781559cda44d`, limity [256, 256]): full+calibration: f32_h0; completed f32 queries in a 472-query sample all had max_live 1, overflowed ones hit any cap; f16: only 9 queries had 256 < max_live < overflow; stopped 14:37 after 15 min in the first chunk (cap 256 still slow); log logs/run_f32_cap256_stopped.log
- `logs/run_f32.log` (kod `a66f781559cda44d`, limity [32, 32]): full: f32_h0 (process stopped 16:30 when it moved on to calibration/f32_h0, computed by the separate run); overflow cost scales with the cap; completed f32 queries in the sample had max_live 1
- `logs/run_f32_calibration.log` (kod `a66f781559cda44d`, limity [32, 32]): calibration: f32_h0
- `logs/run_f16_calibration.log` (kod `a66f781559cda44d`, limity [4096, 4096]): calibration: f16_h0 (separate process so the heaviest stored-reference partition does not end the run; the main calibration run skips it if finished)
- full: 19 partycji przeniesionych z kodu `10c64ecef0ce8b19` (zmiana: oracle_action_targets.load_reference: trades read from pr.ref_dir instead of oracle_family.load_trades(pr.per) (calibration reference dir fix)); weryfikacja przez ponowne policzenie f0_h0, funl_h480, f0.25_h0 nowym kodem — tabele, zapytania i replaye identyczne.

## 9. Ograniczenia

- Stan pochodzi z hipotetycznych transakcji nauczyciela (`state_source = oracle_reference`), nie jest cechą rynkową; sposób użycia stanu przez model — osobne uzgodnienie.
- Tabela pełnego okresu ma `label_end_time = T` i nie może być cięta na trening/walidację; okres kalibracji ma własną optymalizację do swojego końca. Kolejne foldy wymagają własnych okresów (implementacja przyjmuje granice okresu z configu rodziny).
- Wartość `EXACT` z certyfikowanym ogonem jest dolną granicą przedziału o szerokości ≤ tolerancji (zapis per partycja: `max_interval_width_log`); różnica targetu względem dokładnego Q ≤ tej szerokości.
- Bez płynności i market impact (kontrakt wykonania etapu 4); 88 płaskich świec bez zmian.
- Nie wykonano: Studentów, BASE, generatorów cech, feature-fit, ESN, RL, strojenia reguł wykonania, łączenia targetów z cechami.

