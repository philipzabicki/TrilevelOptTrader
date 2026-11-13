# Studenci per Oracle — kalibracja epok, refit na developmencie, ocena holdoutu (2026-11-13)

Protokół `student_family_refit_v1`, instrukcja `TRILEVELOPTTRADER_STUDENTS_PER_ORACLE_REFIT_HOLDOUT_20261112.md` (v1),
kontrakt [docs/student_family_refit_contract.md](../docs/student_family_refit_contract.md), plan kosztów
[students_per_oracle_refit_plan_20261112.md](students_per_oracle_refit_plan_20261112.md). Tabela maszynowa:
[students_per_oracle_refit_holdout_20261112.json](students_per_oracle_refit_holdout_20261112.json) /
[.csv](students_per_oracle_refit_holdout_20261112.csv). Wyniki: `data/results/students/family_refit/refit_20261112/`.

## Status

**COMPLETE** — 24 / 24 właściwe Oracle'e (kalibracja → refit → zamrożenie → holdout) + kontrola `f0_h0`
(CONST_FLAT); `frozen_manifest.json` (sha256 `dbd154432bfe75b763cf38660a10826e081a734b1436cfcb4555d698565acc62`)
zapisany raz po fazie A, przed odczytem holdoutu; `holdout_table.json` `complete = true`. Bez przerwanych, pominiętych
ani zastąpionych zerem wyników.

- Kod: commit `45e4351b51fae18b90288592990dee6d8deaa07d` (przed pierwszym fitem, drzewo czyste przez cały run);
  config sha256 `26dc60ea1f0e7e44e53739b86c4a13ca3f46be4c57cb35f0d334e55c1619266d`.
- Student: GRU W16, szerokość 456, 2 warstwy, AdamW 3e-4, batch 256, bf16, `device_fused`, seed 37, waga 1, CE 3 klasy,
  `forward(x)`; własny BASE+ każdego Oracle'a z kampanii `d511f4fafd7e`.
- Sprzęt / wersje: NVIDIA GeForce RTX 4060 Laptop GPU (sterownik 621.14), torch 2.14.1+cu130, Python 3.14.5
  (`.venv-nn`), referencje CPU 16 wątków (Numba), referencje nigdy równolegle z treningiem GPU.
- Testy: `tests/test_student_family_refit.py` + `test_student_expanding.py` + `test_student_market_only.py` —
  **91 passed, 2 skipped** (przed runem i ponownie po nim, 2026-11-13).

## Czasy rzeczywiste

| Etap | Czas |
|---|---:|
| Faza A (start 2026-11-12 22:12 UTC → 2026-11-13 10:44 UTC) | 12 h 32 min (45 128 s) |
| — referencje CPU (fold train / valid, development) | 9,08 h (f97.4_h0 3,86 h, f64_h0 2,10 h, f32_h0 1,05 h) |
| — wspólna kalibracja GPU (23 Oracle'i liczone, f4_h120 z etapu 1) | 3,18 h |
| — refity GPU na całym developmencie | 0,27 h |
| Faza B (holdout: 1 nowa referencja f97.4 97,6 s, 25 predykcji / J / PnL) | 3 min 13 s |

Kosztorys planu: GPU 2,46–10,36 h (faktycznie 3,45 h), referencje ≈ 9,5 h (faktycznie 9,08 h). Wspólna epoka 9 foldów
≈ 95–110 s na GPU. Referencje holdoutu: 24 z cache (`v2/107aab04d0db/B/teacher`, `market_only/8edf60dd31d5/references`,
sprawdzone kluczem, statusem, K, h_eff i replayem), 1 policzona (f97.4_h0, K 9155).

## f4_h120 — dwie statystyki (różne znaczenia)

- **0,7738386** — średnie J 9 foldów przy **wspólnej** epoce 1 (reguła tego protokołu; krzywe etapu 1 użyte ponownie
  po pełnym sprawdzeniu zgodności). To ono wyznacza liczbę epok refitu (1).
- **0,7724665** — wynik porównania architektur (etapy 1–4): średnia **osobno najlepszych** epok każdego foldu; nie
  jest osiągalna jedną liczbą epok i nie była kryterium refitu.

Dla pozostałych Oracle'i tabela maszynowa zawiera obie wartości (`calibration_mean_J_selected`,
`calibration_mean_of_per_fold_best_J`).

## Najważniejsze wyniki

1. **Imitacja (J) na holdoucie jest zbliżona do kalibracji**: |J_holdout − J_kalibracji| ≤ 0,04 dla wszystkich 24
   (f4_h120 0,7755 vs 0,7738). Najniższe J mają Oracle'e z dużą liczbą zmian pozycji (funl_h0 0,489, f97.4_h0 0,509,
   f64_h0 0,558, funl_h5 0,578) — tam F1_TOL5 0,39–0,56 przy recall 0,75–0,94. Dla Oracle'i rzadkich
   (f0.25…f8, h ≥ 120) F1_TOL5 ≤ 0,08: Student zmienia pozycję 6–26× częściej niż referencja, precision 0,3–4,5 %.
2. **PnL: wszystkie 24 Studenci tracą** na holdoucie przy wykonaniu mtm_v2 (start 10 000 USDC). Najmniejsza strata:
   f0.25_h0 −2 854 USDC (equity 7 146), f0.5_h0 −6 261, f2_h0 −7 071, f1_h0 −7 311; 18 / 24 kończy z equity < 1 000
   USDC, 14 / 24 < 100 USDC. Przyczyna mechaniczna: nadmiar zmian pozycji — obrót 4,5 mln – 23 mln USDC, opłaty
   (mediana 9 455 USDC) ≈ cały kapitał; funding pomijalny.
3. **J wykonane ≠ J surowe** tylko tam, gdzie kapitał spadł do ~1 USDC i wykonawca odrzucał zlecenia (odrzucone
   wiersze 3 900–41 700: funl_h0/h5/h12/h30/h60, f32/f64/f97.4); w pozostałych J wykonane = J surowe.
4. Referencje Oracle'i (to samo księgowanie / replay) mają ogromne dodatnie PnL (np. f4_h120 +2,40 mln USDC przy 376
   otwarciach) — to potencjał z wiedzą o przyszłości, nie osiągalny cel.
5. Diagnostyczne J na zakresie treningu (nie kryterium) bywa dużo niższe od walidacyjnego/holdoutu przy rzadkich
   Oracle'ach (f0.25_h0 0,41, funl_h480 0,28, f16_h0 0,05 vs ~0,72–0,80) — zapamiętywanie developmentu bez
   przeniesienia.
6. Kontrola `f0_h0`: referencja stała FLAT (TRIVIAL_FLAT, K 0), predykcja stała FLAT → J 0 (F1 = 1 z konwencji braku
   zdarzeń), PnL 0. To sprawdzenie ścieżki, nie wynik Studenta.

## Ograniczenia interpretacji

- Zamrożone zestawy cech wybrano wcześniej na developmencie obejmującym bloki walidacyjne foldów; kalibracja epok
  nie jest więc w pełni czysta względem wyboru cech.
- Okres holdoutu 2026-08-01 … 2026-11-03 był już oglądany w poprzednich etapach — to **ocena zamrożonych modeli na
  oglądanym okresie, nie ślepy ani niezależny test**.
- J to miara imitacji / kalibracji; PnL to wynik ekonomiczny wykonania tych samych predykcji. Żaden wynik holdoutu
  nie zmienił modeli, epok, parametrów ani zakresu; po raporcie bez dalszego strojenia (zgodnie z instrukcją — stop).
- Wybór architektury (GRU W16 L) pochodzi z porównania przy targecie pozycji; nie dowodzi, że target ani wykonanie
  surowej strony bez progu / histerezy są właściwe.

## Tabele

| Oracle | rola | cechy | parametry | epoki | kal. śr. J (wybrana epoka) | J trening (diagn.) | J holdout | J wykonane | L_pos | F1_TOL5 | prec. | recall | zdarz. ref / pred | matched / missed / extra |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f0_h0 | CONST_FLAT | — | — | — | — | — | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 1.000 | 1.000 | 0 / 0 | 0 / 0 / 0 |
| f4_h120 | ORACLE | 57 | 2031179 | 1 | 0.7738 | 0.7287 | 0.7755 | 0.7755 | 0.5682 | 0.0172 | 0.009 | 0.101 | 436 / 4667 | 44 / 392 / 4623 |
| f0.25_h0 | ORACLE | 44 | 2013395 | 2 | 0.7712 | 0.4064 | 0.7967 | 0.7967 | 0.6049 | 0.0115 | 0.006 | 0.080 | 25 / 324 | 2 / 23 / 322 |
| funl_h0 | ORACLE | 80 | 2062643 | 3 | 0.4711 | 0.4267 | 0.4889 | 0.5863 | 0.5387 | 0.5610 | 0.400 | 0.936 | 10794 / 25240 | 10108 / 686 / 15132 |
| funl_h12 | ORACLE | 71 | 2050331 | 2 | 0.6308 | 0.6178 | 0.6331 | 0.6867 | 0.5320 | 0.2657 | 0.175 | 0.556 | 6409 / 20427 | 3565 / 2844 / 16862 |
| funl_h120 | ORACLE | 36 | 2002451 | 2 | 0.7621 | 0.7413 | 0.7587 | 0.7587 | 0.5463 | 0.0289 | 0.016 | 0.132 | 1096 / 8943 | 145 / 951 / 8798 |
| funl_h240 | ORACLE | 16 | 1975091 | 1 | 0.7840 | 0.7763 | 0.7818 | 0.7818 | 0.5764 | 0.0127 | 0.007 | 0.126 | 570 / 10759 | 72 / 498 / 10687 |
| funl_h30 | ORACLE | 86 | 2070851 | 1 | 0.6990 | 0.6921 | 0.7047 | 0.7350 | 0.5283 | 0.1190 | 0.072 | 0.347 | 3553 / 17155 | 1232 / 2321 / 15923 |
| funl_h480 | ORACLE | 71 | 2050331 | 3 | 0.7966 | 0.2800 | 0.7997 | 0.7997 | 0.6117 | 0.0122 | 0.007 | 0.071 | 296 / 3133 | 21 / 275 / 3112 |
| funl_h5 | ORACLE | 23 | 1984667 | 5 | 0.5652 | 0.5378 | 0.5778 | 0.6619 | 0.5439 | 0.3883 | 0.263 | 0.745 | 9164 / 26013 | 6830 / 2334 / 19183 |
| funl_h60 | ORACLE | 17 | 1976459 | 4 | 0.7342 | 0.7234 | 0.7379 | 0.7410 | 0.5335 | 0.0578 | 0.034 | 0.194 | 2051 / 11730 | 398 / 1653 / 11332 |
| f0.5_h0 | ORACLE | 43 | 2012027 | 1 | 0.7758 | 0.5145 | 0.7364 | 0.7364 | 0.4827 | 0.0098 | 0.005 | 0.102 | 49 / 972 | 5 / 44 / 967 |
| f1_h0 | ORACLE | 43 | 2012027 | 2 | 0.7753 | 0.4345 | 0.7361 | 0.7361 | 0.4820 | 0.0098 | 0.005 | 0.091 | 99 / 1746 | 9 / 90 / 1737 |
| f1_h30 | ORACLE | 44 | 2013395 | 10 | 0.7706 | 0.0477 | 0.7634 | 0.7634 | 0.5328 | 0.0060 | 0.003 | 0.081 | 99 / 2589 | 8 / 91 / 2581 |
| f2_h0 | ORACLE | 44 | 2013395 | 1 | 0.7740 | 0.5142 | 0.7387 | 0.7387 | 0.4967 | 0.0192 | 0.011 | 0.074 | 190 / 1265 | 14 / 176 / 1251 |
| f2.37_h30 | ORACLE | 48 | 2018867 | 2 | 0.7787 | 0.4452 | 0.7701 | 0.7701 | 0.5761 | 0.0359 | 0.020 | 0.177 | 232 / 2051 | 41 / 191 / 2010 |
| f4_h0 | ORACLE | 47 | 2017499 | 2 | 0.7684 | 0.3965 | 0.7558 | 0.7558 | 0.5718 | 0.0601 | 0.035 | 0.224 | 380 / 2447 | 85 / 295 / 2362 |
| f5.64_h30 | ORACLE | 76 | 2057171 | 1 | 0.7696 | 0.6119 | 0.7365 | 0.7365 | 0.5106 | 0.0376 | 0.021 | 0.175 | 561 / 4653 | 98 / 463 / 4555 |
| f6.01_h120 | ORACLE | 48 | 2018867 | 1 | 0.7734 | 0.7366 | 0.7769 | 0.7769 | 0.5786 | 0.0248 | 0.014 | 0.117 | 695 / 5849 | 81 / 614 / 5768 |
| f8_h0 | ORACLE | 43 | 2012027 | 1 | 0.7490 | 0.6003 | 0.7559 | 0.7559 | 0.5913 | 0.0796 | 0.045 | 0.332 | 758 / 5577 | 252 / 506 / 5325 |
| f13.4_h30 | ORACLE | 46 | 2016131 | 1 | 0.7373 | 0.7096 | 0.7443 | 0.7443 | 0.5665 | 0.0779 | 0.046 | 0.251 | 1423 / 7744 | 357 / 1066 / 7387 |
| f16_h0 | ORACLE | 80 | 2062643 | 2 | 0.7117 | 0.4303 | 0.7165 | 0.7165 | 0.6017 | 0.1688 | 0.105 | 0.427 | 1510 / 6132 | 645 / 865 / 5487 |
| f32_h0 | ORACLE | 70 | 2048963 | 2 | 0.6508 | 0.5661 | 0.6444 | 0.6502 | 0.5591 | 0.2704 | 0.170 | 0.658 | 3017 / 11665 | 1985 / 1032 / 9680 |
| f64_h0 | ORACLE | 81 | 2064011 | 2 | 0.5776 | 0.5159 | 0.5581 | 0.6004 | 0.5449 | 0.4288 | 0.290 | 0.819 | 6026 / 16999 | 4936 / 1090 / 12063 |
| f97.4_h0 | ORACLE | 87 | 2072219 | 3 | 0.5286 | 0.4350 | 0.5094 | 0.5872 | 0.5560 | 0.5373 | 0.389 | 0.868 | 9172 / 20475 | 7965 / 1207 / 12510 |

| Oracle | PnL USDC | equity końc. | MDD | opłaty | funding | obrót USDC | otw. / zamk. / odwr. | poz. na końcu | odrzucone wiersze | ref K / status | ref PnL USDC | ref MDD | ref opłaty | ref otw. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f0_h0 | 0.00 | 10,000.00 | 0.00 % | 0.00 | 0.00 | 0 | 0 / 0 / 0 | 0 | 0 | 0 / TRIVIAL_FLAT | 0 | 0.00 % | 0 | 0 |
| f4_h120 | -9,883.23 | 116.77 | -98.84 % | 9,086.35 | -3.25 | 20,191,884 | 4663 / 4662 / 4658 | 1 | 76 | 376 / EXACT | 2,399,469 | -1.54 % | 147,338 | 376 |
| f0.25_h0 | -2,854.08 | 7,145.92 | -37.34 % | 2,040.11 | 122.28 | 4,533,573 | 274 / 273 / 223 | -1 | 6 | 23 / EXACT | 35,254 | -3.39 % | 480 | 23 |
| funl_h0 | -9,999.23 | 0.77 | -99.99 % | 10,262.27 | 1.33 | 22,805,034 | 11430 / 11429 / 11428 | 1 | 41722 | unl. / EXACT | 332,353,297,425 | -0.17 % | 193,290,626,755 | 10786 |
| funl_h12 | -9,999.24 | 0.76 | -99.99 % | 10,358.34 | 2.46 | 23,018,540 | 11148 / 11147 / 11147 | 1 | 34486 | unl. / EXACT | 9,147,921,968 | -0.82 % | 3,352,304,155 | 5311 |
| funl_h120 | -9,996.59 | 3.41 | -99.97 % | 9,928.25 | -2.73 | 22,062,787 | 8934 / 8933 / 8924 | -1 | 163 | unl. / EXACT | 6,858,991 | -1.54 % | 795,858 | 831 |
| funl_h240 | -9,998.99 | 1.01 | -99.99 % | 9,793.58 | -2.44 | 21,763,519 | 10759 / 10758 / 10758 | -1 | 173 | unl. / EXACT | 1,412,631 | -1.69 % | 112,314 | 431 |
| funl_h30 | -9,999.24 | 0.76 | -99.99 % | 10,155.08 | -0.91 | 22,566,835 | 11222 / 11221 / 11221 | 1 | 23362 | unl. / EXACT | 505,756,205 | -1.38 % | 122,785,558 | 2784 |
| funl_h480 | -9,155.72 | 844.28 | -91.83 % | 9,004.08 | 13.29 | 20,009,061 | 2737 / 2736 / 2340 | -1 | 42 | unl. / EXACT | 411,053 | -1.86 % | 22,574 | 225 |
| funl_h5 | -9,999.24 | 0.76 | -99.99 % | 10,301.02 | 1.47 | 22,891,165 | 11425 / 11424 / 11424 | 1 | 37257 | unl. / EXACT | 90,730,029,388 | -0.41 % | 43,293,120,027 | 8197 |
| funl_h60 | -9,999.23 | 0.77 | -99.99 % | 9,998.41 | -0.07 | 22,218,690 | 11133 / 11132 / 11129 | 1 | 3943 | unl. / EXACT | 51,338,530 | -1.77 % | 8,655,647 | 1570 |
| f0.5_h0 | -6,260.54 | 3,739.46 | -65.12 % | 5,331.50 | 47.94 | 11,847,788 | 946 / 945 / 919 | -1 | 22 | 47 / EXACT | 78,891 | -2.56 % | 1,648 | 47 |
| f1_h0 | -7,310.97 | 2,689.03 | -73.64 % | 7,745.09 | -25.70 | 17,211,317 | 1590 / 1589 / 1433 | -1 | 23 | 94 / EXACT | 204,707 | -1.65 % | 5,834 | 94 |
| f1_h30 | -9,130.76 | 869.24 | -91.38 % | 8,411.98 | 2.06 | 18,693,285 | 2547 / 2546 / 2504 | -1 | 42 | 94 / EXACT | 204,675 | -1.65 % | 5,834 | 94 |
| f2_h0 | -7,070.51 | 2,929.49 | -71.54 % | 6,034.64 | 36.16 | 13,410,305 | 1214 / 1213 / 1162 | -1 | 21 | 188 / EXACT | 699,724 | -1.16 % | 27,321 | 188 |
| f2.37_h30 | -8,197.78 | 1,802.22 | -82.43 % | 7,968.08 | 5.92 | 17,706,855 | 1931 / 1930 / 1810 | -1 | 39 | 222 / EXACT | 968,448 | -1.40 % | 41,023 | 222 |
| f4_h0 | -8,817.47 | 1,182.53 | -88.49 % | 8,149.59 | -7.28 | 18,110,199 | 2343 / 2342 / 2238 | -1 | 34 | 376 / EXACT | 3,608,392 | -0.78 % | 189,304 | 376 |
| f5.64_h30 | -9,857.81 | 142.19 | -98.59 % | 9,019.51 | -2.69 | 20,043,346 | 4328 / 4327 / 4002 | -1 | 81 | 530 / EXACT | 8,440,553 | -0.98 % | 600,842 | 530 |
| f6.01_h120 | -9,942.79 | 57.21 | -99.43 % | 9,971.29 | 5.24 | 22,158,425 | 5604 / 5603 / 5358 | -1 | 84 | 564 / EXACT | 4,838,856 | -1.54 % | 418,700 | 564 |
| f8_h0 | -9,947.27 | 52.73 | -99.47 % | 9,117.31 | 8.98 | 20,260,678 | 5575 / 5574 / 5572 | -1 | 77 | 752 / EXACT | 28,756,036 | -0.62 % | 2,525,723 | 752 |
| f13.4_h30 | -9,989.98 | 10.02 | -99.90 % | 9,851.83 | 10.57 | 21,892,959 | 7694 / 7693 / 7643 | -1 | 125 | 1259 / EXACT | 108,719,050 | -0.86 % | 13,801,021 | 1259 |
| f16_h0 | -9,960.12 | 39.88 | -99.60 % | 9,052.38 | 12.40 | 20,116,410 | 5934 / 5933 / 5735 | -1 | 83 | 1504 / EXACT | 393,977,021 | -0.43 % | 51,499,705 | 1504 |
| f32_h0 | -9,999.23 | 0.77 | -99.99 % | 9,915.78 | 1.92 | 22,035,075 | 11188 / 11187 / 11187 | 1 | 6161 | 3008 / EXACT | 7,419,535,409 | -0.25 % | 1,536,274,205 | 3008 |
| f64_h0 | -9,999.24 | 0.76 | -99.99 % | 10,104.27 | 1.99 | 22,453,929 | 11288 / 11287 / 11281 | 1 | 28086 | 6016 / EXACT | 110,923,562,045 | -0.18 % | 39,173,628,411 | 6016 |
| f97.4_h0 | -9,999.24 | 0.76 | -99.99 % | 10,054.96 | 1.98 | 22,344,351 | 11122 / 11121 / 11121 | 1 | 29787 | 9155 / EXACT | 298,422,583,428 | -0.18 % | 146,761,089,585 | 9155 |

| Oracle | referencje CPU s | kalibracja GPU s | refit GPU s | ref. holdoutu | sha256 predykcji |
|---|---:|---:|---:|---|---|
| f0_h0 | — | — | — | cache | `ec0bd0b98e4d973201f4afeefc2b7b226066e5971307fecee7bea1d97becfcd9` |
| f4_h120 | 2.0 | 14.2 | 25.1 | cache | `040358dc32e8c5631e04d513fdc4a52ba80b0277a7d81e1703d43659ab434ba1` |
| f0.25_h0 | 43.5 | 481.2 | 36.7 | cache | `810ac4538808d753194c9477e32d906205011e6ad2cca6655f4f236a426a4e71` |
| funl_h0 | 47.9 | 562.5 | 56.5 | cache | `81e6f058b817b0191aeb93b321ea365eebaa212700754a39c970c2fea76d8a70` |
| funl_h12 | 26.1 | 484.2 | 41.6 | cache | `57a725d6c25da5afd5eca6a60e2e8f0d49f9461f6199166fba48343b7844a13e` |
| funl_h120 | 8.1 | 472.1 | 36.8 | cache | `51227bb4a32af6e9bca194f2c7d2f01e947991d61a6bec5cbb5a35db19677c62` |
| funl_h240 | 6.2 | 375.8 | 21.9 | cache | `abf9165495c7eafab51c495bf38b13e81c73ef517055c327a781c683c3964498` |
| funl_h30 | 16.9 | 390.5 | 25.1 | cache | `b63a7d04cf7e9111b68ae3e303ed4f3e1daa1bd6be8ee42db5d21d6861ffba99` |
| funl_h480 | 5.3 | 550.8 | 48.6 | cache | `978586669a1fb116cbf9c640d5a20f2ad968d366f764f6d957b277ab1ca6edd4` |
| funl_h5 | 34.2 | 702.6 | 79.3 | cache | `637768ca33ea4ad8364514c746cddede13303b9a1694df54d7dc7abc094dbe6f` |
| funl_h60 | 10.3 | 614.1 | 59.9 | cache | `17ff826ccc6b3893ca3ac8a58cca37075690602d30147910208557ab3a26da5a` |
| f0.5_h0 | 65.8 | 355.5 | 20.2 | cache | `9d4b6cba3ac0d945f5bad909e4c4443bcf932bcbdf287c996a867a7073ac3c9e` |
| f1_h0 | 134.9 | 448.2 | 33.7 | cache | `46d6bf74271eabd4da4e44211a3e7601f237057de382b6993b0bd456781a2af5` |
| f1_h30 | 134.9 | 1141.4 | 141.8 | cache | `97c4ad646a1cc6d21dd93ed978c5fa0c6057fbe962cee3763bf3945c17705ade` |
| f2_h0 | 250.0 | 374.4 | 22.2 | cache | `cebab6319e278557c79f399b7722649cc6ca305e107ba7685e7d477b753495d4` |
| f2.37_h30 | 297.6 | 467.1 | 34.9 | cache | `edc858eca0ea27ae925f4e534c80b88447013cfad0490d633d34a434cbd70b97` |
| f4_h0 | 495.1 | 461.4 | 36.1 | cache | `e7401d0a26096b120507725cd0f7ee67b29c5c3014760cd605e680a19a355448` |
| f5.64_h30 | 683.5 | 378.1 | 22.6 | cache | `f80c18ba20466e80994ba78932a576907877476001b3df8bce36f8571fd2f594` |
| f6.01_h120 | 731.2 | 388.5 | 22.2 | cache | `99564bb520b1d0d46db8c366bec024b8c8b02a0312b81040f4fb6e8eddf0f925` |
| f8_h0 | 966.8 | 379.6 | 22.2 | cache | `f068443089d51641f0de62a695d237f4a0a4162f8e1df0c9ebdf363cad713f85` |
| f13.4_h30 | 1599.4 | 383.4 | 22.3 | cache | `e68b0f78459ad2856d768bc833a8229778d5877338c1d5a774fac88f777026ea` |
| f16_h0 | 1921.4 | 491.7 | 38.5 | cache | `0e421f43114ee11134c3aaac170e19064b071e79744622bce7abb50299cef27a` |
| f32_h0 | 3773.5 | 485.1 | 38.5 | cache | `706e9e2a8b754c703905d48620d2f6396b6b83e05981c14304232470757a6e18` |
| f64_h0 | 7543.4 | 489.6 | 38.9 | cache | `d95c9ff170363c2642241c618ef1ccd444d0a3dc3aa5380f648cf26744ccc093` |
| f97.4_h0 | 13896.7 | 539.2 | 48.8 | policzona | `b7749d32205a7b51f64a0259a4a933c2fa4dc772659846cd35acb80c40085d47` |

Pełne sha256 modeli, preprocessingu, kalibracji i plików final: `frozen_manifest.json` (w `data/`, poza Git); tabela maszynowa ma pełne sha256 predykcji.
