# Studenci per Oracle — kalibracja epok, refit i holdout (protokół `student_family_refit_v1`)

Wersja 1.0, 2026-11-12. Instrukcja: `TRILEVELOPTTRADER_STUDENTS_PER_ORACLE_REFIT_HOLDOUT_20261112.md` (wersja 1).
Config: `configs/student_family_refit_v1.json`; kod: `src/trilevel_v1/students/market_only/family_refit.py`
(faza A) i `family_eval.py` (faza B); skrypt: `scripts/run_student_family_refit.ps1`; testy:
`tests/test_student_family_refit.py`; wyniki: `data/results/students/family_refit/refit_20261112/`.

## 1. Zakres (zatwierdzony przez użytkownika)

- Wszystkie Oracle'e zamrożonego manifestu `data/results/students/v1/40994b2729a1/plan.json`: 24 właściwe Oracle'e
  i kontrola `f0_h0` (rola `control`) jako **CONST_FLAT bez sieci** (stałość etykiet sprawdzona na referencjach foldów,
  developmentu i holdoutu).
- Każdy właściwy Oracle: wspólna kalibracja liczby epok na 9 foldach expanding (albo sprawdzone ponowne użycie
  krzywych etapu 1 dla `f4_h120`), **jeden nowy fit na całym developmencie**, zamrożenie, predykcje / J / PnL holdoutu.
- Bez wyszukiwania architektur, rozmiaru, seedów, targetów, cech i parametrów Oracle'i; bez frontu Pareto; po raporcie
  stop.

## 2. Student

GRU W16, szerokość 456, 2 warstwy, głowa 128 → GELU → Dropout 0,1 → 3 klasy, wyłącznie `forward(x)`. Szerokość nie
jest dobierana z liczby cech; wymiar wejścia = własny zamrożony BASE+ Oracle'a z kampanii `d511f4fafd7e` (liczba
parametrów raportowana per Oracle). Trening jak `selected_recipe.json`: AdamW 3e-4 / wd 1e-4, batch 256, warm-up 5 %
i cosinus do 3e-6 na horyzoncie 15 epok, clip 1, bf16, `device_fused`, seed 37. Etykieta = strona referencji po
fillu na open t + 1; waga 1; zwykła CE; wszystkie minuty po rozgrzewce (także dawny forced KEEP).

Oracle daje tylko etykiety i referencje oceny. f / h_min / K czytają wyłącznie funkcje strony nauczyciela
(`teacher_meta`, `_K`, `_reused_reference`, `dev_reference`, `fold_refs`, `control_check`, `build_plan`,
`expanding.fold_reference`). Trainer dostaje `TrainData(X, rows, y)`, predictor `(model, X)`, wykonawca zapisane
strony (bez K / h_min).

## 3. Dane i referencje

- Development [2025-03-22 10:48, 2026-08-01), trening od 2025-04-21 10:48; foldy jak w porównaniu (180d / 30d / 30d,
  `end_anchored`, 9 foldów, walidacje 2025-11-04 … 2026-08-01); holdout [2026-08-01, 2026-11-03).
- Referencje: dokładne optimum mtm_v2 (K = floor(f · D) zakresu, h_eff = max(1, h_min), od FLAT / 10 000), status
  `EXACT` / `TRIVIAL_FLAT`, klucz kodu nauczyciela `6216a67952f4dea9`. Fold: trening = prefiks do końca treningu foldu,
  walidacja osobno od FLAT. Development = zakres do 2026-08-01. Holdout = osobno, tylko ocena.
- Cache: `data/results/students/expanding/references` (nazwy `train_*/valid_*`); ponowne użycie referencji
  `calibration` / `eval` z `v2/107aab04d0db/B/teacher` i `market_only/8edf60dd31d5/references` tylko przy zgodnym
  kluczu, statusie, mtm_v2, K, h_eff i replayu zapisanych transakcji na siatce zakresu równym celowi (rel ≤ 1e-9).
  Brakujące referencje liczone na CPU przed treningiem GPU danego Oracle'a, nigdy równolegle.

## 4. Wspólna kalibracja epok (§5 instrukcji)

Dziewięć modeli foldów jednego Oracle'a (każdy z własnym modelem, optymalizatorem, harmonogramem LR, RNG CPU / CUDA
i `last.pt`) przechodzi kolejno po jednej epoce (`FoldModel`, `common_loop`). Po epoce e: J walidacji **faktycznych
wag po epoce e** każdego foldu; średnia z **wszystkich 9** foldów tej samej epoki; early stopping na średniej (min,
patience 3, min_delta 0, pułap 15); wybrana liczba epok = epoka najniższej średniej (remis: wcześniejsza). Fold, który
lokalnie się pogarsza, uczy się dalej do wspólnej decyzji. Wznowienie odtwarza stany foldów z `last.pt` i stan
stoppingu z zapisanych krzywych (deterministycznie). `FoldModel` = pierwsze epoki `es.fit_es` tej samej receptury
(sprawdzone bitowo na GPU: fold 0 f4_h120, epoka 1, J 0,766829761144311 = etap 1).

`f4_h120`: krzywe etapu 1 użyte ponownie tylko przy pełnej zgodności (sygnatura wejść foldu — dane, cechy,
preprocessing, etykiety, referencje — oraz receptura, trening, horyzont, step mode, torch / amp) i przy zatrzymanej
wspólnej regule; epoki 1–4 wszystkich 9 foldów → wybór 1 epoki (średnie J 0,7738386). Wynik porównania 0,7724665 to
średnia osobno najlepszych epok foldów (inna statystyka) — raportowane obie.

## 5. Końcowy fit

Preprocessing od zera na wierszach uczących całego developmentu; nowa GRU W16 (inicjalizacja z seed 37, bez wag foldów
ani innego Studenta); etykiety referencji developmentu; dokładnie wybrana liczba epok na horyzoncie LR 15 epok
(warm-up / cosinus nie są ściskane); `model.pt` = wagi po ostatniej wykonanej epoce (bez wyboru checkpointu).
Zapisywane: model, preprocessing (`npz` + `json`), kolumny, sygnatura, liczba epok, horyzont, diagnostyczne J na
zakresie treningu (nie kryterium).

## 6. Fazy

**A (development)**: `--fit` — inwentaryzacja, referencje, kalibracje, refity, `frozen_manifest.json` (zapisywany
raz). Faza A nie ładuje siatki, cech ani referencji holdoutu (plan sprawdza jedynie istnienie i K plików referencji
holdoutu). **B (ocena)**: `--evaluate` — odmawia bez manifestu; sprawdza sha256 każdego modelu / preprocessingu /
kalibracji; cechy kontynuowane ze stanów generatorów z końca developmentu (część developmentu musi mieć sha macierzy
treningowej); predykcje (score, strona, minuta UTC) zapisane z sha256 przed wykonawcą; J surowej serii; wykonanie tych
samych predykcji (mtm_v2, replay), sha sprawdzone po wykonaniu; referencja Oracle'a księgowana tym samym replayem.
J i PnL holdoutu nie zmieniają modeli, epok, parametrów ani zakresu.

## 7. Interpretacja

Zamrożone cechy wybrano wcześniej na developmencie obejmującym bloki walidacji; holdout był wielokrotnie oglądany —
to ocena zamrożonych modeli, nie ślepy / niezależny test. J jest metryką imitacji i kalibracji, PnL wynikiem
ekonomicznym. Porównanie 90 fitów wybrało architekturę przy targecie pozycji; nie dowodzi, że target jest najlepszy.

## 8. Wynik (2026-11-13)

**COMPLETE**: 24 / 24 modele + kontrola, `frozen_manifest.json` po fazie A (10:44 UTC), `holdout_table.json`
`complete = true` (10:47 UTC); commit kodu `45e4351`; faza A 12 h 32 min (referencje CPU 9,08 h, kalibracja GPU 3,18 h,
refity 0,27 h), faza B 3 min 13 s. Raport [reports/students_per_oracle_refit_holdout_20261112.md](../reports/students_per_oracle_refit_holdout_20261112.md).
J holdoutu bliskie kalibracji; PnL ujemne u wszystkich 24 Studentów (nadmiar zmian pozycji, opłaty). Po raporcie stop —
dalsze kroki (np. próg / histereza wykonania, inny target) wymagają nowej decyzji użytkownika.
