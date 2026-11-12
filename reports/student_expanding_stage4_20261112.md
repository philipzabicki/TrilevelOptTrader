# Student z rynku — expanding, etap 4: TRANSFORMER W64 L × 9 foldów — notatka wykonania (2026-11-12)

Protokół `student_expanding_v1` ([kontrakt §14](../docs/student_expanding_performance_contract.md)), config `configs/student_expanding_v1.json` (`stages.stage4`), instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE4_EXPANDING_20261112.md` v1. Końcowe podsumowanie wszystkich etapów: [student_expanding_summary_20261112.md](student_expanding_summary_20261112.md).

**Status: COMPLETE — 9/9 nowych fitów.**

## 1. Wykonanie

- Kod: commit `8019b42bcc5520ca1a83dc22ec4f48aab2b0ca64` (gałąź `perf/polars-numba`, zmiany w śledzonych plikach przy starcie: 0); config sha256 `3800682d288756a3…`; startów procesu: 1.
- Testy przed startem: 79 passed, 2 skipped (tests/test_student_expanding.py + test_student_market_only.py + test_perf_policy.py, commit 8019b42).
- Referencje: 18/18 z cache, policzone 0 (1.6 s).
- Zegar: 1 h 16 min (2026-11-12T19:47:12.081007+00:00 → 2026-11-12T21:03:25.635728+00:00); dane 1.8 s, przygotowanie foldów 14.4 s; fity 1 h 10 min (trening 1 h 07 min, walidacja 2.9 min, pełne J treningu najlepszych wag 5.0 min).
- Kosztorys przed startem (`stages.stage4.budget`, profil × pomiar / profil TRANSFORMER W32 L = 0,84): ok. 0,98 h fitów przy 5 epokach / fit … 2,95 h przy pułapie; zrealizowano średnio 5.22 epoki / fit (47 epok), 90.5 s / epokę. Odchylenie: kosztorys zakładał ok. 79 s / epokę (surowy profil 93,7 s × 0,84); pomiar / surowy profil = 0.97, więc współczynnik z W32 zaniżył tempo; zegar mieści się w przedziale kosztorysu (więcej epok w foldach 5–8, do 8 w foldzie 6).
- Fity na pułapie 15 epok: 0; najlepsza epoka = 1 w 3 z 9; pominięte kroki (NaN/inf): 0; OOM: 0; szczyt VRAM 2.82 GB.

## 2. Model

`TRANSFORMER__W64__L`: TokenTransformerEncoder, 64 tokeny (1 minuta = 1 token), maska przyczynowa, odczyt ostatniego tokenu, szerokość 200, głębokość 4, 1 997 827 parametrów; wejście `forward(x)` = okno (B, 64, 57) samego rynku. Od zera w każdym foldzie (bez wag W16 / W32 i innych foldów).

## 3. J walidacji

| fold | walidacja (UTC) | J | L_position | F1_TOL5 | najl. ep. / epoki | powód | czas |
|---:|---|---:|---:|---:|---:|---|---:|
| 0 | 2025-11-04 → 2025-12-04 | 0.782477 | 0.581714 | 0.016760 | 1 / 4 | patience 3 exhausted | 3.8 min |
| 1 | 2025-12-04 → 2026-01-03 | 0.775244 | 0.570487 | 0.020000 | 3 / 6 | patience 3 exhausted | 6.4 min |
| 2 | 2026-01-03 → 2026-02-02 | 0.757402 | 0.538901 | 0.024096 | 2 / 5 | patience 3 exhausted | 6.0 min |
| 3 | 2026-02-02 → 2026-03-04 | 0.757517 | 0.533104 | 0.018070 | 1 / 4 | patience 3 exhausted | 5.3 min |
| 4 | 2026-03-04 → 2026-04-03 | 0.778855 | 0.582190 | 0.024480 | 1 / 4 | patience 3 exhausted | 5.8 min |
| 5 | 2026-04-03 → 2026-05-03 | 0.780907 | 0.590281 | 0.028466 | 3 / 6 | patience 3 exhausted | 9.6 min |
| 6 | 2026-05-03 → 2026-06-02 | 0.799903 | 0.618706 | 0.018899 | 5 / 8 | patience 3 exhausted | 14.1 min |
| 7 | 2026-06-02 → 2026-07-02 | 0.788185 | 0.590857 | 0.014486 | 2 / 5 | patience 3 exhausted | 9.7 min |
| 8 | 2026-07-02 → 2026-08-01 | 0.787119 | 0.592086 | 0.017848 | 2 / 5 | patience 3 exhausted | 10.2 min |
| **średnia (sd)** | | **0.7786233** (0.0139) | 0.577592 | 0.020345 | | | |

Ranking względem pozostałych 9 konfiguracji: wyłącznie w podsumowaniu końcowym.

## 4. Zapisy

- Wyniki (poza Git): `data/results/students/expanding/compare/stage4_20261112/` — `plan.json`, `config_snapshot.json`, `starts.json`, `status.json`, `times.json`, `comparison.json` (tylko ta konfiguracja), `comparison_final.json`, `selected_recipe.json`, `fold*/inputs.json`, `fold*/TRANSFORMER__W64__L/train.json`, `best.pt` / `last.pt` (wagi poza Git).
- Tabela maszynowa (9 wierszy, źródło, pełna precyzja, krzywe): [student_expanding_stage4_20261112.csv](student_expanding_stage4_20261112.csv).
- Log: `logs/student_expanding_stage4.utf8.log`; pomiary: `docs/PERFORMANCE.md` §30.
