# Student z rynku — expanding, etap 3: TCN / GRU W64 L × 9 foldów — notatka wykonania (2026-11-12)

Protokół `student_expanding_v1` ([kontrakt §13](../docs/student_expanding_performance_contract.md)), config `configs/student_expanding_v1.json` (`stages.stage3`), instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE3_EXPANDING_20261112.md` v1.

**Status: COMPLETE — 18/18 fitów.** Zgodnie z decyzją użytkownika ten etap **nie** zawiera wspólnego rankingu, tabeli dziewięciu konfiguracji, porównania z W16 / W32 ani oceny zwycięzcy — podsumowanie całego porównania powstanie na końcu. Kampania zatrzymana: bez etapu 4 (TRANSFORMER W64), refitu, holdoutu, PnL i rodziny.

## 1. Wykonanie

- Kod: commit `9daf7babfc8f8f8dbce76243b93e12fcb3243a41` (gałąź `perf/polars-numba`, zmiany w śledzonych plikach przy starcie: 0); config sha256 `d264fce4ab19a75b…`; startów procesu: 1.
- Testy przed startem: 65 passed, 2 skipped (tests/test_student_expanding.py, test_student_market_only.py, test_perf_policy.py).
- Referencje: 18/18 z cache, policzone 0 (1.6 s).
- Zegar: 44.2 min (2026-11-12T17:54:52.618357+00:00 → 2026-11-12T18:39:03.549201+00:00); dane 1.9 s, przygotowanie foldów 13.3 s; fity 39.0 min (trening 36.4 min, walidacja 2.5 min, pełne J treningu najlepszych wag 4.9 min).
- Kosztorys przed startem (`stages.stage3.budget`): ok. 0,74 h fitów przy 5 epokach / fit … 2,22 h przy pułapie; zrealizowano średnio 4.83 epoki / fit, 87 epok łącznie.
- Fity na pułapie 15 epok: 0; najlepsza epoka = 1 w 12 z 18; pominięte kroki (NaN/inf): 0; OOM: 0; szczyt VRAM 2.93 GB.

## 2. Konfiguracje

| model | historia | parametry | szerokość | głębokość | pole recepcyjne | s / epokę (śr.) |
|---|---:|---:|---:|---:|---:|---:|
| TCN__W64__L | 64 min | 2 038 915 | 256 | 5 | 125 | 29.1 |
| GRU__W64__L | 64 min | 2 031 179 | 456 | 2 | 64 | 24.6 |

TCN W64 ma głębokość wg reguły pola recepcyjnego i szerokość dopasowaną do budżetu ~2 mln parametrów (receptura inna niż przy W16 / W32), więc późniejsze porównanie okien TCN nie izoluje samej historii.

## 3. J walidacji (9 foldów)

| fold | walidacja (UTC) | TCN__W64__L | GRU__W64__L |
|---:|---|---:|---:|
| 0 | 2025-11-04 → 2025-12-04 | 0.798893 (ep. 4/7) | 0.770861 (ep. 1/4) |
| 1 | 2025-12-04 → 2026-01-03 | 0.783964 (ep. 1/4) | 0.774093 (ep. 1/4) |
| 2 | 2026-01-03 → 2026-02-02 | 0.753185 (ep. 1/4) | 0.767276 (ep. 1/4) |
| 3 | 2026-02-02 → 2026-03-04 | 0.767064 (ep. 2/5) | 0.761874 (ep. 5/8) |
| 4 | 2026-03-04 → 2026-04-03 | 0.788283 (ep. 1/4) | 0.769961 (ep. 1/4) |
| 5 | 2026-04-03 → 2026-05-03 | 0.794722 (ep. 1/4) | 0.780439 (ep. 1/4) |
| 6 | 2026-05-03 → 2026-06-02 | 0.792470 (ep. 2/5) | 0.790798 (ep. 4/7) |
| 7 | 2026-06-02 → 2026-07-02 | 0.785510 (ep. 4/7) | 0.783623 (ep. 1/4) |
| 8 | 2026-07-02 → 2026-08-01 | 0.790526 (ep. 1/4) | 0.768446 (ep. 1/4) |
| **średnia (sd)** | | **0.7838463** (0.0146) | **0.7741524** (0.0091) |

| model | średnie J | sd | min | max | śr. L_position | śr. F1_TOL5 |
|---|---:|---:|---:|---:|---:|---:|
| TCN__W64__L | 0.7838463 | 0.0146 | 0.7532 | 0.7989 | 0.588300 | 0.020608 |
| GRU__W64__L | 0.7741524 | 0.0091 | 0.7619 | 0.7908 | 0.566606 | 0.018301 |

Pełne metryki (CE, precision / recall, błędne minuty, liczby zmian, macierze pomyłek, krzywe J i straty, pełne J treningowe najlepszych wag) są w `train.json` każdej pary i w tabeli maszynowej.

## 4. Zastrzeżenia

- Tylko walidacja developmentu; holdout (2026-08-01 …) nie był wczytywany. Był historycznie oglądany — nigdy niezależny.
- Specyfikację 57 cech wybrano wcześniej na developmencie zawierającym te bloki walidacji: protokół nie jest niezależną walidacją selekcji cech. Foldy mają wspólny początek treningu (nie są niezależne).

## 5. Zapisy

- Wyniki (poza Git): `data/results/students/expanding/compare/stage3_20261112/` — `plan.json`, `config_snapshot.json`, `starts.json`, `status.json`, `times.json`, `comparison.json` (tylko dwie nowe konfiguracje), `fold*/inputs.json`, `fold*/<model>/train.json`, `best.pt` / `last.pt` (wagi poza Git). Brak `comparison_joint.json` (zamierzone).
- Tabela maszynowa (18 wierszy model × fold, źródło, pełna precyzja, krzywe): [student_expanding_stage3_20261112.csv](student_expanding_stage3_20261112.csv).
- Log: `logs/student_expanding_stage3.utf8.log`; pomiary: `docs/PERFORMANCE.md` §29.
