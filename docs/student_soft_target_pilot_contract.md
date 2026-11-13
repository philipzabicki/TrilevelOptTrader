# Kontrakt: pilotaż Studentów — twardy vs miękki target pozycji (student_soft_target_pilot_v1)

Instrukcja: `TRILEVELOPTTRADER_SOFT_TARGET_STUDENT_PILOT_20261113.md`, wersja 1 (zgoda użytkownika 2026-11-13).
Config: `configs/student_soft_target_pilot_v1.json`. Kod: `src/trilevel_v1/students/market_only/soft_pilot.py`
(+ `soft_pilot_report.py`), obsługa targetu soft w `train.py` / `es.py`, zapis wag epok w `family_refit.FoldModel`.
Skrypt: `scripts/run_student_soft_target_pilot.ps1`. Testy: `tests/test_student_soft_target_pilot.py`. Wyniki:
`data/results/students/soft_target_pilot/pilot_20261113/` (poza gitem). Raport:
`reports/student_soft_target_pilot_20261113.md`.

## 1. Zamknięty zakres

- Nauczyciele: wyłącznie **f0.25_h0** i **funl_h0** z istniejącej rodziny; 9 dotychczasowych foldów expanding
  (180d / 30d / 30d, `end_anchored`) → **18 nowych modeli soft**, pułap 270 fold-epok. Hard fity: 0.
- GRU W16, szerokość 456, 2 warstwy, receptura i blok `training` expanding (AdamW 3e-4, batch 256, bf16,
  `device_fused`, clip 1, warm-up 5 %, cosine do 3e-6 na horyzoncie 15 epok, seed 37). Szerokość nie zależy od liczby
  cech. Własny zamrożony BASE+ Oracle'a z `d511f4fafd7e`.
- Bez końcowego refitu na całym developmencie, bez holdoutu (moduł czyta tylko `expanding.DevGrid` / `DevFeatures`),
  bez strojenia targetu, cech, modelu, τ, zakresu przesunięć i wykonawcy. `validate_scope` odmawia innego zakresu.

## 2. Target

- Miękkie q z zatwierdzonego target engineering v2: wspólny rozkład uporządkowanych przesunięć (forward–backward),
  `continuous_shift_score_v2`, `funding_boundary_adverse_order_v2`, gorsza z dwóch taryf, mtm_v2, ±15 min,
  **τ = 0,001 wspólne — nasze jawne decyzje planistyczne (τ nie było strojone, nie jest dowiedzionym optimum)**.
- **Etykiety osobno dla każdego foldu**: builder joint v2 na własnej referencji treningowej foldu (cache
  `data/results/students/expanding/references`, `sources.fold_source`, trades zgodne z `FoldInputs`) i na rynku
  `[history start, train end)` (wycinek `Market.slice(0, te)`). Eksport pełnego developmentu nie jest cięty.
  Manifest foldu: klucz, hash źródła i danych, koniec zależności, polityki, metoda, τ / zakres z proweniencją,
  kontrole (bramka COMPLETE, masa, float32, nieujemność), wyrównanie z `labels.reference_side` i z twardymi y.
- Wiersze treningowe identyczne z baseline'em (`support_rows`, waga 1). Twarde y tylko do kontroli; w lossie q.

## 3. Trainer

- `TrainData(..., target_kind=SOFT)`: q (N, 3) float32 na urządzeniu, bez int64 / argmax; HARD (domyślny) bez zmian.
- `train.target_loss_rows`: HARD → `loss_rows` (identyczne operacje), SOFT → `target_eng.soft_ce.soft_loss_rows`;
  średnia po minutach, akumulacja micro-batchy do 256. One-hot q = hard CE i gradient (test, także całe epoki).
- Diagnostyki soft: soft CE i „zgodność z argmax(q)” (diagnostyka tego argmaxu, nie accuracy).
- Sygnatura fitu soft = sygnatura wejść foldu baseline'u + blok `target` (rodzaj, klucz etykiet, sha q, źródło /
  horyzont, polityki, metoda, kod, τ, zakres); fit soft nie wznowi twardego `last.pt`.

## 4. Kalibracja

`family_refit.common_loop` per Oracle: 9 modeli (własne optymalizatory, RNG, checkpointy), po epoce e pełne J
walidacji rzeczywistych wag, średnia 9 J tej samej epoki, stopping min / patience 3 / min_delta 0 / pułap 15, remis
→ wcześniejsza. `FoldModel(epoch_weights=True)` zapisuje wagi każdej epoki (`epN_model.pt`, przed `last.pt`);
modelem wybranej wspólnej epoki jest `epE_model.pt` (`last.pt` = stan wznowienia). Stopping liczony na
dotychczasowym J względem twardej referencji walidacji, nie na soft lossie.

## 5. Baseline hard

Odczyt `refit_20261112`: porównywalność sygnatur foldów (daty, dane, cechy, preprocessing, wiersze, referencje),
sygnatury fitu (receptura, trening, horyzont, step mode, torch, amp), LR / seed, ponowne przeliczenie wspólnego
stoppingu z krzywych. J hard = metryki walidacji wspólnej epoki hard z rekordu `last.pt` (nie wagi). Kolejność
artefaktów: predykcje epoki → checkpoint epoki → same metryki; `last.pt` innej epoki, indywidualny best i model
całego developmentu nigdy nie zastępują brakującego artefaktu. Brak → ekonomia hard `NOT_AVAILABLE` z powodem,
nigdy zero ani automatyczny refit.

## 6. Ocena

Predykcje wybranej epoki z wag `epE_model.pt` (eval, TF32 off), zapis Parquet z sha256 **przed** wykonaniem,
J surowe (zgodność z J zapisanym w trakcie kalibracji), potem `evaluate.evaluate_prediction` na bloku walidacji
(adapter `BlockGrids`: od FLAT / 10 000 USDC, nieograniczone otwarcia, hold fizyczny 1 min, replay mtm_v2) — ten sam
wykonawca co baseline; sha ponownie po wykonaniu. Ekonomia referencji walidacji tym samym księgowaniem. PnL jest
diagnostyką; bloki to niezależne rachunki (nie ciągły portfel).

## 7. Interpretacja

Porównanie targetów przy ustalonych cechach (wybranych wcześniej na developmencie zawierającym walidacje) — nie
niezależna walidacja całego procesu. J zachowuje dotychczasową tolerancję i nie jest metryką równoważną miękkiej
etykiecie. Bez progu sukcesu i reguły zwycięzcy; poprawa J bez poprawy ekonomii opisywana wprost.

## 8. Granica

Po raporcie stop. Dodatkowe hard fity (np. do odtworzenia ekonomii hard), końcowe refity, holdout, inne Oracle'e,
zmiana τ / zakresu / wykonawcy wymagają nowej decyzji użytkownika.

## 9. Testy

`tests/test_student_soft_target_pilot.py`: float q przez TrainData / micro-batch / loss; one-hot = hard (loss,
gradient, całe epoki); waga 1; diagnostyki; wagi wybranej wspólnej epoki wszystkich foldów (≠ `last.pt`);
wznowienie w środku epoki = bez przerwy; fit soft nie wznawia hard; family refit bez wag epok; reguły artefaktów
hard; zakres 2 × 9 = 18, τ / ±15 jako decyzje planistyczne; brak ścieżki final / holdout / rodziny; lokalnie:
manifesty etykiet kończą się na train_end i trzymają wiersze hard; zmiana rynku po train_end nie zmienia etykiet,
preprocessing nie zależy od wierszy po train_end.
