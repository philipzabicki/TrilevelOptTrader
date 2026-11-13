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

---

# Kontynuacja v2: rekonstrukcja hard i porównanie sparowane (student_soft_target_paired_v2)

Instrukcja: `TRILEVELOPTTRADER_SOFT_TARGET_STUDENT_PILOT_20261113.md`, **wersja 2** (zgoda użytkownika 2026-11-13).
Wersja 1 (§1–§9 powyżej) pozostaje historią pierwotnego zakresu: w tamtym etapie obowiązywało „0 hard fitów”.
Config: `configs/student_soft_target_paired_v2.json`. Kod: `src/trilevel_v1/students/market_only/soft_paired.py`
(etapy), `paired_metrics.py` (diagnostyki), `soft_paired_report.py` (raport). Skrypt:
`scripts/run_student_soft_target_paired.ps1` (-Tests / -Plan / -ReconstructHard / -Predict / -QVal / -Compare /
-Report). Testy: `tests/test_student_soft_target_paired.py`. Wyniki (poza gitem):
`data/results/students/soft_target_pilot/pilot_20261113/hard_reconstruction/` i `.../paired_comparison/`.

## 10. Zgoda i zamknięty zakres

- **18 modeli hard od zera**: f0.25_h0 × 9 foldów do epoki 2, funl_h0 × 9 foldów do epoki 3 = **45 fold-epok**.
  Epoki 2 / 3 to wybrane wcześniej wspólne epoki kalibracji hard `refit_20261112`; nie są wybierane ponownie.
  Ta zgoda zastępuje „0 hard fitów” wyłącznie dla tych 18 przypadków.
- 0 treningów soft (zapisane checkpointy soft są tylko inferowane), bez nowych seedów, epok powyżej 2 / 3,
  Oracle'ów, targetów, τ, okien, cech, progów, wykonawców, końcowego refitu, holdoutu, solvera i tabel Q.
- `soft_paired.validate_scope` odmawia innego zakresu; licznik w rekonstrukcji odmawia 46. fold-epoki.

## 11. Rekonstrukcja hard

- Te same wejścia co stara kalibracja: `FoldInputs` (daty, wiersze, dawne twarde y, własny zamrożony BASE+,
  preprocessing fitowany na treningu foldu), sygnatura wejść foldu porównana z `inputs.json` starego runu.
- Ta sama receptura i `FoldModel` (GRU W16, 456, 2 warstwy, AdamW 3e-4, batch 256, bf16, `device_fused`, clip 1,
  seed 37, permutacja `default_rng([seed, e])`, izolacja RNG walidacji). **Horyzont LR = 15 epok**
  (`total_steps = 15 × steps_per_epoch`, warm-up 5 %, cosine do 3e-6) jest osobnym polem od liczby wykonanych epok
  (2 / 3); sygnatura fitu = sygnatura merytoryczna starego fitu (bez nazwy katalogu), proweniencja w
  `reconstruction_provenance.json`.
- Epoki przeplatane po foldach jak w `common_loop`, ale bez decyzji o zatrzymaniu; walidacja po każdej epoce tylko
  kontrolnie. Zapis `epN_model.pt` każdej epoki przed `last.pt` (stan wznowienia: optimizer, krok, RNG, microbatch).
- Audyt (`audit_reconstruction`) raportuje osobno: (1) wejścia / recepturę / harmonogram, (2) zachowane metryki
  starego runu (każde pole walidacji epok 1..E, dokładnie, pełna precyzja z rekordu `last.pt`), (3) zgodność wag /
  predykcji ze starym artefaktem — `NOT_AVAILABLE` (stary run nie zachował wag epok 2 / 3); osobno ślad treningu
  (krzywa loss / grad-norm co 50 kroków). Niezgodność = `REPRODUCTION_MISMATCH`, bez zmiany epoki / seeda.

## 12. Predykcje i wykonanie

- Warianty: hard epoki 1..E_h, soft epoki 1..E_h oraz soft E_s (f0.25_h0: E_h = 2, E_s = 5; funl_h0: 3 / 2).
  Porównanie **A** = dawna reguła wyboru (hard E_h vs soft E_s); **B** = ta sama epoka (hard E_h vs soft E_h,
  obowiązkowe) + krzywe 1..E_h (J, metryki probabilistyczne, G). Pełny ledger i droższe diagnostyki tylko dla A i B.
- Parquet każdej predykcji: `decision_row` t, `decision_minute_start`, `decision_time` (= zamknięcie t = open t + 1),
  `position_row` = t + 1, `position_open_time`, trzy surowe logity FLAT / LONG / SHORT, `target_side` (argmax,
  remisy FLAT → LONG → SHORT); sha256 tablic i pliku przed wykonaniem i ponownie po nim. Soft E_s: zapisana predykcja
  pilotażu bez ponownej inferencji (sha sprawdzone). J z predykcji == J zapisane przy walidacji tych samych wag.
- Wykonawca bez zmian (§6): `evaluate.evaluate_prediction` + `BlockGrids`, FLAT / 10 000 USDC na blok, loty, hold
  fizyczny 1 min, mtm_v2; maski wykonania historycznego `market.horizon` identyczne w obu ramionach. Bez cooldownu,
  progów, histerezy i wygładzania. Manifest `predictions_manifest.json` zamraża predykcje przed q_val.

## 13. q_val — wyłącznie do oceny

Po zamrożeniu predykcji: builder joint v2 na zapisanej referencji walidacyjnej bloku (od FLAT) i rynku tylko tego
bloku (`Market.slice(train_end, valid_end)`), τ = 0,001 i ±15 (zatwierdzone decyzje planistyczne), polityki v2,
pełne domeny. q[t] ↔ pozycja po open t + 1 (bez drugiego przesunięcia). Te same kontrole co eksport v2 (bramka,
masa, nieujemność, wyrównanie ze stroną referencji). `role = evaluation_only`: nie wraca do treningu, stoppingu,
wyboru epoki ani parametrów; wspólny cel obu ramion. Brak q_val = jawny brak diagnostyk, nigdy one-hot / zero.

## 14. Diagnostyki (`paired_metrics.py`)

- Prawdopodobieństwa: log-softmax float64 logitów (temperatura 1, bez kalibracji / epsilonu, 0 log 0 = 0). Względem
  twardego y: NLL, Brier; względem q_val: CE(q, p), H(q), KL(q‖p) = CE − H, D_B = Σ(p − q)²
  (oczekiwany Brier = D_B + 1 − Σq²). Przekroje: wszystkie minuty (równa waga), klasy źródłowe (z liczebnością),
  ≤ 15 min od zmiany referencji / dalej; średnia klasowa osobno.
- Decyzje (argmax): oba trafiają / regresja / poprawka / oba błędne (ta sama / inna klasa), macierz
  [referencja, hard, soft], LONG↔SHORT, FLAT→kierunek, kierunek→FLAT; A_t = q[t, a_s] − q[t, a_h] (suma, średnia,
  dodatnie / ujemne, podzbiór zmienionych), kontrola ΔR_q = −mean(A); profil wokół zmian −15…+15 (event-centred,
  wielokrotne liczenie tylko w profilu).
- Zdarzenia: P / R / F1 dla tolerancji 0…15 dopasowaniem `tp_metrics` (jeden do jednego per typ, earliest-feasible);
  rozkłady podpisanych opóźnień przy TOL5 i 15 (pary różnią się między wariantami).
- Ciągłość: maksymalne odcinki referencji (pierwszy / ostatni oznaczone jako ucięte): udział poprawnych minut,
  najdłuższy poprawny fragment / długość, zmiany Studenta w odcinku, czas pozycji przeciwnej (dla FLAT: ekspozycja
  kierunkowa); średnia po odcinkach i po minutach osobno.
- Ekonomia: wspólny replay (PnL, equity, MDD, opłaty, funding, obrót, otwarcia / zamknięcia / odwrócenia, odmowy,
  ścieżka equity minutowa, czasy spadku do 90 / 50 / 10 / 1 % kapitału); rachunki bloków restartowane.
- Ciągły score: `continuous_shift_score_v2` wykonanych harmonogramów (czynnik transakcji
  `shift_profiles._trade` w trybie v2, bez nowych momentów, bez lotów), G = Σ log m, ΔG i ΔG / dobę; referencja jako
  kontrola ex post (G_ref − G_student nie jest globalnym regretem). Niewyceniany czynnik = status, bez clippingu.
  Zgodność z niezależną symulacją gotówki w testach.
- Agregacja per Oracle: 9 sparowanych różnic soft − hard: średnia foldów, mediana, sd, zakres, liczba foldów
  poprawa / pogorszenie / remis; bez wspólnego zwycięzcy obu Oracle'ów, bez p-value i progów sukcesu.

## 15. Ochrona wyników

`verify_sources` przed i po porównaniu: hashe predykcji, wyjść wykonawcy, etykiet treningowych i kalibracji soft
bez zmian. Raport i wykresy czytają wyłącznie zapisane artefakty (nie trenują, nie predykują).

## 16. Granica v2

Po raporcie stop. Wynik dodatni nie rozszerza zgody.
