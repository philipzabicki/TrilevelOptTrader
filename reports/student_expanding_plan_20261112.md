# Plan porównania expanding — do zatwierdzenia (2026-11-12)

Protokół `student_expanding_v1` ([kontrakt](../docs/student_expanding_performance_contract.md),
`configs/student_expanding_v1.json`). Pomiary: [raport wydajności](student_training_performance_20261112.md), profil
`data/results/students/expanding/profile/20261112_p1`. Plan maszynowy: `data/results/students/expanding/plan/plan.json`.
Odtworzenie: `scripts\run_student_expanding.ps1 -Plan`. **Nic z tego planu nie zostało uruchomione**; `--compare`
odmawia do wypełnienia `approval` w configu.

## 1. Rekomendowana reguła foldów

`initial_train = 180 d`, `validation = 30 d`, `step = 30 d`, `end_anchored` (bez nakładania) →
n = floor((466,55 − 180 − 30) / 30) + 1 = **9 foldów**; reszta 16,55 d wydłuża pierwszy trening (196,5 d).

Uzasadnienie (bez roszczeń do optymalności): walidacje 30-dniowe pokrywają rozłącznie i w całości ostatnie 9 miesięcy
developmentu (2025-11-04 … 2026-08-01), także najnowszy blok tuż przed holdoutem; 180 d początkowego treningu ≈ 6
miesięcy różnych reżimów (najkrótszy trening 283 tys. wierszy, 42 % pełnego developmentu); 30 d ≈ 43 tys. decyzji i
do 120 otwarć referencji w bloku (K = floor(4 · 30) = 120, h_min 120 min) → rzędu 100–240 zmian pozycji dla F1_TOL5 (dokładna liczba znana po policzeniu referencji); równe bloki
pozwalają uśredniać J bez wag. Koszt referencji 9 × (≈ 115 + 3) s ≈ 18 min (CPU, **przed** treningiem, nie obok).

**Lżejsza alternatywa**: 240 d / 60 d / 60 d → 3 foldy (walidacja 2026-02-02 … 2026-08-01, 6 miesięcy). Tracimy:
walidację listopad–styczeń (3 miesiące mniej pokrycia), 3 zamiast 9 punktów do rozrzutu J między okresami, krótsze
prefiksy treningowe nie są sprawdzane.

### Wariant `recommended`: initial 180d  validation 30d  step 30d  end_anchored → 9 foldów

| fold | trening (UTC) | walidacja (UTC) | minuty treningu | wiersze uczące | wiersze walidacji | etykiety t+1 (UTC) |
|---:|---|---|---:|---:|---:|---|
| 0 | 2025-04-21T10:48:00Z → 2025-11-04T00:00:00Z | 2025-11-04T00:00:00Z → 2025-12-04T00:00:00Z | 283 032 | 283 031 | 43 199 | 2025-04-21T10:49:00Z … 2025-11-03T23:59:00Z |
| 1 | 2025-04-21T10:48:00Z → 2025-12-04T00:00:00Z | 2025-12-04T00:00:00Z → 2026-01-03T00:00:00Z | 326 232 | 326 231 | 43 199 | 2025-04-21T10:49:00Z … 2025-12-03T23:59:00Z |
| 2 | 2025-04-21T10:48:00Z → 2026-01-03T00:00:00Z | 2026-01-03T00:00:00Z → 2026-02-02T00:00:00Z | 369 432 | 369 431 | 43 199 | 2025-04-21T10:49:00Z … 2026-01-02T23:59:00Z |
| 3 | 2025-04-21T10:48:00Z → 2026-02-02T00:00:00Z | 2026-02-02T00:00:00Z → 2026-03-04T00:00:00Z | 412 632 | 412 631 | 43 199 | 2025-04-21T10:49:00Z … 2026-02-01T23:59:00Z |
| 4 | 2025-04-21T10:48:00Z → 2026-03-04T00:00:00Z | 2026-03-04T00:00:00Z → 2026-04-03T00:00:00Z | 455 832 | 455 831 | 43 199 | 2025-04-21T10:49:00Z … 2026-03-03T23:59:00Z |
| 5 | 2025-04-21T10:48:00Z → 2026-04-03T00:00:00Z | 2026-04-03T00:00:00Z → 2026-05-03T00:00:00Z | 499 032 | 499 031 | 43 199 | 2025-04-21T10:49:00Z … 2026-04-02T23:59:00Z |
| 6 | 2025-04-21T10:48:00Z → 2026-05-03T00:00:00Z | 2026-05-03T00:00:00Z → 2026-06-02T00:00:00Z | 542 232 | 542 231 | 43 199 | 2025-04-21T10:49:00Z … 2026-05-02T23:59:00Z |
| 7 | 2025-04-21T10:48:00Z → 2026-06-02T00:00:00Z | 2026-06-02T00:00:00Z → 2026-07-02T00:00:00Z | 585 432 | 585 431 | 43 199 | 2025-04-21T10:49:00Z … 2026-06-01T23:59:00Z |
| 8 | 2025-04-21T10:48:00Z → 2026-07-02T00:00:00Z | 2026-07-02T00:00:00Z → 2026-08-01T00:00:00Z | 628 632 | 628 631 | 43 199 | 2025-04-21T10:49:00Z … 2026-07-01T23:59:00Z |

| rozmiary | fity | E = early (scenariusz) | E = pułap |
|---|---:|---:|---:|
| S+L | 180 | 7.6 h (E=6) | 17.9 h (E=15) |
| S | 90 | 3.3 h (E=6) | 7.6 h (E=15) |
| L | 90 | 4.6 h (E=6) | 10.6 h (E=15) |

### Wariant `light`: initial 240d  validation 60d  step 60d  end_anchored → 3 foldów

| fold | trening (UTC) | walidacja (UTC) | minuty treningu | wiersze uczące | wiersze walidacji | etykiety t+1 (UTC) |
|---:|---|---|---:|---:|---:|---|
| 0 | 2025-04-21T10:48:00Z → 2026-02-02T00:00:00Z | 2026-02-02T00:00:00Z → 2026-04-03T00:00:00Z | 412 632 | 412 631 | 86 399 | 2025-04-21T10:49:00Z … 2026-02-01T23:59:00Z |
| 1 | 2025-04-21T10:48:00Z → 2026-04-03T00:00:00Z | 2026-04-03T00:00:00Z → 2026-06-02T00:00:00Z | 499 032 | 499 031 | 86 399 | 2025-04-21T10:49:00Z … 2026-04-02T23:59:00Z |
| 2 | 2025-04-21T10:48:00Z → 2026-06-02T00:00:00Z | 2026-06-02T00:00:00Z → 2026-08-01T00:00:00Z | 585 432 | 585 431 | 86 399 | 2025-04-21T10:49:00Z … 2026-06-01T23:59:00Z |

| rozmiary | fity | E = early (scenariusz) | E = pułap |
|---|---:|---:|---:|
| S+L | 60 | 2.8 h (E=6) | 6.7 h (E=15) |
| S | 30 | 1.2 h (E=6) | 2.8 h (E=15) |
| L | 30 | 1.7 h (E=6) | 4.0 h (E=15) |

Historia wejściowa: okno W sięga W − 1 minut przed pierwszym wierszem (trening: od 2025-04-21 10:48 − (W − 1) min,
w rozgrzewce; walidacja: ostatnie W − 1 minut treningu — dane rynkowe, dozwolone). Etykiety foldu: z referencji
[2025-03-22 10:48, koniec treningu), od FLAT, K = floor(4 · D) (np. fold 0: D = 226,55 d → K 906; fold 8: D = 466,55 d → K 1866).

## 2. Modele

10 konfiguracji (MLP W1; TCN / GRU / TRANSFORMER × W 16 / 32 / 64) × rozmiary. Parametry i koszty S / L: raport
wydajności §5 (wszystkie w tolerancji ±25 %; TCN W16 / W32 / W64 = 3 / 4 / 5 bloków, RF 29 / 61 / 125;
TRANSFORMER 16 / 32 / 64 tokeny). Koszt rośnie głównie przez TRANSFORMER W64 (S + L = 32 % czasu całości).

Decyzja o rozmiarach należy do użytkownika (nie usuwam rozmiaru samodzielnie):

| zakres | fity (9 foldów) | czas (early E=6 … pułap E=15) | konsekwencja |
|---|---:|---|---|
| S + L | 180 | 7,6 … 17,9 h | pełne porównanie istniejących skal |
| tylko S | 90 | 3,3 … 7,6 h | brak informacji o skali ≈ 2 mln |
| tylko L | 90 | 4,6 … 10,6 h | brak kontroli mniejszej pojemności (przeuczenie) |

## 3. Early stopping (propozycja parametrów procedury)

`monitor = validation_J`, `mode = min`, **patience = 3**, **min_delta = 0,001**, **max_epochs = 15**.
- min_delta 0,001 J ≈ 43 błędnych minut na 43 199 (0,1 pp L_position przy równych klasach) — poniżej tego zmiana J
  jest porównywalna z różnicą arytmetyki fused / foreach i nie powinna przedłużać uczenia.
- patience 3: pozwala przejść jedno-dwa przypadkowe pogorszenia J między epokami bez wydłużania każdego fitu o
  więcej niż 3 epoki ponad najlepszą (koszt każdej dodatkowej epoki: §6).
- max_epochs 15: pułap powyżej dawnego harmonogramu 12 przejść; harmonogram LR (warm-up 5 %, cosinus do 3e-6) jest
  rozpięty na max_epochs, więc zatrzymanie wcześniej kończy przy wyższym LR — zapisane jako cecha procedury.
- Wartości nie są dobierane po wynikach holdoutu ani starych fitach; po zatwierdzeniu są stałe dla wszystkich fitów.

## 4. Agregacja i remisy

Średnia J walidacji po 9 foldach (równe, rozłączne bloki) z J każdego foldu, odchyleniem, min / max; remisy: niższe
średnie L_position → wyższe średnie F1_TOL5 → mniej parametrów → krótsze okno → stabilne id. PnL nie bierze udziału.
Foldy nie są niezależnymi historiami (wspólny początek treningu); zdarzeń nie łączy się przez granice foldów.

## 5. Liczba fitów i referencje

| | rekomendowany | lekki |
|---|---:|---:|
| foldy | 9 | 3 |
| fity (S + L) | 10 × 2 × 9 = **180** | 60 |
| referencje do policzenia | 9 treningowych + 9 walidacyjnych (mtm_v2, ścieżki) | 3 + 3 |
| dostępny cache | żadna nie istnieje (v2 calibration kończy się 2026-08-01, selection / validation c4d3541dc211 mają inne granice) | jw. |
| czas referencji | ≈ 18 min | ≈ 6 min |

Brak replik seedów (seed 37), brak dodatkowych wariantów reguły.

## 6. Kosztorys

T_total = T_ref + Σ_fold T_prep + Σ_config,fold [E · (T_epoch + T_val + 2 · T_ckpt) + T_trainJ + T_cold], przepustowość
mierzona osobno dla każdej rodziny / okna / rozmiaru (device_fused), liczność każdego foldu, k_epoch = 1,010 (pełna
epoka vs mikrobenchmark). T_val = pełny blok + podpróbka diagnostyczna 8192; T_trainJ = jedno pełne J zakresu
treningowego dla najlepszych wag; checkpoint 0,01–0,04 s; cold ≤ 0,1 s / fit. E = 6 to **scenariusz** (patience + 3),
nie pomiar; E = 15 to górna granica.

| wariant | rozmiary | fity | referencje | E = 6 | E = 15 |
|---|---|---:|---:|---:|---:|
| rekomendowany | S + L | 180 | 18 min | **7,6 h** | **17,9 h** |
| rekomendowany | S | 90 | 18 min | 3,3 h | 7,6 h |
| lekki | S + L | 60 | 6 min | 2,8 h | 6,7 h |
| lekki | S | 30 | 6 min | 1,2 h | 2,8 h |

Założenia: GPU bez innych zadań, **brak równoległego obciążenia CPU** (×1,4–2,4 wolniej przy 16 wątkach obok),
EcoQoS wyłączony, laptop zasilany (limity mocy mogą zmienić wynik). Najdroższe konfiguracje przy E = 15 (S + L, 9
foldów): TRANSFORMER W64 L 3,5 h, W64 S 2,2 h, W32 L 1,5 h, TCN W64 L 1,1 h.

## 7. Ograniczenie selekcji cech

BASE+ f4_h120 wybrano na developmencie obejmującym bloki walidacji — porównanie sieci na tym zestawie **nie jest
niezależną walidacją całej procedury**. Pełna niezależność wymagałaby feature-fitu v4 (sekwencyjny TPE, budżety
kampanii) na każdym prefiksie treningowym: kampania d511f4fafd7e kosztowała 7,17 h pracy dla 24 Oracle'i przy 12
równoległych; dla jednego Oracle'a i 9 prefiksów szacunkowo kilka–kilkanaście godzin CPU (zgrubnie, niezmierzone dla
krótszych prefiksów). Osobna decyzja; nie uruchomiono.

## 8. Do zatwierdzenia

1. Reguła foldów: rekomendowana (180 / 30 / 30, end_anchored, 9 foldów) czy lekka (240 / 60 / 60, 3 foldy).
2. Rozmiary: S + L, tylko S, tylko L.
3. Parametry stoppingu: patience 3, min_delta 0,001, max_epochs 15 (lub inne, przed fitami).
4. Budżet: górna granica czasu odpowiadająca wybranemu wariantowi (np. ≤ 18 h dla rekomendowanego S + L).
5. (Opcjonalnie) Triton + torch.compile / CUDA graphs do pomiaru — zmiana środowiska.

Po zatwierdzeniu: wpisanie decyzji do `approval` w configu → referencje (sekwencyjnie) → `-Compare`. Bez końcowego
refitu, holdoutu, rodziny i frontu Pareto.
