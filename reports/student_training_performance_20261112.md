# Wydajność uczenia Studenta z rynku — profil i poprawki (2026-11-12)

Protokół `student_expanding_v1` ([kontrakt](../docs/student_expanding_performance_contract.md)). Profil
`data/results/students/expanding/profile/20261112_p1/profile.json` (+ `contention.json`, ślady
`trace_TCN__W64__L_*.json`). Polecenie: `scripts\run_student_expanding.ps1 -Profile -ProfileId 20261112_p1`.
**Pomiar techniczny, nie porównanie modeli**: tylko wiersze developmentu, etykiety = istniejąca referencja v2 calibration
f4_h120 użyta jako obciążenie (nie walidacja), wagi odrzucone.

## 1. Warunki

| | |
|---|---|
| commit kodu pomiaru | `65a024d` + zmiany tej pracy (niezacommitowane w chwili pomiaru; commit w §7) |
| sprzęt | i7-13650HX (20 wątków), 68 GB RAM (56 GB wolne), RTX 4060 Laptop 8 GB, sterownik 621.14 |
| środowisko | `.venv-nn`: Python 3.14.5, torch 2.14.1+cu130 (CUDA 13.0, cuDNN 9.24), NumPy 2.5.4, Polars 2.1.0, Numba 0.68.1 |
| obce obciążenie | brak innych procesów Python / GPU (sprawdzone w chwili startu); EcoQoS wyłączony (`high_qos`) |
| dane | 671 831 wierszy uczących [2025-04-21 10:48, 2026-08-01), F = 57, batch 256, bf16 autocast, ta sama permutacja |
| metoda | rozgrzewka 20 kroków, 3 × 150 kroków, synchronizacja CUDA tylko na granicach pomiaru, mediana + rozrzut |

## 2. Źródła czasu (potok bez sieci)

| etap | czas |
|---|---:|
| siatka developmentu (frozen bars → calibration grid) | 1,23 s |
| cechy BASE+ (tabela developmentu + kontrola BASE dev_only) | 0,51 s |
| etykiety (strona referencji) | 0,32 s |
| fit preprocessingu / apply | 1,10 s / 0,34 s |
| host → GPU (macierz 163 MB) | 0,02 s |
| permutacja epoki | 0,011 s |
| referencja treningowa foldu (mtm_v2, CPU, istniejące pomiary) | 107–115 s |
| referencja walidacyjna (blok 30–61 dni) | ≈ 3 s |
| pełna walidacja 30 dni (43 200 okien, fp32 bez TF32) + J | 0,01–3,0 s + 0,002 s |
| zapis last.pt | 0,007–0,044 s |

Brak loadera z workerami: macierz rynku leży na GPU, okna składane gatherem na GPU per batch (nie materializujemy
N×W×F: przy W = 64 byłoby to 9,8 GB > 8 GB VRAM; W = 16 → 2,5 GB). Przygotowanie i walidacja są pomijalne wobec
treningu (< 5 % epoki); J / zdarzenia (Numba + wektorowo) ≈ 2 ms.

## 3. Wąskie gardła — potwierdzone

1. **Równoległe obciążenie CPU (główna przyczyna historycznych czasów).** Pętla treningu wydaje ≈ 690 kerneli na krok
   (profil: `cudaLaunchKernel` 3,9 ms CPU / krok przy TCN W64 L) — jest ograniczona szybkością wątku Pythona, nie GPU.
   Pomiar `contention.json` (device_fused, ten sam krok) bez / z 16 wątkami obciążenia CPU (jak równoległe `--refs` starego
   runu): MLP S 3,49 → 8,48 ms (×2,4), TCN W64 L 15,2 → 21,6 ms (×1,4), GRU W64 S 7,6 → 15,0 ms (×2,0). Stary run liczył
   referencje rodziny (16 wątków) równolegle z porównaniem: zgłoszone 23 s / epokę MLP ≈ 9 ms / krok i 62 s TCN64 L
   ≈ 24 ms / krok odpowiadają tym wartościom, nie wadzie kodu. **Poprawka: zasada — referencje liczone przed treningiem
   (sekwencyjnie), nie obok** (AGENTS, kontrakt, kosztorys liczy je osobno).
2. **Synchronizacja host–GPU w każdym kroku** (`torch.stack([gn, loss]).cpu()`, przeniesiona z
   `neural/train.py` abf613e do `market_only/train.py`). Profil: w sync_foreach 11 `cudaMemcpyAsync` / krok z 3,3 ms CPU
   blokady (130 ms / 40 kroków) i 102 `aten::item`; w device_fused 0,03 synchronizacji / krok (co 50 kroków), 0,17 ms
   CPU / krok. Narzut profilera ≈ 140–150 % (pomiar końcowy bez profilera).

## 4. Poprawka kroku i jej efekt

`es.Stepper` tryb `device_fused`: fused AdamW z flagą niefinitywności (norma gradientu lub strata) jako `found_inf`
— kernel pomija aktualizację, licznik kroków cofany (identycznie jak niewywołanie step()); diagnostyka akumulowana na
GPU i kopiowana co 50 kroków. Ochrona przed NaN/inf zachowana (krok pominięty liczony; test 13 z NaN w oknie: 7 / 7
kroków pominiętych w obu trybach, bitowo równe parametry).

**Cały przepływ epoki** (TCN W64 L, 671 831 wierszy, 2625 kroków + walidacja 30 dni + checkpoint):

| krok | trening | walidacja | checkpoint | razem | próbki/s |
|---|---:|---:|---:|---:|---:|
| sync_foreach (historyczny) | 44,4 s | 1,59 s | 0,03 s | **46,1 s** | 15 116 |
| device_fused (nowy) | 39,5 s | 1,59 s | 0,03 s | **41,1 s** | 17 019 |

Zysk 11 % na całej epoce. W mikrobenchmarku kroku (§5) efekt jest niejednorodny: −15 % (TCN W64 L, TCN W32, GRU
W32 L), ≈ 0 dla modeli, gdzie GPU i tak dominuje (TRANSFORMER W64) lub krok jest krótki; dwa przypadki +4 % / +7 %
(GRU W16 L, TRANSFORMER W16 S) mieszczą się w rozrzucie powtórzeń między specyfikacjami — nie twierdzimy przyspieszenia
dla każdej konfiguracji.

**Zgodność numeryczna** (ten sam snapshot wag, batch'e, RNG dropoutu, 30 kroków; TCN W64 L, GRU W16 S,
TRANSFORMER W32 S): pierwsza strata i gradient bitowo równe we wszystkich trybach; device_fused = sync_fused **bitowo**
(usunięcie synchronizacji nie zmienia arytmetyki); fused vs foreach AdamW: maks. |Δθ| 1,2e-6 / 9,5e-7 / 4,9e-5,
względne L2 3,1e-6 / 1,4e-6 / 5,3e-6 (inna kolejność działań kernela). To zmiana backendu optymalizatora — zapisana w
sygnaturze (`step_mode`), wyniki nie są mieszane z historycznymi fitami foreach.

## 5. Przepustowość per specyfikacja (krok 256, bez obcego obciążenia)

| spec | width | params | depth / RF / tokens | sync_foreach ms | device_fused ms | Δ | spread (device) | cold ms | VRAM GB | epoch 671 831 (est.) | val 30 d s | ckpt s |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| MLP__W1__S | 168 | 503 555 | 4 / 1 | 3.88 | 3.69 | -5% | 3.40–3.90 | 3.3 | 0.21 | 10 s | 0.01 | 0.010 |
| MLP__W1__L | 344 | 1 981 955 | 4 / 1 | 3.67 | 3.50 | -5% | 3.44–3.51 | 3.6 | 0.23 | 9 s | 0.03 | 0.023 |
| TCN__W16__S | 160 | 510 787 | 3 / 29 | 8.73 | 8.54 | -2% | 8.31–8.75 | 9.0 | 0.25 | 23 s | 0.19 | 0.010 |
| TCN__W16__L | 328 | 2 021 107 | 3 / 29 | 8.86 | 8.25 | -7% | 7.60–8.79 | 8.9 | 0.31 | 22 s | 0.56 | 0.023 |
| TCN__W32__S | 136 | 489 763 | 4 / 61 | 9.47 | 8.00 | -16% | 7.93–8.02 | 8.8 | 0.28 | 21 s | 0.35 | 0.011 |
| TCN__W32__L | 280 | 1 957 987 | 4 / 61 | 10.78 | 9.27 | -14% | 9.24–9.30 | 10.3 | 0.37 | 25 s | 1.06 | 0.024 |
| TCN__W64__S | 120 | 475 187 | 5 / 125 | 10.24 | 10.09 | -1% | 9.63–10.86 | 9.6 | 0.33 | 27 s | 0.59 | 0.012 |
| TCN__W64__L | 256 | 2 038 915 | 5 / 125 | 17.53 | 14.88 | -15% | 14.78–15.08 | 15.3 | 0.49 | 39 s | 1.58 | 0.026 |
| GRU__W16__S | 216 | 504 539 | 2 / 16 | 4.76 | 4.73 | -1% | 4.71–5.00 | 4.9 | 0.25 | 13 s | 0.12 | 0.007 |
| GRU__W16__L | 456 | 2 031 179 | 2 / 16 | 4.71 | 4.90 | +4% | 4.84–5.01 | 4.9 | 0.32 | 13 s | 0.38 | 0.020 |
| GRU__W32__S | 216 | 504 539 | 2 / 32 | 6.16 | 5.81 | -6% | 5.79–6.30 | 6.3 | 0.29 | 15 s | 0.24 | 0.007 |
| GRU__W32__L | 456 | 2 031 179 | 2 / 32 | 7.78 | 6.72 | -14% | 6.69–6.80 | 6.9 | 0.40 | 18 s | 0.75 | 0.020 |
| GRU__W64__S | 216 | 504 539 | 2 / 64 | 8.73 | 7.72 | -12% | 7.71–7.74 | 7.8 | 0.36 | 20 s | 0.47 | 0.008 |
| GRU__W64__L | 456 | 2 031 179 | 2 / 64 | 12.55 | 12.07 | -4% | 12.05–12.17 | 12.1 | 0.56 | 32 s | 1.50 | 0.021 |
| TRANSFORMER__W16__S | 96 | 483 971 | 4 / 16 / 16 | 10.19 | 10.95 | +7% | 10.88–11.14 | 14.8 | 0.31 | 29 s | 0.33 | 0.030 |
| TRANSFORMER__W16__L | 200 | 1 988 227 | 4 / 16 / 16 | 11.46 | 10.24 | -11% | 10.23–10.31 | 14.7 | 0.42 | 27 s | 0.69 | 0.042 |
| TRANSFORMER__W32__S | 96 | 485 507 | 4 / 32 / 32 | 14.94 | 13.58 | -9% | 13.57–13.62 | 17.5 | 0.45 | 36 s | 0.83 | 0.030 |
| TRANSFORMER__W32__L | 200 | 1 991 427 | 4 / 32 / 32 | 22.10 | 21.16 | -4% | 21.13–21.19 | 21.9 | 0.66 | 56 s | 1.58 | 0.042 |
| TRANSFORMER__W64__S | 96 | 488 579 | 4 / 64 / 64 | 31.39 | 30.30 | -3% | 30.28–30.30 | 30.6 | 0.84 | 80 s | 1.55 | 0.023 |
| TRANSFORMER__W64__L | 200 | 1 997 827 | 4 / 64 / 64 | 49.88 | 48.84 | -2% | 48.82–48.99 | 49.4 | 1.23 | 130 s | 3.02 | 0.044 |

Epoka szacowana = ms/krok × 2625 × k_epoch (k_epoch = 1,010: pełna epoka / szacunek z mikrobenchmarku dla TCN W64 L).
Pierwsze kroki (cold, z inicjalizacją cuDNN / alokatora) są o ≤ 4 ms dłuższe tylko dla Transformera.

## 6. Sprawdzone bez zysku / niewdrożone

| | wynik |
|---|---|
| `cudnn.benchmark = True` | TCN W64 L 14,88 → 14,68 ms, GRU W64 L 12,07 → 12,19 ms: w szumie, nie włączono |
| fused AdamW bez usunięcia synchronizacji (sync_fused) | −2…−15 %, część zysku device_fused; samodzielnie nie stosowany |
| `torch.compile` / CUDA graphs (redukcja ≈ 690 launchy/krok) | **nie zmierzone**: brak Tritona w `.venv-nn` (Windows); instalacja zmienia działające środowisko — decyzja użytkownika. Największy potencjalny zysk dla małych modeli (MLP, GRU W16, TCN W16) |
| bf16 w walidacji | nie: zmienia arytmetykę J (walidacja fp32 bez TF32, 4 % epoki) |
| mniejsza walidacja / podpróbka / większy batch | wykluczone instrukcją (zmiana eksperymentu) |
| DataLoader z workerami | nie dotyczy: dane na GPU |

## 7. Stan

Zmienione / nowe: `market_only/es.py` (trener z early stoppingiem i krokiem device_fused), `folds.py`,
`expanding.py`, `profile_es.py`, `plan_es.py`, `nets.TokenTransformerEncoder`; `train.fit` (protokół v1) bez zmian.
Backend uczenia: CUDA (RTX 4060), bf16 autocast forwardu, fused AdamW; walidacja fp32 bez TF32. GPU zweryfikowane
rzeczywistym pomiarem; ścieżka CPU (sync_foreach) testowana na CPU.
