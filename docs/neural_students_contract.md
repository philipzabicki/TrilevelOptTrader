# Mocni Studenci neuronowi dla f4_h120 (kontrakt, 2026-11-11)

> **Adnotacja 2026-11-12:** status `COMPLETE_NO_SIGNAL` dotyczy historycznego protokołu zależnego od konta i ograniczeń nauczyciela (8 kolumn konta w głowie, CE maskowana osiągalnością, wsparcie bez minut wymuszonego KEEP, wykonanie z K / h_min / maskami). Nie ocenia wersji rynkowej `market_only_position_v1` ([docs/student_market_only_contract.md](../docs/student_market_only_contract.md)); ranking architektur z tej kampanii nie jest przenoszony jako potwierdzony zwycięzca. Wyniki pozostają bez zmian.

Instrukcja `TRILEVELOPTTRADER_NEURAL_STUDENTS_F4_H120_20261111.md`. Config (zamrożony przed wynikami):
[`configs/neural_students_f4_h120_20261111.json`](../configs/neural_students_f4_h120_20261111.json). Kod:
`src/trilevel_v1/students/neural/` — `data.py` (kontekst, tabela akcji, zbiór uczący, preprocessing), `prep.py`
(siatki, referencje, kontrole), `nets.py` (architektury), `train.py` (trening, kodowanie), `exec.py` (replay na własnym
koncie, głowa Numba), `evaluate.py` (sprawdzenie natywne, metryki), `controls.py` (LightGBM-15, stałe), `stages.py`
(plan, etapy A/B, wybór), `campaign.py` (CLI), `report.py`. Testy `tests/test_neural_students.py`. Skrypt
`scripts/run_neural_students.ps1`. Środowisko: osobne `.venv-nn` (PyTorch 2.14.1+cu130, `requirements-nn.lock.txt`).
Wyniki (poza gitem) `data/results/students/neural_f4_h120/<campaign_id>/`. Raport
[`reports/neural_students_f4_h120_20261111.md`](../reports/neural_students_f4_h120_20261111.md).

## 1. Zakres i zmiana zakresu

- Nowa, osobno identyfikowana kampania zlecona przez użytkownika po zamknięciu serii targetów / imitacji statusem
  `CLOSED_NO_REPAIR`. Tamta seria (b686c9f350af, b804298894fa) pozostaje zamknięta; jej runy i zegary nie są
  wznawiane. Ograniczenie do dwóch fitów i zakaz większych modeli dotyczyły tamtego zadania.
- Jeden Oracle: **f4_h120** (f = 4, h_min = 120). Bez optymalizacji f, h_min, ε, kosztów, reguły optimum; bez
  innych Oracle'i, frontu Pareto, live tradingu, zleceń.
- Cztery rodziny × okna (10 struktur) × 2 rozmiary × 3 targety: **60 fitów selekcyjnych** (seed 37) z checkpointami
  3 / 6 / 12 (180 ocen walidacyjnych) + **36 fitów końcowych** (12 par × seedy 37, 38, 39). Bez HPO, dodatkowych
  okien, LSTM, Mamby, ensemble, kolejnych rozmiarów, temperatur, DAgger / RL po obejrzeniu wyników.
- Liczby prób i nastawy poniżej są decyzjami wykonawczymi instrukcji, nie dawnymi ustaleniami użytkownika.

## 2. Okresy, referencje, K

UTC, `[start, end)`. Siatka minutowa ciągła (wiersz = minuta; luki = wiersze `valid = False`).

| Rola | Zakres | Referencja | K |
| --- | --- | --- | --- |
| Rozgrzewka cech | pierwsze 43 200 minut | — (nigdy w stracie) | — |
| Trening selekcyjny | [2025-04-21 10:48, 2026-06-01) | **nowa** `ref_selection` na [2025-03-22 10:48, 2026-06-01) + **nowa** tabela akcji | 1742 |
| Walidacja rozwojowa | [2026-06-01, 2026-08-01) | **nowa** `ref_validation` (FLAT / 10 000) | 244 |
| Pełny development | [2025-04-21 10:48, 2026-08-01) | v2 `ref_calibration_f4_h120` + `targets_f4_h120` (reuse, klucz 6216a67952f4dea9) | 1986 |
| Benchmark | [2026-08-01, 2026-11-03) | v2 `ref_eval_f4_h120` (reuse) | 376 |

K = floor(f·D), D = długość okresu w dniach (`oracle_family.K_of`), nigdy z liczby zrealizowanych transakcji;
K jest budżetem całego okresu. Targety treningu selekcyjnego pochodzą wyłącznie z referencji kończącej się
1 czerwca (nigdy wycinane z calibration do 1 sierpnia). Tabela selekcyjna: ten sam dokładny solver (`oracle_bnb`
na granicach `oracle_relaxed`, ustawienia nauczyciela v2), komplet ocen legalnych akcji na stanach referencji,
kontrola 8 ścieżek replayem. Walidacja i benchmark: tylko ścieżki referencyjne (J / F1).

Sierpień–listopad był oglądany (v1, v2, własne stany, pilot targetów, ostatni test M1): dozwolony benchmark, nie
ślepy holdout; nie wybiera architektury, okna, targetu, checkpointu, temperatury, progów ani seeda. Walidacja jest
**rozwojowa**: zamrożony BASE+ f4_h120 wybrano w kampanii d511f4fafd7e na developmencie obejmującym czerwiec / lipiec.

## 3. Cechy, preprocessing, kontekst

- Wejście rynkowe: zamrożony BASE+ f4_h120 (57 kolumn: 15 BASE, VP 36 = 4 horyzonty, ADX 5, KC 1), stany ciągłe przez
  1 czerwca i 1 sierpnia (bez resetu), okres benchmarku z zapisanych stanów końca developmentu. Bez ponownego fitu,
  nowych generatorów, ramienia BASE ani danych zewnętrznych.
- Preprocessing (jeden dla wszystkich architektur): ±inf → brak; mediana skończonych wartości unikalnych wierszy
  rynku `[warm, koniec horyzontu)` (cała kolumna pusta → 0); średnia / odchylenie po imputacji z tych samych wierszy;
  odchylenie 0 lub nieskończone → skala 1. Bez przycinania, winsoryzacji, bfill, interpolacji. Osobno dla horyzontu
  selekcyjnego i pełnego (refit). Kolejność kolumn, parametry i hash w `prep/preprocessing_<h>.json`. Maska braków
  nie jest dodawana: brakujące wiersze to minuty luk danych (405 z 671 832 wierszy okresu treningowego).
- Kontekst (8 kolumn, jedna funkcja njit `data.ctx_fill` w treningu i replayu): is_long, is_short,
  log1p(t + 1 − entry), max(0, entry + h − (t + 1)) / h_min, (K − used) / K, log1p(ctx_budget_rate) z
  `ctx_budget_rate = (K − used) / max((n − t) / 1440, 1 / 1440)`, (n − t) / n, side·log(close_ffill[t] / open[entry])
  (FLAT → 0 dla pozycji zależnych od wejścia). Ekspozycja q·mark / equity nie jest kolumną: przy zasadzie 1× przy
  otwarciu jest funkcją strony i zwrotu pozycji. Bez cash / q, trade_id, przyszłości, Q, optimum, ε, pozycji
  nauczyciela. W treningu kontekst ze stanu referencji przed decyzją t; w replayu wyłącznie z własnego konta.

## 4. Targety i wsparcie

A(s, a) = Q_log(s, a) − Q_log(s, KEEP), A(s, KEEP) = 0. Wsparcie (wspólne, waga minuty 1): wiersze decyzyjne
t ∈ [warm, L − 1] z ≥ 1 legalną alternatywą dla KEEP i dokładną wartością każdej legalnej akcji. Minuty wymuszonego
KEEP: poza stratą (liczba i udział raportowane), w replayu i metrykach. Brak Q nigdy nie jest zerem; wiersz
kwalifikujący się z niedokładną wartością → lista `TECHNICAL_INCOMPLETE`.

- **T1_POSITION**: klasa strony referencji po fillu decyzji z close t na open t + 1 (wiersz t + 1); CE maskowana do
  stron osiągalnych (własna = KEEP + strony legalnych akcji). Target poza zestawem osiągalnym = błąd kontraktu.
- **T2_ADVANTAGE**: regresja A legalnych CLOSE / TO_LONG / TO_SHORT; strata = średnia po minutach z MSE po legalnych
  alternatywach A / s, `s = sqrt(mean_t mean_legal A²)` z treningu (s = 1 i flaga, gdy wszystkie zero); raport także
  w skali oryginalnej. Polityka: argmax {KEEP = 0, legalne przewidywania}.
- **T3_SOFT_PREFERENCE**: p ∝ exp(−(max_b A − A(a)) / (τ·s)), τ = 1 (zamrożone), KEEP w rozkładzie, nielegalne masa 0;
  strata KL(p_oracle ‖ p_student). Polityka: deterministyczny argmax legalnych logitów.
- Remisy: KEEP (własna strona), potem CLOSE, TO_LONG, TO_SHORT (T1: FLAT, LONG, SHORT). Bez progów, histerezy,
  pacingu. Koszty są już w Q; ledger nalicza rzeczywiste koszty wykonania.

## 5. Architektury

`z = encoder(X[t−L+1..t])` (tylko rynek), `scores = head(concat(z, context))`; głowa wspólnej konstrukcji
`Linear(128 + 8, 128) → GELU → Dropout 0,1 → Linear(128, 3|4)`. Szerokości dobrane wyłącznie z liczby parametrów
(`nets.size_config`, cel S 0,5 mln / L 2 mln, ±25%), głębokość stała w rodzinie:

| Rodzina | Okna | Konstrukcja | S | L |
| --- | --- | --- | --- | --- |
| MLP | 1 | 4 bloki residualne pre-LN (ekspansja 2) | W 168 / 505 k | W 344 / 1,98 M |
| TCN | 64 / 256 / 1024 | B = 5 / 7 / 9 bloków po 2 przyczynowe konwolucje (k = 3, dylatacje 1..2^(B−1), RF 125 / 509 / 2045), LN po kanałach każdego kroku | C 120 / 104 / 96 | C 256 / 216 / 192 |
| GRU | 64 / 256 / 1024 | 2 warstwy, stan zerowy dla każdego okna, odczyt końca | H 216 / 506 k | H 456 / 2,03 M |
| PATCH_TRANSFORMER | 64 / 256 / 1024 | fragmenty 16 minut (ostatni kończy się w t), wspólna projekcja, pozycje uczone, 4 bloki pre-LN, 8 głów, FF 4D, maska przyczynowa i paddingu, odczyt ostatniego tokenu | D 88 | D 192 |

Rzeczywiste liczby parametrów i FLOP okna są w planie (`plan.json`) i raporcie; równa liczba parametrów nie oznacza
równej mocy obliczeniowej. TCN liczy wyjście ostatniego kroku na kracie kroku 2^b od końca (niedylatowane konwolucje
na podciągu) — wynik równy jawnemu obliczeniu dylatowanemu (test, 1e-12), ~4,6× szybciej. Bloki Transformera
konstruowane osobno i jawnie inicjalizowane. Dropout tylko w treningu (ewaluacja: `eval()` / `inference_mode`).
Bez augmentacji, kasowania fragmentów, syntetycznych cen.

## 6. Trening

AdamW (lr 3e-4, wd 1e-4), liniowy warmup 5% planowanych kroków, cosine do 3e-6 na końcu 12 przejść, clip 1, partia
efektywna 256 minut (ostatnia partia przejścia = reszta), mikropartie z akumulacją (OOM → połowa mikropartii, ten sam
krok), bf16 autocast dla przejścia w przód, straty / logsumexp / redukcje w float32, bez GradScalera, krok z
nieskończoną normą gradientu pomijany i liczony. Permutacja przejścia e: `default_rng([seed, e])` na wierszach
wsparcia (wspólna dla architektur / targetów tego seeda i horyzontu). Każde przejście = wszystkie minuty wsparcia.
Checkpointy 3 / 6 / 12; `last.pt` po każdym przejściu (model, optymalizator, krok, RNG, krzywe) — wznowienie od
ostatniego pełnego przejścia. Diagnostyka: strata co 50 kroków, normy gradientu, lr, przepustowość, VRAM, strata
stałej podpróby 8192 wierszy w trybie train / eval przy checkpointach. Cechy całego okresu jednorazowo na GPU
(float32), okna z indeksów (nigdy tensor N × 1024 × F). Etap B: od zera na pełnym developmencie (preprocessing i s
od nowa), harmonogram 12-przejściowy, trening kończy się po wybranym przejściu (wagi tego przejścia nie zależą od
późniejszych).

## 7. Replay i sprawdzenie natywne

1. Encoder w eval, float32 (bez TF32), jawne okna, partiami → `z` wierszy decyzyjnych okresu (nie zależy od decyzji).
2. `exec.run_student` (Numba): legalność, fille i konto identyczne z `tp_exec._run_core` (`_open_reason` / `_qty`),
   kontekst z własnego konta, głowa w float64; fill na open t + 1; `mtm_v2` (bez zamknięcia na końcu i fikcyjnej
   prowizji); w replayu treningowym wiersze t < warm wymuszone KEEP, start FLAT / 10 000, K_cal bez przeliczania.
3. Sprawdzenie natywne: głowa PyTorch float64 (LightGBM `Booster` dla drzew) na każdym ocenianym (z, kontekst)
   trajektorii daje te same akcje; przy pierwszej niezgodności akcja natywna jest wymuszana i replay powtarzany
   (liczba wymuszeń, maks. różnica score i luki remisów zapisane). Cache embeddingu nie jest cachem decyzji.
4. Księgowanie `replay.py` (mtm_v2), kontrola gotówki kernela, K, h_min, brak fillu terminalnego.

## 8. Metryki i wybór

`tp_metrics.imitation` (bez zmian): J = 0,5·L_position + 0,5·(1 − F1_TOL5) na każdej minucie [r0, L], strony po
fillach na open tej minuty, dopasowanie jeden-do-jednego per typ przejścia (EXACT, TOL5). Raport: składniki J,
dokładność minut, recall i macierz pomyłek, P/R/F1 EXACT i TOL5, trafione / pominięte / dodatkowe per typ, otwarcia /
wyjścia / odwrócenia, zużycie K, czas wyczerpania i udział FLAT po nim, PnL, equity, MDD, opłaty, funding, obrót,
ekspozycja, miesiące jednego ciągłego konta.

Wybór (etap A): w każdej z 12 par (rodzina × target) rozmiar, okno i checkpoint o najniższym J walidacji; remisy:
niższe L_position, wyższe F1_TOL5, mniej parametrów, krótsze okno, wcześniejszy checkpoint, identyfikator. Nigdy
PnL. Główny kandydat = najniższe J walidacji spośród 12 (ta sama kolejność). Kontrola L = 1 = najniższe J walidacji
spośród LightGBM-15 T1 / T2 (horyzont selekcyjny) i stałych FLAT / LONG / SHORT; jej odpowiednik na pełnym
developmencie na benchmarku. `selection.json` (z sha256) zapisywany przed jakimkolwiek replayem benchmarku (kontrola
braku plików benchmarku przy zamrożeniu).

Reguła sygnału (przed benchmarkiem): `COMPLETE_WITH_SIGNAL` ⇔ mediana J benchmarku trzech seedów głównego kandydata
≤ J kontroli − 0,02, oba składniki mediany nie gorsze (1e-12) i w ≥ 2 z 3 seedów J niższe od kontroli oraz trafienia
TOL5 > 0. Inaczej `COMPLETE_NO_SIGNAL`; brak obowiązkowych porównań → `TECHNICAL_INCOMPLETE`. Żaden status nie
rozszerza kampanii.

## 9. Kontrole

Stałe FLAT / LONG / SHORT (przez wspólny wykonawca; stały LONG / SHORT = jedno otwarcie i utrzymanie), LightGBM-15
(15 liści, max_depth 4, 500 iteracji, lr 0,03, min_data_in_leaf 1000, λ2 10, max_bin 63, seed 37, deterministyczny CPU)
na BASE+ (surowe, natywne braki) + 8 kolumn kontekstu: T1 multiclass (polityka maskowana), T2 trzy regresje (wiersze
legalne, target A / s, waga 1 / liczba alternatyw minuty) — na horyzoncie selekcyjnym (walidacja) i pełnym
(benchmark, replay treningowy). Zapisane M1_POSITION, M1_POSITION_BUDGET, L2_SAVED (b804298894fa) tylko na benchmarku
jako tło (inny protokół wsparcia / wag); ich replay treningowy obejmuje czerwiec–lipiec, więc nie jest porównywalną
kontrolą walidacji.

## 10. Testy i wykonanie

`tests/test_neural_students.py` (12 grup instrukcji §15): close t / open t + 1; przyszłość nie zmienia score (okna,
encoder, normalizacja); preprocessing tylko z własnych wierszy; wsparcie / maski / KEEP = 0 / kompletność; znany
wektor Q (regresja, softmax, bliski remis, zła akcja, brak normalizacji po nielegalnych); legalność z własnego konta
(budżet, hold, FLAT, granica) i mtm_v2; jedno konto bez resetu; brak wpływu ukrytego stanu Oracle'a; TCN krata =
jawne obliczenie, GRU bez pamięci sprzed okna, maski Transformera; głowa Numba = natywna float64 i identyczne
remisy; zapis / wznowienie; benchmark nie wpływa na wybór.

Bez globalnego limitu minut i automatycznego zabijania poprawnie działającego treningu; koszt ogranicza skończona
siatka, 12 przejść, reuse i wydajność. Jeden ciężki trening GPU naraz. Zmiana kodu / configu po zamrożeniu planu =
odmowa (nowa kampania). Naprawa błędu technicznego unieważnia zależne wyniki z zachowaniem historii; nie jest nową
próbą wyboru.
