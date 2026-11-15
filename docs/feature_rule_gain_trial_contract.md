# Kontrakt: próba metryki „zysk reguły-świadka” na 72 konfiguracjach (`feature_rule_gain_trial_v1`)

Stan: 2026-11-15. Instrukcja `TRILEVELOPTTRADER_PROBA_METRYKI_NA_72_KONFIGURACJACH.md`. Config:
[`configs/feature_rule_gain_trial_v1.json`](../configs/feature_rule_gain_trial_v1.json) (zapisany przed wynikami).
Kod: `src/trilevel_v1/featgen/rwg.py` (silnik = port prototypu), `rwg_ref.py` (odtworzenie prototypu),
`rwg_adapter.py` (adapter rynkowy), `rwg_real.py` (plan, bank, kontrole, powtórzenia), `rwg_costs.py`,
`rwg_report.py`, sterownik `run_rwg.py` / `scripts/run_feature_rule_gain_trial.ps1`. Referencja (bez zmian, sumy
SHA-256 sprawdzane): `tests/data/rwg_prototype/`. Testy: `tests/test_feature_rule_gain_trial.py`. Raport:
[`reports/feature_rule_gain_trial_72_20261115.md`](../reports/feature_rule_gain_trial_72_20261115.md).

**Status:** próba narzędzia pomiarowego na wspólnej, zamrożonej puli. Nie jest to metryka produkcyjna; bez TPE,
sekwencyjnego wyboru cech, Studentów i kampanii 216 nauczycieli; sterownik v5 i jego artefakty bez zmian; nic nie
jest wybierane.

## 1. Decyzje użytkownika (z instrukcji)

- Referencją jest `proba_repo.py` z `enriched=True` (archiwum SHA-256 `1e70759c…9391`).
- Generator **może** dostać dodatni wynik za udostępnienie w użytecznej postaci zależności wyliczalnej z BASE+.
  Kontrole z funkcji BASE+ pokazują skalę tego efektu: nie odejmujemy ich wyniku, nie stawiamy na nim progu i nie
  odrzucamy z tego powodu metody ani konfiguracji. Osobnym problemem byłoby systematyczne nagradzanie szumu.
- Wejścia: naprawione minuty, `base-2.1-mc`, seed naprawy 37; nauczyciele `f0.25_h0` i `funl_h0` (τ = 0,001, W = 15);
  trzy zapisane konteksty każdego (25 / 73 / 149 i 25 / 81 / 149 kolumn); pula 24 MA + 24 ADX + 24 RP z poprzedniego
  planu (`1f2f842ed84aacac`); ta sama maska, rozgrzewka i granica developmentu 2026-08-01.
- Próba główna: pięć foldów banku, seed próbkowania 37, zapisane indeksy; trening posortowany po czasie, pierwsza
  połowa = szukanie reguły, druga = oszacowania z X (dwie równe części w czasie); większa próba zachowuje proporcje.
- Trzy przesunięcia z planu; `wynik = G0 − max(0, G1, G2, G3)` raz, po agregacji minut wszystkich foldów.
- Powtarzalność: zapisany podzbiór 18 konfiguracji, seedy 38 i 39 oraz większa zapisana próba (seed 37).

Szczegóły wykonawcze poniżej (adapter, kontrole, reguły remisów) zostały zapisane w configu przed wynikami jako
wartości tej jednej próby (`execution_values_20261115`) — nie są wcześniejszymi decyzjami użytkownika ani optimum.

## 2. Metoda `rule_witness_gain_v1` (silnik `rwg-1.0`)

X = aktualny BASE+, Z = cały blok jednej konfiguracji (jedna ocena niezależnie od liczby kolumn), q = masy
FLAT / LONG / SHORT. W foldzie trzy grupy wierszy w kolejności czasu: **a** (szukanie reguły), **b** (oszacowania,
dzielone na b_fit | b_check), **c** (walidacja).

1. Na **a**: znaki X względem median, projekt `[1, sign(X), tanh(X), tanh(X² − 1)]` + 16 interakcji znaków X–X o
   największej sile względem q (wybór na a); reszty q po ridge (0,001 · n). Kandydaci na regułę r ∈ {−1, +1}: znak
   jednej kolumny Z (próg = mediana a; gdy mediana = maksimum, środek zakresu), znak Z × znak X, znak Z × znak Z.
   Statystyka `Σ_klas v² / (π + 1e-4)` (v = średnia reszty × reguła), wybór pierwszego maksimum. Amplituda klasy
   `a_c = clip(v_c / (π_c + 1e-4), ±0,8)`.
2. Na **b**: `m(X)` = ridge q na całym b; `h(X)` = ridge reguły na całym b; porównanie na b_check modelu ridge
   (dopasowanego na b_fit) z rekonstrukcją po jednej kolumnie X w 64 przedziałach kwantylowych b_fit (średnie
   z pseudoliczbą 2): gdy najlepsza kolumna ma mniejszy błąd, h = jej średnie binowe. Osłabienie amplitudy:
   `a ← a · min(1, min(błąd_ridge, błąd_bin) / var(r na b_check))`.
3. Na **c**: `g = Σ_klas [q · log1p(t) − m · t − (q − m) · h]`, `t = a · r`. Ujemne wartości zostają.

Wynik to średni przyrost tej statystyki w natach na ocenianą minutę. **Nie** jest zmierzonym spadkiem
cross-entropy Studenta, procentem poprawy ani dokładną ilością nowej informacji (granica wariacyjna typu
Nguyen–Wainwright–Jordan z oszacowanymi średnimi może przekroczyć prawdziwą informację).

Port odtwarza referencję wyrażenie po wyrażeniu, z tą samą obsługą remisów; różni się tylko układem wierszy
(dostaje a / b / c bezpośrednio). Warunek startu części rynkowej: `run_rwg --reference` = zgodność na wszystkich
111 przypadkach referencji (2 skrypty, 3 seedy) w tolerancji 1e-12 i identyczne reguły / źródło h.

## 3. Adapter rynkowy `rwg-adapter-1.0` (wersjonowany osobno od wzoru)

Parametry wyłącznie z części **a** foldu, zamrożone przed b i c; ta sama reguła dla kolumny w X i w Z:

- ciągłe: `(x − mediana) / IQR` skończonych wartości a; IQR = 0 → odchylenie standardowe; nadal 0 → 1; brak → 0;
- wskaźnik braku 0 / 1 (`nazwa#miss`), gdy w a kolumna ma i braki, i wartości;
- kolumna bez żadnej wartości w a: usunięta (bez wartości i wskaźnika);
- nowy brak w kolumnie bez wskaźnika (b, c, przesunięte Z): 0 (= mediana a), zliczany w rekordzie; bez
  ponownego dopasowania, bez usuwania wierszy;
- `day_of_week`: po jednej kolumnie 0 / 1 na poziom widziany w a; nieznany poziom → zera;
- zakodowana kolumna bez dwóch różnych wartości w a jest usuwana (w X i w Z). Blok bez pozostałej kolumny
  (pusty lub bez zmienności w a, także we wskaźnikach) dostaje dokładnie 0 (`EMPTY_Z` / `NO_TRAIN_VARIATION`) —
  dlatego reguła „stała × X” nie może zostać wybrana jako wkład generatora.

## 4. Próbki, przesunięcia, agregacja

- Foldy, maska, próbki i przesunięcia z planu `1f2f842ed84aacac` (`samples.npz`), sprawdzane z manifestami (klucz
  danych, hash maski, sha próbek, liczby kolumn kontekstów, pula 24 / 24 / 24). Próba główna 8 192 → 4 096 +
  (2 048 + 2 048), walidacja 2 048; większa 32 768 → 16 384 + (8 192 + 8 192), walidacja 8 192.
- Przesunięcie: cały Z z brakami kołowo w pełnym bloku kalendarzowym walidacji, potem pobranie ocenianych minut;
  X, q, progi, amplitudy, m i h bez zmian; wartość reguły (także interakcja z X odbiorcy) liczona od nowa.
- `G_j = Σ_foldy Σ_minuty g / liczba minut` (j = 0 prawdziwe, 1..3 przesunięte); `wynik = G_0 − max(0, G_1, G_2, G_3)`.
- Każdy kandydat w danym nauczycielu / kontekście / foldzie startuje z identycznego BASE+ i tych samych minut.

## 5. Zakres obliczeń

| Część | Liczba ocen | Uwagi |
|---|---|---|
| główna | 432 konfiguracje (72 × 2 × 3), 2 160 ocen foldów, 8 640 wartości | bank `main` |
| powtórzenia | 3 × 108 (18 konfiguracji × 6 bloków) | seedy 38, 39, większa próba |
| funkcje BASE+ | 192 (4 konstrukcje × 8 losowań × 6 bloków) | kopia, kwadrat, iloczyn 2 i 3 znaków |
| szum | 1 296 (3 procesy × 3 szerokości × 24 bloki × 6) | iid, AR(1) 0,98, AR(1) półokres 1 dzień |
| szerokość | 324 (3 stałe konfiguracje × (2 powielenia + 2 dopełnienia × 8) × 6) | |
| składniki kontekstu | 69 ((10 + 13) × 3) | konfiguracje już obecne w BASE+ szerszych kontekstów |
| referencja syntetyczna | 111 przypadków | prototyp = port |

Kontrole i powtórzenia są raportowane osobno; kontrole funkcji BASE+ nie są progiem ani korektą wyniku.

## 6. Artefakty

`data/results/featgen/rule_gain_trial/` (poza Git): `plan.json` (przed pierwszą oceną), `bank/<wariant>.jsonl`
(wznawialny; rekord = nauczyciel / kontekst / pozycja z sumami foldów i przesunięć, regułą, amplitudą),
`timing/prep.jsonl`, `reference.json`, `costs.json`, `checks.json`, `logs/`. Małe tabele: `reports/rule_gain_trial/`.

## 7. Granice

Bez TPE / GA / wyszukiwania, bez sekwencyjnej selekcji, bez Studentów, Oracle'i, target engineering i księgowości;
dane po 2026-08-01 poza eksperymentem; wyniki A / B / v5 tylko jako tło (zgodność kolejności w rodzinie, nigdy
odejmowanie wyników różnych metod). Ewentualny pilot selekcji na tej metryce wymaga osobnej decyzji użytkownika.
