# Kontrakt: eksperymentalne porównanie ocen przyrostu cech (`feature_metric_comparison_v1`)

Stan: 2026-11-14. Instrukcja `TRILEVELOPTTRADER_NAPRAWA_LUK_POROWNANIE_METRYK_20261114.md` v1 (§7–§16).
Config: [`configs/feature_metric_comparison_v1.json`](../configs/feature_metric_comparison_v1.json). Kod:
`src/trilevel_v1/featgen/mcmp.py` (silnik), `mcmp_synth.py` (kontrole ze znaną odpowiedzią), `mcmp_real.py` (pula,
konteksty, warianty, bank), `mcmp_scaling.py` (pełny fold 5), `mcmp_report.py`, sterownik `run_mcmp.py` /
`scripts/run_gap_repair_metric_comparison.ps1`. Raport:
[`reports/feature_metric_comparison_20261114.md`](../reports/feature_metric_comparison_20261114.md).

**Status:** etap sprawdzenia narzędzia pomiarowego. Żadna nowa metryka nie jest produkcyjna; domyślny sterownik
kampanii v5 (`run_feature_selection_soft.ps1`) nie jest przepięty; brak TPE / GA / wyszukiwania, brak pełnej
sekwencji 36 study i kampanii 216; Studenci, Oracle'e, target engineering, księgowość — bez zmian.

## 1. Co mierzymy

X = aktualny BASE+ (kontekst), Z = cały blok jednej konfiguracji generatora, q = zapisane masy FLAT / LONG / SHORT.
Cel idealny: `I(Y; Z | X)` dla klasy Y o masach q (bez losowania Y i bez argmax) — nie MI z ciągłym wektorem q.
Raport rozdziela: przyrost informacji po X, łatwość wykorzystania przez estymator, powtarzalność w czasie. Żadna
z metod nie jest „bezmodelowa” ani nie jest dokładnym CMI.

## 2. Wspólne elementy

- Foldy v5 (30 dni rozgrzewki, 6 bloków × 111 972 min, expanding k = 1..5), nauczyciele `f0.25_h0__tau0.001__W15__tev2`
  i `funl_h0__tau0.001__W15__tev2` (loader `soft_targets`, `label_dependency_end` 2026-08-01), maska v5
  (`in_support` & skończone q & oryginalnie poprawna świeca w minucie decyzji), wejście `base-2.1-mc` (seed naprawy 37).
- Próbki: do 8 192 train i 2 048 walidacji na fold, warstwowo równomiernie w czasie, ziarno z {seed, nauczyciel, fold,
  część, rozmiar}; te same indeksy dla konfiguracji, kontekstów i metod (`samples.npz`, zapisane przed wynikami).
- Przesunięcia: 3 na fold (`metric5.fold_shifts`, 10–90% długości bloku), materiał {nauczyciel, kontekst, fold};
  wspólne dla A, B i v5; cały blok Z (z brakami) kołowo na pełnej siatce bloku przed pobraniem wierszy; X, q, maska
  bez przesunięcia; bez ponownego dopasowania na przesunięciu. Puste Z (lub bez niestałej kolumny train) = score 0.
- Kodowanie (A i B): rangi środkowe train (poza zakresem 0 / 1), braki → 0,5 + techniczny wskaźnik braku,
  `day_of_week` one-hot, każda kolumna skalowana do jednostkowej średniej kwadratowej odległości par train,
  d²_X = średnia po niestałych kolumnach X, d²_[X,Z] = 0,5 d²_X + 0,5 d²_Z.

## 3. Metoda A — `soft_knn_loggain_v1`

k = 128 najbliższych wierszy train (dokładne odległości float64, Numba), remisy na d_k z ułamkową wagą,
`p_c = (Σ_w q_ic + α π_c)/(Σ_w Σ_d q_id + α)`, α = 1, π z pseudoliczbą 0,5. L_X i L_XZj = sumy walidacyjnej CE po
pięciu foldach; `s_j = (L_X − L_XZj)/L_X`, `score_A = s_0 − max(0, s_1, s_2, s_3)`; L_X = 0 → `LX_ZERO`. Wrażliwość
k = 32 / 512 na podzbiorze. Nieparametryczny estymator prawdopodobieństw — przybliżenie warunkowego spadku CE.

## 4. Metoda B — `conditional_kernel_soft_v1`

Φ = [liniowe współrzędne X, 128 losowych cech Fouriera X] (standaryzacja i środek z train), ψ = 32 losowe cechy
wspólnego [X, Z]; szerokości = mediana dodatnich odległości 2 000 par train; ridge λ = 1e-3 · tr(ΦᵀΦ)/p. Reszty q i ψ
po Φ (dopasowanie na train), na walidacji `T = ‖cov(R_ψ, R_q)‖²_F / (s_ψ s_q)` (s = średni kwadrat normy reszt
train), foldy ważone liczbą minut, `score_B = T_0 − max(0, T_1, T_2, T_3)`; s = 0 → `NO_VARIATION`. Wrażliwość 64 / 256,
16 / 64, 1e-4 / 1e-2 pojedynczo. Eksperymentalny score zależności — nie spadek CE, nie CMI, nie test istotności.

## 5. v5 (diagnostyka)

`metric5.Stage` bez zmian parametrów na tych samych próbkach i przesunięciach, tylko kontekst BASE25 (144 przypadki);
raportowane osobno F0, kontrola i kandydat. Mniejsza próba zmienia zachowanie v5 — nie odtwarza pilota v5.

## 6. Zakres obliczeń

Kontrole syntetyczne (36 864 wiersze, seedy 37 / 38 / 39, iid i AR(1) 0,98, X 5 / 25 / 75 / 150, 25 przypadków;
oczekiwane relacje zapisane przed wynikami). Pula 72 konfiguracji (24 MA / ADX / RP z planu wrażliwości v5,
odtworzona `sens5.plan`), 2 nauczycieli × 3 konteksty (BASE25; prefiksy sekwencji pilota najbliższe 75 i 150 kolumn,
przeliczone na naprawionym wejściu) = 432 przypadki na metodę. Podzbiór 18 (6 na rodzinę, wybór seedem 37 przed
wynikami): seedy 38 / 39, zmiany parametrów, próba 32 768 / 8 192, wejście naprawione seedami 38 / 39. Pełny fold 5
(pierwszy nauczyciel, największy kontekst, po jednej konfiguracji rodziny): B w całości, A po pomiarze i progu
zapisanym przed pomiarem (inaczej `NOT_RUN_COST`).

## 7. Ocena wyniku

Statusy rekomendacji: `RECOMMENDED_FOR_SMALL_SELECTION_PILOT`, `NEEDS_REVISION`, `NO_SUITABLE_METRIC_FOUND`.
Zgodność z v5 lub między metodami nie dowodzi poprawności; nie wybieramy metody po największym score ani liczbie
dodatnich ocen; brak progu 1e-4. „COMPLETE” oznacza wykonanie zakresu, nie dowód poprawności.
