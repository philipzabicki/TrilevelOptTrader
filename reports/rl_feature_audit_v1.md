# Audyt 354 predyktorów MLP v6 i TCN v2 (2026-11-30)

Audyt eksploracyjny danych wejściowych `rl_mlp_oracle_v6` i `rl_tcn_oracle_v2` (worktree `TrilevelOptTrader-mlp6`).
Nie zmieniono generatorów, zestawu cech, skalera ani modeli. Nie było treningu. Dane z okresu replayów
(sierpień–październik) odrzucono zaraz po dekompresji archiwum i nie weszły do żadnej statystyki.

Kod: `src/trilevel_v1/rl/feature_audit.py` (etapy `stats`, `corr`, `align`, `causal`, `repair`) i
`src/trilevel_v1/rl/feature_audit_figs.py` (wykresy i tabela per cecha). Wyniki: `reports/rl_feature_audit_v1/`.

## Podsumowanie liczbowe

| Kategoria | Próg (ustalony przed obejrzeniem statystyk) | Liczba cech |
| --- | --- | --- |
| Istotne braki | NaN > 0,1% wierszy treningu lub lipca | **6** (wszystkie `rp_c39589c79ba53959_*_center_dist`) |
| Jakiekolwiek braki po warm-upie | NaN > 0 w treningu lub lipcu | 24 (wszystkie kolumny RP `*_center_dist`) |
| ±inf | dowolny | 0 |
| Stałe / w całości brakujące | skaler: odchylenie 0 / brak wartości | 0 / 0 |
| Prawie stałe | najczęstsza wartość ≥ 99% albo ≤ 10 wartości | 1 (`day_of_week`, 7 wartości – legalna) |
| Skrajne po skalowaniu | ≥ 0,01% wierszy treningu z \|z\| > 10 | **155** (VP 95, RP 24, ADX 14, BASE25 10, MACD 5, CHAIKIN 5, KC 1, MA 1) |
| Pojedyncze \|z\| > 10 / \|z\| > 5 w treningu | ≥ 1 wiersz | 178 / 248 |
| Pojedyncze \|z\| > 10 w lipcu | ≥ 1 wiersz | 89 |
| Rzadkie skoki zawyżają odchylenie | 0,1% wierszy daje ≥ 50% sumy kwadratów albo sd ≥ 3·IQR/1,349 | 43 (VP 32, RP 9, CHAIKIN 2) |
| Drift lipiec vs trening | \|Δmediany\| > 0,5·IQR, iloraz IQR poza [0,5; 2] albo KS > 0,2 | **89** (RP 61, VP 26, BB 1, funding 1) |
| Zamrożenie | udział zmian w miesiącu < 25% udziału w treningu | 0 |
| Identyczne kolumny | surowo lub po skalerze | 0 |
| Grupy redundantne | składowe spójne grafu max(\|Pearson\|, \|Spearman\|) ≥ 0,95 na surowych danych | **26 grup / 66 cech** (≥ 0,99: 8 grup) |
| Korelacja powstała dopiero po imputacji | \|r\| ≥ 0,95 po skalerze i < 0,95 surowo | 0 par |

**Potwierdzone błędy danych źródłowych: nie znaleziono.** Siatka minut jest ciągła i bez duplikatów. 714 699 minut
pochodzi z obserwacji, 333 to minuty naprawione. Wzory BASE25 i HTF odtwarzają się z OHLCV. Generatory spełniają test uciętej historii.

**Potwierdzone elementy zależne od przyszłych danych.** Wynikają z protokołu lub decyzji, to nie błędy w kodzie
(szczegóły w sekcji 6):
1. naprawa MC v2 skalibrowana na całej historii łącznie z holdoutem: wpływa na 333 minuty i propaguje się przez stany generatorów;
2. t221 i t68 wybrano według wyniku Studenta na lipcu 2026-07-02…08-01. Ten okres jest walidacją i early stoppingiem v6 i TCN v2;
3. parametry generatorów dobrano na wierszach do 2026-06-02, ale z etykietami ścieżki Oracle’a pełnego developmentu;
4. etykiety t68 wyznaczono na całym developmencie (udokumentowane w configu v6).

**Nietypowe rozkłady z potwierdzoną przyczyną w kodzie** (sekcja 3):
- ADX wychodzi poza 0..100: licznik i mianownik mają różne wygładzacze;
- VP `log_density_ratio` ma podłogę `log(eps/curr)`;
- RP `all` nie ma zaniku, więc rośnie w czasie;
- imputacja medianą `center_dist` zastępuje „brak poziomu” typową odległością.

## 1. Źródło, hashe, podział

- Tabela: `TrilevelOptTrader-rl/data/rl/features2/features.npz`, schema `rl-features-2.0`, zbudowana 2026-11-24.
  SHA-256 pliku `1147e674ac7dd3ba…` jest zgodny z `meta.json` oraz z `features_sha256` w `plan.json` TCN v2,
  MLP v6 i TCN v1. Wiersze to 2025-03-22 10:48 … 2026-11-02 23:59. Development liczy 715 032 wiersze i kończy się 2026-07-31 23:59.
- Obie studie budują dane przez `mlp_oracle6.Context`: `mlp_oracle3.Data` → `mlp_oracle.FEAT_DIR`, domyślnie ta tabela.
  Skaler `scalers/train_before_july.json` jest identyczny w TCN v2, MLP v6, TCN v1 i `mlp_oracle_v6_tcn`:
  SHA-256 pliku `fbacfbb3…`, `prep.sha` `917c7021bf5d06e9`, 627 191 wierszy. Kolumny skalera mają kolejność `meta.json`.
  Każdy `train.json` (630 seedów TCN v2, 1054 MLP v6) zapisuje ten sam skaler. Configi mają dziś te same hashe co w planach.
- Ponowne dopasowanie `prep.fit` na wierszach treningu daje bitowo te same mediany, średnie, skale i sha.
  Funkcja `z_col` audytu odtwarza `prep.apply` bitowo.
- Spis 354 cech: `inventory.csv` (rodzina, generator, klucz, źródło, definicja, jednostka, interwał lub lookback, parametry).
  BASE25 to 25 kolumn. t221 dodaje 17 konfiguracji (137 kolumn), t68 – 16 konfiguracji (192 kolumny). Żadna
  konfiguracja nie jest wspólna dla obu triali.
- Podział jak w launcherze. Wiersz decyzji t należy do okresu minuty celu t + 1. Liczby zgadzają się z `data_counts.json`.

| Okres | Wiersze | Decyzje (UTC) | Cele t + 1 |
| --- | --- | --- | --- |
| warm-up (poza treningiem) | 0 … 43 199 | 2025-03-22 10:48 … 2025-04-21 10:47 | – |
| trening (i skaler) | 43 200 … 670 390 (627 191) | 2025-04-21 10:48 … 2026-06-30 23:58 | … 2026-06-30 23:59 |
| lipiec (walidacja CE) | 670 391 … 715 030 (44 640) | 2026-06-30 23:59 … 2026-07-31 23:58 | 2026-07-01 00:00 … 07-31 23:59 |

  Okna wejściowe sięgają wstecz w obrębie developmentu. Pierwsze okno lipcowe TCN o W = 360 zaczyna się 2026-06-30 18:00.
  Miesięczne podokresy treningu (2025-04 … 2026-06) wyznacza miesiąc minuty celu.

## 2. Braki

- Warm-up: najdłuższy początkowy brak ma `stoch_cfc9205b349ccd21_kd` – 8185 minut, do 2025-03-28 03:13.
  Wszystkie początkowe braki kończą się przed 43 200. Trening nie zawiera braków z warm-upu. Szczegóły: `leading_missing.csv`.
- Po warm-upie braki ma wyłącznie 24 kolumny RP `*_center_dist`. To 2470 wierszy z jakimkolwiek NaN, 436 epizodów
  (`missing_episodes.json`) i 14 grup równoczesnych braków (`co_missing_groups.json`). Pozostałe 330 cech nie ma ani jednego NaN.
  - Istotne (> 0,1%): `rp_c39589c79ba53959_{short,medium}_{support,resistance}_center_dist` oraz
    `…_{long,all}_resistance_center_dist`, od 0,103% do 0,184%. Najdłuższa luka trwa 269 minut i zaczyna się 2025-05-08 08:03.
    Kolumny resistance short, medium, long i all wypadają wtedy jednocześnie.
  - Lipiec: 5 kolumn, maks. 0,083% (`rp_2fe2893665903f2c_short_resistance_center_dist`, luka 16 minut).
  - Miesiące z największą liczbą brakujących komórek (miesiąc celu): 2025-05 (2017), 2025-07 (1214), 2025-10 (499), 2026-02 (371). Rozkład w czasie: `fig_missing_by_day.png`.
- Przyczynę zweryfikowano w `featgen/profiles.py`. `center_dist = Σ(d·s)/Σs` jest NaN, gdy w lokalnym oknie nie ma siły
  wsparcia lub oporu. Wtedy odpowiadające `support_below` i `resistance_above` wynoszą legalne 0. To brak strukturalny,
  bez związku z naprawionymi minutami: 0 z 2470 wierszy jest syntetycznych. Stan wejścia to zawsze `candle`.
  Zer pełniących funkcję braku implementacja nie ma. Żadna cecha nie ma ponad 30% zer.
- Imputacja: skaler zastępuje NaN medianą treningu, ok. 1,4 koszyka. Sieć dostaje więc w miejscu „brak poziomu w
  oknie” typową odległość i nie ma flagi braku. Imputowanych jest 0,10–0,18% wierszy treningu w 6 kolumnach.

![braki](rl_feature_audit_v1/fig_missing_by_day.png)

## 3. Rozkłady, skalowanie, anomalie

Pełna tabela per cecha × okres: `feature_period_stats.parquet` / `.csv` (17 okresów × 354 cechy).
Zawiera n, udziały NaN, ±inf i zer, liczbę unikalnych wartości, min/max, średnią, sd, medianę, IQR, percentyle
0,1…99,9, udział zmian, najdłuższe serie stałe i braków, ogon sumy kwadratów, a po skalerze udział imputacji,
percentyle z, liczby \|z\| > 5 i > 10 oraz timestamp maksymalnego \|z\|. Zbiorczo: `feature_summary.csv`, z flagami.

Największe anomalie (wartości przed i po skalerze, sąsiednie minuty w `anomaly_examples.json`):

| Cecha | UTC | Surowa → z | Przyczyna i weryfikacja |
| --- | --- | --- | --- |
| `adx_9adb17f5e72c56e1_d_plus_di` | 2025-05-04 22:36 | 158,94 → **248** (sąsiedzi −0,7…−2,1) | **Zweryfikowane w generatorze.** Świeca O 94 715, H 96 573, L 94 663, C 94 797, 1182 BTC i 2648 transakcji (10× więcej niż sąsiednie), pochodzi z obserwacji. +DM = 1803. KAMA(359) na +DM skacze do 149,8, a NW_COS(94) na TR tylko do 87,0. +DI wzrasta z 13,35 do 172,29. Knot wygląda na prawdziwy (bez zewnętrznego potwierdzenia). |
| wszystkie 4 konfiguracje ADX | trening | +DI lub −DI > 100 w 0,2–6,0% wierszy, −DI maks. 2907 (`714f8e23c1e0f8e0`) | Dokumentowana jednostka „0..100 pkt” obowiązuje tylko przy zgodnych wygładzaczach. Przestrzeń dopuszcza różne typy i okresy dla DM i TR. To odchylenie semantyki, nie błąd danych. |
| `vp_907cdc89d5e32f5a_all_log_density_ratio_to_current_bin_plus_2` | 2025-05-08 09:55 | −17,69 → **−220** (sąsiedzi −0,57 / −0,39) | Podłoga `log((0 + 1e-6)/(curr + 1e-6))`: pusty sąsiedni koszyk (krok `all` = 4 USD, horyzont bez zaniku) przy szybkim ruchu ceny. Wzór zweryfikowany w `profiles.py`. Ruch ceny jako przyczyna jest prawdopodobny. |
| VP `log_density_ratio` ogólnie | trening | 96 ze 120 kolumn ma wartości < −12. W `vp_907cdc89d5e32f5a_short_…_plus_8` takich wierszy jest 41,7% | Rozkład dwumodalny: klaster przy podłodze eps (≈ −21) i część „normalna”. Skaler przesuwa ten klaster na z ≈ −1,3…−1,5, a rzadkie przypadki w kolumnach o małym sd na \|z\| > 100. |
| `candle_range_relative`, `log_return_1m`, `rp_abacf59cf9a68ab8_short_support_center_dist` | 2025-10-10 21:15–21:21 | 0,0637 → 95,5; 0,0375 → 61,7; 42,78 → 184,5 | Rzeczywisty krach rynku 10 października 2025. Świece z obserwacji, wartości zgodne z OHLCV. |
| `chaikin_6e76e1e57de21647_osc_rel_diff` | 2026-01-01 20:43 | 205,3 → 105,3 | `osc / RMA(volume, 16)`. Mianownik maleje przy niskim wolumenie w Nowy Rok. Przyczyna prawdopodobna, wzór sprawdzony w `indicators.py`, przebieg wolumenu nie był analizowany. |
| `vp_907cdc89d5e32f5a_medium_current_bin_volume_share_of_local_window` | 2026-07-21 08:06 (lipiec) | 0,743 → 162 | Pojedyncza minuta, w której bieżący koszyk dominuje w oknie lokalnym. Ten sam mechanizm co powyżej. |
| `last_known_funding_rate` | lipiec | 77% wierszy = 1,25e-5 (IQR 0), seria 16 140 minut | **Zweryfikowane w źródle:** 744 godzinne rekordy lipca, 76,9% dokładnie 1,25e-5 (stopa bazowa), najdłuższa równa seria 269 h. Legalne. |

Wykres przed i po skalowaniu dla 6 najbardziej podejrzanych cech:

![rozkłady](rl_feature_audit_v1/fig_distributions_before_after.png)

## 4. Zmiany w czasie

- Lipiec vs trening (`feature_summary.csv`, KS na 100 000 wierszach treningu z seedem 37 i całym lipcu): 89 cech z flagą driftu.
  - RP: `all` 25/28, `long` 22/28, `medium` 12/28, `short` 2/28.
  - VP: `short` 19/42, `long` 7/42.
  - Do tego `bb_bcc8e9fae69c87fc_z` (iloraz IQR 0,30, KS 0,35) i `last_known_funding_rate` (IQR = 0, stopa bazowa).
- **RP `all` nie ma zaniku z konstrukcji** (`half_life None`, decay 1 w `gen3`/`profiles`), więc sumy sił rosną.
  Mediana `rp_8f03d00b50218ed0_all_support_above` rośnie z 0,21 (2025-04) do 18,6 (2026-06) i 20,8 w lipcu.
  W lipcu z ma medianę 2,81 i p1 1,32. Cały lipiec leży w górnym ogonie treningu, a IQR spada do 0,15 wartości treningowej.
  To przewidywalny zanik stacjonarności, nie zamrożenie.
- Pierwsze miesiące treningu odstają: najwięcej flag miesiąc × cecha ma 2025-04 (86 z 805). VP `long`/`all` przez
  pierwsze ok. 2 miesiące siedzi przy podłodze eps (z mediany ≈ −2,9 w kwietniu–maju 2025). Efektywny warm-up długich
  profili przekracza 30 dni wykluczone z treningu.
- Zamrożenia: brak według reguły. Funding ma serie stałe od 2–16 tysięcy minut we wszystkich miesiącach, zgodnie ze
  źródłem. Częstość zmian HTF odpowiada długości kubełka (zweryfikowane wzorem w sekcji 5).

![drift](rl_feature_audit_v1/fig_drift_monthly.png)

## 5. Redundancja, timestampy, dostępność

- Próbka korelacji: 200 000 wierszy treningu, `numpy default_rng(37).choice` bez zwracania, posortowane. Pearson i
  Spearman liczone parami na wspólnych obserwacjach. Spearman to rangi kolumny na jej niepustych wartościach, dokładne
  przy wspólnej masce. Liczba wspólnych obserwacji jest w `corr_train_sample.npz` i `corr_pairs_strong.csv`.
  Większość par ma 200 000 wspólnych obserwacji, pary z `center_dist` – minimalnie mniej.
- Identyczne kolumny: 0, surowo i po skalerze. 50 par ma \|r\| ≥ 0,95, 8 par ≥ 0,99. Wszystkie korelacje istnieją na
  surowych danych (0 par powstałych przez imputację). Grupy: `redundancy.json`.
  - W obrębie rodziny:
    - `log_return_1m` ~ `candle_body_log_return`: 0,999 (open ≈ poprzedni close);
    - `adx_8e9908cd60f46607_di_spread` ~ `…_di_spread_prev`: 0,996 (lag 1);
    - RP `support_below` ~ `resistance_below` w tym samym horyzoncie: 0,97–0,998 (np. `rp_8f03d00b50218ed0_all_*` 0,998);
    - 6 grup po 4–6 kolumn RP `long`/`all`.
  - Między trialami:
    - `vp_8bb993ab515acdea_long_*_{minus,plus}_{1,2}` (t221) ~ `vp_907cdc89d5e32f5a_medium_*` (t68): 0,956–0,959;
    - `vp_16f07dd6b28f7446_all_local_above_below_volume_log_ratio` (t221) ~ `vp_5a194d2febd823d8_…` (t68): Spearman 0,987, Pearson 0,79;
    - grupa 6 kolumn `rp_c39589c79ba53959_all_*_above` + `rp_2fe2893665903f2c_all_*_above` (t221) z `rp_8f03d00b50218ed0_all_*_above` (t68).

![korelacje](rl_feature_audit_v1/fig_corr_by_family.png)

- Timestampy (`alignment.json`): 715 032 minuty co 60 s, 0 duplikatów, 0 luk, `avail_ns` = koniec minuty we wszystkich
  wierszach. Wszystkie minuty developmentu są obserwowane albo naprawione, żadna nie jest pusta.
- Wyrównanie do świecy t: `log_return_1m`, `candle_body_log_return`, `candle_range_relative` i `log_volume_btc`
  odtwarzają się z OHLCV świecy t z różnicą 0. Wariant ze świecą t + 1 zgadza się w ≤ 1,1% wierszy.
  10 kolumn HTF odpowiada ostatniemu domkniętemu kubełkowi UTC (maks. różnica 1,9e-15). Wariant o minutę późniejszy
  różni się w 20% (5m) … 0,07% (1D) wierszy, czyli dokładnie przy domknięciu kubełka. Cel to q minuty t + 1.
- Ucięta historia (`causality.json`, cięcia 2025-12-01 13:37, 2026-07-01 00:00, 2026-07-15 12:34, ten sam początek
  i warm-up): wszystkie 33 generatory (329 kolumn) odtwarzają zapisane kolumny bitowo, a prefiks po ucięciu jest
  bitowo równy pełnemu. BASE25 na uciętym widoku, z fundingiem ograniczonym dostępnością: 25/25 kolumn równych w 3 cięciach.

## 6. Pochodzenie parametrów i dane z przyszłości

Potwierdzone, w tym zweryfikowane:
- Skaler i wagi straty dopasowano wyłącznie na treningu (627 191 wierszy, ostatni wiersz 2026-06-30 23:58).
- Generatory i BASE25 są przyczynowe względem danego wejścia OHLCV (sekcja 5).
- Parametry generatorów: selekcja v4 `full_development_teacher_v5` dla obu triali, `train_utc` 2025-03-22 … 2026-06-02,
  foldy CV kończą się na wierszu 628 631 = 2026-06-02. Etykiety selekcji pochodzą ze ścieżki Oracle’a pełnego
  developmentu i mogą zależeć od cen z czerwca i lipca. Selekcja działała na wejściu `base-2.1-mc` (naprawa v1),
  a tabela używa naprawy v2.
- Wybór triali: `features2.rank` ułożył t221 i t68 według Y Studenta z replayu 2026-07-02 … 08-01
  (`reports/rl_window_hpo_v1/trials_top2.json`). **Zestaw cech wybrano więc z użyciem lipca, który w v6 i TCN v2 służy
  do early stoppingu i walidacji CE.** Lipcowa CE nie jest od tego wyboru niezależna.
- Naprawa MC v2 (decyzja użytkownika z 2026-11-24): kalibracja na całej historii 2025-03-22 … 2026-11-03, łącznie z holdoutem.
  - Development ma 333 minuty naprawione: 305 wierszy decyzji w treningu, 10 w lipcu, 18 w warm-upie.
  - Naprawioną minutę w oknie 360 minut ma 22 276 wierszy treningu i 1 446 wierszy lipca.
  - W BASE25 naprawa v1 i v2 różni się w 7 474 wierszach.
  - Kontrfaktycznie potraktowałem 333 minuty jako luki (`repair_influence.csv`). Wtedy 218 z 329 kolumn generatorów
    zmienia się o > 0,01 SD skalera w > 1% wierszy treningu. Maksima: CHAIKIN 57 SD, ADX 17,7 SD.
    Wpływ naprawionych wartości jest szeroki, choć zwykle mały.
- Etykiety t68 wyznaczono na developmencie do 2026-08-01 (udokumentowane w configu v6).

Bez pełnej weryfikacji:
- test uciętej historii trzyma naprawione OHLCV stałe, więc z założenia nie wykrywa wpływu kalibracji v2;
- opóźnienie publikacji fundingu (60 s) jest w configu oznaczone jako ASSUMED;
- knotu z 2025-05-04 22:36 nie potwierdzono w zewnętrznym źródle;
- przyczyny skoków CHAIKIN i lipcowego VP są prawdopodobne, sprawdzone tylko na poziomie wzoru.

## Pliki

`inventory.csv`, `feature_period_stats.parquet/.csv`, `feature_summary.csv`, `provenance_split.json`,
`leading_missing.csv`, `missing_by_day.npz`, `missing_episodes.json`, `co_missing_groups.json`,
`synthetic_and_states.json`, `ks_july.csv`, `anomaly_examples.json`, `corr_train_sample.npz`, `corr_pairs_strong.csv`,
`redundancy.json`, `alignment.json`, `causality.json`, `repair_influence.csv`, 4 wykresy PNG, logi etapów.
Ponowienie: `PYTHONPATH=src .venv-rl/Scripts/python.exe -m trilevel_v1.rl.feature_audit {stats|corr|align|causal|repair}`,
potem `../TrilevelOptTrader/.venv/Scripts/python.exe -m trilevel_v1.rl.feature_audit_figs` (matplotlib).
