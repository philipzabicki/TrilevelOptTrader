# Wrażliwość rankingu v5 na głębokość korekty (20261114)

Kontrakt: [docs/feature_generators_soft_v5_contract.md](../docs/feature_generators_soft_v5_contract.md) §1, §4–§5; config `configs/feature_generators_soft_v5.json` (`sensitivity`); instrukcja §11. Dane: `data/results/featgen/soft_v5/sensitivity/` (plan zamrożony przed oceną, wyniki, analiza).

## 1. Zakres

Nauczyciele f0.25_h0__tau0.001__W15__tev2, funl_h0__tau0.001__W15__tev2; S = BASE25; MA / ADX / RP × 24 konfiguracje (`opt4.shared_start(…, 37, 24)`, wspólne dla nauczycieli i pojemności; RP zawsze 4 horyzonty); głębokość D_X / D_XZ ∈ {2, 3, 4}, zawsze 8 drzew i 32 biny, F0 stałe. Te same foldy, maski i przesunięcia dla wszystkich pojemności. Ocen: **432** (144 zestawy × 3), status **COMPLETE**, czas całości 292 s, szczyt RSS 7.68 GB.

## 2. Zgodność rankingów

| generator | teacher | spearman_d2_d3 | spearman_d3_d4 | spearman_d2_d4 | top6_overlap_d2_d3 | top6_overlap_d3_d4 | sign_changes_d2_d3 | sign_changes_d3_d4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MA | f0.25_h0__tau0.001__W15__tev2 | 0.9930 | 0.9930 | 0.9913 | 6 | 6 | 1 | 2 |
| MA | funl_h0__tau0.001__W15__tev2 | 0.9913 | 0.9930 | 0.9878 | 6 | 6 | 0 | 0 |
| ADX | f0.25_h0__tau0.001__W15__tev2 | 0.9783 | 0.9574 | 0.9583 | 5 | 4 | 3 | 1 |
| ADX | funl_h0__tau0.001__W15__tev2 | 0.9887 | 0.9974 | 0.9835 | 6 | 6 | 1 | 1 |
| RP | f0.25_h0__tau0.001__W15__tev2 | 0.9609 | 0.9513 | 0.9774 | 5 | 6 | 2 | 3 |
| RP | funl_h0__tau0.001__W15__tev2 | 0.9965 | 0.9930 | 0.9861 | 6 | 6 | 1 | 0 |

Spearman ze średnimi rangami (remisy dzielą rangę); dla stałych wyników — „—” (degeneracja, bez sztucznej korelacji). Zdegenerowane rankingi: brak.

## 3. Remisy, zera, znaki

| generator | teacher | positive_d2 | zero_scores_d2 | ties_d2 | positive_d3 | zero_scores_d3 | ties_d3 | positive_d4 | zero_scores_d4 | ties_d4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MA | f0.25_h0__tau0.001__W15__tev2 | 20 | 3 | 2 | 19 | 3 | 2 | 20 | 1 | 0 |
| MA | funl_h0__tau0.001__W15__tev2 | 20 | 0 | 0 | 20 | 0 | 0 | 20 | 0 | 0 |
| ADX | f0.25_h0__tau0.001__W15__tev2 | 16 | 0 | 0 | 17 | 0 | 0 | 16 | 0 | 0 |
| ADX | funl_h0__tau0.001__W15__tev2 | 21 | 0 | 0 | 20 | 0 | 0 | 21 | 0 | 0 |
| RP | f0.25_h0__tau0.001__W15__tev2 | 14 | 0 | 0 | 16 | 0 | 0 | 19 | 0 | 0 |
| RP | funl_h0__tau0.001__W15__tev2 | 22 | 0 | 0 | 23 | 0 | 0 | 23 | 0 | 0 |

Score = 0 oznacza zwykle kandydata identycznego z kontrolą (żadna kolumna Z nie wygrywa podziału) — naturalne remisy przy EMPTY_ADD.

## 4. Rozkład s_0 i kary

| generator | teacher | median_s0_d2 | median_penalty_d2 | max_score_d2 | median_s0_d3 | median_penalty_d3 | max_score_d3 | median_s0_d4 | median_penalty_d4 | max_score_d4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MA | f0.25_h0__tau0.001__W15__tev2 | 0.0054 | 4.287e-04 | 0.0242 | 0.0065 | 0.0010 | 0.0251 | 0.0065 | 9.810e-04 | 0.0264 |
| MA | funl_h0__tau0.001__W15__tev2 | 9.325e-04 | 0.0000 | 0.0045 | 0.0012 | 0.0000 | 0.0057 | 0.0014 | 0.0000 | 0.0068 |
| ADX | f0.25_h0__tau0.001__W15__tev2 | 0.0027 | 0.0023 | 0.0086 | 0.0058 | 0.0046 | 0.0076 | 0.0049 | 0.0043 | 0.0089 |
| ADX | funl_h0__tau0.001__W15__tev2 | 0.0016 | 0.0000 | 0.0050 | 0.0020 | 0.0000 | 0.0062 | 0.0023 | 0.0000 | 0.0070 |
| RP | f0.25_h0__tau0.001__W15__tev2 | 0.0136 | 0.0060 | 0.0312 | 0.0146 | 0.0068 | 0.0358 | 0.0150 | 0.0064 | 0.0365 |
| RP | funl_h0__tau0.001__W15__tev2 | 8.234e-04 | 0.0000 | 0.0023 | 0.0011 | 0.0000 | 0.0029 | 0.0012 | 0.0000 | 0.0034 |

## 5. Koszt

| stage | prepare_s | f0_s | control_s | f0_cached_folds | mean_ce_control |
| --- | --- | --- | --- | --- | --- |
| f0.25_h0__tau0.001__W15__tev2|d2 | 17.6194 | 16.0787 | 0.5867 | 0 | 1.0637 |
| f0.25_h0__tau0.001__W15__tev2|d3 | 1.1150 | 1.710e-05 | 0.6003 | 5 | 1.0671 |
| f0.25_h0__tau0.001__W15__tev2|d4 | 1.1186 | 2.010e-05 | 0.6265 | 5 | 1.0698 |
| funl_h0__tau0.001__W15__tev2|d2 | 17.9147 | 16.7140 | 0.4990 | 0 | 0.6574 |
| funl_h0__tau0.001__W15__tev2|d3 | 1.1250 | 1.330e-05 | 0.6202 | 5 | 0.6574 |
| funl_h0__tau0.001__W15__tev2|d4 | 1.2531 | 1.350e-05 | 0.7454 | 5 | 0.6574 |

Referencja F0 jest wspólna dla pojemności (cache po kluczu bez parametrów korekty): liczona raz na nauczyciela.

![score](soft_v5/sensitivity_scatter.png)

![koszt](soft_v5/sensitivity_cost.png)

## 6. Interpretacja i granice

Próba bada wyłącznie wpływ głębokości korekty na ranking i znak score; nie dowodzi neutralności metryki ani optymalności F0 i nie jest bramką przyjmowania konfiguracji. Domyślna głębokość pilota pozostaje 3. Bez rozszerzeń na inne architektury, liczby drzew i budżety. Tabela: `reports/soft_v5/sensitivity_summary.csv`.
