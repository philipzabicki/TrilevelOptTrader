# Rodzina 216 miękkich nauczycieli — eksport developmentu (2026-11-13)

Protokół `soft_oracle_family_v1`, config [`configs/soft_oracle_family_v1.json`](../configs/soft_oracle_family_v1.json), kontrakt [docs/soft_oracle_family_contract.md](../docs/soft_oracle_family_contract.md), kod `src/trilevel_v1/target_eng/{family,soft_targets,family_report}.py`, wyniki `data/results/target_engineering/soft_oracle_family_v1/family_20261113/` (poza gitem). Instrukcja `TRILEVELOPTTRADER_SOFT_ORACLE_FAMILY_216_20261113.md` v1 (zgoda użytkownika 2026-11-13).

**τ i W to nasze decyzje planistyczne** (siatka zatwierdzona przez użytkownika 2026-11-13, `provenance = user_approved_planning_grid`, `tuned = false`, `selected_optimum = false`) — nie stałe teoretyczne, nie wynik strojenia, nie udowodnione optimum. Raport opisuje kształt targetów; **nie wybiera konfiguracji** i nie zawiera J / PnL Studenta (brak treningów).

## Status

| Pozycja | Wynik |
|---|---|
| Źródła | 24/24 rozwiązane (EXACT, mtm_v2, klucz `6216a67952f4dea9`, replay ≤ 6.37e-14); bez ponownego solve; f0_h0 poza rodziną |
| Rodzina | **216/216 COMPLETE** — computed 214, reused 2, blocked / failed 0; status rodziny **COMPLETE** |
| Odczyt loaderem | 216/216 (hashe plików, float32, masa, domeny, wiersze, wsparcie, czas) |
| Aliasy (identyczne q) | 0 grup; wszystkie wpisy logiczne zachowane |
| Reużyte centralne warianty (τ 0,001, W 15) | `f0.25_h0__tau0.001__W15__tev2`: q bitowo =, ρ bitowo =; `funl_h0__tau0.001__W15__tev2`: q bitowo =, ρ bitowo = (przeliczone teraz vs pliki z c8340ee) |
| Historyczne artefakty | hashe reużytych eksportów TE v2 bez zmian: True; źródła bez zmian: True |
| Loader soft | **READY** (`soft_targets.load`, ochrona horyzontu i holdoutu, brak fallbacku do hard / Q) |
| Migracja metryki generatora cech | **NOT_PERFORMED_IN_THIS_SCOPE** (strażnik `featgen/soft_guard.py`) |
| Treningi / feature-fit / holdout | nie uruchamiane / nie odczytany |

## Zgodność numeryczna (maksimum po 216 konfiguracjach)

| Kontrola | Maks. błąd | Tolerancja |
|---|---:|---:|
| masa ρ | 6.50e-11 | 1e-09 |
| masa q float64 | 6.36e-11 | 1e-09 |
| marginały par (wiersze) vs ρ | 2.32e-11 | 1e-09 |
| marginały par (kolumny) vs ρ | 2.96e-11 | 1e-09 |
| log Z przód / tył | 2.91e-11 | 1e-08 |
| konwersja float32 | 2.98e-08 | 1e-07 |
| masa po float32 | 4.47e-08 | 1e-06 |
| masa q odczytanych loaderem | 4.47e-08 | 1e-06 |

Błędy wyceny par / końców: 0; masa poza domeną: 0 we wszystkich (weryfikacja z plików); świadek źródła (przesunięcie 0) w domenie i rosnący porządek zdarzeń we wszystkich. Żadna kontrola nie była naprawiana clippingiem ani renormalizacją.

## Źródła (24)

| Źródło | tryb | f | h_min | K | transakcje | zmiany M | OPEN / CLOSE / REVERSAL | plik |
|---|---|---:|---:|---:|---:|---:|---|---|
| `f0.25_h0` | budget | 0.2500 | 0 | 124 | 124 | 131 | 7 / 7 / 117 | `ref_calibration_f0.25_h0.parquet` |
| `f0.5_h0` | budget | 0.5000 | 0 | 248 | 248 | 259 | 11 / 11 / 237 | `ref_calibration_f0.5_h0.parquet` |
| `f1_h0` | budget | 1.0000 | 0 | 496 | 496 | 503 | 7 / 7 / 489 | `ref_calibration_f1_h0.parquet` |
| `f1_h30` | budget | 1.0000 | 30 | 496 | 496 | 503 | 7 / 7 / 489 | `ref_calibration_f1_h30.parquet` |
| `f2_h0` | budget | 2.0000 | 0 | 993 | 993 | 1007 | 14 / 14 / 979 | `ref_calibration_f2_h0.parquet` |
| `f2.37_h30` | budget | 2.3700 | 30 | 1176 | 1176 | 1213 | 37 / 37 / 1139 | `ref_calibration_f2.37_h30.parquet` |
| `f4_h0` | budget | 4.0000 | 0 | 1986 | 1986 | 2006 | 20 / 20 / 1966 | `ref_calibration_f4_h0.parquet` |
| `f4_h120` | budget | 4.0000 | 120 | 1986 | 1986 | 2321 | 335 / 335 / 1651 | `ref_calibration_f4_h120.parquet` |
| `f5.64_h30` | budget | 5.6400 | 30 | 2800 | 2800 | 2979 | 179 / 179 / 2621 | `ref_calibration_f5.64_h30.parquet` |
| `f6.01_h120` | budget | 6.0100 | 120 | 2984 | 2984 | 3678 | 694 / 694 / 2290 | `ref_calibration_f6.01_h120.parquet` |
| `f8_h0` | budget | 8.0000 | 0 | 3972 | 3972 | 4010 | 38 / 38 / 3934 | `ref_calibration_f8_h0.parquet` |
| `f13.4_h30` | budget | 13.4000 | 30 | 6653 | 6653 | 7472 | 819 / 819 / 5834 | `ref_calibration_f13.4_h30.parquet` |
| `f16_h0` | budget | 16.0000 | 0 | 7944 | 7944 | 7990 | 46 / 46 / 7898 | `ref_calibration_f16_h0.parquet` |
| `f32_h0` | budget | 32.0000 | 0 | 15889 | 15889 | 15947 | 59 / 58 / 15830 | `ref_calibration_f32_h0.parquet` |
| `f64_h0` | budget | 64.0000 | 0 | 31779 | 31779 | 31861 | 83 / 82 / 31696 | `ref_calibration_f64_h0.parquet` |
| `f97.4_h0` | budget | 97.4000 | 0 | 48363 | 48363 | 48469 | 107 / 106 / 48256 | `ref_train_20250322T104800Z_20260801T000000Z_f97.4_h0.parquet` |
| `funl_h0` | unlimited | unlimited | 0 | — | 73595 | 73715 | 121 / 120 / 73474 | `ref_calibration_funl_h0.parquet` |
| `funl_h5` | unlimited | unlimited | 5 | — | 51422 | 58753 | 7332 / 7331 / 44090 | `ref_calibration_funl_h5.parquet` |
| `funl_h12` | unlimited | unlimited | 12 | — | 31747 | 39041 | 7295 / 7294 / 24452 | `ref_calibration_funl_h12.parquet` |
| `funl_h30` | unlimited | unlimited | 30 | — | 15816 | 20317 | 4502 / 4501 / 11314 | `ref_calibration_funl_h30.parquet` |
| `funl_h60` | unlimited | unlimited | 60 | — | 8592 | 11261 | 2670 / 2669 / 5922 | `ref_calibration_funl_h60.parquet` |
| `funl_h120` | unlimited | unlimited | 120 | — | 4492 | 5927 | 1436 / 1435 / 3056 | `ref_calibration_funl_h120.parquet` |
| `funl_h240` | unlimited | unlimited | 240 | — | 2295 | 3039 | 745 / 744 / 1550 | `ref_calibration_funl_h240.parquet` |
| `funl_h480` | unlimited | unlimited | 480 | — | 1168 | 1571 | 404 / 403 / 764 | `ref_calibration_funl_h480.parquet` |

f97.4_h0: rekord refitu `source: computed` → plik pełnego developmentu w cache expanding (`ref_train_20250322T104800Z_20260801T000000Z_f97.4_h0`), sprawdzony kluczem, statusem, K, h_eff, obiektywem i replayem. Metadane historycznego wykonawcy źródeł (loty, wyłączone minuty settlementu / taryfy) są zapisane osobno od polityki soft.

## Kształt targetów

Definicja miękkiej minuty w tym raporcie: wiersz wsparcia z max_c q < 1 − 1e-6 (z zapisanych q float32). Definicja TE v2 (max_c q < 1 − 1e-12, float64) jest zachowana w tabeli jako `soft_share_te_v2_1e-12`, ale **nie nadaje się do porównań**: próg leży poniżej tolerancji masy 1e-9, więc zaokrąglenia pewnych wierszy (~1e-11) liczą się jako miękkie i udział zależy od τ niemonotonicznie (funl_h0, W 5: 0,965 / 0,998 / 0,633 dla τ 0,0003 / 0,001 / 0,003; przy progu 1e-6: 0,585 / 0,620 / 0,621; pomiar 2026-11-14). Etykiety i kontrole tego nie dotyczą. Większa entropia lub większy udział soft **nie** oznacza lepszego nauczyciela; to opis, nie kryterium.

![Mapy τ × W](soft_oracle_family_216_20261113_figs/maps_tau_W.png)

![Krzywe po źródłach](soft_oracle_family_216_20261113_figs/curves_sources.png)

Reprezentatywne źródła (rzadkie / średnie / gęste):

| Konfiguracja | soft share | H(q) | masa@źródło | E\|przes.\| | edge lo+hi | podpisane przes. | FLAT / LONG / SHORT |
|---|---:|---:|---:|---:|---:|---:|---|
| `f0.25_h0__tau0.0003__W5__tev2` | 0.0010 | 1.48e-04 | 0.8159 | 0.357 | 0.0108 | 0.081 | 0.022 / 0.492 / 0.487 |
| `f0.25_h0__tau0.001__W5__tev2` | 0.0017 | 3.99e-04 | 0.5612 | 0.967 | 0.0379 | 0.116 | 0.022 / 0.492 / 0.487 |
| `f0.25_h0__tau0.003__W5__tev2` | 0.0018 | 6.98e-04 | 0.2971 | 1.781 | 0.0879 | 0.138 | 0.022 / 0.492 / 0.487 |
| `f0.25_h0__tau0.0003__W15__tev2` | 0.0022 | 3.28e-04 | 0.7771 | 0.886 | 0.0027 | 0.048 | 0.022 / 0.492 / 0.487 |
| `f0.25_h0__tau0.001__W15__tev2` | 0.0046 | 8.44e-04 | 0.5000 | 2.176 | 0.0099 | 0.123 | 0.022 / 0.492 / 0.487 |
| `f0.25_h0__tau0.003__W15__tev2` | 0.0053 | 0.0017 | 0.2218 | 4.322 | 0.0241 | 0.260 | 0.022 / 0.492 / 0.487 |
| `f0.25_h0__tau0.0003__W30__tev2` | 0.0035 | 4.89e-04 | 0.7666 | 1.217 | 7.00e-04 | 0.032 | 0.022 / 0.492 / 0.487 |
| `f0.25_h0__tau0.001__W30__tev2` | 0.0083 | 0.0013 | 0.4787 | 3.388 | 0.0022 | 0.256 | 0.022 / 0.492 / 0.487 |
| `f0.25_h0__tau0.003__W30__tev2` | 0.0104 | 0.0029 | 0.1959 | 7.402 | 0.0093 | 0.754 | 0.022 / 0.492 / 0.487 |
| `f4_h120__tau0.0003__W5__tev2` | 0.0255 | 0.0043 | 0.7035 | 0.622 | 0.0269 | 0.028 | 0.024 / 0.516 / 0.459 |
| `f4_h120__tau0.001__W5__tev2` | 0.0316 | 0.0100 | 0.4024 | 1.414 | 0.0658 | 0.073 | 0.024 / 0.516 / 0.459 |
| `f4_h120__tau0.003__W5__tev2` | 0.0320 | 0.0145 | 0.1997 | 2.144 | 0.1198 | 0.098 | 0.024 / 0.516 / 0.459 |
| `f4_h120__tau0.0003__W15__tev2` | 0.0611 | 0.0085 | 0.6490 | 1.448 | 0.0080 | 0.031 | 0.025 / 0.516 / 0.459 |
| `f4_h120__tau0.001__W15__tev2` | 0.0910 | 0.0229 | 0.3244 | 3.361 | 0.0173 | 0.244 | 0.025 / 0.516 / 0.459 |
| `f4_h120__tau0.003__W15__tev2` | 0.0947 | 0.0377 | 0.1198 | 5.595 | 0.0352 | 0.418 | 0.025 / 0.516 / 0.459 |
| `f4_h120__tau0.0003__W30__tev2` | 0.1002 | 0.0128 | 0.6211 | 2.542 | 0.0050 | 0.046 | 0.025 / 0.516 / 0.459 |
| `f4_h120__tau0.001__W30__tev2` | 0.1715 | 0.0374 | 0.2925 | 5.746 | 0.0087 | 0.508 | 0.026 / 0.516 / 0.459 |
| `f4_h120__tau0.003__W30__tev2` | 0.1839 | 0.0679 | 0.0924 | 10.186 | 0.0161 | 0.922 | 0.026 / 0.516 / 0.458 |
| `funl_h0__tau0.0003__W5__tev2` | 0.5850 | 0.1268 | 0.7048 | 0.582 | 0.0185 | 0.045 | 0.001 / 0.498 / 0.502 |
| `funl_h0__tau0.001__W5__tev2` | 0.6202 | 0.2678 | 0.3821 | 1.451 | 0.0616 | 0.066 | 0.001 / 0.498 / 0.502 |
| `funl_h0__tau0.003__W5__tev2` | 0.6208 | 0.3458 | 0.1952 | 2.105 | 0.1046 | 0.051 | 0.001 / 0.498 / 0.501 |
| `funl_h0__tau0.0003__W15__tev2` | 0.8679 | 0.2001 | 0.5640 | 1.984 | 0.0056 | 0.058 | 0.001 / 0.498 / 0.501 |
| `funl_h0__tau0.001__W15__tev2` | 0.9030 | 0.4251 | 0.2096 | 4.534 | 0.0164 | 0.100 | 0.001 / 0.499 / 0.500 |
| `funl_h0__tau0.003__W15__tev2` | 0.9033 | 0.5471 | 0.0888 | 5.769 | 0.0233 | 0.086 | 0.001 / 0.499 / 0.500 |
| `funl_h0__tau0.0003__W30__tev2` | 0.9524 | 0.2375 | 0.3686 | 5.852 | 0.0028 | 0.126 | 0.001 / 0.499 / 0.501 |
| `funl_h0__tau0.001__W30__tev2` | 0.9758 | 0.4857 | 0.1164 | 9.706 | 0.0059 | 0.228 | 0.001 / 0.500 / 0.499 |
| `funl_h0__tau0.003__W30__tev2` | 0.9760 | 0.6199 | 0.0482 | 11.161 | 0.0073 | 0.275 | 0.001 / 0.500 / 0.499 |

Pełna tabela 216 wierszy: [soft_oracle_family_216_20261113_table.json](soft_oracle_family_216_20261113_table.json), [soft_oracle_family_216_20261113_table.csv](soft_oracle_family_216_20261113_table.csv), [soft_oracle_family_216_20261113_tables.md](soft_oracle_family_216_20261113_tables.md); dane wykresów [figure_data.json](soft_oracle_family_216_20261113_figs/figure_data.json).

## Loader i ochrona horyzontów

`trilevel_v1.target_eng.soft_targets.load(soft_teacher_id, label_dependency_end=...)` zwraca q float32 (N, 3) FLAT / LONG / SHORT, wiersze i minuty decyzji, minuty etykiet (open t + 1), maskę wsparcia, zweryfikowany manifest i `target_kind = soft_position_probabilities`. Bez int64 / argmax / średniej znaków / target_delta_log; inny rodzaj targetu, brak artefaktu lub niezgodny hash = błąd, nigdy fallback do hard / Q. Koniec zależności etykiet jest częścią adresu: pełny eksport (2026-08-01) **nie** zastąpi targetów treningu kończącego się wcześniej — `find` / `required_artifact` zgłaszają brak i specyfikację artefaktu prefiksu (źródło rozwiązane na prefiksie, soft na prefiksie), nic nie liczą przy odczycie. Horyzont / minuty w holdoucie = odmowa. Klasa źródła tylko jawnie (`load_source_class_diagnostic`, rola `source_reference_only`). `signature(st)` daje id, rodzaj, klucz treści i hash etykiet do kluczy przyszłej selekcji cech / preprocessingu / treningów.

## Generator cech: miejsca migracji (nie wykonane w tym zakresie)

Kierunek soft jest zatwierdzony; metryka v4 nie została zmieniona i nie jest „dostosowana”. Stara ścieżka odmawia soft jawnie (`featgen/soft_guard.py`, zainstalowany na `featgen.data.load_targets` z `featgen/__init__.py`, poza hashowanymi modułami score v4 — hash kampanii bez zmian).

| Miejsce | Obecne wejście → wyjście | Co wymaga migracji |
|---|---|---|
| `featgen/data.load_targets` | tabela Oracle (`final_manifest.json`) → `y` (n, 3) przewagi Q_log(a) − Q_log(KEEP), `legal`, `decision`, `eps_req`, stan referencji | źródło targetu: `soft_targets.load` (q (n, 3), wsparcie, horyzont foldu) zamiast tabel Q |
| `featgen/loss.py` (`problem`, `loss`, `grad_hess`, `decide`, `decision_metrics`) | adv-sq-minute-1.0 na przewagach z maską legalności; decyzja argmax nad {KEEP, akcje} | strata / gradient / hesjan dla rozkładu q — **definicja do uzgodnienia** (nie CE ani kwadrat q z urzędu) |
| `featgen/metric3.py` / `metric4.py` (`StageMetric`, `StageMetric4`, `fit_reference`, `correction*`, F0 `hist_gbdt`) | F0 na R, korekty D_X / D_XZ na C, score na V z tą samą stratą; s0..s3 przesunięcia | te same bloki z nową stratą; nowe wartości score nieporównywalne ze starymi |
| `featgen/reference.py` (`fit_gbdt`, `oof_reference`) | GBDT na przewagach (g, h z adv-sq) | gradienty / hesjany nowej straty |
| `featgen/common.DevContext` / `search4` / `campaign4` | `data.load_targets(dev_period, oracle)`; klucze bez id targetu | klucze z `signature` (soft_teacher_id, content_key, labels_sha256, horyzont) |

Stare zestawy cech kampanii `d511f4fafd7e` zostają historyczne; nie były selekcjonowane pod rodzinę soft.

## Czas, zasoby, miejsce

Benchmark (`family_20261113/bench_*.json`, funl_h0, τ 0,001, i7-13650HX, Numba 0.68.1, 16 wątków): pierwsze wywołanie kerneli 0.38 s (ładowanie cache Numby); W 15 — warm 1.32 s (pierwsze 1.31 s), kontrole 0.11 s, zapis + hash 0.14 s; W 30 — warm 4.06 s (pierwsze 4.09 s), kontrole 0.15 s, zapis + hash 0.16 s, tensor par 2.04 GiB, szczyt RSS 3.59 GB. Wariant porcjowany W 30 (8192 przejść): 5.38 s, bitowo zgodny: True → eksport bez porcjowania. GPU nieużyte i nietestowane (brak buildera GPU).

Eksport: 198.3 s ostatniego przebiegu (proces jeden, Numba prange), suma inferencji 92.7 s, zapis + hash 61.3 s, szczyt RSS 3.167 GB; miejsce nowych artefaktów 4.55 GiB. Prognoza planu: obliczenia 145 s, zapis 44 s, 5.08 GiB.

## Wznowienie i odczyt

```powershell
scripts\run_soft_oracle_family.ps1 -Status     # stan
scripts\run_soft_oracle_family.ps1 -Export     # wznowienie: liczy tylko brakujące / uszkodzone
scripts\run_soft_oracle_family.ps1 -Verify -Report
```

```python
from trilevel_v1.target_eng import soft_targets as ST
st = ST.load(ST.soft_teacher_id("f4_h120", 0.001, 15), label_dependency_end="2026-08-01T00:00:00Z")
q, rows = st.support()          # float32 (N, 3)
```

## Granice

Bez treningów Studentów, predykcji, selekcji / migracji metryki generatora cech, nowych źródeł f / h_min, tabel Q, holdoutu, refitów, handlu i eksportów prefiksów foldów. Wynik nie rozszerza zgody; kolejne etapy (metryka soft generatora, artefakty foldów, treningi) wymagają osobnego zadania.
