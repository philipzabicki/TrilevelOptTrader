# Wyjątki od polityki wydajności (pandas, iteracja po wierszach)

Lista jest egzekwowana przez `tests/test_perf_policy.py` (`PANDAS_MODULES`, `ROW_ITER_ALLOWED`). Nowy wpis wymaga
lokalizacji, powodu i warunku usunięcia; przy migracji modułu usuń go z obu miejsc. Pomiary: [PERFORMANCE.md](PERFORMANCE.md).

## Adapter

Nowy przebieg `oracle_external_opt_v1` używa selektywnego loadera `trilevel_v1/extopt/market.py` (Polars/NumPy),
który odtwarza pełny hash istniejącej kalibracji i nie korzysta z adaptera pandas dla rynku. Historyczne wyjątki
poniżej nadal obowiązują ich dawnych callerów; replay używa istniejących funkcji księgowania.

| Lokalizacja | Powód | Warunek usunięcia |
| --- | --- | --- |
| `src/hlhist/pandas_compat.py` (`bars_to_pandas`, `load_bars_pandas`) | jedyna granica Polars → pandas dla modułów legacy; odtwarza dokładnie dawne dtypes `load_bars` (Int64, boolean, str, datetime64[us, UTC]) | gdy ostatni moduł poniżej zostanie zmigrowany |

## Moduły legacy (pandas w obliczeniach, nie przebudowane w tym przebiegu)

| Moduł | Zmierzony koszt / rola | Powód pozostawienia | Warunek usunięcia |
| --- | --- | --- | --- |
| `trilevel_v1/benchmark.py` | silnik control-backtest ~0,75 s/przebieg (po wektoryzacji fundingu); od etapu Oracle także `market_arrays` — jedyna granica pandas → NumPy dla stosu Oracle V1 (raz na proces, ~3 s z wczytaniem) | korzysta z `sizing`/`costs`/`sim` (pandas); ledger zapisywany jako ramka pandas — kontrakt raportu i digestu; `funding_reference` jest zweryfikowaną referencją fundingu, której Oracle używa bez reimplementacji | port `load_inputs`/`funding_reference` do Polars z porównaniem bajtowym referencji (wtedy `market_arrays` znika) |
| `trilevel_v1/sim.py`, `features.py`, `costs.py` | fixture integracyjny, smoke readiness; z etapu Oracle replay woła tylko funkcje bez pandas w ścieżce (`sim._apply_fill`, `costs.fill_fee` → `FeeResolver`) | stanowa pętla `sim.simulate` nie jest używana przez Oracle (zastąpiona `replay.py` + kernelem Numba `student.signals_to_trades`); `fill_fee` jest memoizowany per znacznik czasu (~0,1 ms/fill) | gdy `sim.simulate`/`features` przestaną być potrzebne testom readiness lub przy porcie `FeeResolver` |
| `hlhist/control_backtest.py`, `control_backtest_report.py` | 9,3 s, z czego ~4,2 s matplotlib | tabele/wykresy na małych ramkach; dominują wykresy | przy migracji `benchmark.py` |
| `hlhist/ohlcv_profile.py`, `ohlcv_profile_report.py` | 12,9 s, ~60% matplotlib; `daily()` już w Polars | resample/rolling/figury; 6 wywołań `apply`/`itertuples` w małych tabelach i figurach | gdy profil będzie przebudowywany lub wejdzie do pętli produkcyjnej |
| `hlhist/readiness.py`, `readiness_report.py`, `report.py`, `audit_events.py`, `candles_check.py`, `tardis.py`, `overlap.py` | 1,5–7 s, jednorazowe raporty | mały koszt, dawne wyniki zweryfikowane jako identyczne | przy następnej zmianie danego raportu |
| `hlhist/extract.py`, `oracle.py`, `inventory.py`, `funding.py`, `fees.py` | ekstrakcja ograniczona siecią (91–94% czasu pobieranie); inventory/fees to małe tabele | brak zysku obliczeniowego; uruchamianie kosztuje (S3 requester pays) | przy zmianie ekstrakcji / układu manifestów |

## Iteracja po wierszach (limity w `ROW_ITER_ALLOWED`)

| Moduł | Liczba | Charakter |
| --- | --- | --- |
| `extract.py`, `oracle.py` | 1 + 1 | `itertuples` po inventory → zadania pobierania (sieć) |
| `audit_events.py` | 1 | wiersze dowodowe dla kilku minut |
| `ohlcv_profile.py` | 6 | figury i małe tabele (dziesiątki wierszy), `resample().apply` w `_agg` |
| `ohlcv_profile_report.py`, `readiness_report.py` | 6 + 1 | wiersze tabel markdown |
| `trilevel_v1/oracle_family_report.py` | 4 | wiersze tabel markdown audytu Q/ε (≤ kilkaset wierszy: powody nielegalności, liczności stanów, przykłady jednego stanu); raport jednorazowy, nie pętla produkcyjna |
| `trilevel_v1/oracle_epsilon_report.py` | 5 | wiersze tabel markdown korekty ε v2 (≤ 25 par × kilka ε, 5 konfiguracji audytu); raport jednorazowy, nie pętla produkcyjna (2026-11-04) |
| `trilevel_v1/oracle_action_targets.py` | 1 | `to_dicts` na ≤ 36 wierszach audytu rodziny jednej konfiguracji (porównanie z API `action_values`, raz na partycję); masowe obliczenia targetów są w Numba (`oracle_bnb`) i NumPy (2026-11-04) |
| `trilevel_v1/oracle_targets_report.py` | 1 | jeden przykładowy wiersz na przypadek w raporcie (≤ 12 × 4 Oracle'e); tabele targetów czytane kolumnowo w Polars (2026-11-04) |
| `trilevel_v1/students/market_only/{campaign,expanding,profile_es,family_refit,family_eval}.py` | 1 każdy | trafienie nazwy `apply` w `prep.apply(X, pp)` — wektorowy skaler NumPy, nie iteracja po wierszach; wpisy `family_refit` / `family_eval` dopisane 2026-11-13 (strażnik padał od `45e4351`) |


## Historyczne zapisy NPZ (2026-11-16)

`RAW_NPZ_ALLOWED` w `tests/test_perf_policy.py` zamraża 19 dotychczasowych wywołań `savez` w `repair_mc`,
`featgen/{gen3,metric3,seqsearch,state,v5pf,experiments/lgbm_pilot_search}` i
`students/{common,models,ownstates,tp_models,tp_run,neural/prep,market_only/family_refit}`.
Powód: stare formaty/checkpointy i hashe zamkniętych eksperymentów; część to małe parametry preprocessingu.
Nie uruchamiamy tych eksperymentów ponownie i nie przepisujemy ich artefaktów. Warunek usunięcia:
przy następnej autoryzowanej zmianie danej ścieżki przenieść zapis na kompresowany, atomowy helper,
zweryfikować odczyt oraz zgodność fingerprintów i zmniejszyć limit. Bieżąca `metric5.Stage` ma limit zero.
Surowe mmap solvera Oracle pozostają plikami roboczymi, bo skompresowany plik nie obsługuje mmap;
nie traktować ich jako trwałego archiwum. Małe audytowe/config JSON pozostają czytelne.

## RL Hyperliquid (`rl_env_v1`)

| Lokalizacja | Powód | Warunek usunięcia |
| --- | --- | --- |
| `trilevel_v1/rl/render.py` (`depth_image`: `pts.to_pandas()`) | Datashader 0.19 przyjmuje ramki pandas/dask; jedna konwersja punktów arkusza na renderowany epizod (dziesiątki tysięcy wierszy), poza pętlą symulacji i treningu | gdy Datashader przyjmie Polars/Arrow bezpośrednio lub raster zostanie policzony w NumPy |
| `trilevel_v1/rl/data.py` (`fee_rates` → `hlhist.fees.FeeResolver`) | istniejący, zweryfikowany resolver opłat (pandas wewnątrz); dwa wywołania na fragment | przy porcie `FeeResolver` do Polars |