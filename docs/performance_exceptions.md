# Wyjątki od polityki wydajności (pandas, iteracja po wierszach)

Lista jest egzekwowana przez `tests/test_perf_policy.py` (`PANDAS_MODULES`, `ROW_ITER_ALLOWED`). Nowy wpis wymaga
lokalizacji, powodu i warunku usunięcia; przy migracji modułu usuń go z obu miejsc. Pomiary: [PERFORMANCE.md](PERFORMANCE.md).

## Adapter

| Lokalizacja | Powód | Warunek usunięcia |
| --- | --- | --- |
| `src/hlhist/pandas_compat.py` (`bars_to_pandas`, `load_bars_pandas`) | jedyna granica Polars → pandas dla modułów legacy; odtwarza dokładnie dawne dtypes `load_bars` (Int64, boolean, str, datetime64[us, UTC]) | gdy ostatni moduł poniżej zostanie zmigrowany |

## Moduły legacy (pandas w obliczeniach, nie przebudowane w tym przebiegu)

| Moduł | Zmierzony koszt / rola | Powód pozostawienia | Warunek usunięcia |
| --- | --- | --- | --- |
| `trilevel_v1/benchmark.py` | silnik control-backtest ~0,75 s/przebieg (po wektoryzacji fundingu) | korzysta z `sizing`/`costs`/`sim` (pandas); ledger zapisywany jako ramka pandas — kontrakt raportu i digestu | migracja razem z `sim`/`features`/`costs` przy etapie Oracle |
| `trilevel_v1/sim.py`, `features.py`, `costs.py` | fixture integracyjny, smoke readiness | nie jest ścieżką produkcyjną; stanowa pętla po minutach (kandydat Numba przy Oracle) | etap Oracle (wiele sygnałów → realny koszt) |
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
