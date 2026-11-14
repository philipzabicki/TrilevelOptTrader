# Kontrakt BASE25 (`base-2.0`)

Stan: 2026-11-14. Konfiguracja: [`configs/base_features_v2.json`](../configs/base_features_v2.json). Implementacja:
`src/trilevel_v1/base25.py` (kernel HTF, stan, build, loader, niezależna referencja Polars) i `base25_check.py`
(weryfikacja na danych, audyt luk, podsumowanie RAW). Raport: [`reports/base25_raw_20261114.md`](../reports/base25_raw_20261114.md).
Instrukcja: `TRILEVELOPTTRADER_BASE25_SOFT_CE_CV_GENERATORS_V5_20261114.md` v1, §4–§5, §14.1–§14.4, §15.

> **Uwaga 2026-11-14 (instrukcja NAPRAWA_LUK v1):** reguła null koszyka z luką (§3) opisuje historyczny przebieg
> `base-2.0`; została dopisana przez asystenta, nie była decyzją użytkownika. Wersja na naprawionym wejściu:
> `base-2.1-mc`, [market_feature_repair_mc_contract.md](market_feature_repair_mc_contract.md). Treść poniżej bez zmian.

## 1. Zakres (decyzja użytkownika)

- BASE25 = dotychczasowe **15** kolumn `base-1.0` (11 rdzenia + 4 włączone rozszerzenia, ta sama kolejność) +
  dokładnie **10** nowych: `ln(C/O)` i `ln(H/L)` ostatniej zamkniętej świecy interwałów 5m, 15m, 1h, 4h, 1D.
- Bez lagów (lag1…lag7) i bez innych nowych kolumn; bez formacji TA-Lib, sesji, VWAP, nowych miar przepływu, cen
  absolutnych i bez automatycznego `perp_oracle_log_basis`.
- `base-1.0` (dane, manifesty, `featgen/data.BASE_ROOT`) bez zmian; historyczne ścieżki v4 nadal czytają `base-1.0`.

## 2. Kolumny (stała kolejność)

1–15: `log_return_1m`, `candle_body_log_return`, `candle_range_relative`, `candle_body_pressure`,
`candle_close_location`, `log_volume_btc`, `log_volume_change_1m`, `signed_candle_streak`, `time_of_day_sin`,
`time_of_day_cos`, `day_of_week`, `log_trade_count_1m`, `taker_imbalance_1m`, `last_known_funding_rate`,
`time_to_next_funding_seconds` — liczone tym samym kodem co `base-1.0` (`_candle_kernel`, `calendar`, `ext_frame`).

16–25: `htf_body_log_return_{5m,15m,1h,4h,1d}` = `ln(C/O)`, `htf_range_log_{…}` = `ln(H/L)`, w kolejności
interwałów, dla każdego najpierw body, potem range.

Techniczne (nie predyktory): klucze `minute_start`, `bar_end`, `decision_time`, `input_state` i
`htf_status_<interwał>` (0 poprawny, 1 początkowy niepełny / brak zamknięcia, 2 koszyk z luką, 3 koszyk bez
transakcji).

## 3. Agregacja HTF

- Stałe koszyki UTC `[start, end)` wyrównane do epoki (= północ UTC); 4h od 00/04/08/12/16/20 UTC, 1D od północy.
- O = otwarcie pierwszej minuty z transakcjami, H = max high, L = min low, C = zamknięcie ostatniej minuty z
  transakcjami — tylko w kompletnym koszyku (każda minuta obecna i poprawna lub potwierdzona bez transakcji, co
  najmniej jedna z transakcjami).
- Dostępność od `end`; w decyzji o `decision_time` (= koniec świecy 1m) używamy ostatniego koszyka z
  `end ≤ decision_time` (równość = dostępny). Między zamknięciami wartość stała. Bez świecy w budowie i bez okna
  kroczącego.
- Pierwszy niepełny koszyk serii: null do pierwszego kompletnego zamknięcia (status 1).
- Koszyk z brakującą lub niepoprawną minutą: null dla obu kolumn interwału przez cały czas, gdy jest ostatnim
  zamkniętym (status 2); nigdy starszy poprawny koszyk, nigdy cena 0, bez interpolacji i forward fill cen.
- Płaski koszyk `H = L` → zakres 0; bez epsilon.
- Jedna implementacja (`_htf_kernel`, Numba) dla batch, porcji, pojedynczych minut (`HTFState.update`) i restartu
  (stan JSON z floatami w hex). W ścieżce przyrostowej brak wierszy dla minut zamyka niedokończony koszyk jako lukę.

## 4. Zakres danych i przechowywanie

- Development `[2025-03-22 10:48, 2026-08-01)`, 715 032 minuty; holdout nieczytany. Rekordy fundingu tylko z
  dostępnością ≤ końca zakresu (te same wartości co `base-1.0` dla każdej decyzji zakresu).
- `data/results/base/base-2.0/base25/date=…/part-0.parquet` (+ `_meta.json` ze stanem początkowym i końcowym obu
  kerneli), `checkpoint.json` (stan kontynuacji), `manifest.json`, `checks.json`, `raw_summary.json` — poza gitem.
- Loader `base25.load()` bierze wersję i root z configu, filtruje przed materializacją, wymaga `checks.json ok`.

## 5. Weryfikacja (`base25_check.check`, testy `tests/test_base25.py`)

Stare 15 kolumn bitowo równe `base-1.0` na tym samym zakresie; HTF równe niezależnej referencji Polars
(agregacja po identyfikatorze koszyka + as-of join; tolerancja z configu ustalona przed porównaniem); zapis = batch;
losowe porcje z round-trip stanu; pojedyncze minuty z restartami; niezmienność prefiksu; audyt luk (null dokładnie
w okresie po zamknięciu koszyka z luką, brak 0, rozbicie null: początek / luka / bez transakcji). Testy syntetyczne:
niezależna referencja pętlowa, granice interwałów, dostępność dokładnie przy zamknięciu, pierwszy częściowy koszyk,
luka w 4h, płaski koszyk, porcje = pojedyncze minuty = restart, przyszły skok nie zmienia przeszłości, brakujące wiersze.
