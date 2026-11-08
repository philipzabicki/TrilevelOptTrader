# Kontrakt BASE — wspólne cechy historii i live (`base-1.0`)

Stan: 2026-11-08. Konfiguracja: [`configs/base_features.json`](../configs/base_features.json). Implementacja:
`src/trilevel_v1/base_features.py` (wzory, stan, kernel, rozszerzenia), `base_pipeline.py` (historia, checkpoint,
weryfikacja, audyt), `base_live.py` (feed publiczny, replay, restart), `base_report.py`. Raport:
[`reports/base_features_history_live.md`](../reports/base_features_history_live.md). Instrukcja źródłowa:
`TRILEVELOPTTRADER_INSTRUKCJA_BASE_HISTORY_LIVE_20261104.md`.

## 1. Zakres i niezależność

- BASE jest mały, ustalony i **niezależny od Oracle'a**: te same dane, czas decyzji i wersja kontraktu dają te same
  wartości bez względu na `f`, `h_min`, `epsilon`, target lub przyszłego Studenta. Jeden zestaw dla wszystkich
  pipeline'ów; nie kopiuje się go per Oracle.
- Rdzeń: dokładnie 11 cech (§3). Rozszerzenia: osobna lista `enabled_extension_columns`, osobny zbiór po tym samym
  kluczu (§5). Listy w manifeście: `core_feature_columns`, `enabled_extension_columns`.
- Poza BASE: cena absolutna, targety, Q Oracle'a, etykiety, pozycja strategii, czas od wejścia, PnL, equity, wagi,
  identyfikatory konfiguracji, generatory parametryczne, feature-fit, Studenci (osobne uzgodnienie).
- **Odrzucone przez użytkownika i nieobecne w predyktorach:** `ohlcv_valid`, `flat_candle`, `zero_volume`,
  `previous_minute_missing`, `candle_age_seconds` (ani ich zamienniki). Klucze (`minute_start`, `bar_end`,
  `decision_time`) i techniczne `input_state` (`candle`/`no_trade_minute`/`missing`/`invalid`) nie są cechami
  i nie trafiają do list cech.

## 2. Wejście i czas

- Wejście historyczne: świece `market-2_parser2.0_cls2.1` (natywny BTC perpetual, `coin="BTC"`; transakcje na
  księdze: `ordinary_trade` + `liquidation_on_book`, bez backstop/ADL/vault netting), zakres UTC
  `[2025-03-22 10:48, 2026-11-03 00:00)`, 850 392 minuty, **88 płaskich świec bez zmian** (nie naprawiane).
- Przedział świecy: UTC `[minute_start, minute_start + 60 s)`; `bar_end = minute_start + 60 s`.
- Świeca jest **wejściem** (`candle`), gdy `status = trades` i `quality = valid` oraz przechodzi walidację: ceny
  skończone i dodatnie, `V` skończone i ≥ 0, `L ≤ min(O,C) ≤ max(O,C) ≤ H`. Minuta `no_trades_confirmed` to
  potwierdzona minuta bez transakcji (`V = 0`, brak OHLC). `source_gap`, `classification_uncertain` i minuty poza
  źródłem są brakami. Niepoprawne OHLCV → `invalid` (brak cech świecowych, przerwa streaka).
- Czasy rozdzielone: otwarcie świecy (`minute_start`), koniec przedziału (`bar_end`), odbiór w live (`rt` każdego
  komunikatu), zatwierdzenie (`committed_at`), decyzja (`decision_time`). API: `t` = otwarcie (ms), `T` = `t + 59 999`
  (ostatnia milisekunda przedziału; nagranie live 2026-11-08).
- **Eksport referencyjny historii:** `decision_time = bar_end` przy **założonym** opóźnieniu dostępności 0 s
  (`time.history_availability_lag_s`, status ASSUMED — historia nie przechowuje czasu odbioru). To parametr widoku,
  nie zmiana kontraktu filli ani egzekucji. `decision_view(core, decision_times, availability_lag_s)` przypisuje każdej
  decyzji najnowszą minutę z `bar_end + lag ≤ decision_time` (siatka minut jest pełna; luki są wierszami z null, więc
  starsza świeca nigdy nie przechodzi przez lukę).
- **Kalendarz** liczony wyłącznie z `decision_time` (UTC, z sekundami i ułamkami): `m` = minuty od północy UTC.
  Świeca 23:59 z decyzją o 00:00 ma `m = 0` i dzień tygodnia następnej doby. Otwarcie świecy nie zastępuje czasu
  decyzji.

## 3. Rdzeń: 11 cech (float64; streak Int32; dzień tygodnia Int8 kategoryczny 0..6)

| Nazwa | Definicja |
| --- | --- |
| `log_return_1m` | `ln(C_t) − ln(C_(t−1))`; `t−1` = dokładnie poprzednia minuta kalendarzowa z poprawną świecą, inaczej null |
| `candle_body_log_return` | `ln(C_t) − ln(O_t)` |
| `candle_range_relative` | `(H_t − L_t) / O_t` |
| `candle_body_pressure` | `(C_t − O_t) / (H_t − L_t)`; poprawna świeca `H = L` → 0 |
| `candle_close_location` | `(2·C_t − H_t − L_t) / (H_t − L_t)`; poprawna świeca `H = L` → 0 |
| `log_volume_btc` | `log1p(V_t / 1 BTC)`, `V` w BTC; potwierdzona minuta bez transakcji → 0 |
| `log_volume_change_1m` | `log1p(V_t) − log1p(V_(t−1))`; dokładnie poprzednia minuta z poprawnym `V`, inaczej null |
| `signed_candle_streak` | znak × długość obserwowanej serii zgodnego `sign(C−O)`; doji → 0 i koniec serii; luka/niepoprawne wejście przerywa; zmiana znaku → ±1 |
| `time_of_day_sin` | `sin(2π·m/1440)` |
| `time_of_day_cos` | `cos(2π·m/1440)` |
| `day_of_week` | dzień tygodnia UTC czasu decyzji: poniedziałek 0 … niedziela 6 |

- Bez `candle_wick_asym` (= `candle_body_pressure − candle_close_location`). Bez epsilon w mianownikach.
- Początek zakresu (i zimny start live bez checkpointu) rozpoczyna **nową obserwowaną serię**; nie odtwarza się serii
  sprzed danych. Stan streaka przechodzi przez granice dni, partycji, chunków i procesów (checkpoint).
- Braki: null (nigdy NaN ani 0). Bez backfill, interpolacji, globalnego skalowania, winsoryzacji, imputacji, sztucznych
  OHLCV. Ta sama konwencja w batch i incremental (ten sam kernel).

## 4. Jedna implementacja batch / incremental

- `_candle_kernel` (Numba nopython, `cache=True`) liczy cechy świecowe sekwencyjnie z jawnym stanem: poprzednia
  minuta, jej `ln C`, `log1p V`, znak i długość serii, flagi poprawności. Batch (`build_base`) woła go raz na partię;
  `BaseState.update_closed_candle` woła **ten sam kernel** z jednym wierszem. Kalendarz: jedna funkcja `calendar`.
- `BaseState`: idempotentne ponowienie tej samej zatwierdzonej minuty (bez zmiany stanu), `CorrectionConflict` dla
  innej wartości już zatwierdzonej minuty (nigdy nadpisanie), `OutOfOrder` dla starszej minuty. Checkpoint JSON z
  floatami w zapisie heksadecymalnym (dokładny round trip). `features_at(decision_time)` zwraca cechy z najnowszego
  zatwierdzonego wiersza minuty o `bar_end ≤ decision_time` i `committed_at ≤ decision_time` (+ techniczne
  `source_minute_start_ns`, `source_lag_s`).

## 5. Rozszerzenia (decyzja: raport, tabela audytu)

| Kolumna | Status `base-1.0` | Definicja / źródła |
| --- | --- | --- |
| `log_trade_count_1m` | **włączona** | `log1p(N_t)`, N = transakcje rynkowe świecy kanonicznej (historia: `trade_count` z deduplikacją po `tid` / kluczu node_trades; live: unikalne `(coin, tid, time)` publicznego `trades` bez stron z vaultem likwidatora); potwierdzona pusta minuta → 0 |
| `taker_imbalance_1m` | **włączona** | `(V_buy − V_sell)/(V_buy + V_sell)` ze strony agresora (historia: `side` node_trades / strona fill z `crossed=true`; live: `side` WsTrade, potwierdzone względem bbo), dokładne liczby e8; potwierdzona pusta minuta → 0; niepełny feed → null |
| `last_known_funding_rate` | **włączona** | ostatnia rozliczona stawka `fundingHistory` dostępna w chwili decyzji, ułamek na interwał (1 h), bez przeliczeń; historia: dostępność = czas rekordu + 60 s (**założenie**, `funding.history_publication_lag_s`); live: pierwszy odbiór rekordu przez polling publiczny, null gdy polling nieaktualny (> 3 × interwał) |
| `time_to_next_funding_seconds` | **włączona** | najbliższa pełna godzina UTC ściśle po `decision_time` minus `decision_time` [s], zakres (0, 3600]; harmonogram godzinowy potwierdzony w zakresie (14 173 rekordy, kolejne godziny); `predictedFundings.nextFundingTime` nie jest źródłem (w live wskazywał ostatni, nie następny settlement) |
| `perp_oracle_log_basis` | **niewłączona** (audyt/probe) | `ln(close_t) − ln(oracle_px)` as-of `decision_time`, wiek ≤ 65 s; czas obserwacji archiwum `asset_ctxs` względem odbioru live niezweryfikowany (brak dostępu S3 w tym przebiegu), luki archiwum 2026 |

Bez `funding_age_seconds`, cech wieku, bieżącej prognozy fundingu, open interest i nowych rodzin. Wiek źródła służy
tylko technicznej kontroli dopasowania.

## 6. Live (bez zleceń, bez konta)

- Świeca live = agregacja publicznego `trades` (ten sam zbiór co świece historyczne: transakcje na księdze, także
  likwidacje na księdze). Kanał `candle` służy tylko porównaniu — jego OHLC pomija likwidacje (docs/sources.md).
- Reguła zatwierdzenia (techniczna, nieoptymalizowana): minuta `m` zatwierdzana przy pierwszym kroku silnika z czasem
  lokalnym ≥ `bar_end + 2 s` (`live.commit_delay_s`); kompletna tylko, gdy subskrypcja `trades` trwała od przed
  początku minuty (bez reconnectu). Niekompletna → brak (null). Kompletna bez transakcji → potwierdzona pusta minuta.
  Pojedynczy `T` w przyszłości ani aktualizacja kanału `candle` nie dowodzą finalności.
- Korekty: transakcja zatwierdzonej minuty o znanym kluczu = duplikat (ignorowany); nowy klucz = korekta po
  zatwierdzeniu, logowana (`late_trade_after_commit`), **nie** nadpisuje użytych wartości. Sprzeczny duplikat
  (ten sam klucz, inne px/sz/side) logowany jako konflikt.
- Silnik jest sterowany wyłącznie nagranymi komunikatami i nagranymi tickami zatwierdzeń, więc replay nagrania
  odtwarza wynik online dokładnie. Nagranie nie zawiera adresów użytkowników (tylko flaga strony z vaultem
  likwidatora).
- Start bez checkpointu: pierwsza zatwierdzona minuta rozpoczyna nową serię (ograniczenie inicjalizacji jawnie
  w stanie: `series_note`). Minuta trwająca w chwili połączenia jest zawsze brakiem.

## 7. Zapis, wersje, cache

- `data/results/base/base-1.0/` (poza Git): `core/date=…/part-0.parquet` (+ `_meta.json`), `ext/date=…/…`,
  `checkpoint.json`, `manifest.json`, `checks.json`, `audit.json`, `resume_demo.json`; ZSTD, float64.
- Dzień jest pomijany, gdy jego meta ma ten sam `code_id` (hash `base_features.py` + konfiguracji), sha256 pliku
  świec dnia, granice zakresu, sha256 pliku fundingu, listę rozszerzeń i stan początkowy; zmiana dnia przelicza go od
  zapisanego stanu poprzedniego dnia, a kolejne dni tylko przy zmianie ich stanu początkowego. Checkpoint jest zapisywany
  po trwałym zapisie wszystkich dni (nie wyprzedza danych). Join core ↔ ext: 1:1 po `minute_start` (sprawdzane).

## 8. Weryfikacja (tolerancja ustalona przed porównaniem: `atol = 1e-12`, `rtol = 1e-10`)

Ścieżki tego samego kernela (zapis/odczyt, batch jednym wywołaniem, chunkingi, per-row incremental z restartami,
prefix invariance, replay live, batch live) muszą być **dokładnie** równe; tolerancja dotyczy wyłącznie niezależnej
referencji Polars. Komendy: `scripts/run_base_features.ps1`.
