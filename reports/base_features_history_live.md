# BASE — historia i live (`base-1.0`)

Wygenerowano 2026-11-08 02:03 UTC z artefaktów w `data/results/base/base-1.0` (`python -m hlhist base-report`). Kontrakt: [docs/base_features_contract.md](../docs/base_features_contract.md), konfiguracja: `configs/base_features.json`. Kod: `code_id` `2ecefe76dc1a52ea`, git `unknown`.

Zakres etapu: dane, BASE, adaptery źródeł, zapis, testy, raport. Bez generatorów parametrycznych, feature-fit, Studentów, ML, zmian Oracle'ów i handlu.

## 1. Wynik

- **Rdzeń: GOTOWY** — 11 cech dla całego zamrożonego zakresu (850 392 minut, 591 partycji dziennych), weryfikacja `True`, resume/aktualizacja `True`.
- **Test live (publiczny feed, bez zleceń): ZALICZONY** — sesja `20261108T015635Z`, 300 s połączenia, 5 zatwierdzonych minut (4 świec).
- Predyktory rdzenia (11): `log_return_1m`, `candle_body_log_return`, `candle_range_relative`, `candle_body_pressure`, `candle_close_location`, `log_volume_btc`, `log_volume_change_1m`, `signed_candle_streak`, `time_of_day_sin`, `time_of_day_cos`, `day_of_week`
- Włączone rozszerzenia (4): `log_trade_count_1m`, `taker_imbalance_1m`, `last_known_funding_rate`, `time_to_next_funding_seconds`
- Niewłączone: `perp_oracle_log_basis` (audyt/probe, powód w §4). Pięć odrzuconych pól jakości danych nie występuje w żadnej liście.

## 2. Wejście i pokrycie

| Pozycja | Wartość |
| --- | --- |
| wersja świec | `market-2_parser2.0_cls2.1` (promowana 2026-11-03T20:32:29.031297+00:00) |
| zakres UTC | [2025-03-22 10:48:00+00:00, 2026-11-03 00:00:00+00:00) |
| minuty / oczekiwane | 850392 / 850392 (ciągła siatka: True) |
| statusy | {'trades': 850030, 'source_gap': 362} |
| jakość | {'valid': 850030, 'source_gap': 362} |
| płaskie świece (bez zmian) | 88 / oczekiwane 88 |
| input_state BASE | {'candle': 850030, 'missing': 362} |
| null w rdzeniu | {'log_return_1m': 474, 'candle_body_log_return': 362, 'candle_range_relative': 362, 'candle_body_pressure': 362, 'candle_close_location': 362, 'log_volume_btc': 362, 'log_volume_change_1m': 474, 'signed_candle_streak': 362, 'time_of_day_sin': 0, 'time_of_day_cos': 0, 'day_of_week': 0} |
| null w rozszerzeniach | {'log_trade_count_1m': 362, 'taker_imbalance_1m': 362, 'last_known_funding_rate': 0, 'time_to_next_funding_seconds': 0} |

88 płaskich świec (`H = L`, O = H = L = C): zakres 0 (True), ilorazy neutralne 0 (True, True), streak 0 (doji, True); świece nie są modyfikowane. Luki: 362 minut `source_gap` → wszystkie cechy świecowe null (True); 112 minut po luce: zmiany jednominutowe null (True), streak od ±1/0 (True). Pierwsze dwie minuty zakresu są luką źródła; pierwsza świeca zakresu rozpoczyna nową obserwowaną serię.

## 3. Weryfikacja

Tolerancja ustalona w konfiguracji przed porównaniami: atol 1e-12, rtol 1e-10; ścieżki tego samego kernela wymagają dokładnej równości.

| Kontrola (rzeczywiste dane, cały zakres) | Wynik | Maks. różnica |
| --- | --- | --- |
| zapisany Parquet (partycje dzienne) = batch jednym wywołaniem | True | 0 |
| zapis/odczyt Parquet, schema (Float64/Int32/Int8) | True | 0 |
| losowy podział na 2 chunków + checkpoint JSON na każdej granicy | True | 0 |
| losowy podział na 7 chunków + checkpoint JSON na każdej granicy | True | 0 |
| losowy podział na 50 chunków + checkpoint JSON na każdej granicy | True | 0 |
| losowy podział na 593 chunków + checkpoint JSON na każdej granicy | True | 0 |
| incremental `update_closed_candle` wiersz po wierszu, 20 restartów z checkpointu | True | 0 |
| idempotentne ponowienie zatwierdzonej minuty | True | – |
| prefix invariance (85039 wierszy) | True | 0 |
| prefix invariance (425196 wierszy) | True | 0 |
| prefix invariance (765352 wierszy) | True | 0 |
| niezależna referencja Polars (wyrażenia, streak przez run id) | True | 0 |
| widok decyzji w czasie referencyjnym = wiersze kanoniczne | True | 0 |
| decyzja 1 ms przed `bar_end` używa minuty t−1 (świeca niedostępna wcześniej) | True | – |
| rozszerzenia: zapis = przeliczenie, klucz = rdzeń, join 1:1 | True | 0 |
| funding: rekord nigdy przed dostępnością (czas + opóźnienie ≤ decyzja) | True | – |
| aktualizacja przyrostowa (prefiks do 2026-10-01 → koniec): dni liczone | 33 z 591 | – |
| resume po symulowanej awarii (5 meta + 1 plik ext usunięte): dni liczone | 6 | – |
| ponowne uruchomienie bez zmian: dni liczone | 0 | – |
| wynik aktualizacji/resume = główny zbiór (sha256 1182 plików, treść, checkpoint) | True | 0 |

Kalendarz: świeca 23:59 → decyzja 00:00 następnej doby: sin = 0.0, cos = 1.0, dzień tygodnia następnej doby (np. `2025-03-22 23:59:00.000000+00:00` → 6). Testy jednostkowe: `tests/test_base_features.py` (świece ręczne, luki, streak, chunking/restart, prefix, UTC/DST, dostępność, idempotencja, rozszerzenia, silnik live). Wynik pytest: 15 passed in 0.84s.

## 4. Audyt rozszerzeń

| Kandydat | Źródło i pola | Jednostki | Semantyka | Zakres historyczny / luki | Czas dostępności | Odpowiednik live | Wynik porównania | Decyzja |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `log_trade_count_1m` | świece: `trade_count` (deduplikacja `tid` / klucz node_trades); live: WS `trades` `tid`,`time` | log1p(liczba) | transakcje na księdze (zwykłe + likwidacje na księdze), bez backstop/ADL/netting | 850030 minut, null na poprawnych 0; luki = 362 minuty `source_gap` | koniec minuty (jak świeca) | agregacja `trades` po `(coin, tid, time)`, bez stron z vaultem likwidatora | historia: `trade_count` = API `n` na 5177 minutach (niezgodności 0); live: własne N = późniejszy `candleSnapshot.n` (niezgodności 0) | **włączona** |
| `taker_imbalance_1m` | świece: `taker_buy_volume_btc_e8`, `volume_btc_e8` (strona agresora: `side` node_trades, fill z `crossed=true`); live: WS `side` | [−1, 1] | strona agresora, wolumen bazowy BTC, ten sam zbiór transakcji | 850030 minut, null 0, `taker_buy > V`: 0, tid bez takera: {'node_fills': 0, 'node_fills_by_block': 0} | koniec minuty | `side` WsTrade | live: `side` zgodny z agresorem względem poprzedniego bbo w 319/319 transakcji (przeciwnie 0) | **włączona** |
| `last_known_funding_rate` | `fundingHistory`: `time`, `fundingRate` (lokalny plik + polling live) | ułamek / 1 h, bez ×8 ani /8 | rozliczona stawka (nie `funding` z asset ctx, nie `predictedFundings`) | 14173 rekordów, kroki godzin {'1': 14172}, spóźnione rekordy ['2025-07-19 10:14:47.645000+00:00', '2025-07-27 12:01:50.963000+00:00']; plik do 2026-11-03 14:00:00.009000+00:00 | historia: czas rekordu + 60 s (**założenie**); live: pierwszy odbiór | polling publiczny co 15 s (gęsto przy pełnej godzinie) | ponowny odczyt API ostatnich 3 dni: 73 wspólnych, różnice 0; publikacja live: 02:00:00.062: pierwszy odbiór +4.0 s, ostatni polling bez rekordu +0.383 s | **włączona** (opóźnienie historyczne jako założenie) |
| `time_to_next_funding_seconds` | harmonogram godzinowy (pełne godziny UTC) | s, (0, 3600] | następny settlement ściśle po decyzji | harmonogram potwierdzony: 14173 rekordów w kolejnych godzinach | reguła z czasu decyzji | ta sama reguła; kontrola `predictedFundings` HlPerp | `nextFundingTime` ≠ reguła w 5/5 odczytach (API zwracało pełną godzinę ostatniego, nie następnego settlementu) | **włączona** (reguła; pole API nieużywane) |
| `perp_oracle_log_basis` | `asset_ctxs.oracle_px` (archiwum S3, lokalne pliki dzienne); live: WS `activeAssetCtx.oraclePx` | log | close świecy vs oracle as-of decyzji, wiek ≤ 65 s | 802514 migawek co 60.0 s na pełnej minucie (0.9998); brak dnia ['2026-07-08'], 86 luk > 120 s (815 h), ostatnia migawka 2026-11-02 04:44:00+00:00; pokrycie 0.941 | czas migawki archiwum (rzeczywisty czas publikacji nieznany) | `activeAssetCtx` (odbiór co ~1–3 s) | brak porównania tej samej chwili archiwum ↔ live (wymaga S3 dla dnia nagrania; profil `hyperliquid-agent` niedostępny na tej maszynie) | **niewłączona** (probe w audycie i w nagraniu live) |

Pozostała rozbieżność live ↔ historia dla liczby transakcji, wolumenu i imbalance: w minutach z ADL / vault netting (historycznie 157 minut, 0.018%) nie wiadomo, czy publiczny `trades` zawiera te zdarzenia (WS nie ma klasy zdarzenia); backstop jest wyłączany po vaulcie likwidatora (historycznie 29 minut). W nagraniu nie wystąpiło żadne takie zdarzenie, więc tej części nie zweryfikowano.

## 5. Test live

Sesja `20261108T015635Z` (`2026-11-08T01:56:35.727685+00:00` → `2026-11-08T02:01:36.387204+00:00`), budżet 300 s, publiczne kanały WS `trades`, `candle`, `activeAssetCtx`, `bbo` + REST `fundingHistory`, `predictedFundings`, później `candleSnapshot` (tylko porównanie). Nagranie bez adresów użytkowników. Liczniki: {'trades_seen': 349, 'duplicates': 0, 'conflicts': 0, 'late_corrections': 0, 'excluded_party_trades': 0, 'commits': 5}.

| Minuta (UTC) | Stan | Zatwierdzona po `bar_end` [s] | N | O / H / L / C (własne) | V własne | snapshot o/h/l/c/v/n zgodne | log_return_1m | streak | imbalance | funding | do fundingu [s] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01:56 | missing | 2.00 | – | – / – / – / – | – | – | – | – | – | 1.25e-05 | 178 |
| 01:57 | candle | 2.25 | 50 | 75731 / 75732 / 75730 / 75731 | 1.60083 | True | – | 0 | 0.128 | 1.25e-05 | 117.8 |
| 01:58 | candle | 2.16 | 38 | 75732 / 75732 / 75731 / 75731 | 1.07856 | True | 0 | -1 | -0.3408 | 1.25e-05 | 57.84 |
| 01:59 | candle | 2.07 | 56 | 75732 / 75732 / 75723 / 75724 | 0.50948 | True | -9.244e-05 | -2 | 0.4158 | 1.25e-05 | 3598 |
| 02:00 | candle | 2.22 | 93 | 75724 / 75724 / 75708 / 75709 | 1.91223 | True | -0.0001981 | -3 | -0.3379 | 1.25e-05 | 3538 |

- Replay nagranych odbiorów = wynik online (wszystkie pola, bajtowo): **True** (1704 komunikatów, 0.2262 s).
- Batch (kernel batch + kalendarz + funkcje rozszerzeń) na zatwierdzonych wejściach = online: **True** ({'log_return_1m': True, 'candle_body_log_return': True, 'candle_range_relative': True, 'candle_body_pressure': True, 'candle_close_location': True, 'log_volume_btc': True, 'log_volume_change_1m': True, 'signed_candle_streak': True, 'input_state': True, 'time_of_day_sin': True, 'time_of_day_cos': True, 'day_of_week': True, 'log_trade_count_1m': True, 'taker_imbalance_1m': True, 'time_to_next_funding_seconds': True}).
- Restart z checkpointu po komunikacie 696 (3 zatwierdzeń przed): wynik = pełny replay **True**; z ponownym podaniem 300 komunikatów sprzed checkpointu: **True** (46 duplikatów zignorowanych), stan końcowy równy: True.
- Świece własne vs późniejszy `candleSnapshot`: różnice {'o': 0, 'h': 0, 'l': 0, 'c': 0, 'v': 0, 'n': 0}; ostatnia aktualizacja WS `candle` vs snapshot: {'o': 0, 'h': 0, 'l': 0, 'c': 0, 'v': 0, 'n': 0}. Snapshot nie zasila replayu. Uwaga: OHLC API pomija likwidacje — zgodność w tych minutach nie dowodzi zgodności w minutach z likwidacjami.
- Opóźnienie odbioru transakcji (czas lokalny − `time` giełdy, zawiera przesunięcie zegarów): kwantyle 0/50/90/99/100%: 306, 389.9, 478.7, 857.9, 1002 ms; opóźnienie zatwierdzenia 2.0 s; korekty po zatwierdzeniu: 0.
- Zimny start procesu live: rozgrzanie kernela (ładowanie cache Numba / kompilacja) 0.213 s przed połączeniem; poniższe czasy są po rozgrzaniu.
- Czas obliczeń live na krok zatwierdzenia (agregacja minuty + kernel + widoki + rozszerzenia): mediana 0.578 ms, maks. 1.334 ms (5 kroków).
- Mapowanie `t/T` kanału `candle`: `T mod 60 000` = [59999] ms (`t` = otwarcie, `T` = ostatnia milisekunda przedziału). Ostatnia aktualizacja WS po `bar_end`: [-333, -238, -291, 506] ms (ujemna = ostatnia aktualizacja przed końcem przedziału); odbiór aktualizacji kanału `candle` nie jest dowodem finalności, finalność daje reguła zatwierdzenia na własnej agregacji `trades`.

## 6. Pomiary

Sprzęt/wersje jak w docs/PERFORMANCE.md §1 (i7-13650HX 14C/20T, 63,7 GB, Windows 11, Python 3.14, polars 2.1.0, numba 0.68.1). Pomiar: `benchmarks/harness.py` (czas ścienny, szczyt RSS drzewa procesów).

| Przebieg | Czas [s] mediana [min–max] | Szczyt RSS [MB] |
| --- | --- | --- |
| cold_first_build | 29.483 [29.483–29.483] ×1 | 233.0 |
| resume_no_change | 1.829 [1.828–1.832] ×3 | 220.3 |
| force_write_threads_1 | 15.891 [15.757–15.891] ×2 | 237.8 |
| force_write_threads_4 | 5.307 [5.265–5.307] ×2 | 241.7 |
| force_write_threads_8 | 5.298 [5.254–5.298] ×2 | 244.3 |
| force_write_threads_16 | 5.229 [5.223–5.229] ×2 | 242.5 |

- Ostatni pełny przebieg: odczyt 0.0 s, obliczenia 0.0 s, zapis równoległy (4 wątki I/O). Kompilacja kernela po zmianie kodu ~0,59 s; ładowanie z cache Numba ~0,23 s/proces.
- Backend (cały zakres, 3 powtórzenia): kernel Numba z ramką rdzenia 0.099 s vs wyrażenia Polars (same cechy świecowe) 0.249 s → wybrany kernel (też jedyna ścieżka incremental). GPU nie jest użyte: obliczenia to < 3 s z ~6 s, reszta to I/O; transfer i inicjalizacja CUDA nie skróciłyby całego zadania (nieuruchamiane, nieweryfikowane).
- Incremental po rozgrzaniu: 11.79 s dla 850392 wywołań `update_closed_candle` (~13.9 µs/minuta, z restartami).
- Rozmiar wyniku: core 65.8 MB, ext 23.1 MB (ZSTD, 591 partycji dziennych każdy).

## 7. Założenia niepotwierdzalne empirycznie

1. Historyczna dostępność świecy: `decision_time = bar_end` (opóźnienie 0 s) — historia nie przechowuje czasu odbioru; w live zmierzone opóźnienie odbioru + reguła zatwierdzenia dają `committed_at ≈ bar_end + 2 s`. Eksport referencyjny nie dowodzi zgodności opóźnień historycznych; widok z innym opóźnieniem: `decision_view(..., availability_lag_s)`.
2. Publikacja stawki fundingu w historii: czas rekordu + 60 s. Dzisiejszy odczyt API nie dowodzi milisekundy historycznej publikacji; pomiar live (§4) dotyczy jednego settlementu.
3. Kolejność transakcji z tym samym `time` w live: kolejność odbioru (historia: blok + indeks zdarzenia).
4. Brak zdarzeń ADL / vault netting w publicznym `trades` — niezweryfikowane (§4).

## 8. Ograniczenia i blokery

- Brak profilu AWS `hyperliquid-agent` na tej maszynie (`~/.aws` nie istnieje): nie wykonano porównania nagranych `tid` live z archiwum S3 (`node_fills_by_block`) ani archiwum `asset_ctxs` z odbiorem live. To ograniczenie wykonania, nie wynik zaliczony; dotyczy głównie `perp_oracle_log_basis`.
- `harness.py` zapisuje `commit: unknown`, gdy `git` nie jest w PATH PowerShella; commit podaje raport/manifest.
- Test live trwał ≤ 5 min; nie testowano długich rozłączeń (reguła: minuta niekompletna → null) poza testem jednostkowym silnika z reconnectem.
- Etap kończy się na BASE: generatory parametryczne, feature-fit i Studenci wymagają osobnego uzgodnienia.

## 9. Komendy (PowerShell)

```powershell
$env:PYTHONPATH = "src"
.\scripts\run_base_features.ps1                     # inputs, build (resume), check, resume, audit, report
.\scripts\run_base_features.ps1 -Live              # + ograniczony test live (300 s, bez zleceń) i porównania
.\.venv\Scripts\python.exe -m hlhist base-features --stage build --force   # pełne przeliczenie
.\.venv\Scripts\python.exe -m hlhist base-features --stage build --end 2026-11-03T00:00:00Z  # aktualizacja/resume
.\.venv\Scripts\python.exe -m hlhist base-live --stage record --seconds 300
.\.venv\Scripts\python.exe -m hlhist base-live --stage compare [--session <id>]
.\.venv\Scripts\python.exe -m pytest -q tests\test_base_features.py
```

