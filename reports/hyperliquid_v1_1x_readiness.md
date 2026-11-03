# TrilevelOptTrader – gotowość danych do V1 (limit 1×)

Wygenerowano 2026-11-03 18:26 UTC (`python -m hlhist readiness-report`). Kod `1d3093e`, parser `2.0`, definicja świec `market-2`, wersja zbioru `market-2_parser2.0_cls2.1`; promowana wersja: `None` (poprzednia: `None`, promocja None). Wyniki badań muszą podawać tę wersję zbioru.

Oznaczenia: **[F]** fakt potwierdzony w danych/dokumentacji, **[P]** wynik pomiaru, **[H]** hipoteza, **[Z]** jawne założenie V1.

## Werdykt

**BLOCKED** – nowa wersja świec nie została promowana (walidacja nie przeszła lub odbudowa niedokończona).

## 1. Backstopy i inne zdarzenia pozarynkowe

**Co było wcześniej:** poprzedni raport przypisał wszystkie rozbieżności z API backstopom na podstawie jednego obejrzanego rekordu; pozostałe przypadki były hipotezą. Zapisane transakcje v1 nie miały pola `liquidation`.

**Pilot (S3, ~1,18 GB):** 11 godzin `node_fills_by_block` z minutami rozbieżnymi z API, godziny zmienne (2025-10-10 21h, 2025-04-06/07/09 w `node_trades`, 2025-06-05/22 w `node_fills`). Wyniki:
- [F] Surowe rekordy fills mają `liquidation = {liquidatedUser, markPx, method}`; `method` przyjmuje `market` (zlecenie likwidacyjne wykonane na książce) albo `backstop` (przejęcie pozycji przez vault likwidatora, `dir = Liquidated Cross/Isolated Long/Short`, kontrahent `0xb0a5…9540`). Osobno występują `dir = Auto-Deleveraging` (ADL) i `dir = Net Child Vaults` (wewnętrzny netting vaultów HLP, opłata 0). `node_trades` ma tylko `trade_dir_override ∈ {Na, LiquidatedMarket}` w próbkach.
- [P] Na 696 minutach okna API w godzinach pilota: OHLC z samych `ordinary_trade` (bez żadnych likwidacji) oraz wolumen i liczba transakcji ze wszystkich transakcji poza backstopami dają **100% zgodności wszystkich 6 pól** (o, h, l, c, v, n). Wariant „wszystkie transakcje” miał 5 rozbieżności high, 8 low, 1 close, 1 volume; wariant „bez likwidacji” miał 63 rozbieżności wolumenu. Wniosek: API pomija w OHLC *wszystkie* likwidacje, a backstopy także w v/n. Wcześniejsze przypisanie rozbieżności 1–5 USD „backstopom” było błędne: to likwidacje rynkowe wykonane na książce.
- **Decyzja (definicja `market`):** główne świece zawierają `ordinary_trade` i `liquidation_on_book` (prawdziwe transakcje na książce), wykluczają `backstop_transfer`, `adl`, `vault_netting` (zliczane w kolumnach `n_*`, `offbook_volume_btc_e8`). `unknown` zostaje w świecach, ale minuta dostaje `classification_uncertain`, gdy jego wykluczenie zmienia OHLC. Brak filtra `drop_all_liquidations`; kolumny `*_nonliq_e8` służą wyłącznie walidacji z API.

**Cała historia (sidecary v2, liczba transakcji po złączeniu maker/taker):**

| źródło | pliki | ordinary | liq. na książce | backstop | ADL | netting | unknown | wersje parsera |
|---|---|---|---|---|---|---|---|---|
| node_trades | 1 542 | 23 316 355 | 84 640 | 0 | 0 | 0 | 1 | {'2.0': 1542} |
| node_fills_by_block | 246 | 2 929 456 | 21 400 | 0 | 0 | 0 | 0 | {'2.0': 246} |
| node_fills | 1 507 | 21 790 043 | 131 838 | 11 | 0 | 0 | 0 | {'2.0': 1507} |

- `node_trades` surowe znaczniki (poza Open/Close): `{'trade_dir_override=Na': 23316355, 'trade_dir_override=LiquidatedMarket': 84640, 'trade_dir_override=NetChildVaultPositions': 1}`; kontrahenci backstopów: `{}`
- `node_fills_by_block` surowe znaczniki (poza Open/Close): `{'liquidation.method=market': 21400}`; kontrahenci backstopów: `{}`
- `node_fills` surowe znaczniki (poza Open/Close): `{'liquidation.method=market': 131838, 'dir=Liquidated Cross Long': 4, 'liquidation.method=backstop': 11, 'dir=Liquidated Cross Short': 4, 'dir=Liquidated Isolated Short': 3}`; kontrahenci backstopów: `{'0xb0a55f13d22f66e6d495ac98113841b2326e9540': 11}`

**Wpływ na świece (v1 audytowe → v2 market):**

- [P] Minuty z wydarzeniami pozarynkowymi: 5; z nich OHLC zmienia się w 3 minutach; minut z likwidacjami na książce (pozostają): 6 788; minut z `unknown`: 0, `classification_uncertain`: 0.
- [P] Wyłączone zdarzenia: backstop 11, ADL 0, netting 1; wolumen wyłączony 86.5193 BTC.
- [P] Porównanie minut z transakcjami w obu wersjach (182 061): minut ze zmianą OHLC 3.

| pole | zmienione minuty | mediana |Δ| | p90 | p99 | max |Δ| (USD) | max |Δ|/cena |
|---|---|---|---|---|---|---|
| open | 0 | – | – | – | – | 0.00000 |
| high | 2 | 1 543.0 | 2 650.3 | 2 899.4 | 2 927.1 | 0.02569 |
| low | 1 | 495.1 | 495.1 | 495.1 | 495.1 | 0.00492 |
| close | 0 | – | – | – | – | 0.00000 |

- [P] Spójność po wyborze strony maker/taker i deduplikacji: minut, gdzie wolumen v1 − v2 ≠ wolumen wyłączony: 0; liczba transakcji v1 − v2 ≠ liczba wyłączonych: 0 (minut z innym źródłem przypisania: 797). Największe zmiany: `data/hyperliquid/audit/v1_v2_diff_top.parquet`.

## 2. Porównanie z API (`candleSnapshot`)

Zakres API (suma zapisanych migawek, tylko ostatnie 5000 świec na pobranie): ['2026-10-31 03:38:00+00:00', '2026-11-03 16:37:00+00:00']. API nie publikuje wolumenu w walucie kwotowanej, więc `volume_quote` nie jest walidowany. Porównywane są minuty `quality=valid`, nie przy krawędzi luki, nie `thin`.

| wariant | minuty | open | high | low | close | volume (>1e-8) | trade_count | Σ|Δv| BTC | Σ Δv BTC | max |Δv| |
|---|---|---|---|---|---|---|---|---|---|---|

- `main_market` = główne świece; `api_definition` = OHLC ze zwykłych transakcji + v/n z głównych świec (zmierzona definicja API); `v1_audit_all_trades` = poprzednia wersja.
- [P] Minuty głównego wariantu różne od API: 0; z nich z likwidacją na książce w ekstremum/zamknięciu: –. Dowody (key, tid, klasa, cena, ilość, czas, wpływ):

_Brak minut z rozbieżnością w głównym wariancie._

- Nierozstrzygnięte przypadki (wariant `api_definition` ≠ API): 0 – brak.
- [F] Między formatami nie ma wspólnego okresu: `node_trades` kończy się 2025-05-25 14:23:41, `node_fills` zaczyna 14:35:44; `node_fills` kończy się 2025-07-27 08:45:47, by_block zaczyna 08:50. Formaty starsze są walidowane tylko próbkami Tardis (sekcja 6); API pokrywa wyłącznie końcówkę historii.

## 3. Zakres i maska głównego zbioru V1

- [F] Zakres: pierwsza transakcja 2025-03-22 10:48 UTC → koniec danych w chwili budowy (`after_last_source` dalej). Liczba minut wg maski `quality`: `valid`=182 061, `before_first_source`=648, `source_gap`=171

| źródło | source_gap | valid |
|---|---|---|
| node_fills | 8 | 89 723 |
| node_trades | 14 | 92 338 |

**Zasady (zdefiniowane przed jakimkolwiek wynikiem) [Z]:**
- cecha kroczącą o oknie *w* jest ważna tylko, gdy wszystkie *w* minut są `valid` lub `no_trades_confirmed` i następują po sobie (`trilevel_v1.features.window_valid`); po każdej luce obowiązuje nowy warm-up *w* minut; zwrot przez lukę nigdy nie jest liczony jak jeden krok (`log_return`);
- `no_trades_confirmed`: cena = poprzednie zamknięcie, wolumen 0, oznaczone; `source_gap` i `classification_uncertain` nie są wypełniane;
- pozycja otwarta w czasie luki: minuty oznaczone `path_uncertain`; nie zakłada się braku stopa/targetu; badanie sygnałów może używać ważnych minut, a dokładność ścieżki wykonania w epizodach z `path_uncertain` jest raportowana osobno (bez usuwania epizodów po fakcie); zlecenie zwiększające ryzyko, które nie wykona się na najbliższym wykonywalnym barze, jest anulowane;
- dane sprzed 2025-03-22 nie istnieją w sprawdzonych źródłach oficjalnych; okres V1 to dostępny zakres od marca 2025; cel pozyskania starszej historii pozostaje otwarty.

## 4. Limit 1× – definicja i integracja

- [Z] `gross_leverage = Σ|qty_i · mark_i| / equity_strategii ≤ max_gross_leverage = 1.0` (`trilevel_v1.config.V1Config`; konfiguracja odrzuca >1 i ustawienie venue ≠ 1×). Bez nettingu nóg. Equity ≤ 0 → żadnego nowego ryzyka, tylko reduce-only. Kierunek long/short z konfiguracji (`allow_long`, `allow_short`, domyślnie oba).
- **Kontrola przed transakcją** (`sizing.max_increase_qty`, `check_order`): stan po wykonaniu zlecenia i wszystkich oczekujących zleceń zwiększających ryzyko, cena referencyjna + rezerwa slippage (5 bps), equity pomniejszone o rezerwę prowizji (0,045%), ilość zaokrąglana w dół do 0,00001 BTC; zlecenie dostaje cenę ochronną (IOC-limit), więc skok ceny między decyzją a wykonaniem nie przekroczy capu. Reduce-only zawsze dozwolone i nigdy nie odwraca pozycji. Limit nie jest nakazem pełnego 1×.
- **Kontrola dryfu** (`sizing.drift_order`): przy każdej decyzji (zamknięcie świecy 1m) na equity mark-to-market; powyżej capu zlecenie reduce-only do 98% capu na najbliższym wykonywalnym barze. Brak gwarancji intrabar: świece 1m nie dowodzą, że cap był dotrzymany wewnątrz minuty.
- PnL liczony z ilości (bez mnożenia przez dźwignię); prowizja od rzeczywistego notional każdej nogi; funding od pozycji w chwili rozliczenia.
- [F] Short przy 1× nadal może zostać zlikwidowany (dźwignia rośnie z ceną): `liquidation_estimate` liczy cenę likwidacji dla jednej pozycji cross przy MMR 1,25% (połowa marginu początkowego przy 40×), np. short 1× od 100 000 → ok. 197 500; `liquidation_possible` nigdy nie jest ustawiane na false z powodu 1×. Ograniczenia: progi marginu dla dużych pozycji, ścieżka marka wewnątrz świecy, backstop/ADL nie są symulowane.
- Integracja: repo nie miało backtestu, więc dostarczono interfejs (`trilevel_v1.sizing`, `costs`, `features`) i minimalny symulator integracyjny `trilevel_v1.sim` (decyzja na zamknięciu, wykonanie na otwarciu następnego baru ± slippage, nigdy po high/low). Brak strategii, brak handlu live, nic nie jest wysyłane na konto.

## 5. Status kosztów

| element | status | dowód / zakres |
|---|---|---|
| prowizje 2025-03-22 → 2025-05-05 02:00 (v2) | **dokładna taryfa** (dla założonego konta) | tabela tierów 2024 |
| prowizje 2025-05-05 02:00–06:00 | **niepewna granica** | taker None, maker None; resolver rzuca błąd bez jawnej polityki (`exclude`/`earlier`/`later`/`max`); koszt round-trip na 1 USD notional: None |
| prowizje od 2025-05-05 06:00 (v3) | **dokładna taryfa** | potwierdzone w fills 2026-11: taker bez builder fee = 4,5 bps (tier 0), inne stawki = tiery/rabaty |
| funding – jednostki | **potwierdzone wzorem** | od 2025-03-22: – rekordów, zgodność z `(premium+clamp(0,01%−premium,±0,05%))/8`: None; epoka 8h: zgodność z pełnym wzorem 8h None, z wzorem/8 None |
| funding – kwota | **przybliżony** | cena oracle = najnowsza migawka asset_ctxs ≤ rozliczenia, wiek ≤ 300 s; wiek migawki p50/p99: None; wrażliwość (ruch do następnej migawki) p50/p99/max: None – scenariusz, nie zmierzony błąd |
| funding – brak wyceny | **brak wyceny** | – z – rozliczeń w zakresie V1 bez migawki ≤ 300 s (dni: None oraz obcięte pliki asset_ctxs 2026); status `no_price`, nigdy 0 |
| builder fee | **wykluczone podwójne liczenie** | [P] pole `fee` zawiera `builderFee` (`fee − builderFee` = stawki tierów) |
| slippage/spread | **założenie** | parametr symulatora (domyślnie 2 bps) + rezerwa sizingu 5 bps; nie wynika z danych |

[Z] Domyślne konto: tier 0, bez stakingu, bez referrala, bez buildera, taker przy każdym wykonaniu. Pełne wejście i wyjście po 0,045% ≈ 0,09% obróconego notional przed fundingiem i slippage; w kodzie każda noga liczona od swojego notional.
[F] Kolejność zdarzeń: transakcja z czasem < czasu rozliczenia (ms) wchodzi do pozycji; równy milisekundowy czas → traktowana jako po rozliczeniu i oznaczona `same_ms_fill` (kolejność w bloku nie jest publikowana).

## 6. Starsze źródła i uzupełnianie luk

- [F] W sprawdzonych źródłach oficjalnych (S3 `hl-mainnet-node-data`, `hyperliquid-archive`, API) nie znaleziono transakcji BTC przed 2025-03-22. Dowód 2023-02-26 to wyłącznie pierwsza dzienna świeca API z niezerowym wolumenem (n=2514); wcześniejsze dzienne świece mają v=0. Najstarsza dostępna transakcja: 2025-03-22 10:48.
- [F] Tardis: Hyperliquid od 2024-10-29, symbol `BTC` (perpetual) `availableSince 2024-10-29`, kanał `trades` z websocketu (rejestrator w Tokio), od 2024-12-01 z adresami. Zgłoszony incydent: 2026-08-13 14:33–14:36. Bez klucza tylko pierwszy dzień miesiąca; brak sprzedaży pojedynczych zakresów; historia >12 miesięcy wstecz tylko w planie rocznym. Cennik z formularza (2026-11-03, USD/mies.): Perpetuals – Academic 350 (rocznie/kwartalnie, e-mail uczelni), Solo 700, Professional 1000, Business 3000. Zakres 2024-10-29 → 2025-03-22 wymaga planu rocznego (≥ 4 200 USD Academic lub ≥ 8 400 USD Solo za rok) – decyzja użytkownika; nic nie kupiono.
- Adapter: `hlhist.tardis` (`load_csv`, `bars_from`, `compare_day`); po zakupie wystarczy umieścić pliki CSV w `data/hyperliquid/tardis/` i uruchomić porównanie / budowę osobnego produktu.

## 7. Testy i smoke test

- `pytest -q`: **46 passed**
- Pokrycie celowanych testów: zwykła likwidacja na książce zostaje, backstop/ADL wyłączone i zliczone, `unknown` jawny (`test_market_bars`, `test_parsers`); dedup maker/taker i overlap, granice minut, build→validate→promote, przerwany build nie jest promowany, `-Update` dopisuje do tej samej definicji bez duplikatów, zmiana definicji blokuje dopisywanie, wykrycie nieaktualnego dnia (`test_market_bars`, `test_bars`); sizing 1× po kosztach i zaokrągleniu, equity ≤ 0, pending, reduce-only, wzrost dźwigni shorta (`test_v1_sizing`); funding raz na rozliczenie, znak long/short, brak oracle ≠ 0, brak look-ahead, granica taryfy z maja 2025 (`test_v1_costs`); syntetyczny przepływ dane→cechy→sizing→koszty→PnL z luką (`test_v1_smoke`).

## 8. Transfer, miejsce, czas

- Estymacja przed odbudową (`manifests/download_estimate_v2.json`): 378.2 GB, ~34.04 USD wg cennika 0,09 USD/GB, ~1.64 h przy tempie v1, ~11.6 GB lokalnie.
- [P] Faktyczny odczyt odbudowy v2 (statusy ekstrakcji, ostatni przebieg każdego źródła; przerwany pierwszy przebieg `node_trades` doczytał dodatkowo ~6 GB): `node_trades` 8.7 GB / 370 s, `node_fills_by_block` 5.9 GB / 211 s, `node_fills` 31.8 GB / 938 s; razem ostatnie przebiegi 46.5 GB; pilot ~1,18 GB; pobrania kontrolne ~0,4 GB.
- Koszt: wyłącznie **szacunek** wg cennika (~0,09 USD/GB) – nie sprawdzony na rachunku AWS. Żadna usługa nie została kupiona ani uruchomiona.
- Dysk: `{'trades_v1_audit': 8.91, 'trades_v2': 1.88, 'ohlcv_1m_v1_audit': 0.09, 'ohlcv_1m_market': 0.02, 'oracle': 0.16, 'funding': 0.001}` GB; wolne 210.6 GB. Wersje v1 (audytowa) i v2 współistnieją; surowe archiwum nie jest przechowywane lokalnie.

## 9. Komendy PowerShell

```powershell
cd D:\Cloud\filips19\github\TrilevelOptTrader
$env:PYTHONPATH = "$PWD\src"
$py = ".\.venv\Scripts\python.exe"
# pełne odtworzenie (wznawialne; ekstrakcja v2, staged build, walidacja, promocja, kontrole, raporty)
powershell -ExecutionPolicy Bypass -File scripts\run_full.ps1 -Workers 16
# aktualizacja końcówki (ta sama definicja świec; odmawia przy zmianie definicji)
powershell -ExecutionPolicy Bypass -File scripts\run_full.ps1 -Update
# status / walidacja / wersje
& $py -m hlhist status
& $py -m hlhist bars-validate --current
Get-Content data\hyperliquid\BTC\datasets.json
& $py -m hlhist bars-rollback   # powrót do poprzedniej wersji
# kontrole i raporty
& $py -m pytest -q
& $py -m hlhist candles-check
& $py -m hlhist audit-events
& $py -m hlhist readiness
& $py -m hlhist tardis-compare
& $py -m hlhist readiness-report
```

```python
from hlhist.bars import load_bars            # promowana wersja (datasets.json)
from trilevel_v1 import features, sizing, costs, sim
b = load_bars('2025-08-01', '2025-09-01')
ok = features.window_valid(b, 61)            # cecha 60m ważna tylko na ciągłych, używalnych minutach
```
