# TrilevelOptTrader – gotowość danych do V1 (limit 1×)

Wygenerowano 2026-11-04 01:08 UTC (`python -m hlhist readiness-report`). Kod `f8b3f05`, parser `2.0`, definicja świec `market-2`, wersja zbioru `market-2_parser2.0_cls2.1`; promowana wersja: `market-2_parser2.0_cls2.1` (poprzednia: `v1_audit:ohlcv_1m`, promocja 2026-11-03T20:32:29.031297+00:00). Wyniki badań muszą podawać tę wersję zbioru.

Oznaczenia: **[F]** fakt potwierdzony w danych/dokumentacji, **[P]** wynik pomiaru, **[H]** hipoteza, **[Z]** jawne założenie V1.

## Werdykt

**READY_V1_WITH_DECLARED_ASSUMPTIONS** – zakres: 2025-03-22 10:48 UTC → koniec promowanej wersji, BTC perp, świece `market` (`market-2_parser2.0_cls2.1`), z maską `quality`.

- Definicja świec potwierdzona: zdarzenia pozarynkowe sklasyfikowane w danych źródłowych i wyłączone; rekonstrukcja definicji API zgodna w 100% na wszystkich 6 polach w oknie API; minut z niepewną klasyfikacją: 0.
- Założenia, bez których wynik nie jest „dokładny”: funding wyceniany migawką oracle (przybliżenie; rozliczenia bez migawki = `no_price`), okno taryfy 2025-05-05 02:00–06:00 wymaga jawnej polityki, slippage/spread są parametrem, konto domyślne tier 0 bez rabatów, mark ≈ ostatnia cena transakcyjna, brak gwarancji capu wewnątrz minuty, likwidacja tylko szacowana.
- Walidacja z API obejmuje tylko końcówkę historii; formaty `node_trades`/`node_fills` sprawdzone próbkami Tardis z pierwszych dni miesięcy. Brak historii przed 2025-03-22 nie blokuje V1, ale nie wolno deklarować pokrycia od debiutu.
- Symulacja ścieżki wykonania w epizodach przechodzących przez luki (`path_uncertain`) nie jest dokładna.

## 1. Backstopy i inne zdarzenia pozarynkowe

**Co było wcześniej:** poprzedni raport przypisał wszystkie rozbieżności z API backstopom na podstawie jednego obejrzanego rekordu; pozostałe przypadki były hipotezą. Zapisane transakcje v1 nie miały pola `liquidation`.

**Pilot (S3, ~1,18 GB):** 11 godzin `node_fills_by_block` z minutami rozbieżnymi z API, godziny zmienne (2025-10-10 21h, 2025-04-06/07/09 w `node_trades`, 2025-06-05/22 w `node_fills`). Wyniki:
- [F] Surowe rekordy fills mają `liquidation = {liquidatedUser, markPx, method}`; `method` przyjmuje `market` (zlecenie likwidacyjne wykonane na książce) albo `backstop` (przejęcie pozycji przez vault likwidatora, `dir = Liquidated Cross/Isolated Long/Short`, kontrahent `0xb0a5…9540`). Osobno występują `dir = Auto-Deleveraging` (ADL) i `dir = Net Child Vaults` (wewnętrzny netting vaultów HLP, opłata 0). `node_trades` ma w próbkach pilota `trade_dir_override ∈ {Na, LiquidatedMarket}`; w całej historii pojawia się też `NetChildVaultPositions` (najpierw jako `unknown`, od klasyfikatora 2.1 → `vault_netting`, bez ponownego odczytu S3).
- [P] Na 696 minutach okna API w godzinach pilota: OHLC z samych `ordinary_trade` (bez żadnych likwidacji) oraz wolumen i liczba transakcji ze wszystkich transakcji poza backstopami dają **100% zgodności wszystkich 6 pól** (o, h, l, c, v, n). Wariant „wszystkie transakcje” miał 5 rozbieżności high, 8 low, 1 close, 1 volume; wariant „bez likwidacji” miał 63 rozbieżności wolumenu. Wniosek: API pomija w OHLC *wszystkie* likwidacje, a backstopy także w v/n. Wcześniejsze przypisanie rozbieżności 1–5 USD „backstopom” było błędne: to likwidacje rynkowe wykonane na książce.
- **Decyzja (definicja `market`):** główne świece zawierają `ordinary_trade` i `liquidation_on_book` (prawdziwe transakcje na książce), wykluczają `backstop_transfer`, `adl`, `vault_netting` (zliczane w kolumnach `n_*`, `offbook_volume_btc_e8`). `unknown` zostaje w świecach, ale minuta dostaje `classification_uncertain`, gdy jego wykluczenie zmienia OHLC. Brak filtra `drop_all_liquidations`; kolumny `*_nonliq_e8` służą wyłącznie walidacji z API.

**Cała historia (sidecary v2, liczba transakcji po złączeniu maker/taker):**

| źródło | pliki | ordinary | liq. na książce | backstop | ADL | netting | unknown | wersje parsera |
|---|---|---|---|---|---|---|---|---|
| node_trades | 1 542 | 23 316 355 | 84 640 | 0 | 0 | 1 | 0 | {'2.0': 1542} |
| node_fills_by_block | 11 146 | 183 914 881 | 1 562 295 | 2 262 | 2 443 | 411 | 0 | {'2.0': 11146} |
| node_fills | 1 507 | 21 790 043 | 131 838 | 11 | 0 | 0 | 0 | {'2.0': 1507} |

- `node_trades` surowe znaczniki (poza Open/Close): `{'trade_dir_override=Na': 23316355, 'trade_dir_override=LiquidatedMarket': 84640, 'trade_dir_override=NetChildVaultPositions': 1}`; kontrahenci backstopów: `{}`
- `node_fills_by_block` surowe znaczniki (poza Open/Close): `{'liquidation.method=market': 1562295, 'dir=Liquidated Isolated Long': 1063, 'liquidation.method=backstop': 4705, 'dir=Liquidated Cross Long': 3157, 'dir=Net Child Vaults': 411, 'dir=Auto-Deleveraging': 2443, 'dir=Liquidated Cross Short': 133, 'dir=Liquidated Isolated Short': 352}`; kontrahenci backstopów: `{'0xb0a55f13d22f66e6d495ac98113841b2326e9540': 2262}`
- `node_fills` surowe znaczniki (poza Open/Close): `{'liquidation.method=market': 131838, 'dir=Liquidated Cross Long': 4, 'liquidation.method=backstop': 11, 'dir=Liquidated Cross Short': 4, 'dir=Liquidated Isolated Short': 3}`; kontrahenci backstopów: `{'0xb0a55f13d22f66e6d495ac98113841b2326e9540': 11}`

**Wpływ na świece (v1 audytowe → v2 market):**

- [P] Minuty z wydarzeniami pozarynkowymi: 169; z nich OHLC zmienia się w 30 minutach; minut z likwidacjami na książce (pozostają): 33 984; minut z `unknown`: 0, `classification_uncertain`: 0.
- [P] Wyłączone zdarzenia: backstop 2 273, ADL 2 443, netting 411; wolumen wyłączony 12 651.1696 BTC.
- [P] Porównanie minut z transakcjami w obu wersjach (850 870): minut ze zmianą OHLC 30.

| pole | zmienione minuty | mediana |Δ| | p90 | p99 | max |Δ| (USD) | max |Δ|/cena |
|---|---|---|---|---|---|---|
| open | 0 | – | – | – | – | 0.00000 |
| high | 7 | 233.8 | 2 311.4 | 2 865.5 | 2 927.1 | 0.02569 |
| low | 24 | 404.1 | 2 870.9 | 3 818.5 | 3 953.7 | 0.03992 |
| close | 1 | 214.0 | 214.0 | 214.0 | 214.0 | 0.00192 |

- [P] Spójność po wyborze strony maker/taker i deduplikacji: minut, gdzie wolumen v1 − v2 ≠ wolumen wyłączony: 1; liczba transakcji v1 − v2 ≠ liczba wyłączonych: 1 (minut z innym źródłem przypisania: 1 471). Największe zmiany: `data/hyperliquid/audit/v1_v2_diff_top.parquet`.

## 2. Porównanie z API (`candleSnapshot`)

Zakres API (suma zapisanych migawek, tylko ostatnie 5000 świec na pobranie): ['2026-10-31 03:38:00+00:00', '2026-11-03 20:30:00+00:00']. API nie publikuje wolumenu w walucie kwotowanej, więc `volume_quote` nie jest walidowany. Porównywane są minuty `quality=valid`, nie przy krawędzi luki, nie `thin`.

| wariant | minuty | open | high | low | close | volume (>1e-8) | trade_count | Σ|Δv| BTC | Σ Δv BTC | max |Δv| |
|---|---|---|---|---|---|---|---|---|---|---|
| main_market | 5 177 | 0 | 5 | 7 | 2 | 0 | 0 | 0.00000 | 0.00000 | 0.00000 |
| api_definition | 5 177 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00000 | 0.00000 | 0.00000 |
| v1_audit_all_trades | 4 937 | 0 | 5 | 8 | 2 | 1 | 1 | 0.00702 | 0.00702 | 0.00702 |

- `main_market` = główne świece; `api_definition` = OHLC ze zwykłych transakcji + v/n z głównych świec (zmierzona definicja API); `v1_audit_all_trades` = poprzednia wersja.
- [P] Minuty głównego wariantu różne od API: 13; z nich z likwidacją na książce w ekstremum/zamknięciu: 13. Dowody (key, tid, klasa, cena, ilość, czas, wpływ):

| minuta UTC | s3 key | tid | klasa | px | sz | czas | ekstremum własne | API o/h/l/c |
|---|---|---|---|---|---|---|---|---|
| 2026-11-01 08:35 | `node_fills_by_block/hourly/20261101/8.lz4` | 43873784443788 | ordinary_trade | 78065.0 | 0.00017 | 08:35:00.733 | open | 78065.0/78174.0/78064.0/78158.0 |
| 2026-11-01 08:35 | `node_fills_by_block/hourly/20261101/8.lz4` | 521980391751176 | ordinary_trade | 78065.0 | 0.00008 | 08:35:00.733 | open | 78065.0/78174.0/78064.0/78158.0 |
| 2026-11-01 08:35 | `node_fills_by_block/hourly/20261101/8.lz4` | 318479723778366 | ordinary_trade | 78064.0 | 0.00035 | 08:35:01.996 | low | 78065.0/78174.0/78064.0/78158.0 |
| 2026-11-01 23:39 | `node_fills_by_block/hourly/20261101/23.lz4` | 554344628651064 | ordinary_trade | 78337.0 | 0.00127 | 23:39:00.064 | open | 78337.0/78410.0/78312.0/78312.0 |
| 2026-11-01 23:39 | `node_fills_by_block/hourly/20261101/23.lz4` | 505333736444782 | liquidation_on_book | 78413.0 | 0.00056 | 23:39:04.598 | high | 78337.0/78410.0/78312.0/78312.0 |
| 2026-11-01 23:39 | `node_fills_by_block/hourly/20261101/23.lz4` | 1074496701129935 | liquidation_on_book | 78413.0 | 0.01206 | 23:39:04.598 | high | 78337.0/78410.0/78312.0/78312.0 |
| 2026-11-02 00:00 | `node_fills_by_block/hourly/20261102/0.lz4` | 970595713860947 | ordinary_trade | 78326.0 | 0.00043 | 00:00:00.553 | low,open | 78326.0/78405.0/78326.0/78395.0 |
| 2026-11-02 00:00 | `node_fills_by_block/hourly/20261102/0.lz4` | 1033856332570116 | ordinary_trade | 78326.0 | 0.00057 | 00:00:00.553 | low,open | 78326.0/78405.0/78326.0/78395.0 |
| 2026-11-02 00:00 | `node_fills_by_block/hourly/20261102/0.lz4` | 675232106499975 | ordinary_trade | 78326.0 | 0.03926 | 00:00:00.889 | low,open | 78326.0/78405.0/78326.0/78395.0 |
| 2026-11-02 00:01 | `node_fills_by_block/hourly/20261102/0.lz4` | 838189094598862 | ordinary_trade | 78397.0 | 0.02168 | 00:01:00.463 | open | 78397.0/78409.0/78341.0/78386.0 |
| 2026-11-02 00:01 | `node_fills_by_block/hourly/20261102/0.lz4` | 937796901304241 | ordinary_trade | 78397.0 | 0.01282 | 00:01:01.190 | open | 78397.0/78409.0/78341.0/78386.0 |
| 2026-11-02 00:01 | `node_fills_by_block/hourly/20261102/0.lz4` | 319186881409844 | ordinary_trade | 78397.0 | 0.00015 | 00:01:01.392 | open | 78397.0/78409.0/78341.0/78386.0 |
| 2026-11-02 03:24 | `node_fills_by_block/hourly/20261102/3.lz4` | 349624525116862 | ordinary_trade | 78559.0 | 0.00015 | 03:24:00.001 | open | 78559.0/78683.0/78558.0/78676.0 |
| 2026-11-02 03:24 | `node_fills_by_block/hourly/20261102/3.lz4` | 687645951717554 | ordinary_trade | 78559.0 | 0.16394 | 03:24:01.012 | open | 78559.0/78683.0/78558.0/78676.0 |
| 2026-11-02 03:24 | `node_fills_by_block/hourly/20261102/3.lz4` | 905303242677594 | ordinary_trade | 78559.0 | 0.02522 | 03:24:03.237 | open | 78559.0/78683.0/78558.0/78676.0 |
| 2026-11-02 03:25 | `node_fills_by_block/hourly/20261102/3.lz4` | 408052398021388 | ordinary_trade | 78676.0 | 0.00015 | 03:25:00.071 | open | 78676.0/78743.0/78658.0/78658.0 |
| 2026-11-02 03:25 | `node_fills_by_block/hourly/20261102/3.lz4` | 316827278629563 | liquidation_on_book | 78748.0 | 0.01293 | 03:25:28.413 | high | 78676.0/78743.0/78658.0/78658.0 |
| 2026-11-02 03:25 | `node_fills_by_block/hourly/20261102/3.lz4` | 722275371006071 | liquidation_on_book | 78748.0 | 0.42242 | 03:25:28.413 | high | 78676.0/78743.0/78658.0/78658.0 |
| 2026-11-02 13:17 | `node_fills_by_block/hourly/20261102/13.lz4` | 822271468456083 | ordinary_trade | 77677.0 | 0.20435 | 13:17:00.856 | open | 77677.0/77682.0/77626.0/77639.0 |
| 2026-11-02 13:17 | `node_fills_by_block/hourly/20261102/13.lz4` | 541959440975835 | ordinary_trade | 77677.0 | 0.02312 | 13:17:00.856 | open | 77677.0/77682.0/77626.0/77639.0 |
| 2026-11-02 13:17 | `node_fills_by_block/hourly/20261102/13.lz4` | 1114199859612821 | ordinary_trade | 77677.0 | 0.0231 | 13:17:00.856 | open | 77677.0/77682.0/77626.0/77639.0 |
| 2026-11-02 16:11 | `node_fills_by_block/hourly/20261102/16.lz4` | 1118205715030842 | ordinary_trade | 77321.0 | 0.00025 | 16:11:00.904 | open | 77321.0/77357.0/77231.0/77349.0 |
| 2026-11-02 16:11 | `node_fills_by_block/hourly/20261102/16.lz4` | 753242506491350 | ordinary_trade | 77321.0 | 0.02169 | 16:11:00.904 | open | 77321.0/77357.0/77231.0/77349.0 |
| 2026-11-02 16:11 | `node_fills_by_block/hourly/20261102/16.lz4` | 538696157605960 | ordinary_trade | 77321.0 | 0.00574 | 16:11:01.043 | open | 77321.0/77357.0/77231.0/77349.0 |
| 2026-11-02 17:28 | `node_fills_by_block/hourly/20261102/17.lz4` | 136396728967337 | ordinary_trade | 77112.0 | 0.00013 | 17:28:00.136 | open | 77112.0/77196.0/77079.0/77161.0 |
| 2026-11-02 17:28 | `node_fills_by_block/hourly/20261102/17.lz4` | 223940466138351 | ordinary_trade | 77112.0 | 0.00019 | 17:28:00.136 | open | 77112.0/77196.0/77079.0/77161.0 |
| 2026-11-02 17:28 | `node_fills_by_block/hourly/20261102/17.lz4` | 799157748568410 | ordinary_trade | 77112.0 | 0.00127 | 17:28:00.136 | open | 77112.0/77196.0/77079.0/77161.0 |
| 2026-11-02 17:30 | `node_fills_by_block/hourly/20261102/17.lz4` | 745392197094151 | ordinary_trade | 77135.0 | 0.00038 | 17:30:01.502 | high,open | 77135.0/77135.0/77070.0/77085.0 |
| 2026-11-02 17:30 | `node_fills_by_block/hourly/20261102/17.lz4` | 758189969472686 | ordinary_trade | 77135.0 | 0.00022 | 17:30:01.631 | high,open | 77135.0/77135.0/77070.0/77085.0 |
| 2026-11-02 17:30 | `node_fills_by_block/hourly/20261102/17.lz4` | 657870097063771 | ordinary_trade | 77135.0 | 0.00125 | 17:30:01.631 | high,open | 77135.0/77135.0/77070.0/77085.0 |
| 2026-11-02 19:38 | `node_fills_by_block/hourly/20261102/19.lz4` | 959223296144051 | ordinary_trade | 76774.0 | 0.06993 | 19:38:00.019 | open | 76774.0/76787.0/76749.0/76749.0 |
| 2026-11-02 19:38 | `node_fills_by_block/hourly/20261102/19.lz4` | 864503000269227 | ordinary_trade | 76774.0 | 0.006 | 19:38:00.019 | open | 76774.0/76787.0/76749.0/76749.0 |
| 2026-11-02 19:38 | `node_fills_by_block/hourly/20261102/19.lz4` | 645347727005096 | ordinary_trade | 76774.0 | 0.01954 | 19:38:16.351 | open | 76774.0/76787.0/76749.0/76749.0 |
| 2026-11-03 05:30 | `node_fills_by_block/hourly/20261103/5.lz4` | 131085314158794 | ordinary_trade | 76702.0 | 0.06766 | 05:30:00.008 | open | 76702.0/76714.0/76694.0/76713.0 |
| 2026-11-03 05:30 | `node_fills_by_block/hourly/20261103/5.lz4` | 93428179798885 | ordinary_trade | 76702.0 | 0.00016 | 05:30:01.014 | open | 76702.0/76714.0/76694.0/76713.0 |
| 2026-11-03 05:30 | `node_fills_by_block/hourly/20261103/5.lz4` | 911839201734074 | ordinary_trade | 76702.0 | 0.0002 | 05:30:13.898 | open | 76702.0/76714.0/76694.0/76713.0 |
| 2026-11-03 06:12 | `node_fills_by_block/hourly/20261103/6.lz4` | 503191729139984 | ordinary_trade | 76443.0 | 0.009 | 06:12:00.009 | open | 76443.0/76454.0/76342.0/76373.0 |
| 2026-11-03 06:12 | `node_fills_by_block/hourly/20261103/6.lz4` | 590770250227596 | ordinary_trade | 76443.0 | 0.03087 | 06:12:09.592 | open | 76443.0/76454.0/76342.0/76373.0 |
| 2026-11-03 06:12 | `node_fills_by_block/hourly/20261103/6.lz4` | 952640685967129 | ordinary_trade | 76443.0 | 0.10465 | 06:12:09.592 | open | 76443.0/76454.0/76342.0/76373.0 |

- Nierozstrzygnięte przypadki (wariant `api_definition` ≠ API): 0 – brak.
- [F] Między formatami nie ma wspólnego okresu: `node_trades` kończy się 2025-05-25 14:23:41, `node_fills` zaczyna 14:35:44; `node_fills` kończy się 2025-07-27 08:45:47, by_block zaczyna 08:50. Formaty starsze są walidowane tylko próbkami Tardis (sekcja 6); API pokrywa wyłącznie końcówkę historii.

## 3. Zakres i maska głównego zbioru V1

- [F] Zakres: pierwsza transakcja 2025-03-22 10:48 UTC → koniec danych w chwili budowy (`after_last_source` dalej). Liczba minut wg maski `quality`: `valid`=851 110, `before_first_source`=648, `source_gap`=362, `after_last_source`=360

| źródło | source_gap | valid |
|---|---|---|
| node_fills | 8 | 90 249 |
| node_fills_by_block | 117 | 668 523 |
| node_trades | 14 | 92 338 |

- [P] Minuty nieużywalne (luka, niepewna klasyfikacja, poza zakresem): 722; segmentów luk: 112 (mediana/p90/max długości: {'0.5': 2.0, '0.9': 5.0, '1.0': 360.0}).

| przykładowa cecha | okno (min) | minuty ważne | wykluczone | w tym przez warm-up | udział ważnych |
|---|---|---|---|---|---|
| ret_1m | 2 | 850 998 | 834 | 112 | 0.99902 |
| ret_15m | 16 | 849 643 | 2 189 | 1 467 | 0.99743 |
| ret_60m | 61 | 845 816 | 6 016 | 5 294 | 0.99294 |
| vol_240m | 241 | 830 516 | 21 316 | 20 594 | 0.97498 |
| ret_1d | 1441 | 730 798 | 121 034 | 120 312 | 0.85791 |

Najdłuższe segmenty nieużywalnych minut:

| start | koniec | minuty |
|---|---|---|
| 2026-11-03 18:00:00 | 2026-11-04 00:00:00 | 360 |
| 2025-06-08 09:45:00 | 2025-06-08 10:27:00 | 42 |
| 2025-07-19 09:54:00 | 2025-07-19 10:16:00 | 22 |
| 2025-06-21 09:18:00 | 2025-06-21 09:31:00 | 13 |
| 2025-06-28 08:16:00 | 2025-06-28 08:27:00 | 11 |
| 2025-05-25 14:24:00 | 2025-05-25 14:35:00 | 11 |
| 2025-08-23 08:48:00 | 2025-08-23 08:58:00 | 10 |
| 2025-07-27 11:54:00 | 2025-07-27 12:03:00 | 9 |
| 2025-07-12 08:48:00 | 2025-07-12 08:54:00 | 6 |
| 2025-10-16 10:02:00 | 2025-10-16 10:08:00 | 6 |

**Zasady (zdefiniowane przed jakimkolwiek wynikiem) [Z]:**
- cecha kroczącą o oknie *w* jest ważna tylko, gdy wszystkie *w* minut są `valid` lub `no_trades_confirmed` i następują po sobie (`trilevel_v1.features.window_valid`); po każdej luce obowiązuje nowy warm-up *w* minut; zwrot przez lukę nigdy nie jest liczony jak jeden krok (`log_return`);
- `no_trades_confirmed`: cena = poprzednie zamknięcie, wolumen 0, oznaczone; `source_gap` i `classification_uncertain` nie są wypełniane;
- pozycja otwarta w czasie luki: minuty oznaczone `path_uncertain`; nie zakłada się braku stopa/targetu; badanie sygnałów może używać ważnych minut, a dokładność ścieżki wykonania w epizodach z `path_uncertain` jest raportowana osobno (bez usuwania epizodów po fakcie); zlecenie zwiększające ryzyko, które nie wykona się na najbliższym wykonywalnym barze, jest anulowane;
- danych transakcyjnych sprzed 2025-03-22 nie znaleziono w sprawdzonych źródłach oficjalnych; okres V1 to dostępny zakres od marca 2025; cel pozyskania starszej historii pozostaje otwarty.

## 4. Limit 1× – definicja i integracja

- [Z] Kontrakt pozycji V1 (decyzja użytkownika 2026-11-04, nadrzędna wobec etapu 2): **pojedyncze wejście → utrzymanie → wyjście, bez dokładania**. Ilość BTC ustalona przy wejściu jest stała do wyjścia; ponowny sygnał ani wzrost equity jej nie zwiększają; sygnał 0 = wyjście; sygnał przeciwny = flip, czyli zamknięcie i nowe wejście na tym samym otwarciu (dwie prowizje). Kierunek z konfiguracji (`allow_long`, `allow_short`, domyślnie oba – bez zmian); w repo nie ma jeszcze specyfikacji Oracle, a wcześniejszy Oracle w osobnym repo generował pary long 1→−1 (spot). Wyłączona strona tylko zamyka pozycję.
- [Z] Limit 1× dotyczy **sizingu nowego wejścia**: `|qty · cena| / equity_strategii ≤ 1.0` po rezerwie prowizji (0,045%) i slippage (5 bps), z zaokrągleniem w dół do 0,00001 BTC (`sizing.max_increase_qty`); bez nettingu nóg; equity ≤ 0 → brak wejścia; konfiguracja odrzuca >1 i ustawienie venue ≠ 1×. Wejście ma cenę ochronną i jest ponownie wymiarowane po cenie otwarcia wykonania (przycięcie lub anulowanie; `entries_clipped_at_execution`).
- [Z] **Brak ciągłego utrzymywania ≤1×**: dryf ceny po wejściu może podnieść faktyczną dźwignię (szczególnie shorta) i nie wymusza redukcji. Wcześniejsza automatyczna redukcja reduce-only (`sizing.drift_order`) jest wyłączona w domyślnej konfiguracji (`V1Config.drift_reduction=False`) i dostępna tylko jawnie. Usterka z etapu 2 (dokupienie shorta przy skoku ceny → 1,024×) dotyczyła dokładania, którego V1 już nie ma.
- [Z] V1 ignoruje ograniczenia płynności wykonania i własny wpływ na cenę (brak market impact, limitu udziału w wolumenie, przycinania do obrotu). Prowizje i funding zostają. `slippage_bps` (domyślnie 2 bps) to osobny stały parametr kosztu, nie model płynności. Brak ceny w luce źródłowej nadal blokuje decyzję (nie wymyślamy ceny).
- PnL liczony z ilości (bez mnożenia przez dźwignię); prowizja od rzeczywistego notional każdej nogi; funding od pozycji w chwili rozliczenia.
- [F] Short przy 1× nadal może zostać zlikwidowany (dźwignia rośnie z ceną): `liquidation_estimate` liczy cenę likwidacji dla jednej pozycji cross przy MMR 1,25% (połowa marginu początkowego przy 40×), np. short 1× od 100 000 → ok. 197 500; `liquidation_possible` nigdy nie jest ustawiane na false z powodu 1×. Ograniczenia: progi marginu dla dużych pozycji, ścieżka marka wewnątrz świecy, backstop/ADL nie są symulowane.
- Integracja: repo nie miało backtestu, więc dostarczono interfejs (`trilevel_v1.sizing`, `costs`, `features`) i minimalny symulator integracyjny `trilevel_v1.sim` (decyzja na zamknięciu, wykonanie na otwarciu następnego baru ± slippage, nigdy po high/low). Brak strategii, brak handlu live, nic nie jest wysyłane na konto.

## 5. Status kosztów

| element | status | dowód / zakres |
|---|---|---|
| prowizje 2025-03-22 → 2025-05-05 02:00 (v2) | **dokładna taryfa** (dla założonego konta) | tabela tierów 2024 |
| prowizje 2025-05-05 02:00–06:00 | **niepewna granica** | taker {'earlier': 0.00035, 'later': 0.00045}, maker {'earlier': 0.0001, 'later': 0.00015}; resolver rzuca błąd bez jawnej polityki (`exclude`/`earlier`/`later`/`max`); koszt round-trip na 1 USD notional: {'earlier': 0.0007, 'later': 0.0009} |
| prowizje od 2025-05-05 06:00 (v3) | **dokładna taryfa** | potwierdzone w fills 2026-11: taker bez builder fee = 4,5 bps (tier 0), inne stawki = tiery/rabaty |
| funding – jednostki | **potwierdzone wzorem** | od 2025-03-22: 14 188 rekordów, zgodność z `(premium+clamp(0,01%−premium,±0,05%))/8`: 1.0; epoka 8h: zgodność z pełnym wzorem 8h 1.0, z wzorem/8 0.0 |
| funding – kwota | **przybliżony** | cena oracle = najnowsza migawka asset_ctxs ≤ rozliczenia, wiek ≤ 300 s; wiek migawki p50/p99: {'0.5': 0.038, '0.99': 0.134, '1.0': 240.044}; wrażliwość (ruch do następnej migawki) p50/p99/max: {'0.5': 0.0002723614979882605, '0.99': 0.0023499080809826433, '0.999': 0.004626401608098805, '1.0': 0.009956352178517092} – scenariusz, nie zmierzony błąd |
| funding – brak wyceny | **brak wyceny** | 818 z 14 188 rozliczeń w zakresie V1 bez migawki ≤ 300 s (dni: ['2026-07-08'] oraz obcięte pliki asset_ctxs 2026); status `no_price`, nigdy 0 |
| builder fee | **wykluczone podwójne liczenie** | [P] pole `fee` zawiera `builderFee` (`fee − builderFee` = stawki tierów) |
| slippage/spread | **założenie** | parametr symulatora (domyślnie 2 bps) + rezerwa sizingu 5 bps; nie wynika z danych |

[Z] Domyślne konto: tier 0, bez stakingu, bez referrala, bez buildera, taker przy każdym wykonaniu. Pełne wejście i wyjście po 0,045% ≈ 0,09% obróconego notional przed fundingiem i slippage; w kodzie każda noga liczona od swojego notional.
[F] Kolejność zdarzeń: transakcja z czasem < czasu rozliczenia (ms) wchodzi do pozycji; równy milisekundowy czas → traktowana jako po rozliczeniu i oznaczona `same_ms_fill` (kolejność w bloku nie jest publikowana).

## 6. Starsze źródła i uzupełnianie luk

- [F] W sprawdzonych źródłach oficjalnych (S3 `hl-mainnet-node-data`, `hyperliquid-archive`, API) nie znaleziono transakcji BTC przed 2025-03-22. Dowód 2023-02-26 to wyłącznie pierwsza dzienna świeca API z niezerowym wolumenem (n=2514); wcześniejsze dzienne świece mają v=0. Najstarsza dostępna transakcja: 2025-03-22 10:48.
- [F] Tardis: Hyperliquid od 2024-10-29, symbol `BTC` (perpetual) `availableSince 2024-10-29`, kanał `trades` z websocketu (rejestrator w Tokio), od 2024-12-01 z adresami. Zgłoszony incydent: 2026-08-13 14:33–14:36. Bez klucza tylko pierwszy dzień miesiąca; brak sprzedaży pojedynczych zakresów; historia >12 miesięcy wstecz tylko w planie rocznym. Cennik z formularza (2026-11-03, USD/mies.): Perpetuals – Academic 350 (rocznie/kwartalnie, e-mail uczelni), Solo 700, Professional 1000, Business 3000. Zakres 2024-10-29 → 2025-03-22 wymaga planu rocznego (≥ 4 200 USD Academic lub ≥ 8 400 USD Solo za rok) – decyzja użytkownika; nic nie kupiono.

| dzień | trades Tardis | trades S3 | dopasowane | tylko Tardis | tylko S3 (klasy) | minuty S3/Tardis | rozb. o/h/l/c/v/n | luki S3 z trades w Tardis |
|---|---|---|---|---|---|---|---|---|
| 2024-11-01 | 89 674 | – | – | – | no S3 trades for this day | | | |
| 2024-12-01 | 42 301 | – | – | – | no S3 trades for this day | | | |
| 2025-01-01 | 80 533 | – | – | – | no S3 trades for this day | | | |
| 2025-02-01 | 225 333 | – | – | – | no S3 trades for this day | | | |
| 2025-03-01 | 271 060 | – | – | – | no S3 trades for this day | | | |
| 2025-04-01 | 378 537 | 378 853 | 378 537 | 0 | 316 {'ordinary_trade': 316} | 1440/1439 | 1/0/1/0/1/1 | 0/0 |
| 2025-05-01 | 309 454 | 309 487 | 309 454 | 0 | 33 {'ordinary_trade': 33} | 1440/1440 | 1/0/0/0/3/3 | 0/0 |
| 2025-06-01 | 196 794 | 196 897 | 196 794 | 0 | 103 {'ordinary_trade': 103} | 1436/1436 | 1/1/1/1/2/2 | 0/4 |
| 2025-07-01 | 285 618 | 285 624 | 285 618 | 0 | 6 {'ordinary_trade': 6} | 1440/1440 | 0/0/0/0/2/2 | 0/0 |
| 2025-08-01 | 564 338 | 564 339 | 564 338 | 0 | 1 {'ordinary_trade': 1} | 1440/1440 | 0/0/0/0/1/1 | 0/0 |
| 2025-09-01 | 342 733 | 342 733 | 342 733 | 0 | 0 {} | 1440/1440 | 0/0/0/0/0/0 | 0/0 |
| 2025-10-01 | 339 655 | 339 656 | 339 655 | 0 | 1 {'ordinary_trade': 1} | 1440/1440 | 0/0/0/0/1/1 | 0/0 |
| 2025-11-01 | 207 301 | 207 306 | 207 301 | 0 | 5 {'ordinary_trade': 5} | 1438/1438 | 0/0/0/0/1/1 | 0/2 |
| 2025-12-01 | 787 001 | 787 314 | 787 001 | 0 | 313 {'ordinary_trade': 313} | 1440/1440 | 1/0/0/0/2/2 | 0/0 |
| 2026-01-01 | 133 730 | 134 069 | 133 730 | 0 | 339 {'ordinary_trade': 339} | 1440/1440 | 2/0/0/0/10/10 | 0/0 |
| 2026-02-01 | 734 960 | 737 880 | 734 960 | 0 | 2 920 {'ordinary_trade': 2920} | 1440/1440 | 6/5/3/5/15/15 | 0/0 |
| 2026-03-01 | 541 237 | 541 557 | 541 237 | 0 | 320 {'ordinary_trade': 320} | 1438/1438 | 2/0/1/3/13/13 | 0/2 |
| 2026-04-01 | 633 065 | 633 128 | 633 065 | 0 | 63 {'ordinary_trade': 63} | 1440/1440 | 0/0/0/0/8/8 | 0/0 |
| 2026-05-01 | 468 679 | 468 736 | 468 679 | 0 | 57 {'ordinary_trade': 57} | 1440/1440 | 0/0/0/1/10/10 | 0/0 |
| 2026-06-01 | 538 693 | 538 872 | 538 693 | 0 | 179 {'ordinary_trade': 179} | 1440/1440 | 1/0/0/1/8/8 | 0/0 |
| 2026-07-01 | 564 473 | 564 619 | 564 473 | 0 | 146 {'ordinary_trade': 145, 'vault_netting': 1} | 1440/1440 | 0/0/0/0/19/19 | 0/0 |
| 2026-08-01 | 125 555 | 125 575 | 125 555 | 0 | 20 {'ordinary_trade': 20} | 1437/1437 | 0/0/1/0/7/7 | 0/3 |
| 2026-09-01 | 360 024 | 360 097 | 360 024 | 0 | 73 {'ordinary_trade': 73} | 1440/1440 | 0/0/2/0/9/9 | 0/0 |
| 2026-10-01 | 294 078 | 294 136 | 294 078 | 0 | 58 {'ordinary_trade': 58} | 1440/1440 | 0/0/1/0/6/6 | 0/0 |
| 2026-11-01 | 163 640 | 163 663 | 163 640 | 0 | 23 {'ordinary_trade': 22, 'backstop_transfer': 1} | 1440/1440 | 0/0/0/0/10/10 | 0/0 |

- Dopasowanie po `tid` (formaty fills) lub po (czas ms, cena, ilość) dla `node_trades` (brak `tid`). Kolumna „matched_by_class” w `manifests/tardis_compare.json` pokazuje, które klasy S3 są obecne w feedzie websocket. Bezpłatne pierwsze dni miesiąca to próbki, nie ciągłe pokrycie; zgodności całej historii nie ekstrapolowano. Świece z Tardis mają osobną nazwę produktu (`tardis_ws_trades`) i nie są mieszane z S3.
- Adapter: `hlhist.tardis` (`load_csv`, `bars_from`, `compare_day`); po zakupie wystarczy umieścić pliki CSV w `data/hyperliquid/tardis/` i uruchomić porównanie / budowę osobnego produktu.

## 7. Testy i smoke test

- `pytest -q`: **53 passed in 1.94s**
- Pokrycie celowanych testów: zwykła likwidacja na książce zostaje, backstop/ADL wyłączone i zliczone, `unknown` jawny (`test_market_bars`, `test_parsers`); dedup maker/taker i overlap, granice minut, build→validate→promote, przerwany build nie jest promowany, `-Update` dopisuje do tej samej definicji bez duplikatów, zmiana definicji blokuje dopisywanie, wykrycie nieaktualnego dnia (`test_market_bars`, `test_bars`); sizing 1× po kosztach i zaokrągleniu, equity ≤ 0, pending, reduce-only, wzrost dźwigni shorta (`test_v1_sizing`); stała ilość w otwartej pozycji, brak dokładania i wymuszonej redukcji, flip = zamknięcie + wejście (`test_v1_smoke`); funding raz na rozliczenie, znak long/short, brak oracle ≠ 0, brak look-ahead, granica taryfy z maja 2025 (`test_v1_costs`); syntetyczny przepływ dane→cechy→sizing→koszty→PnL z luką (`test_v1_smoke`).
- Integracja na prawdziwych danych (['2025-10-06', '2025-10-13'], 10 080 minut, stały naprzemienny cel ±1 co 6 h – **test integracji, nie wynik inwestycyjny**): wypełnień 55, max dźwignia przy wejściu 0.9997, max dźwignia w logu 1.0322 (dryf ceny przy stałej ilości, bez wymuszonej redukcji), wejść 28.0, flipów 27.0, prowizje 235.45 USD ({'exact_schedule': 55}), funding 0.03 USD ({'approx_oracle_snapshot': 167, 'flat': 1}), anulowane zlecenia 0.0, przycięte przy wykonaniu 0.0, minut `path_uncertain` 2.0, reszta księgowa 7.28e-12.

## 8. Transfer, miejsce, czas

- Estymacja przed odbudową (`manifests/download_estimate_v2.json`): 378.2 GB, ~34.04 USD wg cennika 0,09 USD/GB, ~1.64 h przy tempie v1, ~11.6 GB lokalnie.
- [P] Faktyczny odczyt odbudowy v2 (statusy ekstrakcji, ostatni przebieg każdego źródła; przerwany pierwszy przebieg `node_trades` doczytał dodatkowo ~6 GB): `node_trades` 8.7 GB / 370 s, `node_fills_by_block` 331.5 GB / 7506 s, `node_fills` 31.8 GB / 938 s; razem ostatnie przebiegi 372.0 GB; pilot ~1,18 GB; pobrania kontrolne ~0,4 GB.
- Koszt: wyłącznie **szacunek** wg cennika (~0,09 USD/GB) – nie sprawdzony na rachunku AWS. Żadna usługa nie została kupiona ani uruchomiona.
- Dysk: `{'trades_v1_audit': 8.91, 'trades_v2': 11.41, 'ohlcv_1m_v1_audit': 0.09, 'ohlcv_1m_market': 0.11, 'oracle': 0.16, 'funding': 0.001}` GB; wolne 180.8 GB. Wersje v1 (audytowa) i v2 współistnieją; surowe archiwum nie jest przechowywane lokalnie.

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
