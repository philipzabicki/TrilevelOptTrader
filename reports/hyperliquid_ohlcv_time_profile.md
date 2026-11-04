# Hyperliquid BTC perp – profil świec OHLCV 1m w czasie (etap 3)

Wygenerowano: 2026-11-04T01:08:15+00:00 · commit analizy: `f8b3f05` · polecenie: `python -m hlhist ohlcv-profile` (sekcja 9).

## 1. Dane wejściowe, zakres, wyłączenia

- Zbiór: promowana wersja **`market-2_parser2.0_cls2.1`** (`BTC/datasets.json`), 852 480 wierszy siatki 1m.
- Filtr zdarzeń: market-2: ordinary_trade + liquidation_on_book (+unknown, flagged); backstop, ADL, vault netting excluded and counted. Wariant zgodny z definicją API (OHLC bez likwidacji) **nie** jest tu używany; porównania dzienne z API stosują liczniki w definicji API (sekcja 7).
- Początek źródła: 2025-03-22 10:48:00+00:00; pierwsza minuta z transakcją: **2025-03-22 10:50:00+00:00** (minuty 10:48–10:49 to luka źródła, nie zerowy handel).
- Koniec analizy zamrożony na **2026-11-03 00:00:00+00:00** (koniec ostatniej pełnej doby UTC). Niegotowy ogon: 1080 minut z danymi źródła od 2026-11-03 00:00:00+00:00 do 2026-11-03 17:59:00+00:00 oraz 360 minut `after_last_source` (opóźniona publikacja archiwum) – poza wszystkimi statystykami, nie traktowane jako brak handlu.
- W analizowanym zakresie: 850 392 minut kalendarza, 850 030 minut z transakcjami, **0 potwierdzonych minut bez transakcji**, 362 minut luki źródła ({'no_source_data': 177, 'degraded_source': 139, 'blocks_without_fills': 46}). Luki grupują się w weekendy ({'Saturday': 195, 'Sunday': 135, 'Thursday': 13, 'Monday': 9, 'Wednesday': 6, 'Tuesday': 4}), zwykle 1–3 minuty; największe skupiska: 2025-06-08 (48), 2025-07-27 (41, zmiana źródła), 2025-07-19 (23).
- Klasy minut: *minuta z transakcjami* (`status=trades`, `quality=valid`), *potwierdzona bez transakcji* (prawdziwe zero), *luka źródła* (nieznane – nigdy zero), wiersze niepewnej klasyfikacji (tu 0). Rozkłady aktywności liczone na minutach obserwowanych (z transakcjami + potwierdzone zera); kształt świec tylko na minutach z transakcjami; zwroty i różnica open–poprzedni close tylko dla dwóch minut z transakcjami oddalonych dokładnie o 60 s (luka przerywa serię).
- Kontrole: UTC `UTC`, minuty unikalne True, posortowane True, regularna siatka 60 s True; naruszenia OHLC 0; ujemny wolumen/licznik 0; minuty z transakcjami o zerowym wolumenie/liczniku 0; VWAP (`volume_quote/volume_btc`) poza [low, high] 0; ceny w pełnych USD: 100.00% (ostatnia cyfra close równomiernie ~10% każda) → **tick = 1 USD** w całym zakresie (≈0,08–0,17 bps zależnie od ceny). Nic nie było winsoryzowane ani poprawiane.
- Jednostki: price USDC per BTC (float = e8 / 1e8), volume_btc in BTC (sz), volume_quote = sum(px*sz) in USDC. `volume_quote` to prawdziwa suma `px·sz` z transakcji (nie `close·volume`).
- Zmiany źródła (bez nakładania): 2025-05-25 14:32:00 → `node_fills`, 2025-07-27 08:50:00 → `node_fills_by_block`; pierwsze 30 dni pochodzi w całości z `node_trades`, ostatnie 30 z `node_fills_by_block`.

## 2. Pierwsze vs późniejsze okresy – tabela główna

Okna pełnych dób UTC: pierwsze 7/30 dni od 2025-03-23, ostatnie 7/30 dni przed końcem analizy; niepełny pierwszy dzień (sobota 22.03 od 10:48) osobno. Wszystkie statystyki minutowe. Pełna tabela: [`tables/hyperliquid_ohlcv_time_profile/windows.csv`](tables/hyperliquid_ohlcv_time_profile/windows.csv).

| metryka | pierwszy dzień (niepełny, sob) | pierwsze 7 | pierwsze 30 | ostatnie 30 | ostatnie 7 | cały zakres |
|---|---:|---:|---:|---:|---:|---:|
| okno (UTC) | 2025-03-22 10:48… | 2025-03-23… | 2025-03-23… | 2026-10-04… | 2026-10-27… | do 2026-11-03 |
| pokrycie (obserwowane / kalendarz) | 99.747% (2 min luki) | 99.950% (5 min luki) | 99.963% (16 min luki) | 99.984% (7 min luki) | 99.970% (3 min luki) | 99.957% (362 min luki) |
| potwierdzone minuty bez transakcji | 0 | 0 | 0 | 0 | 0 | 0 |
| wolumen BTC/min: średnia · p50 | 5.93 · 1.56 | 14.95 · 6.35 | 24.73 · 9.11 | 19.91 · 5.68 | 22.25 · 5.33 | 23.49 · 7.34 |
| wolumen BTC/min: p01 · p05 · p95 · p99 | 0.021 · 0.052 · 24.2 · 95.5 | 0.115 · 0.353 · 58.4 · 124.3 | 0.130 · 0.492 · 99.8 · 221.3 | 0.088 · 0.341 · 84.6 · 216.0 | 0.139 · 0.395 · 99.7 · 266.3 | 0.139 · 0.473 · 97.9 · 240.6 |
| obrót USDC/min: p50 · p99 (mln) | 0.131 · 8.01 | 0.549 · 10.49 | 0.765 · 17.98 | 0.464 · 17.55 | 0.421 · 21.21 | 0.638 · 21.07 |
| transakcje/min: średnia · p50 | 72.2 · 53 | 187.2 · 147 | 270.0 · 193 | 188.5 · 119 | 200.5 · 117 | 271.3 · 176 |
| transakcje/min: p01 · p05 · p95 · p99 | 8 · 13 · 190 · 343 | 22 · 42 · 468 · 775 | 23 · 43 · 745 · 1 312 | 24 · 39 · 538 · 1 180 | 35 · 48 · 602 · 1 338 | 25 · 44 · 801 · 1 564 |
| minut z 1 transakcją · z ≤5 | 0.000% · 0.127% | 0.000% · 0.010% | 0.000% · 0.002% | 0.000% · 0.000% | 0.000% · 0.000% | 0.001% · 0.004% |
| śr. wielkość transakcji BTC (Σvol/Σn) · mediana minut | 0.0822 · 0.0282 | 0.0799 · 0.0435 | 0.0916 · 0.0496 | 0.1056 · 0.0480 | 0.1110 · 0.0453 | 0.0866 · 0.0423 |
| dzienny obrót BTC (mediana dni) | 4 687 | 21 842 | 34 318 | 28 075 | 27 862 | 31 030 |
| dzienna liczba transakcji (mediana dni) | 57 036 | 277 365 | 380 730 | 271 034 | 245 264 | 359 382 |
| zakres ln(H/L) bps: p50 · p95 · p99 · max | 0.83 · 5.1 · 8.5 · 19 | 4.13 · 13.0 · 19.7 · 63 | 5.13 · 20.2 · 34.1 · 187 | 3.25 · 12.3 · 21.5 · 140 | 3.34 · 13.7 · 24.9 · 92 | 3.98 · 16.2 · 28.6 · 647 |
| zakres w tickach: p50 · udział ≤1 tick · ≤2 ticki | 7 · 27.72% · 33.16% | 36 · 4.61% · 5.65% | 43 · 3.76% · 4.64% | 27 · 9.06% · 10.52% | 26 · 8.35% · 9.75% | 34 · 6.31% · 7.53% |
| korpus bps: p50 · p99 | 0.59 · 7.5 | 2.59 · 15.8 | 2.97 · 26.0 | 1.93 · 16.3 | 1.99 · 18.4 | 2.28 · 21.3 |
| górny knot bps: p50 · p95 · p99 | 0.00 · 1.02 · 2.19 | 0.12 · 3.56 · 6.97 | 0.12 · 5.62 · 11.23 | 0.12 · 3.49 · 6.89 | 0.00 · 3.93 · 8.19 | 0.12 · 4.53 · 9.20 |
| dolny knot bps: p50 · p95 · p99 | 0.00 · 0.71 · 2.28 | 0.12 · 3.80 · 6.92 | 0.13 · 5.52 · 10.78 | 0.12 · 3.46 · 6.83 | 0.13 · 3.75 · 7.45 | 0.13 · 4.51 · 9.02 |
| \|zwrot 1m\| bps: p50 · p95 · p99 · max | 0.48 · 4.5 · 7.5 · 14 | 2.62 · 10.1 · 15.8 · 34 | 2.98 · 14.4 · 25.9 · 167 | 1.94 · 9.2 · 16.3 · 115 | 2.04 · 9.9 · 18.4 · 61 | 2.29 · 11.7 · 21.3 · 375 |
| \|open − poprz. close\| bps: p99 · max | 0.59 · 1.3 | 1.26 · 3.7 | 1.60 · 9.1 | 1.03 · 3.6 | 1.04 · 3.1 | 0.97 · 125.8 |
| par zwrotów 60 s (udział minut) | 789 (99.873%) | 10 073 (99.980%) | 43 178 (99.986%) | 43 190 (99.993%) | 10 076 (99.990%) | 849 918 (99.987%) |
| dzienna zmienność √Σr² bps (mediana dni) | 55 | 196 | 221 | 174 | 168 | 193 |
| płaskie świece O=H=L=C | 0.253% | 0.000% | 0.035% | 0.002% | 0.000% | 0.010% |
| niezmieniony close (pary 60 s) | 14.58% | 4.38% | 4.00% | 7.39% | 6.77% | 5.37% |
| \|Δclose\| = 1 tick | 19.14% | 4.21% | 3.56% | 6.51% | 6.46% | 5.30% |
| najdłuższa seria niezm. close (pary) · serii ≥3 | 6 · 8 | 8 · 23 | 8 · 78 | 12 · 156 | 7 · 26 | 19 · 1832 |
| najdłuższa seria płaskich świec | 1 | 0 | 2 | 1 | 0 | 2 |
| minut z likwidacją na książce | 0.00% | 3.33% | 4.35% | 3.48% | 4.03% | 3.99% |
| 1 tick w bps (mediana) | 0.119 | 0.115 | 0.119 | 0.122 | 0.128 | 0.118 |
| źródło | node_trades | node_trades | node_trades | node_fills_by_block | node_fills_by_block | node_fills, node_fills_by_block, node_trades |

**Odczyt (pierwsze 30 vs ostatnie 30 dni):** początek zbioru 1m był **bardziej**, nie mniej aktywny: mediana transakcji/min 193 vs 119 (+62%), mediana wolumenu/min 9.11 vs 5.68 BTC, a zakres świecy p50 5.13 vs 3.25 bps. Mniej było też zastoju w ticku: niezmieniony close 4.00% vs 7.39%, zakres ≤1 tick 3.76% vs 9.06%, serie niezmienionego close ≥3 par 78 vs 156. Płaskich świec praktycznie nie ma w żadnym okresie (0.035% vs 0.002%; w całym zakresie 88 minut, najdłuższa seria 2), a minut z ≤5 transakcjami jest <0,01%. Kształt knotów względnie do zakresu jest podobny; średnia wielkość transakcji w minucie prawie identyczna (rozkład na rys. 4). Liczba minut z luką: 16 vs 7 na 43 200.

**Pierwszy (niepełny) dzień** jest wyraźnie spokojniejszy (p50 53 transakcji/min, zakres p50 0.83 bps, niezmieniony close 14.58%), ale to sobota od 10:50 UTC. W tych samych godzinach innych sobót wartości są podobne lub niższe (tabela niżej) – to profil weekendowy, nie cecha startu zbioru.

| sobota (od 10:50 UTC) | okno | wolumen BTC/min p50 | transakcje/min p50 | zakres bps p50 | zakres ≤1 tick | niezm. close |
|---|---|---:|---:|---:|---:|---:|
| 2025-03-22 | first_day | 1.56 | 53 | 0.83 | 27.7% | 14.6% |
| 2025-03-29 | first30 | 6.13 | 134 | 4.73 | 1.5% | 2.2% |
| 2025-04-05 | first30 | 4.36 | 148 | 3.47 | 2.8% | 4.4% |
| 2025-04-12 | first30 | 11.34 | 210 | 5.15 | 2.2% | 2.0% |
| 2025-04-19 | first30 | 2.09 | 55 | 1.52 | 23.2% | 20.9% |
| 2026-10-10 | last30 | 1.62 | 51 | 0.48 | 38.5% | 27.0% |
| 2026-10-17 | last30 | 2.13 | 69 | 1.59 | 20.1% | 16.6% |
| 2026-10-24 | last30 | 5.73 | 110 | 2.49 | 11.0% | 9.4% |
| 2026-10-31 | last30 | 1.84 | 76 | 1.16 | 26.6% | 18.4% |

## 3. Cała historia 1m – podsumowania dzienne

![przegląd dzienny](figures/hyperliquid_ohlcv_time_profile/01_overview_daily.png)

- Dzienny obrót i liczba transakcji nie mają trendu spadkowego ani wzrostowego od marca 2025; poziom zmienia się z epizodami rynku (np. październik–listopad 2025, luty–marzec 2026, czerwiec 2026). Kreski = mediana dzienna w miesiącu; czerwone słupki = dni z ≥1 minutą luki (prawie wyłącznie soboty/niedziele, kilka minut).
- Zastój w ticku (panel 4) zmienia się w czasie znacznie mocniej niż aktywność: rośnie w spokojnych tygodniach i w okresach niższej ceny BTC, bo 1 USD to wtedy większa część ruchu (szara linia w panelu 6: 1 tick ≈ 0,085 bps przy 118 tys. USD w 07.2025 vs ≈ 0,16 bps przy ~63 tys. USD w 07–08.2026). Najwyższe udziały (do ~60% minut z zakresem ≤1 tick) przypadają na sierpień 2026, nie na początek zbioru.
- Linie przerywane: zmiany źródła danych; na wykresach nie widać przy nich skoku poziomu (sprawdzenie liczbowe w sekcji 7).

Miesięcznie (pełne dane: [`tables/hyperliquid_ohlcv_time_profile/monthly.csv`](tables/hyperliquid_ohlcv_time_profile/monthly.csv); `*` = miesiąc niepełny – pierwszy od 22.03, bieżący do 02.11; dni dzienne w [`daily.csv`](tables/hyperliquid_ohlcv_time_profile/daily.csv)):

| miesiąc | pokrycie | luka min | obrót BTC/dzień p50 | transakcje/min p50 | p01 | wolumen BTC/min p50 | zakres bps p50 · p99 | zakres ticki p50 | ≤1 tick | niezm. close | płaskie | max seria niezm. | √Σr² bps/dzień p50 | tick bps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2025-03* | 99.93% | 10 | 19 687 | 148 | 18 | 5.99 | 4.11 · 21.1 | 35 | 5.2% | 4.5% | 0.015% | 8 | 199 | 0.118 |
| 2025-04 | 99.96% | 17 | 37 017 | 195 | 24 | 9.62 | 5.03 · 34.5 | 44 | 3.9% | 4.1% | 0.042% | 7 | 236 | 0.118 |
| 2025-05 | 99.95% | 22 | 29 471 | 167 | 23 | 8.14 | 3.71 · 25.6 | 38 | 6.1% | 5.9% | 0.018% | 8 | 191 | 0.096 |
| 2025-06 | 99.80% | 87 | 27 888 | 149 | 20 | 7.57 | 3.05 · 21.9 | 32 | 9.0% | 7.4% | 0.019% | 13 | 168 | 0.095 |
| 2025-07 | 99.83% | 76 | 26 959 | 162 | 31 | 7.27 | 2.98 · 19.1 | 34 | 8.3% | 6.7% | 0.018% | 10 | 162 | 0.085 |
| 2025-08 | 99.95% | 21 | 28 140 | 133 | 23 | 6.86 | 3.26 · 19.8 | 37 | 5.9% | 5.1% | 0.013% | 7 | 175 | 0.087 |
| 2025-09 | 99.98% | 8 | 25 712 | 110 | 21 | 5.30 | 2.59 · 16.1 | 29 | 8.6% | 6.7% | 0.023% | 7 | 144 | 0.089 |
| 2025-10 | 99.97% | 14 | 35 592 | 230 | 47 | 9.25 | 4.54 · 29.7 | 52 | 2.2% | 2.5% | 0.000% | 6 | 202 | 0.089 |
| 2025-11 | 99.98% | 10 | 36 528 | 293 | 50 | 10.99 | 6.22 · 32.2 | 60 | 1.0% | 1.5% | 0.005% | 3 | 280 | 0.105 |
| 2025-12 | 99.99% | 5 | 30 754 | 172 | 20 | 5.67 | 4.17 · 29.1 | 37 | 7.0% | 5.6% | 0.004% | 9 | 249 | 0.113 |
| 2026-01 | 99.97% | 12 | 35 711 | 155 | 20 | 5.07 | 3.26 · 28.1 | 30 | 10.0% | 7.7% | 0.034% | 11 | 209 | 0.110 |
| 2026-02 | 99.99% | 6 | 41 324 | 241 | 51 | 10.02 | 7.60 · 46.1 | 52 | 0.9% | 1.8% | 0.000% | 5 | 334 | 0.147 |
| 2026-03 | 99.98% | 7 | 38 126 | 276 | 54 | 10.36 | 6.05 · 32.9 | 42 | 1.2% | 2.2% | 0.000% | 3 | 267 | 0.143 |
| 2026-04 | 99.98% | 9 | 29 929 | 244 | 37 | 7.39 | 4.17 · 24.7 | 31 | 4.7% | 4.3% | 0.002% | 5 | 215 | 0.134 |
| 2026-05 | 99.98% | 10 | 27 731 | 177 | 33 | 5.85 | 3.09 · 19.7 | 24 | 7.6% | 6.2% | 0.002% | 9 | 170 | 0.128 |
| 2026-06 | 99.98% | 9 | 44 312 | 237 | 43 | 10.51 | 5.78 · 34.2 | 37 | 2.2% | 3.0% | 0.002% | 9 | 270 | 0.158 |
| 2026-07 | 99.98% | 10 | 29 752 | 155 | 29 | 6.45 | 3.47 · 21.3 | 22 | 7.8% | 6.1% | 0.000% | 8 | 182 | 0.156 |
| 2026-08 | 99.97% | 12 | 27 435 | 128 | 23 | 5.72 | 2.87 · 25.0 | 20 | 15.3% | 10.6% | 0.002% | 19 | 157 | 0.154 |
| 2026-09 | 99.98% | 8 | 33 482 | 136 | 25 | 6.56 | 3.64 · 22.9 | 29 | 7.9% | 6.5% | 0.007% | 10 | 200 | 0.126 |
| 2026-10 | 99.98% | 9 | 27 862 | 120 | 23 | 5.71 | 3.27 · 21.7 | 27 | 9.4% | 7.6% | 0.004% | 12 | 178 | 0.122 |
| 2026-11* | 100.00% | 0 | 21 641 | 100 | 35 | 3.79 | 2.60 · 16.8 | 20 | 13.1% | 10.0% | 0.000% | 4 | 139 | 0.128 |

## 4. Start zbioru: pierwsze godziny, tydzień i miesiąc

![pierwsze godziny](figures/hyperliquid_ohlcv_time_profile/02_first_hours_day.png)

- Zbiór zaczyna się w sobotę 2025-03-22: źródło od 10:48, dwie minuty luki, pierwsza transakcja 10:50 przy ~84 350 USD. Świece od pierwszej minuty mają po kilkadziesiąt transakcji; nie ma okresu „rozruchu” rynku – to start archiwum, nie rynku (rynek handlował od 2023, sekcja 6).

![pierwszy tydzień i miesiąc](figures/hyperliquid_ohlcv_time_profile/03_first_week_month.png)

- Agregacje 1 h / 4 h wyłącznie do wizualizacji. Pierwszy miesiąc obejmuje spadek do ~75 tys. USD na początku kwietnia 2025 z najwyższą aktywnością okna (do ~1 000 transakcji/min średnio w 4 h). Zastój w ticku pojawia się tylko w nocy/weekendy (np. 19–20.04.2025), tak jak później.

## 5. Pierwsze vs ostatnie 30 dni – rozkłady

![porównanie rozkładów](figures/hyperliquid_ohlcv_time_profile/04_first30_vs_last30.png)

- Osie log1p (`log(1+x)`) pokazują zera w pierwszym przedziale; liczba zer jest w legendzie. Wolumen i liczba transakcji nie mają zer (brak potwierdzonych minut bez handlu). Zera zakresu to płaskie świece (15 vs 1), zera zwrotu to niezmieniony close (1 725 vs 3 193 par).
- Rozkład liczby transakcji ostatnich 30 dni jest przesunięty w lewo o ~⅓, średnia wielkość transakcji się nie zmieniła – różnica wolumenu wynika z liczby transakcji, nie z ich wielkości.
- Panele w tickach: w ostatnich 30 dniach 9% minut ma H−L = 1 USD (pierwsze 30: 3,6%); |Δclose| = 0 lub 1 tick w 14% vs 7,6% par. To jest dyskretyzacja ceny, a nie brak transakcji – minuty te mają dziesiątki transakcji odbijających się między bid i ask.

## 6. Okresy najmniejszej aktywności i anomalie

![najspokojniejsze godziny](figures/hyperliquid_ohlcv_time_profile/08_quiet_hours.png)

| okno | start (UTC) | BTC w 60 min | transakcji | zakres ≤1 tick | niezm. close | H−L godziny USD |
|---|---|---:|---:|---:|---:|---:|
| pierwsze 30 dni | 2025-03-23 04:45 | 26.9 | 1931 | 63% | 30% | 90 |
| między tymi oknami | 2026-08-16 08:34 | 23.1 | 1629 | 97% | 57% | 4 |
| ostatnie 30 dni | 2026-10-04 04:11 | 22.5 | 2340 | 92% | 50% | 24 |

- Najspokojniejsze godziny mają podobny obrót (22–27 BTC/h, ~1 600–2 300 transakcji), ale **różny wygląd**: w marcu 2025 cena nadal przesuwała się schodkami o 90 USD w godzinę, w 2026 stała w paśmie 4–24 USD z >90% minut o zakresie 1 tick. Przy tym samym wolumenie świece późniejszego okresu są bardziej „zamrożone”.

![anomalie](figures/hyperliquid_ohlcv_time_profile/05_anomalies.png)

| minuta (UTC) | O | H | L | C | BTC | transakcji | zakres bps | zwrot bps | likw. na książce | ADL | backstop | dlaczego |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2025-10-10 21:19 | 108 111 | 109 889 | 103 000 | 106 300 | 1 823 | 6 911 | 647 | -169 | 2061 | 1020 | 360 | największy zakres 1m (≤1/dzień) |
| 2025-11-21 07:34 | 83 327 | 83 574 | 80 212 | 83 307 | 2 858 | 12 656 | 411 | -2 | 6363 | 0 | 224 | największy zakres 1m (≤1/dzień) |
| 2026-08-19 15:27 | 67 562 | 70 204 | 67 484 | 69 578 | 6 128 | 16 352 | 395 | 293 | 4629 | 0 | 312 | największy zakres 1m (≤1/dzień) |
| 2026-01-31 18:44 | 75 828 | 77 625 | 75 280 | 77 558 | 1 212 | 6 836 | 307 | 226 | 806 | 0 | 0 | największy zakres 1m (≤1/dzień) |
| 2025-04-22 21:49 | 91 877 | 94 130 | 91 877 | 93 393 | 1 745 | 7 302 | 242 | 164 | 1504 | 0 | 0 | największy zakres 1m (≤1/dzień) |

- 2025-10-10 (krach): największy zakres minuty 647 bps, największy |zwrot| 375 bps, w ciągu doby 31 333 likwidacji na książce, 2 443 ADL, 1 684 backstopów (ADL/backstop wykluczone ze świec), 0 minut luki. Ruch ma ciągłe otoczenie z gigantycznym wolumenem – zachowanie spójne z prawdziwym krachem; brak dowodu błędu danych. Pozostałe ekstremalne minuty (11.2025, 01.2026, 08.2026, 04.2025) mają ten sam wzór: kaskada likwidacji na książce, długi knot, szybki powrót – szczególnie istotne dla cech opartych na high/low.
- Największa różnica open–poprzedni close w całym zbiorze (+126 bps, 2025-10-10 21:17: close 107 409 → open 108 769) jest w tej samej sekwencji krachu; kolejne (−49 bps 2026-08-19 15:28, −27/−24 bps 2025-10-10) też leżą w sesjach masowych likwidacji. Poza nimi p99 tej różnicy ≈ 1 bps (~1 tick): open to zwykle pierwsza transakcja tuż po poprzednim close. Duże różnice to ruch między ostatnią transakcją jednej minuty a pierwszą następnej, nie luka danych (sąsiednie minuty są obecne).
- 10 największych |zwrotów 1m|: [`tables/hyperliquid_ohlcv_time_profile/top_abs_returns.csv`](tables/hyperliquid_ohlcv_time_profile/top_abs_returns.csv); wszystkie z sesji o masowych likwidacjach na książce.

![sezonowość](figures/hyperliquid_ohlcv_time_profile/06_hour_weekday.png)

- Aktywność ma silny profil dobowo-tygodniowy: maksimum w godzinach 13–16 UTC w dni robocze (otwarcie USA), minimum w nocy UTC i w weekendy. Ten sam kształt w pierwszych i ostatnich 30 dniach, przesunięty w dół w 2026. Porównania miesięcy różnią się więc głównie poziomem, nie strukturą doby; okna 7/30 dni obejmują pełne tygodnie, więc nie są obciążone wyborem dni tygodnia (poza niepełnym pierwszym dniem – patrz sekcja 2).

## 7. Dzienna historia API od 2023 i zgodność z lokalnym 1m

- Źródło: publiczne `candleSnapshot` BTC `1d`, pobrane 2026-11-04 00:58:43.993000+00:00 (surowa odpowiedź: `data/hyperliquid/BTC/api_candles_1d/candleSnapshot_1d_20261104T005843Z.json`). 1768 świec od 2022-01-01; 421 początkowych dni ma v=0 i n=0 (świece przed handlem, odrzucone); pierwsza niezerowa: **2023-02-26**; później dni z zerem: 0; brakujące dni: 0; ostatni pełny dzień: 2026-11-03. To obserwacja z API, nie niezależny dowód daty debiutu.
- Definicja API (zmierzona w etapie 2): OHLC tylko ze zwykłych transakcji, `v`/`n` ze wszystkich poza backstopami. Wartości `n` są licznikami API; ich znaczenie przed marcem 2025 nie jest walidowane żadnym lokalnym archiwum.

Weryfikacja punktów kontrolnych z instrukcji (przeliczone z bieżącej odpowiedzi API):

| miesiąc | dni | mediana BTC/dzień (podana → przeliczona) | śr. transakcji/min (podana → przeliczona) |
|---|---:|---:|---:|
| 2023-03 | 31 | 106.5462 → 106.5462 | 15.7731 → 15.7731 |
| 2023-06 | 30 | 29.269495 → 29.2695 | 1.8328 → 1.8328 |
| 2024-10 | 31 | 7024.23017 → 7 024.2302 | 40.6132 → 40.6132 |
| 2025-03 | 31 | 28788.0383 → 28 788.0383 | 243.9255 → 243.9255 |
| 2026-10 | 31 | 27861.98697 → 27 861.9870 | 189.984 → 189.9840 |

Wszystkie punkty kontrolne zgadzają się z przeliczeniem (`Σn/(dni·1440)` to średnia całego miesiąca, nie mediana minut ani udział minut aktywnych).

![API dzienne](figures/hyperliquid_ohlcv_time_profile/07_api_daily_since_2023.png)

Miesięcznie z API (pełna tabela [`tables/hyperliquid_ohlcv_time_profile/api_daily_monthly.csv`](tables/hyperliquid_ohlcv_time_profile/api_daily_monthly.csv)):

| miesiąc | dni | mediana BTC/dzień | min BTC/dzień | śr. transakcji/min | mediana zakresu dnia bps | close |
|---|---:|---:|---:|---:|---:|---:|
| 2023-02* | 3 | 42.0 | 10.7 | 5.20 | 244 | 23 119 |
| 2023-03 | 31 | 106.5 | 15.9 | 15.77 | 449 | 28 463 |
| 2023-04 | 30 | 83.7 | 21.2 | 11.37 | 314 | 29 216 |
| 2023-05 | 31 | 94.3 | 36.4 | 4.82 | 312 | 27 196 |
| 2023-06 | 30 | 29.3 | 6.0 | 1.83 | 278 | 30 459 |
| 2023-07 | 31 | 14.5 | 6.9 | 1.80 | 167 | 29 229 |
| 2023-08 | 31 | 24.9 | 7.0 | 1.81 | 188 | 25 932 |
| 2023-09 | 30 | 62.3 | 7.0 | 1.67 | 229 | 26 975 |
| 2023-10 | 31 | 128.9 | 50.5 | 2.24 | 252 | 34 680 |
| 2023-11 | 30 | 467.4 | 121.4 | 3.42 | 289 | 37 721 |
| 2023-12 | 31 | 1 025.0 | 357.2 | 6.72 | 330 | 42 315 |
| 2024-01 | 31 | 2 775.6 | 699.2 | 22.68 | 383 | 42 562 |
| 2024-02 | 29 | 5 155.6 | 2 340.0 | 75.71 | 297 | 61 201 |
| 2024-03 | 31 | 5 888.5 | 2 281.9 | 50.62 | 555 | 71 412 |
| 2024-04 | 30 | 6 270.1 | 2 868.1 | 78.78 | 480 | 60 661 |
| 2024-05 | 31 | 3 580.9 | 993.8 | 26.99 | 348 | 67 597 |
| 2024-06 | 30 | 4 048.5 | 646.8 | 24.57 | 296 | 62 741 |
| 2024-07 | 31 | 5 569.1 | 2 112.2 | 39.10 | 370 | 64 672 |
| 2024-08 | 31 | 7 513.5 | 2 492.9 | 52.34 | 481 | 58 971 |
| 2024-09 | 30 | 7 560.9 | 1 827.4 | 41.40 | 319 | 63 381 |
| 2024-10 | 31 | 7 024.2 | 1 593.0 | 40.61 | 326 | 70 363 |
| 2024-11 | 30 | 8 084.3 | 2 226.1 | 57.74 | 370 | 96 484 |
| 2024-12 | 31 | 15 364.0 | 5 292.3 | 94.59 | 416 | 93 620 |
| 2025-01 | 31 | 18 659.2 | 5 570.2 | 166.40 | 359 | 102 500 |
| 2025-02 | 28 | 21 526.5 | 7 479.4 | 240.83 | 340 | 84 301 |
| 2025-03 | 31 | 28 788.0 | 8 708.9 | 243.93 | 376 | 82 520 |
| 2025-04 | 30 | 37 016.9 | 9 357.6 | 277.65 | 323 | 94 210 |
| 2025-05 | 31 | 29 471.4 | 12 367.1 | 256.68 | 255 | 104 585 |
| 2025-06 | 30 | 27 888.0 | 5 673.3 | 231.66 | 206 | 107 140 |
| 2025-07 | 31 | 26 958.7 | 7 908.0 | 237.73 | 227 | 115 724 |
| 2025-08 | 31 | 28 139.5 | 7 624.1 | 200.10 | 236 | 108 227 |
| 2025-09 | 30 | 25 712.0 | 5 919.1 | 162.86 | 198 | 114 036 |
| 2025-10 | 31 | 35 592.0 | 10 954.6 | 338.48 | 345 | 109 587 |
| 2025-11 | 30 | 36 527.9 | 9 415.0 | 399.82 | 424 | 90 326 |
| 2025-12 | 31 | 30 753.6 | 4 559.9 | 268.56 | 328 | 87 632 |
| 2026-01 | 31 | 35 711.3 | 4 278.3 | 270.17 | 266 | 78 728 |
| 2026-02 | 28 | 41 323.7 | 12 003.7 | 357.42 | 488 | 66 931 |
| 2026-03 | 31 | 38 126.0 | 13 669.7 | 387.28 | 387 | 68 244 |
| 2026-04 | 30 | 29 929.4 | 9 142.5 | 354.73 | 294 | 76 300 |
| 2026-05 | 31 | 27 730.6 | 11 733.1 | 257.00 | 241 | 73 658 |
| 2026-06 | 30 | 44 312.5 | 16 630.0 | 355.81 | 356 | 58 603 |
| 2026-07 | 31 | 29 752.3 | 10 980.4 | 225.54 | 262 | 62 856 |
| 2026-08 | 31 | 27 435.4 | 4 847.1 | 210.04 | 198 | 78 574 |
| 2026-09 | 30 | 33 481.5 | 7 896.2 | 214.41 | 240 | 83 607 |
| 2026-10 | 31 | 27 862.0 | 5 561.9 | 189.98 | 247 | 77 535 |
| 2026-11* | 3 | 26 474.9 | 11 408.5 | 160.43 | 221 | 77 435 |

- Najmniej aktywne dni całej historii API to 2023: 2023-06-14 (6.0 BTC, n=397), 2023-07-29 (6.9 BTC, n=2557), 2023-08-26 (7.0 BTC, n=2311), 2023-09-09 (7.0 BTC, n=2054), 2023-07-08 (7.5 BTC, n=2545). W połowie 2023 średnio ~1,8 transakcji/min przy 10–30 BTC/dzień – ok. 2–3 rzędy wielkości mniej (×130 w transakcjach, ×2 000 w wolumenie) niż w marcu 2025 (~29 tys. BTC/dzień, ~244 transakcji/min). Od lipca do września 2023 liczba transakcji/min jest niemal stała (~1,6–1,9) przy zmiennym wolumenie – wygląda to na regularny, automatyczny przepływ; z danych dziennych nie da się tego potwierdzić.
- Skok aktywności nastąpił w 2024 (styczeń–kwiecień), a od lutego 2025 dzienny obrót i liczba transakcji są na poziomie zbliżonym do całego lokalnego okresu 1m. Lokalny zbiór zaczyna się więc już w dojrzałym reżimie aktywności; rynek z 2023 to inny reżim (dzienny zakres cen jest podobnego rzędu, ale aktywność nieporównywalna).
- Z danych dziennych **nie** da się wyprowadzić: udziału płaskich minut, rozkładu minutowego, serii zastoju, knotów 1m ani jakości wykonania. Dla 2023–03.2025 wiemy tylko, ile handlowano w dobie i jaki był zakres doby.
- **Zgodność lokalnego 1m z API 1d:** 591 wspólnych dni, 512 z pełnym pokryciem. Liczba transakcji w definicji API (książka + ADL + netting) jest identyczna z `n` API w 499/512 pełnych dni (max różnica 0.287%); wolumen BTC zgadza się co do zaokrąglenia na wszystkich pełnych dniach. Dotyczy to wszystkich trzech źródeł, także `node_trades` w pierwszych miesiącach – **brak śladu niespójności źródeł między początkiem a końcem zbioru**. Mediana różnicy w dniach z luką też wynosi 0.0: API najpewniej powstaje z tych samych danych węzła, więc ta zgodność nie dowodzi kompletności minut luki. Wariant OHLC API (bez likwidacji) nie jest porównywany z głównymi świecami – to znana różnica definicji, nie uszkodzenie.

Przy zmianach źródła (7 dni przed / po):

| granica | okno | pokrycie | transakcje/min p50 | wolumen BTC/min p50 | śr. wielkość transakcji | niezm. close | zakres bps p50 |
|---|---|---:|---:|---:|---:|---:|---:|
| 2025-05-25 14:32 → node_fills | 7d_before | 99.88% | 230 | 15.30 | 0.1128 | 4.1% | 4.96 |
| 2025-05-25 14:32 → node_fills | 7d_after | 99.93% | 169 | 8.55 | 0.1067 | 6.0% | 3.66 |
| 2025-07-27 08:50 → node_fills_by_block | 7d_before | 99.96% | 172 | 7.78 | 0.0911 | 5.5% | 3.40 |
| 2025-07-27 08:50 → node_fills_by_block | 7d_after | 99.58% | 152 | 7.24 | 0.0950 | 4.5% | 3.44 |

- Zmiany przy granicach (np. spadek aktywności po 25.05.2025) mieszczą się w zmienności tydzień do tygodnia i pokrywają się ze zmianą zakresu cen; liczniki dzienne zgadzają się z API po obu stronach granic.

## 8. Wnioski dla projektu

1. **Czy początek zbioru (03.2025) ma mniej aktywnych minut, więcej płaskich świec, dłuższe serie lub inne knoty?** Nie. Minut bez transakcji nie ma w żadnym okresie (0 w całym zakresie). Pierwsze 30 dni ma więcej transakcji/min (p50 193 vs 119), większe zakresy (p50 5.13 vs 3.25 bps), mniej niezmienionych zamknięć (4.00% vs 7.39%), krótsze serie (max 8 vs 12 par) i proporcjonalnie te same knoty (p50 ~0,12 bps = 1 tick w obu). Jedynym spokojnym fragmentem startu jest niepełna pierwsza sobota – typowa dla sobót z całego zbioru.
2. **Aktywność, zmienność BTC, źródła czy kombinacja?** Różnice między okresami idą razem ze zmiennością całego BTC (dzienna √Σr² p50 221 vs 174 bps; ten sam kierunek w dziennych zakresach API) oraz z poziomem ceny, który zmienia względną wielkość ticka (0,119 vs 0,122 bps w tych oknach, ale 0,085–0,16 bps w całym zakresie). Źródła/filtry nie tłumaczą różnic: liczniki dzienne zgadzają się z API w każdym źródle, a granice źródeł nie dają skoku. Korelacja aktywności z zakresem świec nie jest tu traktowana jako przyczynowość.
3. **Rynek z 2023 vs początek zbioru 1m:** z API 1d – w 2023 obrót 10–1 000 BTC/dzień i 1,6–16 transakcji/min, czyli ok. 2–3 rzędy wielkości poniżej marca 2025; aktywność dojrzała w 2024 i od początku 2025 jest stabilna. Dane dzienne pozwalają porównać poziom obrotu, liczby transakcji i zakresu doby; nie pozwalają ocenić struktury minut, zastoju w ticku ani knotów. Wniosków o minutach z 2023 nie wyciągamy.
4. **Osobne reżimy / okres początkowy?** Liczby nie uzasadniają usuwania ani osobnego traktowania początku lokalnego zbioru. Uzasadniają natomiast **raportowanie wyników per reżim zmienności/aktywności** (np. miesiące o wysokiej vs niskiej √Σr², weekend vs dni robocze, okresy niskiej ceny z większym tickiem względnym), bo zastój w ticku zmienia się w czasie kilkukrotnie (miesięcznie 0,9–15% minut z zakresem ≤1 tick, 1,5–10,6% niezmienionych close). Granic nie wybieramy po rentowności. Historii sprzed 03.2025 (inny reżim aktywności) nie należy doklejać do uczenia na danych 1m bez osobnej analizy, nawet jeśli zostanie kupiona.
5. **Cechy wrażliwe na zastój/ticki/skalę wolumenu** (dla Oracle → własne cechy → Student; bez fitowania teraz):
   - zwroty 1m, kierunek świecy, `close==open`, znak zwrotu: 4–14% par ma |Δclose| ≤ 1 tick, więc cechy znaku/kierunku są zdominowane przez odbicie bid/ask w spokojnych godzinach; lepiej horyzonty wielominutowe lub progi wyrażone w tickach i bps jednocześnie;
   - zakres/knoty/ATR w bps: dolna granica = 1 tick, czyli 0,085–0,17 bps zależnie od ceny – ta sama cisza rynkowa daje różne bps w 2025 i 2026; normalizacja przez zmienność kroczącą zamiast stałych progów;
   - wolumen i liczba transakcji: poziom zmienia się z reżimem (×1,5–2 między miesiącami) i z porą doby/dniem tygodnia; używać względnych miar (z-score wobec okna kroczącego, profil godzinowy), nie absolutnych BTC;
   - średnia wielkość transakcji: stabilna między okresami – mało informacji o reżimie;
   - ekstremalne minuty z likwidacjami: knot do 650 bps w minucie; cechy oparte na high/low i stopy w etykietach Oracle trzeba liczyć z tym ogonem (bez winsoryzacji danych; ewentualne obcięcie tylko w cechach, jawnie);
   - luki: 362 minuty, głównie weekendowe; okna cech przerywane luką (`features.window_valid`), zwroty przez lukę nie są liczone.
   Niezależne pipeline'y Oracle pozostają bez zmian; ten raport opisuje dane, nie zmienia konstrukcji.
6. Obrót i liczba transakcji **nie** są miarą płynności książki, spreadu ani market impact; tego tu nie mierzymy i V1 nie dokłada ograniczeń wykonania (sekcja 9).

## 9. Aktualne założenia V1 i powtórzenie analizy

Decyzje użytkownika z 2026-11-04 (nadrzędne wobec etapu 2), zapisane w `trilevel_v1` (`config.py`, `sim.py`, `sizing.py`) i w `reports/hyperliquid_v1_1x_readiness.md` §4:
- **pojedyncze wejście → utrzymanie → wyjście, bez dokładania**; ilość BTC ustalona przy wejściu stała do wyjścia; ponowny sygnał ani wzrost equity nie zwiększają pozycji; flip = zamknięcie + nowe wejście (dwie prowizje);
- limit 1× dotyczy sizingu nowego wejścia (z rezerwą prowizji, slippage i zaokrągleniem do 0,00001 BTC); **brak ciągłego utrzymywania ≤1×** – automatyczna redukcja przy dryfie wyłączona domyślnie (`V1Config.drift_reduction=False`);
- kierunek z konfiguracji (`allow_long`, `allow_short`; bez zmian względem etapu 2). W repo nie ma jeszcze specyfikacji Oracle; wcześniejszy Oracle (osobne repo) generował pary long 1→−1 – zakresu nie rozszerzano;
- **ignorujemy płynność wykonania i własny wpływ na cenę** (brak market impact, limitu udziału w wolumenie, przycinania do obrotu); prowizje i funding zostają; `slippage_bps` (domyślnie 2 bps) to istniejący stały parametr kosztu, nie model płynności;
- luka źródłowa nadal blokuje decyzję – brak ceny nie jest wymyślany; analiza aktywności służy cechom i targetom, nie blokowaniu zleceń.

Powtórzenie (PowerShell, z katalogu repo):

```powershell
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt   # matplotlib do wykresów
.\.venv\Scripts\python.exe -m hlhist ohlcv-profile              # pobiera świeże API 1d (mały odczyt, bez AWS)
.\.venv\Scripts\python.exe -m hlhist ohlcv-profile --no-fetch   # używa ostatniej zapisanej odpowiedzi API
```

Wyniki: ten raport, wykresy `reports/figures/hyperliquid_ohlcv_time_profile/`, tabele CSV `reports/tables/hyperliquid_ohlcv_time_profile/` (windows, monthly, daily, api_daily_monthly, api_vs_local_daily, source_boundaries, anomalies, top_abs_returns, quiet_hours, first_day_vs_same_weekday_hours), pełny wynik JSON `data/hyperliquid/manifests/ohlcv_time_profile.json` (poza git). Analiza czyta tylko świece 1m i ich metadane (bez transakcji, bez S3).
