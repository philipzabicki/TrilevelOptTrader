# Hyperliquid BTC perp — backtest kontrolny FLAT / HOLD_LONG / HOLD_SHORT (etap 4)

Wygenerowano: 2026-11-04T02:05:36+00:00 · kod: `363b804` · polecenie: `hlhist control-backtest` (§9). To benchmark kontrolny księgowania, **nie strategia i nie ocena przewagi inwestycyjnej**.

## 1. Werdykt

- **Niezależna kontrola księgowania: PRZESZŁO.** Silnik (ledger zdarzeń + minutowa ścieżka) i osobne obliczenie analityczne dla stałego q (inne ścieżki kodu: `merge_asof`, plik taryfy czytany wprost, wzór sizingu rozpisany) dają te same q, ceny wykonania, PnL cenowy, prowizje, funding i kapitał końcowy z tolerancją 1e-06 USDC (§6). FLAT jest dokładnie stały. Drugi przebieg na tym samym wejściu daje identyczny ledger (skrót `f73a6c3518dda2bd` = `f73a6c3518dda2bd`).
- Funding obu pozycji: **COMPLETE_UNDER_DECLARED_APPROXIMATION** — każdy settlement ma stawkę i cenę odniesienia; część cen to jawne proxy (close świecy), więc wynik nie jest dokładną rekonstrukcją historyczną (§4).
- Zysk/strata longa lub shorta nie jest kryterium zaliczenia. PnL cenowy zależy wyłącznie od ceny BTC na początku i końcu zakresu, funding od sumy historycznych stawek; nic z tego nie mówi o jakości przyszłego Oracle ani o przewadze inwestycyjnej.
- **Można przejść do wdrożenia uzgodnionego Oracle** na tym kontrakcie wykonania i księgowania; ograniczenia z §7 pozostają jawnymi założeniami.

## 2. Wyniki trzech scenariuszy

Kapitał startowy 10 000 USDC osobno dla każdego scenariusza (konta nie są współdzielone ani kompensowane). Koszty: historyczna taryfa taker, poziom 0, bez staking/referral/builder; slippage = 0 bps, market impact = 0.

| | FLAT | HOLD_LONG | HOLD_SHORT |
|---|---:|---:|---:|
| wejście (open świecy) | – | 2025-03-22 10:50:00+00:00 | 2025-03-22 10:50:00+00:00 |
| cena wejścia [USD] | – | 84 352 | 84 352 |
| wyjście (close świecy) | – | 2026-11-02 23:59:00+00:00 | 2026-11-02 23:59:00+00:00 |
| cena wyjścia [USD] | – | 76 805 | 76 805 |
| ilość BTC (stała) | 0 | +0.11850 | -0.11850 |
| notional na wejściu [USDC] | 0 | 9 995.71 | 9 995.71 |
| ekspozycja na wejściu (po prowizji) | 0 | 0.99992× | 0.99992× |
| PnL cenowy [USDC] | 0.00 | -894.32 | 894.32 |
| prowizje (wejście + wyjście) [USDC] | 0.00 | 7.59 (3.50 + 4.10) | 7.59 (3.50 + 4.10) |
| stawki prowizji wejście / wyjście | – | 0.00035 / 0.00045 | 0.00035 / 0.00045 |
| funding netto [USDC] | 0.00 | -1 456.07 | 1 456.07 |
| kapitał końcowy [USDC] | 10 000.00 | 7 642.01 | 12 342.80 |
| stopa zwrotu netto | 0.00% | -23.58% | 23.43% |
| max obsunięcie (close minut) | 0.00% | -60.24% | -48.58% |
| — moment dna | – | 2026-07-01 01:12:00+00:00 | 2025-07-14 07:38:00+00:00 |
| min. kapitał: close minuty / niekorzystny low-high | – | 5 664 / 5 658 | 5 748 / 5 747 |
| max \|q·P\|/equity po wejściu (pomiar) | – | 1.210× | 2.558× |
| settlementy w pozycji / bez ceny / bez stawki | 0 | 14173 / 0 / 0 | 14173 / 0 / 0 |
| kompletność wyceny fundingu | NOT_APPLICABLE | COMPLETE_UNDER_DECLARED_APPROXIMATION | COMPLETE_UNDER_DECLARED_APPROXIMATION |

Po wejściu ekspozycja nie jest ograniczana: short przy szczycie BTC (~126 tys. USD) miał 2.56× kapitału, long przy dnie 1.21× — to pomiar, nie sygnał redukcji. Prosty szacunek likwidacji shorta z chwili wejścia (MMR 0.0125, bez fundingu): ~166 628 USD; long 1× nie ma ceny likwidacji > 0.

Tabela: `tables/hyperliquid_control_backtest/results.csv`. Minuty w pozycji na wycenie nieaktualnej (luka źródła, ostatni close): 360. Minuty z kapitałem ≤ 0: long 0, short 0; minuty z kapitałem ≤ marginesu utrzymania (MMR 0.0125 × |q·P|, na close): long 0, short 0. Prosta kontrola nie certyfikuje braku ryzyka likwidacji (brak ścieżki mark wewnątrz minuty, brak progów marginu).

![Kapitał i obsunięcia](figures/hyperliquid_control_backtest/01_equity_drawdown.png)

![Rozbicie wyniku](figures/hyperliquid_control_backtest/02_pnl_breakdown.png)

## 3. Zamrożone wejście i konfiguracja

- Świece: promowany zbiór **`market-2_parser2.0_cls2.1`** (`D:\Cloud\filips19\github\TrilevelOptTrader\data\hyperliquid\BTC\ohlcv_1m_market\market-2_parser2.0_cls2.1`, promowany 2026-11-03T20:32:29.031297+00:00): zwykłe transakcje + likwidacje na książce; backstop, ADL i netting vaultów wyłączone (liczone osobno). Bez wariantu imitującego filtr API.
- **Naprawa płaskich świec anulowana** przez użytkownika: używane są oryginalne świece; wszystkie 88 płaskie świece O=H=L=C w zakresie pozostają bez zmian (bez interpolacji, losowania i usuwania). Wariant naprawiony nie powstał; backtest i tak wybiera oryginalną wersję jawnie (weryfikacja prefiksu `market-2_`).
- Zakres: od pierwszej minuty źródła 2025-03-22 10:48:00+00:00 do 2026-11-03 00:00:00+00:00 (wyłącznie) — ostatnia kompletna doba UTC, tak jak w etapie 3. Niegotowy ogon (1080 minut źródła z 2026-11-03) wyłączony. Minut w zakresie: 850,392; statusy: trades 850,030, source_gap 362.
- Wejście/wyjście wybrane z dostępności danych przed liczeniem wyników: pierwsza poprawna świeca 2025-03-22 10:50:00+00:00 — cena open, dostępna przy pierwszej transakcji tej minuty (≥ 2025-03-22 10:50:00+00:00); ostatnia poprawna zakończona świeca 2026-11-02 23:59:00+00:00 — cena close, dostępna z końcem minuty (2026-11-03 00:00:00+00:00). Przesunięcia z powodu settlementu w minucie wejścia/wyjścia: {'entry': 0, 'exit': 0}. Bez sygnału z bieżącego high/low/close, bez look-ahead.
- Funding: `D:\Cloud\filips19\github\TrilevelOptTrader\data\hyperliquid\BTC\funding_events\funding_events.parquet` (sha256 `cd08830e0cc518ae…`); oracle: 591 plików asset_ctxs, 802,514 migawek BTC. Taryfa: `fee_schedule_history.json` (sha256 `06a45c50274d91e2…`).
- Konfiguracja: `tables/hyperliquid_control_backtest/run_config.json`; pełny manifest: `data/hyperliquid/manifests/control_backtest.json`; ledger i ścieżki minutowe (poza git): `D:\Cloud\filips19\github\TrilevelOptTrader\data\results\control_backtest\market-2_parser2.0_cls2.1_end20261103`.

## 4. Reguły księgowania

- Perpetual, nie spot: przy wejściu z gotówki schodzi tylko prowizja (nie notional); short nie dopisuje wpływów ze sprzedaży. `equity(t) = cash(t) + q·(P_wycena(t) − P_wejścia)`; cash zmieniają wyłącznie prowizje, funding i zrealizowany PnL przy zamknięciu (niezrealizowany zeruje się — bez podwójnego liczenia).
- Sizing: istniejący `max_increase_qty` z rezerwą prowizji = datowana stawka wejścia i rezerwą slippage = użyty slippage (0), zaokrąglenie w dół do 0,00001 BTC: `|q| ≤ E0 / (P_wejścia·(1+f_wejścia))`, więc notional ≤ kapitał po prowizji. q stałe do wyjścia; brak dokładania, rebalansowania i redukcji przy dryfie.
- Prowizje: osobno dla każdego wykonania wg daty (`taker`, poziom 0 — 14-dniowy wolumen konta to tylko jedno wejście). Wejście 2025-03-22: 0.00035 (wersja 2024), wyjście 2026-11-02: 0.00045 (wersja 2025). Zmiana taryfy z 2025-05-05 przypada w trakcie trzymania — nie pobiera żadnej opłaty i żadne wykonanie nie leży w oknie niepewności, więc nie ma wariantów granicy.
- Funding: jedna płatność na faktyczny settlement ściśle wewnątrz (czas wejścia, czas wyjścia): `−q · P_ref · stawka` (stawka jako ułamek, rekord godzinowy jak zapisany). Dodatnia stawka = koszt longa, przychód shorta. Kolejność: settlementy są o pełnej godzinie + kilka ms; wejście w minucie 10:50 i wyjście przy close 23:59 nie pokrywają się z żadnym settlementem (reguła przesunięcia o minutę zaimplementowana i przetestowana, tu niepotrzebna). Settlement 00:00:00.0xx po close ostatniej minuty nie należy do pozycji.
- `P_ref` (główny wariant przybliżony): najnowsza migawka oracle z czasem ≤ settlement i wiekiem ≤ 5 min; w braku — close ostatniej zakończonej prawdziwej świecy (koniec minuty ≤ settlement), z zapisanym wiekiem i flagą proxy; nigdy cena późniejsza. Brak ceny = brak wyceny (nie zero); brak stawki = osobny problem (sprawdzane: każda pełna godzina w okresie pozycji ma rekord).
- Wycena ścieżki equity: close ostatniej minuty z transakcjami (proxy mark, zaakceptowane w V1). Na lukach pozycja i settlementy trwają, wycena nosi flagę `stale`, ścieżka ścisła ma przerwę; obsunięcie liczone tylko z obserwowanych close minut (nie jest ekstremum intrabar). Dodatkowo diagnostycznie kapitał przy niekorzystnym low (long) / high (short) świecy.
- Slippage/impact: w głównym przebiegu 0 — jawny wariant kontrolny zgodny z pominięciem ograniczeń wykonania, nie oszacowanie spreadu. Opcjonalny `--slippage-bps` pogarsza ceny wykonania (kupno wyżej, sprzedaż niżej, także przy zamknięciu shorta), nigdy jednocześnie jako osobny koszt.

## 5. Pokrycie i przybliżenie fundingu

| | HOLD_LONG | HOLD_SHORT |
|---|---:|---:|
| settlementy w okresie pozycji | 14,173 | 14,173 |
| ze stawką | 14,173 | 14,173 |
| godziny bez rekordu stawki | 0 | 0 |
| wycena oracle ≤5 min | 13,370 | 13,370 |
| wycena proxy (close świecy) | 803 | 803 |
| — proxy po luce (wiek > 60 s) | 0 | 0 |
| bez wyceny | 0 | 0 |
| max wiek migawki oracle [s] | 240.0 | 240.0 |
| wiek proxy p50 [s] | 0.038 | 0.038 |
| wiek proxy max [s] | 0.1 | 0.1 |
| funding z wycen oracle [USDC] | -1 375.62 | 1 375.62 |
| funding z wycen proxy [USDC] | -80.45 | 80.45 |
| funding netto, wariant główny [USDC] | -1 456.07 | 1 456.07 |
| wariant porównawczy: wszystko ceną transakcyjną [USDC] | -1 456.33 | 1 456.33 |
| różnica wariantów [USDC] | -0.2579 | 0.2579 |
| — w tym na zdarzeniach z oracle [USDC] | -0.2579 | 0.2579 |

Tabela: `tables/hyperliquid_control_backtest/funding_coverage.csv`. Proxy jest potrzebne tam, gdzie pliki asset_ctxs są obcięte u źródła (znane z etapu 1): od 05.2026 pojedyncze procenty settlementów, w 10–11.2026 ok. 2/3 (wykres niżej). Settlement następuje kilkadziesiąt ms po pełnej godzinie, więc proxy to close minuty kończącej się tuż przed nim (wiek p50 0,04 s); żaden settlement w okresie pozycji nie wypadł w luce źródła. Na zdarzeniach z proxy oba warianty są z definicji równe, więc cała różnica pochodzi ze zdarzeń z oracle (oracle vs close świecy). To porównanie dwóch przybliżeń, nie zmierzony błąd względem giełdy.

![Funding](figures/hyperliquid_control_backtest/04_funding.png)

## 6. Niezależne sprawdzenie analityczne

| wielkość | silnik − analityka (long) | silnik − analityka (short) |
|---|---:|---:|
| qty_btc | 0 | 0 |
| entry_fill_px | 0 | 0 |
| exit_fill_px | 0 | 0 |
| price_pnl | 0 | 0 |
| fees | 0 | 0 |
| funding_net | 0 | 0 |
| equity_final | 4.55e-12 | -5.46e-12 |
| settlements_engine_minus_analytic | 0 | 0 |

FLAT: kapitał końcowy − początkowy = 0.0, prowizje 0.0, funding 0.0, rozpiętość ścieżki equity 0.0. Tożsamość zamknięcia `final = E0 + PnL cenowy − prowizje + Σ funding`: reszta long 4.5e-12, short -5.5e-12; ścieżka minutowa vs ledger na końcu: -2.4e-11 / 2.4e-11. Minutowa tożsamość Δequity = q·ΔP + Δfunding − Δprowizje (max |reszta|): FLAT 0, HOLD_LONG 2.7e-12, HOLD_SHORT 2.3e-12. Tolerancja 1e-06 USDC wynika z sumowania ~10⁴ płatności w float64 (błąd względny ~10⁻¹⁶ na składnik); tabela: `tables/hyperliquid_control_backtest/analytic_check.csv`.

## 7. Kontrola ledgeru na tygodniu z krachem 2025-10-10 i ograniczenia

Wycinek pełnego przebiegu (bez osobnego uruchomienia i bez dopasowań):

| | HOLD_LONG | HOLD_SHORT |
|---|---:|---:|
| kapitał 2025-10-06 00:00 | 13 838.99 | 6 154.01 |
| kapitał 2025-10-12 23:59 | 12 782.28 | 7 210.73 |
| min. kapitał (close minut) | 11 566.25 | 5 847.52 |
| min. kapitał przy niekorzystnym low/high | 11 120.33 | 5 837.21 |
| największa zmiana kapitału w minucie | 474.00 | 474.00 |
| settlementy w tygodniu | 168 | 168 |
| minuty luk | 2 | 2 |

Największa minutowa zmiana: 2025-10-10 21:21:00+00:00 (long) — dokładnie |q|·ΔP, jak wymaga tożsamości. Ledger tygodnia: `tables/hyperliquid_control_backtest/crash_week_ledger.csv`.

![Tydzień z krachem](figures/hyperliquid_control_backtest/05_crash_week_ledger.png)

Ograniczenia (jawne założenia, nie błędy księgowania):
- ceny transakcyjne jako proxy mark — to nie jest rekonstrukcja marginu giełdy; obsunięcie i kontrola marginu są na close minut, bez ścieżki intrabar mark;
- funding: część płatności wyceniona ceną proxy (patrz §5); stawki użyte jak zapisane w fundingHistory;
- zero slippage i impact; brak ograniczeń płynności — świadoma decyzja dla benchmarku, nie realny koszt wejścia ~10 000 USDC (który na BTC i tak byłby rzędu ułamka bps);
- brak progów marginu, ADL i backstop; oszacowanie likwidacji tylko dla pojedynczej pozycji.

![Miesięczne wkłady](figures/hyperliquid_control_backtest/03_monthly_contributions.png)

Miesięczne wkłady (`tables/hyperliquid_control_backtest/monthly_contributions.csv`) to rozkład jednego, ciągle trzymanego wyniku — bez ponownego otwierania ani rebalansowania na początku miesiąca.

## 8. Testy

- 66 passed in 2.37s (pytest -q, cały zestaw, commit 363b804) (`tests/test_control_backtest.py` + dotychczasowe). Celowane kontrole: FLAT dokładnie stały; przy rosnącej cenie long zyskuje, short traci, przeciwne PnL przy tym samym |q|; znaki fundingu ±, tylko w pozycji, raz na settlement; dwie prowizje od notional wykonania z datowanej taryfy, brak opłaty za trzymanie; cash perpetual ≠ spot, zamknięcie nie dubluje PnL; q stałe (powtórny sygnał/dryf: `test_v1_smoke`); fallback fundingu tylko z przeszłości, brak ceny ≠ zero, brak stawki raportowany; luka nie usuwa pozycji ani settlementu; niegotowy ogon poza zakresem; powtórny przebieg identyczny; slippage pogarsza ceny w kierunku transakcji.

## 9. Odtworzenie od zera (bez AWS)

```powershell
cd D:\Cloud\filips19\github\TrilevelOptTrader
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m hlhist control-backtest            # opcje: --equity 10000 --slippage-bps 0
```
Polecenie czyta wyłącznie lokalne świece, `funding_events.parquet` i migawki asset_ctxs; niczego nie pobiera, nie składa zleceń i nie używa AWS. Wyniki są deterministyczne (skrót ledgeru w manifeście).
