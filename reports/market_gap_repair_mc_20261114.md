# Naprawa luk wejścia cech (Monte Carlo) i BASE25 na naprawionym wejściu — 2026-11-14

Instrukcja `TRILEVELOPTTRADER_NAPRAWA_LUK_POROWNANIE_METRYK_20261114.md` v1 (§3–§6). Kontrakt:
[docs/market_feature_repair_mc_contract.md](../docs/market_feature_repair_mc_contract.md). Config:
`configs/market_feature_repair_mc_v1.json`, `configs/base_features_v2_1_mc.json`. Małe tabele i wykresy:
`reports/metric_comparison/repair_*`. Dane (poza gitem): `data/results/repair/market_feature_repair_mc_v1/seed=37|38|39/`,
`data/results/base/base-2.1-mc/seed=37|38|39/`. Kod przed commitem liczony na HEAD `443d13b` + zmiany tego zadania.

**Korekta wcześniejszego opisu:** zasada „cała świeca 1D jest null po jednej brakującej minucie” (BASE25 `base-2.0`)
została dopisana przez asystenta do poprzedniej instrukcji — nie była decyzją użytkownika. Użytkownik zdecydował teraz
o uzupełnieniu luk (także w dodatkowych polach). `base-2.0` zostaje niezmienione jako historyczny przebieg.

## Najkrócej

- **Wszystkie źródłowe luki uzupełnione:** 362 / 362 minut w 112 ciągach pełnego zakresu (development: 333 minuty w
  97 ciągach; ostatni raport podawał 98 ciągów — obecne liczenie ciągów brakujących minut daje 97, liczba minut się
  zgadza). Uzupełnione pola: OHLC, `volume_btc`, `volume_quote`, `taker_buy_volume_btc`, `trade_count` i wszystkie
  `*_e8`. Po naprawie brakujących minut: **0**. Warunki fizyczne (ceny > 0, granice OHLC, wolumen > 0, count ≥ 1,
  taker ≤ wolumen, VWAP w [L, H], spójność `*_e8`) — **0 naruszeń**.
- **Braki cech 1D po naprawie: 2 231 wierszy na kolumnę** (było 101 591) — wyłącznie pierwsza niepełna doba
  (zakres zaczyna się 2025-03-22 10:48, pierwsza pełna świeca 1D zamyka się 2025-03-24 00:00); żadnych braków z luk.
  Wszystkie pozostałe braki 25 kolumn to też tylko początek historii (5m: 6, 15m: 26, 1h: 71, 4h: 311 wierszy,
  `log_return_1m` / `log_volume_change_1m`: 1 wiersz). W wierszach decyzyjnych (dostępnych) braków jest 0.
- **Oczekiwanie na kotwicę:** 43 514 wierszy ma `features_available = false`: 43 200 wierszy rozgrzewki (luka na
  samym początku zakresu nie ma lewej kotwicy ani 30-dniowej historii — jej jednorazowa kalibracja z pierwszych
  30 dni jest dostępna dopiero 2025-04-21 10:48, czyli dokładnie na początku ocenianych bloków) i 315 syntetycznych
  minut po rozgrzewce (dostępnych dopiero po prawej kotwicy; nie są wierszami decyzji). Błędów naprawy: 0.
- **Odtwarzalność:** strumień minuta po minucie (z restartami w środku luk, także 42-minutowej) = batch dla wszystkich
  pól, czas emisji = `row_available_at`; prefiksy ucięte w lukach nie zmieniają wcześniejszych dostępnych wierszy;
  BASE25-mc: porcje (do 500, cięcia w lukach) = batch, ścieżka per wiersz ze strumienia = batch, HTF = niezależna
  referencja Polars, każda różnica względem `base-2.0` wyjaśniona (0 niewyjaśnionych).
- **Próba na zasłoniętych prawdziwych świecach (100 fragmentów):** most zawsze trafia w kotwice, ceny wewnątrz luki
  są „wiarygodną symulacją”, nie odzyskaniem prawdziwej ścieżki: mediana błędu ln C rośnie od 0 (1 min) do 0,15%
  (42 min) i jest **większa niż prostego połączenia kotwic** (0,09%). Wolumen jest systematycznie **zawyżony**
  (mediana błędu ln V od +0,02 do +1,0, czyli do ~2,7×): mapa „średni wolumen dla danej rozpiętości” daje średnią,
  a rozkład wolumenu jest silnie prawoskośny. Count i imbalance z dawców mają większy błąd bezwzględny niż proste
  stałe odniesienie (to losowanie, nie predykcja). Wpływ na cechy 4h / 1D jest mały (średnio ≤ 0,0011 w ln(H/L) 4h dla
  42 min, ≤ 0,0003 dla 1D).

## 1. Źródło metody i co zmieniono

Metoda: `philipzabicki/5min_up_down_pred`, `data/raw_ohlcv_repair.py` + `configs/datasets.json`, commit
`3d95f641288f57e5f7d4c9ed77c621b5f678daaf` (przeczytane przed implementacją). Profil BTC: 256 binów, seed 37,
`bridge_weight_power = 1.5`; przycięcie ogonów 0,001 / 0,999 (domyślne modułu, bo profil ich nie ustawia) —
zachowane bez dodatkowych korekt. Losowanie ln(C/O) i knotów z histogramów prawdziwych świec (knoty osobno dla świec
wzrostowych i spadkowych), korekta sumy zmian do ceny po drugiej stronie luki (wagi (1..n)^1,5), wolumen ze średniej
dla binu rozpiętości (H−L)/C. Zmienione względem źródła (zgodnie z instrukcją): luki są jawnie oznaczonymi minutami
(również ciągi 1 i 2 minut — stare wykrywanie ≥ 3 identycznych świec nie jest używane), kalibracja per luka z 30 dni
prawdziwych danych przed luką, RNG per trwały identyfikator luki, NumPy zamiast pandas, ceny całkowite USD i wolumeny
1e-5 BTC (precyzja źródła), rozszerzenie na `trade_count`, `taker_buy_volume_btc`, `volume_quote` przez wspólne
losowanie dawcy (średnia wielkość transakcji, udział kupujących, położenie VWAP w świecy) z siatki 16 × 16
(rozpiętość × wolumen), ≥ 32 dawców — rozszerzenie pierścienia było potrzebne w 1 z 112 luk (pierścień 1),
fallback mapy wolumenu: 0. Funding, kalendarz i harmonogram nie są losowane.

## 2. Inwentaryzacja luk (bieżące liczenie)

| Zakres | Minuty luk | Ciągi | Najdłuższy | Rozkład długości (długość: ciągi) |
|---|---|---|---|---|
| pełny `[2025-03-22 10:48, 2026-11-03)`, 850 392 min | 362 | 112 | 42 | 1: 21, 2: 48, 3: 24, 4: 7, 5: 3, 6: 2, 9: 1, 10: 1, 11: 2, 13: 1, 22: 1, 42: 1 |
| development `[…, 2026-08-01)`, 715 032 min | 333 | 97 | 42 | 1: 15, 2: 44, 3: 19, 4: 7, 5: 3, 6: 2, 9: 1, 10: 1, 11: 2, 13: 1, 22: 1, 42: 1 |

Rodzaje źródłowe naprawionych minut: `no_source_data` 177, `degraded_source` 139, `blocks_without_fills` 46. Kotwice:
111 mostów (obie kotwice), 1 luka początkowa (2025-03-22 10:48, 2 min, ścieżka wstecz od pierwszego prawdziwego O,
kalibracja z pierwszych 30 dni), 0 luk końcowych. Żadna luka nie przechodzi przez granicę developmentu. Lista luk:
`reports/metric_comparison/repair_gaps.csv`.

## 3. Kontrole

| Kontrola | Wynik |
|---|---|
| prawdziwe świece (wszystkie kolumny źródła) niezmienione | tak (850 030 wierszy identycznych) |
| 88 płaskich świec H = L | 88, identyczne, nie traktowane jako luki |
| ciągłość minut, brak duplikatów, jednostki / `*_e8` | tak |
| warunki fizyczne syntetycznych minut (362) | 0 naruszeń (VWAP z tolerancją kilku ulp — tak samo jak 43 obserwowane płaskie świece) |
| kotwice: pierwsze O = poprzednie C, ostatnie C = następne O, O_k = C_(k−1) | 0 naruszeń |
| strumień minuta po minucie (850 392 min, 10 s, restarty w 5 miejscach, 2 w środku luk) = batch | tak, wszystkie pola; czas emisji = `row_available_at` |
| niezmienność prefiksu (cięcia w lukach i poza nimi) | tak (prefiks krótszy niż 30 dni: luka początkowa `PENDING_CALIBRATION`, nic nie jest dostępne wcześniej) |
| BASE25-mc: zapis = batch; porcje 3 / 10 / 53 / 500 z round-trip stanów (cięcia w lukach) | tak, stany końcowe równe |
| ścieżka per wiersz (emisja strumienia → BaseState / HTFState minuta po minucie, restarty) | wszystkie 25 kolumn + statusy równe batch |
| HTF = niezależna referencja Polars (syntetyczne minuty jako świece) | tak (tolerancja z configu) |
| seedy naprawy 38 / 39 (lżejsze kontrole: zapis = batch, fizyka, kotwice) | tak |

**Różnice `base-2.1-mc` względem `base-2.0`** (development, 715 032 wierszy): kalendarz, funding i czas do fundingu —
identyczne. Wszystkie różnice są wyjaśnione: wiersze syntetyczne (333), pierwszy wiersz po luce dla
`log_return_1m` / `log_volume_change_1m` (97), seria `signed_candle_streak` przechodząca przez lukę (87 wierszy),
zamknięty koszyk HTF zawierający naprawioną minutę (5m 472 … 1D 99 358 wierszy). Wszystkie te zmiany to null → wartość;
żadna dawna wartość nie zmieniła się ani nie stała się null.

## 4. Tabela braków 25 kolumn

| Kolumna | null `base-2.0` | null `base-2.1-mc` | przyczyna w `base-2.1-mc` |
|---|---|---|---|
| `log_return_1m`, `log_volume_change_1m` | 430 | 1 | pierwszy wiersz zakresu (brak poprzedniej minuty) |
| 6 pozostałych cech świecy, `signed_candle_streak`, `log_trade_count_1m`, `taker_imbalance_1m` | 333 | 0 | — |
| kalendarz (3), funding (2) | 0 | 0 | — |
| `htf_*_5m` | 681 | 6 | pierwszy niepełny koszyk |
| `htf_*_15m` | 1 421 | 26 | pierwszy niepełny koszyk |
| `htf_*_1h` | 4 691 | 71 | pierwszy niepełny koszyk |
| `htf_*_4h` | 17 591 | 311 | pierwszy niepełny koszyk |
| `htf_*_1d` | 101 591 | 2 231 | pierwsza niepełna doba |

Wszystkie powyższe braki leżą w rozgrzewce (pierwsze 30 dni) — w wierszach z `features_available` ich nie ma
(nie jest to „0 null” w sensie danych: początek historii nadal nie ma pełnych świec). Pełna tabela:
`reports/metric_comparison/repair_null_table.csv`.

![Dostępność 1D](metric_comparison/repair_availability_1d.png)

## 5. Próba na zasłoniętych prawdziwych świecach

Plan (`hidden_check/plan.json`) zapisany przed pierwszą naprawą zasłoniętych fragmentów: 20 fragmentów każdej
długości 1 / 2 / 5 / 15 / 42 min (100 łącznie) w developmencie po pierwszych 30 dniach, ≥ 60 min od każdej luki i od
siebie, wylosowane seedem 37; zasłonięte minuty usunięte z kalibracji i dawców; kotwice widoczne; seed naprawy 37 bez
żadnego doboru. Odniesienia diagnostyczne (nie warianty produkcyjne): stała cena (O = H = L = C = lewa kotwica,
mediana wolumenu / count, imbalance 0) i proste połączenie kotwic (geometryczna interpolacja C, wolumen z tej samej mapy).

Mediana (po fragmentach) średniego błędu w fragmencie:

| Długość | \|ln C\| MC | \|ln C\| most liniowy | \|ln C\| stała | \|ln V\| MC | \|ln V\| liniowy | \|ln V\| stała | ln V MC (znak) | \|ln count\| MC | \|ln count\| stała | \|imbalance\| MC | \|imbalance\| 0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0 | 0 | 0,00014 | 0,85 | 0,85 | 0,95 | +0,02 | 0,42 | 0,47 | 1,05 | 0,61 |
| 2 | 0,00014 | 0,00010 | 0,00032 | 1,23 | 1,12 | 1,21 | +1,03 | 0,65 | 0,35 | 0,67 | 0,56 |
| 5 | 0,00054 | 0,00022 | 0,00035 | 1,39 | 1,19 | 1,11 | +0,56 | 1,04 | 0,66 | 0,70 | 0,51 |
| 15 | 0,00079 | 0,00043 | 0,00062 | 1,28 | 1,19 | 1,03 | +0,73 | 0,78 | 0,53 | 0,72 | 0,54 |
| 42 | 0,00148 | 0,00088 | 0,00165 | 1,47 | 1,18 | 1,38 | +0,92 | 0,86 | 0,66 | 0,74 | 0,58 |

Średni błąd bezwzględny cech świecy 4h / 1D zawierającej fragment (ln(C/O) / ln(H/L)):

| Długość | 4h body MC | 4h range MC | 4h range liniowy | 1D range MC | 1D range liniowy |
|---|---|---|---|---|---|
| 1–5 | ≤ 0,00006 | ≤ 0,00002 | ≤ 0,000003 | 0 | 0 |
| 15 | 0,00023 | 0,00017 | 0,00009 | 0 | 0 |
| 42 | 0,00024 | 0,00112 | 0,00062 | 0,00030 | 0,00017 |

**Odtworzenie kotwic i reguł fizycznych** (osobno od trafności ścieżki): 100 / 100 fragmentów domyka most dokładnie,
0 naruszeń fizycznych (1 300 minut). **Trafność wewnętrznej ścieżki**: losowa ścieżka ma poprawny rozkład zmian i
knotów, ale nie odzyskuje prawdziwych cen — przy 5–42 min jest dalej od prawdy niż prosta interpolacja; zawyżenie
wolumenu wynika ze średniej warunkowej (metoda źródłowa). To ograniczenie naprawy, raportowane bez korekt po
obejrzeniu wyników. Domknięcie mostu nie dowodzi odzyskania prawdziwych cen.

![Błędy na zasłoniętych fragmentach](metric_comparison/repair_hidden_errors.png)
![Trzy zasłonięte fragmenty](metric_comparison/repair_hidden_examples.png)

## 6. Przykłady naprawy

![Największa luka](metric_comparison/repair_gap_largest.png)
![Luka jednominutowa](metric_comparison/repair_gap_single.png)

Żadna prawdziwa luka nie przechodzi przez północ UTC. Wykres poniżej jest wyłącznie **ilustracją** (nie częścią
100-fragmentowej próby): pierwsza północ developmentu po 30 dniach z pełnym oknem obserwacji ±60 min
(2025-04-21 23:40 … 00:21) zasłonięta jako luka 42 min i naprawiona tym samym kodem.

![Fragment przez północ UTC](metric_comparison/repair_gap_midnight.png)

## 7. Seedy naprawy i dalsze użycie

Widoki seedów 38 i 39 (te same luki, dawcy i reguły, inne losowania) służą tylko do rozdzielenia wpływu symulacji od
losowości metryk w porównaniu (raport metryk §4). Naprawione wejście jest używane wyłącznie do obliczenia cech i ich
oceny względem zapisanych targetów; nie zmienia Oracle'ów, target engineering, księgowości ani rodziny 216 targetów.
Część po 2026-08-01 była przetworzona tylko na potrzeby naprawy i audytu.
