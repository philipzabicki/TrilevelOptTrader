# Kontrakt: naprawa luk wejścia cech `market_feature_repair_mc_v1` i BASE25 `base-2.1-mc`

Stan: 2026-11-14. Instrukcja `TRILEVELOPTTRADER_NAPRAWA_LUK_POROWNANIE_METRYK_20261114.md` v1 (§3–§6, §14–§15).
Config: [`configs/market_feature_repair_mc_v1.json`](../configs/market_feature_repair_mc_v1.json),
[`configs/base_features_v2_1_mc.json`](../configs/base_features_v2_1_mc.json). Kod: `src/trilevel_v1/repair_mc.py`
(naprawa, strumień), `base25mc.py` (adapter, BASE25-mc, wejście generatorów), `repair_mc_check.py` (kontrole),
`repair_mc_report.py` (wykresy). Raport: [`reports/market_gap_repair_mc_20261114.md`](../reports/market_gap_repair_mc_20261114.md).

## 1. Pochodzenie ustaleń

- **Decyzja użytkownika (2026-11-14):** uzupełnić rzeczywiste luki źródła metodą zmodyfikowanego Monte Carlo z
  `philipzabicki/5min_up_down_pred`, również w dodatkowych polach używanych przez BASE i generatory; zbudować na tym
  nowy BASE25 i wartości generatorów.
- **Korekta:** zasada „cała świeca 1D jest null po jednej brakującej minucie” (`base-2.0`, kontrakt BASE25 §3) została
  dopisana do poprzedniej instrukcji przez asystenta — **nie była decyzją użytkownika**. `base-2.0` pozostaje
  historycznym przebiegiem z tą regułą; nowa wersja wejścia jej nie stosuje.
- Wartości próbkowania / okien / siatki dawców / próby ukrytych świec to `experiment_design_default_20261114`
  (config), nie wcześniejsze decyzje użytkownika ani optimum.

## 2. Źródło metody (przypięte)

`data/raw_ohlcv_repair.py` i `configs/datasets.json`, commit `3d95f641288f57e5f7d4c9ed77c621b5f678daaf`. Profil BTC:
256 binów histogramu i mapy wolumenu, seed 37, `bridge_weight_power = 1.5`, przycięcie ogonów 0,001 / 0,999
(domyślne modułu — profil ich nie ustawia). Zachowane: histogramy ln(C/O) i knotów (osobno świece wzrostowe
C ≥ O i spadkowe), losowanie jednostajne w binie, korekta mostu z wagami (1..n)^1,5 i dokładną resztą na ostatniej
świecy, pierwsze syntetyczne O = poprzednie rzeczywiste C, wolumen = średni wolumen binu (H−L)/C, zaokrąglenie i
wymuszenie H ≥ max(O,C), L ≤ min(O,C). Niezachowane: wykrywanie luk jako ≥ 3 identycznych świec, pandas, jeden
globalny strumień RNG i jedna globalna kalibracja, forward fill cen.

## 3. Wejście i luki

- Źródło kanoniczne `market-2_parser2.0_cls2.1`, pełny zakres `[2025-03-22 10:48, 2026-11-03)` = 850 392 minuty.
  Świeca obserwowana = `status trades & quality valid` (reguła base-1.0, bez rozluźnienia); każda inna minuta
  (`source_gap`: `no_source_data` / `degraded_source` / `blocks_without_fills`) jest luką, również ciągi 1 i 2 min.
- 88 poprawnych płaskich świec H = L to obserwacje, nie luki (bez zmian; anulowana naprawa płaskich świec nie wraca).
- Development jest niezależnym prefiksem: każda naprawa korzysta tylko z danych sprzed luki (kalibracja) i z prawej
  kotwicy; część po 2026-08-01 naprawiana wyłącznie dla audytu, nie wpływa na wcześniejsze naprawy ani na metryki.

## 4. Kalibracja, ceny, wolumen, pola dodatkowe

- Kalibracja luki = rzeczywiste minuty `[start − 30 d, start)` (nigdy syntetyczne, nigdy minuty zasłonięte w próbie
  ukrytej). Gdy prefiks < 1 440 minut: jednorazowy zbiór pierwszych 30 dni (rozgrzewka poza dopasowaniem i oceną),
  dostępny od `start zakresu + 30 d`. Bez q, Oracle'a, wybranych konfiguracji i wyników metryk.
- Luka wewnętrzna: most do O pierwszej rzeczywistej świecy po luce (dokładnie po zaokrągleniu). Luka początkowa bez
  lewej kotwicy: ścieżka wstecz od pierwszego rzeczywistego O (`right_only_backward`). Luka końcowa bez prawej
  kotwicy: ścieżka jednostronna (`left_only_forward`), dostępna dopiero na końcu przetwarzanego zakresu. Luka
  początkowa bez kompletnego zbioru kalibracyjnego w danym zakresie: status `PENDING_CALIBRATION` (nie cena 0).
- Precyzja: ceny całkowite USD (wszystkie obserwowane ceny zakresu są całkowite), wolumeny 1e-5 BTC, `*_e8` spójne.
- Wolumen BTC: średnia z mapy (H−L)/C (metoda źródłowa). Pola dodatkowe: jedno wspólne losowanie dawcy (średnia
  wielkość transakcji, udział kupujących, położenie VWAP w świecy) z siatki 16 × 16 kwantyli ln((H−L)/C) × ln(V)
  kalibracji, ≥ 32 dawców przez deterministyczne pierścienie Czebyszewa; z nich `trade_count`, `taker_buy_volume_btc`,
  `volume_quote`. Funding, kalendarz i harmonogram fundingu mają własne reguły (nie są losowane); brak fikcyjnych
  identyfikatorów transakcji, dokumentów źródłowych i likwidacji.
- RNG: `SeedSequence([seed, minuta startu luki])` — trwały identyfikator luki; stała kolejność losowań.
- Warunki obowiązkowe (kontrolowane): dodatnie skończone ceny, L ≤ min(O,C) ≤ max(O,C) ≤ H, wolumen > 0,
  `trade_count ≥ 1`, 0 ≤ taker ≤ wolumen, VWAP w [L, H] (tolerancja 4e-15 wzgl. — kilka ulp; same dane obserwowane
  mają 43 płaskie świece z odchyleniem ≤ 6,7e-16), spójność `*_e8`, dawcy wyłącznie z prawdziwych obserwacji.

## 5. Dostępność

Naprawa z mostem jest dostępna od `bar_end` prawej kotwicy (i nie wcześniej niż koniec kalibracji);
`row_available_at = max(decision_time, dostępność każdej naprawy do tego wiersza)`. Wiersz z
`decision_time < row_available_at` nie jest decyzją (jego wartości niosą tylko stan). `RepairStream` odtwarza to krok
po kroku: buforuje nierozstrzygniętą lukę, po nadejściu prawej kotwicy naprawia, emituje syntetyczne minuty i
prawdziwą minutę. Koszyk HTF z naprawionymi minutami jest zwykłym koszykiem; koszyk zamknięty w trakcie luki staje się
widoczny wraz z naprawą.

## 6. Widok i BASE25-mc

- Widok `data/results/repair/market_feature_repair_mc_v1/seed=<seed>/view.parquet` (poza gitem): kolumny źródła +
  `origin` (observed / synthetic), `status = synthetic_mc`, `quality = repaired_mc_v1`, `gap_id`, `anchor_kind`,
  `repair_available_at`, `row_available_at`, `original_observed`. Klucz widoku zawiera łańcuch sha partycji źródła,
  kod, config, seed. Źródłowe Parquety i ich hashe bez zmian.
- `base-2.1-mc`: dokładnie te same 25 kolumn, kolejność i wzory co `base-2.0` (te same jądra); jedyna różnica to
  wejście przez jawny adapter `base25mc.bar_inputs_mc` (stary `bar_inputs` i jego walidacja bez zmian). Kolumny
  techniczne: `input_state`, `htf_status_*`, `synthetic`, `row_available_at`, `features_available`.
  `data/results/base/base-2.1-mc/seed=<seed>/` (poza gitem).
- Generatory: `base25mc.load_ohlcv_mc` (naprawione OHLCV developmentu; `valid` = oryginalna reguła świecy
  obserwowanej → maska ocen v5 bez zmian). Wzory, periody i zanik VP/RP bez zmian; wskaźniki liczone od początku.
- Historyczne `base-1.0`, `base-2.0`, v4 / v5 i targety bez zmian (stare hashe).

## 7. Kontrole (`repair_mc_check`)

Pełny audyt luk i pól (przed / po, development i pełny zakres, kotwice, typy luk); niezmienność obserwacji i 88
płaskich świec; ciągłość / brak duplikatów / jednostki; strumień minuta po minucie z restartami w środku luk = batch,
czas emisji = `row_available_at`; niezmienność prefiksu; BASE25-mc: zapis = batch, losowe porcje z round-trip stanów
(cięcia w lukach), ścieżka per wiersz ze strumienia = batch, prefiks, HTF = niezależna referencja Polars, każda
różnica względem `base-2.0` sklasyfikowana (0 niewyjaśnionych); tabela braków 25 kolumn z przyczynami; próba 100
zasłoniętych fragmentów (20 × 1/2/5/15/42 min) z odniesieniami: stała cena i proste połączenie kotwic (diagnostyka).

## v2: wspólna kalibracja i dostępność w czasie decyzji (2026-11-24)

Decyzja użytkownika z 2026-11-24, nowa wersja `market_feature_repair_mc_v2`:

- **Pliki:** config `configs/market_feature_repair_mc_v2.json`, kod `src/trilevel_v1/repair_mc2.py`, BASE25 `base-2.2-mc` (`configs/base_features_v2_2_mc.json`, `src/trilevel_v1/base25mc2.py`), raport [reports/market_feature_repair_mc_v2.md](../reports/market_feature_repair_mc_v2.md).
- **Kalibracja:** histogramy, mapa wolumenu i siatka dawców są dopasowane raz, na wszystkich rzeczywistych świecach zamrożonego zakresu, łącznie z holdoutem.
- **Oznaczenia:** zachowane (`origin` synthetic, `status` synthetic_mc, `quality` repaired_mc_v2).
- **Dostępność:** w ścieżce historycznej minuta odtworzona jest dostępna w swoim czasie decyzji, bez czekania na prawą kotwicę.
- **Przyczynowość:** minuty odtworzone nie są przyczynowe.
- **Bez zmian:** v1 i wszystkie zbudowane na nim artefakty (study v4, t221, RL).
- **Wymaga decyzji:** przełączenie konsumentów na v2.
