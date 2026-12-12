# Środowisko RL Hyperliquid BTC-PERP (`rl_env_v1`, 2026-11-23)

Instrukcja użytkownika: `instrukcja-rl-hyperliquid.md`. Gałąź `rl/hyperliquid-env`, worktree
`TrilevelOptTrader-rl` (D:). Push i merge należą do decyzji użytkownika.

Ścieżka: dane (Polars) → silnik `rust/hlsim` (Rust, Rayon, PyO3) → `HlEnvTorch` (TorchRL `EnvBase`) →
`reward_fn` w Pythonie → zapis przejść i śladów → przeliczanie rewardów → renderer (Plotly + Datashader).

## 1. Ustalenia użytkownika i decyzje otwarte

| Element | Stan |
| --- | --- |
| Konto | **isolated**, start **100 USDC** (2026-11-24; wcześniej 10 000 USDC z 2026-11-23); dźwignia jest osobnym elementem akcji |
| Opóźnienia | parametry bez wartości domyślnej; docelowo VPS blisko Hyperliquid lub własny węzeł (Chainstack) |
| Źródło arkusza | **L2 `l2Book` + fills**, walidacja kolejki L4 = **BRAK** (2026-11-23, po przeszukaniu dysków i S3) |
| Interwał decyzji | 1 min (instrukcja), konfigurowalny niezależnie od rozdzielczości symulacji |
| Koniec epizodu | `mtm_v2` projektu: pozycja wyceniona po mark, bez wymuszonego zamknięcia i hipotetycznej opłaty wyjścia |
| Reward startowy | zmiana equity netto (`equity_delta_v1`) |
| Akcja | dźwignia i wielkość zlecenia to osobne elementy akcji (2026-11-24) |
| Cechy obserwacji | minutowe cechy zwycięskiego trialu `t221` study v4; BASE25 zostaje jako punkt odniesienia do późniejszego porównania (2026-11-24) |
| Porównanie źródeł arkusza | S3 `l2Book` vs Tardis L2 na 2026-07-01, start 100 USDC, te same akcje i czasy (2026-11-24); raport [rl_l2_vs_tardis_20260701](../reports/rl_l2_vs_tardis_20260701.md) |
| Model wykonania | skalibrowana najlepsza oferta `hyb` z polecenia 2026-11-24 (kalibracja na Tardis BBO, wybór na dniach kontrolnych); raport [rl_exec_model_btc_perp](../reports/rl_exec_model_btc_perp.md). Decyzje użytkownika 2026-11-24: trening na kalibracji **centralnej**, reszta poza najlepszym poziomem **`replay_depth`**, ta sama wytrenowana polityka oceniana później na kalibracji **niekorzystnej** (`evaluation.exec_variant`, `rollout --exec-variant adverse`); obserwacja zawiera oszacowany bid / ask |

`configs/rl_env_v1.json` ma `null` dla wartości nieustalonych: `obs_delay_ms`, `action_latency_ms`,
`episode_len_ms`, `warmup_ms`, `cancel_model`, `max_open_orders`, `min_equity_terminate_usd`, `close_slippage`,
`price_steps`, `size_fracs`, `leverages`. Loader i silnik odmawiają `null`. Wszystkie przebiegi poniżej używają
`configs/rl_env_smoke_v1.json` (`status: test_only_not_agreed`). Są to wartości techniczne, nie wyniki
eksperymentu. Wartość kary w `configs/rl_reward_drawdown_penalty_demo.json` służy tylko do pokazu porównania.

## 2. Dane: pokrycie, źródła, luki

| Źródło | Zakres / pokrycie | Uwagi |
| --- | --- | --- |
| L4 (statusy zleceń, diffy arkusza) | **brak** lokalnie, na E: i w publicznym S3 | `hl-mainnet-node-data` ma tylko `explorer_blocks`, `misc_events_by_block`, `node_fills`, `node_fills_by_block`, `node_trades`, `replica_cmds` |
| `l2Book` BTC (`hyperliquid-archive/market_data`, requester pays) | dev 2025-04-21…2026-07-31: 10 669 / 11 208 godzin, 21 brakujących dni (np. 2025-10-17…22, 2025-11-18…21), najdłuższy ciągły odcinek 5 376 h od 2025-11-26 | 20 poziomów na stronę, `n` = liczba zleceń na poziomie. **Kadencja:** ~0,54 s od 04.2025 do 05.2026, ~5,4 s od drugiej połowy 06.2026 (wcześniejsze „~5,4 s” opisywało tylko końcówkę). Cały dev pobrany 2026-11-24 (`history.py`, 11 GB na D:); pokrycie minut i ciągłe odcinki: [rl_exec_model_btc_perp §2](../reports/rl_exec_model_btc_perp.md) |
| fills / trades | lokalne `node_fills_by_block` od 2025-07-27 (wcześniej `node_fills`, `node_trades`) | `side` = strona taker, `oid0` taker, `oid1` maker, numer bloku i `seq` |
| mark / oracle / funding bieżący | lokalne `asset_ctxs`, co 1 min | między minutami mark stały (ograniczenie) |
| rozliczenia fundingu | lokalne `funding_events`, cena referencyjna = oracle ≤ rozliczenie, wiek ≤ 300 s (jak `benchmark.funding_reference`) | |
| opłaty | `hlhist/fee_schedule_history.json`, tier 0, bez zniżek (jak replay projektu) | fragment odmawia, jeśli harmonogram zmienia się w środku |
| kontrakt | API `info/meta` 2026-11-23: `szDecimals` 5, `maxLeverage` 40, tabela marginu 56 (40× do 150 mln USD); MMR = 1/(2·40) | historyczne wersje reguł niezweryfikowane |
| `replica_cmds` | dostępne (surowe akcje L1) | odbudowa L4 wymagałaby odtworzenia maszyny stanów węzła; nie podjęto |

Stare kopie `l2Book` w `hyperliquid_trade` (2026-08-31…09-17) leżą w holdoucie i nie są używane.
`data.py` odmawia zakresu sięgającego 2026-08-01.

**Pierwsza walidacja:** fragment `btc_20260701` (2026-07-01 00:00 → 07-02 00:00 UTC, ciągły): 15 602 snapshoty,
564 619 transakcji, 1 440 kontekstów, 24 rozliczenia. Luki snapshotów: mediana 5,395 s, p99 5,563 s,
maks. 384,96 s, 10 luk > 30 s. Inicjalizacja arkusza: ostatni snapshot ≤ czasu obserwacji startu epizodu.

## 3. Model arkusza i realizacji (`l2_trades_v1`)

Jednostki: tick 0,1 USD, lot 1e-5 BTC, czas ns, pieniądze USD (f64).

- **Arkusz historyczny:** stan = ostatni snapshot (20 poziomów). Każda transakcja historyczna zdejmuje swój wolumen
  z poziomu, na którym się wydrukowała, i wszystkie lepsze poziomy tej strony. Dodania i anulowania między snapshotami
  są niewidoczne, bo L2 ich nie zawiera.
- **Zlecenia agenta:** ALO (odrzucone, gdy krzyżuje), GTC (część taker + reszta w arkuszu), IOC (reszta wygasa),
  anulowanie wszystkich, zamknięcie reduce-only IOC z limitem `close_slippage` od mark. Kontrole: reguła ceny HL
  (≤ 5 cyfr znaczących, ≤ 1 miejsce po przecinku, cena całkowita zawsze poprawna), lot ≥ 1, wartość ≥ 10 USD
  (poza reduce-only), margin isolated, limit liczby zleceń. Kody odrzuceń: `engine.rs::reject`.
- **Taker:** przejście po poziomach od najlepszego, priorytet ceny. Zjedzony wolumen trafia do rejestru zużycia per
  cena, więc ten sam wolumen nie jest użyty dwa razy. Kolejne snapshoty są pokazywane po odjęciu rejestru. Transakcja
  historyczna na zużytej cenie najpierw konsumuje rejestr, a transakcja po gorszej cenie czyści rejestr lepszych
  poziomów.
- **Maker:** zlecenie w arkuszu startuje z `queue_ahead` = widoczny rozmiar na jego cenie. Transakcja agresora na tej
  cenie najpierw zmniejsza kolejkę przed agentem, reszta wypełnia agenta (częściowo). Transakcja po gorszej cenie
  (trade-through) wypełnia agenta bez kolejki. Wiele zleceń agenta obsługiwanych jest według ceny, potem czasu.
  Snapshot, którego przeciwna strona przeszła przez cenę agenta, wypełnia zlecenie z widocznej tam płynności (fill
  `maker_snapshot_cross`).
- **Spadek widocznego rozmiaru między snapshotami** (`cancel_model`, decyzja otwarta): `front` (anulowania przed
  agentem), `proportional` (proporcjonalnie), `back` (za agentem). W każdym modelu kolejka przed agentem ≤ widoczny
  rozmiar.
- **Reakcja rynku:** brak. Zlecenia agenta nie są widoczne dla historii. Zmieniają tylko jego własną realizację
  i rejestr zużycia.
- **Kolejność zdarzeń o tym samym czasie:** kontekst (mark) → funding → snapshot → transakcja; akcja agenta
  przychodząca w chwili t jest przetwarzana po zdarzeniach giełdy z czasem ≤ t.

## 4. Czas, konto, księgowanie

- **Czasy:** decyzja t_d; obserwacja dla decyzji odpowiada stanowi z t_d − `obs_delay`; akcja dociera
  do giełdy w t_d + `action_latency` i tam jest wykonywana; stan księgowy „po” = t_d + interwał. Zdarzenia między
  decyzjami są przetwarzane w całości. Ograniczenie: oba opóźnienia < interwał.
- **Isolated, jedno konto, jedna pozycja (one-way):** margin = nominał / dźwignia przenoszony z salda do pozycji;
  zamknięcie częściowe zwalnia margin proporcjonalnie, a PnL zrealizowany trafia do salda. Rezerwa marginu dla
  zleceń w arkuszu. Zmiana dźwigni (`update_leverage`, element dźwigni akcji, `updateLeverage` HL):
  - **podniesienie z otwartą pozycją:** dozwolone, margin zostaje w pozycji. Dokumentacja HL („Margining”): „The
    leverage of an existing position can be increased without closing the position. Leverage is only checked upon
    opening a position.” Czy HL zwalnia przy tym margin, nie jest udokumentowane i nie jest modelowane.
  - **obniżenie z otwartą pozycją:** dopłata marginu do |q|·mark/nowa dźwignia (wzór marginu początkowego HL)
    z wolnego salda; przy braku środków odrzucenie `LEVERAGE_MARGIN` (kod 11). Tej reguły **nie ma w dokumentacji
    HL**, potwierdzają ją tylko źródła zewnętrzne. Do sprawdzenia na testnecie.
  - **zlecenia w arkuszu:** rezerwa przeliczana na nową dźwignię i wliczana do tej samej kontroli.

  Pozycja ma jedną dźwignię: dokładanie do niej używa bieżącej dźwigni konta. Dawna blokada zmiany przy
  pozycji lub zleceniu (`lev_ignored`) została usunięta 2026-11-24.
- **Opłaty:** maker/taker z harmonogramu, z salda (niedobór z marginu pozycji). **Funding:** −q · cena_ref · stawka,
  do marginu pozycji (isolated). **Wycena:** mark z `asset_ctxs`.
- **Likwidacja:** gdy margin + uPnL(mark) < |q| · mark · MMR, pozycja zamykana po mark z opłatą taker. Zlecenia
  anulowane, pozostały margin wraca, ujemna reszta = `bad_debt` (pokryta, nie obciąża salda). Uproszczenie: bez
  przejścia po arkuszu i bez backstopu, sprawdzane przy każdej zmianie mark (co minutę) i po fillach.
- **Tożsamość:** Δequity = ΔuPnL + realized + funding − fees + bad_debt, sprawdzana w każdym kroku (test).
- **Koniec epizodu:** `terminated` (ekonomiczny: equity < `min_equity_terminate_usd`) osobno od `truncated`
  (koniec okna). Bez wymuszonego zamknięcia, zlecenia wygasają bez skutków księgowych.

## 5. Interfejs, obserwacje, akcje, reward

- `hlsim.HlMarket(arrays, meta)` jest wspólny (Arc), a `hlsim.HlEnv(market, cfg, batch, n_threads, trace_envs)`.
  Metody: `reset(seeds)`, `reset_masked(seeds, which)`, `reset_at(t0)` (start w zadanej chwili, ta sama
  siatka decyzji w różnych fragmentach), `step(actions[B, 2]) → dict tablic [B]`, `catalog()`, `leverages`,
  `trace(i)`. Rayon po epizodach, GIL zwolniony, tablice na granicy (bez callbacków per zdarzenie).
- `copy_env(src, dst)` (2026-11-25): epizod `dst` staje się dokładną kopią `src` (konto, zlecenia, SL / TP, pozycja w
  danych, ostatnia obserwacja i maska) do sparowanych replayów kontrfaktycznych; pola kroku `pos_act_before` /
  `pos_act_after` to pozycja tuż przed i po elemencie zlecenia (raport `reports/rl_b_eval_diag_v1.md`).
- `set_sl_tighten_only(env, on)` (2026-11-25, diagnostyka, domyślnie wyłączony, kopiowany przez `copy_env`): element SL
  nie może odsunąć istniejącego stopa od ceny ani go anulować; pola kroku `sl_px_pre` / `sl_px_post` / `sl_px_end`
  (poziom SL w USD, 0 = brak) i `sl_block` (1 = zablokowane odsunięcie, 2 = anulowanie); raport
  `reports/rl_b_exit_diag_v1.md`.
- **Akcja = (element zlecenia, element dźwigni)**, `int64 [B, 2]`:
  - **element zlecenia:** indeks katalogu: NOOP, CANCEL_ALL, CLOSE oraz {GTC, ALO, IOC} × strona × `price_steps`
    × `size_fracs`;
  - **element dźwigni:** indeks w `leverages`, czyli docelowa dźwignia stosowana przed zleceniem.

  Maski: `action_mask` [B, A] dla zleceń, liczona przy bieżącej dźwigni, oraz `lev_mask` [B, L] (false = zmiana
  zostałaby odrzucona). Polityka PPO (`train.py`) ma wspólny tułów i dwie głowice; rozkład łączny to iloczyn dwóch
  maskowanych kategorycznych, log-prob i entropia są sumami.
- **Wynik zlecenia w kroku:** `act_req_lots`, `act_fill_lots`, `act_fill_notional`, `act_status` (FULL /
  PARTIAL / NO_FILL / REJECT / RESTED) i `act_reason` dla niepełnego IOC:
  - **BOOK_LIMIT:** za limitem jest widoczny poziom, więc dostępny arkusz faktycznie nie pozwala na więcej;
  - **NO_DATA:** widoczne poziomy skończyły się przed limitem albo strona jest pusta, więc płynność jest nieznana.

  Do tego `lev_changed` i `lev_reject`. Cena zlecenia wymaga tylko strony, od której jest liczona.
- `HlEnvTorch`: obserwacja float32 [B, 32 + 4·obs_levels (+ cechy + 1)] (nazwy `env.obs_names`). Seed epizodu =
  splitmix(seed bazowy, slot, numer epizodu).
- **Cechy minutowe** (`features.py`, klucz `features` w configu lub `--features`): wariant `t221` to BASE+
  zwycięskiego trialu, 162 kolumny: BASE25 `base-2.1-mc` i 137 kolumn 17 zaakceptowanych konfiguracji
  generatorów, czytane z magazynu cech study po ścieżce i sha256. Wariant `base25` to samo BASE25 jako punkt
  odniesienia.
  - **Standaryzacja:** skaler kalibracyjny trialu (dopasowany na wierszach do 2026-06-02, czyli przed każdym
    fragmentem lipca). Skaler refitu sięga 2026-07-02 i nie jest używany.
  - **Dostępność:** wiersz minuty m jest dostępny od max(decision_time, cummax(row_available_at)), czyli m + 1 min
    przy opóźnieniu historii 0 s (ZAŁOŻONE w base-1.0), oraz po naprawie wcześniejszych luk. Obserwacja w chwili t
    bierze ostatni wiersz dostępny w t; przy opóźnieniu obserwacji 200 ms jest to minuta m − 2.
  - **Przyczynowość generatorów:** plik magazynu z treningu (dane do 2026-06-02) jest równy plikowi ewaluacyjnemu
    na wszystkich swoich wierszach, czyli późniejsze dane nie zmieniły wcześniejszych wartości. Sprawdzone dla
    17/17 konfiguracji przy budowie tabeli i w teście. Dodatkowa kolumna: `feat_row_age_min`.
  - **Wybór trialu** (`python -m trilevel_v1.rl.features winner`): najwyższy cel study = log stosunku equity
    Studenta w lipcowym replayu po kosztach, z regułą użytkownika −1 dla zerowego lipcowego zwrotu Oracle'a. Wygrywa
    `t221` (−0,0749), zgodnie z `student_selection.json`. Najwyższy surowy wynik Studenta ma `t258` (−0,0527), ale
    Oracle tego trialu ma w lipcu zwrot 0, więc jego cel wynosi −1.
- `reward.py`: `reward_fn(transition, config) → RewardOut(reward, components, state)`, wybór po nazwie w configu,
  bez rekompilacji. `equity_delta_v1` (Δequity · scale) oraz stanowy przykład `drawdown_penalty_v1`. Składniki:
  `equity_delta`, `price_pnl`, `fees`, `funding`. Koszty liczone raz, przez equity. Każdy przebieg zapisuje config,
  hash configu i hash źródła funkcji rewardu (`run.json`).
- `recompute.py`: te same przejścia, dowolne wersje rewardu ze stanem wzdłuż epizodu; wersja z rolloutu musi
  odtworzyć zapisane rewardy (różnica 0). Reakcja polityki na nowy reward wymaga osobnego treningu.
- `render.py`: renderer klatek wybranego epizodu. Ślad silnika (tylko dla `trace_envs`) zapisuje stan arkusza
  i konta po każdym snapshocie, każdej historycznej transakcji, każdej akcji agenta i w każdej decyzji, razem
  z zleceniami agenta i wolumenem przed nimi w kolejce (`book.parquet`, `orders.parquet`). Ok. 20 tys. stanów
  na godzinę. Strona odtwarza je w czasie symulacji: odtwarzanie/pauza, prędkość 1–300×, oś czasu do
  przewijania, skok do decyzji, krok o jeden stan silnika, skróty klawiszowe, linki `#d=<decyzja>&s=<sekundy>&w=<min>`.
  Pokazuje tylko to, co było znane w danej chwili: okno ceny z mapą głębokości symulowanego arkusza (raster
  w NumPy, cieniowanie Datashader), najlepszy bid/ask, mark, historyczne transakcje, zlecenia i fille agenta,
  wejście i cenę likwidacji. Obok drabinka arkusza z 20 poziomami na stronę i pozycją agenta w kolejce, konto,
  bieżąca decyzja (czas obserwacji i dotarcia na giełdę, akcja słowami, wynik, reward każdej wersji
  i składniki), log zdarzeń silnika oraz historia equity, pozycji i rewardu do chwili bieżącej (Plotly).
  Kliknięcie filla pokazuje id zdarzenia, czas, cenę, ilość, rodzaj, wolumen przed agentem w kolejce przed
  transakcją i w chwili fillu, zlecenie i id historycznej transakcji. Plik HTML ok. 0,7 MB na godzinę epizodu.

## 6. Wierność (fragment `btc_20260701`, `validate_book.py`, 15 601 par snapshotów)

| Miara | Silnik (snapshot + transakcje) | Bez aktualizacji (statyczny) |
| --- | --- | --- |
| najlepszy bid zgodny w snapshocie k+1 | 51,9% | – |
| najlepszy ask zgodny | 50,5% | – |
| oba zgodne | 33,8% | – |
| błąd rozmiarów 5 poziomów / głębokość | 1,049 | 1,444 |
| pary, gdzie silnik lepszy / gorszy | 78,1% / 21,6% | |
| wolumen transakcji na widocznym poziomie z wystarczającym rozmiarem | 44,4% | |

Wniosek: przez ~5,4 s między snapshotami arkusz BTC na HL zmienia się głównie przez dodania i anulowania, których
L2 nie pokazuje. Transakcje poprawiają stan względem statycznego, ale 56% wolumenu pochodzi z płynności
niewidocznej w ostatnim snapshocie. Strona arkusza bywa pusta między snapshotami (2,9% decyzji w rolloutach
testowych), a maska blokuje wtedy zlecenia limit tej strony. Luki > 30 s: 10 (wolumen na widocznym poziomie 2,8%).
**Pozycja w kolejce nie jest zwalidowana (wymaga L4).**

## 6a. Gęstszy L2 z Tardis (2026-07-01)

- **Źródło:** `tardis.py` buduje fragment `btc_20260701_tardis` z bezpłatnego pliku Tardis
  `incremental_book_L2`: 159 929 pełnych arkuszy, mediana co 538 ms, **5 poziomów na stronę**, czas giełdy.
  Pozostałe wejścia są kopiowane z `btc_20260701`.
- **Zgodność ze źródłem S3:** w 14 891 chwilach obecnych w obu źródłach 5 najlepszych poziomów zgadza się w 100%.
- **Porównanie:** `compare_l2.py`, raport [rl_l2_vs_tardis_20260701](../reports/rl_l2_vs_tardis_20260701.md).
  - **Status IOC:** ten sam w 95,8% z 56 800 prób.
  - **Ilość i cena przy obu wykonaniach:** ta sama ilość w 92,9% par. Tardis daje średnio o 0,34 bp lepszą cenę,
    bo stary arkusz S3 ma płynność zdjętą przez transakcje, a nie widzi nowo dodanej.
  - **Odrzucenia z pustej strony arkusza:** 1 220 w S3 i 360 w Tardis.
  - **Głębokość Tardis:** przy limitach głębiej niż 5 poziomów kończy się NO_DATA.

## 6b. Model wykonania IOC (`exec_model`, 2026-11-24)

Raport: [rl_exec_model_btc_perp](../reports/rl_exec_model_btc_perp.md).

- **`exec_model: "s3"`:** obecny replay arkusza (rozdział 3). Domyślny, gdy klucza brak.
- **`exec_model: "cal"`:** z tabelą `exec_cal` (`configs/rl_exec_table_hyb_v1.json`, wybierana przez `exec_variant`).
  - Część taker zlecenia idzie po estymacie najlepszej oferty w chwili dotarcia.
  - Migawka < 1 s: najlepsza oferta replayu skorygowana empirycznym błędem (wiek × odległość od ostatniej transakcji ×
    liczba transakcji od migawki).
  - Migawka ≥ 1 s: ostatnia transakcja plus skalibrowany offset i ilość.
  - Cena i ilość kalibrowane łącznie na Tardis BBO (kanał `bbo`), osiem dni kalibracji. Sprawdzone na pięciu
    późniejszych dniach.
  - Ta sama estymata ustala cenę akcji i krzyżowanie ALO.
  - Zlecenia oczekujące zachowują model kolejki replayu, **bez walidacji** (brak L4).
- **Reszta poza najlepszym poziomem** (`exec_beyond_best`):
  - **`truncate`:** ograniczenie danych kończy epizod (`data_limited`, `truncated`), bez odrzucenia giełdy;
  - **`replay_depth`** (wybrane 2026-11-24): dalsze poziomy replayu, liczone w `unverified_lots`. Głębokość
    sprawdzona tylko na 2026-07-01. Gdy w granicy limitu nie ma znanego dalszego poziomu (np. w luce archiwum),
    wykonuje się część pokryta najlepszą ofertą, a reszta jest anulowana jako brak danych o głębokości
    (`act_reason` DEPTH_NO_DATA = 4, `depth_missing_lots`). Epizod trwa dalej. Poziomy replayu są brane tylko
    z migawki nie starszej niż `depth_max_age_s` = 6 s (zakres sprawdzony 2026-07-01). Poziomy sprzed luki
    archiwum nigdy nie uzupełniają głębokości (`depth_stale`).
- **Wyjścia kroku:** `est_px`, `est_sz`, `est_wide` (szersza grupa kalibracji), `est_source` (1 tabela migawki,
  2 tabela transakcji), `arrival_snapshot_age_s`, `unverified_lots`, `depth_missing_lots`, `data_limited`,
  `data_limit_reason` (1 luka S3, 2 brak kalibracji, 3 poza najlepszym poziomem, 4 brak transakcji),
  `data_limit_lots`.
- **Obserwacja** (`exec_model: "cal"`, 12 pól po poziomach arkusza, nazwy `env.OBS_NAMES_EXEC`): dla bid i ask
  oszacowana cena w bp względem ostatniej transakcji, log1p ilości w BTC, dostępność, źródło (one-hot: migawka /
  transakcje) i szersza grupa kalibracji. Liczone w chwili obserwacji (decyzja − 200 ms), wykonanie w chwili
  dotarcia zlecenia. Wiek migawki to pole `snapshot_age_s`. Poziomy arkusza replayu S3 zostają w obserwacji, przy
  długiej luce są nieaktualne.

## 6c. Pilot RL: wejście polityki, proste IOC, rozkład PnL (2026-11-24)

- **Wejście polityki w pilocie** (`policy_input: "account"`, config `configs/rl_env_pilot_v1.json`): cechy t221
  i obserwowalny stan własnego konta, pozycji i zleceń (19 pól, nazwy `env.OBS_NAMES_ACCOUNT`): pozycja, wejście,
  margin, upnl, kapitał, dźwignia, wolne saldo, cena likwidacji, własne zlecenia (cena, pozostała ilość),
  postęp epizodu, własne zdarzenia ostatniego kroku. Ceny w bp względem ceny mark z danych giełdy (ta sama w każdym
  wariancie wykonania). Bez symulowanego bid / ask, poziomów arkusza, przepływu, wieku migawki S3, źródła estymacji,
  flag kalibracji i symulowanej kolejki przed własnym zleceniem: zostają w silniku i w diagnostyce kroku.
- **Maska akcji** w tym trybie zależy tylko od konta i ceny mark (ilość i minimalny nominał liczone po mark).
  Czy zlecenie przecina arkusz, czeka czy się wykonuje, rozstrzyga model wykonania w chwili dotarcia (np. odrzucenie
  ALO_CROSS). Testy: `account_policy_input_is_identical_across_execution_variants` (Rust, ten sam stan konta z
  pozycją i zleceniem) i `test_policy_input_does_not_depend_on_the_execution_variant` (Python, cały tensor z t221).
- **Proste IOC** (`exec_variant: "simple"`, tylko do oceny): najlepsza cena = ostatnia transakcja ± połowa spreadu
  (`half_spread_bps`), zlecenie przecinające wykonuje się w całości po najlepszej cenie ± poślizg (`slip_bps`),
  nigdy poza limitem. Bez modelu głębokości; zlecenia oczekujące mają ten sam model kolejki co pozostałe warianty.
- **Rozkład PnL** (wyjścia kroku): `pnl_move` (pozycja × zmiana mark), `exec_vs_mark` (Σ ilość ze znakiem ×
  (mark w chwili filla − cena filla); część maker w `exec_vs_mark_maker`), `fees` / `fees_maker`, `funding`,
  `bad_debt`. Tożsamość: zmiana kapitału = ruch + wykonanie − opłaty + funding + bad debt (test
  `pnl_decomposition_adds_up_to_the_equity_change`).
- **Odwrócenia:** `act_reversal` oznacza zlecenie bez reduce-only przeciwne pozycji i większe od niej (reguła
  marginu przyjęta jako założenie); `act_req_notional` to żądany nominał po limicie (raport zleceń > 4 000 USD).

## 6d. Wariant „market taker + Market SL / TP” (`action_set: "taker_tpsl"`, 2026-11-24)

Config `configs/rl_env_taker_tpsl_v1.json`, kod `trilevel_v1.rl.taker`, raport
[rl_taker_tpsl_v1](../reports/rl_taker_tpsl_v1.md).

- **Akcja = 4 niezależne elementy:**
  - zlecenie: nic, zamknięcie, kup / sprzedaj × ułamek rozmiaru;
  - dźwignia: docelowa wartość `updateLeverage`; sama zmiana nie składa zlecenia;
  - stop loss oraz take profit: zostaw, anuluj albo ustaw / zmień próg w odległości z siatki `sl_bps` / `tp_bps`
    od mark w chwili dotarcia.
- **Każda transakcja jest taker:** zwykłe zlecenie to IOC z limitem `ioc_protection` poza mark, ustalanym przez
  warstwę wykonania. Bez GTC i ALO, bez wyboru kroku ceny.
- **SL / TP powiązane z pozycją:**
  - zapamiętany jest próg i znak pozycji;
  - wyzwolenie według mark przy każdej aktualizacji z archiwum (co minutę, hh:mm:00), przed sprawdzeniem
    likwidacji;
  - long: SL przy mark ≤ próg, TP przy mark ≥ próg; short odwrotnie;
  - po wyzwoleniu reduce-only IOC na całą bieżącą pozycję, limit 10% poza mark, przez ten sam model wykonania
    co każde zlecenie taker (głębokość, luki, częściowe wykonanie);
  - wyzwolony próg znika. Drugi zostaje, dopóki pozycja ma ten sam znak; znika przy zamknięciu, odwróceniu
    i likwidacji (założenie);
  - ustawienie bez pozycji jest odrzucane (`NO_POSITION`).
- **Obserwacja:** pola konta (19) + 6 pól SL / TP: aktywność i próg w bp od mark, wyzwolenia od poprzedniej
  obserwacji, + t221.
- **Maska:** zależy tylko od konta i mark. Rozmiar liczony po limicie ochronnym. „Anuluj” tylko przy aktywnym
  progu.
- **Wyjścia kroku:** `sl_* / tp_*` (wyzwolenia, próg, mark, żądane / wykonane loty i nominał, status, znak
  chronionej pozycji), `tpsl_auto_cancel`, `sl_active / tp_active`.
- **Testy Rust:**
  - katalog bez zleceń oczekujących, same fille taker;
  - ustawienie, zmiana i anulowanie progów oraz odmowa bez pozycji;
  - kierunki wyzwolenia long / short między decyzjami;
  - luka przez stop;
  - częściowe wykonanie, po którym drugi próg zamyka małą resztę (poniżej min. nominału) i nic nie otwiera;
  - rozmiar według pozycji zmienionej przed wyzwoleniem;
  - ręczne zamknięcie i odwrócenie usuwają progi;
  - wyzwolenie przez model `cal` z `replay_depth`;
  - identyczna obserwacja i maska przy aktywnych progach w wariantach S3 / cal / simple.
- **Testy Python** (`tests/test_rl_taker_tpsl.py`):
  - config, nazwy obserwacji;
  - tensor i 4 maski niezależne od wariantu;
  - rollout losowy: same fille taker, tożsamość księgowa w każdym kroku, spójność wyzwoleń;
  - polityka z 4 głowicami: zapis i odczyt;
  - plan podziału.
- **Dane:**
  - tygodniowe fragmenty S3 od 2025-05-06 (po jedynej zmianie taryfy opłat 2025-05-05) do 2026-08-01;
  - pominięte dni bez mark / oracle przez ponad godzinę: 2026-05-30 i 2026-07-08;
  - pominięty tydzień 2025-11-18, w którym nie ma żadnej migawki S3;
  - transakcje sprzed 2025-07-27 (`node_fills` / `node_trades`) układane stabilnie po czasie, tak jak
    w `execmodel.load_trades_any`.

## 6e. Porównanie skali nagrody (`configs/rl_reward_scale_v1.json`, 2026-11-24)

Stara skala `equity_delta_v1` ×1e-4 zestawiona z nagrodą = zmiana equity netto w USDC na krok (×1). Oba warianty
uczone od zera na seedach 37 / 38 / 39, do 68 997 120 decyzji, z checkpointem co 5 mln decyzji. Checkpoint wybiera
PnL netto na walidacji 2026-02-03 → 2026-04-01, wyciętej z końca dawnego treningu; plan zamrożono przed startem.
A / B / C służą tylko do diagnostyki. Kod: `src/trilevel_v1/rl/reward_scale.py`, raport
[reports/rl_reward_scale_v1.md](../reports/rl_reward_scale_v1.md).

- Krytyk uczy się tylko przy skali USD: EV 0,8–0,95 w treningu, 0,6–0,8 na walidacji. Przy starej skali EV < 0,
  a norma gradientu wynosi ~1e-5.
- Polityka USD zwiększa obrót i traci więcej. Wybór według walidacji wskazuje wczesne, mało aktywne checkpointy.
- Na A / B / C wszystkie wybrane polityki tracą od −0,01 do −0,27 USD na epizod.
- Silnik raportuje opłaty i obrót według źródła (`fees_tpsl`, `turnover_tpsl`, `fees_liq`, `turnover_liq`) oraz
  `lev_after`.

## 7. Wydajność (kod commitu `dbf4a86`, i7-13650HX 14C/20T, 64 GB, RTX 4060 Laptop 8 GB, Windows 11, Rust 1.100 GNU, Python 3.14.5, torch 2.14.1+cu130, torchrl 0.15.0)

Samo środowisko (`bench.py`, 60 decyzji, 3 powtórzenia, mediana; RSS 0,72 GB):

| batch | 1 wątek | 14 wątków | 20 wątków | przyspieszenie 14 / 20 |
| --- | --- | --- | --- | --- |
| 1 | 43 390 | 8 867 | 7 915 | 0,20 / 0,18 |
| 64 | 71 993 | 171 587 | 144 704 | 2,38 / 2,01 |
| 256 | 78 550 | 366 660 | 299 623 | 4,67 / 3,81 |
| 1 024 | 78 413 | 518 430 | 497 741 | 6,61 / 6,35 |
| 4 096 | 78 553 | 632 555 | 668 354 | 8,05 / 8,51 |

(decyzje/s, wnętrze `HlEnv.step`; pętla z losowaniem akcji w NumPy ~315 tys./s przy 4 096 × 20). Po zmianie
akcji na (zlecenie, dźwignia) 2026-11-24, w tej samej sesji pomiaru: 1 024 × 1 wątek 69 193, 4 096 × 1 wątek
69 925, 1 024 × 20 545 223, 4 096 × 20 666 426 decyzji/s (mediana z 3; `data/rl/runs/bench_env_factored`),
czyli bez spadku. Wyniki tej maszyny wahają się o ok. ±15% między sesjami. Znalezisko:
klonowanie `Arc<Market>` w gorących ścieżkach (licznik atomowy wspólny dla wątków) dawało spowolnienie przy
więcej niż 1 wątku. Po usunięciu wyniki są bitowo identyczne (przejścia i ślady), a skalowanie jak wyżej.

**Pomiar 2026-11-24** (konfiguracje 100 USDC `rl_env_exec_{s3,hyb}_smoke_v1.json`, 7 dźwigni, 4 wielkości):
- S3 i `hyb` mają tę samą przepustowość: 4 096 × 1 wątek 77 / 77 tys., 4 096 × 8 477 / 477 tys., 4 096 × 20 672 /
  689 tys. decyzji/s;
- **dławienie Windows (EcoQoS):** proces uruchomiony z sesji agenta działał tylko na rdzeniach E (~350 tys./s przy
  4 096 × 20). `bench.py` wyłącza teraz dławienie (`featgen.campaign4.high_qos`) i zapisuje to w wyniku;
- wcześniejszy wynik 666 tys./s jest odtwarzalny z wyłączonym dławieniem.

Pełna iteracja PPO (`train.py`, batch 1 024, horyzont 60 = 61 440 kroków, model MLP 2×128 na GPU, symulator na
CPU): 14 wątków: zbieranie ~218 tys. kroków/s, iteracja z GAE i 4 epokami aktualizacji ~100 tys./s, 20 iteracji
12,5 s. 1 wątek: zbieranie ~63 tys./s, iteracja ~47 tys./s. RSS 1,70 GB, VRAM maks. alokacja 0,72 GB
(zarezerwowane ≤ 0,8 GB). Pierwsze 3 iteracje 1 i 14 wątków identyczne co do wartości. Iteracja przy 14 wątkach:
zbieranie 0,28 s (symulator + inferencja GPU + transfery), aktualizacja 0,31 s. Sam symulator przy tym batchu to ok.
0,12 s (518 tys. decyzji/s), czyli ok. 20% iteracji. Port symulatora do C++/CUDA nie skróciłby więc istotnie
iteracji; decyzja odłożona do większych modeli lub dłuższych epizodów, po ponownym profilowaniu.

## 8. Komendy odtworzenia

```powershell
scripts\run_rl_env.ps1 -Build                          # maturin develop (Rust GNU w D:\Tools\rust)
$env:AWS_SHARED_CREDENTIALS_FILE='E:\Other\philipz\.aws\credentials'; $env:AWS_CONFIG_FILE='E:\Other\philipz\.aws\config'
scripts\run_rl_env.ps1 -Download -Fragment             # l2Book 2026-07-01 + fragment btc_20260701
scripts\run_rl_env.ps1 -All                            # walidacja L2, testy Rust/Python, rollout, benchmark, trening, replay
```

Wyniki: `data/rl/fragments/btc_20260701/{market.npz,meta.json,validation/}`, `data/rl/runs/{rollout_random_s37,
bench_env, train_t1_b1024, train_t14_b1024, replay_trained_s37}`. Render epizodu wytrenowanej polityki z dwiema
wersjami rewardu: `data/rl/runs/replay_trained_s37/render_trace_0_1.html`. Render dowolnego zapisanego epizodu:

```powershell
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.render --run <katalog rolloutu> --trace trace_0_1 [--recomputed] --out <plik>.html
```

Ślady zapisane przed dodaniem klatek po transakcjach są odrzucane z prośbą o ponowny rollout. Polityki
i ślady sprzed 2026-11-24 (akcja z jednym elementem) wymagają ponownego treningu i rolloutu.

Cechy, Tardis i porównanie źródeł:

```powershell
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.features winner
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.features build --variant t221 --fragment btc_20260701
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.features build --variant base25 --trial t221 --fragment btc_20260701
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.tardis download --day 2026-07-01
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.tardis build --day 2026-07-01 --name btc_20260701_tardis --like btc_20260701
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.compare_l2 --config configs/rl_compare_l2_tardis_v1.json --out data/rl/runs/compare_l2_tardis_20260701
```

albo `scripts\run_rl_env.ps1 -Features -Tardis -CompareL2`. Trening z cechami: `train.py --features t221`.

Wariant taker + SL / TP (fragmenty tygodniowe, pomiar na Tardis, trening, ocena, raport):
`scripts\run_rl_env.ps1 -Build -TakerTpsl` (komendy w [rl_taker_tpsl_v1](../reports/rl_taker_tpsl_v1.md)).

Model wykonania (pobranie S3 dev i Tardis BBO, kalibracja, kontrola, długie replaye, benchmark, rollout, render):
`scripts\run_rl_env.ps1 -ExecModel [-ExecDownload]`. Pojedyncze komendy w
[rl_exec_model_btc_perp §9](../reports/rl_exec_model_btc_perp.md).

Porównanie skali nagrody: `python -m trilevel_v1.rl.reward_scale all --out data/rl/runs/reward_scale_v1`.
Audyt wejścia PPO tego badania (pola obserwacji, tensory, maski, wydruk aktora / krytyka, mapa luk danych): `python -m trilevel_v1.rl.audit` → [reports/rl_audit_v1.md](../reports/rl_audit_v1.md).

## 9. Testy

- Rust (`cargo test --no-default-features`, 19): reguła ceny, priorytet kolejki i częściowe wykonanie, trade-through,
  brak podwójnego użycia wolumenu, trzy modele anulowań, anulowanie tuż przed fillem i w chwili fillu, ALO/IOC
  i przejście po poziomach, rejestr zużycia przez snapshot i historię, fill przy przecięciu przez snapshot, margin,
  min. wartość i tick, funding isolated, likwidacja po mark, odwrócenie pozycji.
- Rust, testy z 2026-11-24:
  - podniesienie dźwigni z pozycją (margin bez zmian, dokładanie po nowej dźwigni);
  - obniżenie z dopłatą lub odrzuceniem;
  - przeliczenie rezerwy zleceń;
  - redukcja, zamknięcie i odwrócenie przy osobnej dźwigni;
  - powód niedoboru IOC (BOOK_LIMIT / NO_DATA);
  - wycena z jednej strony arkusza.
- Python (`tests/test_rl_env.py`, 9; dodane 2026-11-24):
  - element dźwigni zmienia dźwignię przy otwartej pozycji;
  - każdy wiersz cech użyty w obserwacji był dostępny w chwili obserwacji, a następny nie był;
  - 17/17 generatorów przyczynowych;
  - BASE25 = pierwsze 25 kolumn `t221`.
- Rust, testy z 2026-11-24 (model wykonania, razem 24):
  - wykonanie po estymacie i granica limitu;
  - ograniczenie danych poza najlepszym poziomem;
  - długa luka S3 jako ograniczenie danych, a nie odrzucenie;
  - ALO na estymacie;
  - przełączenie na tabelę transakcji;
  - dalsze poziomy replayu jako niezweryfikowane.
- Python, testy z 2026-11-24 (razem 13 w `test_rl_env.py`):
  - konfiguracja i odmowa otwartych wyborów;
  - `cal`: batch = pojedyncze = wątki z tożsamością księgową;
  - estymata silnika równa referencji w Pythonie.
- Python, pozostałe testy: batch = pojedyncze epizody i 1 = 8 wątków (bitowo), tożsamość księgowa
  w każdym kroku, koszty liczone raz, rollout + przeliczenie rewardu (różnica 0) + payload renderera = log silnika
  (fille, kroki, klatki arkusza bitowo, equity i pozycja w klatkach decyzji = stan „przed” kroku), odmowa `null`
  i holdoutu.

## 10. Ograniczenia stwierdzone

1. Brak L4: pozycja w kolejce i reakcja arkusza między snapshotami niezwalidowane; 56% wolumenu transakcji
   z płynności niewidocznej w L2.
2. Mark co minutę: likwidacja i wycena nie widzą ruchu wewnątrz minuty; likwidacja po mark bez przejścia po arkuszu
   i bez backstopu.
3. Odwrócenie jednym IOC (`reduce_only=false`): nowa strona musi się zmieścić w wolnym saldzie sprzed zamknięcia
   (założenie; test `reversal_needs_free_margin_for_the_new_side_assumed_rule`). Sprawdzenie na testnecie:
   `trilevel_v1.rl.testnet_reversal`, niewykonane z braku klucza konta testnetowego.
4. Obniżenie dźwigni przy otwartej pozycji (dopłata marginu albo odrzucenie) i brak zwolnienia marginu przy
   podniesieniu to założenia niepotwierdzone dokumentacją HL (do sprawdzenia na testnecie). Brak dodawania
   i usuwania marginu isolated jako akcji.
4. Opłaty tier 0 bez zniżek i bez narastania wolumenu 14 dni; fragment w jednej wersji harmonogramu.
5. Pusta strona arkusza między snapshotami (2,9% decyzji testowych; w porównaniu IOC 61 stron w 57 minutach
   doby w S3, 18 minut w Tardis). Silnik raportuje ją jako NO_DATA, nie jako brak płynności.
6. Reguły kontraktu z 2026-11-23, historyczne wersje (max leverage, tabele marginu) niesprawdzone.
7. Model wykonania: głębokość poza najlepszym poziomem zweryfikowana tylko na 2026-07-01. Dni kontrolne BBO to
   5 pojedynczych dni, z czego tylko 07-01 jest w reżimie 5,4 s. Wiek migawki 1–6 s i luki oceniono głównie
   sztucznym wstrzymaniem migawek.
8. Zmierzony fragment to 1 doba. Trening i replay wytrenowanej polityki są na tej samej dobie: to test techniczny,
   nie wynik ekonomiczny.

## 11. Okno historii × architektura (2026-11-24, wstrzymane)

Raport [rl_window_hpo_v1](../reports/rl_window_hpo_v1.md), configi `configs/rl_window_hpo_v1.json` / `_v2.json`, kod
`src/trilevel_v1/rl/{features2,densemark,hpo,hpo_*}.py`, sterowniki `scripts/run_rl_window_hpo{,_v2}.ps1`.

- Deduplikacja transakcji: rekordy `node_trades` bez `tid` są zachowywane (`rl.data.order_trades`); przebudowane
  tygodnie 2025-05-06 / 13 / 20 (`reports/rl_trades_dedup/`).
- Cechy `rl-features-2.0`: BASE25 `base-2.2-mc` + generatory t221 i t68 na naprawie MC v2, 354 kolumny, skaler per blok.
- Wejście polityki: okno W minut cech (po indeksie, na GPU) + 24 pola konta / SL-TP, bez `episode_progress`.
- Ocena: jeden rachunek od 100 USDC na wspólny odcinek (`data_limit_continue`, `t_end_ns` fragmentu oceny).
- Kampania v2 (16 × 3 M → 6 × 6 M → 2 finalistów) wstrzymana po przesiewie s00–s09 na polecenie użytkownika.

## 12. Głębokość taker z krzywej (`exec_beyond_best: "curve"`, 2026-11-24)

Raport [rl_exec_depth_btc_perp](../reports/rl_exec_depth_btc_perp.md), krzywa `configs/rl_exec_depth_curve_v1.json`
(`python -m trilevel_v1.rl.execdepth measure|fit|validate|report`).

- Najlepszy poziom z `hyb`, dalej poziomy replayu (migawka ≤ 6 s), brakująca głębokość z krzywej zmierzonej na 20
  poziomach S3 (`exec_depth_variant`: `central` = mediana, `worse` = p90), zakotwiczonej w cenie `hyb`. Wykonuje się
  wszystko w limicie IOC; koniec zapisu L2 nie anuluje reszty ani nie ucina epizodu. Wyjście kroku `curve_lots`.
- Walidacja na 21 późniejszych dniach developmentu z ukrytymi migawkami: dla wielkości agenta (≤ 8 tys. USD, także
  odwrócenia i SL/TP) wynik identyczny ze starym silnikiem; różnica dopiero od ~0,5 mln USD (stary anulował resztę).

## 13. Ciągła przestrzeń akcji (`action_mode: "continuous"`, 2026-12-03) i interaktywny replay

Gałąź `rl/continuous-actions` (worktree `TrilevelOptTrader-rlc`), polecenie użytkownika 2026-12-03.

- **Silnik.** `Config.action_mode` = `discrete` (domyślnie, indeksy siatki jak dotąd) albo `continuous` (wymaga
  `taker_tpsl` / `taker_target`): rodzaj zlecenia `cont_order` (0 NOOP, 1 CLOSE, 2 BUY, 3 SELL) z ułamkiem rozmiaru w
  `[size_frac_min, 1]` (`order_lots` jak w siatce; loty zaokrąglane w dół, kontrole nominału i depozytu po opóźnieniu
  egzekucji), całkowita dźwignia `1 ..= lev_max`, SL / TP: KEEP / CANCEL / SET z odległością w bps w
  `[sl_bps_min, sl_bps_max]` / `[tp_bps_min, tp_bps_max]`. Oba tryby rozwiązują akcję do `Act` i wykonują ją tą samą
  funkcją `execute_act` w kolejności dźwignia, zlecenie, SL, TP. SET: cena zaokrąglona do ticka od mark musi być
  dodatnią poprawną ceną ściśle po ochronnej stronie mark dla pozycji po fillu, inaczej `reject::TPSL_PRICE` (12)
  (na siatce < 50 % zawsze spełnione). Limit siatki `(0, 5000)` bps dotyczy tylko trybu dyskretnego. Maska trybu
  ciągłego: NOOP zawsze, CLOSE tylko z pozycją, BUY / SELL przy znanym mark (bez dolnej granicy rozmiaru), dźwignia wg
  reguły depozytu, CANCEL tylko z aktywnym progiem. Wartości poza domeną (tylko aktywne pola) = błąd wywołania.
  PyO3: `HlEnv.step_cont(kind, frac, lev, sl_kind, sl_bps, tp_kind, tp_bps)`, `cont_spec()`, `action_mode`;
  nowe pola kroku `tp_px_end`, `sl_px_set`, `tp_px_set`; `set_trace_window(env, t_from, t_to)` ogranicza zapis stanów
  arkusza w śladzie (zdarzenia zawsze).
- **PPO** (`cont_action.py`, `hpo_models.build_cont`): kategorie maskowane + Beta dla rozmiaru i dwóch odległości
  (skala log), akcja float32 [7] sprzed zaokrąglenia w rolloucie, log_prob z aktywnymi składnikami. `hpo_train`,
  `hpo_eval` i `load_eval_actor` rozpoznają tryb z configu / checkpointu (`cont_spec`). Config badania:
  `research_parameters.continuous_actions`.
- **Replay** (`replay_view.py`, `scripts/run_rl_replay_view.ps1`): serwer lokalny z wyborem checkpointu i okresu,
  tryb świeżego rachunku albo wycinka replayu segmentu, nagranie aktywacji w tym samym forwardzie aktora, V(s) z
  osobnego forwardu krytyka, arkusz na żądanie przez ponowne odtworzenie akcji w silniku i istniejący `render.py`.
- Testy: Rust 52/52 (`cont_*`), kontrole `python -m trilevel_v1.rl.t136_ppo_cont check`, przeglądarka
  `scripts/rl_replay_view_browser_check.py`. Wyniki pilota: `reports/rl_t136_ppo_cont_v1.md`.
- **Tryb na żywo** (`replay_live.py`, 2026-12-04): dowolna minuta od początku historii arkusza (+1 dzień) do
  2026-08-01 (holdout zamknięty); świeży rachunek 100 USDC; fragment `live_<dzień>_<koniec>` budowany na żądanie z
  dziennej historii (jak fragmenty ewaluacji, ziarno arkusza do 30 dni), horyzont 1–31 dni; kolejne decyzje liczone
  na serwerze tylko podczas odtwarzania. Zgodność ze zwykłą ewaluacją: `python -m trilevel_v1.rl.replay_live
  --model <id> --t0 ... --days ... --n ...` (akcje, equity, pozycje, prowizje, funding bitowo).
- Lista modeli w podglądzie: tylko modele wyuczone (końcowy checkpoint 98). Rysunek sieci: każda warstwa jako
  blok kwadratów-neuronów kolorowanych wartością w chwili kursora; sieć sygnałów t136 (wejście, projekcja, 4 bloki,
  87 sygnałów, głowica, prognoza FLAT/LONG/SHORT) liczona na żywo zamrożonym t136 sparowanego ziarna, obok aktor i
  krytyk; zgodność 87 sygnałów z wejściem agenta pokazywana na bieżąco (max |Δ| ~1e-6, inny kształt batcha).

## 14. Likwidacja isolated `taker_backstop_v1` i lokalne badanie PPO (2026-12-04, gałąź `rl/ppo-study-v1`)

- Klucz configu `liquidation_model`: `mark_v1` (domyślny, stare checkpointy bez zmian) albo `taker_backstop_v1`.
  W nowym modelu próg ustala mark. Poniżej marginesu utrzymania silnik próbuje zredukować pozycję zleceniem taker
  przez zwykły model wykonania (cena, ilość i opłata z symulacji, ten sam arkusz). Po częściowym wypełnieniu liczy
  wartość i margines od nowa. Poniżej 2/3 marginesu utrzymania pozycję i jej zabezpieczenie przejmuje skarbiec (vault).
  Jeśli wartość nadal jest poniżej marginesu, ale powyżej 2/3, kolejna próba następuje przy następnym zdarzeniu rynku,
  bez ponownego zużycia tej samej głębokości. Luka przez zero: pozycja i jej zabezpieczenie znikają, wolne saldo
  zostaje, a niedobór trafia do diagnostyki (`bad_debt`). To uproszczone przybliżenie ADL.
- Tożsamość kroku: `equity_after − equity_before = pnl_move + exec_vs_mark − fees + funding + bad_debt + liq_transfer`.
  Nowe pola `StepOut` to `liq_*` (próby, wypełnienia rynkowe, skarbiec, luki, transfer, oczekująca likwidacja), a
  zdarzenie śladu to `LIQ_SETTLE`. Testy: `cargo test` (59 testów, w tym 7 nowych dla likwidacji).
- Badanie: config `configs/rl_ppo_study_v1.json`, kod `src/trilevel_v1/rl/ppo_{data,nets,space,train,eval,checks,study,report}.py`,
  skrypt `scripts/run_rl_ppo_study.ps1 -Stage build|checks|bench|plan|run|status|report`, raport `reports/rl_ppo_study_v1.md`.
  Nagroda to Δequity w USDC po kosztach. Wejście to historia 87 sygnałów zamrożonego t136 plus 24 pola konta.
  Aktor i krytyk mają osobno wybierane rodziny (MLP, GRU, TCN, Transformer) i okna 1–120 min. Jest 96 konfiguracji
  (32 startowe i 64 z TPE). Budżet liczony w rzeczywistych decyzjach: 2 007 040 / 4 014 080 / 6 021 120.
  Harmonogram fragmentów jest wspólny dla wszystkich konfiguracji.
