# Środowisko RL Hyperliquid BTC-PERP (`rl_env_v1`, 2026-11-23)

Instrukcja użytkownika: `instrukcja-rl-hyperliquid.md`. Gałąź `rl/hyperliquid-env`, worktree
`TrilevelOptTrader-rl` (D:). Push i merge należą do decyzji użytkownika.

Ścieżka: dane (Polars) → silnik `rust/hlsim` (Rust, Rayon, PyO3) → `HlEnvTorch` (TorchRL `EnvBase`) →
`reward_fn` w Pythonie → zapis przejść i śladów → przeliczanie rewardów → renderer (Plotly + Datashader).

## 1. Ustalenia użytkownika i decyzje otwarte

| Element | Stan |
| --- | --- |
| Konto | **isolated**, 10 000 USDC; dźwignia jest częścią przestrzeni akcji (2026-11-23) |
| Opóźnienia | parametry bez wartości domyślnej; docelowo VPS blisko Hyperliquid lub własny węzeł (Chainstack) |
| Źródło arkusza | **L2 `l2Book` + fills**, walidacja kolejki L4 = **BRAK** (2026-11-23, po przeszukaniu dysków i S3) |
| Interwał decyzji | 1 min (instrukcja), konfigurowalny niezależnie od rozdzielczości symulacji |
| Koniec epizodu | `mtm_v2` projektu: pozycja wyceniona po mark, bez wymuszonego zamknięcia i hipotetycznej opłaty wyjścia |
| Reward startowy | zmiana equity netto (`equity_delta_v1`) |

`configs/rl_env_v1.json` ma `null` dla wartości nieustalonych: `obs_delay_ms`, `action_latency_ms`,
`episode_len_ms`, `warmup_ms`, `cancel_model`, `max_open_orders`, `min_equity_terminate_usd`, `close_slippage`,
`price_steps`, `size_fracs`, `leverages`. Loader i silnik odmawiają `null`. Wszystkie przebiegi poniżej używają
`configs/rl_env_smoke_v1.json` (`status: test_only_not_agreed`). Są to wartości techniczne, nie wyniki
eksperymentu. Wartość kary w `configs/rl_reward_drawdown_penalty_demo.json` służy tylko do pokazu porównania.

## 2. Dane: pokrycie, źródła, luki

| Źródło | Zakres / pokrycie | Uwagi |
| --- | --- | --- |
| L4 (statusy zleceń, diffy arkusza) | **brak** lokalnie, na E: i w publicznym S3 | `hl-mainnet-node-data` ma tylko `explorer_blocks`, `misc_events_by_block`, `node_fills`, `node_fills_by_block`, `node_trades`, `replica_cmds` |
| `l2Book` BTC (`hyperliquid-archive/market_data`, requester pays) | dev 2025-04-21…2026-07-31: 10 669 / 11 208 godzin, 21 brakujących dni (np. 2025-10-17…22, 2025-11-18…21), najdłuższy ciągły odcinek 5 376 h od 2025-11-26 | snapshot co ~5,4 s, 20 poziomów na stronę, `n` = liczba zleceń na poziomie; mapa pokrycia `TrilevelOptTrader/tmp/l2book_btc_dev_coverage.json` |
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
  zamknięcie częściowe zwalnia margin proporcjonalnie, a PnL zrealizowany trafia do salda. Dźwignię ustala akcja,
  gdy brak pozycji i zleceń; przy otwartej pozycji lub zleceniu jest zablokowana (maska + `lev_ignored`). To
  założenie zachowawcze, nie zweryfikowana reguła HL. Rezerwa marginu dla zleceń w arkuszu.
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
  Metody: `reset(seeds)`, `reset_masked(seeds, which)`, `step(actions) → dict tablic [B]`, `catalog()`,
  `trace(i)`. Rayon po epizodach, GIL zwolniony, tablice na granicy (bez callbacków per zdarzenie).
- `HlEnvTorch`: obserwacja float32 [B, 32 + 4·obs_levels] (nazwy `env.obs_names`), `action_mask` [B, A], akcja =
  indeks katalogu: NOOP, CANCEL_ALL, CLOSE oraz {GTC, ALO, IOC} × strona × `price_steps` × `size_fracs` ×
  `leverages`. Seed epizodu = splitmix(seed bazowy, slot, numer epizodu).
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

## 7. Wydajność (kod commitu `dbf4a86`, i7-13650HX 14C/20T, 64 GB, RTX 4060 Laptop 8 GB, Windows 11, Rust 1.100 GNU, Python 3.14.5, torch 2.14.1+cu130, torchrl 0.15.0)

Samo środowisko (`bench.py`, 60 decyzji, 3 powtórzenia, mediana; RSS 0,72 GB):

| batch | 1 wątek | 14 wątków | 20 wątków | przyspieszenie 14 / 20 |
| --- | --- | --- | --- | --- |
| 1 | 43 390 | 8 867 | 7 915 | 0,20 / 0,18 |
| 64 | 71 993 | 171 587 | 144 704 | 2,38 / 2,01 |
| 256 | 78 550 | 366 660 | 299 623 | 4,67 / 3,81 |
| 1 024 | 78 413 | 518 430 | 497 741 | 6,61 / 6,35 |
| 4 096 | 78 553 | 632 555 | 668 354 | 8,05 / 8,51 |

(decyzje/s, wnętrze `HlEnv.step`; pętla z losowaniem akcji w NumPy ~315 tys./s przy 4 096 × 20). Znalezisko:
klonowanie `Arc<Market>` w gorących ścieżkach (licznik atomowy wspólny dla wątków) dawało spowolnienie przy
więcej niż 1 wątku. Po usunięciu wyniki są bitowo identyczne (przejścia i ślady), a skalowanie jak wyżej.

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

Ślady zapisane przed dodaniem klatek po transakcjach są odrzucane z prośbą o ponowny rollout.

## 9. Testy

- Rust (`cargo test --no-default-features`, 13): reguła ceny, priorytet kolejki i częściowe wykonanie, trade-through,
  brak podwójnego użycia wolumenu, trzy modele anulowań, anulowanie tuż przed fillem i w chwili fillu, ALO/IOC
  i przejście po poziomach, rejestr zużycia przez snapshot i historię, fill przy przecięciu przez snapshot, margin,
  min. wartość i tick, funding isolated, likwidacja po mark, odwrócenie pozycji.
- Python (`tests/test_rl_env.py`, 7): batch = pojedyncze epizody i 1 = 8 wątków (bitowo), tożsamość księgowa
  w każdym kroku, koszty liczone raz, rollout + przeliczenie rewardu (różnica 0) + payload renderera = log silnika
  (fille, kroki, klatki arkusza bitowo, equity i pozycja w klatkach decyzji = stan „przed” kroku), odmowa `null`
  i holdoutu.

## 10. Ograniczenia stwierdzone

1. Brak L4: pozycja w kolejce i reakcja arkusza między snapshotami niezwalidowane; 56% wolumenu transakcji
   z płynności niewidocznej w L2.
2. Mark co minutę: likwidacja i wycena nie widzą ruchu wewnątrz minuty; likwidacja po mark bez przejścia po arkuszu
   i bez backstopu.
3. Dźwignia zablokowana przy otwartej pozycji lub zleceniu (założenie zachowawcze, reguła HL niezweryfikowana);
   brak dodawania i usuwania marginu isolated jako akcji.
4. Opłaty tier 0 bez zniżek i bez narastania wolumenu 14 dni; fragment w jednej wersji harmonogramu.
5. Pusta strona arkusza między snapshotami (2,9% decyzji testowych).
6. Reguły kontraktu z 2026-11-23, historyczne wersje (max leverage, tabele marginu) niesprawdzone.
7. Zmierzony fragment to 1 doba. Trening i replay wytrenowanej polityki są na tej samej dobie: to test techniczny,
   nie wynik ekonomiczny.
