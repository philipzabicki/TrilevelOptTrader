# Etap 3 (`PPO`) — plan, pilot diagnostyczny i przyszłe prace

Dokument opisuje wdrożenie Etapu 3 (PPO) na wybranym zwycięzcy Etapu 2: **`LRU+Conv` (`v2:n000` / `v1:n005`, `W32/1m d128`, `359k` param., Oracle `meta9/t105` + cechy `s53`)** zgodnie z decyzjami użytkownika z 2026-12-10/11 i 2026-12-26/27 ([STAN_PROJEKTU.md](STAN_PROJEKTU.md) sekcja 5).

## 1. Architektura przejścia Etap 2 → Etap 3 (zamrożony enkoder)

1. **Zamrożone pełne wyjścia enkodera (`src/trilevel_v1/nets2/ppo_stage3.py`):**
   - Dla każdego z 3 wspólnych foldów rozszerzających (walidacja VIII / IX / X 2026; holdout XI 2026 pozostaje ściśle zamknięty) trenujemy `6` niezależnych kopii `LRU+Conv` wyłącznie na przedziale treningowym tego folda (skaler cech dopasowany wyłącznie na treningu, early stopping po ES CE tego folda — zero przecieku z walidacji).
   - Następnie w trybie `eval()` (`dropout = 0`, `float32`, bez TF32) wyliczamy jednorazowo pełny zamrożony wektor sygnałowy **`Z_sig` (`140` cech na minutę)** zapisywany bezstratnie przez `hlhist.array_cache.write_npz`:
     - `z_best` (`128` liczb): pełna reprezentacja przed głowicą (`embed(X[t-31..t])`) najlepszego na ES członka `e_best`,
     - `ens_probs` (`3` liczby): uśrednione prawdopodobieństwa z 6 kopii `[p_short, p_flat, p_long]`,
     - `ens_prob_std` (`3` liczby): odchylenie standardowe prawdopodobieństw między 6 kopiami (miara pewności/zgodności zespołu),
     - `ens_logits_c` (`3` liczby): uśrednione wycentrowane logity z 6 kopii,
     - `best_probs` (`3` liczby): prawdopodobieństwa `e_best` spójne z `z_best`.
   - Dla każdego folda wykonywana jest automatyczna kontrola zgodności bitowej z żywym `EnsembleNet` (`max |Δz| ≤ 1e-5`, `max |Δp| ≤ 1e-6`).
2. **Szybki aktor i krytyk (`FrozenHeadPolicyNet` w `src/trilevel_v1/nets2/model.py` + `nets2/ppo.py`):**
   - Ponieważ wagi enkodera są zamrożone i `dropout = 0`, odczyt `Z_sig[row]` (`L = 1`) jest matematycznie równoważny każdorazowemu liczeniu 32-minutowego `LRU+Conv`, a przyspiesza trening PPO kilkudziesięciokrotnie.
   - `FrozenHeadPolicyNet` normalizuje niezależnie sygnał (`LayerNorm(140)`) i stan rachunku (`LayerNorm(24)`), po czym przekazuje je przez 2-warstwowy MLP (`128 → 128 → out`, `SiLU`) osobno dla aktora i krytyka, trenowane dla `E` niezależnych seedów jednocześnie na RTX 4060 (`EnsTrainer` + `hlsim.HlStepper`).

## 2. Pilot diagnostyczny (`configs/ppo_stage3_t105_lruconv_pilot_v1.json`)

- **Środowisko `hlsim` (stałe z sekcji 5 `STAN_PROJEKTU.md`):** rachunek `1000 USDC` isolated, ciągła przestrzeń akcji (`order kind`, `size frac`, dźwignia `1–40×`, `SL / TP`), likwidacja `taker_backstop_v1`, model wykonania `curve`, nagroda `log_growth_open_free_no_funding` (bez fundingu i bez kary za koszt wejścia z płaskiej pozycji).
- **Warianty pilota:** 3 wartości entropii (`ent0.005`, `ent0.02`, `ent0.05`) × 3 foldy × **3 równoległe świeże seedy PPO `[80, 81, 82]`** × `6 021 120` decyzji na seed (checkpointy co `1 003 520` decyzji).
- **Wybór checkpointu i raportowanie:** wybór na 2 tygodniach ES po PnL netto wśród checkpointów z `closes >= 1` (remis → wcześniejszy); pełny wsadowy replay na miesiącu walidacji raportuje jednocześnie `log_growth`, `pnl_usd`, **`sqn`** (`meta5_pnl.trades_of`), `closes`, `sl_exits`, `tp_exits`, `liquidations`, `max_drawdown`, `fees_usd`, `funding_usd` i `minutes_in_position`.
- **Cel pilota:** sprawdzić przed dużym study HPO, czy agent aktywnie handluje (nie siedzi na płasko jak dawny `n155`), jak wyglądają krzywe uczenia i czasy wykonania na RTX 4060 oraz jak wypada na tle bazowego `1×` `LRU+Conv` (`SQN +0,730`, `+55,2 USDC/m`).

## 3. Na przyszłość — eliminacja przecieku in-sample między Etapem 2 a Etapem 3 (decyzja 2026-12-27)

- **Problem do rozwiązania w kolejnej iteracji:** zamrożenie enkodera wyuczonego na całym przedziale treningowym folda `k` (`2025-04-21 → train_end`) i generowanie przez niego predykcji `Z_sig` na tym samym przedziale treningowym oznacza, że podczas treningu PPO aktor i krytyk widzą sygnały **in-sample** (ostrzejsze / pewniejsze niż sygnały out-of-sample na ES, walidacji i produkcji live). Może to powodować nadmierną pewność PPO (np. zbyt wysoką dźwignię albo zbyt ciasne SL/TP po przejściu na OOS).
- **Docelowe rozwiązanie (praca na przyszłość):** budowa **całkowicie pozbawionej przecieku (OOF / expanding walk-forward) tabeli wyjść enkodera** na przedziale treningowym Etapu 3 — np. czasowe bloki OOF z buforem (embargo / purge równym co najmniej `h_min + W`) albo przyczynowy walk-forward kwartalny/miesięczny, tak aby każdy fragment treningowy PPO widział wyłącznie predykcje wygenerowane przez kopię enkodera Etapu 2, która nigdy tego fragmentu nie widziała w treningu.
