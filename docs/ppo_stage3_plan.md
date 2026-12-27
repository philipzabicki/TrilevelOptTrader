# Etap 3 (`PPO`) — plan, pilot diagnostyczny i przyszłe prace

Dokument opisuje wdrożenie Etapu 3 (PPO) na wybranym zwycięzcy Etapu 2: **`LRU+Conv` (`v2:n000` / `v1:n005`, `W32/1m d128`, `359k` param., Oracle `meta9/t105` + cechy `s53`)** zgodnie z decyzjami użytkownika z 2026-12-10/11 i 2026-12-26/27 ([STAN_PROJEKTU.md](STAN_PROJEKTU.md) sekcja 5).

## 1. Architektura przejścia Etap 2 → Etap 3 (zamrożony enkoder)

1. **Zamrożone pełne wyjścia enkodera (`src/trilevel_v1/nets2/ppo_stage3.py`):**
   - Dla każdego z 3 wspólnych foldów rozszerzających (walidacja VIII / IX / X 2026; holdout XI 2026 pozostaje ściśle zamknięty) trenujemy `6` niezależnych kopii `LRU+Conv` wyłącznie na przedziale treningowym tego folda (skaler cech dopasowany wyłącznie na treningu, early stopping po ES CE tego folda — zero przecieku z walidacji).
   - Następnie w trybie `eval()` (`dropout = 0`, `float32`, bez TF32) wyliczamy jednorazowo pełny zamrożony wektor sygnałowy **`Z_sig` (`140` cech na minutę)** zapisywany bezstratnie przez `hlhist.array_cache.write_npz`:
     - `z_best` (`128` liczb): pełna reprezentacja przed głowicą (`embed(X[t-31..t])`) najlepszego na ES członka `e_best`,
     - `ens_probs` (`3` liczby): uśrednione prawdopodobieństwa z 6 kopii `[p_flat, p_long, p_short]`,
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

## 4. Wyniki pilota diagnostycznego (`9/9` zadań, 2026-12-27) i pełna diagnoza ucieczki w gotówkę (FLAT)

Wszystkie `9/9` zadań pilota ([pilot_results.json](../data/results/trilevel/ppo_stage3_t105_lruconv_pilot_v1/pilot_results.json), `27` niezależnych przebiegów PPO × `6 021 120` decyzji = **`162,6 mln` decyzji**, `3` foldy × `3` warianty entropii × `3` seedy `[80, 81, 82]`) ukończyło się czysto w **`35 min 32 s`** (`~2,5 min` treningu na 3 seedy naraz, `0,64–0,72 GB` VRAM, `0` błędów).

### 4.1. Wyniki pilota vs kontrolny benchmark `1×` na tych samych plikach `Z_sig`

| Wariant | Dopuszczalne seedy (wszystkie 3 foldy) | ES z `≥ 1` zamknięciem (na `9` par fold×seed) | Walidacja |
| --- | :---: | :---: | --- |
| `ent0.005` (`entropy_coef = 0,005`) | **0 / 3** | **0 / 9** (`8/9` w pełni FLAT od 1M; F1 `s82` przy 1M otworzył 1 pozycję ~10× na `-497 $` bez zamknięcia, od 2M FLAT) | brak |
| `ent0.02` (`entropy_coef = 0,02`) | **0 / 3** | **0 / 9** (`8/9` w pełni FLAT; F1 `s82` przy 1M `-501 $` bez zamknięcia, od 2M FLAT) | brak |
| `ent0.05` (`entropy_coef = 0,05`) | **0 / 3** | **1 / 9** (tylko F1 `s80`: przy 5M `1` zamknięcie SL `+1 127 $` / `DD 42,9%`, przy 6M `4` zamknięcia `-102 $` / `91 $` prowizji; F2 i F3 `0/6` całkowicie FLAT) | F1 `s80` @ 5M: **0 transakcji, `0,0 $`** |
| **Kontrola: `1×` histereza `θ = 0,5` na tym samym `fold{1,2,3}_sig.npz` (`hlsim curve`)** | **3 / 3 foldy dodatnie** | F1 `11 cl`, F2 `8 cl (+215,5 $)`, F3 `21 cl (+16,2 $)` | **F1 `+173,9 $` (`SQN +0,835`), F2 `+75,1 $` (`SQN +0,836`), F3 `+12,1 $` (`SQN +0,359`) → średnio `+87,0 USDC/m`, `SQN +0,677`, maks. `DD 6,6%`** |

Kontrola na tych samych plikach `fold{1,2,3}_sig.npz` potwierdza w 100%, że w potoku sygnałów nie ma błędu (przy okazji poprawiono kosmetyczne etykiety kolumn w `col_names` na faktyczną kolejność klas z `meta5_pnl.py`: `0=FLAT, 1=LONG, 2=SHORT`, co nie miało żadnego wpływu na tensory wejściowe PPO).

### 4.2. Zmierzone przyczyny ucieczki PPO w FLAT (wszystkie potwierdzone pomiarem)

1. **Pułapka eksploracji w pozycji + zapadka dźwigni Hyperliquid (przyczyna główna — `336×` większa od ruchu ceny):**
   - Pomiar losowego startu PPO (1 godz., `1024` konta = `61 440` minut-kont):
     - Średnia wylosowana dźwignia wynosi **`24,1×`** (mediana `25×`, wyżej niż średnia jednorodna `20,5×`), ponieważ `update_leverage` w `hlsim` blokuje obniżenie dźwigni przy braku wolnego depozytu (`LEVERAGE_MARGIN`) — losowa polityka stopniowo „zazębia” dźwignię w górę ku `40×`.
     - Mediana losowego SL to **`107 bps`** (`25%` SL jest `< 19 bps`).
     - Podczas trzymania pozycji `~75%` losowych akcji (`CLOSE / BUY / SELL`) wykonuje co minutę obrót taker z dźwignią `~24×`, spalając **`167 410 $` samych prowizji w JEDNĄ godzinę** (vs `−498 $` ruchu ceny i `−6 350 $` poślizgu!).
     - Średnia nagroda minuty w pozycji to **`−0,003133`/min** (`≈ −17%/godz.`), podczas gdy `FLAT → NOOP` daje dokładnie **`0,000000`**.
   - Nawet przy darmowym otwarciu z płaskiej pozycji (`log_growth_open_free_no_funding`) wartość stanu `V(w pozycji)` jest głęboko ujemna przez późniejsze losowe mielenie zleceń i wysoką dźwignię. W ciągu ~15–30 aktualizacji PPO wypycha `P(NOOP | FLAT) → ~1,0`, odcinając sobie dopływ doświadczeń w pozycji (stan pochłaniający).
2. **Niedopasowanie horyzontu (`60 min` epizod vs `694 min ≈ 11,6 h` horyzont `t105`):**
   - Epizod treningowy (`EP = 60` w `ppo_train.py` / `episode_len_ms = 3 600 000`) ucina i resetuje rachunek co godzinę, podczas gdy `LRU+Conv` z `t105` zarabia na wielogodzinnym trzymaniu (`~21–27` transakcji/mies. = ~1 dzień/transakcję; bez histerezy przy `θ = 0,0` ten sam sygnał traci `−346,9 $/m` na prowizjach).
3. **Błąd znaku entropii `Beta` i dominacja 40-klasowej dźwigni w `HybridActionDist.entropy()` (`src/trilevel_v1/rl/cont_action.py:107-111`):**
   - Ponieważ `a, b = 1 + softplus(raw) > 1`, różniczkowa entropia `Beta(a, b)` jest **zawsze ściśle ujemna** (`−0,077` na starcie, do `−0,56` po zawężeniu). Mnożenie jej przez `P(BUY) + P(SELL)` (oraz `P(SL_SET)`, `P(TP_SET)`) sprawia, że bonus entropii PPO **bezpośrednio karze otwieranie pozycji i ustawianie SL/TP względem `NOOP`/`KEEP`**.
   - Ponadto maksymalna entropia 40-klasowej dźwigni (`ln 40 = 3,69` nat) jest `3,4×` większa od entropii rodzaju zlecenia (`ln 3 = 1,10` nat), więc wysoki wspólny `entropy_coef = 0,05` zamiast podtrzymywać handel utrzymuje jednostajnie losową dźwignię `~20–24×`.

### 4.3. Proponowane kierunki naprawy (do decyzji użytkownika — bez zmian dźwigni `1–40×` ani typów zleceń)

- **Opcja 1 (czyste PPO po naprawie 3 przyczyn):** bezpieczna inicjalizacja biasów głowy aktora (startowa dźwignia w pobliżu `1–3×`, wysoki startowy `NOOP` w pozycji i `SL/TP KEEP`, z pełnym dostępem do `1–40×` i `SL/TP`), naprawa `HybridActionDist.entropy()` (odcięcie gradientu po `P(order)` od ujemnej entropii `Beta` + normalizacja skal entropii między głowami) oraz wydłużenie epizodu treningowego do `12–24 h` (`720–1440` min).
- **Opcja 2 (krótki warm-start `1×` + pełne PPO po naprawach):** ~10-sekundowe wstępne dopasowanie głowy aktora (Behavior Cloning wyłącznie na treningu folda, zero przecieku ES/Val) do reguły `1×` `LRU+Conv` (`θ = 0,5`, bez SL/TP), tak aby PPO od kroku 0 startowało z dodatniej polityki (`V(w pozycji) > 0`, `SQN ≈ +0,68`) i uczyło się dynamicznej dźwigni `1–40×`, rozmiaru oraz SL/TP.
- **Opcja 3 (szybki test porównawczy Opcja 1 vs Opcja 2):** przy obecnej szybkości `~2,5 min` na 3 seedy oba podejścia można porównać ramię w ramię po zatwierdzeniu zakresu przez użytkownika.

## 5. Pilot v2 czystego PPO (`ppo_stage3_t105_lruconv_pilot_v2`, 2026-12-27) — 14-dniowe epizody, naprawiona entropia i bezpieczny start

Zgodnie z decyzją użytkownika (odrzucono warm-start / imitację; wybrano czyste PPO z 14-dniowymi ciągłymi epizodami, naprawioną entropią `normalized_detached` i bezpiecznymi biasami startowymi w kroku 0 — bez zmiany dźwigni `1–40×`, SL/TP ani reguł Hyperliquid), wdrożono zmiany (`8676416`, `55/55` testów) i wykonano pełny 3-foldowy pilot ([configs/ppo_stage3_t105_lruconv_pilot_v2.json](../configs/ppo_stage3_t105_lruconv_pilot_v2.json), [pilot_results.json](../data/results/trilevel/ppo_stage3_t105_lruconv_pilot_v2/pilot_results.json)):
- **Scalone ciągłe rynki na fold (`load_fold_continuous_markets`):** 65–74 fragmentów scalanych w pamięci w 2 ciągłe grupy na fold (`13,63 d` przed zmianą prowizji 2025-05-05 + `439–500 d` po zmianie) w `5–6 s` (`~6,6 GB` RAM), `0` pominiętych dni, `0` sztucznych resetów co 60 min; `B = 256`, `H = 240` (`4 h` rollout, `16,3` dnia/konto na `6,02M` decyzji).
- **Krok 0 przed treningiem:** prowizje spadły **`38,5×`** (`$167 410 → $4 353`), średnia dźwignia **`2,34×`** (zamiast `24,1×`), `pos% = 65%`, `0` likwidacji.
- **Czas całości (`9/9` zadań / `162,6 mln` decyzji):** **`48 min 59 s`** (`226–295 s` trening + `52–56 s` ewaluacja na zadanie, **`0,62–0,67 GB` VRAM**, `0` błędów, `0` likwidacji we wszystkich 27 przebiegach).

### 5.1. Wyniki pilota v2 (`ent 0,005 / 0,015 / 0,04` × 3 foldy × 3 seedy `80, 81, 82`)

| Wariant | Fold 1 (trening @ 6M: `pos%`, `lev`, `rew`) | Fold 2 (trening @ 6M) | Fold 3 (trening @ 6M) | Ewaluacja ES (`argmax`) |
| --- | --- | --- | --- | --- |
| **`ent0.005`** | `pos%=[0.1, 90.2, 46.2]`, `lev=[2.1, 2.6, 3.1]`, `fees=[1, 15, 10]$`, **`rew=[0, +5.0e-6, +1.4e-6]`** | `pos%=[0.4, 0.0, 0.0]`, `lev=[3.1, 2.7, 4.0]`, `fees=[1, 3, 1]$` | **`pos%=[72.6, 54.6, 9.4]`** (odbiło w górę między 4M a 6M!), `lev=[1.9, 2.2, 2.9]`, `fees=[22, 22, 17]$` | Tylko F1 `s80` @ 5M (`1 cl`, `-14,9 $` → Val `0` tr.); **wszystkie 5 aktywnych na treningu seedów (`9%–90%` w pozycji) miało `0` transakcji pod `argmax`!** |
| `ent0.015` | `pos%=[0.0, 0.0, 0.0]`, `lev=[4.9, 3.4, 2.9]` | `pos%=[0.3, 0.4, 0.0]`, `lev=[5.3, 4.2, 4.9]` | `pos%=[0.0, 0.0, 0.4]`, `lev=[4.0, 4.7, 3.7]` | `0 / 9` (uciekły do 3M) |
| `ent0.04` | `pos%=[0.0, 0.0, 0.1]`, `lev=[9.3, 8.8, 6.6]` | `pos%=[0.1, 0.0, 0.0]`, `lev=[12.2, 7.6, 6.0]` | `pos%=[0.0, 0.0, 0.0]`, `lev=[7.3, 10.7, 13.0]` | `0 / 9` (wysoka entropia wyciągnęła dźwignię do `7–13×` i zgasiła handel) |

### 5.2. Główne wnioski z pilota v2

1. **Przełom na treningu przy niskiej entropii (`ent0.005`):** na Foldzie 1 (`s81 90,2%`, `s82 46,2%`, dodatnia nagroda `+5,0e-6` i `+1,4e-6/min`) i Foldzie 3 (`s80 72,6%`, `s81 54,6%`, `s82 9,4%`, silny wzrost aktywności 4M→6M) czyste PPO **utrzymało aktywny handel na niskiej dźwigni (`1,9–3,1×`) przy śladowych prowizjach (`10–22 $`) i `0` likwidacji**.
2. **Wyższa entropia (`0,015` i `0,04`) jest szkodliwa:** gdy pozycja spada do `0%`, zmiana dźwigni nic nie kosztuje, więc bonus entropii swobodnie ciągnie dźwignię z `2×` w stronę `13–20×`, co zabija próby otwarcia.
3. **Paradoks `pos% = 55–90%` na treningu vs `0` transakcji na ES (`argmax`):** do bezpośredniej weryfikacji po zapisaniu wag checkpointu (`~150 KB`), czy sieć faktycznie reaguje na sygnał `LRU+Conv` z szansą otwarcia `< 50%` (którą ucina sztywny `argmax`), czy wchodzi zbyt rzadko / słabo warunkowana sygnałem (tylko `98` aktualizacji PPO w `6M` decyzji, przy stosunku sygnał/szum `1:220` na minutę i `128` wymiarach `z_best` rozcieńczających `12` wyjść prawdopodobieństw).
