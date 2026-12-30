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

## 6. Test diagnostyczny Fold 1 v3 z zapisem wag (`ppo_stage3_t105_lruconv_diag_f1_v3`, 2026-12-27)

Konfiguracja ([configs/ppo_stage3_t105_lruconv_diag_f1_v3.json](../configs/ppo_stage3_t105_lruconv_diag_f1_v3.json), commit `5075a16`, `12,04 mln` decyzji/seed, `B = 256`, `H = 120`, `mb = 2048` → `392` aktualizacji PPO, `entropy_mode = "normalized_active_lev"`, liniowe wygaszanie `0,005 → 0,0`, zapis wag co `2M`, czas całości `25m 56s`, `0,52–0,54 GB` VRAM):

### 6.1. Wyniki replayu ES / Walidacji oraz inspekcji zapisanych wag

| Wariant | ES (`argmax`) | Walidacja Fold 1 (`2026-08`) | Inspekcja zapisanych wag (`P(BUY)`, `P(SELL)` vs `LRU+Conv`) |
| --- | --- | --- | --- |
| `sig12_anneal` (`12` wyjść zespołu) | `0 / 3` (`s81` był `46–99,6%` w pozycji na treningu, `lev 1,7–2,5×`, `fees 0–10 $`, `rew +8e-6..+13e-6`) | brak | **Przełom diagnostyczny (`s81` @ 6M–8M):** **`corr(P(BUY), p_long) = +0,97 .. +0,98`**, ale **`max P(BUY) = 0,052 .. 0,089`** (`< 50%` → sztywny `argmax` daje `0` transakcji!), `IN-LONG maxCLOSE = 0,000` |
| `sig140_anneal` (`140` cech z `z_best`) | **`2 / 3` aktywne na ES:** `s81` @ 8M `+42,1 $` (`SQN +0,64`), @ 10M `+41,8 $` (`SL`); `s82` @ 12M `2 cl`, `+7,6 $` (`SQN +2,79`) | **`s82` @ 12M: `6` zamknięć agenta (`0` liq, opłaty `2,7 $`, `DD 8%`), `−47,1 $` (`SQN −0,80`)**; `s81` @ 8M `−106,7 $` (`0` cl) | Przeuczenie do bessy treningowej Foldu 1 (`BTC 87,2k → 63,9k`, `−26,7%`): `s81/s82` nauczyły się niemal wyłącznie `SELL` (`max P(SELL) = 1,00 / 0,85`, `corr(SELL, p_short) = −0,71 / −0,13`), co na wzrostowym sierpniu (`+23,6%`) przyniosło stratę |

### 6.2. Zmierzone sedno problemu — horyzont sygnału `t105` vs pamięć GAE przy kroku 1-minutowym

Pomiar przyszłych stóp zwrotu BTC na przedziale treningowym Foldu 1 (`43 200..694 871`) wobec zapisanych prawdopodobieństw `LRU+Conv` (`p_long > 0,75` vs `p_short > 0,75`):
- **Horyzont `1 h` (`60` min):** `bull = +0,8 bp`, `bear = −1,7 bp` (`corr = +0,017`) — wielokrotnie poniżej kosztu transakcji (`~10 bp`).
- **Horyzont `4 h` (`240` min):** `bull = +2,7 bp`, `bear = −4,7 bp` (`corr = +0,033`) — nadal poniżej kosztu `10 bp`.
- **Horyzont `12 h` (`720` min):** `bull = +9,3 bp`, `bear = −6,0 bp` (`corr = +0,057`) — dopiero próg rentowności.
- **Horyzont `24 h` (`1440` min):** **`bull = +16,7 bp`, `bear = −20,1 bp`** (rozpiętość **`+36,8 bp`**, `corr = +0,079`) — wyraźny zysk netto po kosztach.

Tymczasem obecne GAE (`γ = 0,999`, `λ = 0,95`) przy kroku **1-minutowym** ma efektywną pamięć **`1 / (1 − 0,949) = 19,6 minuty`** (połowa wagi po **`13,3` minutach**; waga po `24 h` wynosi `0,949^1440 = 10^-33`). Z kolei `normalized_active_lev` zadziałało wzorowo — we wszystkich 6 przebiegach dźwignia pozostała w ryzach (`1,0–3,0×`, `0` likwidacji).

Uzupełnienie diagnostyki na ścisłych danych walidacyjnych (`VAL1+VAL2+VAL3`, 92 dni, bez danych treningowych): pomiar średniego zwrotu BTC **bezpośrednio po zmianie kierunku sygnału `LRU+Conv`** potwierdził silną przewagę czasową już w pierwszych minutach po przełączeniu (`+5,5 bp / 59,7%` w `5 min`, `+11,3 bp / 59,7%` w `30 min`, `+15,8 bp / 62,5%` w `60 min`, **`+21,5 bp / 68,1%` w `120 min`**), podczas gdy w „starym” wielogodzinnym sygnale przewaga spada do `+0,8 bp`. Dlatego aktor i krytyk muszą widzieć **okno czasowe** nad zamrożonymi wyjściami enkodera (zamiast pojedynczej minuty `L = 1`), aby odróżnić świeże przełączenie sygnału od starego stanu — przy zachowaniu **1-minutowego kroku decyzji**.

## 7. Wspólne study Etapu 3 (`ppo_stage3_study_v1`, 2026-12-28) — architektura + okno + hiperparametry PPO

Zgodnie z decyzjami użytkownika (2026-12-27/28) wdrożono pełny, wznawialny silnik wspólnego study PPO (`src/trilevel_v1/nets2/ppo_space.py`, `src/trilevel_v1/nets2/ppo_study.py`, `FlatWindowPolicyNet` w `model.py`, konfiguracja szablonu `configs/ppo_stage3_study_v1.json`, `61/61` testów):

1. **Jedno wspólne study (Optuna TPE wielowymiarowe grupowe, 64 próby):**
   - Wspólne przeszukiwanie wejścia enkodera (`12` wyjść zespołu vs pełne `140` cech `z_best + wyjścia`), **niezależnej** architektury i okna dla aktora oraz **niezależnej** architektury i okna dla krytyka, a także pełnych hiperparametrów PPO (liczba kont `128/256/512`, długość zbierania `60–480 min`, paczka `1024–4096`, epoki `2–6`, horyzont oceny `γ ∈ 0,99–0,9998`, `λ ∈ 0,85–0,997`, krok uczenia aktora i krytyka, entropia `normalized_active_lev` z wygaszaniem do `0` lub stała/wyłączona, strata krytyka `smooth_l1/l2`, `adam/adamw`, opcjonalny spokojny start kroku 0).
2. **5 rodzin architektur (wszystkie zweryfikowane na RTX 4060):**
   - `MLP` (spłaszczone okno `1–32` min dla `12` wyjść lub `1–16` min dla `140` cech, `1–2` warstwy),
   - `GRU` (1–2 bloki cuDNN, okno `4–128` min),
   - `ConvNeXt-1D` (1–2 przyczynowe bloki splotowe z rozszerzeniem + SwiGLU, okno `4–128` min),
   - `LRU` (1–2 bloki liniowej rekurencji równoległej, okno `4–128` min),
   - `Attention` (1–2 przyczynowe bloki Transformera z RoPE, okno `4–128` min).
   - Dla długich okien (`32 / 64 / 128` min) bezstratne grupowanie minut (`patch = 2 / 4 / 8`) utrzymuje `T ≤ 16` kroków sekwencji, dając **`2×` szybszy trening i `3×` niższy VRAM** bez utraty rozdzielczości 1-minutowej.
3. **Cel, dopuszczalność i drabinka `3 → 6` ziaren z odcinaniem na Foldzie 1:**
   - Cel: średni logarytmiczny wzrost kapitału (`log(kapitał_końcowy / 1000)`) na walidacji 3 foldów (VIII / IX / X 2026; holdout XI 2026 zamknięty); dodatkowo raportowane `PnL USD`, `SQN`, `maks. obsunięcie`, `liczba zamknięć`, `opłaty`, `funding`, `czas w pozycji`, `likwidacje`.
   - Wybór checkpointu na ES: najwyższy zysk netto wśród checkpointów z `≥ 1` zamknięciem (remis → wcześniejszy). Para `(ziarno, fold)` bez zamknięć na walidacji dostaje karę `−1,0`.
   - **Szczebel 1 (`3` świeże ziarna `[90, 91, 92]`):** uruchamia najpierw Fold 1; jeśli liczba dopuszczalnych ziaren na Foldzie 1 jest mniejsza od progu `fold1_min_admissible_seeds`, próba jest odcinana (`PRUNED_FOLD1`) i pomija Foldy 2–3 (oszczędność `67%` czasu na martwych konfiguracjach).
   - **Szczebel 2 (`6` świeżych ziaren `[90..95]` w dwóch partiach po `3` ziarna, wyższy budżet decyzji + checkpointy pośrednie):** najlepsza czołówka Szczebla 1 awansuje samokalibrująco (`eta = 4`, `max_promotions = 8`).
   - Zapisywane są wyłącznie wybrane na ES wagi checkpointów (`ckpts/<próba>/`), a pełny stan zapisuje się atomowo w `trials.json`.
4. **Zmierzona wydajność na RTX 4060 (`scripts/bench_ppo_stage3_families.py`, szczegóły w [PERFORMANCE.md](PERFORMANCE.md)):**
   - Wszystkie 5 rodzin (6 baz startowych): **`52–111 s / 1M decyzji`** (3 seedy naraz), **`0,60–1,48 GB` VRAM**, replay `12` checkpointów na ES **`50–56 s`**.
   - Najcięższe testy stresowe (`okno 128`, `140` cech, `2` bloki `d = 192`): **`0` OOM, `0` NaN, szczyt VRAM `≤ 1,96 GB`**.
   - **Zatwierdzone parametry uruchomienia (2026-12-28 03:46, [configs/ppo_stage3_study_v1.json](../configs/ppo_stage3_study_v1.json)):** Opcja C (`Szczebel 1`: `3 072 000` decyzji/ziarno co `1 024 000`; `Szczebel 2`: `10 240 000` co `2 048 000`), `n_startup = 16` (`6` baz + `10` losowych → TPE), `fold1_min_admissible_seeds = 2` z `3`, start pierwszą transzą **`--total 24`** (z `64`) do kontroli poprawności przed wznowieniem.

### 7.1. Wyniki pierwszej transzy (`24/24` + Szczebel 2 dla `p019`, `5 h 23 min`, 2026-12-28)

Wszystkie `24` próby Szczebla 1 i awans `p019` na Szczebel 2 ukończyły się czysto (`0` OOM, `0` NaN, szczyt VRAM `0,60–5,58 GB`, [trials.json](../data/results/trilevel/ppo_stage3_study_v1/trials.json)):
- **Rozkład wyników Szczebla 1:** `21/24` odpadło na Foldzie 1 (`< 2/3` dopuszczalnych ziaren), **`3/24`** (wszystkie znalezione przez TPE: `p019` `Conv+MLP`, `p021` `LRU+MLP`, `p020` `GRU+GRU`) przeszły pełne 3 foldy:
  - **`p019` (Szczebel 1):** `5/9` dopuszczalnych (`0` liq), śr. **`+7,08 USDC/m`** (ziarno `92`: `+33,4 $/m` na wszystkich 3 foldach), wynik z karą `−0,4416` → awans na **Szczebel 2 (`6` ziaren × `10,24M`)**.
  - **`p021` (Szczebel 1):** `4/9` dopuszczalnych (`0` liq), śr. **`+181,66 USDC/m`** (F1 s90 `+969,7 $`), wynik `−0,5087`.
  - **`p020` (Szczebel 1):** `5/9` dopuszczalnych (`0` liq), śr. **`−343,22 USDC/m`** (`1009` zamkn., przepalone prowizje), wynik `−0,7517`.
- **Weryfikacja Szczebla 2 (`p019`, `6` ziaren × `10,24 mln` decyzji):** **`4/18` par dopuszczalnych (`0/6` ziaren na wszystkich 3 foldach)**, śr. **`−4,35 USDC/m`**, `SQN −15,45`, wynik **`−0,7787`**. Na wszystkich przebiegach czas w pozycji podczas treningu spadał monotonicznie z `59–69%` przy `2M` do `0,2–18,5%` przy `10,24M`.
- **Kluczowa diagnoza merytoryczna z transzy `24/24`:**
  1. Wszystkie 3 próby, które przeszły `argmax` w Szczeblu 1 (`p019`, `p020`, `p021`), miały **surowy start + długi `rollout = 480 min`** (tylko `25` aktualizacji PPO w `3,07M` decyzji) i na treningu notowały głębokie straty (`rew = −730e-6` do `−1895e-6/min`, prowizje `5–25 tys. $`, dźwignia `18–22×`). Przeszły sito `3,07M` wyłącznie dlatego, że nie zdążyły jeszcze zamilknąć — co Szczebel 2 (`10,24M`) jednoznacznie ujawnił.
  2. Z kolei wszystkie `13/13` prób ze **spokojnym startem** odpadło na Foldzie 1 (`0/3` pod `argmax`), mimo że część z nich utrzymywała zdrowy, niskodźwigniowy i dodatni handel na treningu (np. `p015` `Conv W=128`: `pos% = 91,7%`, `lev = 3,32×`, `fees = 34 $`, `rew = +7,1e-6/min`). Przyczyna: w losowym treningu 1-minutowym szansa `P(BUY) ≈ 5–10%` na minutę wystarcza, aby w kilkanaście minut otworzyć pozycję i trzymać ją wiele godzin, więc PPO nie ma bodźca, aby podnieść `P(BUY)` ponad próg `50%` wymagany przez deterministyczny `argmax` w ewaluacji. Study wstrzymane po pierwszej transzy `24/24` — dalszy kierunek u użytkownika.

## 8. Test progu `θ` oraz pilot Opcji A (`target_side`, 2026-12-28)

1. **Test wsadowy progu `θ` (`0,5%–50%`) + losowego `sample` na zapisanych wagach pilota v3 (`diag_f1_v3`):**
   - `sig12_anneal`: wspólny próg `θ` nie zamknął żadnej pozycji (`s81` trzymało pozycję `20 160` min bez zamknięcia, bo `P(BUY) ≈ 8%`, a `P(CLOSE) < 0,5%`), natomiast losowe granie tą samą polityką `s81` na walidacji Foldu 1 dało **`+107,1 $`, `8` zamkn., `SQN +1,19`, `DD 7,2%`, `0` liq**.
   - `sig140_anneal`: próg `θ` odblokował `3/3` ziarna; `s82` przy wybranym na ES `θ = 2%` skoczyło na walidacji z `−47,1 $` (`SQN −0,80`) na **`+61,2 $`, `63` zamkn., `SQN +0,72`, `DD 4,2%`, `0` liq**.
2. **Wdrożenie Opcji A (`action_style = "target_side"`: `0=FLAT, 1=LONG, 2=SHORT`, commit `3f08888`, `65/65` testów) i pilot kontrolny Foldu 1 ([ppo_stage3_t105_target_side_pilot_v1.json](../configs/ppo_stage3_t105_target_side_pilot_v1.json), `24m 38s`, `0,52–0,80 GB` VRAM):**
   - W treningu wszystkie 3 warianty (`MLP W=1`, `MLP W=16`, `Conv W=32`) utrzymywały spokojny handel (`lev 1,1–2,4×`, `fees 0–19 $`, `0` liq), a inspekcja wag wykazała bardzo silną korelację surowych logitów z `LRU+Conv` (**`+0,82` do `+0,98`**, dla `MLP W=16` i `Conv W=32` w obie strony `LONG` i `SHORT`!).
   - Mimo to przy startowym `stay_bonus ≈ 3,6` tylko `tgt_mlp_w16 s90` miało `1` zamknięcie na ES (`0` na Val). Po zdjęciu `stay_bonus` (`1,0` / `0,0`) na tych samych zapisanych wagach: **`tgt_mlp_w16 s90`** dało na walidacji Foldu 1 **`+9,2 $ / +7,2 $` (`SQN +0,80`, `2–5` zamkn., `DD 0,3%`, `0` liq)**, a **`tgt_conv_w32 s92`** **`+2,3 $` (`SQN +0,93`, `DD 0,1%`, `0` liq)**.
   - **Fundamentalne odkrycie z inspekcji wektora rachunku (`account`):** nawet w `target_side` głowa kierunku, widząc `account` (`free_rel = 1` gdy płasko vs `pos > 0` w pozycji), nadal potrafi stosować „skrót stochastyczny” (`P(LONG | FLAT) = 2–28%` jako losowy filtr szumu krótkich skoków, `P(LONG | LONG) = 99,95%`). Rozdzielenie głów aktora — **głowa kierunku widzi wyłącznie okno sygnałów rynkowych `Z[t-W+1..t]` bez `account` i bez `stay_bonus`**, podczas gdy **dźwignia `1–40×`, rozmiar, SL/TP i krytyk widzą pełne `Z + account`** — matematycznie zamyka ten skrót i zmusza politykę do pełnej zgodności z deterministycznym `argmax`.
3. **Usunięcie `stay_bonus` + pilot kontrolny v2 z rozdzielonymi głowami ([ppo_stage3_t105_target_side_pilot_v2.json](../configs/ppo_stage3_t105_target_side_pilot_v2.json), commit `4bd3552`, `20m 21s`, `0,57–0,80 GB` VRAM, czysty `argmax`):**
   - **Pełne przełamanie blokady `argmax` (`6/6` ziaren dopuszczalnych, `0` likwidacji!):**
     - **`split_mlp_w16_sig12`:** **`3/3` dopuszczalne** (`61 / 24 / 17` zamknięć na walidacji Foldu 1, pewność kierunku **`99,0–99,6%`**); **ziarno `92` @ `6M`: `17` zamknięć, `SQN +1,717`, `DD 0,012%`, `+0,17 $` netto** (`s90`: `−0,90 $`, `s91`: `−0,19 $`).
     - **`split_conv_w32_sig12`:** **`3/3` dopuszczalne** (`65 / 107 / 109` zamknięć, `−1,29 / −1,31 / −1,25 $`, `DD 0,13–0,16%`, `0` liq).
   - **Znalezisko diagnostyczne — minimalny rozmiar pozycji (`size_frac → 0,01` = `$10`):** w pierwszych aktualizacjach (zanim kierunek przestał migotać) PPO zbiło rozmiar do dolnej granicy `size_frac_min = 0,01` (`1%` kapitału) i `lev = 1×`, stąd mikroskopijne kwoty `±0,2–1,3 $` mimo świetnej jakości kierunku (`SQN +1,717` na `s92` przy `s91/s92` zaczynających podnosić `max size_frac` do `0,19–0,55` pod koniec `6M`).
4. **Pilot kontrolny v3 — test podniesienia minimalnego rozmiaru `size_frac_min = 0,10` (`10%` = `100 USDC`, [ppo_stage3_t105_target_side_pilot_v3.json](../configs/ppo_stage3_t105_target_side_pilot_v3.json), commit `c6d57c8`, `18m 18s`, `0,59–0,78 GB` VRAM, czysty `argmax`):**
   - **Wyniki (Fold 1, sierpień 2026 — dla kontekstu BTC wzrósł w Val1 o `+24,89%`, a w ES1 spadł o `−2,02%`):**
     - **`split_mlp_w16_sig12`:** spadek z `3/3` (`17–61` zamkn.) na **`2/3` dopuszczalne** (`7 / 5 / 0` zamkn., `−0,64 / −0,95 / 0,00 $`, `SQN −1,59 / −1,05 / None`, `0` liq); wszystkie 3 ziarna zapadły się w **`99,9–100,0% FLAT`** (`pos%` spadło do `0,0–3,9%`), a `frac_med` i tak wbiło się w nową podłogę `10,0–10,1%`.
     - **`split_conv_w32_sig12`:** spadek z `3/3` (`65–109` zamkn.) na **`2/3` dopuszczalne** (`0` liq), przy czym wszystkie 3 ziarna zamknęły się w **jednym stałym kierunku**: `s90` → `99,9% FLAT` (`10` zamkn., `−1,33 $`, `SQN −2,41`), `s91` → `100,0% SHORT` (`0` zamkn. na ES → niedopuszczalne), `s92` → przy wybranym `1M` było **`99,6% LONG`** (`44 538 / 44 640` min w pozycji, śr. nominał `245,5 $`, `28` krótkich zamknięć, `+47,00 $`, `SQN +1,23`, `DD 1,44%` — praktycznie pasywny LONG na hossie `+24,89%`, który od `3M` do `6M` zapadł się w `100% LONG` z `0` zamknięć).
   - **Wniosek z bezpośredniego porównania v2 (`1%`) vs v3 (`10%`):** w trybie `target_side` z symetrycznym startem `33/33/33%` podniesienie podłogi `size_frac_min` do `10%` `10×` wzmacnia początkowy szok prowizji za migotanie kierunku — zamiast uczyć się selektywnego kierunku (jak w v2: `6/6` aktywnych, `81–99% FLAT` + `1–19%` selektywnych wejść, `frac_max` rosnące do `25–90%`), PPO ucieka najkrótszą drogą do **jednej stałej strony (`100% FLAT`, `100% LONG` albo `100% SHORT`)**, bo trzymanie stałej strony daje `0 $` prowizji. Dolna granica `size_frac_min = 0,01` (`1%`) działała w v2 jak naturalny bufor w trakcie nauki kierunku i chroniła przed zapadnięciem polityki.
5. **Pilot kontrolny v4 — powrót do jednej wspólnej głowy `target_side` (`rynek + account`, zero `stay_bonus`, `size_frac_min = 0,01`, [ppo_stage3_t105_target_side_pilot_v4.json](../configs/ppo_stage3_t105_target_side_pilot_v4.json), commit `04ed42e`, `14m 06s`, `0,55–0,80 GB` VRAM, czysty `argmax`):**
   - **Wynik jednoznacznie obnażył defekt funkcji nagrody `log_growth_open_free_no_funding`: `0/6` dopuszczalnych (`0` zamknięć na ES we wszystkich 6 ziarnach!), `0` likwidacji.**
   - **`uni_mlp_w16_sig12`:** `s90` i `s92` zgasły w `100% FLAT`, natomiast `s91` otworzyło **1 pozycję** pod `argmax` i trzymało ją **`16 943–20 160` minut z `0` zamknięć** (`when_FLAT: 72% FLAT / 28% SHORT`, po wejściu `when_SHORT: 91,7% SHORT`).
   - **`uni_conv_w32_sig12`:** **wszystkie `3/3` ziarna** otworzyły pod `argmax` dokładnie **1 pozycję** i **ani razu jej nie zamknęły** (`s90`: `12 128–16 954` min, `when_FLAT: 91% FLAT / 7% LONG` → `when_LONG: 91,6% LONG`; `s91`: `20 160` min `SHORT`, `99,5%` hold; `s92`: `20 160` min `LONG`, `99,8%` hold).
   - **Rozstrzygająca diagnoza:** kiedy jedna wspólna głowa widzi `account`, natychmiast odkrywa dokładną lukę w `log_growth_open_free_no_funding`: otwarcie z `FLAT` kosztuje w nagrodzie **`0,00`**, trzymanie do końca 14-dniowego epizodu kosztuje **`0,00`**, a **zamknięcie zawsze karze nagrodę `−4,5 bp` + poślizg**. Zatem optymalnym „obejściem” tej funkcji nagrody jest otworzyć 1 pozycję i nigdy jej nie zamykać (`closes = 0`). To ten sam mechanizm, który wcześniej blokował zamykanie w `impulse` (`P(CLOSE) < 0,5%` w `diag_f1_v3`).
6. **Pilot kontrolny v5 — porównanie A vs B czystych nagród (`log_growth_mtc_no_funding` vs `log_growth_no_funding`) na jednej wspólnej głowie `target_side` ([ppo_stage3_t105_target_side_pilot_v5.json](../configs/ppo_stage3_t105_target_side_pilot_v5.json), commit `3a2414d`, `43m 20s`, `0,54–0,77 GB` VRAM, czysty `argmax`, uruchomiony PRZED poprawką `reward_scale = 100` z `965da32`):**
   - **Wyniki (Fold 1, `B=128 × H=240`, `γ=0,9997, λ=0,99`, `size_frac_min=0,01`, `0` likwidacji):**
     - **Wariant B (`mtc` — `log_growth_mtc_no_funding`):** `mtc_mlp` `0/3` dop.; **`mtc_conv` `1/3` dop. (`s91 @ 6M`: `7` zamkn., `+1,84 $`, `SQN +1,327`, `DD 0,07%`, `0` liq)**; `s92` miało `1` zamkn. na ES (`0` na Val, `+2,42 $`).
     - **Wariant A (`sym` — `log_growth_no_funding`):** `sym_mlp` `0/3` dop.; **`sym_conv` `1/3` dop. (`s92 @ 5M`: `2` zamkn., `+0,12 $`, `SQN +2,903`, `DD 0,01%`, tylko `447` min w pozycji, `0` liq)**.
   - **Kluczowe znalezisko diagnostyczne (pułapka dwustabilna `akcja = obecny_stan`):**
     - Usunięcie `open_free` po raz pierwszy pozwoliło **jednej wspólnej głowie** zamknąć zyskowne transakcje pod czystym `argmax` (`mtc_conv s91: +1,84 $, SQN +1,33`; `sym_conv s92: +0,12 $, SQN +2,90`, wobec `0/6` w pilocie v4).
     - Jednak `10/12` ziaren nadal wpadło w **pułapkę dwustabilną** widoczną w prawdopodobieństwach warunkowych (np. `mtc_mlp s92`: `FLAT→99,7% FLAT`, `LONG→99,8% LONG`; `sym_mlp s90`: `FLAT→99,1% FLAT`, `LONG→99,8% LONG`), ponieważ przy `reward_scale = 1,0` strata krytyka `smooth_l1(beta=1,0)` wynosiła `~1e-8` (krytyk był prawie ślepy na `2–6 h` zysk sygnału), więc funkcja tożsamościowa „nie zmieniaj stanu = `0 $` prowizji” pozostawała najłatwiejszym lokalnym minimum dla wspólnej głowy widzącej `account`.
7. **Pilot kontrolny v6 (`mtc` + naprawiona skala krytyka `reward_scale = 100,0`, `eps = 1e-8`, `lr_anneal → 0,1×`, `ent = 0,015 → 0`, [ppo_stage3_t105_target_side_pilot_v6.json](../configs/ppo_stage3_t105_target_side_pilot_v6.json), commit `88310ad`, `19m 11s`, `0,54–0,77 GB` VRAM) + kluczowy pomiar horyzontu sygnału na TRAIN Foldu 1:**
   - **Krytyk się obudził, ale PPO nadal zamknęło się w `0/6` dopuszczalnych (`0` zamknięć na ES, `0` liq):** `explained_variance` wzrosło przy `1M` do **`0,45–0,81`**, a logity aktora (`mtc100_mlp s91/s92`) osiągnęły korelację **`+0,96..+0,97`** z `p_long − p_short` enkodera `LRU+Conv` — mimo to `6/6` ziaren znów zeszło do `0` zamknięć (`akcja = obecny_stan` albo `100% FLAT` / `100% LONG`).
   - **Bezpośredni pomiar przyczyny źródłowej na całym zakresie treningowym Foldu 1 (`651 672` min = `452,6` dni, `fee = 4,5 bp/stronę = 9 bp` RT):**
     - Zysk kierunkowy `LRU+Conv` (`p_long > 0,70` vs `p_short > 0,70`): po `1 h`: **`+0,6 / −1,4 bp`** (spread `+2,0 bp`), po **`4 h` (`H = 240`, cały nasz rollout!)**: **`+2,7 / −3,9 bp`** (spread `+6,6 bp` — wciąż **poniżej prowizji `9 bp`**!), po **`12 h`**: **`+8,8 / −8,3 bp`** (`+17,1 bp` — dopiero próg rentowności), po **`24 h`**: **`+15,8 / −22,6 bp`** (`+38,4 bp`), po **`48 h`**: **`+18,3 / −35,3 bp`** (**spread `+53,5 bp`**!).
     - Deterministyczna reguła `1×` z histerezą `switch > 0,80` zarabia na tym samym TRAIN Foldu 1 **`+103,1%` brutto / `+73,0%` NETTO (`+4,84%/miesiąc`!)** przy **`335` przełączeniach** → średni czas trwania transakcji to **`32,4 godziny` (`1 945` kroków 1-minutowych)**.
     - **Wniosek:** w GAE z `H = 240 min`, `γ = 0,9997`, `λ = 0,99` (pamięć `97 min`) waga zysku z 32. godziny wynosiła `(γλ)^1945 ≈ 2e-9` (zero!), a w oknie `4 h` na samych `12` wyjściach `LRU+Conv` każde otwarcie miało ujemny bilans (`+3 bp − 9 bp = −6 bp`).
8. **Audyt `z_best` (`140` cech vs `12` wyjść) + przełomowy pilot kontrolny v7 na pełnych `140` cechach (`all`, [ppo_stage3_t105_target_side_pilot_v7_140d.json](../configs/ppo_stage3_t105_target_side_pilot_v7_140d.json), commit `f3321de`, `38m 07s`, `1,27–1,61 GB` VRAM, czysty `argmax`):**
   - **Audyt `z_best` (`128` wymiarów z `LRU+Conv`):** `36` aktywnych osi PCA (95% wariancji); sonda liniowa OOS na Val1 wykazała `3,4×` silniejszy sygnał zwrotu `15 min` (`+0,011 → +0,037`), **`3,9–4,4×` silniejszy sygnał zmienności `15–60 min`** (`+0,091 → +0,357`, klucz do dźwigni i SL/TP) oraz `2×` silniejszy sygnał `4 h` na TRAIN (`+0,064 → +0,128`) niż samo `summary12`.
   - **Wyniki pilota v7 (`1` wspólna głowa `target_side`, `rynek + account`, zero `stay_bonus`, `size_frac_min = 0,01`, `mtc` + `reward_scale = 100`, `lr_anneal → 0,1×`, `ent = 0,04 → 0`, `B=128 × H=240`, `0` likwidacji):**
     - **`conv_w32_sig140` — PEŁNE PRZEŁAMANIE NA JEDNEJ WSPÓLNEJ GŁOWIE (`3/3` dopuszczalne, `18/18` aktywnych checkpointów ES!):**
       - krytyk `ev = 0,71–0,99` do samego `6M`, `pos%` treningu `33–74%` (zero ucieczki w `0%` lub `100%`), naturalna histereza z `account`, aktywny handel w obie strony (`LONG` i `SHORT`) oraz **pierwsze realne użycie SL i TP**;
       - Val1 (`argmax`): **`s90 @ 5M`**: `34` zamkn. (`1` TP), `−0,19 $`, `SQN −0,02`, `DD 0,04%`; **`s91 @ 6M`**: `103` zamkn., `−4,73 $`, `SQN −3,54`, `DD 0,51%`; **`s92 @ 2M`**: **`32` zamkn. (`2` SL, `1` TP), `+2,10 $`, `SQN +0,874`, `DD 0,28%`, śr. nominał `34,3 $` (`max 18%`), na ES `4M→6M` SQN rosło `+0,04 → +0,46 → +0,65`**.
     - **`gru_w32_sig140`:** `0/3` dopuszczalnych (`s90`: `99,4% FLAT`, `s91/s92`: `98–99% SHORT`, `0` zamkn. na ES) — silna różnica między architekturami potwierdzająca sens przeszukania wszystkich 5 rodzin w study.
   - **Gotowość do pełnego study `ppo_stage3_study_v2`** na nowej przestrzeni `nets2_ppo_space-2.0` (`target_side`, jedna wspólna głowa, `mtc` + `reward_scale = 100`) — decyzja o zakresie wejść (`tylko 140` vs `12 i 140`) oraz budżecie transzy 1 u użytkownika.

## 9. Przebudowa przestrzeni hiperparametrów pod `study_v2` (`nets2_ppo_space-2.0`, 2026-12-29)

Zatwierdzone zmiany względem `nets2_ppo_space-1.1` (z pełnym rejestrem wyciętych/zamrożonych parametrów do ewentualnego powrotu):

1. **Dłuższy horyzont GAE i gęstsze aktualizacje:**
   - `gamma`: `[0,9900; 0,9998]` → **`[0,9980; 0,9999]`** (`1 − γ ∈ [1e-4; 2e-3]` log, dyskonto `8,3 h – 7 dni`).
   - `gae_lambda`: `[0,850; 0,997]` → **`[0,950; 0,999]`** (`1 − λ ∈ [1e-3; 5e-2]` log, pamięć GAE `20 min – 16,7 h`).
   - `rollout_len`: `{60, 120, 240, 480}` → **`{120, 240, 480, 720}` min** (`2–12 h`); `num_envs`: `{128, 256, 512}` → **`{64, 128, 256}`**; bezpiecznik `num_envs × rollout_len ≤ 65 536` (redukuje `num_envs`, zachowując pełne `rollout_len = 720` przy `64` kontach → `46 080` dec/akt.).
2. **Entropia i `lr`:**
   - `entropy_coef`: **`[5e-4; 5e-2]` (log)** z liniowym wygaszaniem do `0,0` pod `argmax`.
   - `lr_actor`: **`[5e-5; 1e-3]` (log)**, `lr_critic_ratio ∈ [0,5; 3,0]` + nowy przełącznik **`lr_anneal ∈ {True, False}`** (liniowe zejście do `0,1 × lr` w `EnsAdamW` bez rekompilacji).
3. **Naprawa skali numerycznej krytyka (`ppo.py`):**
   - `reward_scale = 100,0` dla bezwymiarowych nagród `log_growth*` (log-wzrost w procentach, aby `smooth_l1(beta=1,0)` i `Adam(eps=1e-8)` pracowały w skali `O(0,01–1,0)`, przy logowaniu `mean_reward` nadal w jednostkach surowych); `eps` normalizacji przewag w `_gae` obniżone z `1e-4` do `1e-8`.
4. **Rejestr parametrów wyciętych / zamrożonych z `nets2_ppo_space-1.1` (do ewentualnego przywrócenia):**

| Usunięty / zamrożony parametr (`v1.1`) | Stary zakres w `v1.1` | Wartość zamrożona w `v2.0` | Powód |
| --- | --- | --- | --- |
| `prior_noop_bias` | `[0,5; 3,0]` | brak w `target_side` | Dotyczyło tylko trybu impulsowego `NOOP/CLOSE/BUY/SELL` |
| `use_actor_prior`, `prior_w_scale`, `prior_tpsl_keep` | `{T,F}`, `{0,05; 0,1; 0,25}`, `[1,0; 3,0]` | zawsze aktywny, `0,1`, `2,5` | Zredukowano `4` wymiary prioru do jednego `prior_lev_decay ∈ [0,2; 1,0]` |
| `actor_act`, `critic_act` | `{SiLU, GELU, ReLU}` (×2) | `SiLU` | Kosmetyka podwajająca wymiary TPE |
| `actor_norm`, `critic_norm` | `{ln, rms}` (×2) | `ln` | Kosmetyka podwajająca wymiary TPE |
| `actor_patch_32/64`, `critic_patch_32/64` | `W32:{2,4}`, `W64:{4,8}` (×2) | `W32→2`, `W64→4`, `W128→8` (`T=16`) | Deterministyczne bezstratne pakowanie |
| `W = 4` w `WINDOWS_SEQ` | `{4, 8, 16, 32, 64, 128}` | `{8, 16, 32, 64, 128}` | Pokryte przez `MLP W=4` |
| `gru_ffn`, `conv_ffn`, `lru_ffn`, `attn_ffn` (×2) | `gru/lru:{0, 2}`, `conv/attn:{1,5; 2,0}` | `gru:none`, `conv/lru/attn:swiglu 2,0` | Redukcja warunkowych mikrozmiennych rodzin |
| `lru_state`, `lru_phase` (×2) | `{64, 128}`, `{π/10, 2π}` | `64`, `π/10` | Zostawiono 1 główne pokrętło `lru_rmin ∈ {0,85; 0,95}` |
| `critic_loss` | `{smooth_l1, l2}` | `smooth_l1` | Odporność na rzadkie skoki / likwidacje |
| `adv_norm` | `{both, minibatch, rollout}` | `both` | Stabilny standard PPO |
| `grad_clip` | `{0,5; 1,0; 2,0}` | `1,0` | Stabilny standard PPO |
| `entropy_on`, `entropy_anneal` | `{T, F}`, `{T, F}` | zawsze włączona, wygaszana `→ 0` | Zgodność eksploracji na starcie z `argmax` na końcu |
| `use_weight_decay` + ciągłe `weight_decay` | `{F, T}` + `[1e-5; 1e-2]` log | jedna zmienna `{0,0; 1e-4; 1e-3}` | 2 zmienne scalone w 1 |

## 10. Płaskie study Etapu 3 v2 (`ppo_stage3_study_v2`, 2026-12-29)

Zatwierdzona architektura study ([configs/ppo_stage3_study_v2.json](../configs/ppo_stage3_study_v2.json), `nets2_ppo_space-2.1`, `nets2_ppo_study-2.0`, `54/54` testów `pytest`):

1. **Płaskie study (bez szczebli / bez ASHA):** każda z **`64` prób** (pierwsza transza z zatrzymaniem do przeglądu przy **`--total 24`**) oceniana jest na **`2` świeżych ziarnach `[100, 101]`** (w jednym wsadzie `E = 2` na RTX 4060) do **`6 144 000` decyzji na ziarno**, z checkpointami co **`1 024 000`** (`6` punktów: `1M..6M`). Wyłonieni finaliści zostaną po zakończeniu study zweryfikowani osobno na **`3` nowych ziarnach `[102, 103, 104]`**.
2. **Przestrzeń wejść i okien (`nets2_ppo_space-2.1`):**
   - Wyłącznie pełne **`140` cech** (`signal_slices = ["all"]`: `128`-wymiarowe `z_best` + `12` wyjść zamrożonego enkodera `LRU+Conv`).
   - Wszystkie `5` rodzin architektur (`MLP`, `GRU`, `Conv`, `LRU`, `Attention`), niezależna sieć i niezależne okno dla aktora i krytyka.
   - **Zakresy całkowite okien** zamiast rzadkich potęg dwójki:
     - `MLP`: `suggest_int(1, 16)` (każda liczba minut `1..16`),
     - rodziny sekwencyjne (`GRU/Conv/LRU/Attention`): `suggest_int(8, 128, step=8)` z deterministycznym bezstratnym pakowaniem utrzymującym `8 ≤ T ≤ 16` (`W ≤ 16 → minuta`, `W ≤ 32 → patch 2`, `W ≤ 64 → patch 4`, `W ≤ 128 → patch 8`).
   - Jedna wspólna głowa aktora `target_side` (`FLAT/LONG/SHORT`, pełny stan `rynek + account`, zero `stay_bonus`), `size_frac_min = 0,01`, nagroda **`log_growth_mtc_no_funding`** + `reward_scale = 100,0`.
3. **Start i optymalizator TPE z natywnymi ograniczeniami (Optuna 5.0.0):**
   - `n_startup = 15`: **`5` czystych baz 140-cechowych** (po jednej na rodzinę, otwiera dokładny zwycięzca pilota v7 `anchor_conv_w32_sig140`, następnie `LRU W=64/96`, `Attention W=48`, `MLP W=8/12`, `GRU W=32/64`) + **`10` prób losowych**, a od próby `p015` wielowymiarowe grupowe **constrained TPE**.
   - **Brak sztucznej kary `−1,0`:** próby niedopuszczalne dostają `tpe_score = None` i są przekazywane do Optuny przez natywne `constraints={"inadmissible_pairs": violation}` (`violation = 6 − passed_pairs ∈ 1..6`). Zweryfikowano wprost na Optuna `5.0.0`, że `TPESampler` szereguje próby dopuszczalne (`violation = 0`) wyłącznie po rzeczywistym celu, a niedopuszczalne ściśle po nich — według rosnącego `violation` (dając gładki gradient `6 → 5 → ... → 1 → 0`).
4. **Wybór checkpointu ES, wczesne zatrzymanie i statystycznie czysty cel walidacji:**
   - **Wybór ES:** na 2-tygodniowym ES wybieramy checkpoint o najwyższym **godzinowym Sharpe (`sharpe_h`, identyczny z Etapem 1/2 `meta5_pnl.py` + `meta5_pnl_measures.m_sharpe`)** spośród checkpointów z **`es_closes ≥ 2`** (remis → wcześniejszy).
   - **Sekwencyjne foldy `Fold 1 → Fold 2 → Fold 3` z natychmiastowym stopem:** jeśli na bieżącym foldzie choć jedno z `2` ziaren nie ma dopuszczalnego checkpointu ES albo ma `val_closes < 1`, kolejne foldy są pomijane (`state = "INFEASIBLE"`, `violation = 6 − passed_pairs`).
   - **Cel walidacji (`pooled_sqn`):** dla prób zaliczających wszystkie `6/6` par `(fold, ziarno)` łączymy zwroty transakcji (`MP.trades_of`) **osobno dla każdego ziarna** przez 3 rozłączne miesiące walidacji (`VIII + IX + X 2026`; **nigdy** nie łączymy transakcji między różnymi ziarnami, bo dublowałoby to ten sam miesiąc i fałszywie zawyżało `√N`), liczymy `SQN_100` i `SQN_101` przez `PM.m_trade_t`, a wynikiem próby dla TPE jest **`mean([SQN_100, SQN_101])`**. Holdout (`XI 2026`) pozostaje ściśle zamknięty.

### 10.1. Wyniki pierwszej transzy (`24/24`, `8 h 04 min`, 2026-12-29)

Wszystkie `24` próby ukończyły się czysto (`0` błędów, `0` OOM, `0` likwidacji w całym study, szczyt VRAM `0,52–2,03 GB`, [trials.json](../data/results/trilevel/ppo_stage3_study_v2/trials.json)):

- **Skuteczność constrained TPE (Optuna 5 `constraints` bez kary `−1,0`):**
  - Bazy startowe (`p000–p004`, `5` prób): **`2/5` (`40%`)** dopuszczalnych `6/6` (`1` dodatnia: `p003`), `3/5` aktywnych (`> 0/6`).
  - Losowe (`p005–p014`, `10` prób): **`0/10` (`0%`)** dopuszczalnych `6/6`, tylko `1/10` zaliczyło choć 1 parę (`p014`).
  - **TPE (`p015–p023`, `9` prób): `3/9` (`33%`) dopuszczalnych `6/6` (`2` dodatnie!), `6/9` (`67%`) aktywnych — a ostatnie 4 próby TPE z rzędu (`p020–p023`) dały `6/6, 5/6, 6/6, 6/6` (`23/24` zaliczonych par!).**

| Miejsce | Próba | Źródło | `pooled_sqn` (`s100` / `s101`) | PnL 3m (śr./ziarno) | Maks. DD | Zamkn. (`SL/TP`) | Śr. dźw. | Architektura i kluczowe parametry |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **#1** | **`p020`** | **TPE** | **`+0,4035`** (`+0,398` / `+0,409`) | **`+2,36 $`** (`+0,03` / `+4,70`) | `1,14%` | `153` (`0/18`) | `1,04×` | `Conv(W=8, d=128)` / `Conv(W=8, 2×d=128)`, `B=256 H=240`, **horyzont `~337m` (`γ=0,9998, λ=0,997`)**, `lr 1,9e-4/3,5e-4`, `ent 0,0087→0` (`31,4m`) |
| **#2** | **`p003`** | anchor | **`+0,3774`** (`+1,337` / `−0,582`) | `−0,13 $` (`+1,58` / `−1,83`) | `0,28%` | `135` (`18/12`) | `1,01×` | `MLP(W=8, 2×128)` / `MLP(W=12, 2×128)`, `B=128 H=240`, horyzont `~97m` (`γ=0,9997, λ=0,990`), `ent 0,025→0` (`33,3m`) |
| **#3** | **`p022`** | **TPE** | **`+0,0615`** (`+0,951` / `−0,828`) | **`+2,17 $`** (`+9,43` / `−5,08`) | `0,91%` | `195` (`8/3`) | `1,08×` | `Conv(W=16, d=128)` / `LRU(W=40/krok=4, 2×d=128)`, `B=128 H=480`, horyzont `~60m`, `ent 0,0386→0` (`45,7m`) |
| #4 | `p000` | anchor | `−1,9114` (`−1,329` / `−2,493`) | `−8,37 $` | `0,73%` | `591` (`46/20`) | `1,08×` | `Conv(W=32/krok=2)` / `Conv(W=32/krok=2)`, `B=128 H=240`, `ent 0,040→0` (overtrading na F3) |
| #5 | `p023` | **TPE** | `−2,1685` (`−2,102` / `−2,235`) | `−74,34 $` | `4,65%` | `1561` (`58/7`) | `1,22×` | `Attn(W=8)` / `MLP(W=14)`, `B=128 H=240`, `ep=6`, horyzont `~257m` (pierwsze dopuszczalne `Attention`, ale overtrading) |
| *blisko* | `p021` | **TPE** | `5/6` (`viol=1`, F3 `s101` odpadło) | `s100 +1,44 $` (`+1,215`), `s101 +2,72 $` (F1+F2) | `0,32%` | `48` (`9/5`) | `1,07×` | `MLP(W=10, 2×128)` / `MLP(W=1, 1×128)`, `B=128 H=240`, `ent 0,0257→0` |

- **Kluczowe wnioski po 24 próbach:**
  1. **Spójny dodatni lider `p020` (`TPE`):** oba niezależne ziarna `[100, 101]` osiągnęły niemal identyczny dodatni 3-miesięczny SQN (`+0,398` i `+0,409`), `p020` skaluje już pozycje powyżej podłogi `1%` (śr. nominał `106–126 $` na Foldzie 1), wykorzystuje późniejsze checkpointy (`3M–6M`), ma długi horyzont GAE (`~337 min`, `λ = 0,997`) i przy `B = 256` liczy pełne 3 foldy w zaledwie `31,4 min`.
  2. **Krótkie okno aktora `W ∈ [8, 16]` (1-minutowe bez pakowania) zdecydowanie wygrywa:** wszystkie 4 najlepsze konfiguracje (`p020 W=8`, `p003 W=8`, `p022 W=16`, `p021 W=10`) mają `W ≤ 16`, podczas gdy przy `W ≥ 40` odpadło `12/12` prób już na Foldzie 1 (`0` zaliczonych par).
  3. Study jest wstrzymane na `24/24` zgodnie z planem — gotowe do wznowienia do pełnych `64` prób (`--total 64`, ok. `12–15 h` po zawężeniu TPE w okolice szybkich `Conv/MLP` przy `B = 128/256`) po akceptacji użytkownika.

### 10.2. Nocne wznowienie (`52` ukończone próby, `19,1 h` łącznie, 2026-12-30) i pełna diagnoza wag

Na prośbę użytkownika study wznowiono na noc (zatrzymane czysto o `09:58` po zapisie Foldu 1 próby `p052`):
- **Bilans po `52` ukończonych próbach (`p000–p051`, `0` błędów, `0` likwidacji, szczyt VRAM `2,03 GB`):** `15/52` dopuszczalnych `6/6` (`Conv 8/24`, `MLP 6/18`, `Attn 1/4`, `LRU 0/5`, `GRU 0/2`), tylko **`4/52`** z dodatnim `SQN` i tylko **`2/52`** z dodatnim `PnL`:
  - `#1` **`p020`** (`TPE`, `Conv W=8`): `SQN +0,4035`, **`+2,36 $/3m` (`+0,24%`)**, `DD 1,14%`, `153` zamkn. (`0/18` SL/TP)
  - `#2` **`p003`** (`anchor`, `MLP W=8`): `SQN +0,3774`, `−0,13 $/3m`, `DD 0,28%`, `135` zamkn. (`18/12`)
  - `#3` **`p047`** (`TPE`, `MLP W=16`): `SQN +0,1968` (`s100 −0,035`, `s101 +0,428`), **`−24,29 $/3m`**, `DD 4,36%`, `1265` zamkn. (`203/41`)
  - `#4` **`p022`** (`TPE`, `Conv W=16 / LRU W=40`): `SQN +0,0615`, **`+2,17 $/3m` (`+0,22%`)**, `DD 0,91%`, `195` zamkn. (`8/3`)
- **Bezpośrednia diagnoza zapisanych wag `p020` i `p003` (rzeczywiste PPO vs ten sam kierunek przy `100% / 1×`):**
  1. **Enkoder `LRU+Conv` NIE jest przeuczony na TRAIN:** `mean max_p = 0,7239` (TRAIN) vs `0,7338` (ES) vs `0,7342` (VAL), `||z_best|| = 10,18` vs `10,05`.
  2. **Rozmiar pozycji zduszony do `1,0–4,7%` kapitału (`10–47 $`):** po wymuszeniu `100% / 1×` na tych samych decyzjach kierunku `p020`, 3-miesięczny PnL skoczył **`19×`** (`+2,36 $ → +44,75 $`, `s100 +56,6 $ / s101 +32,9 $`, `SQN +0,4381`), podczas gdy dla `p003` spadł z `−0,13 $` na `−26,53 $` (`SQN −0,062`). Pod `log_growth` dla słabego kierunku (`μ ≈ 0,1%/m`) optymalny rozmiar Kelly’ego `f* = μ / σ²` wynosi dokładnie `~4%`, a gradient głowy `size Beta` wchodzi tylko w krokach otwarcia z `FLAT` (`~0,2%` kroków).
  3. **Niedopasowanie horyzontu (`t105` `12–48 h` vs rollout `2–4 h`) i skalpowanie `z_best`:** korelacja pozycji `p020` z `p_long − p_short` enkodera wynosiła `−0,18..+0,21`, a mediana czasu transakcji `43–180 min` (wobec `~1500 min` dla `LRU+Conv` na `t105`, które samo na `1×` robi **`+261 $/3m` = `+26,1%`**, `DD 6,6%`, `SQN +0,677`).
  4. **Ślepota `SQN` (i czystego Calmara) na wielkość pozycji:** zarówno `SQN`, jak i czyste `log_growth / max_dd` skracają ułamek rozmiaru `f` w liczniku i mianowniku (co sprawiło, że `p003` na `1%` czy stratne `p047` na `−24,3 $` były wysoko w rankingu). Użytkownik zdecydował o przejściu w TPE i ES na **Calmara** — z propozycją podłogi obsunięcia **`Calmar_floor = log_growth / max(max_dd, dd_floor)`** (100% niezależne od kwoty w USD, a eliminuje lukę na `1%` pozycji) oraz otwartym wyborem szybszego Oracle’a (`t60`, `h_min = 122 min`) vs pozostania przy `t105`.



