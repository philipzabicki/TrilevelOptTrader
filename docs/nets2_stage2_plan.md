# Etap 2 (`nets2`) — rozbudowa wyszukiwania architektury sieci sygnałowej

Dokument opisuje zaimplementowaną architekturę Etapu 2 na bazie `src/trilevel_v1/nets2/` (zgodnie z ustaleniami użytkownika z 2026-12-12 i 2026-12-23, [STAN_PROJEKTU.md](STAN_PROJEKTU.md) sekcja 4).

## 1. Co zostało rozbudowane względem prototypu `nets2/stage2.py`

Poprzedni prototyp (`nets2/stage2.py`) był podpięty na sztywno do historycznego `netsearch5_sqn_v1` (`meta5/t70`, stary `rp-2.1`, bez modelu wykonania `curve`, stara reguła ES) i nie posiadał silnika wyszukiwania ani przycinania ASHA.

Nowy modułowy stos Etapu 2 (bez ingerencji w zamrożone hashe planów `meta5–meta9`):

| Moduł | Rola |
| --- | --- |
| [space.py](../src/trilevel_v1/nets2/space.py) | Składana przestrzeń genomów (8 nowoczesnych mikserów: RoPE Attention, Mamba-2 SSD, LRU, mLSTM, sLSTM, cuDNN GRU, ConvNeXt-1D, TSMixer; stem minutowy lub PatchTST; 1–4 bloki; pojedyncze lub równoległe hybrydy `sum` / `gate` / `concat`; SwiGLU / MLP / brak FFN; readout `last` / `mean` / `attn`; hiperparametry `lr`, `batch`, `weight_decay`), automatyczna naprawa dzielników głowic, walidacja budżetu parametrów pod RTX 4060, 8 kanonicznych architektur referencyjnych, mutacje i krzyżowanie (ewolucja regularyzowana) |
| [inputs.py](../src/trilevel_v1/nets2/inputs.py) | Uniwersalny loader Stage-1 → Stage-2: czyta dowolny zapisany Oracle i zestaw cech (`meta9` + `rp-2.2`, `meta8` + `rp-2.1` albo dedykowany bogatszy fit selektora v2), wylicza przyczynowo bazowe `CE_const` per fold i konfiguruje `hlsim` z oficjalnym modelem wykonania `curve` |
| [train.py](../src/trilevel_v1/nets2/train.py) | Rozszerzony trener zespołowy (`E` ziaren naraz na GPU): pojedynczy przebieg predykcji na punkcie kontrolnym (oszczędność ~30–40% czasu ewaluacji GPU), zapis `validation_ce` i godzinowego błędu standardowego `es_ce_block_se` (pod regułę `1-SE`), tryb `keep_scores=False` do szybkiego przesiewu Rung 1, automatyczne dzielenie partii (microbatching do `32`) przy OOM z zachowaniem identycznego efektywnego rozmiaru partii |
| [es_select.py](../src/trilevel_v1/nets2/es_select.py) | Czysty, wpinany moduł wyboru pary `(checkpoint, próg θ)` na oknie ES — bez żadnych sztywnych progów overtradingu; obsługuje reguły wyboru checkpointu (`min_ce`, `no_patience`, `ce_1se`, `ce_1se_pre`, `top2_ce`, `all`) oraz statystyczne metryki ES (`sharpe_h`, `sortino_h`, `log_growth`, `nw_sharpe_h`, `lcb_sharpe_h`, dokładne `z-score` ze Student-$t$, `closed_sqn`, `no_best_trade`, wygładzanie po sąsiednich `θ`) |
| [asha.py](../src/trilevel_v1/nets2/asha.py) | Samokalibrujący harmonogram ASHA / Successive Halving (zero progów odziedziczonych z `netsearch v1`: progi odcinania i promocji wynikają wyłącznie z kwantyla ukończonych prób bieżącego study) oraz deterministyczna propozycja kandydatów (referencje → start losowy → ewolucja regularyzowana + eksploracja) |
| [search.py](../src/trilevel_v1/nets2/search.py) | Wznawialny driver study Etapu 2 z hashem integralności planu (`plan.json`), atomowym ledgerem (`trials.json`), cache wyłącznie poza `C:`, ochroną przed uruchomieniem z polami `null`, odpornością na `NaN` i OOM oraz wspólnym raportowaniem SQN pojedynczych ziaren i **zespołu uśredniającego prawdopodobieństwa (`ensemble_sqn`)** |
| [report_nets2.py](../scripts/report_nets2.py) | Czytelny raport postępu i rankingu architektur (rodziny mikserów, parametry, VRAM, spadek CE, SQN, `ensemble_sqn`) |
| [nets2_stage2_template_v1.json](../configs/nets2_stage2_template_v1.json) | Szablon konfiguracji z jawnymi `null` dla wszystkich decyzji czekających na użytkownika |

## 2. Cel wyszukiwania „C” i drabinka ziaren (`3 → 6`)

1. **Szczebel 1 (`Rung 1`, `E1 = 3` ziarna, tylko spadek CE — bez kosztownego replayu `hlsim`):**
   - Sieć trenuje wszystkie `E1` ziaren naraz na GPU (`keep_scores=False`).
   - Po Foldzie 1 opcjonalne samokalibrujące odcięcie ASHA (`prune_fold1`): gdy ukończono `≥ min_completed_fold1` prób, dolna frakcja `(1 − 1 / eta_fold1)` po średnim względnym spadku CE Fold 1 kończy bez liczenia Foldów 2 i 3 (~67% oszczędności GPU na słabych architekturach).
   - Pozostałe przechodzą wszystkie 3 foldy → średni względny spadek walidacyjnego CE `(CE_const − CE_val) / CE_const` na `3 ziarna × 3 foldy`.
2. **Szczebel 2 (`Rung 2`, promocja `3 → 6` ziaren + replay SQN):**
   - Do pełnej oceny na `E2 = 6` ziarnach awansuje górna frakcja `1 / eta` ukończonych prób Rung 1 (wyliczana wyłącznie z bieżącego study).
   - Ocena obejmuje: 6-ziarnowy spadek CE, 6-ziarnowy SQN pojedynczych ziaren (z nową zasadą ES z `es_select.py`, replaying wyłącznie dozwolonych checkpointów — przy `min_ce` ok. 7× szybciej niż pełna siatka!) oraz **`ensemble_sqn`** (uśrednione prawdopodobieństwa wszystkich 6 ziaren — bez dodatkowego treningu).

## 3. Weryfikacja na rzeczywistym GPU RTX 4060 (2026-12-23)

Przeprowadzono pełny benchmark smoke na rzeczywistych danych `meta9` (`t60 s49`, `F = 144`, `rp-2.2`, `exec_model = "curve"`, reguła ES `ce_1se + sharpe_h + cl>=2`, skrypt [bench_nets2_stage2.py](../scripts/bench_nets2_stage2.py), szczegóły w [PERFORMANCE.md](PERFORMANCE.md)):
- **Wszystkie 8 kanonicznych rodzin zadziałało bezbłędnie na RTX 4060** w trybie `torch.compile` (Triton 3.9, `bf16`, poza cuDNN GRU w trybie eager), przy szczycie `1,47–6,29 GB` VRAM dla `E = 3`. Na Foldzie 1 (`E = 3`) najwyższy spadek CE uzyskały `ref_xlstm_w32` (`+14,87%`), `ref_gru_w16` (`+14,80%`) i `ref_convnext_tsmixer_w32` (`+9,62%`).
- **Dwie kluczowe optymalizacje wykryte na realnym sprzęcie (5,83× przyspieszenie Rung 2):**
  1. **Strażnik VRAM WDDM (`ensure_vram_guard(0.85)` w `train.py`):** na Windows 11 alokator PyTorch potrafi bez błędu OOM wypchnąć > 8 GB na wolny RAM po PCIe (`ref_xlstm_w32` `E = 6` zajął `12,22 GB` i trwał `2598,6 s`). Sztywny limit `85%` fizycznego VRAM (`~6,8 GB`) wyzwala automatyczny microbatching (`512 → 256`) z zachowaniem kompilacji Triton — czas treningu spadł **`6,47×` (`2228,8 s → 344,4 s`)**, a szczyt VRAM **`4,0×` (`12,22 GB → 3,09 GB`)**.
  2. **Wsadowy replay `hlsim` (`_score_fold_batched` w `search.py`):** scalenie `14` osobnych wywołań `hlsim` na fold w dokładnie **2 wywołania** (`1` ES + `1` Val z `meta5_pnl.trades_of`) skróciło replay **`3,91×` (`362,2 s → 92,6 s`)** przy zachowaniu bitowej identyczności (test `test_score_fold_batched_exact_parity_with_per_member`).
- **Wynik `ensemble_sqn` (uśrednienie prawdopodobieństw 6 ziaren bez dodatkowego treningu):** dla `ref_gru_w16` na `t60 s49` (świeże ziarna `60–65`, `6/6` dodatnich!) średni SQN pojedynczych ziaren wyniósł **`+0,477` (`+35,7 USDC/m`)**, a **`ensemble_sqn` skoczył do `+0,620` (`+47,2 USDC/m`)** w zaledwie `170,5 s` (`0,91 GB` VRAM).
- **Realny koszt czasowy study na RTX 4060 (do wyboru budżetu):**
  - próba przycięta po Foldzie 1 (`PRUNED_FOLD1`, `E = 3`): ~`2 min` (mediana `120 s`);
  - pełne Rung 1 (`E = 3`, 3 foldy bez replayu): ~`5–6 min`;
  - awans do Rung 2 (`E = 6` + wsadowy replay `hlsim`): **`2,8–7,4 min`**;
  - orientacyjny czas całego pierwszego przydziału: **`32` próby ≈ `2,0–2,5 h`**, **`64` próby ≈ `4,0–5,0 h`**, **`96` prób ≈ `6,0–7,5 h`**.

## 4. Wyniki pierwszego study Etapu 2: `nets2_stage2_t105_v1` (`64/64` prób, 2026-12-23/24)

Zatwierdzone study [configs/nets2_stage2_t105_v1.json](../configs/nets2_stage2_t105_v1.json) na Oracle’u `meta9/t105` (`f=0,521, h_min=694, τ=6,06e-3, W=18`) i zweryfikowanym zestawie `s53` (`15` generatorów / `468` kolumn, `rp-2.2`, `exec_model="curve"`, reguła ES `ce_1se + sharpe_h + es_closes >= 2`, świeże ziarna `60–62 → 63–65`) zakończyło wszystkie **`64/64`** próby w **`4 h 15 min 43 s`** z **`0` błędów** (`10` finalistów Rung 2 na 6 ziarnach, `20` ukończonych Rung 1, `34` przyciętych przez ASHA po Foldzie 1; szczyt VRAM `6,714 GB`, mediana `2,344 GB`).

**Wszystkie `10/10` finalistów Rung 2 uzyskało silnie dodatni SQN na 6 świeżych ziarnach** (`9/10` miało `6/6` dodatnich pojedynczych ziaren — `58/60 = 96,7%` przebiegów na plusie, wobec `0` dodatnich w dawnym `netsearch5_sqn_v1`), a uśrednienie prawdopodobieństw zespołu (`EnsSQN`) poprawiło `9/10` architektur:

| # | Próba | Źródło | SQN (6s) | `sd` (`+/6`) | Zespół `EnsSQN` (`EnsPnL`) | PnL/m (6s) | Spadek CE | Param. | Architektura i trening |
|---:|---|---|---:|---:|---|---:|---:|---:|---|
| **1** | **`n005`** | bazowa | **`+0,746`** | 0,189 (6/6) | `+0,845` (`+66,0$`) | `+53,8$` | `+9,68%` | 359 tys. | `W32/1m d128 rms [(lru+conv:sum)×2 + SwiGLU] -> last`, `lr=3e-4, B=512, wd=1e-4` |
| **2** | **`n000`** | bazowa | `+0,711` | 0,162 (6/6) | `+0,806` (`+67,2$`) | `+53,4$` | `+10,97%` | 193 tys. | `W16/1m d128 ln [gru] -> last`, `lr=3e-4, B=512, wd=1e-4` |
| **3** | **`n009`** | losowa | `+0,708` | 0,227 (6/6) | `+0,743` (`+57,5$`) | **`+57,7$`** | `+9,53%` | 132 tys. | `W16/p4 d48 ln [conv + MLP] -> attn`, `lr=3,40e-5, B=1024, wd=2,33e-6` |
| **4** | **`n016`** | losowa | `+0,669` | **0,075** (6/6) | `+0,693` (`+53,4$`) | `+51,8$` | `+10,49%` | 244 tys. | `W32/1m d48 [(attn+slstm:concat)×4] -> attn`, `lr=1,01e-3, B=1024, wd=1,74e-6` |
| **5** | **`n033`** | ewol. (krzyż.) | `+0,639` | 0,228 (6/6) | **`+0,859` (`+70,2$`)** | `+51,2$` | `+11,42%` | 178 tys. | `W64/p4 d48 rms [tsmixer, tsmixer, conv, (mamba2+tsmixer:sum)] -> attn`, `lr=8,66e-5, B=1024, wd=4,30e-3` |
| **6** | **`n011`** | losowa | `+0,541` | 0,270 (6/6) | `+0,827` (`+59,7$`) | `+37,4$` | `+10,71%` | 136 tys. | `W16/1m d48 [(gru+tsmixer:gate)×2] -> attn`, `lr=3,64e-4, B=512, wd=1,72e-6` |
| 7 | `n003` | bazowa | `+0,499` | 0,087 (6/6) | `+0,533` (`+40,2$`) | `+41,4$` | `+9,11%` | 677 tys. | `W32/1m d128 [(mamba2+attn:gate)×2] -> attn`, `lr=3e-4, B=512, wd=1e-4` |
| 8 | **`n044`** | ewol. (mut.) | `+0,498` | 0,121 (6/6) | `+0,351` (`+30,2$`) | `+39,5$` | **`+11,67%`** | 196 tys. | `W64/p4 d48 [conv, slstm, slstm, mamba2] -> last`, `lr=1,39e-3, B=1024, wd=5,86e-6` |
| 9 | `n053` | ewol. (mut.) | `+0,495` | 0,219 (6/6) | `+0,701` (`+56,6$`) | `+39,0$` | `+10,99%` | 203 tys. | `W64/p4 d48 [conv, slstm, slstm, mamba2] -> last`, `lr=1,39e-3, B=1024, wd=5,86e-6` |
| 10 | `n041` | ewol. (mut.) | `+0,332` | 0,407 (4/6) | `+0,698` (`+57,0$`) | `+24,0$` | `+11,38%` | 947 tys. | `W16/1m d192 [slstm, gru] -> last`, `lr=1,19e-4, B=512, wd=2,04e-2` |

Tuż pod progiem `10` awansów Rung 2 (`floor(30 / 3) = 10`) zostały jeszcze `n037` (`crossover`, `W64/p4 d48 [tsmixer, tsmixer, conv, tsmixer] -> attn`, `R1 CE = +11,30%`) oraz `n058` (`mutation`, `W16/1m d192 [conv, slstm, gru] -> last`, `R1 CE = +10,94%`). Study zatrzymane po zatwierdzonym przydziale `64/64` — decyzja o dalszym kroku (test końcowy czołówki na świeżych ziarnach, ew. rozszerzenie budżetu, lub przejście do Etapu 3 PPO) należy do użytkownika.

## 5. Szablon dla kolejnych study Etapu 2

Wszystkie pola decyzyjne pozostają jawnie ustawione na `null` w szablonie [nets2_stage2_template_v1.json](../configs/nets2_stage2_template_v1.json).

## 6. Na przyszłość (rozszerzenie przestrzeni parametrów Etapu 2, decyzja 2026-12-24)

1. **Dłuższe okna czasowe (`> 128` min):** rozszerzenie `window` o wielogodzinne/wielodniowe sekwencje (`256`, `512`, `1024` min) w parze z większymi patchami (`16–64` min), tak aby sama sekwencja sieci mogła obejmować horyzonty rzędu `h_min` Oracle’a (`~694` min dla `t105`), a nie polegać wyłącznie na cechach `RP/VP`.
2. **Regularyzacja wejścia i stabilizacja wag:** dodanie `feature dropout` (losowe wyłączanie kolumn przy setkach cech), opcjonalnego szumu gaussowskiego na wejściu, `stochastic depth` (drop-path), uśredniania wag `EMA` oraz adaptacyjnej normalizacji per okno (`RevIN`).
3. **Szerszy przepis optymalizacji i topologii:** wyjście poza sztywne `AdamW (0,9/0,999)` + kosinus `5%` rozgrzewki + `clip = 1,0` (dodanie m.in. `label smoothing` / wag klas, regulacji wymiaru reprezentacji `D_Z` pod PPO, zmiennej szerokości bloków typu piramida oraz wieloskalowych gałęzi z różnymi rozmiarami patcha jednocześnie).
4. **Dostęp cięższych skanów dla długich okien (`W = 128+`):** zniesienie ograniczenia wykluczającego `mamba2`, `mlstm`, `slstm`, `lru` przy `T > 64` (lub wsparcie ich zoptymalizowanych wariantów wieloskalowych/patchowanych).
