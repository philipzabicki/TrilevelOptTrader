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

## 4. Wyniki study Etapu 2: `nets2_stage2_t105_v1` (`128/128` prób, 2026-12-23/24)

Zatwierdzone study [configs/nets2_stage2_t105_v1.json](../configs/nets2_stage2_t105_v1.json) na Oracle’u `meta9/t105` (`f=0,521, h_min=694, τ=6,06e-3, W=18`) i zweryfikowanym zestawie `s53` (`15` generatorów / `468` kolumn, `rp-2.2`, `exec_model="curve"`, reguła ES `ce_1se + sharpe_h + es_closes >= 2`, świeże ziarna `60–62 → 63–65`) zakończyło pełne **`128/128`** prób w dwóch zatwierdzonych przydziałach (`64` + `64`) łącznie w **`7 h 15 min 45 s`** (`4 h 15 min 43 s` pierwszy przydział + `3 h 00 min 02 s` drugi przydział) z **`0/128` błędów** (`18` finalistów Rung 2 na 6 ziarnach, `36` ukończonych Rung 1, `74` przyciętych przez ASHA po Foldzie 1; szczyt VRAM `7,134 GB`, mediana `2,212 GB`, p90 `4,704 GB`).

**Wszystkich `18/18` finalistów Rung 2 uzyskało dodatni średni SQN na 6 świeżych ziarnach** (`15/18` miało `6/6` dodatnich pojedynczych ziaren — `104/108 = 96,3%` pojedynczych przebiegów na plusie, wobec `0` dodatnich w dawnym `netsearch5_sqn_v1`):

| # | Próba | Źródło | SQN (6s) | `sd` (`+/6`) | Zespół `EnsSQN` (`EnsPnL`) | PnL/m (6s) | Spadek CE (6s) | Param. | Architektura i trening |
|---:|---|---|---:|---:|---|---:|---:|---:|---|
| **1** | **`n005`** | bazowa | **`+0,746`** | 0,189 (6/6) | `+0,845` (`+66,0$`) | `+53,8$` | `+9,68%` | 359 tys. | `W32/1m d128 rms [(lru+conv:sum)+SwiGLU]×2 -> last`, `lr=3e-4, B=512, wd=1e-4` |
| **2** | **`n000`** | bazowa | `+0,711` | 0,162 (6/6) | `+0,806` (`+67,2$`) | `+53,4$` | `+10,97%` | 193 tys. | `W16/1m d128 ln [gru] -> last`, `lr=3e-4, B=512, wd=1e-4` |
| **3** | **`n009`** | losowa | `+0,708` | 0,227 (6/6) | `+0,743` (`+57,5$`) | **`+57,7$`** | `+9,53%` | 132 tys. | `W16/p4 d48 ln [conv+MLP] -> attn`, `lr=3,40e-5, B=1024, wd=2,33e-6` |
| **4** | **`n016`** | losowa | `+0,669` | **0,075** (6/6) | `+0,693` (`+53,4$`) | `+51,8$` | `+10,49%` | 244 tys. | `W32/1m d48 rms [(attn+slstm:concat)+MLP]×4 -> attn`, `lr=1,01e-3, B=1024, wd=1,74e-6` |
| **5** | **`n033`** | krzyż. | `+0,639` | 0,228 (6/6) | **`+0,859` (`+70,2$`)** | `+51,2$` | `+11,42%` | 178 tys. | `W64/p4 d48 rms [tsmixer+MLP, tsmixer+MLP, conv, (mamba2+tsmixer:sum)+MLP] -> attn`, `lr=8,66e-5, B=1024, wd=4,30e-3` |
| **6** | **`n037`** | krzyż. | `+0,622` | 0,177 (6/6) | `+0,673` (`+50,9$`) | `+49,2$` | `+9,14%` | 157 tys. | `W64/p4 d48 rms [tsmixer+MLP, tsmixer+MLP, conv, tsmixer+MLP] -> attn`, `lr=8,66e-5, B=1024, wd=4,30e-3` |
| 7 | `n077` | mutacja | `+0,590` | 0,239 (6/6) | `+0,312` (`+24,6$`) | `+46,4$` | `+8,55%` | 985 tys. | `W4/1m d192 [(tsmixer+attn:gate)×4] -> mean`, `lr=4,32e-4, B=256, wd=4,65e-4` |
| 8 | `n107` | mutacja | `+0,561` | 0,220 (6/6) | `+0,663` (`+52,7$`) | `+44,1$` | `+9,94%` | 513 tys. | `W128/p8 d96 [tsmixer+MLP, slstm+MLP] -> last`, `lr=5,29e-4, B=512, wd=1,69e-3` |
| 9 | **`n011`** | losowa | `+0,541` | 0,270 (6/6) | `+0,827` (`+59,7$`) | `+37,4$` | `+10,71%` | 136 tys. | `W16/1m d48 [(gru+tsmixer:gate)+SwiGLU]×2 -> attn`, `lr=3,64e-4, B=512, wd=1,72e-6` |
| 10 | `n105` | krzyż. | `+0,517` | 0,345 (6/6) | `+0,179` (`+18,1$`) | `+41,3$` | `+11,58%` | 1050 tys. | `W4/1m d192 [(mamba2+attn:gate), (tsmixer+attn:gate)×2, conv] -> mean`, `lr=4,74e-4, B=128, wd=4,30e-3` |
| 11 | `n069` | eksplor. | `+0,516` | 0,328 (6/6) | `+0,351` (`+16,1$`) | `+36,3$` | `+11,57%` | 884 tys. | `W8/p2 d128 [(gru+conv:gate)+MLP]×4 -> mean`, `lr=7,69e-5, B=256, wd=1,23e-5` |
| 12 | `n003` | bazowa | `+0,499` | 0,087 (6/6) | `+0,533` (`+40,2$`) | `+41,4$` | `+9,11%` | 677 tys. | `W32/1m d128 [(mamba2+attn:gate)+SwiGLU]×2 -> attn`, `lr=3e-4, B=512, wd=1e-4` |
| 13 | **`n044`** | mutacja | `+0,498` | 0,121 (6/6) | `+0,351` (`+30,2$`) | `+39,5$` | **`+11,67%`** | 196 tys. | `W64/p4 d48 [conv+MLP, slstm, slstm+MLP, mamba2+MLP] -> last`, `lr=1,39e-3, B=1024, wd=5,86e-6` |
| 14 | `n053` | mutacja | `+0,495` | 0,219 (6/6) | `+0,701` (`+56,6$`) | `+39,0$` | `+10,99%` | 203 tys. | `W64/p4 d48 [conv+MLP, slstm+MLP, slstm+MLP, mamba2+MLP] -> last`, `lr=1,39e-3, B=1024, wd=5,86e-6` |
| 15 | `n070` | mutacja | `+0,411` | 0,272 (6/6) | `+0,273` (`+20,5$`) | `+28,8$` | `+11,35%` | 947 tys. | `W16/1m d192 [slstm+SwiGLU, gru] -> attn`, `lr=8,05e-5, B=512, wd=2,04e-2` |
| 16 | `n041` | mutacja | `+0,332` | 0,407 (4/6) | `+0,698` (`+57,0$`) | `+24,0$` | `+11,38%` | 947 tys. | `W16/1m d192 [slstm+SwiGLU, gru] -> last`, `lr=1,19e-4, B=512, wd=2,04e-2` |
| 17 | `n058` | mutacja | `+0,190` | 0,258 (5/6) | `+0,281` (`+25,0$`) | `+16,2$` | `+9,16%` | 1171 tys. | `W16/1m d192 [conv+MLP, slstm+SwiGLU, gru] -> last`, `lr=8,05e-5, B=512, wd=2,04e-2` |
| 18 | `n120` | eksplor. | `+0,047` | 0,525 (5/6) | `−0,341` (`−12,6$`) | `+8,8$` | `+9,85%` | 272 tys. | `W16/1m d64 [slstm+MLP]×4 -> last`, `lr=6,59e-5, B=256, wd=2,77e-3` (rekord 3s CE `+11,94%`, ale rozjazd seeda 65 na F3) |

### Kluczowe wnioski i wykryty błąd selekcji rodziców ewolucji (`asha.py`)

Analiza powyższych `128/128` prób ujawniła trzy bardzo mocne, mierzalne prawidłowości:

1. **Wykryty błąd merytoryczny w `src/trilevel_v1/nets2/asha.py` (`best_ce_score`, linie 63–69) — przyczyna braku nowych liderów w drugim przydziale (`n064–n127`):**
   - `best_ce_score(t)` wybiera pierwsze niepuste pole z `("rung2_ce_drop", "rung1_ce_drop", "fold1_ce_drop")`, mieszając średnią z 3 foldów (mediana `+8,83%`, maks. `+11,94%`) z wynikiem samego łatwiejszego Folda 1 (sierpień 2026), gdzie nawet **odrzucone przez ASHA próby `PRUNED_FOLD1`** mają medianę `+12,30%` i maks. `+15,45%`!
   - W efekcie w turniejach ewolucji **próba odrzucona na Foldzie 1 wygrywała niemal każdy turniej z finalistą 3-foldowym**: **`102 / 105` (`97,1%`) losowań rodziców pochodziło z `PRUNED_FOLD1`** (`37/38` w pierwszym przydziale, `65/67` w drugim), tylko `3/105` z `COMPLETE_RUNG2` i `0/105` z `COMPLETE_RUNG1`. Okno starzenia (`population_size = 32`) dodatkowo wypchnęło wszystkich wczesnych liderów (`n005`, `n000`, `n009`, `n016`, `n033`, `n011`) przed próbą `n064`, powodując dryf drugiego przydziału w stronę odrzuconych wariantów `W4/1m` (`40/64` prób!).
   - Oceny wszystkich `18` finalistów Rung 2 są w pełni poprawne i nieobciążone (każdy został policzony uczciwie na 6 świeżych ziarnach `60–65`); błąd oznacza natomiast, że ewolucja w praktyce jeszcze **nie zmutowała ani nie skrzyżowała faktycznej czołówki (`n005`, `n000`, `n009`, `n016`, `n033`, `n011`)**. Kod `nets2` pozostał nietknięty dla zachowania hasha planu `nets2_stage2_t105_v1` — naprawa (`PRUNED_FOLD1` poza pulą rodziców + porównywanie wyłącznie na spójnej skali 3-foldowej / SQN + elityzm) jest obowiązkowa przed jakimkolwiek kolejnym study ewolucyjnym.
2. **Kompaktowe modele (`132k–359k` parametrów) wyraźnie wygrywają z ciężkimi (`> 800k`):**
   - Korelacja liczby parametrów z wynikiem wśród `18` finalistów: `Spearman(params, SQN) = −0,488`, **`Spearman(params, EnsSQN) = −0,666`**.
   - Całe Top-6 po SQN (`n005, n000, n009, n016, n033, n037`) oraz Top-4 po `EnsSQN` (`n033, n005, n011, n000`) mieści się w przedziale **`132k–359k` parametrów**. Wszystkie `6` modeli powyżej `800k` parametrów (`n077, n105, n069, n070, n041, n058`) miało słabsze wyniki (mediana SQN `+0,464`, mediana `EnsSQN` `+0,296`).
3. **Spadek CE działa jako skuteczny filtr wstępny, ale nie rozstrzyga wewnątrz czołówki:**
   - Przesiew po spadku CE zapewnił **`18/18` dodatnich finalistów**, jednak wewnątrz tej osiemnastki dalsze śrubowanie CE nie przekładało się już na wyższy SQN (`Pearson(CE_R2, SQN) = +0,002`, `Spearman(CE_R1, SQN) = −0,573`, np. `n120` z rekordowym 3-seedowym CE `+11,94%` zakończył na ostatnim miejscu z SQN `+0,047` i `EnsSQN −0,341`). Dla kolejnego study ewolucyjnego rodzice z Rung 2 powinni być premiowani po SQN / `EnsSQN`, a nie po samym CE.

Study `nets2_stage2_t105_v1` zostało zakończone na `128/128` próbach — dalszy krok (weryfikacja końcowa czołówki na świeżych ziarnach `66–71`, naprawa ewolucji `asha.py` + ewentualne nowe study `v2` z rozszerzoną przestrzenią z sekcji 6, albo przejście do Etapu 3 PPO) wymaga decyzji użytkownika.

## 5. `nets2_stage2_t105_v2` — naprawa ewolucji i pełna rozbudowa przestrzeni (`nets2-1.1` / `nets2_space-2.0`, 2026-12-25/26)

Na mocy decyzji użytkownika z 2026-12-25/26 (**1.a**: czysta ewolucja po 3-foldowym spadku CE; **2**: nowa pula świeżych ziaren `66–71` ze startem z 6 liderów `v1`, budżet **`64` próby**: `6` liderów `v1` + `10` losowych + `48` ewolucji; **2.b**: pełne wdrożenie rozszerzeń z sekcji 6) zaimplementowano i zweryfikowano (`50/50` testów + smoke GPU RTX 4060 na `E = 6`, `F = 468`, szczegóły w [PERFORMANCE.md](PERFORMANCE.md)):
- **[asha.py](../src/trilevel_v1/nets2/asha.py) (`nets2_asha-1.1`):** `best_ce_score(t)` używa wyłącznie pełnych 3-foldowych ocen (`rung2_ce_drop`, `rung1_ce_drop`) — odrzuty `PRUNED_FOLD1` zwracają `None` i nigdy nie trafiają do puli rodziców; elityzm `elite_k = 8` utrzymuje najlepszych 3-foldowych liderów niezależnie od okna starzenia (`population_size = 32`).
- **[model.py](../src/trilevel_v1/nets2/model.py) (`nets2-1.1`) i [space.py](../src/trilevel_v1/nets2/space.py) (`nets2_space-2.0`):**
  1. **Dłuższe okna (`W ∈ {4..1024}` min) i większe patche (`p ∈ {2..64}`):** dla `p ≥ 16` zastosowano faktoryzowane 3-statystykowe podsumowanie patcha `(mean, last, last − first)` (`3·F` zamiast `p·F`), dzięki czemu okna do `1024` min (~17 h, ponad `h_min = 694` min Oracle’a `t105`) mieszczą się kompaktowo w budżecie parametrów i VRAM.
  2. **Wieloskalowy stem (`multiscale`):** równoległe gałęzie `[p_fine, p_coarse]` (np. `[4, 32]` na `W = 512–1024`) łączone w jeden ciąg `T ≤ 64` tokenów (gruby kontekst wielogodzinny + drobny ogon ostatnich minut).
  3. **Regularyzacja wejścia i stabilizacja:** `RevIN` (adaptacyjna normalizacja per okno z uczonymi wagami na członka), kanałowy `feature dropout` (`feat ≤ 0,30`), addytywny szum gaussowski na wejściu (`noise_std ≤ 0,15`), `stochastic depth` (`drop_path ≤ 0,25`, liniowo po blokach) oraz per-członkowe uśrednianie wag **EMA** w [train.py](../src/trilevel_v1/nets2/train.py) (`ema_decay ∈ {0, 0.99, 0.995, 0.999}` na płaskim buforze `opt.P` bez dodatkowych przebiegów forward).
  4. **Szerszy przepis optymalizacji i topologii:** `label_smoothing ≤ 0,15` (tylko w lossie treningowym; ES/Val CE liczone zawsze od surowego `q`), `beta2 ∈ {0.95, 0.98, 0.999}`, `clip ∈ {0.5, 1.0, 2.0}`, `warmup_share ∈ {0.02, 0.05, 0.10}`, zmienny wymiar reprezentacji `d_z ∈ {32, 64, 128, 192}` (propagowany do `PolicyNet` pod PPO) oraz zmienna szerokość bloków typu piramida/lejek (`block.d` z automatyczną projekcją `in_proj`).
  5. **Odblokowanie cięższych skanów dla długich okien:** równoległe skany (`mamba2`, `mlstm`, `lru`) odblokowane do `T = 128` (`W = 128/1m`) oraz dla wszystkich `W = 256–1024` przez patchowanie/`multiscale` (`T ≤ 64`); tylko sekwencyjna pętla `slstm` pozostaje ograniczona do `T ≤ 64`. Pełna zgodność wsteczna z genomami `v1`.
- **[search.py](../src/trilevel_v1/nets2/search.py) (`nets2_search-2.0`) i [nets2_stage2_t105_v2.json](../configs/nets2_stage2_t105_v2.json):** start od 6 liderów `v1` (`n005, n033, n000, n009, n016, n011`) przez `startup.seed_from`, zatwierdzony budżet `64` próby (`6` bazowych `v1` + `10` losowych + `48` ewolucji), świeże ziarna `[66, 67, 68] -> [69, 70, 71]`. Szablon: [nets2_stage2_template_v1.json](../configs/nets2_stage2_template_v1.json).

### Wyniki `nets2_stage2_t105_v2` (`64/64` prób, `5 h 50 min`, `0/64` błędów, 2026-12-26)

Zakończone wszystkie **`64/64`** próby w **`5 h 50 min 07 s`** (`14` pełnych finalistów Rung 2 na 6 świeżych ziarnach `66–71`, `27` ukończonych Rung 1, `23` przyciętych po Foldzie 1; szczyt VRAM `5,705 GB`, mediana `2,692 GB`, p90 `4,109 GB`; **`0 / 44` rodziców ewolucji z `PRUNED_FOLD1`** — `28` z `COMPLETE_RUNG2`, `16` z `COMPLETE_RUNG1`). `13/14` finalistów Rung 2 miało dodatni średni SQN (`76/83 = 91,6%` dopuszczalnych pojedynczych ziaren na plusie):

| # | Próba (`v2`) | Źródło | SQN (`66–71`) | `sd` (`+/6`) | Zespół `EnsSQN` (`EnsPnL`) | PnL/m (6s) | CE (6s) | Param. | Architektura i trening |
|---:|---|---|---:|---:|---|---:|---:|---:|---|
| **1** | **`n000`** | baza (`v1:n005`) | **`+0,713`** | 0,331 (6/6) | `+0,633` (`+49,8$`) | **`+56,5$`** | `+9,88%` | 359k | `W32/1m d128 rms [(lru+conv:sum)+SwiGLU]×2 -> last`, `lr=3e-4, B=512, wd=1e-4` |
| **2** | **`n053`** | mut. (`n023`) | `+0,634` | 0,234 (6/6) | `+0,014` (`+1,0$`) | `+50,5$` | `+10,64%` | 260k | `W32/1m d128 ln [(lru+conv:sum), (lru+conv:sum)+SwiGLU] -> last`, `lr=3e-4, B=512, wd=1e-4` |
| **3** | **`n062`** | krzyż. (`n027×n049`) | `+0,625` | 0,404 (6/6) | `+0,206` (`+14,8$`) | `+46,3$` | `+9,81%` | 271k | `W16/ms1+4 d48 [(gru+mlstm:gate)+SwiGLU, (gru+tsmixer:gate)+SwiGLU] -> attn`, `lr=3,64e-4, B=512, wd=3,19e-3` |
| **4** | **`n002`** | baza (`v1:n000`) | `+0,588` | 0,153 (6/6) | **`+0,707` (`+55,7$`)** | `+44,6$` | `+9,96%` | 193k | `W16/1m d128 ln [gru] -> last`, `lr=3e-4, B=512, wd=1e-4` |
| 5 | `n021` | mut. (`n005`) | `+0,555` | 0,295 (6/6) | `+0,251` (`+19,0$`) | `+42,5$` | `+10,33%` | 271k | `W16/ms1+4 d48 [(gru+mlstm:gate)+SwiGLU, (gru+tsmixer:gate)+SwiGLU] -> attn`, `lr=3,64e-4, B=512, wd=1,72e-6` |
| 6 | `n023` | mut. (`n000`) | `+0,542` | 0,387 (6/6) | `+0,077` (`+5,6$`) | `+42,2$` | `+9,79%` | 360k | `W32/1m d128 ln [(lru+conv:sum)+SwiGLU]×2 -> last` (`R1 CE +12,09%`) |
| 7 | `n001` | baza (`v1:n033`) | `+0,525` | **0,125** (6/6) | `+0,435` (`+35,1$`) | `+42,5$` | `+10,75%` | 178k | `W64/p4 d48 rms [tsmixer+MLP, tsmixer+MLP, conv, (mamba2+tsmixer:sum)+MLP] -> attn`, `lr=8,66e-5, B=1024, wd=4,30e-3` |
| 8 | **`n027`** | mut. (`n021`) | `+0,523` | 0,305 (5/6) | `+0,662` (`+51,7$`) | `+36,8$` | `+10,20%` | 271k | `W16/ms1+4 d48 [(gru+mlstm:gate)+SwiGLU, (gru+tsmixer:gate)+SwiGLU] -> attn` (`R1 CE +12,10%`) |
| 9 | **`n016`** | mut. (`n000`) | `+0,486` | 0,490 (5/6) | `+0,670` (`+51,2$`) | `+38,1$` | `+9,26%` | 363k | `W32/1m d128 [(lru+conv:sum)+SwiGLU]×2 -> last` |
| 10 | `n041` | mut. (`n027`) | `+0,401` | 0,343 (5/6) | `+0,554` (`+43,8$`) | `+32,2$` | `+9,73%` | 271k | `W16/ms1+4 d48 [(gru+mlstm:gate), (gru+tsmixer:gate)] -> attn {dp=0.16}` (**`R1 CE +12,21%`**) |
| 11 | `n044` | mut. (`n027`) | `+0,400` | 0,379 (5/6) | `+0,658` (`+51,3$`) | `+29,0$` | `+10,46%` | 271k | `W16/ms1+4 d48 [(gru+mlstm:gate), (gru+tsmixer:gate)] -> attn`, `wd=2,17e-6` |
| 12 | **`n049`** | krzyż. (`n038×n043`) | `+0,257` | 0,323 (5/6) | `+0,147` (`+12,0$`) | `+22,6$` | **`+11,98%`** | 293k | `W16/ms1+4 d48 [(gru+mlstm:gate), tsmixer, (conv+gru:gate), (mamba2+tsmixer:sum)] -> attn {ns=0.111}` (**rekord 6s CE**) |
| 13 | `n005` | baza (`v1:n011`) | `+0,107` | 0,369 (4/6) | `+0,239` (`+18,9$`) | `+13,1$` | `+0,04%` | 136k | `W16/1m d48 [(gru+tsmixer:gate)+SwiGLU]×2 -> attn` |
| 14 | `n028` | mut. (`n021`) | `−1,000` (`+0,259` 5/5) | 0,240 (5/5) | `+0,400` (`+30,9$`) | `+21,5$` | `+7,88%` | 250k | `W16/ms1+4 d48 [(gru+mlstm:gate), (gru+tsmixer:gate)] -> attn` (1 ziarno niedop.) |

#### Łączny ranking 12-seedowy (`60–71` = `v1` + `v2`) i ocena rozszerzeń sekcji 6

| Architektura (`v1` / `v2`) | 12-seed SQN (`v1` / `v2`) | `sd` (`+/12`) | Śr. PnL/m (12s) | Śr. `EnsSQN` (`v1` / `v2`) | Śr. `EnsPnL` | Param. |
|---|---:|---:|---:|---:|---:|---:|
| **`v1:n005` / `v2:n000` (`LRU+Conv W32/1m d128`)** | **`+0,730`** (`+0,746` / `+0,713`) | 0,258 (**12/12**) | **`+55,2$`** | `+0,739` (`+0,845` / `+0,633`) | `+57,9$` | 359k |
| **`v1:n000` / `v2:n002` (`GRU W16/1m d128`)** | `+0,649` (`+0,711` / `+0,588`) | **0,163 (12/12)** | `+49,0$` | **`+0,756`** (`+0,806` / `+0,707`) | **`+61,5$`** | 193k |
| **`v1:n033` / `v2:n001` (`TSMix+Conv+Mamba2 W64/p4`)** | `+0,582` (`+0,639` / `+0,525`) | 0,185 (**12/12**) | `+46,8$` | `+0,647` (`+0,859` / `+0,435`) | `+52,7$` | 178k |
| `v1:n011` / `v2:n005` (`GRU+TSMix W16/1m d48`) | `+0,324` (`+0,541` / `+0,107`) | 0,383 (10/12) | `+25,2$` | `+0,533` (`+0,827` / `+0,239`) | `+39,3$` | 136k |

Wnioski po łącznych **`192` architekturach (`v1` + `v2`, `0` błędów)**:
1. **Naprawiona ewolucja (`asha-1.1`) zadziałała dokładnie zgodnie z celem CE:** `0/44` rodziców z `PRUNED_FOLD1`, nowy rekord 3s CE (`n041 +12,21%`) i 6s CE (`n049 +11,98%`). Jednocześnie drugi raz z rzędu potwierdziło się, że wewnątrz ścisłej czołówki dalsze podbijanie CE powyżej `~10%` nie poprawia już SQN (`Spearman(CE2, SQN) = +0,12`, `Spearman(CE2, EnsSQN) = −0,19`).
2. **Co wygrało z rozszerzeń sekcji 6:** **`multiscale` stem (`W16/ms1+4`)** zdobył `7/14` miejsc Rung 2 (rekord 6s CE `n049 +11,98%`, `#3` SQN `n062 +0,625`, `#3` zespół `n027 +0,662`), a `drop_path` i `noise_std` wsparły rekordy CE. Natomiast `W ≥ 256`, `RevIN`, `feat_drop`, `EMA`, `label_smoothing`, `beta2 ≠ 0,999` i piramida nie przebiły się do Rung 2 (na `t105 s53` długie horyzonty są już w cechach `RP/VP`, `RevIN` zaciera poziomy nierównowag, a `label_smoothing` zaniża surowy spadek CE).
3. **Wyraźna dwójka liderów zweryfikowanych na 12 niezależnych ziarnach (`12/12+`):** **`v1:n005` (`LRU+Conv W32/1m d128`, `359k`, SQN `+0,730`, `+55,2 USDC/m`)** oraz **`v1:n000` (`GRU W16/1m d128`, `193k`, `EnsSQN +0,756`, `+61,5 USDC/m`, `sd = 0,163`)** — oba lekkie, stabilne i gotowe pod Etap 3 (PPO).

## 6. Zrealizowane rozszerzenia przestrzeni Etapu 2 (2026-12-26)

Wszystkie punkty (0–4) z pierwotnej listy „Na przyszłość” z 2026-12-24 zostały zaimplementowane w `nets2-1.1` / `nets2_space-2.0` / `nets2_asha-1.1` / `nets2_search-2.0` i zweryfikowane testami jednostkowymi (`50/50`) oraz rzeczywistym przebiegiem GPU na RTX 4060 (`E = 6`, `F = 468`).

## 7. Wspólny wielozadaniowy Etap 2 (`nets2_stage2_mt3_v1`, 2027-01-02)

Na mocy decyzji użytkownika z 2026-12-30 i 2027-01-02 zbudowano izolowany wielozadaniowy stos (`src/trilevel_v1/nets2/mt_inputs.py`, `mt_model.py`, `mt_train.py`, `mt_search.py`, `scripts/report_nets2_mt.py`, `scripts/run_nets2_mt3.ps1`, `configs/nets2_stage2_mt3_v1.json`) bez modyfikacji zamrożonych plików `meta10` i `nets2`:
- **3 głowy Wyroczni (po 1 liderze z każdego pasma `meta10` / `stage1_final_check_3`) + unia cech po metryce Etapu 1 (`log_growth_dd`):**
  - `b1_t90` (`h_min = 18`, `f = 8,21`, `W = 50`, cechy `s113`: `+0,1447`, `149` kol.)
  - `b2_t77` (`h_min = 118`, `f = 2,30`, `W = 9`, cechy `s112`: `+0,0807`, `228` kol.)
  - `b3_t103` (`h_min = 220`, `f = 2,41`, `W = 58`, cechy `s116`: `+0,1813`, `311` kol.)
  - Zdeduplikowana unia (`rp-2.2`): **`31` unikalnych generatorów / `638` kolumn** (`25` bazowych + `613` z generatorów).
- **Wspólna sieć i loss:** wspólny enkoder z pełnej przestrzeni `nets2_space-2.0` (`embed -> z` o wymiarze `d_z`) + 3 równoległe głowy klasyfikacyjne uczone średnią ze **znormalizowanego CE** `(1/3) sum_h CE_h / CE_const_train_h` (każde `CE_const` liczone przyczynowo per fold).
- **Drabinka i ewolucja:** **`2 → 3`** świeże ziarna (`[120, 121] → [122]`), ASHA `eta = 3` (`min_completed = 16`, `prune_fold1 = true`, `eta_fold1 = 2`, `min_completed_fold1 = 12`), elityzm `elite_k = 8` bez `PRUNED_FOLD1`.
- **Rung 2 (ocena handlowa):** niezależny replay każdej z 3 głów pod bezparametrową metryką **`log_growth_dd`** i regułą ES **`ce_1se + log_growth_dd + es_closes >= 2`** (wszystkie `3` głowy × `(3 ziarna + 1 zespół)` w dokładnie **2 wsadowych wywołaniach `hlsim` na fold**, zweryfikowane bit-w-bit w `tests/test_nets2_mt.py`). Raport: każda głowa osobno + średnia 3-głowowa (`mean_3h_log_growth_dd`) + 3-kopiowy zespół.
- **Budżet i start:** **`64` próby** (`10` unikalnych architektur startowych: `t105v1:n005`, `t105v1:n000`, `t105v1:n033`, `t105v2:n062` + `6` pozostałych kanonicznych baz `space.py`, następnie `14` losowych i `40` ewolucji).
- **Eksport do Etapu 3 (PPO, decyzja użytkownika 2027-01-02):** do PPO eksportowana będzie **wyłącznie ostatnia wspólna warstwa przed głowami (`latent` `z = embed(x)`)**, bez wyjść samych głów klasyfikacyjnych.
- **Weryfikacja RTX 4060 (smoke 2027-01-02, szczegóły w [PERFORMANCE.md](PERFORMANCE.md)):** `20/20` testów `pytest`, `LRU+Conv` Rung 1 `E=2` (`CE +11,10%`, `3,44 GB`, `341 s` z zimnym Tritonem), `GRU` pełne 3-foldowe Rung 2 `E=3` + 3-głowowy replay `hlsim` (`179 s`, `2,63 GB`, `CE +12,57%`: `b1 +10,44%` / `b2 +14,86%` / `b3 +12,43%`; replay `b1 +0,0571` / `b2 −0,1081` / `b3 +0,0455`). Study uruchomione 2027-01-02 12:38 (`--start --total 64`).
