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

## 3. Decyzje wymagane od użytkownika przed uruchomieniem study Etapu 2

Wszystkie poniższe pola są jawnie ustawione na `null` w [nets2_stage2_template_v1.json](../configs/nets2_stage2_template_v1.json), a driver odmawia startu, dopóki nie zostaną zatwierdzone:

1. **Źródłowy Oracle i zestaw cech (`source.study_config`, `source.trial`, `source.feature_seed` / bogatszy fit selektora v2)** — po decyzji o regule ES (czy bierzemy zwycięzcę po przeliczeniu/nowym study Etapu 1, czy wybranego kandydata z `meta9`).
2. **Reguła wyboru `(checkpoint, θ)` na ES (`es_rule`)** — na podstawie wyników benchmarku `bench_es_rules.py` na 67 przebiegach `meta9`.
3. **Świeże ziarna szczebli (`seeds.rung1`, `seeds.rung2_extra`)** — np. 3 + 3 świeże ziarna (`[60, 61, 62]` + `[63, 64, 65]`).
4. **Parametry ASHA (`asha.eta`, `asha.min_completed`)** — np. `eta = 3` (awans górnej `1/3`), `min_completed = 16`.
5. **Budżet startowy (`startup.n_random`, `total_trials`)** — np. 8 referencji + 24 losowe + pierwsza porcja ewolucji (łącznie np. `64` lub `96` prób na pierwszy przydział).
