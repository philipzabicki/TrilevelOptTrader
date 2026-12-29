# TrilevelOptTrader — aktualny stan projektu (jedna linia)

Stan na **2026-12-12 23:00 UTC**. Źródła: 41 rozmów w `conversations/` (odświeżone `sync_conversations.py`),
`configs/pipeline_redesign_v1.json`, AGENTS.md gałęzi, git log wszystkich gałęzi, pamięć projektu.

**Reguła nadrzędna: nowsza decyzja użytkownika wygrywa ze starszą.** Ten plik jest punktem wejścia.
Sekcje AGENTS.md i dokumenty sprzed 2026-12-06 opisują historyczne protokoły; tam, gdzie są sprzeczne
z tym plikiem, obowiązuje ten plik. Kalendarz i decyzje etapów są w `configs/pipeline_redesign_v1.json`
(miejscami nieaktualny, patrz „Niepewne punkty”).

---

## 1. Pipeline (od 2026-12-07)

| # | Etap | Co robi | Stan |
|---|---|---|---|
| 0 | Dane | Surowe dane HL + Binance spot; każda luka uzupełniona modelem | ZAKOŃCZONY 2026-12-07 |
| 1 | Meta-study (Oracle) | Sampler → parametry Oracle’a (f/tryb, h_min, τ, W) → etykiety → selekcja cech (CE) → Student (proxy) na pełnym zestawie → cel | v5–v7 → v8 (`stage1_final_check_1`: `t187 +0,531` na 7s) → **v9 (`trilevel_meta_v9`, `rp-2.2`, 185/185 prób) + `stage1_final_check_2` (2026-12-22)** + **benchmark statystycznych reguł ES (2026-12-23, `67` przebiegów / `201` foldów / `17` Oracle’ów, 100% odtworzenie bit-w-bit):** zastąpienie `all + es_sqn + cl>=1` regułą **`ce_1se + sharpe_h + cl>=2`** (zero ręcznych progów overtradingu!) podniosło średni SQN z **`+0,081` do `+0,333`** (`p = 0,0010`, `67/67` dop., `PnL +14,3 → +25,0 USDC/m`, `seedSD 0,603 → 0,363`, ~2,2× mniej replayu ES; alternatywa `no_patience + log_growth + cl>=2`: `+0,301`, poprawa `15/17` Oracle’ów). Po przeliczeniu `final7` pod `ce_1se + sharpe_h + cl>=2`: **`t105 +0,604`** (`7/7`, świeże `+0,757`, `+43,5 USDC/m`), **`t46 +0,489`**, **`t60 +0,437`** (`sd=0,213`) ([docs/meta_ladder_plan.md](meta_ladder_plan.md)) |
| 2 | Architektura sieci sygnałowej | Search architektury na generatorach wybranego Oracle’a | **ZAKOŃCZONY 2026-12-26** (`nets2_stage2_t105_v1` `128/128` + `nets2_stage2_t105_v2` `64/64`, `0/192` błędów): **do Etapu 3 (PPO) wybrany lider obu optymalizacji — `v2:n000` / `v1:n005` (`LRU+Conv W32/1m d128`, `359k` param., 12-seedowy SQN `+0,730`, `12/12+`, `+55,2 USDC/m`, zespół `EnsSQN +0,739` / `+57,9 USDC/m`)** ([docs/nets2_stage2_plan.md](nets2_stage2_plan.md)) |
| 3 | PPO | Ostatnie study; sygnał z sieci wybranej wcześniej, aktor + krytyk | **ZAKOŃCZONA TRANSZA 1 PŁASKIEGO STUDY `ppo_stage3_study_v2` (`24/24`, `8h 04m`, `0` błędów, VRAM `≤ 2,03 GB`, `0` liq):** constrained TPE zadziałało wzorowo (`random 0/10` → **`TPE 3/9` dop. `6/6` + `1/9` `5/6`, ostatnie 4 próby TPE `p020–p023`: `6/6, 5/6, 6/6, 6/6`**!). **Lider `#1`: `p020` (`TPE`, `Conv W=8 / Conv W=8`, `B=256`, horyzont GAE `~337m`, `γ=0,9998 λ=0,997`, `ent=0,0087→0`) — `pooled_sqn = +0,4035` (`s100 +0,398`, `s101 +0,409` — oba ziarna dodatnie!), `+2,36 $/3m`, `DD 1,14%`, `153` zamkn. (`0/18` SL/TP), śr. nominał do `126 $` na F1**; `#2` `p003` (`MLP W=8`, `+0,3774`, `6/6`); `#3` `p022` (`Conv W=16 / LRU W=40`, `+0,0615`, `+2,17 $/3m`, `6/6`). Wstrzymane na `24/24` do przeglądu i decyzji o wznowieniu do `64` ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §10.1) |

Przekazywanie między etapami: przepis (architektura, hiperparametry, konfiguracje generatorów), nie zamrożone wagi
(2026-12-07). Wyjątek z 2026-12-11: w PPO enkoder sygnałowy zamrożony na wagach z etapu 2 (patrz Niepewne punkty).
Student to tylko proxy etapu 1, nie docelowa sieć.

## 2. Dane i kalendarz (obowiązuje)

| Element | Wartość | Decyzja |
|---|---|---|
| Zakres danych | 2025-03-22 10:48 → **2026-12-01 00:00** UTC (koniec wyłączny) | 2026-12-06, cb4ca135 |
| **Holdout** | **zawsze ostatni miesiąc danych**; teraz **2026-11-01 → 2026-12-01**, zamknięty | 2026-12-05/07, cb4ca135 |
| Ścieżka Oracle’a | cały zakres **bez holdoutu**: 2025-03-22 10:48 → 2026-11-01 | 2026-12-07 |
| Rozgrzewka cech | pierwszy miesiąc (43 200 min), dane użyteczne od 2025-04-21 10:48; VP/RP bez rozgrzewki; poza cechami żaden etap nie ma rozgrzewki | 2026-12-06/07 |
| Foldy (wspólne dla wszystkich etapów) | expanding; walidacje sierpień, wrzesień, październik 2026; ES = 2 tygodnie przed każdą walidacją (F1 trening do 07-18, F2 do 08-18, F3 do 09-17) | 2026-12-07 |
| Trening końcowy | 2025-04-21 10:48 → 2026-11-01; liczba kroków z foldów (reguła otwarta, na razie „(a)”) | 2026-12-07 |
| Luki | **każdą lukę modelujemy (predykcje), nigdy nie wykluczamy dni/wierszy** | 2026-12-06 („święta reguła”) |
| Świece | MC repair v2 (globalna kalibracja), rozszerzenie `repair_mc2r` do 2026-12-01 | 2026-11-24, 12-07 |
| mark / oracle / funding | `ctx_model_v2` (GBDT na OHLCV HL + Binance) dla każdej minuty bez migawki | 2026-12-07 |
| Cechy BASE | `base-2.3-mc` | 2026-12-07 |
| Przestrzeń generatorów | jak v4, **bez VIDYA** | 2026-12-07 |
| Wpływ własnych zleceń na arkusz | pomijany; rzadkie luki l2Book bez znaczenia | 2026-12-05/07 |

Nieaktualne: „holdout od 2026-08-01, nie wczytywany” (AGENTS.md v4 i `rl_env_v1`), „lipiec 2026 jako replay”,
granica RL 2026-08-01, reguła wykluczania dni bez mark (7a90426), 30-dniowa rozgrzewka liczona dla wszystkiego jako
„miesięczna rozgrzewka Studentów”.

## 3. Etap 1 — meta-study v5 (aktualne ustalenia)

- Driver `trilevel_v1.extopt.meta5`, katalog `data/results/trilevel/trilevel_meta_v5`. Seedy: top 2 z v4/v3/v2/v1.1
  po starym wyniku, potem 20 losowych, potem TPE; pierwszy przydział 100 ocen (wykonane).
- Selekcja cech: **1 przejście × 1024** konfiguracje (podział v4); selektor zostaje przy **CE** (v5, 8 płytkich drzew).
  Wzmocnienie metryki selektora = przyszła praca (2026-12-09).
- Student: GRU W16 L, gęste punkty kontrolne (1..8/32, 1/2, 3/4, 1 epoki 1, dalej co epokę), cierpliwość 3 punkty,
  max 15 epok, ES na 2 tygodniach przed walidacją.
- Odrzucone etykiety → Y = −1.
- **Cel: SQN** (t-statystyka transakcji) z rachunku Studenta po kosztach (2026-12-12 00:50, zastąpił PnL z 12-11
  i względny spadek CE z 12-07). Reguła wykonania: zmiana pozycji gdy p(nowa) − p(obecna) ≥ θ, θ ∈ 0…0,8 co 0,1;
  (punkt, θ) wybierane na tygodniach ES po PnL wśród ≥1 zamknięcia; hlsim jak w PPO (taker_target, 1×, 1000 USDC);
  niedopuszczalna = −1. Istniejące próby przeliczone (`meta5_pnl_v2`, miary w `reports/meta5_pnl_v2/measures.json`).
- Sprawdzenie seedów (38–41, próba wypada, jeśli którykolwiek seed nie ma SQN): **lider t70** — f = 59,02, h_min = 6,
  τ = 6,58e-05, W = 51, średni SQN +0,40.
- Bogatszy fit cech lidera: 2 × 10240, próbka 4× (`meta5_leader_fit_sqn_v1`, 211 kolumn).

## 4. Etap 2 — sieć sygnałowa

- `netsearch5_v1` (cel CE, t77, 182 próby) → n155 Transformer; **zastąpione** przez przejście na SQN i lidera t70.
- `netsearch5_sqn_v1` (t70, 200 prób): lider n102 TCN, ale w sprawdzeniu seedów żadna dopuszczalna sieć nie ma
  dodatniego średniego SQN. Decyzja 2026-12-12 15:24: **do PPO bierzemy Studenta z etapu 1 (t70)**; etap 2 jest
  „prymitywny” i do przebudowy.
- Przebudowa (rozmowa 3d322e43, gałąź `rl/net-search-v2`, worktree `.worktrees/rl-net-search-v2`):
  - przestrzeń składana z nowoczesnych bloków (Transformer RoPE, Mamba-2/S5/LRU, xLSTM, TCN/ConvNeXt-1D, TSMixer,
    PatchTST, GRU) i ich kombinacji; czysty PyTorch, napisany optymalnie; jedyne ograniczenie: lokalny RTX 4060;
  - **wiele seedów obowiązkowo**, trenowane razem w jednym przebiegu (ensemble);
  - inteligentne odcinanie prób (ASHA/Hyperband) **obowiązkowe**; progi nie mogą pochodzić z v1;
  - cel wyszukiwania „C”: odcinanie po średnim po seedach spadku CE, SQN tylko dla finalistów; szczeble seedów 3 → 6;
  - zbudowane i zweryfikowane na rzeczywistym GPU RTX 4060 (`main`, 2026-12-23): pełny stos `src/trilevel_v1/nets2/` (bloki `blocks.py`, zespół `ens.py`/`model.py`, trener `train.py` z pojedynczą predykcją punktów kontrolnych, strażnikiem VRAM WDDM `0,85` i automatycznym microbatchingiem OOM, składana przestrzeń i ewolucja `space.py`, samokalibrujące ASHA `3 → 6` `asha.py`, uniwersalny loader Stage-1 v2 `rp-2.2` + `curve` `inputs.py`, wpinany wybór ES `es_select.py`, driver `search.py` z wsadowym 2-wywołaniowym replayem `hlsim`, raport `scripts/report_nets2.py`, benchmark `scripts/bench_nets2_stage2.py`, szablon `configs/nets2_stage2_template_v1.json` z jawnymi `null`, plan i realne czasy w [docs/nets2_stage2_plan.md](nets2_stage2_plan.md) i [docs/PERFORMANCE.md](PERFORMANCE.md));
  - wynik weryfikacji GPU (`t60 s49`, świeże ziarna `60–65`, `ce_1se + sharpe_h + cl>=2`): wszystkie 8 rodzin działają na RTX 4060 (`1,5–6,3 GB` VRAM), Rung 2 `ref_xlstm_w32` przyspieszony `5,83×` (`2599 s → 446 s`, `12,2 → 3,1 GB` VRAM, `6/6` dodatnich), a `ref_gru_w16` osiągnął **`+0,477` (`6/6`+) oraz `ensemble_sqn = +0,620` (`+47,2 USDC/m`) w `170,5 s`**;
  - **nic nie uruchamiać** do decyzji o regule ES, źródłowym Oracle’u i budżecie (2026-12-12, 2026-12-23).

## 5. Etap 3 — PPO (aktualne ustalenia)

- Stałe: decyzja co minutę, **rachunek 1000 USDC**, isolated, ciągłe akcje market taker, dźwignia 1–40×, SL/TP,
  `size_frac_min = 0,01`, likwidacja `taker_backstop_v1`, model wykonania `curve`, ciągłe 14-dniowe epizody.
  **Dźwigni i typów zleceń nie zmieniamy** (2026-12-10).
- Aktor: **jedna wspólna głowa** `target_side` (`0=FLAT, 1=LONG, 2=SHORT`, pełny stan `rynek + account`, zero
  `stay_bonus`), na wejściu wyłącznie pełne `140` cech zamrożonego enkodera `LRU+Conv` (`z_best 128 + 12` wyjść).
- Nagroda nie może zależeć od wielkości rachunku; **funding nigdy w nagrodzie** (2026-12-11). Aktualna nagroda
  (2026-12-29): **`log_growth_mtc_no_funding`** (wartość likwidacyjna Mark-to-Close `V_t = E_t − |pos_t|·mark_t·taker_rate`,
  bez sztucznego domykania na `truncated` i bez asymetrii `open_free`) + skalowanie numeryczne `reward_scale = 100,0`.
- Entropia to hiperparametr PPO (nie część nagrody), wygaszany liniowo do `0` pod deterministyczny `argmax`.
- Wybór checkpointu ES i cel walidacji w `ppo_stage3_study_v2` (2026-12-29): płaskie study (bez szczebli/ASHA), `2`
  świeże ziarna `[100, 101]` × `6 144 000` decyzji (checkpointy co `1 024 000`); wybór na ES po godzinowym **`sharpe_h`**
  wśród checkpointów z `≥ 2` zamknięciami (remis → wcześniejszy); na każdym foldzie wymagane `2/2` ziarna z `≥ 1`
  zamknięciem na walidacji, inaczej natychmiastowy stop i przekazanie naruszenia `1..6` do Optuny przez natywne
  `constraints` (bez kary `−1,0`); dla prób dopuszczalnych (`6/6`) cel = średnia po ziarnach ze złączonego
  3-miesięcznego `SQN` (rozłączne miesiące VIII+IX+X łączone **wyłącznie w obrębie jednego ziarna**, nigdy między
  ziarnami). Finaliści dostaną potem osobną weryfikację na `3` nowych ziarnach `[102, 103, 104]`.
- **Praca na przyszłość (2026-12-27):** przejście Etap 2 → Etap 3 bez przecieku in-sample (wyjścia OOF / walk-forward z buforem zamiast zamrożonej sieci wyuczonej na całym zakresie treningowym folda; szczegóły w [docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §3).

## 6. Stałe reguły pracy

- Dane projektu wyłącznie poza C: (również cache, temp, WSL). Duże odtwarzalne cache o niskim trafieniu nie są
  zapisywane trwale.
- Agent nie podejmuje samodzielnie decyzji planistycznych; nieuzgodnione wartości = `null` + pytanie.
- Nie zmieniać wyników ani znaczenia przy optymalizacjach; testy bit-w-bit są ważne (2026-12-12).
- Worktree tylko w `TrilevelOptTrader\.worktrees\<nazwa-gałęzi>`, nowe tylko za zgodą.
- **Commit i push wszystkich zmian — stała zgoda** (2026-12-12 22:36). Bez force push.
- Komunikacja: prostym językiem, bez skrótów typu A/B/s37; w monitorze pokazywać parametry lidera, nie tylko wynik.
- Środowisko pracy: aplikacja Claude (projekt), rozmowy w `conversations/`.

## 7. Porzucone / zamknięte kierunki

Seria imitacji/targetów Studentów (11-11), mocni Studenci neuronowi f4_h120, Studenci per Oracle z holdoutem
od 08-01, rodzina 216 nauczycieli jako ścieżka główna, metryki A/B i RWG, prognozy prefiksowe i zamrożone,
trilevel v4 z lipcowym replayem (zatrzymane na `t295` PENDING), RL window HPO, bramki × TCN, meta-uczona i ręczne
nagrody, study MLP v1–v6 i TCN v1–v3 na targetach Oracle’a, t136 jako wejście PPO, PPO study v1 (t67), nagroda
`realized_v1`, nagroda ΔE w USDC, n155 jako sieć sygnałowa, per-rodzinne study etapu 2 (zapisane jako przyszła praca,
ale przebudowa idzie dalej: kombinacje bloków).

## 8. Otwarte pytania (czekają na użytkownika)

1. Budżet i start przebudowanego etapu 2 (nets2 + ASHA) oraz projekt ewolucji/szczebli.
2. Budżet i start PPO t70 (diagnostyka).
3. Reguła liczby kroków treningu końcowego (na razie „(a)”: z foldów).
4. Czy kolejne przydziały meta-study (TPE) liczą cel SQN wprost (driver dalej liczy CE).
5. Czy zamrożenie enkodera w PPO (12-11) zastępuje na stałe wspólny trening z 12-07.
6. Selektor cech: porównanie z 2026-12-13 (`reports/selector_bakeoff/`) — próg szumu i korekta 32 drzew nie biją v5,
   selekcja daje ok. +0,9 pkt ponad losowe konfiguracje, reguła przyjęcia nie odsiewa śmieci; co dalej — decyzja użytkownika.

## 9. Niepewne lub sprzeczne punkty

- `configs/pipeline_redesign_v1.json` ma jeszcze cel etapu 1 = spadek CE, wybór t77/n155 i status „next step open”.
  Do aktualizacji na SQN/t70 i przebudowę etapu 2.
- Kalibracja MC repair v2 (11-24) używa wszystkich rzeczywistych świec, **łącznie z holdoutem**. Decyzja „holdout po
  Bożemu” (12-07) dotyczyła ścieżki Oracle’a; czy kalibracja naprawy ma wykluczać listopad — nie ustalono.
- Rozgrzewka: 12-07 najpierw „wspólna, zmierzone minimum” (pomiar: ~17–19 dni bez VIDYA), potem „pierwszy miesiąc”.
  Przyjmuję późniejsze: pierwszy miesiąc.
- Rachunek 1000 USDC wpisano do configu 12-10; użytkownik mówił, że kapitał to decyzja etapu PPO. Nie znalazłem
  osobnego „tak” dla 1000 poza zatwierdzeniem pilota.
- Kopia główna (`perf/polars-numba`) ma niezacommitowane zmiany z 11-29 (cechy w pamięci, usunięcie feature_store);
  inny wątek scala gałęzie do `main`.

## 10. Dziennik decyzji (chronologicznie, nowsze wygrywają)

| Data | Rozmowa | Decyzja | Zastępuje |
|---|---|---|---|
| 11-12 | 5c576943 | Student czysto rynkowy, expanding w developmencie, wybór po walidacji | wybór na holdoucie |
| 11-13 | f080748f | Miękkie targety, τ = 0,001, ±15 min (decyzje planistyczne) | twarde etykiety |
| 11-14 | f600a63c, 36faf2b6 | BASE25, selekcja v5 CE/CV; luki uzupełniane MC (null 1D nie był decyzją użytkownika) | v4 adv-sq, null HTF |
| 11-15 | 8100886e | Zewnętrzna optymalizacja Oracle’a v1.1 | — |
| 11-18 | (AGENTS.md) | Oracle widzi cały okres study; kalendarz v4 z holdoutem 08-01 | per-fold Oracle |
| 11-19…23 | (AGENTS.md) | v4 TPE do 295 ocen, `t295` PENDING; porządki dysku | — |
| 11-23 | 961911a8 | Środowisko RL `rl_env_v1` (hlsim, Rust) | — |
| 11-24 | 7aa68301 | Model wykonania hyb/taker; MC repair v2 z globalną kalibracją (z holdoutem) | kotwica prawa |
| 11-24…26 | a70d397f…d44980aa | Window HPO, bramki, nagrody, architektury RL — bez zysku | — |
| 11-27…12-02 | 85972af6…29229292 | MLP v1–v6, TCN v1–v3 imitacji Oracle’a; t136 | — |
| 11-29 | 6b845351 | Usunąć feature_store/eval i ich zapis; bez cache o niskim trafieniu | trwałe magazyny cech |
| 12-03…04 | ba140506, fdda5e57, a3014634 | t136 → PPO, ciągłe akcje, nagroda realized | — |
| 12-04 | cb4ca135 | PPO study v1 (96 konfiguracji, progi 2/4/6 mln), nowa likwidacja | — |
| 12-05 | 2a5998ad | Audyt Aster/SunX: tylko świece + funding | — |
| 12-05 | cb4ca135 | **Holdout = ostatni miesiąc**; wpływ na arkusz pomijamy | holdout 08-01 |
| 12-06 | cb4ca135 | Dane do 30.11; **luki modelujemy, nigdy nie wykluczamy**; rozgrzewka tylko z wymagań cech | wykluczanie dni |
| 12-07 | cb4ca135 | Etapy 0–3; Oracle bez holdoutu; 3 foldy (VIII/IX/X) + ES 2 tyg.; PPO z maks. zakresem; przepisy zamiast wag; ctx_model; bez VIDYA; rozgrzewka 1. miesiąc; meta v5: seedy top2 + 20 losowych + TPE, 100 ocen | v4, kalendarz 11-18 |
| 12-08 | cb4ca135 | Gęste punkty Studenta; selekcja 1 × 1024; Y = −1 przy odrzuconych etykietach | 2 × 2048, 1 × 3072 |
| 12-09 | cb4ca135 | Lider t77 (średnia seedów); cechy 2 × 10240; etap 2 netsearch5_v1 (200 prób) | — |
| 12-10 | cb4ca135 | Stop etapu 2; n155 do PPO; PPO 1000 USDC, ΔE; potem nagroda log, entropia = hiperparametr; dźwignia/zlecenia stałe | — |
| 12-11 | cb4ca135 | PPO: enkoder zamrożony, bez kary za otwarcie z płaskiej, bez fundingu, reguła ≥1 zamknięcia; etapy 1–2 na PnL, selektor na CE; reguła θ | wspólny trening enkodera (?), cel CE |
| 12-12 00:50 | cb4ca135 | **Cel etapu 1 = SQN**; seedy 38–41; lider **t70** | PnL, t77 |
| 12-12 15:24 | cb4ca135 | Do PPO Student t70; etap 2 do przebudowy | n155 |
| 12-12 16–22 | 3d322e43 | nets2: nowoczesne bloki, wiele seedów, ASHA, cel C, szczeble 3 → 6; nic nie uruchamiać; stała zgoda na commit+push | netsearch5, progi PPO v1 |
| 12-14 20:17 | projekt | v6 zatrzymane po 71 próbach; top 10 → start następnego study | — |
| 12-14 20:47 | projekt | Oracle z relaksacją Lagrange'a do następnego study; mniej otwarć niż K dopuszczalne; drzewa GPU odrzucone | dokładny Oracle |
| 12-14 22:01 | projekt | Start meta v7: top 10 v6, Oracle Lagrange'a, 9 workerów na ziarno, lokalnie | v6 |
| 12-15 14:22 | projekt | Meta v7: po 100 próbach (lider t20 +0,834) jeszcze 25 prób TPE, łącznie 125 | — |
| 12-15 18:53 | projekt | Meta v7: sprawdzenie końcowe tylko top 3 na ziarnach 39–41; wynik: lider t00 +0,364, t20 i t01 niedopuszczalne | — |
| 12-15 20:35 | projekt | Z etapu 1 dalej idzie t00; przedtem dopracować study etapu 1 bez nowego przebiegu | — |
| 12-15 21:34 | projekt | Study etapu 1: drabinka ziaren 1 → 2 → 4, model gaussowski jako ocena (powiadomienia + wybór do sprawdzenia końcowego), niedopuszczalność jako ograniczenie TPE; sampler zostaje TPE ([meta_ladder_plan.md](meta_ladder_plan.md)) | reguła „najgorszy dopuszczalny − 1” |
| 12-15 22:15 | projekt | Drabinka: „blisko lidera” = lider − 0,25; szczebel 4 = ziarna 39, 40; każde study startuje z nowymi ziarnami; wątki dopasować do jednego ziarna; Hall of Fame etapu 1 = lider każdego historycznego study z pełnym zestawem parametrów ([meta_ladder_plan.md](meta_ladder_plan.md)) | — |
| 12-17 21:58 | projekt | Test końcowy etapu 1 pod własną nazwą stage1_final_check_1 (top 3 surowo + top 3 model, ziarna 46–48); **z etapu 1 do etapu 2 przechodzi t187** (f 0,481, h_min 637, τ 5,0e-4, W 6) | t00 (v7) |
| 12-15 22:24 | projekt | Miara naruszenia dla TPE = niezaliczone foldy; w Hall of Fame lider każdej metryki study (v5: t77 i t70) | — |
| 12-15 22:52 | projekt | TPE może proponować kolejną próbę bez wyniku poprzedniej (2 próby naraz); start meta v8 tylko na Hall of Fame (9 zestawów), ziarna 42–45 | — |
| 12-21 | projekt | Przyjęcie znormalizowanego horyzontu `all` w Profilu reakcji ceny (**`rp-2.2`**, `global_plus_local_imb`, z zachowaniem `rp-2.1` dla archiwów) oraz pełna weryfikacja zintegrowanego selektora Etapu 1 v2 (`stage1_v2_rp22_1`: `rp-2.2` + dynamiczny budżet 1024 + zróżnicowane top-8 `D1` + rozłączna walidacja Faza 1/Faza 2 + pełne rundy Fazy 2 na 24 576 rozproszonych minutach) | surowy `rp-2.1` w nowych selekcjach; stały podział budżetu generatorów; próbkowanie blokowe 128 min |
| 12-21 07:28 | projekt | Start **meta v9** (`configs/meta9_v1.json`, `trilevel_v1.extopt.meta9`) na selektorze Etapu 1 v2: Hall of Fame v2 (10 unikalnych liderów, w tym `meta8/t187`), następnie 25 prób losowych (`bez limitu` z p=1/10), świeże ziarna drabinki `49–52`, zasady drabinki/TPE/GP jak w v8; **wstrzymanie po 10 próbach Hall of Fame** (`--total 10`) do przeglądu wyników przed wznowieniem. Bezpiecznik checkpointu ES zapisany na przyszłość | meta v8 (stary selektor blokowy + surowy `rp-2.1`) |
| 12-21…22 | projekt | Kolejne zatwierdzone przydziały **meta v9**: 25 losowych (`--total 35`), 50 TPE (`--total 85`) i 100 TPE (`--total 185`). Zakończone `185/185` (`168/185` dopuszczalnych, `371` przebiegów ziaren): surowo `t46 +0,656` / `t61 +0,635` / `t69 +0,625`; GP `t29 +0,236` / `t60 +0,235`; `97/100` prób `t85–t184` poszło w `h_min >= 550` (`0/100` w strefę GP). Zatrzymane — decyzja o teście końcowym na świeżych ziarnach u użytkownika | — |
| 12-22 23:54 | projekt | Zakończony test końcowy **`stage1_final_check_2`** (`configs/stage1_final_check_2.json`, 7 kandydatów `t46, t61, t69, t105, t29, t60, t04` × świeże ziarna `53–55`): lider `t60 +0,176` (5s, świeże `+0,027`), `t105 +0,175` (7s), `t29 +0,161` (7s, świeże `+0,017`); cała surowa trójka `t46`/`t61`/`t69` poległa (jak przewidywało GP). Diagnoza 1 150 foldów ujawniła główną przyczynę szumu w regule ES (`choose_pair` po `es_sqn`): `19/19` niedop. z `es_closes = 1`, overtrading `θ ≤ 0,3` (`−54,3 USDC`) vs `θ ≥ 0,6` (`+15,4 USDC`). Dalszy kierunek u użytkownika | — |
| 12-23 04:10 | projekt | Zakończony pełny benchmark statystycznych reguł ES (`scripts/bench_es_rules.py`, `67` przebiegów / `201` foldów / `17` Oracle’ów, 100% odtworzenie bit-w-bit): **`ce_1se + sharpe_h + es_closes >= 2`** podniosło łączny SQN z `+0,081` do **`+0,333`** (`p = 0,0010`, `67/67` dop., `PnL +14,3 → +25,0 USDC/m`, `seedSD 0,603 → 0,363`; `t105 +0,604` na 7s / świeże `+0,757`, `t46 +0,489`, `t60 +0,437`; alternatywa `no_patience + log_growth + cl>=2`: `+0,301`, poprawa `15/17` Oracle’ów) bez żadnych ręcznych progów overtradingu. Równolegle ukończono i zweryfikowano na GPU RTX 4060 pełną rozbudowę Etapu 2 (`src/trilevel_v1/nets2/`, `46/46` testów, 8 rodzin architektur, strażnik VRAM WDDM + wsadowy replay `5,83×` szybciej; `ref_gru_w16` `ensemble_sqn = +0,620` na `t60`). Decyzja o regule ES, źródłowym Oracle’u i budżecie study u użytkownika | — |
| 12-23 18:03 | projekt | **Decyzje użytkownika:** (1) przyjmujemy regułę ES **`ce_1se + sharpe_h + es_closes >= 2`** dla nowych study; (2) idziemy **Opcją A** — przechodzimy od razu do Etapu 2 (`nets2`) na najlepszym Oracle’u z przeliczonego `meta9` (nowe study Etapu 1 z nową regułą ES odłożone na później) | stara reguła `all + es_sqn + es_closes >= 1` w nowych study |
| 12-23 20:52 | projekt | **Start study Etapu 2 (`nets2_stage2_t105_v1`, [configs/nets2_stage2_t105_v1.json](../configs/nets2_stage2_t105_v1.json)):** Oracle `meta9/t105` (`f=0,521, h_min=694, τ=6,06e-3, W=18`) + zweryfikowany zestaw cech `s53` (`15` zestawów / `468` kol., po przegranej 3 bogatszych wariantów `4096` w weryfikacji na świeżych ziarnach `56–58`, `reports/t105_rich_features_check.json`: `s53` GRU CE `+9,89%`, SQN `+0,760`, zespół `+0,966`), reguła ES `ce_1se + sharpe_h + es_closes >= 2`, szczeble `3 → 6` (świeże ziarna `60–62` → `63–65`), ASHA `eta = 3` (`min_completed = 16`, `prune_fold1 = true` `eta = 2`), budżet pierwszego przydziału **`64` architektury** (`8` bazowych + `24` losowe + `32` ewolucje) | — |
| 12-24 00:11 | projekt | **Zakończony pierwszy przydział `nets2_stage2_t105_v1` (`64/64`, `4h 16m`, `0` błędów, maks. VRAM `6,71 GB`):** `10/10` finalistów Rung 2 dodatnich (`58/60` pojedynczych ziaren dodatnich); lider SQN **`n005` (`+0,746`, `LRU+Conv`)**, `n000` GRU (`+0,711`), `n009` (`+0,708`, `+57,7 USDC/m`), najniższy rozrzut `n016` (`+0,669`, `sd=0,075`), lider CE `n044` (`+11,67%`). Study zatrzymane — decyzja o dalszym kroku u użytkownika | — |
| 12-24 18:26 | projekt | **Decyzje użytkownika:** (1) przy zamrożonych wagach sieci sygnałowej pod PPO (inferencja 1–3 ms na CPU VPS, bez spowalniania treningu PPO) zespół 6 kopii jest akceptowalny obok oceny pojedynczej sieci; (2) zatwierdzony **drugi przydział `+64` prób ewolucji** dla `nets2_stage2_t105_v1` (`--total 128`, łącznie `128` architektur) | decyzja z 18:18 o wykluczeniu zespołu |
| 12-24 20:27 | projekt | **Zakończone całe study `nets2_stage2_t105_v1` (`128/128`, `7h 16m` łącznie, `0` błędów, maks. VRAM `7,13 GB`):** **`18/18` finalistów Rung 2 dodatnich (`104/108` ziaren `+`)**; liderzy bez zmian (`n005` SQN `+0,746`, `n033` `EnsSQN +0,859` / `+70,2 USDC/m`, `n044` 6s CE `+11,67%`, `n016` `sd=0,075`, `n009` `+57,7 USDC/m`). Audyt ujawnił dwa kluczowe fakty: (1) błąd w `asha.py` (`best_ce_score` mieszał 1-foldowy `fold1_ce_drop` z 3-foldowym, więc `102/105` rodziców ewolucji pochodziło z `PRUNED_FOLD1`, a liderzy zostali wypchnięci z okna starzenia `32`); (2) kompaktowe modele `132k–359k` zdecydowanie biły ciężkie `> 800k` (`Spearman(params, EnsSQN) = −0,666`). Study zakończone — dalszy krok u użytkownika | — |
| 12-25 18:38 | projekt | **Decyzje użytkownika dla `nets2_stage2_t105_v2`:** (1a) ewolucja zostaje przy czystym 3-foldowym spadku CE (naprawionym: bez `PRUNED_FOLD1` + elityzm `elite_k = 8`, `asha-1.1` / `search-1.1`); (2) nowa pula świeżych ziaren `66–71` ze startem z 6 liderów `v1` (`n005, n033, n000, n009, n016, n011`). Szkic `configs/nets2_stage2_t105_v2.json` gotowy — czeka na zatwierdzenie budżetu (`total_trials`, `n_random`) i zakresu przestrzeni | błąd `fold1_ce_drop` w `asha-1.0` |
| 12-26 16:14 | projekt | **Decyzje użytkownika i start `nets2_stage2_t105_v2`:** zatwierdzony budżet **`64` próby** (`6` liderów `v1` + `10` losowych + `48` ewolucji) oraz **wariant (b) pełne rozszerzenie przestrzeni sekcji 6** (`nets2-1.1` / `nets2_space-2.0` / `nets2_search-2.0`: `W ∈ 4..1024`, patche `2..64` / `multiscale`, `RevIN`, `feat_drop`, `noise_std`, `drop_path`, `EMA`, `label_smoothing`, `beta2/clip/warmup`, `d_z`, piramidalne `d`, skany równoległe do `T=128`). Zweryfikowane `50/50` testami i smoke GPU RTX 4060 (`E=6`, `F=468`) — study uruchomione | przestrzeń `nets2_space-1.0` |
| 12-26 21:27 | projekt | **Zakończone `nets2_stage2_t105_v2` (`64/64`, `5h 50m`, `0` błędów, maks. VRAM `5,71 GB`, `0/44` rodziców `PRUNED_FOLD1`):** `13/14` finalistów Rung 2 dodatnich; nowy rekord 6s CE **`n049 +11,98%`** (`W16/ms1+4`, `ns=0,111`), mocne nowe warianty `n053 +0,634` (`LRU+Conv 260k`) i `n062 +0,625` (`W16/ms1+4`); z rozszerzeń sekcji 6 przebił się `multiscale` (`7/14` Rung 2), zaś `W≥256`/`RevIN`/`EMA`/`feat_drop`/`LS` nie weszły do Rung 2. **Zweryfikowani 12-seedowi liderzy (`60–71`):** **`v1:n005` (`LRU+Conv`, SQN `+0,730`, `12/12+`, `+55,2 USDC/m`, `EnsSQN +0,739`)** oraz **`v1:n000` (`GRU`, `EnsSQN +0,756`, `+61,5 USDC/m`, `12/12+`, `sd = 0,163`)**, `#3` `v1:n033` (`+0,582`, `12/12+`). Decyzja o wyborze do Etapu 3 (PPO) u użytkownika | — |
| 12-26 23:53 | projekt | **Decyzja użytkownika: zamknięcie Etapu 2 i przejście do Etapu 3 (PPO) na liderze ostatniej optymalizacji `v2:n000` / `v1:n005` (`LRU+Conv W32/1m d128`, `359k` param., `t105 + s53`)** | PPO t70 (diagnostyczny Student etapu 1) |
| 12-27 00:09 | projekt | **Decyzje użytkownika dla Etapu 3 (PPO):** (1) wstępnie wyliczamy i zamrażamy pełne wyjście enkodera `LRU+Conv` (`z_best 128` + 6-kopiowe `probs/std/logits` = `140` cech); (2) startujemy od **pilota diagnostycznego** (`configs/ppo_stage3_t105_lruconv_pilot_v1.json`, `ent 0,005 / 0,02 / 0,05` × 3 foldy × 3 seedy `[80, 81, 82]`, nagroda `log_growth_open_free_no_funding`); (3) **zapisane na przyszłość:** wyeliminowanie przecieku in-sample na danych treningowych przez OOF / walk-forward przejścia Etap 2 → Etap 3 ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md)) | — |
| 12-27 01:15 | projekt | **Zakończony pilot diagnostyczny Etapu 3 (`ppo_stage3_t105_lruconv_pilot_v1`, `9/9` zadań / `162,6 mln` decyzji w `35m 32s`, `~2,5 min`/zadanie, `0,64–0,72 GB` VRAM):** `0/3` dopuszczalnych we wszystkich wariantach entropii (`26/27` par fold×seed miało `0` zamknięć na ES; jedyny F1 `ent0.05` `s80` miał `0` transakcji na Val), podczas gdy kontrolna reguła `1×` (`θ = 0,5`) na tych samych plikach `Z_sig` osiągnęła **`+87,0 USDC/m` (`SQN +0,677`, `3/3+`, maks. `DD 6,6%`)**. Zdiagnozowano i zmierzono 3 przyczyny ucieczki w FLAT: (1) losowe mielenie w pozycji przy zapadce dźwigni Hyperliquid (`24,1×` średnio → `$167 410/h` prowizji, `−0,31%/min` vs `0` na FLAT), (2) epizod `60 min` vs `h_min = 694 min` Oracle’a `t105`, (3) ujemna entropia `Beta` w `HybridActionDist.entropy()` bezpośrednio karząca otwarcia oraz `3,4×` większa skala entropii 40-klasowej dźwigni ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §4). Zatrzymane — wybór kierunku naprawy (czyste PPO po naprawach / warm-start `1×` + PPO / porównanie A/B) u użytkownika | — |
| 12-27 21:24 | projekt | **Decyzje użytkownika + ukończony pilot v2 czystego PPO (`ppo_stage3_t105_lruconv_pilot_v2`, `9/9` zadań w `48m 59s`, `0,62–0,67 GB` VRAM):** odrzucono warm-start/imitację i sztuczne blokowanie zmiany dźwigni w pozycji; wdrożono 14-dniowe ciągłe epizody (`load_fold_continuous_markets`, 2 grupy/fold bez godzinnych resetów), naprawioną entropię `normalized_detached` i bezpieczny start kroku 0 (`~2×`, spadek prowizji kroku 0 `38,5×`). W `ent0.005` czyste PPO **przełamało ucieczkę w FLAT na treningu** (Fold 1 `s81 90,2%` / `rew +5,0e-6`, `s82 46,2%` / `+1,4e-6`; Fold 3 `s80 72,6%`, `s81 54,6%`, `lev 1,9–3,1×`, `fees 10–22 $`, `0` likwidacji), ale wszystkie 5 aktywnych seedów dostało `0` transakcji pod `argmax` na ES (`ent 0,015/0,04` podbiło dźwignię do `5–13×` i zgasiło handel). Zatrzymane — decyzja o diagnostyce zapisanych wag i kolejnych krokach u użytkownika ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §5) | godzinne epizody `EP=60`, stara entropia `legacy` |
| 12-27 22:02 | projekt | **Ukończony test diagnostyczny Fold 1 v3 z zapisem wag (`ppo_stage3_t105_lruconv_diag_f1_v3`, `25m 56s`, `0,52–0,54 GB` VRAM, `12M` decyzji / `392` aktualizacji, `normalized_active_lev` + wygaszanie `0,005 → 0,0`):** (1) `normalized_active_lev` całkowicie wyeliminowało ucieczkę dźwigni (`1,0–3,0×`, `0` liq); (2) `sig140_anneal` przełamał barierę `argmax` (`s82`: 6 zamknięć agenta na Val, `−47,1 $`, `0` liq), ale przeuczył się do bessy treningowej Foldu 1 (`−26,7%`), ucząc się głównie `SELL` wbrew `p_short`; (3) **`sig12_anneal` `s81` złapał `LRU+Conv` z korelacją `corr(P(BUY), p_long) = +0,98`**, ale z `max P(BUY) = 0,089` (ucięte przez próg `50%` w `argmax`); (4) bezpośredni pomiar horyzontu sygnału `t105` ujawnił sedno problemu: zysk netto powyżej prowizji `~10 bp` pojawia się dopiero przy `12–24 h` (`+16,7 / −20,1 bp`), podczas gdy GAE(`γ=0,999, λ=0,95`) przy kroku 1-minutowym ma pamięć zaledwie **`19,6 min`**. Wybór dalszego kierunku (dłuższe GAE przy kroku 1 min vs rzadszy interwał decyzji `15–30 min` z tickowym SL/TP) u użytkownika ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §6) | — |
| 12-28 02:38 | projekt | **Decyzje użytkownika i gotowe wspólne study Etapu 3 (`ppo_stage3_study_v1`):** odrzucono wydłużanie interwału decyzji (zostaje **1 minuta**; pomiar OOS po zmianie sygnału `LRU+Conv` na `VAL1+2+3` potwierdził przewagę już w pierwszych minutach: `+5,5 bp` / `5m`, `+15,8 bp` / `60m`, `+21,5 bp / 68,1%` / `120m`). Zatwierdzony projekt: 1 wspólne study `64` prób (Optuna TPE), **niezależne** sieci i okna (`1–128` min) dla aktora i krytyka spośród **5 rodzin (`MLP`, `GRU`, `Conv`, `LRU`, `Attention`)**, `12` vs `140` wejść zamrożonego enkodera, 2 szczeble (`3 → 6` świeżych ziaren `[90..95]`, zależny od szczebla budżet decyzji z checkpointami pośrednimi, odcinanie na Foldzie 1), cel `log_growth` + raport `SQN/PnL/DD`. Zbudowano i zweryfikowano kod (`ppo_space.py`, `ppo_study.py`, `FlatWindowPolicyNet`, bezstratne pakowanie `T ≤ 16`, rzadki bootstrap, buforowany replay `PolicyNet`, `61/61` testów, rzeczywisty benchmark RTX 4060 wszystkich 5 rodzin + 5 testów stresowych `W128/F140`: `0` OOM/NaN, `0,60–1,96 GB` VRAM, `52–111 s/1M`). Szablon [configs/ppo_stage3_study_v1.json](../configs/ppo_stage3_study_v1.json) ma `null` w polach budżetu decyzji, `n_startup` i progu F1 — czeka na ich zatwierdzenie i „start” użytkownika ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §7) | ręczne piloty `L = 1` (`FrozenHeadPolicyNet`) |
| 12-28 03:46 | projekt | **Zatwierdzenie budżetu i start pierwszej transzy `ppo_stage3_study_v1` (`--total 24` z `64`):** użytkownik zatwierdził **Opcję C** (`Szczebel 1`: `3 072 000` decyzji/ziarno z checkpointami co `1 024 000`; `Szczebel 2`: `10 240 000` z checkpointami co `2 048 000`), `n_startup = 16` (`6` baz wszystkich 5 rodzin + `10` losowych, potem TPE), ostrzejszy próg Foldu 1 (`fold1_min_admissible_seeds = 2` z `3` ziaren) oraz uruchomienie najpierw mniejszej transzy **`24` prób** do weryfikacji przed wznowieniem do pełnych `64` | pola `null` w `configs/ppo_stage3_study_v1.json` |
| 12-28 08:10 | projekt | **Zakończona pierwsza transza `ppo_stage3_study_v1` (`24/24` + Szczebel 2 dla `p019`, `5 h 23 min`, `0` błędów OOM/NaN, VRAM `0,60–5,58 GB`):** `21/24` odcięte na F1, `3/24` przeszły pełne 3 foldy (`p019` `Conv+MLP` `5/9`, `+7,08 $/m`; `p021` `LRU+MLP` `4/9`, `+181,7 $/m`; `p020` `GRU+GRU` `5/9`, `−343,2 $/m`). **Szczebel 2 dla `p019` (`6` ziaren × `10,24M`):** `4/18` par (`0/6` na wszystkich 3 foldach, `−4,35 $/m`, `score = −0,7787`) — czas w pozycji zjechał monotonicznie z `59–69%` (`2M`) do `0,2–18,5%` (`10,24M`). Diagnoza ujawniła dychotomię: wszystkie 3 przejścia `3M` miały surowy start + `rollout=480m` (tylko `25` aktualizacji, głębokie straty `−730..−1895e-6/min` na treningu — nie zdążyły jeszcze zamilknąć), podczas gdy wszystkie `13/13` prób ze spokojnym startem odpadło pod `argmax` mimo zdrowego dodatniego handlu na treningu (`p015`: `pos%=91,7%`, `lev=3,32×`, `rew=+7,1e-6/min`). Study wstrzymane po transzy `24/24` — decyzja o dalszym kierunku u użytkownika ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §7.1) | — |
| 12-28 09:15 | projekt | **Test progu `θ` + wdrożenie i pilot Opcji A (`target_side`, commit `3f08888`, `65/65` testów):** (1) test `θ` na wagach `diag_f1_v3` potwierdził `100×` dysproporcję `P(BUY)≈8%` vs `P(CLOSE)<0,5%` w `sig12` (losowe `sample s81`: `+107,1 $`, `SQN +1,19`, `DD 7,2%`, `0` liq; na `sig140 s82` próg `2%` podniósł Val z `−47,1 $` na `+61,2 $`, `SQN +0,72`); (2) wdrożono `action_style="target_side"` (`FLAT/LONG/SHORT`) i przeprowadzono pilot kontrolny F1 (`ppo_stage3_t105_target_side_pilot_v1`, `24m 38s`, `0,52–0,80 GB` VRAM): sieci osiągnęły korelację logitów z `LRU+Conv` `+0,82..+0,98` (po zdjęciu `stay_bonus=3,6`: `tgt_mlp_w16 s90` `SQN +0,80`, `+9,2 $`, `DD 0,3%`; `tgt_conv_w32 s92` `SQN +0,93`, `DD 0,1%`), ale widoczność `account` w głowie kierunku nadal pozwalała na stochastyczny skrót `P(LONG\|FLAT) = 2–28% < 50%`. Propozycja rozdzielenia głów aktora (kierunek wyłącznie z `Z[t-W+1..t]` bez `account`/`stay_bonus`; dźwignia/rozmiar/SL/TP + krytyk z `Z+account`) u użytkownika ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §8) | głowa impulsowa `NOOP/CLOSE/BUY/SELL` w nowych testach |
| 12-28 22:42 | projekt | **Usunięcie `stay_bonus` i przełomowy pilot v2 z rozdzielonymi głowami (`ppo_stage3_t105_target_side_pilot_v2`, commit `4bd3552`, `20m 21s`, `0,57–0,80 GB` VRAM, czysty `argmax`):** **`6/6` ziaren dopuszczalnych (`3/3` `MLP W=16`, `3/3` `Conv W=32`), `0` likwidacji**, pewność kierunku **`99,0–99,6%`**, `17–109` zamkniętych transakcji na walidacji Foldu 1 (`split_mlp_w16 s92 @ 6M`: `17` zamkn., **`SQN +1,717`**, `+0,17 $`, `DD 0,012%`). Wykryto przy tym chowanie się rozmiaru pozycji na dolnej granicy `size_frac_min = 0,01` (`$10` / transakcję) podczas początkowego rozruchu kierunku. Decyzja o przejściu do pełnego study v2 w trybie `target_side` i ewentualnym podniesieniu `size_frac_min` u użytkownika ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §8) | `stay_bonus` (usunięty) |
| 12-29 05:17 | projekt | **Pilot kontrolny v3 — test `size_frac_min = 0,10` (`10%` = `100 USDC`, Opcja 1B + 2A, `ppo_stage3_t105_target_side_pilot_v3`, commit `c6d57c8`, `18m 18s`, `0,59–0,78 GB` VRAM, czysty `argmax`):** wynik **gorszy jakościowo niż v2 (`1%`)** — spadek dopuszczalności z `6/6` do **`4/6`** (`2/3` `MLP`, `2/3` `Conv`, `0` liq), a `5/6` ziaren i tak wbiło się w nową podłogę `10%` i jednocześnie zapadło w **jedną stałą stronę** (`MLP`: wszystkie 3 w `99,9–100% FLAT`, `7/5/0` zamkn.; `Conv`: `s90` `99,9% FLAT`, `s91` `100% SHORT` / `0` zamkn., `s92` @ `1M` `99,6% LONG` `44 538/44 640` min w pozycji → `+47,0 $` / `SQN +1,23` wynikające z pasywnego LONG na hossie BTC `+24,89%`, po czym od `3M` zapadnięcie w `100% LONG` / `0` zamkn.). Wniosek: `10×` wyższy koszt początkowego migotania kierunku przy `10%` wypycha `target_side` w stałą stronę (`0 $` prowizji), podczas gdy `1%` z v2 utrzymało `6/6` selektywnie aktywnych polityk (`81–99% FLAT` + `1–19%` wejść). Decyzja o kolejnym kroku u użytkownika ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §8) | — |
| 12-29 05:56 | projekt | **Decyzja użytkownika (powrót do `size_frac_min = 0,01` i jednej wspólnej głowy) + pilot v4 (`ppo_stage3_t105_target_side_pilot_v4`, commit `04ed42e`, `14m 06s`, `0,55–0,80 GB` VRAM, czysty `argmax`):** **`0/6` dopuszczalnych (`0` zamknięć na ES w 6/6 ziarnach, `0` liq)** — ale nie przez brak wejść: **`4/6` ziaren (`MLP s91`, `Conv s90/s91/s92`) otworzyło pod `argmax` dokładnie 1 pozycję i trzymało ją `12 128–20 160` minut z `0` zamknięć** (`P(trzymaj \| w pozycji) = 91,6–99,8%`). Bezpośredni dowód potwierdzający uwagę użytkownika o defekcie nagrody `log_growth_open_free_no_funding`: przy darmowym otwarciu (`0 bp`), darmowym trzymaniu do `truncated` (`0 bp`) i karze wyłącznie na zamknięciu (`−4,5 bp`) wspólna głowa widząca `account` uczy się otworzyć raz i nigdy nie zamykać. Decyzja o zmianie funkcji nagrody (symetryczny `log_growth` bez `open_free` vs dokładny `mark-to-close` z pełnym kosztem na wejściu i `0 bp` na wyjściu) u użytkownika ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §8) | rozbicie aktora na 2 głowy (domyślnie jedna wspólna głowa); test `size_frac_min = 0,10` |
| 12-29 07:25 | projekt | **Decyzje użytkownika dla przestrzeni `study_v2` (`nets2_ppo_space-2.0`, commit `965da32`):** zatwierdzone (1) poszerzenie horyzontu GAE (`γ ∈ [0,9980; 0,9999]`, `λ ∈ [0,950; 0,999]`, `rollout ∈ {120, 240, 480, 720}`, `num_envs ∈ {64, 128, 256}`, limit paczki `≤ 65 536`); (2) odchudzenie przestrzeni kosmetycznych pokręteł pod 64-próbowe TPE z pełnym rejestrem wyciętych/zamrożonych parametrów do ewentualnego powrotu w [docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §9; (3) `entropy_coef ∈ [5e-4; 5e-2] → 0`; (4) `lr_actor ∈ [5e-5; 1e-3]` + przełącznik `lr_anneal` (`→ 0,1×`); (5) naprawa skali numerycznej krytyka (`reward_scale = 100,0` dla `log_growth*`, `eps = 1e-8` w `_gae`) | przestrzeń `nets2_ppo_space-1.1` |
| 12-29 06:50 | projekt | **Zakończony pilot v5 (A vs B czystych nagród na jednej wspólnej głowie `target_side`, przed poprawką `reward_scale=100`, `43m 20s`, `0,54–0,77 GB` VRAM, czysty `argmax`, `0` liq):** względem v4 (`0/6`) oba nowe warianty odblokowały zyskowne zamykanie transakcji na wspólnej głowie (`mtc_conv s91 @ 6M`: `7` zamkn., **`+1,84 $`, `SQN +1,33`**, `DD 0,07%`; `sym_conv s92 @ 5M`: `2` zamkn., **`+0,12 $`, `SQN +2,90`**, `DD 0,01%`), ale `10/12` ziaren (w tym `0/6` `MLP`) wciąż wpadło w pułapkę dwustabilną (`FLAT→99,7% FLAT`, `LONG→99,8% LONG`) ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §8) | — |
| 12-29 07:15 | projekt | **Pilot v6 (`mtc` + `reward_scale=100` + `lr_anneal` + `ent 0,015→0`, `19m 11s`, `0,54–0,77 GB` VRAM) + pomiar na TRAIN Foldu 1 (`summary12`):** na samych `12` wyjściach mimo obudzenia krytyka (`ev = 0,45–0,81`) znów `0/6` dop., bo `summary12` odrabia `9 bp` dopiero po `12–48 h` (`+3 bp` po `4 h` vs `+53,5 bp` po `48 h`). Audyt pełnego `z_best` (`140` cech, `36` aktywnych osi PCA) ujawnił `3,4×` silniejszy sygnał `15 m` i `3,9–4,4×` silniejszy sygnał zmienności `15–60 m` OOS na Val1 ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §8) | — |
| 12-29 09:50 | projekt | **Przełomowy pilot v7 na pełnych `140` cechach (`ppo_stage3_t105_target_side_pilot_v7_140d`, commit `f3321de`, `38m 07s`, `1,27–1,61 GB` VRAM, czysty `argmax`, jedna wspólna głowa, `mtc` + `reward_scale=100`, `ent=0,04→0`, `lr_anneal`, zero obejść, krok `1 min`):** **`conv_w32_sig140` osiągnęło `3/3` dopuszczalne (`18/18` aktywnych checkpointów ES, `0` liq)**, `ev = 0,71–0,99` do `6M`, `pos% = 33–74%`, naturalna histereza z `account`, handel `LONG/SHORT` i pierwsze realne wyjścia SL/TP (`s92 @ 2M`: **`32` zamkn., `+2,10 $`, `SQN +0,874`, `DD 0,28%`, `2` SL / `1` TP, śr. nominał `34,3 $`**; `s90`: `34` zamkn., `−0,19 $`, `SQN −0,02`; `s91`: `103` zamkn., `−4,73 $`); `gru_w32_sig140` miało `0/3`. Gotowe do startu `ppo_stage3_study_v2` na przestrzeni `nets2_ppo_space-2.0` — decyzja o wejściu (`tylko 140` vs `12/140`) i budżecie u użytkownika ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §8) | piloty na samym `summary12` |
| 12-29 12:10 | projekt | **Decyzje użytkownika i start płaskiego study `ppo_stage3_study_v2` (`configs/ppo_stage3_study_v2.json`, `nets2_ppo_space-2.1` + `nets2_ppo_study-2.0`, `54/54` testów, pierwsza transza `--total 24` z `64`):** (1) tryb płaski **bez szczebli / bez ASHA** (osobna weryfikacja finalistów później na `3` nowych ziarnach `[102, 103, 104]`); (2) wyłącznie pełne **`140` cech** (`signal_slices = ["all"]`), `5` rodzin (`MLP/GRU/Conv/LRU/Attention`), zakresy całkowite okien (`MLP 1..16`, sekwencyjne `8..128 co 8` z bezstratnym pakowaniem `T ≤ 16`); (3) jedna wspólna głowa `target_side`, `size_frac_min = 0,01`, `log_growth_mtc_no_funding` + `reward_scale = 100`; (4) `2` świeże ziarna `[100, 101] × 6 144 000` decyzji (checkpointy co `1 024 000`), `n_startup = 15` (`5` baz 140-cechowych + `10` losowych → TPE); (5) ES po godzinowym **`sharpe_h`** przy `es_closes ≥ 2`, wczesny stop po pierwszym niezaliczonym foldzie (`val_closes ≥ 1`), natywne ograniczenia Optuny (`violation ∈ 1..6`, bez sztucznej kary `−1,0`), cel = średni per-seed złączony 3-mies. **`SQN`** (rozłączne miesiące, nigdy między ziarnami) ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §10) | 2-szczeblowe `ppo_stage3_study_v1`, kara `−1,0` w TPE, wejście `summary12` |
| 12-29 20:14 | projekt | **Zakończona pierwsza transza `ppo_stage3_study_v2` (`24/24`, `8h 04m`, `0` błędów, VRAM `0,52–2,03 GB`, `0` likwidacji):** `5/24` prób dopuszczalnych `6/6` (`3/5` dodatnie `SQN`), `19/24` niedopuszczalne (`18` na F1, `1` na F3: `p021` `5/6`). Constrained TPE przyspieszyło z `0/10` (`random`) do **`3/9` `6/6` + `1/9` `5/6`** (ostatnie 4 próby TPE `p020–p023`: `6/6, 5/6, 6/6, 6/6`). **Lider `#1`: `p020` (`TPE`, `Conv W=8 / Conv W=8`, `B=256`, `horyzont GAE ~337m`, `γ=0,9998 λ=0,997`, `ent=0,0087→0`) — `pooled_sqn = +0,4035` (`s100 +0,398`, `s101 +0,409`), `+2,36 $/3m`, `DD 1,14%`, `153` zamkn., `18` TP, nominał do `126 $` na F1**; `#2` `p003` (`MLP W=8`, `+0,3774`, `6/6`); `#3` `p022` (`Conv W=16 / LRU W=40`, `+0,0615`, `+2,17 $/3m`, `6/6`). Wszystkie najlepsze modele miały krótkie okno aktora `W ∈ [8, 16]` (`0/12` przy `W ≥ 40`). Study wstrzymane na `24/24` — decyzja o wznowieniu (do `48` / `64`) u użytkownika ([docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §10.1) | — |
