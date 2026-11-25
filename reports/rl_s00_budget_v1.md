# PPO s00: powtarzalność, budżet treningu i akcja docelowej ekspozycji (rl_s00_budget_v1)

Gałąź `rl/hyperliquid-env`, worktree `TrilevelOptTrader-rl`. Config `configs/rl_s00_budget_v1.json`, plan `data/rl/runs/s00_budget_v1/plan.json` (zamrożony przed treningiem), decyzja `decision.json`, plan wariantu akcji `actions_plan.json`, tabela `table.json` (kopie w `reports/rl_s00_budget_v1/`). Holdout od 2026-08-01 pozostał nieczytany.

Wspólne: s00 z przesiewu v2 (MLP, okno 1 min, szer. 128, 2 warstwy, lr 3e-4, gamma 0,999, entropia 0,01), cechy features2 (354 kolumny), skaler bloku (sha identyczne z v2: luty `0caa54731fe5f327`, kwiecień `bcd3336aabc96ebc`), harmonogram v2 (lowdisc, 1 iteracja na odwiedziny), bf16, reward = zmiana equity w USD, wykonanie central hyb + replay_depth, ciągłe konto od 100 USDC na segment oceny, mtm_v2, FLAT = 0. Luty 2026 = model trenowany na danych sprzed 1 lutego; kwiecień 2026 = osobny model sprzed 1 kwietnia. 49 iteracji = 3 010 560 decyzji, 98 = 6 021 120.

## 1. Budżet: 3 M vs 6 M

Seed 37: punkt 3 M to oryginalny `ckpt_0049.pt` v2 i jego ocena (czytane w miejscu, niezmienione); wznowienie z pełnego stanu (aktor, krytyk, Adam, RNG CPU/CUDA, pozycja w harmonogramie) do 98. Seed 38: od zera, checkpointy 49 i 98.

| blok | seed | decyzje | PnL netto USDC | dzienny log-wzrost | obrót USD | prowizje USDC | maks. obsunięcie |
|---|---:|---:|---:|---:|---:|---:|---:|
| luty | 37 | 3 M | +12.12 | +0.00409 | 4,846 | 2.18 | 3.1 % |
| luty | 37 | 6 M | −41.94 | −0.01942 | 70,478 | 31.72 | 57.7 % |
| kwiecień | 37 | 3 M | −5.56 | −0.00191 | 129 | 0.06 | 8.2 % |
| kwiecień | 37 | 6 M | −4.15 | −0.00141 | 299 | 0.13 | 9.4 % |
| luty | 38 | 3 M | −71.49 | −0.04481 | 53,842 | 24.23 | 72.5 % |
| luty | 38 | 6 M | −7.78 | −0.00289 | 2,521 | 1.13 | 10.4 % |
| kwiecień | 38 | 3 M | −0.44 | −0.00015 | 1,994 | 0.90 | 4.5 % |
| kwiecień | 38 | 6 M | −2.48 | −0.00084 | 277 | 0.12 | 5.1 % |

Różnica 6 M − 3 M:

| blok | seed | Δ dzienny log-wzrost | Δ PnL USDC | Δ obrót USD | Δ prowizje | Δ maks. obsunięcie |
|---|---:|---:|---:|---:|---:|---:|
| luty | 37 | −0.02351 | −54.07 | +65,633 | +29.53 | +54.6 p.p. |
| kwiecień | 37 | +0.00049 | +1.41 | +169 | +0.08 | +1.2 p.p. |
| luty | 38 | +0.04192 | +63.70 | −51,321 | −23.09 | −62.1 p.p. |
| kwiecień | 38 | −0.00069 | −2.03 | −1,716 | −0.77 | +0.6 p.p. |
| **średnia po blokach** | **37** | **−0.01151** | | | | |
| **średnia po blokach** | **38** | **+0.02062** | | | | |

Reguła: wzrost średniej przy obu seedach → przedłużenie do 196 iteracji. Seed 37 spada, seed 38 rośnie, więc poprawa się nie powtarza. Przedłużenia nie uruchomiono, wykonano porównanie akcji. Kierunek zmiany wyznacza luty, a w nim aktywność polityki: gdy obrót wynosi dziesiątki tysięcy USD, prowizje zjadają kapitał. Wynik po 3 M dla s37 luty (+12 USDC) nie powtarza się ani przy dłuższym treningu, ani przy seedzie 38.

Kontrola silnika: po przebudowie hlsim z nowym zestawem akcji ponowna ocena czterech checkpointów s00 po 6 M dała identyczne score (sprawdzane równością w `control-rev`). Stara akcja `taker_tpsl` nie zmieniła się. Z tej oceny pochodzą liczby odwróceń i zmian pozycji w tabeli niżej.

## 2. Akcja docelowej ekspozycji vs obecna akcja (6 M)

Nowy wariant (`action_set: taker_target`): ten sam PPO, MLP i seedy (identyczne wagi startowe co s00), od zera do 98 iteracji. Katalog głowicy handlowej ma ten sam rozmiar (10):
- KEEP = utrzymaj pozycję,
- cel 0 = zamknij,
- long / short × poziomy {0,1; 0,25; 0,5; 1,0}.

Silnik wysyła jedno taker IOC na różnicę cel − pozycja, z tą samą ochroną ceny. Zlecenie jest reduce-only, gdy tylko zmniejsza pozycję. Dźwignia, SL/TP, reguły marży, zaokrągleń i minimalnego nominału są bez zmian. Cel równy bieżącej pozycji jest zamaskowany.

**Definicja poziomu to mój wybór techniczny, nie Twoja decyzja.** Cel to `frac × największa pozycja osiągalna teraz po tej stronie`, czyli bieżąca pozycja (jeśli jest po tej stronie) plus to, co otwiera wolne saldo przy bieżącej dźwigni. Przy odwróceniu liczy się tylko wolne saldo, zgodnie z dotychczasową (założoną) regułą marży. Jeśli wolisz cel liczony od equity (np. `frac × dźwignia × equity`), trzeba to ustalić. Wtedy pełne poziomy przy otwartej pozycji częściej trafiałyby na odrzut MARGIN.

Testy przed treningiem: Rust `target_keep_increase_partial_reduction_reversal_and_close` i `target_mask_hides_targets_that_do_not_move_the_position` sprawdzają KEEP, zwiększenie, częściową redukcję reduce-only, odwrócenie jednym IOC, zamknięcie i maskę (44/44 testów silnika OK). Python `tests/test_rl_taker_target.py` przechodzi tę samą sekwencję na prawdziwym fragmencie i sprawdza, że override zmienia tylko `action_set`.

| blok | seed | wariant | PnL USDC | dzienny log-wzrost | obrót USD | prowizje | maks. obs. | odwrócenia | zmiany pozycji | minuty w pozycji |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| luty | 37 | s00 | −41.94 | −0.01942 | 70,478 | 31.72 | 57.7 % | 0 | 444 | 39,404 |
| luty | 37 | cel | +2.81 | +0.00099 | 2,390 | 1.08 | 4.8 % | 0 | 42 | 16,068 |
| kwiecień | 37 | s00 | −4.15 | −0.00141 | 299 | 0.13 | 9.4 % | 0 | 5 | 43,196 |
| kwiecień | 37 | cel | −2.18 | −0.00073 | 353 | 0.16 | 3.9 % | 0 | 13 | 42,708 |
| luty | 38 | s00 | −7.78 | −0.00289 | 2,521 | 1.13 | 10.4 % | 0 | 45 | 40,247 |
| luty | 38 | cel | +3.79 | +0.00133 | 25 | 0.01 | 3.7 % | 0 | 1 | 40,320 |
| kwiecień | 38 | s00 | −2.48 | −0.00084 | 277 | 0.12 | 5.1 % | 0 | 11 | 42,959 |
| kwiecień | 38 | cel | −3.16 | −0.00107 | 111 | 0.05 | 4.8 % | 0 | 5 | 43,135 |

Cel − s00 (dzienny log-wzrost): luty s37 +0.02041, kwiecień s37 +0.00068, luty s38 +0.00422, kwiecień s38 −0.00023. Średnia po blokach: **s37 +0.01054, s38 +0.00199**. Względem FLAT (0): cel jest powyżej w lutym (oba seedy, +2.8 i +3.8 USDC) i poniżej w kwietniu (oba seedy, −2.2 i −3.2 USDC). Średnia po blokach wynosi +0.00013/dobę przy każdym seedzie, czyli praktycznie FLAT.

Odwrócenia: 0 we wszystkich ośmiu przebiegach, w obu wariantach. Zmiana akcji nie wprowadziła odwróceń. Obrót i prowizje spadły w 3 z 4 par (wyjątek: kwiecień s37, +54 USD obrotu). Luty s38 z akcją celu to jedno wejście trzymane przez cały miesiąc (1 zmiana pozycji, 40 320 minut). To kierunkowy zakład, nie handel. W kwietniu oba warianty prawie cały czas trzymają małą pozycję i tracą kilka USDC.

## 3. Wniosek

- **Dłuższy trening:** brak powtarzalnej poprawy. Z 3 na 6 M średnia po blokach spada dla seedu 37 (−0.0115/dobę) i rośnie dla seedu 38 (+0.0206/dobę). Zmianę wyznacza luty i to, czy polityka wpada w intensywny handel (obrót 50–70 tys. USD, prowizje 24–32 USDC przy kapitale 100). Żaden z 8 punktów s00 nie jest powyżej FLAT poza oryginalnym s37 luty po 3 M.
- **Akcja docelowej ekspozycji:** względem s00 po 6 M wynik po kosztach jest lepszy przy obu seedach, w 3 z 4 par, głównie dzięki mniejszemu obrotowi i prowizjom. Względem FLAT poprawa nie jest powtarzalna: luty powyżej, kwiecień poniżej przy obu seedach, średnio ≈ 0. Zysk w lutym wynika z długiego trzymania jednej pozycji, a nie z decyzji handlowych. Odwróceń nie ma w żadnym wariancie.
- Ocena na 2 blokach × 2 seedach; luty i kwiecień były już używane do wyboru s00 w v2.

## 4. Artefakty

Checkpointy (wszystkie pełne, resumable):
- s00 seed 37: `data/rl/runs/window_hpo_v1/v2/runs/s00/{feb,apr}_s37/ckpt_0049.pt` (oryginał v2), `data/rl/runs/s00_budget_v1/runs/s00/{feb,apr}_s37/ckpt_0098.pt`
- s00 seed 38: `data/rl/runs/s00_budget_v1/runs/s00/{feb,apr}_s38/ckpt_0049.pt`, `ckpt_0098.pt`
- cel: `data/rl/runs/s00_budget_v1/runs/s00_target/{feb,apr}_s{37,38}/ckpt_0098.pt`

Wszystkie ścieżki są względem `D:\Cloud\filips19\github\TrilevelOptTrader-rl`. Krzywe equity: `eval_XXXX_central.npz` obok checkpointów, logi `data/rl/runs/s00_budget_v1/logs/`.

Kod: `src/trilevel_v1/rl/s00_budget.py`, launcher `scripts/run_rl_s00_budget.ps1 [-From freeze|budget|decide|extend|control-rev|actions|table]`. Silnik: `ActionSet::TakerTarget` w `rust/hlsim/src/engine.rs` (`target_lots`, `target_order`, maska), parser `taker_target` w `lib.rs`. `hpo_data.env_config` przyjmuje `research_parameters.action_set` (tylko `taker_tpsl` → `taker_target`). `hpo_eval` liczy dodatkowo `reversals` i `position_changes`.

Czas: trening 76–152 s na przebieg, ocena ~2 min na checkpoint, całość ok. 33 min.

Testy: Rust 44/44. Python: `test_rl_env`, `test_rl_taker_tpsl`, `test_rl_taker_target`, `test_rl_reward_scale` przechodzą. `test_perf_policy::test_row_iteration_not_growing` nie przechodzi tak samo na commicie bazowym `e6216a7` (`execdepth_report.py`, `features2.py`, pliki nie zmieniane tutaj).
