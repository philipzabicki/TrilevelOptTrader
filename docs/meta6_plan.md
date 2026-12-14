# Stage 1 rerun (meta-study v6): plan draft

Status: ZATRZYMANE 2026-12-14 20:18 (decyzja użytkownika) po 71 zakończonych próbach (t00–t70) ze 100 zatwierdzonych. t71 zaproponowana, nieliczona. Sprawdzenia końcowego nie wykonano. Najlepsze 10 prób to próby startowe następnego badania. Podsumowanie: [reports/meta6_summary.md](../reports/meta6_summary.md).

## Why

The meta-study v5 (100 trials) was driven by the Student's relative CE drop. The stage objective moved to SQN
only afterwards (2026-12-12 00:50): the finished trials were rescored (`meta5_pnl_v2`) and the leader t70 was chosen
by a seed check (`meta5_sqn_seeds_v1`). The sampler never searched by SQN. v6 searches by SQN directly and uses the
new feature selector.

## What changes

| Part | v5 | v6 |
|---|---|---|
| Objective seen by TPE | Student relative CE drop, mean of 3 folds | SQN of the Student's trades after costs, the `meta5_pnl_v2` rule: hlsim as in PPO (taker_target, 1x, 1000 USDC), theta 0..0.8 step 0.1, (checkpoint, theta) chosen on the 2 ES weeks of each fold by SQN among pairs with >= 1 close, value on the pooled validation months, inadmissible = -1 |
| Feature selector | v5 greedy, fixed generator order, accept score > 0 | rounds selector (`selbake_real.run_rounds`): phase 1 one TPE study per generator against BASE25 (same budget split, 1024 per pass), top 8 distinct configurations each to a pool; phase 2 rounds add the best pool configuration while its score > 0.0002; no per-generator limit (user 2026-12-13, `reports/selector_bakeoff/rounds_vs_greedy.md`) |

## What stays

Search space and Oracle (f/mode, h_min, tau, W), label engine, BASE25 base-2.3-mc, generator domains, the v5 score
(F0 150 trees depth 4, correction 8 trees depth 3, time-shift control, study sample 24576/4096), Student recipe
(GRU, dense checkpoints, patience 3, max 15 epochs, ES on the 2 weeks before validation), calendar: data to
2026-12-01, 3 folds validating Aug/Sep/Oct 2026, holdout November never read. The v5 modules are not edited
(their hash is part of saved plan keys); v6 is a new driver module.

## Evidence to keep in mind

- SQN of one trial varies strongly with the seed: t70 over seeds 37-41 = 1.21, -0.38, 0.67, -0.28, 0.80
  (`reports/meta5_pnl_v2/seeds.json`). A single-seed SQN is a noisy signal for TPE.
- The rounds selector is at the level of v5 on an independent referee month (+0.10 pt, noise) with a cleaner rule;
  it is slower (about 14 min per selection at threshold 0 vs about 5; threshold 0.0002 accepts fewer
  configurations, so fewer rounds; not timed separately).

## Decisions (user, 2026-12-13 23:51)

- Seeds per trial in the search: 2; trial value = mean SQN of the 2 seeds (inadmissible seed rule: `null`, see below).
- Final check: top 5 by search value on 5 seeds.
- Start: seed trials = the top of the previous studies (v5 included); then random points from a Latin hypercube;
  then TPE.
- Wall time per trial: measured on the laptop from the v5 ledger and result files before the budget.

## Decisions (user, 2026-12-14 00:13)

- Seed trials: the top 5 of v5 (by SQN, `meta5_pnl_v2` rescoring).
- A trial with any inadmissible seed = -1.
- Final check: the 2 search seeds count; 3 more seeds for each of the top 5.
- Budget: about 100 trials in total (to confirm before the start, after the speed-up work).
- The user asked to speed up the run first (profiling, better use of the laptop, Rust where it pays).

## Decisions (user, 2026-12-14 00:06)

- Search space: unchanged from v5 (no h_min / f narrowing).
- Lagrangian relaxation of the Oracle budget: later (a research item, not part of v6).
- Latin hypercube: 20 points.
- Write the v6 driver following the pipeline design (`reports/meta6_timing.md` §7.3).

## Driver (written 2026-12-14, nothing started)

`python -m trilevel_v1.extopt.meta6`, config `configs/meta6_v1.json`, run directory
`data/results/trilevel/trilevel_meta_v6` (exact Oracle references shared with v5).

- Start list: t70, t09, t57, t20, t55 (top 5 of v5 by SQN), then 20 Latin-hypercube points (fresh draw, seed 38: the
  v5 draw holds t09 and t20), then TPE (the v5 sampler, proposed only after every earlier trial is told).
- Per trial: Oracle path + labels in one child (20 threads when a path is missing), then one child per seed:
  rounds selector (`featgen/rounds6.py`) on the agreed calendar -> Student trained once per fold, every checkpoint kept ->
  hlsim replay of all (checkpoint, theta) pairs on the ES weeks -> pair by SQN -> validation replay of that pair ->
  SQN of the pooled validation trades. Trial value = mean of the 2 seeds; any inadmissible seed -> -1.
- Seeds: search 37 and 38, final check 39, 40, 41 on the top 5 (`--final`).
- Execution model of the replay: the fill-price curves of PPO (see decision 2026-12-14 01:57 below).
- Budget: `total_trials` is `null`; the run starts only with `--start --total N` after the user approves N.
- Check: a stored `meta5_sqn_seeds_v1` run (t70, seed 38) reproduced with the driver's training, engine setup and
  SQN choice: early-stopping history, ES PnL / closes / trades of all pairs, chosen pairs, validation trades and
  SQN -0.3808 identical bit for bit (`--check-v5`).

## Decision (user, 2026-12-14 01:57, decision card)

- First switch v6 to the fill-price curves PPO uses since 2026-12-13, then start v6 with 100 trials.
- Done: hlsim built from `rust/hlsim` of main (no source change; `cargo test --no-default-features --release` 59 passed,
  `tests/test_rl_env.py` 17 passed) into `.cache/pylib` of the main checkout, prepended to `PYTHONPATH` of the seed runs
  (the PPO worktree's own build is not touched); `configs/meta6_v1.json` `execution_model` = `curve` (taker env of
  7c08f67, table `data/results/fillcurve/curve_table_v1.f32` checked by sha256); the env equals the PPO env except the
  comment key. The pyd and table hashes are part of the saved plan.
- Fee schedule: the coordinator switches `src/hlhist/fee_schedule_history.json` to CRLF while it runs (the v5 exact
  references were keyed with those bytes) and restores LF on exit; git keeps LF. After a crash: restore it with
  `git checkout -- src/hlhist/fee_schedule_history.json` before committing.

## Poprawka samplera (użytkownik, 2026-12-14 14:00, karta decyzji)

Od propozycji t42 TPE jest wielowymiarowy: Optuna `TPESampler(multivariate=True, group=True)`, z tym samym ziarnem
każdej propozycji (`space.sampler_seed`) i tym samym `n_startup_trials`. Próby t00–t41 zachowują swoje parametry
i wartości. t25–t41 zaproponował domyślny TPE z v5 i przy opisie wyników trzeba to pamiętać.

- Poprawka jest zapisana w `configs/meta6_v1.json` (`sampler_amendments`). Polecenie `python -m trilevel_v1.extopt.meta6 --amend`
  wpisuje ją do zapisanego planu: stary plan trafia do `plan_before_amendment1.json`, a zapis z kluczami planu
  i sprawdzeniem do `plan_amendments.json`.
- `--amend` odmawia, jeśli zmieniło się coś poza poprawką samplera, hashem configu i hashem sterownika, oraz wtedy,
  gdy nowa poprawka nie zaczyna się od następnej propozycji.
- Przed wpisaniem `--amend` sprawdza, czy obecny kod odtwarza każdą zapisaną propozycję TPE. Wszystkie 17
  propozycji (t25–t41) wyszły identyczne. To samo można sprawdzić poleceniem `--check-proposals`; robi to też test
  `tests/test_meta6.py::test_sampler_amendment_and_proposal_replay`.
- Przestój: koordynator zatrzymany 13:01 UTC, wznowiony 13:03 UTC. Zatrzymanie przerwało próbę t41, która
  liczyła się od 2 minut. Jej przebiegi ziaren ruszyły od nowa, a wynik jest deterministyczny.

**Sprawdzenie po przełączeniu (2026-12-14 14:13).** Poprawka niczego nie zmienia w propozycjach. W Optunie 5.0.0
(tej samej co w v5) domyślny `TPESampler(multivariate=None)` w badaniu jednokryterialnym działa już jako TPE
wielowymiarowy (`_is_multivariate` zwraca True). v5 i t25–t41 korzystały więc z niego od początku. `group=True`
daje te same grupy co dotychczasowy sposób: f, istniejące tylko w trybie skończonym, i tak losowano osobno, bo tylko
t08 ma tryb bez limitu. Dla t42 domyślny i zmieniony sampler dają bit w bit tę samą propozycję
(f 104,21; h_min 160; τ 2,16e-05; W 59). Poprawkę zostawiamy jako zapis decyzji; na wyniki nie wpływa.

## Poprawka wartości dla TPE (użytkownik, 2026-12-14 16:57, karta decyzji)

Od propozycji t56 próba z niedopuszczalnym ziarnem albo z odrzuconymi etykietami trafia do TPE jako najgorszy
dopuszczalny wynik wśród zakończonych prób minus 1. Wartość ta liczy się na nowo przy każdej propozycji
(`tell_amendments` w configu, `meta6.tpe_history`).

Powód: stała −1 nie była karą. Do t49 13 dopuszczalnych prób miało wynik niższy niż −1, a mediana wynosiła −0,72,
więc niedopuszczalne rejony przyciągały TPE.

Zapisane wartości (−1), wybór lidera i sprawdzenie końcowe zostają bez zmian. Każda nowa propozycja zapisuje
w `sampler.tell_amendment` wartość, jaką dostały niedopuszczalne próby.

Koordynator proponuje następną próbę w tym samym kroku, w którym zapisuje wynik poprzedniej, więc nie ma chwili
„między próbami”. Zatrzymałem go zaraz po propozycji t55 (16:08:16 UTC), która powstała jeszcze po staremu, zanim
ruszyły jej przebiegi ziaren. Żadnego przebiegu ziarna nie przerwałem; przerwałem tylko przygotowanie t55, które
ruszyło od nowa. Wznowienie nastąpiło o 16:08:50 UTC, czyli po około 35 s przestoju.

`--amend` sprawdził przed zapisem, że wszystkie wcześniejsze propozycje TPE (t25–t55) się odtwarzają.
Test: `tests/test_meta6.py::test_tell_amendment_worst_admissible_minus`.

## Poprawka techniczna: wątki selekcji 6 → 9 (użytkownik, 2026-12-14 19:15)

Od próby t68 każdy przebieg ziarna używa 9 wątków selektora zamiast 6 (`technical_amendments` w configu).

Pomiar podczas t66 (2 minuty): CPU całej maszyny średnio 37,5% z 20 wątków, wolny RAM co najmniej 38,7 GB z 64 GB,
GPU 99%. Liczba 9 odpowiada 9 rodzinom cech pierwszej fazy, liczonym równolegle; dwa ziarna razy 9 daje 18 z 20
wątków. Liczba wątków nie zmienia propozycji ani wyników: partie select5 ustala config, a rounds6 dał wyniki
identyczne bit w bit.

`--amend` dopuszcza w poprawce technicznej wyłącznie liczby wątków i sprawdza, że obowiązują od pierwszej próby,
której ziarna jeszcze nie ruszyły. Koordynator zatrzymany zaraz po propozycji t68 (18:34:00 UTC), zanim ruszyły
jej ziarna, i wznowiony o 18:34:27 UTC.
