# rl_mlp_oracle_v6 — rozszerzenie TPE do 12 godzin

Wygenerowano 2026-11-29T14:55:24.184010+00:00. To samo study `rl_mlp_oracle_v6` na istniejącym `optuna.db`; TPE od triala 103, nowy `TPESampler(n_startup_trials=0, seed=37 + numer)` na trial, ta sama przestrzeń (MLP 1–7 warstw + clip_mode / clip_tail), ocena i reguła zamknięć; pierwotne 103 próby bez zmian w bazie.

## Czas

- start rozszerzenia 2026-11-29T02:54:44Z, deadline 2026-11-29T14:54:44Z (12 h, zapisany raz w `data/rl/runs/mlp_oracle_v6/extension.json`; wznowienie procesu zachowuje ten sam deadline). Koszt diagnozy TCN poza tym limitem.
- deadline sprawdzany przed `ask` / wznowieniem, przed każdym batchem treningu, przed walidacją lipcową, przed treningiem seeda i przed każdym replayem miesięcznym.

| sesja | start | koniec | powód zatrzymania | ukończone na starcie | RUNNING po sesji |
|---:|---|---|---|---:|---|
| 1 | 2026-11-29T02:54:44 | 2026-11-29T14:54:44 | deadline (batch 1121 of epoch 3) | 103 | [418] |

## Nowe próby

- nowe próby: 315 ukończonych (COMPLETE 205, PRUNED 110, FAIL 0); pozostawione do wznowienia (RUNNING, bez wartości w Optunie): [418].
- PRUNED = miesiąc z zerem zamknięć (ograniczenie `zero_close_month = +1`); miejsca pierwszych odrzuceń: t107: seed 38 2026-08, t110: seed 37 2026-08, t112: seed 37 2026-08, t114: seed 38 2026-08, t120: seed 38 2026-08, t126: seed 37 2026-08, t131: seed 39 2026-08, t135: seed 37 2026-08, t137: seed 37 2026-08, t138: seed 38 2026-08, t139: seed 37 2026-10, t142: seed 37 2026-08, t159: seed 37 2026-08, t169: seed 38 2026-08, t171: seed 38 2026-08, t172: seed 37 2026-08, t173: seed 39 2026-08, t174: seed 37 2026-08, t177: seed 37 2026-08, t178: seed 38 2026-08, t179: seed 37 2026-08, t181: seed 38 2026-08, t183: seed 39 2026-08, t185: seed 37 2026-08, t187: seed 39 2026-08, t190: seed 39 2026-08, t195: seed 37 2026-08, t197: seed 37 2026-08, t207: seed 37 2026-08, t210: seed 37 2026-08, t212: seed 37 2026-08, t217: seed 37 2026-08, t220: seed 37 2026-08, t226: seed 38 2026-08, t228: seed 37 2026-08, t230: seed 37 2026-08, t231: seed 39 2026-08, t236: seed 38 2026-08, t238: seed 38 2026-08, t240: seed 38 2026-08, t241: seed 37 2026-08, t242: seed 38 2026-08, t244: seed 39 2026-08, t247: seed 39 2026-08, t250: seed 37 2026-08, t251: seed 37 2026-08, t253: seed 37 2026-08, t254: seed 38 2026-08, t257: seed 37 2026-08, t258: seed 37 2026-08, t259: seed 37 2026-08, t262: seed 37 2026-08, t263: seed 38 2026-08, t266: seed 37 2026-08, t267: seed 37 2026-08, t268: seed 38 2026-08, t274: seed 37 2026-08, t275: seed 39 2026-08, t277: seed 37 2026-08, t280: seed 37 2026-08, t283: seed 37 2026-08, t287: seed 37 2026-08, t289: seed 38 2026-08, t295: seed 39 2026-08, t297: seed 38 2026-08, t301: seed 37 2026-08, t303: seed 37 2026-08, t304: seed 38 2026-08, t306: seed 39 2026-08, t310: seed 37 2026-08, t312: seed 37 2026-08, t313: seed 38 2026-08, t315: seed 37 2026-08, t317: seed 37 2026-08, t319: seed 37 2026-08, t320: seed 39 2026-09, t322: seed 39 2026-08, t324: seed 39 2026-08, t326: seed 37 2026-08, t328: seed 39 2026-08, t329: seed 38 2026-08, t330: seed 37 2026-08, t331: seed 37 2026-08, t332: seed 37 2026-08, t333: seed 37 2026-08, t335: seed 39 2026-08, t336: seed 38 2026-08, t340: seed 37 2026-08, t344: seed 37 2026-08, t347: seed 38 2026-08, t349: seed 39 2026-08, t355: seed 37 2026-08, t361: seed 37 2026-08, t366: seed 37 2026-08, t373: seed 37 2026-08, t380: seed 37 2026-08, t381: seed 38 2026-08, t383: seed 38 2026-08, t384: seed 37 2026-08, t385: seed 37 2026-08, t386: seed 37 2026-08, t393: seed 37 2026-08, t397: seed 37 2026-08, t398: seed 39 2026-08, t400: seed 38 2026-08, t401: seed 37 2026-08, t407: seed 37 2026-08, t408: seed 37 2026-08, t411: seed 37 2026-08, t417: seed 38 2026-08.
- najlepszy nowy wynik: trial 168 -4 778.93 USDC (średnia 9 -3 693.25, dolny tercyl -5 864.60), [42 silu do 0.295 | 548 silu no-do | 66 relu do 0.290 | 344 silu no-do | 505 relu no-do | 538 relu no-do] H 106 lr 0.00124 wd 1.12e-05 clip q0.9871
- lider przed rozszerzeniem: trial 38 -5 068.40; lider po rozszerzeniu: trial 168 -4 778.93 (zmiana lidera); Optuna best_trial 168 -4 778.93.
- żadna próba nie ma dodatniego score (FLAT = 0 USDC): najlepszy -4 778.93.

### Pięć najlepszych po rozszerzeniu

| miejsce | trial | faza | score | średnia 9 | dolny tercyl | konfiguracja |
|---:|---:|---|---:|---:|---:|---|
| 1 | 168 | rozszerzenie | -4 778.93 | -3 693.25 | -5 864.60 | [42 silu do 0.295 | 548 silu no-do | 66 relu do 0.290 | 344 silu no-do | 505 relu no-do | 538 relu no-do] H 106 lr 0.00124 wd 1.12e-05 clip q0.9871 |
| 2 | 237 | rozszerzenie | -4 830.37 | -4 428.20 | -5 232.54 | [67 silu do 0.245 | 397 silu do 0.297 | 68 relu do 0.255 | 275 relu do 0.093 | 424 relu do 0.150 | 341 relu do 0.121 | 325 relu do 0.032] H 108 lr 0.00281 wd 2.92e-06 clip q0.9828 |
| 3 | 191 | rozszerzenie | -4 881.38 | -4 160.49 | -5 602.27 | [180 silu do 0.295 | 471 gelu no-do | 106 relu do 0.140 | 470 relu do 0.268 | 507 relu no-do | 676 relu do 0.194 | 71 relu no-do] H 119 lr 0.00156 wd 5.89e-06 clip q0.9849 |
| 4 | 134 | rozszerzenie | -4 949.19 | -4 478.64 | -5 419.75 | [31 silu do 0.296 | 565 gelu no-do | 60 relu do 0.197 | 491 relu do 0.230 | 498 relu no-do | 518 relu do 0.107 | 95 relu no-do] H 116 lr 0.00154 wd 7.05e-06 clip q0.9906 |
| 5 | 38 | tpe | -5 068.40 | -4 366.98 | -5 769.82 | [35 silu do 0.293 | 118 silu no-do | 241 silu do 0.156 | 237 gelu no-do | 553 silu no-do | 120 relu do 0.213 | 1004 relu do 0.006] H 112 lr 0.00284 wd 8.97e-06 clip q0.9852 |

## Audyt `n_layers` przed rozszerzeniem (103 próby)

`suggest` v6 = `mlp_oracle4.suggest` (+ clip): `n_layers = suggest_int('n_layers', 1, 7)`; rozkład w bazie IntDistribution(1, 7, 1); poza 1–7: brak. Zakres zgodny z ustalonym 1–7, bez rozbieżności.

| warstwy | Random: propozycje / dopuszczalne / najlepszy | TPE: propozycje / dopuszczalne / najlepszy | rozszerzenie: propozycje / dopuszczalne / najlepszy |
|---:|---|---|---|
| 1 | 6 / 6 / -8 718.58 | 0 / 0 / – | 0 / 0 / – |
| 2 | 1 / 1 / -8 165.50 | 0 / 0 / – | 0 / 0 / – |
| 3 | 7 / 7 / -7 457.58 | 0 / 0 / – | 0 / 0 / – |
| 4 | 2 / 2 / -7 350.87 | 0 / 0 / – | 1 / 1 / -7 411.32 |
| 5 | 1 / 1 / -8 997.44 | 0 / 0 / – | 9 / 7 / -6 538.51 |
| 6 | 5 / 4 / -6 985.76 | 19 / 15 / -5 987.99 | 83 / 63 / -4 778.93 |
| 7 | 3 / 2 / -8 570.96 | 56 / 37 / -5 068.40 | 222 / 134 / -4 830.37 |

Start z v5 (poza budżetem): 6 warstw 1 próba, 7 warstw 2 próby. TPE od triala 28 proponował wyłącznie 6 i 7 warstw — to wynik audytu (koncentracja samplera), nie ograniczenie przestrzeni.

## Test deadline'u i wznowienia (kopia bazy)

Kopia `optuna.db` i `ledger.json` w `checks/extension` (`extension_check.json`, ok = True):
1. deadline 100 s po starcie: zatrzymanie `batch 466 of epoch 1`, RUNNING [103] bez wartości, wcześniejsze 103 próby bez zmian, zapisane artefakty triala w toku: 16 plików.
2. ponowne uruchomienie z tym samym (minionym) deadline'em: `session start`, brak nowego `ask`, baza i pliki bez zmian (ok = True).
3. tylko w teście deadline przesunięty: trial 103 wznowiony z tymi samymi parametrami (True), zapisane treningi / replaye użyte ponownie bez zmian plików (True), zakończony COMPLETE z wartością -6 080.08; kolejny trial zatrzymany na deadline'ie (`batch 1681 of epoch 4`).

Te same numery triali w kopii testowej i w rozszerzeniu (103, 104, 105, 106): identyczne cfg_id, status i wartość = True (TPE z seedem 37 + numer na tej samej historii i deterministyczny trening; w kopii trial z przerwaniem był wznowiony).

## Pliki

- baza i ledger: `data/rl/runs/mlp_oracle_v6/optuna.db`, `ledger.json` (lokalnie)
- deadline i sesje: `data/rl/runs/mlp_oracle_v6/extension.json`; audyt `audit_n_layers.json`
- tabela nowych prób: `reports/rl_mlp_oracle_v6_extension/trials.csv`
