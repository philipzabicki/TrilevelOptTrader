# Pilot A/B: 87 cech t136 w PPO market taker (rl_t136_ppo_pilot_v1)

Gałąź `rl/hyperliquid-env`, config `configs/rl_t136_ppo_pilot_v1.json`, kod `src/trilevel_v1/rl/t136_ppo.py`, `t136_ppo_report.py`, `scripts/rl_t136_reference_forward.py`, `scripts/run_rl_t136_ppo.ps1`. Wyniki: `data/rl/runs/t136_ppo_pilot_v1` (plan, testy, wektory t136, przebiegi), tabele `reports/rl_t136_ppo_pilot_v1/`. Wyłącznie development; holdout (od 2026-08-01) zamknięty: 87 kolumn ma NaN na wierszach holdoutu i żaden replay ich nie czyta.

## Wynik

- **Lipiec, checkpoint 98 (wynik główny, 3 pary):** średnia B−A +1.15 USD (mediana +1.82); B lepszy od A w 2/3 parach, B lepszy od FLAT w 2/3, A lepszy od FLAT w 2/3. Średni PnL A -0.42, B +0.73 USD z 100 USDC; średnie prowizje A 0.24, B 2.08 USD.
- jul @ 49: B−A średnio -10.59 USD, B > A 1/3, B > FLAT 1/3, A > FLAT 2/3.
- feb @ 98 (diagnostyka): B−A średnio -61.41 USD, B > A 1/3, B > FLAT 1/3, A > FLAT 1/3.
- feb @ 49 (diagnostyka): B−A średnio +39.60 USD, B > A 1/3, B > FLAT 1/3, A > FLAT 0/3.
- apr @ 98 (diagnostyka): B−A średnio -4.26 USD, B > A 1/3, B > FLAT 1/3, A > FLAT 2/3.
- apr @ 49 (diagnostyka): B−A średnio +3.64 USD, B > A 1/3, B > FLAT 2/3, A > FLAT 2/3.

## Ustawienie

- **PPO** = s00 z `rl_window_hpo_v2`, tak jak w etapie PPO arch study (`9f0c6b4`): MLP W1, 2 × 128 tanh, LayerNorm na całym wejściu, osobny aktor i krytyk; lr 3e-4, γ 0,999, entropia 0,01; PPO batch 1024 × horyzont 60 = 61 440 decyzji na iterację, 4 epoki, minibatch 4096, λ 0,95, clip 0,2, smooth-L1 krytyka, max grad 1,0; harmonogram low-discrepancy (1 iteracja na wizytę fragmentu), bf16 autocast. Nagroda ΔE w USDC (`equity_delta_v1`, skala 1), start 100 USDC, decyzja co minutę, akcje `taker_tpsl` (zlecenie z rozmiarem, dźwignia, SL, TP), wykonanie hyb + replay_depth (central), prowizje i funding bez zmian. Pełny config: `plan.json` (`ppo_config`, `env_config`, `params`).
- **Budżet i checkpoint:** 98 iteracji = 6 021 120 decyzji, checkpointy 12, 25, 49, 98. Wynik główny przy stałym checkpoincie 98 (protokół finału arch study), 49 pokazany; bez wyboru checkpointu na wynikach.
- **Trening (oba warianty, wszystkie seedy):** 62 fragmentów 7-dniowych od 2025-05-06 do 2026-07-01 (koniec wyłączny; ostatni fragment 2026-06-28–2026-07-01), czyli blok `jul` bazowego pilota. Skaler PPO na [2025-05-06, 2026-07-01). Sześć treningów pozwala na jeden zakres na wariant i seed; wybrano ten kończący się razem z wierszami treningowymi t136.
- **Replay** (ciągły rachunek od 100 USDC na segment, deterministyczny wybór akcji, wycena mtm_v2, FLAT = 0):
  - `jul` — główny (po końcu treningu PPO i t136): 2026-07-01 → 2026-07-08; 2026-07-09 → 2026-08-01 (2026-07-08 wyłączony: luka mark)
  - `feb` — diagnostyka (w treningu PPO i t136): 2026-02-01 → 2026-03-01
  - `apr` — diagnostyka (w treningu PPO i t136): 2026-04-01 → 2026-05-01
  Luty i kwiecień leżą w zakresie treningu PPO i w wierszach treningowych t136 (etykiety t68 z tych miesięcy), więc są **diagnostyką**. Każdy replay modelu używa tabeli jego treningu (skaler `jul` + jego 87 kolumn).
- **Warianty:** A = 354 cechy PPO + 87 zer, B = 354 cechy PPO + 87 wartości t136 sparowanego seedu. Seed PPO s ↔ seed t136 s. Te same wagi początkowe aktora i krytyka w parze (sprawdzone), te same fragmenty i starty epizodów.

## t136

- Trial 136 `rl_tcn_oracle_v3` (`124a8e8463f67c33`): d 87, bloki k2d1 / k9d1 / k3d9 / k8d4, SiLU, dropout 0,174 (nieaktywny w eval), bez LN i skip, okno 2 min, głowica 87 → 58 (SiLU) → 3. Checkpointy bloku 2026-07 (wiersze z etykietą przed 2026-07-01), wybrane na walidacji lipcowej:
  - s37: 6/32 epoki 1 (460 aktualizacji), CE 0.65012, sha `8aa335f3f920358c`
  - s38: 6/32 epoki 1 (460 aktualizacji), CE 0.63460, sha `b6d033dd7ad46d35`
  - s39: 4/32 epoki 1 (307 aktualizacji), CE 0.65895, sha `802c02e57c045ead`
- Wejście: 354 cechy features2 w kolejności treningu, imputacja medianą i standaryzacja zapisanym skalerem 2026-07 (dopasowany ponownie: sha `917c7021bf5d06e9`, 627 191 wierszy, zgodny). Wektor wiersza r = wyjście ostatniego bloku TCN dla najnowszej pozycji okna [r−1, r], float32, eval(), bez gradientów, ustawienia numeryczne treningu t136 (bez TF32, algorytmy deterministyczne), batch ewaluacji 4096; liczony raz na seed dla wierszy 1 … dev−1 i zapisany (`t136_vectors/s*.npz`, sha w `vectors.json`).
- **Oś czasu:** obserwacja w chwili decyzji t używa ostatniego wiersza features2 dostępnego w t − 200 ms (opóźnienie obserwacji środowiska); wiersz minuty m jest dostępny od m + 1 min. Np. decyzja 2026-07-15 12:00 → wiersz minuty 11:58 (dostępny 11:59), okno t136 = minuty 11:57 i 11:58; to ten sam wiersz, który dostaje 354-kolumnowa część obserwacji PPO.
- Skala wektorów (s37): średnia 0.219, odchylenie 1.151, |x| p99 3.23, min / max -90.3 / 88.1; odchylenia wymiarów 0.59–1.30. Wektory dołączone bez dodatkowej standaryzacji (wejście MLP i tak przechodzi przez LayerNorm).

## Testy integracji (przed pełnym treningiem)

- **Odtworzenie t136:** głowica na zapisanych wektorach daje dokładnie zapisane logity walidacji lipcowej (44 640 wierszy) i predykcji lipcowej (44 639) dla 3/3 seedów, różnica 0 (tak); ponowne przeliczenie wycinka bitowo równe.
- **Wektor otrzymywany przez PPO vs niezmodyfikowany forward t136** (te same dwie minuty, 2026-07-15 12:00 i 12:01; referencja = oryginalny kod `tcn_oracle2.build_model` z worktree mlp6, hook na ostatnim bloku; po stronie PPO = wejście pierwszej warstwy sieci aktora, kolumny 355–441):
  - s37: wiersze [691270, 691271]; max |Δ| vs referencja 1.19e-06 (w tolerancji: True, bitowo: False); wejście = zapisana tabela bitowo: True; batch vs pojedynczy krok: 2 minuty 1.19e-06, 64 losowe wiersze 1.91e-06 (w tolerancji: True)
  - s38: wiersze [691270, 691271]; max |Δ| vs referencja 1.19e-06 (w tolerancji: True, bitowo: False); wejście = zapisana tabela bitowo: True; batch vs pojedynczy krok: 2 minuty 1.19e-06, 64 losowe wiersze 1.91e-06 (w tolerancji: True)
  - s39: wiersze [691270, 691271]; max |Δ| vs referencja 1.31e-06 (w tolerancji: True, bitowo: False); wejście = zapisana tabela bitowo: True; batch vs pojedynczy krok: 2 minuty 1.31e-06, 64 losowe wiersze 1.91e-06 (w tolerancji: True)
  Tolerancja ustalona przed testem: |Δ| ≤ 1e-5 · max(1, |ref|). Różnice ~1e-6 wynikają z innego kształtu batcha (inne kernele GEMM); obliczenia o tym samym kształcie są bitowo równe.
- **Przyczynowość** (wiersz r = 691270, surowy wiersz r+1 ustawiony na +1000 i osobno na NaN): wektor t136 wiersza r bitowo bez zmian (True / True), wiersz r+1 zmieniony (True / True); obserwacja PPO w t bitowo bez zmian (True / True), w t+1 zmieniona (True / True).
- **Smoke A / B** (1 iteracja PPO, 61 440 decyzji, blok jul, s37): wejście sieci 465 = 441 cech + 24 pola konta; A: 87 kolumn = 0 w 8192 obserwacjach (True); B: 87 kolumn = tabela t136 (True), skończone. Identyczne wagi początkowe A i B: aktor True, krytyk True. Aktualizacja zmienia aktora; tabela niezmieniona, poza parametrami optymalizatora, bez gradientu. Wagi t136 po aktualizacji PPO identyczne (sha stanu przed = po: True, plik checkpointu bez zmian: True).
- **Potok:** ten sam runner bez dodatkowych kolumn trenuje s00 jul s37 do 12 iteracji z aktorem i krytykiem bitowo równymi zapisanemu `ckpt_0012.pt` arch study (True / True), skaler d9dc02af5d94e69b = zapisany.

## Tabele

FLAT = 0 USD (protokół v2), więc „vs FLAT” = PnL netto. Zamknięcie = krok, po którym pozycja jest zerowa, a przed nim nie była (z SL / TP / likwidacją); odwrócenie long ↔ short w jednym kroku liczone osobno.

#### jul, checkpoint 98 — główny (po końcu treningu PPO i t136)

| seed | PnL A | PnL B | B−A | A vs FLAT | B vs FLAT | prowizje A / B | obrót A / B | zamknięcia A / B | rewersy A / B | wynik dzienny A / B | wyczerpany A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 37 | -3.58 | +8.03 | +11.61 | -3.58 | +8.03 | 0.18 / 0.34 | 392 / 766 | 4 / 12 | 0 / 0 | -0.00122 / +0.00256 | nie / nie |
| 38 | +0.20 | +2.02 | +1.82 | +0.20 | +2.02 | 0.44 / 0.02 | 986 / 49 | 13 / 0 | 0 / 0 | +0.00007 / +0.00067 | nie / nie |
| 39 | +2.13 | -7.86 | -9.99 | +2.13 | -7.86 | 0.10 / 5.88 | 225 / 13,074 | 4 / 27 | 0 / 0 | +0.00070 / -0.00268 | nie / nie |

#### jul, checkpoint 49 — główny (po końcu treningu PPO i t136)

| seed | PnL A | PnL B | B−A | A vs FLAT | B vs FLAT | prowizje A / B | obrót A / B | zamknięcia A / B | rewersy A / B | wynik dzienny A / B | wyczerpany A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 37 | -3.42 | -23.59 | -20.17 | -3.42 | -23.59 | 0.67 / 1.45 | 1,489 / 3,224 | 15 / 21 | 0 / 0 | -0.00115 / -0.00875 | nie / nie |
| 38 | +1.71 | +2.24 | +0.53 | +1.71 | +2.24 | 0.03 / 0.10 | 59 / 230 | 0 / 4 | 0 / 0 | +0.00057 / +0.00074 | nie / nie |
| 39 | +1.62 | -10.51 | -12.13 | +1.62 | -10.51 | 0.02 / 0.94 | 39 / 2,078 | 0 / 20 | 0 / 0 | +0.00054 / -0.00362 | nie / nie |

#### feb, checkpoint 98 — diagnostyka (w treningu PPO i t136)

| seed | PnL A | PnL B | B−A | A vs FLAT | B vs FLAT | prowizje A / B | obrót A / B | zamknięcia A / B | rewersy A / B | wynik dzienny A / B | wyczerpany A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 37 | -10.63 | +3.78 | +14.42 | -10.63 | +3.78 | 11.56 / 0.01 | 25,693 / 25 | 113 / 0 | 0 / 0 | -0.00402 / +0.00133 | nie / nie |
| 38 | +108.50 | -3.67 | -112.18 | +108.50 | -3.67 | 6.58 / 0.12 | 14,619 / 262 | 48 / 3 | 0 / 0 | +0.02624 / -0.00134 | nie / nie |
| 39 | -8.17 | -94.62 | -86.45 | -8.17 | -94.62 | 1.80 / 118.99 | 4,007 / 264,413 | 50 / 144 | 0 / 32 | -0.00304 / -0.10438 | nie / nie |

#### feb, checkpoint 49 — diagnostyka (w treningu PPO i t136)

| seed | PnL A | PnL B | B−A | A vs FLAT | B vs FLAT | prowizje A / B | obrót A / B | zamknięcia A / B | rewersy A / B | wynik dzienny A / B | wyczerpany A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 37 | -42.97 | -88.08 | -45.11 | -42.97 | -88.08 | 96.32 / 1.90 | 214,053 / 4,233 | 133 / 22 | 0 / 0 | -0.02005 / -0.07596 | nie / nie |
| 38 | -4.59 | -7.24 | -2.65 | -4.59 | -7.24 | 0.01 / 5.62 | 29 / 12,490 | 0 / 40 | 0 / 2 | -0.00168 / -0.00268 | nie / nie |
| 39 | -10.26 | +156.32 | +166.57 | -10.26 | +156.32 | 0.09 / 45.32 | 191 / 100,710 | 3 / 151 | 0 / 0 | -0.00386 / +0.03362 | nie / nie |

#### apr, checkpoint 98 — diagnostyka (w treningu PPO i t136)

| seed | PnL A | PnL B | B−A | A vs FLAT | B vs FLAT | prowizje A / B | obrót A / B | zamknięcia A / B | rewersy A / B | wynik dzienny A / B | wyczerpany A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 37 | -1.15 | -3.56 | -2.42 | -1.15 | -3.56 | 0.15 / 0.52 | 344 / 1,145 | 5 / 23 | 0 / 0 | -0.00038 / -0.00121 | nie / nie |
| 38 | +2.66 | +3.34 | +0.68 | +2.66 | +3.34 | 0.30 / 0.03 | 663 / 63 | 13 / 1 | 0 / 0 | +0.00088 / +0.00110 | nie / nie |
| 39 | +3.15 | -7.90 | -11.05 | +3.15 | -7.90 | 0.11 / 1.99 | 236 / 4,421 | 4 / 44 | 0 / 0 | +0.00103 / -0.00274 | nie / nie |

#### apr, checkpoint 49 — diagnostyka (w treningu PPO i t136)

| seed | PnL A | PnL B | B−A | A vs FLAT | B vs FLAT | prowizje A / B | obrót A / B | zamknięcia A / B | rewersy A / B | wynik dzienny A / B | wyczerpany A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 37 | -25.20 | +1.71 | +26.90 | -25.20 | +1.71 | 1.90 / 0.21 | 4,216 / 458 | 26 / 8 | 0 / 0 | -0.00968 / +0.00056 | nie / nie |
| 38 | +4.51 | +2.51 | -1.99 | +4.51 | +2.51 | 0.07 / 0.10 | 163 / 224 | 1 / 5 | 0 / 0 | +0.00147 / +0.00083 | nie / nie |
| 39 | +6.00 | -7.98 | -13.99 | +6.00 | -7.98 | 0.02 / 1.50 | 49 / 3,337 | 0 / 43 | 0 / 0 | +0.00194 / -0.00277 | nie / nie |

#### Podsumowanie

| blok | ckpt | pary | średnia B−A USD | mediana B−A | B > A | B > FLAT | A > FLAT | B > A i FLAT | śr. PnL A | śr. PnL B |
|---|---|---|---|---|---|---|---|---|---|---|
| jul | 98 | 3 | +1.15 | +1.82 | 2 | 2 | 2 | 2 | -0.42 | +0.73 |
| jul | 49 | 3 | -10.59 | -12.13 | 1 | 1 | 2 | 1 | -0.03 | -10.62 |
| feb | 98 | 3 | -61.41 | -86.45 | 1 | 1 | 1 | 1 | +29.90 | -31.50 |
| feb | 49 | 3 | +39.60 | -2.65 | 1 | 1 | 0 | 1 | -19.27 | +20.33 |
| apr | 98 | 3 | -4.26 | -2.42 | 1 | 1 | 2 | 1 | +1.56 | -2.71 |
| apr | 49 | 3 | +3.64 | -1.99 | 1 | 2 | 2 | 1 | -4.90 | -1.26 |

#### Trening

| przebieg | decyzje | czas s | VRAM GB | skaler | sha 87 kolumn |
|---|---|---|---|---|---|
| A/37 | 6,021,120 | 151 | 1.48 | d9dc02af5d94e69b | `e7588364e1838273` |
| A/38 | 6,021,120 | 150 | 1.48 | d9dc02af5d94e69b | `e7588364e1838273` |
| A/39 | 6,021,120 | 150 | 1.48 | d9dc02af5d94e69b | `e7588364e1838273` |
| B/37 | 6,021,120 | 149 | 1.48 | d9dc02af5d94e69b | `5ca9aaa471e4e189` |
| B/38 | 6,021,120 | 149 | 1.48 | d9dc02af5d94e69b | `fe5b4b204e6b9074` |
| B/39 | 6,021,120 | 149 | 1.48 | d9dc02af5d94e69b | `731a44b88663eb70` |

## Ograniczenia

- Trzy pary w bloku głównym: wynik pilota, nie test istotności.
- t136 widział wiersze lutego–czerwca w treningu (z etykietami t68 znającymi przyszłość), a PPO trenuje na tych samych miesiącach: w treningu PPO wektory t136 są in-sample, w lipcu out-of-sample. Przesunięcie rozkładu między treningiem a lipcem jest częścią tego, co pilot mierzy.
- Wariant A nie jest identyczny z zapisanym s00 (LayerNorm i pierwsza warstwa mają 87 dodatkowych wejść, inna inicjalizacja), dlatego porównanie idzie A vs B, a s00 służy tylko do sprawdzenia potoku.
- Replay luty / kwiecień: diagnostyka na danych treningowych.
