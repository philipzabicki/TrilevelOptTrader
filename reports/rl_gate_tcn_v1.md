# PPO: bramki grup cech × krótka historia rynku (rl_gate_tcn_v1)

Gałąź `rl/hyperliquid-env`, kod `eeb4b44`, plan `data/rl/runs/gate_tcn_v1/plan.json` (config sha `d196a85d821a`, zamrożony 2026-11-24T23:43:30 UTC przed pierwszym treningiem). Holdout od 2026-08-01 nieczytany.

## 1. Domknięcie ocen v2 (kampania nadal wstrzymana)

Oba checkpointy były zarejestrowane w `run.json` (iteracja 49, 3 010 560 decyzji, resumable). Oceniono tylko je (`python -m trilevel_v1.rl.hpo_v2 eval-ckpt --run s10/apr_s37@49` / `s11/feb_s37@49`): ta sama ścieżka `hpo_run.evaluate_ckpt`, wykonanie central hyb + replay_depth, ciągłe konto od 100 USDC, mtm_v2. Wyniki dopisano do `run.json` i tabeli przesiewu (`reports/rl_window_hpo_v1.md`, `v2_screening.json`); s11/kwiecień nie był trenowany i pozostaje pusty. Żaden etap launchera nie został uruchomiony.

| przebieg | rodzina / okno | wynik netto USDC | dzienny log-wzrost | prowizje | obrót USD |
|---|---|---:|---:|---:|---:|
| s10/kwiecień s37 @49 | tcn W64 | +0.38 | +0.00013 | 8.26 | 18,356 |
| s11/luty s37 @49 | tcn W128 | -7.90 | -0.00294 | 26.30 | 58,452 |
| s10/luty s37 @49 | tcn W64 | -4.55 | -0.00166 | 21.64 | 48,084 |

## 2. Warianty

Wspólne: te same fragmenty treningowe i harmonogram odwiedzin v2 (lowdisc, 1 iteracja na odwiedziny), PPO z s00 (lr 3e-4, gamma 0,999, entropia 0,01, reszta jak w studium), bf16, wykonanie central hyb + replay_depth, skaler dopasowany na historii treningowej bloku (sha identyczne z v2), seed 37, 49 iteracji.

- Enkoder rynku: Linear(354,128) → tanh → Linear(128,64) → tanh. Głowice (aktor i krytyk osobno, identyczne we wszystkich wariantach): concat(64D rynku, LayerNorm(24 pola konta)) → Linear(128) → tanh → głowice akcji / wartość.
- Bramki (B, D): Linear(354, 23) na obserwacji danej minuty, logity zainicjalizowane zerami, mnożnik 2·sigmoid(logit) = 1 na starcie, mnoży całą grupę przed enkoderem.
- TCN (C, D): ten sam enkoder (i bramki) na każdej z 16 minut (bieżąca + 15 poprzednich), rezydualne przyczynowe Conv1d szer. 64, kernel 2, dylatacje 1/2/4/8 (pole recepcji dokładnie 16), wyjście w bieżącej pozycji → Linear(64,64) dodane do reprezentacji bieżącej minuty.
- Kontrola historii: identyczna architektura, TCN dostaje 16 kopii kodu bieżącej minuty (z tabeli czytany tylko wiersz bieżący).
- Testy `tests/test_rl_gate_tcn.py`: okno = wiersze r−15…r od najstarszego; zmiana wierszy > r nie zmienia wyjścia żadnego wariantu; C/D zależą od r−15, nie od r−16; A/B i kontrola nie zależą od r−1; mnożniki startują od 1 (B = A przy tych samych wagach); bramka skaluje całą grupę; kontrola = C/D przy stałej trajektorii.

Liczba parametrów (aktor / krytyk): A 69,135 / 65,265, B 77,300 / 73,430, C 106,319 / 102,449, D 114,484 / 110,614, Cr 106,319 / 102,449, Dr 114,484 / 110,614.

### Grupy cech (`reports/rl_gate_tcn_v1/groups.json`, mapa wszystkich 354 kolumn)

BASE25 split by its own horizon labels: 1-minute candle / volume / trade fields, calendar, funding, and one group per higher time frame (5m, 15m, 1h, 4h, 1d); RP and VP by their source horizon (short / medium / long / all, configurations of both trials together); ADX, MACD, CHAIKIN, KC, BB, STOCH, MA one group per family (their metadata carries periods, no horizon label)

| # | grupa | kolumn |
|---:|---|---:|
| 0 | base_1m | 10 |
| 1 | base_calendar | 3 |
| 2 | base_funding | 2 |
| 3 | base_htf_5m | 2 |
| 4 | base_htf_15m | 2 |
| 5 | base_htf_1h | 2 |
| 6 | base_htf_4h | 2 |
| 7 | base_htf_1d | 2 |
| 8 | rp_short | 28 |
| 9 | rp_medium | 28 |
| 10 | rp_long | 28 |
| 11 | rp_all | 28 |
| 12 | vp_short | 42 |
| 13 | vp_medium | 42 |
| 14 | vp_long | 42 |
| 15 | vp_all | 42 |
| 16 | adx | 20 |
| 17 | macd | 8 |
| 18 | chaikin | 8 |
| 19 | kc | 2 |
| 20 | bb | 4 |
| 21 | stoch | 3 |
| 22 | ma | 4 |

## 3. Runda 1 (seed 37, luty i kwiecień, 3 010 560 decyzji)

| wariant | blok | seed | wynik netto USDC | dzienny log-wzrost vs FLAT | PnL przed prowizjami | prowizje | funding | obrót USD | maks. DD | trening [s] | kroki/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s00 (MLP W1, konto od 1. warstwy) | luty | 37 | +12.12 | +0.00409 | +14.30 | 2.18 | +0.01 | 4,846 | 3.1% | 76 | 44,378 |
| s00 (MLP W1, konto od 1. warstwy) | kwiecień | 37 | -5.56 | -0.00191 | -5.50 | 0.06 | -0.01 | 129 | 8.2% | 79 | 45,658 |
| A — MLP 64D | luty | 37 | -99.08 | -0.16447 | +19.69 | 118.77 | +0.01 | 263,930 | 99.1% | 77 | 44,436 |
| A — MLP 64D | kwiecień | 37 | -43.94 | -0.01929 | -10.49 | 33.45 | -0.06 | 74,338 | 44.8% | 78 | 44,238 |
| B — bramki + MLP | luty | 37 | -99.01 | -0.16447 | +4.77 | 103.79 | -0.01 | 230,637 | 99.0% | 77 | 41,687 |
| B — bramki + MLP | kwiecień | 37 | -38.62 | -0.01627 | +4.23 | 42.85 | +0.02 | 95,215 | 40.3% | 102 | 29,515 |
| C — MLP + TCN 16 min | luty | 37 | -19.81 | -0.00789 | +4.91 | 24.72 | +0.06 | 54,929 | 32.2% | 119 | 26,362 |
| C — MLP + TCN 16 min | kwiecień | 37 | -19.09 | -0.00706 | -12.57 | 6.52 | -0.07 | 14,486 | 24.2% | 206 | 14,951 |
| D — bramki + MLP + TCN | luty | 37 | -70.46 | -0.04355 | +12.56 | 83.02 | +0.07 | 184,496 | 70.6% | 262 | 11,264 |
| D — bramki + MLP + TCN | kwiecień | 37 | -32.18 | -0.01295 | -14.93 | 17.25 | -0.06 | 38,339 | 34.1% | 196 | 15,960 |

s00 = istniejący przebieg przesiewu v2 (ten sam budżet, harmonogram i ocena), pokazany jako dodatkowy punkt odniesienia; nie wchodzi w regułę.

### Różnice dziennego wyniku netto (log-wzrost / dobę; w nawiasie różnica USDC)

| różnica | efekt | luty | kwiecień | średnia |
|---|---|---:|---:|---:|
| B-A | gates | +0.00000 (+0.06) | +0.00303 (+5.33) | +0.00151 |
| D-C | gates | -0.03566 (-50.65) | -0.00588 (-13.09) | -0.02077 |
| C-A | time branch | +0.15658 (+79.26) | +0.01223 (+24.85) | +0.08441 |
| D-B | time branch | +0.12092 (+28.56) | +0.00332 (+6.44) | +0.06212 |

## 4. Reguła replikacji

| wariant | poprawa vs A luty | poprawa vs A kwiecień | średnia | oba miesiące |
|---|---:|---:|---:|---|
| B | +0.00000 | +0.00303 | +0.00151 | nie |
| C | +0.15658 | +0.01223 | +0.08441 | tak |
| D | +0.12092 | +0.00635 | +0.06364 | tak |

Wybrany wariant: **C** (największa średnia poprawa spośród poprawiających w obu miesiącach). Replikacja: wybrany i A, seed 38, luty / kwiecień / marzec (marzec trenowany wyłącznie na fragmentach kończących się do 2026-03-01).

### Runda 2

| wariant | blok | seed | wynik netto USDC | dzienny log-wzrost vs FLAT | PnL przed prowizjami | prowizje | funding | obrót USD | maks. DD | trening [s] | kroki/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A — MLP 64D | luty | 38 | -99.04 | -0.16447 | -21.93 | 77.12 | -0.24 | 171,372 | 99.1% | 90 | 33,682 |
| A — MLP 64D | kwiecień | 38 | -29.72 | -0.01175 | -2.44 | 27.28 | +0.24 | 60,614 | 32.9% | 85 | 36,744 |
| A — MLP 64D | marzec | 38 | -99.01 | -0.14855 | -2.71 | 96.31 | -0.02 | 214,011 | 99.0% | 75 | 46,946 |
| C — MLP + TCN 16 min | luty | 38 | -67.23 | -0.03984 | -32.53 | 34.69 | -0.08 | 77,099 | 70.4% | 140 | 21,003 |
| C — MLP + TCN 16 min | kwiecień | 38 | -6.72 | -0.00232 | +11.94 | 18.66 | +0.08 | 41,471 | 12.4% | 144 | 20,543 |
| C — MLP + TCN 16 min | marzec | 38 | +7.15 | +0.00223 | +51.48 | 44.33 | +0.01 | 98,515 | 24.4% | 112 | 27,250 |
| C-kontrola (16 kopii bieżącej) | luty | 38 | -63.58 | -0.03607 | -16.58 | 46.99 | -0.10 | 104,430 | 65.7% | 96 | 31,723 |
| C-kontrola (16 kopii bieżącej) | kwiecień | 38 | +1.04 | +0.00035 | +15.56 | 14.51 | +0.07 | 32,253 | 9.0% | 114 | 26,720 |
| C-kontrola (16 kopii bieżącej) | marzec | 38 | -41.22 | -0.01714 | +0.33 | 41.55 | -0.45 | 92,325 | 56.5% | 89 | 35,243 |
| C-kontrola (16 kopii bieżącej) | luty | 37 | -19.51 | -0.00775 | +8.24 | 27.75 | +0.12 | 61,666 | 28.6% | 112 | 28,092 |
| C-kontrola (16 kopii bieżącej) | kwiecień | 37 | -23.87 | -0.00909 | -12.49 | 11.38 | -0.07 | 25,290 | 28.0% | 103 | 29,488 |

| seed | blok | C−A |
|---:|---|---:|
| 37 | luty | +0.15658 |
| 37 | kwiecień | +0.01223 |
| 38 | luty | +0.12463 |
| 38 | kwiecień | +0.00944 |
| 38 | marzec | +0.15078 |

| seed | blok | C−Cr (prawdziwa historia − 16 kopii) |
|---:|---|---:|
| 37 | luty | -0.00013 |
| 37 | kwiecień | +0.00203 |
| 38 | luty | -0.00377 |
| 38 | kwiecień | -0.00267 |
| 38 | marzec | +0.01937 |

## 5. Wnioski

Wynik powyżej FLAT (dzienny log-wzrost > 0) osiągają: C marzec s38 (+0.00223, +7.15 USDC), Cr kwiecień s38 (+0.00035, +1.04 USDC).
Wariant dodatni we wszystkich swoich blokach i seedach: brak.
C − A dodatnie w 5 z 5 par (blok × seed); w seedzie 38: 3 z 3. Poprawa względem A powtarza się.
Prawdziwa historia − kontrola z 16 kopiami: dodatnie w 2 z 5 par, średnio +0.00296/dobę.
Zastrzeżenie: A wyczerpuje konto w luty s37, luty s38, marzec s38 (wynik bloku = dolna granica ln(1/100)/dni), więc duże różnice C−A w tych blokach mierzą głównie uniknięcie wyczerpania, nie zysk; C traci w nich nadal (poza marcem s38). A (osobny enkoder 64D) obraca kapitałem znacznie częściej niż s00 i wypada od niego wyraźnie gorzej w obu miesiącach.
Sama historia nie tłumaczy poprawy: kontrola z 16 kopiami bieżącej minuty jest równie dobra lub lepsza w 3 z 5 par; dodatnia średnia wynika z jednej pary (marzec s38). Poprawa C względem A pochodzi głównie z gałęzi TCN jako dodatkowej warstwy przetwarzania bieżącej minuty, nie z trajektorii.

Dłuższe okna, stanowe GRU i S5 nie były uruchamiane (osobna decyzja po tym raporcie).

Odtworzenie: `scripts\run_rl_gate_tcn.ps1 -From round1` (pomija ukończone przebiegi), raport `python -m trilevel_v1.rl.gate_tcn report`. Dane: `data/rl/runs/gate_tcn_v1/runs/<wariant>/<blok>_s<seed>/`.
