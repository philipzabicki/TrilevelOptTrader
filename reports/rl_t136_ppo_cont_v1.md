# Pilot A/B t136 → PPO na ciągłej przestrzeni akcji (rl_t136_ppo_cont_v1)

Worktree `TrilevelOptTrader-rlc`, gałąź `rl/continuous-actions` (od `9f0c6b4` z kopią lokalnych zmian worktree `TrilevelOptTrader-rl`). Config `configs/rl_t136_ppo_cont_v1.json`, kod `src/trilevel_v1/rl/cont_action.py`, `t136_ppo_cont.py`, `cont_check.py`, `t136_ppo_cont_report.py`, `replay_view.py` (+ `replay_view_assets/`), silnik `rust/hlsim` (tryb `action_mode = continuous`), skrypt `scripts/run_rl_t136_ppo_cont.ps1`. Wyniki osobno od pierwszego pilota: `data/rl/runs/t136_ppo_cont_v1` (plan, kontrole, przebiegi, checkpointy), tabele `reports/rl_t136_ppo_cont_v1/`. Katalog pierwszego pilota (`t136_ppo_pilot_v1`) był tylko czytany (wektory t136, plan). Wyłącznie development; holdout od 2026-08-01 zamknięty.

**Oznaczenia.** Dwie wersje tego samego agenta PPO: **A = bez t136** (obserwacja jak dotąd, 87 zer w miejscu sygnałów t136) i **B = z t136** (ta sama obserwacja + 87 sygnałów zamrożonego modelu t136). Każda trenowana 3 razy z ziarnem losowym 37, 38, 39 (razem 6 treningów); w parze A/B o tym samym ziarnie identyczne wagi startowe, więc różnica B−A pokazuje wpływ sygnałów t136. „Checkpoint 98” = stan po pełnym treningu (98 iteracji), „49” = po połowie. FLAT = nie handlować (0 USD).

## Wynik

- **Lipiec, checkpoint 98 (wynik główny, 3 pary):** średnia B−A +1.49 USD (mediana +1.82); B > A w 2/3 parach, B > FLAT w 3/3, A > FLAT w 2/3. Średni PnL A +8.12, B +9.61 USD ze 100 USDC; średnie prowizje A 0.08, B 0.06 USD.
- jul @ 49: B−A średnio -8.24 USD, B > A 1/3, B > FLAT 3/3, A > FLAT 3/3; śr. PnL A +13.40, B +5.15 USD.
- feb @ 98 (diagnostyka): B−A średnio -9.61 USD, B > A 2/3, B > FLAT 0/3, A > FLAT 0/3; śr. PnL A -18.44, B -28.05 USD.
- feb @ 49 (diagnostyka): B−A średnio +27.56 USD, B > A 1/3, B > FLAT 0/3, A > FLAT 0/3; śr. PnL A -39.68, B -12.12 USD.
- apr @ 98 (diagnostyka): B−A średnio +2.79 USD, B > A 1/3, B > FLAT 2/3, A > FLAT 1/3; śr. PnL A -0.59, B +2.19 USD.
- apr @ 49 (diagnostyka): B−A średnio +10.62 USD, B > A 2/3, B > FLAT 2/3, A > FLAT 1/3; śr. PnL A -7.75, B +2.86 USD.

## Przestrzeń akcji (wdrożona)

- Zlecenie: brak, CLOSE, BUY, SELL. Dźwignia: każda całkowita 1×–40×. Rozmiar BUY/SELL: ciągły ułamek 1%–100% dostępnego rozmiaru zlecenia wg `order_lots` silnika; Rust zaokrągla loty w dół i po opóźnieniu egzekucji sprawdza nominał, depozyt i reguły zlecenia (odrzut z powodem, bez podbijania).
- SL / TP: KEEP, CANCEL albo SET z odległością od mark w skali logarytmicznej aktora: SL 1–10000 bps, TP 1–100000 bps (suma zakresów LONG / SHORT). Cena progu po zaokrągleniu do ticka (od mark) musi być dodatnia i po właściwej stronie mark dla pozycji, która została po fillu (inaczej odrzut `TPSL_PRICE`); stąd LONG SL < 100 % i SHORT TP < 100 %. Limit < 50 % siatki nie działa w trybie ciągłym. Kolejność: dźwignia, zlecenie, SL, TP (wspólna funkcja `execute_act` dla obu trybów).
- Aktor (wybory techniczne, `technical_choices` configu): kategorie maskowane (zlecenie 4, dźwignia 40, SL 3, TP 3), wartości ciągłe Beta(1 + softplus, 1 + softplus) na (0, 1); w rolloucie zapisywana akcja sprzed zaokrąglenia (float32 [7]) i jej log_prob; składnik rozmiaru tylko dla BUY/SELL, odległości SL (TP) tylko dla SET. Entropia = entropie kategorii + P(aktywne) × entropia Beta. Replay deterministyczny = moda każdego elementu. Maski: CLOSE tylko z pozycją, BUY/SELL zawsze przy znanym mark (bez dolnej granicy rozmiaru), dźwignia wg istniejącej reguły depozytu, CANCEL tylko z aktywnym progiem.
- Stare checkpointy: tryb dyskretny bez zmian (indeksy siatki → ten sam `execute_act`).

## Weryfikacja przed treningiem

- **Stara siatka, obie ścieżki** (fragment `eval_jul_0`, 64 rachunków × 720 decyzji, losowe akcje siatki): 69,840 porównań pól kroków, różne pola: brak; obserwacje równe: True; zdarzenia i stany arkusza 4 śledzonych rachunków równe: True; fille 14,640, ustawienia SL / TP 28,068 / 28,104, wyzwolenia 152 / 138, prowizje 2,958.55 USD, suma PnL -3,137.0075 = -3,137.0075 USD. Rust: `cont_on_grid_points_executes_exactly_like_discrete` (3 losowe rynki, porównanie rekordów kroków, obserwacji i śladów).
- **Wartości pomiędzy punktami siatki** (64 × 720 losowych akcji ciągłych): dźwignia zastosowana jak wybrana w 37,745 zmianach (True); 9,155 zleceń z rozmiarem spoza siatki; ceny 1,131 ustawień SL / TP = zaokrąglenie mark z chwili dotarcia we właściwym kierunku, niezgodności 0. Odrzuty: zlecenie poniżej min. nominału 10 USD 287, rozmiar 0 po zaokrągleniu 56; dźwignia zmiana dźwigni: za mało wolnego depozytu 7,223; SL brak pozycji 6,219; TP brak pozycji 6,149, cena SL/TP ≤ 0 / zła strona po zaokrągleniu 954.
- Przypadki stałe (realny rynek lipca): `buy_0.37_at_17x_sl42.5_tp333.3` OK; `too_small_1pct_1x_100usdc_min_notional` OK; `too_small_1pct_1x_2usdc_size_zero` OK; `long_sl_9999.99bps` OK; `long_sl_10000bps_refused` OK; `long_tp_100000bps` OK; `long_1bp_both` OK; `short_sl_10000bps` OK; `short_tp_9999.99bps` OK; `short_tp_10000bps_refused` OK; `short_1bp_both` OK; `reversal_long_to_short_then_set` OK. Np. BUY 0,37 przy 17×: dźwignia 17×, SL 58,388 / TP 60,593 przy mark 58,638; 1 % przy 1× ze 100 USDC → odrzut „poniżej min. nominału”, 1 % z 2 USDC → „rozmiar 0”. Testy jednostkowe Rust: 52/52.
- **log_prob** (zamrożone wagi, rollout 61,440 decyzji, bf16): przeliczony log_prob tej samej akcji z tymi samymi maskami = zapisany bitowo przy tym samym kształcie batcha (True, max |Δ| 0.0), w kształcie mikrobatcha aktualizacji max |Δ| 0.0; ClipPPOLoss na minibatchu: clip_fraction 0.0, kl_approx 0.0. Zmiana 54,976 wartości nieaktywnych: log_prob bitowo bez zmian (True); zmiana aktywnych zmienia go we wszystkich 52,350 wierszach (True).
- **Odtworzenie starych checkpointów (tryb dyskretny, nowy silnik):** B/s37/98: PnL +8.0347 = +8.0347, krzywe equity bitowo True; A/s38/98: PnL +0.1976 = +0.1976, krzywe equity bitowo True; B/s39/feb:49: PnL +156.3162 = +156.3162, krzywe equity bitowo True; trening dyskretny s00 do 12 iteracji = zapisany `ckpt_0012.pt` arch study (aktor / krytyk True / True).
- **Smoke A / B** (1 iteracja, tryb ciągły): identyczne wagi początkowe w parze (aktor True, krytyk True), A: 87 zer (True), B: tabela t136 (True), wagi t136 niezmienione (True).
- **Replay z rejestrowaniem sieci vs zwykła ewaluacja** (`t136cont_B_s37_ckpt98_jul0709_0711`, eval_jul_1, okno 2880 decyzji od kroku 0, 1 filli): akcje True, equity True, nagrody True, pozycje True, prowizje True, funding True, fille True, zapisana krzywa ewaluacji True.
- **Replay z rejestrowaniem sieci vs zwykła ewaluacja** (`verify_s00_jul_s37_0012`, eval_jul_0, okno 1440 decyzji od kroku 2880, 6 filli): akcje True, equity True, nagrody True, pozycje True, prowizje True, funding True, fille True, zapisana krzywa ewaluacji True.
- **Przeglądarka, tryb na żywo** (`live`): 21 wyuczonych modeli na liście, przygotowanie danych 27.7 s, decyzje liczone podczas odtwarzania (91), po pauzie stop (True), rysunek sieci zmienia się z kursorem (True); sygnały t136 liczone na żywo vs podane agentowi: max |Δ| 1.3e-6; błędy strony: 0.
- **Przeglądarka** (Edge/Chromium przez Playwright, replay `s00`): przeciąganie osi True; klik w fill → pauza True i decyzja filla True (krok 908); po skoku do następnego filla kolumna aktywacji `actor.mlp.2` zmieniona True; przebieg neuronu True; arkusz otwarty; błędy strony: 0. Zrzuty: `data/rl/runs/replay_view/_browser_check/s00/`.
- **Przeglądarka** (Edge/Chromium przez Playwright, replay `t136cont_B_s37`): przeciąganie osi True; klik w fill → pauza True i decyzja filla True (krok 2575); po skoku do następnego filla kolumna aktywacji `actor.mlp.2` zmieniona True; przebieg neuronu True; arkusz otwarty; błędy strony: 0. Zrzuty: `data/rl/runs/replay_view/_browser_check/t136cont_B_s37/`.

## Ustawienie treningu (bez zmian względem pierwszego pilota poza akcjami)

- s00 (MLP W1, 2 × 128 tanh, LayerNorm), lr 3e-4, γ 0,999, entropia 0,01, PPO 1024 × 60 = 61 440 decyzji na iterację, 98 iteracji = 6 021 120 decyzji, checkpointy 12, 25, 49, 98; 62 fragmentów 2025-05-06 … 2026-07-01; start 100 USDC, nagroda ΔE, koszty, opóźnienia (obs 200 ms, egzekucja 300 ms) i model egzekucji (hyb, replay_depth, central) jak w pierwszym pilocie; seed PPO s ↔ seed t136 s, identyczna inicjalizacja w parze. Różnice env względem pierwszego pilota: `action_mode`, `lev_max`, `size_frac_min`, `sl_bps_max`, `sl_bps_min`, `tp_bps_max`, `tp_bps_min`.
- Replaye pierwszego pilota: lipiec (główny, ckpt 98; 49 pokazany), luty i kwiecień (diagnostyka, w zakresie treningu). Ciągły rachunek od 100 USDC na segment, deterministyczny wybór akcji, mtm_v2, FLAT = 0.

## Tabele

„vs FLAT” = PnL netto (FLAT = 0). Zamknięcie = krok, po którym pozycja jest zerowa, a przed nim nie była. Obrót w USD. W nawiasie pierwszy pilot (siatka dyskretna) dla tego samego seedu i checkpointu, wyłącznie jako odniesienie.

#### jul, checkpoint 98 — główny (po końcu treningu PPO i t136)

| ziarno | PnL bez t136 (A) | PnL z t136 (B) | B−A | A vs FLAT | B vs FLAT | prowizje A / B | obrót A / B | zamknięcia A / B | odwrócenia A / B | pilot 1 (siatka): PnL A / B |
|---|---|---|---|---|---|---|---|---|---|---|
| 37 | +0.25 | +2.07 | +1.82 | +0.25 | +2.07 | 0.04 / 0.02 | 93 / 40 | 1 / 0 | 0 / 0 | (-3.58 / +8.03) |
| 38 | +27.29 | +24.50 | -2.79 | +27.29 | +24.50 | 0.16 / 0.16 | 362 / 347 | 0 / 0 | 0 / 0 | (+0.20 / +2.02) |
| 39 | -3.17 | +2.27 | +5.44 | -3.17 | +2.27 | 0.04 / 0.02 | 81 / 42 | 0 / 0 | 0 / 0 | (+2.13 / -7.86) |

#### jul, checkpoint 49 — główny (po końcu treningu PPO i t136)

| ziarno | PnL bez t136 (A) | PnL z t136 (B) | B−A | A vs FLAT | B vs FLAT | prowizje A / B | obrót A / B | zamknięcia A / B | odwrócenia A / B | pilot 1 (siatka): PnL A / B |
|---|---|---|---|---|---|---|---|---|---|---|
| 37 | +10.10 | +14.01 | +3.91 | +10.10 | +14.01 | 0.06 / 0.18 | 134 / 392 | 0 / 4 | 0 / 0 | (-3.42 / -23.59) |
| 38 | +22.67 | +0.14 | -22.53 | +22.67 | +0.14 | 0.12 / 0.08 | 265 / 177 | 0 / 0 | 0 / 0 | (+1.71 / +2.24) |
| 39 | +7.42 | +1.30 | -6.12 | +7.42 | +1.30 | 0.44 / 0.16 | 975 / 346 | 0 / 0 | 0 / 0 | (+1.62 / -10.51) |

#### feb, checkpoint 98 — diagnostyka (w treningu PPO i t136)

| ziarno | PnL bez t136 (A) | PnL z t136 (B) | B−A | A vs FLAT | B vs FLAT | prowizje A / B | obrót A / B | zamknięcia A / B | odwrócenia A / B | pilot 1 (siatka): PnL A / B |
|---|---|---|---|---|---|---|---|---|---|---|
| 37 | -3.74 | -3.47 | +0.27 | -3.74 | -3.47 | 0.06 / 0.02 | 134 / 50 | 0 / 1 | 0 / 0 | (-10.63 / +3.78) |
| 38 | -45.20 | -78.12 | -32.92 | -45.20 | -78.12 | 2.07 / 1.88 | 4,596 / 4,173 | 1 / 2 | 1 / 0 | (+108.50 / -3.67) |
| 39 | -6.39 | -2.56 | +3.84 | -6.39 | -2.56 | 0.02 / 0.01 | 42 / 17 | 0 / 0 | 0 / 0 | (-8.17 / -94.62) |

#### feb, checkpoint 49 — diagnostyka (w treningu PPO i t136)

| ziarno | PnL bez t136 (A) | PnL z t136 (B) | B−A | A vs FLAT | B vs FLAT | prowizje A / B | obrót A / B | zamknięcia A / B | odwrócenia A / B | pilot 1 (siatka): PnL A / B |
|---|---|---|---|---|---|---|---|---|---|---|
| 37 | -2.38 | -4.49 | -2.10 | -2.38 | -4.49 | 0.02 / 0.01 | 34 / 32 | 0 / 0 | 1 / 0 | (-42.97 / -88.08) |
| 38 | -99.05 | -2.92 | +96.13 | -99.05 | -2.92 | 2.42 / 0.01 | 5,387 / 19 | 3 / 0 | 0 / 0 | (-4.59 / -7.24) |
| 39 | -17.59 | -28.95 | -11.36 | -17.59 | -28.95 | 3.09 / 0.09 | 6,856 / 189 | 1 / 0 | 0 / 0 | (-10.26 / +156.32) |

#### apr, checkpoint 98 — diagnostyka (w treningu PPO i t136)

| ziarno | PnL bez t136 (A) | PnL z t136 (B) | B−A | A vs FLAT | B vs FLAT | prowizje A / B | obrót A / B | zamknięcia A / B | odwrócenia A / B | pilot 1 (siatka): PnL A / B |
|---|---|---|---|---|---|---|---|---|---|---|
| 37 | -0.90 | -3.34 | -2.45 | -0.90 | -3.34 | 0.01 / 0.01 | 14 / 23 | 0 / 0 | 0 / 0 | (-1.15 / -3.56) |
| 38 | +1.64 | +1.56 | -0.08 | +1.64 | +1.56 | 0.01 / 0.01 | 13 / 12 | 0 / 0 | 0 / 0 | (+2.66 / +3.34) |
| 39 | -2.52 | +8.36 | +10.88 | -2.52 | +8.36 | 0.01 / 0.03 | 22 / 67 | 0 / 0 | 0 / 0 | (+3.15 / -7.90) |

#### apr, checkpoint 49 — diagnostyka (w treningu PPO i t136)

| ziarno | PnL bez t136 (A) | PnL z t136 (B) | B−A | A vs FLAT | B vs FLAT | prowizje A / B | obrót A / B | zamknięcia A / B | odwrócenia A / B | pilot 1 (siatka): PnL A / B |
|---|---|---|---|---|---|---|---|---|---|---|
| 37 | +1.43 | -1.97 | -3.40 | +1.43 | -1.97 | 0.01 / 0.04 | 21 / 86 | 0 / 2 | 0 / 0 | (-25.20 / +1.71) |
| 38 | -22.04 | +4.91 | +26.94 | -22.04 | +4.91 | 0.21 / 0.02 | 459 / 40 | 1 / 0 | 0 / 0 | (+4.51 / +2.51) |
| 39 | -2.64 | +5.66 | +8.30 | -2.64 | +5.66 | 0.01 / 0.02 | 23 / 45 | 0 / 0 | 0 / 0 | (+6.00 / -7.98) |

#### Podsumowanie

| blok | ckpt | pary | śr. B−A USD | mediana B−A | B > A | B > FLAT | A > FLAT | B > A i FLAT | śr. PnL A | śr. PnL B | śr. prowizje A / B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| jul | 98 | 3 | +1.49 | +1.82 | 2 | 3 | 2 | 2 | +8.12 | +9.61 | 0.08 / 0.06 |
| jul | 49 | 3 | -8.24 | -6.12 | 1 | 3 | 3 | 1 | +13.40 | +5.15 | 0.21 / 0.14 |
| feb | 98 | 3 | -9.61 | +0.27 | 2 | 0 | 0 | 0 | -18.44 | -28.05 | 0.72 / 0.64 |
| feb | 49 | 3 | +27.56 | -2.10 | 1 | 0 | 0 | 0 | -39.68 | -12.12 | 1.84 / 0.04 |
| apr | 98 | 3 | +2.79 | -0.08 | 1 | 2 | 1 | 1 | -0.59 | +2.19 | 0.01 / 0.02 |
| apr | 49 | 3 | +10.62 | +8.30 | 2 | 2 | 1 | 2 | -7.75 | +2.86 | 0.08 / 0.03 |

## Wybierane akcje i odrzuty

Akcje deterministycznego replayu (moda), przed zaokrągleniem w silniku. Rozmiar = ułamek dostępnego rozmiaru zlecenia w decyzjach BUY / SELL (p10 / p50 / p90). Odległości SL / TP w bps przy SET (p10 / p50 / p90). Odrzuty zlecenia liczone przy statusie „odrzucone”; dźwignia, SL i TP osobno.

#### jul, checkpoint 98

| wersja/ziarno | decyzje BUY / SELL / CLOSE | rozmiar p10/p50/p90 | dźwignia (wybór) | SL SET: liczba, bps p10/p50/p90 | TP SET: liczba, bps p10/p50/p90 | odrzuty zlecenia | odrzuty dźwigni | odrzuty SL / TP |
|---|---|---|---|---|---|---|---|---|
| A/37 | 57 / 130 / 0 | 0.011 / 0.011 / 0.013 | 6× 38.7%, 33× 34.7%, 32× 12.1%; śr. 21.2×; różnych 35 | 1,704, 236.1 / 550.5 / 1399.4 | 1,351, 352.5 / 1068.3 / 3262.6 | poniżej min. nominału 10 USD 184 | — | brak pozycji 1,703 / brak pozycji 1,351 |
| B/37 | 285 / 0 / 0 | 0.010 / 0.010 / 0.013 | 4× 82.9%, 17× 7.1%, 28× 3.5%; śr. 6.2×; różnych 22 | 694, 289.5 / 697.3 / 1409.1 | 103, 155.0 / 515.7 / 1033.0 | poniżej min. nominału 10 USD 283 | — | brak pozycji 692 / brak pozycji 101 |
| A/38 | 7 / 0 / 0 | 0.013 / 0.017 / 0.369 | 34× 38.2%, 3× 33.9%, 5× 14.7%; śr. 16.5×; różnych 14 | 25, 79.5 / 249.7 / 840.7 | 19,299, 5427.1 / 6218.6 / 8986.0 | poniżej min. nominału 10 USD 5 | — | brak pozycji 24 / brak pozycji 47 |
| B/38 | 31 / 0 / 0 | 0.014 / 0.019 / 0.031 | 30× 28.2%, 36× 25.5%, 16× 18.1%; śr. 26.2×; różnych 36 | 16,959, 77.8 / 205.0 / 367.3 | 27,361, 132.5 / 352.5 / 2363.7 | poniżej min. nominału 10 USD 29 | — | brak pozycji 14,368 / brak pozycji 19,574 |
| A/39 | 0 / 2 / 0 | 0.025 / 0.052 / 0.079 | 9× 75.1%, 10× 19.7%, 37× 2.1%; śr. 10.4×; różnych 27 | 189, 49.9 / 151.9 / 617.4 | 927, 378.5 / 949.3 / 4104.8 | — | — | brak pozycji 188 / brak pozycji 926 |
| B/39 | 2 / 0 / 0 | 0.041 / 0.054 / 0.067 | 11× 51.5%, 6× 32.1%, 20× 16.1%; śr. 10.8×; różnych 14 | 62, 38.2 / 70.1 / 828.3 | 71, 250.8 / 641.0 / 1940.7 | — | — | brak pozycji 62 / brak pozycji 69 |

#### jul, checkpoint 49

| wersja/ziarno | decyzje BUY / SELL / CLOSE | rozmiar p10/p50/p90 | dźwignia (wybór) | SL SET: liczba, bps p10/p50/p90 | TP SET: liczba, bps p10/p50/p90 | odrzuty zlecenia | odrzuty dźwigni | odrzuty SL / TP |
|---|---|---|---|---|---|---|---|---|
| A/37 | 2 / 2 / 0 | 0.019 / 0.023 / 0.133 | 1× 71.5%, 3× 23.3%, 31× 2.0%; śr. 2.4×; różnych 28 | 925, 238.9 / 570.9 / 1276.5 | 157, 158.0 / 406.4 / 2618.7 | poniżej min. nominału 10 USD 2 | — | brak pozycji 925 / brak pozycji 156 |
| B/37 | 5 / 170 / 0 | 0.013 / 0.016 / 0.023 | 1× 36.0%, 3× 35.6%, 5× 24.2%; śr. 3.1×; różnych 11 | 1,443, 30.8 / 91.8 / 319.2 | 1,014, 195.6 / 504.3 / 1889.2 | poniżej min. nominału 10 USD 169 | — | brak pozycji 1,438 / brak pozycji 1,012 |
| A/38 | 2 / 0 / 0 | 0.069 / 0.267 / 0.465 | 21× 52.5%, 4× 47.3%, 6× 0.1%; śr. 12.9×; różnych 14 | 5, 445.0 / 812.7 / 969.7 | 66, 135.4 / 432.4 / 1243.3 | — | — | brak pozycji 5 / brak pozycji 66 |
| B/38 | 4 / 0 / 0 | 0.034 / 0.048 / 0.148 | 21× 76.7%, 1× 21.3%, 18× 0.5%; śr. 16.7×; różnych 28 | 472, 68.1 / 176.9 / 386.4 | 220, 30.3 / 79.9 / 382.8 | poniżej min. nominału 10 USD 2 | — | brak pozycji 472 / brak pozycji 218 |
| A/39 | 1 / 1 / 0 | 0.232 / 0.270 / 0.308 | 9× 74.9%, 4× 13.6%, 20× 4.8%; śr. 9.9×; różnych 29 | 278, 160.9 / 406.3 / 783.0 | 42,462, 375.0 / 1722.9 / 2002.6 | — | — | brak pozycji 277 / brak pozycji 2,367 |
| B/39 | 1 / 1 / 0 | 0.072 / 0.160 / 0.248 | 9× 63.6%, 4× 23.5%, 5× 12.5%; śr. 7.5×; różnych 8 | 2,065, 883.4 / 887.4 / 891.5 | 19, 292.1 / 396.1 / 627.5 | — | — | brak pozycji 48 / brak pozycji 18 |

#### feb, checkpoint 98

| wersja/ziarno | decyzje BUY / SELL / CLOSE | rozmiar p10/p50/p90 | dźwignia (wybór) | SL SET: liczba, bps p10/p50/p90 | TP SET: liczba, bps p10/p50/p90 | odrzuty zlecenia | odrzuty dźwigni | odrzuty SL / TP |
|---|---|---|---|---|---|---|---|---|
| A/37 | 136 / 101 / 0 | 0.010 / 0.011 / 0.012 | 6× 34.6%, 27× 33.0%, 18× 25.6%; śr. 16.8×; różnych 16 | 55, 975.9 / 1405.1 / 2250.3 | 2, 4677.5 / 9610.7 / 14543.8 | poniżej min. nominału 10 USD 226 | — | brak pozycji 55 / brak pozycji 2 |
| B/37 | 122 / 0 / 0 | 0.010 / 0.011 / 0.012 | 3× 62.9%, 30× 21.1%, 28× 6.7%; śr. 11.1×; różnych 13 | 230, 524.3 / 1332.2 / 1994.4 | 85, 1043.0 / 2353.2 / 4078.8 | poniżej min. nominału 10 USD 120 | — | brak pozycji 223 / brak pozycji 84 |
| A/38 | 3 / 1 / 0 | 0.030 / 0.073 / 0.480 | 37× 60.1%, 8× 26.2%, 34× 5.9%; śr. 28.4×; różnych 8 | 457, 202.4 / 572.7 / 915.4 | 78, 1115.9 / 1399.7 / 1763.4 | — | — | — / brak pozycji 1 |
| B/38 | 221 / 0 / 0 | 0.219 / 0.810 / 0.935 | 36× 80.8%, 28× 11.3%, 37× 4.4%; śr. 34.8×; różnych 9 | 16,760, 219.7 / 225.7 / 230.3 | 18,970, 1375.1 / 4008.2 / 4131.2 | poniżej min. nominału 10 USD 180, rozmiar 0 po zaokrągleniu 27 | zmiana dźwigni: za mało wolnego depozytu 59 | — / — |
| A/39 | 1 / 5 / 0 | 0.016 / 0.031 / 0.251 | 1× 99.9%, 36× 0.0%, 10× 0.0%; śr. 1.0×; różnych 8 | 7, 2731.4 / 4086.5 / 4398.0 | 3, 811.9 / 3101.2 / 3668.6 | poniżej min. nominału 10 USD 5 | — | brak pozycji 7 / brak pozycji 2 |
| B/39 | 1 / 0 / 0 | 0.042 / 0.042 / 0.042 | 5× 75.6%, 20× 24.4%, 3× 0.1%; śr. 8.7×; różnych 5 | 13, 225.3 / 263.3 / 334.5 | 18,542, 1098.0 / 1292.3 / 1754.9 | — | — | brak pozycji 13 / brak pozycji 25 |

#### feb, checkpoint 49

| wersja/ziarno | decyzje BUY / SELL / CLOSE | rozmiar p10/p50/p90 | dźwignia (wybór) | SL SET: liczba, bps p10/p50/p90 | TP SET: liczba, bps p10/p50/p90 | odrzuty zlecenia | odrzuty dźwigni | odrzuty SL / TP |
|---|---|---|---|---|---|---|---|---|
| A/37 | 3 / 1 / 0 | 0.037 / 0.050 / 0.059 | 1× 83.8%, 5× 10.3%, 3× 5.3%; śr. 1.6×; różnych 13 | 75, 559.4 / 1017.2 / 1592.1 | 236, 624.7 / 2215.6 / 8789.4 | poniżej min. nominału 10 USD 2 | — | brak pozycji 75 / brak pozycji 236 |
| B/37 | 36 / 1 / 0 | 0.016 / 0.021 / 0.044 | 5× 94.9%, 2× 2.9%, 1× 1.9%; śr. 4.8×; różnych 9 | 3, 159.5 / 203.4 / 366.1 | 125, 1681.0 / 2828.2 / 5065.9 | poniżej min. nominału 10 USD 36 | — | brak pozycji 2 / brak pozycji 125 |
| A/38 | 307 / 0 / 0 | 0.058 / 0.240 / 0.562 | 21× 90.4%, 37× 9.0%, 27× 0.3%; śr. 22.5×; różnych 7 | 361, 251.9 / 326.1 / 347.8 | 1, 741.2 / 741.2 / 741.2 | poniżej min. nominału 10 USD 224, rozmiar 0 po zaokrągleniu 55 | zmiana dźwigni: za mało wolnego depozytu 2 | — / — |
| B/38 | 3 / 0 / 0 | 0.050 / 0.054 / 0.166 | 1× 99.9%, 4× 0.0%, 5× 0.0%; śr. 1.0×; różnych 4 | 0, — | 21, 45.0 / 91.4 / 611.8 | poniżej min. nominału 10 USD 2 | — | — / brak pozycji 20 |
| A/39 | 1 / 1 / 1 | 0.137 / 0.461 / 0.785 | 1× 74.7%, 3× 23.7%, 36× 0.8%; śr. 2.0×; różnych 19 | 137, 109.7 / 326.2 / 616.1 | 20,109, 968.1 / 1163.2 / 1229.5 | — | — | brak pozycji 134 / brak pozycji 195 |
| B/39 | 1 / 0 / 0 | 0.479 / 0.479 / 0.479 | 4× 54.2%, 6× 22.7%, 19× 19.9%; śr. 7.5×; różnych 7 | 0, — | 18,474, 2343.2 / 2579.6 / 2970.7 | — | — | — / brak pozycji 30 |

#### apr, checkpoint 98

| wersja/ziarno | decyzje BUY / SELL / CLOSE | rozmiar p10/p50/p90 | dźwignia (wybór) | SL SET: liczba, bps p10/p50/p90 | TP SET: liczba, bps p10/p50/p90 | odrzuty zlecenia | odrzuty dźwigni | odrzuty SL / TP |
|---|---|---|---|---|---|---|---|---|
| A/37 | 76 / 199 / 0 | 0.010 / 0.010 / 0.011 | 18× 38.0%, 6× 20.2%, 27× 19.7%; śr. 19.9×; różnych 28 | 32, 227.2 / 1024.8 / 2438.8 | 403, 513.9 / 1142.7 / 2448.0 | poniżej min. nominału 10 USD 274 | — | brak pozycji 32 / brak pozycji 403 |
| B/37 | 1,100 / 1 / 0 | 0.010 / 0.011 / 0.012 | 4× 85.1%, 11× 11.5%, 2× 1.5%; śr. 4.9×; różnych 16 | 911, 429.5 / 674.4 / 976.8 | 17, 133.7 / 335.3 / 807.6 | poniżej min. nominału 10 USD 1,100 | — | brak pozycji 911 / brak pozycji 17 |
| A/38 | 2 / 0 / 0 | 0.014 / 0.020 / 0.025 | 3× 40.1%, 8× 33.4%, 34× 12.0%; śr. 10.4×; różnych 12 | 57, 595.3 / 718.4 / 725.3 | 17,455, 13513.4 / 16791.7 / 18004.2 | poniżej min. nominału 10 USD 1 | — | brak pozycji 6 / brak pozycji 139 |
| B/38 | 13 / 0 / 0 | 0.018 / 0.027 / 0.042 | 36× 96.5%, 23× 1.0%, 31× 0.8%; śr. 35.5×; różnych 15 | 1,196, 148.9 / 233.2 / 432.7 | 22,312, 1256.9 / 2158.8 / 2393.9 | poniżej min. nominału 10 USD 12 | — | brak pozycji 1,196 / brak pozycji 1,476 |
| A/39 | 0 / 14 / 0 | 0.011 / 0.011 / 0.012 | 9× 98.2%, 6× 0.4%, 29× 0.3%; śr. 9.1×; różnych 25 | 152, 32.0 / 107.6 / 403.3 | 399, 749.6 / 2374.8 / 6293.1 | poniżej min. nominału 10 USD 13 | — | brak pozycji 152 / brak pozycji 398 |
| B/39 | 1 / 0 / 0 | 0.076 / 0.076 / 0.076 | 11× 77.4%, 20× 19.5%, 6× 3.1%; śr. 12.6×; różnych 6 | 19,190, 1176.1 / 1183.9 / 1194.8 | 808, 2797.9 / 3096.9 / 3166.8 | — | — | — / brak pozycji 60 |

#### apr, checkpoint 49

| wersja/ziarno | decyzje BUY / SELL / CLOSE | rozmiar p10/p50/p90 | dźwignia (wybór) | SL SET: liczba, bps p10/p50/p90 | TP SET: liczba, bps p10/p50/p90 | odrzuty zlecenia | odrzuty dźwigni | odrzuty SL / TP |
|---|---|---|---|---|---|---|---|---|
| A/37 | 1 / 0 / 0 | 0.019 / 0.019 / 0.019 | 3× 70.2%, 31× 10.2%, 5× 9.8%; śr. 6.4×; różnych 23 | 4,089, 421.1 / 745.1 / 1224.8 | 499, 212.7 / 885.4 / 3586.4 | — | — | brak pozycji 4,089 / brak pozycji 499 |
| B/37 | 0 / 18 / 0 | 0.014 / 0.016 / 0.030 | 1× 99.3%, 4× 0.3%, 6× 0.2%; śr. 1.1×; różnych 8 | 181, 13.9 / 99.3 / 223.8 | 72, 237.2 / 467.6 / 862.2 | poniżej min. nominału 10 USD 15 | — | brak pozycji 178 / brak pozycji 70 |
| A/38 | 0 / 2 / 0 | 0.194 / 0.214 / 0.234 | 7× 81.4%, 11× 18.0%, 3× 0.2%; śr. 7.8×; różnych 13 | 50, 152.9 / 366.3 / 654.4 | 11,337, 139.1 / 168.5 / 228.2 | — | — | brak pozycji 50 / brak pozycji 284 |
| B/38 | 1 / 0 / 0 | 0.068 / 0.068 / 0.068 | 1× 71.5%, 21× 26.6%, 40× 0.6%; śr. 6.8×; różnych 21 | 502, 60.2 / 121.0 / 329.6 | 275, 16.3 / 62.1 / 287.1 | — | — | brak pozycji 502 / brak pozycji 274 |
| A/39 | 0 / 2 / 0 | 0.017 / 0.026 / 0.035 | 3× 98.2%, 31× 0.5%, 6× 0.4%; śr. 3.3×; różnych 19 | 12, 87.2 / 170.3 / 265.8 | 21,885, 650.1 / 741.7 / 960.6 | poniżej min. nominału 10 USD 1 | — | brak pozycji 11 / brak pozycji 673 |
| B/39 | 1 / 0 / 0 | 0.066 / 0.066 / 0.066 | 4× 99.7%, 8× 0.2%, 6× 0.1%; śr. 4.0×; różnych 6 | 42, 143.0 / 207.4 / 269.7 | 75, 464.6 / 2078.4 / 3197.2 | — | — | brak pozycji 40 / brak pozycji 43 |

#### Trening

| wersja/ziarno | decyzje | czas s (z kontrolą) | decyzje/s (mediana) | VRAM GB | skaler | sha 87 kolumn |
|---|---|---|---|---|---|---|
| A/37 | 6,021,120 | 179 | 34,077 | 1.48 | d9dc02af5d94e69b | `e7588364e1838273` |
| A/38 | 6,021,120 | 182 | 33,895 | 1.48 | d9dc02af5d94e69b | `e7588364e1838273` |
| A/39 | 6,021,120 | 178 | 35,235 | 1.48 | d9dc02af5d94e69b | `e7588364e1838273` |
| B/37 | 6,021,120 | 180 | 34,324 | 1.48 | d9dc02af5d94e69b | `5ca9aaa471e4e189` |
| B/38 | 6,021,120 | 186 | 33,204 | 1.48 | d9dc02af5d94e69b | `fe5b4b204e6b9074` |
| B/39 | 6,021,120 | 173 | 36,640 | 1.48 | d9dc02af5d94e69b | `731a44b88663eb70` |

## Podgląd replayu

Serwer lokalny: `scripts\run_rl_replay_view.ps1` → http://127.0.0.1:8765/ (wybór checkpointu, okresu i trybu startu: świeży rachunek 100 USDC od daty albo wycinek replayu całego segmentu z faktycznym saldem i pozycją). Gotowe replaye: `data/rl/runs/replay_view/t136cont_B_s37_ckpt98_jul0709_0711`, `data/rl/runs/replay_view/verify_s00_jul_s37_0012`; otwarcie bezpośrednie: `http://127.0.0.1:8765/?replay=<katalog>`.

## Ograniczenia

- Trzy pary w bloku głównym: wynik pilota, nie test istotności.
- Luty i kwiecień leżą w treningu PPO i w wierszach treningowych t136: diagnostyka.
- Parametryzacja rozkładów (Beta, liniowy rozmiar, logarytmiczne odległości) i zasada masek BUY/SELL to wybory techniczne zapisane przed treningiem; nie były strojone.
- Wynik A wobec pierwszego pilota nie jest porównaniem kontrolowanym (inna sieć wyjściowa, inny rozkład akcji, ta sama inicjalizacja tylko w parze A/B).
