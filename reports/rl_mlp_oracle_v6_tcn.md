# rl_mlp_oracle_v6 — diagnoza architektury: TCN vs MLP (trial 38)

Wygenerowano 2026-11-29T02:30:38.339801+00:00. Konfiguracja `configs/rl_mlp_oracle_v6_tcn.json`, plan `data/rl/runs/mlp_oracle_v6_tcn/plan.json` (zamrożony 2026-11-29T02:21:24.664750+00:00). To nie są próby Optuny: historia `rl_mlp_oracle_v6` zawiera wyłącznie MLP.

Protokół v6 bez zmian: cechy 354, pełne q t68 z wyrównaniem do t+1, soft CE 50/50, lipcowy early stopping (≤15 epok, cierpliwość 3), argmax, seedy 37/38/39, miesięczne replaye sierpień/wrzesień/październik 2026 od 10 000 USDC i pozycji zerowej, odrzucenie po pierwszej komórce bez zamknięcia, cel 0,5·średnia(9) + 0,5·średnia(3 najniższych). Sierpień–październik to okres selekcji ekonomicznej v6, nie test niezależny.

## Konfiguracje

| model | okno | parametry | lr | wd | clipping | cfg_id |
|---|---:|---:|---:|---:|---|---|
| mlp_t38 | 112 | 1 800 589 | 0.00283991 | 8.966e-06 | adaptive tail 0.0148208 | `2f9258e1492fad62` |
| tcn_w112 | 112 | 53 891 | 0.00283991 | 8.966e-06 | adaptive tail 0.0148208 | `bfb3c64962149a35` |
| tcn_w1 | 1 | 53 891 | 0.00283991 | 8.966e-06 | adaptive tail 0.0148208 | `e61c3d20d173c9f0` |

TCN: projekcja 354→64 na każdej minucie, 5 bloków (depthwise kernel 5, dylatacje [1, 2, 4, 8, 16], padding z lewej, pointwise 64→64, SiLU, residual), ostatnia minuta po TCN ⊕ projekcja tej minuty → 128→64→3 (SiLU). Pole recepcyjne 125 min; w wariancie 1-minutowym konwolucje widzą tylko bieżącą minutę. Z triala 38 przeniesione: lr, weight decay, clipping (adaptive, ten sam tail); bez dropoutu.

## Wynik

| model | status | score v6 | średnia 9 | dolny tercyl | zamknięcia | prowizje | przed prowizją | PnL mtm | odrzucenie |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| mlp_t38 | complete | -5 068.40 | -4 366.98 | -5 769.82 | 5911 | 37 843.69 | -1 459.12 | -38 948.53 | – |
| tcn_w112 | complete | -9 669.58 | -9 503.84 | -9 835.31 | 33203 | 85 478.82 | -55.72 | -85 517.08 | – |
| tcn_w1 | complete | -9 615.61 | -9 403.99 | -9 827.23 | 31191 | 83 689.61 | -946.27 | -84 619.84 | – |

Zamknięcia, prowizje, wynik przed prowizją i PnL to sumy po wykonanych komórkach (przy odrzuceniu tylko komórki do pierwszego miesiąca bez zamknięcia). Wynik przed prowizją = score zamkniętych pozycji + prowizje tego samego replayu (te same wykonane transakcje).

## Komórki seed × miesiąc

| model | seed | miesiąc | score | przed prowizją | prowizje | zamknięcia | otwarcia | funding |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| mlp_t38 | 37 | 2026-08 | -3 737.88 | 397.08 | 4 134.96 | 592 | 593 | 3.12 |
| mlp_t38 | 37 | 2026-09 | -3 960.12 | -282.89 | 3 677.23 | 516 | 517 | -1.58 |
| mlp_t38 | 37 | 2026-10 | -4 645.35 | -96.44 | 4 548.91 | 677 | 678 | 14.59 |
| mlp_t38 | 38 | 2026-08 | -5 020.78 | 641.59 | 5 662.37 | 875 | 876 | -3.27 |
| mlp_t38 | 38 | 2026-09 | -4 140.90 | -343.33 | 3 797.57 | 561 | 562 | -3.45 |
| mlp_t38 | 38 | 2026-10 | -7 404.14 | -898.62 | 6 505.53 | 1356 | 1357 | 5.24 |
| mlp_t38 | 39 | 2026-08 | -3 467.93 | -694.21 | 2 773.72 | 381 | 382 | 20.32 |
| mlp_t38 | 39 | 2026-09 | -4 884.53 | -453.73 | 4 430.79 | 673 | 674 | 24.35 |
| mlp_t38 | 39 | 2026-10 | -2 041.18 | 271.43 | 2 312.61 | 280 | 281 | 42.23 |
| tcn_w112 | 37 | 2026-08 | -8 633.72 | -291.92 | 8 341.80 | 2093 | 2094 | -4.31 |
| tcn_w112 | 37 | 2026-09 | -8 876.04 | -293.67 | 8 582.37 | 2386 | 2387 | 13.99 |
| tcn_w112 | 37 | 2026-10 | -9 524.80 | -465.99 | 9 058.81 | 3272 | 3273 | 4.28 |
| tcn_w112 | 38 | 2026-08 | -9 714.24 | -9.49 | 9 704.75 | 3984 | 3985 | -7.89 |
| tcn_w112 | 38 | 2026-09 | -9 823.99 | -194.20 | 9 629.79 | 4415 | 4416 | -4.28 |
| tcn_w112 | 38 | 2026-10 | -9 855.09 | 488.74 | 10 343.83 | 4748 | 4749 | -5.22 |
| tcn_w112 | 39 | 2026-08 | -9 488.30 | 171.58 | 9 659.89 | 3341 | 3342 | -2.71 |
| tcn_w112 | 39 | 2026-09 | -9 791.49 | 549.90 | 10 341.38 | 4498 | 4499 | 0.95 |
| tcn_w112 | 39 | 2026-10 | -9 826.86 | -10.67 | 9 816.20 | 4466 | 4467 | 4.99 |
| tcn_w1 | 37 | 2026-08 | -8 253.20 | 145.60 | 8 398.80 | 1943 | 1944 | -15.82 |
| tcn_w1 | 37 | 2026-09 | -9 114.01 | -280.68 | 8 833.33 | 2621 | 2622 | -4.08 |
| tcn_w1 | 37 | 2026-10 | -9 561.00 | 203.30 | 9 764.30 | 3470 | 3471 | -2.51 |
| tcn_w1 | 38 | 2026-08 | -9 157.59 | -191.83 | 8 965.76 | 2661 | 2662 | -12.60 |
| tcn_w1 | 38 | 2026-09 | -9 378.48 | -165.90 | 9 212.58 | 3046 | 3047 | -1.60 |
| tcn_w1 | 38 | 2026-10 | -9 854.73 | -128.19 | 9 726.54 | 4641 | 4642 | 1.71 |
| tcn_w1 | 39 | 2026-08 | -9 689.94 | -125.63 | 9 564.31 | 3785 | 3786 | -2.45 |
| tcn_w1 | 39 | 2026-09 | -9 733.50 | -234.14 | 9 499.36 | 3997 | 3998 | -1.13 |
| tcn_w1 | 39 | 2026-10 | -9 893.44 | -168.80 | 9 724.64 | 5027 | 5028 | -4.93 |

## Trening

| model | seed | najlepsza epoka | epoki | stop | najlepsze CE lipca | czas treningu s |
|---|---:|---:|---:|---|---:|---:|
| mlp_t38 | 37 | 2 | 5 | patience | 0.772108 | 38.5 |
| mlp_t38 | 38 | 3 | 6 | patience | 0.775255 | 46.5 |
| mlp_t38 | 39 | 6 | 9 | patience | 0.774506 | 74.1 |
| tcn_w112 | 37 | 1 | 4 | patience | 1.090554 | 84.7 |
| tcn_w112 | 38 | 1 | 4 | patience | 1.207783 | 87.3 |
| tcn_w112 | 39 | 3 | 6 | patience | 1.330134 | 122.9 |
| tcn_w1 | 37 | 1 | 4 | patience | 1.107473 | 49.1 |
| tcn_w1 | 38 | 1 | 4 | patience | 1.072260 | 48.3 |
| tcn_w1 | 39 | 3 | 6 | patience | 1.114013 | 72.1 |

## Przebieg uczenia (lipcowe CE vs strata treningowa)

| model | najlepsze CE lipca (37/38/39) | strata treningowa ostatniej epoki (37/38/39) |
|---|---|---|
| mlp_t38 | 0.772 / 0.775 / 0.775 | 0.813 / 0.812 / 0.808 |
| tcn_w112 | 1.091 / 1.208 / 1.330 | 0.577 / 0.591 / 0.550 |
| tcn_w1 | 1.107 / 1.072 / 1.114 | 0.606 / 0.611 / 0.578 |

Odniesienie: CE rozkładu jednostajnego = ln 3 ≈ 1,099. Strata treningowa to ważona soft CE na wierszach przed lipcem (MLP z dropoutem w trybie train), CE lipca to score 50/50 w trybie eval.

## Wniosek

- Oba TCN są dopuszczalne (9/9 komórek z zamknięciami), ale wyraźnie gorsze od MLP triala 38: score -9 669.58 (okno 112) i -9 615.61 (okno 1) wobec -5 068.40. Każda komórka TCN traci 8,2–9,9 tys. z 10 000 USDC.
- Przyczyną są prowizje przy znacznie częstszym handlu: 33203 i 31191 zamknięć wobec 5911 u MLP. Przed prowizją wszystkie trzy modele są blisko zera (suma 9 komórek -55.72, -946.27, -1 459.12 USDC).
- Lipcowe CE TCN w najlepszej epoce jest na poziomie lub powyżej ln 3, przy niższej stracie treningowej niż u MLP; od epoki 2 CE lipca rośnie (best epoch 1 dla seedów 37/38, 3 dla 39). Model dopasowuje się do części treningowej i nie przenosi tego na lipiec. Ustawienia (LR, weight decay, clipping) pochodzą z MLP triala 38 i nie były dobierane dla TCN — to część warunków diagnozy, nie strojenie.
- Okno 112 minut nie daje przewagi nad oknem 1 minuty w tym TCN (score różni się o 53.97 USDC na korzyść okna 1); historia wewnątrz okna nie wnosi tu użytecznej informacji ponad bieżącą minutę.
- Czas treningu na seed: TCN okno 112 98.3 s, okno 1 56.5 s, MLP t38 53.1 s (średnio; ta sama karta GPU, MLP liczony wcześniej w study).
- Diagnoza nie zmienia study: historia Optuny v6 zawiera tylko MLP, a wznowienie MLP przebiega niezależnie od tego wyniku.
