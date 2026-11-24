# Model wykonania taker BTC-PERP: przejście po L2 i krzywa brakującej głębokości (2026-11-24)

Polecenie użytkownika z 2026-11-24. Przesiew architektur RL jest wstrzymany do oceny tego wyniku. Holdout (od 2026-08-01) zamknięty: żaden plik z tego okresu nie był czytany. Kod: `src/trilevel_v1/rl/execdepth.py`, `execdepth_val.py`, `execdepth_report.py`; silnik `rust/hlsim/src/engine.rs` (wariant `curve`); krzywa `configs/rl_exec_depth_curve_v1.json`; tabele `reports/rl_exec_depth/`; duże pliki `data/rl/runs/exec_depth_v1/`.

## 0. Wstrzymanie przesiewu

Sterownik kampanii v2 zabity 2026-11-24 przed kolejnym etapem (awans i finał nie wystartują). Dwa trwające przebiegi zatrzymane zaraz po zapisie checkpointu 3 M: `data/rl/runs/window_hpo_v1/v2/runs/s10/apr_s37/ckpt_0049.pt` (22:34:53 UTC) i `.../s11/feb_s37/ckpt_0049.pt` (22:34:59 UTC), oba wznawialne (stan Adama i RNG), jeszcze nieocenione. Po zatrzymaniu: 0 procesów treningu, GPU bezczynne. Ostatnia w pełni ukończona próba: s09 (TCN W32, oba bloki); s10 ma oceniony luty. Wyniki, checkpointy i logi zachowane.

## 1. Przejście po poziomach L2 (pełniejsze dane)

Źródło: S3 `l2Book` BTC, 20 poziomów na stronę, kadencja ~0,54 s (development do połowy czerwca 2026). Sonda co 5 min o hh:mm:00 + 300 ms (chwila dotarcia zlecenia), tylko migawka nie starsza niż 1 s. Kalibracja: 30 dni 2025-06-01 → 2026-03-01 (co 9. dzień), walidacja: 21 późniejszych dni 2026-03-01 → 2026-06-15 (co 5. dzień), bez dni z luką mark > 1 h. Siatka 46 wielkości od 10 USD do 5 mln USD, zagęszczona do ~10 tys. USD: zlecenia agenta (100 USDC × do 40× = 4 tys. USD), zamknięcia i SL/TP do wielkości pozycji, odwrócenia do ~2×. Kupno po stronie ask, sprzedaż po bid. Limit IOC = mark ± 1 % (zwykłe zlecenia, zamknięcia), ± 10 % (SL/TP).

Kalibracja, limit 1 % (VWAP w bp od najlepszej ceny, na niekorzyść; `obcięte` = przejście skończyło się na ostatnim zapisanym poziomie):

| strona | USD | n | VWAP mediana | VWAP p90 | VWAP maks. | wykonane (śr.) | częściowe | obcięte |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| buy | 10 | 8400 | 0.000 | 0.000 | 0.44 | 100.00% | 0.00% | 0.00% |
| buy | 100 | 8400 | 0.000 | 0.000 | 1.32 | 100.00% | 0.00% | 0.00% |
| buy | 500 | 8400 | 0.000 | 0.000 | 2.53 | 99.99% | 0.04% | 0.04% |
| buy | 1,000 | 8400 | 0.000 | 0.000 | 2.68 | 99.97% | 0.05% | 0.05% |
| buy | 2,000 | 8400 | 0.000 | 0.000 | 2.76 | 99.95% | 0.08% | 0.08% |
| buy | 4,000 | 8400 | 0.000 | 0.000 | 2.82 | 99.92% | 0.13% | 0.13% |
| buy | 8,000 | 8400 | 0.000 | 0.049 | 3.29 | 99.88% | 0.18% | 0.18% |
| buy | 20,000 | 8400 | 0.000 | 0.178 | 3.58 | 99.80% | 0.31% | 0.31% |
| buy | 50,000 | 8400 | 0.000 | 0.390 | 3.78 | 99.67% | 0.55% | 0.55% |
| buy | 100,000 | 8400 | 0.000 | 0.562 | 3.99 | 99.46% | 0.90% | 0.90% |
| buy | 500,000 | 8400 | 0.023 | 1.108 | 4.05 | 98.10% | 3.71% | 3.73% |
| buy | 1,000,000 | 8400 | 0.240 | 1.336 | 4.05 | 95.84% | 9.06% | 9.10% |
| buy | 2,000,000 | 8400 | 0.614 | 1.522 | 4.29 | 89.41% | 26.38% | 26.45% |
| buy | 5,000,000 | 8400 | 0.943 | 1.622 | 4.45 | 63.62% | 75.13% | 75.21% |
| sell | 10 | 8400 | -0.000 | -0.000 | 0.51 | 100.00% | 0.00% | 0.00% |
| sell | 100 | 8400 | -0.000 | -0.000 | 1.24 | 100.00% | 0.00% | 0.00% |
| sell | 500 | 8400 | -0.000 | -0.000 | 1.81 | 100.00% | 0.01% | 0.01% |
| sell | 1,000 | 8400 | -0.000 | -0.000 | 2.03 | 99.99% | 0.04% | 0.04% |
| sell | 2,000 | 8400 | -0.000 | -0.000 | 2.81 | 99.96% | 0.10% | 0.10% |
| sell | 4,000 | 8400 | -0.000 | -0.000 | 3.30 | 99.92% | 0.15% | 0.15% |
| sell | 8,000 | 8400 | -0.000 | 0.035 | 3.54 | 99.88% | 0.18% | 0.18% |
| sell | 20,000 | 8400 | -0.000 | 0.167 | 3.69 | 99.80% | 0.32% | 0.32% |
| sell | 50,000 | 8400 | -0.000 | 0.380 | 3.74 | 99.62% | 0.61% | 0.61% |
| sell | 100,000 | 8400 | -0.000 | 0.550 | 5.51 | 99.40% | 0.96% | 0.96% |
| sell | 500,000 | 8400 | 0.013 | 1.086 | 8.08 | 98.00% | 3.85% | 3.85% |
| sell | 1,000,000 | 8400 | 0.216 | 1.330 | 8.43 | 96.11% | 8.04% | 8.04% |
| sell | 2,000,000 | 8400 | 0.588 | 1.537 | 8.80 | 90.39% | 24.13% | 24.17% |
| sell | 5,000,000 | 8400 | 0.945 | 1.639 | 8.99 | 65.53% | 72.42% | 72.45% |

To samo na dniach walidacji: `reports/rl_exec_depth/walks_validation_summary.csv`. Pełne wyniki per sonda (VWAP, wykonana ilość w limicie 1 % i 10 %, obcięcie, głębokość 20 poziomów) w `data/rl/runs/exec_depth_v1/walks_*.parquet`.

- buy: łączna wartość 20 poziomów p10 1.07 mln USD, mediana 3.23 mln, p90 7.30 mln (8396 sond kalibracji).
- sell: łączna wartość 20 poziomów p10 1.16 mln USD, mediana 3.35 mln, p90 7.73 mln (8396 sond kalibracji).

## 2. Krzywa głębokości i wariant symulatora `curve`

central = median marginal distance (bp from the best level) of the level holding the q-th USD; worse = 90th percentile; measured while at least 95 % of the calibration probes hold q on their 20 levels; beyond, each curve continues from its last measured point as anchor * (q / q_last)^b, b = power-law exponent of the worse curve on its measured positive range; monotone in q.

| USD | kupno: centralna [bp] | kupno: gorsza (p90) | sprzedaż: centralna | sprzedaż: gorsza | zmierzona |
|---:|---:|---:|---:|---:|---|
| 10 | 0.000 | 0.000 | 0.000 | 0.000 | tak |
| 100 | 0.000 | 0.000 | 0.000 | 0.000 | tak |
| 500 | 0.000 | 0.000 | 0.000 | 0.000 | tak |
| 1,000 | 0.000 | 0.000 | 0.000 | 0.000 | tak |
| 2,000 | 0.000 | 0.000 | 0.000 | 0.000 | tak |
| 4,000 | 0.000 | 0.000 | 0.000 | 0.000 | tak |
| 8,000 | 0.000 | 0.096 | 0.000 | 0.092 | tak |
| 20,000 | 0.000 | 0.337 | 0.000 | 0.331 | tak |
| 50,000 | 0.000 | 0.635 | 0.000 | 0.628 | tak |
| 100,000 | 0.000 | 0.880 | 0.000 | 0.867 | tak |
| 500,000 | 0.147 | 1.656 | 0.093 | 1.622 | tak |
| 1,000,000 | 0.237 | 2.676 | 0.151 | 2.648 | ekstrapolacja |
| 2,000,000 | 0.383 | 4.324 | 0.247 | 4.323 | ekstrapolacja |
| 5,000,000 | 0.723 | 8.156 | 0.471 | 8.261 | ekstrapolacja |

Silnik (`exec_model` cal, `exec_beyond_best: "curve"`, `exec_depth_variant`: `central` | `worse`):
- najlepszy poziom = estymata `hyb` (cena i ilość, jak dotąd);
- dalej poziomy replayu, gdy migawka ma ≤ 6 s (jak `replay_depth`);
- brakująca głębokość (za ostatnim użytecznym poziomem albo w luce archiwum wszystko za estymowanym best) z krzywej: cena segmentu = best `hyb` × (1 ± dystans krzywej przy skumulowanym nominale), zaokrąglona do ważnej ceny na niekorzyść, nigdy lepsza od ostatniego poziomu; ostatni punkt krzywej ma nieograniczoną pojemność;
- wykonuje się wszystko, co krzywa umieszcza w limicie IOC; reszta wygasa jako BOOK_LIMIT. Koniec zapisu L2 nie anuluje reszty (brak DEPTH_NO_DATA) i nie ucina epizodu;
- wyjście kroku `curve_lots` (ilość z krzywej). Testy Rust: luka archiwum wypełniona bez anulowania, zatrzymanie na limicie IOC, kontynuacja po świeżych poziomach replayu.

## 3. Walidacja: stary vs nowy silnik na ukrytych migawkach

Dni walidacji (nieużyte do krzywej i do kalibracji `hyb`). Referencja = to samo zlecenie (te same żądane loty, ten sam limit) przeprowadzone po świeżej migawce 20 poziomów w chwili dotarcia. Potem usunięte wszystkie migawki z okna (t − A, t + 2 s] wokół zlecenia (A = 10 / 60 / 300 s; `fresh` = bez ukrywania) i identyczne zlecenia w silniku: `old` = centralna `hyb` + `replay_depth`, `new` = centralna `hyb` + krzywa centralna, `new_worse` = krzywa p90. Scenariusze: `open` (z płaskiej pozycji, 22 wielkości), `reverse` (pozycja ~Q/2 otwarta 7 min wcześniej na świeżych danych, potem zlecenie przeciwne: zamknięcie + nowa strona), `sltp` (pozycja Q z SL i TP 15 bp; zlecenie = reduce-only IOC wyzwolenia, limit 10 %, migawki ukryte wokół minuty wyzwolenia). Odrzucenia regułami giełdy (np. minimalny nominał) wyłączone z porównania.

Błąd VWAP = (VWAP silnika − VWAP referencji) w bp na niekorzyść pozycji; błąd ilości = (wykonane − wykonane w referencji) / żądane; błąd pozycji = pozycja po zleceniu − pozycja według referencji (USD).

| scenariusz | ukrycie | silnik | wielkości | n | błąd VWAP med. [bp] | |błąd VWAP| p90 [bp] | błąd ilości śr. | niedopełnione | |błąd pozycji| śr. [USD] | błąd pozycji > 1 USD | użyta krzywa | anulowane (brak głębokości) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| open | 10s | new | agent <= 8k | 43020 | 0.000 | 0.148 | +0.0002 | 0.00% | 0.83 | 0.03% | 0.00% | 0.00% |
| open | 10s | new | large >= 20k | 17208 | -0.000 | 1.315 | +0.0159 | 0.00% | 24999.37 | 4.08% | 50.00% | 0.00% |
| open | 10s | new_worse | agent <= 8k | 43020 | 0.000 | 0.148 | +0.0002 | 0.00% | 0.83 | 0.03% | 0.00% | 0.00% |
| open | 10s | new_worse | large >= 20k | 17208 | 0.000 | 1.872 | +0.0159 | 0.00% | 24999.37 | 4.08% | 50.00% | 0.00% |
| open | 10s | old | agent <= 8k | 43020 | 0.000 | 0.148 | +0.0002 | 0.00% | 0.83 | 0.03% | 0.00% | 0.00% |
| open | 10s | old | large >= 20k | 17208 | -0.015 | 1.466 | -0.3023 | 49.44% | 404150.43 | 50.09% | 0.00% | 50.00% |
| open | 300s | new | agent <= 8k | 43020 | 0.000 | 0.148 | +0.0002 | 0.00% | 0.83 | 0.03% | 0.00% | 0.00% |
| open | 300s | new | large >= 20k | 17208 | -0.000 | 1.315 | +0.0159 | 0.00% | 24999.37 | 4.08% | 50.00% | 0.00% |
| open | 300s | new_worse | agent <= 8k | 43020 | 0.000 | 0.148 | +0.0002 | 0.00% | 0.83 | 0.03% | 0.00% | 0.00% |
| open | 300s | new_worse | large >= 20k | 17208 | 0.000 | 1.872 | +0.0159 | 0.00% | 24999.37 | 4.08% | 50.00% | 0.00% |
| open | 300s | old | agent <= 8k | 43020 | 0.000 | 0.148 | +0.0002 | 0.00% | 0.83 | 0.03% | 0.00% | 0.00% |
| open | 300s | old | large >= 20k | 17208 | -0.015 | 1.466 | -0.3023 | 49.44% | 404150.43 | 50.09% | 0.00% | 50.00% |
| open | 60s | new | agent <= 8k | 43020 | 0.000 | 0.148 | +0.0002 | 0.00% | 0.83 | 0.03% | 0.00% | 0.00% |
| open | 60s | new | large >= 20k | 17208 | -0.000 | 1.315 | +0.0159 | 0.00% | 24999.37 | 4.08% | 50.00% | 0.00% |
| open | 60s | new_worse | agent <= 8k | 43020 | 0.000 | 0.148 | +0.0002 | 0.00% | 0.83 | 0.03% | 0.00% | 0.00% |
| open | 60s | new_worse | large >= 20k | 17208 | 0.000 | 1.872 | +0.0159 | 0.00% | 24999.37 | 4.08% | 50.00% | 0.00% |
| open | 60s | old | agent <= 8k | 43020 | 0.000 | 0.148 | +0.0002 | 0.00% | 0.83 | 0.03% | 0.00% | 0.00% |
| open | 60s | old | large >= 20k | 17208 | -0.015 | 1.466 | -0.3023 | 49.44% | 404150.43 | 50.09% | 0.00% | 50.00% |
| open | fresh | new | agent <= 8k | 43020 | 0.000 | 0.000 | +0.0002 | 0.00% | 0.83 | 0.03% | 0.04% | 0.00% |
| open | fresh | new | large >= 20k | 17208 | 0.000 | 0.004 | +0.0159 | 0.00% | 24999.37 | 4.08% | 4.07% | 0.00% |
| open | fresh | new_worse | agent <= 8k | 43020 | 0.000 | 0.000 | +0.0002 | 0.00% | 0.83 | 0.03% | 0.04% | 0.00% |
| open | fresh | new_worse | large >= 20k | 17208 | 0.000 | 0.004 | +0.0159 | 0.00% | 24999.37 | 4.08% | 4.07% | 0.00% |
| open | fresh | old | agent <= 8k | 43020 | 0.000 | 0.000 | -0.0001 | 0.03% | 0.34 | 0.03% | 0.00% | 0.04% |
| open | fresh | old | large >= 20k | 17208 | -0.000 | 0.000 | +0.0001 | 0.43% | 605.44 | 1.48% | 0.00% | 4.07% |
| reverse | 10s | new | agent <= 8k | 17208 | -0.000 | 0.157 | +0.0002 | 0.00% | 1.04 | 0.03% | 0.00% | 0.00% |
| reverse | 10s | new | large >= 20k | 5736 | 0.000 | 1.080 | +0.0049 | 0.00% | 2174.98 | 0.96% | 50.00% | 0.00% |
| reverse | 10s | new_worse | agent <= 8k | 17208 | -0.000 | 0.157 | +0.0002 | 0.00% | 1.04 | 0.03% | 0.00% | 0.00% |
| reverse | 10s | new_worse | large >= 20k | 5736 | -0.000 | 0.817 | +0.0049 | 0.00% | 2174.98 | 0.96% | 50.00% | 0.00% |
| reverse | 10s | old | agent <= 8k | 17208 | -0.000 | 0.157 | +0.0002 | 0.00% | 1.04 | 0.03% | 0.00% | 0.00% |
| reverse | 10s | old | large >= 20k | 5736 | -0.000 | 1.116 | -0.1827 | 49.44% | 93014.37 | 50.09% | 0.00% | 50.00% |
| reverse | 300s | new | agent <= 8k | 17208 | -0.000 | 0.157 | +0.0002 | 0.00% | 1.04 | 0.03% | 0.00% | 0.00% |
| reverse | 300s | new | large >= 20k | 5736 | 0.000 | 1.080 | +0.0049 | 0.00% | 2174.98 | 0.96% | 50.00% | 0.00% |
| reverse | 300s | new_worse | agent <= 8k | 17208 | -0.000 | 0.157 | +0.0002 | 0.00% | 1.04 | 0.03% | 0.00% | 0.00% |
| reverse | 300s | new_worse | large >= 20k | 5736 | -0.000 | 0.817 | +0.0049 | 0.00% | 2174.98 | 0.96% | 50.00% | 0.00% |
| reverse | 300s | old | agent <= 8k | 17208 | -0.000 | 0.157 | +0.0002 | 0.00% | 1.04 | 0.03% | 0.00% | 0.00% |
| reverse | 300s | old | large >= 20k | 5736 | -0.000 | 1.116 | -0.1827 | 49.44% | 93014.37 | 50.09% | 0.00% | 50.00% |
| reverse | 60s | new | agent <= 8k | 17208 | -0.000 | 0.157 | +0.0002 | 0.00% | 1.04 | 0.03% | 0.00% | 0.00% |
| reverse | 60s | new | large >= 20k | 5736 | 0.000 | 1.080 | +0.0049 | 0.00% | 2174.98 | 0.96% | 50.00% | 0.00% |
| reverse | 60s | new_worse | agent <= 8k | 17208 | -0.000 | 0.157 | +0.0002 | 0.00% | 1.04 | 0.03% | 0.00% | 0.00% |
| reverse | 60s | new_worse | large >= 20k | 5736 | -0.000 | 0.817 | +0.0049 | 0.00% | 2174.98 | 0.96% | 50.00% | 0.00% |
| reverse | 60s | old | agent <= 8k | 17208 | -0.000 | 0.157 | +0.0002 | 0.00% | 1.04 | 0.03% | 0.00% | 0.00% |
| reverse | 60s | old | large >= 20k | 5736 | -0.000 | 1.116 | -0.1827 | 49.44% | 93014.37 | 50.09% | 0.00% | 50.00% |
| reverse | fresh | new | agent <= 8k | 17208 | 0.000 | 0.000 | +0.0002 | 0.00% | 1.04 | 0.03% | 0.05% | 0.00% |
| reverse | fresh | new | large >= 20k | 5736 | 0.000 | 0.000 | +0.0049 | 0.00% | 2174.98 | 0.96% | 0.94% | 0.00% |
| reverse | fresh | new_worse | agent <= 8k | 17208 | 0.000 | 0.000 | +0.0002 | 0.00% | 1.04 | 0.03% | 0.05% | 0.00% |
| reverse | fresh | new_worse | large >= 20k | 5736 | 0.000 | 0.000 | +0.0049 | 0.00% | 2174.98 | 0.96% | 0.94% | 0.00% |
| reverse | fresh | old | agent <= 8k | 17208 | 0.000 | 0.000 | -0.0002 | 0.03% | 0.40 | 0.03% | 0.00% | 0.05% |
| reverse | fresh | old | large >= 20k | 5736 | 0.000 | 0.000 | +0.0000 | 0.19% | 169.39 | 0.42% | 0.00% | 0.94% |
| sltp | 10s | new | agent <= 8k | 8580 | -0.000 | 0.490 | +0.0000 | 0.00% | 0.00 | 0.00% | 0.00% | 0.00% |
| sltp | 10s | new | large >= 20k | 2860 | -0.000 | 1.312 | +0.0041 | 0.00% | 2080.12 | 1.05% | 50.00% | 0.00% |
| sltp | 10s | new_worse | agent <= 8k | 8580 | -0.000 | 0.490 | +0.0000 | 0.00% | 0.00 | 0.00% | 0.00% | 0.00% |
| sltp | 10s | new_worse | large >= 20k | 2860 | 0.000 | 0.997 | +0.0041 | 0.00% | 2080.12 | 1.05% | 50.00% | 0.00% |
| sltp | 10s | old | agent <= 8k | 8580 | -0.000 | 0.490 | +0.0000 | 0.00% | 0.00 | 0.00% | 0.00% | 0.00% |
| sltp | 10s | old | large >= 20k | 2882 | -0.000 | 1.345 | -0.1882 | 48.23% | 94833.64 | 48.68% | 0.00% | 0.00% |
| sltp | 300s | new | agent <= 8k | 8580 | -0.000 | 0.490 | +0.0000 | 0.00% | 0.00 | 0.00% | 0.00% | 0.00% |
| sltp | 300s | new | large >= 20k | 2860 | -0.000 | 1.312 | +0.0041 | 0.00% | 2080.12 | 1.05% | 50.00% | 0.00% |
| sltp | 300s | new_worse | agent <= 8k | 8580 | -0.000 | 0.490 | +0.0000 | 0.00% | 0.00 | 0.00% | 0.00% | 0.00% |
| sltp | 300s | new_worse | large >= 20k | 2860 | 0.000 | 0.997 | +0.0041 | 0.00% | 2080.12 | 1.05% | 50.00% | 0.00% |
| sltp | 300s | old | agent <= 8k | 8580 | -0.000 | 0.490 | +0.0000 | 0.00% | 0.00 | 0.00% | 0.00% | 0.00% |
| sltp | 300s | old | large >= 20k | 2869 | -0.000 | 1.309 | -0.1300 | 37.12% | 64210.76 | 37.57% | 0.00% | 0.00% |
| sltp | 60s | new | agent <= 8k | 8580 | -0.000 | 0.490 | +0.0000 | 0.00% | 0.00 | 0.00% | 0.00% | 0.00% |
| sltp | 60s | new | large >= 20k | 2860 | -0.000 | 1.312 | +0.0041 | 0.00% | 2080.12 | 1.05% | 50.00% | 0.00% |
| sltp | 60s | new_worse | agent <= 8k | 8580 | -0.000 | 0.490 | +0.0000 | 0.00% | 0.00 | 0.00% | 0.00% | 0.00% |
| sltp | 60s | new_worse | large >= 20k | 2860 | 0.000 | 0.997 | +0.0041 | 0.00% | 2080.12 | 1.05% | 50.00% | 0.00% |
| sltp | 60s | old | agent <= 8k | 8580 | -0.000 | 0.490 | +0.0000 | 0.00% | 0.00 | 0.00% | 0.00% | 0.00% |
| sltp | 60s | old | large >= 20k | 2882 | -0.000 | 1.345 | -0.1882 | 48.23% | 94833.64 | 48.68% | 0.00% | 0.00% |
| sltp | fresh | new | agent <= 8k | 8580 | -0.000 | 0.129 | +0.0000 | 0.00% | 0.00 | 0.00% | 0.00% | 0.00% |
| sltp | fresh | new | large >= 20k | 2860 | -0.000 | 0.053 | +0.0041 | 0.00% | 2080.12 | 1.05% | 1.26% | 0.00% |
| sltp | fresh | new_worse | agent <= 8k | 8580 | -0.000 | 0.129 | +0.0000 | 0.00% | 0.00 | 0.00% | 0.00% | 0.00% |
| sltp | fresh | new_worse | large >= 20k | 2860 | -0.000 | 0.057 | +0.0041 | 0.00% | 2080.12 | 1.05% | 1.26% | 0.00% |
| sltp | fresh | old | agent <= 8k | 8580 | -0.000 | 0.129 | +0.0000 | 0.00% | 0.00 | 0.00% | 0.00% | 0.00% |
| sltp | fresh | old | large >= 20k | 2861 | -0.000 | 0.028 | -0.0017 | 0.56% | 777.21 | 0.87% | 0.00% | 0.00% |

### Największe zlecenia (≥ 20 tys. USD, migawki ukryte)

`pokrycie` = średni udział nominału zlecenia mieszczący się w 20 zapisanych poziomach referencji; `ref. obcięta` = referencja skończyła się na ostatnim poziomie (jej VWAP i ilość są wtedy dolną granicą).

| scenariusz | USD | silnik | n | pokrycie | ref. obcięta | błąd VWAP med. [bp] | błąd ilości śr. | |błąd pozycji| [USD] |
|---|---|---|---|---|---|---|---|---|
| open | 20,000 | new | 8604 | 99.94% | 0.10% | -0.000 | +0.0006 | 12.6 |
| open | 20,000 | new_worse | 8604 | 99.94% | 0.10% | -0.000 | +0.0006 | 12.6 |
| open | 20,000 | old | 8604 | 99.94% | 0.10% | -0.000 | +0.0006 | 12.6 |
| open | 50,000 | new | 8604 | 99.89% | 0.17% | 0.000 | +0.0011 | 56.9 |
| open | 50,000 | new_worse | 8604 | 99.89% | 0.17% | 0.000 | +0.0011 | 56.9 |
| open | 50,000 | old | 8604 | 99.89% | 0.17% | 0.000 | +0.0011 | 56.9 |
| open | 100,000 | new | 8604 | 99.81% | 0.28% | -0.000 | +0.0019 | 187.0 |
| open | 100,000 | new_worse | 8604 | 99.81% | 0.28% | -0.000 | +0.0019 | 187.0 |
| open | 100,000 | old | 8604 | 99.81% | 0.28% | -0.000 | +0.0019 | 187.0 |
| open | 500,000 | new | 8604 | 99.14% | 1.74% | -0.085 | +0.0086 | 4308.0 |
| open | 500,000 | new_worse | 8604 | 99.14% | 1.74% | 0.416 | +0.0086 | 4308.0 |
| open | 500,000 | old | 8604 | 99.14% | 1.74% | -0.143 | -0.3679 | 187087.4 |
| open | 1,000,000 | new | 8604 | 97.96% | 5.26% | -0.329 | +0.0204 | 20381.0 |
| open | 1,000,000 | new_worse | 8604 | 97.96% | 5.26% | 1.079 | +0.0204 | 20381.0 |
| open | 1,000,000 | old | 8604 | 97.96% | 5.26% | -0.473 | -0.6679 | 671064.3 |
| open | 2,000,000 | new | 8604 | 93.75% | 16.91% | -0.693 | +0.0625 | 125050.7 |
| open | 2,000,000 | new_worse | 8604 | 93.75% | 16.91% | 2.028 | +0.0625 | 125050.7 |
| open | 2,000,000 | old | 8604 | 93.75% | 16.91% | -0.950 | -0.7816 | 1566494.4 |
| reverse | 50,000 | new | 8604 | 99.89% | 0.17% | -0.000 | +0.0011 | 56.8 |
| reverse | 50,000 | new_worse | 8604 | 99.89% | 0.17% | -0.000 | +0.0011 | 56.8 |
| reverse | 50,000 | old | 8604 | 99.89% | 0.17% | -0.000 | +0.0011 | 56.8 |
| reverse | 500,000 | new | 8604 | 99.14% | 1.74% | -0.085 | +0.0086 | 4293.2 |
| reverse | 500,000 | new_worse | 8604 | 99.14% | 1.74% | 0.411 | +0.0086 | 4293.2 |
| reverse | 500,000 | old | 8604 | 99.14% | 1.74% | -0.141 | -0.3666 | 185972.0 |
| sltp | 50,000 | new | 4290 | 100.00% | 0.00% | 0.000 | +0.0000 | 0.0 |
| sltp | 50,000 | new_worse | 4290 | 100.00% | 0.00% | 0.000 | +0.0000 | 0.0 |
| sltp | 50,000 | old | 4290 | 100.00% | 0.00% | 0.000 | +0.0000 | 0.0 |
| sltp | 500,000 | new | 4290 | 99.18% | 2.10% | -0.188 | +0.0083 | 4160.2 |
| sltp | 500,000 | new_worse | 4290 | 99.18% | 2.10% | 0.372 | +0.0083 | 4160.2 |
| sltp | 500,000 | old | 4343 | 99.19% | 1.93% | -0.186 | -0.3357 | 168280.4 |

Per wielkość dla wszystkich scenariuszy: `reports/rl_exec_depth/validation_by_size.csv`.

## 4. Wnioski

- `open`, wielkości agenta, ukryte migawki: niedopełnione zlecenia old 0.0% vs new 0.0%; średni |błąd pozycji| old 0.83 USD vs new 0.83 USD.
- `reverse`, wielkości agenta, ukryte migawki: niedopełnione zlecenia old 0.0% vs new 0.0%; średni |błąd pozycji| old 1.04 USD vs new 1.04 USD.
- `sltp`, wielkości agenta, ukryte migawki: niedopełnione zlecenia old 0.0% vs new 0.0%; średni |błąd pozycji| old 0.00 USD vs new 0.00 USD.
- **Dla wielkości agenta (do 8 tys. USD, także odwrócenia i SL/TP) stary i nowy silnik dają identyczny wynik**, również przy ukrytych migawkach. W luce archiwum estymata `hyb` najlepszego poziomu (tabela transakcyjna) mieści typowo ~307 tys. USD (p10 257 tys.), więc stary silnik anulował resztę (DEPTH_NO_DATA) dopiero od zleceń 500,000 USD. W walidacji żadne zlecenie w zakresie agenta nie zostało anulowane ani ucięte z powodu końca danych L2.
- Wyniki dla ukrycia 10 / 60 / 300 s są identyczne: od 1 s wieku migawki estymata `hyb` zależy tylko od ostatniej transakcji (i jej wieku), nie od wieku migawki, a głębokość replayu i tak nie jest używana powyżej 6 s.
- **Duże zlecenia (≥ 500 tys. USD) w luce:** stary silnik wykonuje tylko część pokrytą estymowanym best (średnie niedopełnienie 34–78 % żądanej ilości, błąd pozycji setki tysięcy USD), nowy wykonuje całość po krzywej: błąd ilości ≈ 0 (dodatni tam, gdzie referencja sama jest obcięta na 20. poziomie), mediana błędu VWAP od −0,09 bp (500 tys.) do −0,7 bp (2 mln, referencja obcięta w 17 % sond). Wariant `new_worse` (p90) daje +0,4 bp przy 500 tys. i +2 bp przy 2 mln: krzywa centralna lekko zaniża poślizg dużych zleceń, gorsza go zawyża.
- Na świeżych migawkach oba silniki używają tych samych poziomów replayu; różnice względem referencji to estymata `hyb` najlepszej ceny (|błąd| p90 ≤ 0,13 bp dla wielkości agenta). Przy zleceniach większych niż 20 zapisanych poziomów (od ~1 mln USD) stary silnik anulował resztę także na świeżych danych, nowy dopełnia ją z krzywej.
- Praktycznie dla agenta ze 100 USDC zmiana modelu nie zmienia wykonania; usuwa natomiast przypadek anulowania i ucięcia przy dużych zleceniach i w lukach archiwum, ze zmierzonym poślizgiem z L2.

## 5. Odtworzenie

```powershell
$env:PYTHONPATH='src'
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.execdepth measure
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.execdepth fit
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.execdepth validate
.venv-rl\Scripts\python.exe -m trilevel_v1.rl.execdepth report
```

Testy:

```
59 passed, 4 warnings in 28.84s
rust: cargo test --no-default-features --release: 42 passed, 0 failed
```

