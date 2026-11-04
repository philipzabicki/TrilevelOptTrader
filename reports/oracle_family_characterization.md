# Rodzina Oracle (f, h_min, epsilon) — charakterystyka

Raport generowany: `python -m hlhist oracle-family --stage report` (dane z `data/results/oracle_v1/family/`, poza gitem). Kontrakt: [docs/oracle_family_contract.md](../docs/oracle_family_contract.md), config: `configs/oracle_family.json`.

**Oracle** = offline generator znający całą przyszłość analizowanego okresu (nie cenowy oracle Hyperliquid). Wszystkie liczby to diagnostyka hindsight z reinwestowaniem, bez limitów płynności i market impact; nie są wynikiem OOS ani oceną modelu. Studentów, cech, BASE i testu modeli w tym etapie nie ma.

`log(E/E0)*` to pomocnicza miara numeryczna (logarytm mnożnika kapitału), nie procent.

## 1. Zakres i okresy

- Kalibracja (dobór siatki): `[2025-03-22T10:48:00Z, 2026-08-01T00:00:00Z)`, D = 496.5500 doby, 715032 minut, koniec etykiet (terminal) 2026-08-01T00:00:00Z; dane `market-2_parser2.0_cls2.1` (hash 92ba48aab3a8c1d7), katalog wyników kod 83014e76cf223ba4.
  - Uwaga o hashu kodu kalibracji: results directory key = code hash at the start of the calibration run; during the run the hashed file list changed (orchestration oracle_family*.py excluded) and action_values got a threads argument, so the hash written at the end differs. Solver logic unchanged: 7 points re-solved with the final code (6a7e67a71486a96b) are bit-identical (final_code_reverification.json).
- Pełna diagnostyka (po zamrożeniu rejestru 2026-11-04T14:17:23Z): `[2025-03-22T10:48:00Z, 2026-11-03T00:00:00Z)`, D = 590.5500 doby, 850392 minut, terminal 2026-11-03T00:00:00Z; dane `market-2_parser2.0_cls2.1` (hash 615f4b7bd27e989d), kod 6a7e67a71486a96b.
- Okres 2026-08-01–11-03 był wcześniej użyty jako test końcowy populacji Oracle V1 i pokazany opisowo w etapach 3–4; tu nie wpływa na siatkę (kalibracja kończy się 2026-08-01).

## 2. Kalibracja: szkielet i adaptacyjne zagęszczanie

Powód zatrzymania: **pair budget reached**; unikalnych par (K, h_eff): 24 (limit 24); kontrola f=0 osobno. Czas kalibracji 101.4 min.

| punkt (aliasy) | f/dobę | K | h_min (efekt.) | status | N | N/dobę | N/K | hold p10/med/p90 [min] | przy h_min | mnożnik E/E0 | zwrot | log(E/E0)* | prowizje | funding | ekspozycja | MDD | replay |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f0_h0 | 0 | 0 | 0 (1) | TRIVIAL_FLAT | 0 | 0.00 | — | —/—/— | — | 1× | +0.0% | 0.000 | 0 | 0 | 0% | 0.0% | OK |
| f0.25_h0 | 0.25 | 124 | 0 (1) | EXACT | 124 | 0.25 | 1.00 | 618/3714/12234 | 0% | 2.52e+04× | +2.52e+06% | 10.137 | 3,122,939 | 221,100 | 98% | -4.3% | OK |
| f0.5_h0 | 0.5 | 248 | 0 (1) | EXACT | 248 | 0.50 | 1.00 | 254/1816/6040 | 0% | 1.84e+06× | +1.84e+08% | 14.428 | 3.190e+08 | 3,566,844 | 98% | -2.9% | OK |
| f1_h0 | 1 | 496 | 0 (1) | EXACT | 496 | 1.00 | 1.00 | 122/812/3688 | 0% | 6.54e+08× | +6.54e+10% | 20.298 | 1.451e+11 | -5.800e+09 | 100% | -2.1% | OK |
| f1_h30 | 1 | 496 | 30 (30) | EXACT | 496 | 1.00 | 1.00 | 138/818/3652 | 0% | 6.46e+08× | +6.46e+10% | 20.286 | 1.432e+11 | -5.727e+09 | 100% | -2.5% | OK |
| f2_h0 | 2 | 993 | 0 (1) | EXACT | 993 | 2.00 | 1.00 | 58/394/1675 | 0% | 1.95e+12× | +1.95e+14% | 28.298 | 6.084e+14 | -1.631e+13 | 99% | -1.4% | OK |
| f2.37_h30 | 2.37 | 1176 | 30 (30) | EXACT | 1176 | 2.37 | 1.00 | 61/316/1437 | 2% | 1.79e+13× | +1.79e+15% | 30.514 | 5.920e+15 | -1.405e+14 | 99% | -2.2% | OK |
| f4_h0 | 4 | 1986 | 0 (1) | EXACT | 1986 | 4.00 | 1.00 | 32/184/874 | 0% | 9.70e+16× | +9.70e+18% | 39.114 | 4.455e+19 | -1.013e+18 | 100% | -1.0% | OK |
| f4_h120 | 4 | 1986 | 120 (120) | EXACT | 1986 | 4.00 | 1.00 | 126/233/693 | 13% | 5.55e+15× | +5.55e+17% | 36.252 | 3.090e+18 | -3.254e+16 | 98% | -3.0% | OK |
| f5.64_h30 | 5.64 | 2800 | 30 (30) | EXACT | 2800 | 5.64 | 1.00 | 42/141/586 | 4% | 2.97e+19× | +2.97e+21% | 44.838 | 1.781e+22 | -1.785e+20 | 99% | -2.2% | OK |
| f6.01_h120 | 6.01 | 2984 | 120 (120) | EXACT | 2984 | 6.01 | 1.00 | 123/178/381 | 21% | 7.33e+17× | +7.33e+19% | 41.136 | 5.443e+20 | -3.146e+18 | 96% | -3.0% | OK |
| f8_h0 | 8 | 3972 | 0 (1) | EXACT | 3972 | 8.00 | 1.00 | 16/95/422 | 0% | 1.35e+23× | +1.35e+25% | 53.261 | 9.666e+25 | -4.215e+23 | 100% | -0.8% | OK |
| f13.4_h30 | 13.4 | 6653 | 30 (30) | EXACT | 6653 | 13.40 | 1.00 | 32/67/216 | 12% | 1.04e+27× | +1.04e+29% | 62.214 | 1.112e+30 | -2.894e+27 | 98% | -2.2% | OK |
| f16_h0 | 16 | 7944 | 0 (1) | EXACT | 7944 | 16.00 | 1.00 | 9.0/47/211 | 1% | 7.14e+30× | +7.14e+32% | 71.044 | 7.180e+33 | -1.899e+31 | 100% | -0.6% | OK |
| f32_h0 | 32 | 15889 | 0 (1) | EXACT | 15889 | 32.00 | 1.00 | 5.0/25/105 | 3% | 9.20e+39× | +9.20e+41% | 92.020 | 1.506e+43 | -4.463e+39 | 100% | -0.6% | OK |
| f64_h0 | 64 | 31779 | 0 (1) | BOUNDS_ONLY | 31747 | 63.94 | 1.00 | 12/17/35 | 0% | 1.52e+42× | +1.52e+44% | 97.126 | 5.770e+45 | 4.742e+41 | 96% | -1.7% | OK |
| f97.4_h0 | 97.4 | 48363 | 0 (1) | BOUNDS_ONLY | 47284 | 95.23 | 0.98 | 6.0/11/27 | 0% | 3.92e+48× | +3.92e+50% | 111.889 | 1.883e+52 | 5.389e+47 | 97% | -1.8% | OK |
| funl_h0 | unlimited | — | 0 (1) | EXACT | 73595 | 148.21 | — | 2.0/6.0/22 | 20% | 4.03e+55× | +4.03e+57% | 128.035 | 2.388e+59 | -3.954e+54 | 100% | -0.5% | OK |
| funl_h5 | unlimited | — | 5 (5) | EXACT | 51422 | 103.56 | — | 5.0/9.0/26 | 27% | 1.01e+50× | +1.01e+52% | 115.141 | 5.090e+53 | 9.537e+48 | 98% | -1.8% | OK |
| funl_h12 | unlimited | — | 12 (12) | EXACT | 31747 | 63.94 | — | 12/17/35 | 27% | 1.52e+42× | +1.52e+44% | 97.126 | 5.770e+45 | 4.742e+41 | 96% | -1.7% | OK |
| funl_h30 | unlimited | — | 30 (30) | EXACT | 15816 | 31.85 | — | 30/38/61 | 34% | 1.97e+32× | +1.97e+34% | 74.358 | 4.885e+35 | 3.051e+32 | 95% | -2.2% | OK |
| funl_h60 | unlimited | — | 60 (60) | EXACT | 8592 | 17.30 | — | 60/72/108 | 38% | 1.43e+25× | +1.43e+27% | 57.924 | 2.493e+28 | -1.066e+25 | 95% | -2.0% | OK |
| funl_h120 | unlimited | — | 120 (120) | EXACT | 4491 | 9.04 | — | 120/138/203 | 42% | 1.20e+19× | +1.20e+21% | 43.934 | 1.399e+22 | -1.764e+19 | 95% | -3.0% | OK |
| funl_h240 | unlimited | — | 240 (240) | EXACT | 2295 | 4.62 | — | 241/274/394 | 43% | 1.21e+14× | +1.21e+16% | 32.430 | 9.261e+16 | -5.226e+14 | 95% | -3.5% | OK |
| funl_h480 | unlimited | — | 480 (480) | EXACT | 1167 | 2.35 | — | 482/548/731 | 42% | 2.69e+10× | +2.69e+12% | 24.015 | 1.332e+13 | -1.833e+11 | 95% | -4.0% | OK |


Historia punktów (kolejność obliczeń):

| punkt | pochodzenie | wynik |
|---|---|---|
| f0.25_h0 | skeleton | EXACT |
| f1_h0 | skeleton | EXACT |
| f4_h0 | skeleton | EXACT |
| f16_h0 | skeleton | EXACT |
| f64_h0 | skeleton | BOUNDS_ONLY |
| funl_h0 | skeleton | EXACT |
| funl_h0 | skeleton | alias of funl_h0 |
| funl_h5 | skeleton | EXACT |
| funl_h30 | skeleton | EXACT |
| funl_h120 | skeleton | EXACT |
| funl_h480 | skeleton | EXACT |
| f1_h30 | skeleton | EXACT |
| f4_h120 | skeleton | EXACT |
| f5.64_h30 | adaptive round 1 (f: f1_h30 | funl_h30, score 4.99) | EXACT |
| f0.5_h0 | adaptive round 1 (f: f0.25_h0 | f1_h0, score 2.19) | EXACT |
| f2_h0 | adaptive round 1 (f: f1_h0 | f4_h0, score 2.14) | EXACT |
| funl_h12 | adaptive round 1 (h: funl_h5 | funl_h30, score 2.08) | EXACT |
| f8_h0 | adaptive round 1 (f: f4_h0 | f16_h0, score 2.00) | EXACT |
| f32_h0 | adaptive round 1 (f: f16_h0 | f64_h0, score 2.00) | EXACT |
| funl_h240 | adaptive round 1 (h: funl_h120 | funl_h480, score 1.99) | EXACT |
| funl_h60 | adaptive round 1 (h: funl_h30 | funl_h120, score 1.86) | EXACT |
| f97.4_h0 | adaptive round 1 (f: f64_h0 | funl_h0, score 1.50) | BOUNDS_ONLY |
| f6.01_h120 | adaptive round 1 (f: f4_h120 | funl_h120, score 1.18) | EXACT |
| f2.37_h30 | adaptive round 2 (f: f1_h30 | f5.64_h30, score 2.54) | EXACT |
| f13.4_h30 | adaptive round 2 (f: f5.64_h30 | funl_h30, score 2.50) | EXACT |
| funl_h339 | adaptive round 2 (h: funl_h240 | funl_h480, score 1.48) | not computed: pair budget reached |
| funl_h170 | adaptive round 2 (h: funl_h120 | funl_h240, score 1.45) | not computed: pair budget reached |
| funl_h85 | adaptive round 2 (h: funl_h60 | funl_h120, score 1.38) | not computed: pair budget reached |
| funl_h42 | adaptive round 2 (h: funl_h30 | funl_h60, score 1.27) | not computed: pair budget reached |
| f0.354_h0 | adaptive round 2 (f: f0.25_h0 | f0.5_h0, score 1.19) | not computed: pair budget reached |
| funl_h19 | adaptive round 2 (h: funl_h12 | funl_h30, score 1.19) | not computed: pair budget reached |
| f45.3_h0 | adaptive round 2 (f: f32_h0 | f64_h0, score 1.18) | not computed: pair budget reached |
| f0.707_h0 | adaptive round 2 (f: f0.5_h0 | f1_h0, score 1.16) | not computed: pair budget reached |
| f1.41_h0 | adaptive round 2 (f: f1_h0 | f2_h0, score 1.13) | not computed: pair budget reached |
| f2.83_h0 | adaptive round 2 (f: f2_h0 | f4_h0, score 1.11) | not computed: pair budget reached |
| f5.66_h0 | adaptive round 2 (f: f4_h0 | f8_h0, score 1.06) | not computed: pair budget reached |
| f11.3_h0 | adaptive round 2 (f: f8_h0 | f16_h0, score 1.02) | not computed: pair budget reached |
| f22.6_h0 | adaptive round 2 (f: f16_h0 | f32_h0, score 1.00) | not computed: pair budget reached |


Runda 1: przyjęte ['f5.64_h30', 'f0.5_h0', 'f2_h0', 'funl_h12', 'f8_h0', 'f32_h0', 'funl_h240', 'funl_h60', 'f97.4_h0', 'f6.01_h120']

| oś | a | b | wynik różnicy | rozbieżność pozycji | propozycja | powód |
|---|---|---|---|---|---|---|
| f | f0.25_h0 | f1_h0 | 2.19 | 0.219 | f0.5_h0 | transition |
| f | f1_h0 | f4_h0 | 2.14 | 0.232 | f2_h0 | transition |
| f | f4_h0 | f16_h0 | 2.00 | 0.247 | f8_h0 | transition |
| f | f16_h0 | f64_h0 | 2.00 | 0.316 | f32_h0 | transition |
| f | f64_h0 | funl_h0 | 1.50 | 0.159 | f97.4_h0 | transition |
| f | f1_h30 | funl_h30 | 4.99 | 0.468 | f5.64_h30 | transition |
| f | f4_h120 | funl_h120 | 1.18 | 0.230 | f6.01_h120 | transition |
| h | f1_h0 | f1_h30 | 0.01 | 0.001 | — | no new behaviour (score < 1) |
| h | f4_h0 | f4_h120 | 0.60 | 0.119 | — | no new behaviour (score < 1) |
| h | funl_h0 | funl_h5 | 0.58 | 0.065 | — | no new behaviour (score < 1) |
| h | funl_h5 | funl_h30 | 2.08 | 0.266 | funl_h12 | transition |
| h | funl_h30 | funl_h120 | 1.86 | 0.339 | funl_h60 | transition |
| h | funl_h120 | funl_h480 | 1.99 | 0.368 | funl_h240 | transition |

Runda 2: przyjęte ['f2.37_h30', 'f13.4_h30', 'funl_h339', 'funl_h170', 'funl_h85', 'funl_h42', 'f0.354_h0', 'funl_h19', 'f45.3_h0', 'f0.707_h0', 'f1.41_h0', 'f2.83_h0', 'f5.66_h0', 'f11.3_h0', 'f22.6_h0']

| oś | a | b | wynik różnicy | rozbieżność pozycji | propozycja | powód |
|---|---|---|---|---|---|---|
| f | f0.25_h0 | f0.5_h0 | 1.19 | 0.143 | f0.354_h0 | transition |
| f | f0.5_h0 | f1_h0 | 1.16 | 0.103 | f0.707_h0 | transition |
| f | f1_h0 | f2_h0 | 1.13 | 0.125 | f1.41_h0 | transition |
| f | f2_h0 | f4_h0 | 1.11 | 0.134 | f2.83_h0 | transition |
| f | f4_h0 | f8_h0 | 1.06 | 0.136 | f5.66_h0 | transition |
| f | f8_h0 | f16_h0 | 1.02 | 0.136 | f11.3_h0 | transition |
| f | f16_h0 | f32_h0 | 1.00 | 0.138 | f22.6_h0 | transition |
| f | f32_h0 | f64_h0 | 1.18 | 0.236 | f45.3_h0 | transition |
| f | f64_h0 | f97.4_h0 | 0.70 | 0.140 | — | no new behaviour (score < 1) |
| f | f97.4_h0 | funl_h0 | 0.87 | 0.082 | — | no new behaviour (score < 1) |
| f | f1_h30 | f5.64_h30 | 2.54 | 0.293 | f2.37_h30 | transition |
| f | f5.64_h30 | funl_h30 | 2.50 | 0.356 | f13.4_h30 | transition |
| f | f4_h120 | f6.01_h120 | 0.66 | 0.131 | — | no new behaviour (score < 1) |
| f | f6.01_h120 | funl_h120 | 0.70 | 0.141 | — | no new behaviour (score < 1) |
| h | f1_h0 | f1_h30 | 0.01 | 0.001 | — | no new behaviour (score < 1) |
| h | f4_h0 | f4_h120 | 0.60 | 0.119 | — | no new behaviour (score < 1) |
| h | funl_h0 | funl_h5 | 0.58 | 0.065 | — | no new behaviour (score < 1) |
| h | funl_h5 | funl_h12 | 0.92 | 0.150 | — | no new behaviour (score < 1) |
| h | funl_h12 | funl_h30 | 1.19 | 0.237 | funl_h19 | transition |
| h | funl_h30 | funl_h60 | 1.27 | 0.254 | funl_h42 | transition |
| h | funl_h60 | funl_h120 | 1.38 | 0.275 | funl_h85 | transition |
| h | funl_h120 | funl_h240 | 1.45 | 0.291 | funl_h170 | transition |
| h | funl_h240 | funl_h480 | 1.48 | 0.296 | funl_h339 | transition |

## 3. Pełna diagnostyka zamrożonego rejestru

| punkt (aliasy) | f/dobę | K | h_min (efekt.) | status | N | N/dobę | N/K | hold p10/med/p90 [min] | przy h_min | mnożnik E/E0 | zwrot | log(E/E0)* | prowizje | funding | ekspozycja | MDD | replay |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f0_h0 | 0 | 0 | 0 (1) | TRIVIAL_FLAT | 0 | 0.00 | — | —/—/— | — | 1× | +0.0% | 0.000 | 0 | 0 | 0% | 0.0% | OK |
| f0.25_h0 | 0.25 | 147 | 0 (1) | EXACT | 147 | 0.25 | 1.00 | 655/3974/12227 | 0% | 1.17e+05× | +1.17e+07% | 11.673 | 1.426e+07 | 3,496,493 | 97% | -4.1% | OK |
| f0.5_h0 | 0.5 | 295 | 0 (1) | EXACT | 295 | 0.50 | 1.00 | 249/1757/6412 | 0% | 1.71e+07× | +1.71e+09% | 16.653 | 2.875e+09 | -2.444e+08 | 99% | -2.8% | OK |
| f1_h0 | 1 | 590 | 0 (1) | EXACT | 590 | 1.00 | 1.00 | 123/836/3533 | 0% | 1.51e+10× | +1.51e+12% | 23.440 | 3.686e+12 | -1.895e+11 | 99% | -2.0% | OK |
| f1_h30 | 1 | 590 | 30 (30) | EXACT | 590 | 1.00 | 1.00 | 135/836/3533 | 0% | 1.49e+10× | +1.49e+12% | 23.424 | 3.629e+12 | -1.858e+11 | 99% | -2.2% | OK |
| f2_h0 | 2 | 1181 | 0 (1) | EXACT | 1181 | 2.00 | 1.00 | 56/388/1682 | 0% | 1.51e+14× | +1.51e+16% | 32.650 | 4.887e+16 | -1.627e+15 | 100% | -1.4% | OK |
| f2.37_h30 | 2.37 | 1399 | 30 (30) | EXACT | 1399 | 2.37 | 1.00 | 63/328/1421 | 2% | 1.93e+15× | +1.93e+17% | 35.195 | 7.102e+17 | -2.106e+16 | 99% | -2.2% | OK |
| f4_h0 | 4 | 2362 | 0 (1) | EXACT | 2362 | 4.00 | 1.00 | 32/189/858 | 0% | 3.92e+19× | +3.92e+21% | 45.114 | 1.801e+22 | -2.010e+20 | 100% | -1.0% | OK |
| f4_h120 | 4 | 2362 | 120 (120) | EXACT | 2362 | 4.00 | 1.00 | 127/233/684 | 13% | 1.39e+18× | +1.39e+20% | 41.776 | 7.438e+20 | -1.280e+17 | 97% | -3.0% | OK |
| f5.64_h30 | 5.64 | 3330 | 30 (30) | EXACT | 3330 | 5.64 | 1.00 | 42/143/576 | 4% | 2.79e+22× | +2.79e+24% | 51.683 | 1.601e+25 | -1.250e+22 | 99% | -2.2% | OK |
| f6.01_h120 | 6.01 | 3549 | 120 (120) | EXACT | 3549 | 6.01 | 1.00 | 123/178/378 | 21% | 3.68e+20× | +3.68e+22% | 47.356 | 2.863e+23 | -3.459e+20 | 96% | -3.0% | OK |
| f8_h0 | 8 | 4724 | 0 (1) | EXACT | 4724 | 8.00 | 1.00 | 16/95/421 | 0% | 4.56e+26× | +4.56e+28% | 61.384 | 3.264e+29 | 5.287e+26 | 100% | -0.8% | OK |
| f13.4_h30 | 13.4 | 7913 | 30 (30) | EXACT | 7913 | 13.40 | 1.00 | 32/67/216 | 12% | 1.24e+31× | +1.24e+33% | 71.593 | 1.366e+34 | 9.635e+30 | 98% | -2.2% | OK |
| f16_h0 | 16 | 9448 | 0 (1) | EXACT | 9448 | 16.00 | 1.00 | 9.0/47/211 | 1% | 3.31e+35× | +3.31e+37% | 81.787 | 3.658e+38 | 2.012e+35 | 100% | -0.6% | OK |
| f32_h0 | 32 | 18897 | 0 (1) | EXACT | 18897 | 32.00 | 1.00 | 5.0/25/105 | 3% | 8.66e+45× | +8.66e+47% | 105.775 | 1.509e+49 | -5.100e+45 | 100% | -0.6% | OK |
| f64_h0 | 64 | 37795 | 0 (1) | BOUNDS_ONLY | 37058 | 62.75 | 0.98 | 12/17/36 | 0% | 1.39e+48× | +1.39e+50% | 110.853 | 5.099e+51 | 2.973e+47 | 96% | -1.7% | OK |
| f97.4_h0 | 97.4 | 57519 | 0 (1) | BOUNDS_ONLY | 54896 | 92.96 | 0.95 | 6.0/11/28 | 0% | 2.50e+55× | +2.50e+57% | 127.558 | 1.136e+59 | 1.890e+55 | 97% | -1.8% | OK |
| funl_h0 | unlimited | — | 0 (1) | EXACT | 84381 | 142.89 | — | 2.0/6.0/22 | 19% | 1.34e+63× | +1.34e+65% | 145.355 | 7.792e+66 | 5.963e+61 | 100% | -0.5% | OK |
| funl_h5 | unlimited | — | 5 (5) | EXACT | 59619 | 100.96 | — | 5.0/10/27 | 27% | 9.18e+56× | +9.18e+58% | 131.162 | 4.384e+60 | 5.295e+56 | 98% | -1.8% | OK |
| funl_h12 | unlimited | — | 12 (12) | EXACT | 37058 | 62.75 | — | 12/17/36 | 26% | 1.39e+48× | +1.39e+50% | 110.853 | 5.099e+51 | 2.973e+47 | 96% | -1.7% | OK |
| funl_h30 | unlimited | — | 30 (30) | EXACT | 18600 | 31.50 | — | 30/38/62 | 34% | 9.94e+36× | +9.94e+38% | 85.190 | 2.419e+40 | 1.289e+37 | 95% | -2.2% | OK |
| funl_h60 | unlimited | — | 60 (60) | EXACT | 10161 | 17.21 | — | 60/72/109 | 37% | 7.36e+28× | +7.36e+30% | 66.468 | 1.237e+32 | 7.000e+28 | 95% | -2.0% | OK |
| funl_h120 | unlimited | — | 120 (120) | EXACT | 5321 | 9.01 | — | 120/138/204 | 41% | 8.26e+21× | +8.26e+23% | 50.466 | 9.554e+24 | 1.059e+22 | 95% | -3.0% | OK |
| funl_h240 | unlimited | — | 240 (240) | EXACT | 2725 | 4.61 | — | 241/274/394 | 43% | 1.73e+16× | +1.73e+18% | 37.388 | 1.366e+19 | -1.639e+16 | 95% | -3.5% | OK |
| funl_h480 | unlimited | — | 480 (480) | EXACT | 1391 | 2.36 | — | 483/545/731 | 43% | 1.13e+12× | +1.13e+14% | 27.755 | 6.158e+14 | -2.389e+12 | 95% | -4.0% | OK |


**Punkty poza budżetem warstw (BOUNDS_ONLY)** — optimum nie jest policzone dokładnie; podane są granice. Tabela główna pokazuje dla nich ścieżkę dolnej granicy (wykonalną, po replayu).

| okres | punkt | K | dolna granica log | źródło | górna granica log | źródło | luka log |
|---|---|---|---|---|---|---|---|
| full | f64_h0 | 37795 | 110.853 | unlimited optimum at h_eff=12 (N=37058 <= K) | 145.355 | unlimited optimum at h_eff=1 (N=84381 > K) | 34.501 |
| full | f97.4_h0 | 57519 | 127.558 | unlimited optimum at h_eff=6 (N=54896 <= K) | 145.355 | unlimited optimum at h_eff=1 (N=84381 > K) | 17.796 |
| calibration | f64_h0 | 31779 | 97.126 | unlimited optimum at h_eff=12 (N=31747 <= K) | 128.035 | unlimited optimum at h_eff=1 (N=73595 > K) | 30.909 |
| calibration | f97.4_h0 | 48363 | 111.889 | unlimited optimum at h_eff=6 (N=47284 <= K) | 128.035 | unlimited optimum at h_eff=1 (N=73595 > K) | 16.146 |

## 4. Wpływ i nakładanie się ograniczeń

| para | N/K | niewykorzystany budżet | udział holdów przy h_min | nasycenie (K ≥ N_unl) | N_unl przy tym h |
|---|---|---|---|---|---|
| f0.25_h0 | 1.00 | 0 | 0% | nie | 84381 |
| f0.5_h0 | 1.00 | 0 | 0% | nie | 84381 |
| f1_h0 | 1.00 | 0 | 0% | nie | 84381 |
| f1_h30 | 1.00 | 0 | 0% | nie | 18600 |
| f2_h0 | 1.00 | 0 | 0% | nie | 84381 |
| f2.37_h30 | 1.00 | 0 | 2% | nie | 18600 |
| f4_h0 | 1.00 | 0 | 0% | nie | 84381 |
| f4_h120 | 1.00 | 0 | 13% | nie | 5321 |
| f5.64_h30 | 1.00 | 0 | 4% | nie | 18600 |
| f6.01_h120 | 1.00 | 0 | 21% | nie | 5321 |
| f8_h0 | 1.00 | 0 | 0% | nie | 84381 |
| f13.4_h30 | 1.00 | 0 | 12% | nie | 18600 |
| f16_h0 | 1.00 | 0 | 1% | nie | 84381 |
| f32_h0 | 1.00 | 0 | 3% | nie | 84381 |
| f64_h0 | 0.98 | 737 | 0% | nie | 84381 |
| f97.4_h0 | 0.95 | 2623 | 0% | nie | 84381 |
| funl_h0 | — | — | 19% | tak | 84381 |
| funl_h5 | — | — | 27% | tak | 59619 |
| funl_h12 | — | — | 26% | tak | 37058 |
| funl_h30 | — | — | 34% | tak | 18600 |
| funl_h60 | — | — | 37% | tak | 10161 |
| funl_h120 | — | — | 41% | tak | 5321 |
| funl_h240 | — | — | 43% | tak | 2725 |
| funl_h480 | — | — | 43% | tak | 1391 |


**Równoważne ścieżki optimum** (identyczne transakcje mimo innych parametrów): calibration: {f64_h0 (ścieżka dolnej granicy BOUNDS_ONLY), funl_h12}; full: {f64_h0 (ścieżka dolnej granicy BOUNDS_ONLY), funl_h12}. Aliasy parametryczne (ta sama para K, h_eff) są wymienione w nawiasach w tabelach. Identyczna referencja nie dowodzi identycznych Q ani zbiorów near-optimal.

## 5. Wartości akcji i epsilon (audyt próbkowany)

> **Historyczna jednostka epsilon** (`terminal_equity_fraction_v1`: E ≥ (1−ε)·E*). Bieżąca definicja `relative_log_growth_v2` (G_min = (1−ε)·G*) i przeliczone maski/świadkowie: [oracle_epsilon_log_growth_correction.md](oracle_epsilon_log_growth_correction.md). Wartości ε w tej sekcji nie są wartościami ε v2.

Audytowane wiersze (stan × akcja): 153, legalne 141; stany na referencji i poza nią (FLAT/LONG/SHORT, różne wejścia i pozostałe budżety). Każda legalna akcja została przeprowadzona pełnym replayem (prefiks + akcja + optymalna kontynuacja): maks. |replay/Q − 1| = 1.06e-13.

Nielegalne akcje (maska + powód): min_hold ×12.

| konfiguracja | na referencji | strona stanu | wiersze |
|---|---|---|---|
| f0.25_h0 | False | 0 | 18 |
| f0.25_h0 | True | -1 | 6 |
| f0.25_h0 | True | 1 | 12 |
| f1_h30 | False | 0 | 15 |
| f1_h30 | False | 1 | 3 |
| f1_h30 | True | -1 | 3 |
| f1_h30 | True | 1 | 15 |
| funl_h0 | False | -1 | 3 |
| funl_h0 | False | 0 | 9 |
| funl_h0 | False | 1 | 6 |
| funl_h0 | True | -1 | 9 |
| funl_h0 | True | 1 | 9 |
| funl_h120 | False | 1 | 3 |
| funl_h120 | True | -1 | 12 |
| funl_h120 | True | 1 | 6 |
| funl_h480 | False | 0 | 6 |
| funl_h480 | True | -1 | 9 |
| funl_h480 | True | 0 | 6 |
| funl_h480 | True | 1 | 3 |

Stany poza referencją: odstępstwo `off_reference_shift_minutes` przed punktem audytu, optymalna kontynuacja, a potem najpóźniejsza decyzja ≤ punktu audytu, w której pozycja lub wejście różni się od referencji (sama inna gotówka po powrocie na ścieżkę daje w trybie unlimited te same Δlog). Rodzaje: position/entry differs from the reference ×21.

Δlog liczone względem akcji czekaj/utrzymuj w tym samym stanie; Δlog = 0 przy innej akcji oznacza dokładny remis (przy ε = 0 obie są dopuszczalne).


Przykłady (pierwszy stan poza referencją każdej konfiguracji):

| konf. | stan | czas decyzji | pozycja | wejście | budżet | akcja | legalna/powód | Q [USDC] | Δlog vs czekaj/utrzymuj | efekt |
|---|---|---|---|---|---|---|---|---|---|---|
| funl_h0 | off0 | 2025-05-20T02:09:00Z | 1 | 84440 | ∞ | hold | tak | 1.336e+67 | +0.0000 | +0.00% |
| funl_h0 | off0 | 2025-05-20T02:09:00Z | 1 | 84440 | ∞ | close | tak | 1.336e+67 | +0.0004 | +0.04% |
| funl_h0 | off0 | 2025-05-20T02:09:00Z | 1 | 84440 | ∞ | reverse | tak | 1.337e+67 | +0.0009 | +0.09% |
| funl_h120 | off3 | 2026-05-09T12:53:00Z | 1 | 594673 | ∞ | hold | tak | 8.255e+25 | +0.0000 | +0.00% |
| funl_h120 | off3 | 2026-05-09T12:53:00Z | 1 | 594673 | ∞ | close | tak | 8.256e+25 | +0.0000 | +0.00% |
| funl_h120 | off3 | 2026-05-09T12:53:00Z | 1 | 594673 | ∞ | reverse | tak | 8.256e+25 | +0.0001 | +0.01% |
| funl_h480 | off0 | 2025-05-20T02:25:00Z | 0 | -1 | ∞ | wait | tak | 1.128e+16 | +0.0000 | +0.00% |
| funl_h480 | off0 | 2025-05-20T02:25:00Z | 0 | -1 | ∞ | open_long | tak | 1.086e+16 | -0.0383 | -3.76% |
| funl_h480 | off0 | 2025-05-20T02:25:00Z | 0 | -1 | ∞ | open_short | tak | 1.130e+16 | +0.0011 | +0.11% |
| f0.25_h0 | off0 | 2025-05-20T12:07:00Z | 0 | -1 | 131 | wait | tak | 1.151e+09 | +0.0000 | +0.00% |
| f0.25_h0 | off0 | 2025-05-20T12:07:00Z | 0 | -1 | 131 | open_long | tak | 1.141e+09 | -0.0085 | -0.85% |
| f0.25_h0 | off0 | 2025-05-20T12:07:00Z | 0 | -1 | 131 | open_short | tak | 1.111e+09 | -0.0351 | -3.45% |
| f1_h30 | off0 | 2025-05-20T02:25:00Z | 0 | -1 | 524 | wait | tak | 1.484e+14 | +0.0000 | +0.00% |
| f1_h30 | off0 | 2025-05-20T02:25:00Z | 0 | -1 | 524 | open_long | tak | 1.446e+14 | -0.0264 | -2.61% |
| f1_h30 | off0 | 2025-05-20T02:25:00Z | 0 | -1 | 524 | open_short | tak | 1.486e+14 | +0.0011 | +0.11% |

**Świadkowie epsilon** (reguła W1/W2 z configu; E_min stałe dla całej ścieżki):

| konf. | ε | E* | E_min | dopuszczalne / audytowane alternatywy | świadek | decyzja | akcja | wynik replay | strata vs E* | luka log | próg dotrzymany | f/h_min OK |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| funl_h0 | 0 | 1.339e+67 | 1.339e+67 | 0/12 | none among audited reference alternatives | — | — | — | — | — | — | — |
| funl_h0 | 0.001 | 1.339e+67 | 1.337e+67 | 4/12 | W1 | 765350 | close | 1.337e+67 | 0.0899% | -9.00e-04 | tak | True |
| funl_h0 | 0.001 | 1.339e+67 | 1.337e+67 | 4/12 | W2: none | — | — | — | — | — | — | — |
| funl_h0 | 0.01 | 1.339e+67 | 1.325e+67 | 12/12 | W1 | 824878 | reverse | 1.336e+67 | 0.2234% | -2.24e-03 | tak | True |
| funl_h0 | 0.01 | 1.339e+67 | 1.325e+67 | 12/12 | W2: none | — | — | — | — | — | — | — |
| funl_h0 | 0.05 | 1.339e+67 | 1.272e+67 | 12/12 | W1 | 824878 | reverse | 1.336e+67 | 0.2234% | -2.24e-03 | tak | True |
| funl_h0 | 0.05 | 1.339e+67 | 1.272e+67 | 12/12 | W2: none | — | — | — | — | — | — | — |
| funl_h120 | 0 | 8.262e+25 | 8.262e+25 | 0/4 | none among audited reference alternatives | — | — | — | — | — | — | — |
| funl_h120 | 0.001 | 8.262e+25 | 8.254e+25 | 0/4 | none among audited reference alternatives | — | — | — | — | — | — | — |
| funl_h120 | 0.01 | 8.262e+25 | 8.179e+25 | 3/4 | W1 | 85038 | close | 8.205e+25 | 0.6912% | -6.94e-03 | tak | True |
| funl_h120 | 0.01 | 8.262e+25 | 8.179e+25 | 3/4 | W2 | 765350 | close | 8.194e+25 | 0.8285% | -8.32e-03 | tak | True |
| funl_h120 | 0.05 | 8.262e+25 | 7.849e+25 | 4/4 | W1 | 85038 | reverse | 8.140e+25 | 1.4749% | -1.49e-02 | tak | True |
| funl_h120 | 0.05 | 8.262e+25 | 7.849e+25 | 4/4 | W2 | 765350 | reverse | 8.111e+25 | 1.8307% | -1.85e-02 | tak | True |
| funl_h480 | 0 | 1.132e+16 | 1.132e+16 | 0/8 | none among audited reference alternatives | — | — | — | — | — | — | — |
| funl_h480 | 0.001 | 1.132e+16 | 1.131e+16 | 0/8 | none among audited reference alternatives | — | — | — | — | — | — | — |
| funl_h480 | 0.01 | 1.132e+16 | 1.120e+16 | 5/8 | W1 | 255116 | reverse | 1.123e+16 | 0.7811% | -7.84e-03 | tak | True |
| funl_h480 | 0.01 | 1.132e+16 | 1.120e+16 | 5/8 | W2 | 824878 | open_short | 1.121e+16 | 0.9752% | -9.80e-03 | tak | True |
| funl_h480 | 0.05 | 1.132e+16 | 1.075e+16 | 8/8 | W1 | 425194 | open_short | 1.111e+16 | 1.8693% | -1.89e-02 | tak | True |
| funl_h480 | 0.05 | 1.132e+16 | 1.075e+16 | 8/8 | W2 | 824878 | open_long | 1.094e+16 | 3.3677% | -3.43e-02 | tak | True |
| f0.25_h0 | 0 | 1.174e+09 | 1.174e+09 | 0/12 | none among audited reference alternatives | — | — | — | — | — | — | — |
| f0.25_h0 | 0.001 | 1.174e+09 | 1.173e+09 | 0/12 | none among audited reference alternatives | — | — | — | — | — | — | — |
| f0.25_h0 | 0.01 | 1.174e+09 | 1.162e+09 | 0/12 | none among audited reference alternatives | — | — | — | — | — | — | — |
| f0.25_h0 | 0.05 | 1.174e+09 | 1.115e+09 | 8/12 | W1 | 595272 | reverse | 1.116e+09 | 4.8977% | -5.02e-02 | tak | True |
| f0.25_h0 | 0.05 | 1.174e+09 | 1.115e+09 | 8/12 | W2: none | — | — | — | — | — | — | — |
| f1_h30 | 0 | 1.489e+14 | 1.489e+14 | 0/12 | none among audited reference alternatives | — | — | — | — | — | — | — |
| f1_h30 | 0.001 | 1.489e+14 | 1.487e+14 | 0/12 | none among audited reference alternatives | — | — | — | — | — | — | — |
| f1_h30 | 0.01 | 1.489e+14 | 1.474e+14 | 3/12 | W1 | 765350 | close | 1.474e+14 | 0.9781% | -9.83e-03 | tak | True |
| f1_h30 | 0.01 | 1.489e+14 | 1.474e+14 | 3/12 | W2: none | — | — | — | — | — | — | — |
| f1_h30 | 0.05 | 1.489e+14 | 1.414e+14 | 12/12 | W1 | 255116 | reverse | 1.442e+14 | 3.1759% | -3.23e-02 | tak | True |
| f1_h30 | 0.05 | 1.489e+14 | 1.414e+14 | 12/12 | W2 | 824878 | reverse | 1.418e+14 | 4.7336% | -4.85e-02 | tak | True |

Lokalnie dopuszczalne, globalnie niedopuszczalne odstępstwa wykryte w audycie: 8 (strata ≤ ε względem najlepszej akcji w danym stanie, ale Q < E_min po wcześniejszym odstępstwie W1). Test jednostkowy pokazuje ten mechanizm na kontrolowanym przykładzie.

| konf. | ε | 1. odstępstwo | decyzja | akcja | strata lokalna | strata globalna |
|---|---|---|---|---|---|---|
| funl_h120 | 0.01 | close@85038 | 765350 | reverse | 0.3611% | 1.0498% |
| funl_h480 | 0.01 | reverse@255116 | 425194 | open_long | 0.2694% | 1.0484% |
| f0.25_h0 | 0.05 | reverse@595272 | 765350 | close | 3.4157% | 8.1460% |
| f0.25_h0 | 0.05 | reverse@595272 | 824878 | close | 3.0110% | 7.7612% |
| f1_h30 | 0.01 | close@765350 | 824878 | close | 0.8255% | 1.7955% |
| f1_h30 | 0.05 | reverse@255116 | 425194 | reverse | 2.5985% | 5.6919% |
| f1_h30 | 0.05 | reverse@255116 | 595272 | reverse | 2.5749% | 5.6691% |
| f1_h30 | 0.05 | reverse@255116 | 765350 | reverse | 1.8886% | 5.0045% |

## 6. Poprawność solvera

- Algorytm: warstwowy dokładny DP po liczbie otwarć (opis w kontrakcie §6), status `EXACT` w modelu float64; `BOUNDS_ONLY` dla punktów poza budżetem warstw; brak przycinania, kwantyzacji q i beam search.
- Solver vs replay (wspólna księgowość): 48/48 punktów spójnych w tolerancji 1e-9 (akcje identyczne, q dokładne lub różnice wyjaśnione granicą lota przy ogromnym kapitale).
- Różnice q (stan historyczny z audytu V1: pojedyncze loty/ulp przy kapitale > ~5e11 USDC, kolejność sumowania):

| okres | punkt | q≠ | wyjaśnione | equity przy 1. różnicy | rel. różnica końca |
|---|---|---|---|---|---|
| calibration | f1_h0 | 12 | 12 | 9.640e+11 | 4.4e-14 |
| calibration | f2_h0 | 151 | 151 | 1.172e+13 | 7.8e-16 |
| calibration | f2.37_h30 | 293 | 293 | 1.190e+13 | 3.8e-15 |
| calibration | f4_h0 | 893 | 893 | 2.222e+12 | 1.1e-14 |
| calibration | f4_h120 | 759 | 759 | 9.085e+12 | 4.2e-15 |
| calibration | f5.64_h30 | 1362 | 1362 | 1.183e+13 | 5.1e-15 |
| calibration | f6.01_h120 | 1157 | 1157 | 2.555e+12 | 6.7e-16 |
| calibration | f8_h0 | 2114 | 2114 | 1.994e+13 | 7.8e-15 |
| calibration | f13.4_h30 | 4032 | 4032 | 5.799e+12 | 2.9e-14 |
| calibration | f16_h0 | 5295 | 5295 | 1.027e+13 | 1.0e-15 |
| calibration | f32_h0 | 12124 | 12124 | 4.388e+11 | 2.8e-14 |
| calibration | f64_h0 | 24421 | 24421 | 1.061e+11 | 2.6e-14 |
| calibration | f97.4_h0 | 36768 | 36768 | 6.850e+11 | 2.1e-14 |
| calibration | funl_h0 | 58910 | 58910 | 5.306e+11 | 4.5e-14 |
| calibration | funl_h5 | 40189 | 40189 | 2.530e+12 | 6.4e-14 |
| calibration | funl_h12 | 24421 | 24421 | 1.061e+11 | 2.6e-14 |
| calibration | funl_h30 | 9834 | 9834 | 4.569e+12 | 1.6e-14 |
| calibration | funl_h60 | 4735 | 4735 | 4.409e+12 | 8.9e-15 |
| calibration | funl_h120 | 2050 | 2050 | 1.173e+13 | 5.1e-15 |
| calibration | funl_h240 | 725 | 725 | 2.908e+12 | 1.2e-14 |
| calibration | funl_h480 | 127 | 127 | 7.231e+12 | 1.0e-14 |
| full | f1_h0 | 6 | 6 | 9.649e+13 | 3.6e-15 |
| full | f1_h30 | 16 | 16 | 3.885e+13 | 4.2e-15 |
| full | f2_h0 | 333 | 333 | 3.233e+13 | 4.4e-16 |
| full | f2.37_h30 | 644 | 644 | 5.637e+10 | 1.6e-13 |
| full | f4_h0 | 1176 | 1176 | 1.589e+13 | 1.2e-14 |
| full | f4_h120 | 1158 | 1158 | 4.958e+12 | 2.7e-14 |
| full | f5.64_h30 | 1730 | 1730 | 1.571e+12 | 4.9e-15 |
| full | f6.01_h120 | 1726 | 1726 | 4.113e+12 | 1.4e-14 |
| full | f8_h0 | 2960 | 2960 | 1.441e+13 | 1.3e-14 |
| full | f13.4_h30 | 4961 | 4961 | 7.305e+12 | 6.2e-15 |
| full | f16_h0 | 6848 | 6848 | 7.029e+11 | 5.3e-15 |
| full | f32_h0 | 15138 | 15138 | 8.020e+11 | 5.9e-14 |
| full | f64_h0 | 29732 | 29732 | 1.061e+11 | 1.0e-14 |
| full | f97.4_h0 | 44380 | 44380 | 6.850e+11 | 3.8e-14 |
| full | funl_h0 | 69696 | 69696 | 5.306e+11 | 5.4e-14 |
| full | funl_h5 | 48386 | 48386 | 2.530e+12 | 9.9e-14 |
| full | funl_h12 | 29732 | 29732 | 1.061e+11 | 1.0e-14 |
| full | funl_h30 | 12618 | 12618 | 4.569e+12 | 1.4e-14 |
| full | funl_h60 | 6304 | 6304 | 4.409e+12 | 1.4e-14 |
| full | funl_h120 | 2880 | 2880 | 1.173e+13 | 9.8e-15 |
| full | funl_h240 | 1155 | 1155 | 2.908e+12 | 1.2e-14 |
| full | funl_h480 | 351 | 351 | 7.231e+12 | 1.3e-14 |
- Testy (`tests/test_oracle_family.py`): optimum = niezależny pełny przegląd dla K ∈ {0,1,2,3,∞} i h_min ∈ {0..3}; Q każdej akcji = przegląd po wymuszeniu akcji (stany na i poza referencją, FLAT/LONG/SHORT, różne budżety); monotoniczność w K i h_min; f=0 = FLAT; odwrócenie = jedno otwarcie; h_min w czasie przez luki i na końcu; ε: E* niezmienne, zbiory rosnące, remisy przy ε=0; suma lokalnych odstępstw łamie globalne ε i reguła globalna to wykrywa; wątki/segmenty/zrzut checkpointów/wznowienie identyczne; duże liczby.


## 7. Zasoby

Szczyt RAM = skumulowany szczyt zestawu roboczego procesu w chwili zapisu punktu (obejmuje dane rynku i wcześniejsze punkty tego samego procesu).

| okres | punkt | warstwy | wątki | stop | solver [s] | replay [s] | szczyt RAM procesu [MB] |
|---|---|---|---|---|---|---|---|
| calibration | f0_h0 | 0 | — | K=0 | 0.7 | 0.1 | 1750 |
| calibration | f0.25_h0 | 124 | 8 | budget | 11.8 | 0.1 | 2074 |
| calibration | f0.5_h0 | 248 | 8 | budget | 20.6 | 0.1 | 5123 |
| calibration | f1_h0 | 496 | 8 | budget | 41.4 | 0.1 | 2406 |
| calibration | f1_h30 | 496 | 8 | budget | 42.6 | 0.1 | 5123 |
| calibration | f2_h0 | 993 | 8 | budget | 81.6 | 0.2 | 5123 |
| calibration | f2.37_h30 | 1176 | 8 | budget | 102.5 | 0.2 | 6748 |
| calibration | f4_h0 | 1986 | 8 | budget | 168.4 | 0.2 | 3297 |
| calibration | f4_h120 | 1986 | 8 | budget | 167.9 | 0.3 | 5123 |
| calibration | f5.64_h30 | 2800 | 8 | budget | 235.5 | 0.3 | 5123 |
| calibration | f6.01_h120 | 2984 | 8 | budget | 260.2 | 0.4 | 6748 |
| calibration | f8_h0 | 3972 | 8 | budget | 324.8 | 0.4 | 5123 |
| calibration | f13.4_h30 | 6653 | 8 | budget | 563.9 | 0.8 | 6748 |
| calibration | f16_h0 | 7944 | 8 | budget | 2741.2 | 0.7 | 5123 |
| calibration | f32_h0 | 15889 | 8 | budget | 1279.7 | 1.8 | 6748 |
| calibration | f64_h0 | None | — | unlimited | 3.6 | 2.7 | 5123 |
| calibration | f97.4_h0 | None | — | unlimited | 0.0 | 4.5 | 6748 |
| calibration | funl_h0 | None | — | unlimited | 0.5 | 5.4 | 5123 |
| calibration | funl_h5 | None | — | unlimited | 0.4 | 4.0 | 5123 |
| calibration | funl_h12 | None | — | unlimited | 0.3 | 2.6 | 5123 |
| calibration | funl_h30 | None | — | unlimited | 0.6 | 1.5 | 5123 |
| calibration | funl_h60 | None | — | unlimited | 0.7 | 1.1 | 6748 |
| calibration | funl_h120 | None | — | unlimited | 0.5 | 0.5 | 5123 |
| calibration | funl_h240 | None | — | unlimited | 0.5 | 0.4 | 6748 |
| calibration | funl_h480 | None | — | unlimited | 0.5 | 0.2 | 5123 |
| full | f0_h0 | 0 | — | K=0 | 0.8 | 0.1 | 1741 |
| full | f0.25_h0 | 147 | 8 | budget | 15.8 | 0.1 | 2348 |
| full | f0.5_h0 | 295 | 8 | budget | 31.6 | 0.1 | 2434 |
| full | f1_h0 | 590 | 8 | budget | 60.7 | 0.1 | 2738 |
| full | f1_h30 | 590 | 8 | budget | 61.1 | 0.1 | 2741 |
| full | f2_h0 | 1181 | 8 | budget | 117.3 | 0.2 | 3230 |
| full | f2.37_h30 | 1399 | 8 | budget | 136.3 | 0.2 | 3380 |
| full | f4_h0 | 2362 | 8 | budget | 232.3 | 0.3 | 3937 |
| full | f4_h120 | 2362 | 8 | budget | 234.2 | 0.3 | 3938 |
| full | f5.64_h30 | 3330 | 8 | budget | 287.0 | 0.3 | 4377 |
| full | f6.01_h120 | 3549 | 8 | budget | 290.9 | 0.4 | 4476 |
| full | f8_h0 | 4724 | 8 | budget | 392.0 | 0.4 | 4915 |
| full | f13.4_h30 | 7913 | 8 | budget | 645.0 | 0.7 | 5891 |
| full | f16_h0 | 9448 | 8 | budget | 774.4 | 0.7 | 6313 |
| full | f32_h0 | 18897 | 8 | budget | 1554.4 | 1.3 | 8271 |
| full | f64_h0 | None | — | unlimited | 3.5 | 2.6 | 8271 |
| full | f97.4_h0 | None | — | unlimited | 0.0 | 3.6 | 8271 |
| full | funl_h0 | None | — | unlimited | 0.5 | 5.1 | 8271 |
| full | funl_h5 | None | — | unlimited | 0.4 | 3.9 | 8271 |
| full | funl_h12 | None | — | unlimited | 0.3 | 3.0 | 8271 |
| full | funl_h30 | None | — | unlimited | 0.4 | 1.9 | 8271 |
| full | funl_h60 | None | — | unlimited | 0.7 | 1.1 | 8271 |
| full | funl_h120 | None | — | unlimited | 0.3 | 0.6 | 8271 |
| full | funl_h240 | None | — | unlimited | 0.6 | 0.4 | 8271 |
| full | funl_h480 | None | — | unlimited | 0.6 | 0.2 | 8271 |

Rozmiar wyników na dysku (`data/results/oracle_v1/family`, poza gitem): 119 MB. Podczas kalibracji maszynę współdzieliły procesy użytkownika (CPU ~100%, nie zatrzymywane), co zawyża jej czasy; pełny zakres i audyt liczyły się przy częściowym obciążeniu (LoadPercentage 16–65% łącznie z przebiegiem); kalibracja i pełny zakres na 8 wątkach, audyt f1_h30 na 14, pozostałe audyty na 8. Wznowienie: ponowne uruchomienie tej samej komendy czyta gotowe punkty (`point_*.json`) i audyty (`audit_*.json`) z katalogu klucza danych+kodu.

Audyt Q/epsilon: f0.25_h0 4.3 min, f1_h30 14.3 min, funl_h0 3.7 min, funl_h120 0.2 min, funl_h480 0.2 min.


## 8. Wykresy

![01_optimum_vs_frequency.png](figures/oracle_family/01_optimum_vs_frequency.png)

![02_hold_distributions.png](figures/oracle_family/02_hold_distributions.png)

![03_constraint_activity_similarity.png](figures/oracle_family/03_constraint_activity_similarity.png)

![04_action_values_epsilon.png](figures/oracle_family/04_action_values_epsilon.png)

## 9. Ograniczenia i następne kroki

- Epsilon w konwencji pilota (względna strata końcowego kapitału wobec E* tej samej pary) — jednostka do potwierdzenia przez użytkownika.
- Audyt Q/epsilon jest próbkowany (skończona lista stanów), nie obejmuje całego drzewa stanów; przejścia zbioru dopuszczalnych alternatyw są obserwowane, nie kompletne.
- Punkty BOUNDS_ONLY wymagają większego budżetu obliczeń (koszt O(K·N log N)).
- Wybór docelowych (f, h_min, epsilon) oraz wykorzystanie wartości akcji przez Studenta to osobne, jeszcze nieuzgodnione zadania; w tym etapie nie wybrano żadnego zwycięzcy.

