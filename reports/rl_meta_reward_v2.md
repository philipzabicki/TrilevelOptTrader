# Meta-uczona nagroda dla PPO s00 — drugi pilot (rl_meta_reward_v2)

Gałąź `rl/hyperliquid-env`, worktree `TrilevelOptTrader-rl`. Config `configs/rl_meta_reward_v2.json`, kod `src/trilevel_v1/rl/meta_reward_v2.py` (ścieżka meta `meta_reward.py` bez zmian z pilota 1), launcher `scripts/run_rl_meta_reward_v2.ps1`, testy `tests/test_rl_meta_reward_v2.py`. Plan `data/rl/runs/meta_reward_v2/plan.json` zamrożono przed meta-uczeniem: podział, reguła klasyfikacji odcinków z listą i liczebnościami, budżet, parametry techniczne, reguła rozstrzygnięcia i bloki maj / czerwiec. Wyniki są w `data/rl/runs/meta_reward_v2/`, małe kopie w `reports/rl_meta_reward_v2/`. Artefakty pilota 1 (`1898923`, `data/rl/runs/meta_reward_v1`), `rl_s00_budget_v1` i runy v2 były tylko czytane. Holdout od 2026-08-01 nie był czytany.

**Rozstrzygnięcie: nie.** MIX nie pobija obu prostych nagród w żadnej z 4 par maj / czerwiec × seed (reguła wymagała 4 z 4). W lutym i kwietniu też 0 z 4. MIX jest gorszy od JAN w 7 z 8 par. Zamiast ograniczać obrót, agenci z nagrodą MIX handlują najwięcej ze wszystkich (do 237 tys. USD obrotu i 107 USD prowizji w miesiącu przy 100 USDC kapitału).

**JAN wygrywa w maju i czerwcu, ale tylko kierunkiem rynku.** JAN pobija obie proste nagrody w 4 z 4 nowych par. Każdy agent JAN otwiera jednak shorta w pierwszej minucie i trzyma go do końca bloku: wynik polityki równa się wynikowi trzymania pierwszej pozycji we wszystkich 8 parach (różnica ≤ 0,0005 dziennie). Maj i czerwiec były spadkowe (pasywny short +4,23 i +20,96 USDC), kwiecień wzrostowy, i tam JAN traci −12,01 USDC jak pasywny short.

**Decyzje po wejściu.** Tylko agenci ΔE robią po wejściu coś, co daje więcej niż trzymanie pierwszej pozycji: w 4 z 4 par maj / czerwiec, o 0,00015–0,0021 dziennie. To mało i nie wystarcza, żeby pobić pasywnego shorta.

**ΔE-inicjalizacja** była użyta: osobny etap przed pierwszą aktualizacją meta, R² walidacji 0,974, korelacja 0,987, 491 520 przejść z okresu wewnętrznego. Od rundy 0 PPO dostawało pełne wyjście sieci; w ścieżce aktualizacji nie było lossu odtwarzania ΔE (test statyczny, `reconstruction_loss_terms = 0` w każdej rundzie).

## 1. Ile w pilocie 1 dało samo trzymanie pozycji

Polityki z zamrożoną siecią pilota 1 po 98 iteracjach (6 M decyzji). Replay sparowany: dwa sloty silnika na ten sam segment. Slot polityki odtwarza zapisaną ocenę dokładnie (4 / 4). Slot pasywny gra polityką do pierwszego wypełnienia z płaskiej pozycji, z tym samym zleceniem i dźwignią, ale bez SL / TP. Potem nie składa zleceń, trzyma dźwignię i anuluje aktywne SL / TP. Ścieżki obu slotów są identyczne aż do wejścia (4 / 4). Funding, likwidacja i końcowa wycena mtm_v2 pozostały bez zmian. Ekspozycja = średnia po minutach z `pozycja × mark / equity`.

| blok | seed | wejście (min, strona, nominał, dźwignia) | PnL polityki | PnL trzymania | różnica | obrót polityki | obrót trzymania | ekspozycja polityki | ekspozycja trzymania |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| feb | 37 | 2, short, 125.9 USD, 5x | +38.47 | +18.86 | +19.61 | 301.3 | 125.9 | -2.055 | -0.963 |
| feb | 38 | 6, short, 50.5 USD, 5x | +15.28 | +7.71 | +7.57 | 100.2 | 50.5 | -0.782 | -0.416 |
| apr | 37 | 1, short, 100.9 USD, 1x | -12.01 | -12.01 | +0.00 | 101.0 | 101.0 | -1.187 | -1.187 |
| apr | 38 | 1, short, 100.9 USD, 1x | -12.01 | -12.01 | +0.00 | 101.0 | 101.0 | -1.187 | -1.187 |

W kwietniu polityka jest pasywną pozycją: short 1× w pierwszej minucie i nic więcej. W lutym agent po wejściu raz zwiększa shorta: z 126 do ok. 300 USD przy seedzie 37, z 50 do ok. 100 USD przy seedzie 38. Nadwyżka nad trzymaniem (+19,6 i +7,6 USDC) bierze się z większego shorta w spadającym rynku, a nie z wyjść czy odwróceń. Pilot 1 zarabiał więc na kierunku, nie na decyzjach po wejściu.

## 2. Meta-uczenie: JAN i MIX z kontrolą ΔE

Wspólne dla JAN i MIX:
- **trening wewnętrzny:** 2025-05-06 … 2025-10-01, 22 fragmenty (ostatni `btc_20250930_1d`);
- **seedy PPO:** 101 i 102, wspólna ΔE-inicjalizacja;
- **krok próbny:** α = 7,614 według reguły pilota 1, identyczne w obu warunkach, bo partia rundy 0 jest wspólna;
- **budżet:** 49 rund × 2 przebiegi, rachunki zewnętrzne po 4 h, 1024 na rundę;
- **pozostałe parametry:** sieć, optymalizator meta i estymator jak w pilocie 1.

Odcinki zewnętrzne:
- **JAN:** starty z minut stycznia 2026, jak w pilocie 1.
- **MIX:** odcinki 4 h od pełnych godzin UTC, X 2025 – I 2026. Na rundę 256 rachunków na miesiąc, w miesiącu po 85 / 85 / 86 na grupę wzrost / spadek / bok.

**Klasyfikacja** (zapisana przed startem):
- ruch `r = ln(mark(t0+4h)/mark(t0))`;
- próg τ = 1/3-kwantyl |r| na liście MIX = 0,246 %;
- wzrost: r ≥ τ; spadek: r ≤ −τ; bok: |r| < τ.

Lista ma 2940 odcinków (`reports/rl_meta_reward_v2/mix_windows.csv`). Liczebności w miesiącach (wzrost / spadek / bok):

| miesiąc | X 2025 | XI 2025 | XII 2025 | I 2026 | razem |
|---|---:|---:|---:|---:|---:|
| | 272 / 246 / 223 | 253 / 277 / 187 | 240 / 222 / 279 | 220 / 230 / 291 | 985 / 975 / 980 |

Kierunek ruchu służył wyłącznie do doboru odcinków MIX i do raportowania wyników po grupach.

**Przebieg** (wynik = średni log-wzrost rachunku 4 h aktora próbnego na własnej puli; seedy 101 / 102):

| | runda 0 | runda 10 | runda 24 | runda 48 |
|---|---:|---:|---:|---:|
| JAN wynik | −0,427 / −0,446 | −0,018 / −0,016 | −0,008 / −0,015 | −0,004 / +0,001 |
| JAN prowizje / rachunek (USD) | 33,9 / 34,9 | 1,66 / 1,30 | 0,94 / 0,77 | 0,53 / 0,44 |
| JAN korelacja nagrody z ΔE | 0,99 | 0,27 / 0,37 | 0,15 / 0,25 | 0,10 / 0,08 |
| MIX wynik | −0,437 / −0,441 | −0,011 / −0,015 | −0,010 / −0,007 | −0,008 / −0,004 |
| MIX prowizje / rachunek (USD) | 34,2 / 34,8 | 0,94 / 1,26 | 0,76 / 0,54 | 0,64 / 0,53 |
| MIX korelacja nagrody z ΔE | 0,99 | 0,35 / 0,37 | 0,22 / 0,20 | 0,11 / 0,11 |

Norma meta-gradientu spadła z 7,06 do 0,27 (JAN) i z 5,40 do 0,37 (MIX). Średnia nagroda na minutę wzrosła z −0,24 do ok. +6 w obu warunkach. Wyczerpań nie było. Czas: JAN 397 s, MIX 616 s; kontrola ΔE 67 s na seed; ocena checkpointów 16 min.

**Ocena checkpointów na tych samych odcinkach.** Rzeczywiste aktory JAN, MIX i kontroli PPO-ΔE ocenione w iteracjach 0 … 49 na zestawach startów rundy k obu pul: polityka stochastyczna, ten sam seed losowania dla wszystkich warunków. W iteracji 0 aktory są identyczne: −0,647 na puli JAN i −0,663 na puli MIX. Poniżej średnia z iteracji 42–49 i obu seedów, w podziale na kierunek:

| pula | grupa | ΔE: wynik / PnL / obrót | JAN: wynik / PnL / obrót | MIX: wynik / PnL / obrót |
|---|---|---|---|---|
| JAN | wzrost | -0.0167 / -1.61 / 1065 | -0.0484 / -4.28 / 1495 | -0.0340 / -3.08 / 1014 |
| JAN | spadek | +0.0086 / +0.88 / 1068 | +0.0353 / +4.05 / 1977 | +0.0268 / +2.94 / 1063 |
| JAN | bok | -0.0032 / -0.32 / 728 | -0.0051 / -0.46 / 993 | -0.0027 / -0.25 / 729 |
| JAN | wszystkie | -0.0033 / -0.30 / 930 | -0.0047 / -0.13 / 1445 | -0.0023 / -0.05 / 916 |
| MIX | wzrost | -0.0180 / -1.74 / 1183 | -0.0560 / -4.93 / 1775 | -0.0414 / -3.66 / 1167 |
| MIX | spadek | +0.0084 / +0.92 / 1263 | +0.0347 / +4.01 / 2119 | +0.0272 / +2.99 / 1219 |
| MIX | bok | -0.0032 / -0.31 / 861 | -0.0063 / -0.56 / 1225 | -0.0039 / -0.36 / 858 |
| MIX | wszystkie | -0.0043 / -0.38 / 1102 | -0.0092 / -0.49 / 1707 | -0.0060 / -0.34 / 1082 |

(wynik = średni log-wzrost rachunku 4 h; PnL i obrót w USD na rachunek)

Kontrola ΔE dochodzi do tego samego poziomu co JAN i MIX. Na wszystkich odcinkach puli JAN: ΔE −0,0033, JAN −0,0047, MIX −0,0023; puli MIX: ΔE −0,0043, JAN −0,0092, MIX −0,0060. Poprawa z −0,65 to więc przede wszystkim oduczenie się losowego handlu, które PPO z ΔE osiąga samo. JAN i MIX przesuwają politykę w stronę shorta. W spadkach zarabiają 3–4 USD na rachunek (ΔE: 0,9), we wzrostach tracą 3–5 USD (ΔE: 1,6–1,7). MIX jest mniej skrzywiony niż JAN i ma obrót jak ΔE. Mimo równych wag grup nie stał się neutralny kierunkowo i na pełnym zestawie nie jest lepszy od ΔE.

## 3. Transfer po 6 M decyzji

**Zamrożenie:** sieci zamrożono (`reward_nets_frozen.json`, 08:30:55 UTC) przed pierwszym przebiegiem transferu:
- JAN `7dfd6ec9…`, MIX `518619e0…`;
- pliki `reports/rl_meta_reward_v2/reward_net_{jan,mix}.pt`.

**Trening:** s00 od zera na seedach 37 i 38 (te same wagi początkowe, kolejność fragmentów i seedy środowiska dla każdej nagrody), harmonogram v2, dane treningowe kończą się przed początkiem ocenianego miesiąca.

**Bloki:**
- maj: dwa segmenty (bez 2026-05-30, luka marka);
- czerwiec: dodane cięcie fragmentów 2026-06-01;
- luty / kwiecień: listy fragmentów i segmenty sprawdzone jako identyczne z v2.

**Ponowne użycie:**
- ΔE w lutym i kwietniu z `rl_s00_budget_v1` (sprawdzenie zgodności z pilota 1; punkt 98 seedu 37 wznowiony z checkpointu 3 M);
- log-zwrot w lutym i kwietniu z transferu pilota 1 (ten sam kod i config);
- wszystko inne nowe: 24 przebiegi.

Ocena: ciągły rachunek od 100 USDC po kosztach, deterministyczna polityka, dzienny log-wzrost (FLAT = 0).

| blok | seed | ΔE | log-zwrot | JAN | MIX | MIX > obie | MIX − JAN | MIX − trzymanie | JAN − trzymanie | ΔE − trzymanie |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| feb | 37 | −0.01942 | −0.00022 | +0.00620 | −0.06667 | nie | −0.07287 | −0.06318 | −0.00000 | −0.00803 |
| feb | 38 | −0.00289 | −0.00151 | +0.01197 | −0.00751 | nie | −0.01948 | −0.01253 | +0.00049 | −0.00015 |
| apr | 37 | −0.00141 | +0.00004 | −0.00426 | −0.00208 | nie | +0.00219 | −0.00285 | +0.00000 | +0.00065 |
| apr | 38 | −0.00084 | −0.00213 | −0.00426 | −0.00643 | nie | −0.00216 | −0.00832 | +0.00000 | +0.00019 |
| may | 37 | +0.00090 | +0.00000 | +0.00139 | +0.00084 | nie | −0.00055 | −0.00056 | +0.00000 | +0.00054 |
| may | 38 | −0.00030 | +0.00060 | +0.00139 | −0.00083 | nie | −0.00221 | −0.00485 | +0.00000 | +0.00015 |
| jun | 37 | +0.00347 | −0.00106 | +0.00634 | −0.02516 | nie | −0.03151 | −0.03151 | +0.00000 | +0.00212 |
| jun | 38 | +0.00328 | −0.00185 | +0.01403 | +0.00004 | nie | −0.01399 | −0.01163 | −0.00000 | +0.00196 |

Kolumny „− trzymanie” to różnica dziennego log-wzrostu polityki i trzymania jej pierwszej pozycji w tym samym bloku.

**Podsumowanie maj / czerwiec** (średni dzienny log-wzrost):

| | ΔE | log-zwrot | JAN | MIX |
|---|---:|---:|---:|---:|
| wynik | +0,00184 | −0,00057 | +0,00579 | −0,00628 |
| powyżej FLAT (z 4) | 3 | 2 | 4 | 2 |
| polityka powyżej trzymania 1. pozycji (z 4) | 4 | 2 | 0 | 0 |

Dla porównania: pasywny short daje +0,00139 (maj) i +0,00634 (czerwiec), pasywny long −0,00147 i −0,00769.

## 4. Szczegóły per blok i seed

Dla każdej nagrody: dzienny log-wzrost, PnL netto (USDC), prowizje (USD), obrót (USD), średnia ekspozycja ze znakiem i bez, oraz wynik trzymania pierwszej pozycji agenta. Wyniki FLAT, pasywnego longa i shorta (IOC size 1.0 przy 1×, nominał 98–101 USD) są w nagłówku każdego bloku.

**feb / seed 37** (comparison); FLAT 0; pasywny long -0.00576 (-14.90 USDC), short +0.00504 (+15.17 USDC)

| nagroda | dzienny log-wzrost | PnL netto | prowizje | obrót | ekspozycja śr. (znak) | |ekspozycja| | trzymanie 1. pozycji: log-wzrost | PnL | polityka − trzymanie (log-wzrost) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ΔE | -0.01942 | -41.94 | 31.72 | 70478 | -0.468 | 0.807 | -0.01139 | -27.30 | -0.00803 |
| log-zwrot | -0.00022 | -0.60 | 2.42 | 5374 | -0.124 | 0.125 | +0.00134 | +3.82 | -0.00156 |
| JAN | +0.00620 | +18.96 | 0.06 | 126 | -0.962 | 0.962 | +0.00620 | +18.96 | -0.00000 |
| MIX | -0.06667 | -84.54 | 106.87 | 237495 | -2.040 | 2.084 | -0.00349 | -9.32 | -0.06318 |

MIX > obie proste: nie; JAN > obie: tak; MIX − JAN -0.07287

**feb / seed 38** (comparison); FLAT 0; pasywny long -0.00576 (-14.90 USDC), short +0.00504 (+15.17 USDC)

| nagroda | dzienny log-wzrost | PnL netto | prowizje | obrót | ekspozycja śr. (znak) | |ekspozycja| | trzymanie 1. pozycji: log-wzrost | PnL | polityka − trzymanie (log-wzrost) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ΔE | -0.00289 | -7.78 | 1.13 | 2521 | +0.363 | 0.364 | -0.00274 | -7.39 | -0.00015 |
| log-zwrot | -0.00151 | -4.14 | 6.14 | 13648 | -0.196 | 0.196 | +0.00263 | +7.66 | -0.00414 |
| JAN | +0.01197 | +39.83 | 0.14 | 300 | -1.988 | 1.988 | +0.01148 | +37.92 | +0.00049 |
| MIX | -0.00751 | -18.97 | 27.19 | 60425 | -0.980 | 0.980 | +0.00502 | +15.09 | -0.01253 |

MIX > obie proste: nie; JAN > obie: tak; MIX − JAN -0.01948

**apr / seed 37** (comparison); FLAT 0; pasywny long +0.00368 (+11.68 USDC), short -0.00426 (-12.01 USDC)

| nagroda | dzienny log-wzrost | PnL netto | prowizje | obrót | ekspozycja śr. (znak) | |ekspozycja| | trzymanie 1. pozycji: log-wzrost | PnL | polityka − trzymanie (log-wzrost) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ΔE | -0.00141 | -4.15 | 0.13 | 299 | -0.575 | 0.575 | -0.00206 | -6.00 | +0.00065 |
| log-zwrot | +0.00004 | +0.12 | 0.73 | 1620 | +0.191 | 0.191 | +0.00071 | +2.16 | -0.00067 |
| JAN | -0.00426 | -12.01 | 0.05 | 101 | -1.187 | 1.187 | -0.00426 | -12.01 | +0.00000 |
| MIX | -0.00208 | -6.04 | 4.23 | 9390 | -1.193 | 1.193 | +0.00078 | +2.35 | -0.00285 |

MIX > obie proste: nie; JAN > obie: nie; MIX − JAN +0.00219

**apr / seed 38** (comparison); FLAT 0; pasywny long +0.00368 (+11.68 USDC), short -0.00426 (-12.01 USDC)

| nagroda | dzienny log-wzrost | PnL netto | prowizje | obrót | ekspozycja śr. (znak) | |ekspozycja| | trzymanie 1. pozycji: log-wzrost | PnL | polityka − trzymanie (log-wzrost) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ΔE | -0.00084 | -2.48 | 0.12 | 277 | -0.231 | 0.256 | -0.00103 | -3.04 | +0.00019 |
| log-zwrot | -0.00213 | -6.18 | 1.63 | 3617 | -0.386 | 0.417 | -0.00317 | -9.08 | +0.00105 |
| JAN | -0.00426 | -12.01 | 0.05 | 101 | -1.187 | 1.187 | -0.00426 | -12.01 | +0.00000 |
| MIX | -0.00643 | -17.53 | 2.77 | 6149 | -0.994 | 0.994 | +0.00190 | +5.86 | -0.00832 |

MIX > obie proste: nie; JAN > obie: nie; MIX − JAN -0.00216

**may / seed 37** (development); FLAT 0; pasywny long -0.00147 (-4.32 USDC), short +0.00139 (+4.23 USDC)

| nagroda | dzienny log-wzrost | PnL netto | prowizje | obrót | ekspozycja śr. (znak) | |ekspozycja| | trzymanie 1. pozycji: log-wzrost | PnL | polityka − trzymanie (log-wzrost) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ΔE | +0.00090 | +2.73 | 0.06 | 126 | -0.473 | 0.473 | +0.00036 | +1.09 | +0.00054 |
| log-zwrot | +0.00000 | +0.01 | 0.07 | 147 | -0.262 | 0.262 | +0.00070 | +2.13 | -0.00070 |
| JAN | +0.00139 | +4.23 | 0.09 | 201 | -1.062 | 1.062 | +0.00139 | +4.23 | +0.00000 |
| MIX | +0.00084 | +2.54 | 2.74 | 6085 | -1.044 | 1.044 | +0.00140 | +4.28 | -0.00056 |

MIX > obie proste: nie; JAN > obie: tak; MIX − JAN -0.00055

**may / seed 38** (development); FLAT 0; pasywny long -0.00147 (-4.32 USDC), short +0.00139 (+4.23 USDC)

| nagroda | dzienny log-wzrost | PnL netto | prowizje | obrót | ekspozycja śr. (znak) | |ekspozycja| | trzymanie 1. pozycji: log-wzrost | PnL | polityka − trzymanie (log-wzrost) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ΔE | -0.00030 | -0.89 | 0.14 | 303 | +0.252 | 0.252 | -0.00044 | -1.32 | +0.00015 |
| log-zwrot | +0.00060 | +1.82 | 0.18 | 395 | -0.283 | 0.283 | +0.00029 | +0.86 | +0.00032 |
| JAN | +0.00139 | +4.23 | 0.09 | 201 | -1.062 | 1.062 | +0.00139 | +4.23 | +0.00000 |
| MIX | -0.00083 | -2.44 | 5.56 | 12365 | -1.031 | 1.032 | +0.00402 | +12.81 | -0.00485 |

MIX > obie proste: nie; JAN > obie: tak; MIX − JAN -0.00221

**jun / seed 37** (development); FLAT 0; pasywny long -0.00769 (-20.59 USDC), short +0.00634 (+20.96 USDC)

| nagroda | dzienny log-wzrost | PnL netto | prowizje | obrót | ekspozycja śr. (znak) | |ekspozycja| | trzymanie 1. pozycji: log-wzrost | PnL | polityka − trzymanie (log-wzrost) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ΔE | +0.00347 | +10.98 | 3.36 | 7467 | -0.408 | 0.412 | +0.00136 | +4.16 | +0.00212 |
| log-zwrot | -0.00106 | -3.12 | 1.44 | 3192 | -0.192 | 0.260 | +0.00331 | +10.45 | -0.00437 |
| JAN | +0.00634 | +20.96 | 0.05 | 101 | -0.760 | 0.760 | +0.00634 | +20.96 | +0.00000 |
| MIX | -0.02516 | -52.99 | 79.56 | 176790 | -0.596 | 0.628 | +0.00634 | +20.96 | -0.03151 |

MIX > obie proste: nie; JAN > obie: tak; MIX − JAN -0.03151

**jun / seed 38** (development); FLAT 0; pasywny long -0.00769 (-20.59 USDC), short +0.00634 (+20.96 USDC)

| nagroda | dzienny log-wzrost | PnL netto | prowizje | obrót | ekspozycja śr. (znak) | |ekspozycja| | trzymanie 1. pozycji: log-wzrost | PnL | polityka − trzymanie (log-wzrost) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ΔE | +0.00328 | +10.33 | 0.21 | 458 | -0.342 | 0.343 | +0.00132 | +4.05 | +0.00196 |
| log-zwrot | -0.00185 | -5.39 | 0.17 | 375 | -0.061 | 0.379 | -0.00332 | -9.47 | +0.00147 |
| JAN | +0.01403 | +52.33 | 0.11 | 252 | -1.606 | 1.606 | +0.01403 | +52.33 | -0.00000 |
| MIX | +0.00004 | +0.12 | 38.04 | 84542 | -1.280 | 1.284 | +0.01167 | +41.93 | -0.01163 |

MIX > obie proste: nie; JAN > obie: tak; MIX − JAN -0.01399

Pierwsze wejścia (minuta, strona, nominał, dźwignia; jedno na segment):

- feb 37 delta_usd min 2 L 1979USD 40x
- feb 37 log_return min 12 S 25USD 1x
- feb 37 jan min 1 S 126USD 5x
- feb 37 mix min 2 L 49USD 5x
- feb 38 delta_usd min 1 L 49USD 1x
- feb 38 log_return min 44 S 50USD 5x
- feb 38 jan min 1 S 252USD 10x
- feb 38 mix min 2 S 101USD 1x
- apr 37 delta_usd min 1 S 50USD 1x
- apr 37 log_return min 330 L 19USD 2x
- apr 37 jan min 1 S 101USD 1x
- apr 37 mix min 2 L 20USD 2x
- apr 38 delta_usd min 229 S 25USD 1x
- apr 38 log_return min 2 S 76USD 3x
- apr 38 jan min 1 S 101USD 1x
- apr 38 mix min 68 L 49USD 5x
- may 37 delta_usd min 4 S 25USD 1x; min 15 S 25USD 1x
- may 37 log_return min 44 S 50USD 2x; min 7 S 20USD 2x
- may 37 jan min 1 S 101USD 1x; min 1 S 100USD 1x
- may 37 mix min 1 S 101USD 1x; min 2 S 100USD 1x
- may 38 delta_usd min 13 L 29USD 3x; min 448 L 24USD 1x
- may 38 log_return min 3 S 20USD 2x; min 5 S 25USD 1x
- may 38 jan min 1 S 101USD 1x; min 1 S 100USD 1x
- may 38 mix min 19 S 303USD 3x; min 16 S 50USD 5x
- jun 37 delta_usd min 24 S 20USD 2x
- jun 37 log_return min 9 S 50USD 1x
- jun 37 jan min 1 S 101USD 1x
- jun 37 mix min 1 S 101USD 1x
- jun 38 delta_usd min 125 S 20USD 2x
- jun 38 log_return min 4 L 49USD 5x
- jun 38 jan min 1 S 252USD 10x
- jun 38 mix min 1 S 202USD 2x

## 5. Odpowiedzi na pytania zadania

- **Czy różnorodniejsze odcinki pomogły?** Nie. MIX − JAN < 0 w 7 z 8 par. W fazie meta MIX jest mniej kierunkowy od JAN, ale agenci uczeni od zera z zamrożonym MIX handlują dużo i tracą na prowizjach. MIX nie ogranicza kosztownego obrotu poza okresem meta.
- **Czy agent zarabia na decyzjach po wejściu?** Agenci JAN nie: wynik = trzymanie pierwszej pozycji w 8 z 8 par. Agenci MIX są gorsi od trzymania w 8 z 8 par. Tylko ΔE jest powyżej trzymania w 4 z 4 parach maj / czerwiec, o 0,00015–0,0021 dziennie.
- **Czy jest lepsza polityka poza rynkiem spadkowym?** Nie ma takiego dowodu. W jedynym bloku wzrostowym (kwiecień) żaden agent z siecią nie jest powyżej FLAT; JAN = pasywny short (−12,01 USDC). Maj i czerwiec były spadkowe, więc wygrana JAN to kierunek.

## 6. Wybory techniczne (nie decyzje użytkownika, zapisane w planie przed wynikami)

- **Klasyfikacja:** próg τ jako 1/3-kwantyl |r|, ruch liczony z marka 4 h, kandydaci MIX od pełnych godzin.
- **Próbkowanie MIX:** stratyfikacja 256 rachunków na miesiąc × po ok. 85 na grupę.
- **Ocena checkpointów:** aktory w iteracjach 0 … 49 na zestawach startów rund obu pul (stochastycznie, seed `[7001, k, seed, pula]`). Przebiegi meta same zapisują wynik aktora próbnego, nie rzeczywistego.
- **Kontrola ΔE:** `RewardTrainer(delta_usd)`, ten sam harmonogram fragmentów i seedy środowiska. Kolejne próbki losowe różnią się od przebiegów meta, bo te zużywają RNG na rachunki zewnętrzne.
- **Transfer:** cięcie 2026-06-01 dla czerwca; tylko checkpoint 98.
- **Trzymanie pierwszej pozycji:** pozycja trzymana do końca każdego segmentu (maj ma dwa); elementy SL / TP zastąpione „keep” do wejścia włącznie.
- **Pasywny long / short:** IOC size 1.0 przy 1×, rzeczywisty nominał 98–101 USD.
- **Ekspozycja:** średnia `pozycja × mark / equity` po minutach decyzji.

## 7. Weryfikacja i ograniczenia

- **Odtwarzalność replayów:** wszystkie 36 replayów (32 agenty transferu + 4 z pilota 1) odtwarzają zapisane oceny co do 1e-6 USD, a pary są identyczne do wejścia.
- **Testy:** `tests/test_rl_meta_reward_v2.py` (4) i `tests/test_rl_meta_reward.py` (5) przechodzą.
- **Bloki i seedy:** dwa seedy i cztery miesiące. Trzy miesiące z czterech (luty, maj, czerwiec) były spadkowe, więc nagroda nagradzająca shorta wygląda dobrze przy samym zliczaniu wygranych.
- **Brak dalszego wyboru:** maj i czerwiec nie służyły do wyboru checkpointu sieci ani zmian konfiguracji. Na tym pilocie runda się kończy, a dalsze kroki wymagają decyzji użytkownika.
