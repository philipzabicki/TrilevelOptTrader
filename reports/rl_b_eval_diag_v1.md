# Diagnostyka oceny B polityk ΔE z pilota ręcznych nagród (rl_b_eval_diag_v1, 2026-11-25)

Zakres: osiem zapisanych polityk ΔE (checkpoint 98, luty, kwiecień, maj i czerwiec 2026 × seedy 37 i 38) z
`rl_handmade_reward_pilot_v1` (commit c87154a). Ocena warunku B: deterministyczna akcja, ciągły rachunek od 100 USDC na
segment, egzekucja `central`, koniec mtm_v2. Wyłącznie development. Bez treningu, bez zmian w zapisanych artefaktach
pilota, holdout zamknięty.

- **Kod:** `src/trilevel_v1/rl/b_diag.py` (`run`, `report`). Rozszerzenie silnika: `HlEnv.copy_env(src, dst)` oraz pola
  kroku `pos_act_before` / `pos_act_after` w `rust/hlsim`.
- **Surowe ślady (Parquet, Zstd):** `data/rl/runs/b_eval_diag_v1/`
  - `decisions_all.parquet`: 330 480 minut, każda decyzja aktora (4 elementy akcji) i wszystkie pola kroku silnika;
  - `executions_all.parquet`: każde wykonanie: zlecenie aktora według skutku, SL, TP, likwidacja;
  - `branches_all.parquet`: 389 sparowanych rozgałęzień (wykonana decyzja vs KEEP) po 15 i 60 minutach;
  - `daily_all.parquet`, `round_trips_all.parquet`; osobne pliki par w `pairs/<miesiąc>_s<seed>/`.
- **Tabele:** `reports/rl_b_eval_diag_v1/tables.json` i pełne dzienne tabele 8 par w `reports/rl_b_eval_diag_v1/daily.md`.

## Odtworzenie zapisanego B

Pilot nie zapisał śladów minutowych, więc ocenę odtworzono z checkpointów ΔE tą samą procedurą
(`handmade_reward.eval_segment`, jeden slot). **Wynik, PnL, prowizje, obrót i wszystkie pola segmentów są identyczne
co do bitu z `eval/<miesiąc>_s<seed>.json` w 8 z 8 par.** Przebudowany silnik nie zmienił więc wyniku żadnej oceny.

| para | wynik ‰/dzień (odtw. = zapis) | PnL netto (odtw. = zapis) | zgodność bitowa | replay akcji w gałęziach | błędy kroku decyzji w gałęzi A |
|---|---:|---:|---|---|---:|
| luty s37 | −19,420 | −41,94 | tak | tak | 0 / 272 |
| luty s38 | −2,893 | −7,78 | tak | tak | 0 / 34 |
| kwiecień s37 | −1,412 | −4,15 | tak | tak | 0 / 3 |
| kwiecień s38 | −0,836 | −2,48 | tak | tak | 0 / 6 |
| maj s37 | 0,898 | 2,73 | tak | tak | 0 / 3 |
| maj s38 | −0,296 | −0,89 | tak | tak | 0 / 7 |
| czerwiec s37 | 3,474 | 10,98 | tak | tak | 0 / 59 |
| czerwiec s38 | 3,278 | 10,33 | tak | tak | 0 / 5 |

## 1. Wyniki dzienne i koncentracja

PnL przed prowizjami = PnL netto + prowizje, funding wliczony. Ekspozycja = |pozycja × mark| / equity po każdej
minucie. Obsunięcie bloku liczono jak w pilocie i zgadza się z zapisem. Dni są dobami UTC. „Top-k” to k dni o
największym obrocie. „Udział strat” = udział tych dni w sumie strat netto dni stratnych. Prowizja taker jest stała,
więc udział dni w prowizjach równa się ich udziałowi w obrocie.

| para | PnL netto | przed prow. | prowizje | funding | obrót USD | dni z obrotem | śr. / maks. ekspozycja | maks. obsunięcie | obrót top-1 / top-3 | top-3: netto / przed prow. | top-3: udział strat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| luty s37 | −41,94 | −10,23 | 31,72 | 0,12 | 70 478 | 26 / 28 | 0,81 / 21,2 | 57,7% | 35,6% / 61,6% | −12,78 / +6,76 | 21,6% |
| luty s38 | −7,78 | −6,65 | 1,13 | −0,08 | 2 521 | 8 / 28 | 0,36 / 0,99 | 10,4% | 32,7% / 70,7% | −0,51 / +0,29 | 32,1% |
| kwiecień s37 | −4,15 | −4,01 | 0,13 | −0,04 | 299 | 3 / 30 | 0,58 / 1,01 | 9,4% | 48,8% / 100% | −0,30 / −0,16 | 15,3% |
| kwiecień s38 | −2,48 | −2,35 | 0,13 | −0,01 | 277 | 6 / 30 | 0,26 / 0,30 | 5,1% | 18,5% / 55,2% | −0,86 / −0,79 | 21,0% |
| maj s37 | 2,73 | 2,79 | 0,06 | 0,12 | 126 | 3 / 30 | 0,47 / 0,54 | 3,3% | 60,1% / 100% | −0,68 / −0,62 | 11,3% |
| maj s38 | −0,89 | −0,75 | 0,14 | −0,06 | 303 | 7 / 30 | 0,25 / 0,30 | 3,3% | 18,5% / 50,5% | −0,35 / −0,28 | 16,8% |
| czerwiec s37 | 10,98 | 14,34 | 3,36 | 0,20 | 7 467 | 11 / 30 | 0,41 / 9,87 | 6,0% | 57,7% / 78,8% | +6,82 / +9,47 | 9,2% |
| czerwiec s38 | 10,33 | 10,54 | 0,21 | 0,15 | 458 | 4 / 30 | 0,34 / 0,74 | 3,1% | 58,5% / 95,7% | +4,39 / +4,59 | 12,7% |

**Luty s37, dni z największym obrotem i największą stratą** (pełna tabela 28 dni w `daily.md`):

| dzień | PnL netto | przed prow. | prowizje | obrót | śr. / maks. ekspozycja | maks. obsunięcie dnia | wykonane decyzje | SL/TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-02-02 | −19,26 | −7,98 | 11,29 | 25 080 | 1,85 / 20,5 | 20,4% | 62 | 23 |
| 2026-02-04 | 3,71 | 8,23 | 4,52 | 10 052 | 0,46 / 19,7 | 8,0% | 27 | 26 |
| 2026-02-01 | 2,77 | 6,50 | 3,73 | 8 293 | 1,56 / 20,1 | 7,7% | 20 | 7 |
| 2026-02-05 | 32,34 | 35,92 | 3,58 | 7 964 | 1,67 / 20,4 | 13,2% | 14 | 9 |
| 2026-02-06 | **−48,48** | **−46,58** | 1,90 | 4 219 | 3,15 / 21,2 | 48,0% | 11 | 5 |
| 2026-02-28 | −9,07 | −7,19 | 1,88 | 4 181 | 1,05 / 19,8 | 15,6% | 17 | 13 |

- W lutym s37 obrót jest skupiony w kilku dniach: 3 najaktywniejsze dni dają 62% obrotu i prowizji.
- Te same 3 dni są **dodatnie przed prowizjami (+6,76)** i stratne netto (−12,78).
- Strata przed prowizjami całego miesiąca pochodzi z jednego dnia o małym obrocie. 6 lutego to −46,58 USD przy średniej
  ekspozycji 3,15. Krótka pozycja była trzymana do wybicia SL o 17:27.
- Bez 6 lutego miesiąc ma +36,35 przed prowizjami i +6,53 netto.
- W pozostałych parach obrót jest mały, 126–7 467 USD, i wypada w 3–11 dniach. Dni bez obrotu z otwartą pozycją
  przeważają.

## 2. Rozbicie wykonanego obrotu

Typ zlecenia aktora wynika z pozycji tuż przed i tuż po jego wykonaniu (`pos_act_before` / `pos_act_after`, po
opóźnieniu akcji). **Rewers** liczony jest jako jedno zdarzenie. Jego obrót to jedno zlecenie IOC, więc obie nogi
liczone są raz. W `executions_all.parquet` kolumna `close_leg_share` dzieli ten obrót na nogę zamykającą i otwierającą
według lotów. SL i TP to wykonania wyzwalaczy. Suma kategorii zgadza się z obrotem silnika co do 0,0 USD w każdej parze.

| para | razem | otwarcia (n / USD) | zwiększenia | redukcje (n / USD) | zamknięcia | rewersy (n / USD) | SL (n / USD) | TP (n / USD) | likwidacje |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| luty s37 | 70 478 | 205 / 35 246 (50,0%) | 0 | 67 / 16 798 (23,8%) | 0 | 0 | 193 / 16 034 (22,8%) | 11 / 2 400 (3,4%) | 0 |
| luty s38 | 2 521 | 34 / 1 286 (51,0%) | 0 | 0 | 0 | 0 | 15 / 631 (25,0%) | 18 / 603 (23,9%) | 0 |
| kwiecień s37 | 299 | 3 / 192 (64,3%) | 0 | 0 | 0 | 0 | 2 / 107 (35,7%) | 0 | 0 |
| kwiecień s38 | 277 | 6 / 151 (54,6%) | 0 | 0 | 0 | 0 | 4 / 103 (37,2%) | 1 / 22 (8,1%) | 0 |
| maj s37 | 126 | 3 / 100 (79,3%) | 0 | 0 | 0 | 0 | 1 / 26 (20,7%) | 0 | 0 |
| maj s38 | 303 | 7 / 176 (58,1%) | 0 | 0 | 0 | 0 | 4 / 96 (31,7%) | 1 / 31 (10,2%) | 0 |
| czerwiec s37 | 7 467 | 34 / 3 718 (49,8%) | 0 | 21 / 1 114 (14,9%) | 0 | 4 / 126 (1,7%) | 25 / 1 160 (15,5%) | 8 / 1 349 (18,1%) | 0 |
| czerwiec s38 | 458 | 5 / 259 (56,6%) | 0 | 0 | 0 | 0 | 3 / 117 (25,6%) | 1 / 81 (17,8%) | 0 |

Polityki nie używają akcji `Close`, nie zwiększają pozycji i odwracają ją tylko w czerwcu s37. Pozycję kończą głównie
wyzwalacze SL/TP oraz redukcje zleceniem przeciwnym.

**Skład 70 tys. USD obrotu w lutym s37.** Zlecenia aktora według typu i dźwigni po wykonaniu, posortowane według obrotu:

| typ | dźwignia | n | obrót USD | śr. wielkość USD | prowizje |
|---|---:|---:|---:|---:|---:|
| otwarcie | 40× | 18 | 25 909 | 1 439 | 11,66 |
| redukcja | 20× | 24 | 10 350 | 431 | 4,66 |
| redukcja | 10× | 19 | 4 224 | 222 | 1,90 |
| otwarcie | 5× | 51 | 3 179 | 62 | 1,43 |
| otwarcie | 10× | 22 | 1 966 | 89 | 0,89 |
| otwarcie | 3× | 36 | 1 432 | 40 | 0,64 |
| otwarcie | 1× | 66 | 1 386 | 21 | 0,62 |
| otwarcie | 20× | 3 | 1 028 | 343 | 0,46 |
| reszta (redukcje 1–40×, otwarcia 2×) | | 33 | 2 568 | | 1,16 |
| SL / TP (wyzwalacze) | | 193 / 11 | 16 034 / 2 400 | | 8,30 |

- 22 otwarcia długie o rozmiarze 0,5 wolnego kapitału, większość przy 40×, dają 25,8 tys. USD, czyli 37% obrotu miesiąca.
- Do tego dochodzą schodkowe redukcje zleceniem przeciwnym 0,25: 52 decyzje, 15,8 tys. USD.
- Każda taka pozycja zwykle kończy się na SL.
- Pozycje otwarte przy dźwigni ≥ 20× to 19 epizodów i 50,0 tys. USD obrotu (71%). Tracą **−21,55 USD przed
  prowizjami**, płacą 22,49 USD prowizji i dają **−44,04 USD netto**, więcej niż cały miesiąc (−41,94).
- Pozycje przy dźwigni < 20× to 170 epizodów i 15,0 tys. USD. Dają +1,71 przed prowizjami i −5,03 netto.

W pozostałych parach dźwignia ≥ 20× wystąpiła tylko raz: jeden epizod w czerwcu s37, 2,1 tys. USD, +4,88 przed
prowizjami, +3,94 netto. Epizody kończone przez SL (pozycja od otwarcia do płaskiej):

| para | epizody SL | mediana minut | obrót | prowizje | przed prow. | netto | epizody TP: przed prow. |
|---|---:|---:|---:|---:|---:|---:|---:|
| luty s37 | 189 | 40 | 64 960 | 29,23 | −19,84 | −49,08 | – (zob. niżej) |
| luty s38 | 14 | 230 | 1 186 | 0,53 | −13,16 | −13,69 | +5,91 (8) |
| kwiecień s37 | 2 | 18 748 | 206 | 0,09 | −7,43 | −7,52 | – |
| kwiecień s38 | 4 | 7 946 | 203 | 0,09 | −3,86 | −3,96 | +1,05 (1) |
| maj s37 | 1 | 2 735 | 51 | 0,02 | −0,90 | −0,92 | – |
| maj s38 | 4 | 6 960 | 194 | 0,09 | −2,64 | −2,73 | +1,82 (1) |
| czerwiec s37 | 22 | 239 | 2 079 | 0,94 | −2,58 | −3,51 | +7,27 (4) |
| czerwiec s38 | 3 | 14 300 | 242 | 0,11 | +7,63 | +7,52 | +1,65 (1) |

Epizod to ciąg minut od kroku, w którym pozycja staje się niezerowa, do kroku, w którym wraca do zera. Tabela pomija
epizody otwarte i zamknięte w tej samej minucie decyzji. W lutym s37 wszystkie 11 wykonań TP i 4 ze 193 wykonań SL to
takie jednominutowe epizody: otwarcie, a w tym samym kroku wyzwalacz. Wykonania są ujęte w tabeli obrotu i w
`executions_all.parquet`.

## 3. Sparowane replaye: wykonana decyzja vs KEEP

**Wykonalność.** Silnik nie miał rozgałęzienia stanu, ale `Episode` jest w pełni klonowalny (`#[derive(Clone)]`). Dodano
metodę PyO3 `HlEnv.copy_env(src, dst)`. Kopiuje ona epizod, czyli pozycję w danych rynku, konto, zlecenia, SL/TP i
liczniki przepływu, oraz jego ostatnią obserwację i maskę. Nie zmienia kroku żadnego innego slotu.

**Sprawdzenia rozszerzenia:**
- test Rust: klon krokowany tymi samymi akcjami pozostaje identyczny co do bitu; 45 / 45 testów silnika;
- replay zapisanych akcji w slocie 0 większego batcha jest zgodny co do bitu ze śladem w 8 / 8 parach;
- krok decyzji w gałęzi A zgadza się z torem głównym we wszystkich polach w 389 / 389 rozgałęzieniach.

**Procedura** (odczyt techniczny wykonawcy, nie decyzja użytkownika):
- przed każdą decyzją, której zlecenie zostało wykonane (fill > 0), konto kopiowane jest do dwóch slotów;
- slot A wykonuje pełną akcję aktora: zlecenie, dźwignię, SL i TP;
- slot B wykonuje KEEP: bez zlecenia, z bieżącą dźwignią, SL/TP bez zmian;
- następnie oba sloty przez resztę horyzontu wykonują KEEP, więc kolejne decyzje aktora są zamrożone;
- istniejące SL/TP, funding, likwidacja i reguły egzekucji działają w silniku bez zmian;
- wartości zapisano po 15 i 60 krokach decyzji, licząc minutę decyzji;
- różnica przed prowizjami = ΔE(A − B) + Δprowizji(A − B). Prowizje B są niezerowe tylko wtedy, gdy w B zadziała istniejący SL/TP.

Wszystkie horyzonty zmieściły się w segmentach, a żadne konto nie wyczerpało się w gałęzi. Zwiększeń i zamknięć nie
było (tabela 2), więc nie mają wierszy. Kwoty są w USD na decyzję, przy kapitale ok. 100 USD.

**Wszystkie 8 par**

| typ | n | 15 min: przed prow. śr. / med. | 15 min: netto śr. / med. | 15 min: Δprowizji śr. | 60 min: przed prow. śr. / med. | 60 min: netto śr. / med. | 60 min: odsetek > 0 przed prow. |
|---|---:|---:|---:|---:|---:|---:|---:|
| otwarcie | 297 | +0,071 / +0,034 | −0,038 / +0,015 | 0,109 | +0,102 / +0,057 | −0,017 / +0,036 | 58% |
| redukcja | 88 | +0,333 / +0,081 | +0,329 / +0,070 | 0,004 | +0,100 / +0,092 | +0,097 / +0,081 | 55% |
| rewers | 4 | +0,108 / +0,130 | +0,094 / +0,116 | 0,014 | +0,281 / +0,275 | +0,270 / +0,264 | 100% |

**Luty s37 vs pozostałe pary**

| zbiór | typ | n | 15 min: przed prow. śr. / med. | 15 min: netto śr. / med. | 60 min: przed prow. śr. / med. | 60 min: netto śr. / med. | Δprowizji 60 min |
|---|---|---:|---:|---:|---:|---:|---:|
| luty s37 | otwarcie | 205 | +0,066 / +0,034 | **−0,070** / +0,019 | +0,121 / +0,061 | **−0,028** / +0,039 | 0,149 |
| luty s37 | redukcja | 67 | +0,372 / −0,069 | +0,367 / −0,069 | +0,145 / −0,092 | +0,140 / −0,092 | 0,005 |
| bez lutego s37 | otwarcie | 92 | +0,080 / +0,036 | +0,033 / +0,011 | +0,059 / +0,054 | +0,008 / +0,032 | 0,050 |
| bez lutego s37 | redukcja | 21 | +0,207 / +0,119 | +0,208 / +0,098 | −0,044 / +0,152 | −0,043 / +0,138 | −0,001 |
| bez lutego s37 | rewers | 4 | +0,108 / +0,130 | +0,094 / +0,116 | +0,281 / +0,275 | +0,270 / +0,264 | 0,011 |

**Pary osobno (60 min)**

| para | typ | n | przed prow. śr. / med. | netto śr. / med. | odsetek > 0 przed prow. |
|---|---|---:|---:|---:|---:|
| luty s37 | otwarcie | 205 | +0,121 / +0,061 | −0,028 / +0,039 | 57% |
| luty s37 | redukcja | 67 | +0,145 / −0,092 | +0,140 / −0,092 | 46% |
| luty s38 | otwarcie | 34 | **−0,006** / +0,057 | −0,037 / +0,036 | 68% |
| kwiecień s37 | otwarcie | 3 | +0,209 / +0,076 | +0,180 / +0,034 | 67% |
| kwiecień s38 | otwarcie | 6 | +0,027 / +0,063 | +0,014 / +0,053 | 67% |
| maj s37 | otwarcie | 3 | +0,038 / −0,015 | +0,023 / −0,026 | 33% |
| maj s38 | otwarcie | 7 | +0,037 / +0,028 | +0,024 / +0,015 | 86% |
| czerwiec s37 | otwarcie | 34 | +0,120 / +0,027 | +0,030 / +0,010 | 53% |
| czerwiec s37 | redukcja | 21 | **−0,044** / +0,152 | −0,043 / +0,138 | 81% |
| czerwiec s37 | rewers | 4 | +0,281 / +0,275 | +0,270 / +0,264 | 100% |
| czerwiec s38 | otwarcie | 5 | +0,065 / −0,099 | +0,030 / −0,122 | 40% |

Wartości 15 min dla par są w `tables.json → br_pair`.

**Zastrzeżenie dotyczące SL/TP.** W 7 z 8 par polityka w prawie każdej minucie z pozycją wysyła SET dla SL. Wyjątkiem
jest czerwiec s37, gdzie zwykle KEEP. Silnik przy każdym SET kotwiczy wyzwalacz od bieżącego marka (`apply_tpsl`), więc
w torze rzeczywistym SL i TP są kroczące co minutę. W luty s37 typowy zestaw to SL 30 bp i TP 120 bp. Zamrożenie decyzji
utrzymuje SL/TP z minuty decyzji, więc replay mierzy decyzję przy stałych wyjściach. To nie jest wycena całej dalszej
trajektorii.

Pomocniczo `tables.json → later_*` porównuje tor rzeczywisty z gałęzią A po tym samym horyzoncie. Pokazuje to wkład
dalszych decyzji aktora, w tym kroczenia SL/TP. Okna sąsiednich decyzji się nakładają, więc podano tylko średnie i
mediany:
- dla otwarć dalsze decyzje dodają średnio +0,14 / +0,35 USD przed prowizjami po 15 / 60 min, przy medianie 0;
- dla redukcji w lutym s37 dalsze decyzje kosztują netto −0,49 / −1,04 USD, głównie prowizjami kolejnych redukcji i SL.

## Podsumowanie

**Które typy decyzji generują stratę przed prowizjami?** W sparowanym replayu żaden typ nie traci systematycznie przed
prowizjami. Średnie są dodatnie dla otwarć, redukcji i rewersów w obu horyzontach. Wyjątki są małe i niezgodne co do
średniej i mediany:
- otwarcia w lutym s38: średnia −0,006 USD, mediana +0,057;
- redukcje w czerwcu s37 po 60 min: średnia −0,044, mediana +0,152;
- redukcje w lutym s37: mediana −0,07 / −0,09 przy dodatniej średniej, którą ciągnie kilka dużych redukcji przy
  dźwigni 10–40× (do +31 USD w 60 min).

Strata przed prowizjami w ocenie B powstaje poza pierwszą godziną po decyzji, przez trzymanie pozycji:
- luty s37: jeden dzień, 6 lutego, −46,6 USD przy ekspozycji do 21×;
- luty s38, kwiecień, maj s38: epizody trzymane godzinami lub dniami i kończone na SL. Przed prowizjami: −13,2, −7,4,
  −3,9, −2,6 USD.

**Które tracą dopiero po kosztach?**
- **Otwarcia w lutym s37**: +0,066 / +0,121 USD przed prowizjami, −0,070 / −0,028 USD netto, średnio 0,15 USD
  prowizji na otwarcie w ciągu 60 min.
- Prowizje pochodzą głównie z epizodów otwieranych przy dźwigni 40×. Pozycje ≥ 20×: −21,6 USD przed prowizjami,
  −44,0 netto.
- Trzy najaktywniejsze dni lutego s37 są dodatnie przed prowizjami (+6,8) i stratne netto (−12,8).
- W zbiorze 8 par otwarcia tracą po kosztach tylko średnio (−0,038 / −0,017), wyłącznie przez luty s37.

**Czy wzorzec powtarza się poza lutym s37? Nie.**
- Bez lutego s37 otwarcia są dodatnie także netto: +0,033 / +0,008 USD średnio, mediany +0,011 / +0,032. Koszty
  zabierają jednak 40–85% zysku przed prowizjami.
- Dźwignia ≥ 20× wystąpiła poza lutym s37 tylko raz, w czerwcu s37, i ten epizod zarobił.
- Prowizje pozostałych par wynoszą 0,06–3,36 USD na miesiąc.
- Stratne miesiące poza lutym s37 (luty s38, kwiecień, maj s38) tracą głównie przed prowizjami, na długo trzymanych
  pozycjach kończonych przez SL. Nie tracą na obrocie.
- Próbka jest mała: 3–59 decyzji na parę poza lutym s37, a mediany zmieniają znak między seedami.

## Implementacja i sprawdzenia

- **Silnik** (`rust/hlsim`):
  - `HlEnv.copy_env`;
  - `StepOut.pos_act_before` / `pos_act_after`, czyli pozycja tuż przed i po elemencie zlecenia;
  - test `cloned_episode_steps_identically_and_pos_act_brackets_the_order`;
  - przebudowa przez `maturin develop --release`; poprzednia biblioteka zachowana w `data/rl/tmp/hlsim_before_branch.pyd`.
- **Testy:**
  - Rust 45 / 45;
  - Python `test_rl_env`, `test_rl_handmade_reward`, `test_perf_policy`: 26 / 27;
  - jedyny błąd, `test_row_iteration_not_growing`, dotyczy plików `execdepth_report.py`, `features2.py` i
    `meta_reward_v2.py` i występuje identycznie na czystym c87154a; nowy moduł nie ma iteracji po wierszach.
- **Tożsamości:**
  - obrót zleceń aktora = obrót − obrót SL/TP − obrót likwidacji = `act_fill_notional`;
  - obrót SL/TP = suma wypełnień SL i TP;
  - różnica 0,0 we wszystkich minutach.
- **Czas:** ok. 140–220 s na parę, z czego większość to przebieg aktora; dwa workery; wyniki na D:.
- **Komendy:**
  - `.venv-rl\Scripts\python.exe -m trilevel_v1.rl.b_diag run [--only feb_s37]`;
  - następnie `... b_diag report` z `PYTHONPATH=src`.
