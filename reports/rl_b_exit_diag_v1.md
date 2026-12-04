# ΔE w ocenie B: wyjście, stop i ekspozycja (rl_b_exit_diag_v1)

Ostatni test diagnostyczny na ośmiu zapisanych politykach ΔE (checkpoint 98, pilot ręcznych nagród `c87154a`).
Bez treningów, tylko development, holdout zamknięty. Protokół zapisano przed liczeniem PnL
([protocol.md](rl_b_exit_diag_v1/protocol.md), SHA-256 `cede78da…47d6` w `plan.json`). Jedna poprawka dotyczy tylko
zdarzenia 6 lutego ([protocol_amendment_1.md](rl_b_exit_diag_v1/protocol_amendment_1.md)). Kwoty w USD na rachunku
od 100 USDC. „Netto” = różnica equity w tej samej minucie. „Przed prow.” = różnica netto + różnica prowizji
w horyzoncie.

## Werdykt

1. **Wcześniejsze wyjście nie pomagało systematycznie.**
   - A−B po 240 min: średnia −0,027, mediana +0,074, 229 z 357 replayów dodatnich (163 pozycje).
   - Częściej wygrywa małą kwotą, ale przegrywa średnio przez kilka dużych strat na pozycjach, które później
     zarabiały.
   - Bez lutego s37: −0,012 / +0,006, 82 dodatnie na 160. Maj i czerwiec: −0,044 / −0,039, 41 dodatnich na 96.
   - Hipotetyczne zamknięcie reszty na końcu horyzontu prawie nic nie zmienia (−0,021 / +0,075).
   - Wyjątek: zdarzenie 6 lutego, gdzie zamknięcie ratowało 14,7–44,3 USD w punktach protokołu (do 61,5 na szczycie
     equity, wybranym ex post).
2. **Odsuwanie SL nie pogarszało wyniku w replayach.**
   - Zakaz odsuwania (D−C) obniżał wynik: po 240 min średnio −0,115, 118 dodatnich i 126 ujemnych z 357.
   - Aktor prowadzący SL wypadał lepiej od stałego stopa (C−B): +0,099.
   - W pełnej ocenie B zakaz odsuwania (TIGHTEN ONLY) pogorszył PnL netto w 7 z 8 par. Łącznie −127,6 USD,
     przed prowizjami −22,7; obrót urósł o 233 tys.
   - Maj i czerwiec: −55,2 USD, 0 z 4 par lepszych.
   - Odsuwanie SL było jednak mechanizmem straty 6 lutego. Stop kroczący 120–250 bp od ceny przesunął się 825 razy
     za ceną, która szła przeciw krótkiej pozycji. Utrzymanie stopa z punktów porównania dawało tam +20,0 do +48,8 USD
     (B), a zakaz odsuwania +17,9 do +41,4 USD (D).
3. **Redukcji dużej ekspozycji nie dało się sprawdzić w protokole.**
   - W punktach 30/120/360 min ekspozycja nie przekroczyła 5× ani razu (0 z 360; maksimum 4,78×).
   - Ekspozycja powyżej 5× pojawia się tylko krótko po wejściu, zanim pozycja osiągnie 30 minut.
   - Jedyny przypadek > 5× to dodatkowy punkt 6 lutego (5,04× minutę po wejściu). Redukcja do 3,08× dała tam
     −4,1 USD względem B, choć +11,1 względem faktycznej ścieżki.
   - **Próba = 0**, więc pytania nie da się rozstrzygnąć tym testem.

**Kierunek (odczytanie, decyzja należy do użytkownika): zostawić ΔE i obecne reguły.**
- Zmiana prowadzenia SL na „tylko zacieśnianie” wyraźnie szkodzi w pełnej ocenie, także w maju i czerwcu.
- Wcześniejsze wyjście nie daje systematycznej poprawy.
- Ten test nie dostarcza danych za nagrodą za ograniczanie skrajnej ekspozycji. Strata 6 lutego powstała przy
  ekspozycji 3–5×, a nie skrajnej.

## Kontrole

- Slot 0 z zapisanymi akcjami odtwarza ślad `b_eval_diag_v1` bitowo w 8/8 parach (equity, prowizje, obrót, pozycja).
- Bliźniak B′ = B w każdej minucie każdej gałęzi: 0 rozbieżności (8/8). Sąsiednie sloty C/D w tym czasie zmieniały
  SL.
- Test silnika `sl_tighten_only_blocks_loosening_and_cancel_and_leaves_a_clone_untouched` sprawdza dwie rzeczy:
  - kopia z identycznymi akcjami pozostaje identyczna;
  - przełącznik i zmiany SL w jednym slocie nie zmieniają drugiego.
- Rust: 46/46 testów.
- Pełne B z wyłączonym przełącznikiem odtwarza zapisane B bitowo (kwiecień s37: score, PnL, prowizje, obrót,
  obsunięcie).
- Ponowny przebieg luty s37 po poprawce 1 daje punkty protokołu bitowo równe pierwszemu (2010/2010 wierszy).

## Replaye: liczności

| para | pozycje | punkty | w30 | w120 | w360 | ekspozycja > 5× | pominięte (koniec) 60 / 240 | częściowe CLOSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| luty s37 | 107 | 201 | 107 | 61 | 33 | 0 | 1 / 4 | 0 |
| luty s38 | 16 | 38 | 16 | 13 | 9 | 0 | 1 / 1 | 0 |
| kwiecień s37 | 3 | 9 | 3 | 3 | 3 | 0 | 0 / 0 | 0 |
| kwiecień s38 | 6 | 18 | 6 | 6 | 6 | 0 | 0 / 0 | 0 |
| maj s37 | 3 | 9 | 3 | 3 | 3 | 0 | 0 / 0 | 0 |
| maj s38 | 7 | 21 | 7 | 7 | 7 | 0 | 0 / 0 | 0 |
| czerwiec s37 | 21 | 54 | 21 | 19 | 14 | 0 | 0 / 0 | 0 |
| czerwiec s38 | 4 | 12 | 4 | 4 | 4 | 0 | 0 / 0 | 0 |

Brak wykonalnej redukcji: 0, bo nie było kandydatów do E. Brak hipotetycznego zamknięcia przy kompletnym
horyzoncie: 0. Częściowe wykonanie CLOSE: 0 (A ani zamknięcia hipotetyczne).

## Kontrasty (punkty protokołu; średnia / mediana, liczba dodatnich / ujemnych)

| zbiór | h | kontrast | n | pozycje | netto | +/− | przed prow. | +/− |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 8 par | 60 | A−B | 360 | 165 | −0,004 / +0,020 | 195 / 165 | +0,007 / +0,033 | 211 / 149 |
| 8 par | 60 | C−B | 360 | 165 | +0,012 / 0 | 86 / 64 | +0,006 / 0 | 82 / 68 |
| 8 par | 60 | D−C | 360 | 165 | −0,011 / 0 | 91 / 109 | −0,001 / 0 | 98 / 102 |
| 8 par | 240 | A−B | 357 | 163 | −0,027 / +0,074 | 229 / 128 | −0,021 / +0,075 | 232 / 125 |
| 8 par | 240 | C−B | 357 | 163 | +0,099 / 0 | 123 / 95 | +0,092 / 0 | 117 / 101 |
| 8 par | 240 | D−C | 357 | 163 | −0,115 / 0 | 118 / 126 | −0,106 / 0 | 120 / 124 |
| luty s37 | 240 | A−B | 197 | 104 | −0,039 / +0,080 | 147 / 50 | −0,036 / +0,080 | 149 / 48 |
| luty s37 | 240 | C−B | 197 | 104 | +0,162 / 0 | 89 / 71 | +0,152 / 0 | 86 / 74 |
| luty s37 | 240 | D−C | 197 | 104 | −0,191 / 0 | 91 / 89 | −0,179 / 0 | 92 / 88 |
| bez lutego s37 | 60 | A−B | 160 | 59 | +0,018 / −0,007 | 77 / 83 | +0,030 / +0,008 | 87 / 73 |
| bez lutego s37 | 240 | A−B | 160 | 59 | −0,012 / +0,006 | 82 / 78 | −0,003 / +0,021 | 83 / 77 |
| bez lutego s37 | 240 | C−B | 160 | 59 | +0,021 / 0 | 34 / 24 | +0,017 / 0 | 31 / 27 |
| bez lutego s37 | 240 | D−C | 160 | 59 | −0,021 / 0 | 27 / 37 | −0,016 / 0 | 28 / 36 |
| maj + czerwiec | 240 | A−B | 96 | 35 | −0,044 / −0,039 | 41 / – | −0,032 / −0,032 | 42 / – |
| maj + czerwiec | 240 | C−B | 96 | 35 | −0,008 / 0 | 11 / – | −0,011 / 0 | 10 / – |
| maj + czerwiec | 240 | D−C | 96 | 35 | +0,000 / 0 | 7 / – | +0,002 / 0 | 7 / – |

E−B: n = 0 w protokole. Mediany C−B i D−C wynoszą 0, bo w większości replayów prowadzenie SL nic nie zmienia
przed wyjściem. Różnią się 218 z 357 replayów C−B po 240 min. Wyniki po hipotetycznym zamknięciu reszty
(`d_*_closed`) różnią się od powyższych o ≤ 0,007 średnio. Pełne tabele (per para, per wiek, zamknięte):
`rl_b_exit_diag_v1/tables.json`.

Per para po 240 min, A−B netto (średnia / mediana, dodatnie / n):
- luty s37: −0,039 / +0,080, 147/197;
- luty s38: +0,123 / +0,167, 27/37;
- kwiecień s37: −0,287 / +0,096, 5/9;
- kwiecień s38: +0,014 / +0,062, 9/18;
- maj s37: −0,016 / +0,010, 5/9;
- maj s38: −0,047 / −0,034, 5/21;
- czerwiec s37: −0,071 / −0,119, 23/54;
- czerwiec s38: +0,064 / +0,118, 8/12.

Jak zachowuje się SL w gałęziach (240 min):
- w C aktor odsuwa stop łącznie 25 260 razy;
- w D silnik blokuje 17 586 prób odsunięcia lub anulowania;
- wybicia SL: B 202, C 125, D 275.
- Czerwiec s37 prawie nie używa elementu SL (KEEP), więc C = D.
- Kwiecień s37 i czerwiec s38 naprzemiennie ustawiają i anulują stop.

## Zdarzenie 6 lutego (luty s37)

Pozycja: short −576 lotów (0,00576 BTC), dźwignia 20×.
- Otwarta rewersem 5 lutego o 14:52 przy cenie 70 004, z longa 40×.
- Zamknięta przez SL 6 lutego o 17:27 przy cenie ok. 70 580. Trwała 1596 minut, wynik −5,09 USD netto.
- Equity: 79,9 przy wejściu, szczyt 137,0 (minuta 568), wyjście 74,8. Strata od szczytu ok. 62 USD, w tym 46,8
  w ciągu 6 lutego.
- Ekspozycja 2,5–5,35×; > 5× tylko w pierwszych minutach i w ostatnich ~40 minutach.

Przy wejściu aktor anulował stop. Od drugiej minuty co minutę ustawiał SL od bieżącej ceny: 120 bp do 20:00 5 lutego,
potem 250 bp, w ostatniej godzinie 30 bp. Każdy ruch ceny w górę przesuwał stop dalej (825 przesunięć). Kurs wzrósł
z 63,1 tys. (szczyt equity) do 70,6 tys., a stop szedł za nim z 64,7 do 70,8 tys. Wybił dopiero po zawężeniu do 30 bp.

Oś czasu (co godzinę; pełna minuta po minucie w `feb06_timeline.parquet`):

| czas UTC | cena | SL po decyzji | ekspozycja | equity | PnL pozycji |
|---|---:|---:|---:|---:|---:|
| 02-05 14:52 (wejście) | 70 004 | brak (anulowany) | 5,04 | 79,94 | +0,09 |
| 02-05 15:52 | 68 149 | 68 967 | 4,35 | 90,33 | +10,47 |
| 02-05 17:52 | 66 813 | 67 615 | 3,86 | 99,34 | +19,48 |
| 02-05 20:52 | 63 126 | 64 705 | 2,97 | 121,55 | +41,69 |
| 02-06 00:52 | 63 187 | 64 767 | 3,05 | 119,18 | +39,32 |
| 02-06 05:52 | 66 479 | 68 141 | 3,80 | 100,53 | +20,68 |
| 02-06 10:52 | 65 812 | 67 458 | 3,64 | 104,03 | +24,18 |
| 02-06 14:52 | 68 347 | 70 056 | 4,46 | 88,47 | +8,62 |
| 02-06 16:52 | 69 951 | 70 161 (30 bp) | 5,04 | 80,00 | +0,15 |
| 02-06 17:27 (SL) | 70 579 | 70 791 | 0 | 74,77 | −5,09 |

Gałęzie tej pozycji, equity gałęzi − equity faktyczne w minucie faktycznego wyjścia (horyzont „exit”):

| punkt | ekspozycja | A CLOSE | B stały stop | C aktor SL/TP | D tylko zacieśnianie | E redukcja |
|---|---:|---:|---:|---:|---:|---:|
| w = 1 (poprawka 1) | 5,04 | +4,78 | +15,18 (wyjście przez TP) | +20,75 | +19,11 | +11,10 (do 3,08×) |
| w = 30 | 4,17 | +18,31 | +21,41 | 0 | +17,86 | – |
| w = 120 | 4,39 | +14,71 | +19,99 | 0 | +18,48 | – |
| w = 360 | 3,05 | +44,34 | +48,76 | 0 | +41,40 | – |
| szczyt equity, w = 568 (poprawka 1, ex post) | 2,53 | +61,46 | +49,26 | 0 | +52,72 | – |

Kwoty dla tej jednej pozycji:
- wcześniejsze zamknięcie zmieniało wynik o +14,7 do +44,3 USD (punkty protokołu), do +61,5 na szczycie;
- zachowanie stopa obowiązującego w punkcie: +20,0 do +48,8;
- zakaz odsuwania (D): +17,9 do +41,4;
- ograniczenie ekspozycji: +11,1 względem faktycznej ścieżki, ale −4,1 względem trzymania bez redukcji (B).

Po 60 i 240 minutach te same gałęzie były zwykle stratne względem aktora. Na przykład w = 120, 240 min:
A −29,9, D −26,1. Korzyść pojawia się dopiero przy wyjściu ponad dobę później.

## Pełna ocena B z TIGHTEN ONLY (aktor podejmuje pozostałe decyzje)

| para | PnL B | PnL T | Δ netto | Δ przed prow. | wynik ‰/d B → T | Σ log-wzrostu B → T | maks. obsunięcie B → T | obrót B → T | wybicia SL B → T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| luty s37 | −41,94 | −96,92 | −54,97 | +0,84 | −19,4 → −124,2 | −0,544 → −3,479 | 57,7% → 97,2% | 70 478 → 194 514 | 193 → 531 |
| luty s38 | −7,78 | −24,46 | −16,68 | +2,71 | −2,9 → −10,0 | −0,081 → −0,280 | 10,4% → 27,4% | 2 521 → 45 610 | 15 → 508 |
| kwiecień s37 | −4,15 | −9,58 | −5,44 | −3,07 | −1,4 → −3,4 | −0,042 → −0,101 | 9,4% → 15,8% | 299 → 5 557 | 2 → 39 |
| kwiecień s38 | −2,48 | +2,22 | +4,69 | +5,19 | −0,8 → +0,7 | −0,025 → +0,022 | 5,1% → 1,8% | 277 → 1 389 | 4 → 22 |
| maj s37 | +2,73 | −5,41 | −8,14 | −2,81 | +0,9 → −1,9 | +0,027 → −0,056 | 3,3% → 6,7% | 126 → 11 971 | 1 → 166 |
| maj s38 | −0,89 | −5,53 | −4,64 | −0,22 | −0,3 → −1,9 | −0,009 → −0,057 | 3,3% → 6,5% | 303 → 10 136 | 4 → 168 |
| czerwiec s37 | +10,98 | +10,48 | −0,50 | −0,74 | +3,5 → +3,3 | +0,104 → +0,100 | 6,0% → 6,3% | 7 467 → 6 932 | 25 → 20 |
| czerwiec s38 | +10,33 | −31,58 | −41,91 | −24,63 | +3,3 → −12,6 | +0,098 → −0,379 | 3,1% → 33,6% | 458 → 38 876 | 3 → 131 |

| zbiór | Δ netto | Δ przed prow. | Δ Σ log-wzrostu | Δ obrotu | lepsze pary |
|---|---:|---:|---:|---:|---:|
| 8 par | −127,59 | −22,72 | −3,759 | +233 056 | 1 / 8 |
| bez lutego s37 | −72,62 | −23,56 | −0,824 | +109 020 | 1 / 7 |
| maj + czerwiec | −55,20 | −28,40 | −0,613 | +59 561 | 0 / 4 |

Mechanizm: zablokowane odsunięcia i anulowania sprawiają, że SL wybija dużo częściej. Aktor otwiera wtedy kolejne
pozycje, więc rośnie obrót i prowizje. W lutym wynik przed prowizjami nieznacznie się poprawia (+0,8 / +2,7),
ale netto spada. Żaden rachunek nie został wyczerpany.

## Ograniczenia

- Próby są małe poza lutym s37: 3–7 pozycji w kwietniu i maju, 4 w czerwcu s38. Kontrasty mają długie ogony,
  a średnie i mediany często mają przeciwne znaki.
- „Odsunięcie SL” w gałęziach liczone jest względem ostatniego poziomu stopa pozycji, także po jego anulowaniu.
- E porównuje tylko zlecenia przeciwnej strony przy bieżącej dźwigni. Ekspozycja po wykonaniu jest liczona
  po minucie decyzji.
- Punkt szczytu equity 6 lutego jest wybrany ex post i jest górną granicą korzyści, a nie regułą.
- Silnik: nowy przełącznik diagnostyczny `HlEnv.set_sl_tighten_only` i pola `sl_px_pre` / `sl_px_post` /
  `sl_px_end` / `sl_block`. Przy wyłączonym przełączniku wyniki są bez zmian (kontrole wyżej).

## Pliki

- Kod: `src/trilevel_v1/rl/exit_diag.py`, `exit_diag_report.py`; silnik `rust/hlsim/src/{engine,lib,tests}.rs`.
- Wyniki w `data/rl/runs/b_exit_diag_v1/`:
  - `replays_all.parquet` (wiersz = punkt × horyzont × gałąź), `replays_wide.parquet`, `contrasts_all.parquet`;
  - `pairs/<para>/actor_path.parquet` (ścieżka aktora z poziomami SL);
  - `feb06_timeline.parquet`;
  - `tighten/<para>/{decisions.parquet,summary.json}`;
  - `pairs_v0/feb_s37` (przebieg sprzed poprawki 1).
- Komendy (`.venv-rl`, `PYTHONPATH=src`): `python -m trilevel_v1.rl.exit_diag plan | run | tighten | report`.
