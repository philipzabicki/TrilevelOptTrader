# Czy wynik JAN i MIX zależy od sposobu oceny polityki? (rl_eval_mode_v1, 2026-11-25)

Zamrożone polityki pilota v2 (commit `266b521`, checkpoint 98 = 6 M decyzji) dla nagród ΔE, JAN i MIX, seedy treningu 37 i 38, miesiące luty, kwiecień, maj i czerwiec 2026. Bez ponownego treningu PPO i sieci nagrody. Holdout od 2026-08-01 pozostał zamknięty. Plan: `configs/rl_eval_mode_v1.json` oraz `reports/rl_eval_mode_v1/plan.json`, zapisany przed pierwszym przebiegiem. Wyniki: `data/rl/runs/eval_mode_v1/` i `reports/rl_eval_mode_v1/table.json`.

## Wynik

1. **Odtworzenie:** wszystkie 24 zapisane oceny ciągłe deterministyczne (B) odtwarzają się dokładnie, wynik i PnL co do bitu. Odtworzenie przebiega we wspólnym batchu z 8 slotami stochastycznymi, więc batchowanie nie zmienia decyzji. Rozbieżności nie było, nie było też czego wyjaśniać.
2. **Ocena zbliżona do fazy meta (C: losowanie akcji, reset co 4 h) nie przywraca przewagi zamrożonej nagrodzie MIX.**
   - Średnio MIX przegrywa w C z ΔE i z JAN w 8 z 8 par miesiąc × seed i jest ostatni w każdej z nich.
   - W sparowanych seedach losowania MIX wygrywa z ΔE w 3 z 64 przypadków, a z JAN w 8 z 64.
   - Maj: MIX−ΔE wynosi −30,8 i −30,6‰ dziennie, MIX−JAN −26,2 i −38,5‰.
   - Czerwiec: MIX−ΔE wynosi −186,1 i −80,4‰, MIX−JAN −136,7 i −68,5‰.
3. **Nie ma przypadku „MIX lepszy w C, a traci w B”.** MIX przegrywa w obu warunkach, więc nie trzeba rozstrzygać między wpływem wyboru akcji a prowadzenia rachunku.
   - Jedyne pary, w których MIX nie jest za kimś, to:
     - A, maj s37: remis z ΔE, −0,32 wobec −0,33‰, MIX formalnie pierwszy;
     - D, kwiecień s38 i czerwiec s38: MIX przed JAN.
   - Te ostatnie wynikają z tego, że JAN przy losowaniu sam traci najwięcej: w czerwcu s38 jeden rachunek wyczerpany, obrót 607 tys. USD.
   - Z ΔE MIX nie wygrywa średnio w żadnym warunku ani parze, poza tym remisem.
4. **Nadmiarowy obrót MIX nie bierze się ze sposobu oceny.**
   - Jest już przy deterministycznym wyborze akcji:
     - w B w 8 z 8 par (3–185 razy więcej niż ΔE);
     - w A w 7 z 8 par (3–13 razy).
   - Losowanie mnoży obrót wszystkich polityk:
     - przy resetach C/A: ΔE ×3–37, JAN ×2–15, MIX ×3–13;
     - na rachunku ciągłym D/B: JAN do ×4753, bo w B JAN prawie nie handluje.
   - W D MIX ma największy obrót tylko w 3 z 8 par. Jego rachunki często się wyczerpują (21 z 64) i po wyczerpaniu przestają handlować.
5. **Wpływ losowania akcji (A→C, B→D):** dzienny wynik spada u wszystkich nagród, prawie zawsze o kilkadziesiąt do kilkuset ‰.
   - Wyjątkiem jest JAN, czerwiec s37 w resetach: +42,8‰, bo deterministyczny JAN w A otwiera duże shorty (ekspozycja −6,9) i traci −138‰.
   - Przy resetach MIX traci najwięcej w 7 z 8 par.
   - Ranking pod wpływem losowania zmienia się, ale nie na korzyść MIX. W C ΔE wychodzi na pierwsze miejsce w 7 z 8 par (w B w 2 z 8), a MIX jest ostatni w 8 z 8.
6. **Wpływ resetów (A↔B, C↔D):**
   - Przy deterministycznym wyborze rachunek ciągły daje wynik wyższy lub równy w prawie każdej parze (B−A > 0 w 21 z 24 przypadków). Resety wymuszają nowe wejście i opłatę w każdym oknie.
   - Przy losowaniu D jest wyższe od C dla MIX we wszystkich 8 parach, bo resety zatrzymują narastanie strat.
   - W D częste są wyczerpania: MIX 21 z 64, JAN 8, ΔE 4. W A i B nie wyczerpał się żaden rachunek, w C jeden (JAN).
   - Ranking MIX nie poprawia się przy żadnej zmianie rachunku.

**Wniosek:** gorszy wynik MIX nie jest artefaktem oceny ciągłej i deterministycznej. W ocenie najbliższej fazie meta MIX przegrywa jeszcze wyraźniej. Ten test używa gotowych polityk, więc nie rozstrzyga wpływu jednego próbnego kroku aktora podczas meta-uczenia.

## Jak liczono

**Warunki:**
- **A:** deterministyczny wybór akcji, reset co 4 h.
- **B:** deterministyczny wybór akcji, rachunek ciągły; to dotychczasowa ocena transferu.
- **C:** stochastyczny wybór akcji, reset co 4 h.
- **D:** stochastyczny wybór akcji, rachunek ciągły.

**Wspólne zasady:**
- **Minuty rynku:** we wszystkich warunkach te same, czyli istniejące ciągłe odcinki miesięcy z oceny transferu. Luty ma 168 okien 4 h, pozostałe miesiące po 180. Maj ma dwa odcinki: 174 + 6 okien, z luką z oceny v2.
- **Model wykonania:** taker `central`, koszty, funding, wycena `mtm_v2`, `data_limit_continue` oraz zasady wyczerpania bez zmian.
- **Resety (A, C):** każde okno to nowy rachunek od 100 USDC bez pozycji.
- **Rachunek ciągły (B, D):** kapitał, pozycja, dźwignia i SL/TP przechodzą przez granice okien w obrębie odcinka.

**Wybór akcji:**
- **Deterministyczny:** moda każdego elementu akcji, tak jak w `hpo_eval.run_segment`.
- **Stochastyczny:** 8 powtórzeń z seedami losowania 7301 + powtórzenie, oddzielnymi od seedów treningu. Uniformy są wspólne dla ΔE, JAN i MIX oraz dla C i D przy tej samej minucie rynku.
- Losowanie odwraca dystrybuantę każdego zamaskowanego rozkładu aktora (zlecenie, dźwignia, SL, TP), z istniejącymi maskami. Element zamaskowany nigdy nie zostaje wylosowany.

**Wynik i agregacja:**
- **Wynik dzienny:** w A i C suma log-zwrotów okien podzielona przez łączny czas replayu; w B i D `hpo_eval.block_score`.
- **FLAT:** wynik 0 w każdym warunku, potwierdzony bazą FLAT pilota v2: wynik 0, PnL 0, prowizje 0.
- **Wyczerpania:**
  - B, D: wyczerpany rachunek daje ln(1/100)/dni, tak jak dotychczas.
  - A, C: wyczerpany rachunek 4 h wnosi ln(1/100) za swoje okno, z tym samym progiem co miara zewnętrzna fazy meta.
  - Wyczerpane rachunki zostają w agregacji i są liczone w tabelach.

## Wybory techniczne wykonawcy (zapisane w planie przed startem; nie strojone)

To nie są decyzje użytkownika.

- **Wyrównanie okien:** okna zaczynają się od początku odcinka, a wszystkie odcinki zaczynają się o 00:00 UTC.
- **Końcówki krótsze niż 4 h:** byłyby osobnym, krótszym rachunkiem od 100 USDC, zawsze z tymi samymi minutami we wszystkich warunkach. W tych miesiącach takie końcówki nie wystąpiły, bo odcinki są pełnymi dobami.
- **Losowanie:** przez odwrotną dystrybuantę ze wspólnymi uniformami, a nie wbudowanym losowaniem torch. Rozkład jest ten sam, a wspólne liczby losowe pozwalają sparować porównania między nagrodami.
- **Kara za wyczerpanie przy resetach:** dotyczy tylko okna, w którym rachunek się wyczerpał (próg ln 0,01). Przy rachunku ciągłym wyczerpanie zeruje cały miesiąc, zgodnie z dotychczasową regułą.
- **Batch:** jeden batch silnika na agenta i odcinek, z jednym wywołaniem aktora na krok. Ślot deterministyczny w B odtworzył zapisane oceny co do bitu.
- **Czas:** ok. 225 s na agenta, 2 workery, łącznie ok. 50 min.

## Tabele

Wynik dzienny podano jako ln-wzrost ×1000 (‰ dziennie).

### Odtworzenie zapisanej oceny (B)

| agent | zapisany wynik | odtworzony | PnL zapisany | PnL odtworzony | równe |
|---|---:|---:|---:|---:|:-:|
| ΔE luty s37 | -0.01941982 | -0.01941982 | −41,9436 | −41,9436 | tak |
| ΔE luty s38 | -0.00289322 | -0.00289322 | −7,7816 | −7,7816 | tak |
| ΔE kwiecień s37 | -0.00141243 | -0.00141243 | −4,1488 | −4,1488 | tak |
| ΔE kwiecień s38 | -0.00083573 | -0.00083573 | −2,4760 | −2,4760 | tak |
| ΔE maj s37 | 0.00089808 | 0.00089808 | 2,7290 | 2,7290 | tak |
| ΔE maj s38 | -0.00029640 | -0.00029640 | −0,8860 | −0,8860 | tak |
| ΔE czerwiec s37 | 0.00347357 | 0.00347357 | 10,9830 | 10,9830 | tak |
| ΔE czerwiec s38 | 0.00327827 | 0.00327827 | 10,3347 | 10,3347 | tak |
| JAN luty s37 | 0.00620037 | 0.00620037 | 18,9592 | 18,9592 | tak |
| JAN luty s38 | 0.01197369 | 0.01197369 | 39,8308 | 39,8308 | tak |
| JAN kwiecień s37 | -0.00426456 | -0.00426456 | −12,0091 | −12,0091 | tak |
| JAN kwiecień s38 | -0.00426456 | -0.00426456 | −12,0091 | −12,0091 | tak |
| JAN maj s37 | 0.00138507 | 0.00138507 | 4,2323 | 4,2323 | tak |
| JAN maj s38 | 0.00138507 | 0.00138507 | 4,2323 | 4,2323 | tak |
| JAN czerwiec s37 | 0.00634389 | 0.00634389 | 20,9633 | 20,9633 | tak |
| JAN czerwiec s38 | 0.01402966 | 0.01402966 | 52,3316 | 52,3316 | tak |
| MIX luty s37 | -0.06667067 | -0.06667067 | −84,5379 | −84,5379 | tak |
| MIX luty s38 | -0.00751120 | -0.00751120 | −18,9670 | −18,9670 | tak |
| MIX kwiecień s37 | -0.00207840 | -0.00207840 | −6,0448 | −6,0448 | tak |
| MIX kwiecień s38 | -0.00642541 | -0.00642541 | −17,5322 | −17,5322 | tak |
| MIX maj s37 | 0.00083985 | 0.00083985 | 2,5446 | 2,5446 | tak |
| MIX maj s38 | -0.00082620 | -0.00082620 | −2,4405 | −2,4405 | tak |
| MIX czerwiec s37 | -0.02516300 | -0.02516300 | −52,9938 | −52,9938 | tak |
| MIX czerwiec s38 | 0.00004132 | 0.00004132 | 0,1240 | 0,1240 | tak |

### Dzienny log-wzrost netto względem FLAT (×1000), cztery warunki

C i D: średnia z 8 seedów losowania (odchylenie standardowe; min…max). FLAT = 0 w każdym warunku.

| miesiąc | seed | nagroda | A det. + reset | B det. + ciągły | C stoch. + reset | D stoch. + ciągły |
|---|---|---|---:|---:|---:|---:|
| luty | 37 | ΔE | −34,27 | −19,42 | −116,67 (32,29; −148,97…−46,90) | −113,33 (54,88; −164,47…−54,79) |
| luty | 37 | JAN | −32,77 | 6,20 | −202,32 (40,41; −253,90…−133,54) | −153,90 (15,79; −164,47…−128,31) |
| luty | 37 | MIX | −107,59 | −66,67 | −423,70 (73,67; −545,75…−345,88) | −164,47 (0,00; −164,47…−164,47) |
| luty | 38 | ΔE | −2,04 | −2,89 | −71,81 (35,35; −140,72…−28,34) | −75,99 (43,23; −121,40…−0,86) |
| luty | 38 | JAN | 8,11 | 11,97 | −102,58 (55,14; −181,05…−9,48) | −62,90 (25,33; −100,33…−25,74) |
| luty | 38 | MIX | −18,51 | −7,51 | −117,26 (58,37; −233,37…−43,83) | −112,36 (62,58; −164,47…−12,65) |
| kwiecień | 37 | ΔE | −3,89 | −1,41 | −37,35 (8,50; −54,37…−28,82) | −45,20 (11,20; −59,92…−34,18) |
| kwiecień | 37 | JAN | −45,83 | −4,26 | −86,96 (19,38; −109,96…−57,10) | −70,37 (39,04; −153,51…−28,50) |
| kwiecień | 37 | MIX | −10,96 | −2,08 | −115,15 (27,75; −174,95…−78,81) | −99,47 (52,61; −153,51…−18,72) |
| kwiecień | 38 | ΔE | −0,65 | −0,84 | −8,08 (4,45; −16,03…−0,82) | −3,32 (2,04; −6,37…0,19) |
| kwiecień | 38 | JAN | −9,21 | −4,26 | −57,81 (21,15; −89,58…−24,49) | −43,45 (17,36; −69,49…−20,39) |
| kwiecień | 38 | MIX | −18,73 | −6,43 | −100,10 (23,74; −137,92…−69,67) | −40,01 (24,48; −87,01…−15,70) |
| maj | 37 | ΔE | −0,33 | 0,90 | −14,60 (4,92; −20,11…−5,22) | −18,74 (7,56; −29,83…−8,01) |
| maj | 37 | JAN | −1,82 | 1,39 | −19,21 (14,17; −45,78…0,12) | −3,86 (16,66; −24,11…15,67) |
| maj | 37 | MIX | −0,32 | 0,84 | −45,37 (17,27; −70,28…−22,93) | −29,75 (19,64; −67,07…−8,53) |
| maj | 38 | ΔE | −1,48 | −0,30 | −19,02 (5,70; −28,81…−11,27) | −17,10 (6,91; −28,47…−10,75) |
| maj | 38 | JAN | 0,23 | 1,39 | −11,05 (23,68; −46,21…17,93) | −13,23 (15,66; −48,16…3,16) |
| maj | 38 | MIX | −3,12 | −0,83 | −49,58 (16,57; −85,01…−32,58) | −19,89 (12,52; −37,78…−4,93) |
| czerwiec | 37 | ΔE | −13,48 | 3,47 | −45,70 (25,58; −95,63…−17,67) | −29,86 (25,15; −67,52…2,69) |
| czerwiec | 37 | JAN | −137,96 | 6,34 | −95,13 (79,02; −221,75…12,19) | −47,16 (54,56; −153,51…16,95) |
| czerwiec | 37 | MIX | −50,47 | −25,16 | −231,84 (38,29; −288,14…−153,73) | −141,34 (24,11; −153,51…−88,75) |
| czerwiec | 38 | ΔE | 1,61 | 3,28 | −32,54 (17,19; −60,36…−11,56) | −23,66 (18,57; −55,27…−1,64) |
| czerwiec | 38 | JAN | 14,54 | 14,03 | −44,41 (53,70; −84,89…77,47) | −73,05 (56,95; −153,51…−3,44) |
| czerwiec | 38 | MIX | −4,99 | 0,04 | −112,90 (29,01; −157,06…−74,48) | −45,57 (47,73; −153,51…7,81) |

### Obrót, prowizje, ekspozycja, PnL i wyczerpane rachunki

Obrót i prowizje: suma w miesiącu (A i C: po wszystkich rachunkach 4 h). PnL: A i C średnio na rachunek 4 h, B i D wynik ciągłego rachunku. Wyczerpane: A liczba rachunków 4 h (z 168–180), C suma po 8 seedach; B 0/1, D suma po 8 seedach. C i D pozostałe kolumny = średnia z 8 seedów.

| miesiąc | seed | nagroda | warunek | obrót USD | prowizje USD | ekspozycja ze znakiem | PnL USDC | wyczerpane |
|---|---|---|---|---:|---:|---:|---:|---:|
| luty | 37 | ΔE | A | 173 441 | 78,05 | −0,387 | −0,496 | 0 |
| luty | 37 | ΔE | B | 70 478 | 31,72 | −0,468 | −41,944 | 0 |
| luty | 37 | ΔE | C | 565 972 | 254,69 | −2,718 | −1,514 | 0 |
| luty | 37 | ΔE | D | 224 177 | 100,88 | −3,618 | −90,602 | 4 |
| luty | 37 | JAN | A | 81 222 | 36,55 | −3,876 | −0,384 | 0 |
| luty | 37 | JAN | B | 126 | 0,06 | −0,962 | 18,959 | 0 |
| luty | 37 | JAN | C | 794 490 | 357,52 | −8,938 | −1,517 | 0 |
| luty | 37 | JAN | D | 369 654 | 166,34 | −9,496 | −98,529 | 5 |
| luty | 37 | MIX | A | 596 042 | 268,22 | −2,561 | −1,482 | 0 |
| luty | 37 | MIX | B | 237 495 | 106,87 | −2,040 | −84,538 | 0 |
| luty | 37 | MIX | C | 1 996 326 | 898,35 | −5,878 | −5,497 | 0 |
| luty | 37 | MIX | D | 279 421 | 125,74 | −5,091 | −99,048 | 8 |
| luty | 38 | ΔE | A | 9 658 | 4,35 | 0,184 | −0,032 | 0 |
| luty | 38 | ΔE | B | 2 521 | 1,13 | 0,363 | −7,782 | 0 |
| luty | 38 | ΔE | C | 358 590 | 161,37 | −1,203 | −1,044 | 0 |
| luty | 38 | ΔE | D | 190 786 | 85,85 | −0,983 | −76,463 | 0 |
| luty | 38 | JAN | A | 30 138 | 13,56 | −1,206 | 0,202 | 0 |
| luty | 38 | JAN | B | 300 | 0,14 | −1,988 | 39,831 | 0 |
| luty | 38 | JAN | C | 437 023 | 196,66 | −6,232 | −0,596 | 0 |
| luty | 38 | JAN | D | 225 537 | 101,49 | −4,934 | −78,626 | 0 |
| luty | 38 | MIX | A | 103 400 | 46,53 | −1,447 | −0,268 | 0 |
| luty | 38 | MIX | B | 60 425 | 27,19 | −0,980 | −18,967 | 0 |
| luty | 38 | MIX | C | 606 477 | 272,91 | −3,205 | −1,471 | 0 |
| luty | 38 | MIX | D | 211 883 | 95,35 | −3,823 | −84,262 | 3 |
| kwiecień | 37 | ΔE | A | 6 558 | 2,95 | −0,338 | −0,063 | 0 |
| kwiecień | 37 | ΔE | B | 299 | 0,13 | −0,575 | −4,149 | 0 |
| kwiecień | 37 | ΔE | C | 198 158 | 89,17 | −2,316 | −0,578 | 0 |
| kwiecień | 37 | ΔE | D | 95 083 | 42,79 | −2,855 | −72,998 | 0 |
| kwiecień | 37 | JAN | A | 107 732 | 48,48 | −1,135 | −0,678 | 0 |
| kwiecień | 37 | JAN | B | 101 | 0,05 | −1,187 | −12,009 | 0 |
| kwiecień | 37 | JAN | C | 275 957 | 124,18 | −5,096 | −1,147 | 0 |
| kwiecień | 37 | JAN | D | 72 521 | 32,63 | −6,477 | −81,718 | 1 |
| kwiecień | 37 | MIX | A | 47 691 | 21,46 | −0,950 | −0,179 | 0 |
| kwiecień | 37 | MIX | B | 9 390 | 4,23 | −1,193 | −6,045 | 0 |
| kwiecień | 37 | MIX | C | 627 666 | 282,45 | −3,455 | −1,693 | 0 |
| kwiecień | 37 | MIX | D | 139 830 | 62,92 | −4,556 | −86,640 | 3 |
| kwiecień | 38 | ΔE | A | 3 602 | 1,62 | −0,031 | −0,011 | 0 |
| kwiecień | 38 | ΔE | B | 277 | 0,12 | −0,231 | −2,476 | 0 |
| kwiecień | 38 | ΔE | C | 58 873 | 26,49 | 0,424 | −0,128 | 0 |
| kwiecień | 38 | ΔE | D | 40 234 | 18,11 | 0,681 | −9,338 | 0 |
| kwiecień | 38 | JAN | A | 37 783 | 17,00 | −1,265 | −0,148 | 0 |
| kwiecień | 38 | JAN | B | 101 | 0,05 | −1,187 | −12,009 | 0 |
| kwiecień | 38 | JAN | C | 204 741 | 92,13 | −4,277 | −0,727 | 0 |
| kwiecień | 38 | JAN | D | 52 881 | 23,80 | −4,017 | −69,574 | 0 |
| kwiecień | 38 | MIX | A | 46 706 | 21,02 | −1,390 | −0,287 | 0 |
| kwiecień | 38 | MIX | B | 6 149 | 2,77 | −0,994 | −17,532 | 0 |
| kwiecień | 38 | MIX | C | 360 622 | 162,28 | −3,145 | −1,363 | 0 |
| kwiecień | 38 | MIX | D | 109 527 | 49,29 | −2,808 | −63,635 | 0 |
| maj | 37 | ΔE | A | 5 994 | 2,70 | −0,303 | −0,005 | 0 |
| maj | 37 | ΔE | B | 126 | 0,06 | −0,473 | 2,729 | 0 |
| maj | 37 | ΔE | C | 124 014 | 55,81 | −2,410 | −0,201 | 0 |
| maj | 37 | ΔE | D | 74 546 | 33,55 | −3,854 | −41,854 | 0 |
| maj | 37 | JAN | A | 21 704 | 9,77 | −1,152 | −0,026 | 0 |
| maj | 37 | JAN | B | 201 | 0,09 | −1,062 | 4,232 | 0 |
| maj | 37 | JAN | C | 149 163 | 67,12 | −3,888 | −0,146 | 0 |
| maj | 37 | JAN | D | 49 115 | 22,10 | −3,327 | −1,073 | 0 |
| maj | 37 | MIX | A | 40 353 | 18,16 | −1,040 | −0,002 | 0 |
| maj | 37 | MIX | B | 6 085 | 2,74 | −1,044 | 2,545 | 0 |
| maj | 37 | MIX | C | 266 162 | 119,77 | −2,435 | −0,659 | 0 |
| maj | 37 | MIX | D | 59 089 | 26,59 | −3,098 | −53,933 | 0 |
| maj | 38 | ΔE | A | 5 090 | 2,29 | 0,200 | −0,024 | 0 |
| maj | 38 | ΔE | B | 303 | 0,14 | 0,252 | −0,886 | 0 |
| maj | 38 | ΔE | C | 89 339 | 40,20 | 1,509 | −0,303 | 0 |
| maj | 38 | ΔE | D | 60 121 | 27,05 | 2,352 | −39,492 | 0 |
| maj | 38 | JAN | A | 24 755 | 11,14 | −1,138 | 0,008 | 0 |
| maj | 38 | JAN | B | 201 | 0,09 | −1,062 | 4,232 | 0 |
| maj | 38 | JAN | C | 105 331 | 47,40 | −3,530 | −0,012 | 0 |
| maj | 38 | JAN | D | 24 976 | 11,24 | −3,230 | −27,249 | 0 |
| maj | 38 | MIX | A | 39 600 | 17,82 | −1,060 | −0,049 | 0 |
| maj | 38 | MIX | B | 12 365 | 5,56 | −1,031 | −2,440 | 0 |
| maj | 38 | MIX | C | 376 046 | 169,22 | −3,094 | −0,742 | 0 |
| maj | 38 | MIX | D | 78 750 | 35,44 | −2,440 | −42,465 | 0 |
| czerwiec | 37 | ΔE | A | 54 259 | 24,42 | −0,360 | −0,211 | 0 |
| czerwiec | 37 | ΔE | B | 7 467 | 3,36 | −0,408 | 10,983 | 0 |
| czerwiec | 37 | ΔE | C | 310 518 | 139,73 | −2,229 | −0,630 | 0 |
| czerwiec | 37 | ΔE | D | 221 011 | 99,45 | −2,679 | −49,502 | 0 |
| czerwiec | 37 | JAN | A | 270 177 | 121,58 | −6,862 | −0,287 | 0 |
| czerwiec | 37 | JAN | B | 101 | 0,05 | −0,760 | 20,963 | 0 |
| czerwiec | 37 | JAN | C | 545 367 | 245,42 | −6,692 | −0,295 | 1 |
| czerwiec | 37 | JAN | D | 479 667 | 215,85 | −5,570 | −48,024 | 1 |
| czerwiec | 37 | MIX | A | 473 381 | 213,02 | −1,258 | −0,806 | 0 |
| czerwiec | 37 | MIX | B | 176 790 | 79,56 | −0,596 | −52,994 | 0 |
| czerwiec | 37 | MIX | C | 1 622 035 | 729,92 | −4,716 | −3,314 | 0 |
| czerwiec | 37 | MIX | D | 441 816 | 198,82 | −7,484 | −98,067 | 6 |
| czerwiec | 38 | ΔE | A | 19 319 | 8,69 | 0,329 | 0,032 | 0 |
| czerwiec | 38 | ΔE | B | 458 | 0,21 | −0,342 | 10,335 | 0 |
| czerwiec | 38 | ΔE | C | 269 295 | 121,18 | −0,999 | −0,471 | 0 |
| czerwiec | 38 | ΔE | D | 170 041 | 76,52 | −1,313 | −44,621 | 0 |
| czerwiec | 38 | JAN | A | 47 011 | 21,16 | −1,801 | 0,282 | 0 |
| czerwiec | 38 | JAN | B | 252 | 0,11 | −1,606 | 52,332 | 0 |
| czerwiec | 38 | JAN | C | 530 805 | 238,86 | −7,296 | 0,173 | 0 |
| czerwiec | 38 | JAN | D | 607 103 | 273,20 | −8,541 | −69,480 | 1 |
| czerwiec | 38 | MIX | A | 110 305 | 49,64 | −1,152 | −0,070 | 0 |
| czerwiec | 38 | MIX | B | 84 542 | 38,04 | −1,280 | 0,124 | 0 |
| czerwiec | 38 | MIX | C | 642 635 | 289,19 | −3,648 | −1,518 | 0 |
| czerwiec | 38 | MIX | D | 268 444 | 120,80 | −3,342 | −57,294 | 1 |

### MIX−ΔE i MIX−JAN (dzienny log-wzrost ×1000; C i D: średnia sparowanych różnic, w nawiasie liczba seedów losowania z przewagą MIX z 8)

| miesiąc | seed | A MIX−ΔE | A MIX−JAN | B MIX−ΔE | B MIX−JAN | C MIX−ΔE | C MIX−JAN | D MIX−ΔE | D MIX−JAN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| luty | 37 | −73,32 | −74,81 | −47,25 | −72,87 | −307,03 (0) | −221,38 (0) | −51,14 (0) | −10,57 (0) |
| luty | 38 | −16,48 | −26,63 | −4,62 | −19,48 | −45,45 (3) | −14,68 (3) | −36,37 (3) | −49,46 (1) |
| kwiecień | 37 | −7,07 | 34,87 | −0,67 | 2,19 | −77,80 (0) | −28,19 (2) | −54,27 (2) | −29,11 (2) |
| kwiecień | 38 | −18,09 | −9,53 | −5,59 | −2,16 | −92,02 (0) | −42,29 (1) | −36,69 (0) | 3,44 (6) |
| maj | 37 | 0,00 | 1,50 | −0,06 | −0,55 | −30,77 (0) | −26,16 (2) | −11,01 (3) | −25,89 (1) |
| maj | 38 | −1,64 | −3,35 | −0,53 | −2,21 | −30,55 (0) | −38,53 (0) | −2,79 (4) | −6,65 (2) |
| czerwiec | 37 | −36,99 | 87,50 | −28,64 | −31,51 | −186,14 (0) | −136,71 (0) | −111,48 (0) | −94,18 (1) |
| czerwiec | 38 | −6,59 | −19,53 | −3,24 | −13,99 | −80,36 (0) | −68,49 (0) | −21,91 (3) | 27,48 (5) |

### Różnica obrotu MIX−ΔE i MIX−JAN (USD w miesiącu; C i D średnio)

| miesiąc | seed | A MIX−ΔE | A MIX−JAN | B MIX−ΔE | B MIX−JAN | C MIX−ΔE | C MIX−JAN | D MIX−ΔE | D MIX−JAN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| luty | 37 | 422 601 | 514 820 | 167 016 | 237 369 | 1 430 354 | 1 201 836 | 55 244 | −90 233 |
| luty | 38 | 93 742 | 73 262 | 57 904 | 60 125 | 247 887 | 169 453 | 21 098 | −13 653 |
| kwiecień | 37 | 41 132 | −60 041 | 9 092 | 9 289 | 429 508 | 351 709 | 44 747 | 67 309 |
| kwiecień | 38 | 43 104 | 8 923 | 5 872 | 6 048 | 301 749 | 155 881 | 69 293 | 56 646 |
| maj | 37 | 34 359 | 18 649 | 5 959 | 5 884 | 142 147 | 116 999 | −15 456 | 9 975 |
| maj | 38 | 34 510 | 14 845 | 12 062 | 12 164 | 286 707 | 270 714 | 18 629 | 53 774 |
| czerwiec | 37 | 419 121 | 203 204 | 169 323 | 176 689 | 1 311 517 | 1 076 668 | 220 806 | −37 851 |
| czerwiec | 38 | 90 987 | 63 294 | 84 084 | 84 290 | 373 340 | 111 830 | 98 402 | −338 659 |

### Kolejność nagród w każdym warunku (od najlepszej)

| miesiąc | seed | A | B | C | D |
|---|---|---|---|---|---|
| luty | 37 | JAN > ΔE > MIX | JAN > ΔE > MIX | ΔE > JAN > MIX | ΔE > JAN > MIX |
| luty | 38 | JAN > ΔE > MIX | JAN > ΔE > MIX | ΔE > JAN > MIX | JAN > ΔE > MIX |
| kwiecień | 37 | ΔE > MIX > JAN | ΔE > MIX > JAN | ΔE > JAN > MIX | ΔE > JAN > MIX |
| kwiecień | 38 | ΔE > JAN > MIX | ΔE > JAN > MIX | ΔE > JAN > MIX | ΔE > MIX > JAN |
| maj | 37 | MIX > ΔE > JAN | JAN > ΔE > MIX | ΔE > JAN > MIX | JAN > ΔE > MIX |
| maj | 38 | JAN > ΔE > MIX | JAN > ΔE > MIX | JAN > ΔE > MIX | JAN > ΔE > MIX |
| czerwiec | 37 | ΔE > MIX > JAN | JAN > ΔE > MIX | ΔE > JAN > MIX | ΔE > JAN > MIX |
| czerwiec | 38 | JAN > ΔE > MIX | JAN > ΔE > MIX | ΔE > JAN > MIX | ΔE > MIX > JAN |

### Wpływ losowania akcji i resetów (dzienny log-wzrost ×1000; obrót jako krotność)

| miesiąc | seed | nagroda | C−A | D−B | B−A | D−C | obrót C/A | obrót D/B |
|---|---|---|---:|---:|---:|---:|---:|---:|
| luty | 37 | ΔE | −82,41 | −93,91 | 14,85 | 3,34 | 3,3 | 3,2 |
| luty | 37 | JAN | −169,54 | −160,10 | 38,97 | 48,42 | 9,8 | 2 934,6 |
| luty | 37 | MIX | −316,12 | −97,80 | 40,92 | 259,23 | 3,3 | 1,2 |
| luty | 38 | ΔE | −69,77 | −73,10 | −0,86 | −4,18 | 37,1 | 75,7 |
| luty | 38 | JAN | −110,70 | −74,87 | 3,86 | 39,68 | 14,5 | 751,8 |
| luty | 38 | MIX | −98,75 | −104,85 | 11,00 | 4,90 | 5,9 | 3,5 |
| kwiecień | 37 | ΔE | −33,46 | −43,79 | 2,48 | −7,85 | 30,2 | 318,4 |
| kwiecień | 37 | JAN | −41,13 | −66,10 | 41,56 | 16,59 | 2,6 | 718,0 |
| kwiecień | 37 | MIX | −104,19 | −97,39 | 8,88 | 15,68 | 13,2 | 14,9 |
| kwiecień | 38 | ΔE | −7,43 | −2,49 | −0,19 | 4,75 | 16,3 | 145,2 |
| kwiecień | 38 | JAN | −48,60 | −39,19 | 4,94 | 14,35 | 5,4 | 523,6 |
| kwiecień | 38 | MIX | −81,37 | −33,58 | 12,31 | 60,09 | 7,7 | 17,8 |
| maj | 37 | ΔE | −14,27 | −19,64 | 1,22 | −4,14 | 20,7 | 590,8 |
| maj | 37 | JAN | −17,39 | −5,24 | 3,21 | 15,36 | 6,9 | 244,2 |
| maj | 37 | MIX | −45,05 | −30,59 | 1,16 | 15,62 | 6,6 | 9,7 |
| maj | 38 | ΔE | −17,54 | −16,81 | 1,19 | 1,92 | 17,6 | 198,6 |
| maj | 38 | JAN | −11,28 | −14,62 | 1,16 | −2,18 | 4,3 | 124,2 |
| maj | 38 | MIX | −46,45 | −19,06 | 2,30 | 29,69 | 9,5 | 6,4 |
| czerwiec | 37 | ΔE | −32,22 | −33,33 | 16,95 | 15,83 | 5,7 | 29,6 |
| czerwiec | 37 | JAN | 42,83 | −53,51 | 144,31 | 47,97 | 2,0 | 4 753,4 |
| czerwiec | 37 | MIX | −181,37 | −116,18 | 25,30 | 90,49 | 3,4 | 2,5 |
| czerwiec | 38 | ΔE | −34,15 | −26,93 | 1,67 | 8,89 | 13,9 | 371,5 |
| czerwiec | 38 | JAN | −58,95 | −87,08 | −0,51 | −28,65 | 11,3 | 2 410,0 |
| czerwiec | 38 | MIX | −107,91 | −45,61 | 5,03 | 67,33 | 5,8 | 3,2 |
