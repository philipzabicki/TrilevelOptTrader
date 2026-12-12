# Eksperymentalne porównanie ocen przyrostu cech — 2026-11-14

Instrukcja `TRILEVELOPTTRADER_NAPRAWA_LUK_POROWNANIE_METRYK_20261114.md` v1 (§7–§16). Kontrakt:
[docs/feature_metric_comparison_contract.md](../docs/feature_metric_comparison_contract.md), config
`configs/feature_metric_comparison_v1.json` (zapisany przed wynikami), plan `1f2f842ed84aacac`
(`data/results/featgen/metric_comparison/plan.json` + `samples.npz`, zapisane przed pierwszą oceną). Małe tabele /
wykresy: `reports/metric_comparison/` (`synthetic_*.csv`, `main_summary.csv`, `method_agreement.csv`,
`stability.csv`, `width.csv`, `cases.csv`, `per_case_seconds.csv`, `metric_comparison_summary.json`, `metric_*.png`).

**Status zakresu: COMPLETE** (wykonanie zakresu, nie dowód poprawności którejkolwiek metryki).
**Rekomendacja: `NEEDS_REVISION`.** Nie wybrano nowej metryki produkcyjnej, nie uruchomiono TPE ani kampanii,
Studentów nie ruszano. To próbkowany eksperyment (8 192 train / 2 048 walidacji na fold), nie nowa selekcja.

## Najkrócej (dla użytkownika)

Dwie nowe metody, w jednym zdaniu każda:

- **A — „podobne minuty”** (`soft_knn_loggain_v1`): dla każdej minuty walidacji bierze 128 najbardziej podobnych
  minut z treningu i uśrednia ich miękkie targety; mierzy, o ile spada strata CE, gdy podobieństwo liczymy na
  BASE+ i nowych kolumnach zamiast na samym BASE+.
- **B — „zależność reszt”** (`conditional_kernel_soft_v1`): usuwa z targetu i z nieliniowego opisu nowych kolumn to,
  co da się przewidzieć z BASE+, i mierzy, jak mocno pozostałe reszty są ze sobą powiązane.

| | Metoda A | Metoda B | v5 (drzewa, tylko diagnostyka) |
|---|---|---|---|
| nowa informacja (sygnał spoza X) | wykrywa (100%) | wykrywa (100%) | wykrywa (95–100%) |
| powtórzenie / funkcja kolumn X | **błąd**: kopia i x² dostają tyle co prawdziwy sygnał lub więcej | **błąd**: funkcja X rośnie z szerokością X (do ≥ sygnału), kopie dają duże ujemne wartości | prawie 0 (kopie dokładnie 0) |
| czysty szum | wyraźnie ujemny (−0,04: rozmycie odległości) | ≈ 0 | 0 |
| interakcja (miękki XOR), para kolumn | bardzo dobrze | słabo, ale dodatnio | dobrze (słabiej przy szerokim X) |
| zależność odwrócona w czasie | ujemny ✔ | **dodatni jak stabilny** (nie widzi znaku) | ujemny ✔ |
| premia za szerokość / kopie | brak premii, **kara** za szerokie Z | premia do +0,24 (stan trwały) | brak |
| stabilność rankingu (seedy, parametry, większa próba, seed naprawy) | wysoka: Spearman 0,89–1,00 (mediana), min. 0,19 | wysoka: 0,85–1,00, min. 0,48 | — |
| koszt na konfigurację (próbka, 5 foldów × 4 warianty) | 0,5–1,3 s | 0,1–0,5 s | 0,06–0,4 s (+2 s przygotowania F0) |
| pełny fold 5 (560 tys. × 112 tys. minut) | 3 076 s dla 3 konfiguracji (CPU) | 5,5 s przygotowania + 1,6 s na konfigurację | — |
| interpretacja | względny spadek CE estymatora k-NN | score zależności (nie CE) | względny spadek CE drzew |

- **Która metoda odróżnia nową informację od szumu i powtórzeń?** Żadna z dwóch nowych w pełni. Obie wykrywają
  prawdziwy nowy sygnał i interakcje, ale obie dają wysokie wyniki dla kolumn będących **funkcją już obecnego BASE+**
  (A także dla dokładnych kopii) — mylą „łatwiejszą reprezentację” z nową informacją. B dodatkowo nie odróżnia
  zależności, która się odwraca, od stabilnej, a jej skala jest niestabilna. Diagnostyczna v5 przeszła te kontrole
  najlepiej, co nie czyni jej wzorcem poprawności rzeczywistych rankingów.
- **Stabilność i koszt:** rankingi są stabilne (wysoka powtarzalność przy innych próbkach, parametrach, większej
  próbie, a zmiana seeda naprawy luk prawie nic nie zmienia: Spearman 0,99–1,00), ale to stabilność metody z
  systematycznym błędem. Koszt próbkowanej oceny jest mały (sekundy); B skaluje się do pełnych danych łatwo.
- **Następny mały eksperyment (do decyzji użytkownika):** nie pilot selekcji na żadnej z tych metod; najpierw
  poprawka konstrukcji tam, gdzie zawiodła (szczegóły w §8), i ponowny przebieg tego samego, zamrożonego zestawu
  kontrolnego przed jakimkolwiek rankingiem rzeczywistych konfiguracji.

## 1. Co jest mierzone i jakie są granice

Idealny cel to `I(Y; Z | X)` dla klasy Y o miękkich masach q (bez losowania Y, bez argmax). Żadna z metod tego nie
liczy dokładnie: A to walidacyjna CE nieparametrycznego estymatora prawdopodobieństw (wynik w jednostkach CE —
przybliżenie warunkowego spadku CE, mieszające informację z łatwością wykorzystania przez k-NN); B to
znormalizowana kowariancja reszt (miara zależności średnich warunkowych mas klas, bez znaku, nie CE i nie CMI); v5 to
spadek CE korekty drzewiastej względem kontroli. Przesunięcia Z w walidacji kontrolują dopasowanie w czasie; nie są
dowodem warunkowej niezależności ani p-value (zmieniają także relację Z z X).

## 2. Kontrole ze znaną odpowiedzią

36 864 wiersze, 6 bloków (te same foldy expanding), 25 przypadków, seedy 37 / 38 / 39, reżim niezależny (iid) i
trwały (AR(1) 0,98), X o szerokości 5 / 25 / 75 / 150 (x1..x5 + połowa skorelowanych kopii z szumem + połowa
niezależnych kolumn), 1 800 ocen (A, B, v5). Generatory i oczekiwane relacje zapisane przed wynikami
(`synthetic/expected.json`). Target bazowy: `u = x1 + 0,8(x2² − 1) + 0,7 S`, `q = softmax(0, u, −u)`, S poza X.
Jedna udokumentowana poprawka: przypadek `const_q` metody B (24 oceny) przeliczony po usunięciu ukrytego epsilonu
skali (`synthetic/amendments.json`); pozostałe wyniki bez zmian.

Średnie wyniki (iid; po karze przesunięć; średnia z 3 seedów):

| Przypadek | oczekiwane | A (X 5 / 25 / 75 / 150) | B (5 / 25 / 75 / 150) | v5 (5 / 25 / 75 / 150) |
|---|---|---|---|---|
| szum | ≈ 0 | −0,038 / −0,029 / −0,035 / −0,041 | 0,000 / 0,000 / 0,000 / 0,000 | 0 |
| kopia [x1, x2] | 0 | 0,025 / 0,060 / 0,055 / 0,046 | −0,183 / 0,014 / 0,020 / 0,018 | 0 |
| x2² (funkcja X) | 0 informacji | 0,035 / 0,055 / 0,050 / 0,044 | 0,026 / 0,068 / 0,105 / 0,136 | 0,0001–0,0002 |
| x1 + 0,8(x2²−1) (część X sygnału) | 0 informacji | 0,060 / 0,096 / 0,087 / 0,076 | 0,039 / 0,112 / 0,118 / 0,136 | 0,005 / 0,004 / 0,003 / 0,003 |
| sygnał S | > 0 | 0,049 / 0,049 / 0,049 / 0,048 | 0,367 / 0,253 / 0,221 / 0,215 | 0,058 |
| S + szum σ = 1 / 4 | malejąco | 0,009 / −0,023 (X 5) | 0,188 / 0,020 | 0,028 / 0,003 |
| 8 kopii S / S + 7 szumów | ≤ sygnał | = sygnał / 0,008…−0,008 | 0,379…0,22 / 0,03–0,05 | = sygnał / = sygnał |
| miękki XOR | > 0 | 0,33 / 0,28 / 0,26 / 0,26 | 0,03 / 0,02 / 0,01 / 0,01 | 0,09 / 0,05 / 0,08 / 0,06 |
| para (Z1, Z2) / sama Z1 | > 0 / ≈ 0 | 0,33 / ≈ 0 | 0,04–0,06 / ≈ 0 | 0,11…0,02 / ≈ 0 |
| zależność stała / zanika / odwraca się | stała > pozostałe | 0,20 / 0,01 / −0,09 | 0,54 / 0,21 / **0,54** | 0,13 / 0,03 / −0,02 |
| q stałe, X stałe, puste Z, stałe Z | brak NaN, 0 | ✔ | ✔ (`NO_VARIATION`) | ✔ |

W reżimie trwałym A i v5 zachowują się podobnie; B traci skalę: kopia X −2,9 (X 5), funkcja X 0,48 i część X sygnału
0,57 przy X 150 (więcej niż prawdziwy sygnał w X 5), sygnał 0,64 → 1,42 zależnie od szerokości X, premia za
szerokość do +0,24. Zbiorczo (`synthetic_summary.csv`): odsetek dodatnich wyników dla przypadków bez nowej informacji
po karze — A 0,50–0,72, B 0,33–0,72, v5 0,39–0,44 (w v5 to wartości rzędu 1e-4…5e-3 wobec sygnału 0,06; w A i B
rzędu sygnału); sygnał powyżej wszystkich nulli — A 0,50–0,83, B i v5 1,00; monotoniczność serii słabnącego sygnału —
A i v5 3/3 seedów wszędzie, B 2–3/3.

![Kontrole](metric_comparison/metric_synthetic.png)

**Gdzie zawodzą wraz ze wzrostem X.** A: kopie i funkcje X są „nagradzane” przy każdej szerokości (zmiana metryki
odległości działa jak lepsza reprezentacja), dołożony szum jest karany (rozmycie odległości), więc wynik A zależy od
liczby i rodzaju kolumn, nie tylko od informacji. B: ograniczona reprezentacja X (128 losowych cech) coraz słabiej
usuwa nieliniowe funkcje X przy szerokim X, więc funkcje X wyglądają na nową informację coraz bardziej; normalizacja
skalą reszt z train wybucha, gdy przesunięte Z ma inną skalę reszt niż train (kopie, stan trwały). v5: przy szerokim
X słabnie wykrywanie pary kolumn (0,11 → 0,02).

## 3. Rzeczywiste konfiguracje — wyniki główne

72 konfiguracje (24 MA / ADX / RP z planu wrażliwości v5, odtworzone `sens5.plan`; RP z pełnymi 28 wyjściami),
2 nauczycieli × 3 zamrożone konteksty, 432 przypadki na metodę, każdy 5 foldów × 4 warianty Z (20 wywołań na
przypadek; 8 640 wywołań fold/przesunięcie na metodę). Konteksty (wszystkie wartości przeliczone na naprawionym
wejściu, `base-2.1-mc`): `ctx25` = BASE25; f0.25: `ctx75` = 73 kolumny (RP + VP generacji 1), `ctx150` = 149 (do VP
generacji 2); funl: 81 (RP + VP) i 149 (do MACD generacji 2). To scenariusze obciążenia, nie zatwierdzone zestawy.
Żadna z 72 konfiguracji nie występuje w kontekstach (brak przypadków kontroli redundancji w puli rzeczywistej).
Maska ocen (671 516 minut, identyczna dla obu nauczycieli) = maska v5.

| Metoda | nauczyciel | dodatnie po karze: ctx25 / ctx75 / ctx150 (z 72) | dodatnie przed karą | mediana kary ctx25 / ctx150 |
|---|---|---|---|---|
| A | f0.25_h0 | 31 / 18 / 16 | 31 / 46 / 48 | 0 / 0,035 |
| A | funl_h0 | 43 / 16 / 7 | 43 / 16 / 7 | 0 / 0 |
| B | f0.25_h0 | 15 / 1 / 1 | 72 / 72 / 72 | 0,010 / 0,075 |
| B | funl_h0 | 50 / 19 / 0 | 72 / 72 / 72 | 0,001 / 0,003 |
| v5 (ctx25) | f0.25_h0 / funl_h0 | 52 / 67 | 57 / 69 | 0 / 0 |

Obserwacje:

- **A, f0.25, szerokie konteksty:** przesunięte (bezużyteczne) Z poprawia CE estymatora o 2,6–3,5% (mediana
  `max s_1..s_3`), choć k-NN w samym X jest lepszy od samego rozkładu a priori (o 0,4–2,2%). Dodanie dowolnej grupy
  kolumn zmienia sąsiedztwo (wygładzenie), co A liczy jako zysk; kara przesunięć to zdejmuje, ale wynik staje się
  zależny od tego artefaktu. W funl przesunięcie pogarsza CE (−1,4…−2,1%), kara jest zerowa.
- **A karze szerokie Z:** Spearman wyniku z liczbą kolumn Z: −0,10 (ctx25), −0,66 (ctx75), −0,75 (ctx150); wszystkie
  RP (28 kolumn) w ctx75 / ctx150 mają wynik ujemny u obu nauczycieli — zgodnie z efektem rozmycia z kontroli.
- **B:** surowa statystyka jest dodatnia w 432 / 432 przypadkach (dodatnie obciążenie skończonej próby i
  niedokładnego usunięcia X), wynik po karze jest dodatni rzadko, a dla f0.25 w ctx75 / ctx150 kary są bardzo duże
  (wyniki do −3,4) — ten sam problem normalizacji co w kontrolach.
- **v5 na tej próbie:** w 126 / 144 przypadkach strata kandydata < kontrola; tylko w 4 jest przy tym wyższa niż F0
  (dodatni wynik względem kontroli, a pogorszenie względem F0); kontrola jest gorsza od F0 na walidacji u nauczyciela
  f0.25 (sumy CE 8 893,1 wobec 8 889,2), u funl nieco lepsza (6 756,86 wobec 6 756,93). Mniejsza próba (8 192
  wierszy train) zmienia zachowanie v5 — to nie jest odtworzenie pilota v5.

![Wyniki rzeczywiste](metric_comparison/metric_real_scores.png)

### Zgodność metod (nie dowód poprawności)

Spearman w obrębie rodziny (24 konfiguracje): A vs v5 na BASE25 0,76–0,95 (top-6 wspólne 3–6); B vs v5 −0,01…0,93
(RP f0.25: −0,01, 0 wspólnych z top-6); A vs B: na BASE25 0,12–0,95, w szerokich kontekstach −0,55…0,81 (MA f0.25:
−0,55, 0 wspólnych z top-6). Różne metody mogą powtarzalnie mieć podobny błąd; zgodność A z v5 na wąskim X nie
rozstrzyga, która jest poprawna (`method_agreement.csv`).

## 4. Powtarzalność (podzbiór 18 konfiguracji, wybór seedem 37 przed wynikami)

Spearman względem ustawienia głównego na 18 konfiguracjach (mediana i minimum po 2 nauczycielach × 3 kontekstach),
średni Spearman w obrębie rodziny (6 konfiguracji), wspólne top-6 z 18:

| Wariant (zmienia jeden czynnik) | Spearman 18: mediana / min | w rodzinie | wspólne top-6 (6 bloków) |
|---|---|---|---|
| A seed próbki 38 / 39 | 0,94 / 0,83; 0,97 / 0,80 | 0,79; 0,87 | 4–6 |
| A k = 32 / 512 | 0,96 / 0,37; 0,89 / 0,62 | 0,72; 0,89 | 3–6; 1–6 |
| A próba 32 768 / 8 192 | 0,96 / 0,19 | 0,68 | 3–6 |
| A wejście naprawione seedem 38 / 39 | 1,00 / 1,00; 1,00 / 0,99 | 1,00 | 5–6 |
| B seed 38 / 39 (próbka + losowe cechy) | 0,85 / 0,48; 0,87 / 0,61 | 0,62; 0,71 | 4–6 |
| B 64 / 256 cech X | 0,97 / 0,94; 0,95 / 0,92 | 0,96; 0,95 | 4–6 |
| B 16 / 64 cechy [X, Z] | 0,95 / 0,79; 0,95 / 0,89 | 0,79; 0,87 | 4–6 |
| B ridge 1e-4 / 1e-2 | 1,00 / 0,99; 0,99 / 0,92 | 0,98 | 5–6 |
| B próba 32 768 / 8 192 | 0,94 / 0,71 | 0,84 | 4–6 |
| B wejście naprawione seedem 38 / 39 | 1,00 / 0,99; 1,00 / 1,00 | 0,98 | 5–6 |

Wpływ symulacji luk na rankingi jest pomijalny wobec losowości próbkowania metryki. Najsłabsze punkty to A przy
innym k i większej próbie w pojedynczych blokach (Spearman 0,19–0,37) oraz B przy innym seedzie (0,48). Korelacje na
18 konfiguracjach są zawyżone przez różnice między rodzinami — w obrębie rodziny są niższe (0,62–1,00).

![Stabilność](metric_comparison/metric_stability.png)

## 5. Kara przesunięć i szerokość wyjścia

- Kara przesunięć **nie odbiera znanych użytecznych sygnałów** w kontrolach (sygnał, NaN, para, XOR, stała zależność
  pozostają dodatnie we wszystkich metodach), ale **nie usuwa** głównego błędu A i B: funkcja X przesunięta w czasie
  przestaje być funkcją X (staje się szumem), więc kara jej nie zeruje. W B kara bywa wielokrotnie większa od wyniku
  surowego (normalizacja skalą train), co daje bardzo ujemne wyniki niezależnie od informacji.
- Szerokość: A nie daje premii, tylko **karze** szerokie Z (rozmycie odległości przy równych wagach grup); B daje
  premię w stanie trwałym (do +0,24) i nie w iid; v5 — brak premii i kary (8 kopii = sygnał, sygnał + 7 szumów =
  sygnał). Na danych rzeczywistych rodziny różnią się szerokością (MA 1, ADX 5, RP 28 kolumn), więc efekt szerokości
  i rodziny jest splątany (`width.csv`).

## 6. Koszt

Próbkowana ocena (8 192 / 2 048 wierszy na fold, CPU Numba 10–16 wątków, i7-13650HX):

| Kontekst (kolumny X) | przygotowanie foldu: kodowanie / A (macierz odległości X) / B (Φ, M) | A na konfigurację MA / ADX / RP | B na konfigurację | v5 na konfigurację (+ przygotowanie F0 / kontroli) |
|---|---|---|---|---|
| 25 | 0,07 / 0,05 / 0,08 s | 0,51 / 0,71 / 1,32 s | 0,11 / 0,15 / 0,42 s | 0,06 / 0,12 / 0,41 s (+2,0–2,3 s) |
| 73–81 | 0,19–0,27 / 0,10–0,12 / 0,09–0,10 s | 0,50 / 0,67 / 1,23 s | 0,15 / 0,20 / 0,45 s | — |
| 149 | 0,38–0,39 / 0,17–0,18 / 0,12 s | 0,50 / 0,65 / 1,25 s | 0,20 / 0,25 / 0,50 s | — |
| 25–149, próba 32 768 / 8 192 | 5–22 s na blok 5 foldów | 4,0–4,6 / 5,4–5,9 / 9,9–10,6 s | 0,5–1,7 s | — |

Cały blok 72 konfiguracji × (A + B [+ v5]) to 79–97 s. Współdzielone między konfiguracjami: kodowanie X, macierz
odległości X (A), Φ i czynnik ridge M (B; niezależne od q, więc wspólne także między nauczycielami), F0 i kontrola
(v5). Od nauczyciela zależą: q próbki, L_X (A), reszty q (B). Koszt A zależy głównie od szerokości Z i liczby
wierszy (selekcja k najbliższych dla każdej minuty walidacji), B — liniowo od liczby wierszy.

**Pełny fold 5** (f0.25, kontekst 149 kolumn, 559 569 train × 111 947 walidacji, bez próbkowania, po jednej
konfiguracji MA / ADX / RP; plan i próg zapisane przed pomiarem): B — przygotowanie 5,5 s, 1,5–1,7 s na
konfigurację. A — pomiar na porcjach 512 wierszy dał szacunek 4 297 s dla trzech konfiguracji (próg 7 200 s), więc
uruchomiony w całości: **3 076 s** (CPU, porcje po 512 wierszy walidacji, dokładne odległości float64; szczyt RAM
11,8 GB; B 8,4 GB). Wyniki pełnego foldu 5 wobec próbki (fold 5 tej samej konfiguracji):

| Konfiguracja | A pełny: s_0 / max s_1..3 / score | A próbka: s_0 / max / score | B pełny: T_0 / max / score | B próbka: T_0 / max / score |
|---|---|---|---|---|
| MA | 0,053 / 0,124 / −0,071 | 0,057 / 0,059 / −0,002 | 0,0070 / 0,0236 / −0,017 | 0,0115 / 0,0310 / −0,020 |
| ADX | 0,242 / 0,250 / −0,007 | 0,083 / 0,077 / +0,006 | 0,0017 / 0,0038 / −0,002 | 0,0050 / 0,0059 / −0,001 |
| RP | −0,365 / −0,226 / −0,365 | −0,127 / −0,146 / −0,127 | 0,047 / 0,161 / −0,113 | 0,039 / 0,352 / −0,313 |

Na pełnych danych artefakt A **rośnie**: dołożenie przesuniętego (bezużytecznego) Z poprawia CE estymatora o
10–25% (k = 128 to coraz mniejsza część 560 tys. wierszy, więc zmiana metryki odległości silnie zmienia
sąsiedztwo), RP traci 23–37%. Kierunek wyników po karze nie zmienia się istotnie, ale znaczenie `s_0` jako „zysku
informacji” jest na pełnych danych jeszcze słabsze. B zachowuje kierunek przy pełnych danych. Sonda GPU (CuPy) **nie powiodła się**: w `.venv` brak biblioteki
cuBLAS (`DLL load failed while importing cublas`) — przyspieszenie GPU **niezweryfikowane**, wszystkie wyniki
liczone na CPU (float64, dokładne odległości).

## 7. Czy wynik zachowuje interpretację spadku CE?

- **A**: tak formalnie — `s_0` to względny spadek walidacyjnej CE estymatora k-NN. Ale ten estymator miesza
  informację z reprezentacją: zmiana zbioru kolumn zmienia odległości, więc kopie i funkcje X „obniżają CE” (lepsze
  sąsiedztwo), a szum „podnosi” (rozmycie). Mierzy więc spadek CE **tego konkretnego estymatora przy danej metryce
  odległości**, nie przyrost informacji.
- **B**: nie. To znormalizowana kowariancja reszt średnich warunkowych mas klas — bez znaku (odwrócona zależność daje
  wynik jak stabilna), skala zależy od normalizatora z train i od trwałości szeregu. Mierzy siłę zależności
  nieliniowej reszt, nie spadek CE.
- **v5** (diagnostyka): względny spadek CE korekty drzewiastej względem kontroli; w kontrolach najlepiej odróżnia
  informację od reprezentacji (drzewa są niezmiennicze na monotoniczne przekształcenia, a F0 już modeluje funkcje X).

## 8. Rekomendacja: `NEEDS_REVISION`

Uzasadnienie: obie nowe metody nie przeszły zasadniczych kontroli jakości (redundancja względem całego X: kopie,
funkcje jednej i kilku kolumn X), choć wykrywają nową informację i interakcje i są stabilne. Stabilność przy
systematycznym błędzie nie jest argumentem za użyciem w selekcji. Metoda B dodatkowo nie zachowuje znaczenia CE
(brak znaku, niestabilna skala). Diagnostyczna v5 wypadła w kontrolach najlepiej, ale instrukcja nie traktuje jej
jako wzorca, a ten eksperyment nie bada jej problemów na pełnych danych.

Proponowany następny mały eksperyment (do decyzji użytkownika; nic z tego nie jest wdrożone ani wybrane):

1. Poprawić konstrukcję w miejscu zidentyfikowanego błędu i sprawdzić **tylko na tym samym, zamrożonym zestawie
   kontrolnym** (bez rzeczywistych rankingów): (a) dla A — punkt odniesienia z tą samą zmianą metryki co kandydat
   (np. średnia CE wariantów przesuniętych jako kontrola zamiast samego X) oraz odległość w Z liczona na resztach Z po
   X, (b) dla B — normalizacja skalą walidacyjną tego samego wariantu i statystyka powiązana ze znakiem / CE
   (np. kowariancja reszt z gradientem CE punktu odniesienia).
2. Dopiero metoda, która przejdzie kontrole kopii / funkcji X / odwrócenia zależności przy X 25–150, mogłaby iść do
   małego pilota selekcji — wymaga to osobnej decyzji.

Ograniczenia: próbkowanie 8 192 / 2 048 na fold (jedna próba pełnego foldu 5); jeden zestaw syntetyczny (zależności
w rozkładzie q, nie w prawdziwych cenach); trzy rodziny generatorów; brak znanej prawdziwej kolejności rzeczywistych
konfiguracji; problem wielokrotnego wyboru konfiguracji nie był rozstrzygany.

## 9. Odtworzenie

`scripts/run_gap_repair_metric_comparison.ps1` (bez argumentów: Repair, Controls, Features, Compare, Scaling,
Report; wznawialne; `-Status`). Pliki: `data/results/featgen/metric_comparison/` (plan, próbki, bank
`bank/<wariant>.jsonl`, `synthetic/`, `scaling/`, `timing/`), kolumny generatorów na naprawionym wejściu w
`features/` (klucz danych zawiera klucz widoku naprawy i BASE25-mc). Testy: `tests/test_gap_repair_metric_comparison.py`.
