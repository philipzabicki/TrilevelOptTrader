# Wybór metryki do oceny generatorów: RWG czy drzewiasta v5 — 2026-11-15

Instrukcja `TRILEVELOPTTRADER_WYBOR_METRYKI_GENERATOROW.md`. Kontrakt:
[docs/feature_metric_choice_contract.md](../docs/feature_metric_choice_contract.md), config
`configs/feature_metric_choice_v1.json` (zapisany przed wynikami), plan `0d520bfcd1a37e2a` (zamrożony przed pierwszą
oceną; wejścia: plan próbek `1f2f842ed84aacac`, plan próby RWG `00bc2877537503e0`, punkt odniesienia kodu `0ce437c`).
Małe tabele: [`reports/metric_choice/`](metric_choice/), wykres:
[`feature_metric_choice_20261115_figs/`](feature_metric_choice_20261115_figs/).

**Status zakresu: COMPLETE** (kontrole 3 360 / 3 360 ocen, rynek 1 144 / 1 144, koszty zmierzone). To wybór narzędzia.
Nie uruchomiono pilota selekcji, TPE, Studentów ani kampanii 216; do żadnego sterownika nie dopisano bramki.

## Odpowiedź

**Jakiej metryki używać?** Dla `funl_h0` — **drzewiastej v5 na zapisanych próbkach**. Na przypadkach ze znaną
odpowiedzią nie jest w niczym gorsza od RWG, a w trzech miejscach jest lepsza: wykrywa słaby trwały sygnał
(wynik powyżej cechy niezależnej w 20 z 24 realizacji wobec 14 z 24; odpowiedź „częściej pomaga” w 7 z 24 wobec
0 z 24), nie daje błędnego kierunku częstości (0% wobec 8% odpowiedzi; różnica sparowana 3–15 p.p.) i rzadziej
uznaje czysty szum za szkodę (4% wobec 23%). Dla `f0.25_h0` **żadna z metod nie rozpoznaje zaszytych zależności**
w badanych amplitudach — u tego nauczyciela wybór metryki pozostaje nierozstrzygnięty i dotyczy to obu metod.

**Co ma optymalizować wyszukiwanie?** Dotychczasowy wynik natywny po przesunięciach (u v5:
`s0 − max(0, s1, s2, s3)`), czyli łączny bilans z jedną karą na konfigurację. Częstość nie wchodzi do celu —
jest raportowana obok.

**Po czym poznamy, że cecha częściej pomaga?** Po 95% przedziale blokowym (bloki 7 dni w foldach) różnicy
„odsetek dób dodatnich − odsetek dób ujemnych”: cały powyżej zera. Liczyć go trzeba **na wszystkich dozwolonych
minutach walidacji**, nie na 2 048 próbkowanych: u `funl_h0` próbkowanie zmienia znak co trzeciej doby i zaniża
częstość najlepszych konfiguracji o 36–56 p.p. (np. MA `7092e192c9e81f81`: +48 p.p. na próbce, +92…+99 p.p. na
wszystkich minutach). Bilans i wynik natywny są na próbce stabilne.

**Co pokażemy przy przeciwnym znaku sumy?** Obie liczby obok siebie z przedziałami (częstość w p.p., bilans w
natach na minutę), liczby dób dodatnich / ujemnych / zerowych, wyniki foldów i wykres dziennego wpływu z narastającą
sumą (§7). Bez wagi łączącej i bez bramki.

**Najważniejsze ograniczenie.** Scenariusza „często mały zysk, rzadko duża szkoda” **nie rozpoznaje żadna metoda
u żadnego nauczyciela**: ujemny bilans widzą obie (u `funl_h0` 24 / 24), ale przewagi dodatnich dni nie widzi
żadna (1 ze 192 odpowiedzi „częściej pomaga” na BASE25, u `funl_h0` 0 z 96; także na wszystkich minutach). Mały dzienny zysk ginie w dziennym
rozrzucie wkładu, więc zmierzona częstość jest przesunięta w dół względem prawdziwej. Odpowiedź „częściej szkodzi”
przy ujemnym bilansie nie wyklucza więc, że cecha pomagała w większości dni.

Proponowana reguła rankingu do następnego pilota i jej działanie na znanym przypadku — §8. Decyzja, czy częstość ma
dostać pierwszeństwo nad wielkością przyrostu, należy do użytkownika; ten raport jej nie podejmuje.

## 1. Co zostało policzone

| Część | Zakres | Czas |
|---|---|---|
| plan + sprawdzenie konstrukcji ze znaną odpowiedzią | 14 scenariuszy × 24 realizacje × 2 nauczycieli, próbka i wszystkie minuty; 0 niezgodności znaków | 1 min 43 s |
| kontrole, BASE25 | 2 nauczycieli × 24 realizacje × 14 scenariuszy × 2 cechy × 2 metody = 2 688 ocen | ok. 4 min |
| kontrole, 149 kolumn | 2 × 6 realizacji × 14 × 2 × 2 = 672 oceny | ok. 3,5 min |
| rynek, BASE25, oryginalne targety | 2 × 143 pozycje (23 konfiguracje, 48 znaków, 72 bloki wolnego szumu) × 2 metody × (próbka, wszystkie minuty) = 1 144 oceny | 7,6 min |
| koszty | po jednej konfiguracji MA / ADX / RP, BASE25 i 149 kolumn | 1,2 min |
| uzupełnienie (dodane po wynikach, poza planem — §5) | kontrole na wszystkich minutach: 2 × 6 realizacji na BASE25 = 672 oceny | 4,5 min |

Obie metody dostały ten sam X, Z, q, maskę, wiersze (8 192 / 2 048 na fold, seed 37) i przesunięcia; każda uczyła
się po swojemu. CPU, jeden proces. Okres podstawowy: pełna doba UTC w obrębie foldu — 384 doby w pięciu foldach
(76–77 na fold), 9 dób brzegowych pominiętych, 0 dób bez decyzji; pełnych tygodni 50, brzegowych 10. Bloków
bootstrapu: 55 siedmiodniowych, 30 czternastodniowych; 2 000 replik, te same losowania dla metod, kandydatów
i nauczycieli.

**Zgodność ze starymi wynikami** (`metric_choice/checks.json`):

- RWG: 46 / 46 ocen (23 konfiguracje × 2 nauczycieli) identycznych z bankiem próby 72 konfiguracji (G0…G3, wynik,
  sumy foldów; różnica 0).
- v5: 46 / 46 identycznych z bankiem `v5_base` poprzedniego porównania (L_control, L0…L3, wynik; różnica 0).
- Suma wkładów minutowych odtwarza wartość surową: RWG różnica 0, v5 najwyżej 2,6e-8 nata na sumach rzędu 10⁴
  (inna kolejność sumowania).
- Wkłady na próbce są tymi samymi liczbami co na wszystkich minutach w tych samych wierszach (różnica ≤ 6e-17).

## 2. Konstrukcja ze znaną odpowiedzią

`q0 = 0,88 · q + 0,12 · u`, `q_test = q0 + a_d · z · v`, `v = (0, +1, −1)`; `z` i cecha kontrolna to znaki dwóch
niezależnych procesów AR(1) o półokresie doby; obie cechy oceniane na tej samej kopii targetu; X bez znaku
i identyfikatora. Najmniejsza masa `q0` wynosi 0,04, więc przy `|a_d| ≤ 0,035` masy są poprawne bez obcinania
(także tam, gdzie oryginalne q ma zera). Trening każdego foldu ma stały dodatni kierunek; kopie targetu są osobne
dla foldów.

Scenariusze (wartości zapisane przed wynikami; „w” = amplituda treningu 0,008, „s” = 0,025):

| Scenariusz | Walidacja | Prawda: częstość | Prawda: bilans |
|---|---|---|---|
| `N` | brak zależności, także w treningu | brak przewagi | zero |
| `Pw`, `Ps` | kierunek trwały | +100 p.p. | dodatni |
| `F70w`, `F70s` | 70% dni zgodnie, 30% przeciwnie | +40 p.p. | zależy od siły poprawki (nieoceniany) |
| `F30w`, `F30s` | 30% zgodnie, 70% przeciwnie | −40 p.p. | ujemny |
| `F50w`, `F50s` | 50 / 50 | +1 p.p. (brak przewagi) | ujemny |
| `CAw` | 70% dni +0,008, 30% dni −0,035 | +40 p.p. | ujemny |
| `CBw` | 70% dni −0,004, 30% dni +0,035 | −40 p.p. | dodatni |
| `CAs` | 70% dni +0,014, 30% dni −0,035 (trening 0,025) | +40 p.p. | ujemny |
| `Rw`, `Rs` | kierunek odwrócony we wszystkich dniach | −100 p.p. | ujemny |

Rzeczywiste proporcje po masce: 70,05% / 29,95% dób w scenariuszach 70 / 30 i 50,5% / 49,5% w 50 / 50 (384 doby).

Prawda liczona jest niezależnie od metod: zmiana CE zamrożonej poprawki `q0 + c · s · v` względem `q0`, uśredniona
po obu znakach `s`; `c` = amplituda treningu i jej połowa. Zamierzone znaki zachodzą we wszystkich 24 realizacjach,
u obu nauczycieli, na próbce i na wszystkich minutach, dla obu wartości `c` (`truth_check.csv`). Dwie rzeczy, które
z tego wynikają i które raport musi umieć pokazać:

- W scenariuszu 70 / 30 o równej amplitudzie bilans poprawki pełnej siły jest **ujemny** (np. `funl_h0`:
  −0,00005…−0,00008 nata na minutę), a poprawki połowicznej — dodatni. Cecha zgodna w 70% dni może więc w sumie
  szkodzić zależnie od tego, jak mocno model jej ufa.
- Bez sygnału żadna poprawka nie jest potrzebna; zamrożona niezerowa poprawka 0,008 kosztuje −0,0003 (`funl_h0`)
  i −0,0009 (`f0.25_h0`) nata na minutę w każdej dobie.

Amplitudy −0,004 (`CBw`) i +0,014 (`CAs`) oraz powtórzenie scenariuszy mieszanych przy 0,025 to wartości wykonawcze
tej próby, ustalone przed wynikami (instrukcja zostawiała amplitudę przypadków 70 / 30 otwartą, a dopasowania są
wspólne dla scenariuszy o tym samym treningu).

## 3. Wynik na znanych przypadkach — BASE25, 24 realizacje

Udziały odpowiedzi cechy zaszytej; „słabe” = scenariusze „w”, „mocne” = „s”. Przedział w nawiasie to 95% przedział
różnicy RWG − v5 sparowanej po realizacjach (`controls_scoring.csv`).

### 3.1. Częstość (krok 1 zamrożonej kolejności)

| | `funl_h0` RWG | `funl_h0` v5 | `f0.25_h0` RWG | `f0.25_h0` v5 |
|---|---|---|---|---|
| 70 / 30 i 30 / 70 mocne: odpowiedź trafna | 50% | **65%** (−23…−6 p.p.) | 25% | 10% |
| … błędny kierunek | 2% | 0% | 23% | 4% |
| 70 / 30 i 30 / 70 słabe: odpowiedź trafna | 27% | 15% (+2…+23 p.p.) | 19% | 4% |
| … błędny kierunek | 15% | **0%** (+6…+23 p.p.) | 19% | 6% |
| wszystkie cztery: nierozstrzygnięte | 53% | 60% | 57% | 88% |
| błąd oszacowanej różnicy odsetków, mocne / słabe | 27 / 38 p.p. | 25 / 36 p.p. | 39 / 40 p.p. | 39 / 40 p.p. |
| 50 / 50: deklaracja przewagi, słabe / mocne | 38% / 54% | 4% / 33% | 33% / 46% | 13% / 8% |
| sam szum (`N`, 48 ocen): „częściej pomaga” | 0% | 0% | 0% | 0% |
| sam szum: „częściej szkodzi” | 23% | 4% | 29% | 4% |
| cecha niezależna w scenariuszach z sygnałem (312 ocen): „pomaga” / „szkodzi” | 0% / 18% | 0% / 6% | 0% / 23% | 0% / 5% |

- **Żadna metoda nie zadeklarowała korzyści z szumu** (0 z 1 440 ocen cech bez sygnału na BASE25, po 720 na metodę).
- Trafne odpowiedzi RWG w przypadkach słabych to prawie wyłącznie „częściej szkodzi”. RWG mówi „częściej szkodzi”
  także o cesze zgodnej w 70% dni (`F70w`, `funl_h0`: 7 z 24; u `f0.25_h0` 9 z 24), o trwałym sygnale u `f0.25_h0`
  (8 z 24) i o czystym szumie. Statystyka świadka ma wbudowany koszt zastosowania reguły, więc bez sygnału jej
  wkład dzienny jest częściej ujemny — to rzeczywiste pogorszenie według tej metody, nie fałszywa korzyść, ale
  odpowiedź nie odróżnia wtedy „szkodzi” od „nic nie wnosi”.
- Wszystkie deklaracje przewagi przy 50 / 50 to „częściej szkodzi”; według prawdy bilans 50 / 50 jest ujemny, choć
  częstość jest równa.
- Zmierzona różnica odsetków jest dużo mniejsza od prawdziwej nawet przy mocnym trwałym sygnale: `funl_h0`, `Ps`:
  +19 p.p. (RWG) i +28 p.p. (v5) wobec +100 p.p. Tygodnie dają wyraźniejszy obraz tego samego (+49 / +62 p.p.),
  bez zmiany znaku wniosku.
- Odpowiedź zależna od długości bloku (7 wobec 14 dni): 4,8% ocen; nie zmienia żadnego z powyższych wniosków.

### 3.2. Oba znaki naraz i sygnał ponad cechą niezależną (krok 2)

| | `funl_h0` RWG | `funl_h0` v5 | `f0.25_h0` RWG | `f0.25_h0` v5 |
|---|---|---|---|---|
| konflikty (`CAw`, `CBw`, `CAs`): oba znaki trafne, punktowo | 0% | 3% | 4% | 7% |
| … oba znaki trafne według przedziałów | 0% | 0% | 0% | 0% |
| `CAw` / `CAs`: bilans ujemny, punktowo | 100% / 100% | 100% / 100% | 83% / 88% | 71% / 83% |
| `CAw` / `CAs`: bilans ujemny według przedziału | 75% / 88% | 50% / 54% | 50% / 63% | 8% / 13% |
| `CAw` / `CAs`: częstość dodatnia, punktowo | 0% / 0% | 4% / 4% | 8% / 13% | 21% / 21% |
| `CBw`: bilans dodatni, punktowo | 25% | **88%** (−83…−38 p.p.) | 13% | 29% |
| `CBw`: częstość ujemna, punktowo | 71% | 13% | 75% | 67% |
| trwały słaby sygnał: wynik wyżej niż cecha niezależna | 58% | **83%** (−46…−4 p.p.) | 33% | 42% |
| trwały mocny sygnał: wynik wyżej niż cecha niezależna | 100% | 100% | 42% | 54% |
| mocny wyżej niż słaby | 100% | 100% | 63% | 63% |
| trwały mocny: „częściej pomaga” | 92% | 100% | 0% | 4% |
| trwały słaby: „częściej pomaga” | 0% | 29% | 0% | 4% |
| sam szum: lepsza z dwóch cech ma wynik > 0 (wygrywa z pustym dodatkiem) | 8% | 46% (−58…−17 p.p.) | 21% | 25% |
| odwrócenie mocne / słabe: „częściej szkodzi” | 100% / 71% | 100% / 75% | 50% / 42% | 29% / 13% |
| odwrócenie: „częściej pomaga” | 0% | 0% | 0% | 4% / 0% |

- **Konflikt częstości i bilansu nie jest rozpoznawany.** W „często mały zysk, rzadko duża szkoda” obie metody
  widzą ujemny bilans, ale dni z małym zyskiem liczą mniej więcej pół na pół, więc częstość wychodzi ujemna lub
  nierozstrzygnięta. W odwrotnym `CBw` v5 u `funl_h0` trafia w dodatni bilans (21 z 24), ale częstość pokazuje wtedy
  jako dodatnią; RWG pokazuje częstość ujemną, bo pokazuje ją ujemną prawie zawsze.
- Remisów wyniku między cechą zaszytą a niezależną nie było.
- **Uwaga do v5:** w próbie bez sygnału jej wynik natywny jest dodatni częściej niż RWG (lepsza z dwóch cech szumu
  wygrałaby z pustym dodatkiem w 11 z 24 realizacji u `funl_h0`). Wartości są małe — u `funl_h0` szum dostaje
  najwyżej +0,00007 (jedna kolumna) i +0,00013 (28 kolumn) wobec +0,0026…+0,0065 u najlepszych rzeczywistych
  konfiguracji — ale pilot na v5 powinien liczyć bloki szumu obok jako poziom odniesienia.

### 3.3. `f0.25_h0`

Żadna metoda nie odróżnia tu zaszytej cechy od niezależnej (33–54% przy 50% z przypadku), także przy amplitudzie
0,025, której prawdziwy zysk (+0,009 nata na minutę) jest tej samej wielkości co wyniki najlepszych rzeczywistych
konfiguracji tego nauczyciela. Zgadza się to z poprzednim raportem (wolno zmienny target, mało niezależnych
odcinków). RWG dodaje do tego 21% odpowiedzi o błędnym kierunku wobec 5% u v5.

## 4. Szeroki kontekst (149 kolumn, 6 realizacji)

Przy sześciu realizacjach przedziały różnic są szerokie; podaję liczby ocen.

| `funl_h0`, cecha zaszyta | RWG | v5 |
|---|---|---|
| trwały mocny: „częściej pomaga” / wynik > 0 | 4 z 6 / 6 z 6 | 6 z 6 / 6 z 6 |
| trwały słaby: „częściej pomaga” / wynik > 0 | 0 z 6 / 0 z 6 | 4 z 6 / 6 z 6 |
| 30 / 70 mocne: „częściej szkodzi” | 6 z 6 | 5 z 6 |
| 70 / 30 mocne: „częściej pomaga” | 0 z 6 | 4 z 6 |
| odwrócenie mocne: „częściej szkodzi” | 6 z 6 | 6 z 6 |
| sam szum: „pomaga” / „szkodzi” (12 ocen) | 0 / 3 | 0 / 0 |

v5 zachowuje w rozbudowanym BASE+ rozpoznawanie słabego trwałego sygnału, RWG nie. U `f0.25_h0` obraz jak na BASE25
(nic rozróżnialnego). Jedna fałszywa deklaracja korzyści z cechy niezależnej u v5 (1 z 78 ocen, `f0.25_h0`).

## 5. Czy 2 048 minut na fold wystarcza do znaku poszczególnych dni?

**Rynek, oryginalne targety, te same dopasowania, prognozy na wszystkich dozwolonych minutach walidacji**
(559 664 zamiast 10 240; `market_dense_vs_sample.csv`):

| Nauczyciel | Pozycje | Metoda | doby o zmienionym znaku | średnia / maks. zmiana różnicy odsetków | zmieniona odpowiedź | zmieniony znak bilansu |
|---|---|---|---|---|---|---|
| `funl_h0` | 23 konfiguracje | RWG | 34% | 30 / 63 p.p. | 7 | 2 |
| `funl_h0` | 23 konfiguracje | v5 | 33% | 22 / 46 p.p. | 2 | 3 |
| `f0.25_h0` | 23 konfiguracje | RWG | 17% | 5 / 22 p.p. | 4 | 0 |
| `f0.25_h0` | 23 konfiguracje | v5 | 7% | 3 / 12 p.p. | 4 | 0 |
| `funl_h0` | 120 bloków szumu | RWG | 35% | 13 / 34 p.p. | 66 | 0 |
| `funl_h0` | 120 bloków szumu | v5 | 30% | 7 / 20 p.p. | 53 | 28 |

U `funl_h0` próbka nie wystarcza do znaku dni: przy ok. 26 minutach na dobę jedna trzecia dób zmienia znak,
a częstość najlepszych konfiguracji jest zaniżona o połowę. U `f0.25_h0` znak doby jest na próbce prawie taki sam
(target zmienia się wolno, więc minuty jednej doby niosą tę samą informację). Bilans zmienia znak tylko tam, gdzie
jest bliski zera.

**Uzupełnienie dodane po obejrzeniu wyników kontroli (poza zamrożonym planem, raportowane osobno):** pierwszych 6
realizacji na BASE25 ocenionych na wszystkich minutach (`controls_dense_scoring.csv`). U `funl_h0`:

- mocny trwały sygnał: zmierzona różnica odsetków wynosi +36 / +55 p.p. (RWG / v5), nadal daleko od +100; błąd
  różnicy w mocnych 70 / 30 i 30 / 70 spada z 27 / 26 do 22 / 15 p.p.; słabe 30 / 70 jest rozpoznawane przez obie
  metody w 6 z 6 (na próbce w obu słabych scenariuszach razem 2 i 1 trafna odpowiedź z 12);
- **czysty szum:** RWG odpowiada „częściej szkodzi” w 11 z 12 ocen (na próbce 1 z 12), v5 w 1 z 12; cecha
  niezależna w scenariuszach z sygnałem: RWG 78%, v5 44%. Gęstsza walidacja wyostrza więc także ujemne przesunięcie
  częstości — zwłaszcza u RWG;
- słabe 70 / 30: RWG „częściej szkodzi” w 5 z 6 (błędny kierunek), v5 nierozstrzygnięte w 6 z 6;
- konflikty nadal nierozpoznane: `CAw` / `CAs` — obie metody „częściej szkodzi” (v5 9 z 12, RWG 12 z 12).

U `f0.25_h0` gęstsza walidacja niczego nie zmienia.

**Koszt gęstszej walidacji** (pięć foldów, prawdziwe minuty i trzy przesunięcia; §9): ocena konfiguracji v5
0,30–0,60 s zamiast 0,09–0,38 s, RWG 0,35–1,95 s zamiast 0,02–0,08 s; przygotowanie wspólne v5 1,7–1,8 s zamiast
1,4–1,5 s, RWG 2,2 s zamiast 0,3 s. To mniej niż wygenerowanie kolumn konfiguracji (0,4–3,0 s).

## 6. Prawdziwe konfiguracje (oryginalne targety, BASE25)

23 konfiguracje: 18 z zamrożonego podzbioru i 5 zwycięzców rodzin z poprzedniego raportu spoza podzbioru (MA
`7092e192c9e81f81` był już w podzbiorze). **Sześć konfiguracji poniżej to przykłady wybrane na podstawie
poprzedniego raportu**, nie nowy wybór. Zgodność obu metod nie rozstrzyga, która ma rację.

Odpowiedzi dla 23 konfiguracji (wszystkie minuty; w nawiasie próbka):

| Nauczyciel | Metoda | częściej pomaga | częściej szkodzi | nierozstrzygnięte | wynik natywny > 0 (próbka) |
|---|---|---|---|---|---|
| `funl_h0` | RWG | 13 (12) | 5 (1) | 5 (10) | 15 |
| `funl_h0` | v5 | 17 (17) | 0 (0) | 6 (6) | 22 |
| `f0.25_h0` | RWG | 2 (2) | 12 (8) | 9 (13) | 7 |
| `f0.25_h0` | v5 | 12 (9) | 0 (1) | 11 (13) | 18 |

Żadna konfiguracja nie ma przeciwnych znaków częstości i bilansu potwierdzonych oboma przedziałami; punktowo jest
ich 0–3 na grupę, wszystkie przy wartościach bliskich zera. Dlatego wykres w §7 pokazuje przykłady kontrolne.

**Przykłady — wszystkie minuty walidacji** (384 doby; bilans w tysięcznych nata na minutę; `market_items.csv`):

| Nauczyciel | Konfiguracja | Metoda | doby + / − / 0 | różnica odsetków [95%] | odpowiedź | bilans [95%] | śr. zysk / strata dnia | tygodnie + / − | foldy (p.p.) |
|---|---|---|---|---|---|---|---|---|---|
| `funl_h0` | MA `7092e192c9e81f81` | RWG | 382 / 2 / 0 | +99 [+97, +100] | pomaga | +2,83 [+2,73, +2,94] | +2,85 / −0,30 | 50 / 0 | 100 / 100 / 100 / 97 / 97 |
| `funl_h0` | MA `7092e192c9e81f81` | v5 | 369 / 15 / 0 | +92 [+87, +96] | pomaga | +3,15 [+2,90, +3,37] | +3,33 / −1,19 | 49 / 1 | 100 / 90 / 87 / 97 / 87 |
| `funl_h0` | ADX `ea81bda5efe75126` | RWG | 378 / 6 / 0 | +97 [+94, +99] | pomaga | +3,38 [+3,15, +3,59] | +3,44 / −0,61 | 50 / 0 | 100 / 100 / 92 / 97 / 95 |
| `funl_h0` | ADX `ea81bda5efe75126` | v5 | 367 / 17 / 0 | +91 [+84, +97] | pomaga | +3,98 [+3,62, +4,33] | +4,22 / −1,09 | 49 / 1 | 100 / 90 / 90 / 92 / 84 |
| `funl_h0` | RP `388ce4d500809bed` | RWG | 313 / 71 / 0 | +63 [+56, +70] | pomaga | +1,39 [+1,21, +1,57] | +1,89 / −0,81 | 48 / 2 | 79 / 84 / 77 / 43 / 32 |
| `funl_h0` | RP `388ce4d500809bed` | v5 | 282 / 102 / 0 | +47 [+36, +57] | pomaga | +1,49 [+1,23, +1,76] | +2,35 / −0,91 | 47 / 3 | 87 / 51 / 38 / 30 / 30 |
| `f0.25_h0` | MA `aa390ccf622fee98` | RWG | 220 / 164 / 0 | +15 [+4, +24] | pomaga | +8,1 [+2,8, +13,0] | +38,7 / −32,9 | 37 / 13 | −16 / 1 / 40 / 27 / 19 |
| `f0.25_h0` | MA `aa390ccf622fee98` | v5 | 263 / 121 / 0 | +37 [+27, +46] | pomaga | +19,3 [+13,5, +24,7] | +45,8 / −38,4 | 43 / 7 | 34 / 45 / 35 / 25 / 45 |
| `f0.25_h0` | ADX `4972b134edaa7dc5` | RWG | 196 / 188 / 0 | +2 [−9, +13] | nierozstrzygnięte | +4,0 [−3,8, +11,9] | +51,6 / −45,6 | 31 / 19 | −5 / −19 / 4 / 17 / 14 |
| `f0.25_h0` | ADX `4972b134edaa7dc5` | v5 | 229 / 155 / 0 | +19 [+9, +29] | pomaga | +7,7 [+0,2, +14,8] | +46,3 / −49,5 | 33 / 17 | −5 / 32 / 27 / 25 / 17 |
| `f0.25_h0` | RP `388ce4d500809bed` | RWG | 164 / 220 / 0 | −15 [−27, −3] | **szkodzi** | −35,2 [−61,6, −9,6] | +121,8 / −152,3 | 22 / 28 | −42 / −38 / −1 / 1 / 6 |
| `f0.25_h0` | RP `388ce4d500809bed` | v5 | 228 / 156 / 0 | +19 [+7, +30] | **pomaga** | +19,5 [+6,3, +33,3] | +81,3 / −70,9 | 30 / 20 | 18 / 27 / 30 / 9 / 9 |

- U `funl_h0` najlepsze MA i ADX pomagają w 96–99% dób według obu metod, a strata w nielicznych ujemnych dniach
  jest 3–10 razy mniejsza od typowego zysku. Tu obie metody mówią to samo.
- U `f0.25_h0` dzienne efekty są o rząd wielkości większe w obie strony (±0,04…0,15 nata na minutę) i prawie się
  znoszą. Dla bloku RP `388ce4d500809bed` metody dają **przeciwne odpowiedzi w obu wymiarach**. Znane przypadki (§3.3)
  nie pozwalają wskazać, która ma rację.
- Efekty bliskie zeru: u RWG żadna doba nie ma wkładu dokładnie zerowego; u v5 zdarzają się remisy, gdy kandydat nie
  wygrał żadnego podziału drzewa (np. MA `7092e192c9e81f81` u `f0.25_h0`: 153 doby zerowe z 384, całe dwa
  foldy). Udziały dób z |efektem| ≤ 1e-5 i ≤ 1e-4 są w tabelach.

**Odniesienie — wolny szum na tych samych minutach** (`market_noise.csv`; 48 znaków procesów z §2 i 72 bloki
szumu o półokresie doby z poprzedniej próby, szerokości 1 / 5 / 28; wszystkie minuty):

| Nauczyciel | Metoda | „pomaga” z 120 | „szkodzi” z 120 | różnica odsetków: średnia (zakres) | największy wynik natywny (próbka) |
|---|---|---|---|---|---|
| `funl_h0` | RWG | 0 | 112 | −20 p.p. (−41 … +4) | 0,00000 |
| `funl_h0` | v5 | 1 | 63 | −9 p.p. (−26 … +7) | +0,00013 |
| `f0.25_h0` | RWG | 0 | 51 | −9 p.p. (−25 … +6) | +0,0058 |
| `f0.25_h0` | v5 | 1 | 11 | −2 p.p. (−16 … +12) | +0,0074 |

Szum prawie nigdy nie dostaje odpowiedzi „częściej pomaga” (2 z 480). U `funl_h0` na wszystkich minutach szum jest
u obu metod „częściej szkodliwy” — dopasowanie do szumu rzeczywiście pogarsza prognozę w większości dni; u RWG
dotyczy to 93% bloków. U `f0.25_h0` wynik natywny szumu sięga +0,006…+0,007, czyli poziomu rzeczywistych
konfiguracji (jak w poprzednim raporcie), natomiast odpowiedź „częściej pomaga” szum dostał raz na 120 — odpowiedź
oparta na przedziale blokowym jest u tego nauczyciela ostrzejszym kryterium niż sam znak wyniku.

## 7. Wykres: częstość i bilans o przeciwnych znakach

![dzienny wpływ i suma narastająca](feature_metric_choice_20261115_figs/daily_effect_conflict.png)

Przykłady kontrolne (w danych rynkowych nie ma pary potwierdzonej przedziałami): `funl_h0`, BASE25, realizacja 0,
próbka. Górna para: `CAs` (prawda: 269 dób dodatnich, 115 ujemnych, bilans ujemny). Dolna para: `CBw` (prawda:
115 dodatnich, 269 ujemnych, bilans dodatni). Słupki — średni wkład doby, linia — narastająca suma wkładów minut.
Obie metody odtwarzają kierunek sumy w `CAs`; liczby dób dodatnich (166 i 184 zamiast 269) pokazują, o ile zmierzona
częstość odbiega od prawdziwej. W `CBw` v5 odtwarza dodatnią sumę, RWG nie. Dane: `figure_data.json`.

## 8. Rekomendacja i reguła rankingu do następnego pilota

Według zamrożonej kolejności:

1. **Częstość.** U `funl_h0` v5 jest lepsza przy mocnych przypadkach (65% wobec 50%) i nie podaje błędnego
   kierunku (0% wobec 8%; przedział różnicy 3–15 p.p.). RWG ma więcej trafień w słabych przypadkach tylko dlatego,
   że częściej odpowiada „szkodzi” — także tam, gdzie to odpowiedź błędna, i na szumie. Żadna nie myli szumu
   z korzyścią.
2. **Oba znaki i sygnał ponad cechą niezależną.** Konfliktu nie rozpoznaje żadna. Słaby trwały sygnał v5 stawia
   ponad cechą niezależną częściej (83% wobec 58%; przedział −46…−4 p.p.), mocny obie w 100%.
3. **Koszt i powtarzalność.** RWG jest na próbce ok. 5 razy tańsza w ocenie kandydata i 4–5 razy w przygotowaniu, ale oba
   koszty są mniejsze od generowania kolumn (§9). Kolejność konfiguracji w rodzinie była w poprzedniej próbie
   u `funl_h0` na BASE25 zgodna między metodami (Spearman 0,91–0,96), więc powtarzalność rankingu nie różnicuje.

**Rekomendacja: v5 jako metryka i jako cel wyszukiwania dla `funl_h0`.** Nierozstrzygnięte pozostają:

- `f0.25_h0` — obie metody, wszystkie scenariusze (nie da się też rozstrzygnąć sprzecznych odpowiedzi o RP
  `388ce4d500809bed`);
- „często mały zysk, rzadko duża szkoda” — obie metody, obaj nauczyciele: bilans tak, częstość nie.

**Proponowana reguła rankingu (do decyzji, nic nie zostało uruchomione):**

1. Kolejność kandydatów = natywny wynik v5 po przesunięciach, malejąco; pusty dodatek ma wynik 0 i wygrywa remis
   (jak w kontrakcie v5). Bez dodatkowego warunku przyjęcia.
2. Przy każdym kandydacie raport pokazuje, z tych samych dopasowań i **na wszystkich minutach walidacji**: doby
   dodatnie / ujemne / zerowe, różnicę odsetków z przedziałem 7-dniowym i odpowiedzią, bilans z przedziałem, wyniki
   pięciu foldów, tygodnie.
3. Jawne oznaczenie **KONFLIKT**, gdy odpowiedź o częstości i znak przedziału bilansu są przeciwne, oraz
   **CZĘSTOŚĆ NIEPOTWIERDZONA**, gdy wynik jest dodatni, a odpowiedź to „nierozstrzygnięte” lub „częściej szkodzi”.
   Oznaczenia nie zmieniają kolejności.
4. Obok w każdym kroku bloki wolnego szumu tej samej szerokości jako poziom odniesienia wyniku.

Czy częstość ma zmieniać kolejność (np. pierwszeństwo kandydatów z odpowiedzią „częściej pomaga”), to osobna
decyzja użytkownika — potrzeba pomiaru częstości jest spełniona przez punkty 2–3 bez niej.

**Reguła na znanym przypadku** (`funl_h0`, BASE25, realizacja 0, próbka; kandydaci = cecha zaszyta w kolejnych
scenariuszach, cecha niezależna i pusty dodatek):

| Kandydat | wynik v5 | doby + / − | różnica odsetków [95%] | odpowiedź | bilans ×10³ [95%] | prawda (częstość / bilans) | oznaczenie |
|---|---|---|---|---|---|---|---|
| trwały mocny `Ps` | **+0,00145** | 260 / 124 | +35 [+26, +46] | pomaga | +1,14 [+0,82, +1,50] | +100 / + | — |
| 70 / 30 mocne `F70s` | +0,00041 | 213 / 171 | +11 [0, +23] | pomaga | +0,32 [−0,09, +0,75] | +40 / zależy od siły | — |
| trwały słaby `Pw` | +0,00014 | 213 / 171 | +11 [+1, +21] | pomaga | +0,11 [−0,01, +0,23] | +100 / + | — |
| `CBw` (rzadki duży zysk) | +0,00013 | 213 / 171 | +11 [0, +21] | nierozstrzygnięte | +0,10 [−0,02, +0,21] | −40 / + | częstość niepotwierdzona |
| pusty dodatek | 0 | — | — | — | — | — | — |
| cecha niezależna (szum) | −0,00003 | 72 / 82 (230 zerowych) | −3 [−9, +5] | nierozstrzygnięte | −0,02 | brak / 0 | — |
| `CAs` (częsty mały zysk) | −0,00033 | 184 / 200 | −4 [−15, +7] | nierozstrzygnięte | −0,28 [−0,68, +0,15] | +40 / − | — |
| odwrócenie `Rs` | −0,00202 | 113 / 271 | −41 [−50, −32] | szkodzi | −1,64 [−1,96, −1,29] | −100 / − | — |

Reguła wybiera trwały mocny sygnał, stawia szum, częsty-mały-zysk-z-dużą-szkodą i odwrócenie poniżej pustego
dodatku, a przy `CBw` pokazuje, że dodatni wynik nie ma potwierdzonej przewagi dni. RWG w tym samym zestawie daje
dodatni wynik tylko `Ps` (+0,00117); `Pw`, `F70s` i `CBw` mają u niej wynik ujemny (−0,00004…−0,00008), czyli
przegrywają z pustym dodatkiem.

Ograniczenia: dwóch nauczycieli; jednokolumnowa cecha binarna o półokresie doby jako jedyny rodzaj zaszytej
zależności; amplitudy 0,008–0,035; 24 realizacje (6 na 149 kolumnach); trening v5 na 8 192 minutach (jak w ścieżce
`mcmp`), nie na wszystkich; doba jako okres jest wyborem tej próby.

## 9. Koszt (zmierzony)

Sprzęt: i7-13650HX (20 wątków logicznych), 63,7 GB RAM; jeden proces, 4 wątki BLAS, 8 wątków Numby; CPU, GPU
nieużywane i niesprawdzane. Pięć foldów × (prawdziwe minuty + 3 przesunięcia); mediana z trzech powtórzeń; bez
cache (`metric_choice/costs.json`). Szczyt RAM procesu 3,6 GB.

| Kontekst, minuty walidacji | Przygotowanie wspólne (raz na nauczyciela i BASE+) | Ocena MA (1 kol.) | Ocena ADX (5) | Ocena RP (28) |
|---|---|---|---|---|
| BASE25, próbka — RWG | 0,3 s | 0,017 s | 0,03 s | 0,08 s |
| BASE25, próbka — v5 | 1,4–1,5 s | 0,09 s | 0,15 s | 0,37–0,38 s |
| BASE25, wszystkie minuty — RWG | 2,2 s | 0,35 s | 0,49–0,52 s | 1,95–1,97 s |
| BASE25, wszystkie minuty — v5 | 1,7–1,8 s | 0,30–0,31 s | 0,43–0,45 s | 0,59–0,60 s |
| 149 kolumn, próbka — RWG | 1,4 s | 0,056 s | 0,07 s | 0,13–0,14 s |
| 149 kolumn, próbka — v5 | 5,8–6,1 s | 0,02–0,11 s | 0,26–0,38 s | 0,62–0,64 s |

- Generowanie kolumn jednej konfiguracji (pomiar poprzedniej próby, nie powtarzany): MA 0,40 s, ADX 2,98 s,
  RP 1,94 s; odczyt z magazynu 0,03–0,25 s. Ocena kandydata jest od niego tańsza w obu metodach, także na wszystkich
  minutach.
- Statystyki dobowe, tygodniowe i dwa bootstrapy: poniżej 0,01 s na ocenę.
- Kontrole: jedna realizacja (14 scenariuszy × 2 cechy × 2 metody, 15 dopasowań foldów na metodę) 4,6–5,2 s na
  BASE25 i 16–27 s na 149 kolumnach; z tego dopasowania bazowe v5 3,1 s i 13,6 s, RWG 0,2 s i 1,1 s. Dopasowanie
  bazowe v5 jest cache'owane z identyfikatorem zmodyfikowanego targetu, wierszy treningu i walidacji w kluczu.

## 10. Odtworzenie

```powershell
scripts\run_feature_metric_choice.ps1                 # Plan, Controls, Market, Costs, Report (gotowe jednostki pomijane)
scripts\run_feature_metric_choice.ps1 -Status         # stan (nic nie liczy)
scripts\run_feature_metric_choice.ps1 -Market -Report # zgodność ze starymi bankami: reports\metric_choice\checks.json
scripts\run_feature_metric_choice.ps1 -DenseControls -Report   # uzupełnienie z §5 (poza zamrożonym planem)
scripts\run_feature_metric_choice.ps1 -Tests          # testy tej próby, próby RWG, porównania metryk i strażnik wydajności
```

Przykład z §8 i wykres: `-Controls` liczy jednostkę `funl_h0 | ctx25 | r0` (ok. 5 s po przygotowaniu danych),
`-Report` odtwarza tabele i `daily_effect_conflict.png`. Zmiana configu po zamrożeniu planu powoduje odmowę startu.
Dane poza Git: `data/results/featgen/metric_choice/` (`plan.json`, `bank/*.jsonl`, `days/`, `cache/`, `costs.json`).

Tabele w `reports/metric_choice/`: `controls_summary.csv` (nauczyciel × kontekst × scenariusz × cecha × metoda),
`controls_per_realization.csv`, `controls_scoring.csv` (średnie metod i różnice sparowane z przedziałami),
`controls_dense_summary.csv`, `controls_dense_scoring.csv`, `truth_check.csv`, `market_items.csv`,
`market_dense_vs_sample.csv`, `market_noise.csv`, `checks.json`, `costs.json`, `controls_timing.json`.
