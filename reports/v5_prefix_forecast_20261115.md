# v5 z korektą uczoną na prognozach z wcześniejszych minut — wynik próby (2026-11-15)

Instrukcja `TRILEVELOPTTRADER_V5_PROGNOZY_Z_WCZESNIEJSZYCH_MINUT.md`. Kontrakt
[docs/v5_prefix_forecast_contract.md](../docs/v5_prefix_forecast_contract.md), config
`configs/v5_prefix_forecast_v1.json`, plan `ad498e5122467a18` (kopia `reports/v5_prefix_forecast/plan.json`, zapisany
na commicie `fd979ef` przed pierwszym wynikiem), tabela realizacji `reports/v5_prefix_forecast/realisations_stage1.csv`,
zestawienie `reports/v5_prefix_forecast/summary.json`.

**Odpowiedź.** Na `f0.25_h0` w głównym przypadku `Ps` (trwały sygnał 0,025, 96 sparowanych realizacji) cecha zaszyta
dostała wyższy wynik niż cecha niezależna:

- **nowa v5 (`prefix`)**: 54 razy, 4 remisy, 38 przegranych, trafność 58,3% (95%: 48,4–67,7%);
- **dotychczasowa v5 (`full`)**: 60 razy, 0 remisów, 36 przegranych, trafność 62,5% (53,1–71,9%).

Zaszyta cecha miała przy tym wynik dodatni i wyższy od niezależnej w 26 realizacjach u nowej v5 i w 28 u starej.

Szum ponad pusty dodatek: w przypadku bez sygnału (`N`) lepsza z dwóch cech szumu dostała wynik > 0 w **26 / 96**
realizacjach u nowej v5 i w **21 / 96** u starej, **w 14 u obu jednocześnie**. W `Ps` cechę niezależną wybrała nowa
v5 w 10 realizacjach, stara w 11, obie razem w 6.

**Nie mamy podstawy, żeby użyć nowej metryki dla kolejnego Oracle'a.** Sparowana różnica trafności nowa − stara w
`Ps` wynosi −4,2 p.p. (−13,5…+4,7 p.p.). Nie spełnia żadnego z dwóch warunków zapisanej reguły, więc etap `funl_h0`
**nie został uruchomiony**. Wynik główny jest nieprecyzyjny, a nie wyraźnie gorszy. Wyraźne pogorszenie widać
natomiast przy odwróconym kierunku (`Rs`): nowa v5 daje ujemny wynik cesze działającej odwrotnie w 71 / 96
realizacjach, stara w 89 / 96 (różnica −19 p.p., przedział −27…−10 p.p.).

## 1. Co porównano

Trzy ścieżki tej samej metryki v5 na tych samych foldach, próbkach 8 192 / 2 048, przesunięciach, parametrach i
targetach (szczegóły w kontrakcie):

| Ścieżka | Prognoza F0, na której uczą się obie korekty | Wiersze korekt |
|---|---|---|
| `full` — dotychczasowa v5 | jedno dopasowanie na 8 192 minutach, prognoza tych samych minut | 8 192 |
| `ctl6144` — kontrola liczby wierszy | to samo dopasowanie i prognozy, bez T0 | 6 144 |
| `prefix` — proponowana | F0(T0)→T1, F0(T0+T1)→T2, F0(T0+T1+T2)→T3 | 6 144 |

Walidacyjna prognoza F0 jest we wszystkich trzech ścieżkach ta sama (model z 8 192 minut). Każda realizacja zawiera
te same dwa procesy znaku dla wszystkich ścieżek. Ocenia się je na tej samej kopii targetu. Ziarna pochodzą z
`{v5pf-proc-1.0, nauczyciel, realizacja, rola}`. Plan sprawdził, że 384 nowe ścieżki cech i 48 ścieżek poprzedniej
próby są parami różne.

## 2. Sprawdzenia przed nowymi losowaniami (`checks.json`)

| Sprawdzenie | Wynik |
|---|---|
| ścieżka `full` = zapisane rekordy v5 z `fdf62d6` (realizacje 0–2 poprzedniej reguły, oba nauczyciele, `N`/`Pw`/`Ps`/`Rs`, obie cechy) | **48 / 48 dokładnie równe** (`s_0…s_3`, kara, wynik) |
| zmiana targetów T2+T3 na jednostajne → prognozy T1 | bitowo bez zmian; prognozy T2 też (model T0+T1), T3 zmienione |
| zmiana targetu T3 → prognozy T1 i T2 | bitowo bez zmian (T3 też — jego model nie widzi T3) |
| każdy wiersz z prognozą z prefiksu jest późniejszy niż ostatni wiersz dopasowania | tak, we wszystkich 2 880 modelach prefiksowych etapu |
| walidacyjna prognoza F0 identyczna w trzech ścieżkach | tak (hash sprawdzany w każdej jednostce, inaczej błąd) |
| wiersze `ctl6144` = wiersze `prefix`; obie korekty ścieżki na tych samych tablicach | tak |
| wznowienie z cache (realizacje 0 i 57 przeliczone z zapisanych prognoz bazowych) | wyniki dokładnie równe bankowi |

## 3. Wyniki na `f0.25_h0` (96 realizacji)

### 3.1. Trafność: cecha zaszyta wyżej niż niezależna

| Przypadek | `full` W / R / P, trafność (95%) | `ctl6144` | `prefix` |
|---|---|---|---|
| `Ps` (0,025) — główny | 60 / 0 / 36, **62,5%** (53,1–71,9) | 58 / 0 / 38, 60,4% (51,0–69,8) | 54 / 4 / 38, **58,3%** (48,4–67,7) |
| `Pw` (0,008) | 47 / 0 / 49, 49,0% (39,6–58,3) | 55 / 0 / 41, 57,3% (46,9–66,7) | 48 / 4 / 44, 52,1% (42,2–62,0) |
| `N` (bez zależności; oczekiwane 50%) | 51 / 0 / 45, 53,1% | 58 / 0 / 38, 60,4% | 49 / 6 / 41, 54,2% |
| `Rs` (odwrócony; „trafnie” = poniżej 50%) | 26 / 0 / 70, 27,1% | 30 / 0 / 66, 31,3% | 38 / 4 / 54, 41,7% |

W = wygrane, R = remisy, P = przegrane. Remisy w `prefix` to realizacje, w których żadna z dwóch cech nie weszła do
żadnego drzewa w żadnym foldzie, więc oba wyniki są równe 0.

**Różnice sparowane** (średnia różnica `w`, przedział bootstrapowy całych realizacji, 10 000 replik):

| Przypadek | `prefix − full` | `prefix − ctl6144` | `ctl6144 − full` |
|---|---|---|---|
| `Ps` | −4,2 p.p. (−13,5…+4,7) | −2,1 p.p. (−11,5…+7,3) | −2,1 p.p. (−11,5…+7,3) |
| `Pw` | +3,1 p.p. (−8,3…+14,1) | −5,2 p.p. (−15,1…+4,7) | +8,3 p.p. (−1,0…+17,7) |
| `Rs` (dodatnie = gorzej) | +14,6 p.p. (+3,6…+25,5) | +10,4 p.p. (+1,6…+19,3) | +4,2 p.p. (−5,2…+13,5) |

**Reguła bramki** (`gate.json`): dolna granica trafności `prefix` w `Ps` wynosi 0,484 i nie przekracza 0,5. Dolna
granica różnicy z `full` wynosi −0,135 i nie przekracza 0. Bramka jest **zamknięta**, etap `funl_h0` nie był liczony,
a jego budżet 96 realizacji pozostał niewykorzystany.

### 3.2. Szum i pusty dodatek

| | `full` | `ctl6144` | `prefix` | `prefix` i `full` jednocześnie |
|---|---|---|---|---|
| `N`: lepsza z dwóch cech szumu ma wynik > 0 | 21 / 96 (13,5–30,2%) | 24 | 26 (18,8–36,5%) | **14** |
| `N`: mediana tych dodatnich wyników | 0,00112 | 0,00082 | 0,00051 | |
| `N`: największy wynik szumu | 0,0050 | 0,0057 | 0,0078 | |
| `Ps`: cecha niezależna > 0 | 11 | 11 | 10 | 6 |
| `Pw`: cecha niezależna > 0 | 11 | 11 | 10 | 6 |

Zmiana częstości nagradzania szumu w `N` (`prefix − full`): +5,2 p.p. (−4,2…+14,6). Jest więc nieprecyzyjna, ale nie
idzie w kierunku poprawy. Nowa v5 daje szumowi mniejsze typowe wartości, za to częściej i z wyższym maksimum.

### 3.3. Gdzie ginie zaszyty sygnał (`Ps`, cecha zaszyta)

| Etap | `full` | `ctl6144` | `prefix` |
|---|---|---|---|
| cecha weszła do podziału drzewa (co najmniej jeden fold) | 96 | 96 | **82** |
| średnia liczba foldów z podziałem na cechę (z 5) | 4,73 | 3,75 | **2,19** |
| surowy wynik walidacji `s_0 > 0` | 43 | 37 | 47 |
| surowy wynik wyżej niż surowy cechy niezależnej | 53 | 51 | 49 |
| kara przesunięć > 0 | 58 | 56 | 61 |
| wynik po przesunięciach > 0 | 28 | 25 | 27 |
| wynik po przesunięciach wyżej niż cecha niezależna | 60 | 58 | 54 |
| mediana wyniku: zaszyta / niezależna | −0,00105 / −0,00157 | −0,00070 / −0,00137 | −0,00025 / −0,00031 |

Ścieżka `prefix` rzadziej w ogóle buduje podział na nowej kolumnie. Kiedy go buduje, surowy błąd walidacji poprawia
się nieco częściej (47 wobec 43), ale przewaga nad cechą niezależną po surowym wyniku nie rośnie (49 wobec 53).
Oba wyniki zbliżają się do zera, więc kolejność częściej rozstrzygają drobne różnice. Sygnał nie ginie w samej karze
przesunięć: kara jest dodatnia podobnie często we wszystkich ścieżkach. Ginie wcześniej, na etapie podziału i
surowego wyniku.

### 3.4. Modele bazowe z prefiksów (koszt tego sposobu uczenia)

Mediany po 96 realizacjach × 5 foldach. Wartości są praktycznie takie same dla klas targetu 0 / 0,008 / 0,025, poniżej
klasa 0,025.

| Model | Rzeczywiste podziały (150 drzew, głębokość 4) | CE na własnym prefiksie | CE prognozy kolejnej grupy | CE pełnego modelu na tej grupie (w próbie) |
|---|---|---|---|---|
| T0 → T1 (2 048 wierszy) | **150** (min 150) | 0,748 | 0,877 | 0,629 |
| T0+T1 → T2 (4 096) | 309 (min 301) | 0,681 | 0,883 | 0,636 |
| T0+T1+T2 → T3 (6 144) | 560 (min 529) | 0,638 | 0,930 | 0,652 |
| pełny (8 192) | 708–740 | — | — | — |

Przy wymogu 1 000 wierszy w liściu model z 2 048 wierszy ma dokładnie jeden podział na drzewo, czyli jest to ciąg
pniaków. Nie jest stały: rozrzut prognoz logitów to 0,16 / 0,32. Jest jednak dużo słabszy. CE prognozy poza próbą
(0,88–0,93) jest o 0,25–0,28 nata wyższe od CE pełnego modelu na tych samych minutach w próbie. Korekty `prefix` uczą
się więc od prognozy bazowej o średnim CE 0,897 (`full` / `ctl6144`: 0,637–0,639). Kontrola D_X robi średnio 9
podziałów na 8 drzew, przy 16,8–17,2 w `full` i 8,4 w `ctl6144`. Minimum 2 000 wierszy w liściu korekty przy 6 144
wierszach pozwala na co najwyżej 3 liście na drzewo.

**Różnica błędu treningowego i walidacyjnego na obecnej próbce** (oryginalne targety, pełny F0 na 8 192 minutach):

| Fold | `f0.25_h0` CE trening / walidacja | `funl_h0` CE trening / walidacja |
|---|---|---|
| 1 | 0,254 / 0,923 | 0,643 / 0,653 |
| 2 | 0,394 / 0,939 | 0,641 / 0,664 |
| 3 | 0,476 / 0,804 | 0,642 / 0,662 |
| 4 | 0,523 / 0,762 | 0,646 / 0,661 |
| 5 | 0,549 / 0,913 | 0,649 / 0,659 |

Historycznych 0,07 / 1,08 nie widać w tej skali na obecnej próbce. U `f0.25_h0` różnica jest jednak duża (do 0,67 nata
w foldzie 1). U `funl_h0` prawie jej nie ma (0,01–0,02), więc hipoteza dotyczy tam z konstrukcji niewiele. Mimo dużej
różnicy u `f0.25_h0` uczenie korekty na prognozach spoza próby nie poprawiło rozpoznawania zaszytej cechy, co
odpowiada zastrzeżeniu instrukcji.

### 3.5. Na ile kontrola 6 144 wyjaśnia zmianę

Poprawy w głównym przypadku nie było w żadnej ze ścieżek. Samo odłożenie T0 (`ctl6144 − full`) daje w `Ps` −2,1 p.p.,
a wymiana prognozy bazowej (`prefix − ctl6144`) kolejne −2,1 p.p. W `Pw` usunięcie T0 daje +8,3 p.p. (−1,0…+17,7),
a prognozy z prefiksu zabierają z tego 5,2 p.p. W `Rs` pogorszenie wynika głównie z wymiany prognozy bazowej
(+10,4 p.p., +1,6…+19,3), a nie z liczby wierszy (+4,2 p.p., przedział obejmuje 0). Żadna z tych różnic poza `Rs` nie
ma przedziału rozłącznego z zerem. Modele z prefiksów różnią się od pełnego także długością historii, więc różnicy
nie należy przypisywać wyłącznie temu, że wiersz był wcześniej widziany.

## 4. Przykład liczbowy przez cały przebieg

Realizacja `r0` (pierwsza w kolejności identyfikatorów, wybrana według pozycji), przypadek `Ps`, sumy CE po
2 048 minutach walidacji każdego z pięciu foldów:

**`full`, cecha zaszyta.** Suma `L_control` = 9 191,440, suma `L_0` = 9 178,529, więc `s_0 = (9191,440 − 9178,529) /
9191,440 = +0,001405`. Wynik surowy jest dodatni: w foldach 2, 3 i 5 korekta z cechą obniża CE. Fold 1 nie
wprowadza cechy (`start_tree = 8`, `L = L_control`), a fold 4 ją pogarsza. Przesunięcia dają `s_1 = +0,002465`,
`s_2 = −0,002930`, `s_3 = −0,000800`. Kara wynosi więc `max(0, s_1, s_2, s_3) = 0,002465`, a wynik
`0,001405 − 0,002465 = −0,001060`.

**`full`, cecha niezależna.** `s_0 = −0,001837`, kara 0,002842, wynik −0,004679.

Ranking: zaszyta (−0,00106) jest wyżej niż niezależna (−0,00468), więc w tej realizacji liczy się jako wygrana. Obie
są jednak poniżej pustego dodatku (0), więc selekcja wybrałaby EMPTY_ADD. Taką wygraną wynikającą wyłącznie z dwóch
ujemnych ocen wydziela kolumna „wynik dodatni i wyżej od niezależnej”.

**`prefix`, ta sama realizacja.** Cecha zaszyta weszła do drzew tylko w foldzie 4: `s_0 = −0,000374`, kara 0,000872,
wynik −0,001246. Cecha niezależna weszła tylko w foldzie 1 i bardzo tam szkodzi (`L_0` = 2 144,7 wobec `L_control`
= 2 021,7): `s_0 = −0,01333`, kara 0,01092, wynik −0,02425. Zaszyta znów wygrywa, ale znów przy dwóch ocenach
ujemnych.

## 5. Koszt (`costs.json`, `stage1_runs.json`)

Sprzęt: Intel Core i7-13650HX (20 wątków logicznych), 64 GB RAM, Windows 11, Python w `.venv` (numpy 2.5.4,
numba 0.68.1). Jeden proces, 8 wątków Numby (F0 równolegle po kolumnach, korekty jednowątkowo), 4 wątki BLAS, bez
GPU. Komenda: `scripts/run_v5_prefix_forecast.ps1`.

| Pozycja | Czas |
|---|---|
| jeden ustalony target, 5 foldów: pełny F0 | 0,81 s (rozgrzany; 1,17 s z kompilacją) |
| … trzy modele prefiksowe | 1,55–1,60 s |
| … przygotowanie korekt: `full` / `ctl6144` / `prefix` | 0,14–0,20 / 0,11 / 0,10–0,11 s |
| ocena jednego kandydata po przygotowaniu (5 foldów × prawdziwe + 3 przesunięcia), mediana | `full` 0,041 s, `ctl6144` 0,026 s, `prefix` 0,005 s |
| cała próba `f0.25_h0` (96 realizacji, 8 640 ocen foldów, 960 dopasowań bazowych foldów) | 587 s, z czego dopasowania bazowe 451 s |
| plan / sprawdzenia | 8 s / 51 s |
| szczyt RSS etapu | 1,16 GB |

Rozdzielenie kosztów:

- **Eksperyment z wieloma sztucznymi targetami.** Każdy target wymaga nowego F0 i trzech modeli prefiksowych na
  każdym foldzie. To około 77% czasu próby.
- **Ranking wielu konfiguracji na jednym ustalonym targecie.** Przygotowanie jest jednorazowe: około 2,4 s modeli
  bazowych i 0,4 s korekt dla wszystkich ścieżek. Potem każda konfiguracja kosztuje 0,005–0,04 s. Prognozy z
  prefiksów podwajają tylko jednorazowy koszt bazowy. Ocena kandydata w `prefix` jest szybsza, bo kandydat częściej
  pozostaje równy kontroli (szybka ścieżka `candidate_fit`).

## 6. Wnioski i granice

1. **Podstawa do zastąpienia v5 w następnym pilocie: brak.** Nowa procedura nie rozpoznaje częściej zaszytej cechy
   ponad szumem: `Ps` 58,3% wobec 62,5%, różnica −4,2 p.p. (−13,5…+4,7). Wynik jest nieprecyzyjny, nie wyraźnie
   gorszy. Reguła z planu zakończyła próbę po `f0.25_h0`.
2. **Wyraźne pogorszenie:** cecha działająca na walidacji odwrotnie rzadziej dostaje wynik ujemny (89 → 71 / 96).
3. **Szum:** bez poprawy. Lepsza z dwóch cech szumu wygrywa z pustym dodatkiem w 26 / 96 realizacjach wobec 21 / 96,
   w 14 u obu metod naraz.
4. Mechanizm nie zadziałał, bo wczesne modele bazowe są słabe (pniaki przy 2 048 wierszach, CE poza próbą o około
   0,25 nata wyższe), a korekty na 6 144 wierszach rzadziej budują podział na nowej kolumnie. Nie szukano po fakcie
   innego podziału T0–T3 ani innej głębokości.
5. Wyniki dotyczą tej konstrukcji (wolny znak, stała amplituda 0,008 / 0,025), jednej historii rynku i nauczyciela
   `f0.25_h0`. Etap `funl_h0` nie był liczony, więc o przeniesieniu nic nie wiadomo.
6. Nic nie zostało wybrane ani zaakceptowane. Sterownik v5, `mch`, `metric5`, `gbdt5` i wyniki poprzednich prób
   pozostały bez zmian. Dalszy wybór metryki i pilot wymagają decyzji użytkownika.

## 7. Odtworzenie

```powershell
scripts\run_v5_prefix_forecast.ps1            # plan, checks, stage1, gate, stage2 (tylko gdy bramka otwarta), costs, summary
scripts\run_v5_prefix_forecast.ps1 -Status    # stan
scripts\run_v5_prefix_forecast.ps1 -Tests     # testy
```

Wznowienie wykonuje ta sama komenda. Gotowe realizacje są pomijane, a prognozy bazowe wczytywane z
`data/results/featgen/v5_prefix_forecast/cache`. Zmiana configu po zamrożeniu planu oznacza odmowę startu.
