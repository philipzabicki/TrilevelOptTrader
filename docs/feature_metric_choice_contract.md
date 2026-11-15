# Kontrakt: wybór metryki do oceny generatorów (`feature_metric_choice_v1`)

Stan: 2026-11-15. Instrukcja `TRILEVELOPTTRADER_WYBOR_METRYKI_GENERATOROW.md`. Config:
[`configs/feature_metric_choice_v1.json`](../configs/feature_metric_choice_v1.json) (zapisany przed wynikami). Kod:
`src/trilevel_v1/featgen/mch.py` (okresy, częstość / bilans, bootstrap blokowy, konstrukcja ze znaną odpowiedzią,
wkład minutowy obu metod), `mch_real.py` (plan, kontrole, część rynkowa, koszty), `mch_report.py`, sterownik
`run_mch.py` / `scripts/run_feature_metric_choice.ps1`. Testy: `tests/test_feature_metric_choice.py`. Raport:
[`reports/feature_metric_choice_20261115.md`](../reports/feature_metric_choice_20261115.md), tabele
`reports/metric_choice/`.

**Status:** wybór narzędzia pomiarowego i sposobu raportowania wyniku cechy. Bez pilota selekcji, TPE, Studentów i
kampanii 216 nauczycieli; do żadnego sterownika nie jest dopisywana bramka akceptacji; sterownik v5, próba RWG i ich
artefakty bez zmian (silnik `rwg.py` dostał tylko opcjonalne wyjścia — wkład minutowy i alternatywny target
walidacji — przy niezmienionej arytmetyce i polach).

## 1. Decyzje użytkownika (z instrukcji)

- Porównywane są dwie istniejące metody: RWG (`rule_witness_gain_v1`) i drzewiasta v5 na zapisanych próbkach
  (`mcmp.v5_stage`). Zwycięstwo RWG nie jest zakładane.
- Raport ma odpowiadać: w ilu okresach cecha pomaga ponad BASE+, w ilu szkodzi i jaki jest łączny bilans. Cecha
  może pomagać w 7 z 10 dni i w sumie szkodzić. Dodatni wkład użytecznej transformacji BASE+ jest dopuszczalny.
- Nauczyciele `f0.25_h0` i `funl_h0` (τ = 0,001, W = 15); naprawione dane, maska decyzji, pięć chronologicznych
  foldów, indeksy 8 192 / 2 048 i trzy przesunięcia poprzedniej próby; główne porównanie na BASE25, konteksty
  149-kolumnowe na z góry wskazanym podzbiorze powtórzeń; granica developmentu 2026-08-01.
- Obie metody dostają ten sam X, Z, q, maskę, wiersze i przesunięcia; każda uczy się po swojemu. CPU. Cache nie
  zależy od ocenianej konfiguracji; identyfikator zmodyfikowanego targetu jest w kluczu cache, także bazowego
  dopasowania v5.
- Podstawowy okres tej próby: pełna doba UTC (wybór wykonawczy, nie definicja przydatności). Obok pełne tygodnie
  kalendarzowe UTC. Okres liczony w obrębie jednego foldu; okresy brzegowe i bez ocenianych decyzji są zliczane jako
  pominięte; wynik globalny zachowuje wszystkie dozwolone minuty.
- Częstość = odsetek dób dodatnich minus odsetek dób ujemnych (punkty procentowe), remisy zachowane; brak progu
  „dobrych” dni dobieranego po obejrzeniu danych; częstość i bilans nie są łączone wagą. Kara za przesunięcia
  pozostaje jedna na konfigurację po połączeniu foldów.
- Niepewność: losowanie całych kolejnych bloków 7 dni w obrębie foldów (wrażliwość: 14 dni), te same losowania dla
  metod i kandydatów. 95% przedział blokowy różnicy odsetków: cały powyżej zera = „częściej pomaga”, poniżej =
  „częściej szkodzi”, obejmuje zero = „nierozstrzygnięte”. To opis dowodów, nie reguła przyjęcia cechy.
- Kontrola ze znaną odpowiedzią na rzeczywistym BASE+ i kopiach rzeczywistej ścieżki miękkiego targetu; prawda
  wyznaczana niezależnie od metod; 24 sparowane realizacje na BASE25 i pierwszych 6 na szerszym kontekście.
- Część rynkowa: 18 konfiguracji podzbioru + zwycięzcy rodzin z poprzedniego raportu (oznaczeni jako wybrani na jego
  podstawie), ten sam wolny szum jako odniesienie, prognozy na wszystkich dozwolonych minutach walidacji przy tych
  samych dopasowaniach.
- Kolejność porównania z §5 instrukcji (częstość → oba znaki i sygnał ponad cechą niezależną → różnice sparowane
  i koszt).

Wartości wykonawcze (`execution_values_20261115`, zapisane w configu przed wynikami; nie są wcześniejszymi
decyzjami użytkownika ani optimum): 2 000 replik bootstrapu; minimum 20 bloków; odcinki reżimu po 3 doby; lista
scenariuszy z §3; amplitudy −0,004 i +0,014 w scenariuszach konfliktu (ustalone analitycznie i sprawdzone przez krok
planu przed uruchomieniem metod); siły zamrożonej poprawki c = amplituda treningu i jej połowa; siatka małych efektów
1e-6 / 1e-5 / 1e-4 nata na minutę; szum odniesienia części rynkowej.

## 2. Wkład minutowy i wynik natywny

| Metoda | Wkład ocenianej minuty (przed przesunięciami) | Wynik surowy | Wynik końcowy |
|---|---|---|---|
| RWG | `g = Σ_klas [q · log1p(t) − m · t − (q − m) · h]` — wkład reguły ponad X | `G0 = Σ g / n` | `G0 − max(0, G1, G2, G3)` |
| v5 | `CE(F0 + D_X; q) − CE(F0 + D_XZ; q)` — korekta kontrolna minus korekta z X i Z, ta sama minuta i to samo q | `s0 = Σ wkładów / L_control` | `s0 − max(0, s1, s2, s3)` |

Dodatni znak oznacza poprawę według danej metody. Suma wkładów odtwarza natywną wartość surową (v5: po podzieleniu
przez `L_control` sumowane po wszystkich foldach). Kara przesunięć jest liczona raz, po połączeniu foldów — nigdy
osobno w dobie. Wyników natywnych RWG i v5 nie porównuje się liczbowo.

## 3. Okresy, częstość, bilans, niepewność

- Doba = pełne 1 440 minut UTC wewnątrz bloku walidacji foldu; tydzień = pełne 10 080 minut od poniedziałku 00:00.
  Głos okresu = znak średniego wkładu jego ocenianych minut; dokładne zero = remis.
- Raport okresu: liczby i odsetki dodatnich / ujemnych / zerowych, mianownik, pominięte (brzegowe, bez decyzji),
  mediana, średni zysk w dodatnich, średnia strata w ujemnych, kwantyle |efektu| i udział efektów ≤ 1e-6 / 1e-5 /
  1e-4, różnica odsetków w p.p., bilans ważony minutami, wyniki pięciu foldów osobno.
- Bootstrap: pełne doby foldu cięte na kolejne bloki 7 (14) dni, losowanie bloków ze zwracaniem w foldzie; ziarno z
  układu (fold, liczba bloków, długość, liczba replik) — wspólne dla metod, kandydatów i nauczycieli. Odpowiedź
  podstawowa = przedział 7-dniowy; `verdict_strict` = ta sama odpowiedź tylko wtedy, gdy przedział 14-dniowy daje to
  samo i bloków jest co najmniej 20, inaczej „nierozstrzygnięte”. Obie są raportowane.

## 4. Kontrola ze znaną odpowiedzią

`q0 = 0,88 · q + 0,12 · (1/3, 1/3, 1/3)`, `q_test = q0 + a_d · z · v`, `v = (0, +1, −1)` (FLAT / LONG / SHORT),
`|a_d| ≤ 0,035` (masy poprawne bez obcinania, także przy zerowych masach q — test). `z` i szum kontrolny to znaki
dwóch niezależnych stacjonarnych procesów AR(1) o półokresie jednej doby na pełnej siatce minut (pamięć zachowana na
granicach dni); cecha Z = jedna kolumna ze znakiem; X nie dostaje znaku ani identyfikatora. Oba wyniki (cecha
zaszyta, cecha niezależna) liczone są na dokładnie tej samej kopii targetu. W treningu foldu kierunek jest stały i
dodatni; kopie `q_test` są osobne dla foldów i nie są sklejane w ścieżkę nauczyciela. Dni reżimu: odcinki po 3 doby
w losowej kolejności, dokładna zaplanowana liczba dni w każdym foldzie, ziarno niezależne od procesów.

| Scenariusz | Trening | Walidacja | Zamierzona częstość / bilans |
|---|---|---|---|
| `N` | 0 | 0 | brak / brak |
| `Pw`, `Ps` | +0,008 / +0,025 | to samo | + / + |
| `F70w`, `F70s` | +0,008 / +0,025 | 70% dni zgodnie, 30% przeciwnie, ta sama amplituda | + / zależy od siły poprawki (nieoceniany) |
| `F30w`, `F30s` | jw. | 30% zgodnie, 70% przeciwnie | − / − |
| `F50w`, `F50s` | jw. | 50 / 50 | brak / − |
| `CAw` | +0,008 | 70% dni +0,008, 30% dni −0,035 | + / − |
| `CBw` | +0,008 | 70% dni −0,004, 30% dni +0,035 | − / + |
| `CAs` | +0,025 | 70% dni +0,014, 30% dni −0,035 | + / − |
| `Rw`, `Rs` | +0,008 / +0,025 | wszędzie przeciwnie | − / − |

Scenariusze o tej samej amplitudzie treningu mają identyczny trening, więc każde dopasowanie (F0, korekty, reguła,
amplituda, m, h) wykonywane jest raz i oceniane na wszystkich walidacjach tej klasy.

**Prawda** (niezależna od metod): dla każdej minuty i obu znaków `s` z równą wagą — target `q0 + a_d · s · v`,
prognoza odniesienia `q0`, prognoza z cechą `q0 + c · s · v`; wkład = różnica CE. `c` = amplituda treningu oraz jej
połowa; dla `N` także zamrożona poprawka 0,008 (może tylko zwiększyć CE). Krok planu sprawdza zamierzone znaki dla
wszystkich realizacji, obu nauczycieli, próbek i wszystkich dozwolonych minut — przed uruchomieniem metod; przy
niezgodności metody nie są uruchamiane.

## 5. Zakres obliczeń

| Część | Zakres |
|---|---|
| kontrole | 2 nauczycieli × (24 realizacje na BASE25 + 6 na 149 kolumnach) × 14 scenariuszy × 2 cechy × 2 metody = 3 360 ocen |
| rynek | 2 nauczycieli × (18 + 5 konfiguracji, 48 znaków, 72 bloki wolnego szumu) × 2 metody × (próbka, wszystkie minuty) = 1 144 oceny |
| zgodność | RWG z bankiem `rule_gain_trial/bank/main`, v5 z bankiem `metric_comparison/bank/v5_base` (równość dokładna) |
| koszty | po jednej konfiguracji MA / ADX / RP, oba konteksty, obie metody |

## 6. Artefakty

`data/results/featgen/metric_choice/` (poza Git): `plan.json`, `bank/controls.jsonl`, `bank/market.jsonl`,
`days/` (sumy dobowe każdej oceny), `cache/` (F0 metody v5), `costs.json`, `logs/`. Jednostka (kontrole: nauczyciel ×
kontekst × realizacja; rynek: nauczyciel × pozycja) jest zapisywana w całości i nie jest liczona ponownie. Zmiana
configu po zamrożeniu planu = odmowa startu.

## 7. Granice

Bez TPE / GA / wyszukiwania, selekcji sekwencyjnej, Studentów, Oracle'i, target engineering i księgowości; dane po
2026-08-01 poza eksperymentem. Reguła rankingu z raportu jest propozycją do następnego pilota; pilot, zmiana
sterownika i nadanie częstości pierwszeństwa nad wielkością przyrostu wymagają osobnej decyzji użytkownika.
