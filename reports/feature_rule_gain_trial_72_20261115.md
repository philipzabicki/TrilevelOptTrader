# Próba metryki „zysk reguły-świadka” na 72 konfiguracjach generatorów — 2026-11-15

Instrukcja `TRILEVELOPTTRADER_PROBA_METRYKI_NA_72_KONFIGURACJACH.md`. Kontrakt:
[docs/feature_rule_gain_trial_contract.md](../docs/feature_rule_gain_trial_contract.md), config
`configs/feature_rule_gain_trial_v1.json` (zapisany przed wynikami), plan próby `00bc2877537503e0` (zapisany przed
pierwszą oceną rynkową) na wejściach poprzedniego planu `1f2f842ed84aacac`. Małe tabele:
[`reports/rule_gain_trial/`](rule_gain_trial/). Kod próby powstał na commicie `ac30b71` (punkt odniesienia z
instrukcji; gałąź nie była dalej).

**Status zakresu: COMPLETE.** To próba narzędzia pomiarowego na wspólnej, zamrożonej puli. Nie uruchomiono TPE,
sekwencyjnego wyboru cech, Studentów ani kampanii 216 nauczycieli; nic nie zostało wybrane; sterownik v5 i jego
artefakty bez zmian.

## Odpowiedzi na trzy pytania

**1. Co wygrywa ponad BASE+?** Zależy od nauczyciela i od szerokości BASE+.

- **`funl_h0`, BASE25:** metryka wyraźnie wskazuje przydatne konfiguracje. 53 z 72 mają wynik dodatni, a żaden
  z 216 bloków szumu ocenionych na tych samych minutach nie ma wyniku dodatniego. Zwycięzcy rodzin:
  ADX `ea81bda5efe75126` **+0,00352**, MA `7092e192c9e81f81` +0,00292, RP `388ce4d500809bed` +0,00170 nata na minutę —
  każdy dodatni we wszystkich pięciu foldach.
- **`funl_h0`, 81 kolumn:** nadal wygrywają MA i ADX (zwycięzcy +0,00132 i +0,00120, 5 / 5 foldów), ale wyniki są
  2–3 razy mniejsze; RP nie daje już nic (maks. +0,00007).
- **`funl_h0`, 149 kolumn:** nic nie odstaje od szumu (najlepszy wynik +0,00012 przy maksimum szumu +0,00011).
- **`f0.25_h0`:** wyniki nie pozwalają wskazać zwycięzców. Na BASE25 najlepsze konfiguracje rodzin mają
  +0,0033…+0,0087, ale szum o długiej pamięci osiąga na tych samych minutach do +0,0058, a wyniki foldów zwycięzców
  rozjeżdżają się od −0,010 do +0,018. W kontekstach 73 i 149 kolumn „wygrane” pochodzą z pojedynczego foldu.

**2. Czy wygrana powtarza się po zmianie próbki?** Dla `funl_h0` na BASE25 tak: korelacja rang w rodzinie
0,83–1,00 przy seedach 38 / 39 (0,60–1,00 na większej próbie), wspólne top-3 w 8–9 z 9 miejsc. Na 81 kolumnach
umiarkowanie (0,49–0,83; większa próba 0,37–1,00). Na 149 kolumnach nie (−0,31…0,66). Dla `f0.25_h0` tylko
częściowo na BASE25 (0,26–0,94; większa próba 0,03–0,83), w szerszych kontekstach wcale (−0,71…0,71). Tam, gdzie
kolejność się nie powtarza, różnice między próbkami są tak duże jak rozrzut wyników w rodzinie.

**3. Czy koszt uzasadnia mały pilot selekcji?** Koszt nie jest przeszkodą: ocena jednej konfiguracji (5 foldów ×
prawdziwe minuty i 3 przesunięcia) trwa 0,011–0,11 s, czyli 10–100 razy krócej niż samo wygenerowanie jej kolumn
(0,4–3,0 s). O pilocie decyduje więc sygnał, nie czas. **Rekomendacja:** mały pilot selekcji jest uzasadniony
wyłącznie dla `funl_h0`, od BASE25, z blokami szumu liczonymi obok jako poziom odniesienia; dla `f0.25_h0` nie —
najpierw trzeba rozstrzygnąć, jak oceniać nauczyciela, którego target zmienia się wolno (szczegóły w §8). To
propozycja do decyzji, nic z niej nie zostało uruchomione.

## 1. Co zostało policzone

| Część | Wykonane oceny | Czas |
|---|---|---|
| odtworzenie prototypu (referencja = port) | 111 przypadków syntetycznych | 16 s |
| bank główny | **432** konfiguracje (72 × 2 nauczycieli × 3 konteksty), **2 160** ocen foldów, **8 640** wartości | 66 s |
| powtórzenia (18 konfiguracji) | 3 × 108: seed 38, seed 39, większa próba 32 768 / 8 192 | 24 + 24 + 49 s |
| funkcje BASE+ | 192 | 21 s |
| szum (3 procesy × szerokość 1 / 5 / 28 × 24 bloki) | 1 296 | ok. 3 min |
| szerokość bloku (powielenie, dopełnienie szumem) | 324 | 153 s |
| składniki kontekstów jako kandydaci | 69 | 10 s |

Wynik to średni przyrost statystyki świadka w natach na ocenianą minutę (logarytm naturalny), po odjęciu
`max(0, G1, G2, G3)` z trzech przesunięć, raz, po zsumowaniu minut pięciu foldów. Nie jest to zmierzony spadek
cross-entropy Studenta, procent poprawy ani dokładna ilość nowej informacji.

Wejścia sprawdzone z manifestami: klucz danych `51e2de98e56ee1ff` (naprawione minuty + `base-2.1-mc`, seed 37), hash
maski `a91eaf34d8355ac7` (671 516 minut), sha próbek, konteksty 25 / 73 / 149 i 25 / 81 / 149 kolumn, pula 24 MA +
24 ADX + 24 RP. Próba główna: 8 192 minuty treningu na fold → 4 096 (szukanie reguły) + 2 048 + 2 048 (oszacowania z X),
2 048 minut walidacji.

**Kolumny kandydata obecne już w BASE+:** w banku głównym takich przypadków nie ma — sprawdzone porównaniem
wartości każdej kolumny z każdą kolumną kontekstu (0 z 432). Efekt włączenia kolumn do kontekstu pokazuje osobna
kontrola w §5.

## 2. Odtworzenie prototypu

Referencja (`proba_repo.py`, `enriched=True`, oraz `proba_graniczna.py`) i port uruchomione na tych samych tablicach,
seedach i podziałach: 13 przypadków × 2 reżimy × 3 seedy + 11 przypadków × 3 seedy = 111 porównań. **Wybrana reguła,
amplituda, wynik przed i po przesunięciach oraz źródło oszacowania h są identyczne we wszystkich 111 przypadkach;
największa różnica bezwzględna wynosi 0** (przy 2 i przy 8 wątkach BLAS). Obsługa remisów zachowana. Do tego testu
nie wchodzi adapter rynkowy ani inny podział próbki. Pliki referencji są w `tests/data/rwg_prototype/`, sumy SHA-256
zgodne z archiwum `1e70759c…9391`.

## 3. Znany sygnał, szum i zmiana kierunku (dane syntetyczne)

Mediany z trzech seedów, wynik po przesunięciach; X ma 150 kolumn (`reference_cases.csv`).

| Przypadek | niezależne | czasowo uporczywe (AR 0,98) |
|---|---|---|
| sam szum | −0,0002 | 0,0000 |
| kopia kolumn X | −0,0000 | −0,0008 |
| funkcja jednej kolumny X (x²) | +0,0028 | +0,0013 |
| sygnał spoza X | **+0,0317** | **+0,0201** |
| sygnał + szum σ = 1 / σ = 4 | +0,0145 / +0,0012 | +0,0093 / +0,0011 |
| sygnał + 7 kolumn szumu | +0,0317 (bez zmiany) | +0,0201 (bez zmiany) |
| sygnał widoczny dopiero w parze kolumn / sama jedna z nich | **+0,301** / −0,0003 | **+0,231** / −0,0036 |
| interakcja z kolumną X (XOR) | +0,299 | +0,208 |
| zależność stała | +0,104 | +0,053 |
| zależność odwrócona na walidacji | **−0,281** | **−0,075** |

Drugi skrypt (dane graniczne, seedy 137–139): nowy sygnał +0,023, szum −0,0001, kopia i kwadrat kolumny X 0,0000,
odwrócenie −0,611, czysta para +0,205, iloczyn trzech znaków kolumn X +0,211, iloczyn dwóch znaków 0,0000.

Kontrole ze znanym sygnałem **nie zawiodły**: sygnał jest dodatni, szum zerowy, odwrócenie ujemne, para wykryta.
Zgodnie z decyzją Filipa dodatni wynik funkcji BASE+ (x², iloczyn trzech znaków) jest dopuszczalny i nie jest
odejmowany.

## 4. Ranking główny (24 konfiguracje na rodzinę)

`ranking.csv`; „szum max” = największy wynik bloku szumu tej samej szerokości (1 / 5 / 28 kolumn) w dowolnym z
trzech procesów, na tych samych minutach (72 bloki). „Foldy” = liczba foldów, w których zwycięzca ma G0 > 0.

| Nauczyciel | Kontekst | Rodzina | dodatnie z 24 | zwycięzca | wynik | foldy | 2. miejsce | różnica | szum max | ponad szum max |
|---|---|---|---|---|---|---|---|---|---|---|
| funl_h0 | 25 | MA | 18 | `7092e192c9e81f81` | +0,00292 | 5 | +0,00291 | 0,00001 | −0,00002 | 18 |
| funl_h0 | 25 | ADX | 20 | `ea81bda5efe75126` | +0,00352 | 5 | +0,00308 | 0,00044 | −0,00003 | 20 |
| funl_h0 | 25 | RP | 15 | `388ce4d500809bed` | +0,00170 | 5 | +0,00166 | 0,00004 | −0,00021 | 20 |
| funl_h0 | 81 | MA | 8 | `117d3f40fb81c422` | +0,00132 | 5 | +0,00090 | 0,00042 | +0,00009 | 8 |
| funl_h0 | 81 | ADX | 10 | `ea81bda5efe75126` | +0,00120 | 5 | +0,00048 | 0,00072 | −0,00007 | 10 |
| funl_h0 | 81 | RP | 1 | `93287c8bba173785` | +0,00007 | 3 | −0,00000 | 0,00008 | −0,00010 | 5 |
| funl_h0 | 149 | MA | 2 | `3e379b6c69741270` | +0,00007 | 4 | +0,00005 | 0,00002 | +0,00011 | 0 |
| funl_h0 | 149 | ADX | 2 | `2b37a43c416450ed` | +0,00010 | 3 | +0,00004 | 0,00006 | +0,00006 | 1 |
| funl_h0 | 149 | RP | 3 | `c082c882e7f43311` | +0,00012 | 3 | +0,00006 | 0,00006 | −0,00009 | 3 |
| f0.25_h0 | 25 | MA | 10 | `aa390ccf622fee98` | +0,00866 | 4 | +0,00792 | 0,00075 | +0,00446 | 3 |
| f0.25_h0 | 25 | ADX | 5 | `4972b134edaa7dc5` | +0,00493 | 3 | +0,00129 | 0,00363 | +0,00044 | 4 |
| f0.25_h0 | 25 | RP | 2 | `201cb1fa232e154b` | +0,00328 | 3 | +0,00004 | 0,00324 | +0,00578 | 0 |
| f0.25_h0 | 73 | MA | 2 | `1b064076672984db` | +0,00042 | 3 | +0,00001 | 0,00041 | +0,00632 | 0 |
| f0.25_h0 | 73 | ADX | 1 | `ea81bda5efe75126` | +0,00060 | 2 | −0,00004 | 0,00064 | +0,00677 | 0 |
| f0.25_h0 | 73 | RP | 1 | `0ba562701d1ac0af` | +0,00265 | 3 | −0,00097 | 0,00362 | +0,00246 | 1 |
| f0.25_h0 | 149 | MA | 1 | `9b1789cded5a1523` | +0,00004 | 3 | −0,00013 | 0,00017 | +0,00463 | 0 |
| f0.25_h0 | 149 | ADX | 5 | `199499cc9cfb31b6` | +0,00163 | 1 | +0,00094 | 0,00069 | +0,00077 | 2 |
| f0.25_h0 | 149 | RP | 6 | `137035d5d3ff3778` | +0,00193 | 1 | +0,00188 | 0,00005 | +0,00051 | 4 |

Łącznie 112 z 432 wyników jest dodatnich (przed odjęciem przesunięć 132): `funl_h0` 53 / 19 / 7 z 72 w kontekstach
25 / 81 / 149, `f0.25_h0` 17 / 4 / 12. Kara przesunięć jest niezerowa w 86 przypadkach.

**Rozkład po foldach** (G0 zwycięzcy w foldach 1–5, `fold_values.csv`):

- `funl_h0`, BASE25, ADX: +0,0048 / +0,0036 / +0,0033 / +0,0023 / +0,0036 — równo. MA: +0,0024…+0,0032. RP:
  +0,0009…+0,0029.
- `funl_h0`, 81 kolumn, MA: +0,0013 / +0,0018 / +0,0013 / +0,0014 / +0,0009; ADX: +0,0007…+0,0017.
- `f0.25_h0`, BASE25, MA: −0,0015 / +0,0051 / +0,0143 / +0,0162 / +0,0094; ADX: −0,0097 / −0,0072 / +0,0082 /
  +0,0151 / +0,0182 — wygrana pochodzi z późniejszych foldów.
- `f0.25_h0`, 149 kolumn, ADX i RP: jeden fold +0,041, pozostałe cztery ujemne.

**Czy niemal równe wyniki da się rozróżnić?** Nie. Dwie próbki tych samych konfiguracji różnią się średnio o
0,0002 (`funl_h0`) i 0,0006–0,004 (`f0.25_h0`). Różnice 1. i 2. miejsca rzędu 0,00001–0,00008 (`funl_h0`: MA i RP na
BASE25, wszystko na 149 kolumnach) są poniżej tej granicy — dane wskazują grupę najlepszych, nie pojedynczą
konfigurację. Odróżnialne są: ADX `ea81bda5efe75126` u `funl_h0` na BASE25 (różnica 0,00044, wyżej od drugiego w
5 / 5 foldach) i na 81 kolumnach (0,00072, 5 / 5) oraz MA na 81 kolumnach (0,00042, 5 / 5). Naiwny błąd standardowy
G0 z tabeli (`se_G0_naive`, 0,0002–0,0016) zakłada niezależne minuty i dla `f0.25_h0` jest wyraźnie zaniżony —
pokazuje to rozrzut szumu w §6.

Rodzaj wybranej reguły (2 160 foldów): znak Z × znak kolumny X 86%, pojedyncza kolumna Z 11%, para kolumn Z 4%.
Osłabienie amplitudy (mediana): 0,71 dla reguł z jednej kolumny Z, 0,97 dla interakcji.

### Przykład: ADX `ea81bda5efe75126`

Parametry: `adx_period` 1881, `atr_period` 4, `ma_type_adx` SMA, `ma_type_atr` RMA, `posDM_period` 152 (FWMA),
`negDM_period` 12 (FWMA); 5 kolumn. Zwycięzca rodziny ADX w trzech z 18 grup.

| Nauczyciel | Kontekst | G0 | G1 / G2 / G3 (przesunięcia) | wynik | miejsce w rodzinie | foldy G0 > 0 |
|---|---|---|---|---|---|---|
| funl_h0 | 25 | +0,00352 | −0,00181 / −0,00138 / −0,00147 | **+0,00352** | 1 | 5 |
| funl_h0 | 81 | +0,00120 | −0,00099 / −0,00076 / −0,00081 | **+0,00120** | 1 | 5 |
| funl_h0 | 149 | −0,00014 | −0,00031 / −0,00018 / −0,00053 | −0,00014 | 7 | 2 |
| f0.25_h0 | 25 | −0,00619 | +0,00496 / +0,00815 / −0,00312 | −0,01434 | 24 | 1 |
| f0.25_h0 | 73 | +0,00060 | −0,00197 / −0,00137 / −0,00133 | +0,00060 | 1 | 2 |
| f0.25_h0 | 149 | −0,00809 | −0,00241 / −0,00131 / −0,00280 | −0,00809 | 24 | 0 |

U `funl_h0` na BASE25 reguła to w czterech foldach znak kolumny `di_spread_prev`, w jednym `di_spread`; na 81
kolumnach w trzech foldach ta sama kolumna razy znak kolumny RP z kontekstu; na 149 kolumnach w każdym foldzie
inna interakcja i wynik w okolicy zera. Przyrost maleje wraz z rozbudową BASE+. Ta sama konfiguracja u `f0.25_h0`
jest raz pierwsza, dwa razy ostatnia — tak wygląda brak powtarzalności u tego nauczyciela. Przykład wybrany
mechanicznie (największy wynik zwycięzcy grupy, MA `aa390ccf622fee98` u `f0.25_h0` na BASE25) jest w `example.json`:
+0,00866 → −0,00037 → −0,00254 w kontekstach 25 / 73 / 149 i wynik ujemny w każdym kontekście `funl_h0`.

## 5. Łatwiejsza reprezentacja rynkowego BASE+

**Funkcje kolumn BASE+** (`controls_repr.csv`). W każdym kontekście 8 losowań trzech kolumn (deterministycznie z nazw
kolumn, bez q i bez wyników): kopia kolumny, kwadrat jej wartości po skalowaniu, iloczyn znaków dwóch i trzech
kolumn. Nazwy kolumn i wzory są w tabeli i w planie. Mediana / maksimum z 8 losowań obok najlepszej rzeczywistej
konfiguracji tego samego kontekstu:

| Nauczyciel | Kontekst | kopia | kwadrat | iloczyn 2 znaków | iloczyn 3 znaków | najlepsza rzeczywista |
|---|---|---|---|---|---|---|
| funl_h0 | 25 | +0,00014 / +0,00077 | +0,00015 / +0,00058 | −0,00021 / +0,00004 | −0,00023 / −0,00003 | +0,00352 |
| funl_h0 | 81 | −0,00018 / −0,00005 | −0,00026 / −0,00011 | −0,00021 / −0,00005 | −0,00033 / −0,00009 | +0,00132 |
| funl_h0 | 149 | −0,00023 / +0,00001 | −0,00023 / −0,00013 | −0,00027 / −0,00004 | −0,00040 / −0,00022 | +0,00012 |
| f0.25_h0 | 25 | −0,00102 / +0,00254 | −0,00099 / −0,00031 | −0,00076 / −0,00027 | −0,00062 / +0,00017 | +0,00866 |
| f0.25_h0 | 73 | −0,00098 / +0,00082 | −0,00091 / +0,00026 | −0,00126 / −0,00007 | −0,00075 / +0,00018 | +0,00265 |
| f0.25_h0 | 149 | −0,00153 / +0,00099 | +0,00006 / +0,00072 | −0,00106 / +0,00373 | −0,00171 / −0,00042 | +0,00193 |

U `funl_h0` na BASE25 kopia i kwadrat kolumny BASE+ dostają do 0,0006–0,0008, czyli około jednej piątej wyniku
najlepszej rzeczywistej konfiguracji (kwadrat jest dodatni w 7 z 8 losowań). W szerszych kontekstach `funl_h0` efekt
znika. U `f0.25_h0` pojedyncze konstrukcje sięgają +0,0025 (kopia `htf_range_log_1d`) i +0,0037 (iloczyn dwóch znaków
kolumn RP na 149 kolumnach — więcej niż najlepsza rzeczywista konfiguracja tego kontekstu), przy medianach ujemnych.
Zgodnie z decyzją to skala efektu, nie próg i nie korekta.

**Konfiguracje już obecne w BASE+** (`controls_members.csv`). Każdy składnik najszerszego kontekstu oceniony jako
kandydat we wszystkich trzech kontekstach:

| Nauczyciel | Kontekst | kolumny w BASE+ | liczba | min / mediana / maks | dodatnie |
|---|---|---|---|---|---|
| funl_h0 | 25 | nie | 13 | +0,00041 / +0,00307 / +0,00398 | 13 |
| funl_h0 | 81 | nie | 11 | −0,00052 / +0,00043 / +0,00122 | 9 |
| funl_h0 | 81 | **tak** | 2 | −0,00079 / −0,00040 / −0,00001 | 0 |
| funl_h0 | 149 | **tak** | 13 | −0,00064 / −0,00039 / −0,00001 | 0 |
| f0.25_h0 | 25 | nie | 10 | −0,03372 / +0,00182 / +0,00673 | 7 |
| f0.25_h0 | 73 | nie | 8 | −0,00799 / −0,00256 / −0,00024 | 0 |
| f0.25_h0 | 73 | **tak** | 2 | −0,00125 / −0,00099 / −0,00073 | 0 |
| f0.25_h0 | 149 | **tak** | 10 | −0,00493 / −0,00234 / +0,00234 | 2 |

U `funl_h0` ta sama konfiguracja ma wynik dodatni, zanim trafi do kontekstu (13 / 13 na BASE25), i niedodatni po
włączeniu jej kolumn (0 / 15). Np. MACD `2317d5baaf20a0f6`: +0,00398 → +0,00122 → −0,00030. U `f0.25_h0` dwa bloki RP
obecne w kontekście dostają +0,0015 i +0,0023 — to poziom rozrzutu tego nauczyciela, nie informacja.

## 6. Czysty szum i szerokość bloku

Trzy procesy generowane niezależnie od q i rynku: niezależny, AR(1) 0,98 na minutę, AR(1) o półokresie jednej doby;
24 bloki po 28 kolumn, szerokości 1 / 5 / 28 zagnieżdżone; oceniane na tych samych minutach co bank
(`controls_noise.csv`). Średnia ± odchylenie i maksimum z 72 ocen (24 bloki × 3 konteksty):

| Nauczyciel | Proces | 1 kolumna (do 165 reguł) | 5 kolumn (do 835) | 28 kolumn (do 4 998) | dodatnie z 216 |
|---|---|---|---|---|---|
| funl_h0 | niezależny | −0,00032 ± 0,00013; maks. +0,00004 | −0,00046 ± 0,00018; +0,00006 | −0,00061 ± 0,00020; −0,00010 | 2 |
| funl_h0 | AR 0,98 | −0,00030 ± 0,00017; +0,00010 | −0,00042 ± 0,00020; −0,00005 | −0,00068 ± 0,00024; −0,00009 | 2 |
| funl_h0 | AR doba | −0,00028 ± 0,00018; +0,00011 | −0,00042 ± 0,00016; 0,00000 | −0,00054 ± 0,00024; −0,00010 | 4 |
| f0.25_h0 | niezależny | −0,00059 ± 0,00047; +0,00038 | −0,00099 ± 0,00053; +0,00006 | −0,00136 ± 0,00062; +0,00018 | 7 |
| f0.25_h0 | AR 0,98 | −0,00106 ± 0,00059; +0,00059 | −0,00145 ± 0,00084; +0,00006 | −0,00199 ± 0,00100; +0,00024 | 7 |
| f0.25_h0 | AR doba | **−0,00684 ± 0,00684; +0,00632** | **−0,01009 ± 0,00731; +0,00677** | **−0,01524 ± 0,00906; +0,00578** | 25 |

- **Szum nie jest systematycznie nagradzany:** średnia jest ujemna w każdej z 54 komórek (nauczyciel × kontekst ×
  proces × szerokość); dodatnich jest 47 z 1 296 ocen (3,6%).
- **Więcej wypróbowanych reguł nie podnosi wyniku:** średnia spada z szerokością bloku (u `funl_h0` z −0,0003 do
  −0,0006), maksimum nie rośnie.
- **Problem dotyczy `f0.25_h0` i wolnego szumu:** rozrzut ±0,007…0,009 i pojedyncze wyniki do +0,0068 są tej samej
  wielkości co najlepsze rzeczywiste konfiguracje tego nauczyciela. Średnio szum przegrywa, ale pojedynczej
  dodatniej oceny nie da się odróżnić od przypadku. U `funl_h0` ten sam szum ma rozrzut ±0,0002.

Prawdopodobna przyczyna (wniosek z konstrukcji nauczycieli, nie osobny pomiar): `f0.25_h0` może otworzyć pozycję
średnio najwyżej raz na cztery doby, więc jego q zmienia się w skali dni i 2 048 minut walidacji zawiera niewiele niezależnych
odcinków; wolno zmienna kolumna może przypadkiem pokryć się z takim odcinkiem. Przesunięcie o co najmniej 10% bloku
(ponad 7 dób) rozrywa to pokrycie, więc kara go nie zdejmuje.

**Stały rzeczywisty kandydat** (pierwsza konfiguracja podzbioru w każdej rodzinie; `controls_width.csv`):

| Zmiana bloku | oceny | zmiana wyniku: średnia (min … maks) | wynik wyższy / niższy |
|---|---|---|---|
| powielenie kolumn ×2 i ×5 | 36 | 0 (dokładnie ten sam wynik i ta sama reguła) | 0 / 0 |
| + 4 kolumny niezależnego szumu | 144 | −0,00017 (−0,00164 … +0,00050) | 21 / 73 |
| + 27 kolumn niezależnego szumu | 144 | −0,00045 (−0,00242 … +0,00124) | 5 / 105 |

Powielenie niczego nie zmienia. Dopełnienie szumem zwykle obniża wynik: w części foldów reguła z kolumn szumu
wypiera regułę kandydata (ta sama reguła zostaje średnio w 3,5 z 5 foldów przy 4 kolumnach i w 2,3 przy 27).
Szersze bloki nie mają premii; mają niewielką stratę, gdy część kolumn jest bezużyteczna.

## 7. Powtarzalność rankingu

Te same 18 konfiguracji (6 z rodziny, wybór seedem 37 przed wynikami), oba nauczyciele, trzy konteksty; seed naprawy
37. Korelacja rang Spearmana liczona w rodzinie na identycznej szóstce względem próby głównej (rangi średnie przy
remisach; żadna grupa nie miała stałego wektora wyników, więc nie ma grup bez określonej korelacji). Top-3: kolejność
według wyniku, remisy według klucza. Zakres z trzech rodzin (`repeat.csv`, wyniki w `repeat_scores.csv`):

| Nauczyciel | Kontekst | Spearman: seed 38 | seed 39 | większa próba | wspólne top-3 z 9 (38 / 39 / większa) | średnia różnica wyniku | rozrzut wyników w rodzinie |
|---|---|---|---|---|---|---|---|
| funl_h0 | 25 | 0,83 … 1,00 | 0,94 … 0,94 | 0,60 … 1,00 | 9 / 8 / 8 | 0,00021 | 0,00119 |
| funl_h0 | 81 | 0,49 … 0,83 | 0,66 … 0,83 | 0,37 … 1,00 | 7 / 7 / 7 | 0,00024 | 0,00042 |
| funl_h0 | 149 | −0,31 … 0,26 | 0,14 … 0,66 | 0,09 … 0,37 | 4 / 6 / 6 | 0,00024 | 0,00019 |
| f0.25_h0 | 25 | 0,83 … 0,94 | 0,26 … 0,71 | 0,03 … 0,83 | 8 / 6 / 6 | 0,00138 | 0,00573 |
| f0.25_h0 | 73 | −0,14 … 0,37 | −0,71 … 0,71 | −0,03 … 0,20 | 4 / 4 / 3 | 0,00162 | 0,00174 |
| f0.25_h0 | 149 | 0,09 … 0,66 | −0,31 … 0,31 | −0,20 … 0,09 | 6 / 4 / 4 | 0,00130 | 0,00115 |

Kolejność powtarza się tam, gdzie rozrzut wyników w rodzinie jest kilkukrotnie większy od różnicy między próbkami
(`funl_h0` na BASE25: 0,0012 wobec 0,0002). Gdy oba są równe, ranking jest losowy. Przy losowej kolejności oczekiwane
jest 4,5 wspólnego miejsca z 9 — wartości 3–6 nie świadczą o zgodności.

**Tło: zapisane wyniki A, B i v5** (te same konfiguracje i próbki; tylko zgodność kolejności w rodzinie,
`background.csv`). Na BASE25 u `funl_h0` nowa metryka porządkuje konfiguracje podobnie jak v5 (Spearman 0,91–0,96),
A (0,86–0,90) i B (0,73–0,90). U `f0.25_h0` zgodność jest dla MA (0,85–0,93) i częściowa dla ADX (0,49–0,67), a dla RP
brak (−0,54…0,25). W szerszych kontekstach zgodności z A i B nie ma u żadnego nauczyciela poza MA / ADX `funl_h0`
na 81 kolumnach (0,66–0,75). Zgodność metod nie jest dowodem poprawności żadnej z nich.

## 8. Rekomendacja następnego kroku (do decyzji)

Podstawa: (a) znany sygnał, szum, para kolumn i odwrócenie zależności są oceniane poprawnie; (b) szum rynkowy nie
jest systematycznie nagradzany i szerokość bloku nie daje premii; (c) u `funl_h0` na BASE25 i częściowo na 81
kolumnach konfiguracje są rozróżnialne i kolejność się powtarza; (d) u `f0.25_h0` oraz na 149 kolumnach wyniki
rzeczywistych konfiguracji są nieodróżnialne od szumu — to nie jest porażka kontroli ze znanym sygnałem, tylko brak
rozróżnialnego sygnału przy tej próbce; (e) koszt oceny jest pomijalny wobec generowania cech.

Propozycje, w kolejności:

1. **Mały pilot selekcji tylko dla `funl_h0`, od BASE25**, z blokami szumu liczonymi w każdym kroku jako poziom
   odniesienia. Pilot odpowiedziałby na pytanie, którego ta próba nie stawia: czy wygrane utrzymują się, gdy BASE+
   rośnie o własne, wybrane tą metryką kolumny (tu konteksty pochodziły z historycznych sekwencji v5).
2. **`f0.25_h0` przed pilotem wymaga osobnej decyzji**, co zmienić w próbkowaniu lub ocenie nauczyciela o wolno
   zmiennym targecie. Możliwości do rozważenia: więcej minut walidacji, ocena na pełnych blokach, przesunięcia
   krótsze od czasu trwania pozycji. Żadna z nich nie była tu sprawdzana.
3. Pełna kampania 216 nauczycieli i TPE — poza zakresem; ta próba ich nie uzasadnia ani nie wyklucza.

Ograniczenia: dwóch nauczycieli; trzy rodziny generatorów; próbka 8 192 / 2 048 minut na fold (większa próba tylko
dla 18 konfiguracji); konteksty 73 / 81 / 149 kolumn to prefiksy historycznych sekwencji v5, nie zestawy wybrane tą
metryką; kolejność prawdziwej przydatności konfiguracji nie jest znana; jedna reguła ±1 na blok — konfiguracja
z kilkoma niezależnie użytecznymi kolumnami nie dostaje więcej niż z jedną.

## 9. Koszt (zmierzony)

Sprzęt: i7-13650HX (20 wątków logicznych), 63,7 GB RAM; `.venv` (numpy 2.5.4, scipy 1.18.1, OpenBLAS). Jeden proces,
4 wątki BLAS; GPU nieużywane i niesprawdzane (operacje to małe mnożenia macierzy i rozkłady Cholesky'ego do
518 kolumn). Wszystko poniżej zmierzono na próbce 8 192 / 2 048 minut na fold — **nie jest to pomiar czasu na
wszystkich minutach** (`costs.json`).

| Operacja | 25 kolumn | 73–81 kolumn | 149 kolumn |
|---|---|---|---|
| złożenie kontekstu X z magazynu cech (raz na nauczyciela i kontekst) | 0,02 s | 0,44–0,57 s | 1,1–1,2 s |
| przygotowanie foldu (adapter X, część X i część q; raz na nauczyciela, kontekst, fold, próbkę) | 0,03 s | 0,08–0,10 s | 0,17–0,18 s (maks. 0,20) |
| ocena konfiguracji MA (1 kolumna), 5 foldów × 4 ustawienia: mediana / maks. | 0,011 / 0,013 s | 0,022 / 0,028 s | 0,039 / 0,059 s |
| ocena ADX (5 kolumn) | 0,024 / 0,032 s | 0,034–0,036 / 0,045 s | 0,053 / 0,060 s |
| ocena RP (28 kolumn) | 0,076 / 0,086 s | 0,084–0,090 / 0,100 s | **0,106 / 0,120 s** |

- Wygenerowanie kolumn jednej konfiguracji z 715 032 minut: MA 0,40 s (pierwsze wywołanie 0,96 s), ADX 2,98 s,
  RP 1,94 s; odczyt gotowych kolumn z magazynu 0,03 / 0,05 / 0,25 s.
- Cały bank 432 ocen: 66 s (pierwszy przebieg) i 77 s (powtórka z przerwaniem). W tym: ocena 21,9 s, odczyt kolumn
  kandydatów 7,7 s, złożenie kontekstów 3,4 s, przygotowanie 30 foldów 3,0 s, wczytanie danych 0,2 s; reszta
  (ok. 40 s) to diagnostyka tej próby — porównanie każdej kolumny kandydata z kolumnami kontekstu na 672 tys.
  minut — i zapis rekordów. Szczyt RAM procesu 4,4 GB.
- Jedna ocena od zera, łącznie z wczytaniem danych i przygotowaniem pięciu foldów: 0,8 s (MA, 25 kolumn), 1,9 s
  (ADX, 73 kolumny), 3,9 s (RP, 149 kolumn).
- Większa próba (32 768 / 8 192): 108 ocen w 49 s razem z przygotowaniem.

**Sprawdzenia:** powtórka całego banku w osobnym katalogu, przerwana po 102 rekordach i wznowiona z pustymi
pamięciami podręcznymi, daje 432 / 432 rekordy identyczne co do bitu z bankiem; trzy pojedyncze oceny od zera są
identyczne z bankiem; kolumny wygenerowane od nowa są równe magazynowi (3 / 3).

**Prognoza (nie pomiar)** dla historycznego budżetu ok. 1,34 mln ocen planu rodziny v5. Założenia: ta sama próbka
8 192 / 2 048 na fold, jeden proces z 4 wątkami BLAS, przygotowanie foldów raz na study (3 888 study × 5 foldów ×
≤ 0,2 s ≈ 1 h łącznie), czas oceny 0,011–0,106 s zależnie od szerokości bloku i kontekstu. Sama metryka zajęłaby
wtedy 4–40 godzin procesu; plan v5 szacował całość na ok. 211 h przy 2 procesach. Generowanie kolumn (0,4–3 s na
konfigurację dla zmierzonych tu rodzin) jest poza metryką i przy takiej ocenie staje się kosztem dominującym. Czas
innych rodzin generatorów i wersji na wszystkich minutach nie był mierzony.

## 10. Odtworzenie

```powershell
scripts\run_feature_rule_gain_trial.ps1              # wszystko: Reference, Plan, Main, Controls, Repeat, Costs, Report
scripts\run_feature_rule_gain_trial.ps1 -Status      # stan (nic nie liczy)
scripts\run_feature_rule_gain_trial.ps1 -Main        # wznowienie: gotowe rekordy banku nie są liczone ponownie
scripts\run_feature_rule_gain_trial.ps1 -One funl_h0__tau0.001__W15__tev2 ctx25 ea81bda5efe75126   # jedna ocena od zera
scripts\run_feature_rule_gain_trial.ps1 -Tests       # testy tej próby, poprzedniego porównania i strażnik polityki wydajności
```

Wznowienie nie zmienia losowań ani parametrów; krok rynkowy odmawia startu bez zaliczonego `-Reference`. Dane:
`data/results/featgen/rule_gain_trial/` (poza Git): `plan.json`, `bank/<wariant>.jsonl`, `timing/prep.jsonl`,
`reference.json`, `costs.json`, `checks.json`. Tabele w `reports/rule_gain_trial/`: `main_scores.csv` (432),
`fold_values.csv` (2 160 foldów × 4 wartości), `ranking.csv`, `repeat.csv`, `repeat_scores.csv`,
`controls_repr.csv`, `controls_noise.csv`, `controls_width.csv`, `controls_members.csv`, `reference_cases.csv`,
`background.csv`, `example.json`, `costs.json`, `summary.json`.

Adapter rynkowy (`rwg-adapter-1.0`, osobno od wzoru `rwg-1.0`): mediana / IQR z części szukania reguły, brak → 0 +
wskaźnik, gdy braki występują w tej części; nowe braki bez wskaźnika kodowane medianą i zliczane (616 w X, 984 w Z
w całym banku głównym); żaden wiersz nie jest usuwany zależnie od kandydata.
