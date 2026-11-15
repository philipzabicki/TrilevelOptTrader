# Mała poprawka do zamrożonej prognozy BASE+ a zwykła v5 — wynik próby (2026-11-15)

Na `f0.25_h0`, w 192 nowych sparowanych realizacjach, **zaszytą cechę ponad szum i brak dodatku wybrała nowa metoda
60 razy na 192 (31,3%), a zwykła v5 59 razy na 192 (30,7%)**; różnica +0,5 p.p. (95%: −3,6…+5,2). **Czysty szum
(przynajmniej jedna z dwóch niezależnych cech ponad zero w przypadku `N`) nowa metoda wybrała 55 razy na 192 (28,6%),
zwykła v5 49 razy na 192 (25,5%)**; różnica +3,1 p.p. (−2,6…+8,9). **Wynik nie został przeniesiony na `funl_h0`,
bo transfer nie był liczony**: nie zaszedł żaden z dwóch warunków zapisanych w planie. Dolna granica różnicy w `Ps`
jest ujemna (zawiodła precyzja: różnica punktowa to jedna realizacja), a szum w `N` nowa metoda wybrała punktowo
częściej. Nie ma podstawy, żeby zastąpić zwykłą v5 tą poprawką.

Instrukcja: `TRILEVELOPTTRADER_TEST_ZAMROZONEJ_PROGNOZY_BASE.md`. Kontrakt:
[docs/v5_frozen_forecast_contract.md](../docs/v5_frozen_forecast_contract.md). Plan `f32b0473a8e59bf8` zapisany przed
wynikami na kodzie `f0c13c4` (czyste drzewo robocze). Tabele: `reports/v5_frozen_forecast/` (`plan.json`,
`summary.json`, `realisations_stage1.csv`).

## 1. Co porównano

Obie metody dostają w każdej realizacji ten sam target, te same dwie cechy, foldy, maskę, przesunięcia i tę samą
referencję `F_ctrl = F0 + D_X` (ten sam mianownik, ta sama prognoza pustego dodatku).

| Metoda | Prognoza z kandydatem |
|---|---|
| `v5` (obecna) | F0 + korekta drzewiasta uczona z X i Z; może przebudować podziały na starych kolumnach |
| `fz` (mała poprawka) | zamrożone F_ctrl + liniowa poprawka z `z` i `z · (p_LONG − p_SHORT)`, kara 0,01 / 2 · Σ w², Σ \|w\| ≤ 0,25 na logit |

Zmieniają się naraz dwie rzeczy: możliwość przebudowy starych podziałów i postać korekty. Wynik porównuje dwie
kompletne procedury i nie rozdziela tych dwóch różnic.

## 2. Wyniki na `f0.25_h0` (192 realizacje, przedziały 95% z 10 000 losowań całych realizacji)

### Decyzje główne

| Scenariusz i decyzja | Nowa (`fz`) | Zwykła v5 | Różnica nowa − stara |
|---|---|---|---|
| **`Ps`**: zaszyta > niezależna i > 0 | 60 / 192 = 31,3% (25,0–38,0) | 59 / 192 = 30,7% (24,5–37,5) | +0,5 p.p. (−3,6…+5,2) |
| **`N`**: przynajmniej jedna cecha szumu > 0 | 55 / 192 = 28,6% (22,4–34,9) | 49 / 192 = 25,5% (19,3–31,8) | +3,1 p.p. (−2,6…+8,9) |
| `Pw`: zaszyta > niezależna i > 0 | 34 / 192 = 17,7% (12,5–23,4) | 35 / 192 = 18,2% (13,0–24,0) | −0,5 p.p. (−3,6…+3,1) |
| `Rs`: zaszyta dostaje wynik ujemny | 176 / 192 = 91,7% (87,5–95,3) | 181 / 192 = 94,3% (90,6–97,4) | −2,6 p.p. (−5,2…0,0) |
| `Rs`: mimo odwrócenia pokonuje szum i pusty dodatek | 16 / 192 = 8,3% (4,7–12,5) | 10 / 192 = 5,2% (2,1–8,3) | +3,1 p.p. (+1,0…+5,7) |

Zgodność decyzji w tych samych realizacjach:

| | Obie tak | Tylko nowa | Tylko stara | Żadna |
|---|---|---|---|---|
| `Ps`: wybór właściwej cechy | 50 | 10 | 9 | 123 |
| `N`: wybór szumu | 36 | 19 | 13 | 124 |

- W `Ps` nowa metoda była lepsza wyłącznie w 10 realizacjach, stara wyłącznie w 9; w 173 decyzja była ta sama.
- W `N` lepsza (bez wyboru szumu) była wyłącznie nowa w 13 realizacjach, wyłącznie stara w 19; w 160 decyzja była ta
  sama. Górna granica przedziału dopuszcza wzrost wyboru szumu o 8,9 p.p.
- W `Rs` nowa metoda jest wyraźnie gorsza: odwróconą cechę wybrała w 6 realizacjach, w których stara jej nie wybrała,
  i w żadnej odwrotnie.
- Dodatni remis sygnału z szumem nie wystąpił w żadnej metodzie ani scenariuszu (0 / 192).

### Dlaczego transfer nie ruszył

Reguła `v5fz-transfer-1.0` wymagała dolnej granicy różnicy w `Ps` powyżej zera oraz liczby wyborów szumu w `N` nie
większej niż w v5. Wyszło −3,6 p.p. oraz 55 wobec 49.

- **Rozpoznawanie sygnału:** nie jest gorsze ani lepsze; 60 wobec 59.
- **Precyzja:** przy 192 realizacjach przedział różnicy ma około ±4,4 p.p.; przewagi tej wielkości próba nie wykryje.
- **Wybór szumu:** punktowo częstszy w nowej metodzie w `N` (+6 realizacji) i w `Pw` (niezależna cecha dodatnia
  i powyżej zaszytej: 25 wobec 17, +4,2 p.p., przedział 0,0…+8,3).

### Etapy w `Ps` i `N`

| | Nowa (`fz`) | Zwykła v5 |
|---|---|---|
| `Ps`: surowy wynik zaszytej > 0 | 93 | 96 |
| `Ps`: wynik zaszytej po przesunięciach > 0 | 62 | 60 |
| `Ps`: kara przesunięć zaszytej > 0 | 117 | 131 |
| `Ps`: zaszyta > niezależna, ale wynik ≤ 0 | 51 | 50 |
| `Ps`: niezależna > 0 i powyżej zaszytej | 21 | 19 |
| `Ps`: wygrywa pusty dodatek | 111 | 114 |
| `Ps`: mediana surowej poprawy CE zaszytej (względna) | −0,00019 | −0,000005 |
| `Ps`: mediana wyniku zaszytej | −0,00126 | −0,00099 |
| `N`: mediana dodatnich wyników szumu | 0,00100 | 0,00082 |
| `N`: maksimum wyniku szumu | 0,0102 | 0,0080 |

W v5 zaszyta cecha weszła do drzewa we wszystkich 192 realizacjach (średnio w 4,8 foldach z 5).

### Wielkość dopasowanych poprawek (960 dopasowań na wiersz: 192 realizacje × 5 foldów)

| Target treningu, cecha | Mediana Σ\|w\| LONG / SHORT | Udział na granicy 0,25 | Mediana maks. zmiany logitu | Mediana zysku CE w treningu | Mediana współczynnika `z` LONG / SHORT |
|---|---|---|---|---|---|
| `N`, szum | 0,151 / 0,152 | 26% | 0,095 | 0,00090 | −0,003 / +0,017 |
| `Pw`, zaszyta | 0,158 / 0,156 | 30% | 0,099 | 0,00107 | +0,025 / −0,026 |
| `Pw`, niezależna | 0,150 / 0,152 | 26% | 0,095 | 0,00091 | −0,001 / +0,017 |
| `Ps`, zaszyta | 0,179 / 0,187 | 41% | 0,115 | 0,00160 | +0,092 / −0,103 |
| `Ps`, niezależna | 0,151 / 0,151 | 27% | 0,095 | 0,00092 | +0,001 / +0,016 |

Poprawka znajduje właściwy kierunek zaszytej cechy (LONG w górę, SHORT w dół). Jednocześnie na czystym szumie
uczy się w treningu poprawki niewiele mniejszej: mediana sumy współczynników 0,15 wobec 0,18 i zysk CE 0,0009 wobec
0,0016. Limit 0,25 i kara 0,01 nie odróżniają więc powolnego szumu od sygnału tej wielkości na 8 192 minutach.
Mediana współczynnika przy `z · (p_LONG − p_SHORT)` jest bliska zera. Solver kończył w 37–80 iteracjach, bez
żadnego niedokończonego dopasowania.

## 3. Kontrole

- **Odtworzenie przed nowymi losowaniami:** 72 / 72 zapisanych rekordów dokładnie. Ścieżka `full` poprzedniej próby
  na realizacjach 0–2 (sumy foldów, surowy wynik, trzy przesunięcia, kara, wynik) oraz oceny v5 z `fdf62d6` na
  realizacjach 0–2 obu nauczycieli.
- **Referencja:** `F0 + D_X` odtwarza sumy strat kontrolnych na treningu i walidacji w każdym foldzie każdej
  realizacji; obie metody mają identyczny `L_control`.
- **Podmiana samego targetu walidacji:** współczynniki poprawki bitowo te same, sumy walidacji inne.
- **Zmiana Z:** `F_ctrl` bez zmian (hash przed i po każdej parze ocen).
- **Pusty i stały blok:** dokładnie prognoza kontrolna, wynik 0.
- **Bank i wznowienie:** realizacje 0 i 101 policzone z cache oraz 57 bez cache są równe bankowi.
- **Brak powtórzeń losowań:** 0 wśród 1 200 ścieżek cech (768 nowych, 384 z próby prefiksów, 48 z wyboru metryki).
- **Testy:** 16 testów tej próby (zgodność z niezależnym solverem SLSQP, gradient, rzut na kulę L1, zerowa poprawka,
  remisy, braki, sam wskaźnik braku, duplikaty, wiele kolumn, ręcznie liczony przykład przesunięcia).

## 4. Bloki rzeczywiste na oryginalnym targecie `f0.25_h0` (sprawdzenie działania i kosztu, bez selekcji)

| Blok | Kolumny | Wynik v5 | Wynik `fz` | Ocena v5, 5 foldów | Ocena `fz`, 5 foldów | Iteracje `fz` na fold |
|---|---|---|---|---|---|---|
| MA `9bb2e830` | 1 | +0,00714 | +0,01419 | 0,05 s | 0,16 s | 43–65 |
| ADX `4a40110c` | 5 | +0,00093 | +0,00159 | 0,10 s | 0,66 s | 115–138 |
| RP `ac5539d5` | 28 | +0,01649 | +0,02084 | 0,24 s | 2,33 s | 225–278 |

Wynik v5 jest we wszystkich trzech równy zapisanemu rekordowi `v5_base`. Bloki wzięto jako pierwsze swojej rodziny
w zapisanej kolejności. Poprawka dochodzi do granicy 0,25 w prawie wszystkich foldach. Trzy bloki nie są porównaniem
metod: nie mają znanej odpowiedzi.

## 5. Koszt

Sprzęt: i7-13650HX, 20 wątków logicznych, 64 GB RAM, Numba 0.68.1 z 8 wątkami, NumPy 2.5.4, bez GPU.

| Pozycja | Czas |
|---|---|
| Cały etap 192 realizacji | 500 s, szczyt RAM 1,16 GB |
| w tym wspólne przygotowanie (F0 + D_X, 1 920 foldów) | 287 s |
| w tym oceny v5 / `fz` (po 5 760 ocen foldu) | 53 s / 143 s |
| Przygotowanie jednego targetu, 5 foldów, bez cache | 0,71 s (F0 0,60 s) |
| To samo z cache | 0,12 s |
| Ocena jednokolumnowego kandydata, 5 foldów | v5 0,043 s, `fz` 0,099 s |
| Plan / kontrole / weryfikacja / bloki rzeczywiste | 17 s / 26 s / 9 s / 20 s |

Mała poprawka jest około 2× droższa od korekty drzewiastej dla jednej kolumny i około 10× dla 28 kolumn.

## 6. Wniosek

Na `f0.25_h0` mała poprawka do zamrożonej prognozy nie wybiera zaszytej cechy częściej niż zwykła v5 (60 wobec 59
na 192), a szum i odwróconą cechę wybiera punktowo częściej. Próba kończy się na pierwszym Oracle'u. Budżet 192
realizacji na `funl_h0` nie został użyty. Sam binarny sygnał nie rozstrzyga o 216 nauczycielach ani o szerokich
konfiguracjach.

## 7. Odtworzenie

```powershell
scripts\run_v5_frozen_forecast.ps1            # cały przebieg; gotowe realizacje pomijane, F0 z cache
scripts\run_v5_frozen_forecast.ps1 -One 0     # jedna ocena: realizacja 0, porównana z bankiem
scripts\run_v5_frozen_forecast.ps1 -Tests     # testy
scripts\run_v5_frozen_forecast.ps1 -Status
```

Commit kodu, configu i testów przed wynikami: `f0c13c4`.
