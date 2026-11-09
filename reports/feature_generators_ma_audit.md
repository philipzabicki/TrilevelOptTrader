> **HISTORYCZNY (ma-2.0, pilot 2026-11-08, ceny całego zakresu).** Bieżące rozliczenie każdej średniej (ma-2.1, tylko development): [feature_generators_ma_changes.md](feature_generators_ma_changes.md). Reguła „W > burn-in = niedopuszczalny” i wyłączenie VIDYA p ≥ 100 zostały cofnięte.

# Audyt średnich (MA) — wyniki, poprawki, domeny, koszty stanu

Stan: 2026-11-09. Kod `src/trilevel_v1/featgen/ma.py` (`ma-2.0`), audyt `featgen/audit_ma.py` → `data/results/featgen/ma_audit.json`, testy `tests/test_featgen_ma.py`. Kontrakt: [docs/feature_generators_contract.md](../docs/feature_generators_contract.md) §3.

## 1. Źródło i ustalenia na nim (wykonane, nie tylko przegląd)

`5min_up_down_pred/features/ta_custom_ma.py`, blob `7526fa01a0d0a941a0def9714e29f30c94d18fd0` (instrukcja: `7526fa01…` — zgodny). Import kopii pliku (repo źródłowe nie jest modyfikowane).

| Hipoteza instrukcji | Wynik na kodzie źródłowym | Decyzja w `ma-2.0` |
| --- | --- | --- |
| GMA_or_SMA zależy od przyszłości | przyszła wartość −1 zmienia przeszły prefiks o 1.34 USD | usunięty wybór globalny; GMA tylko dla wejść > 0 (NaN w oknie poza domeną) |
| VIDYA / LSMA niezainicjalizowane | skończone śmieci w rozgrzewce: VIDYA 19/19, LSMA 19/19 | NaN do lookback; LSMA ≡ LINREG |
| CWMA przesunięcie | wartość w t=5 = okno kończące się w t=4: True; rozgrzewka zerami: True | FIR z oknem kończącym się w t; FWMA na nim |
| NadarayWatson p=1 | 1 z 3000 wartości | p=1 → wynik = wejście |
| HullMA rozgrzewka p + ⌊√p⌋ − 1 próbek | pierwszy indeks {'4': 4, '9': 10, '16': 18, '100': 108} = p + ⌊√p⌋ − 2 | wzór potwierdzony, p ≥ 4 |
| Sumy: dryf i NaN | po jednej luce NaN do końca serii: {'LINEARREG_fast': True, 'GMA': True, 'VWMA': True, 'RMA': True}; LINEARREG_fast po 2 mln kroków: 2.47e-10 wzgl. (ma-2.0: 8.80e-15) | sumy bez NaN, odbudowa co p kroków |
| GMA dla wejść ≤ 0 | GMA(−5, −5, …) = 5 (abs) | domena > 0 |
| MGD start | wiodący NaN → 0 skończonych wartości | start od 1. poprawnej |
| RMA / MGD / VIDYA / FBA pamięć rekurencyjna | nie jest powodem odrzucenia | rozgrzewka mierzona (§3) |

Inne ustalenia: `VIDYA` nie była w `MA_FUNCS` (nieużywana przez generatory źródła); MAMA ignoruje period; `NWMA_UNIF` ≡ SMA i `NWMA_TRIA` ≡ WMA (wagi), `LWMA` ≡ talib WMA — duplikaty usunięte. EHMA/LMA/SHMMA/AHMA (`tindicators`) i MAMA: **nieprzeniesione** (brak biblioteki do weryfikacji semantyki / brak parametru).

## 2. Testy (wykonane)

`tests/test_featgen_ma.py` (331 przypadków, wszystkie zaliczone): przyczynowość prefiksu z przyszłym skokiem, zerem i wartością ujemną; batch = 10 losowych porcji z zapisem/odczytem stanu = pojedyncze kroki (bitowo); indeks pierwszej wartości = wzór; stała seria; powrót po NaN (rekurencje: identyczne jak seria bez luki); domena GMA/MGD; dryf po 400 tys. kroków ≤ 1e-12 wzgl.; FIR vs konwolucja numpy (wagi wyprowadzone niezależnie); niepoprawne parametry; puste wejście; zgodność z TA-Lib 0.8.3 (SMA, EMA, WMA, KAMA, DEMA, TEMA, T3, LINEARREG ≤ 1e-12; TRIMA nieparzysta ≤ 1e-9 — dryf TA-Lib).

## 3. Rzeczywiste dane: rozgrzewka, przyczynowość, numeryka, koszt

Close z 850030 poprawnych świec (luki pominięte jak w generatorach). Rozgrzewka W(tol): 12 startów rozłożonych na 5–85% szeregu, błąd vs przebieg od początku danych dla każdego wieku < max_age = min(200000, max(60·p, 50000)); W = najmniejszy wiek, po którym błąd pozostaje ≤ tol. Tolerancje z góry: [1e-06, 1e-09] (cena: |Δ|/|ref|; log-zwrot: |Δ|/std). Wartość `–` = wejście poza domeną; `>max` = brak zbieżności w max_age (niedopuszczalne, jeśli przekracza burn-in).

| Rodzaj | Okno / stan | Decyzja | W(1e-6) cena p=5/20/100/500/2000 | W(1e-6) log-zwrot | Prefiks / porcje (real) | float32 wyjście | Skala / przesunięcie | ns/świeca p=100 / 2000 | Stan B p=100 / 2000 | Uzasadnienie |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMA | okno skończone (suma) | poprawna | 5/20/100/500/2000 | 5/20/100/500/2000 | tak / tak | 5.72e-08 | tak / tak | 27.4 / 28.7 | 856 / 16056 | dokładne po p; suma odbudowywana co p kroków |
| EMA | rekurencja (1 wartość) | wymaga stanu | 19/86/498/2494/11358 | 37/149/695/3456/11666 | tak / tak | 5.95e-08 | tak / tak | 4.64 / 4.04 | 48 / 48 | dokładna kontynuacja ze stanu; seed SMA (TA-Lib) |
| WMA | okno skończone (sumy S, W) | poprawna | 5/20/100/500/2000 | 5/20/100/500/2000 | tak / tak | 5.95e-08 | tak / tak | 17 / 17.3 | 864 / 16064 | ≡ LWMA źródła; dokładne po p |
| KAMA | okno p+1 + rekurencja | wymaga stanu | 59/228/631/1762/3709 | 249/1438/3129/3845/5418 | tak / tak | 5.96e-08 | tak / tak | 27.7 / 29.3 | 888 / 16088 | nieliniowa; zapominanie zmierzone (najwolniejsza stała 2/31) |
| TRIMA | 2 okna skończone | poprawna | 5/20/100/500/2000 | 5/20/100/500/2000 | tak / tak | 5.96e-08 | tak / tak | 52 / 53.5 | 896 / 16096 | TA-Lib nieparzysta dryfuje ~1e-11; nasz kernel dokładny |
| DEMA | 2 EMA | wymaga stanu | 21/105/616/3043/13598 | 43/175/822/4084/13977 | tak / tak | 5.95e-08 | tak / tak | 4.13 / 4.19 | 72 / 72 | TA-Lib ≤1e-12 |
| TEMA | 3 EMA | wymaga stanu | 27/121/704/3492/14960 | 47/195/923/4565/16079 | tak / tak | 5.95e-08 | tak / tak | 4.45 / 4.55 | 96 / 96 | TA-Lib ≤1e-12 |
| T3 | 6 EMA | wymaga stanu | 35/157/874/4335/17916 | 52/212/1016/5045/18155 | tak / tak | 5.95e-08 | tak / tak | 40.4 / 41.2 | 168 / 168 | TA-Lib ≤1e-12 (vfactor 0,7) |
| LINREG | okno skończone (S, Σky) | poprawiona i wersjonowana | 5/20/100/500/2000 | 5/20/100/500/2000 | tak / tak | 5.95e-08 | tak / tak | 17.4 / 17 | 864 / 16064 | źródło: LSMA z niezainicjalizowaną rozgrzewką, LINEARREG_fast dryf 2,5e-10 / 2 mln kroków i NaN do końca serii po jednej luce |
| HMA | 3 okna WMA | poprawna | 6/23/109/521/2043 | 6/23/109/521/2043 | tak / tak | 5.95e-08 | tak / tak | 48 / 48.2 | 1424 / 24496 | pierwsza wartość p + ⌊√p⌋ − 2 (potwierdzone na źródle); p ≥ 4 |
| RMA | rekurencja (1 wartość) | wymaga stanu | 33/167/904/5045/21241 | 63/273/1254/6196/21689 | tak / tak | 5.94e-08 | tak / tak | 3.5 / 3.76 | 48 / 48 | źródło: NaN propaguje do końca; teraz luka pomijana |
| GMA | okno skończone (Σ log) | poprawiona i wersjonowana; ograniczona domena | 5/20/100/500/2000 | –/–/–/–/– | tak / tak | 5.96e-08 | tak / nie | 32.3 / 31.8 | 856 / 16056 | źródło: wybór SMA/GMA z minimum CAŁEGO wejścia (przyszłość zmienia przeszłość o 1,34 USD), abs()+clamp dla ≤0, NaN do końca; teraz tylko wejścia > 0 |
| MGD | rekurencja nieliniowa | wymaga stanu; ograniczona domena | 31/161/863/4580/21517 | –/–/–/–/– | tak / tak | 5.96e-08 | tak / nie | 12.7 / 12.9 | 40 / 40 | źródło: start od x[0] nawet NaN (0 wartości skończonych przy wiodącym NaN); teraz start od 1. poprawnej, tylko > 0 |
| FBA | EMA Fibonacciego | wymaga stanu | 16/47/340/1503/6589 | 34/82/523/1990/7807 | tak / tak | 5.94e-08 | tak / tak | 14.1 / 22.2 | 240 / 384 | p ≥ 2 (źródło: dzielenie przez 0 dla p < 2) |
| VIDYA | okno p+1 (CMO) + rekurencja | poprawiona i wersjonowana; ograniczona domena | 54/391/5156/>max/>max | 177/2861/>max/>max/>max | tak / tak | 5.95e-08 | tak / tak | 32.3 / 32.4 | 888 / 16088 | źródło: niezainicjalizowana rozgrzewka (19/19 śmieci), k z zewnątrz; |CMO|≈0 ⇒ bardzo wolne zapominanie: p ≥ ~100 niedopuszczalne przy burn-in 30 dni |
| NW_GAUSS | FIR | poprawiona i wersjonowana | 5/20/100/500/2000 | 5/20/100/500/2000 | tak / tak | 5.95e-08 | tak / tak | 166 / 2.87e+03 | 1656 / 32056 | źródło p=1 wypełniało 1 element serii |
| NW_EPAN | FIR | poprawiona i wersjonowana | 5/20/100/500/2000 | 5/20/100/500/2000 | tak / tak | 5.95e-08 | tak / tak | 173 / 3.13e+03 | 1656 / 32056 | j.w. |
| NW_BIW | FIR | poprawiona i wersjonowana | 5/20/100/500/2000 | 5/20/100/500/2000 | tak / tak | 5.96e-08 | tak / tak | 165 / 2.73e+03 | 1656 / 32056 | j.w. |
| NW_COS | FIR | poprawiona i wersjonowana | 5/20/100/500/2000 | 5/20/100/500/2000 | tak / tak | 5.95e-08 | tak / tak | 165 / 2.75e+03 | 1656 / 32056 | j.w. |
| ALMA | FIR | poprawna | 5/20/100/500/2000 | 5/20/100/500/2000 | tak / tak | 5.95e-08 | tak / tak | 166 / 2.75e+03 | 1656 / 32056 | w źródle wyłączona („slow af”); O(p) na świecę |
| SWMA | FIR | poprawna | 5/20/100/500/2000 | 5/20/100/500/2000 | tak / tak | 5.96e-08 | tak / tak | 164 / 2.73e+03 | 1656 / 32056 | j.w. |
| SWMA_INV | FIR | poprawna | 5/20/100/500/2000 | 5/20/100/500/2000 | tak / tak | 5.95e-08 | tak / tak | 167 / 3.99e+03 | 1656 / 32056 | j.w. |
| HAMMING | FIR | poprawna | 5/20/100/500/2000 | 5/20/100/500/2000 | tak / tak | 5.95e-08 | tak / tak | 237 / 2.75e+03 | 1656 / 32056 | j.w. |
| FWMA | FIR | poprawiona i wersjonowana | 5/20/100/500/2000 | 5/20/100/500/2000 | tak / tak | 5.96e-08 | tak / tak | 169 / 2.75e+03 | 1656 / 32056 | źródło CWMA: od 2. wartości okno kończy się na t−1 (przesunięcie), zera zamiast NaN, print w FWMA |
| VWMA | 2 okna skończone | poprawiona i wersjonowana | 5/20/100/500/2000 | –/–/–/–/– | tak / tak | 5.95e-08 | tak / tak | 53.5 / 52.7 | 1688 / 32088 | źródło: NaN nigdy nie wraca; zerowy wolumen okna → NaN |

Dryf sum na końcu rzeczywistego szeregu (p = 50, ostatnie 2000 wartości vs dokładne okna): SMA 0, WMA 0, GMA 1.95e-14, VWMA 2.05e-15, LINREG 0.

Pierwsze wywołanie (wczytanie cache JIT): 0.27 s; pierwsza kompilacja bez cache (nowa maszyna / zmiana kodu) jest jednorazowa i nie wchodzi do kosztu na świecę.

## 4. Wnioski

- Okna skończone i FIR: dokładne po lookback, stan = bufor p wartości (8·p B). FIR kosztuje O(p) na świecę (~1,4 ns·p); przy p = 2000 ~3 µs/świeca — akceptowalne w live (1 świeca / min), istotne w wyszukiwaniu.
- Rekurencje liniowe (EMA, RMA, DEMA, TEMA, T3, FBA): stała pamięć i koszt; W(1e-6) ≈ 5–11·p (cena), zgodnie z oczekiwaniem użytkownika (p = 100 → ~500 świec).
- KAMA: zapominanie ograniczone najwolniejszą stałą (2/31)² — W prawie niezależne od p (setki–tysiące świec).
- MGD: W ≈ 8–11·p na cenach; wejścia ≤ 0 poza domeną.
- VIDYA: |CMO| ≈ 0 w długich oknach ⇒ krok ≈ 0 i praktycznie brak zapominania; dopuszczalna tylko dla małych p (rejestr wylicza to z tabeli; p ≥ 100 na oscylatorach i p ≥ 500 na cenie poza burn-in).
- float32 do przechowywania wyjść: błąd ≤ 6e-8 wzgl. (≪ tol 1e-6); arytmetyka i stan zostają w float64 (sumy bieżące w float32 by dryfowały). Pilot przechowuje cechy w float64.
- Wszystkie rodzaje są równoważne na skalę; na przesunięcie wszystkie poza GMA i MGD (podstawa domeny Chaikina).
