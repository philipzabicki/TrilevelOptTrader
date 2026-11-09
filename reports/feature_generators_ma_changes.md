# Średnie kroczące — rozliczenie każdej funkcji (ma-2.0 → ma-2.1)

Stan: 2026-11-09. Źródło: `5min_up_down_pred/features/ta_custom_ma.py` (blob 7526fa01…, commit 949acb1) / `features/ta_tools.py` MA_FUNCS. Nowy kod: `src/trilevel_v1/featgen/ma.py` (`ma-2.1`). Dowody: `featgen/ma_evidence.py` → `data/results/featgen/ma_evidence.json` (źródło vs nowy kernel na rzeczywistym close części development, 714699 poprawnych świec, luki usunięte jak w źródle), `featgen/audit_ma.py` → `ma_audit.json` (714699 świec, tylko development), testy `tests/test_featgen_ma.py`, `tests/test_featgen_state.py`.

## Najpierw prosto

- **Bez zmiany wartości (sama optymalizacja)**: SMA, EMA, WMA, KAMA, TRIMA, DEMA, TEMA, T3, HMA, FBA, SWMA, SWMA_INV, ALMA, HAMMING, NW_* — te same liczby co w źródle (różnice rzędu 1e-16…1e-13 wynikają z kolejności dodawania), ale liczone stanowo: historia, porcje i pojedyncze świece dają bitowo to samo.
- **Naprawione błędy**: GMA_or_SMA (przyszłość zmieniała przeszłość), LSMA i VIDYA (przypadkowe liczby w rozgrzewce), FWMA/CWMA (okno przesunięte o minutę), NW p = 1, MGD z brakiem na starcie, propagacja NaN do końca serii po jednej luce (LINEARREG_fast, GMA, VWMA, RMA, TA-Lib).
- **Świadome zmiany definicji**: GMA dla wejść ≤ 0 (było abs/clamp lub cicha zamiana na SMA, teraz: poza domeną); VIDYA ma-2.0 → ma-2.1 (wracamy do CMO z TA-Lib zapisanego w źródle; ma-2.0 miała moje CMO z prostego okna).
- **Duplikaty** usunięte: LWMA ≡ WMA, LSMA ≡ LINREG, NWMA_UNIF ≡ SMA, NWMA_TRIA ≡ WMA, VWMA_PTA/VWMAv1 ≡ VWMA.
- **Nieprzeniesione** (niezweryfikowane, nie: wadliwe): MAMA, EHMA, LMA, SHMMA, AHMA; CWMA tylko wewnętrznie (FWMA).
- **Cofnięte wyłączenie**: VIDYA p ≥ 100 (i każda wolno zapominająca rekurencja) nie jest już odrzucana za rozgrzewkę: mały stan wystarcza do dokładnej kontynuacji, więc generator liczy się od stałego początku danych i w live kontynuuje zapisany stan.

## Tabela zbiorcza

| Funkcja źródła | Nowy rodzaj | Kategoria | Max różnica wzgl. vs źródło (p = 5/20/100/500) | Wiersze tylko w źródle (p=20) | Status |
| --- | --- | --- | --- | --- | --- |
| SMA (`talib.SMA`) | SMA | optymalizacja | 0/0/0/0 | 0 | dostępna |
| EMA (`talib.EMA`) | EMA | optymalizacja + jawna reguła NaN | 2.2e-16/2.2e-16/2.2e-16/2.2e-16 | 0 | dostępna, wymaga stanu |
| WMA (`talib.WMA`) | WMA | optymalizacja | 0/0/0/0 | 0 | dostępna |
| LWMA (`LWMA`) | WMA | deduplikacja | 0/0/0/0 | 0 | dostępna jako WMA |
| KAMA (`talib.KAMA`) | KAMA | optymalizacja | 2.2e-16/2.2e-16/2e-16/1.7e-16 | 0 | dostępna, wymaga stanu |
| TRIMA (`talib.TRIMA`) | TRIMA | optymalizacja | 4.4e-16/1.1e-15/2.3e-15/5e-15 | 0 | dostępna |
| DEMA (`talib.DEMA`) | DEMA | optymalizacja | 4.4e-16/6.7e-16/6.6e-16/6.7e-16 | 0 | dostępna, wymaga stanu |
| TEMA (`talib.TEMA`) | TEMA | optymalizacja | 1.2e-15/1.7e-15/1.9e-15/1.7e-15 | 0 | dostępna, wymaga stanu |
| T3 (`talib.T3`) | T3 | optymalizacja | 3.7e-15/7.7e-15/1.5e-14/3.8e-14 | 0 | dostępna, wymaga stanu |
| MAMA (`talib.MAMA(s)[0]`) | — | — | nie porównano: brak nowego odpowiednika | — | nieprzeniesiona (niezweryfikowana, nie: wadliwa) |
| EHMA (`ti.ehma`) | — | — | nie porównano: tindicators niedostępne | — | nieprzeniesiona (niezweryfikowana) |
| LMA (`ti.lma`) | — | — | nie porównano: tindicators niedostępne | — | nieprzeniesiona (niezweryfikowana) |
| SHMMA (`ti.shmma`) | — | — | nie porównano: tindicators niedostępne | — | nieprzeniesiona (niezweryfikowana) |
| AHMA (`ti.ahma`) | — | — | nie porównano: tindicators niedostępne | — | nieprzeniesiona (niezweryfikowana) |
| LINREG (`LINEARREG_fast`) | LINREG | naprawa błędu (NaN) + optymalizacja | 0/0/0/0 | 0 | dostępna |
| LSMA (`LSMA`) | LINREG | naprawa błędu + deduplikacja | 9.8e-16/1.7e-15/2.3e-15/2e-15 | 19 | dostępna jako LINREG |
| HMA (`HullMA(s, max(p,4))`) | HMA | optymalizacja | 8.7e-15/1.3e-14/1.8e-14/2.6e-14 | 0 | dostępna |
| RMA (`RMA`) | RMA | naprawa błędu (NaN) + optymalizacja | 0/0/0/0 | 0 | dostępna, wymaga stanu |
| MGD (`MGD`) | MGD | naprawa błędu + jawna domena | 2.2e-16/2.2e-16/1.8e-16/2e-16 | 0 | dostępna, wymaga stanu; ograniczona domena (> 0) |
| GMA (`GMA_or_SMA → GMA`) | GMA | naprawa błędu przyczynowości + świadoma zmiana definicji dla wejść ≤ 0 | 4.4e-13/2.9e-13/1.8e-13/1.1e-13 | 0 | dostępna; ograniczona domena (> 0) |
| FBA (`FBA`) | FBA | optymalizacja + jawna domena parametru | 5.9e-16/6.3e-16/7e-16/7.3e-16 | 0 | dostępna, wymaga stanu |
| NW_GAUSS (`NadarayWatsonMA(k=0)`) | NW_GAUSS | naprawa błędu | 0/6.7e-16/1.2e-15/2.7e-15 | 0 | dostępna |
| NW_EPAN (`NadarayWatsonMA(k=1)`) | NW_EPAN | naprawa błędu | 0/5.7e-16/1.1e-15/2.7e-15 | 0 | dostępna |
| NWMA_UNIF (`NadarayWatsonMA(k=2)`) | SMA | deduplikacja | 0/0/0/0 | 0 | dostępna jako SMA |
| NWMA_TRIA (`NadarayWatsonMA(k=3)`) | WMA | deduplikacja | 2.2e-16/6.4e-16/5.1e-16/6.8e-16 | 0 | dostępna jako WMA |
| NW_BIW (`NadarayWatsonMA(k=4)`) | NW_BIW | naprawa błędu | 0/5.8e-16/1.1e-15/2.2e-15 | 0 | dostępna |
| NW_COS (`NadarayWatsonMA(k=5)`) | NW_COS | naprawa błędu | 0/5.8e-16/1.2e-15/2.5e-15 | 0 | dostępna |
| VWMA (`VWMA (= VWMA_PTA)`) | VWMA | naprawa błędu (NaN) + jawna reguła wolumenu | 1.8e-10/1.7e-11/3.3e-12/1.1e-12 | 0 | dostępna (tylko źródła cenowe z wolumenem) |
| VWMA_PTA (`VWMA`) | VWMA | deduplikacja | 1.8e-10/1.7e-11/3.3e-12/1.1e-12 | 0 | dostępna jako VWMA |
| VWMAv1 (`VWMAv1`) | VWMA | deduplikacja | 2.4e-14/1.4e-14/1.1e-14/2.9e-14 | 19 | dostępna jako VWMA |
| SWMA (`SWMA_fast`) | SWMA | optymalizacja (udostępnienie) | 3.9e-16/6.3e-16/6.6e-16/6.6e-16 | 0 | dostępna |
| SWMA_INV (`SWMA_INV_fast`) | SWMA_INV | optymalizacja (udostępnienie) | 3.4e-16/4.8e-16/6.1e-16/6.6e-16 | 0 | dostępna |
| ALMA (`ALMA`) | ALMA | optymalizacja (udostępnienie) | 4.4e-16/6.6e-16/1e-15/2.5e-15 | 0 | dostępna |
| HAMMING (`HammingMA`) | HAMMING | optymalizacja (udostępnienie) | 4.8e-16/8.8e-16/1.7e-15/3.3e-15 | 0 | dostępna |
| VIDYA (`VIDYA(close, k, p), k = talib.CMO(close, p) (zakomentowana linia źródła)`) | VIDYA | naprawa błędu + powrót do udokumentowanej definicji (ma-2.0 → ma-2.1) | 1.4e-15/2.4e-15/4.8e-15/8.3e-15 | 19 | dostępna, wymaga stanu (wolne zapominanie) |
| FWMA (`FWMA → CWMA(close, fib_to(p+1)[1:], p)`) | FWMA | naprawa błędu wyrównania | 0.018/0.016/0.016/0.016 | 19 | dostępna |
| CWMA (`CWMA(close, weights, p)`) | — | — | nie porównano: brak nowego odpowiednika | — | nieprzeniesiona jako osobny rodzaj (wewnętrzna) |

„Wiersze tylko w źródle” = indeksy, gdzie źródło zwraca liczbę, a nowy kernel brak wartości: przypadkowe liczby lub zera w rozgrzewce źródła (LSMA, VIDYA, VWMAv1, FWMA). Tolerancje ustalone z góry: te same ścieżki kodu bitowo; niezależne referencje (TA-Lib, konwolucja numpy, źródło) wzgl. ≤ 1e-12 (TRIMA nieparzysta TA-Lib ≤ 1e-9; GMA źródła ≤ 1e-12: suma logarytmów bez odbudowy).

## Karty — każda funkcja osobno

### SMA

- **Identyfikacja**: źródło `talib.SMA`; nowy: `ma.py` rodzaj `SMA` (id 0), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: średnia z ostatnich p wartości; pierwsza wartość w indeksie p−1; TA-Lib.
- **Problem**: brak (koszt: przeliczenie całej serii przy każdym wywołaniu, brak stanu do kontynuacji).
- **Zmiana**: stanowy kernel: bufor p wartości + suma bieżąca, odbudowywana dokładnie co p kroków.
- **Kategoria**: optymalizacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=500: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 856 B (p=100) / 16056 B (p=2000); aktualizacja 25.8 ns / 27.1 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 5.7e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; zgodność TA-Lib ≤ 1e-12.
- **Status**: dostępna.

### EMA

- **Identyfikacja**: źródło `talib.EMA`; nowy: `ma.py` rodzaj `EMA` (id 1), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: rekurencja (x−e)·α+e, α = 2/(p+1), start = SMA pierwszych p wartości (TA-Lib).
- **Problem**: brak; NaN w wejściu TA-Lib propaguje do końca serii.
- **Zmiana**: stanowy kernel; NaN pomijany (stan bez zmian).
- **Kategoria**: optymalizacja + jawna reguła NaN.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 2.2e-16 wzgl. (2.2e-12 bp, 1.5e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 2.2e-16 wzgl. (2.2e-12 bp, 1.5e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 2.2e-16 wzgl. (2.3e-12 bp, 1.5e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=500: max 2.2e-16 wzgl. (2.3e-12 bp, 1.5e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0.
  NaN po jednej luce (seria 5000 świec, luka w 1000): źródło nigdy nie wraca: {'LINEARREG_fast': True, 'GMA': True, 'VWMA': True, 'RMA': True, 'talib.EMA': True, 'talib.SMA': True}; nowy wraca: {'LINREG': True, 'GMA': True, 'RMA': True, 'EMA': True, 'SMA': True}.
- **Historia**: okno matematyczne: nieskończone (rekurencja), mały stan; restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 18 / 37; p=20: 86 / 142; p=100: 463 / 659; p=500: 2505 / 3169; p=2000: 10620 / 12326.
- **Stan live**: stan = wektor float64 48 B (p=100) / 48 B (p=2000); aktualizacja 4.06 ns / 4.08 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 5.9e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; zgodność TA-Lib ≤ 1e-12.
- **Status**: dostępna, wymaga stanu.

### WMA

- **Identyfikacja**: źródło `talib.WMA`; nowy: `ma.py` rodzaj `WMA` (id 2), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: wagi liniowe 1..p (najnowsza p).
- **Problem**: brak.
- **Zmiana**: sumy S i Σk·x bieżące, odbudowa co p.
- **Kategoria**: optymalizacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=500: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 864 B (p=100) / 16064 B (p=2000); aktualizacja 16.2 ns / 16.7 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 5.9e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; zgodność TA-Lib ≤ 1e-12.
- **Status**: dostępna.

### LWMA

- **Identyfikacja**: źródło `LWMA`; nowy: `ma.py` rodzaj `WMA` (id 2), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: jawne wagi 1..p, pętla O(p).
- **Problem**: duplikat WMA (te same wagi).
- **Zmiana**: alias → WMA.
- **Kategoria**: deduplikacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=500: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 864 B (p=100) / 16064 B (p=2000); aktualizacja 16.2 ns / 16.7 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 5.9e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry.
- **Status**: dostępna jako WMA.

### KAMA

- **Identyfikacja**: źródło `talib.KAMA`; nowy: `ma.py` rodzaj `KAMA` (id 3), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: Kaufman: ER z okna p, stałe 2/(2+1) i 2/(30+1), start = poprzednie wejście (TA-Lib).
- **Problem**: brak.
- **Zmiana**: okno p+1 różnic + rekurencja w stanie.
- **Kategoria**: optymalizacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 2.2e-16 wzgl. (2.2e-12 bp, 1.5e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 2.2e-16 wzgl. (2.2e-12 bp, 1.5e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 2e-16 wzgl. (2.1e-12 bp, 1.5e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=500: max 1.7e-16 wzgl. (1.8e-12 bp, 1.5e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: nieskończone (rekurencja), mały stan; restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 51 / 292; p=20: 175 / 1447; p=100: 689 / 2960; p=500: 1745 / 3744; p=2000: 3379 / 5570.
- **Stan live**: stan = wektor float64 888 B (p=100) / 16088 B (p=2000); aktualizacja 54 ns / 52.6 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; zgodność TA-Lib ≤ 1e-12.
- **Status**: dostępna, wymaga stanu.

### TRIMA

- **Identyfikacja**: źródło `talib.TRIMA`; nowy: `ma.py` rodzaj `TRIMA` (id 4), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: SMA z SMA (długości wg TA-Lib dla parzystego / nieparzystego p).
- **Problem**: TA-Lib przy nieparzystym p sam dryfuje (~1e-11 na danych syntetycznych).
- **Zmiana**: dwa okna z dokładną odbudową.
- **Kategoria**: optymalizacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 4.4e-16 wzgl. (4.4e-12 bp, 4.4e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 1.1e-15 wzgl. (1.1e-11 bp, 1.2e-10 USD), mediana 1.3e-16, tylko-źródło 0, tylko-nowy 0; p=100: max 2.3e-15 wzgl. (2.3e-11 bp, 2.2e-10 USD), mediana 2.3e-16, tylko-źródło 0, tylko-nowy 0; p=500: max 5e-15 wzgl. (5e-11 bp, 4.1e-10 USD), mediana 5e-16, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 896 B (p=100) / 16096 B (p=2000); aktualizacja 92.5 ns / 91.8 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry.
- **Status**: dostępna.

### DEMA

- **Identyfikacja**: źródło `talib.DEMA`; nowy: `ma.py` rodzaj `DEMA` (id 5), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: 2·EMA − EMA(EMA).
- **Problem**: brak.
- **Zmiana**: dwie rekurencje w stanie.
- **Kategoria**: optymalizacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 4.4e-16 wzgl. (4.4e-12 bp, 2.9e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 6.7e-16 wzgl. (6.7e-12 bp, 5.8e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 6.6e-16 wzgl. (6.7e-12 bp, 5.8e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=500: max 6.7e-16 wzgl. (6.8e-12 bp, 5.8e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: nieskończone (rekurencja), mały stan; restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 23 / 43; p=20: 108 / 168; p=100: 571 / 789; p=500: 3089 / 3772; p=2000: 13070 / 14566.
- **Stan live**: stan = wektor float64 72 B (p=100) / 72 B (p=2000); aktualizacja 7.89 ns / 8.3 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; zgodność TA-Lib ≤ 1e-12.
- **Status**: dostępna, wymaga stanu.

### TEMA

- **Identyfikacja**: źródło `talib.TEMA`; nowy: `ma.py` rodzaj `TEMA` (id 6), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: 3·EMA − 3·EMA² + EMA³.
- **Problem**: brak.
- **Zmiana**: trzy rekurencje w stanie.
- **Kategoria**: optymalizacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 1.2e-15 wzgl. (1.2e-11 bp, 1.2e-10 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 1.7e-15 wzgl. (1.7e-11 bp, 1.6e-10 USD), mediana 1.1e-16, tylko-źródło 0, tylko-nowy 0; p=100: max 1.9e-15 wzgl. (1.9e-11 bp, 1.7e-10 USD), mediana 1.2e-16, tylko-źródło 0, tylko-nowy 0; p=500: max 1.7e-15 wzgl. (1.7e-11 bp, 1.6e-10 USD), mediana 1.2e-16, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: nieskończone (rekurencja), mały stan; restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 28 / 48; p=20: 125 / 188; p=100: 628 / 899; p=500: 3528 / 4230; p=2000: 14923 / 16149.
- **Stan live**: stan = wektor float64 96 B (p=100) / 96 B (p=2000); aktualizacja 8.21 ns / 8.42 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; zgodność TA-Lib ≤ 1e-12.
- **Status**: dostępna, wymaga stanu.

### T3

- **Identyfikacja**: źródło `talib.T3`; nowy: `ma.py` rodzaj `T3` (id 7), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: 6 EMA (forma α·x+(1−α)·e), vfactor 0,7 (domyślny TA-Lib).
- **Problem**: brak.
- **Zmiana**: sześć rekurencji w stanie.
- **Kategoria**: optymalizacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 3.7e-15 wzgl. (3.7e-11 bp, 3.5e-10 USD), mediana 4.9e-16, tylko-źródło 0, tylko-nowy 0; p=20: max 7.7e-15 wzgl. (7.7e-11 bp, 6.3e-10 USD), mediana 8.9e-16, tylko-źródło 0, tylko-nowy 0; p=100: max 1.5e-14 wzgl. (1.6e-10 bp, 1.2e-09 USD), mediana 1.8e-15, tylko-źródło 0, tylko-nowy 0; p=500: max 3.8e-14 wzgl. (3.9e-10 bp, 2.9e-09 USD), mediana 4.3e-15, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: nieskończone (rekurencja), mały stan; restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 32 / 52; p=20: 156 / 213; p=100: 852 / 1003; p=500: 4635 / 4994; p=2000: 18744 / 18595.
- **Stan live**: stan = wektor float64 168 B (p=100) / 168 B (p=2000); aktualizacja 91.1 ns / 85.8 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; zgodność TA-Lib ≤ 1e-12.
- **Status**: dostępna, wymaga stanu.

### MAMA

- **Identyfikacja**: źródło `talib.MAMA(s)[0]`; nowy: brak
- **Stara definicja**: MESA adaptive MA (transformata Hilberta); parametr period źródła ignorowany.
- **Problem**: period nie działa (jedna krzywa dla każdego period); stan Hilberta nieprzeniesiony.
- **Zmiana**: nieprzeniesiona.
- **Kategoria**: —.
- **Status**: nieprzeniesiona (niezweryfikowana, nie: wadliwa).

### EHMA

- **Identyfikacja**: źródło `ti.ehma`; nowy: brak
- **Stara definicja**: tindicators.
- **Problem**: biblioteka niezainstalowana — semantyki nie da się sprawdzić.
- **Zmiana**: nieprzeniesiona; brak zamiennika.
- **Kategoria**: —.
- **Status**: nieprzeniesiona (niezweryfikowana).

### LMA

- **Identyfikacja**: źródło `ti.lma`; nowy: brak
- **Stara definicja**: tindicators.
- **Problem**: j.w..
- **Zmiana**: nieprzeniesiona; brak zamiennika.
- **Kategoria**: —.
- **Status**: nieprzeniesiona (niezweryfikowana).

### SHMMA

- **Identyfikacja**: źródło `ti.shmma`; nowy: brak
- **Stara definicja**: tindicators.
- **Problem**: j.w..
- **Zmiana**: nieprzeniesiona; brak zamiennika.
- **Kategoria**: —.
- **Status**: nieprzeniesiona (niezweryfikowana).

### AHMA

- **Identyfikacja**: źródło `ti.ahma`; nowy: brak
- **Stara definicja**: tindicators.
- **Problem**: j.w..
- **Zmiana**: nieprzeniesiona; brak zamiennika.
- **Kategoria**: —.
- **Status**: nieprzeniesiona (niezweryfikowana).

### LINREG

- **Identyfikacja**: źródło `LINEARREG_fast`; nowy: `ma.py` rodzaj `LINREG` (id 8), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: koniec prostej MNK z okna p (wartość w najnowszym punkcie); sumy Σy, Σk·y aktualizowane bez odbudowy.
- **Problem**: jedna luka (NaN) → NaN do końca serii; teoretyczny dryf sum (na danych syntetycznych o niecałkowitych cenach 2,5e-10 wzgl. po 2 mln kroków); p < 2 → same NaN.
- **Zmiana**: sumy bez NaN + dokładna odbudowa co p kroków; NaN tylko gdy luka w oknie; p < 2 → błąd parametru.
- **Kategoria**: naprawa błędu (NaN) + optymalizacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=500: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0.
  Dryf na rzeczywistym close po 714699 krokach (p = 50): źródło 0 wzgl. (0 USD) — ceny BTC w danych to całkowite USD, więc sumy w float64 są dokładne. Na syntetycznych cenach niecałkowitych dryf 2,5e-10 wzgl. po 2 mln kroków ≈ 0,000025 USD przy 100 000 USD, czyli ~1/2435222 odchylenia 1-minutowego zwrotu (0.00061): praktycznie bez wpływu na cechy i decyzje. Odbudowę co p kroków zostawiono, bo nic nie kosztuje i daje bitową zgodność porcji oraz powrót po luce. Prawdziwym błędem źródła jest NaN do końca serii.
  NaN po jednej luce (seria 5000 świec, luka w 1000): źródło nigdy nie wraca: {'LINEARREG_fast': True, 'GMA': True, 'VWMA': True, 'RMA': True, 'talib.EMA': True, 'talib.SMA': True}; nowy wraca: {'LINREG': True, 'GMA': True, 'RMA': True, 'EMA': True, 'SMA': True}.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 864 B (p=100) / 16064 B (p=2000); aktualizacja 31.9 ns / 23.7 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 5.9e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; zgodność TA-Lib ≤ 1e-12.
- **Status**: dostępna.

### LSMA

- **Identyfikacja**: źródło `LSMA`; nowy: `ma.py` rodzaj `LINREG` (id 8), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: MNK przez macierz (A^T A)^-1 dla każdego okna, O(p) na świecę.
- **Problem**: rozgrzewka niezainicjalizowana (np.empty): p−1 przypadkowych liczb; duplikat LINREG.
- **Zmiana**: alias → LINREG (NaN w rozgrzewce).
- **Kategoria**: naprawa błędu + deduplikacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 9.8e-16 wzgl. (9.8e-12 bp, 8.7e-11 USD), mediana 2.6e-16, tylko-źródło 4, tylko-nowy 0; p=20: max 1.7e-15 wzgl. (1.7e-11 bp, 2e-10 USD), mediana 3.1e-16, tylko-źródło 19, tylko-nowy 0; p=100: max 2.3e-15 wzgl. (2.3e-11 bp, 2e-10 USD), mediana 4.9e-16, tylko-źródło 99, tylko-nowy 0; p=500: max 2e-15 wzgl. (2e-11 bp, 1.7e-10 USD), mediana 3.4e-16, tylko-źródło 499, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 864 B (p=100) / 16064 B (p=2000); aktualizacja 31.9 ns / 23.7 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 5.9e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry.
- **Status**: dostępna jako LINREG.

### HMA

- **Identyfikacja**: źródło `HullMA(s, max(p,4))`; nowy: `ma.py` rodzaj `HMA` (id 9), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: WMA(2·WMA(p/2) − WMA(p), ⌊√p⌋); źródło po cichu podnosi p < 4 do 4.
- **Problem**: brak błędu; wzór rozgrzewki potwierdzony (pierwsza wartość p+⌊√p⌋−2).
- **Zmiana**: trzy okna WMA w stanie; p < 4 → błąd parametru (rejestr losuje p ≥ 4, czyli jak max(p,4)).
- **Kategoria**: optymalizacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 8.7e-15 wzgl. (8.7e-11 bp, 8.6e-10 USD), mediana 3.6e-16, tylko-źródło 0, tylko-nowy 0; p=20: max 1.3e-14 wzgl. (1.3e-10 bp, 1.4e-09 USD), mediana 5.6e-16, tylko-źródło 0, tylko-nowy 0; p=100: max 1.8e-14 wzgl. (1.8e-10 bp, 2e-09 USD), mediana 8.1e-16, tylko-źródło 0, tylko-nowy 0; p=500: max 2.6e-14 wzgl. (2.6e-10 bp, 2.5e-09 USD), mediana 1.1e-15, tylko-źródło 0, tylko-nowy 0.
  Pierwszy indeks HullMA w źródle: {'4': 4, '9': 10, '16': 18, '100': 108} = p + ⌊√p⌋ − 2 (zgodny z nowym wzorem).
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 6 / 6; p=20: 23 / 23; p=100: 109 / 109; p=500: 521 / 521; p=2000: 2043 / 2043.
- **Stan live**: stan = wektor float64 1424 B (p=100) / 24496 B (p=2000); aktualizacja 83.5 ns / 96.9 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry.
- **Status**: dostępna.

### RMA

- **Identyfikacja**: źródło `RMA`; nowy: `ma.py` rodzaj `RMA` (id 10), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: Wilder: α = 1/p, start SMA.
- **Problem**: jedna luka → NaN do końca serii.
- **Zmiana**: NaN pomijany (rekurencja), stan.
- **Kategoria**: naprawa błędu (NaN) + optymalizacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=500: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0.
  NaN po jednej luce (seria 5000 świec, luka w 1000): źródło nigdy nie wraca: {'LINEARREG_fast': True, 'GMA': True, 'VWMA': True, 'RMA': True, 'talib.EMA': True, 'talib.SMA': True}; nowy wraca: {'LINREG': True, 'GMA': True, 'RMA': True, 'EMA': True, 'SMA': True}.
- **Historia**: okno matematyczne: nieskończone (rekurencja), mały stan; restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 35 / 63; p=20: 156 / 249; p=100: 850 / 1264; p=500: 4996 / 5782; p=2000: 21807 / 21429.
- **Stan live**: stan = wektor float64 48 B (p=100) / 48 B (p=2000); aktualizacja 7.12 ns / 6.85 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 5.9e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry.
- **Status**: dostępna, wymaga stanu.

### MGD

- **Identyfikacja**: źródło `MGD`; nowy: `ma.py` rodzaj `MGD` (id 12), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: McGinley: m += (x−m)/(p·(x/m)^4), start = x[0].
- **Problem**: start od x[0] nawet gdy NaN → cała seria NaN; wejścia ≤ 0 poza sensem wzoru.
- **Zmiana**: start od 1. poprawnej wartości, domena > 0 (poza domeną = brak wartości), NaN pomijany.
- **Kategoria**: naprawa błędu + jawna domena.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 2.2e-16 wzgl. (2.2e-12 bp, 1.5e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 2.2e-16 wzgl. (2.2e-12 bp, 1.5e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 1.8e-16 wzgl. (1.8e-12 bp, 1.5e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=500: max 2e-16 wzgl. (2e-12 bp, 1.5e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0.
  Źródło z wiodącym NaN: 0 skończonych wartości (nowy startuje od 1. poprawnej).
- **Historia**: okno matematyczne: nieskończone (rekurencja), mały stan; restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 32; p=20: 157; p=100: 870; p=500: 4583; p=2000: 20609.
- **Stan live**: stan = wektor float64 40 B (p=100) / 40 B (p=2000); aktualizacja 22.9 ns / 22.2 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry.
- **Status**: dostępna, wymaga stanu; ograniczona domena (> 0).

### GMA

- **Identyfikacja**: źródło `GMA_or_SMA → GMA`; nowy: `ma.py` rodzaj `GMA` (id 11), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: średnia geometryczna okna; GMA_or_SMA wybiera SMA dla CAŁEJ serii, jeśli min(całej serii) ≤ 0; GMA robi abs() i clamp 1e-12.
- **Problem**: wybór zależy od przyszłości (jedna przyszła wartość ≤ 0 zmienia przeszłe wartości); abs() zmienia znaczenie dla ujemnych.
- **Zmiana**: usunięty wybór globalny; GMA tylko dla wejść > 0 (wartość ≤ 0 = brak w oknie); dla wejść ze znakiem rejestr nie oferuje GMA.
- **Kategoria**: naprawa błędu przyczynowości + świadoma zmiana definicji dla wejść ≤ 0.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 4.4e-13 wzgl. (4.4e-09 bp, 4.6e-08 USD), mediana 1.5e-13, tylko-źródło 0, tylko-nowy 0; p=20: max 2.9e-13 wzgl. (2.9e-09 bp, 2.2e-08 USD), mediana 5.5e-14, tylko-źródło 0, tylko-nowy 0; p=100: max 1.8e-13 wzgl. (1.8e-09 bp, 1.8e-08 USD), mediana 8.7e-14, tylko-źródło 0, tylko-nowy 0; p=500: max 1.1e-13 wzgl. (1.1e-09 bp, 9.7e-09 USD), mediana 3e-14, tylko-źródło 0, tylko-nowy 0.
  Przykład przed/po: jedna wartość −1 w minucie 15 000 zmienia wcześniejsze wartości GMA_or_SMA o 0.6582 USD; nowy GMA: prefiks identyczny = True.
  NaN po jednej luce (seria 5000 świec, luka w 1000): źródło nigdy nie wraca: {'LINEARREG_fast': True, 'GMA': True, 'VWMA': True, 'RMA': True, 'talib.EMA': True, 'talib.SMA': True}; nowy wraca: {'LINREG': True, 'GMA': True, 'RMA': True, 'EMA': True, 'SMA': True}.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5; p=20: 20; p=100: 100; p=500: 500; p=2000: 2000.
- **Stan live**: stan = wektor float64 856 B (p=100) / 16056 B (p=2000); aktualizacja 58.4 ns / 56.7 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry.
- **Status**: dostępna; ograniczona domena (> 0).

### FBA

- **Identyfikacja**: źródło `FBA`; nowy: `ma.py` rodzaj `FBA` (id 13), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: średnia EMA o okresach Fibonacciego 2, 3, 5, … ≤ p (TA-Lib EMA).
- **Problem**: p < 2: brak okresów → dzielenie przez 0.
- **Zmiana**: stan wszystkich EMA; p < 2 → błąd parametru.
- **Kategoria**: optymalizacja + jawna domena parametru.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 5.9e-16 wzgl. (5.9e-12 bp, 5.8e-11 USD), mediana 1.2e-16, tylko-źródło 0, tylko-nowy 0; p=20: max 6.3e-16 wzgl. (6.3e-12 bp, 5.8e-11 USD), mediana 1.2e-16, tylko-źródło 0, tylko-nowy 0; p=100: max 7e-16 wzgl. (7e-12 bp, 7.3e-11 USD), mediana 1.3e-16, tylko-źródło 0, tylko-nowy 0; p=500: max 7.3e-16 wzgl. (7.4e-12 bp, 7.3e-11 USD), mediana 1.3e-16, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: nieskończone (rekurencja), mały stan; restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 15 / 34; p=20: 46 / 84; p=100: 319 / 493; p=500: 1393 / 1983; p=2000: 6427 / 7576.
- **Stan live**: stan = wektor float64 240 B (p=100) / 384 B (p=2000); aktualizacja 42.1 ns / 61.1 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 5.9e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry.
- **Status**: dostępna, wymaga stanu.

### NW_GAUSS

- **Identyfikacja**: źródło `NadarayWatsonMA(k=0)`; nowy: `ma.py` rodzaj `NW_GAUSS` (id 15), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: FIR z wagą jądra Gaussa od opóźnienia/p.
- **Problem**: p = 1 wypełnia tylko pierwszy element serii.
- **Zmiana**: FIR w stanie; p = 1 → wynik = wejście.
- **Kategoria**: naprawa błędu.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 6.7e-16 wzgl. (6.7e-12 bp, 7.3e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 1.2e-15 wzgl. (1.2e-11 bp, 1.3e-10 USD), mediana 1.7e-16, tylko-źródło 0, tylko-nowy 0; p=500: max 2.7e-15 wzgl. (2.7e-11 bp, 3.1e-10 USD), mediana 3.9e-16, tylko-źródło 0, tylko-nowy 0.
  Przykład przed/po: p = 1 — źródło 1 wartość na 5000, nowy = wejście: True.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 1656 B (p=100) / 32056 B (p=2000); aktualizacja 303 ns / 6.74e+03 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; konwolucja numpy ≤ 1e-12.
- **Status**: dostępna.

### NW_EPAN

- **Identyfikacja**: źródło `NadarayWatsonMA(k=1)`; nowy: `ma.py` rodzaj `NW_EPAN` (id 16), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: FIR Epanechnikov.
- **Problem**: j.w..
- **Zmiana**: j.w..
- **Kategoria**: naprawa błędu.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 5.7e-16 wzgl. (5.7e-12 bp, 5.8e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 1.1e-15 wzgl. (1.1e-11 bp, 1.2e-10 USD), mediana 1.6e-16, tylko-źródło 0, tylko-nowy 0; p=500: max 2.7e-15 wzgl. (2.7e-11 bp, 2.8e-10 USD), mediana 3.5e-16, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 1656 B (p=100) / 32056 B (p=2000); aktualizacja 335 ns / 6.73e+03 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 5.9e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; konwolucja numpy ≤ 1e-12.
- **Status**: dostępna.

### NWMA_UNIF

- **Identyfikacja**: źródło `NadarayWatsonMA(k=2)`; nowy: `ma.py` rodzaj `SMA` (id 0), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: jądro jednostajne = równe wagi.
- **Problem**: duplikat SMA.
- **Zmiana**: alias → SMA.
- **Kategoria**: deduplikacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=500: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 856 B (p=100) / 16056 B (p=2000); aktualizacja 25.8 ns / 27.1 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 5.7e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry.
- **Status**: dostępna jako SMA.

### NWMA_TRIA

- **Identyfikacja**: źródło `NadarayWatsonMA(k=3)`; nowy: `ma.py` rodzaj `WMA` (id 2), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: wagi 1−u = liniowe.
- **Problem**: duplikat WMA.
- **Zmiana**: alias → WMA.
- **Kategoria**: deduplikacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 2.2e-16 wzgl. (2.2e-12 bp, 1.5e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 6.4e-16 wzgl. (6.4e-12 bp, 7.3e-11 USD), mediana 1.7e-16, tylko-źródło 0, tylko-nowy 0; p=100: max 5.1e-16 wzgl. (5.1e-12 bp, 5.8e-11 USD), mediana 1.1e-16, tylko-źródło 0, tylko-nowy 0; p=500: max 6.8e-16 wzgl. (7e-12 bp, 5.8e-11 USD), mediana 1.3e-16, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 864 B (p=100) / 16064 B (p=2000); aktualizacja 16.2 ns / 16.7 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 5.9e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry.
- **Status**: dostępna jako WMA.

### NW_BIW

- **Identyfikacja**: źródło `NadarayWatsonMA(k=4)`; nowy: `ma.py` rodzaj `NW_BIW` (id 17), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: FIR biweight.
- **Problem**: p = 1 jak wyżej.
- **Zmiana**: FIR w stanie.
- **Kategoria**: naprawa błędu.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 5.8e-16 wzgl. (5.8e-12 bp, 5.8e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 1.1e-15 wzgl. (1.1e-11 bp, 1.2e-10 USD), mediana 1.4e-16, tylko-źródło 0, tylko-nowy 0; p=500: max 2.2e-15 wzgl. (2.2e-11 bp, 2.3e-10 USD), mediana 3.2e-16, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 1656 B (p=100) / 32056 B (p=2000); aktualizacja 384 ns / 6.84e+03 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; konwolucja numpy ≤ 1e-12.
- **Status**: dostępna.

### NW_COS

- **Identyfikacja**: źródło `NadarayWatsonMA(k=5)`; nowy: `ma.py` rodzaj `NW_COS` (id 18), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: FIR cosinus.
- **Problem**: p = 1 jak wyżej.
- **Zmiana**: FIR w stanie.
- **Kategoria**: naprawa błędu.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 0 wzgl. (0 bp, 0 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 5.8e-16 wzgl. (5.7e-12 bp, 5.8e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 1.2e-15 wzgl. (1.2e-11 bp, 1.2e-10 USD), mediana 1.5e-16, tylko-źródło 0, tylko-nowy 0; p=500: max 2.5e-15 wzgl. (2.5e-11 bp, 2.5e-10 USD), mediana 3.4e-16, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 1656 B (p=100) / 32056 B (p=2000); aktualizacja 392 ns / 6.68e+03 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 5.9e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; konwolucja numpy ≤ 1e-12.
- **Status**: dostępna.

### VWMA

- **Identyfikacja**: źródło `VWMA (= VWMA_PTA)`; nowy: `ma.py` rodzaj `VWMA` (id 24), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: Σ(c·v)/Σv okna; suma okna wolumenu ≤ 1e-12 → NaN.
- **Problem**: jedna luka → NaN do końca; sumy bez odbudowy (dryf przy niecałkowitym wolumenie).
- **Zmiana**: sumy bez NaN z odbudową co p; zerowy wolumen okna → NaN (0/0); ujemny wolumen = niepoprawne wejście (NaN).
- **Kategoria**: naprawa błędu (NaN) + jawna reguła wolumenu.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 1.8e-10 wzgl. (1.8e-06 bp, 1.6e-05 USD), mediana 1.7e-13, tylko-źródło 0, tylko-nowy 0; p=20: max 1.7e-11 wzgl. (1.7e-07 bp, 1.8e-06 USD), mediana 4.7e-14, tylko-źródło 0, tylko-nowy 0; p=100: max 3.3e-12 wzgl. (3.3e-08 bp, 2.9e-07 USD), mediana 6.5e-14, tylko-źródło 0, tylko-nowy 0; p=500: max 1.1e-12 wzgl. (1.1e-08 bp, 1.2e-07 USD), mediana 8.5e-14, tylko-źródło 0, tylko-nowy 0.
  NaN po jednej luce (seria 5000 świec, luka w 1000): źródło nigdy nie wraca: {'LINEARREG_fast': True, 'GMA': True, 'VWMA': True, 'RMA': True, 'talib.EMA': True, 'talib.SMA': True}; nowy wraca: {'LINREG': True, 'GMA': True, 'RMA': True, 'EMA': True, 'SMA': True}.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5; p=20: 20; p=100: 100; p=500: 500; p=2000: 2000.
- **Stan live**: stan = wektor float64 1688 B (p=100) / 32088 B (p=2000); aktualizacja 81.5 ns / 87 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry.
- **Status**: dostępna (tylko źródła cenowe z wolumenem).

### VWMA_PTA

- **Identyfikacja**: źródło `VWMA`; nowy: `ma.py` rodzaj `VWMA` (id 24), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: nazwa historyczna = VWMA.
- **Problem**: duplikat.
- **Zmiana**: alias → VWMA.
- **Kategoria**: deduplikacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 1.8e-10 wzgl. (1.8e-06 bp, 1.6e-05 USD), mediana 1.7e-13, tylko-źródło 0, tylko-nowy 0; p=20: max 1.7e-11 wzgl. (1.7e-07 bp, 1.8e-06 USD), mediana 4.7e-14, tylko-źródło 0, tylko-nowy 0; p=100: max 3.3e-12 wzgl. (3.3e-08 bp, 2.9e-07 USD), mediana 6.5e-14, tylko-źródło 0, tylko-nowy 0; p=500: max 1.1e-12 wzgl. (1.1e-08 bp, 1.2e-07 USD), mediana 8.5e-14, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5; p=20: 20; p=100: 100; p=500: 500; p=2000: 2000.
- **Stan live**: stan = wektor float64 1688 B (p=100) / 32088 B (p=2000); aktualizacja 81.5 ns / 87 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry.
- **Status**: dostępna jako VWMA.

### VWMAv1

- **Identyfikacja**: źródło `VWMAv1`; nowy: `ma.py` rodzaj `VWMA` (id 24), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: pętla O(p); rozgrzewka zerami.
- **Problem**: zera zamiast braków; nieużywana w MA_FUNCS.
- **Zmiana**: nieprzeniesiona osobno (wartości = VWMA).
- **Kategoria**: deduplikacja.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 2.4e-14 wzgl. (2.4e-10 bp, 2.5e-09 USD), mediana 1.3e-16, tylko-źródło 4, tylko-nowy 0; p=20: max 1.4e-14 wzgl. (1.4e-10 bp, 1.5e-09 USD), mediana 2.1e-16, tylko-źródło 19, tylko-nowy 0; p=100: max 1.1e-14 wzgl. (1.1e-10 bp, 9.7e-10 USD), mediana 4.2e-16, tylko-źródło 99, tylko-nowy 0; p=500: max 2.9e-14 wzgl. (2.9e-10 bp, 2.6e-09 USD), mediana 9.4e-16, tylko-źródło 499, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5; p=20: 20; p=100: 100; p=500: 500; p=2000: 2000.
- **Stan live**: stan = wektor float64 1688 B (p=100) / 32088 B (p=2000); aktualizacja 81.5 ns / 87 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry.
- **Status**: dostępna jako VWMA.

### SWMA

- **Identyfikacja**: źródło `SWMA_fast`; nowy: `ma.py` rodzaj `SWMA` (id 20), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: trójkątne wagi (konwolucja numpy).
- **Problem**: wyłączona w źródle („slow af”).
- **Zmiana**: FIR w stanie, O(p)/świeca.
- **Kategoria**: optymalizacja (udostępnienie).
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 3.9e-16 wzgl. (3.9e-12 bp, 2.9e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 6.3e-16 wzgl. (6.3e-12 bp, 4.4e-11 USD), mediana 1.1e-16, tylko-źródło 0, tylko-nowy 0; p=100: max 6.6e-16 wzgl. (6.6e-12 bp, 4.4e-11 USD), mediana 1.1e-16, tylko-źródło 0, tylko-nowy 0; p=500: max 6.6e-16 wzgl. (6.6e-12 bp, 5.8e-11 USD), mediana 1.1e-16, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 1656 B (p=100) / 32056 B (p=2000); aktualizacja 395 ns / 6.8e+03 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; konwolucja numpy ≤ 1e-12.
- **Status**: dostępna.

### SWMA_INV

- **Identyfikacja**: źródło `SWMA_INV_fast`; nowy: `ma.py` rodzaj `SWMA_INV` (id 21), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: odwrócone wagi trójkątne.
- **Problem**: wyłączona w źródle.
- **Zmiana**: FIR w stanie.
- **Kategoria**: optymalizacja (udostępnienie).
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 3.4e-16 wzgl. (3.4e-12 bp, 2.9e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 4.8e-16 wzgl. (4.8e-12 bp, 4.4e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 6.1e-16 wzgl. (6.1e-12 bp, 4.4e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=500: max 6.6e-16 wzgl. (6.6e-12 bp, 4.4e-11 USD), mediana 1.1e-16, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 1656 B (p=100) / 32056 B (p=2000); aktualizacja 396 ns / 6.79e+03 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; konwolucja numpy ≤ 1e-12.
- **Status**: dostępna.

### ALMA

- **Identyfikacja**: źródło `ALMA`; nowy: `ma.py` rodzaj `ALMA` (id 19), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: Arnaud Legoux: offset 0,85, sigma 6.
- **Problem**: wyłączona w źródle.
- **Zmiana**: FIR w stanie.
- **Kategoria**: optymalizacja (udostępnienie).
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 4.4e-16 wzgl. (4.4e-12 bp, 4.4e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 6.6e-16 wzgl. (6.6e-12 bp, 5.8e-11 USD), mediana 1.2e-16, tylko-źródło 0, tylko-nowy 0; p=100: max 1e-15 wzgl. (1e-11 bp, 1e-10 USD), mediana 1.5e-16, tylko-źródło 0, tylko-nowy 0; p=500: max 2.5e-15 wzgl. (2.5e-11 bp, 2.5e-10 USD), mediana 3.8e-16, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 1656 B (p=100) / 32056 B (p=2000); aktualizacja 379 ns / 6.73e+03 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 5.9e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; konwolucja numpy ≤ 1e-12.
- **Status**: dostępna.

### HAMMING

- **Identyfikacja**: źródło `HammingMA`; nowy: `ma.py` rodzaj `HAMMING` (id 22), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: okno Hamminga (np.hamming).
- **Problem**: wyłączona w źródle.
- **Zmiana**: FIR w stanie.
- **Kategoria**: optymalizacja (udostępnienie).
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 4.8e-16 wzgl. (4.8e-12 bp, 5.8e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=20: max 8.8e-16 wzgl. (8.8e-12 bp, 8.7e-11 USD), mediana 0, tylko-źródło 0, tylko-nowy 0; p=100: max 1.7e-15 wzgl. (1.7e-11 bp, 1.9e-10 USD), mediana 2.8e-16, tylko-źródło 0, tylko-nowy 0; p=500: max 3.3e-15 wzgl. (3.3e-11 bp, 3.1e-10 USD), mediana 4.5e-16, tylko-źródło 0, tylko-nowy 0.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 1656 B (p=100) / 32056 B (p=2000); aktualizacja 383 ns / 6.79e+03 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; konwolucja numpy ≤ 1e-12.
- **Status**: dostępna.

### VIDYA

- **Identyfikacja**: źródło `VIDYA(close, k, p), k = talib.CMO(close, p) (zakomentowana linia źródła)`; nowy: `ma.py` rodzaj `VIDYA` (id 14), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: v = α·k·x + (1−α·k)·v, α = 2/(p+1), k = |CMO|/100 (CMO TA-Lib: wygładzanie Wildera), start v[p−1] = x[p−1].
- **Problem**: rozgrzewka niezainicjalizowana (np.empty, p−1 przypadkowych liczb); k podawane z zewnątrz; w ma-2.0 agent użył CMO z prostego okna (inna definicja); VIDYA nie była w MA_FUNCS.
- **Zmiana**: ma-2.1: k = |CMO TA-Lib| jak w dokumentacji źródła; rozgrzewka NaN; NaN pomijany; stan: poprzednie wejście, wygładzone zyski/straty, wartość; wyłączenie p ≥ 100 z pilota COFNIĘTE.
- **Kategoria**: naprawa błędu + powrót do udokumentowanej definicji (ma-2.0 → ma-2.1).
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 1.4e-15 wzgl. (1.4e-11 bp, 1e-10 USD), mediana 0, tylko-źródło 4, tylko-nowy 0; p=20: max 2.4e-15 wzgl. (2.4e-11 bp, 2e-10 USD), mediana 2.3e-16, tylko-źródło 19, tylko-nowy 0; p=100: max 4.8e-15 wzgl. (4.8e-11 bp, 4.2e-10 USD), mediana 6.1e-16, tylko-źródło 99, tylko-nowy 0; p=500: max 8.3e-15 wzgl. (8.3e-11 bp, 7.3e-10 USD), mediana 1.4e-15, tylko-źródło 499, tylko-nowy 0.
  ma-2.0 (CMO z okna) vs ma-2.1 (CMO TA-Lib): p=5: mediana 8.2e-05, max 0.0074 wzgl.; p=20: mediana 0.00021, max 0.0046 wzgl.; p=100: mediana 0.001, max 0.012 wzgl.; p=500: mediana 0.0043, max 0.028 wzgl. — realna zmiana definicji, nie przyspieszenie.
- **Historia**: okno matematyczne: nieskończone (rekurencja), mały stan; restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 76 / 296; p=20: 571 / 4100; p=100: 8243 / >50000; p=500: >50000 / >50000; p=2000: >120000 / >120000.
- **Stan live**: stan = wektor float64 64 B (p=100) / 64 B (p=2000); aktualizacja 24.2 ns / 24.3 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 5.9e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; zgodność ze źródłem + talib.CMO ≤ 1e-12.
- **Status**: dostępna, wymaga stanu (wolne zapominanie).

### FWMA

- **Identyfikacja**: źródło `FWMA → CWMA(close, fib_to(p+1)[1:], p)`; nowy: `ma.py` rodzaj `FWMA` (id 23), `ma_run`, semantyka `ma-2.1`
- **Stara definicja**: wagi Fibonacciego znormalizowane min–max (pierwsza = 0 odrzucona); CWMA: wartość w p−1 z okna [0, p), dalej z okna [t−p, t).
- **Problem**: przesunięcie: od indeksu p okno kończy się na t−1 (bez bieżącej świecy); rozgrzewka zerami; print w każdym wywołaniu.
- **Zmiana**: FIR z oknem kończącym się w t (jak wartość w p−1 źródła); rozgrzewka NaN; bez print.
- **Kategoria**: naprawa błędu wyrównania.
- **Skutek (źródło vs nowy, rzeczywisty close)**: p=5: max 0.018 wzgl. (1.9e+02 bp, 2e+03 USD), mediana 0.00014, tylko-źródło 4, tylko-nowy 0; p=20: max 0.016 wzgl. (1.6e+02 bp, 1.7e+03 USD), mediana 0.00012, tylko-źródło 19, tylko-nowy 0; p=100: max 0.016 wzgl. (1.6e+02 bp, 1.7e+03 USD), mediana 0.00012, tylko-źródło 99, tylko-nowy 0; p=500: max 0.016 wzgl. (1.6e+02 bp, 1.7e+03 USD), mediana 0.00012, tylko-źródło 499, tylko-nowy 0.
  Przykład przed/po: wartość źródła w minucie t = nowa wartość w t−1 (max różnica 4.3e-16); cała różnica to ruch ceny w jednej minucie; zera w rozgrzewce: 19. Zależne: każdy wskaźnik z FWMA (MACD, BB, KC…) dostaje dziś o minutę świeższą średnią.
- **Historia**: okno matematyczne: skończone (p wartości); restart BEZ stanu z krótszej historii — wiek W, po którym błąd ≤ 1e-6 (cena: |Δ|/|ref|; log-zwrot: |Δ|/std), max z 12 startów: p=5: 5 / 5; p=20: 20 / 20; p=100: 100 / 100; p=500: 500 / 500; p=2000: 2000 / 2000.
- **Stan live**: stan = wektor float64 1656 B (p=100) / 32056 B (p=2000); aktualizacja 382 ns / 6.77e+03 ns na świecę; zapis/odczyt `featgen/state.py` (npz + nagłówek z kluczem, semantyką i początkiem akumulacji); restart ze stanu = bitowo jak bez przerwy.
- **Dowody**: prefiks na rzeczywistym szeregu identyczny: True; 25 porcji = całość: True; float32 wyjścia 6e-08 wzgl.; testy: przyczynowość (przyszły skok / zero / ujemna), batch = porcje z zapisem stanu = pojedyncze kroki, pierwszy indeks = wzór, powrót po NaN, puste wejście, niepoprawne parametry; konwolucja numpy ≤ 1e-12.
- **Status**: dostępna.

### CWMA

- **Identyfikacja**: źródło `CWMA(close, weights, p)`; nowy: brak
- **Stara definicja**: FIR z dowolnymi wagami podanymi z zewnątrz.
- **Problem**: przesunięcie jak wyżej.
- **Zmiana**: nieudostępniona jako osobny rodzaj (wagi nie są parametrem wyszukiwania); używana tylko przez FWMA.
- **Kategoria**: —.
- **Status**: nieprzeniesiona jako osobny rodzaj (wewnętrzna).

## Zachowanie brzegowe (wszystkie rodzaje, testowane)

- Puste wejście → pusty wynik, stan bez zmian.
- Niepoprawne parametry → `ValueError`: period < 1; LINREG < 2; FBA < 2; HMA < 4; VIDYA < 2; VWMA bez wolumenu tej samej długości.
- Brak wartości (NaN): okna skończone — NaN, dopóki luka jest w oknie, potem dokładne wartości; rekurencje (EMA, RMA, DEMA, TEMA, T3, MGD, FBA, VIDYA) — wejście pomijane, stan bez zmian. Generatory i tak działają na ciągu poprawnych świec (luka w siatce = NaN na wyjściu, stan bez zmian).
- Zerowy wolumen: VWMA — suma wolumenu okna 0 → NaN (0/0); ujemny wolumen → niepoprawne wejście (NaN w oknie). W danych development: 0 poprawnych świec z zerowym wolumenem.
- Poza domeną: GMA i MGD tylko dla wartości > 0 (rejestr nie oferuje ich dla wejść ze znakiem); DEMA/TEMA/T3/LINREG/HMA nie wygładzają wielkości nieujemnych (mogą dać wartość ujemną); Chaikin tylko z rodzajami równoważnymi na przesunięcie.

## Cztery osobne pytania o historię i restart

1. Zależność od inicjalizacji: kolumna „Historia” (W z 12 startów na całym development, dwie skale wejścia; tolerancje 1e-6 i 1e-9 w `ma_audit.json`). Wolne zapominanie nie jest powodem odrzucenia.
2. Batch vs porcje vs pojedyncze świece od TEGO SAMEGO początku: bitowo (testy dla wszystkich rodzajów i 3 okresów; rzeczywisty szereg 25 porcji).
3. Restart z zachowanego stanu: zapis na dysk i odczyt (`tests/test_featgen_state.py`, wszystkie rodziny generatorów, także VP/RP `all`) — bitowo.
4. Restart BEZ stanu z krótszej historii: W powyżej; dla VP/RP tabela w raporcie korekty (horyzont `all` nigdy się nie zbiega: błąd 0 skali wartości po 180 dniach historii) — dlatego live kontynuuje zapisany stan od stałego początku.

