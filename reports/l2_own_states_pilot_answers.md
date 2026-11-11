### Odpowiedź na główne pytanie

**Nie.** Dodanie jednej rundy własnych stanów (50 / 50 wagi) **pogorszyło** PnL holdoutu L2 dla obu Oracle'i:
f0.5_h0 +5 298,94 → −754,57 USDC (−6 053,50; pełna próbka 1000 stanów, COMPLETE), f4_h120 +2 013,73 → +1 445,40 USDC
(−568,33; PARTIAL_SAMPLE, N_S = 349 z 1000 planowanych). MDD wzrosło (8,85% → 28,07%; 13,78% → 15,83%).

### Co zmieniło transakcje i wynik

- Baseline był w praktyce strategią „kup / sprzedaj i trzymaj”: f0.5_h0 2 otwarcia (LONG 08-03 → odwrócenie na SHORT
  09-21, trzymany do T), f4_h120 1 LONG od 08-01 trzymany do T (prawie identyczny z kontrolą HOLD_LONG: 12 013,73 vs
  11 933,57). Na calibration (in-sample) oba baseline'y też otworzyły **jedną** pozycję (SHORT) zaraz po rozgrzewce i
  trzymały ją do końca — więc własne stany to prawie wyłącznie stany „w SHORT” (f0.5_h0: 986 SHORT + 14 FLAT przed
  otwarciem; f4_h120: 349 SHORT). Grupa „otwarty LONG” była pusta, jej miejsca uzupełniono z reguły równomiernej.
- Na wierszach nauczyciela (optymalna ścieżka) przewagi CLOSE / TO_LONG są prawie zawsze ujemne (> 0 w 0,0% / 0,0%
  dla f0.5_h0, 0,4% / 0,4% dla f4_h120). Na własnych stanach — konto trzymające jeden SHORT przez cały okres — są mniej
  ujemne i częściej dodatnie (f0.5_h0: CLOSE > 0 w 3,7%, TO_LONG 2,1%, mediany −0,0059 / −0,0150 vs −0,0212 / −0,0429 u
  nauczyciela; f4_h120: 15,8% / 8,0%, mediany −0,0007 / −0,0054 vs −0,0052 / −0,0122). Z wagą 50% przesunęło to głowy
  CLOSE i TO_LONG w górę; na holdoucie ich predykcje częściej przekraczają 0.
- Skutek: zamiast trzymania — częste zamykanie i ponowne otwieranie: f0.5_h0 45 otwarć / 44 rzeczywiste wyjścia
  (43 CLOSE, 23 TO_LONG, 22 TO_SHORT; prowizje 326,83 vs 16,86), f4_h120 107 / 106 (104 CLOSE, 100 TO_LONG, 7 TO_SHORT;
  prowizje 1 195,67 vs 4,50). Dla f0.5_h0 decydujący był start: SHORT 08-03 → 08-24 w silnym wzroście
  (63 748 → 78 093) zamiast LONG baseline'u — sierpień −2 223 vs +2 488 USDC; późniejsze miesiące dodatnie, ale mniejsze.
  Dla f4_h120 cenowy wynik zrealizowany +3 102,62 był wyższy niż niezrealizowany baseline'u (+2 297,20), ale prowizje
  (1 195,67) i końcowa strata niezrealizowana (−221,49) dały w sumie mniej.
- Większa liczba transakcji nie była sukcesem: zmieniło się realne zamykanie / odwracanie (wiele rzeczywistych
  wyjść zamiast żadnego / jednego), a wynik spadł.

### Zakres i ograniczenia

- f4_h120: wycenione dokładnie zostały tylko zapytania, w których budżet nie może wiązać (r0 ≥ maks. liczby otwarć
  do końca: 1047 zapytań, stany z ostatniej ~⅓ calibration); 1953 zapytania z wiążącym budżetem przepełniły listę
  4096 żywych pozycji w pierwszym przebiegu. Retry (32 768) nie wystartował, bo pierwsze przebiegi obu Oracle'i
  zużyły dokładnie limit 6000 prób (3000 + 3000) — limit prób, nie czasu (668 s z 1800 s). Model f4_h120 jest więc
  wytrenowany na **czasowo obciążonej** części próbki (wiosna–lato 2026) i oznaczony PARTIAL_SAMPLE.
- To jedna runda i jeden refit na Oracle'a na holdoucie, który nie jest niezależny; różnice wynikają z kilku
  decyzji jednego rachunku. Wynik nie dowodzi, że uczenie na własnych stanach jest bezużyteczne — pokazuje, że w
  tej konfiguracji (stany jednego, prawie stałego konta, 50% wagi, polityka „akcja przy przewadze > 0”) przesuwa
  model w stronę częstego handlu i obniża PnL.
- Testy techniczne poza zegarem: dwa przebiegi „smoke” na kopii configu w katalogu tymczasowym (6 stanów na Oracle'a,
  wyniki odrzucone, nieużyte w produkcji): pierwszy ujawnił błąd zapisu przerwanej porcji (pętla retry) i przepełnienia
  f4_h120, co doprowadziło do poprawki watchdoga, dokładnej redukcji „budżet nie wiąże → wyszukiwanie bez limitu”,
  retry w porcjach po 4 i limitu jednego timeoutu retry na Oracle'a — wszystko przed zamrożeniem planu produkcyjnego,
  bez zmiany reguł próbki, celu, modelu ani wag.
