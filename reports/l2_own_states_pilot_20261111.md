# L2 uczony również na własnych stanach — pilot 30 minut (2026-11-11)

Run `fa6a529c82f0` (`data/results/students/l2_own_states/fa6a529c82f0/`, poza gitem). Config [`configs/l2_own_states_pilot.json`](../configs/l2_own_states_pilot.json), kontrakt [`docs/l2_own_states_contract.md`](../docs/l2_own_states_contract.md), kod `src/trilevel_v1/students/ownstates.py`. Baseline = zapisane modele L2 z etapu B v2 (run `107aab04d0db`), niezmienione. Semantyka końca **`mtm_v2`** (bez zamknięcia na końcu okresu, bez hipotetycznej opłaty wyjścia). Okres oceny 2026-08-01 … 2026-11-03 (94 dni, FLAT / 10 000 USDC) był już oglądany i jest użyty ponownie za zgodą użytkownika — to ocena porównawcza, **nie niezależny test końcowy**.

## 1. PnL holdoutu — przed / po

| Oracle | Status/liczba własnych stanów | PnL baseline USDC/% | PnL po dodaniu stanów USDC/% | Różnica USDC | MDD przed/po | Otwarcia / rzeczywiste wyjścia / pozycja na T |
| --- | --- | --- | --- | --- | --- | --- |
| f0.5_h0 | **COMPLETE**, N_S = 1000 / 1000 plan. | +5,298.94 / +52.99% | -754.57 / -7.55% | -6,053.50 | -8.85% / -28.07% | 2 / 1 / SHORT 0.15814 BTC → 45 / 44 / SHORT 0.10651 BTC |
| f4_h120 | **PARTIAL_SAMPLE**, N_S = 349 / 1000 plan. | +2,013.73 / +20.14% | +1,445.40 / +14.45% | -568.33 | -13.78% / -15.83% | 1 / 0 / LONG 0.16005 BTC → 107 / 106 / LONG 0.14905 BTC |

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

## 2. Rozbicie wyniku (jedno ciągłe konto na wariant, MTM na T)

| wariant | PnL cenowy zreal. | PnL cenowy niezreal. | prowizje | funding | kapitał końcowy | 2026-08 | 2026-09 | 2026-10 | 2026-11 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f0.5_h0 L2 baseline | +3,811.30 | +1,509.13 | 16.86 | -4.64 | 15,298.94 | +2,488 | +1,630 | +1,057 | +123 |
| f0.5_h0 L2_own_states | -961.00 | +527.01 | 326.83 | +6.26 | 9,245.43 | -2,223 | +814 | +572 | +83 |
| f4_h120 L2 baseline | +0.00 | +2,297.20 | 4.50 | -278.97 | 12,013.73 | +2,496 | +712 | -1,070 | -124 |
| f4_h120 L2_own_states | +3,102.62 | -221.49 | 1,195.67 | -240.06 | 11,445.40 | +2,379 | +630 | -1,386 | -178 |
| kontrola HOLD_LONG (v2 A, ta sama wycena MTM) | +0.00 | +2,216.16 | 4.50 | -278.09 | 11,933.57 | +2,413 | +707 | -1,063 | -123 |

Każdy wiersz to osobny rachunek; wierszy nie sumujemy. Miesiące: zmiana kapitału (mark na close ostatniej minuty miesiąca; ostatni miesiąc kończy się kapitałem końcowym).

Transakcje (wejście → wyjście / wycena):

- f0.5_h0 baseline: LONG 2026-08-03 08:09 @ 62511.0 → 2026-09-21 19:23 @ 86348.0 (filled); SHORT 2026-09-21 19:23 @ 86348.0 → T (MTM) (open_at_end)
- f0.5_h0 L2_own_states: SHORT 2026-08-03 14:30 @ 63748.0 → 2026-08-24 11:33 @ 78093.0 (filled); LONG 2026-08-24 11:34 @ 78092.0 → 2026-08-24 12:04 @ 78275.0 (filled); LONG 2026-08-24 12:05 @ 78274.0 → 2026-08-27 09:28 @ 80448.0 (filled); LONG 2026-08-27 09:29 @ 80439.0 → 2026-08-27 15:13 @ 80543.0 (filled); LONG 2026-08-27 15:14 @ 80710.0 → 2026-09-01 05:56 @ 79229.0 (filled); LONG 2026-09-01 06:01 @ 79120.0 → 2026-09-03 13:40 @ 78821.0 (filled); LONG 2026-09-03 13:41 @ 78764.0 → 2026-09-03 13:42 @ 78867.0 (filled); LONG 2026-09-03 13:43 @ 78814.0 → 2026-09-03 13:44 @ 78881.0 (filled); LONG 2026-09-03 13:45 @ 78887.0 → 2026-09-09 12:58 @ 79605.0 (filled); LONG 2026-09-09 12:59 @ 79581.0 → 2026-09-14 14:14 @ 78496.0 (filled); LONG 2026-09-14 14:15 @ 78494.0 → 2026-09-14 14:17 @ 78485.0 (filled); LONG 2026-09-14 14:18 @ 78550.0 → 2026-09-14 14:19 @ 78544.0 (filled); LONG 2026-09-14 14:21 @ 78521.0 → 2026-09-14 14:35 @ 78573.0 (filled); LONG 2026-09-14 15:53 @ 78620.0 → 2026-09-14 15:56 @ 78609.0 (filled); LONG 2026-09-14 16:18 @ 78633.0 → 2026-09-14 16:43 @ 78609.0 (filled); LONG 2026-09-14 16:46 @ 78667.0 → 2026-09-18 10:57 @ 78263.0 (filled); LONG 2026-09-18 10:58 @ 78275.0 → 2026-09-18 13:41 @ 78997.0 (filled); LONG 2026-09-18 13:43 @ 79110.0 → 2026-09-18 13:45 @ 79293.0 (filled); LONG 2026-09-18 13:46 @ 79370.0 → 2026-09-21 00:27 @ 81819.0 (filled); LONG 2026-09-21 00:28 @ 81821.0 → 2026-09-21 15:02 @ 86024.0 (filled); SHORT 2026-09-21 15:02 @ 86024.0 → 2026-10-02 04:30 @ 86759.0 (filled); SHORT 2026-10-02 05:54 @ 85989.0 → 2026-10-02 12:31 @ 86938.0 (filled); SHORT 2026-10-02 12:32 @ 86769.0 → 2026-10-02 13:38 @ 87038.0 (filled); LONG 2026-10-02 13:40 @ 87074.0 → 2026-10-04 22:23 @ 86539.0 (filled); LONG 2026-10-04 23:11 @ 86535.0 → 2026-10-14 08:09 @ 84010.0 (filled); SHORT 2026-10-14 08:10 @ 84062.0 → 2026-10-15 13:24 @ 80391.0 (filled); LONG 2026-10-15 13:25 @ 80405.0 → 2026-10-19 07:13 @ 82822.0 (filled); SHORT 2026-10-19 07:14 @ 82806.0 → 2026-10-19 07:38 @ 82979.0 (filled); SHORT 2026-10-19 07:39 @ 82966.0 → 2026-10-20 14:58 @ 83330.0 (filled); SHORT 2026-10-20 14:59 @ 83286.0 → 2026-10-21 08:44 @ 83367.0 (filled); SHORT 2026-10-21 08:45 @ 83326.0 → 2026-10-21 08:46 @ 83348.0 (filled); SHORT 2026-10-21 08:47 @ 83346.0 → 2026-10-21 08:50 @ 83593.0 (filled); SHORT 2026-10-21 08:51 @ 83678.0 → 2026-10-21 13:05 @ 83834.0 (filled); SHORT 2026-10-21 13:06 @ 83762.0 → 2026-10-21 13:17 @ 83839.0 (filled); SHORT 2026-10-21 13:18 @ 83773.0 → 2026-10-21 13:48 @ 83854.0 (filled); SHORT 2026-10-21 13:49 @ 83837.0 → 2026-10-21 13:50 @ 83872.0 (filled); SHORT 2026-10-21 13:51 @ 83838.0 → 2026-10-21 13:52 @ 83839.0 (filled); SHORT 2026-10-21 13:53 @ 83811.0 → 2026-10-21 13:57 @ 83904.0 (filled); SHORT 2026-10-21 13:58 @ 83912.0 → 2026-10-21 14:09 @ 83857.0 (filled); SHORT 2026-10-21 14:10 @ 83853.0 → 2026-10-24 15:43 @ 79417.0 (filled); LONG 2026-10-24 15:44 @ 79414.0 → 2026-10-28 03:45 @ 81172.0 (filled); SHORT 2026-10-28 03:46 @ 81197.0 → 2026-10-28 03:54 @ 81133.0 (filled); SHORT 2026-10-28 03:55 @ 81115.0 → 2026-10-28 08:14 @ 81123.0 (filled); SHORT 2026-10-28 08:15 @ 81133.0 → 2026-10-29 15:48 @ 81798.0 (filled); SHORT 2026-10-29 15:49 @ 81753.0 → T (MTM) (open_at_end)
- f4_h120 baseline: LONG 2026-08-01 18:31 @ 62452.0 → T (MTM) (open_at_end)
- f4_h120 L2_own_states: LONG 2026-08-01 17:52 @ 62651.0 → 2026-08-27 01:50 @ 78945.0 (filled); LONG 2026-08-27 02:41 @ 78701.0 → 2026-08-27 09:17 @ 79917.0 (filled); LONG 2026-08-27 09:19 @ 79882.0 → 2026-08-27 23:21 @ 80321.0 (filled); LONG 2026-08-28 00:19 @ 80396.0 → 2026-08-28 23:58 @ 77799.0 (filled); LONG 2026-08-29 00:10 @ 77848.0 → 2026-08-29 02:11 @ 77753.0 (filled); LONG 2026-08-29 02:12 @ 77755.0 → 2026-08-29 18:02 @ 78111.0 (filled); LONG 2026-08-29 18:03 @ 78092.0 → 2026-08-29 23:31 @ 78245.0 (filled); LONG 2026-08-29 23:32 @ 78245.0 → 2026-08-31 05:27 @ 78090.0 (filled); LONG 2026-08-31 07:48 @ 78236.0 → 2026-08-31 17:58 @ 78900.0 (filled); LONG 2026-08-31 20:37 @ 78788.0 → 2026-09-02 20:39 @ 77444.0 (filled); SHORT 2026-09-03 01:32 @ 77451.0 → 2026-09-03 04:11 @ 77815.0 (filled); LONG 2026-09-03 07:50 @ 77712.0 → 2026-09-04 04:24 @ 81128.0 (filled); LONG 2026-09-04 04:27 @ 81159.0 → 2026-09-04 09:17 @ 81265.0 (filled); LONG 2026-09-04 09:19 @ 81278.0 → 2026-09-04 11:25 @ 81245.0 (filled); LONG 2026-09-04 11:26 @ 81235.0 → 2026-09-04 19:18 @ 79739.0 (filled); LONG 2026-09-04 19:52 @ 79672.0 → 2026-09-05 03:08 @ 79500.0 (filled); LONG 2026-09-05 03:09 @ 79496.0 → 2026-09-05 05:31 @ 79560.0 (filled); LONG 2026-09-05 05:32 @ 79566.0 → 2026-09-05 17:54 @ 80067.0 (filled); LONG 2026-09-05 17:55 @ 80041.0 → 2026-09-06 01:07 @ 79947.0 (filled); LONG 2026-09-06 01:08 @ 79959.0 → 2026-09-06 03:40 @ 79980.0 (filled); LONG 2026-09-06 03:41 @ 79987.0 → 2026-09-06 05:41 @ 80041.0 (filled); LONG 2026-09-06 05:42 @ 80081.0 → 2026-09-06 18:38 @ 79930.0 (filled); LONG 2026-09-06 19:02 @ 79879.0 → 2026-09-06 21:12 @ 79976.0 (filled); LONG 2026-09-06 21:19 @ 79997.0 → 2026-09-06 23:19 @ 80217.0 (filled); LONG 2026-09-06 23:20 @ 80230.0 → 2026-09-07 02:50 @ 80242.0 (filled); LONG 2026-09-07 03:01 @ 79806.0 → 2026-09-08 00:50 @ 79234.0 (filled); LONG 2026-09-08 02:06 @ 79325.0 → 2026-09-09 01:41 @ 78815.0 (filled); LONG 2026-09-09 01:49 @ 78824.0 → 2026-09-09 04:37 @ 78900.0 (filled); LONG 2026-09-09 05:04 @ 79063.0 → 2026-09-09 07:06 @ 79256.0 (filled); LONG 2026-09-09 07:43 @ 79218.0 → 2026-09-10 05:16 @ 78411.0 (filled); LONG 2026-09-10 05:38 @ 78452.0 → 2026-09-11 04:09 @ 76952.0 (filled); SHORT 2026-09-11 04:27 @ 77114.0 → 2026-09-12 17:42 @ 77181.0 (filled); LONG 2026-09-12 17:42 @ 77181.0 → 2026-09-15 15:48 @ 76418.0 (filled); SHORT 2026-09-15 17:36 @ 77196.0 → 2026-09-16 13:11 @ 75644.0 (filled); LONG 2026-09-17 02:07 @ 76203.0 → 2026-09-17 17:43 @ 76759.0 (filled); LONG 2026-09-17 17:52 @ 76575.0 → 2026-09-18 01:13 @ 76627.0 (filled); LONG 2026-09-18 01:14 @ 76558.0 → 2026-09-18 03:15 @ 77286.0 (filled); LONG 2026-09-18 03:20 @ 77400.0 → 2026-09-18 05:20 @ 77500.0 (filled); LONG 2026-09-18 05:21 @ 77504.0 → 2026-09-18 07:21 @ 77747.0 (filled); LONG 2026-09-18 07:24 @ 77765.0 → 2026-09-21 05:44 @ 81657.0 (filled); LONG 2026-09-21 05:45 @ 81657.0 → 2026-09-22 17:57 @ 86653.0 (filled); LONG 2026-09-22 18:28 @ 86366.0 → 2026-09-23 00:43 @ 86555.0 (filled); LONG 2026-09-23 01:55 @ 86251.0 → 2026-09-23 04:49 @ 87260.0 (filled); LONG 2026-09-23 05:20 @ 86923.0 → 2026-09-24 08:05 @ 84526.0 (filled); LONG 2026-09-24 08:49 @ 83569.0 → 2026-09-25 01:04 @ 84676.0 (filled); LONG 2026-09-25 01:17 @ 84669.0 → 2026-09-25 19:17 @ 83965.0 (filled); LONG 2026-09-26 05:13 @ 83939.0 → 2026-09-26 23:55 @ 84409.0 (filled); LONG 2026-09-27 01:16 @ 84376.0 → 2026-09-27 03:26 @ 84361.0 (filled); LONG 2026-09-27 03:32 @ 84367.0 → 2026-09-27 07:52 @ 84679.0 (filled); LONG 2026-09-27 07:53 @ 84674.0 → 2026-09-27 10:13 @ 85003.0 (filled); LONG 2026-09-27 10:14 @ 85024.0 → 2026-09-28 10:28 @ 82778.0 (filled); LONG 2026-09-28 10:29 @ 82765.0 → 2026-09-28 12:59 @ 83580.0 (filled); LONG 2026-09-28 17:01 @ 83576.0 → 2026-09-29 18:36 @ 83505.0 (filled); SHORT 2026-09-29 18:42 @ 83649.0 → 2026-09-29 21:02 @ 83574.0 (filled); SHORT 2026-09-29 22:14 @ 83684.0 → 2026-09-30 02:33 @ 83327.0 (filled); LONG 2026-09-30 17:16 @ 84167.0 → 2026-10-01 04:51 @ 84108.0 (filled); LONG 2026-10-01 06:41 @ 84097.0 → 2026-10-01 23:52 @ 84813.0 (filled); LONG 2026-10-02 00:11 @ 84794.0 → 2026-10-02 03:33 @ 85403.0 (filled); LONG 2026-10-02 03:34 @ 85392.0 → 2026-10-02 11:12 @ 86476.0 (filled); LONG 2026-10-02 11:13 @ 86450.0 → 2026-10-03 02:21 @ 84631.0 (filled); LONG 2026-10-03 02:22 @ 84643.0 → 2026-10-08 22:29 @ 81790.0 (filled); LONG 2026-10-08 23:19 @ 81814.0 → 2026-10-09 01:43 @ 81875.0 (filled); LONG 2026-10-09 01:45 @ 81942.0 → 2026-10-09 03:56 @ 82349.0 (filled); LONG 2026-10-09 04:01 @ 82391.0 → 2026-10-09 06:34 @ 82499.0 (filled); LONG 2026-10-09 06:35 @ 82489.0 → 2026-10-09 10:16 @ 82655.0 (filled); LONG 2026-10-09 10:20 @ 82608.0 → 2026-10-10 02:13 @ 82656.0 (filled); LONG 2026-10-10 02:24 @ 82599.0 → 2026-10-15 01:10 @ 81842.0 (filled); LONG 2026-10-15 02:29 @ 80342.0 → 2026-10-15 17:59 @ 82430.0 (filled); LONG 2026-10-15 20:56 @ 81938.0 → 2026-10-16 21:36 @ 81697.0 (filled); LONG 2026-10-16 21:37 @ 81682.0 → 2026-10-17 01:55 @ 81540.0 (filled); LONG 2026-10-17 01:56 @ 81523.0 → 2026-10-18 03:06 @ 81813.0 (filled); LONG 2026-10-18 03:08 @ 81832.0 → 2026-10-18 23:21 @ 81786.0 (filled); LONG 2026-10-19 04:45 @ 82735.0 → 2026-10-20 01:58 @ 81758.0 (filled); LONG 2026-10-20 03:31 @ 81841.0 → 2026-10-20 17:51 @ 82882.0 (filled); LONG 2026-10-20 18:07 @ 82639.0 → 2026-10-20 23:52 @ 83014.0 (filled); LONG 2026-10-21 01:10 @ 82814.0 → 2026-10-21 03:37 @ 82818.0 (filled); LONG 2026-10-21 03:40 @ 82749.0 → 2026-10-21 06:35 @ 82881.0 (filled); LONG 2026-10-21 08:16 @ 83112.0 → 2026-10-21 17:55 @ 84634.0 (filled); LONG 2026-10-21 18:52 @ 84421.0 → 2026-10-22 01:24 @ 84317.0 (filled); LONG 2026-10-22 01:37 @ 83957.0 → 2026-10-22 19:32 @ 81537.0 (filled); SHORT 2026-10-23 00:48 @ 81512.0 → 2026-10-23 03:54 @ 82031.0 (filled); LONG 2026-10-23 03:55 @ 82016.0 → 2026-10-23 05:57 @ 81865.0 (filled); LONG 2026-10-23 06:01 @ 81814.0 → 2026-10-23 08:21 @ 81847.0 (filled); LONG 2026-10-23 08:22 @ 81848.0 → 2026-10-24 11:18 @ 80632.0 (filled); LONG 2026-10-24 12:20 @ 80703.0 → 2026-10-24 18:13 @ 80326.0 (filled); LONG 2026-10-24 18:22 @ 80288.0 → 2026-10-24 20:23 @ 80518.0 (filled); LONG 2026-10-24 20:28 @ 80556.0 → 2026-10-24 22:30 @ 80471.0 (filled); LONG 2026-10-24 22:33 @ 80492.0 → 2026-10-26 10:01 @ 80464.0 (filled); SHORT 2026-10-26 12:29 @ 80520.0 → 2026-10-26 17:48 @ 80138.0 (filled); LONG 2026-10-26 17:48 @ 80138.0 → 2026-10-27 00:37 @ 80261.0 (filled); LONG 2026-10-27 22:38 @ 80819.0 → 2026-10-28 00:49 @ 80695.0 (filled); LONG 2026-10-28 01:03 @ 80660.0 → 2026-10-28 04:12 @ 80980.0 (filled); LONG 2026-10-28 04:19 @ 80955.0 → 2026-10-28 06:47 @ 80882.0 (filled); LONG 2026-10-28 06:49 @ 80850.0 → 2026-10-28 17:46 @ 80732.0 (filled); LONG 2026-10-28 18:08 @ 80784.0 → 2026-10-29 05:26 @ 80349.0 (filled); LONG 2026-10-29 06:04 @ 80169.0 → 2026-10-30 03:42 @ 78009.0 (filled); LONG 2026-10-30 05:06 @ 78446.0 → 2026-10-31 00:52 @ 77507.0 (filled); LONG 2026-10-31 00:53 @ 77497.0 → 2026-10-31 07:18 @ 77437.0 (filled); LONG 2026-10-31 07:19 @ 77421.0 → 2026-10-31 11:52 @ 77581.0 (filled); LONG 2026-10-31 11:53 @ 77601.0 → 2026-11-01 01:41 @ 77715.0 (filled); LONG 2026-11-01 01:42 @ 77707.0 → 2026-11-01 03:42 @ 77822.0 (filled); LONG 2026-11-01 03:43 @ 77822.0 → 2026-11-01 06:07 @ 77927.0 (filled); LONG 2026-11-01 06:08 @ 77933.0 → 2026-11-01 08:33 @ 78001.0 (filled); LONG 2026-11-01 08:35 @ 78065.0 → 2026-11-01 14:21 @ 78065.0 (filled); LONG 2026-11-01 14:22 @ 78054.0 → 2026-11-01 16:31 @ 78084.0 (filled); LONG 2026-11-01 16:33 @ 78064.0 → 2026-11-02 05:09 @ 78395.0 (filled); LONG 2026-11-02 05:13 @ 78291.0 → T (MTM) (open_at_end)

## 3. Własne stany: plan, wyceny, kompletność

| Oracle | kandydaci | stany plan. | kompletne | niekompletne | zapytania plan. / unikalne | cache (duplikaty) | próby (w tym retry) | statusy wycen (unikalne) | poza pasmem | koniec wycen |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| f0.5_h0 | 659997 | 1000 | 1000 | 0 | 3000 / 3000 | 0 | 3000 (0 retry) | {'EXACT': 3000} | 0 | plan_exhausted |
| f4_h120 | 659880 | 1000 | 349 | 651 | 3000 / 3000 | 0 | 3000 (0 retry) | {'EXACT': 1047, 'ERROR': 1953} | 0 | attempt_cap |

- **f0.5_h0** rollout baseline'u na calibration (in-sample, diagnostyka): 1 otwarć, 0 rzeczywistych zamknięć, otwarta pozycja na końcu: True; minuty LONG 0, SHORT 659971; kontrole stanu True, księgowanie vs kernel 1.8e-15.
  Grupy planu: {'uniform_time': 500, 'open_long': 0, 'open_short': 250, 'uniform_fill': 250, 'all_available': 0}; kompletne wg grup: {'uniform_time': 500, 'open_long': 0, 'open_short': 250, 'uniform_fill': 250, 'all_available': 0}.
  Pierwsza próbka kosztu (32 stanów, 96 zapytań): przygotowanie granic 26.1 s, zapytania 0.1 s, statusy {'OK': 96}.
- **f4_h120** rollout baseline'u na calibration (in-sample, diagnostyka): 1 otwarć, 0 rzeczywistych zamknięć, otwarta pozycja na końcu: True; minuty LONG 0, SHORT 671361; kontrole stanu True, księgowanie vs kernel 5.4e-15.
  Grupy planu: {'uniform_time': 500, 'open_long': 0, 'open_short': 250, 'uniform_fill': 250, 'all_available': 0}; kompletne wg grup: {'uniform_time': 178, 'open_long': 0, 'open_short': 82, 'uniform_fill': 89, 'all_available': 0}.
  Pierwsza próbka kosztu (32 stanów, 96 zapytań): przygotowanie granic 82.0 s, zapytania 9.5 s, statusy {'OK': 27, 'live_positions_capacity': 69}.

## 4. Mieszanina treningowa 50 / 50

| Oracle | N_H | N_S | suma wag H | suma wag S | udział S | wiersze H / S per głowa (waga) |
|---|---:|---:|---:|---:|---:|---|
| f0.5_h0 | 659493 | 1000 | 329,746.50 | 329,746.50 | 0.5000 | close: 649188 / 986 (162,507.5 / 162,565.0); to_long: 313603 / 1000 (78,400.8 / 164,873.3); to_short: 355353 / 14 (88,838.2 / 2,308.2) |
| f4_h120 | 443778 | 349 | 221,889.00 | 221,889.00 | 0.5000 | close: 428115 / 349 (107,036.5 / 110,944.5); to_long: 210648 / 349 (52,662.0 / 110,944.5); to_short: 248762 / 0 (62,190.5 / 0.0) |

Wagi: w_H = 0,5 / k_i, w_S = 0,5 · (N_H / N_S) / k_i na legalną parę stan–akcja poza KEEP; suma = N_H (jak baseline z wagą 1/k), bez normalizacji per głowa. Parametry LightGBM identyczne z zapisanym baseline'em (sprawdzane), model fitowany od zera raz na Oracle'a.

## 5. Czas i pamięć (limit 1800 s / 32 GB, zegar kumulowany)

- Zużyty czas produkcyjny: **668 s z 1800 s**; szczyt RAM drzewa procesów 19.9 GB; status zegara FINISHED; uruchomienia workera 1.
- Przerwania watchdogiem: brak.
- Wczytanie wspólnych danych (sumarycznie po sesjach): 1.5 s.

| Oracle | wejścia | kontrola baseline | rollout | próbka | granice | zapytania | retry | złożenie | kontrola refitu | refit | replay holdoutu |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f0.5_h0 | 1.3 | 1.7 | 8.6 | 0.1 | 26.1 | 2.9 | 0.0 | 0.1 | 7.3 | 15.2 | 3.3 |
| f4_h120 | 1.2 | 3.1 | 17.5 | 0.1 | 82.0 | 327.9 | 0.0 | 0.2 | 6.4 | 13.2 | 4.1 |
- f0.5_h0 granice relaksacji: 26.1 s, 12.0 GB (pasmo −248/+248 wokół r_S), RSS 13.9 GB
- f4_h120 granice relaksacji: 82.0 s, 16.8 GB (pasmo −352/+32 wokół r_S), RSS 18.6 GB

## 6. Kontrole

- f0.5_h0: replay zapisanego baseline'u obecnym kodem: True (rel 0.0e+00, decyzje równe True); ścieżka fitu odtwarza baseline z samego H: True; predykcje kernel vs biblioteka (nowy model): True; ograniczenia K/h_min i księgowanie: {'booking_vs_kernel_rel': 1.3322676295501878e-15, 'constraints_ok': True, 'entries_refused': 0}.
- f4_h120: replay zapisanego baseline'u obecnym kodem: True (rel 0.0e+00, decyzje równe True); ścieżka fitu odtwarza baseline z samego H: True; predykcje kernel vs biblioteka (nowy model): True; ograniczenia K/h_min i księgowanie: {'booking_vs_kernel_rel': 1.4432899320127035e-15, 'constraints_ok': True, 'entries_refused': 0}.

## 7. Zakres interpretacji

- Jedna runda, jeden refit na Oracle'a, dwa Oracle'e; holdout nie jest niezależny. Różnica PnL to wynik jednego ciągłego rachunku na 94 dniach — przy 1–3 transakcjach jest bardzo wrażliwa na pojedyncze decyzje i nie jest dowodem skuteczności ani nieskuteczności metody.
- Próbka własnych stanów jest celowo dobraną mieszanką do uczenia (czas / LONG / SHORT), nie bezstronną próbą do pomiaru PnL.
- Status PARTIAL_SAMPLE oznacza model z mniejszą niż planowana liczbą kompletnych stanów; brak modelu z powodu kosztu nie dowodzi nieskuteczności metody.

## 8. Komendy

```powershell
scripts\run_l2_own_states.ps1 -Tests     # celowane testy
scripts\run_l2_own_states.ps1 -Run       # przebieg / resume (zegar 1800 s nie jest otwierany ponownie)
scripts\run_l2_own_states.ps1            # status
scripts\run_l2_own_states.ps1 -Report    # odtworzenie raportu z artefaktów
```

Plan zamrożony: commit `ea2b23ceb50265f58ec21dbaab1bcd13d6e90dae`, klucz kodu `b613c2ca487f5ebf`, 2026-11-11T00:14:07.490331+00:00.
