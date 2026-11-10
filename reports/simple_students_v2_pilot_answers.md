### Odpowiedzi (stan końcowy: A COMPLETE, B PARTIAL_BUDGET_LIMIT, C SKIPPED_B_PARTIAL)

**Jaki był PnL i co go wytworzyło?** Każdy Student pilota otwiera na holdoucie 1–2 pozycje i trzyma je do końca.
Wynik to więc prawie wyłącznie ruch ceny jednej otwartej pozycji, wyceniony MTM na close[L]. Opłaty to 4–17 USDC,
funding od −279 do +226 USDC.
- f0.5_h0 L2: +5 299 USDC (+53,0%). Złożenie: zrealizowane +3 811 (long od 2026-08-03, odwrócony 2026-09-21 po
  86 348), niezrealizowane +1 509 (short otwarty na T), opłaty −17, funding −5.
- f0.5_h0 pi0: −936 USDC (−9,4%). Short otwarty 2026-08-19 po 68 835 i trzymany do T; niezrealizowane −1 157,
  funding +226, opłata −4.
- f4_h120 L2: +2 014 USDC (+20,1%). Long od pierwszych godzin; niezrealizowane +2 297, funding −279.
- f4_h120 pi0: +1 800 USDC (+18,0%). Ten sam typ longa, wejście ok. 2 dni później.
- Dla porównania HOLD_LONG MTM: +1 934 USDC.

**Czy zmiana uczenia poprawiła PnL? Czy zadziałał warunek C?** Nie. W obu kompletnych parach pi0 − L2 jest ujemne:
−6 235 USDC (f0.5_h0) i −214 USDC (f4_h120). Warunek C wymagał trzech kompletnych par. Nauczyciel f16_h0 nie
zmieścił się w limicie, więc C = **SKIPPED_B_PARTIAL**. Mediana dwóch dostępnych par i tak byłaby ujemna.
pi0 nauczył się prawie wyłącznie KEEP: zgodność argmax z nauczycielem 99,96% / 99,4%, ale nauczyciel w ponad 99%
stanów wybiera KEEP. W ocenie pi0 zawiera jedną transakcję, tak jak L2. Wynik ekonomiczny zależy więc od momentu i
strony tego jednego wejścia, a nie od jakości uczenia decyzji.

**Czy własne stany pomogły przy rzeczywistym koszcie?** Nie sprawdzono. Etap C nie był uruchomiony (reguła
zamrożona przed wynikami). Nie było zapytań o stany Studenta, refitu ani wydatku z limitu C.

**Koszt B.** Zużyto 7 201 s z 7 200 s (watchdog zakończył worker przy limicie). Szczyt RAM całego drzewa procesów
wyniósł 9,5 GB z 32 GB.
- f0.5_h0: referencja 13 s, 1 403 058 zapytań w 314 s, wszystkie OK.
- f4_h120: referencja 107 s, 939 727 zapytań w 702 s, wszystkie OK.
- f16_h0: referencja 430 s, relaksacja 228 s, 1 404 003 z 1 404 378 zapytań OK w 1 341 s. 375 zapytań
  przekroczyło listę żywych pozycji (4096). Ich ponowienie z buforem 32 768 trwało ok. 67 min i zostało przerwane
  limitem.
  - Braki dotyczą 366 wierszy (0,05%), w 4.–6. decylu okresu kalibracji.
  - Akcje bez wyniku: TO_LONG 194, CLOSE 111, KEEP 54, TO_SHORT 16.
  - Nie mają wartości (nigdy nie wpisano 0). Partycja f16 nie powstała, a L2 / pi0 dla f16 nie trenowano.
- Referencje X (3) zajęły łącznie 21 s. Planowane / ukończone / niedokończone zapytania nauczyciela:
  3 747 163 / 3 746 788 / 375. Etap C: 0 stanów, 0 zapytań.

**Status i to, co pozostaje niepoliczone.** A = COMPLETE (145/145). B = PARTIAL_BUDGET_LIMIT: f0.5_h0 i f4_h120
kompletne; dla f16_h0 brakuje 375 wycen akcji, a więc tabeli targetów i obu modeli. Checkpointy pierwszego
przebiegu są zachowane (`B/teacher/_ckpt/f16_h0`). C = SKIPPED_B_PARTIAL. Ponowne uruchomienie B nie otwiera limitu.

**Ważna obserwacja o MTM.** Dla f0.5_h0 i f4_h120 targety `mtm_v2` na kalibracji są **bitowo równe** starym
targetom `close_v1`: wszystkie 715 032 wiersze i wszystkie statusy legalności. Referencje mają tę samą wartość
(log 14,4277 / 36,2521) i kończą się płasko, a optymalne kontynuacje przy tych budżetach też zamykają pozycje
przed końcem. Nowy L2 wytrenowany na tych targetach daje więc dokładnie wynik modelu legacy z A. Porównanie
pi0 − L2 mierzy tu zmianę celu i architektury, nie zmianę nauczyciela. Referencje X okresu oceny również kończą
się płasko. W etapie A zmiana MTM przesuwa PnL o −7…+6 USDC (mediana +4,7). Główne źródło to brak fikcyjnej
opłaty wyjścia (łącznie 548 USDC na 116 wariantach z pozycją otwartą na T). Tylko 4 warianty podjęły inną decyzję
(zawsze w ostatnich minutach).
