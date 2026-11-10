# Studenci v2 — wycena MTM otwartych pozycji i ograniczony pilot uczenia (2026-11-10)

Run `107aab04d0db` (`data/results/students/v2/107aab04d0db/`, poza gitem). Config [`configs/simple_students_v2_pilot.json`](../configs/simple_students_v2_pilot.json), kontrakt [`docs/simple_students_v2_contract.md`](../docs/simple_students_v2_contract.md). Semantyka końca: **`mtm_v2`** — brak zamknięcia z powodu końca okresu; otwarta pozycja wyceniona na close[L]. Okres oceny 2026-08-01 … 2026-11-03 (94 dni) był już oglądany (v1, zgoda użytkownika) — wynik nie jest niezależnym testem.

## 1. PnL na okresie oceny — pilot (3 Oracle'e, BASE+, MTM)

| wariant | PnL netto USDC | PnL % | kapitał końcowy | MDD | opłaty | funding | otwarcia | rzecz. zamknięcia | pozycja otwarta na T |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| f0.5_h0 legacy LGBM-15 (A, stary trening) | +5,299 | +52.99% | 15,299 | -8.8% | 17 | -5 | 2 | 1 | SHORT -0.15814 BTC, niezreal. +1,509 |
| f0.5_h0 L2 na targetach MTM | +5,299 | +52.99% | 15,299 | -8.8% | 17 | -5 | 2 | 1 | SHORT -0.15814 BTC, niezreal. +1,509 |
| f0.5_h0 pi0 (wybór akcji, teacher-only) | -936 | -9.36% | 9,064 | -27.1% | 4 | +226 | 1 | 0 | SHORT -0.14520 BTC, niezreal. -1,157 |
| f0.5_h0 referencja X MTM (hindsight) | +78,891 | +788.91% | 88,891 | -2.6% | 1,648 | -105 | 47 | 47 | — |
| f4_h120 legacy LGBM-15 (A, stary trening) | +2,014 | +20.14% | 12,014 | -13.8% | 4 | -279 | 1 | 0 | LONG 0.16005 BTC, niezreal. +2,297 |
| f4_h120 L2 na targetach MTM | +2,014 | +20.14% | 12,014 | -13.8% | 4 | -279 | 1 | 0 | LONG 0.16005 BTC, niezreal. +2,297 |
| f4_h120 pi0 (wybór akcji, teacher-only) | +1,800 | +18.00% | 11,800 | -13.8% | 4 | -268 | 1 | 0 | LONG 0.15712 BTC, niezreal. +2,073 |
| f4_h120 referencja X MTM (hindsight) | +2,399,469 | +23994.69% | 2,409,469 | -1.5% | 147,338 | +300 | 376 | 376 | — |
| f16_h0 legacy LGBM-15 (A, stary trening) | +2,003 | +20.03% | 12,003 | -13.8% | 4 | -279 | 1 | 0 | LONG 0.15991 BTC, niezreal. +2,287 |
| f16_h0 L2 na targetach MTM | TEACHER_INCOMPLETE | | | | | | | | |
| f16_h0 pi0 (wybór akcji, teacher-only) | TEACHER_INCOMPLETE | | | | | | | | |
| f16_h0 referencja X MTM (hindsight) | +393,977,021 | +3939770.21% | 393,987,021 | -0.4% | 51,499,705 | -13,244 | 1504 | 1504 | — |
| kontrola FLAT | +0 | +0.00% | 10,000 | 0.0% | 0 | +0 | 0 | 0 | — |
| kontrola HOLD_LONG | +1,934 | +19.34% | 11,934 | -13.8% | 4 | -278 | 1 | 0 | LONG 0.15899 BTC, niezreal. +2,216 |
| kontrola HOLD_SHORT | -1,943 | -19.43% | 8,057 | -38.2% | 4 | +278 | 1 | 0 | SHORT -0.15899 BTC, niezreal. -2,216 |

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

## 2. Pary pi0 − L2 i reguła C

- Status B: **PARTIAL_BUDGET_LIMIT**; nauczyciel: PARTIAL_BUDGET_LIMIT.
- Różnice PnL(pi0) − PnL(L2) [USDC]: [-6235.01, -214.11]; mediana None.
- Decyzja C (reguła zamrożona przed wynikami): **SKIPPED_B_PARTIAL**; status C: **SKIPPED_B_PARTIAL**.

## 3. Wyniki miesięczne (jedno ciągłe konto na wariant, MTM)

| wariant | 2026-08 | 2026-09 | 2026-10 | 2026-11 |
|---|---:|---:|---:|---:|
| f0.5_h0 l2_mtm | +2,488 | +1,630 | +1,057 | +123 |
| f0.5_h0 pi0 | -1,374 | -646 | +971 | +113 |
| f4_h120 l2_mtm | +2,496 | +712 | -1,070 | -124 |
| f4_h120 pi0 | +2,273 | +699 | -1,051 | -122 |

## 4. Koszt nauczyciela B (limit 2 h / 32 GB, zegar kumulowany)

- Czas ścienny: 7201 s z 7200.0 s; szczyt RAM drzewa procesów 9.5 GB; status PARTIAL_BUDGET_LIMIT; powód wall_clock.

| Oracle | K_cal | h_min | ref. kalibracji [s] | X eval [s] | zapytania | statusy | wiersze kompletne | czas targetów [s] | szczyt RAM workera |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| f0.5_h0 | 248 | 0 | 13 | 1 | 1403058 | {'OK': 1403058} | 715031/715032 | 314 | 7.4 GB |
| f4_h120 | 1986 | 120 | 107 | 4 | 939727 | {'OK': 939727} | 715031/715032 | 702 | 9.3 GB |
| f16_h0 | | | 430 | 16 | 1404378 | **PARTIAL_BUDGET_LIMIT** (checkpointy: 15 porcji); pierwszy przebieg {'OK': 1404003, 'live_positions_capacity': 375}; ponowienie 375 zapytań przerwane limitem; dotknięte wiersze 366 (0.051%), decyle okresu [0, 0, 0, 288, 74, 13, 0, 0, 0, 0], akcje {'KEEP': 54, 'CLOSE': 111, 'TO_LONG': 194, 'TO_SHORT': 16} | — | | |

## 5. Diagnostyka B (nie zastępuje PnL)

| wariant | wiersze treningu | loss/agreement (in-sample) | decyzje w ocenie | kontrola predykcji |
|---|---:|---|---|---|
| f0.5_h0 l2_mtm | 659493 | L2 loss 3.396e-05 | {'KEEP': 135357, 'CLOSE': 0, 'TO_LONG': 1, 'TO_SHORT': 1} | OK |
| f0.5_h0 pi0 | 659493 | zgodność argmax z nauczycielem 1.000, śr. żal 7.23e-07, wybory {'keep': 659487, 'close': 0, 'to_long': 0, 'to_short': 6} | {'KEEP': 135358, 'CLOSE': 0, 'TO_LONG': 0, 'TO_SHORT': 1} | OK |
| f4_h120 l2_mtm | 443778 | L2 loss 3.529e-05 | {'KEEP': 135358, 'CLOSE': 0, 'TO_LONG': 1, 'TO_SHORT': 0} | OK |
| f4_h120 pi0 | 443778 | zgodność argmax z nauczycielem 0.994, śr. żal 8.77e-06, wybory {'keep': 443036, 'close': 0, 'to_long': 283, 'to_short': 459} | {'KEEP': 135358, 'CLOSE': 0, 'TO_LONG': 1, 'TO_SHORT': 0} | OK |

## 6. Etap A — 144 zapisane modele v1 ponownie wycenione MTM (`legacy_model_revalued_mtm`)

Status A: **COMPLETE** (145/145 kompletnych). Modele uczone na starych targetach (close_v1), bez refitu; ocena z nową legalnością i wyceną. Pełna tabela: [`reports/tables/simple_students_v2_stage_a.csv`](tables/simple_students_v2_stage_a.csv).

- Wariantów z modelem: 144; zmiana PnL MTM − v1: mediana +4.67 USDC, min -7.09, max +6.47; pozycja otwarta na T w 116 wariantach; suma zaoszczędzonych fikcyjnych opłat 548 USDC; decyzje różne od v1 w 4 wariantach (zawsze tylko przy końcu okresu).
- Pokonuje HOLD_LONG MTM (+1,934 USDC): 14 / 144.

| wariant | PnL MTM | PnL v1 | Δ | otwarcia | rzecz. zamknięcia | otwarta na T | niezreal. | zaoszcz. opłata |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| f0.25_h0__BASE__lgbm15 | -1,825 | -1,831 | +5.4 | 1 | 0 | tak | -2,092 | 5.4 |
| f0.25_h0__BASE__lgbm7 | +248 | +243 | +4.5 | 1 | 0 | tak | +60 | 4.5 |
| f0.25_h0__BASE__ridge | +1,717 | +1,712 | +5.2 | 23 | 22 | tak | +108 | 5.2 |
| f0.25_h0__BASEPLUS__lgbm15 | -1,836 | -1,842 | +5.4 | 1 | 0 | tak | -2,101 | 5.4 |
| f0.25_h0__BASEPLUS__lgbm7 | -1,782 | -1,787 | +5.4 | 1 | 0 | tak | -2,048 | 5.4 |
| f0.25_h0__BASEPLUS__ridge | -1,482 | -1,487 | +5.3 | 1 | 0 | tak | -1,714 | 5.3 |
| f0.5_h0__BASE__lgbm15 | +415 | +411 | +4.4 | 1 | 0 | tak | +246 | 4.4 |
| f0.5_h0__BASE__lgbm7 | +364 | +359 | +4.4 | 1 | 0 | tak | +194 | 4.4 |
| f0.5_h0__BASE__ridge | +1,042 | +1,037 | +4.8 | 47 | 46 | tak | +155 | 4.8 |
| f0.5_h0__BASEPLUS__lgbm15 | +5,299 | +5,293 | +5.5 | 2 | 1 | tak | +1,509 | 5.5 |
| f0.5_h0__BASEPLUS__lgbm7 | -1,784 | -1,789 | +5.4 | 1 | 0 | tak | -2,047 | 5.4 |
| f0.5_h0__BASEPLUS__ridge | -1,319 | -1,323 | +3.8 | 47 | 46 | tak | +132 | 3.8 |
| f0_h0__BASE__none | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f13.4_h30__BASE__lgbm15 | -1,845 | -1,850 | +5.4 | 1 | 0 | tak | -2,112 | 5.4 |
| f13.4_h30__BASE__lgbm7 | -1,870 | -1,876 | +5.4 | 1 | 0 | tak | -2,111 | 5.4 |
| f13.4_h30__BASE__ridge | +624 | +619 | +4.2 | 1 | 0 | tak | +583 | 4.2 |
| f13.4_h30__BASEPLUS__lgbm15 | +1,795 | +1,790 | +5.4 | 1 | 0 | tak | +2,068 | 5.4 |
| f13.4_h30__BASEPLUS__lgbm7 | -1,081 | -1,086 | +5.1 | 1 | 0 | tak | -1,305 | 5.1 |
| f13.4_h30__BASEPLUS__ridge | -1,593 | -1,599 | +5.3 | 1 | 0 | tak | -1,829 | 5.3 |
| f16_h0__BASE__lgbm15 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f16_h0__BASE__lgbm7 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f16_h0__BASE__ridge | -7,451 | -7,452 | +1.1 | 1504 | 1503 | tak | -0 | 1.1 |
| f16_h0__BASEPLUS__lgbm15 | +2,003 | +1,998 | +5.5 | 1 | 0 | tak | +2,287 | 5.5 |
| f16_h0__BASEPLUS__lgbm7 | +1,554 | +1,549 | +5.3 | 1 | 0 | tak | +1,816 | 5.3 |
| f16_h0__BASEPLUS__ridge | -3,245 | -3,245 | +0.0 | 372 | 372 | nie | +0 | 0.0 |
| f1_h0__BASE__lgbm15 | +474 | +470 | +4.4 | 1 | 0 | tak | +301 | 4.4 |
| f1_h0__BASE__lgbm7 | +311 | +307 | +4.4 | 1 | 0 | tak | +133 | 4.4 |
| f1_h0__BASE__ridge | +50 | +46 | +4.5 | 94 | 93 | tak | +26 | 4.5 |
| f1_h0__BASEPLUS__lgbm15 | -1,768 | -1,774 | +5.4 | 1 | 0 | tak | -2,032 | 5.4 |
| f1_h0__BASEPLUS__lgbm7 | -1,582 | -1,588 | +5.3 | 1 | 0 | tak | -1,839 | 5.3 |
| f1_h0__BASEPLUS__ridge | +110 | +106 | +4.5 | 94 | 93 | tak | +12 | 4.5 |
| f1_h30__BASE__lgbm15 | -61 | -65 | +4.6 | 1 | 0 | tak | +137 | 4.6 |
| f1_h30__BASE__lgbm7 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f1_h30__BASE__ridge | -21 | -26 | +4.5 | 94 | 93 | tak | -13 | 4.5 |
| f1_h30__BASEPLUS__lgbm15 | -1,529 | -1,534 | +5.3 | 1 | 0 | tak | -1,783 | 5.3 |
| f1_h30__BASEPLUS__lgbm7 | -1,512 | -1,517 | +5.3 | 1 | 0 | tak | -1,766 | 5.3 |
| f1_h30__BASEPLUS__ridge | -373 | -377 | +4.3 | 94 | 93 | tak | -1 | 4.3 |
| f2.37_h30__BASE__lgbm15 | -1,925 | -1,931 | +5.5 | 1 | 0 | tak | -2,170 | 5.5 |
| f2.37_h30__BASE__lgbm7 | +294 | +289 | +4.4 | 1 | 0 | tak | +129 | 4.4 |
| f2.37_h30__BASE__ridge | -921 | -925 | +4.1 | 222 | 221 | tak | +9 | 4.1 |
| f2.37_h30__BASEPLUS__lgbm15 | -649 | -654 | +4.9 | 1 | 0 | tak | -862 | 4.9 |
| f2.37_h30__BASEPLUS__lgbm7 | -362 | -366 | +4.8 | 1 | 0 | tak | -568 | 4.8 |
| f2.37_h30__BASEPLUS__ridge | -974 | -978 | +4.0 | 222 | 221 | tak | +22 | 4.0 |
| f2_h0__BASE__lgbm15 | +1,080 | +1,076 | +4.1 | 1 | 0 | tak | +984 | 4.1 |
| f2_h0__BASE__lgbm7 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f2_h0__BASE__ridge | -604 | -608 | +4.2 | 188 | 187 | tak | +10 | 4.2 |
| f2_h0__BASEPLUS__lgbm15 | -1,333 | -1,338 | +5.2 | 1 | 0 | tak | -1,563 | 5.2 |
| f2_h0__BASEPLUS__lgbm7 | -1,516 | -1,522 | +5.3 | 1 | 0 | tak | -1,768 | 5.3 |
| f2_h0__BASEPLUS__ridge | -1,763 | -1,767 | +3.7 | 188 | 187 | tak | -1 | 3.7 |
| f32_h0__BASE__lgbm15 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f32_h0__BASE__lgbm7 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f32_h0__BASE__ridge | -234 | -238 | +3.9 | 3 | 2 | tak | +494 | 3.9 |
| f32_h0__BASEPLUS__lgbm15 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f32_h0__BASEPLUS__lgbm7 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f32_h0__BASEPLUS__ridge | -731 | -735 | +4.1 | 7 | 6 | tak | +39 | 4.1 |
| f4_h0__BASE__lgbm15 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f4_h0__BASE__lgbm7 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f4_h0__BASE__ridge | -2,358 | -2,362 | +3.4 | 376 | 375 | tak | +3 | 3.4 |
| f4_h0__BASEPLUS__lgbm15 | +189 | +185 | +4.5 | 1 | 0 | tak | +57 | 4.5 |
| f4_h0__BASEPLUS__lgbm7 | +1,054 | +1,050 | +4.1 | 1 | 0 | tak | +989 | 4.1 |
| f4_h0__BASEPLUS__ridge | -2,162 | -2,166 | +3.5 | 376 | 375 | tak | +2 | 3.5 |
| f4_h120__BASE__lgbm15 | +1,575 | +1,569 | +5.3 | 1 | 0 | tak | +1,839 | 5.3 |
| f4_h120__BASE__lgbm7 | +1,535 | +1,529 | +5.3 | 1 | 0 | tak | +1,796 | 5.3 |
| f4_h120__BASE__ridge | +364 | +371 | -7.1 | 38 | 37 | tak | -2 | 0.0 |
| f4_h120__BASEPLUS__lgbm15 | +2,014 | +2,008 | +5.5 | 1 | 0 | tak | +2,297 | 5.5 |
| f4_h120__BASEPLUS__lgbm7 | -1,917 | -1,923 | +5.5 | 1 | 0 | tak | -2,190 | 5.5 |
| f4_h120__BASEPLUS__ridge | -2,544 | -2,544 | +0.0 | 1 | 1 | nie | +0 | 0.0 |
| f5.64_h30__BASE__lgbm15 | +262 | +258 | +4.5 | 1 | 0 | tak | +74 | 4.5 |
| f5.64_h30__BASE__lgbm7 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f5.64_h30__BASE__ridge | -3,045 | -3,039 | -5.1 | 491 | 490 | tak | -2 | 0.0 |
| f5.64_h30__BASEPLUS__lgbm15 | -351 | -356 | +4.7 | 1 | 0 | tak | -557 | 4.7 |
| f5.64_h30__BASEPLUS__lgbm7 | -1,861 | -1,867 | +5.4 | 1 | 0 | tak | -2,111 | 5.4 |
| f5.64_h30__BASEPLUS__ridge | -1,566 | -1,564 | -1.9 | 283 | 282 | tak | +2 | 0.0 |
| f6.01_h120__BASE__lgbm15 | +1,888 | +1,882 | +5.5 | 1 | 0 | tak | +2,165 | 5.5 |
| f6.01_h120__BASE__lgbm7 | -1,650 | -1,655 | +5.4 | 1 | 0 | tak | -1,907 | 5.4 |
| f6.01_h120__BASE__ridge | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f6.01_h120__BASEPLUS__lgbm15 | -1,906 | -1,911 | +5.5 | 1 | 0 | tak | -2,179 | 5.5 |
| f6.01_h120__BASEPLUS__lgbm7 | -1,621 | -1,626 | +5.3 | 1 | 0 | tak | -1,877 | 5.3 |
| f6.01_h120__BASEPLUS__ridge | -1,929 | -1,934 | +5.5 | 1 | 0 | tak | -2,202 | 5.5 |
| f64_h0__BASE__lgbm15 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f64_h0__BASE__lgbm7 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f64_h0__BASE__ridge | +192 | +188 | +4.1 | 8 | 7 | tak | +535 | 4.1 |
| f64_h0__BASEPLUS__lgbm15 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f64_h0__BASEPLUS__lgbm7 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f64_h0__BASEPLUS__ridge | -2,391 | -2,395 | +3.4 | 13 | 12 | tak | -605 | 3.4 |
| f8_h0__BASE__lgbm15 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f8_h0__BASE__lgbm7 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f8_h0__BASE__ridge | -4,458 | -4,461 | +2.5 | 752 | 751 | tak | +1 | 2.5 |
| f8_h0__BASEPLUS__lgbm15 | +1,085 | +1,080 | +5.1 | 1 | 0 | tak | +1,318 | 5.1 |
| f8_h0__BASEPLUS__lgbm7 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f8_h0__BASEPLUS__ridge | -4,393 | -4,396 | +2.5 | 752 | 751 | tak | -0 | 2.5 |
| f97.4_h0__BASE__lgbm15 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f97.4_h0__BASE__lgbm7 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f97.4_h0__BASE__ridge | -3,181 | -3,184 | +3.1 | 13 | 12 | tak | -542 | 3.1 |
| f97.4_h0__BASEPLUS__lgbm15 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f97.4_h0__BASEPLUS__lgbm7 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| f97.4_h0__BASEPLUS__ridge | -498 | -498 | +0.0 | 27 | 27 | nie | +0 | 0.0 |
| funl_h0__BASE__lgbm15 | -275 | -279 | +4.4 | 1 | 0 | tak | -259 | 4.4 |
| funl_h0__BASE__lgbm7 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| funl_h0__BASE__ridge | -941 | -945 | +4.0 | 44 | 43 | tak | +125 | 4.0 |
| funl_h0__BASEPLUS__lgbm15 | +67 | +62 | +4.6 | 1 | 0 | tak | +204 | 4.6 |
| funl_h0__BASEPLUS__lgbm7 | +0 | +0 | +0.0 | 0 | 0 | nie | +0 | 0.0 |
| funl_h0__BASEPLUS__ridge | -1,511 | -1,515 | +3.8 | 81 | 80 | tak | -3 | 3.8 |
| funl_h120__BASE__lgbm15 | +2,020 | +2,014 | +5.5 | 1 | 0 | tak | +2,303 | 5.5 |
| funl_h120__BASE__lgbm7 | +1,924 | +1,918 | +5.5 | 1 | 0 | tak | +2,206 | 5.5 |
| funl_h120__BASE__ridge | +2,258 | +2,253 | +5.4 | 2 | 1 | tak | +169 | 5.4 |
| funl_h120__BASEPLUS__lgbm15 | +3,464 | +3,459 | +5.5 | 3 | 2 | tak | +590 | 5.5 |
| funl_h120__BASEPLUS__lgbm7 | +1,927 | +1,921 | +5.5 | 1 | 0 | tak | +2,209 | 5.5 |
| funl_h120__BASEPLUS__ridge | -1,472 | -1,476 | +3.8 | 100 | 99 | tak | -104 | 3.8 |
| funl_h12__BASE__lgbm15 | -1,936 | -1,942 | +5.5 | 1 | 0 | tak | -2,210 | 5.5 |
| funl_h12__BASE__lgbm7 | -1,936 | -1,942 | +5.5 | 1 | 0 | tak | -2,210 | 5.5 |
| funl_h12__BASE__ridge | +3,334 | +3,329 | +5.8 | 4 | 3 | tak | +184 | 5.8 |
| funl_h12__BASEPLUS__lgbm15 | -1,943 | -1,948 | +5.5 | 1 | 0 | tak | -2,216 | 5.5 |
| funl_h12__BASEPLUS__lgbm7 | -1,943 | -1,948 | +5.5 | 1 | 0 | tak | -2,216 | 5.5 |
| funl_h12__BASEPLUS__ridge | +181 | +176 | +4.6 | 121 | 120 | tak | -164 | 4.6 |
| funl_h240__BASE__lgbm15 | +3,977 | +3,972 | +5.6 | 2 | 1 | tak | +754 | 5.6 |
| funl_h240__BASE__lgbm7 | -1,904 | -1,909 | +5.5 | 1 | 0 | tak | -2,176 | 5.5 |
| funl_h240__BASE__ridge | +1,920 | +1,914 | +5.5 | 1 | 0 | tak | +2,202 | 5.5 |
| funl_h240__BASEPLUS__lgbm15 | +3,492 | +3,486 | +5.4 | 3 | 2 | tak | +745 | 5.4 |
| funl_h240__BASEPLUS__lgbm7 | +1,172 | +1,167 | +5.1 | 2 | 1 | tak | +1,753 | 5.1 |
| funl_h240__BASEPLUS__ridge | -1,304 | -1,308 | +3.5 | 19 | 18 | tak | +455 | 3.5 |
| funl_h30__BASE__lgbm15 | +1,925 | +1,919 | +5.5 | 1 | 0 | tak | +2,207 | 5.5 |
| funl_h30__BASE__lgbm7 | +1,925 | +1,919 | +5.5 | 1 | 0 | tak | +2,207 | 5.5 |
| funl_h30__BASE__ridge | +2,730 | +2,725 | +5.6 | 4 | 3 | tak | +175 | 5.6 |
| funl_h30__BASEPLUS__lgbm15 | -1,929 | -1,934 | +5.5 | 1 | 0 | tak | -2,202 | 5.5 |
| funl_h30__BASEPLUS__lgbm7 | -1,936 | -1,942 | +5.5 | 1 | 0 | tak | -2,210 | 5.5 |
| funl_h30__BASEPLUS__ridge | -3,302 | -3,305 | +2.7 | 287 | 286 | tak | +3 | 3.0 |
| funl_h480__BASE__lgbm15 | -1,914 | -1,920 | +5.5 | 1 | 0 | tak | -2,187 | 5.5 |
| funl_h480__BASE__lgbm7 | -1,910 | -1,916 | +5.5 | 1 | 0 | tak | -2,182 | 5.5 |
| funl_h480__BASE__ridge | +1,922 | +1,917 | +5.5 | 1 | 0 | tak | +2,176 | 5.5 |
| funl_h480__BASEPLUS__lgbm15 | -1,936 | -1,942 | +5.5 | 1 | 0 | tak | -2,210 | 5.5 |
| funl_h480__BASEPLUS__lgbm7 | -1,407 | -1,410 | +3.1 | 3 | 2 | tak | +775 | 3.1 |
| funl_h480__BASEPLUS__ridge | +1,843 | +1,838 | +5.2 | 14 | 13 | tak | +148 | 5.2 |
| funl_h5__BASE__lgbm15 | -1,936 | -1,942 | +5.5 | 1 | 0 | tak | -2,210 | 5.5 |
| funl_h5__BASE__lgbm7 | -1,936 | -1,942 | +5.5 | 1 | 0 | tak | -2,210 | 5.5 |
| funl_h5__BASE__ridge | +537 | +533 | +4.8 | 5 | 4 | tak | -470 | 4.8 |
| funl_h5__BASEPLUS__lgbm15 | -1,936 | -1,942 | +5.5 | 1 | 0 | tak | -2,210 | 5.5 |
| funl_h5__BASEPLUS__lgbm7 | -1,943 | -1,948 | +5.5 | 1 | 0 | tak | -2,216 | 5.5 |
| funl_h5__BASEPLUS__ridge | +4,369 | +4,363 | +6.5 | 27 | 26 | tak | -5 | 6.5 |
| funl_h60__BASE__lgbm15 | +3,848 | +3,843 | +5.3 | 3 | 2 | tak | +961 | 5.3 |
| funl_h60__BASE__lgbm7 | +1,893 | +1,888 | +5.5 | 1 | 0 | tak | +2,175 | 5.5 |
| funl_h60__BASE__ridge | +2,258 | +2,253 | +5.4 | 2 | 1 | tak | +169 | 5.4 |
| funl_h60__BASEPLUS__lgbm15 | +1,962 | +1,956 | +5.4 | 2 | 1 | tak | -1,032 | 5.4 |
| funl_h60__BASEPLUS__lgbm7 | +1,919 | +1,914 | +5.5 | 1 | 0 | tak | +2,201 | 5.5 |
| funl_h60__BASEPLUS__ridge | -3,196 | -3,199 | +3.1 | 33 | 32 | tak | -97 | 3.1 |

## 7. Kontrole i zakres

- Kontrole FLAT / HOLD_LONG / HOLD_SHORT w tej samej księgowości MTM (wejście na pierwszym wykonalnym open, bez wyjścia). Stare X całej rodziny i stare kolana Pareto pozostają historyczne; nowe X MTM tylko dla trzech Oracle'i pilota, bez łączenia ze starym frontem. Trzy Oracle'e nie są frontem Pareto rodziny.
- Cechy kampanii `d511f4fafd7e` świadomie zamrożone mimo zmiany nauczyciela (pilot na zastanych cechach).
