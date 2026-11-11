# Pilot: pięć sposobów uczenia na wyniku Oracle'a — imitacja (2026-11-11)

Run `b686c9f350af` (`data/results/students/target_pilot/b686c9f350af/`), commit planu `1e96e0bd420fb03985e3be863927ac858098cc78`, kontrakt [docs/student_target_pilot_contract.md](../docs/student_target_pilot_contract.md), config `configs/student_target_pilot_20261111.json`. Ocena na okresie 2026-08-01 … 2026-11-03, który był już oglądany — to porównanie na oglądanym okresie, nie niezależny test. Semantyka `mtm_v2` (bez zamknięcia na końcu). Główne kryterium: imitacja (J = 0,5·L_position + 0,5·(1 − F1_TOL5), mniejsze lepsze); PnL tylko raportowany.

## 1. Czy któryś sposób poprawił naśladowanie Oracle'a?

Zamrożona reguła: SIGNAL = spadek J ≥ 0,02 względem L2_SAVED i żaden składnik (L_position, F1_TOL5) nie gorszy; M4 dodatkowo względem M4_CONTROL, M5 względem M5_CONTROL. SMALL_IMPROVEMENT = mniejszy spadek bez pogorszenia składnika; TRADE_OFF = J lepsze kosztem składnika; WORSE_J_TRADE_OFF = J gorsze, jeden składnik lepszy; WORSE = J i oba składniki nie lepsze.

| Oracle | metoda | status | ΔJ vs L2 | werdykt vs L2 | vs własna kontrola |
|---|---|---|---:|---|---|
| f0.5_h0 | M1_POSITION | COMPLETE | 0.2368 | WORSE | – |
| f0.5_h0 | M2_ACTION_RANK | COMPLETE | 0.0440 | WORSE_J_TRADE_OFF | – |
| f0.5_h0 | M3_NEXT_EVENT | COMPLETE | 0.1387 | WORSE_J_TRADE_OFF | – |
| f0.5_h0 | M4_DELAY_AUX | COMPLETE | 0.1822 | WORSE | WORSE (vs M4_CONTROL) |
| f0.5_h0 | M4_CONTROL | COMPLETE | 0.1541 | WORSE | – |
| f0.5_h0 | M5_ROLLOUT | COMPLETE | 0.2710 | WORSE | WORSE (vs M5_CONTROL) |
| f0.5_h0 | M5_CONTROL | COMPLETE | 0.2522 | WORSE | – |
| f4_h120 | M1_POSITION | COMPLETE | 0.0061 | WORSE_J_TRADE_OFF | – |
| f4_h120 | M2_ACTION_RANK | COMPLETE | 0.0104 | WORSE_J_TRADE_OFF | – |
| f4_h120 | M3_NEXT_EVENT | COMPLETE | 0.0058 | WORSE_J_TRADE_OFF | – |

<!-- manual:start -->
**Odpowiedź: nie.** W tym małym pilocie żaden z pięciu sposobów nie poprawił naśladowania Oracle'a według zamrożonej
reguły — ani na f0.5_h0, ani na f4_h120. Wszystkie nowe warianty mają J **gorsze** od zapisanego L2
(f0.5_h0: +0,044 … +0,271; f4_h120: +0,006 … +0,010). Wszystkie warianty technicznie `COMPLETE` (zero INVALID, zero
zatrzymań budżetu); M4 i M5 to sygnał tylko dla f0.5_h0.

Co się stało (diagnostyka z zapisanych przebiegów, nie nowa metryka):

- **L2_SAVED nie imituje zmian** — 2 / 1 otwarcie na 94 dni wobec 49 / 436 zmian Oracle'a, F1 zdarzeń = 0. Jego J
  (0,683 / 0,817) pochodzi wyłącznie z błędu pozycji (trzyma jedną stronę, która akurat zgadza się z dużą częścią minut
  referencji). Na f4_h120 jest ledwie lepszy od stałych kontroli (0,833).
- **Polityki pozycji tylko na cechach rynku (M1, M4, M5) wyczerpują budżet K_eval w pierwszych dniach**: na f0.5_h0 47 / 47
  otwarć zużyte po 0,1 dnia (M4), 1,0 (M5_CONTROL), 2,5 (M1), 2,7 (M5_ROLLOUT); na f4_h120 M1 zużywa 376 / 376 do dnia 39,6.
  Potem CLOSE jest nadal legalne, a otwarcie już nie — Student kończy na FLAT (81–100% minut po wyczerpaniu), stąd
  dokładność minut 2–13% i J bliskie lub gorsze od CONTROL_FLAT. To wynik zamrożonego projektu (stan konta, w tym budżet,
  celowo nie trafia do predyktora pozycji — §6 instrukcji), nie błąd wykonania: wykonawca odtwarza referencję dokładnie,
  a odmowy (`refused_illegal`) to właśnie żądania otwarcia po wyczerpaniu K.
- **M2 (ranking akcji, z kontekstem budżetu L2)** jako jedyny na f0.5_h0 nie wyczerpał budżetu (35 / 47) i trafia 3 / 49 zmian
  w TOL5 (F1 0,071 vs 0) — ale błąd pozycji rośnie 0,365 → 0,525, więc J gorsze o 0,044: **kompromis, nie naprawa**.
  Na f4_h120 M2 i M3 odtwarzają 17 i 15 z 436 zmian (F1 0,039 / 0,037; EXACT 0,009 / 0,015) przy podobnej liczbie
  własnych zmian (438 / 376) — więcej trafionych zmian niż L2 (0), lecz przy znacznie większym błędzie pozycji; J gorsze
  o 0,010 / 0,006.
- **M3 (następne zdarzenie)**: rozkłada budżet lepiej (wyczerpanie dnia 62,6 / 78,0, bez osiadania na FLAT), ale prawie
  każda jego zmiana jest w złym momencie (1 / 48 i 15 / 376 trafionych w TOL5).
- **M4 vs M4_CONTROL** (ta sama sieć): etykiety kompletne (512 / 512 stanów, 1536 / 1536 wartości dokładnych), lecz
  pomocniczy koszt zwlekania pogorszył J (0,865 vs 0,837) — brak sygnału mechanizmu.
- **M5 vs M5_CONTROL**: optymalizacja trajektorii poprawiła treningowe J (0,8545 → 0,8312, −0,023, 12 / 12 generacji,
  397 przebiegów), ale na okresie oceny J pogorszyło się (0,935 → 0,954): poprawa treningowa nie przeniosła się.

Wniosek: w tym pilocie nie ma sygnału naprawy problemu imitacji. Zmiana samej reprezentacji targetu nie wystarcza; dla
polityk pozycji dominującym problemem okazał się brak świadomości globalnego budżetu otwarć w predyktorze. To obserwacja
do decyzji użytkownika, nie wdrożona zmiana. PnL (tylko raportowany): najwyższy nadal L2_SAVED (+5298,94 / +2013,73 USDC);
wśród nowych M2 f0.5_h0 +1140 USDC, reszta ujemna lub bliska zera.

Czas poza zegarem produkcyjnym (raportowany osobno): kodowanie i testy ok. 02:10–02:28 UTC (≈ 18 min, po wcześniejszym
czytaniu kontraktów i kodu), 23 testy `tests/test_student_target_pilot.py` zaliczone (≈ 100 s łącznie), jeden techniczny
smoke 66 s (scratch, stride 50, 2 iteracje, 6 zapytań — wszystkie przerwane timeoutem partii, bo smoke celowo miał tylko
4 warstwy granic; sprawdził też zabicia przez watchdog na limicie etapu). Produkcja: 214 s z 2700 s, szczyt RAM 15,6 GB.
<!-- manual:end -->

## 2. Tabela główna (okres oceny, własny replay Studenta)

| Oracle | metoda | status | J | błąd pozycji | F1 EXACT | P TOL5 | R TOL5 | F1 TOL5 | zmiany S/O | PnL USDC | czas s |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f0.5_h0 | L2_SAVED | COMPLETE | 0.6825 | 0.3651 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2/49 | 5298.94 | 2.1 |
| f0.5_h0 | M1_POSITION | COMPLETE | 0.9194 | 0.8387 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 63/49 | -537.52 | 15.8 |
| f0.5_h0 | M2_ACTION_RANK | COMPLETE | 0.7266 | 0.5246 | 0.0000 | 0.0857 | 0.0612 | 0.0714 | 35/49 | 1140.26 | 42.7 |
| f0.5_h0 | M3_NEXT_EVENT | COMPLETE | 0.8213 | 0.6632 | 0.0000 | 0.0208 | 0.0204 | 0.0206 | 48/49 | -1153.32 | 10.9 |
| f0.5_h0 | M4_CONTROL | COMPLETE | 0.8366 | 0.6733 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 67/49 | -415.87 | 2.8 |
| f0.5_h0 | M4_DELAY_AUX | COMPLETE | 0.8647 | 0.7295 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 48/49 | -431.69 | 2.9 |
| f0.5_h0 | M5_CONTROL | COMPLETE | 0.9347 | 0.8694 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 53/49 | 407.01 | 0.1 |
| f0.5_h0 | M5_ROLLOUT | COMPLETE | 0.9536 | 0.9072 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 48/49 | -1404.90 | 0.1 |
| f0.5_h0 | CONTROL_FLAT | COMPLETE | 0.8333 | 0.6667 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0/49 | 0.00 | 0.0 |
| f0.5_h0 | CONTROL_HOLD_LONG | COMPLETE | 0.8333 | 0.6666 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1/49 | 1933.57 | 0.0 |
| f0.5_h0 | CONTROL_HOLD_SHORT | COMPLETE | 0.8333 | 0.6666 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1/49 | -1942.57 | 0.0 |
| f4_h120 | L2_SAVED | COMPLETE | 0.8171 | 0.6342 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1/436 | 2013.73 | 3.3 |
| f4_h120 | M1_POSITION | COMPLETE | 0.8232 | 0.6513 | 0.0000 | 0.0052 | 0.0046 | 0.0049 | 388/436 | -2732.05 | 19.4 |
| f4_h120 | M2_ACTION_RANK | COMPLETE | 0.8275 | 0.6939 | 0.0092 | 0.0388 | 0.0390 | 0.0389 | 438/436 | -2936.75 | 31.4 |
| f4_h120 | M3_NEXT_EVENT | COMPLETE | 0.8229 | 0.6828 | 0.0148 | 0.0399 | 0.0344 | 0.0369 | 376/436 | -2482.03 | 14.4 |
| f4_h120 | CONTROL_FLAT | COMPLETE | 0.8333 | 0.6667 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0/436 | 0.00 | 0.0 |
| f4_h120 | CONTROL_HOLD_LONG | COMPLETE | 0.8333 | 0.6666 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1/436 | 1933.57 | 0.0 |
| f4_h120 | CONTROL_HOLD_SHORT | COMPLETE | 0.8333 | 0.6666 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1/436 | -1942.57 | 0.0 |

Kontrole CONTROL_* (stałe żądanie FLAT / LONG / SHORT) są tłem: ich PnL lub zgodność jednej klasy nie jest dowodem imitacji zmian.

## 3. Zdarzenia i ekonomia

| Oracle | metoda | trafione TOL5 | pominięte | nadmiarowe | śr. opóźnienie (min) | dokładność minut | PnL % | MDD | opłaty | funding | otwarcia | zamknięcia | odwrócenia | strona na końcu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| f0.5_h0 | L2_SAVED | 0 | 49 | 2 | – | 0.5495 | 52.99 | -0.0885 | 16.86 | -4.64 | 2 | 1 | 1 | -1 |
| f0.5_h0 | M1_POSITION | 0 | 49 | 63 | – | 0.0610 | -5.38 | -0.0954 | 412.38 | 16.05 | 47 | 47 | 31 | 0 |
| f0.5_h0 | M2_ACTION_RANK | 3 | 46 | 32 | -3.00 | 0.5591 | 11.40 | -0.2304 | 310.29 | 54.81 | 35 | 34 | 34 | 1 |
| f0.5_h0 | M3_NEXT_EVENT | 1 | 48 | 47 | -2.00 | 0.3502 | -11.53 | -0.3152 | 339.57 | 57.23 | 47 | 46 | 45 | -1 |
| f0.5_h0 | M4_CONTROL | 0 | 49 | 67 | – | 0.0293 | -4.16 | -0.0416 | 413.83 | 0.02 | 47 | 47 | 27 | 0 |
| f0.5_h0 | M4_DELAY_AUX | 0 | 49 | 48 | – | 0.0243 | -4.32 | -0.0435 | 413.78 | 0.67 | 47 | 47 | 46 | 0 |
| f0.5_h0 | M5_CONTROL | 0 | 49 | 53 | – | 0.1285 | 4.07 | -0.0544 | 415.38 | -27.70 | 47 | 47 | 41 | 0 |
| f0.5_h0 | M5_ROLLOUT | 0 | 49 | 48 | – | 0.0549 | -14.05 | -0.1601 | 407.05 | 28.49 | 47 | 47 | 46 | 0 |
| f0.5_h0 | CONTROL_FLAT | 0 | 49 | 0 | – | 0.0299 | 0.00 | 0.0000 | 0.00 | 0.00 | 0 | 0 | 0 | 0 |
| f0.5_h0 | CONTROL_HOLD_LONG | 0 | 49 | 1 | – | 0.5413 | 19.34 | -0.1378 | 4.50 | -278.09 | 1 | 0 | 0 | 1 |
| f0.5_h0 | CONTROL_HOLD_SHORT | 0 | 49 | 1 | – | 0.4288 | -19.43 | -0.3823 | 4.50 | 278.09 | 1 | 0 | 0 | -1 |
| f4_h120 | L2_SAVED | 0 | 436 | 1 | – | 0.5401 | 20.14 | -0.1378 | 4.50 | -278.97 | 1 | 0 | 0 | 1 |
| f4_h120 | M1_POSITION | 2 | 434 | 386 | 4.00 | 0.2512 | -27.32 | -0.3104 | 3011.67 | -6.15 | 376 | 376 | 364 | 0 |
| f4_h120 | M2_ACTION_RANK | 17 | 419 | 421 | -1.65 | 0.3332 | -29.37 | -0.3618 | 2670.32 | 16.78 | 376 | 376 | 314 | 0 |
| f4_h120 | M3_NEXT_EVENT | 15 | 421 | 361 | -1.53 | 0.4096 | -24.82 | -0.3413 | 2829.44 | 33.58 | 376 | 375 | 375 | -1 |
| f4_h120 | CONTROL_FLAT | 0 | 436 | 0 | – | 0.0237 | 0.00 | 0.0000 | 0.00 | 0.00 | 0 | 0 | 0 | 0 |
| f4_h120 | CONTROL_HOLD_LONG | 0 | 436 | 1 | – | 0.5378 | 19.34 | -0.1378 | 4.50 | -278.09 | 1 | 0 | 0 | 1 |
| f4_h120 | CONTROL_HOLD_SHORT | 0 | 436 | 1 | – | 0.4385 | -19.43 | -0.3823 | 4.50 | 278.09 | 1 | 0 | 0 | -1 |

## 4. M4 — koszt zwlekania (f0.5_h0)

- Stany zaplanowane 512 (8 przedziałów × 64), wartości 1536; z referencji bez zapytania (referencja sama trzyma, D = 0 dokładnie): 1165; zapytania 371, próby 371 (pierwsze 371, ponowienia 0), statusy {'EXACT': 371}.
- Wartości dokładne 1536/1536, stany kompletne 512, przedziały z kompletnymi stanami 8/8; ujemne poza tolerancją 0, wyzerowany szum {'count': 0, 'max_abs': 0.0}.
- Dodatnie D per horyzont: {'5': 57, '15': 122, '60': 192}; aktywne horyzonty [5, 15, 60], b_d = {'5': 0.008919604009219028, '15': 0.010033538414588964, '60': 0.021733317769944093}; status etykiet **COMPLETE**.
- Czas: granice relaksacji 24.8 s (11.95 GB), granice + zapytania 26.5 s, zatrzymanie: plan_exhausted.
- M4_DELAY_AUX vs M4_CONTROL (ta sama sieć): J 0.8647 vs 0.8366, werdykt WORSE.

## 5. M5 — uczenie trajektorii (f0.5_h0)

- Status COMPLETE, generacje 12/12, pełne przebiegi fitness 397 (≤ 416), czas jednego przebiegu 0.048 s, s0 = 0.5376.
- J treningowe: kontrola 0.8545 → najlepszy 0.8312 (kandydat 384, zmieniony); L_position 0.7090 → 0.6658, F1_TOL5 0.0000 → 0.0034, zmiany Studenta 277 → 344.
- Kontrole zgodności fitness z modułem raportującym i księgowością: True. Holdout nie uczestniczył w wyborze.
- Okres oceny: M5_ROLLOUT J 0.9536 vs M5_CONTROL 0.9347 — werdykt WORSE.

## 6. Czas, zasoby, odtworzenie

- Czas produkcyjny łącznie 214.1 s z 2700 s; szczyt RAM drzewa procesów 15.59 GB (limit 32); status zegara FINISHED; uruchomienia workera 1.

| etap | limit s | zużyte s | status |
|---|---:|---:|---|
| prepare | 300 | 10.6 | COMPLETE |
| m123:f0.5_h0 | 450 | 69.8 | COMPLETE |
| m123:f4_h120 | 450 | 65.3 | COMPLETE |
| m4 | 600 | 33.8 | COMPLETE |
| m5 | 600 | 33.4 | COMPLETE |
| finish | 300 | – | COMPLETE |

- Odtworzenie: `scripts/run_student_target_pilot.ps1 -Run` (wznawia wyłącznie niewyczerpany plan; po limicie lub ukończeniu: „budget not reopened”), status: skrypt bez przełączników, raport: `-Report`.
- Wyniki (poza gitem): `data/results/students/target_pilot/b686c9f350af/`; tabela: `reports/tables/student_target_pilot_20261111.csv`.

## 7. Kontrole przygotowania

- f0.5_h0: {"calibration_executor_reproduces_reference": true, "calibration_refused": 0, "calibration_reference_trades": 248, "evaluation_executor_reproduces_reference": true, "evaluation_refused": 0, "evaluation_reference_trades": 47, "teacher_side_equal": true, "teacher_ref_action_equal": true, "action_rows_ref_status_exact_reference": 659493, "action_rows": 659493, "max_legal_qlog_minus_Gstar": 0.0, "ref_qlog_minus_Gstar_maxabs": 0.0, "action_targets_optimal": true, "labels_before_holdout": true, "ok": true}
  - etykiety: {"position": {"rows": 671831, "segments": 239, "class_rows": {"FLAT": 10995, "LONG": 351177, "SHORT": 309659}}, "action": {"groups": 476, "change_rows": 238, "single_legal_excluded": 504}, "action_class_rows": {"KEEP": 659255, "CLOSE": 10, "TO_LONG": 114, "TO_SHORT": 114}, "next_event": {"rows": 671771, "class_counts": {"NOW": 238, "SOON5": 1190, "SOON15": 2380, "SOON60": 10710, "NONE60": 657253}, "side_rows": 14518, "events_in_side_rows": 238}}
- f4_h120: {"calibration_executor_reproduces_reference": true, "calibration_refused": 0, "calibration_reference_trades": 1986, "evaluation_executor_reproduces_reference": true, "evaluation_refused": 0, "evaluation_reference_trades": 376, "teacher_side_equal": true, "teacher_ref_action_equal": true, "action_rows_ref_status_exact_reference": 443778, "action_rows": 443778, "max_legal_qlog_minus_Gstar": 0.0, "ref_qlog_minus_Gstar_maxabs": 0.0, "action_targets_optimal": true, "labels_before_holdout": true, "ok": true}
  - etykiety: {"position": {"rows": 671831, "segments": 2159, "class_rows": {"FLAT": 16296, "LONG": 346864, "SHORT": 308671}}, "action": {"groups": 4266, "change_rows": 2158, "single_legal_excluded": 216219}, "action_class_rows": {"KEEP": 441620, "CLOSE": 312, "TO_LONG": 919, "TO_SHORT": 927}, "next_event": {"rows": 671771, "class_counts": {"NOW": 2158, "SOON5": 10782, "SOON15": 21429, "SOON60": 91577, "NONE60": 545825}, "side_rows": 125946, "events_in_side_rows": 2158}}
- L2_SAVED f0.5_h0: equity teraz 15298.937626709367, zapisane 15298.937626709367, akcje równe True, oczekiwany PnL 5298.94.
- L2_SAVED f4_h120: equity teraz 12013.733992503725, zapisane 12013.733992503725, akcje równe True, oczekiwany PnL 2013.73.

