# Mocni Studenci neuronowi — jeden Oracle f4_h120 (2026-11-11)

> **Adnotacja 2026-11-12:** status `COMPLETE_NO_SIGNAL` dotyczy historycznego protokołu zależnego od konta i ograniczeń nauczyciela (8 kolumn konta w głowie, CE maskowana osiągalnością, wsparcie bez minut wymuszonego KEEP, wykonanie z K / h_min / maskami). Nie ocenia wersji rynkowej `market_only_position_v1` ([docs/student_market_only_contract.md](../docs/student_market_only_contract.md)); ranking architektur z tej kampanii nie jest przenoszony jako potwierdzony zwycięzca. Wyniki pozostają bez zmian.

Status: **COMPLETE_NO_SIGNAL**. Kampania `c4d3541dc211`, config `configs/neural_students_f4_h120_20261111.json`, kontrakt [`docs/neural_students_contract.md`](../docs/neural_students_contract.md). Benchmark sierpień–listopad był wcześniej oglądany — porównanie, nie ślepy test; walidacja czerwiec–lipiec jest rozwojowa (BASE+ wybrany na developmencie z czerwcem / lipcem).

## Odpowiedzi (pierwsza strona)

Wszystkie liczby J są niższe = lepsze; `J = 0,5·L_position + 0,5·(1 − F1_TOL5)`. Stała pozycja daje J ≈ 0,8333.
Cztery poziomy oceny są rozdzielone: (a) strata nadzorowana na stanach nauczyciela, (b) własny replay całego
developmentu (okres, na którym trenowano modele końcowe — in-sample), (c) walidacja czerwiec–lipiec (rozwojowa),
(d) benchmark sierpień–listopad (oglądany wcześniej; porównanie, nie ślepy test).

1. **Czy mocniejszy Student opanował zachowanie choćby we własnym treningu?** Tak, ale tylko dwie pary T1 i wyłącznie
   in-sample. T1 / TCN (L = 64, ~2 mln) i T1 / PATCH_TRANSFORMER (L = 256, ~2 mln) po 12 przejściach dopasowują etykiety
   treningu niemal dokładnie (strata ewaluacyjna 1e-4 / 1e-3, zgodność akcji na stanach nauczyciela 1,000 wobec 0,995
   samego KEEP). We własnym replayu developmentu odtwarzają Oracle'a: TCN J 0,0008–0,0054, 2150–2155 z 2158 zmian
   trafionych (TOL5); transformer J 0,131–0,149, ~1700 trafień. To zapamiętanie okresu treningowego, nie uogólnienie: te
   same modele na benchmarku mają J 0,797–0,816 i 4–9 trafień z 436. Pozostałe 10 par nie odtwarza zachowania nawet
   in-sample (J developmentu 0,78–0,84; T1 / GRU i T1 / MLP zapadają się do jednej pozycji na cały okres). Pojemność
   wystarcza więc do zapamiętania ścieżki Oracle'a z historii rynku, ale nie daje przeniesienia.
2. **Czy dłuższa historia pomogła w porównaniach tej samej rodziny?** Nie w sposób spójny. Przy stałym rozmiarze J
   walidacji zmienia się niemonotonicznie z oknem 64 / 256 / 1024 (zakres całej siatki 0,800–0,835, jeden seed na
   konfigurację w etapie A, a rozrzut trzech seedów w etapie B sięga 0,03). Najlepsze konfiguracje mają okna 64 (T1 TCN,
   T3 TCN / transformer) i 256 (T2 GRU S); okno 1024 wygrało tylko dla T3 / GRU S i T2 / transformer S. Wykres
   `window_size_validation_J.png`.
3. **Który target i która architektura były najlepsze na walidacji?** T2_ADVANTAGE / GRU (L = 256, S, przejście 3)
   J 0,8005 i T1_POSITION / TCN (L = 64, L, przejście 12) J 0,8008; najlepsze T3: TCN (L = 64) 0,8103. Różnice między
   targetami i rodzinami są rzędu rozrzutu seedów. Kontrola L = 1 wybrana na walidacji: LightGBM-15 T1 J 0,8222; FLAT
   0,8333. Żadna sieć nie trafiła więcej niż 11 z 281 zmian walidacji (TOL5).
4. **Co przeniosło się na benchmark (trzy seedy)?** Zamrożona reguła: **brak sygnału** (`COMPLETE_NO_SIGNAL`). Główny
   kandydat T2 / GRU: mediana J 0,8181 (seedy 0,8388 / 0,8181 / 0,8108) wobec kontroli LightGBM-15 T1 0,8288 —
   poprawa 0,011 < wymaganych 0,02 (oba składniki nie gorsze, 2 z 3 seedów z trafieniami: 0 / 5 / 3 z 436). Eksploracyjnie
   (po 12 parach, nie potwierdzony wybór) najniższe mediany: T2 / TCN 0,7966, T1 / PATCH_TRANSFORMER 0,7970, T1 / TCN
   0,7976, T3 / GRU-1024 0,7987 — wszystkie z F1_TOL5 ≤ 0,025 i ≤ 6 trafieniami.
5. **Czego dotyczy poprawa?** Głównie **pozycji** i straty nadzorowanej, nie zmian Oracle'a. Najlepsze modele obniżają
   L_position do 0,61–0,63 (kontrola 0,658, stała 0,667), ale F1_TOL5 pozostaje ≤ 0,04 (≤ 10 trafień z 436). Ekonomia
   nie poprawia się: główny kandydat PnL −3614 / −777 / +1549 USDC (mediana −777), większość par ma ujemną medianę;
   dodatnie mediany T1 / GRU (+1544) i T1 / MLP (+1896) to jedna utrzymywana pozycja (1 otwarcie), czyli zysk z kierunku
   rynku, nie imitacja (stały LONG +1934). Strata nadzorowana spada silnie we wszystkich rodzinach — sama w sobie nie
   przekłada się na trafienia zmian.

Wynik dotyczy skończonej siatki 60 + 36 fitów i jednego nauczyciela; nie jest dowodem nieskuteczności wszystkich sieci
ani nieprzewidywalności Oracle'a. Trzy seedy opisują zmienność treningu, nie niezależne historie rynku.

## Przebieg wykonania i poprawki planu

- **Przerwa:** 2026-11-11 ok. 17:29 (czas lokalny) Windows Update zrestartował komputer (zaplanowana łatka KB5132061);
  proces padł w przejściu 3/12 fitu `sel__T3_SOFT_PREFERENCE__GRU__L1024__L__s37` i został wznowiony z `last.pt`
  („resume … from pass 3 step 4530”). Strata ok. 1,4 h zegara, bez wpływu na wyniki.
- **Poprawki kodu po zamrożeniu planu** (`plan_amendments.json` w katalogu kampanii; plan nie był przepisany, łańcuch
  kluczy kodu `78191789b163ccba → 587e3379cfc2f1a6 → 0ccc7be735664959`, stary klucz odtworzony bitowo z `feca17f`):
  - A1: start etapu B kończył się `KeyError 'flops_per_window'` (kolejność / ETA fitów końcowych) — po zamrożeniu
    `selection.json`, przed jakimkolwiek fitem B;
  - A2: replay developmentu fitu końcowego był zapisywany jako `train.json`, ten sam plik co zapis treningu — pierwszy
    fit B (53 s) odczytał zapis treningu jako gotowy replay i zatrzymał się przed obliczeniem jakiegokolwiek replayu;
    teraz `dev.json`.
  Obie poprawki nie zmieniają żadnej policzonej wartości; w chwili poprawek nie istniał żaden plik replayu etapu B
  (`bench*` / `dev*`). Odstępstwo od zasady „zmiana kodu = nowy campaign_id” przyjęte, bo alternatywą było ok. 18 h
  ponownych obliczeń etapu A z identycznym wynikiem; testy regresyjne obu poprawek w `tests/test_neural_students.py`.
- Licznik `estimated_remaining_training_hours` w trakcie kampanii zaniżał czas: liczył tylko trening (bez ewaluacji
  checkpointów, ~1,7 h w etapie A) i dla niezmierzonych konfiguracji brał krótki benchmark GPU, który nie doszacował
  TCN / GRU z oknem 1024 i rozmiarem L.

## Reguła sygnału (zamrożona przed benchmarkiem)

```
{
 "status": "COMPLETE_NO_SIGNAL",
 "main": "T2_ADVANTAGE / GRU (L=256, S, pass 3)",
 "control": "LGBM15_T1_POSITION",
 "control_J": 0.8287735744342224,
 "control_L_position": 0.6575471488684447,
 "control_F1_TOL5": 0.0,
 "median_J": 0.8180685010358262,
 "median_L_position": 0.6562577264177288,
 "median_F1_TOL5": 0.012820512820512822,
 "seeds_J": [
  0.8388293792618855,
  0.8180685010358262,
  0.8108193567117852
 ],
 "seeds_matched_TOL5": [
  0,
  5,
  3
 ],
 "J_drop_ge_0.02": false,
 "components_not_worse": true,
 "two_of_three_seeds": true
}
```

## Dane, okresy, referencje

| period | start | end_excl | rows | K | ref_trades | ref_changes | ref_log_growth | ref_open_at_end | executor_reproduces | source |
|---|---|---|---|---|---|---|---|---|---|---|
| selection | 2025-03-22T10:48:00Z | 2026-06-01T00:00:00Z | 627192 | 1742 | 1742 | 2049 | 31.673 | False | True | prep/ref_selection_f4_h120 |
| validation | 2026-06-01T00:00:00Z | 2026-08-01T00:00:00Z | 87840 | 244 | 244 | 281 | 4.572 | False | True | prep/ref_validation_f4_h120 |
| calibration | 2025-03-22T10:48:00Z | 2026-08-01T00:00:00Z | 715032 | 1986 | 1986 | 2321 | 36.252 | False | True | data/results/students/v2/107aab04d0db/B/teacher/ref_calibration_f4_h120 |
| benchmark | 2026-08-01T00:00:00Z | 2026-11-03T00:00:00Z | 135360 | 376 | 376 | 436 | 5.485 | False | True | data/results/students/v2/107aab04d0db/B/teacher/ref_eval_f4_h120 |

- Wsparcie `selection`: 386392 minut uczących, wymuszony KEEP 197599 (33.8% minut [warm, L−1]), niekompletne Q 0, s = 0.0130987, klasy T1 {'FLAT': 14963, 'LONG': 203161, 'SHORT': 168268}, akcje referencji {'KEEP': 384506, 'CLOSE': 285, 'TO_LONG': 801, 'TO_SHORT': 800}, legalne alternatywy {'1': 264, '2': 386128, '3': 0}, średnia entropia p_oracle 1.006, argmax A = akcja referencji 1.0000.
- Wsparcie `full`: 443778 minut uczących, wymuszony KEEP 228053 (33.9% minut [warm, L−1]), niekompletne Q 0, s = 0.0131092, klasy T1 {'FLAT': 15664, 'LONG': 233130, 'SHORT': 194984}, akcje referencji {'KEEP': 441620, 'CLOSE': 312, 'TO_LONG': 919, 'TO_SHORT': 927}, legalne alternatywy {'1': 31, '2': 443747, '3': 0}, średnia entropia p_oracle 1.006, argmax A = akcja referencji 1.0000.
- Nowa tabela akcji selekcji: 824488 zapytań, statusy {'OK': 824488}, 696 s, kontrola replayem ok True.

## Etap A — 60/60 fitów, 180/180 ocen walidacji

Pełna tabela: `reports/tables/neural_students_f4_h120_selection_180.csv`.

### Najlepszy checkpoint każdej konfiguracji (walidacja)

| target | family | L | size | params | epoch | J | L_position | F1_TOL5 | matched_TOL5 | events_student | events_ref | openings | teacher_state_agreement | pnl_usdc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1_POSITION | GRU | 64 | L | 2032203 | 12 | 0.8250 | 0.6501 | 0.0000 | 0 | 1 | 281 | 1 | 0.9951 | 231.2343 |
| T1_POSITION | GRU | 256 | L | 2032203 | 12 | 0.8200 | 0.6400 | 0.0000 | 0 | 1 | 281 | 1 | 0.9951 | 20.7175 |
| T1_POSITION | GRU | 1024 | L | 2032203 | 12 | 0.8333 | 0.6667 | 0.0000 | 0 | 0 | 281 | 0 | 0.9951 | 0.0000 |
| T1_POSITION | GRU | 64 | S | 505563 | 12 | 0.8228 | 0.6455 | 0.0000 | 0 | 1 | 281 | 1 | 0.9951 | -193.2316 |
| T1_POSITION | GRU | 256 | S | 505563 | 6 | 0.8333 | 0.6667 | 0.0000 | 0 | 0 | 281 | 0 | 0.9951 | 0.0000 |
| T1_POSITION | GRU | 1024 | S | 505563 | 12 | 0.8333 | 0.6667 | 0.0000 | 0 | 0 | 281 | 0 | 0.9951 | 0.0000 |
| T1_POSITION | MLP | 1 | L | 1982979 | 12 | 0.8301 | 0.6602 | 0.0000 | 0 | 1 | 281 | 1 | 0.9951 | -1568.8420 |
| T1_POSITION | MLP | 1 | S | 504579 | 12 | 0.8259 | 0.6517 | 0.0000 | 0 | 1 | 281 | 1 | 0.9952 | 774.0658 |
| T1_POSITION | PATCH_TRANSFORMER | 64 | L | 1998531 | 6 | 0.8250 | 0.6501 | 0.0000 | 0 | 1 | 281 | 1 | 0.9951 | 192.7763 |
| T1_POSITION | PATCH_TRANSFORMER | 256 | L | 2000835 | 12 | 0.8109 | 0.6373 | 0.0155 | 3 | 106 | 281 | 89 | 0.9999 | 258.8712 |
| T1_POSITION | PATCH_TRANSFORMER | 1024 | L | 2010051 | 12 | 0.8112 | 0.6701 | 0.0476 | 10 | 139 | 281 | 117 | 1.0000 | -1093.4867 |
| T1_POSITION | PATCH_TRANSFORMER | 64 | S | 486475 | 6 | 0.8307 | 0.6613 | 0.0000 | 0 | 1 | 281 | 1 | 0.9951 | 1604.5709 |
| T1_POSITION | PATCH_TRANSFORMER | 256 | S | 487531 | 6 | 0.8301 | 0.6602 | 0.0000 | 0 | 1 | 281 | 1 | 0.9951 | -1554.6422 |
| T1_POSITION | PATCH_TRANSFORMER | 1024 | S | 491755 | 12 | 0.8161 | 0.6447 | 0.0125 | 2 | 40 | 281 | 39 | 0.9969 | 766.7977 |
| T1_POSITION | TCN | 64 | L | 2039939 | 12 | 0.8008 | 0.6185 | 0.0169 | 3 | 73 | 281 | 66 | 1.0000 | -1169.2129 |
| T1_POSITION | TCN | 256 | L | 2027283 | 3 | 0.8225 | 0.6450 | 0.0000 | 0 | 32 | 281 | 32 | 0.9951 | -1153.0466 |
| T1_POSITION | TCN | 1024 | L | 2055171 | 12 | 0.8077 | 0.6314 | 0.0161 | 3 | 92 | 281 | 83 | 1.0000 | 2658.5821 |
| T1_POSITION | TCN | 64 | S | 476211 | 12 | 0.8058 | 0.6396 | 0.0279 | 5 | 77 | 281 | 68 | 1.0000 | 959.1960 |
| T1_POSITION | TCN | 256 | S | 496243 | 6 | 0.8247 | 0.6494 | 0.0000 | 0 | 5 | 281 | 5 | 0.9962 | -1355.6092 |
| T1_POSITION | TCN | 1024 | S | 538947 | 6 | 0.8044 | 0.6088 | 0.0000 | 0 | 20 | 281 | 18 | 0.9977 | 217.1558 |
| T2_ADVANTAGE | GRU | 64 | L | 2032203 | 3 | 0.8028 | 0.6183 | 0.0127 | 2 | 35 | 281 | 22 | 0.9930 | 830.2155 |
| T2_ADVANTAGE | GRU | 256 | L | 2032203 | 12 | 0.8205 | 0.6745 | 0.0335 | 6 | 77 | 281 | 60 | 0.9950 | 1564.8811 |
| T2_ADVANTAGE | GRU | 1024 | L | 2032203 | 12 | 0.8283 | 0.6781 | 0.0216 | 4 | 90 | 281 | 70 | 0.9954 | 1946.9633 |
| T2_ADVANTAGE | GRU | 64 | S | 505563 | 6 | 0.8252 | 0.6688 | 0.0185 | 3 | 43 | 281 | 33 | 0.9926 | -319.3017 |
| T2_ADVANTAGE | GRU | 256 | S | 505563 | 3 | 0.8005 | 0.6247 | 0.0237 | 4 | 56 | 281 | 35 | 0.9926 | 4319.3080 |
| T2_ADVANTAGE | GRU | 1024 | S | 505563 | 6 | 0.8302 | 0.6767 | 0.0164 | 3 | 85 | 281 | 57 | 0.9926 | 822.4062 |
| T2_ADVANTAGE | MLP | 1 | L | 1982979 | 12 | 0.8057 | 0.6321 | 0.0206 | 3 | 10 | 281 | 9 | 0.9926 | 319.8025 |
| T2_ADVANTAGE | MLP | 1 | S | 504579 | 3 | 0.8309 | 0.6617 | 0.0000 | 0 | 1 | 281 | 1 | 0.9948 | -1302.2227 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | 64 | L | 1998531 | 12 | 0.8311 | 0.6689 | 0.0066 | 1 | 23 | 281 | 19 | 0.9927 | -1131.1327 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | 256 | L | 2000835 | 12 | 0.8251 | 0.6624 | 0.0122 | 2 | 47 | 281 | 42 | 0.9938 | -5.5061 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | 1024 | L | 2010051 | 12 | 0.8215 | 0.6618 | 0.0189 | 3 | 37 | 281 | 34 | 0.9943 | 1013.9607 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | 64 | S | 486475 | 3 | 0.8333 | 0.6666 | 0.0000 | 0 | 1 | 281 | 1 | 0.9944 | 1361.2869 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | 256 | S | 487531 | 12 | 0.8246 | 0.6692 | 0.0199 | 3 | 20 | 281 | 20 | 0.9937 | -1798.5042 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | 1024 | S | 491755 | 3 | 0.8175 | 0.6350 | 0.0000 | 0 | 11 | 281 | 9 | 0.9930 | -1333.9770 |
| T2_ADVANTAGE | TCN | 64 | L | 2039939 | 6 | 0.8104 | 0.6567 | 0.0359 | 6 | 53 | 281 | 45 | 0.9940 | 3150.2174 |
| T2_ADVANTAGE | TCN | 256 | L | 2027283 | 6 | 0.8274 | 0.6726 | 0.0179 | 3 | 54 | 281 | 42 | 0.9945 | -54.0335 |
| T2_ADVANTAGE | TCN | 1024 | L | 2055171 | 3 | 0.8263 | 0.6592 | 0.0065 | 1 | 27 | 281 | 23 | 0.9918 | 386.5926 |
| T2_ADVANTAGE | TCN | 64 | S | 476211 | 12 | 0.8212 | 0.6733 | 0.0310 | 5 | 42 | 281 | 35 | 0.9927 | -306.0895 |
| T2_ADVANTAGE | TCN | 256 | S | 496243 | 12 | 0.8105 | 0.6623 | 0.0413 | 7 | 58 | 281 | 47 | 0.9928 | 1553.1495 |
| T2_ADVANTAGE | TCN | 1024 | S | 538947 | 12 | 0.8264 | 0.6654 | 0.0127 | 2 | 34 | 281 | 31 | 0.9932 | -1133.5337 |
| T3_SOFT_PREFERENCE | GRU | 64 | L | 2032332 | 12 | 0.8230 | 0.6687 | 0.0227 | 4 | 72 | 281 | 48 | 0.9945 | 1477.7605 |
| T3_SOFT_PREFERENCE | GRU | 256 | L | 2032332 | 12 | 0.8213 | 0.6748 | 0.0321 | 6 | 93 | 281 | 67 | 0.9952 | 1461.3394 |
| T3_SOFT_PREFERENCE | GRU | 1024 | L | 2032332 | 6 | 0.8220 | 0.6655 | 0.0216 | 4 | 90 | 281 | 60 | 0.9941 | 2628.2871 |
| T3_SOFT_PREFERENCE | GRU | 64 | S | 505692 | 6 | 0.8232 | 0.6637 | 0.0174 | 3 | 63 | 281 | 40 | 0.9934 | 2561.6701 |
| T3_SOFT_PREFERENCE | GRU | 256 | S | 505692 | 6 | 0.8271 | 0.6819 | 0.0277 | 5 | 80 | 281 | 55 | 0.9933 | 1321.0003 |
| T3_SOFT_PREFERENCE | GRU | 1024 | S | 505692 | 12 | 0.8175 | 0.6733 | 0.0383 | 7 | 85 | 281 | 58 | 0.9933 | 1266.3360 |
| T3_SOFT_PREFERENCE | MLP | 1 | L | 1983108 | 3 | 0.8252 | 0.6642 | 0.0138 | 2 | 8 | 281 | 7 | 0.9933 | 1116.3444 |
| T3_SOFT_PREFERENCE | MLP | 1 | S | 504708 | 6 | 0.8194 | 0.6387 | 0.0000 | 0 | 6 | 281 | 6 | 0.9921 | 1300.6797 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | 64 | L | 1998660 | 3 | 0.8121 | 0.6379 | 0.0138 | 2 | 9 | 281 | 7 | 0.9937 | 1773.2637 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | 256 | L | 2000964 | 12 | 0.8253 | 0.6685 | 0.0180 | 3 | 53 | 281 | 43 | 0.9952 | -345.5774 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | 1024 | L | 2010180 | 12 | 0.8196 | 0.6569 | 0.0178 | 3 | 57 | 281 | 41 | 0.9948 | 1769.8388 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | 64 | S | 486604 | 3 | 0.8269 | 0.6609 | 0.0071 | 1 | 1 | 281 | 1 | 0.9943 | 1601.7532 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | 256 | S | 487660 | 6 | 0.8335 | 0.6797 | 0.0128 | 2 | 31 | 281 | 26 | 0.9937 | 1891.5542 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | 1024 | S | 491884 | 12 | 0.8191 | 0.6687 | 0.0306 | 5 | 46 | 281 | 36 | 0.9941 | 776.3770 |
| T3_SOFT_PREFERENCE | TCN | 64 | L | 2040068 | 6 | 0.8103 | 0.6691 | 0.0485 | 8 | 49 | 281 | 39 | 0.9929 | 991.8421 |
| T3_SOFT_PREFERENCE | TCN | 256 | L | 2027412 | 6 | 0.8150 | 0.6544 | 0.0244 | 4 | 47 | 281 | 39 | 0.9944 | 2455.9581 |
| T3_SOFT_PREFERENCE | TCN | 1024 | L | 2055300 | 12 | 0.8251 | 0.6731 | 0.0230 | 4 | 67 | 281 | 46 | 0.9941 | 467.4907 |
| T3_SOFT_PREFERENCE | TCN | 64 | S | 476340 | 12 | 0.8243 | 0.6918 | 0.0432 | 7 | 43 | 281 | 35 | 0.9939 | 754.0770 |
| T3_SOFT_PREFERENCE | TCN | 256 | S | 496372 | 6 | 0.8265 | 0.6657 | 0.0127 | 2 | 33 | 281 | 29 | 0.9937 | 1022.7065 |
| T3_SOFT_PREFERENCE | TCN | 1024 | S | 539076 | 12 | 0.8227 | 0.6516 | 0.0061 | 1 | 48 | 281 | 38 | 0.9941 | 808.5892 |

### Wpływ okna przy stałym rozmiarze (najlepszy checkpoint, J walidacji)

| target | family | size | J_L64 | J_L256 | J_L1024 |
|---|---|---|---|---|---|
| T1_POSITION | GRU | L | 0.8250 | 0.8200 | 0.8333 |
| T1_POSITION | GRU | S | 0.8228 | 0.8333 | 0.8333 |
| T1_POSITION | PATCH_TRANSFORMER | L | 0.8250 | 0.8109 | 0.8112 |
| T1_POSITION | PATCH_TRANSFORMER | S | 0.8307 | 0.8301 | 0.8161 |
| T1_POSITION | TCN | L | 0.8008 | 0.8225 | 0.8077 |
| T1_POSITION | TCN | S | 0.8058 | 0.8247 | 0.8044 |
| T2_ADVANTAGE | GRU | L | 0.8028 | 0.8205 | 0.8283 |
| T2_ADVANTAGE | GRU | S | 0.8252 | 0.8005 | 0.8302 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | L | 0.8311 | 0.8251 | 0.8215 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | S | 0.8333 | 0.8246 | 0.8175 |
| T2_ADVANTAGE | TCN | L | 0.8104 | 0.8274 | 0.8263 |
| T2_ADVANTAGE | TCN | S | 0.8212 | 0.8105 | 0.8264 |
| T3_SOFT_PREFERENCE | GRU | L | 0.8230 | 0.8213 | 0.8220 |
| T3_SOFT_PREFERENCE | GRU | S | 0.8232 | 0.8271 | 0.8175 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | L | 0.8121 | 0.8253 | 0.8196 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | S | 0.8269 | 0.8335 | 0.8191 |
| T3_SOFT_PREFERENCE | TCN | L | 0.8103 | 0.8150 | 0.8251 |
| T3_SOFT_PREFERENCE | TCN | S | 0.8243 | 0.8265 | 0.8227 |

### Kontrole L = 1 na walidacji

| id | J | L_position | F1_TOL5 | matched_TOL5 | events_student | events_ref | openings | pnl_usdc |
|---|---|---|---|---|---|---|---|---|
| LGBM15_T1_POSITION | 0.8222 | 0.6445 | 0.0000 | 0 | 1 | 281 | 1 | 184.0214 |
| LGBM15_T2_ADVANTAGE | 0.8301 | 0.6602 | 0.0000 | 0 | 1 | 281 | 1 | -1473.8590 |
| CONST_FLAT | 0.8333 | 0.6667 | 0.0000 | 0 | 0 | 281 | 0 | 0.0000 |
| CONST_LONG | 0.8333 | 0.6665 | 0.0000 | 0 | 1 | 281 | 1 | -1581.3207 |
| CONST_SHORT | 0.8333 | 0.6665 | 0.0000 | 0 | 1 | 281 | 1 | 1572.3253 |

### Koszt obliczeń (etap A)

| family | L | size | params | gflop_window | train_seconds | samples_per_s | peak_vram_gb |
|---|---|---|---|---|---|---|---|
| GRU | 64 | L | 2032203 | 0.250 | 246.369 | 18839.201 | 0.608 |
| GRU | 64 | S | 505563 | 0.058 | 179.751 | 25858.233 | 0.417 |
| GRU | 256 | L | 2032203 | 0.998 | 856.468 | 5414.180 | 1.575 |
| GRU | 256 | S | 505563 | 0.234 | 531.789 | 8723.722 | 0.887 |
| GRU | 1024 | L | 2032203 | 3.992 | 3865.803 | 1199.991 | 5.008 |
| GRU | 1024 | S | 505563 | 0.936 | 1982.358 | 2340.964 | 2.571 |
| MLP | 1 | L | 1982979 | 0.004 | 79.871 | 58356.210 | 0.289 |
| MLP | 1 | S | 504579 | 0.001 | 75.443 | 61628.213 | 0.260 |
| PATCH_TRANSFORMER | 64 | L | 1998531 | 0.016 | 172.724 | 27023.442 | 0.347 |
| PATCH_TRANSFORMER | 64 | S | 486475 | 0.004 | 194.005 | 24011.934 | 0.281 |
| PATCH_TRANSFORMER | 256 | L | 2000835 | 0.063 | 185.015 | 25132.922 | 0.454 |
| PATCH_TRANSFORMER | 256 | S | 487531 | 0.015 | 200.090 | 23266.562 | 0.376 |
| PATCH_TRANSFORMER | 1024 | L | 2010051 | 0.261 | 490.913 | 9445.109 | 0.966 |
| PATCH_TRANSFORMER | 1024 | S | 491755 | 0.064 | 514.110 | 9020.299 | 0.961 |
| TCN | 64 | L | 2039939 | 0.254 | 322.652 | 14402.330 | 0.539 |
| TCN | 64 | S | 476211 | 0.056 | 235.739 | 19800.192 | 0.382 |
| TCN | 256 | L | 2027283 | 1.010 | 1291.276 | 3590.828 | 1.159 |
| TCN | 256 | S | 496243 | 0.236 | 507.883 | 9131.543 | 0.694 |
| TCN | 1024 | L | 2055171 | 4.099 | 4773.862 | 974.170 | 3.400 |
| TCN | 1024 | S | 538947 | 1.030 | 2051.813 | 2259.813 | 1.866 |

## Wybór (zamrożony przed benchmarkiem)

`selection.json` sha256 `9f74f5fbc80ea8a8879eda7d6c5a15f87ac5c4bb5aeceaf29754038be69568df`, zamrożony 2026-11-11T23:36:11.611230+00:00. Główny kandydat: **T2_ADVANTAGE / GRU** (L=256, S, przejście 3, J walidacji 0.8005). Kontrola L = 1: **LGBM15_T1_POSITION** (J walidacji 0.8222).

| target | family | size | L | params | epoch | J | L_position | F1_TOL5 |
|---|---|---|---|---|---|---|---|---|
| T1_POSITION | MLP | S | 1 | 504579 | 12 | 0.8259 | 0.6517 | 0.0000 |
| T1_POSITION | TCN | L | 64 | 2039939 | 12 | 0.8008 | 0.6185 | 0.0169 |
| T1_POSITION | GRU | L | 256 | 2032203 | 12 | 0.8200 | 0.6400 | 0.0000 |
| T1_POSITION | PATCH_TRANSFORMER | L | 256 | 2000835 | 12 | 0.8109 | 0.6373 | 0.0155 |
| T2_ADVANTAGE | MLP | L | 1 | 1982979 | 12 | 0.8057 | 0.6321 | 0.0206 |
| T2_ADVANTAGE | TCN | L | 64 | 2039939 | 6 | 0.8104 | 0.6567 | 0.0359 |
| T2_ADVANTAGE | GRU | S | 256 | 505563 | 3 | 0.8005 | 0.6247 | 0.0237 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | S | 1024 | 491755 | 3 | 0.8175 | 0.6350 | 0.0000 |
| T3_SOFT_PREFERENCE | MLP | S | 1 | 504708 | 6 | 0.8194 | 0.6387 | 0.0000 |
| T3_SOFT_PREFERENCE | TCN | L | 64 | 2040068 | 6 | 0.8103 | 0.6691 | 0.0485 |
| T3_SOFT_PREFERENCE | GRU | S | 1024 | 505692 | 12 | 0.8175 | 0.6733 | 0.0383 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | L | 64 | 1998660 | 3 | 0.8121 | 0.6379 | 0.0138 |

## Etap B — 36/36 fitów końcowych

Pełna tabela: `reports/tables/neural_students_f4_h120_final_36.csv`.

### Własny replay całego developmentu po rozgrzewce (K_cal, start FLAT / 10 000)

| target | family | L | size | epoch | seed | J | L_position | F1_TOL5 | matched_TOL5 | events_student | events_ref | openings | K_used_share | pnl_usdc | mdd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1_POSITION | GRU | 256 | L | 12 | 37 | 0.8442 | 0.6884 | 0.0000 | 0 | 1 | 2158 | 1 | 0.0005 | -3128.1637 | -0.4203 |
| T1_POSITION | GRU | 256 | L | 12 | 38 | 0.8345 | 0.6690 | 0.0000 | 0 | 1 | 2158 | 1 | 0.0005 | 5002.3105 | -0.2050 |
| T1_POSITION | GRU | 256 | L | 12 | 39 | 0.8318 | 0.6636 | 0.0000 | 0 | 1 | 2158 | 1 | 0.0005 | 4456.6743 | -0.2851 |
| T1_POSITION | MLP | 1 | S | 12 | 37 | 0.8332 | 0.6674 | 0.0009 | 1 | 1 | 2158 | 1 | 0.0005 | -4180.1940 | -0.6006 |
| T1_POSITION | MLP | 1 | S | 12 | 38 | 0.8320 | 0.6658 | 0.0019 | 2 | 2 | 2158 | 2 | 0.0010 | 5091.2672 | -0.2848 |
| T1_POSITION | MLP | 1 | S | 12 | 39 | 0.8332 | 0.6665 | 0.0000 | 0 | 1 | 2158 | 1 | 0.0005 | 4358.6689 | -0.3034 |
| T1_POSITION | PATCH_TRANSFORMER | 256 | L | 12 | 37 | 0.1314 | 0.1137 | 0.8509 | 1726 | 1899 | 2158 | 1638 | 0.8248 | 3845752554906902.5000 | -0.0983 |
| T1_POSITION | PATCH_TRANSFORMER | 256 | L | 12 | 38 | 0.1370 | 0.1210 | 0.8471 | 1709 | 1877 | 2158 | 1608 | 0.8097 | 2293890024418082.5000 | -0.1108 |
| T1_POSITION | PATCH_TRANSFORMER | 256 | L | 12 | 39 | 0.1485 | 0.1304 | 0.8335 | 1694 | 1907 | 2158 | 1645 | 0.8283 | 2687046127256606.5000 | -0.0690 |
| T1_POSITION | TCN | 64 | L | 12 | 37 | 0.0054 | 0.0080 | 0.9972 | 2150 | 2154 | 2158 | 1843 | 0.9280 | 2594887016634332160.0000 | -0.0752 |
| T1_POSITION | TCN | 64 | L | 12 | 38 | 0.0015 | 0.0007 | 0.9977 | 2150 | 2152 | 2158 | 1840 | 0.9265 | 2573131307810464768.0000 | -0.0491 |
| T1_POSITION | TCN | 64 | L | 12 | 39 | 0.0008 | 0.0002 | 0.9986 | 2155 | 2158 | 2158 | 1845 | 0.9290 | 2996217172217502720.0000 | -0.0491 |
| T2_ADVANTAGE | GRU | 256 | S | 3 | 37 | 0.8285 | 0.6616 | 0.0045 | 5 | 54 | 2158 | 38 | 0.0191 | 8919.3638 | -0.2467 |
| T2_ADVANTAGE | GRU | 256 | S | 3 | 38 | 0.8122 | 0.6519 | 0.0275 | 33 | 241 | 2158 | 179 | 0.0901 | 38203.3762 | -0.2728 |
| T2_ADVANTAGE | GRU | 256 | S | 3 | 39 | 0.8214 | 0.6517 | 0.0089 | 10 | 89 | 2158 | 74 | 0.0373 | 20735.4249 | -0.1927 |
| T2_ADVANTAGE | MLP | 1 | L | 12 | 37 | 0.7953 | 0.6360 | 0.0453 | 54 | 228 | 2158 | 187 | 0.0942 | 207692.8841 | -0.2421 |
| T2_ADVANTAGE | MLP | 1 | L | 12 | 38 | 0.8049 | 0.6448 | 0.0351 | 42 | 236 | 2158 | 176 | 0.0886 | 76498.0969 | -0.3080 |
| T2_ADVANTAGE | MLP | 1 | L | 12 | 39 | 0.8015 | 0.6423 | 0.0394 | 46 | 179 | 2158 | 155 | 0.0780 | 47550.5199 | -0.2492 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | 1024 | S | 3 | 37 | 0.8268 | 0.6653 | 0.0116 | 13 | 80 | 2158 | 70 | 0.0352 | 23277.4432 | -0.3337 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | 1024 | S | 3 | 38 | 0.8246 | 0.6547 | 0.0054 | 6 | 62 | 2158 | 45 | 0.0227 | 22497.5919 | -0.2424 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | 1024 | S | 3 | 39 | 0.8261 | 0.6567 | 0.0046 | 5 | 29 | 2158 | 28 | 0.0141 | 10580.3947 | -0.2707 |
| T2_ADVANTAGE | TCN | 64 | L | 6 | 37 | 0.7850 | 0.6346 | 0.0647 | 78 | 254 | 2158 | 212 | 0.1067 | 221791.6183 | -0.2614 |
| T2_ADVANTAGE | TCN | 64 | L | 6 | 38 | 0.8082 | 0.6517 | 0.0353 | 41 | 165 | 2158 | 138 | 0.0695 | 79834.9765 | -0.2316 |
| T2_ADVANTAGE | TCN | 64 | L | 6 | 39 | 0.8094 | 0.6531 | 0.0342 | 40 | 180 | 2158 | 138 | 0.0695 | 63304.9248 | -0.3550 |
| T3_SOFT_PREFERENCE | GRU | 1024 | S | 12 | 37 | 0.7937 | 0.6382 | 0.0508 | 66 | 440 | 2158 | 302 | 0.1521 | 173469.8194 | -0.3981 |
| T3_SOFT_PREFERENCE | GRU | 1024 | S | 12 | 38 | 0.8043 | 0.6430 | 0.0343 | 43 | 350 | 2158 | 241 | 0.1213 | 107309.4585 | -0.2901 |
| T3_SOFT_PREFERENCE | GRU | 1024 | S | 12 | 39 | 0.7769 | 0.6279 | 0.0742 | 94 | 376 | 2158 | 285 | 0.1435 | 626791.2667 | -0.1886 |
| T3_SOFT_PREFERENCE | MLP | 1 | S | 6 | 37 | 0.8171 | 0.6456 | 0.0113 | 13 | 135 | 2158 | 109 | 0.0549 | 33250.8385 | -0.2392 |
| T3_SOFT_PREFERENCE | MLP | 1 | S | 6 | 38 | 0.8220 | 0.6574 | 0.0134 | 15 | 82 | 2158 | 70 | 0.0352 | 30751.9724 | -0.2892 |
| T3_SOFT_PREFERENCE | MLP | 1 | S | 6 | 39 | 0.8241 | 0.6544 | 0.0063 | 7 | 73 | 2158 | 56 | 0.0282 | 7760.5325 | -0.2844 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | 64 | L | 3 | 37 | 0.8284 | 0.6605 | 0.0036 | 4 | 37 | 2158 | 31 | 0.0156 | 7197.5090 | -0.2474 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | 64 | L | 3 | 38 | 0.8283 | 0.6628 | 0.0063 | 7 | 50 | 2158 | 39 | 0.0196 | 13511.5818 | -0.3907 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | 64 | L | 3 | 39 | 0.8267 | 0.6587 | 0.0054 | 6 | 52 | 2158 | 36 | 0.0181 | 27011.0608 | -0.1815 |
| T3_SOFT_PREFERENCE | TCN | 64 | L | 6 | 37 | 0.7775 | 0.6316 | 0.0766 | 95 | 324 | 2158 | 244 | 0.1229 | 491867.3540 | -0.1843 |
| T3_SOFT_PREFERENCE | TCN | 64 | L | 6 | 38 | 0.8043 | 0.6529 | 0.0442 | 51 | 149 | 2158 | 119 | 0.0599 | 34751.9805 | -0.1840 |
| T3_SOFT_PREFERENCE | TCN | 64 | L | 6 | 39 | 0.8083 | 0.6535 | 0.0369 | 43 | 171 | 2158 | 128 | 0.0645 | 35572.9666 | -0.2392 |

Mediany trzech seedów:

| target | family | J | L_position | F1_TOL5 | matched_TOL5 | openings | pnl_usdc |
|---|---|---|---|---|---|---|---|
| T1_POSITION | GRU | 0.8345 | 0.6690 | 0.0000 | 0.0000 | 1.0000 | 4456.6743 |
| T1_POSITION | MLP | 0.8332 | 0.6665 | 0.0009 | 1.0000 | 1.0000 | 4358.6689 |
| T1_POSITION | PATCH_TRANSFORMER | 0.1370 | 0.1210 | 0.8471 | 1709.0000 | 1638.0000 | 2687046127256606.5000 |
| T1_POSITION | TCN | 0.0015 | 0.0007 | 0.9977 | 2150.0000 | 1843.0000 | 2594887016634332160.0000 |
| T2_ADVANTAGE | GRU | 0.8214 | 0.6519 | 0.0089 | 10.0000 | 74.0000 | 20735.4249 |
| T2_ADVANTAGE | MLP | 0.8015 | 0.6423 | 0.0394 | 46.0000 | 176.0000 | 76498.0969 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | 0.8261 | 0.6567 | 0.0054 | 6.0000 | 45.0000 | 22497.5919 |
| T2_ADVANTAGE | TCN | 0.8082 | 0.6517 | 0.0353 | 41.0000 | 138.0000 | 79834.9765 |
| T3_SOFT_PREFERENCE | GRU | 0.7937 | 0.6382 | 0.0508 | 66.0000 | 285.0000 | 173469.8194 |
| T3_SOFT_PREFERENCE | MLP | 0.8220 | 0.6544 | 0.0113 | 13.0000 | 70.0000 | 30751.9724 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | 0.8283 | 0.6605 | 0.0054 | 6.0000 | 36.0000 | 13511.5818 |
| T3_SOFT_PREFERENCE | TCN | 0.8043 | 0.6529 | 0.0442 | 51.0000 | 128.0000 | 35572.9666 |

### Benchmark sierpień–listopad (K_eval)

| target | family | L | size | epoch | seed | J | L_position | F1_TOL5 | matched_TOL5 | events_student | events_ref | openings | K_used_share | pnl_usdc | mdd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T1_POSITION | GRU | 256 | L | 12 | 37 | 0.8275 | 0.6550 | 0.0000 | 0 | 1 | 436 | 1 | 0.0027 | 1544.3046 | -0.1377 |
| T1_POSITION | GRU | 256 | L | 12 | 38 | 0.8399 | 0.6798 | 0.0000 | 0 | 1 | 436 | 1 | 0.0027 | -706.7774 | -0.2341 |
| T1_POSITION | GRU | 256 | L | 12 | 39 | 0.8390 | 0.6779 | 0.0000 | 0 | 1 | 436 | 1 | 0.0027 | 1925.4646 | -0.1376 |
| T1_POSITION | MLP | 1 | S | 12 | 37 | 0.8185 | 0.6370 | 0.0000 | 0 | 1 | 436 | 1 | 0.0027 | 1896.3517 | -0.1378 |
| T1_POSITION | MLP | 1 | S | 12 | 38 | 0.8171 | 0.6342 | 0.0000 | 0 | 1 | 436 | 1 | 0.0027 | 1992.0242 | -0.1378 |
| T1_POSITION | MLP | 1 | S | 12 | 39 | 0.8217 | 0.6434 | 0.0000 | 0 | 1 | 436 | 1 | 0.0027 | -1681.9934 | -0.3644 |
| T1_POSITION | PATCH_TRANSFORMER | 256 | L | 12 | 37 | 0.7824 | 0.5876 | 0.0227 | 6 | 92 | 436 | 83 | 0.2207 | 3174.5955 | -0.1149 |
| T1_POSITION | PATCH_TRANSFORMER | 256 | L | 12 | 38 | 0.7970 | 0.6272 | 0.0333 | 9 | 105 | 436 | 96 | 0.2553 | -477.4855 | -0.2648 |
| T1_POSITION | PATCH_TRANSFORMER | 256 | L | 12 | 39 | 0.8162 | 0.6475 | 0.0150 | 4 | 96 | 436 | 82 | 0.2181 | -1783.6803 | -0.2962 |
| T1_POSITION | TCN | 64 | L | 12 | 37 | 0.7991 | 0.6143 | 0.0160 | 4 | 64 | 436 | 63 | 0.1676 | -709.8465 | -0.2367 |
| T1_POSITION | TCN | 64 | L | 12 | 38 | 0.7976 | 0.6195 | 0.0243 | 6 | 57 | 436 | 56 | 0.1489 | -54.3993 | -0.1988 |
| T1_POSITION | TCN | 64 | L | 12 | 39 | 0.7965 | 0.6256 | 0.0326 | 8 | 55 | 436 | 52 | 0.1383 | -255.7107 | -0.2142 |
| T2_ADVANTAGE | GRU | 256 | S | 3 | 37 | 0.8388 | 0.6777 | 0.0000 | 0 | 10 | 436 | 7 | 0.0186 | -3613.5451 | -0.3874 |
| T2_ADVANTAGE | GRU | 256 | S | 3 | 38 | 0.8181 | 0.6563 | 0.0201 | 5 | 61 | 436 | 41 | 0.1090 | -776.8773 | -0.2826 |
| T2_ADVANTAGE | GRU | 256 | S | 3 | 39 | 0.8108 | 0.6345 | 0.0128 | 3 | 32 | 436 | 27 | 0.0718 | 1549.3577 | -0.1616 |
| T2_ADVANTAGE | MLP | 1 | L | 12 | 37 | 0.8264 | 0.6573 | 0.0045 | 1 | 11 | 436 | 10 | 0.0266 | -819.2985 | -0.2821 |
| T2_ADVANTAGE | MLP | 1 | L | 12 | 38 | 0.8224 | 0.6448 | 0.0000 | 0 | 8 | 436 | 6 | 0.0160 | 2636.3469 | -0.1601 |
| T2_ADVANTAGE | MLP | 1 | L | 12 | 39 | 0.8080 | 0.6206 | 0.0045 | 1 | 9 | 436 | 7 | 0.0186 | -855.2513 | -0.2895 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | 1024 | S | 3 | 37 | 0.7950 | 0.6031 | 0.0130 | 3 | 25 | 436 | 21 | 0.0559 | -1480.7058 | -0.2489 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | 1024 | S | 3 | 38 | 0.8239 | 0.6566 | 0.0088 | 2 | 21 | 436 | 17 | 0.0452 | -1213.8184 | -0.2643 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | 1024 | S | 3 | 39 | 0.8151 | 0.6391 | 0.0089 | 2 | 15 | 436 | 13 | 0.0346 | -1360.9450 | -0.2514 |
| T2_ADVANTAGE | TCN | 64 | L | 6 | 37 | 0.8073 | 0.6310 | 0.0165 | 4 | 50 | 436 | 43 | 0.1144 | -1968.0497 | -0.2624 |
| T2_ADVANTAGE | TCN | 64 | L | 6 | 38 | 0.7906 | 0.6215 | 0.0403 | 10 | 60 | 436 | 47 | 0.1250 | -828.7957 | -0.2682 |
| T2_ADVANTAGE | TCN | 64 | L | 6 | 39 | 0.7966 | 0.6179 | 0.0248 | 6 | 48 | 436 | 36 | 0.0957 | -1702.2784 | -0.2603 |
| T3_SOFT_PREFERENCE | GRU | 1024 | S | 12 | 37 | 0.7946 | 0.6078 | 0.0186 | 5 | 101 | 436 | 73 | 0.1941 | 971.4106 | -0.1295 |
| T3_SOFT_PREFERENCE | GRU | 1024 | S | 12 | 38 | 0.7987 | 0.6130 | 0.0156 | 4 | 77 | 436 | 59 | 0.1569 | 669.4267 | -0.1926 |
| T3_SOFT_PREFERENCE | GRU | 1024 | S | 12 | 39 | 0.8132 | 0.6491 | 0.0227 | 6 | 92 | 436 | 71 | 0.1888 | -1479.8483 | -0.2405 |
| T3_SOFT_PREFERENCE | MLP | 1 | S | 6 | 37 | 0.8200 | 0.6400 | 0.0000 | 0 | 10 | 436 | 9 | 0.0239 | -2724.4146 | -0.3403 |
| T3_SOFT_PREFERENCE | MLP | 1 | S | 6 | 38 | 0.8227 | 0.6499 | 0.0045 | 1 | 6 | 436 | 5 | 0.0133 | -2631.9946 | -0.2842 |
| T3_SOFT_PREFERENCE | MLP | 1 | S | 6 | 39 | 0.8145 | 0.6289 | 0.0000 | 0 | 4 | 436 | 3 | 0.0080 | 2669.0024 | -0.1552 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | 64 | L | 3 | 37 | 0.8099 | 0.6243 | 0.0045 | 1 | 8 | 436 | 7 | 0.0186 | 2925.9493 | -0.1711 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | 64 | L | 3 | 38 | 0.8268 | 0.6535 | 0.0000 | 0 | 6 | 436 | 4 | 0.0106 | -3015.7131 | -0.3136 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | 64 | L | 3 | 39 | 0.8250 | 0.6546 | 0.0045 | 1 | 4 | 436 | 4 | 0.0106 | -2808.1376 | -0.2985 |
| T3_SOFT_PREFERENCE | TCN | 64 | L | 6 | 37 | 0.7824 | 0.6062 | 0.0414 | 10 | 47 | 436 | 37 | 0.0984 | -2166.1531 | -0.3011 |
| T3_SOFT_PREFERENCE | TCN | 64 | L | 6 | 38 | 0.8069 | 0.6305 | 0.0167 | 4 | 42 | 436 | 34 | 0.0904 | -2067.2976 | -0.3056 |
| T3_SOFT_PREFERENCE | TCN | 64 | L | 6 | 39 | 0.8142 | 0.6413 | 0.0129 | 3 | 30 | 436 | 26 | 0.0691 | -2873.5020 | -0.3425 |

Mediany trzech seedów:

| target | family | J | L_position | F1_TOL5 | matched_TOL5 | openings | pnl_usdc |
|---|---|---|---|---|---|---|---|
| T1_POSITION | GRU | 0.8390 | 0.6779 | 0.0000 | 0.0000 | 1.0000 | 1544.3046 |
| T1_POSITION | MLP | 0.8185 | 0.6370 | 0.0000 | 0.0000 | 1.0000 | 1896.3517 |
| T1_POSITION | PATCH_TRANSFORMER | 0.7970 | 0.6272 | 0.0227 | 6.0000 | 83.0000 | -477.4855 |
| T1_POSITION | TCN | 0.7976 | 0.6195 | 0.0243 | 6.0000 | 56.0000 | -255.7107 |
| T2_ADVANTAGE | GRU | 0.8181 | 0.6563 | 0.0128 | 3.0000 | 27.0000 | -776.8773 |
| T2_ADVANTAGE | MLP | 0.8224 | 0.6448 | 0.0045 | 1.0000 | 7.0000 | -819.2985 |
| T2_ADVANTAGE | PATCH_TRANSFORMER | 0.8151 | 0.6391 | 0.0089 | 2.0000 | 17.0000 | -1360.9450 |
| T2_ADVANTAGE | TCN | 0.7966 | 0.6215 | 0.0248 | 6.0000 | 43.0000 | -1702.2784 |
| T3_SOFT_PREFERENCE | GRU | 0.7987 | 0.6130 | 0.0186 | 5.0000 | 71.0000 | 669.4267 |
| T3_SOFT_PREFERENCE | MLP | 0.8200 | 0.6400 | 0.0000 | 0.0000 | 5.0000 | -2631.9946 |
| T3_SOFT_PREFERENCE | PATCH_TRANSFORMER | 0.8250 | 0.6535 | 0.0045 | 1.0000 | 4.0000 | -2808.1376 |
| T3_SOFT_PREFERENCE | TCN | 0.8069 | 0.6305 | 0.0167 | 4.0000 | 34.0000 | -2166.1531 |

### Kontrole (pełny development) i zapisane modele

| id | J | L_position | F1_TOL5 | matched_TOL5 | events_student | events_ref | openings | pnl_usdc | mdd |
|---|---|---|---|---|---|---|---|---|---|
| LGBM15_T1_POSITION/train | 0.8418 | 0.6837 | 0.0000 | 0 | 1 | 2158 | 1 | -2957.4275 | -0.4204 |
| LGBM15_T1_POSITION/bench | 0.8288 | 0.6575 | 0.0000 | 0 | 1 | 436 | 1 | 824.7676 | -0.0562 |
| LGBM15_T2_ADVANTAGE/train | 0.8339 | 0.6679 | 0.0000 | 0 | 1 | 2158 | 1 | -4392.4827 | -0.6005 |
| LGBM15_T2_ADVANTAGE/bench | 0.8171 | 0.6342 | 0.0000 | 0 | 1 | 436 | 1 | 2013.7340 | -0.1378 |
| CONST_FLAT/train | 0.8333 | 0.6667 | 0.0000 | 0 | 0 | 2158 | 0 | 0.0000 | 0.0000 |
| CONST_FLAT/bench | 0.8333 | 0.6667 | 0.0000 | 0 | 0 | 436 | 0 | 0.0000 | 0.0000 |
| CONST_LONG/train | 0.8333 | 0.6667 | 0.0000 | 0 | 1 | 2158 | 1 | -3964.9707 | -0.6007 |
| CONST_LONG/bench | 0.8333 | 0.6666 | 0.0000 | 0 | 1 | 436 | 1 | 1933.5703 | -0.1378 |
| CONST_SHORT/train | 0.8333 | 0.6667 | 0.0000 | 0 | 1 | 2158 | 1 | 3957.9735 | -0.3883 |
| CONST_SHORT/bench | 0.8333 | 0.6666 | 0.0000 | 0 | 1 | 436 | 1 | -1942.5659 | -0.3823 |

Zapisane modele zamkniętej serii (inny protokół wsparcia / wag; replay treningowy obejmuje czerwiec–lipiec):

| id | J | L_position | F1_TOL5 | matched_TOL5 | events_student | events_ref | openings | pnl_usdc |
|---|---|---|---|---|---|---|---|---|
| M1_POSITION/bench | 0.8232 | 0.6513 | 0.0049 | 2 | 388 | 436 | 376 | -2732.0478 |
| M1_POSITION/train | 0.7977 | 0.6067 | 0.0114 | 24 | 2071 | 2158 | 1986 | -8535.8023 |
| M1_POSITION_BUDGET/bench | 0.8230 | 0.6534 | 0.0073 | 3 | 383 | 436 | 376 | -2950.0511 |
| M1_POSITION_BUDGET/train | 0.7949 | 0.6078 | 0.0181 | 38 | 2038 | 2158 | 1986 | -8154.1451 |
| L2_SAVED/bench | 0.8171 | 0.6342 | 0.0000 | 0 | 1 | 436 | 1 | 2013.7340 |
| L2_SAVED/train | 0.8334 | 0.6669 | 0.0000 | 0 | 1 | 2158 | 1 | 3938.8554 |

## Wykresy

![learning_curves](../reports/figures/neural_students_f4_h120/learning_curves.png)

![window_size_validation_J](../reports/figures/neural_students_f4_h120/window_size_validation_J.png)

![main_candidate_benchmark](../reports/figures/neural_students_f4_h120/main_candidate_benchmark.png)

## Test techniczny (nie wynik kampanii)

smoke ok: True (12 przypadków, podzbiór 2048 wierszy).

## Wykonanie

- Postęp: 96/96 fitów NN, szacowany pozostały czas treningu 0.0 h (stan 2026-11-12T04:05:13.371518+00:00).
- Środowisko: torch 2.14.1+cu130, CUDA 13.0, cuDNN 92400, GPU NVIDIA GeForce RTX 4060 Laptop GPU, lock `requirements-nn.lock.txt`; plan code key `78191789b163ccba`, git przy zamrożeniu `feca17f1afd7fa5ed84ca62d635550e3f6982658`, raport z `feca17f1afd7fa5ed84ca62d635550e3f6982658`.
- Uruchomienie / wznowienie: `scripts/run_neural_students.ps1 -Run` (status bez przełącznika, raport `-Report`, testy `-Tests`). Wyniki: `data/results/students/neural_f4_h120/c4d3541dc211/`.

