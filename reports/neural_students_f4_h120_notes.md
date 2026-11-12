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
