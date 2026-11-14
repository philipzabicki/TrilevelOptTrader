# Kontrakt selekcji cech v5 — miękkie targety, cross-entropy, CV, przesunięcia walidacji

Stan: 2026-11-14. Config: [`configs/feature_generators_soft_v5.json`](../configs/feature_generators_soft_v5.json)
(wersja 5.0, tryb `fixed_teacher_feature_cv_v1`). Kod: `src/trilevel_v1/featgen/` `gbdt5.py` (GBDT soft CE),
`metric5.py` (dane, foldy, F0 / D_X, score), `select5.py` (ewaluator, study TPE, sekwencja), `sens5.py` (wrażliwość),
`plan5.py` (plan rodziny), `run5.py` (sterownik), `report5.py` (raporty); BASE25: `src/trilevel_v1/base25.py`.
Skrypt: `scripts/run_feature_selection_soft.ps1`. Testy: `tests/test_feature_generators_soft_v5.py`,
`tests/test_base25.py`. Instrukcja: `TRILEVELOPTTRADER_BASE25_SOFT_CE_CV_GENERATORS_V5_20261114.md` v1.

Ścieżka v4 (`metric4` / `study4` / `search4` / `campaign4`, `featgen.data.load_targets`, `base-1.0`) pozostaje
historyczna i niezmieniona; `soft_guard` nadal odmawia targetów soft w starej metryce. Wyniki v4 i v5 nie są
bezpośrednio porównywalne.


> **Uwaga 2026-11-14 (instrukcja NAPRAWA_LUK v1):** eksperymentalne porównanie ocen przyrostu (metody A / B, v5 jako
> diagnostyka) i wejście na naprawionych lukach: [feature_metric_comparison_contract.md](feature_metric_comparison_contract.md).
> Ten kontrakt opisuje historyczny pilot / wrażliwość v5 (bez zmian znaczenia).

## 1. Decyzje użytkownika i wartości startowe

Uzgodnione z użytkownikiem (instrukcja §2): BASE25 (15 + 10 HTF, bez lagów); target = pełny miękki rozkład
FLAT/LONG/SHORT, strata cross-entropy, przyrostowa ocena ponad bieżący BASE+; stare wybrane konfiguracje nie
przechodzą (start = BASE25); liczba pełnych przejść konfigurowalna, domyślnie 2, BASE+ narasta między generatorami
i przejściami; osobne study na generator × generację × nauczyciela × BASE+; CV zastępuje ranking i potwierdzenie
(bez bloku confirm, veta i wyboru inną metryką); przesunięcia walidacji wewnątrz score; badamy wrażliwość na
pojemność drzew pomocniczych.

Wartości startowe tej instrukcji, oznaczone `implementation_planning_default_20261114` (nie są osobnymi
wcześniejszymi decyzjami użytkownika ani dowiedzionym optimum; zmiana tylko configiem kolejnej kampanii): 5 foldów
expanding na 6 blokach, 3 przesunięcia na fold w 10–90% długości walidacji, sumy CE i liczebności po foldach,
EMPTY_ADD = stały kandydat 0, TPE seed 37 / 32 startowe / partie 8, pilot 2 × 2 × 9 × 64 = 2304, wrażliwość
2 × MA/ADX/RP × 24 × głębokość {2, 3, 4}, korekta 8 drzew / głębokość 3 / 32 biny, referencja 150 rund / głębokość 4
/ 64 biny.

## 2. Nauczyciel i dane

- Każdy `soft_teacher_id` rejestru rodziny 216 = osobna selekcja. Odczyt wyłącznie
  `target_eng.soft_targets.load(id, label_dependency_end="2026-08-01T00:00:00Z")`: q float32 (N, 3), kolejność
  FLAT=0, LONG=1, SHORT=2; bez hard fallbacku, argmax, średniej znaków, przewag Q i masek legalności.
- `q[t]` = target pozycji po open `t+1`; zapisane `row`, `decision_ns`, `label_minute_ns` użyte bez ponownego
  przesunięcia (sprawdzane: `decision_ns` = minuta siatki).
- Predyktory = wyłącznie rynek: BASE25 i wybrane kolumny generatorów. Bez kontekstu konta, budżetu, legalności,
  f / h_min / τ / W i identyfikatora nauczyciela.
- Tryb `fixed_teacher_feature_cv_v1`: CV porównuje cechy względem zamrożonego nauczyciela pełnego developmentu;
  horyzont nadzoru = `label_dependency_end` 2026-08-01 (zachowany w sygnaturze); granice dopasowania predyktorów to
  osobne pola foldów. Bez nowych Oracle'ów na prefiksach, nowych targetów foldowych i zmian źródeł rodziny.
- Dane < 2026-08-01, filtrowane przed materializacją; holdout nie uczestniczy.

## 3. Maska i foldy

- Maska ustalana raz na nauczyciela: `in_support` ∧ poprawna świeca 1m w minucie decyzji ∧ skończone q
  (NaN q w masce = błąd wejścia). Identyczna dla kandydatów, przesunięć i pojemności. Wiersze nie są usuwane z
  powodu braku cechy HTF, rozgrzewki generatora ani NaN kandydata (bin braków).
- Zakres `[2025-03-22 10:48, 2026-08-01)` = 715 032 min; rozgrzewka 43 200 min (cechy liczone od początku historii,
  bez dopasowania i score); 6 bloków po 111 972 min (B0…B5, granice w configu). Fold k = 1..5: dopasowanie B0…B(k−1),
  walidacja Bk. Bez embargo, bez bloku C, bez confirm. B5 to zwykła walidacja piątego foldu.

## 4. Strata i drzewa (gbdt5)

- `CE_i = −Σ_c q_ic log_softmax(z_i)_c`, równa waga minuty; bez wag klas / przełączeń, oversamplingu, focal loss i
  wygładzania. float64 dla strat, sum i referencji; stabilny log-sum-exp.
- Dwa wolne logity (LONG, SHORT), FLAT = 0. `g = [m p_L − q_L, m p_S − q_S]`,
  `H = m [[p_L(1−p_L), −p_L p_S], [−p_L p_S, p_S(1−p_S)]]`, `m = Σ_c q_c` (bez renormalizacji q float32).
- Krok liścia / węzła: `A = H + λI`, krok Newtona `d* = −A⁻¹G`; **reguła limitu**: gdy `max|d*| > 1,0` logita,
  krok jest skalowany jednorodnie wzdłuż kierunku Newtona (`d = d*·cap/max|d*|`); ocena wybranego kroku
  `imp = −(Gᵀd + ½dᵀAd) = (t − t²/2)·GᵀA⁻¹G ≥ 0` (nigdy gorzej niż krok zerowy). Zysk podziału
  `imp(L) + imp(R) − imp(P)`, podział tylko przy ściśle większym zysku i ≥ min_leaf wierszy w obu dzieciach.
  Liść = `learning_rate · d` (limit przed learning rate). Bez gamma.
- Deterministycznie: stała kolejność wierszy, kolumny X przed Z, progi rosnąco, braki najpierw w prawo, potem w
  lewo, ścisła poprawa, bez losowania wierszy i kolumn. Biny = kwantyle (numpy `linear`) skończonych wartości train
  foldu; kod braku osobny.
- F0 = model(BASE+): 150 rund, głębokość 4, 64 biny, lr 0,1, λ 1, min_leaf 1000; start z częstości miękkich klas
  train `p_c = (Σq_c + 0,5)/(Σq + 1,5)` (pseudoliczba tylko w inicjalizacji). Histogramy równolegle po kolumnach,
  redukcja najlepszego podziału seryjnie w kolejności kolumn (wynik niezależny od liczby wątków).
- `D_X(BASE+)` i `D_XZ(BASE+, Z)`: 8 drzew, głębokość 3, 32 biny, lr 0,1, λ 1, min_leaf 2000, offset F0 tego
  foldu na train; każde drzewo na gradientach w `F0 + bieżąca korekta`.
- Szybka ścieżka (dokładna): kandydat odtwarza drzewa kontroli, dopóki żadna kolumna Z nie pobije najlepszego
  podziału kontroli w żadnym węźle (te same wiersze, gradienty, sumy rodzica i arytmetyka; remis → X); od pierwszego
  drzewa z wygraną Z dalsze drzewa są dopasowane w pełni na [X, Z]. Bitowo równe pełnemu dopasowaniu (test).

## 5. Score

Na fold: F0, D_X i ich sumy walidacyjne raz na BASE+ / nauczyciela / fold / parametry; D_XZ dopasowane **raz** na
nieprzesuniętym train; cztery predykcje walidacyjne: j = 0 oryginalne Z, j = 1..3 Z przesunięte kołowo w obrębie
bloku walidacji (wszystkie kolumny i maski braków wspólnie, na pełnej siatce kalendarzowej bloku, przed wyborem
ocenianych minut; `Z_j[r] = Z[a + ((r − a − d_j) mod n_val)]`). BASE+, q i maska bez przesunięcia; biny z train; bez
dodatkowych fitów dla przesunięć.

Odległości: 3 różne liczby całkowite z `[ceil(0,1·n_val), floor(0,9·n_val)]` (bez 0 i n_val) na fold, ziarno
SHA-256 z {reguła, seed 37, `soft_teacher_id`, hash BASE+, generacja, generator, fold}; zapisane przed pierwszą oceną,
te same dla wszystkich konfiguracji study, niezależne od parametrów kandydata, metody i kolejności workerów.

`s_j = (L_control − L_j)/L_control` z sum CE po walidacjach wszystkich pięciu foldów,
`score = s_0 − max(0, s_1, s_2, s_3)` — wynik przekazywany TPE dla każdej konfiguracji (float64). Bez średniej
procentów foldów. Ujemne pozostają ujemne; gdy wszystkie s_1…s_3 < 0, kara 0. Średnia CE kontroli ≤ 1e−12 →
`CONTROL_LOSS_ZERO` z różnicami bezwzględnymi, bez dzielenia przez epsilon. Kontrola bada zależność działania
dopasowanej korekty od właściwego ułożenia Z w czasie na walidacji; to nie p-value i nie dawny wariant z ponownym
dopasowaniem na przesuniętym train.

## 6. Wybór w study

EMPTY_ADD = stały kandydat o score 0 (bez budżetu). Wybór = maksimum z EMPTY_ADD i poprawnych ocen; remis z 0 →
EMPTY_ADD; remis między konfiguracjami → najwcześniejsza unikalna ocena. Bez wymogu dodatniości foldów, większości,
p-value, confirm i wyniku Studenta. Błędy techniczne (generator, ocena) są błędami (FAIL dla TPE), nie EMPTY_ADD
ani score 0, i nie zużywają budżetu poprawnych unikalnych ocen.

## 7. Dwie generacje

Kolejność RP, VP, ADX, MACD, CHAIKIN, KC, BB, STOCH, MA; przestrzenie, kanonizacja i pełne wyjścia jak w
`configs/feature_generators.json`. Generacja 2 startuje od S po generacji 1; przyjęte konfiguracje zostają (bez
ponownego strojenia w miejscu). Każde wystąpienie generatora = nowe study z nową historią samplera. Duplikat
istniejącego zestawu daje dokładnie 0 (remis X przed Z). Bez trzeciej generacji i bez wcześniejszego zatrzymania.

## 8. Optymalizator i budżet

Istniejący TPE (`opt4.TPE`, Optuna 5.0.0, ustawienia `optimizers.tpe` configu generatorów) z 32 startowymi próbami
(wspólny start `opt4.shared_start`) i partiami 8; seed study = `tpe3._seed(37, id z SHA-256 tożsamości (nauczyciel,
generacja, generator))`. Deterministyczne ask/tell: plan partii zapisany przed obliczeniami, wartości przekazane w
kolejności propozycji po zamknięciu partii. Duplikaty / odrzucone / błędy nie zużywają budżetu; 20 × budżet
propozycji bez domknięcia budżetu → `STALLED` z powodem. Pilot: 64 unikalne poprawne oceny na study.

## 9. Wykonanie, cache, wznowienie

- Jedna pula wątków (zadanie generacji na konfigurację, potem zadanie na fold); jądra Numba zwalniają GIL. F0
  równolegle po kolumnach w Numba. Pilot: dwa procesy (po jednym na nauczyciela) z ograniczoną liczbą wątków.
- F0 w cache dyskowym po kluczu (sygnatura nauczyciela, hash BASE+, parametry referencji, wersje); pominięty
  generator nie wymusza ponownego F0. Przyjęte kolumny w magazynie cech (Parquet, klucz: dane, generator, parametry,
  semantyka, dtype, anchor). Kandydaci tylko w pamięci.
- Klucz study: tożsamość, zakres stage (F0 / korekta / przesunięcia / metryka), seed, budżet, ustawienia TPE,
  przestrzeń. Checkpointy atomowe: study (partie, oceny, status) i sekwencja (kroki, decyzje, przyjęte, hashe S).
  Restart odtwarza partie przez TPE (porównanie kluczy propozycji); wynik nie zależy od liczby workerów (test).
- Windows: `campaign4.high_qos()` (wyłączenie EcoQoS) dla procesów obliczeniowych.

## 10. Artefakty

`data/results/featgen/soft_v5/` (poza gitem): `sensitivity/` (plan, wyniki, analiza), `pilot/<id>/` (`sequence.json`,
`studies/*.json`, `selected_features.json`, `base_plus_dev.parquet`, `states/`, `verification.json`),
`family_plan/plan.json` (PREPARED_NOT_RUN), `verify.json`, `cache/`, `features/`. Raporty i małe tabele w
`reports/` (`soft_v5_*`).
