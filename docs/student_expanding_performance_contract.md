# Student z rynku — expanding window i audyt wydajności (`student_expanding_v1`)

Wersja 1.0, 2026-11-12. Źródło: instrukcja użytkownika `TRILEVELOPTTRADER_NEURAL_STUDENTS_F4_H120_20261111 (3).md`
(wersja 4 z 2026-11-12). Config: `configs/student_expanding_v1.json`. Kod: `src/trilevel_v1/students/market_only/`
(`folds.py`, `es.py`, `expanding.py`, `profile_es.py`, `plan_es.py`, `nets.TokenTransformerEncoder`). Skrypt:
`scripts/run_student_expanding.ps1`. Testy: `tests/test_student_expanding.py` (+ 18 testów separacji
`tests/test_student_market_only.py`). Raporty: `reports/student_training_performance_20261112.md`,
`reports/student_expanding_plan_20261112.md`. Wyniki: `data/results/students/expanding/`.

Zastępuje w całości wybór modelu/checkpointu na holdoucie, siatkę checkpointów 3/6/12, okna 256/1024, plan
20/83 fitów i automatyczny etap rodziny protokołu `market_only_position_v1` (run `8edf60dd31d5` zatrzymany,
`STOPPED.json`; etapy `--first/--compare/--refs/--family` odmawiają startu). Wyniki tamtego runu są historyczne.

## 1. Zakres bieżącego etapu

Wersja 1.1 (2026-11-12, instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE1_EXPANDING_20261112.md` v1): porównanie jest
etapowe. Przygotowanie (kod, testy, profil, plan) jest zakończone (e13c9cc). **Zatwierdzony jest wyłącznie etap 1**
(§11): MLP W1, TCN W16, GRU W16, TRANSFORMER W16, rozmiar L, × 9 foldów = 36 fitów. **Nie** uruchamia się: etapów
2–4, okien 32/64, rozmiaru S, końcowego refitu, holdoutu, PnL, fitów rodziny, frontu Pareto. Ogólne `--compare` (cała
siatka) nadal odmawia, dopóki ogólne `approval` w configu jest puste — zgoda etapu 1 (`stages.stage1`) go nie otwiera.

Wersja 1.2 (2026-11-12, instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE2_EXPANDING_20261112.md` v1): etap 1 COMPLETE;
**zatwierdzony jest etap 2** (§12): TCN / GRU / TRANSFORMER W32, rozmiar L, × te same 9 foldów = 27 fitów, wspólna
tabela z etapem 1 (7 konfiguracji / 63 par). Nadal **nie** uruchamia się: etapów 3–4, W64, S, refitu, holdoutu, PnL,
rodziny, frontu Pareto; ogólne `approval` puste.

Wersja 1.3 (2026-11-12, instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE3_EXPANDING_20261112.md` v1): etapy 1–2 COMPLETE;
**zatwierdzony jest etap 3** (§13): TCN / GRU W64, rozmiar L, × te same 9 foldów = 18 fitów, **bez** wspólnego
zestawienia (podsumowanie całego porównania dopiero na końcu). Nadal **nie** uruchamia się: etapu 4 (TRANSFORMER W64),
S, refitu, holdoutu, PnL, rodziny, frontu Pareto; ogólne `approval` puste.

Wersja 1.4 (2026-11-12, instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE4_EXPANDING_20261112.md` v1): etapy 1–3 COMPLETE;
**zatwierdzony jest etap 4** (§14): TRANSFORMER W64 L × te same 9 foldów = 9 fitów, a po nich **końcowe podsumowanie
całego porównania** (etapy 1–4: 10 konfiguracji / 90 par model–fold, odczyt zapisów) z wyborem receptury według
ustalonej reguły J. Nadal **nie** uruchamia się: S, refitu, holdoutu, PnL, rodziny, frontu Pareto; ogólne `approval`
puste; po raporcie kampania zatrzymana.

## 2. Granica Student / nauczyciel

    rynek → X ;  referencja nauczyciela foldu → y ;  train(X, y) → model ;  predict(model, X) → score, pozycja
    compare(predykcje, referencja walidacji) → J ;  (później, osobno) wykonanie zapisanych predykcji → PnL

- `forward(x)` przyjmuje wyłącznie okno rynku `(B, W, F)`; brak kontekstu konta, pozycji, budżetu, czasu w pozycji,
  poprzednich predykcji (TypeError / ValueError).
- f, h_min, K czyta tylko strona nauczyciela (`expanding.oracle_meta`, `fold_reference`); trener (`es.fit_es`,
  `es.Stepper`) dostaje `TrainData(X, rows, y)`, rekord i zamknięcie `validate(model) -> {"J": ...}`.
- Id Oracle'a (`f4_h120`) adresuje zestaw cech i źródło etykiet, nie jest wartością X ani parametrem modelu.
  Mutacja metadanych Oracle'a przy tych samych X / y nie zmienia próbek, straty, wag ani predykcji (test 1).

## 3. Foldy expanding (reguła, nie daty)

    train_i = [2025-04-21 10:48, train_end_i),  valid_i = [train_end_i, train_end_i + validation),  valid_end_i ≤ 2026-08-01
    n = floor((T − initial − validation) / step) + 1,   T = 2026-08-01 − 2025-04-21 10:48 = 671 832 min

Parametry: `initial_train`, `validation`, `step`, `remainder` (`end_anchored`: ostatnia walidacja kończy się na
granicy holdoutu, reszta wydłuża pierwszy trening; `start_anchored`: reszta po ostatniej walidacji nie jest
walidowana), `allow_overlap` (domyślnie odmowa dla step < validation). Daty wynikają z konfiguracji
(`folds.expanding_folds`), oś minutowa jest ciągła (luki danych są wierszami, nie są kompresowane).
Każdy fold: model, optimizer i preprocessing od zera; brak przenoszenia wag między foldami.

## 4. Etykiety i referencje foldu

- Decyzja po close t: `X_t = wiersze [t − W + 1 .. t]`, `y_t` = strona referencji po fillu na open t + 1. Okno może
  sięgać przed początek odcinka; nie odrzuca się dodatkowych W minut.
- **Referencja treningowa foldu**: dokładne optimum mtm_v2 dla `K = floor(f · D)`, `h_eff = max(1, h_min)` na
  `[2025-03-22 10:48, train_end_i)` od FLAT / 10 000 — jej przyszłość kończy się na końcu treningu foldu. Nie wycina
  się etykiet z referencji calibration do sierpnia.
- **Referencja walidacyjna**: osobne optimum mtm_v2 na bloku walidacji od FLAT (`K = floor(f · D_bloku)`), bez
  przenoszenia konta do sieci; identyczna dla wszystkich modeli foldu.
- Tylko ścieżki pozycji (`students/teacher.reference`, sprawdzone replayem): bez tabel Q, ocen akcji i partycji
  rodziny. Cache: `data/results/students/expanding/references/` (klucz kodu nauczyciela, K, h).
- Wsparcie: wszystkie minuty `[warm, L_tr − 1]`, również wymuszony KEEP nauczyciela; waga 1; brak filtrowania po K /
  h / legalności / odległości od transakcji.
- Scaler / imputer (`prep.fit`) dopasowany na unikalnych wierszach uczących foldu.

## 5. Cechy i ograniczenie selekcji

Zamrożony BASE+ `f4_h120` z kampanii `d511f4fafd7e` (57 kolumn: 15 BASE + VP 36 + ADX 5 + KC 1), **tylko tabela
developmentu** (`DevFeatures`, BASE porównany z `load_base(dev_only=True)`; stany generatorów nie są kontynuowane, nie
powstaje żaden wiersz holdoutu). Specyfikację BASE+ wybrano na developmencie zawierającym późniejsze bloki walidacji:
**walidacja sieci na tym zestawie nie jest niezależną walidacją całej procedury selekcji cech**. Pełna niezależność
(fit cech w każdym foldzie) = osobna decyzja i osobny koszt (raport planu §7).

## 6. Architektury

| Rodzina | Historia | Konstrukcja |
| --- | --- | --- |
| MLP | 1 wiersz (kontrola) | 4 bloki resid. pre-LN |
| TCN | 16 / 32 / 64 | przyczynowe konwolucje k = 3, dylatacje 1, 2, 4…; głębokość = najmniejsza liczba bloków z polem recepcyjnym ≥ W: W16 → 3 bloki (RF 29), W32 → 4 (RF 61), W64 → 5 (RF 125); dokładna kratka ostatniego kroku = forward_full |
| GRU | 16 / 32 / 64 | 2 warstwy, stan zerowy dla każdego okna |
| TRANSFORMER | 16 / 32 / 64 | **jedna minuta = jeden token** (16 / 32 / 64 tokeny), wyuczone pozycje, maska przyczynowa, 4 bloki pre-LN, 8 głów, odczyt ostatniego tokenu |

Głowa wspólna: 128 → Linear(128,128) → GELU → Dropout(0.1) → Linear(128, 3). Rozmiary S ≈ 0,5 mln / L ≈ 2 mln
(szerokość z liczby parametrów, `nets.size_config`); zmiana głębokości TCN wraz z W zmienia szerokość przy tym samym
budżecie parametrów — porównanie okien TCN jest porównaniem par (W, głębokość). Ostateczny zakres rozmiarów: decyzja
użytkownika na podstawie kosztorysu.

## 7. Uczenie i early stopping

- CE po trzech klasach, AdamW (lr 3e-4, wd 1e-4), warm-up 5 % z `max_epochs × kroki`, cosinus do 3e-6 na
  `max_epochs`, clip 1, batch efektywny 256 (OOM → mniejszy microbatch z akumulacją), bf16 autocast forwardu, strata
  w float32, jeden stały RNG (seed 37, permutacja epoki `default_rng([37, e])`).
- Krok `device_fused`: fused AdamW, flaga niefinitywności (norma gradientu lub strata) liczona na urządzeniu i podana
  jako `found_inf` — kernel pomija aktualizację, licznik kroków jest cofany (to samo co niewywołanie `step()`);
  diagnostyka kopiowana co 50 kroków. Krok pominięty jest liczony, epoka z samymi pominięciami przerywa fit.
- Po każdej epoce pełne J bloku walidacji (eval, inference_mode, RNG treningu zapisany i przywrócony, bez TF32 w
  predykcji). `monitor = validation_J`, `mode = min`, poprawa ⇔ `J < best − min_delta`; stop po `patience` epokach bez
  poprawy lub na `max_epochs`. `best.pt` = wagi najlepszej epoki (odtwarzane na końcu), `last.pt` = pełny stan
  (model, optimizer, rekord ze stanem stoppingu, RNG). Wznowienie kontynuuje licznik patience.
- Sygnatura checkpointu: protokół, fold, daty, sha cech / kolumn / preprocessingu / wierszy+etykiet, referencje
  (K, h, klucz, cel), tryb kroku, receptura, parametry stoppingu, wersja torch, amp. Inna sygnatura → odmowa.
- Raport fitu: krzywa straty treningu, J / L_position / F1 / precision / recall / trafione, pominięte i dodatkowe
  zmiany walidacji w każdej epoce, CE na stałej podpróbce 8192 wierszy (oznaczona jako podpróbka), pełne J zakresu
  treningowego dla najlepszych wag, liczba wierszy i błędnych minut, najlepsza epoka, powód zakończenia.
- Zatwierdzone (etap 1): `patience = 3`, `min_delta = 0` (zastępuje proponowane 0,001 — każde ściśle niższe J jest
  poprawą), `max_epochs = 15`. Fit kończący się na pułapie raportuje osobno powód i to, czy ostatnie epoki jeszcze
  poprawiały J; nie przedłuża się go samodzielnie. Parametrów nie dobiera się po wynikach.

## 8. Wybór i agregacja

Średnia J walidacji po foldach (równe, rozłączne bloki), z wynikiem każdego foldu i rozrzutem; remisy: niższe
średnie L_position, wyższe średnie F1_TOL5, mniej parametrów, krótsze okno, stabilne id. PnL nie decyduje. Foldy nie
są niezależnymi historiami rynku; zdarzeń nie łączy się w jedną trajektorię przez granice foldów.

## 9. Holdout

2026-08-01 … 2026-11-03 był wcześniej oglądany (v1, v2, własne stany, pilot targetów, test M1, c4d3541dc211,
8edf60dd31d5) — nie da się go uczynić nieoglądanym. W tym protokole jego rolą jest końcowa ocena modelu zamrożonego po
porównaniu developmentowym i refitcie — osobno zatwierdzany późniejszy etap. Moduł `expanding.py` nie ma ścieżki
holdoutu (test 11).

## 10. Polecenia

    scripts\run_student_expanding.ps1              # status nowego protokołu (nic nie liczy)
    scripts\run_student_expanding.ps1 -OldStatus   # status zatrzymanego runu 8edf60dd31d5
    scripts\run_student_expanding.ps1 -Tests       # testy nowego protokołu + separacji
    scripts\run_student_expanding.ps1 -Profile     # profil techniczny (tylko development, wagi odrzucane)
    scripts\run_student_expanding.ps1 -Plan        # tabela foldów + kosztorys z ostatniego profilu
    scripts\run_student_expanding.ps1 -Compare     # ogólne porównanie całej siatki; odmowa bez ogólnego approval
    scripts\run_student_expanding.ps1 -Stage1Plan  # zweryfikowany plan etapu 1 (nic nie liczy)
    scripts\run_student_expanding.ps1 -Stage1      # wyłącznie etap 1 (36 fitów), potem stop
    scripts\run_student_expanding.ps1 -Stage2Plan  # zweryfikowany plan etapu 2 (nic nie liczy)
    scripts\run_student_expanding.ps1 -Stage2      # wyłącznie etap 2 (27 fitów W32 L) + wspólna tabela, potem stop
    scripts\run_student_expanding.ps1 -Stage3Plan  # zweryfikowany plan etapu 3 (nic nie liczy)
    scripts\run_student_expanding.ps1 -Stage3      # wyłącznie etap 3 (18 fitów TCN / GRU W64 L), bez wspólnej tabeli, potem stop
    scripts\run_student_expanding.ps1 -Stage4Plan  # zweryfikowany plan etapu 4 (nic nie liczy)
    scripts\run_student_expanding.ps1 -Stage4      # wyłącznie etap 4 (9 fitów TRANSFORMER W64 L) + końcowe podsumowanie, potem stop
    scripts\run_student_expanding.ps1 -Final       # ponowne końcowe podsumowanie z zapisów etapów 1–4 (bez fitów)

## 11. Etap 1 (zatwierdzony 2026-11-12)

- Config `stages.stage1` + twarda lista w kodzie `expanding.STAGE_ALLOWED` / `STAGE_N_FOLDS`: dokładnie
  (MLP, 1, L), (TCN, 16, L), (GRU, 16, L), (TRANSFORMER, 16, L) ze specyfikacji `nets.size_config`; 9 foldów reguły
  180d / 30d / 30d / `end_anchored` (walidacje 2025-11-04 … 2026-08-01, daty kontrolne w configu); 36 fitów.
  `stage_plan` odmawia (przed odczytem danych, referencją i fitem) przy innej liście, rozmiarze, oknie 32/64, regule
  foldów, liczbie foldów, stoppingu, braku zgody lub etapie spoza `STAGE_ALLOWED` (etap 2+ wymaga nowej zgody i kodu).
- Kolejność: wszystkie brakujące referencje foldów na CPU (cache po granicach / kluczu kodu nauczyciela / K / h)
  → fity na GPU fold po foldzie, w foldzie stała kolejność MLP, TCN, GRU, TRANSFORMER. Ukończony fit jest pomijany
  tylko przy równym podpisie (`es.completed_record`); ukończony fit o innym podpisie → odmowa, bez nadpisania.
- Przed startem zapisywane są `plan.json` (zakres, foldy, stopping, kosztorys z profilu, git HEAD), `config_snapshot.json`,
  `starts.json`; w trakcie `status.json` (PID, model, fold, epoka, najlepsze J, patience, ukończone / 36, ETA),
  `times.json` (dane, referencje, przygotowanie foldów, fity). Wynik `comparison.json`; brak twardego limitu zegara.
- Po etapie 1 kampania się zatrzymuje; lider etapu 1 jest liderem tylko tych czterech konfiguracji.

## 12. Etap 2 (zatwierdzony 2026-11-12)

- Instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE2_EXPANDING_20261112.md` v1; config `stages.stage2`; kod
  `STAGE_ALLOWED["stage2"]` = dokładnie (TCN, 32, L), (GRU, 32, L), (TRANSFORMER, 32, L) z istniejących specyfikacji
  `nets.size_config` (ta sama reguła głębokość / szerokość co profil); te same 9 foldów, stopping patience 3 /
  min_delta 0 / max_epochs 15 → **27 fitów**. MLP i W16 nie są trenowane ponownie. Jedyna zmiana względem etapu 1:
  okno 32 zamiast 16 minut; dane, cechy (57), etykiety / referencje, preprocessing, uczenie, J i agregacja bez zmian.
- `stage_plan` odmawia etapu 2 bez własnej zgody, z inną listą (MLP, W16, W64, S, brak / nadmiar konfiguracji), inną
  regułą foldów / stoppingiem, liczbą fitów ≠ 27 albo bez zgody etapu 1 (`STAGE_REQUIRES`); `run_stage` odmawia przed
  danymi, referencjami i fitem, gdy etap 1 nie jest COMPLETE. Etap 1 nie uruchamia etapu 2, etap 2 nie uruchamia
  etapu 3; etapy 3 / 4 nie są w `STAGE_ALLOWED`. Ogólne `approval` pozostaje puste (`-Compare` odmawia).
- Referencje: ten sam katalog cache i klucz (rodzaj, granice, Oracle, hash kodu nauczyciela, K, h) — oczekiwane 18/18
  z cache; brakujący / niezgodny element liczony tylko dla tych samych granic przed pracą GPU.
- Wynik `compare/stage2_20261112/` (własne podpisy fitów) + `comparison_joint.json`: `expanding.joint_comparison`
  czyta zapisane `plan.json` / `inputs.json` / `train.json` obu etapów (bez trenera i inferencji, bez zapisu w etapie 1),
  sprawdza kompletność, granice foldów, podpisy wejść foldów, stopping, ustawienia uczenia, nauczyciela i podpisy fitów;
  ranking 7 konfiguracji / 63 par. Inny pełny hash configu po dopisaniu zgody etapu 2 nie unieważnia etapu 1.
- Przełączniki `-Stage2Plan` / `-Stage2`; `--joint stage2` odbudowuje wspólne zestawienie (tylko odczyt). Po raporcie
  etapu 2 stop; lider siedmiu konfiguracji nie jest zwycięzcą całego porównania.

## 13. Etap 3 (zatwierdzony 2026-11-12)

- Instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE3_EXPANDING_20261112.md` v1; config `stages.stage3`; kod
  `STAGE_ALLOWED["stage3"]` = dokładnie (TCN, 64, L), (GRU, 64, L) z istniejących specyfikacji `nets.size_config`
  (TCN W64: głębokość wg reguły pola recepcyjnego i szerokość dopasowana do budżetu parametrów — zmiana okna zmienia też
  recepturę, więc porównanie z W16/W32 nie izoluje samej historii); te same 9 foldów i stopping → **18 fitów**.
  TRANSFORMER W64 = etap 4, nie jest w `STAGE_ALLOWED`. Usunięto bezwarunkowe odrzucenie L = 64 w `stage_plan`; zakres
  kontroluje lista właściwego etapu (etapy 1 / 2 nadal odmawiają W64).
- `STAGE_PREREQ` (etap 3 → etapy 1 i 2) jest oddzielone od `STAGE_REQUIRES` (wspólne zestawienie, tylko etap 2):
  `run_stage` przed danymi / referencjami / fitem sprawdza `status.json` (phase complete), `plan.json` (n_fits) i
  `comparison.json` wcześniejszych etapów, nie uruchamia ich ponownie i nie wczytuje ich wag; `joint_comparison` jest
  wywoływane tylko dla planu z `joint = True` i odmawia etapu 3.
- Referencje: ten sam cache (oczekiwane 18/18 z cache); własne podpisy fitów etapu 3; resume tylko przy równym podpisie.
- Wynik `compare/stage3_20261112/` (`plan.json`, `config_snapshot.json`, `status.json`, `times.json`, `comparison.json`
  dwóch nowych konfiguracji, `train.json` / `best.pt` / `last.pt` każdej pary); notatka
  `reports/student_expanding_stage3_20261112.md` + `.csv` (18 wierszy). Bez rankingu dziewięciu konfiguracji, tabeli
  81 par i analizy W16/W32/W64 — po etapie 3 stop. Selekcja cech była wcześniej robiona na developmencie obejmującym
  te walidacje: protokół nie jest niezależną walidacją selekcji cech.
- **Wynik: COMPLETE** — 18/18 fitów (commit kodu `9daf7ba`), referencje 18/18 z cache, zegar 44,2 min, 0 NaN/inf, 0 OOM;
  średnie J walidacji: TCN W64 L 0,7838463, GRU W64 L 0,7741524 (bez rankingu z etapami 1–2).

## 14. Etap 4 i końcowe podsumowanie (zatwierdzone 2026-11-12)

- Instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE4_EXPANDING_20261112.md` v1; config `stages.stage4` (z `model_spec`:
  TokenTransformerEncoder, 64 tokeny po 1 minucie, szerokość 200, głębokość 4, 1 997 827 parametrów — plan odmawia,
  gdy rzeczywista specyfikacja `nets.size_config` jest inna); `STAGE_ALLOWED["stage4"]` = dokładnie
  (TRANSFORMER, 64, L); te same 9 foldów i stopping → **9 fitów**; `STAGE_PREREQ` etapu 4 = etapy 1, 2 i 3 (status /
  plan / comparison, bez ponownego uruchamiania).
- Końcowe podsumowanie ma **jawną listę źródeł** `STAGE_FINAL["stage4"]` = stage1…stage4 (nie łańcuch
  `STAGE_REQUIRES`; etap 3 nadal bez własnego zestawienia). `final_comparison` (wspólny rdzeń `_combine` z
  `joint_comparison`) czyta wyłącznie `plan.json` / `inputs.json` / `train.json` czterech katalogów i odmawia: brak /
  duplikat pary (rodzina, okno, rozmiar, fold), niekompletny fit, źródło bez COMPLETE, inne granice / podpis wejść
  foldu (cechy, kolumny, preprocessing, wiersze / etykiety, referencje), inny stopping / `training` / nauczyciel /
  tryb kroku, podpis fitu niezgodny z foldem lub recepturą (rodzina, okno, szerokość), inna liczba parametrów, snapshot
  configu etapu różny od bieżącego configu w sekcjach danych / cech / etykiet / foldów / uczenia / stoppingu / wyboru
  (`SNAPSHOT_KEYS`; pełny hash pliku różni się po każdej zgodzie i nie jest kryterium); wymaga dokładnie 10 konfiguracji /
  90 par = sumy list etapów. Zmiany referencji liczone raz na fold (muszą być równe dla wszystkich modeli foldu).
- Zapis: `compare/stage4_20261112/comparison_final.json` (ranking z pełną precyzją, źródła, SHA kodu / snapshoty) i
  `selected_recipe.json` (rodzina / okno / rozmiar / specyfikacja / ustawienia zwycięzcy według reguły: wybór sposobu
  budowy Studenta, **nie** model końcowy; żaden checkpoint foldu nie zastępuje refitu). Ponowienie samego raportu:
  `-Final` / `--final stage4` (bez trenera i inferencji); raport `report_stage --stage summary`.
- Raporty: notatka etapu 4 `reports/student_expanding_stage4_20261112.md` + `.csv` (9 wierszy), podsumowanie
  `reports/student_expanding_summary_20261112.md` + `.csv` (90 wierszy). Po raporcie stop: bez refitu, holdoutu, PnL,
  S i rodziny.
- **Wynik: COMPLETE** — 9/9 fitów TRANSFORMER W64 L (commit kodu `8019b42`), referencje 18/18 z cache, zegar 1 h 16 min,
  0 NaN/inf, 0 OOM; końcowe zestawienie 10 konfiguracji / 90 par poprawne. **Zwycięzca według ustalonej reguły: GRU W16 L**
  (średnie J 0,7724665, sd 0,0089; przewaga 0,0003866 nad GRU W32 L) — receptura w `selected_recipe.json`, nie model
  końcowy. Kampania zatrzymana: refit, holdout, PnL, S i rodzina wymagają nowej zgody.

