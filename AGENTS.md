# AGENTS.md — TrilevelOptTrader

## Kopie robocze i historia rozmów (2026-12-12)

- Każdy worktree, kopia robocza i backup tego projektu leży WYŁĄCZNIE jako podfolder `D:\Cloud\filips19\github\TrilevelOptTrader`: worktree w `.worktrees\<nazwa-gałęzi-z-myślnikami>`, stare kopie w `.backups\`. Nigdy obok, w `D:\Cloud\filips19\github` (to katalog wielu innych projektów). Nowy worktree tylko za zgodą użytkownika i z czytelną nazwą (jak gałąź), nie `mlp4r`/`rlc`/`xex`.
- Wszystkie dotychczasowe rozmowy agentów (Claude Code) są w `conversations\`: `INDEX.md` (spis, najnowsze na górze), `md\` (czytelne transkrypty), `raw\` (oryginalne logi .jsonl). Folder jest lokalny (poza gitem). Odświeżenie: `python conversations\sync_conversations.py`. Każdą rozmowę Claude wznowisz z folderu głównego: `claude --resume <session id>`.

## Zakaz składowania danych projektu na C: (2026-11-23)

Użytkownik zabrania zapisu danych TrilevelOptTrader na C:. Dotyczy to wejść, wyników, wag,
cache’y i plików roboczych, również ścieżek tymczasowych, profilu użytkownika i dowiązań.
Przed uruchomieniem pracy sprawdź fizyczne lokalizacje danych i buforów. Jeśli na docelowym
dysku brakuje miejsca, zgłoś to użytkownikowi. Zapisuj dane wyłącznie na uzgodnionych dyskach.

## Nadrzędna reguła Oracle’a (2026-11-18)

Oracle jest rozwiązaniem offline i widzi **cały okres przewidziany dla danego study**. Dla jednej
konfiguracji Oracle’a liczymy jedną ścieżkę na tym okresie. Z niej pochodzą etykiety i referencje dla
kolejnych przedziałów Studenta. Granice treningów, kalibracji i walidacji Studenta wyznaczają wycinki
tej ścieżki. Nie wywołują ponownego rozwiązania Oracle’a na krótszym horyzoncie.

W następnym meta-study okresem Oracle’a jest pełny development do 2026-08-01 00:00 UTC (koniec wyłączny).
Granica 2026-06-02 ogranicza wiersze dopasowania i selekcji generatorów cech. Etykiety Oracle’a dla tych
wierszy nadal pochodzą ze ścieżki pełnego developmentu i mogą zależeć od jego późniejszych danych.
Wcześniejsze opisy osobnych ścieżek Oracle’a per fold dokumentują historyczne protokoły.

## Ustalenie dla następnego meta-study (2026-11-18)

Użytkownik wybrał wariant dwóch treningów Studenta i **jednego 30-dniowego replayu bezpośrednio przed
holdoutem**. Poprzednie 30 dni służy do wyboru epoki. Początek obu okien treningowych to 2025-04-21
10:48 UTC. Poniższe granice wypadają o 00:00 UTC, a końce przedziałów są wyłączne.

| Etap | Zakres lub granica |
| --- | --- |
| Dopasowanie i selekcja generatorów cech, trening kalibracyjny Studenta | do 2026-06-02 |
| Walidacja `J`, wybór liczby epok | 2026-06-02 → 2026-07-02 |
| Trening końcowy Studenta od zera przez wybraną liczbę epok | do 2026-07-02 |
| Replay końcowego modelu z zamrożonymi wagami | 2026-07-02 → 2026-08-01 |
| Początek holdoutu | 2026-08-01 |

Dobór cech kończy się z początkiem wyboru epoki. Po 2 czerwca ustalone generatory wyliczają cechy
przyczynowo. Wynik próby pochodzi z jednego lipcowego replayu po kosztach. Ten kalendarz zastąpił
wcześniejsze ustalenie o trzech okresach oceny Studenta. Selekcja v5 ma trzy foldy expanding z walidacjami
4 marca–3 kwietnia, 3 kwietnia–3 maja i 3 maja–2 czerwca 2026. Każdy ma budżet 24 576 minut treningu
i 4096 minut walidacji. Użytkownik wybrał ciągłe sekwencje po 128 minut. W każdym foldzie jest ich 192
w treningu i 32 w walidacji. Obowiązują dwa przejścia po dziewięciu generatorach, po 1024 poprawne konfiguracje
na przejście zgodnie z budżetami v3.
Zakresy nowego study zapisano w [configs/trilevel_next_search_space.json](configs/trilevel_next_search_space.json).
Uzgodniono `f` 0,01–512 log z opcją `unlimited`, `h_min` 1–720 min, `tau` 0,00001–0,1 log, `W` 1–60 min,
VP `neighbor_bins` 1–8 i `local_window` 1–16 we wszystkich czterech horyzontach oraz RP `neighbor_bins` 0–8.
VP `sigma_divisor` 0,5–16 log oraz `min_sigma` 0,1–50 log w każdym horyzoncie. RP `wick_power` i
`distance_power` 0,25–4 log, `min_reaction_strength` 0–0,001 liniowo, wszystkie trzy samplowane.
`half_life` w obu profilach: short 30–1440, medium 1441–10080, long 10081–43200 (całkowite, log),
`all` bez zaniku. MA, MACD, BB, KC, ADX, STOCH i CHAIKIN zachowują obecne domeny.

Start osobnego study po optymalizacjach obejmuje **25 nowych ocen**. Najpierw wyłącznie parametry Oracle’a
(`f` z trybem, `h_min`, `tau`, `W`) dla top 5 z v3 w kolejności `t24`, `t32`, `t11`, `t51`, `t17`.
Dla nich od początku wykonujemy nową ścieżkę, w tym dobór i fit generatorów, oba treningi oraz replay.
Dalej 20 losowych propozycji.
Przewidziano istniejący `latin_hypercube_v1` z seedem 37: 19 `finite` i jedna `unlimited`. Budżet TPE po
starcie pozostaje nieustalony. Nowy protokół to [trilevel_full_oracle_v4](docs/trilevel_full_oracle_v4.md).
`scripts/run_trilevel_full_oracle_study.ps1 -Plan` wypisuje plan, a `-Status` czytelny stan bez zapisu.
Opcja `-Start` przyznaje i uruchamia 25 ocen. Użytkownik zatwierdził start 2026-11-18 i study v4
uruchomiono z tym budżetem. `-Status -Json` wypisuje pełny status i listę propozycji.

Po pierwszych 25 próbach v4 zapisano propozycję `t25` jako PENDING. Po obliczeniu dokładnej ścieżki Oracle’a
jej hash wyznacza wspólny zapis transakcji i kapitału. Osobne metadane `(K, h_min)` zachowują
parametry obliczenia. Po scaleniu ukończonego cache’u 25 wpisów wskazuje 24 ścieżki, w tym
wspólną parę `K124_h43` i `K124_h99`. Zmianę zapisu dokumentuje `oracle_cache_amendment.json`.

Kontynuacja TPE w oknie ośmiu godzin zakończyła się na 67 ukończonych próbach. Użytkownik ustalił,
że dokładnie zerowy lipcowy zwrot Oracle’a daje TPE wartość `-1`. Regułę zastosowano do dziewięciu
ukończonych prób, zachowując ich rzeczywiste wyniki. Baza Optuna odzwierciedla skorygowaną historię.
Nową propozycję `t67` wyznaczono z 67 obserwacji i zapisano jako PENDING przy budżecie 67.
Zmianę rejestruje `oracle_zero_penalty_amendment.json`, a stan sprzed migracji folder
`objective_migrations/oracle_zero_july_penalty_v1`.

Decyzja użytkownika 2026-11-19: wstrzymać v4 po ukończeniu bieżącej próby i zbadać usprawnienia
wykorzystania zasobów. Zatrzymano po `t85`: 86 ukończonych ocen, `t86` pozostaje PENDING.
Nie wznawiać study bez polecenia użytkownika. Batch i microbatch treningu pozostają bez zmian.
Usprawnienia mają zachować wyniki kontynuacji względem wykonania bez usprawnień: parametry,
seedy, propozycje i partie TPE, próbki, score’y, decyzje cech, trening i księgowanie bez zmian.
Porównania wykonania prowadzić na odtwarzanych artefaktach poza aktywnym study; nie dopisywać
ich do ledgeru ani bazy optymalizatora. Stan pauzy: `reports/trilevel_v4_pause_20261119.json`.

Późniejsze polecenie użytkownika 2026-11-19: wznowić study. Uruchomiono zapisaną `t86`
o 13:18 CET, z pozostałymi 4 h 32 min 19,963 s poprzedniego okna (czas pauzy nie zużywa
budżetu pracy). Nowy koniec dopuszczania prób: 19 listopada 17:50:57 CET; ostatnia dopuszczona
próba kończy się i zapisuje wynik. Zbadanych usprawnień nie wdrożono; ustawienia produkcyjne,
batch i microbatch treningu bez zmian. Audyt wznowienia: `reports/trilevel_v4_resume_20261119.json`.

Po zamknięciu tego okna ukończono 110 ocen, z `t110` PENDING. Użytkownik 2026-11-19
przyznał 15 dodatkowych prób. Uruchomiono `-TotalEvaluations 125`: oceny `t110`–`t124`,
po nich stop i `t125` PENDING bez oceny. Nie jest to nowe okno czasowe. Kod obliczeń,
zasoby produkcyjne i batche treningu bez zmian. Audyt: `reports/trilevel_v4_continue15_20261119.json`.

Po ukończeniu 125 ocen użytkownik 2026-11-19 przyznał dalszą kontynuację do
**2026-11-20 08:00 CET (07:00 UTC)**. Wznowiono od zapisanej `t125`, z dopuszczaniem
po jednej próbie TPE przed tą godziną; ostatnia dopuszczona próba dokończy się,
a kolejna propozycja zostanie PENDING. Ta zgoda zastępuje zatrzymanie na 125 ocenach;
nie ustalono z góry liczby nocnych ocen. Launcher obsługuje `-Until` z jawną strefą
czasową. Kod obliczeń i batche bez zmian. Audyt: `reports/trilevel_v4_until_20261120T0800CET.json`.

Nocne okno zakończyło się przy 177 ukończonych ocenach i `t177` PENDING. Użytkownik
2026-11-20 zatwierdził dalsze próby do **20 listopada 17:00 CET (16:00 UTC)**.
Wznowiono od zapisanej `t177`, po jednej próbie TPE; ostatnia dopuszczona przed
granicą kończy się, następna pozostaje PENDING. Ustawienia obliczeń i treningu bez zmian.
Audyt: `reports/trilevel_v4_until_20261120T1700CET.json`.

Okno do 17:00 zakończyło się przy 195 ukończonych ocenach i `t195` PENDING.
21 listopada użytkownik zatwierdził 100 kolejnych prób. Uruchomiono `-TotalEvaluations 295`,
czyli próby `t195`–`t294`. Po tym budżecie `t295` pozostaje PENDING.
Log sesji: `data/results/trilevel/trilevel_full_oracle_v4/continue100-20261121T000024254Z.stdout.log`.
Ze względu na wolne miejsce na D: oba magazyny cech tej kampanii wskazują teraz przez
dowiązania katalogowe NTFS na `%LOCALAPPDATA%/TrilevelOptTrader/v4-feature-stores-20261121`.
Przełączono je podczas kalibracji `t196` po porównaniu SHA-256 6498 plików. Oryginały
pozostały na D: z sufiksem `.before-relocation-20261121`. Ścieżki widoczne dla study
oraz zapisane hashe pozostały takie same. Rejestr operacji:
`data/.trilevel-continue100-20261121/relocation.json`.

Decyzja użytkownika 2026-11-23: zwolnić C: i usunąć zbędne duże artefakty historyczne.
Magazyny `feature_store` i `feature_store_eval` v4 są zwykłymi katalogami na D:, w tym samym
katalogu study. Zweryfikowano SHA-256 wszystkich 9664 plików z obiema kopiami i manifestami v4.
Usunięto ciężkie artefakty v2, v3 i extopt oraz ich stare współdzielone magazyny. Mały rejestr
v3 służy do odtworzenia propozycji startowych, a zapisany plan v4 zawiera już te propozycje.
Usunięto kopie robocze z C: i tymczasowe kopie z E:. Study ma 295 zakończonych prób z `t295`
PENDING. Stan końcowy zapisano w `data/.trilevel-storage-cleanup-20261123/cleanup.json`,
a sumy kontrolne w `verification.json` i `active_recheck.json` w tym samym katalogu.

Decyzja użytkownika 2026-11-29: usunąć `feature_store_eval` v4 (219 GB, 4832 pliki; tylko 3 z 4835
odwołań prób trafiały w już istniejący plik) i mechanizm, który go zapisywał. `extopt.features.assemble`
liczy kolumny poza prefiksem treningowym w pamięci tymi samymi generatorami od wiersza 0, z dokładną
kontrolą znanego prefiksu, i nie zapisuje ich na dysk. Rekord próby zawiera `evaluation_values_sha256`
zamiast pliku. Odtworzenie trzech prób (50 kolumn) dało pliki bitowo równe usuniętym. Pierwszą zmianę
zapisu dokumentuje `feature_eval_memory_amendment.json` (`extopt/feature_eval_memory.py`).

29 listopada 2026 użytkownik polecił usunąć również `feature_store` v4 (206,1 GB, 4832 pliki)
i wyłączyć jego zapis. Selekcja trzyma zaakceptowane kolumny w pamięci bieżącej próby. Przy wznowieniu
lub ponownym złożeniu wejść używa zapisanych parametrów i tego samego rynku, kontrolując fingerprint
pełnego prefiksu BASE+ z `selected_features.json`. Zmianę planu zapisuje osobna poprawka
`feature_store_memory_amendment.json` (`extopt/feature_store_memory.py`). Starsze odwołania do plików
zostają metadanymi historycznymi. Dużych odtwarzalnych artefaktów o niskim współczynniku trafień
nie zapisywać trwale. Wprowadzanie dużego trwałego cache’u wymaga pomiaru ponownego użycia i decyzji
użytkownika.

## Historyczne meta-study trilevel (v2)

Meta-study v2 maksymalizowało jeden wynik: logarytm stosunku końcowego kapitału studenta do jego początkowych 10 000 USDC, po kosztach. Oracle pozostał w raporcie. Ranking wskazuje największy wynik studenta (przy remisie wcześniejszą próbę). W trakcie migracji celu wyniki i parametry zmierzonych prób weszły do historii v2 bez przeliczania.

Na maszynie z danymi `scripts/run_trilevel_study.ps1 -Migrate` zmienia cel istniejącego study i wyznacza oczekującą propozycję bez treningu. Poprzednia oczekująca propozycja jest zapisana w `trials.json` pod `objective_change.superseded_pending`. Ponowienie migracji zachowuje tę samą propozycję. `-Status` czyta stan, uruchomienie bez opcji wznawia przyznany budżet, a `-Continue N` jawnie przyznaje N nowych ocen. Nowy koordynator to `trilevel_v1.extopt.student_objective`; dotychczasowy moduł `meta` dostarcza selekcję cech, kalibrację i trening. Zamrożony plan treningów jest wspólny. Aktywny wybór zapisuje się do `student_selection.json`, a baza jednocelowa do `student_objective.db`. Poprzednia baza `optuna.db` i dawny `pareto.json` są historyczne.

Uruchomienie lub wznowienie zapisanych prób na maszynie z danymi: `scripts/run_trilevel_study.ps1`. Opcja `-Status` wypisuje stan prób i budżet. Selekcję, kalibrację i trening dostarcza `src/trilevel_v1/extopt/meta.py`. Poprzednie wyniki v1.1 poniżej opisują historyczny eksperyment.

Decyzja użytkownika 2026-11-16: dokończyć 8 początkowych prób i wykonać 8 kolejnych propozycji samplera, łącznie 16 pełnych ocen v2. `scripts/run_trilevel_study.ps1 -TotalEvaluations 16` zapisuje łączny budżet w ledgerze (ponowienie komendy nie dodaje budżetu); zwykłe wznowienie korzysta z zapisanego limitu. TPE proponuje sekwencyjnie po wynikach wcześniejszych prób, bez nowych losowań startup. Po wyczerpaniu budżetu następna propozycja pozostaje PENDING. Historyczne v1.1 nie jest wznawiane. Zmianę wyłącznie sterowania wznowieniem dokumentuje `driver_amendment.json`; pozostałe pola zamrożonego planu muszą nadal zgadzać się dokładnie.

Decyzja użytkownika 2026-11-16 po zmianie celu: zachować t00–t15 bez przeliczania i wykonać dokładnie jedną nową ocenę t16 (`-Continue 1`, docelowy budżet 17). Po ukończeniu t16 zatrzymać; następna propozycja pozostaje PENDING. Bez push.

Dla jednej propozycji Oracle’a wykonujemy jedną selekcję od BASE25. Każda konfiguracja generatora otrzymuje jeden wynik zwykłej v5 z dziewięciu foldów. Jedna sekwencja obejmuje dwa przejścia po dziewięciu generatorach i daje jeden zestaw kolumn. Każdy z dziewięciu treningów kroczących GRU używa tego samego zestawu. Trening używa miękkich targetów. Wspólna średnia walidacyjnego J po każdej epoce wyznacza liczbę epok końcowego treningu. Stosujemy projektową cierpliwość 3 i limit 15. Końcowy model uczymy od zera na całym treningu.

W tym przebiegu trening kończy się 2 lipca 2026 o 00:00 UTC. Okres od tej chwili do 1 sierpnia o 00:00 UTC służy do oceny końcowego modelu w obrębie developmentu. Każda próba ma jeden rachunek studenta od 10 000 USDC i osobny rachunek porównawczy Oracle’a za ten sam okres. Walidacja krocząca służy do wyboru epoki przy już wybranych cechach. Wynik okresu lipcowego służy do porównania propozycji w meta-study.

Rejestr wszystkich propozycji: `data/results/trilevel/trilevel_single_selection_v2/configurations.json`. Obejmuje parametry Oracle’a, kolejność generatorów, ich decyzje, przyjęte parametry i nazwy kolumn oraz ścieżkę do końcowych wag. Próba oczekująca ma zapisane parametry od momentu propozycji. Każda ukończona próba ma również osobne `early_stopping.json` i `final_refit.json`. Wyniki v1.1 nie wchodzą do optymalizatora v2.

## Zewnętrzna optymalizacja Oracle'a (2026-11-15) — ZAKOŃCZONE 8/8, dziewiąta propozycja PENDING

**W tym historycznym przebiegu obowiązywał protokół v1.1** (`configs/oracle_external_opt_v1_1.json`, `run_20261115_causal`). Wstępny
v1 (`run_20261115`) jest TECHNICAL_INVALID: hash BASE+ obejmował późniejszą walidację i wpływał na RNG study.
Dowód: seed 900447157 → 2900459635 po zmianie wyłącznie wiersza za końcem treningu. Zachowano dokładnie te same
osiem propozycji LHS; ze starego przebiegu wolno reużyć tylko poprawne ścieżki Oracle'a i targety (62 foldy).
Nie reużywać jego decyzji cech, wag ani X/Y. Jego 2 pełne próby / 21 foldów to wycofany koszt techniczny.
v5 dostaje teraz tylko prefiks dostępny na końcu treningu, również do hashów, study i przesunięć; po zamrożeniu
wyboru generatory są rozszerzane przyczynowo na walidację z dokładną kontrolą znanego prefiksu. Silnik zwykłej v5
pozostaje bez zmian. Test całych dwóch generacji: przyszłe wartości / metadane i późna naprawa nie zmieniają
propozycji, przesunięć, score'ów ani wyboru; count workerów 2/3 nie zmienia wyniku.

Instrukcja użytkownika [docs/oracle_external_opt_instruction.md](docs/oracle_external_opt_instruction.md), kontrakt
[docs/oracle_external_opt_contract.md](docs/oracle_external_opt_contract.md), config `configs/oracle_external_opt_v1_1.json`,
kod `src/trilevel_v1/extopt/`, skrypt `scripts/run_oracle_external_opt.ps1`, testy `tests/test_oracle_external_opt.py`
i `tests/test_oracle_external_opt_nn.py`. Osobny protokół `oracle_external_opt_v1_1`; wcześniejsze zamknięte
eksperymenty nie są wznawiane.

- Zgoda na 8 pełnych ocen dynamicznych (f finite/unlimited, h_min, τ, W): LHS seed 37 → dokładny Oracle i joint v2
  osobno na treningu każdego foldu → zwykła v5 od BASE25 `base-2.1-mc`, dwa przejścia, 64 poprawne konfiguracje
  na generator → rynkowy GRU W16 L, 3 stałe epoki z horyzontem LR 15 → wspólny replay `mtm_v2`.
- Dziewięć istniejących foldów 180d/30d/30d do 2026-08-01; wewnętrzne CV tylko w treningu foldu. Łącznie
  72 modele, 1296 study, 82 944 oceny konfiguracji. Pierwszy rzeczywisty fold jest częścią tego budżetu.
- Domeny i budżety wewnętrzne są **propozycjami pierwszego przebiegu z instrukcji**, zapisanymi jawnie przed
  wynikami; nie przypisywać im wcześniejszego uzgodnienia ani statusu optimum.
- X/Y = średnie logarytmy stosunków equity dokładnego Oracle'a/Studenta na dziewięciu osobnych rachunkach.
  Wykonawca Studenta nie dziedziczy K/h_min. Wybór przez istniejący `pareto.py`; wynik wyboru na developmencie.
- Archiwum 216 nie jest wejściem i nie jest rozszerzane. Holdout od 2026-08-01 nie jest wczytywany.
- Po 8 ocenach zapisać dziewiątą propozycję z wielokryterialnego TPE jako PENDING, **bez oceny**. Kontynuacja
  z dodatkowym budżetem wymaga nowej jawnej decyzji. Commit/push kodu, planu i małych wyników jest upoważniony.
- **Wynik v1.1:** 8/8 ocen, 72 modele, 1296 study, 82 944 poprawne oceny konfiguracji. Kolano `pareto.py` = t06:
  f=5.995542783779131, h_min=103, τ=0.0013545232516754028, W=57; X=2.7547256556919275,
  Y=−0.9025463968133209. Wszyscy Studenci tracą (0/72 dodatnich foldów). Student t06: −53 041,71 USDC łącznie
  na dziewięciu osobnych rachunkach po 10 000; FLAT=0. To wybór na developmencie, bez modelu do wdrożenia.
- **Weryfikacja:** 9/9 modeli t06 odtwarza predykcje bitowo, replaye 9/9 i agregaty dokładnie zgodne, 1260
  rozszerzeń cech zachowuje znany prefiks. Testy CPU 72 passed / 1 Torch skip (sprawdzony osobno), rzeczywiste
  testy wykonania CUDA i testy soft CE zaliczone. Raport [reports/oracle_external_opt_20261115.md](reports/oracle_external_opt_20261115.md),
  audyt `scripts/audit_oracle_external_opt.py`, małe tabele / plan / dziewięć artefaktów zwycięzcy w `reports/oracle_external_opt/`.
- **Dziewiąta t08:** unlimited, h_min=104, τ=0.0011477306994251864, W=58; TPE po 8 obserwacjach, 0 losowań
  startup, odtworzenie propozycji identyczne. PENDING, 0 kosztownych etapów; **nie uruchamiać bez nowego budżetu**.
- Poprawiony przebieg trwał 2,395 h (15:05–17:28 UTC), RSS procesów do 10,75 GiB, CUDA allocated/reserved
  przez inferencję do 1,401/1,441 GB. Trzy blokady checkpointów WinError 5 wznowiono; poprawka trwałego zapisu
  `98c9f68` ponawia samo podmienienie pliku z ograniczeniem czasu i zachowaniem błędów. Brak awarii workerów GPU
  w v1.1; użytkownik wcześniej obniżył OC i poprawiono zamykanie CUDA, przyczyna wcześniejszych awarii nieustalona.

## Zakres i sposób użycia

Te zasady obowiązują przy każdej zmianie kodu w repo TrilevelOptTrader. Przy włączaniu tego pliku do istniejącego repo scal go z dotychczasowym AGENTS.md, zachowując niezwiązane instrukcje.

Przed rozpoczęciem zadania przeczytaj instrukcje główne i lokalne. Instrukcja przebudowy: [docs/PERFORMANCE_REFACTOR.md](docs/PERFORMANCE_REFACTOR.md). Bieżąca architektura i pomiary powinny znajdować się w [docs/PERFORMANCE.md](docs/PERFORMANCE.md); jeśli dokument jeszcze nie istnieje, utwórz go podczas pierwszej pracy nad wydajnością.

## Cel nadrzędny

Używaj najszybszej potwierdzonej pomiarem implementacji dla rzeczywistego obciążenia, z zachowaniem wyników, kontraktów, opóźnień i budżetu RAM/VRAM.

Dla każdego istotnego wąskiego gardła aktywnie rozważ Polars, operacje tablicowe, Numba, GPU oraz równoległość CPU. Nie pozostawiaj kosztownego kodu Python/pandas tylko dlatego, że już działa. Jednocześnie nie wdrażaj akceleratora, który spowalnia cały przebieg lub zmienia jego znaczenie.

## Domyślny stos

| Obszar | Zasada |
| --- | --- |
| Dane tabelaryczne | Polars; LazyFrame dla komponowanych planów, natywne expressions |
| Odczyt dużych danych | Selektywny skan, filtracja i projekcja wcześnie; strumieniowo, gdy wspierane |
| Tablice na CPU | NumPy lub właściwa istniejąca biblioteka natywna |
| Własne kosztowne kernele | Numba nopython; cache i nogil, jeśli uzasadnione |
| Niezależne iteracje CPU | Numba parallel/prange po sprawdzeniu poprawności i pomiarze |
| Duże partie obliczeń GPU | CuPy albo istniejący backend; pomiar z transferami |
| Operacje tabelaryczne GPU | Polars GPU po weryfikacji wsparcia rzeczywistego planu |
| Niezależne zadania CPU | Pula wątków/procesów z łącznym budżetem CPU i pamięci |

Nie dodawaj frameworków bez potrzeby. Nie przepisuj szybkiego kodu natywnego na Numba ani CPU na GPU bez korzyści.

## Polars zamiast pandas

1. Nowe i migrowane obliczenia tabelaryczne implementuj w Polars. Nie wprowadzaj pandas do właściwego pipeline'u.
2. pandas jest dopuszczalny wyłącznie w minimalnym adapterze, gdy wymaga go API zewnętrzne i brak odpowiedniej alternatywy. Wyjątek musi mieć lokalizację, powód i warunek usunięcia w docs/performance_exceptions.md.
3. W masowym przetwarzaniu nie używaj iterrows, itertuples, apply(axis=1), konwersji do listy słowników ani równoważnych Python UDF w Polars. Używaj expressions lub typowanego kernela.
4. Ogranicz collect, pełne odczyty i konwersje między backendami. Nie materializuj wielkiego planu tylko dla małego wycinka wyniku.
5. Zachowuj semantykę null/NaN, dtypes, kluczy, duplikatów, sortowania, timestampów, stref czasu i okien. Join nie może niejawnie mnożyć wierszy.
6. Nie zakładaj zero-copy: sprawdź układ pamięci, chunki i rzeczywiste alokacje na granicy Polars/Arrow/NumPy/GPU.

## Numba i wektoryzacja

1. Własne ciężkie pętle numeryczne poddaj ocenie Numba. Preferuj njit i potwierdź nopython; nie ukrywaj niezgodności w object mode.
2. Kernela nie mieszaj z I/O, konfiguracją, Polars ani złożonymi obiektami Pythona. Przekazuj tablice i skalary.
3. Prealokuj bufory, ogranicz tablice tymczasowe i powtarzane konwersje. Pętla skompilowana jest dopuszczalna i może być szybsza od wieloetapowej wektoryzacji.
4. parallel=True oraz prange stosuj wyłącznie przy niezależnych iteracjach lub poprawnych redukcjach. Sprawdzaj wyścigi i faktyczną równoległość.
5. Nie stosuj globalnie fastmath ani obniżania precyzji. Zmiana arytmetyki wymaga walidacji wpływu na wyniki i decyzje.
6. Mierz osobno koszt pierwszej kompilacji i działanie po rozgrzaniu. njit jest ścieżką CPU, nie automatycznym GPU.

## GPU

1. Dla dużych obliczeń równoległych sprawdź wariant GPU, jeśli jest dostępny zgodny sprzęt. Oceniaj cały etap, łącznie z konwersją, transferami, synchronizacją i wymaganym wynikiem końcowym.
2. Grupuj pracę i utrzymuj dane na GPU przez kolejne operacje, gdy jest to opłacalne. Nie wykonuj transferu CPU↔GPU dla każdego wiersza lub małego kroku.
3. Planuj VRAM dla wszystkich aktywnych buforów, alokatora i równoległych zadań. Dobierz partie z marginesem pamięci.
4. Potwierdzaj rzeczywiste wykonanie na GPU. Silnik z fallbackiem na CPU nie jest dowodem akceleracji.
5. CPU ma działać bez zależności GPU. Jawne żądanie GPU ma zgłaszać brak wsparcia; auto może użyć CPU z widocznym powodem. Błędów logiki i danych nie wolno maskować fallbackiem.
6. Nie deklaruj działania, zgodności ani przyspieszenia GPU bez rzeczywistego testu na GPU. Brak sprzętu oznacz jako nieweryfikowane.
7. Sprawdzaj zgodność wersji, OS i sterownika. Dla bibliotek ML weryfikuj konkretny backend, nie samą nazwę parametru urządzenia.

## Równoległość i zasoby CPU

1. Najpierw wykorzystaj natywną równoległość bibliotek. Własną pulę dodaj, gdy poprawia wynik całego zadania.
2. W każdym etapie wybierz główną warstwę równoległości. Unikaj iloczynu pełnych pul procesów, Polars, Numba, BLAS i modelu.
3. Liczbę workerów i rozmiary partii ograniczaj przez dostępne CPU, RAM, VRAM i I/O. Nie ustawiaj wszędzie wszystkich rdzeni.
4. Ustawienia pul konfiguruj przed ich inicjalizacją, zgodnie z używaną biblioteką. Dokumentuj efektywne limity.
5. Wątki stosuj do I/O lub bezpiecznego kodu zwalniającego GIL. Procesy stosuj do odpowiednio dużych niezależnych zadań, uwzględniając serializację i pamięć.
6. Przy wielowątkowych silnikach i CUDA stosuj bezpieczny sposób startu procesów; preferuj spawn. Zabezpiecz punkt wejścia.
7. Nie kopiuj całego zbioru do każdego workera. Ogranicz kolejki i unikaj nadmiernie drobnych zadań.
8. Nie równoleglij zależnych kroków czasowych jednego ledgeru, pozycji lub symulacji. Równoleglij niezależne scenariusze; zachowuj kontekst okien między partycjami.
9. Seed przypisuj do trwałego identyfikatora zadania, nie do kolejności wykonania.

## Poprawność ma pierwszeństwo

Refaktor wydajności nie zmienia logiki strategii, znaczenia cech, kontraktów danych, czasu dostępności informacji, zasad treningu, wag ani księgowania.

Dla zmienianej ścieżki:

- porównaj starą i nową implementację na tych samych danych;
- wymagaj dokładnej zgodności identyfikatorów, etykiet i decyzji;
- tolerancje float ustal z góry; raportuj odchylenia i sprawdź wpływ przy progach;
- uwzględnij puste wejścia, braki, duplikaty, granice okien i partii;
- sprawdź stan pośredni, nie tylko końcowy PnL lub jedną metrykę;
- sprawdź brak look-ahead i przecieku między podziałami danych.

Nie rozszerzaj tolerancji po fakcie. Znalezione błędy merytoryczne opisuj jako oddzielne zmiany.

## Pomiary i zakończenie pracy

Każda istotna zmiana wydajności wymaga odtwarzalnego porównania przed/po. Zapisz commit, dane, sprzęt, wersje, backend, konfigurację i komendę.

Mierz czas całkowity oraz szczyt RAM/VRAM, oddziel zimny start/JIT od pracy po rozgrzaniu. GPU mierz z synchronizacją. Krótkie benchmarki powtarzaj i raportuj medianę oraz rozrzut. Nie wyciągaj wniosków z samego mikrobenchmarku.

Przed zakończeniem:

- uruchom istotne testy zgodności i benchmark reprezentatywnego zadania;
- uaktualnij docs/PERFORMANCE.md i wyjątki;
- wskaż faktycznie używany backend oraz pozostawione ograniczenia;
- utrzymaj kontrolę nowych importów pandas i masowych pętli Python w CI;
- nie przedstawiaj pominiętego testu GPU jako zaliczonego;
- nie zapisuj dużych surowych danych ani sekretów w Git.

Drobne zmiany poza ścieżką obliczeniową nie wymagają pełnego benchmarku. Dla zmian obliczeń brak pomiaru lub odpowiedniego sprzętu trzeba jawnie zgłosić. Nie obiecuj przyspieszenia bez danych.


## Zasada nadrzędna: brak samodzielnych decyzji planistycznych (2026-11-13)

Użytkownik zabrania samodzielnego podejmowania nowych decyzji planistycznych we wszystkich projektach. Odróżniaj
ustalenia użytkownika, techniczne szczegóły ich wykonania i nieuzgodnione wybory badawcze; tych ostatnich nie
wypełniaj własnymi wartościami domyślnymi (w configu `null`, kod bez defaultu) — wykonaj niezależną część pracy, a
brakujące decyzje przedstaw jako konkretne pytania.

## Mała poprawka do zamrożonej prognozy BASE+ (2026-11-15) — ZAKOŃCZONE, transfer nieuruchomiony

Instrukcja `TRILEVELOPTTRADER_TEST_ZAMROZONEJ_PROGNOZY_BASE.md`. Kontrakt
[docs/v5_frozen_forecast_contract.md](docs/v5_frozen_forecast_contract.md), config `configs/v5_frozen_forecast_v1.json`,
kod `src/trilevel_v1/featgen/v5fz.py` / `v5fz_run.py`, skrypt `scripts/run_v5_frozen_forecast.ps1`, testy
`tests/test_v5_frozen_forecast.py`, raport [reports/v5_frozen_forecast_20261115.md](reports/v5_frozen_forecast_20261115.md),
tabele `reports/v5_frozen_forecast/`, wyniki `data/results/featgen/v5_frozen_forecast/` (plan `f32b0473a8e59bf8`).

- Dwie kompletne procedury na tej samej referencji `F_ctrl = F0 + D_X`: zwykła v5 (korekta drzewiasta z X i Z)
  i `fz` (zamrożone F_ctrl + liniowa poprawka z `z` i `z · (p_LONG − p_SHORT)`, rangi w [−1, 1], kara 0,01, Σ|w| ≤
  0,25 na logit). Jeden wariant, parametry podane w instrukcji, bez strojenia.
- **Wynik `f0.25_h0`, 192 realizacje:** `Ps` wybór zaszytej cechy ponad szum i zero: `fz` 60 / 192 wobec v5 59 / 192
  (+0,5 p.p., −3,6…+5,2). `N` szum ponad zero: 55 wobec 49 (+3,1 p.p., −2,6…+8,9). `Pw` 34 wobec 35. `Rs`: odwrócona
  cecha wybrana 16 wobec 10 razy (+3,1 p.p., +1,0…+5,7). Reguła transferu z planu niespełniona w obu warunkach, więc
  `funl_h0` nie był liczony. Poprawka uczy się na szumie niemal tak dużych współczynników jak na sygnale.
- Brak podstawy do zastąpienia v5. Nie stroić po fakcie kary, limitu ani wejść na `f0.25_h0` / `funl_h0`. Kolejny
  wariant, pilot lub test na rzeczywistych generatorach wymagają **nowej decyzji użytkownika**.

## v5 z korektą uczoną na prognozach z prefiksów (2026-11-15) — ZAKOŃCZONE, bramka zamknięta

Instrukcja `TRILEVELOPTTRADER_V5_PROGNOZY_Z_WCZESNIEJSZYCH_MINUT.md`. Kontrakt
[docs/v5_prefix_forecast_contract.md](docs/v5_prefix_forecast_contract.md), config `configs/v5_prefix_forecast_v1.json`,
kod `src/trilevel_v1/featgen/v5pf.py` / `v5pf_run.py`, skrypt `scripts/run_v5_prefix_forecast.ps1`, testy
`tests/test_v5_prefix_forecast.py`, raport [reports/v5_prefix_forecast_20261115.md](reports/v5_prefix_forecast_20261115.md),
tabele `reports/v5_prefix_forecast/`, wyniki `data/results/featgen/v5_prefix_forecast/` (plan `ad498e5122467a18`).

- Trzy ścieżki tej samej v5: `full` (dotychczasowa, odtworzona 48 / 48 dokładnie), `ctl6144` (bez T0), `prefix`
  (F0(T0)→T1, F0(T0+T1)→T2, F0(T0..T2)→T3). Walidacyjna prognoza F0 jest wspólna. Przypadki `N` / `Pw` / `Ps` / `Rs`,
  96 nowych realizacji na nauczyciela (rozłączne strumienie RNG).
- **Wynik `f0.25_h0`:** `Ps` zaszyta > niezależna: `prefix` 54 W / 4 R / 38 P (58,3%, 48,4–67,7) wobec `full` 60 / 0 / 36
  (62,5%); różnica −4,2 p.p. (−13,5…+4,7). Bramka z planu (dolna granica trafności > 50% i różnicy > 0) **zamknięta**,
  więc `funl_h0` nie był liczony. `Rs`: ujemny wynik 71 / 96 wobec 89 / 96 (pogorszenie). Szum w `N`: 26 wobec 21,
  14 wspólnie. Pierwszy model prefiksowy to pniaki (min. 1 000 wierszy w liściu przy 2 048), a CE poza próbą jest
  o około 0,25 nata wyższe.
- Brak podstawy do zastąpienia v5. Nie szukać po fakcie innego podziału T0–T3 ani innej głębokości. Dalsza zmiana
  metryki lub pilot wymagają **nowej decyzji użytkownika**. Próg „odczuwalnego pogorszenia” przy przeniesieniu nie
  został określony przez użytkownika.

## Wybór metryki generatorów: RWG vs v5, częstość i bilans (2026-11-15) — ZAKOŃCZONE

Instrukcja `TRILEVELOPTTRADER_WYBOR_METRYKI_GENERATOROW.md`. Kontrakt
[docs/feature_metric_choice_contract.md](docs/feature_metric_choice_contract.md), config
`configs/feature_metric_choice_v1.json`, kod `src/trilevel_v1/featgen/mch.py` / `mch_real.py` / `mch_report.py` /
`run_mch.py`, skrypt `scripts/run_feature_metric_choice.ps1`, testy `tests/test_feature_metric_choice.py`, raport
[reports/feature_metric_choice_20261115.md](reports/feature_metric_choice_20261115.md), tabele
`reports/metric_choice/`, wyniki `data/results/featgen/metric_choice/` (plan `0d520bfcd1a37e2a`).

- **Decyzje użytkownika:** cecha może pomagać w jednych okresach i szkodzić w innych; raport ma pokazać, w ilu
  okresach pomaga / szkodzi (różnica odsetków dób dodatnich i ujemnych w p.p., remisy zachowane) **i** łączny bilans;
  nie łączyć ich wagą, nie dobierać progu „dobrych” dni po danych, kara przesunięć jedna na konfigurację (nigdy na
  dobę). Doba UTC to wybór tej próby, nie definicja przydatności. 95% przedział blokowy (7 dni, wrażliwość 14)
  opisuje dowody — **nie jest bramką akceptacji** i nie wolno jej dopisywać do sterownika.
- Wkład minutowy: RWG = wkład reguły ponad X; v5 = CE korekty kontrolnej − CE korekty z X i Z; suma odtwarza wynik
  natywny (sprawdzone z bankami RWG i `v5_base`, różnica 0). Wyników natywnych RWG i v5 nie porównywać liczbowo.
- **Wynik:** kontrole ze znaną odpowiedzią 3 360 ocen + rynek 1 144. `funl_h0`: v5 nie gorsza od RWG, lepsza na
  słabym trwałym sygnale (83% vs 58% ponad cechą niezależną), bez błędnego kierunku częstości (0% vs 8%), rzadziej
  nazywa szum szkodą; RWG ok. 5× tańsza, oba koszty poniżej generowania kolumn. `f0.25_h0`: żadna metoda nie
  rozpoznaje zaszytych zależności. „Często mały zysk, rzadko duża szkoda”: bilans rozpoznają obie, częstości żadna
  (zmierzona częstość jest przesunięta w dół). Próbka 2 048 minut na fold nie wystarcza do znaku dób u `funl_h0`
  (1/3 dób zmienia znak) — częstość liczyć na wszystkich minutach walidacji. Szum nigdy nie dostał „częściej
  pomaga” na BASE25; wynik natywny v5 bywa na szumie minimalnie dodatni → bloki szumu jako odniesienie.
- **Rekomendacja (propozycja, nic nie uruchomiono):** v5 jako metryka i cel wyszukiwania dla `funl_h0`; ranking =
  wynik natywny po przesunięciach, częstość / bilans / foldy raportowane obok z jawnym oznaczeniem konfliktu. Pilot
  selekcji, zmiana sterownika i nadanie częstości pierwszeństwa nad wielkością przyrostu wymagają **nowej decyzji
  użytkownika**. Uzupełnienie „kontrole na wszystkich minutach” dodano po wynikach, poza zamrożonym planem
  (raportowane osobno).

## Próba metryki „zysk reguły-świadka” na 72 konfiguracjach (2026-11-15) — ZAKOŃCZONE

Instrukcja `TRILEVELOPTTRADER_PROBA_METRYKI_NA_72_KONFIGURACJACH.md`. Kontrakt
[docs/feature_rule_gain_trial_contract.md](docs/feature_rule_gain_trial_contract.md), config
`configs/feature_rule_gain_trial_v1.json`, kod `src/trilevel_v1/featgen/rwg.py` (silnik = port prototypu) /
`rwg_ref.py` / `rwg_adapter.py` / `rwg_real.py` / `rwg_costs.py` / `rwg_report.py` / `run_rwg.py`, skrypt
`scripts/run_feature_rule_gain_trial.ps1`, referencja bez zmian w `tests/data/rwg_prototype/` (archiwum SHA-256
`1e70759c…9391`), testy `tests/test_feature_rule_gain_trial.py`, raport
[reports/feature_rule_gain_trial_72_20261115.md](reports/feature_rule_gain_trial_72_20261115.md), tabele
`reports/rule_gain_trial/`, wyniki `data/results/featgen/rule_gain_trial/` (plan `00bc2877537503e0`).

- **Decyzja użytkownika:** generator może dostać dodatni wynik za udostępnienie w użytecznej postaci zależności
  wyliczalnej z BASE+. Kontrole z funkcji BASE+ pokazują skalę efektu — **nie odejmować ich, nie stawiać na nich
  progu, nie odrzucać z tego powodu** metody ani konfiguracji. Osobnym problemem jest nagradzanie losowego szumu.
- Referencją metody jest `proba_repo.py` z `enriched=True`; port musi ją odtwarzać (`run_rwg --reference`: 111
  przypadków, różnica 0) przed jakąkolwiek oceną rynkową. Adapter rynkowy (`rwg-adapter-1.0`: mediana / IQR z
  części szukania reguły, brak → 0 + wskaźnik) jest wersjonowany osobno od wzoru (`rwg-1.0`).
- Wynik = średni przyrost statystyki w natach na minutę, `G0 − max(0, G1, G2, G3)` raz po agregacji foldów. Nie
  opisywać go jako spadku CE Studenta, procentu poprawy ani dokładnej ilości informacji.
- **Wynik:** 432 oceny / 2 160 foldów / 8 640 wartości + 324 powtórzenia + 1 881 ocen kontrolnych. `funl_h0`:
  na BASE25 konfiguracje wyraźnie ponad szumem i powtarzalna kolejność (Spearman 0,83–1,00), na 81 kolumnach słabiej,
  na 149 nic ponad szum. `f0.25_h0`: wyniki nieodróżnialne od wolnego szumu (rozrzut ±0,007–0,009), kolejność
  niepowtarzalna. Szum nie jest systematycznie nagradzany, szerokość bloku nie daje premii. Ocena 0,011–0,11 s na
  konfigurację wobec 0,4–3,0 s generowania kolumn.
- To próba narzędzia, nie metryka produkcyjna: bez TPE, sekwencyjnej selekcji, Studentów i kampanii 216. Pilot
  selekcji (proponowany tylko dla `funl_h0` od BASE25) i sposób oceny `f0.25_h0` wymagają **nowej decyzji
  użytkownika**; nie uruchamiać ich samodzielnie. Sterownik v5 i jego artefakty bez zmian.

## Naprawa luk wejścia cech + eksperymentalne porównanie metryk (2026-11-14) — NADRZĘDNE w tym zakresie

Instrukcja `TRILEVELOPTTRADER_NAPRAWA_LUK_POROWNANIE_METRYK_20261114.md` v1. Kontrakty
[docs/market_feature_repair_mc_contract.md](docs/market_feature_repair_mc_contract.md) i
[docs/feature_metric_comparison_contract.md](docs/feature_metric_comparison_contract.md); configi
`configs/market_feature_repair_mc_v1.json`, `configs/base_features_v2_1_mc.json`, `configs/feature_metric_comparison_v1.json`;
kod `src/trilevel_v1/repair_mc.py` / `repair_mc_check.py` / `repair_mc_report.py` / `base25mc.py`,
`featgen/mcmp*.py` / `run_mcmp.py`; skrypt `scripts/run_gap_repair_metric_comparison.ps1`; testy
`tests/test_gap_repair_metric_comparison.py`; raporty [reports/market_gap_repair_mc_20261114.md](reports/market_gap_repair_mc_20261114.md),
[reports/feature_metric_comparison_20261114.md](reports/feature_metric_comparison_20261114.md).

- **Korekta przypisania:** reguła „cała świeca 1D / koszyk HTF jest null po jednej brakującej minucie” (`base-2.0`,
  sekcja niżej) została dopisana przez asystenta — **nie była decyzją użytkownika**. Użytkownik wybrał uzupełnienie luk
  (również pól dodatkowych). `base-2.0` zostaje historycznym przebiegiem.
- **Nowe wejście cech:** `market_feature_repair_mc_v1` (Monte Carlo z `philipzabicki/5min_up_down_pred` @ `3d95f64`,
  luki 1/2/… min, kalibracja 30 dni przed luką, RNG per luka, dostępność od prawej kotwicy) → `base-2.1-mc` (te same
  25 kolumn i wzory, jawny adapter `base25mc.bar_inputs_mc`) i generatory na `base25mc.load_ohlcv_mc`. Maska ocen bez
  zmian (oryginalnie poprawna świeca). Stare `bar_inputs`, `base-1.0`, `base-2.0`, v4 / v5 i targety bez zmian.
  Wynik: 362 / 362 minut luk uzupełnione, braki 1D tylko w pierwszej niepełnej dobie; kontrole OK.
- **Metryki A (`soft_knn_loggain_v1`) i B (`conditional_kernel_soft_v1`) są eksperymentalne**: rekomendacja
  `NEEDS_REVISION` (obie mylą funkcje / kopie X z nową informacją; B bez znaku i ze niestabilną skalą). Nie są metryką
  produkcyjną; sterownik v5 nie jest przepięty; nie uruchamiać na nich TPE, selekcji ani kampanii bez nowej decyzji
  użytkownika. v5 pozostaje opisem historycznych przebiegów (pilot, wrażliwość), nie wzorcem poprawności.
- Bez Studentów, Oracle'i, target engineering, księgowości, przeliczania rodziny 216 targetów na naprawionych cenach.

## BASE25 + selekcja cech soft v5: CE, CV, przesunięcia walidacji, dwie generacje (2026-11-14) — NADRZĘDNE w tym zakresie

> Zastąpione w części dotyczącej luk / null HTF przez sekcję „Naprawa luk wejścia cech” powyżej (reguła null 1D nie
> była decyzją użytkownika); opis poniżej dotyczy historycznych przebiegów `base-2.0` / v5.

Kontrakty [docs/feature_generators_soft_v5_contract.md](docs/feature_generators_soft_v5_contract.md) i
[docs/base_features_v2_contract.md](docs/base_features_v2_contract.md) (`configs/feature_generators_soft_v5.json`,
`configs/base_features_v2.json`, kod `src/trilevel_v1/base25.py` + `base25_check.py`, `featgen/gbdt5.py` /
`metric5.py` / `select5.py` / `sens5.py` / `plan5.py` / `run5.py` / `report5.py`, skrypt
`scripts/run_feature_selection_soft.ps1`, testy `tests/test_base25.py` + `tests/test_feature_generators_soft_v5.py`,
wyniki `data/results/featgen/soft_v5/`, `data/results/base/base-2.0/`). Instrukcja
`TRILEVELOPTTRADER_BASE25_SOFT_CE_CV_GENERATORS_V5_20261114.md` v1 (zgoda użytkownika 2026-11-14). Zezwala na nowy
feature-fit i zastępuje sprzeczne zakazy poprzednich zadań (np. „metryka soft NOT_PERFORMED”, „bez feature-fit”)
wyłącznie w zakresie implementacji, próby wrażliwości i pilota; definicje Oracle'ów, target engineering, księgowość i
dane bez zmian; bez Studentów, replayów strategii i handlu; zamknięte kampanie Studentów nie są wznawiane.

- **Decyzje użytkownika**: BASE25 = 15 kolumn `base-1.0` + dokładnie 10 HTF (`ln(C/O)`, `ln(H/L)` ostatniej zamkniętej
  świecy 5m/15m/1h/4h/1D), bez lagów i innych kolumn; target = pełny miękki rozkład FLAT/LONG/SHORT, strata CE,
  przyrost ponad bieżący BASE+; start od BASE25 (stare zestawy v4 nie przechodzą); domyślnie 2 pełne przejścia, BASE+
  narasta; osobne study na nauczyciela × generację × generator × BASE+; **CV zastępuje ranking i confirm** (bez veta,
  bez wyboru inną metryką); przesunięcia walidacji w score; sprawdzamy wrażliwość na pojemność drzew.
- **Wartości startowe `implementation_planning_default_20261114`** (jawne, wersjonowane, nie optimum; zmiana tylko
  configiem kolejnej kampanii, nigdy w trakcie study): 5 foldów expanding na 6 blokach po 111 972 min, 3 przesunięcia
  na fold (10–90% walidacji, kołowo w foldzie), sumy CE, EMPTY_ADD = 0, TPE seed 37 / 32 startowe / partie 8, pilot
  2 × 2 × 9 × 64, wrażliwość głębokości {2, 3, 4}, korekta 8 drzew / gł. 3 / 32 biny, F0 150 rund / gł. 4 / 64 biny.
- `score = s_0 − max(0, s_1, s_2, s_3)`, `s_j = (L_control − L_j)/L_control` z sum CE po walidacjach pięciu foldów;
  D_XZ dopasowane raz na nieprzesuniętym train, przesunięcia tylko Z w bloku walidacji. Tryb
  `fixed_teacher_feature_cv_v1`: nauczyciel pełnego developmentu (`label_dependency_end` 2026-08-01), bez targetów
  foldowych. Nie dodawać trzeciej generacji, confirm, bramek per fold, p-value ani wcześniejszego stopu.
- Stara ścieżka v4 (`metric4`…`campaign4`, `featgen.data`, `base-1.0`, `soft_guard`) bez zmian; wyniki v4 i v5
  nieporównywalne bezpośrednio.
- Pełna kampania 216 × 2 × 9 = 3888 study: tylko przygotowany plan `PREPARED_NOT_RUN`; start wyłącznie jawną przyszłą
  decyzją (`-Family -PlanFile`). Nie mieszać COMPLETE eksportu 216 targetów z ukończeniem 3888 study.

## Rodzina 216 miękkich nauczycieli (2026-11-13) — soft = dalszy kierunek nadzoru

Kontrakt [docs/soft_oracle_family_contract.md](docs/soft_oracle_family_contract.md)
(`configs/soft_oracle_family_v1.json`, protokół `soft_oracle_family_v1`, kod `src/trilevel_v1/target_eng/family.py` +
`soft_targets.py` (loader) + `family_report.py`, strażnik `src/trilevel_v1/featgen/soft_guard.py`, skrypt
`scripts/run_soft_oracle_family.ps1`, testy `tests/test_soft_oracle_family.py`, wyniki
`data/results/target_engineering/soft_oracle_family_v1/family_20261113/`). Instrukcja
`TRILEVELOPTTRADER_SOFT_ORACLE_FAMILY_216_20261113.md` v1 (zgoda użytkownika 2026-11-13).

- **Zatwierdzona siatka**: 24 źródła (f, h_min) refitu × τ ∈ {0,0003; 0,001; 0,003} × W ∈ {5; 15; 30} = 216 (bez
  f0_h0, bez W = 0). **τ i W to nasze decyzje planistyczne** — nie stałe teoretyczne, nie wynik strojenia, nie optimum
  (`tuned = false`, `selected_optimum = false`); nie wybierać zwycięzcy z wykresów / entropii / udziału soft.
- **Kierunek generator cech → Student korzysta z targetów soft** (`soft_position_probabilities`); hard = źródło,
  archiwum, diagnostyka. Nie wracać automatycznie do hard przy braku obsługi soft i nie pytać ponownie o hard vs soft.
- Semantyka TE v2 bez zmian (jedno `joint_inference` na konfigurację, jawne τ, ±W); osobny tryb rodziny
  (`APPROVED_FAMILY`); jednopunktowy strażnik `run.py` zostaje. f / h_min / K tylko wybierają ścieżkę źródła.
- Odczyt wyłącznie przez `target_eng/soft_targets.load(id, label_dependency_end=...)`: q float32 (N, 3), bez
  argmax / int64 / fallbacku do hard / Q; pełny eksport developmentu nigdy jako targety treningu kończącego się
  wcześniej (fold = osobny artefakt na prefiksie, nie liczony przy odczycie); holdout odmawiany. `signature()` do
  kluczy przyszłych etapów.
- Stara metryka generatora (adv-sq na przewagach Q) **nie jest zmigrowana**; legacy `featgen.data.load_targets`
  odmawia soft (`soft_guard`, poza hashowanymi modułami score v4). Nowej straty / metryki nie wybierać samodzielnie.
- Bez treningów, feature-fit, nowych (f, h_min), Q, holdoutu, refitów i eksportów foldów w tym zadaniu.
- **Wynik (kod `106ae8c`, raport [reports/soft_oracle_family_216_20261113.md](reports/soft_oracle_family_216_20261113.md))**:
  **216/216 COMPLETE** (214 computed, 2 reused bez zmian plików, 0 blocked), źródła 24/24 bez ponownego solve,
  odczyt loaderem 216/216, centralne reużycia bitowo zgodne z przeliczeniem, maks. błąd masy ρ / q 6,5e-11; eksport
  198 s, 3,2 GB, 4,55 GiB. Loader READY; migracja metryki generatora NOT_PERFORMED_IN_THIS_SCOPE. Udział miękkich
  minut liczyć progiem max q < 1 − 1e-6 (próg TE v2 1e-12 leży poniżej tolerancji masy i liczy zaokrąglenia).
  Stop: dalsze etapy (metryka soft generatora, artefakty foldów, treningi) wymagają osobnego zadania.

## Kontynuacja v2: rekonstrukcja hard i porównanie sparowane (2026-11-13) — ZAKOŃCZONE

Kontrakt §10–§16 [docs/student_soft_target_pilot_contract.md](docs/student_soft_target_pilot_contract.md)
(`configs/student_soft_target_paired_v2.json`, protokół `student_soft_target_paired_v2`, kod
`src/trilevel_v1/students/market_only/soft_paired.py` + `paired_metrics.py` + `soft_paired_report.py`, skrypt
`scripts/run_student_soft_target_paired.ps1`, testy `tests/test_student_soft_target_paired.py`). Instrukcja
`TRILEVELOPTTRADER_SOFT_TARGET_STUDENT_PILOT_20261113.md` **wersja 2** (zgoda użytkownika 2026-11-13).

- **Nowa zgoda**: 18 modeli hard od zera (f0.25_h0 × 9 do epoki 2, funl_h0 × 9 do epoki 3 = 45 fold-epok), horyzont
  LR 15 (osobno od liczby wykonanych epok), dawne y / wejścia / receptura / seed 37, bez nowego stoppingu. Zastępuje
  „0 hard fitów” pilotażu v1 tylko w tym zakresie (w etapie v1 tamten zakaz obowiązywał).
- 0 fitów soft (checkpointy soft tylko inferowane); porównanie A (dawna reguła: hard 2 / 3 vs soft 5 / 2) i B
  (ta sama epoka); q_val `evaluation_only` po zamrożeniu predykcji; wykonawca i ledger bez zmian; ciągły score v2
  wykonanych harmonogramów. Bez refitu, holdoutu, solvera / Q, nowych Oracle'ów / τ / okien / progów.
- **Wynik (commit kodu `aa4fec9`, raport
  [reports/student_soft_target_paired_comparison_20261113.md](reports/student_soft_target_paired_comparison_20261113.md))**:
  rekonstrukcja **REPRODUCED 18/18** (wszystkie metryki 45 fold-epok i ślad treningu identyczne; wagi starego runu
  NOT_AVAILABLE), 99 predykcji, q_val 18/18. funl_h0: soft lepszy w A i B (J 9/9 w A, 8/9 w B; KL / D_B / A
  9/9; mniej zmian, recall niżej), G/doba +0,026 (9/9), ale oba ramiona tracą ≈ cały kapitał. f0.25_h0: zysk J w A
  wynika z liczby epok (B: soft gorszy 6/9), soft traci więcej PnL (7/9). Stop: dalsze kroki wymagają nowej zgody.

## Pilotaż Studentów soft vs hard (2026-11-13) — ZAKOŃCZONE

Kontrakt: [docs/student_soft_target_pilot_contract.md](docs/student_soft_target_pilot_contract.md)
(`configs/student_soft_target_pilot_v1.json`, protokół `student_soft_target_pilot_v1`, kod
`src/trilevel_v1/students/market_only/soft_pilot.py` + `soft_pilot_report.py`, target soft w `train.py` / `es.py`
(`TrainData(target_kind=SOFT)`, `target_loss_rows`), `FoldModel(epoch_weights=True)`, skrypt
`scripts/run_student_soft_target_pilot.ps1`, testy `tests/test_student_soft_target_pilot.py`, raport
[reports/student_soft_target_pilot_20261113.md](reports/student_soft_target_pilot_20261113.md), wyniki
`data/results/students/soft_target_pilot/pilot_20261113/`). Instrukcja `TRILEVELOPTTRADER_SOFT_TARGET_STUDENT_PILOT_20261113.md` v1.

- Zatwierdzony zakres: f0.25_h0 i funl_h0 × 9 foldów expanding = **18 modeli soft** (pułap 270 fold-epok), GRU W16 L
  bez zmian receptury, wspólny stopping 9 foldów per Oracle na dotychczasowym J (twarda referencja walidacji). Hard
  baseline tylko z cache `refit_20261112`; 0 hard fitów, bez końcowego refitu i holdoutu (`validate_scope` odmawia innego).
- Etykiety soft **osobno na fold** (joint v2 na własnej referencji treningowej i rynku [historia, train_end));
  eksportu pełnego developmentu nie ciąć na foldy. τ = 0,001 i ±15 = nasze decyzje planistyczne (nie strojone).
- q float32 (N, 3) bez int64 / argmax; one-hot q = hard CE. Model wybranej wspólnej epoki = `epE_model.pt`
  (`last.pt` to stan wznowienia). Artefakt hard innej epoki / indywidualny best / model całego developmentu nigdy nie
  zastępuje brakującego → status NOT_AVAILABLE, nie zero.
- **Wynik: treningi COMPLETE (18/18, commit kodu `7cb61bd`, 117 fold-epok, 19 min), porównanie J COMPLETE,
  ekonomia hard NOT_AVAILABLE** (kalibracja hard zapisała tylko `last.pt` epoki 5 / 6). funl_h0: J soft niższe w 9/9
  foldach (śr. −0,0127, mniej zmian pozycji); f0.25_h0: śr. −0,0056, kierunek 5/4, więcej zmian w 8/9. Soft traci
  PnL we wszystkich 18 blokach (funl ≈ cały kapitał w opłatach). Stop: dodatkowe hard fity (≈ 45 fold-epok do
  uzupełnienia ekonomii hard), refit, holdout, inne Oracle'e, zmiana τ wymagają nowej decyzji użytkownika.

## Target engineering — miękkie targety pozycji (2026-11-13) — v2: wspólny rozkład, etykiety WYEKSPORTOWANE

Kontrakt: [docs/target_engineering_soft_position_contract.md](docs/target_engineering_soft_position_contract.md)
(`configs/target_engineering_soft_position_v1.json` wersja 2.0, protokół `target_engineering_soft_position_v2`, kod
`src/trilevel_v1/target_eng/` z `joint_shift.py`, skrypt `scripts/run_target_engineering.ps1`, testy
`tests/test_target_engineering_joint.py` + `tests/test_target_engineering_soft_position.py`, raport
[reports/target_engineering_soft_position_joint_20261113.md](reports/target_engineering_soft_position_joint_20261113.md),
wyniki `data/results/target_engineering/soft_position_v2/`). Instrukcja
`TRILEVELOPTTRADER_TARGET_ENGINEERING_SOFT_POSITION_20261113.md` wersja 2.

- **Rejestr decyzji planistycznych (zatwierdzone przez użytkownika 2026-11-13)**: τ = 0,001 (log zmiany wyniku),
  wspólne dla wszystkich Oracle'ów (`common_fixed`), `tuned: false` — **nasza jawna decyzja planistyczna, nie stała
  teoretyczna, nie wynik danych, nie optimum**; zmiana tylko po uzgodnieniu (nowy klucz). ±15 min = robocze założenie
  planistyczne. Kolizje = wspólny rozkład po uporządkowanych przesunięciach (forward–backward). Graniczny funding =
  niekorzystna kolejność (`funding_boundary_adverse_order_v2`). Nie pytać ponownie o te trzy; nie stroić τ, nie
  normalizować profili per Oracle / zdarzenie, nie dobierać osobnych τ.
- `run.validate_decisions` porównuje config z zatwierdzonym zapisem; rozbieżność / brak pola = odmowa (exit 2), bez
  zastępczej skali. Kernele dostają τ jawnie.
- Polityka `continuous_shift_score_v2`: min(−s·F, 0) na każdej granicy transakcji (obciążenie księgowane, wpływ nie),
  odwrócenie = jedna płatność strony płacącej jej q (stara przed nowym sizingiem, nowa po); wpływy podczas trzymania ze
  znakiem; minuty settlementu i okno taryfy dostępne, gorsza z dwóch taryf; mtm_v2; bez lotów. v1 zachowana historycznie.
- Rodzina: kolejność i rodzaje zmian źródła, T_1 < … < T_M, domeny ±15 z danych (bez dawnych ORDER_CONFLICT, bez masek
  K / h_min / ε); źródło musi być członkiem rodziny (inaczej błąd). P ∝ exp((G − G_src)/τ); marginały i q z
  forward–backward (log-space, float64, suma po wszystkich harmonogramach, nie Viterbi), q nieujemne z konstrukcji.
- **Wynik: eksport COMPLETE dla f0.25_h0 i funl_h0** (development, wszystkie wiersze [0, L) z `in_support`); funl_h0
  inferencja 1,21 s rozgrzana, cały eksport 4,9 s (cache Numby). Target engineering nie dostaje f / K / h_min / ε /
  konta / masek; Student nadal tylko `forward(x)`, waga minuty 1, soft CE bez wygładzania.
- **Granica**: bez treningu, nowej kampanii Studentów, wyboru Oracle'i, feature-fit, solvera / Q i holdoutu. Przyszły
  eksperyment (Oracle'e, foldy, epoki, budżet, kryterium) wymaga osobnego uzgodnienia. Historyczne runy (etykiety,
  modele, predykcje, `frozen_manifest`, `market.horizon`, solver, replay) bez zmian.
- Historia etapu v1 (`d55a216`): surowe profile pojedynczych przesunięć w `soft_position_v1/raw_profiles` — nie są
  finalnym targetem (`run --profiles-v1` odtwarza).

## Studenci per Oracle — kalibracja epok, refit i holdout (2026-11-13) — ZAKOŃCZONE

Kontrakt: [docs/student_family_refit_contract.md](docs/student_family_refit_contract.md)
(`configs/student_family_refit_v1.json`, protokół `student_family_refit_v1`, kod `src/trilevel_v1/students/market_only/`
`family_refit.py` (faza A) / `family_eval.py` (faza B), skrypt `scripts/run_student_family_refit.ps1`, testy
`tests/test_student_family_refit.py`, raport [reports/students_per_oracle_refit_holdout_20261112.md](reports/students_per_oracle_refit_holdout_20261112.md)
+ tabela `.json` / `.csv`, wyniki `data/results/students/family_refit/refit_20261112/`). Instrukcja
`TRILEVELOPTTRADER_STUDENTS_PER_ORACLE_REFIT_HOLDOUT_20261112.md` (v1): GRU W16 L domyślnym Studentem wszystkich Oracle'i.

- Zakres: 24 Oracle'e rejestru `v1/40994b2729a1` + kontrola `f0_h0` jako CONST_FLAT (bez sieci). Na Oracle'a: wspólna
  liczba epok z 9 foldów expanding (średnia J 9 modeli tej samej epoki, ES min / patience 3 / min_delta 0 / pułap 15,
  remis → wcześniejsza; nie średnia najlepszych epok foldów), jeden nowy fit na całym developmencie na dokładnie E
  epokach (horyzont LR 15 bez ściskania), zamrożenie (`frozen_manifest.json` raz), potem holdout: predykcje z sha
  przed wykonawcą, J surowe i wykonane, PnL mtm_v2, ekonomia referencji.
- Faza A nie czyta holdoutu; faza B odmawia bez manifestu i nie zmienia modeli / epok / parametrów. Bez wyszukiwania
  architektur, rozmiarów, seedów, targetów, cech, parametrów Oracle'i, Pareto i strojenia po holdoucie.
- **Wynik: COMPLETE (24/24 + kontrola, commit kodu `45e4351`, faza A 12 h 32 min, faza B 3 min)**. J holdoutu ≈ J
  kalibracji (|Δ| ≤ 0,04; f4_h120 0,7755); **wszyscy 24 Studenci tracą PnL** (najlepszy f0.25_h0 −2 854 USDC z 10 000;
  14/24 kończy < 100 USDC) przez nadmiar zmian pozycji (6–26× więcej niż referencja u rzadkich Oracle'i, opłaty ≈ cały
  kapitał). f4_h120: 0,7738386 = wspólna epoka 1, 0,7724665 = średnia najlepszych epok foldów (porównanie) — różne
  statystyki. Holdout był oglądany, cechy wybrane na developmencie z walidacjami — nigdy ślepy / niezależny.
  Kampania zatrzymana; nie wznawiać, nie stroić i nie rozszerzać bez nowej decyzji użytkownika.

## Student z rynku — expanding window i audyt wydajności (2026-11-12, wersja 4) — NADRZĘDNE

Kontrakt: [docs/student_expanding_performance_contract.md](docs/student_expanding_performance_contract.md)
(`configs/student_expanding_v1.json`, protokół `student_expanding_v1`, kod `src/trilevel_v1/students/market_only/`
`folds.py` / `es.py` / `expanding.py` / `profile_es.py` / `plan_es.py`, skrypt `scripts/run_student_expanding.ps1`,
raporty [reports/student_training_performance_20261112.md](reports/student_training_performance_20261112.md),
[reports/student_expanding_plan_20261112.md](reports/student_expanding_plan_20261112.md), wyniki
`data/results/students/expanding/`). Zastępuje w protokole `market_only_position_v1` (sekcja poniżej): wybór
modelu / checkpointu na holdoucie, checkpointy 3/6/12, okna 256/1024, plan 20/83 fitów i automatyczny etap rodziny.

- **Czysty Student z rynku**: `forward(x)` tylko okno rynku; żadnego parametru ani stanu Oracle'a (f, h_min, K, ε,
  sloty, budżet, id), konta, pozycji, equity, czasu w pozycji ani poprzednich predykcji. Oracle daje tylko etykiety i
  referencje walidacji; f / h_min / K czyta wyłącznie strona nauczyciela (`expanding.fold_reference`).
- **Expanding tylko w developmencie** (2025-04-21 10:48 … 2026-08-01): stały początek, rosnący koniec treningu,
  walidacja po treningu; liczba foldów wynika z reguły (initial / validation / step / reszta), nie jest zadawana.
  Referencja treningowa foldu zna przyszłość tylko do końca treningu foldu; walidacyjna — osobno na bloku od FLAT;
  scaler / imputer na wierszach uczących foldu; każdy fold od zera.
- **Okna 16 / 32 / 64** dla TCN / GRU / TRANSFORMER (jedna minuta = jeden token), MLP = 1 wiersz (kontrola). Nie
  przywracać 256/1024 i nie dokładać architektur.
- **Wybór i early stopping według walidacji** (J = 0,5·L_position + 0,5·(1 − F1_TOL5), pełny blok po każdej epoce,
  odtwarzane najlepsze wagi); PnL nie jest kryterium. Agregacja: średnia J po foldach.
- **Holdout dopiero po zamrożeniu modelu** i osobnej zgodzie; był oglądany — nigdy niezależny / ślepy.
- **Brak replik losowych** (seed 37) i **samodzielnego rozszerzania siatki**; foldy, rozmiary, patience / min_delta /
  max_epochs i budżet zatwierdza użytkownik (ogólne `approval` w configu; bez niego `--compare` całej siatki odmawia).
- **Etap 1 zatwierdzony (2026-11-12, instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE1_EXPANDING_20261112.md`)**: tylko
  MLP W1 / TCN W16 / GRU W16 / TRANSFORMER W16, rozmiar L, 9 foldów (180d / 30d / 30d, `end_anchored`), stopping
  patience 3 / min_delta 0 / max_epochs 15 → 36 fitów (`-Stage1`, `stages.stage1`, `expanding.STAGE_ALLOWED`). Zgoda
  etapu 1 nie otwiera ogólnego `--compare`; etapy 2–4, W32/W64, S, refit, holdout, PnL i rodzina wymagają nowej zgody.
  Po raporcie etapu 1 stop. **Wynik: etap 1 COMPLETE (36/36, commit kodu `1d97ac8`)** — lider tylko tych czterech
  konfiguracji GRU W16 L (śr. J 0,7725); raport [reports/student_expanding_stage1_20261112.md](reports/student_expanding_stage1_20261112.md).
  Nie wznawiać i nie rozszerzać bez nowej zgody.
- **Etap 2 zatwierdzony (2026-11-12, instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE2_EXPANDING_20261112.md`)**: tylko
  TCN / GRU / TRANSFORMER W32, rozmiar L, te same 9 foldów i stopping → 27 nowych fitów (`-Stage2`, `stages.stage2`,
  `STAGE_ALLOWED["stage2"]`, wymaga COMPLETE etapu 1); MLP / W16 tylko odczytane z etapu 1 (wspólna tabela 7
  konfiguracji / 63 par, `comparison_joint.json`, kontrakt §12). Bez zmian LR / regularyzacji / lossu / reguł
  wykonawczych. Etap 3, W64, S, refit, holdout, PnL i rodzina wymagają nowej zgody; po raporcie etapu 2 stop.
  **Wynik: etap 2 COMPLETE (27/27, commit kodu `30f3c4e`, referencje 18/18 z cache)** — lider 7 konfiguracji nadal
  GRU W16 L (śr. J 0,7724665), GRU W32 L 0,772853; W32 obniża średnie J tylko w TCN; raport
  [reports/student_expanding_stage2_20261112.md](reports/student_expanding_stage2_20261112.md). Nie wznawiać i nie
  rozszerzać bez nowej zgody.
- **Etap 3 zatwierdzony (2026-11-12, instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE3_EXPANDING_20261112.md`)**: tylko
  TCN / GRU W64, rozmiar L, te same 9 foldów i stopping → 18 nowych fitów (`-Stage3`, `stages.stage3`,
  `STAGE_ALLOWED["stage3"]`, wymaga COMPLETE etapów 1 i 2 przez `STAGE_PREREQ`). **Bez wspólnego zestawienia**,
  rankingu 9 konfiguracji i analizy W16/W32/W64 — podsumowanie całego porównania dopiero na końcu. TRANSFORMER W64 =
  etap 4 (zablokowany); S, refit, holdout, PnL i rodzina wymagają nowej zgody; po notatce etapu 3 stop.
  **Wynik: etap 3 COMPLETE (18/18, commit kodu `9daf7ba`, referencje 18/18 z cache, 44 min)** — średnie J: TCN W64 L
  0,7838463, GRU W64 L 0,7741524; notatka [reports/student_expanding_stage3_20261112.md](reports/student_expanding_stage3_20261112.md).
  Nie wznawiać i nie rozszerzać bez nowej zgody.
- **Etap 4 i końcowe podsumowanie zatwierdzone (2026-11-12, instrukcja `TRILEVELOPTTRADER_STUDENT_STAGE4_EXPANDING_20261112.md`)**:
  tylko TRANSFORMER W64 L × te same 9 foldów → 9 nowych fitów (`-Stage4`, `stages.stage4`, `STAGE_ALLOWED["stage4"]`,
  wymaga COMPLETE etapów 1–3), potem końcowe zestawienie z jawnych źródeł `STAGE_FINAL` (etapy 1–4, 10 konfiguracji /
  90 par, `comparison_final.json`, `selected_recipe.json`, ponowienie bez fitów: `-Final`; kontrakt §14). Zwycięzca =
  najniższe średnie J (reguła bez zmian); to wybór receptury, nie model końcowy. Refit, holdout, PnL, S i rodzina
  wymagają nowej zgody; po raporcie stop.
  **Wynik: etap 4 COMPLETE (9/9, commit kodu `8019b42`, referencje 18/18 z cache, 1 h 16 min); porównanie zakończone
  (10 konfiguracji / 90 par)** — zwycięzca wg reguły **GRU W16 L** (śr. J 0,7724665; 2. GRU W32 L 0,7728532;
  TRANSFORMER W64 L 0,7786233); podsumowanie [reports/student_expanding_summary_20261112.md](reports/student_expanding_summary_20261112.md),
  receptura `compare/stage4_20261112/selected_recipe.json` (nie model końcowy). Kampania zatrzymana; nie wznawiać.
- **Profilowanie i kosztorys przed dużym runem**; nie uruchamiać referencji CPU równolegle z treningiem GPU bez
  pomiaru (pętla treningu jest ograniczona wydawaniem kerneli z CPU — raport wydajności).
- **Stara automatyczna ścieżka zatrzymana**: run `8edf60dd31d5` (`STOPPED.json`), etapy `--first / --compare / --refs
  / --family` protokołu `market_only_position_v1` odmawiają startu; jego wyniki są historyczne.

## Student — wejścia wyłącznie rynkowe (2026-11-12) — protokół `market_only_position_v1` (wybór na holdoucie WYCOFANY)

Kontrakt: [docs/student_market_only_contract.md](docs/student_market_only_contract.md)
(`configs/student_market_only_20261112.json`, protokół `market_only_position_v1`, kod `src/trilevel_v1/students/market_only/`,
skrypt `scripts/run_student_market_only.ps1`, raport [reports/student_market_only_repair_20261112.md](reports/student_market_only_repair_20261112.md),
wyniki `data/results/students/market_only/<run_id>/`). Zastępuje w całości protokół z 2026-11-11.

- **Żaden parametr ani stan Oracle'a nie jest wejściem, parametrem ani ograniczeniem Studenta**: f, h_min, K, ε,
  zużycie slotów, pozostały czas / budżet, tempo budżetu, id Oracle'a, pozycja / akcje / konto nauczyciela, maski
  legalności i osiągalności, forced KEEP, Q / optimum. Student nie dostaje też własnego konta ani własnej poprzedniej
  predykcji. Oracle daje tylko etykiety i referencje oceny.
- **Predykcja z samego rynku**: `predict(model, X)` dla całego szeregu, zapis score + strony z sha przed ledgerem;
  stan wykonawcy nie wraca do modelu. Trainer / predictor / wykonawca nie przyjmują obiektu Oracle'a, K, h_min ani
  kontekstu (TypeError, testy `tests/test_student_market_only.py`).
- **Brak dziedziczenia ograniczeń**: wykonawca Studenta bez budżetu otwarć, minimalnego holdu i masek nauczyciela (ani
  K_student = K_oracle, ani „praktycznie nieskończony” budżet zależny od Oracle'a); zostają realne zasady wykonania i
  księgowania mtm_v2.
- **Jeden fit na konfigurację** (stały RNG 37; bez seedów, wyboru losowań i ensemble); trening = cały development
  po rozgrzewce, wszystkie minuty (także wymuszony KEEP nauczyciela), waga 1, zwykła CE po trzech klasach.
- ~~Wybór modelu według J holdoutu~~ — **wycofane 2026-11-12** (sekcja expanding powyżej); PnL tylko raportowany.
  Holdout był oglądany — nigdy niezależny / ślepy. Oceny i preferencje decyzji (dawne T2 / T3) wstrzymane bez nowej definicji zadania.
- Sekcje poniżej z kontekstem konta Studenta, maskami i ograniczeniami K / h_min Studenta (Prości Studenci v1, v2, L2
  własne stany, pilot targetów, ostatni test M1, Mocni Studenci neuronowi) **dotyczą wyłącznie dawnych runów**; ich
  wyniki zostają historyczne, nie są wznawiane ani przenoszone jako zwycięzcy.

## Oracle V1 i Studenci (trwałe zasady)

Kontrakt: [docs/oracle_v1_contract.md](docs/oracle_v1_contract.md) (`configs/oracle_v1.json`, `configs/oracle_population.json`).

- „Oracle” = offline generator targetów z przyszłości; nie cenowy oracle Hyperliquid (ten jest tylko źródłem ceny fundingu). Rozróżniaj w nazwach i raportach.
- Każdy Oracle ma własny feature-fit i własnego Studenta. Nie kopiuj wyfitowanych cech jednego Oracle'a do innego; wspólne są tylko RAW, mały BASE, kontrakt, kalendarz i reguły oceny.
- Wybór Oracle'a: front Pareto (hindsight X, causalny Student Y) i zamrożona reguła kolana; nie greedy i nie na jednym wspólnym zestawie cech. Brak ukończonego pipeline'u to status, nie zero.
- Cechy rynkowe zachowują przyczynowość. Etykiety Studenta pochodzą ze wspólnej ścieżki Oracle’a zgodnie z nadrzędną regułą na początku pliku. Test końcowy tylko z zamrożonego wyboru, raz.
- Jedna wspólna księgowość: replay (`trilevel_v1/replay.py`) na sprawdzonych elementach etapu 4; bez konkurencyjnego ledgeru dla Oracle'a czy Studenta.
- q stałe wewnątrz transakcji; 1× tylko przy wejściu (po opłacie i zaokrągleniu); bez dokładania, częściowego zamykania i redukcji po dryfie; ponowne wejście tą samą stroną na tym samym open zabronione.
- Uczciwe statusy solvera: `EXACT` tylko z uzasadnieniem i testem pełnego przeglądu; przybliżenia (beam, kwantyzacja q, przycinanie) jawnie jako `APPROXIMATE` z parametrami i luką.
- Nie przywracaj naprawy 88 płaskich świec bez nowej decyzji użytkownika; używaj oryginalnych świec.

## Rodzina Oracle (f, h_min, epsilon) — obecny zakres (2026-11-04)

Kontrakt: [docs/oracle_family_contract.md](docs/oracle_family_contract.md) (`configs/oracle_family.json`). Zastępuje zakres wykonawczy instrukcji Oracle V1 Pareto; wyniki V1 (populacja, Pareto, test) są historyczne.

- Oracle zna całą przyszłość do końca analizowanego okresu (bez sztucznego H i kroczących okien); chunk/segment obliczeń jest techniczny.
- Rodzina: f = maks. budżet otwarć `K = floor(f·D)` (odwrócenie = jedno otwarcie; `unlimited` osobnym trybem), h_min = minimalny czas utrzymania w rzeczywistym czasie (także na końcu okresu), epsilon = dopuszczalna strata końcowego kapitału względem optimum E* **tej samej pary** (K, h_min); jednostka epsilon to konwencja pilota, nie decyzja użytkownika.
- K i h_min działają w optymalizacji (warstwowy dokładny DP), nie przez przycinanie ścieżki unlimited; punkty poza budżetem obliczeń mają status `BOUNDS_ONLY`, nigdy „optimum”.
- Epsilon (bieżąca jednostka `relative_log_growth_v2`, `configs/oracle_epsilon_v2.json`): `G = log(E_terminal) − log(E_initial)` (E_initial początku okresu, także w stanach ze środka), `G_min = (1−ε)·G*` tej samej pary, `0 ≤ ε ≤ 1`, akcja dopuszczalna ⇔ legalna i `Q_log_T(s,a) ≥ G_min`; G_min stałe dla ścieżki, nie odnawiać ε przy decyzji ani po odstępstwie. Progi w logarytmach (bez `exp(G*)`). G* = 0 → próg 0 (degeneracja, bez dzielenia); G* < 0 to błąd referencji. `BOUNDS_ONLY`: próg = przedział `[(1−ε)L*, (1−ε)U*]`, statusy ACCEPTED/REJECTED/UNRESOLVED, nigdy L* jako optimum. Stara jednostka `terminal_equity_fraction_v1` (`E ≥ (1−ε)E*`, commit `473d0e6`) jest historyczna: zawsze zapisuj `epsilon_semantics`, nie utożsamiaj starego ε z nowym i nie zmieniaj starych artefaktów w miejscu. Świadków i ścieżki z audytu Q zawsze przez replay.
- Studenci, ML, cechy (poza BASE — patrz sekcja BASE), ESN, RL, progi wykonania i wybór docelowych (f, h_min, ε) czekają na osobne uzgodnienie z użytkownikiem — nie wdrażać ich samodzielnie.

## Targety Oracle'ów — oceny akcji (2026-11-04)

Kontrakt: [docs/oracle_action_targets_contract.md](docs/oracle_action_targets_contract.md) (`configs/oracle_action_targets.json`, raport `reports/oracle_action_targets.md`).

- Target to **względna ocena akcji**, nie lista transakcji: dla każdej minuty, Oracle'a i okresu `target_delta_log(t,a) = Q_log(t,a) − Q_log(t,KEEP)` (KEEP = 0), przy stanie konta z referencji tego Oracle'a (`state_source = oracle_reference`) i optymalnej dalszej grze do końca okresu (ten sam budżet K całego okresu, h_min, kontrakt). Akcje KEEP / CLOSE / TO_LONG / TO_SHORT; nielegalne, granice i braki obliczeń mają powód/status i null — nigdy 0.
- Pełne pokrycie (cały szereg × rejestr × oba okresy, `--stage check` na wszystkich wierszach) ma osobny status od audytu próbki (153 wiersze rodziny); próbka nie zastępuje danych.
- ε v2 (`relative_log_growth_v2`) nie zmienia Q ani targetu: maska ε = `Q_log ≥ (1−ε)·G*`, bez kopii danych per ε.
- Dokładne Q liczy `oracle_bnb` (przycinane przeszukiwanie w arytmetyce solvera z granicami z relaksacji `oracle_relaxed`); nie wywoływać `oracle_budget.action_values` per minutę.
- Stan 2026-11-08: **COMPLETE** — 50/50 partycji (42 bazowe niezmienione, f16/f32 uzupełnione, f64/f97.4 nowe z dokładnymi referencjami), zero ERROR/PENDING, `final_manifest.json` / `final_checks.json` w `data/results/oracle_targets/v1/`. Etap Oracle'ów zamknięty; nie uruchamiać ponownie generatora ani uzupełnienia bez decyzji użytkownika. Wznowienie braków (gdyby powstały): `scripts/run_oracle_targets_fill_missing.ps1`.
- Zakaz samodzielnego przechodzenia do ML, Studentów, feature-fit i łączenia targetów z cechami pozostaje (BASE wdrożony osobną instrukcją, sekcja poniżej).

## BASE — wspólne cechy historii i live (2026-11-08)

Kontrakt: [docs/base_features_contract.md](docs/base_features_contract.md) (`configs/base_features.json`, raport `reports/base_features_history_live.md`, skrypt `scripts/run_base_features.ps1`).

- BASE ma 11 zamrożonych cech rdzenia i jawnie wersjonowane rozszerzenia po audycie historii/live. Jest wspólny i niezależny od Oracle’a. Wzory oraz stan są zgodne w batch i incremental; dane historyczne liczymy raz na wersję, nowe minuty przyrostowo. Pięć odrzuconych pól jakości danych nie jest wejściem modelu. Obowiązuje wyłącznie informacja dostępna w chwili decyzji. Obecny etap kończy się na BASE; generatory parametryczne, feature-fit i Studenci wymagają osobnego uzgodnienia. Kontrakt: `docs/base_features_contract.md`.
- `base-1.0`: rozszerzenia włączone `log_trade_count_1m`, `taker_imbalance_1m`, `last_known_funding_rate`, `time_to_next_funding_seconds`; `perp_oracle_log_basis` niewłączony (audyt/probe). Zmiana wzoru, wejścia, jednostki, czasu dostępności lub listy rozszerzeń = nowa `schema_version`; nie nadpisuj starych artefaktów w miejscu.
- Jedna implementacja wzorów: kernel `_candle_kernel` (Numba) dla batch i `BaseState.update_closed_candle`; kalendarz z czasu decyzji (`calendar`). Nie twórz drugiej definicji cech dla live lub historii.
- Świeca live = agregacja publicznego `trades` (ten sam zbiór transakcji co świece historyczne); kanał `candle` tylko do porównań (OHLC API pomija likwidacje). Zatwierdzonej minuty nie nadpisuje się; późne dane = zalogowana korekta.

## Generatory cech v4 — score_v4, koszty, kolejność, optymalizatory (2026-11-09; zastępuje sprzeczne części v3)

Kontrakt i **trwałe zasady**: [docs/feature_generators_contract.md](docs/feature_generators_contract.md) (§1, §11–§14
podstawa metryki, §18–§24 v4; `configs/feature_generators.json` v4.0, zamrożona kopia v3 `configs/feature_generators_v3.json`;
kod `src/trilevel_v1/featgen/` `metric4`/`eval4`/`opt4`/`study4`/`cost4`/`compare4`/`controls4`/`search4`/`report4`;
start `scripts/run_feature_selection.ps1` bez argumentów; raporty [reports/feature_generators_v4.md](reports/feature_generators_v4.md),
[koszty](reports/feature_generators_v4_costs.md), [optymalizatory](reports/feature_generators_v4_optimizers.md), eksport
`reports/featgen_v4_export/`; karty średnich `reports/feature_generators_ma_changes.md`).

- Każdy generator: przyczynowy, jawny stan od **stałego początku akumulacji**, batch = porcje = pojedyncze świece
  bitowo, zapis/odczyt stanu, live kontynuuje stan. Długa pamięć (EMA/KAMA/VIDYA/VP/RP `all`…) nie jest powodem
  odrzucenia. VP/RP: **jedna konfiguracja = 4 horyzonty źródła** (short/medium/long/all, własne stany, `all` bez
  zaniku), przyjmowana w całości (VP 4 × (2·nb + 3), RP 28 kolumn).
- Wynik dla optymalizatora (zatwierdzony): **score_v4 = s0 − max(0, s1, s2, s3)** — s0 = score v3 całego zestawu,
  s1..s3 = ten sam zestaw przesunięty wspólnie o trzy stałe odległości (≥ 10% n, ziarno z Oracle, danych, BASE+,
  etapu), własna korekta kandydata na każdym wariancie, F0 i kontrola wspólne; ujemne zachowane, bez premii.
  Generator raz na konfigurację; wszystkie cztery oceny zawsze. Potwierdzenie: blok `confirm` z trzema innymi
  przesunięciami, nie wraca do optymalizatora. Przyjęcie robocze: score_v4 > 0 i potwierdzenie > 0 (`ACCEPTED_V4`).
  Replik B = 39 / p_emp / α 0,05 nie używać jako domyślnego warunku. score_v4 to nie p-value ani wynik Studenta.
- Metryka (zatwierdzona, bez zmian od v3): strata `adv-sq-minute-1.0`, F0 `hist_gbdt` na R, korekty D_X / D_XZ (8 drzew,
  głębokość 3, 32 biny) na C, score na V. Szybka ścieżka v4 jest bitowo równa v3 (test). Zmiana parametrów metryki =
  nowa wersja; nie zmieniać jej razem z badaniem optymalizatorów.
- Selekcja per Oracle **sekwencyjna**: S = BASE, kontekst C osobno, jeden generator naraz, nowe study na generator,
  cały zestaw albo pominięcie. **Kolejność = zmierzony koszt pełnej oceny v4, od najwolniejszego** (także VP/RP;
  `fit_v4.order`), budżet per generator z czasu T / koszt (warianty 10/30/60 min; końcowe T niewybrane).
- Optymalizatory: losowe + perturbacje, TPE (Optuna 5.0.0), GA (pymoo MixedVariableGA ze źródła) na tym samym
  score_v4, przestrzeni, kanonizacji i przesunięciach; rekomendacja per generator w raporcie i `fit_v4.methods`.
  Deterministyczne, wznawialne w połowie partii i w trakcie czterech wariantów. Bez nowych klas optymalizatorów przed
  decyzją użytkownika. Pełne porównanie **wstrzymane** przez użytkownika (2026-11-09); mniejszy plan
  `comparison_v4.reduced_plan` (`compare4 --reduced`, 3 study równolegle) uruchamiać dopiero po decyzji. Stan i
  pomiary wydajności: `reports/feature_generators_v4_status_20261109.md` (GPU zmierzone: bez zysku, sumy
  niepowtarzalne).
- Sekwencyjny fit (`featgen/search4.py`) w kampanii 25 Oracle'i — **upoważniony 2026-11-09**, sekcja poniżej
  (historycznie: wcześniej wymagał decyzji użytkownika).
- Holdout = **2026-08-01 … teraz**: nie czytać, nie przesuwać, nie zmieniać nazwy. Etap czyta tylko `calibration` i
  dane < 2026-08-01 (blokada w `featgen/data.py`). Wyniki z odczytem holdoutu (pilot 2026-11-08) nie obowiązują.
- Studenci, wybór docelowych (f, h_min, ε), progi wykonania i handel nadal wymagają osobnej decyzji użytkownika.

## Kampania zestawów cech per Oracle (2026-11-09) — upoważniona

Kontrakt §25 ([docs/feature_generators_contract.md](docs/feature_generators_contract.md)); config `fit_v4.campaign`;
kod `featgen/campaign4.py` (+ `search4`/`study4`); wynik `data/results/featgen/v4/campaigns/<campaign_id>/`.

- Kampania 24 Oracle'i rejestru targetów + kontrola `f0_h0` (BASE, bez wyszukiwania) jest **upoważniona**: wielogodzinne
  obliczenia, wznawianie po przerwach, commit/push kodu, configu, specyfikacji i małych raportów. Nie pytać ponownie.
- **Budżety konkretne i stałe** (unikalne poprawne oceny): RP 170, VP 320, ADX 630, MACD 1000, CHAIKIN 1180, KC 1200,
  BB 1200, STOCH 1290, MA 1460. Bez zmian zależnie od wyników, bez wcześniejszego końca, bez nowych seedów/rund.
- **Sampler wybrany: TPE** (nastawy bez zmian). Nie wracać do porównań samplerów.
- **Zasoby dobierane dla najkrótszego czasu całego zadania** (CPU/GPU/RAM), nie według historycznych 8 workerów; zasoby
  zapisywane osobno od planu i nie zmieniają propozycji ani wyników. Szybsza arytmetyka (`hist-f32`) tylko z weryfikacją
  zwycięzcy etapu w `cpu-f64` i decyzją na float64; w kampanii zmierzona jako wolniejsza w całości (powtórki etapów) →
  kampania w `cpu-f64`.
- Długie obliczenia uruchamiane z sesji w tle: wyłączyć EcoQoS procesu (`campaign4.high_qos()`), inaczej Windows
  ogranicza je do rdzeni E (~48% CPU, 2–3× wolniej).
- Nie edytować modułów score v4 pod działającą kampanią (hash w planie); zmiana = nowy plan/campaign_id.

## Wykonanie v4: precyzja, sprzęt, krótkie porównania (2026-11-09)

Raport: [reports/feature_generators_v4_short_test_20261109.md](reports/feature_generators_v4_short_test_20261109.md);
config `execution_precision`, `comparison_v4.short_test`; pomiar `featgen/prec4.py`.

- Precyzję dobieramy **osobno** dla cech, stanu i metryki: targety/przewagi Q, stany średnich i profili, strata i score
  w float64; kody binów uint8; macierze cech i robocze gradienty/histogramy można zmienić tylko po sprawdzeniu
  tolerancji technicznej `1e-5 + 1e-3·|ref|` (s0..s3, score_v4), masek NaN i braku odwróceń rankingu. Wariant o innej
  arytmetyce ma własny `exec_id` i zakres wyników (`StageMetric4.set_exec`); nie mieszać go z historią float64.
  Domyślnie `cpu-f64`; `hist-f32` zwalidowane (1,044×), float32 cech odrzucone (przesuwa kody binów).
- Priorytetem jest rzeczywisty czas **całego zadania** przy użyciu CPU, GPU i RAM; mniejsza pamięć nie jest celem
  samym w sobie. GPU tylko po pomiarze całego etapu z transferami i przepustowości względem współbieżnego CPU
  (histogram GPU zmierzony: wolniejszy w przepustowości, nieużywany).
- Małe porównanie ma zapisany zakres i limit czasu **przed startem** (`plan.json`), sterownik zatrzymuje się po limicie
  (checkpoint, bez automatycznego wznawiania i bez rozszerzania na inne generatory/Oracle'e/seedy/budżety/BASE+).
  `compare4` bez argumentów nic nie uruchamia; `--short` = jedyny tryb rutynowy porównań; kroki `optional` planu
  reduced tylko jawnie (`--include-optional` / `--step N`); plan reduced i pełne porównanie wymagają decyzji
  użytkownika (to nie dotyczy upoważnionej kampanii zestawów cech).

## Generatory cech v3 (2026-11-09) — HISTORYCZNE w części akceptacji / kolejności / optymalizatora

Kontrakt §10–§17; config `configs/feature_generators_v3.json`; raporty `reports/feature_generators_tpe_v3_pilot.md`,
`reports/feature_generators_metric_v3_controls.md`. Zastąpione przez v4: akceptacja p_emp z B = 39, kolejność z VP/RP
na końcu, TPE jako jedyny optymalizator, równy budżet 128. Obowiązują nadal: metryka (§11–§14), całe zestawy, VP/RP
cztery horyzonty, holdout.

## Prości Studenci v1 i pierwszy front Pareto (2026-11-10) — upoważnione

Kontrakt: [docs/simple_students_contract.md](docs/simple_students_contract.md) (`configs/simple_students_v1.json`, kod
`src/trilevel_v1/students/`, skrypt `scripts/run_simple_students.ps1`, raport
[reports/simple_students_v1_20261110.md](reports/simple_students_v1_20261110.md), wyniki
`data/results/students/v1/<run_id>/`). W zakresie tego zadania zastępuje wcześniejsze zakazy Studentów i otwierania
holdoutu (sekcje Rodzina / Targety / Generatory v4 powyżej zostają jako historia pozostałych etapów).

- Student jest **odrębny od metryki generatorów**; generatorów teraz **nie dopasowujemy** ani nie wybieramy ponownie
  (zamrożone zestawy kampanii `d511f4fafd7e`, stany kontynuowane z końca development, bez resetu 1 sierpnia).
- Miesięczna rozgrzewka (43 200 minut od 2025-03-22 10:48) liczy cechy, ale **nie trafia do treningu**; trening =
  **cały pozostały development** do 2026-08-01 (bloki metryki generatorów nie ograniczają treningu), targety tylko z
  partycji `calibration`.
- Trzy stałe konfiguracje (Ridge, LightGBM 7 i 15 liści) × BASE / BASE+ własnych cech Oracle'a; bez HPO, progów i
  early stopping; każdy Oracle ma własne cechy i modele.
- W replayu kontekst (kierunek, hold, budżet) pochodzi **wyłącznie z własnego konta Studenta**; wspólna księgowość
  `replay.py`; X = dokładne optimum (K_eval, h_min) na samym okresie oceny.
- Okres 2026-08-01 … 2026-11-03 **odczytany za jawną zgodą użytkownika** do porównania prostych Studentów; późniejszy
  test końcowy na tych danych jest dozwolony, ale nie jest niezależny ani „nigdy nieoglądany” — zawsze tak go opisuj.
- Nie przechodzić samodzielnie do większych modeli, HPO, nowych Oracle'i, ponownego fitu cech ani handlu live.

## Studenci v2 — wycena MTM i pilot uczenia (2026-11-10) — upoważnione

Kontrakt: [docs/simple_students_v2_contract.md](docs/simple_students_v2_contract.md) (`configs/simple_students_v2_pilot.json`,
kod `src/trilevel_v1/students/{v2common,revalue,teacher,soft,pilot,report_v2,v2run}.py`, skrypt
`scripts/run_students_v2.ps1`, raport [reports/simple_students_v2_pilot_20261110.md](reports/simple_students_v2_pilot_20261110.md),
wyniki `data/results/students/v2/<run_id>/`). Zastępuje sprzeczne zapisy Prostych Studentów v1 (wymuszone zamknięcie
terminalne, blokada wejść przy końcu, zakaz stanów Studenta w zakresie etapu C).

- **Nigdy nie zamykaj pozycji tylko z powodu końca testu, foldu, pliku lub chunka.** Semantyka `mtm_v2`: koniec
  zakresu = wycena (close[L], dotychczasowy proxy mark), nie fill; `PnL_net = realized + unrealized − opłaty
  faktycznie zapłacone + funding`, bez hipotetycznej opłaty wyjścia. h_min wiąże tylko rzeczywiste zamknięcia /
  odwrócenia; otwarcie nie musi zdążyć z h_min przed końcem. Raportuj otwarcia, rzeczywiste zamknięcia i pozycję
  otwartą na T osobno. Ten sam terminal w DP Oracle'a, Q, granicach, świadkach i przycinaniu (`terminal="mtm_v2"`
  w `oracle_budget.prepare` / `replay`); stare artefakty `close_v1` są historyczne i nie zmieniają znaczenia.
- Główne kryterium = PnL netto na okresie oceny; loss / accuracy / liczba transakcji to diagnostyka.
- Okres 2026-08-01 … 2026-11-03 użyty ponownie za zgodą użytkownika (v1 i v2); późniejszy test na nim nie jest
  niezależny — zawsze tak go opisuj. Trening i zapytania Oracle'a kończą przyszłość przed 2026-08-01.
- Pilot: tylko `f0.5_h0`, `f4_h120`, `f16_h0`, BASE+; nauczyciel B ≤ 2 h / 32 GB łącznie (zegar trwały, watchdog);
  etap C tylko wg zamrożonej reguły mediany pi0 − L2 > 0 i w limitach (2 rundy, 10 tys. stanów / Oracle / rundę,
  2 h / 32 GB). Osiągnięty limit nie jest ponownie otwierany. Bez całej rodziny DAgger, większych modeli, HPO,
  nowych generatorów, ponownego fitu cech i handlu live bez nowej decyzji użytkownika.

## L2 uczony również na własnych stanach — pilot 30 min (2026-11-11) — upoważnione

Kontrakt: [docs/l2_own_states_contract.md](docs/l2_own_states_contract.md) (`configs/l2_own_states_pilot.json`, kod
`src/trilevel_v1/students/ownstates.py` + `report_own.py`, skrypt `scripts/run_l2_own_states.ps1`, raport
[reports/l2_own_states_pilot_20261111.md](reports/l2_own_states_pilot_20261111.md), wyniki
`data/results/students/l2_own_states/<run_id>/`). Dotyczy tylko tego runu; historia v1 / v2 i zgody na ponowne użycie
holdoutu bez zmian.

- Własne stany Studenta są **dozwolone w tym pilocie**: jedna runda, `f0.5_h0` i `f4_h120` (BASE+), do 1000 stanów na
  Oracle'a, wyceny KEEP i wszystkich legalnych działań z rzeczywistego konta Studenta (bez `Q_ref = G*`).
- **L2 pozostaje L2**: ten sam LightGBM-15, target A = Q_log(a) − Q_log(KEEP), cechy, kontekst i polityka; jedyna
  zmiana = dodane własne stany z wagami 50 / 50 (w_H = 0,5/k, w_S = 0,5·N_H/N_S/k). Bez HPO, progów, pi0, nowych cech.
- Stara bramka C v2 (B kompletne i pi0 > L2) **nie obowiązuje** dla tego runu; wyczerpany limit B v2 i brakujące f16
  nie są otwierane.
- Limity **trwałe**: 1800 s produkcyjnie i 32 GB drzewa procesów łącznie, 900 s / Oracle (pierwszy nie zabiera czasu
  drugiemu), 2000 stanów, 6000 prób; zegar kumulowany, nigdy nie otwierany ponownie; zmiana kodu / configu po
  zamrożeniu planu = nowy run (bez nowego budżetu bez decyzji użytkownika).
- Priorytet: PnL netto holdoutu w `mtm_v2` (bez wymuszonego zamknięcia na końcu). Holdout ponownie użyty za zgodą —
  wynik nie jest niezależnym testem. Dalsze rundy, nowe modele i domykanie f16 poza zakresem.

## Pilot targetów: imitacja Oracle'a — 45 min (2026-11-11) — upoważnione

Kontrakt: [docs/student_target_pilot_contract.md](docs/student_target_pilot_contract.md)
(`configs/student_target_pilot_20261111.json`, kod `src/trilevel_v1/students/tp_{exec,metrics,labels,models,run,report}.py`,
skrypt `scripts/run_student_target_pilot.ps1`, raport [reports/student_target_pilot_20261111.md](reports/student_target_pilot_20261111.md),
wyniki `data/results/students/target_pilot/<run_id>/`). Dotyczy tylko tego pilota; pozostałe kontrakty bez zmian.

- **Główne kryterium tego pilota: imitacja** istniejącego Oracle'a na własnym replayu Studenta,
  `J = 0,5·L_position + 0,5·(1 − F1_TOL5)`; PnL tylko raportowany (nie wybiera konfiguracji, bramek ani checkpointu).
- Oracle zna całą przyszłość i zakłada idealną kontynuację — to obowiązująca definicja nauczyciela. Bez zmian f, h_min,
  K, referencji, kosztów, danych, feature-fit, `mtm_v2`, okresów; bez kroczącego Oracle'a, siatki decyzji i nowego ε.
- Zamrożona macierz: M1 pozycja, M2 ranking akcji, M3 następne zdarzenie (oba Oracle'e), M4 koszt zwlekania + kontrola i
  M5 trajektoria + kontrola (tylko f0.5_h0), obok zapisanego L2. Wspólny wykonawca (`tp_exec`) i jeden moduł metryk.
- Limit 2700 s / 32 GiB całego drzewa procesów, kumulowany, nigdy nie otwierany ponownie; etapy ze stałymi limitami.
  Holdout ponownie użyty za zgodą — porównanie na oglądanym okresie, nie niezależny test.
- Nie rozszerzać zwycięzcy na rodzinę, nie robić kolejnych rund wag / progów, nowego feature-fit ani handlu live bez
  nowej decyzji użytkownika.

## Ostatni test M1 z kolumną budżetu (2026-11-11) — upoważniony, zamyka serię targetów / imitacji

Kontrakt: [docs/student_position_budget_final_contract.md](docs/student_position_budget_final_contract.md)
(`configs/student_position_budget_final_20261111.json`, kod `src/trilevel_v1/students/pb_final.py` + tryb modelu w
`tp_exec`, skrypt `scripts/run_student_position_budget_final.ps1`, raport
[reports/student_position_budget_final_20261111.md](reports/student_position_budget_final_20261111.md), wyniki
`data/results/students/position_budget_final/<run_id>/`).

- **Nadrzędne ograniczenie:** to był ostatni test serii targetów / imitacji. Seria jest **zamknięta niezależnie od
  wyniku** — bez kolejnych ablation, wag, progów, HPO, własnych stanów, większych modeli, rozszerzenia na rodzinę ani
  nowego pilota w tym kierunku bez nowej decyzji użytkownika. Wynik dodatni też nie upoważnia do dalszej kampanii.
- Zakres: dokładnie dwa fity `M1_POSITION_BUDGET` (M1 + jedna kolumna `ctx_budget_rate` z własnego konta), zapisane
  M1 / L2 jako kontrole bez ponownego fitu, zero zapytań do Oracle'a.
- **Korekta użytkownika:** koszt ograniczamy małym zakresem, nie arbitralnym przerwaniem po N minutach — bez
  globalnych limitów minut, limitów etapów i prób; zegar / limity poprzedniego pilota nie są przenoszone, run
  `b686c9f350af` nie jest otwierany. Obsługa realnych błędów i atomowe checkpointy zostają.
- Okres 2026-08-01…2026-11-03 ponownie użyty za zgodą — porównanie na oglądanym okresie, nie niezależny test.

## Mocni Studenci neuronowi f4_h120 (2026-11-11) — HISTORYCZNE (protokół zależny od konta / ograniczeń nauczyciela)

> `COMPLETE_NO_SIGNAL` ocenia tylko dawny protokół (kontekst konta w głowie, maski osiągalności, wsparcie bez
> wymuszonego KEEP, wykonanie z K / h_min). Nie ocenia wersji rynkowej `market_only_position_v1`; jej ranking
> architektur nie jest przenoszony.

Kontrakt: [docs/neural_students_contract.md](docs/neural_students_contract.md)
(`configs/neural_students_f4_h120_20261111.json`, kod `src/trilevel_v1/students/neural/`, skrypt
`scripts/run_neural_students.ps1`, osobne środowisko `.venv-nn` + `requirements-nn.lock.txt`, raport
[reports/neural_students_f4_h120_20261111.md](reports/neural_students_f4_h120_20261111.md), wyniki
`data/results/students/neural_f4_h120/<campaign_id>/`).

- Seria targetów / imitacji (`CLOSED_NO_REPAIR`, b686c9f350af, b804298894fa) **pozostaje zamknięta**; ta kampania ma
  osobne upoważnienie użytkownika i nie wznawia tamtych runów ani zegarów. Tamte ograniczenia (dwa fity, zakaz
  większych modeli) nie blokują tej kampanii.
- Dokładny zakres: jeden Oracle **f4_h120**; MLP (L = 1), TCN / GRU / PATCH_TRANSFORMER (L = 64 / 256 / 1024), rozmiary
  S ≈ 0,5 mln i L ≈ 2 mln, targety T1_POSITION / T2_ADVANTAGE / T3_SOFT_PREFERENCE (τ = 1); skończona siatka 60 fitów
  selekcyjnych + 36 końcowych (12 par × seedy 37–39) + 4 LightGBM-15. Bez HPO, nowych okien / rodzin / rozmiarów /
  temperatur, ensemble, DAgger, RL, innych Oracle'i, frontu Pareto i handlu live.
- Encoder widzi tylko przyczynową historię rynku (zamrożony BASE+ f4_h120); kontekst konta trafia do głowy — w
  treningu ze stanu referencji, w każdym replayu wyłącznie z własnych wcześniejszych działań Studenta.
- Oddzielne referencje: selekcja do 2026-06-01 (nowa, K 1742, nowa tabela Q), walidacja 2026-06-01…08-01 (nowa,
  K 244), calibration i benchmark z v2 (K 1986 / 376). Nigdy prefiks referencji znającej późniejszą przyszłość.
- Modele końcowe trenowane od zera na całym developmencie (do 2026-08-01) z zamrożoną konfiguracją i numerem
  checkpointu wybranym w etapie A na walidacji (J, nigdy PnL); wybór zapisany z sha przed benchmarkiem.
- Benchmark 2026-08-01…11-03 był oglądany — porównanie, nie ślepy holdout; walidacja jest rozwojowa (BASE+ wybrany na
  developmencie obejmującym czerwiec / lipiec). Zawsze tak opisywać.
- Brak arbitralnego limitu minut i automatycznego zabijania poprawnego treningu; zakaz dopisywania prób po wynikach.
  Status końcowy (`COMPLETE_WITH_SIGNAL` / `COMPLETE_NO_SIGNAL` / `TECHNICAL_INCOMPLETE`) nie rozszerza kampanii.
- **Wynik (2026-11-12): kampania `c4d3541dc211` ZAKOŃCZONA, `COMPLETE_NO_SIGNAL`** (96/96 fitów, 180 checkpointów,
  wybór zamrożony sha `9f74f5fb…` przed benchmarkiem). Główny kandydat T2 / GRU L256 S: mediana J benchmarku 0,8181 wobec
  kontroli LightGBM-15 T1 0,8288 (< 0,02). Duże T1 TCN / transformer zapamiętują development (J in-sample ≈ 0,001–0,15),
  bez przeniesienia. Nie wznawiać, nie dopisywać fitów ani nie rozszerzać bez nowej decyzji użytkownika.
- Poprawka kodu po zamrożeniu planu tylko jako udokumentowana poprawka (`plan_amendments.json`: klucze from/to, pliki,
  powód) i wyłącznie gdy nie może zmienić policzonej wartości; inaczej nowy campaign_id. Długi trening uruchamiać
  odłączony od sesji; wznowienie z `last.pt` po restarcie systemu.


## Zapis i retencja artefaktów (2026-11-16)

- Nowe duże tabele: Parquet + Zstd przez `hlhist.io.atomic_write_parquet`; floaty bezstratnie byte-stream split. Nie eksportować tych samych danych równolegle do CSV/JSON/NPY.
- Nowe cache tablic: kompresowany NPZ przez `hlhist.array_cache.write_npz`, atomowo, bez pickle i bez zmiany dtype/precyzji. Nie dodawać `np.savez` bez kompresji; strażnik AST w `tests/test_perf_policy.py`.
- F0 bieżącej v5 jest cache'em odtwarzalnym. Po trwałym checkpointcie zmieniającym BASE+ usunąć stary F0; po COMPLETE usunąć ostatni. Przy ENOSPC pominąć wyłącznie zapis opcjonalnego cache'u, nigdy checkpointu/wyniku/modelu.
- Nie kasować źródeł rynku, targetów, wyników, wag, ledgerów ani cech wskazanych przez modele. `scripts/clean_storage.ps1` audytuje jawnie wymienione odtwarzalne cache'e; `-Apply` wymaga zatrzymanych procesów projektu.
- Małe JSON-y konfiguracyjne/audytowe pozostają czytelne. Nieskompresowane mmap solvera są tylko buforem roboczym, nie trwałym archiwum. Zamrożone ścieżki historyczne mają wyjątki w `docs/performance_exceptions.md`.
