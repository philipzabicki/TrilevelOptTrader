# Meta-study: dziewięciofoldowy cel studenta v3

Instrukcja: [trilevel_ninefold_v3_instruction.md](trilevel_ninefold_v3_instruction.md).
Późniejsza decyzja użytkownika 2026-11-17 zastępuje oczekiwanie na koniec starego pilota:
nie wznawiać go; wybrać pięć konfiguracji z obecnych 37 ukończonych prób.
Worktree `TrilevelOptTrader-ninefold`, gałąź `study/nine-fold-v3`, czysty początek
`4fa74567cdcdc6e517371a45ca1282b384bb4818`. Nie modyfikować starego study w miejscu.

## Izolacja i start

Protokół `trilevel_ninefold_student_v3`, katalog `data/results/trilevel/trilevel_ninefold_student_v3`.
Nowe `plan.json`, `trials.json`, `optuna.db`, `student_selection.json`. `source_pilot.json` zawiera
kopię źródłowego ledgeru, ranking i SHA oryginału oraz pięć wybranych unikalnych parametrów.
Ranking źródła: malejący aktywny Y studenta, potem rosnący numer próby. f/tau mają pełne float.hex,
unlimited pozostaje odrębnym trybem. Stare wyniki są wyłącznie dokumentacją pochodzenia.

Nowe t00–t04 = pełne ponowne oceny parametrów pilota. t05–t09 = pięć unikalnych losowań
`Optuna.RandomSampler(seed=37)` z dotychczasowej przestrzeni przez `space.suggest`, z wykluczeniem
konfiguracji pilota i wzajemnych duplikatów. To techniczny generator uzgodnionego random, bez LHS
i perturbacji. Propozycje zapisane w planie przed oceną. Od t10 (jedenasta propozycja) jednocelowy TPE:
dziesięć nowych obserwacji, n_startup_trials=0, dotychczasowy seed `SeedSequence([37,7301,number])`.
Funkcja propozycji odtwarza study z ledgeru; DB idempotentnie odzwierciedla nowe ukończone wyniki.
Przyznany budżet = 10 pełnych ocen. Dalszy budżet = null, po starcie t10 zostaje PENDING.
Ukończenie startu nie oznacza zakończenia całego wyszukiwania.

## Selekcja

Jedna zwykła v5 od BASE25 na Oracle’a. Dotychczasowy soft score, dziewięć wewnętrznych foldów v5,
BASE+ narasta, osobne study per generator/generację/BASE+. Jeden zestaw dla dziewięciu GRU.
Dwa sekwencyjne przejścia; bez dziewięciu pełnych selekcji.

| Generator | Waga | Przydział przy 1024 |
| --- | ---: | ---: |
| RP | 170 | 21 |
| VP | 320 | 39 |
| ADX | 630 | 76 |
| MACD | 1000 | 121 |
| CHAIKIN | 1180 | 143 |
| KC | 1200 | 146 |
| BB | 1200 | 145 |
| STOCH | 1290 | 156 |
| MA | 1460 | 177 |

Suma wag 8450. Podłoga `(total*weight)//8450`, reszty `(total*weight)%8450`, pozostałe jednostki
według malejących reszt ze stabilną kolejnością tabeli. Wyłącznie integer arithmetic.
2048 poprawnych unikalnych ocen na trial, wliczając zero/ujemne; błędy/duplikaty i EMPTY_ADD poza budżetem.
Startup 32 mieści się w przydziale, partie 8 mogą kończyć się częściowo. Istniejący `select5.Sequence`
obsługuje mapę budżetów i koniec wewnątrz partii; rozszerzony jest adapter `extopt.features`.
Historyczny wariant scalar zachowuje znaczenie.

## Kalendarz i modele

Dokładnie `meta.calendar(common.folds(cfg))`. Początek treningu wszystkich foldów 2025-04-21 10:48 UTC;
historia dla cech od 2025-03-22 10:48 UTC. Przedziały [start, end).

| Fold | Koniec treningu / początek walidacji UTC | Koniec walidacji UTC |
| --- | --- | --- |
| 0 | 2025-10-05 00:00 | 2025-11-04 00:00 |
| 1 | 2025-11-04 00:00 | 2025-12-04 00:00 |
| 2 | 2025-12-04 00:00 | 2026-01-03 00:00 |
| 3 | 2026-01-03 00:00 | 2026-02-02 00:00 |
| 4 | 2026-02-02 00:00 | 2026-03-04 00:00 |
| 5 | 2026-03-04 00:00 | 2026-04-03 00:00 |
| 6 | 2026-04-03 00:00 | 2026-05-03 00:00 |
| 7 | 2026-05-03 00:00 | 2026-06-02 00:00 |
| 8 | 2026-06-02 00:00 | 2026-07-02 00:00 |

GRU W16 L, soft CE, przepis i CUDA bez zmian. Własne preprocessing/model/optimizer/RNG każdego foldu,
istniejące `FoldModel`/`common_loop`. Średnie J tej samej epoki, min, patience=3, min_delta=0,
max_epochs=15; remis wcześniejszą epoką. Checkpoint każdej epoki poprzedza last.pt.
Po wyborze wspólnej epoki każdy model wczytuje jej checkpoint z kontrolą sygnatury/epoki;
J odtworzonego modelu musi dokładnie równać się zapisanemu J tej epoki. Bez wyboru epok po ekonomii.
Końcowy refit i lipcowy replay nie są wykonywane. Holdout od 2026-08-01 poza study.

## Ekonomia i cel

Każda walidacja: osobny Student od FLAT/10000 USDC, dotychczasowy wykonawca bez K/h_min nauczyciela,
prowizje, funding i terminal mtm_v2. Predykcje atomowo przed replayem, hash przed/po; niezależna
kontrola replayu wszystkich dziewięciu zapisanych predykcji przed COMPLETE. Oracle porównawczy używa
referencji potrzebnych już do kalibracji; nie jest celem ani kryterium rankingu.

`g_k=log(E_final_k/10000)`, `Y=sum(g_k)/9`, maksymalizacja. `expm1(Y)` to geometryczny średni zwrot
dziewięciu osobnych rachunków, nigdy PnL jednego rachunku. Suma ich PnL oznaczona osobno.
Zero końcowego equity daje -inf (bez epsilon); ujemne/NaN/+inf są błędem kontraktu, nie zerem.
Wszystkie dziewięć wyników, daty, epoka, zestaw cech, equity0 i kontrole muszą się zgadzać.
Brak foldu blokuje COMPLETE. Raport niezależnie przelicza agregat z kapitałów.
Ranking malejąco po Y, remisy rosnącym numerem triala.

To strojenie na developmencie ze świadomie zaakceptowanym współdzieleniem walidacji do ES i celu.
Nie jest niezależnym testem całej procedury selekcji ani generalizacji.

## Wznowienie, zasoby i artefakty

Plan sprawdza hashe configów/silników, wersje, dane, seedy, kalendarz i budżety. Zgodne referencje/kolumny
współdzielone tylko przez pełne istniejące klucze. Nowe selekcje/modele/obserwacje w osobnym study.
Selekcja, epoki, krzywe J, wybrana epoka, preprocessing, predykcje, replaye, wyniki i agregat atomowe.
Restart wykorzystuje zgodne checkpointy; baza Optuny odbudowywana z ledgeru bez podwójnego tell.
Polars/NumPy/Numba, istniejąca pula konfiguracja/fold i jeden proces GPU; bez nowego frameworka.
Duże dane, wagi i predykcje poza Git. Małe wyniki i raport w `reports/trilevel_ninefold_v3/`.

Polecenia `scripts/run_trilevel_ninefold.ps1`: `-Plan` zamraża, `-Status` czyta, bez opcji start/wznowienie v3,
`-Continue N` przyznaje dodatkowy budżet (grant nie jest idempotentny), `-Report` odtwarza raport.

## Kontynuacja około czterech godzin (2026-11-17)

Użytkownik upoważnił dalsze oceny TPE na około 4 h. Na podstawie rzeczywistej sesji startowej
10 168,537 s / 10 ocen przyznajemy 14 kolejnych pełnych ocen: szacunek 14 235,952 s = 3 h 57 min 16 s.
Łączny ledgerowy budżet 24; t10–t23 oceniane sekwencyjnie po wynikach poprzedników, t24 PENDING.
Wyznaczenie liczby ocen to przeliczenie uzgodnionego czasu po zmierzonym koszcie. Czas jest orientacyjny;
nie przerywamy modelu/foldu po upływie czterech godzin. Bez zmian zamrożonego planu, silników i parametrów.

`-Status` używa osobnego, czytelnego widoku: jedna tabela rankingu, procenty i krótki postęp bieżącej
próby. `-Status -Trial t05` pokazuje pełne parametry i dziewięć foldów tylko wskazanej próby.
Widok jest wyłącznie odczytem; nie skanuje historii ukończonych study generatorów ani nie importuje Torch.

Kolejna zgoda użytkownika 2026-11-17, po ukończeniu 24/24: kolejne około cztery godziny.
Poprzednie 14 ocen zajęło 19 439,478 s, średnio 1388,534 s na ocenę. Przyznajemy zatem
10 nowych pełnych ocen TPE (szacunek 13 885,341 s = 3 h 51 min 25 s), łącznie 34:
t24–t33, następna t34 PENDING. Bez zmian zamrożonych parametrów i silników; czas orientacyjny.

Po ukończeniu 34/34 użytkownik 2026-11-17 wyraźnie doprecyzował następny grant: cztery kolejne
triale. Wykonać t34–t37 w dotychczasowym jednocelowym TPE, razem 38 pełnych ocen, a t38 zapisać
PENDING. Przyznane są cztery oceny, nie czterogodzinny limit. Plan i silniki pozostają bez zmian.

2026-11-18 użytkownik przyznał osiem następnych triali po ukończeniu 38/38. Wykonać t38–t45,
łącznie 46 pełnych ocen w tej samej historii jednocelowego TPE, po czym pozostawić t46 PENDING.
Zmienia się wyłącznie grant w ledgerze; plan, seedy, parametry procedury i silniki pozostają zamrożone.

Kolejna decyzja 2026-11-18 po ukończeniu 46/46: cztery kolejne triale TPE, t46–t49,
łącznie 50 pełnych ocen. Po wyczerpaniu grantu t50 pozostaje PENDING. Bez zmian planu i silników.

Następna zgoda 2026-11-18 po ukończeniu 50/50: osiem kolejnych ocen TPE, t50–t57,
łącznie 58, następna t58 PENDING. Zmiana wyłącznie budżetu w ledgerze.

Techniczna relokacja magazynu 2026-11-18: przy 9,3 GB wolnego na D: ukończony katalog `teachers`
przeniesiono na `C:/Users/philipz/TrilevelOptTrader-data/trilevel_ninefold_student_v3/teachers`.
Pod dotychczasową ścieżką pozostaje junction. Każdy plik sprawdzany SHA-256 przed usunięciem redundantnej
kopii na D:, bez utraty artefaktów. Koordynator nie działa podczas przenosin; blokada chroni katalog.
Ścieżki logiczne, zawartość i klucze cache pozostają identyczne. Pełny manifest w katalogu wyników
`storage_relocation_20261118.json`; małe podsumowanie w raporcie. Nie zmieniono zamrożonego planu.
