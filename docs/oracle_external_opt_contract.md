# Kontrakt: zewnętrzny optymalizator parametrów Oracle'a (oracle_external_opt_v1_1)

Stan: **COMPLETE, 8/8 ocen, 72/72 foldów**, 2026-11-15. Dziewiąta propozycja pozostaje PENDING bez oceny.
Raport [reports/oracle_external_opt_20261115.md](../reports/oracle_external_opt_20261115.md),
audyt `scripts/audit_oracle_external_opt.py`, plan i małe artefakty `reports/oracle_external_opt/`.
Instrukcja `TRILEVELOPTTRADER_ZEWNETRZNA_OPTYMALIZACJA_ORACLE.md`. Config
[`configs/oracle_external_opt_v1_1.json`](../configs/oracle_external_opt_v1_1.json) (przed wynikami poprawionego
protokołu; osiem parametrów jest identycznych z planem pierwotnym zamrożonym przed jakimkolwiek wynikiem).
Kod `src/trilevel_v1/extopt/` (`space.py`, `common.py`, `teacher.py`, `features.py`, `student.py`,
`run.py`, `report.py`). Skrypt `scripts/run_oracle_external_opt.ps1`. Testy `tests/test_oracle_external_opt.py`.
Wyniki `data/results/extopt/<run_label>/` (poza gitem), małe tabele i raport w `reports/`.

**Korekta 2026-11-15:** v1 jest TECHNICAL_INVALID. Hash całego developmentu wpływał na RNG selekcji cech:
przyszły wiersz 326232 zmienił seed study z 900447157 na 2900459635 mimo identycznego treningu. Zwykła v5
otrzymuje teraz tylko tablice dostępne do końca treningu zewnętrznego foldu, także dla fingerprintów, study
i przesunięć. Po zamrożeniu decyzji kolumny są rozszerzane do końca walidacji; znany prefiks jest sprawdzany
dokładnie. Sama v5 (`select5`, `metric5`, `gbdt5`) nie została zmieniona. Wycofane 2 próby / 21 foldów nie są
obserwacjami nowej Optuny. Zachowano osiem pierwotnych propozycji i budżety, reużyto 62 poprawne targety oraz
zgodne ścieżki. Dowód i stan: [wycofane wyniki](../reports/oracle_external_opt_invalid_20261115.md).

## 1. Zakres i pochodzenie ustawień

Optymalizator sam zadaje parametry nauczyciela (`f`, `h_min`, `τ`, `W`). Dla każdej propozycji system liczy dokładną
ścieżkę Oracle'a, miękkie targety, dobiera cechy zwykłą v5, uczy Studenta i ocenia na wspólnej walidacji ekonomię
Oracle'a (X) i Studenta (Y). Budżet pierwszego uruchomienia: **8 pełnych ocen**; dziewiąta propozycja jest tworzona
z wyników i zapisywana jako oczekująca.

| Rodzaj | Ustawienia |
| --- | --- |
| Uzgodnione z użytkownikiem | cztery parametry, 8 prób startowych, potem wielokryterialny TPE, zwykła v5, cały przepływ oceny, X / Y, wybór przez `pareto.py`, archiwum 216 poza optymalizacją |
| Propozycje instrukcji dla pierwszego przebiegu | granice domen, zarezerwowany wiersz `unlimited`, próbka 8192 / 2048, 64 konfiguracje na study, 3 stałe epoki przy horyzoncie LR 15 — jawne i konfigurowalne, nie strojone, nie optimum |
| Szczegóły wykonania | blok `execution` (zasoby), pozycje `execution_detail` configu; nie zmieniają propozycji samplera |

Archiwum 216 nauczycieli nie jest wejściem: żaden moduł przepływu nie czyta rejestru ani eksportów rodziny (test).
Nauczyciel jest adresowany przez `xo_<sha256 dokładnych parametrów>`; jedyny odczyt rejestru to kontrola, że te
identyfikatory w nim **nie** występują (pomijana, gdy rejestr jest niedostępny). Przedział od 2026-08-01 nie jest
czytany. Definicje Oracle'a, target engineering v2, księgowość i v5 są używane bez zmian.

## 2. Parametry i tożsamość

| Parametr | Domena pierwszego przebiegu | Uwagi |
| --- | --- | --- |
| `f` | tryb `finite`: 0,25 … 64 (log) albo tryb `unlimited` | `K = floor(f · D)` osobno dla długości każdego horyzontu (`oracle_family.K_of`); `unlimited` nie ma liczbowej wartości f |
| `h_min` | 1 … 240 min (całkowite) | jedna reprezentacja: efektywny limit; 0 nie jest używane |
| `τ` | 0,0001 … 0,01 (log) | jednostka kontraktu v2 (`log_growth`) |
| `W` | 1 … 60 min (całkowite) | promień okna przesunięć, `d_min = −W`, `d_max = +W` |

Skończone `f` i `τ` są przechowywane jako dokładne wartości samplera (`float.hex` obok liczby); tożsamość zestawu to
skrót tych zapisów, nie skrócony druk dziesiętny. Rekord, który nie odtwarza się ze swoich zapisów hex, jest odrzucany.

## 3. Propozycje

- **Próby 0–7** — Latin hypercube (`space.lhs_plan`), `numpy default_rng([37, 9101])`. Osie całkowite: uporządkowany
  zbiór dzielony na 8 rozłącznych, możliwie równych grup, jedna wartość z grupy. `τ`: 8 warstw równych w logarytmie.
  `f`: jeden losowo ustalony wiersz dla `unlimited`, pozostałe siedem z siedmiu warstw w logarytmie. Kolumny łączone
  niezależnymi permutacjami. Cały plan jest zapisany w `plan.json` przed pierwszym wynikiem; żadna konfiguracja nie
  jest wymieniana.
- **Od próby 8** — `optuna.samplers.TPESampler`, dwa cele maksymalizowane, `n_startup_trials = 8`, pozostałe
  ustawienia domyślne zainstalowanej wersji (zapisanej w planie). `f` jest sugerowane tylko w trybie `finite`.
- **Determinizm i wznowienie.** Propozycja numer n jest funkcją (prób przekazanych samplerowi w kolejności ledgeru,
  seed): świeże study jest odbudowywane z ledgeru i pytane raz z seedem `SeedSequence([37, 7301, n])`. Propozycja jest
  zapisywana w ledgerze (`trials.json`, zapis atomowy) **przed** obliczeniami i nigdy nie jest losowana ponownie.
  Wyniki trafiają do samplera w kolejności numerów prób; późniejsza próba czeka na wcześniejsze. Trwałe study Optuny
  (`optuna.db`) odwzorowuje przekazane próby; rozbieżność z ledgerem = odmowa.
- Propozycja o tożsamości już ocenionego nauczyciela dostaje jego wynik bez nowej oceny i nie zużywa budżetu.
- Kod sprawdza, że propozycja o numerze ≥ 8 pochodzi z modelu TPE, a nie z losowego rozruchu (inaczej błąd).

## 4. Nauczyciel jednej próby (osobno dla każdego z 9 foldów)

Kalendarz: dziewięć istniejących foldów Studenta (`students/market_only/folds.py`, 180 d / 30 d / 30 d,
`end_anchored`), wspólny dla wszystkich prób; granice, wiersze i liczby minut w `plan.json`.

1. **Ścieżka treningowa**: dokładne optimum `(K, h_min)` na `[początek historii, koniec treningu foldu)` z FLAT /
   10 000 USDC, terminal `mtm_v2` (`oracle_budget.solve_family` przez `students/teacher.reference`, sprawdzone
   replayem). Bez tabel kontrfaktycznych akcji.
2. **Ścieżka walidacyjna**: to samo na bloku `[koniec treningu, koniec walidacji)` z K dla długości bloku.
3. **Cache ścieżek**: klucz = zakres wierszy, faktyczne K albo tryb unlimited, efektywne `h_min`, hash kodu
   nauczyciela, hash danych rynku. `τ` i `W` nie wchodzą do klucza ani do funkcji — X nie może od nich zależeć.
   Nieaktywny budżet: gdy optimum unlimited tego samego zakresu i `h_min` ma ≤ K otwarć, jest optimum dla K (pierwsza
   gałąź `solve_family`) i jest współdzielone.
4. **Miękkie targety**: builder joint v2 (`joint_shift.joint_inference`, `continuous_shift_score_v2`,
   `funding_boundary_adverse_order_v2`) na ścieżce treningowej i rynku `[początek historii, koniec treningu)`, z
   próbkowanymi `τ` i `W`. Kontrole projektu bez zmian tolerancji: bramka eksportu (masa, marginały, float32), źródło
   w swojej domenie, zgodność ze stroną referencji, ostatnia etykieta przed końcem treningu. Etykiety są zapisywane
   w katalogu próby i foldu (`labels/` + manifest z kluczem); zamknięte archiwum nie jest rozszerzane.

## 5. Selekcja cech (zwykła v5)

Silnik bez zmian: `select5.Sequence` / `metric5.Stage` / `gbdt5`, miękka cross-entropy, pięć wewnętrznych foldów
chronologicznych na sześciu blokach, trzy przesunięcia walidacji w score, EMPTY_ADD = 0, własne study TPE na
generator i aktualny BASE+, dwa pełne przejścia w kolejności configu v5, 64 poprawne konfiguracje na study.
Wymieniane są tylko dane, nauczyciel i kalendarz:

- start od naprawionego BASE25 `base-2.1-mc` (naprawa seed 37) i naprawionego OHLCV dla generatorów;
- nauczyciel = miękkie targety tego foldu;
- sześć bloków **wewnątrz** wsparcia treningu zewnętrznego foldu `[koniec rozgrzewki, minuta terminalna ścieżki)`;
  reszta z dzielenia wydłuża pierwszy blok; żadna granica dawnego kalendarza developmentu nie jest kopiowana;
- sprawdzona ścieżka próbkowana: do 8192 wierszy treningu i 2048 walidacji na wewnętrzny fold
  (`featgen.mcmp.make_folds`), te same wiersze dla wszystkich kandydatów; materiał losowania nazywa fold zewnętrzny,
  więc każdy nauczyciel tego foldu dostaje te same indeksy;
- maska: wiersz wsparcia ∧ oryginalnie poprawna świeca 1m ∧ skończone q.

Generatory i BASE25 są przyczynowe od stałego początku historii; v5 otrzymuje tylko prefiks sprzed końca
treningu zewnętrznego foldu. Wartości naprawy dostępnej dopiero po odcięciu są w tym prefiksie nieznane (NaN),
również w hashach. Zestaw wybrany w foldzie służy wyłącznie temu foldowi; rozszerzenie do walidacji następuje
po zamrożeniu wyboru, z porównaniem znanych wartości prefiksu. Bez wariantów
eksperymentalnych v5, dodatkowego veta i filtrowania nauczycieli wartością v5.

## 6. Student

Rynkowy GRU W16 L (szerokość 456, 2 warstwy) ze ścieżki miękkich targetów (`FoldModel`, `TrainData(SOFT)`), blok
`training` configu expanding, seed 37. Wymiar wejścia = liczba kolumn wybranych w foldzie; skaler i imputacja
dopasowane na wierszach treningowych foldu. **3 stałe epoki** przy horyzoncie LR 15 epok, bez walidacji w trakcie
i bez wyboru epoki, architektury ani progu; używane są wagi po trzeciej epoce. Model foldu jest częścią oceny, nie
modelem do wdrożenia.

Dostępność: wiersz decyzji, którego naprawione cechy nie są jeszcze dostępne (`features_available = false`, wnętrze
luki przed naprawą), nie jest wierszem treningowym, a przy predykcji powtarza poprzednią decyzję (FLAT na początku).

## 7. Replay i cele

Na tym samym późniejszym bloku, dwa osobne rachunki od FLAT / 10 000 USDC, wspólna księgowość (`replay.py`,
prowizje, funding, `mtm_v2`): dokładny Oracle `(K bloku, h_min)` oraz Student. Student decyduje z okna rynku;
wykonawca to zwykły wykonawca Studenta (`evaluate.evaluate_prediction`: nieograniczone otwarcia, fizyczny hold 1 min).
Żaden parametr nauczyciela nie trafia do trenera, predyktora ani wykonawcy. Predykcja jest zapisywana z sha256 przed
wykonaniem i sprawdzana po nim.

`X` = średnia z dziewięciu `log(E_koniec / E_start)` Oracle'a, `Y` = ta sama średnia dla Studenta. Bloki to osobne
rachunki. Do TPE trafiają tylko ukończone pary; brak foldu to brak wyniku, nigdy zero. Ujemne Y są zachowane. J
imitacji i score v5 są diagnostyką.

Wynik wybranego punktu jest wynikiem wyboru na developmencie (walidacje zasilają optymalizator).

## 8. Wykonanie, cache, wznowienie

- Jeden koordynator (`run.py`) prowadzi ledger i uruchamia procesy robocze etapów jednostki (próba, fold):
  `teacher` (ścieżki + etykiety, CPU), `features` (v5, CPU), `student` (GRU + replay, `.venv-nn`). Każdy etap ma
  własny znacznik ukończenia i klucz; ukończony etap jest pomijany, etap z innym kluczem jest odmową (bez mieszania).
- Łańcuch identyfikatorów: propozycja → `teacher_id` → hash ścieżki → klucz etykiet → klucz selekcji i hash BASE+ →
  sygnatura modelu → sha predykcji → rachunki.
- Kolumny rynkowe przyjętych konfiguracji są współdzielone w magazynie cech (klucz: dane, generator, parametry).
  Decyzje selekcji i wagi wymagają zgodności wszystkich wejść.
- Zasoby (`execution`, ewentualnie `<run>/execution.json`) są zapisywane z każdą sesją i nie wchodzą do kluczy.
- Budżet: `budget.grants` w ledgerze; `--continue N` dopisuje jawny dodatkowy budżet, a oczekująca propozycja jest
  podejmowana jako pierwsza.

## 9. Wybór i kontrole

`pareto.select` na ukończonych próbach (identyfikatory `t00`…): front X–Y, zamrożona reguła kolana, przy jej braku
najwyższe Y na froncie, remisy → niższy identyfikator. Zwycięzca = parametry + wynik + odsyłacze do dziewięciu
foldowych zestawów cech i modeli. Raport pokazuje też FLAT (X = Y = 0).

Kontrole: `--checks` (pokrycie warstw LHS, identyfikatory poza rejestrem 216, faza TPE i cykl kontynuacji na taniej
funkcji kontrolowanej — to test techniczny, nie wynik rynkowy), kontrole etapów (replay ścieżek, bramka etykiet,
rozłączność treningu i walidacji, zgodność księgowania z jądrem), `--fold T K` i `--check-winner` (odtworzenie
rachunków z zapisanych predykcji i ścieżek).

## 10. Granica

Po raporcie stop. Kolejny budżet, zmiana domen, epok, budżetów v5 lub reguły wyboru wymagają decyzji użytkownika.
Okres od 2026-08-01 nie bierze udziału w tym uruchomieniu.

## 11. Selektywny rynek i odporność wykonania

Kopia instrukcji użytkownika: [oracle_external_opt_instruction.md](oracle_external_opt_instruction.md).
`extopt/market.py` zastępuje wyłącznie adapter odczytu rynku starego `expanding.DevGrid`: Polars otwiera dzienne
partycje developmentu, filtruje funding i snapshoty przed materializacją. Zasady referencji fundingu są te same
(snapshot do 300 s, inaczej ostatnia zakończona poprawna świeca). Pełny hash tablic rynku musi być identyczny
z `students.teacher.CAL_DATA_HASH`; błąd oznacza odmowę. W tym przebiegu nie jest wywoływane `load_frozen()`.
Pierwszy pomiar odczytu: 715 032 minuty w 0,47 s; to pojedynczy pomiar, bez deklaracji przyspieszenia.

Blokada systemowa wyklucza drugiego koordynatora. Blokady procesów roboczych chronią przed podwojeniem etapu
po restarcie koordynatora, gdy poprzedni worker nadal działa. Ledger można odtworzyć z planu po przerwie między
pierwszymi zapisami planu i ledgeru. Lustro Optuny sprawdza również parametry, nie tylko X/Y. Czasy epok odczytane
z checkpointu uwzględniają brak `epoch_seconds_total`, który historyczny `FoldModel` dopisuje dopiero po zapisie
`last.pt` (wówczas raportuje się sumę zsynchronizowanych czasów treningu i walidacji).

`report.py` zapisuje małe tabele, wykresy i odsyłacze z hashami do artefaktów zwycięzcy. Nieukończone próby mają
puste X/Y i zbiorcze PnL; ukończone foldy pozostają w osobnej tabeli. Wykresy to obserwacje, bez interpolacji.

`verify_model.py` wykonuje ponowną inferencję zapisanego modelu, bez fitu i bez nowych X/Y. Sprawdza hash wag
i predykcji oraz identyczność preprocessingu; tolerancja score'ów ustalona przed sprawdzeniem =
`1e-5 + 1e-5 * abs(saved)`, decyzje muszą być identyczne. Pierwsze dziewięć modeli odtworzyło również score'y
bitowo (różnica 0). Polecenie: `.venv-nn/Scripts/python.exe -m trilevel_v1.extopt.verify_model --trial N --fold K`.
Wspólna blokada `gpu.lock` serializuje trening i takie kontrole.

Zakończenie workera Windows następuje po atomowym zapisie i flush logu, przed niszczeniem buforów CUDA;
`TerminateProcess` ma jawne typy `HANDLE`/`UINT` (bez nich domyślne ctypes dawało błąd Win32 6).
Test z prawdziwą operacją CUDA, trwałym wynikiem i ponownym przejęciem blokady: zaliczony. Użytkownik obniżył
OC GPU w trakcie przebiegu; offsety niepodane, zdarzenie w `hardware_events.json`. Nie ustalono przyczyny
pierwotnego fast-failu podczas zamykania procesu. Wszystkie rachunki pierwszych czterech foldów odtworzono
niezależnie na CPU, a predykcje dziewięciu modeli pierwszej próby odtworzono bitowo na GPU po zmianie OC.

Efektywne zasoby w ostatniej sesji: 5 procesów cech × 3 workery/3 wątki Numby + solver 4 + Student 1 wątek CPU,
łącznie do 20. BLAS ma 1 wątek; GPU jeden proces. `student_cpu_threads` jest dozwolonym dodatkowym polem
wyłącznie pliku zasobów `execution.json`, bez zmiany zamrożonego configu badawczego. Początkowe wagi GRU przy
1 i 4 wątkach CPU są bitowo identyczne dla 25/155/643 wejść (test). Historię zasobów zapisują sesje i
`resource_adjustment.json`; nie zmienia ona propozycji samplera.

`monitor.py` niezależnie próbkuje RSS procesów co 2 s i zajętość VRAM urządzenia co 10 s. Rozróżnia pomiar od
chwili jego startu i wcześniejsze dane per etap; VRAM urządzenia obejmuje także pulpit/inne aplikacje.
Nowe wyniki Studentów zapisują też szczyt alokacji i rezerwacji CUDA do końca predykcji (nie tylko treningu).
