# AGENTS.md — TrilevelOptTrader

## Punkt wejścia

**Aktualny stan projektu, pipeline, kalendarz danych i dziennik decyzji: [docs/STAN_PROJEKTU.md](docs/STAN_PROJEKTU.md).**
Zacznij od niego. Nowsza decyzja użytkownika wygrywa ze starszą. Gdy inny dokument, config albo komentarz w kodzie
jest z nim sprzeczny, obowiązuje STAN_PROJEKTU.md. Bieżące decyzje etapów są w
[configs/pipeline_redesign_v1.json](configs/pipeline_redesign_v1.json).

Jedyna linia rozwoju to gałąź `main`. Porzucone kierunki (Studenci z listopada, trilevel v4 z lipcowym replayem,
study MLP/TCN imitacji, RL window HPO, bramki, nagrody meta-uczone itd.) usunięto z `main` 2026-12-12.
Ich kod, raporty i dawny dziennik decyzji z tego pliku są dostępne w historii git i pod tagami `archive/*`.
Nie wracaj do nich bez decyzji użytkownika.

## Stałe reguły pracy

- **Brak samodzielnych decyzji planistycznych.** Odróżniaj ustalenia użytkownika, techniczne szczegóły ich wykonania
  i nieuzgodnione wybory badawcze; tych ostatnich nie wypełniaj własnymi wartościami domyślnymi (w configu `null`,
  kod bez defaultu). Wykonaj niezależną część pracy, a brakujące decyzje przedstaw jako konkretne pytania.
- Użytkownik zatwierdza budżet każdego study. Study zatrzymane świadomie lub po wyczerpaniu przydziału nie wznawiamy bez zgody; natomiast przebieg przerwany w ramach już zatwierdzonego budżetu przez błąd techniczny / crash / restart narzędzia wznawiamy od razu po naprawieniu błędu.
- **Stała reguła Hall of Fame (2026-12-30):** po każdym ukończonym study Etapu 1 dopisujemy jego liderów do kolejnej wersji Hall of Fame (obecnie `reports/stage1_hall_of_fame_v5.json`), pozostawiając wcześniejsze pliki HoF bez zmian.
- Holdout to zawsze ostatni miesiąc danych (obecnie 2026-11-01 → 2026-12-01) i jest zamknięty.
- Luki w danych modelujemy, nigdy nie wykluczamy dni ani wierszy.
- Optymalizacje nie zmieniają wyników ani znaczenia; testy bit-w-bit są ważne.
- Dane projektu wyłącznie poza dyskiem C: (również cache, temp, WSL). Dużych odtwarzalnych cache o niskim
  trafieniu nie zapisujemy trwale.
- Worktree tylko w `TrilevelOptTrader\.worktrees\<nazwa-gałęzi>`, nowe tylko za zgodą.
- **Commit i push wszystkich zmian — stała zgoda.** Bez force push. Commity po angielsku, dokumenty po polsku.
- Komunikacja prostym językiem, bez skrótów typu A/B/s37; w monitorach pokazuj parametry lidera, nie tylko wynik.

## Inżynieria: zakres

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


## Zapis i retencja artefaktów (2026-11-16)

- Nowe duże tabele: Parquet + Zstd przez `hlhist.io.atomic_write_parquet`; floaty bezstratnie byte-stream split. Nie eksportować tych samych danych równolegle do CSV/JSON/NPY.
- Nowe cache tablic: kompresowany NPZ przez `hlhist.array_cache.write_npz`, atomowo, bez pickle i bez zmiany dtype/precyzji. Nie dodawać `np.savez` bez kompresji; strażnik AST w `tests/test_perf_policy.py`.
- F0 bieżącej v5 jest cache'em odtwarzalnym. Po trwałym checkpointcie zmieniającym BASE+ usunąć stary F0; po COMPLETE usunąć ostatni. Przy ENOSPC pominąć wyłącznie zapis opcjonalnego cache'u, nigdy checkpointu/wyniku/modelu.
- Nie kasować źródeł rynku, targetów, wyników, wag, ledgerów ani cech wskazanych przez modele. `scripts/clean_storage.ps1` audytuje jawnie wymienione odtwarzalne cache'e; `-Apply` wymaga zatrzymanych procesów projektu.
- Małe JSON-y konfiguracyjne/audytowe pozostają czytelne. Nieskompresowane mmap solvera są tylko buforem roboczym, nie trwałym archiwum. Zamrożone ścieżki historyczne mają wyjątki w `docs/performance_exceptions.md`.

## Środowisko RL Hyperliquid BTC-PERP

Dokument [docs/rl_hyperliquid_env.md](docs/rl_hyperliquid_env.md), silnik `rust/hlsim` (Rust + Rayon + PyO3), kod
`src/trilevel_v1/rl/`, testy `tests/test_rl_env.py` i `cargo test --no-default-features`. Rust jest zainstalowany
globalnie: GNU w `D:\Tools\rust` (MSVC Build Tools zablokowane przez uprawnienia). Aktualne ustalenia PPO (rachunek,
dźwignia, nagroda, reguły punktów kontrolnych) są w STAN_PROJEKTU.md, sekcja 5.
