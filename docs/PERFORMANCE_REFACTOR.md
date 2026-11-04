# TrilevelOptTrader — instrukcja przebudowy wydajnościowej dla agenta

Data: 2026-11-04
Cel: przebudować istniejące repo tak, aby kosztowne ścieżki korzystały z optymalnych dla rzeczywistego obciążenia narzędzi: Polars, skompilowanych kerneli Numba, operacji tablicowych, GPU oraz kontrolowanej równoległości CPU.

To jest zadanie wdrożeniowe. Wykonaj analizę, zmiany kodu, walidację i pomiary. Nie kończ na rekomendacjach ani zamianie importów. Nie deklaruj przyspieszenia bez porównania z punktem odniesienia.

## 1. Najpierw utrwal zasady w repo

1. Przeczytaj główny i wszystkie mające zastosowanie lokalne pliki AGENTS.md oraz dokumentację projektu.
2. Do głównego AGENTS.md włącz zasady z dostarczonego pliku AGENTS.md. Jeśli taki plik istnieje, scal treść bez usuwania innych instrukcji.
3. Zapisz tę instrukcję jako docs/PERFORMANCE_REFACTOR.md i dodaj do AGENTS.md względny odnośnik.
4. Sprawdź instrukcje w podkatalogach: usuń przypadkowe sprzeczności z nową polityką wydajności, zachowując pozostałą treść.
5. Zachowaj zmiany użytkownika. Pracuj w gałęzi zgodnej ze zwyczajami repo. Nie wykonuj destrukcyjnych operacji Git ani nie publikuj zmian bez wynikającego z zadania upoważnienia.

Stała zasada: maksymalizuj wydajność całego zadania przy zachowaniu semantyki i ograniczeń RAM/VRAM. Użycie GPU, Numba lub wielu procesów ma być aktywnie rozważane dla każdego istotnego wąskiego gardła, ale jego włączenie musi wynikać z pomiaru.

## 2. Rozpoznaj repo i środowisko

Zidentyfikuj rzeczywiste punkty wejścia: ingest, parsowanie, normalizację, cechy, optymalizację, trening, symulację/backtest i raportowanie — tylko te elementy, które faktycznie istnieją. Nie zakładaj struktury modułów.

Zapisz w raporcie:

- system, architekturę, wersję i wariant Pythona, zależności oraz lockfile;
- liczbę dostępnych rdzeni/wątków z uwzględnieniem limitów procesu lub kontenera;
- RAM, wolne miejsce, rodzaj i rozmiar danych wejściowych;
- model GPU, dostępną VRAM, sterownik i obsługiwany stos akceleracji;
- działające backendy, potwierdzone małym rzeczywistym obliczeniem, nie samym importem biblioteki;
- środowiska docelowe wynikające z repo, w tym Windows i Linux, jeśli są wspierane.

Dobierz zgodny zestaw Python–NumPy–Numba oraz zależności GPU. Sprawdź oficjalną dokumentację dla konkretnych wersji. Nie aktualizuj hurtowo środowiska tylko po to, by użyć najnowszych numerów. Nie wprowadzaj drugiego frameworka GPU, jeśli istniejący rozwiązuje problem.

Brak GPU w środowisku roboczym nie blokuje przebudowy CPU i przygotowania opcjonalnej ścieżki GPU. Nie wolno jednak oznaczyć tej ścieżki jako przetestowanej lub szybszej bez uruchomienia jej na odpowiednim sprzęcie.

## 3. Zamroź punkt odniesienia i zmierz koszty

Przed zmianami zarejestruj commit, wersje bibliotek, konfigurację, seed, identyfikator/sumę kontrolną wejść, zakres czasu i schemat danych. Wykorzystaj istniejące dane kontrolne, a jeśli ich nie ma, przygotuj mały deterministyczny zestaw z przypadkami brzegowymi.

Uruchom istniejące istotne testy i zapisz wyniki. Profiluj rzeczywiste zadania: czas całkowity, etapy, CPU, I/O, kopiowanie, szczyt RAM oraz GPU, jeśli dostępne. Wybierz kilka największych kosztów według udziału w całym przebiegu.

Zbiór benchmarkowy ma obejmować:

- mały przypadek kontrolny do szybkiej zgodności;
- reprezentatywny przypadek produkcyjny;
- większy przypadek sprawdzający presję pamięci, o rozmiarze bezpiecznym dla sprzętu.

Nie ładuj całego archiwum, jeśli pomiar można wykonać na reprezentatywnych partycjach. Nie duplikuj dużych danych ani nie zapisuj pełnych pośrednich macierzy bez potrzeby. Zachowaj bazową implementację przez commit lub izolowany checkout, zamiast utrzymywać wiecznie drugi produkcyjny pipeline pandas.

## 4. Dobieraj narzędzie do operacji

| Rodzaj pracy | Preferowany wybór | Warunek lub ograniczenie |
| --- | --- | --- |
| Tabele, filtry, joiny, agregacje, operacje okienkowe | Polars; LazyFrame dla komponowanych pipeline'ów | Natywne wyrażenia i ograniczona materializacja |
| Numeryczne tablice na CPU | NumPy / istniejące biblioteki natywne | Nie zastępuj szybkiego BLAS własną pętlą bez dowodu |
| Własna kosztowna pętla, rekurencja, kernel symulacji | Numba w trybie nopython | Jawne typy, mało alokacji; cache/nogil tam, gdzie zasadne |
| Niezależne iteracje kernela CPU | Numba parallel/prange | Brak zależności i wyścigów; zmierz względem wersji szeregowej |
| Duże partie obliczeń tablicowych | CuPy lub używany już backend GPU | Zysk całego przebiegu po uwzględnieniu transferów |
| Pipeline tabelaryczny obsługiwany przez silnik GPU | Polars GPU | Sprawdzone wsparcie dla operacji i środowiska |
| Niezależne scenariusze, partie, zadania optymalizacji | Kontrolowana pula wątków lub procesów | Wspólny budżet CPU i pamięci |
| Sieć i wiele oczekujących odczytów | Ograniczona współbieżność I/O | Respektuj limity API, kolejność i backpressure |
| Niezbędna integracja wymagająca pandas | Cienki adapter na granicy | Bez logiki obliczeniowej i wielokrotnych konwersji |

Wektoryzacja nie oznacza automatycznie GPU. NumPy, Polars i skompilowany kod CPU też mogą wykonywać operacje wektorowe. Pętla wewnątrz Numba może być lepsza od wyrażenia tworzącego kilka wielkich tablic tymczasowych.

## 5. Przebuduj warstwę tabelaryczną na Polars

- Domyślnie używaj Polars do nowych i migrowanych operacji tabelarycznych. Usuń pandas z właściwych obliczeń repo; pozostaw wyłącznie uzasadnione adaptery, jeśli wymaga ich zewnętrzna biblioteka.
- Preferuj skanowanie plików i plan lazy: wybór potrzebnych kolumn oraz filtr zakresu czasu możliwie wcześnie. Materializuj dopiero na granicy etapu, gdy jest to potrzebne.
- Stosuj natywne expressions, joiny, agregacje i okna. Usuwaj iterrows, itertuples, apply(axis=1), to_dicts w ścieżkach masowych oraz równoważne Python UDF w Polars.
- Nie przepisuj nazw metod mechanicznie. Jawnie odtwórz semantykę indeksu pandas jako kolumn, sortowania, wyrównywania po kluczach, joinów, duplikatów i wartości brakujących.
- Kontroluj cardinality joinów i liczbę rekordów. Nie akceptuj niezamierzonego zwielokrotnienia danych.
- Rozróżniaj null i NaN; zachowaj dtypes, strefy czasu, precyzję timestampów oraz zasady zamknięcia i etykietowania okien.
- Używaj Parquet/Arrow i partycji, gdy odpowiadają zadaniu. Parametry kompresji i partycjonowania dobierz pomiarem; nie przepisuj całych istniejących archiwów bez potrzeby.
- Sprawdź plan wykonania. Tryb strumieniowy dobierz do obsługiwanych operacji oraz wersji. Nie zakładaj, że każdy plan jest wykonywany strumieniowo.
- Przejścia Polars–Arrow–NumPy–GPU skup na wyraźnych granicach. Sprawdzaj kopie wynikające z układu pamięci, nulli, chunków i dtype; nie deklaruj zero-copy bez potwierdzenia.

## 6. Kompiluj własne wąskie gardła przez Numba

Dla własnych ciężkich operacji numerycznych porównaj co najmniej istniejącą implementację, wariant natywny/tablicowy oraz Numba, jeśli odpowiada typowi zadania.

Stosuj njit dla wspieranych kerneli. Rozważ cache=True dla powtarzalnych uruchomień i nogil=True przy współpracy z wątkami. Sprawdź rzeczywistą kompilację nopython. Nie obchodź problemów przez object mode i nie dekoruj kodu wykonującego I/O, Polars albo cudze już skompilowane biblioteki.

Kernel powinien przyjmować typowane tablice i skalary. Przenieś walidację, konfigurację i obiekty wysokiego poziomu poza pętlę. Ogranicz alokacje, preferuj prealokowane bufory oraz przewidywalny układ pamięci.

Porównaj wersję szeregową i równoległą; próg opłacalności zależy od rozmiaru i sprzętu. Używaj prange tylko dla niezależnych iteracji lub poprawnych redukcji. Sprawdź diagnostykę równoległości; sam dekorator nie dowodzi przyspieszenia.

Nie włączaj globalnie fastmath=True. Domyślnie zachowaj ścisłą semantykę; każda zmiana precyzji lub kolejności redukcji wymaga kontroli błędu i wpływu na decyzje.

Numba CPU i kernele CUDA to osobne ścieżki. Nie zakładaj, że njit uruchamia kod na GPU. Jeśli potrzebny jest własny kernel CUDA, sprawdź aktualny wspierany pakiet i API; nie buduj nowej ścieżki na przestarzałym backendzie.

## 7. Wykorzystaj GPU tam, gdzie wygrywa

Dla dużych, kosztownych i równoległych etapów wykonaj rzeczywistą próbę GPU, jeśli jest odpowiedni sprzęt. Nie ograniczaj się do dopisania flagi.

- Zgrupuj pracę w duże partie; pozostaw dane na GPU przez kolejne operacje, gdy to opłacalne.
- Nie przesyłaj tablic tam i z powrotem w pętli. Uwzględnij końcową postać wyniku wymaganą przez konsumenta.
- Ogranicz konwersje dtype, alokacje i synchronizacje. Własne kernele lub fuzję wprowadzaj dopiero po wykazaniu kosztu istniejącego rozwiązania.
- Oszacuj VRAM dla wejść, wyjść, buforów tymczasowych i puli alokatora. Rozmiar partii musi zostawiać margines. Nie przenoś całego zbioru na GPU bez oszacowania.
- Porównaj wymagane float64 z dopuszczalnym float32, bez zakładania przewagi GPU dla każdego dtype. Zmiany precyzji nie są domyślną częścią refaktoru.
- Dla Polars GPU sprawdź zgodność rzeczywistego planu i wykrywaj powrót na CPU. Żądanie silnika GPU samo nie potwierdza wykonania na GPU.
- Jeśli istnieje trening ML, przetestuj wspierany backend biblioteki. W LightGBM odróżniaj device_type=gpu i device_type=cuda; sprawdź kompilację, system oraz obsługę konfiguracji dla używanej wersji.
- Dla callbacków i metryk podczas treningu mierz cały fit. Kopiowanie predykcji na GPU w każdej iteracji może kosztować więcej niż sama metryka na CPU.

Wprowadź prosty, jawny wybór backendu zgodny ze stylem repo: cpu, gpu i ewentualnie auto. Nie twórz ogólnego frameworka wielu backendów dla jednego kernela.

Tryb cpu ma działać bez pakietów GPU. Tryb gpu ma zgłaszać czytelny błąd braku wsparcia i potwierdzać faktyczne użycie urządzenia. Tryb auto wybiera według zapisanych pomiarów i dostępności, bez kosztownego benchmarkowania przy każdym starcie. Rejestruj efektywny backend i powód ewentualnego fallbacku. Nie łap wszystkich wyjątków: błędy danych i logiki muszą pozostać widoczne.

## 8. Wprowadź kontrolowaną równoległość CPU

Najpierw wykorzystaj równoległość zapewnianą przez Polars, BLAS i Numba. Własne pule dodawaj dla niezależnych zadań, gdy dają dodatkową korzyść.

Wybierz dominującą warstwę równoległości w każdym etapie. Nie łącz bez kontroli wielu procesów, pełnych pul Polars, Numba, BLAS i wątków modelu. Ustal łączny budżet dostępnego CPU i RAM; mierz kilka konfiguracji zamiast ustawiać wszędzie wszystkie rdzenie.

Konfigurację pul ustawiaj w odpowiednim momencie inicjalizacji dla danej biblioteki, przed utworzeniem pul. W razie potrzeby wykorzystaj POLARS_MAX_THREADS, NUMBA_NUM_THREADS, OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS oraz parametr wątków biblioteki modelującej. Nie narzucaj jednego identycznego limitu wszystkim etapom bez pomiarów.

- Wątki: I/O lub kod natywny zwalniający GIL, jeśli użyte biblioteki są bezpieczne w takim modelu.
- Procesy: niezależne zadania z istotnym kodem Pythona lub potrzebą izolacji, jeśli zysk przewyższa koszt uruchamiania i serializacji.
- Dla procesów używaj bezpiecznego sposobu startu odpowiedniego dla bibliotek i systemu; preferuj spawn przy współpracy z wielowątkowymi silnikami/CUDA. Zabezpiecz punkt wejścia.
- Nie wysyłaj pełnego DataFrame do każdego workera. Rozważ partycje, mapowanie plików lub pamięć współdzieloną z jawną własnością buforów.
- Rozmiar puli ogranicz także pamięcią i I/O. Używaj ograniczonych kolejek; unikaj miliona drobnych zadań.
- Nie uruchamiaj wielu ciężkich zadań na jednej GPU, jeśli konkurują o VRAM i obniżają przepustowość.
- Przy partycjach czasowych zachowaj wymagany kontekst okien, stan wejściowy i deterministyczne scalanie wyników.

Nie równoleglij kroków jednego stanowego przebiegu po czasie, jeśli następny krok zależy od salda, pozycji lub kolejki poprzedniego. Kompiluj taką pętlę szeregowo, a równoleglij niezależne scenariusze. Nie wprowadzaj wycieku informacji między foldami.

## 9. Zachowaj wyniki i kontrakty

To jest przebudowa wydajnościowa, nie zmiana strategii. Zachowaj istniejące reguły danych, modelu i rozliczeń. Jeżeli odkryjesz błąd merytoryczny, udokumentuj go oddzielnie; nie maskuj jego naprawy jako przyspieszenia.

Porównuj nie tylko końcową metrykę, lecz również:

- identyfikatory, timestampy, liczbę i kolejność rekordów w punktach, w których jest częścią kontraktu;
- wartości cech, maski braków i dtypes;
- sygnały, przekroczenia progów, kolejność zdarzeń i wybór kandydatów;
- zlecenia, pozycje, saldo, funding, opłaty, PnL i trajektorię equity, jeśli występują;
- granice treningu/walidacji/testu, dostępność danych w czasie i użycie wag, jeśli występują.

Dla liczb całkowitych, etykiet i decyzji wymagaj zgodności dokładnej. Dla floatów ustal tolerancje przed porównaniem, zgodne z domeną i skalą. Podaj maksymalny błąd bezwzględny i względny; sama zgodność allclose nie wystarcza, jeśli zmienia się decyzja. Nie rozszerzaj tolerancji po fakcie, by przepchnąć rozbieżność.

Testy obejmują puste i jednoelementowe wejścia, null/NaN/inf, duplikaty, granice okien, nierówne partie, partycje z kontekstem, remisy oraz dane przy progach. Dodawaj testy regresji dla zmienionych kontraktów; nie twórz testów sprawdzających jedynie obecność dekoratora lub biblioteki.

Przy losowości wyprowadzaj seed z trwałego identyfikatora zadania, a nie kolejności wykonania workera. Zmiana liczby workerów nie może zmieniać przypisania strumieni losowych. Nie obiecuj bitowej identyczności ponownego treningu CPU/GPU, jeśli backend jej nie gwarantuje: oddziel walidację samego pipeline'u od oceny różnic retreningu.

## 10. Zmierz uczciwie i wybierz zwycięzcę

Mierz na tych samych wejściach, sprzęcie, konfiguracji i wymaganym wyniku. Oddziel zimny start, JIT/inicjalizację oraz pracę po rozgrzaniu. Rozróżniaj cache aplikacji od cache dyskowego.

Dla krótkich zadań wykonaj co najmniej pięć powtórzeń po rozgrzaniu i raportuj medianę oraz rozrzut. Dla długiego pełnego przebiegu wykonaj przynajmniej jedno porównanie end-to-end i powtórz, jeśli wynik jest niejednoznaczny; koszt i liczbę prób wpisz do raportu. Kontroluj kolejność wariantów i obciążenie sprzętu.

Czas GPU mierz z prawidłową synchronizacją lub mechanizmem zdarzeń; obejmij wszystkie użyte strumienie. Oddziel pomiar kernela od pełnego czasu wejście–obliczenie–wyjście. Nie porównuj gotowego wyniku CPU z samym asynchronicznym zleceniem pracy GPU.

Zapisz czas całkowity, czas etapów, throughput, szczyt RAM wszystkich workerów, szczyt VRAM, koszt transferów i startu. Dla ścieżek live zachowaj wymagania opóźnienia; jeśli p95/p99 jest istotne, użyj odpowiednio dużej liczby obserwacji, nie pięciu próbek.

Wybierz najszybszy poprawny wariant mieszczący się w budżecie zasobów. Dla małych i dużych wejść mogą to być różne backendy. Zachowaj CPU tam, gdzie GPU przegrywa; zapisz pomiar lub ograniczenie wsparcia. Wymagaj zysku większego niż szum pomiarowy. Nie utrzymuj dodatkowego backendu bez korzyści uzasadniającej jego koszt.

## 11. Domknij wdrożenie i zapobiegaj regresji

Dostosuj istniejący układ repo; poniższe ścieżki to propozycja, nie nakaz przebudowy katalogów:

- AGENTS.md — trwałe zasady, scalone z dotychczasowymi;
- docs/PERFORMANCE_REFACTOR.md — ta instrukcja;
- docs/PERFORMANCE.md — architektura, komendy, konfiguracja i wyniki;
- benchmarks/ — odtwarzalny harness i niewielkie dane kontrolne;
- docs/performance_exceptions.md — uzasadnione wyjątki.

W dokumentacji wydajności zamieść tabelę:

| Etap | Rozmiar wejścia | Wariant | Czas bazowy | Czas nowy | Speedup | Peak RAM/VRAM | Zgodność |
| --- | --- | --- | --- | --- | --- | --- | --- |

Dla każdego odrzuconego GPU/parallel zapisz rzeczywistą przyczynę. Rozróżniaj: przegrywa w pomiarze, brak wsparcia, brak sprzętu do weryfikacji oraz nie dotyczy. Nie przedstawiaj hipotezy jako wyniku benchmarku.

Dodaj lekki check do istniejącego CI, który wykrywa nowe zależności/importy pandas poza jawną listą adapterów i nowe wzorce iteracji po wierszach w kodzie obliczeniowym. Użyj parsowania kodu lub istniejących narzędzi lintujących; nie blokuj komentarzy czy tekstu dokumentacji zwykłym grepem. Ciężkie benchmarki wykonuj osobno na znanym sprzęcie; nie stosuj sztywnych progów czasu na współdzielonych runnerach.

Na środowisku bez GPU uruchom testy CPU i sprawdź działanie bez zainstalowanych opcjonalnych pakietów GPU. Testy GPU mają wykrywać faktyczną dostępność urządzenia i być jawnie pominięte, jeśli go nie ma. Pominięcie nie jest sukcesem testu GPU.

Usuń zbędne importy i bezpośrednie zależności pandas po migracji; nie usuwaj jej na siłę z zależności tranzytywnych cudzej biblioteki. Aktualizuj manifest i lockfile zgodnie z narzędziami repo. Nie dodawaj dużych surowych danych ani sekretów do Git.

## 12. Warunki zakończenia i raport

Zadanie jest domknięte, gdy:

1. Zasady są zapisane w AGENTS.md i powiązanej dokumentacji.
2. Największe koszty zostały zidentyfikowane i faktycznie przebudowane albo mają udokumentowaną przyczynę pozostawienia.
3. Polars zastępuje pandas w obliczeniach, a pozostałe adaptery są jawne.
4. Numba, wektoryzacja, GPU i równoległość zostały ocenione dla istotnych kandydatów; brak sprzętu jest wyraźnie oznaczony.
5. Kontrakty i decyzje są zgodne; różnice numeryczne są opisane i mieszczą się w uprzednio ustalonych kryteriach.
6. Istnieje odtwarzalny pomiar przed/po, obejmujący cały reprezentatywny przebieg i pamięć.
7. Testy, dokumentacja uruchomienia i kontrole regresji są gotowe.

Raport końcowy ma podać: co zmieniono, porównanie czasu i pamięci, które etapy używają jakiego backendu, komendy odtworzenia, testy oraz ograniczenia. Jeżeli nie ma potwierdzonego przyspieszenia, napisz to wprost.

## Oficjalne punkty odniesienia

Dokumentacja jest zależna od wersji; podczas wdrożenia sprawdzaj wydanie używane w repo.

- Polars lazy: https://docs.pola.rs/user-guide/lazy/
- Polars GPU i obsługa operacji: https://docs.pola.rs/user-guide/gpu-support/
- Polars i procesy: https://docs.pola.rs/user-guide/misc/multiprocessing/
- Numba, wydajność: https://numba.readthedocs.io/en/stable/user/performance-tips.html
- Numba, równoległość: https://numba.readthedocs.io/en/stable/user/parallel.html
- Numba, pule wątków: https://numba.readthedocs.io/en/stable/user/threading-layer.html
- CuPy, pomiary: https://docs.cupy.dev/en/stable/user_guide/performance.html
- CUDA, transfery i pamięć: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/
- LightGBM, instalacja backendów: https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html

