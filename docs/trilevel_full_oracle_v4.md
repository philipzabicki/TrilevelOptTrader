# Trilevel v4 z Oracle’em na całym developmencie

## Przebieg próby

Dla jednej propozycji parametrów powstaje jedna dokładna ścieżka Oracle’a od 22 marca 2025, 10:48 UTC
do 1 sierpnia 2026, 00:00 UTC. Dla trybu finite limit wejść to `floor(f × długość okresu w dniach)`.
Joint v2 tworzy z tej ścieżki jeden zbiór miękkich etykiet z parametrami `tau` i `W`. Selekcja cech,
kalibracja i końcowy trening biorą odpowiednie wiersze z tego zbioru. Przy obliczaniu `J` pozycje referencyjne
również pochodzą z pełnej ścieżki. Holdout zaczyna się 1 sierpnia.

Daty poniżej są w UTC. Wszystkie końce przedziałów są wyłączne. Trening w każdym z poniższych przedziałów
zaczyna się 21 kwietnia 2025 o 10:48 po rozgrzewce generatorów.

| Etap | Trening do | Walidacja lub replay |
| --- | --- | --- |
| Dobór cech, fold 1 | 4 marca 2026 | 4 marca – 3 kwietnia |
| Dobór cech, fold 2 | 3 kwietnia 2026 | 3 kwietnia – 3 maja |
| Dobór cech, fold 3 | 3 maja 2026 | 3 maja – 2 czerwca |
| Pierwszy GRU W16 L | 2 czerwca 2026 | 2 czerwca – 2 lipca, wybór epoki przez minimum `J` |
| Końcowy GRU W16 L | 2 lipca 2026 | 2 lipca – 1 sierpnia, replay |

Selekcja v5 z BASE25 ma dwa przejścia po dziewięciu generatorach. Każde przejście obejmuje 1024 poprawne
konfiguracje łącznie. Budżety per generator pochodzą z v3. Każda konfiguracja dostaje jeden wynik v5
z trzech foldów. Każdy fold wykorzystuje 192 sekwencje treningowe i 32 walidacyjne, po 128 minut każda.
To 24 576 minut treningu i 4096 minut walidacji. Sekwencja składa się z kolejnych kwalifikujących się minut i mieści się w całości
w jednym oknie treningu albo walidacji. Losowanie bloków rozkłada próbkę po całym oknie.
Kalendarz, długość bloku i domeny VP/RP są
w [konfiguracji](../configs/trilevel_next_search_space.json). Po 2 czerwca wybrane generatory liczą dalsze
wartości przyczynowo. Kod porównuje wartości dostępne przed końcem selekcji z prefiksem rozszerzonych kolumn.
Ostatni wiersz decyzji przed końcem wsparcia treningowego jest pomijany, żeby minuta etykiety `t+1` należała
do tego samego przedziału.

GRU używa miękkiej CE. Pierwszy trening wybiera epokę z cierpliwością 3 i limitem 15. Końcowy trening
inicjalizuje własne wagi i optymalizator, dopasowuje własny scaler i wykonuje wybraną liczbę epok
z horyzontem LR 15. Każdy trening tworzy swoje tensory wejściowe raz.

O wyniku próby decyduje `Y = log(kapitał końcowy / 10 000 USDC)` w lipcowym replayu Studenta z konta FLAT,
po kosztach i według `mtm_v2`. Dla kapitału ≤ 0 wynik ma wartość `−∞`, zgodnie z v3.
Raport pokazuje także pełny wynik Oracle’a i zmianę jego kapitału w lipcu. Dokładnie zerowy lipcowy zwrot
Oracle’a daje optymalizatorowi wartość `-1`. Zmierzony zwrot i `Y` Studenta są nadal dostępne w statusie i wynikach.
Lipcowy zwrot Oracle’a dzieli
końcowy kapitał pełnej ścieżki przez jej kapitał na zamknięciu ostatniej minuty przed blokiem. Oracle może
wchodzić w lipiec z otwartą pozycją.

## Plan, budżet i artefakty

Pierwszych pięć ocen używa wyłącznie parametrów Oracle’a z `t24`, `t32`, `t11`, `t51`, `t17`
studium v3. Kolejnych 20 pochodzi z LHS z seedem 37, w tym jedna propozycja unlimited. Wszystkie 25 prób
przechodzi pełny nowy przebieg. TPE dostaje wyłącznie wyniki Studenta z v4. Po próbie 25 zapisuje jedną
propozycję `PENDING`. Dodatkowe oceny wymagają jawnego podniesienia całkowitego budżetu.

| Opcja `scripts/run_trilevel_full_oracle_study.ps1` | Działanie |
| --- | --- |
| `-Plan` | Wypisuje kalendarz, domeny Oracle’a i 25 propozycji bez zapisu |
| `-Status` | Pokazuje bieżący etap, liczniki selekcji lub epok, lidera oraz tabelę wszystkich prób z parametrami Oracle’a i wynikami |
| `-Status -Json` | Zwraca status i wszystkie zapisane próby w formacie JSON |
| `-Watch` | Odświeża postęp serii, bieżący etap, szacowany koniec, lipcowe wyniki i parametry Oracle’a lidera co 5 sekund. Ctrl+C zamyka podgląd. |
| `-Start` | Zapisuje plan, przyznaje 25 nowych ocen i uruchamia study |
| Domyślna | Wznawia zapisany budżet |
| `-TotalEvaluations N` | Ustawia łączny budżet po ukończeniu rozruchu |
| `-Hours H` | Po ukończonym budżecie uruchamia po jednej następnej próbie TPE przez H godzin. Ostatnia dopuszczona próba kończy się i zapisuje wynik. |
| `-Until '2026-11-20T08:00:00+01:00'` | Dopuszcza kolejne próby TPE przed dokładną datą i godziną ze strefą czasową. Ostatnia dopuszczona próba kończy się i zapisuje wynik. |

Katalog wyników to `data/results/trilevel/trilevel_full_oracle_v4`. `trials.json` jest źródłem stanu,
a `student_objective.db` odzwierciedla wyniki odczytane z ledgeru. `configurations.json` zawiera decyzje
selekcji, przypisanie kolumn, wybraną epokę oraz ścieżki do wag i wyników. Każda ukończona próba zapisuje
`early_stopping.json`, `final_refit.json`, predykcje, lipcowe rozliczenie i `result.json`.
Wznowienie weryfikuje zamrożony plan i używa checkpointów właściwych dla każdego etapu.

Zaakceptowane konfiguracje generatorów mają w `selected_features.json` parametry, nazwy kolumn
i wspólny fingerprint wartości BASE+ z prefiksu selekcji. W trakcie selekcji kolumny pozostają w pamięci
bieżącej próby. Przy odtwarzaniu wejść Studenta i podglądu cech kod liczy je ponownie od wiersza 0,
sprawdza fingerprint zapisanego prefiksu i zapisuje SHA-256 wartości użytych w ocenie. Historyczne
`feature_store` i `feature_store_eval` usunięto. Obie poprawki planu zachowują jego pierwotny klucz.

Po 67 ocenach regułę zerowego zwrotu zastosowano także do ukończonej historii. Skorygowano bazę TPE
i zastąpiono oczekującą propozycję `t67` propozycją wyliczoną na podstawie tej historii.
Pierwotny ledger i bazę zapisano w `objective_migrations/oracle_zero_july_penalty_v1`.
Procedurę wykonuje `python -m trilevel_v1.extopt.oracle_zero_penalty` z `PYTHONPATH=src` po ukończonym budżecie.

### Wspólny zapis ścieżek Oracle’a

Po wyliczeniu ścieżki cache hashuje uporządkowane wejścia, wyjścia, strony pozycji i oznaczenia
pozycji na końcu okresu. Ścieżki o tych samych akcjach w ramach tej samej referencji danych
mają wspólną parę plików z transakcjami i kapitałem. Każde `(K, h_min)` zachowuje osobne metadane.
Nazwy Parquet używane przez dotychczasowe artefakty wskazują na wspólne pliki przez dowiązania
twarde. Gdy starszy plik ma ten sam odczyt, lecz inną serializację, zachowujemy jego bajty na
potrzeby zapisanych sum kontrolnych. Pary rozwiązywane po raz pierwszy są dopisywane po zakończeniu
solvera. Miękkie etykiety korzystają z własnych `tau` i `W`.

Polecenie `python -m trilevel_v1.extopt.oracle_cache` z `PYTHONPATH=src` porządkuje istniejące wpisy
po ukończeniu aktualnego budżetu. `oracle_cache_amendment.json` dokumentuje zmianę zapisu i pozwala
zweryfikować pierwotny plan oraz zachować jego klucz w ukończonych artefaktach.
