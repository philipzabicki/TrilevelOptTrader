Pracujesz w repozytorium TrilevelOptTrader. Wdróż nowy protokół meta-study zgodnie z poniższymi ustaleniami.

1. Bezpieczeństwo zmian i istniejący pilot

- Przeczytaj aktualne AGENTS.md, lokalne instrukcje i kontrakty dotkniętych modułów.
- Sprawdź git status, gałąź, HEAD i niezacommitowane zmiany. Zachowaj zmiany użytkownika. Bez resetowania, czyszczenia katalogów, force push i nadpisywania cudzej pracy.
- Nie zmieniaj kodu ani konfiguracji pod trwającym pilotem. Możesz przygotować implementację w osobnym worktree/branchu.
- Pozwól obecnemu pilotowi zakończyć przyznany budżet. Dopiero wtedy zamroź jego wyniki i wybierz konfiguracje startowe.
- Nowe study ma osobny identyfikator protokołu, katalog wyników, plan, ledger i bazę Optuny. Nie migruj starego study w miejscu.

Punkty wejścia do przejrzenia:
- scripts/run_trilevel_study.ps1
- src/trilevel_v1/extopt/student_objective.py
- src/trilevel_v1/extopt/meta.py
- src/trilevel_v1/extopt/features.py
- src/trilevel_v1/extopt/student.py
- src/trilevel_v1/extopt/space.py
- src/trilevel_v1/extopt/common.py
- configs/oracle_external_opt_v1_1.json
- configs/feature_generators_soft_v5.json
- configs/student_expanding_v1.json
- powiązane testy i kontrakty.

Reużyj istniejące silniki. Nie twórz drugiego frameworka.

2. Jedna liczba sterująca budżetem generatorów

Wprowadź:
    generator_budget_per_generation = 1024

To łączny budżet poprawnych, unikalnych ocen konfiguracji WSZYSTKICH dziewięciu generatorów w jednej generacji dla jednego triala Oracle’a.

Zachowaj kolejność i użyj dotychczasowych budżetów jako wag:

    RP       170
    VP       320
    ADX      630
    MACD    1000
    CHAIKIN 1180
    KC      1200
    BB      1200
    STOCH   1290
    MA      1460

Suma wag = 8450.

Przydział wyznacz metodą największych reszt:
- podstawowy przydział = (budget_total * weight) // sum_weights;
- reszta = (budget_total * weight) % sum_weights;
- brakujące konfiguracje przyznaj kolejno generatorom z największymi resztami;
- przy remisie decyduje ustalona kolejność generatorów.

Użyj arytmetyki całkowitoliczbowej.

Dla 1024 wynik MUSI wynosić:
    RP        21
    VP        39
    ADX       76
    MACD     121
    CHAIKIN  143
    KC       146
    BB       145
    STOCH    156
    MA       177
    SUMA    1024

Różnica KC/BB wynika wyłącznie z deterministycznego rozstrzygnięcia remisu reszt.

Zachowaj dwa sekwencyjne przejścia. Każde dostaje taki sam przydział:
    2 × 1024 = 2048 ocen konfiguracji generatorów na trial Oracle’a.

- Duplikaty i błędy nie zużywają budżetu poprawnych ocen.
- Poprawne wyniki zerowe i ujemne zużywają budżet.
- EMPTY_ADD pozostaje poza budżetem konfiguracji.
- Końcowa niepełna partia jest dopuszczalna. Nie zaokrąglaj budżetów do wielokrotności 8.
- Nie zwiększaj przydziału do 32 tylko z powodu ustawienia startup TPE.
- Wewnętrzny TPE generatora zachowuje istniejące zasady. Jego próby startowe mieszczą się w przydziale; przy przydziale mniejszym niż 32 nie powstają dodatkowe oceny.
- Wyliczone przydziały zapisz przed obliczeniami w zamrożonym planie.
- Użytkownik ustawia jedną liczbę, nie dziewięć budżetów.

3. Selekcja cech

Zachowaj uzgodnioną organizację bieżącego meta-study:
- jedna selekcja cech od BASE25 dla jednej konfiguracji Oracle’a;
- zwykła v5, miękkie targety, dotychczasowy score;
- dwa sekwencyjne przejścia po dziewięciu generatorach;
- BASE+ narasta między generatorami i przejściami;
- osobne study dla każdego generatora, generacji i aktualnego BASE+;
- jeden wynikowy zestaw cech używany we wszystkich dziewięciu treningach studenta.

Nie przywracaj osobnej pełnej selekcji cech dla każdego foldu.
Nie dodawaj nowych metryk, veto, generatorów, seedów ani wariantów modelu.

4. Ocena studenta na dziewięciu foldach

Zastąp cel oparty na pojedynczym końcowym 30-dniowym replayu agregacją wyników dziewięciu foldów używanych obecnie do early stoppingu.

Zachowaj dokładne granice tych dziewięciu foldów z bieżącej procedury meta.calendar(...). Zapisz daty w planie i raporcie. Nie przełączaj po cichu na inny historyczny kalendarz.

Użytkownik świadomie akceptuje użycie tych samych foldów walidacyjnych:
- do early stoppingu po J;
- do wyznaczenia ekonomicznego celu meta-study.

Zachowaj:
- GRU W16 L;
- miękkie targety;
- obecny przepis treningu;
- wspólną epokę wybraną według średniego walidacyjnego J;
- patience = 3, min_delta = 0, max_epochs = 15;
- osobny model, preprocessing i optymalizator dla każdego foldu.

Po wyznaczeniu najlepszej wspólnej epoki:
- przywróć w każdym foldzie wagi dokładnie z tej epoki;
- policz predykcje i replay dla jego walidacji;
- nie używaj wag z ostatniej wykonanej epoki, jeśli wybrano wcześniejszą;
- nie wybieraj dodatkowo epoki według PnL;
- nie wybieraj osobnych epok maksymalizujących wynik poszczególnych foldów.

Każdy fold:
- osobny rachunek studenta, początkowo FLAT;
- kapitał początkowy 10 000 USDC;
- istniejące wykonanie, prowizje, funding i terminal mtm_v2;
- student nie dziedziczy ograniczeń K/h_min nauczyciela.

Nie przenoś equity ani pozycji między foldami.

Końcowy refit i pojedynczy końcowy replay nie są potrzebne do obliczenia celu nowego triala. Nie wykonuj ich automatycznie w każdym trialu.

Holdout od 2026-08-01 pozostaje poza tym study.

5. Jedyny cel zewnętrznego TPE

Dla każdego z dziewięciu foldów:

    g_k = log(E_final_k / E_initial_k)

Cel maksymalizowany:

    Y = sum(g_k) / 9

Każdy fold ma jednakową wagę.

Czytelna metryka raportowa:

    geometric_return = expm1(Y)

- TPE otrzymuje wyłącznie Y studenta.
- Nie dodawaj wyniku Oracle’a jako drugiego celu.
- Nie mieszaj Y z J, score v5, odchyleniem, medianą, najgorszym foldem ani liczbą dodatnich foldów.
- Wyników ujemnych nie obcinaj.
- Nie pomijaj niekorzystnych foldów i nie podstawiaj zera za brak wyniku.
- Trial jest COMPLETE dopiero po prawidłowym zakończeniu wszystkich dziewięciu foldów.
- Dla zerowego kapitału logarytmiczny wynik to -inf; obsłuż ten przypadek jawnie, bez sztucznego epsilon i zmiany straty na zero. Ujemny lub niefinitywny kapitał wymaga sprawdzenia kontraktu księgowania, nie maskowania.
- Remisy rankingu rozstrzygaj wcześniejszym numerem triala.

Wynik jest wynikiem strojenia na developmencie, z zaakceptowanym współdzieleniem walidacji do ES i oceny ekonomicznej.

Oracle może pozostać porównaniem w raporcie; nie wpływa na ranking ani propozycje TPE. Reużyj już dostępne porównania, nie dokładaj zbędnych obliczeń.

6. Start nowego study: 5 konfiguracji pilota + 5 random

Po zakończeniu obecnego pilota:
- zamroź jego źródłowy ledger i ranking;
- wybierz pięć najlepszych ukończonych, unikalnych konfiguracji Oracle’a według aktywnego celu studenta;
- zachowaj pełną precyzję parametrów f, h_min, tau i W oraz tryb unlimited;
- zapisz identyfikatory źródłowych triali i ich pochodzenie.

Do nowego study przenosimy PARAMETRY, nie wyniki.

Kolejność:
1–5: pełna ponowna ocena pięciu konfiguracji z pilota;
6–10: pięć nowych konfiguracji losowych z istniejącej przestrzeni parametrów;
od 11: wyłącznie jednocelowy TPE.

Każda z pierwszych pięciu konfiguracji przechodzi nową selekcję cech z budżetem 1024 na generację, trening i nową ocenę dziewięciofoldową.

Nie importuj starych wartości celu do historii nowej Optuny.
Nie przenoś starych wag modeli ani decyzji selekcji cech jako gotowych wyników nowego protokołu.
Reużywaj wyłącznie technicznie zgodne obliczenia, których wynik nie zależy od zmienionego protokołu, i weryfikuj pełne klucze cache.

Pięć losowych konfiguracji:
- generuj deterministycznie z istniejącym bazowym seedem 37;
- zapisz propozycje przed oceną;
- wyklucz duplikaty pierwszych pięciu oraz siebie nawzajem;
- nie zastępuj random przez LHS lub ręczne perturbacje.

TPE od triala 11:
- otrzymuje dziesięć nowych, ukończonych obserwacji;
- nie wykonuje dodatkowego ukrytego rozruchu losowego;
- korzysta z dotychczasowej przestrzeni parametrów;
- nie dostaje pozostałych wyników starego pilota;
- zachowuje deterministyczne ask/tell i odtwarzalne wznowienie.

Ten schemat dotyczy zewnętrznego optymalizatora Oracle’a, nie samplerów generatorów.

7. Budżet zewnętrznych triali

Nie myl:
- 1024 konfiguracji generatorów na generację;
- 2048 konfiguracji generatorów na trial Oracle’a;
- liczby pełnych triali Oracle’a.

Wykonaj uzgodniony start: pięć ponownych ocen i pięć losowych, łącznie dziesięć pełnych ocen.

Następnie zapisz propozycję triala 11 z TPE jako PENDING.

Łączna liczba dalszych ocen TPE nie została jeszcze podana. Nie zakładaj automatycznie 25, nie dziedzicz starego limitu i nie uruchamiaj bezterminowej pętli. Przygotuj kontynuację po jawnym przyznaniu dodatkowej liczby ocen.

Nie oznaczaj całego planowanego wyszukiwania jako zakończonego tylko dlatego, że wykonano etap startowy.

8. Wznowienie i raportowanie

Plan nowego study ma obejmować:
- źródłowy pilot i pięć wybranych konfiguracji;
- pięć konfiguracji random;
- cel i regułę wspólnego early stoppingu;
- dokładny kalendarz dziewięciu foldów;
- kolejność, wagi i przydziały generatorów;
- dwie generacje;
- dane, wersje silników, seedy i klucze cache.

Zapisuj atomowo:
- propozycję przed kosztownymi obliczeniami;
- postęp selekcji cech;
- checkpointy treningu;
- krzywe J i wybraną wspólną epokę;
- predykcje/replaye i wynik każdego foldu;
- agregat Y i przekazanie obserwacji TPE.

Restart nie może przelosować propozycji, podwoić obserwacji ani powtarzać zgodnych ukończonych etapów.

Status po polsku:
- wykonane/przyznane pełne triale;
- pochodzenie: pilot_recomputed / random / TPE;
- parametry Oracle’a;
- wybrana epoka;
- geometryczny średni zwrot studenta;
- wyniki poszczególnych foldów, najgorszy fold i liczba dodatnich;
- postęp budżetu generatorów.

Nie nazywaj geometrycznego średniego zwrotu PnL jednego rzeczywistego rachunku. Ewentualną sumę PnL dziewięciu osobnych rachunków opisuj jednoznacznie.

9. Weryfikacja

Dodaj lub rozszerz istotne testy:
- dokładny podział dowolnego budżetu metodą największych reszt, deterministyczne remisy i niepełne partie;
- 1024 daje podany przydział, 8450 odtwarza historyczne budżety;
- wznowienie zachowuje przydziały i nie przekracza budżetu;
- wybrane konfiguracje pilota są ponownie oceniane, a stare wartości nie trafiają do nowej historii;
- kolejność 5 pilot_recomputed → 5 random → TPE;
- trial 11 rzeczywiście korzysta z dziesięciu nowych obserwacji;
- do celu trafia PnL modeli z wybranej wspólnej epoki;
- agregat zgadza się z niezależnym przeliczeniem zapisanych kapitałów;
- brakujący fold blokuje COMPLETE;
- wznowienie zachowuje propozycje i historię TPE;
- wynik Oracle’a nie wpływa na propozycje ani ranking.

Wykonaj wymagane kontrole repo i testy dotkniętych ścieżek. Do kontroli replayu wykorzystaj predykcje powstające podczas uzgodnionych ocen, bez dodatkowej kampanii treningowej.

10. Wydajność i zakończenie

Zachowaj Polars/NumPy/Numba i sprawdzoną ścieżkę CUDA GRU.
Współdziel zgodne dane i obliczenia. Nie kopiuj całego rynku do każdego workera i nie mnoż zagnieżdżonych pul wątków.
Nie zmieniaj precyzji, metryki, przepisu treningu ani liczby foldów w celu skrócenia czasu.

Przed długim uruchomieniem zacommituj przetestowaną implementację i zamrożony plan. Zaktualizuj kontrakt, dokumentację i AGENTS.md, rozdzielając nowy protokół od historycznego.

Po zakończeniu etapu startowego:
- zapisz raport dziesięciu nowych ocen i wyników dziewięciu foldów;
- pokaż ranking według Y studenta;
- zapisz jedenastą propozycję TPE jako PENDING;
- podaj czas wykonania i komendę kontynuacji z dodatkowym budżetem;
- zacommituj małe wyniki i wypchnij właściwą gałąź roboczą, bez dużych danych i cudzych zmian.

Nie kończ na samym szkielecie, planie ani testach. Po zakończeniu starego pilota wykonaj cały opisany etap startowy nowego study.