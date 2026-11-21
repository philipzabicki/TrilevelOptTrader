# Wstrzymanie v4 i pomiary zasobów — 19 listopada 2026

Study zatrzymano 19 listopada o 12:32:54 CET po ukończeniu t85: 86 zakończonych ocen,
t86 PENDING bez wykonania. Najpierw zawieszono wyłącznie nadzorcę kolejnych prób;
bieżący koordynator i Student pracowali do końca. Po zapisaniu wyniku i propozycji t86
zakończono nadzorcę. Stan: `trilevel_v4_pause_20261119.json`.

Plan, ledger, rejestr konfiguracji, wybór Studenta i baza mają kopie w
`data/.trilevel-resource-benchmark-20261119/before`. Kod sprzed badania zachowano w
`baseline_src` obok tego katalogu. HEAD: `4fa74567cdcdc6e517371a45ca1282b384bb4818`;
repo zawierało zmiany niezatwierdzone, więc sam HEAD nie opisuje baseline'u.
Pełne SHA-256 plików źródłowych: `source_snapshot.json` w katalogu benchmarku.

Nie zmieniano batcha ani microbatcha treningu, wag, precyzji, seedów, kalendarza,
próbek, partii TPE, budżetów, celu ani księgowania. Odtworzenia nie są nowymi
obserwacjami optymalizatora. Propozycja t86 odtworzyła się dokładnie z 86 obserwacji,
z identycznymi parametrami, identyfikatorem nauczyciela i metadanymi samplera.
Artefakt: `trilevel_v4_pending_reproduction_20261119.json`.

Sprzęt i biblioteki: Windows, i7-13650HX (14 rdzeni, 20 CPU logicznych), 64 GB RAM,
RTX 4060 Laptop 8188 MiB, Python 3.14.5, NumPy 2.5.4, Numba 0.68.1.
Badany backend to CPU NumPy/Numba z pulą wątków. GPU i trening pozostają poza zmianami.
Systemowy plan zasilania pozostawiono bez zmian.

## Konfiguracje w toku i workery

Odtworzono pierwsze zapisane partie g1_RP, g1_VP, g2_MACD, g2_KC, g2_STOCH i g2_MA
z t83. Każda ma osiem konfiguracji i trzy foldy. Przed pomiarem wykonano rozgrzewkę
każdego wariantu. Pięć powtórzeń, rotowana kolejność wariantów; Stage przygotowano
wspólnie przed pomiarem generowania i oceny kandydatów. Ustawienie `inflight` ogranicza
liczbę konfiguracji w toku, a nie wielkość partii TPE ani batch treningu.

| Workery | Konfiguracje w toku | Mediana sumy sześciu partii | Min–max | Maks. RSS procesu |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 6, dotychczas | 25,927 s | 24,606–26,066 s | 3,404 GiB |
| 12 | 8 | 19,878 s | 18,659–19,957 s | 3,411 GiB |
| 16 | 8 | 19,734 s | 18,773–20,013 s | 3,406 GiB |
| 20 | 8 | 19,831 s | 18,355–20,035 s | 3,403 GiB |

Skrócenie mediany dla 12 workerów i limitu ośmiu to 23,33% (przepustowość ×1,304).
Różnice między 12/16/20 przy limicie ośmiu są małe i zakresy się nakładają.
Nie ma potwierdzonej przewagi większej puli.

Sprawdzano dokładną zgodność statusu, sum strat, score, kary przesunięć, wyników
każdego foldu, `start_tree`, liczby splitów Z, użytych kolumn i liczby wierszy.
Wszystkie warianty odtworzyły archiwum. Łącznie 1152 oceny konfiguracji z rozgrzewkami
(6 etapów × 8 konfiguracji × 4 warianty × 6 przejść); część mierzona to 960 ocen.
Czasy generowania i scoringu obejmują rzeczywiste dane
i transfery w RAM, nie samo dopasowanie na gotowych kolumnach.

RSS obejmuje utrzymywane Stage, zaakceptowane kolumny i alokator; nie jest osobnym
zapotrzebowaniem każdego wariantu ani szczytem całej produkcyjnej próby. Nie jest
to jeszcze pomiar całej selekcji ani całego triala.

## Wątki F0

Odtworzono Stage g2_MA (216 kolumn, trzy foldy po 24 576 minut treningu i 4096
walidacji). Każdy wariant miał rozgrzewkę i pięć rotowanych powtórzeń. Pomiar obejmuje
przygotowanie Stage, binning, F0, predykcje F0 i kontrolę. Odczyt zaakceptowanych
kolumn jest już rozgrzany. Tablice F0 treningu i walidacji oraz kody BASE+ porównano
po dtype, kształcie i bajtach; wszystkie zgodne.

| Wątki Numba F0 | Mediana | Min–max | Maks. RSS procesu |
| ---: | ---: | ---: | ---: |
| 1 | 20,241 s | 19,958–20,353 s | 1,403 GiB |
| 2 | 10,931 s | 10,788–11,101 s | 1,404 GiB |
| 4, dotychczas | 6,121 s | 5,965–6,362 s | 1,403 GiB |
| 8 | 6,208 s | 6,098–6,417 s | 1,403 GiB |
| 12 | 5,457 s | 5,350–5,845 s | 1,404 GiB |

12 wątków skróciło medianę badanego przygotowania o 10,85% względem czterech.
To mniejszy składnik niż generowanie i ocena konfiguracji; wyniku nie należy
przenosić procentowo na cały trial. Nie zmieniano wątków solvera Oracle'a.
Nie testowano nowej implementacji równoległego F0 w osobnych procesach.

## Windows EcoQoS

W tym samym procesie naprzemiennie przywracano automatyczną politykę Windows
i wyłączano throttling dla procesu (`ControlMask=5`, `StateMask=0`, jak w istniejącym
`high_qos`). Bez zmiany priorytetu, affinity ani systemowego planu zasilania.
Badano g1_RP, g2_MACD i g2_STOCH, po osiem konfiguracji, z dotychczasowym limitem
sześciu konfiguracji w toku. Rozgrzewka obu wariantów i pięć powtórzeń.

| Polityka procesu | Mediana sumy trzech partii | Min–max |
| --- | ---: | ---: |
| Automatyczna | 21,035 s | 19,736–21,356 s |
| Jawne wyłączenie throttlingu | 20,250 s | 19,767–20,466 s |

Mediana jest niższa o 3,73%, ale zakresy się nakładają. Nie potwierdzono dużego
zysku ani nie wykazano, że aktywne study było ograniczane przez EcoQoS.
Wyniki liczbowe i decyzje pozostają dokładnie zgodne. Pomiar nie uzasadnia zmiany
systemowego planu zasilania. Może nie opisywać innych warunków pracy w tle Windows.

## Pełne odtworzenie 2048 ocen

Oba warianty odtworzyły wszystkie 18 study t83, po 1024 konfiguracje w każdej generacji.
Po jednym długim przebiegu wariantu, w tym samym procesie, najpierw limit sześciu,
potem ośmiu. Workery: 12 w obu wariantach. Wszystkie propozycje (raw i canonical),
kolejność, wartości przekazane TPE, score'y i decyzje odtworzyły archiwum dokładnie.
Zachowano także regułę `CLOSED_BUDGET`: nadmiarowe propozycje ostatniej partii nie są
oceniane, a ucięta partia nie jest przekazywana do TPE.

| Limit konfiguracji w toku | Wszystkie oceny | Suma czasów 18 study | Obserwowany szczyt RSS |
| ---: | ---: | ---: | ---: |
| 6 | 2048 | 396,023 s | 5,725 GiB |
| 8 | 2048 | 357,069 s | 5,423 GiB |

Zmierzony zysk to 38,954 s, czyli 9,84% krótszy czas tej pracy (przepustowość ×1,109).
To bardziej reprezentatywny wynik niż 23,33% na wybranych sześciu partiach.
Nie jest to przyspieszenie całego triala. Stage/F0 i zaakceptowane BASE+ przygotowano
przed porównaniem i trzymano w RAM; pomiar obejmuje ponowne generowanie wszystkich
kandydatów, scoring, samplery TPE i kontrole zgodności, bez zapisu checkpointów,
treningu Studenta, nowego Oracle'a i eksportu etykiet. Przed tym testem były już
rozgrzane cache dyskowe/JIT poprzednich pomiarów. To jedna para długich odtworzeń;
nie wyznacza przedziału zmienności dla całego study.

Osobno odtworzono wszystkie 16 przyjętych bloków (192 kolumny ponad BASE25), z
równoczesnym generowaniem sześciu i ośmiu konfiguracji. Dtype, kształty i SHA-256
całych buforów zgadzają się z archiwalnymi blokami bitowo, także dla NaN.
Nie ograniczono tej kontroli do binów ani score'ów. Artefakt:
`trilevel_v4_resource_accepted_20261119.jsonl`.

## Stan po badaniu

Study pozostaje wstrzymane przy 86 ukończonych próbach i t86 PENDING. Plan,
ledger, rejestr, wybór Studenta i oba wcześniejsze amendmenty są bajtowo zgodne
z kopią po zatrzymaniu. Porównano schemat i zawartość wszystkich tabel bazy
Optuna z kopią, bez różnic. Podsumowanie maszynowe:
`trilevel_v4_resource_improvements_summary_20261119.json`.

Nie wdrożono jeszcze zmian wykonania do produkcyjnego selektora ani F0.
Jedyna zmiana istniejącego kodu `src` względem snapshotu to prezentacja pauzy w
`next_status.py`: status nie sugeruje już, że zatrzymane okno TPE nadal uruchamia próby.
Kod obliczeń, configi i launcher pozostają bez zmian. Narzędzie benchmarkowe zmienia
limit wyłącznie na swoich obiektach Evaluator, poza aktywnym study.

Najlepiej potwierdzony kandydat to 12 workerów i osiem konfiguracji w toku, przy
niezmienionej partii TPE ośmiu propozycji. 12 wątków F0 ma mniejszy, osobno zmierzony
zysk. Przed wdrożeniem należy zachować zamrożoną tożsamość study i jego klucze:
zwykła edycja hashowanego `select5.py` unieważnia plan. Badanie nie omija tego
zabezpieczenia i nie zmienia planu ani seedów w celu uruchomienia zmodyfikowanego kodu.

Walidacja: `test_trilevel_full_oracle`, `test_feature_generators_soft_v5` i
`test_perf_policy`: 30 passed, 3 skipped, 11,56 s. Pominięcia dotyczą istniejących
warunków dostępności Torch/artefaktów; nie są zaliczeniem GPU. Początkowy domyślny
tmp pytest miał Windows `PermissionError`; testy zakończono na nowym, prywatnym
`--basetemp` w katalogu benchmarku, z wyłączonym cacheprovider. Log:
`trilevel_v4_resource_tests_20261119.log`.

## Odtworzenie

Z katalogu repo, po wstrzymaniu study:

```powershell
$env:PYTHONPATH = 'src'
$env:NUMBA_NUM_THREADS = '12'
$env:OMP_NUM_THREADS = '4'
$env:POLARS_MAX_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
.venv/Scripts/python.exe benchmarks/benchmark_trilevel_v4_resources.py batches --repeat 5
.venv/Scripts/python.exe benchmarks/benchmark_trilevel_v4_resources.py f0 --steps g2_MA --repeat 5
.venv/Scripts/python.exe benchmarks/benchmark_trilevel_v4_resources.py batches --qos --steps g1_RP g2_MACD g2_STOCH --repeat 5
$steps = foreach ($g in 1,2) { foreach ($f in 'RP','VP','ADX','MACD','CHAIKIN','KC','BB','STOCH','MA') { "g${g}_$f" } }
.venv/Scripts/python.exe benchmarks/benchmark_trilevel_v4_resources.py batches --steps $steps --all-batches --variants 12:6 12:8 --repeat 1 --no-warmup
.venv/Scripts/python.exe benchmarks/benchmark_trilevel_v4_resources.py accepted
```

Surowe pomiary: `trilevel_v4_resource_batches_20261119.jsonl`,
`trilevel_v4_resource_f0_20261119.jsonl`, `trilevel_v4_resource_qos_20261119.jsonl`
i `trilevel_v4_resource_full_replay_20261119.jsonl`. Powtórzenie -1 jest rozgrzewką.
Skrypt nie zapisuje do study; czyta zapisane kolumny, etykiety i propozycje.
