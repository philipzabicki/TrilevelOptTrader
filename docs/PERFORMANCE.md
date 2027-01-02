# Wydajność — architektura, pomiary, decyzje

Stan: 2026-11-04, gałąź `perf/polars-numba`, punkt odniesienia: commit `a1054b1` (implementacja pandas).
Instrukcja przebudowy: [PERFORMANCE_REFACTOR.md](PERFORMANCE_REFACTOR.md). Wyjątki: [performance_exceptions.md](performance_exceptions.md).

## 1. Środowisko pomiarów

| Element | Wartość |
| --- | --- |
| System | Windows 11 Pro 10.0.26300, AMD64 (repo: skrypty PowerShell; Linux nie jest deklarowanym celem) |
| CPU | Intel i7-13650HX, 14 rdzeni / 20 wątków logicznych, bez limitu procesu/kontenera |
| RAM / dysk | 63,7 GB; D: ~180 GB wolne |
| GPU | NVIDIA GeForce RTX 4060 Laptop, 8 GB VRAM, sterownik 621.01 (CUDA UMD 13.5), compute 8.9 |
| Python | CPython 3.14.4 (MSC v.1944, 64 bit), `.venv` |
| Biblioteki (główny venv) | numpy 2.5.4, pandas 3.1.0, pyarrow 26.0.1, **polars 2.1.0**, matplotlib 3.11.2, psutil 7.2.2 (benchmark), numba 0.68.1 (tylko próba) |
| GPU (osobny venv, tylko próba) | cupy-cuda13x 14.2.0 (+ctk), CUDA runtime 13.2; potwierdzone obliczeniem na urządzeniu |
| Lockfile | brak w repo (requirements.txt z dolnymi granicami); wersje rejestruje harness w `benchmarks/results/*.jsonl` |
| Dane | trades_v2: 10,6 GB, 28 390 plików godzinowych Parquet (3 źródła); świece: 592 dni × 1440 minut = 852 480 wierszy |

Backendy potwierdzone rzeczywistym obliczeniem: Polars CPU (wszystkie przebiegi), Numba nopython (sygnatura
`(int64[::1] ×5)`, wynik zgodny), CuPy na RTX 4060 (wynik zgodny). **Polars GPU: brak wsparcia** na Windows —
`cudf-polars-cu12` nie ma dystrybucji (pip: ResolutionImpossible), `collect(engine=GPUEngine(raise_on_fail=True))`
zgłasza brak `cudf_polars`.

## 2. Punkty wejścia i koszty bazowe (pandas, `a1054b1`)

| Etap (polecenie) | Rodzaj pracy | Czas bazowy | Peak RAM | Udział / uwagi |
| --- | --- | --- | --- | --- |
| `trades` (S3 → Parquet) | sieć + parsowanie JSONL | godziny | – | 91–94% czasu to pobieranie (sidecary: `download_s`/`total_s`), parsowanie 6–9% → ograniczone siecią, nie przebudowane, nie uruchamiane (koszt S3) |
| `bars --build --workers 8` | tabelaryczne, 10,6 GB wejścia | **88,1 s / 84,2 s** | **10,6 GB** | największy koszt lokalny |
| `control-backtest` | ledger + ścieżki 850 k minut ×3 | 15,1–15,7 s | 1,4 GB | 60% to pętla po 14 173 settlementach z dostępem do atrybutów pandas wiersz po wierszu |
| `ohlcv-profile --no-fetch` | statystyki + 9 wykresów | 12,7–14,8 s | 1,8 GB | ~60% matplotlib; `groupby.apply` z lambdami |
| `report`, `readiness`, `audit-events`, `status`, `candles-check` | małe raporty | 7,3 / 6,9 / 5,7 / 5,5 / 1,5 s | ≤1,9 GB | import + wczytanie świec |

## 3. Wyniki przed/po

Pomiar: `benchmarks/harness.py` (proces potomny, czas ścienny, szczyt RSS całego drzewa procesów co 20 ms).
Krótkie przebiegi: 1 rozgrzewka + 5 powtórzeń, mediana [min–max]; pełny rebuild: 2 przebiegi każdego wariantu.
Surowe rekordy: `benchmarks/results/*.jsonl`.

| Etap | Rozmiar wejścia | Wariant | Czas bazowy | Czas nowy | Speedup | Peak RAM (baza → nowy) | Zgodność |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bars, pełny rebuild | 592 dni, 10,6 GB, 8 procesów | Polars + procesy (2 wątki Polars/proces) | 88,1 s; 84,2 s | 26,9 s; 27,1 s | **3,1–3,3×** | 10,6 → **5,0–5,2 GB** | 852 480 wierszy dokładnie¹ |
| bars, pełny rebuild | j.w., 12 / 16 procesów | j.w. | – | 25,6 s / 23,7 s | – | 6,0 / 7,4 GB | j.w. |
| bars, pełny rebuild | j.w., 1 proces | Polars (20 wątków) | ~500 s (szac. 592×0,85 s, niemierzone) | 126 s² | – | 2,4 GB | j.w. |
| bars, 7 dni (krach X.2025) | 7 dni, ~5 M transakcji | Polars, 1 proces | 6,25 s [6,16–6,34] | 1,84 s [1,81–1,90] | 3,4× | 2,05 → 1,37 GB | dokładnie¹ |
| bars, 1 dzień (kontrolny) | 945 k transakcji | Polars, 1 proces | 2,34 s [2,29–2,36] | 0,89 s [0,88–0,91] | 2,6× | 1,86 → 0,68 GB | dokładnie¹ |
| control-backtest | 850 392 min ×3 scenariusze, ×2 (powtarzalność) | wektorowy blok fundingu + skan Polars | 15,1 s [15,1–15,6] | 9,3 s [9,3–9,5] | 1,6× | 1,4 → 2,1 GB | ledger, ścieżki, ref. fundingu, tabele, PNG: identyczne bajtowo; digest `f73a6c3518dda2bd` |
| ohlcv-profile | 852 480 min | `daily()` w Polars, wczytanie Polars | 14,8 s [14,4–15,0]³ | 12,9 s [12,8–13,1] | 1,1× | 1,8 → 2,0 GB | tabele: 11 komórek różni się o ≤2,1·10⁻¹⁶ wzgl. (kolejność sumowania) |
| readiness | – | adapter pandas | 6,9 s | 6,5 s | 1,07× | 0,9 → 1,35 GB | manifest identyczny |
| audit-events | – | adapter pandas | 5,7 s | 4,8 s | 1,2× | 1,9 → 2,4 GB | manifest identyczny |
| report | – | adapter pandas | 7,3 s | 7,0 s | 1,04× | 1,3 → 1,55 GB | raport identyczny poza datą/wolnym miejscem |

¹ Kryteria z góry (`benchmarks/compare_bars.py`): wszystkie kolumny dokładnie (z maską braków), `volume_quote`
wzgl. ≤1e-12 (zmierzone maks. 9,8·10⁻¹⁶). Wyjątek opisany w §5: 187 620 wartości `first_trade_ns`/`last_trade_ns`,
w których baza zaokrąglała ns przez float64 — akceptowane tylko przy równości `baza == int(float64(nowe))`.
Porównano też z promowanym zbiorem `market-2_parser2.0_cls2.1`: ten sam wynik.
² zmierzone przed ostatnią optymalizacją odczytu (wybór kolumn per źródło, deduplikacja `is_first_distinct`).
³ ten sam wariant bazowy zmierzony wcześniej: 12,7 s [12,4–15,5]; różnica bazy między seriami pokazuje szum ~15%.

Wzrost RAM w poleceniach legacy: w procesie działają oba silniki (Polars + pandas) i konwersja adaptera.

## 4. Który backend gdzie

| Etap | Backend | Równoległość |
| --- | --- | --- |
| `bars` (budowa dnia) | Polars: skan wielu plików jednym planem lazy, filtr czasu, `is_first_distinct`, stabilny sort, jeden `group_by` z wyrażeniami warunkowymi; NumPy dla siatki 1440 minut i dzielenia e8→float | procesy `spawn` (1 dzień = 1 zadanie, `chunksize=4`); w każdym workerze `POLARS_MAX_THREADS = cpu_count // workers`, ustawione w środowisku przed startem workera |
| `load_bars` / `scan_bars` | Polars `scan_parquet` z jawnym schematem (rzutuje null-typowane `gap_kind` starych plików) | wątki Polars |
| `control-backtest` | silnik scenariuszy: NumPy (blok fundingu kolumnowo, `np.cumsum` = sekwencyjne sumowanie jak dawna pętla); reszta modułu pandas (legacy) | brak: kroki ledgeru zależą od salda; scenariusze są lekkie (<0,3 s), pula procesów nie zwróciłaby kosztu startu |
| `ohlcv-profile` | `daily()` i wczytanie w Polars; reszta pandas + matplotlib | brak (matplotlib jednowątkowy) |
| pozostałe raporty | pandas przez `pandas_compat.load_bars_pandas` (dokładnie dawne dtypes) | – |

Pomiar konfiguracji wątków (pełny rebuild, 8 procesów): 2 wątki Polars/proces → 27 s, 5,0 GB; pełne pule
(20 wątków/proces) → 31,7 s, 12,0 GB. Domyślny `run_full.ps1` zostaje przy `--workers 8` (12 procesów: −5%, w granicach
szumu; 16: −12% przy +2,4 GB).

## 5. Znaleziska merytoryczne (oddzielone od przyspieszenia)

1. **Utrata precyzji `first_trade_ns` / `last_trade_ns` w bazie.** W dniach z minutami bez pokrycia lewy join
   zamieniał kolumny na float64 przed rzutowaniem na Int64, więc znaczniki epoch-ns (~1,7·10¹⁸ > 2⁵³) były
   zaokrąglane (np. `…260096999936` zamiast `…260097000000`). Dotyczy 187 620 wartości w promowanym zbiorze.
   Nowa implementacja zapisuje wartości dokładne. Kolumny są diagnostyczne (nie wchodzą do OHLCV, statusów, jakości
   ani backtestu). Promowany zbiór **nie został przebudowany** — decyzja o ponownej promocji należy do użytkownika.
2. **Liczniki zdarzeń off-book w minutach bez transakcji rynkowej** są zachowywane tylko, gdy w całym dniu
   danego źródła nie ma żadnej transakcji rynkowej (efekt przypisania kolumny do pustej ramki w pandas). Port Polars
   **odtwarza** to zachowanie (test `test_offbook_only_minute_counts_dropped_when_the_day_has_market_trades`
   przechodzi też na bazie). Ujednolicenie wymaga osobnej decyzji (zmienia `n_offbook` itp.).
3. **Polars liczy `kolumna / skalar` jako mnożenie przez odwrotność**, co daje różnicę 1 ulp względem IEEE `/`
   (np. 657628000/1e8 → 6.576280000000001). Konwersje e8→float w `bars` wykonuje więc NumPy (`bars.div_e8`).
   Każdy przyszły port dzielenia przez stałą powinien to uwzględnić.

## 6. Ocenione i odrzucone

| Kandydat | Pomiar | Decyzja / przyczyna |
| --- | --- | --- |
| CuPy dla agregacji minutowej (`benchmarks/gpu_aggregate_trial.py`) | rdzeń agregacji dnia 2025-10-10 (940 k wierszy): Polars 17,2 ms, CuPy 7,5 ms łącznie (H2D 3,5 + kernele 3,7 + D2H 0,2 ms), VRAM puli 66 MB; wyniki zgodne (int dokładnie, quote 1e-14) | **przegrywa w skali etapu**: rdzeń to ~10% budowy dnia (dominują dekodowanie Parquet i deduplikacja), jedna GPU współdzielona przez 8–16 procesów, koszt inicjalizacji CUDA w każdym procesie; `scatter_add` sumuje atomowo (kolejność nieustalona). Nie wdrożone |
| Polars GPU engine | – | **brak wsparcia** (Windows, brak `cudf-polars`) |
| Numba dla tej samej agregacji | 5,0 ms vs Polars 17,2 ms; pierwsze wywołanie z cache 0,33 s/proces, kompilacja 0,8 s; nopython potwierdzony | nie wdrożone teraz: zysk ≤~12 ms/dzień z ~150 ms; pełny kernel (remisy, klasy zdarzeń, warianty OHLC) to największy kolejny kandydat — szacunek, nie wynik: −15–20% etapu `bars` |
| Numba dla symulatora `trilevel_v1.sim` | – | **nie dotyczy teraz**: pętla po minutach jest fixture’em integracyjnym, nie ścieżką produkcyjną; zostanie oceniona przy etapie Oracle (wiele sygnałów) |
| Równoległe renderowanie wykresów (procesy) | – | nie wdrożone: każdy proces musiałby dostać ~850 k wierszy (serializacja) i importować matplotlib; Agg nie jest bezpieczny wątkowo. Wykresy pozostają największym kosztem `ohlcv-profile`/`control-backtest` |
| Pula procesów dla scenariuszy control-backtest | silnik 3 scenariuszy: ~0,75 s na przebieg | nie wdrożone: koszt startu `spawn` (~1 s) większy od pracy |
| Ekstrakcja S3 | 91–94% czasu pobieranie | nie dotyczy: ograniczona siecią; uruchomienie kosztuje (requester pays) |

## 7. Komendy odtworzenia

```powershell
# zależności benchmarku (psutil; numba/cupy tylko do prób)
.\.venv\Scripts\python.exe -m pip install -r benchmarks\requirements.txt
# punkt odniesienia w osobnym checkoucie (bez drugiego pipeline'u w repo)
git worktree add --detach ..\tot_baseline a1054b1
$base = (Resolve-Path ..\tot_baseline\src).Path
# pełny rebuild do katalogu tymczasowego (nigdy do promowanego zbioru), baza i nowy kod
.\.venv\Scripts\python.exe benchmarks\harness.py --name bars_full_w8 --label baseline --src $base -- benchmarks\bench_bars.py --start 2025-03-01 --end 2026-11-05 --out $env:TEMP\bars_base --workers 8
.\.venv\Scripts\python.exe benchmarks\harness.py --name bars_full_w8 --label new -- benchmarks\bench_bars.py --start 2025-03-01 --end 2026-11-05 --out $env:TEMP\bars_new --workers 8
.\.venv\Scripts\python.exe benchmarks\compare_bars.py $env:TEMP\bars_base $env:TEMP\bars_new
# krótkie przebiegi: --repeat 5 --warmup 1, np.
.\.venv\Scripts\python.exe benchmarks\harness.py --name control_backtest --label new --repeat 5 --warmup 1 -- -m hlhist control-backtest
# porównanie wyników control-backtest (skopiuj katalog wyników bazy przed uruchomieniem nowego kodu)
.\.venv\Scripts\python.exe benchmarks\compare_control_backtest.py <wyniki_bazy> data\results\control_backtest\market-2_parser2.0_cls2.1_end20261103
# próba GPU/Numba (osobny venv z cupy-cuda13x[ctk], numba, polars, orjson)
<venv-gpu>\Scripts\python.exe benchmarks\gpu_aggregate_trial.py --day 2025-10-10 --backend all
```

`control-backtest`, `ohlcv-profile` i `report` nadpisują pliki w `reports/` (różnią się tylko nagłówkiem z datą);
po pomiarze `git checkout reports`.

## 8. Kontrola regresji

- `tests/test_perf_policy.py` (część `pytest`; w repo nie ma osobnego CI): parsowanie `ast` — import pandas tylko w
  modułach z listy wyjątków, ścieżki rdzenia (`bars`, `parsers`, `io`, `layout`, `config`) bez pandas, liczba wywołań
  `iterrows/itertuples/apply/applymap/to_dicts/iter_rows/map_elements/map_rows` nie rośnie ponad zapisane limity.
  Komentarze i teksty nie są dopasowywane.
- Testy zgodności: równoważność wektorowego `reclassify` ze skalarnym klasyfikatorem dla wszystkich wartości,
  zachowanie liczników off-book, adapter pandas (dtypes jak dawny loader), deduplikacja z nullami.
- Ciężkie benchmarki uruchamia się ręcznie na znanym sprzęcie (bez progów czasu w testach).
- Testy GPU: brak w zestawie `pytest` (żaden etap produkcyjny nie używa GPU); próba GPU jest skryptem, który przy
  `--backend gpu` bez CuPy/urządzenia kończy się błędem, a nie przejściem na CPU.

## 9. Pozostałe ograniczenia

- pandas pozostaje w 20 modułach legacy (lista i warunki usunięcia: performance_exceptions.md); migracja raportów
  i silnika `trilevel_v1` nie była w tym przebiegu największym kosztem.
- Wykresy matplotlib (~4 s w control-backtest, ~7 s w ohlcv-profile) są teraz największym kosztem tych poleceń.
- Pomiary z jednej maszyny (laptop: możliwy wpływ termiki — patrz rozrzut bazy ohlcv-profile).

## 10. Oracle V1 (etap Oracle, 2026-11-04)

Nowe ścieżki obliczeniowe: solver DP (`oracle_solver.py`), replay (`replay.py`), cechy (`features_v1.py`),
wykonanie decyzji Studenta (`student.signals_to_trades`), populacja (`population.py`). Pandas nie wchodzi do
żadnego z nowych modułów (granica: `benchmark.market_arrays`, patrz performance_exceptions.md).

| Element | Backend i powód | Pomiar (pełny zakres 850 392 min, ta sama maszyna) |
| --- | --- | --- |
| Solver | Numba nopython, `cache=True`, float64; Li Chao O(N log N); jeden przebieg sekwencyjny (stan zależy od poprzednich minut — bez równoległości wewnątrz) | `O00_ref` 1,03 s (mediana 3 powtórzeń po JIT), `O08_edge100bp` (segmenty, O(N log² N)) 9,1 s; stan 212 MB, szczyt alokacji 260 MB; czas ~liniowy w N (tabela: `reports/tables/oracle_v1/solver_scaling.csv`) |
| Pełny przegląd | czysty Python, tylko fixture'y ≤ 10 punktów wykonania (3^m sekwencji) | kontrola, nie ścieżka produkcyjna |
| Replay | NumPy + zweryfikowane funkcje etapu 4; funding kolumnowo (`np.cumsum` = sumowanie sekwencyjne), pętla Pythona tylko po transakcjach (zależność od salda), `fill_fee` memoizowany per znacznik czasu | 84 381 transakcji `O00_ref`: 7,8 s; Student na oknie 30 dni: < 0,5 s |
| Cechy | kernele Numba (deque dla rolling max/min, sumy kroczące z resetem na luce), liczone raz na cały zakres i zapisywane jako `.npy`; workery czytają `np.load(mmap_mode="r")` (brak kopii zbioru na proces) | 35 transformacji: kilka sekund jednorazowo (cache kluczowany hashem danych i kodu cech) |
| Wykonanie decyzji Studenta | Numba (pętla po minutach, stan pozycji) | pomijalne |
| Populacja | procesy `spawn` (1 zadanie = Oracle × fold), 6 procesów × ≤3 wątki LightGBM; `POLARS_MAX_THREADS=2`, `NUMBA_NUM_THREADS=1`, `OMP_NUM_THREADS=1` ustawione przed startem puli | pilot `O03_hold60`/V1 (1 proces, bez obciążenia puli): 59 s, szczyt RSS 1,7 GB; pełne liczby w `reports/oracle_population_oos.md` §6 |

Ocenione i odrzucone / niezastosowane:

- GPU dla solvera: DP jest sekwencyjny w czasie, cały przebieg < 2 s na CPU — brak pracy, która zwróciłaby
  transfer i synchronizację (nie mierzone; uzasadnienie z budowy algorytmu, zgodnie z instrukcją etapu).
- GPU dla LightGBM: niezweryfikowane (brak pomiaru); modele trenują się w sekundach na ~10⁵ wierszy.
- Macierz par wejście/wyjście O(N²): wykluczona konstrukcyjnie (Li Chao).
- `sim.simulate` (pętla pandas po minutach) nie jest używany przez Oracle.

Znalezisko: `math.floor` w Numba zwraca int64 i przepełnia się dla > ~9,2·10¹⁸ lotów — przy hindsight equity
> 1e19 USDC solver przestawał otwierać pozycje (wykryte na pełnym przebiegu, poprawione na `np.floor`, test
`test_huge_equity_keeps_trading`).

Uwaga o pomiarach: podczas przebiegów populacji na maszynie działało kilkanaście innych procesów Pythona
użytkownika (~7–8 rdzeni łącznie, zmierzone); czasy zadań populacji są więc zawyżone względem bezczynnej maszyny.

Odtworzenie: `scripts/run_oracle_v1.ps1` (testy kontrolne → `oracle-reference` → `oracle-population`).

## 11. Rodzina Oracle (f, h_min, epsilon) (2026-11-04)

Nowa ścieżka: `oracle_budget.py` (warstwowy dokładny DP po liczbie otwarć K, h_min w czasie rzeczywistym, zapytania
Q), orkiestracja `oracle_family.py`, raport `oracle_family_report.py`. Pandas nie wchodzi do żadnego z modułów.
Sprzęt jak w §1 (i7-13650HX, 20 wątków logicznych, 64 GB RAM); Python 3.14.4, Numba 0.68.1, NumPy 2.5.4, Polars 2.1.0.

| Element | Backend i powód | Pomiar |
| --- | --- | --- |
| Tryb `unlimited` (bez K) | istniejący solver V1 (`oracle_solver._forward`, Numba, Li Chao) ze stanem początkowym | 0,3–0,9 s na punkt (pełny zakres, 850 392 min) |
| Warstwy K | Numba nopython, `parallel=True`: wavefront — warstwa i liczy blok czasu b (8192 min) w kroku i+b (`prange` po warstwach aktywnych w kroku); bloki tej samej warstwy sekwencyjnie (Li Chao zależy od poprzednich minut) | pełny zakres, 8 wątków: forward ≈ 0,038–0,045 s/warstwę, cały punkt (forward + rekonstrukcja) ≈ 0,08–0,10 s/warstwę; f32 (K = 18 897): 1554 s |
| Rekonstrukcja ścieżki | checkpointy co ~√K warstw (RAM do `checkpoint_ram_mb`, nadmiar zrzucany do `.npy`), ponowne liczenie jednego segmentu na raz | f32: 137 checkpointów, 0 zrzuconych, bufor segmentu 3,9 GB; szczyt RAM procesu 8,3 GB |
| Zapytania Q | stan po akcji → kontynuacja przez ten sam solver (warstwy K − użyte) | patrz tabela niżej |
| Kontrola | pełny przegląd (`oracle_exhaustive.enumerate_paths`), czysty Python, fixture'y ≤ 10 punktów | 15 testów `tests/test_oracle_family.py`, ~100 s |

Wynik nie zależy od liczby wątków, rozmiaru segmentu ani zrzutu checkpointów (test
`test_threads_segments_spill_identical`; kontrola na pełnym zakresie niżej — bitowo identyczne trades i objective).

Skalowanie wątków (pełny zakres, K = 96, h_min = 0, po JIT, mediana z 3 powtórzeń, maszyna ~bezczynna po przebiegach;
skrypt jak `scratchpad/bench3.py`: `solve_family(g, 96, 1, threads=P)`):

| P | cały punkt [s] (min–max) | forward [s] | przyspieszenie całości |
| --- | --- | --- | --- |
| 1 | 26,00 (25,92–26,09) | 12,80 | 1,0× |
| 4 | 10,37 (10,26–11,35) | 4,52 | 2,5× |
| 8 | 9,12 (8,85–9,16) | 3,75 | 2,9× |
| 12 | 7,79 (7,52–7,91) | 3,25 | 3,3× |
| 14 | 7,76 (7,76–7,79) | 3,12 | 3,4× |

Przy małym K wavefront ma mało warstw jednocześnie aktywnych (rozbieg/wybieg), dlatego skalowanie się spłaszcza;
przy dużym K (tysiące warstw) aktywnych zadań jest do ~104 (liczba bloków). Kalibracja i pełny zakres liczyły się
na 8 wątkach, audyt f1_h30 na 14 (pozostałe audyty na 8); domyślnie zalecane `--threads 14` (RAM: szczyt 8,3 GB
dla f32).

Mikrobenchmark Q (pełny zakres, 8 wątków, przed audytem; czas jednej legalnej akcji):

| konfiguracja | K | rozwiązanie referencyjne | Q przy 10% okresu | Q przy 90% okresu |
| --- | --- | --- | --- | --- |
| funl_h0 / h120 / h480 | — | 0,3–0,9 s | 0,3 s | 0,04–0,06 s |
| f0.25_h0 | 147 | 16,6 s | 14,3 s | 0,5 s |
| f1_h30 | 590 | 63,4 s | 50 s | 1,5 s |

Na tej podstawie audyt Q/ε obejmuje tylko konfiguracje unlimited i o małym K (budżet w `configs/oracle_family.json`
`audit.budget_note`); dla K ≥ 2000 jedno zapytanie kosztuje minuty.

Ocenione i odrzucone / niezastosowane:

- Naiwne DP stanów (t, k, pozycja, wejście): O(N²·K) — wykluczone konstrukcyjnie; warstwy + Li Chao dają O(K·N log N).
- Pełne tablice wszystkich warstw w RAM (K × N × kilka float64): dla f32 > 500 GB — zastąpione checkpointami.
- GPU: każdy blok warstwy jest sekwencyjną strukturą Li Chao (zależność od poprzednich minut), a równoległość
  wavefront ma ≤ liczba bloków (~104) zadań na krok — za mało jednorodnej pracy na GPU; nie mierzone (uzasadnienie
  z budowy algorytmu).
- Punkty z K > `max_layers_per_point` (20 000) i K < N_unl nie są liczone dokładnie (status `BOUNDS_ONLY`, granice
  z wykonalnych ścieżek, po replayu). Koszt f64 na pełnym zakresie oszacowany na ~1 h na punkt.

Uwagi o pomiarach: kalibracja (13:35–15:17) liczyła się przy CPU ~100% zajętym przez inne procesy użytkownika
(nie zatrzymywane) — jej czasy są zawyżone (f16: 2741 s vs 774 s dla większego K na pełnym zakresie później).
Pełny zakres i audyt liczyły się przy częściowym obciążeniu (pomiar LoadPercentage 16–65% łącznie z tym przebiegiem).

Odtworzenie: `scripts/run_oracle_family.ps1` (testy → `oracle-family --stage calibrate|full|audit|report`).

### 11.x Korekta epsilon v2 (2026-11-04)

`python -m hlhist oracle-epsilon --stage run --threads 14` (configs/oracle_epsilon_v2.json): bez ponownego
rozwiązywania rodziny — 153 wiersze Q i 24 punkty odczytane z pełnego runu (klucz `615f4b7bd27e989d_6a7e67a71486a96b`),
nowe zapytania Q tylko dla świadków W1/W2 (stan W1 i późniejsze stany audytu na ścieżce W1, memo między ε).
Pomiar: 289 s ściany łącznie z wczytaniem danych (funl_h0 33 s, funl_h120 8 s, funl_h480 3 s, f0.25_h0 79 s,
f1_h30 163 s), szczyt RAM 3,2 GB, wyniki 0,08 MB. Backend: ten sam Numba wavefront co audyt rodziny; zmiana nie
dotyczy ścieżki obliczeniowej solvera (moduł poza hashem kodu), więc bez benchmarku przed/po.

### 11.y Targety ocen akcji dla każdej minuty (2026-11-04)

`python -m hlhist oracle-targets --stage run --threads 14` (configs/oracle_action_targets.json, kontrakt
docs/oracle_action_targets_contract.md). Zadanie: ~1,7 mln zapytań Q na (okres, Oracle) — 24 pary + f = 0, dwa
okresy. Bezpośrednie API (`oracle_budget.action_values`, DP w przód z każdego stanu) kosztuje 0,3 s – minuty na
zapytanie (tabela wyżej) → miesiące CPU; nieprzyjęte.

Architektura (pomiary na pełnym zakresie, 14 wątków, i7-13650HX, numba 0.6x, CPU współdzielony z innymi procesami
użytkownika — nie zatrzymywanymi):

1. Relaksacja wsteczna bez podłogi lota (`oracle_relaxed`): Numba, Li Chao po Z, wavefront po warstwach budżetu
   (jak solver w przód). Unlimited: 0,4–0,5 s; f1_h0 (590 warstw) 34 s; f16_h0 (9448 warstw) 370 s.
   Przechowywane pasmo warstw `r_ref ± (8, 128)`: ~8 GB dla dużego K (64 B na komórkę: F, O, Oe, nxt, G (float32 w
   górę), O2; W liczone z F i O). Pełne tablice wszystkich warstw nie mieszczą się (f97.4: 57 520 × 850 392).
2. Dokładne Q (`oracle_bnb`): przycinane przeszukiwanie w przód w arytmetyce solvera, `prange` po zapytaniach
   (stała permutacja zapytań wyrównuje obciążenie statycznych porcji). Kroki: minuty z żywymi stanami; bloki 64
   minut pomijane po maksimach blokowych (f0.25: liczba przetwarzanych minut ↓ ~80×). Inline funkcji dostępu do
   pasma: 1,4× na kroku. Mierzone na równomiernych próbkach 6000 zapytań: funl_h0 0,69 ms/zapytanie (ściana,
   14 wątków), funl_h480 1,33 ms, f1_h0 0,28 ms, f0.25_h0 0,18 ms → 5–20 min na (okres, Oracle).
3. Certyfikowany ogon (tolerancja 1e-10 względnie): funl_h0 16 ms → 0,74 ms na zapytanie (22×); bez niego pełny
   przebieg trwałby dni. Szerokość przedziału ≤ 2e-10 w log (zadeklarowana tolerancja `EXACT`: 1e-9).

Pełny przebieg (2026-11-04 21:29 – 2026-11-05 17:48, kod targetów `a66f781559cda44d`; szczegóły i limity per
wywołanie w `data/results/oracle_targets/v1/run_notes.json`, raport §8, §8a): 46 partycji (23 Oracle'e × 2 okresy),
50,1 mln zapytań, suma czasów partycji 15,8 h (relaksacja 1,8 h, wyszukiwanie 13,3 h), szczyt RAM procesu 10,9 GB,
tabele 2,19 GB. Przykłady (pełny okres, 14 wątków): f0.25_h0 317 s, f1_h0 498 s, f4_h0 889 s, f8_h0 1286 s
(relaksacja 187 s), f13.4_h30 1362 s, funl_h0 1177 s; kalibracja na 10 wątkach przy równoległych przebiegach:
1,2–2× dłużej na partycję. Przebiegi równoległe (10 + 6 + 4 wątki na 20 wątkach logicznych) zamiast jednego —
łączna przepustowość ta sama lub wyższa (część pracy partycji jest jednowątkowa: tabele, replay, audyt).

Limit wykonalności: przy małej gotówce (pierwsze ~3 miesiące) i dużym K przycinanie nie zawęża zbioru pozycji
(luka relaksacji ~5e-5 w log przekracza różnice wartości wielu kontynuacji). f16_h0: 426 / 375 zapytań przepełnia
się (limit 4096). f32_h0: ~78% zapytań z porcji początkowych przepełnia się przy każdym limicie (4096: ~8 s pracy
wątku na zapytanie → ~2 doby na partycję; 256: nadal wolno), ukończone mają 1 żywą pozycję → limit 32: 6809 s
(pełny, 4 wątki) / 9591 s (kalibracja, 6 wątków), 276 700 / 275 913 zapytań `ERROR` (98% wierszy dni 0–90, ~9%
dni 90–180). Ponowna próba przy tym samym limicie jest pracą jałową (~35 min) — przy kolejnym przebiegu limit
ponownej próby powinien być większy albo pominięty. f64_h0 / f97.4_h0: dokładne przeszukiwanie referencji od
startu przepełnia się przy 8192 → BLOCKED (relaksacja pasma zastępczego 55 min na 4 wątkach). Ponowna próba z
limitem 32 768 dla 426 zapytań f16 działała 7 h bez wyniku (bez checkpointu i postępu) — przerwana. Dalsze
przyspieszenie / dokładność dla dużego K przy małej gotówce wymaga ciaśniejszych granic dla zaokrąglenia lota
(nie wdrożone).

Ocenione i odrzucone: sama relaksacja jako wartość (błąd do ~5e-5 w log przez zaokrąglenie lota — nie dokładne);
pasmo ±3/12 (dla f16 stany dryfują ~100 warstw nad referencję przy bliskich remisach na małej gotówce → luźne
granice Lagrange'a i eksplozja stanów); memo W/F per minutę bez inline (wolniejsze); GPU (sekwencyjne pętle po
minutach jednego zapytania i nieregularna liczba żywych stanów — praca nie jest jednorodnymi partiami; nie mierzone).

## 12. Uzupełnienie targetów Oracle (2026-11-07/08, `oracle-targets-fill`)

Sprzęt jak §1 (20 wątków logicznych, 64 GB RAM; Python 3.14.5 — `.venv` przepięty z usuniętego 3.14.4 na 3.14.5,
ta sama wersja minor/ABI, pakiety bez zmian), CPU (GPU nie dotyczy: sekwencyjne przeszukiwanie z nieregularną liczbą
stanów; nie mierzone). Kod: kernele `oracle_bnb` / `oracle_relaxed` / `oracle_budget` / `replay` bez zmian od
`a0d4c89`; zmiany tylko w orkiestracji (`oracle_targets_fill.py`).

Przyczyna braków i naprawa (pomiar na reproduktorach `data/results/oracle_targets/v1/reproducers.parquet`): stany
z dużo większym pozostałym budżetem niż referencja leżały nad zapisanym pasmem relaksacji (`band_up` 128) i miały
tylko luźną granicę Lagrange'a. Szersze pasmo (448) = ta sama dokładna relaksacja dla większej liczby warstw:

| przypadek | pasmo 128/256 (baza / a1) | pasmo 448 |
|---|---|---|
| f16 nieudane (24 reproduktory) | przepełnienie listy żywych pozycji (4096; retry 32 768 > 7 h) | wszystkie OK, < 0,01 s, max_live 1 |
| f32 nieudane przy 256 (16) | przepełnienie (4096), 1–2 mln zdominowanych otwarć | OK, ≤ 0,01 s, max_live ≤ 41 |
| f32 początek okresu (10) | przepełnienie przy 128 (wcześniej limit 32) | OK, ~0,15 s, max_live ≤ 33, ~4,5 tys. otwartych |

Koszt: pasmo 448 ~25,5 GB RAM niezależnie od K (RSS procesu 23–28 GB) → jedno zadanie z pasmem naraz; relaksacja
6–68 min (∝ K), wyszukiwanie: f64/f97.4 pełne 1,67 mln zapytań 30–50 min (10–14 wątków). Referencje f64/f97.4:
wznawialny warstwowy DP rodziny (checkpointy warstw co ⌊√K⌋ + 1, ~2 GB RAM, 3–10 wątków): forward 36–90 min,
rekonstrukcja 40–90 min; checkpointy do 4,6 GB na referencję (usuwane po zapisie). Łączny czas ścienny tej sesji
~3,5 h (21:55 – 01:26), dodatkowe miejsce na dysku: katalogi `_fill` ~1,0 GB (+ stary nieużywany cache pasma
`_cache/full_f32_h0_8afef13fab2a` 7,7 GB z 2026-11-05, nieusunięty). Szczegóły per próba: raport targetów §8b.

## 13. BASE — cechy historii i live (2026-11-08, `base-1.0`)

Sprzęt i wersje jak §1 (Python 3.14.5, polars 2.1.0, numba 0.68.1, numpy 2.5.4). Dane: 850 392 minuty zamrożonego
zakresu, 591 partycji dziennych. Pomiar: `benchmarks/harness.py` (czas ścienny, szczyt RSS drzewa procesów), rekordy
`benchmarks/results/base_build_full.jsonl`; `commit: unknown` w rekordach = brak `git` w PATH PowerShella (kod:
gałąź `perf/polars-numba` nad `9165161`, `code_id` w manifeście). Kontrakt: [base_features_contract.md](base_features_contract.md).

| Etap | Backend / równoległość | Pomiar |
| --- | --- | --- |
| cechy świecowe (7) + streak | kernel Numba nopython `_candle_kernel` (`cache=True`), jedna sekwencyjna pętla ze stanem; ta sama funkcja dla batch i `update_closed_candle` | cały zakres jednym wywołaniem z ramką rdzenia: 0,094–0,099 s (3 powt.) vs ta sama definicja w wyrażeniach Polars (bez kalendarza): 0,243–0,255 s → kernel |
| kalendarz | NumPy z czasu decyzji | w pomiarze powyżej |
| rozszerzenia | NumPy (e8 int, `searchsorted` dla fundingu) | część `compute_s` |
| pełny build (`--force`) | odczyt/obliczenia sekwencyjnie (zależny stan), zapis dni w puli wątków I/O (`BASE_WRITE_THREADS`, domyślnie 4) | 1 wątek: 15,9 s [15,8–15,9]; 4: 5,31 s [5,27–5,31]; 8: 5,30; 16: 5,23 (×2 każdy); RSS ≤ 245 MB |
| pierwszy build (przed pulą, zapis + checkpoint co dzień) | – | 29,5 s, 233 MB (zapis 21 s z 24,6 s: 3 × fsync na dzień na dysku synchronizowanym) |
| resume bez zmian | pominięcie dnia po meta (code_id, sha256 wejść, stan początkowy) | 1,83 s [1,83–1,83] ×3 (start procesu + manifest) |
| JIT | – | kompilacja po zmianie kodu ~0,59 s; ładowanie z cache ~0,23 s/proces |
| incremental (live) | `BaseState.update_closed_candle` (kernel z 1 wierszem) | ~14 µs/minuta po rozgrzaniu (850 392 wywołań, 12,1 s z restartami) |

Wybór: sekwencyjny stan streaka i zmian jednominutowych nie jest równoleglony; równoległy jest tylko zapis gotowych
dni (I/O zwalnia GIL). Pula wątków ponad 4 nie skraca czasu (ograniczają sekwencyjny odczyt i obliczenia ~3 s).
GPU nie użyte i nie mierzone: obliczenia to ~0,1 s kernela + ~3 s budowy ramek/rozszerzeń na ~5 s całości, reszta to
I/O; transfer i inicjalizacja CUDA nie skróciłyby zadania. Polars GPU nadal niedostępny (§1). Pandas nie występuje
w nowych modułach (`base_*.py`).

## 14. Generatory cech i selekcja pseudo boost gain (2026-11-08, `featgen`) — HISTORYCZNE, patrz §15

Kod `src/trilevel_v1/featgen/` (commit `537b0b6`), kontrakt [feature_generators_contract.md](feature_generators_contract.md),
raporty [audyt MA](../reports/feature_generators_ma_audit.md) i [pilot](../reports/feature_generators_pilot.md),
benchmark `benchmarks/featgen_bench.py` → `benchmarks/results/featgen_bench.json`. Sprzęt jak §1 (i7-13650HX,
63,7 GB, CPython 3.14.5, numba 0.68.1, polars 2.1.0, lightgbm 4.7.0, TA-Lib 0.8.3 tylko w testach).

| Etap | Backend / równoległość | Pomiar (pełny szereg 850 392 min) |
| --- | --- | --- |
| kernele MA (`ma_run`) | Numba nopython, `cache=True`, jedna sekwencyjna pętla ze stanem float64; ta sama funkcja batch / porcje / live | rekurencje 4–5 ns/świeca (EMA, DEMA, TEMA, RMA), okna 17–54 ns (WMA, LINREG, SMA, TRIMA, HMA), FIR ~1,4·p ns (p = 2000: ~3 µs) — audyt MA §3 |
| wskaźniki złożone | etapy MA (Numba) + NumPy między etapami; deque min/max w Numba (O(1)) | MACD 0,046 s, BB 0,081, KC 0,037, ADX 0,10, STOCH (n = 500) 0,15, CHAIKIN 0,065 (mediana z 5) |
| VP / RP | Numba (port 1:1 źródła), stan = profil binów | VP 0,11 s, RP 0,63 s |
| probe (biny + histogram + 3 oceny chronologiczne) | Numba, jedna kolumna ~0,03–0,05 s | ADX (5 kolumn) 0,20 s, VP / RP (7) 0,23–0,30 s |
| baseline OOF / kontrola finalisty | LightGBM CPU, 16 wątków, 5 foldów × 3 akcje, co 2. wiersz | ~6–12 s na zestaw (tabela kosztów w raporcie pilota) |
| zimny JIT | – | ~4,0 s pierwsza kompilacja dyspozytora MA + ≤0,6 s / rodzina (pusty `NUMBA_CACHE_DIR`); z cache 0,27 s |
| live zaakceptowanych cech | `Indicator.run` z 1 świecą (narzut Pythona) | 2–35 µs / generator / minuta, stan 3–130 KiB (raport pilota) |

Wybory: rekurencje po czasie zostają sekwencyjne na CPU; równoległość jest po kandydatach (pilot: 1 proces — screening
~2,3 kandydata/s nie był wąskim gardłem przy 261 kandydatach / rundę; pula procesów `spawn` z ograniczeniem wątków
LightGBM / Numba to następny krok przy większym budżecie, niezmierzony). Okna FIR O(p) zostawione (dokładne, bez
dryfu; alternatywa FFT nie daje stanu dla live). GPU nie użyte i nie mierzone: koszt dominuje generacja O(n) z
zależnością czasową i LightGBM CPU; CuPy jest tylko w osobnym venv (§1). Pandas nie występuje w `featgen`
(test `tests/test_perf_policy.py`). Cechy przechowywane w float64 (float32 wyjścia: błąd ≤ 6e-8 wzgl., niewdrożone).

## 15. Sekwencyjne wyszukiwanie generatorów (2026-11-09, `featgen` v2.0)

Kod `featgen/seqsearch.py`, `reference.py`, `probe.py`; benchmark `benchmarks/featgen_seq_bench.py` →
`benchmarks/results/featgen_seq_bench.json` (i7-13650HX, 20 wątków logicznych, Python 3.14, NumPy 2.5, Numba 0.68),
dane development (715 032 minuty, Oracle f4_h0). Wyniki szczegółowe: raport korekty §7.

- Backend: CPU. Kernele generatorów, binning, histogramy i stump w Numba (`nogil`), równoległość po kandydatach
  (ThreadPool, 8 wątków); referencja `hist_gbdt` w Numba `prange` po kolumnach (deterministyczna, bitowo ta sama
  dla 1 i N wątków — test). GPU nieużywane i nieweryfikowane: rekurencje po czasie, histogramy ograniczone pamięcią.
- Zimny start (import + cache JIT wszystkich rodzin) 0,8 s; kontekst I/O 0,4 s; referencja 73 s na etap.
- Kandydat (generacja od początku + wszystkie kolumny): 1 wątek 0,9–2,0 kand./s, 8 wątków 5,2–7,4 kand./s
  (speedup ~3,7–5,9×). Na kolumnę: biny 23–40 ms (kwantyle okna dopasowania), histogram ~6,5 ms, gain 0,3 ms —
  generator dominuje (0,1–1,1 s mediana, do 5,7 s dla FIR p≈2000).
- Próba techniczna: 2 664 kandydatów / Oracle w ~24,5 min (w tym 9 referencji ~12,5 min), peak RSS 1,8 GB.
  Szacunek: 10 000 kandydatów × 9 generatorów ≈ 4,1 h / Oracle.
- Live zaakceptowanego zestawu (pętla Python per świeca): 156 µs (3 generatory, 19 KB stanu) / 323 µs
  (5 generatorów, 51 KB stanu).

## 16. Generatory v3: TPE + metryka całych zestawów (2026-11-09, `featgen` v3.0)

Kod `featgen/gen3.py`, `metric3.py`, `tpe3.py`, `search3.py`; benchmark `benchmarks/featgen_v3_bench.py` → `data/results/featgen/v3_bench.json` (i7-13650HX, 20 wątków logicznych, Python 3.14.5, NumPy 2.5.4, Numba 0.68.1, Optuna 5.0.0; kod v3 `1c439e208ae67480` w chwili pomiaru), dane development f4_h0 (715 032 minuty, etap 0, X = 18 kolumn). Raport: [reports/feature_generators_tpe_v3_pilot.md](../reports/feature_generators_tpe_v3_pilot.md) §6–§7.

| Etap | Backend / równoległość | Pomiar |
| --- | --- | --- |
| F0 (`hist_gbdt`, 3 schematy R→C→V, 150 rund, głęb. 4) | kernele `reference.py` (Numba `prange` po kolumnach, deterministyczne) | 34.3 s zimno, 0 s z cache dyskowego (klucz = rzeczywiste wejścia) |
| kody X + kontrole D_X (3 schematy) | Numba `nogil`, sekwencyjne | 0.65 s + 1.20 s |
| korekta D_XZ (8 drzew, głęb. 3, 32 biny, ~109 tys. minut C) | Numba `nogil`, 1 wątek / korekta, odejmowanie histogramów, float64 | metryka 2 schematów: 0.94 s (1 kol.), 1.19 s (5 kol.), 2.84 s (28 kol.) |
| generator od początku akumulacji | Numba (jak v2); VP/RP = 4 kernele jednohoryzontowe | MA 0.08 s, VP domyślny 1.85 s (step 1: 6.51 s), RP 4.57 s |
| partia 8 konfiguracji, 1/4/8 wątków | ThreadPool po kandydatach | MA 10.0/4.4/3.0 s, VP 48.4/15.3/9.9 s, RP 60.4/16.1/12.0 s |
| TPE ask/tell (sampler odtwarzany co partię) | Optuna 5.0.0, koordynator | 5.8 s na 128 prób VP |
| pilot f4_h0 (9 × 128 unikalnych + 3 repliki RP) | 8 wątków | 1756 s ściennie; czas wątków: generator 5397 s, metryka 2973 s, F0 233 s; peak RSS 3.9 GB |
| pilot f4_h120 (9 × 128 unikalnych) | 8 wątków | 920 s ściennie; czas wątków: generator 2533 s, metryka 1150 s, F0 102 s; peak RSS 3.8 GB |

- Wybory: równoległość po kandydatach (wątki, kernele `nogil`; brak zagnieżdżonego `prange` w wątkach); F0 raz na etap i schemat, cache dyskowy (etap pominięty → bez refitu); X zakodowane raz, D_X raz; histogram prawego dziecka przez odejmowanie. Generacja VP/RP dominuje czas wątków w etapach profili. Skalowanie przy 8 wątkach 3,3× (MA, narzut Pythona przy kwantylach) do 5× (VP/RP).
- GPU: nieużywane i niezmierzone (brak implementacji). Praca na kandydata to ~110 tys. × (X + Z) kodów uint8 i 8 płytkich drzew; uzasadnienie GPU wymagałoby pomiaru całego etapu z transferami — nieweryfikowane.
- Pandas nie występuje w kodzie v3 (`tests/test_perf_policy.py`); tabele eksportu w Polars.
- Koszt dużej kampanii (szacunek, nieuruchamiana): ~15 h na Oracle przy 10 000 konfiguracji na generator bez kalibracji, ~40× więcej z B = 39 replikami (raport pilota §7).

## 17. Generatory v4: score_v4, koszty wszystkich generatorów, wydajność (2026-11-09, `featgen` v4.0)

Kod `featgen/metric4.py`, `eval4.py`, `opt4.py`, `study4.py`, `cost4.py`, `compare4.py`; i7-13650HX (6P + 8E, 20 wątków),
68 GB RAM, RTX 4060 Laptop; Python 3.14.5, NumPy 2.5.4, Numba 0.68.1, Optuna 5.0.0, pymoo 0.6.2, CuPy 14.2.0 (tylko
mikropomiar). Raporty: [koszty](../reports/feature_generators_v4_costs.md), [stan i wydajność](../reports/feature_generators_v4_status_20261109.md).
Komenda: `PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.cost4` → `data/results/featgen/v4/cost/cost.json`.

| Etap | Backend / równoległość | Pomiar |
| --- | --- | --- |
| pełna ocena v4 (generator + 4 warianty × 2 schematy) | wątki (8), Numba `nogil`, generator → 4 zadania wariantów, ≤ 16 konfiguracji w locie | s / ukończoną ocenę (mediana 4 przypadków): RP 1.73, VP 0.94, ADX 0.48, MACD 0.30, CHAIKIN 0.25, KC 0.25, BB 0.25, STOCH 0.23, MA 0.21 |
| korekta kandydata | dokładna szybka ścieżka: odtwarzanie drzew kontroli (stany i gradienty kontroli w RAM, ~0.2 GB/przypadek), przeplatany histogram, binning bezgałęziowy | bitowo = v3; ocena 2× szybsza niż kernel v3 (37.6 vs 78 s na 48 wariantów MA/ADX/RP); stany w RAM: MA 1.18×, inne 1.03–1.05× |
| przygotowanie etapu | F0 ×3 (`reference.py`, `prange`), kody X, kontrola, ślad | 28–88 s zimno (F0 25–62 s), 2–7 s z cache F0 |
| JIT | Numba `cache=True` | budowa przypadku 21.5 s przy pustym cache, 2.2 s przy ciepłym |
| liczba workerów w jednym study | 1/4/8/12/16 | optimum 8 (12/16 bez zysku: rdzenie E, synchronizacja partii) |
| równoległe niezależne study | 3 × 5 wątków vs 1 × 8 | **1.57×** ukończonych ocen/s (TPE, MA) |
| GPU (histogram poziomu drzewa, atomiki float64) | CuPy RawKernel, z transferami | 2.2 ms/poziom/wariant (46 kol.) vs ~1.6 ms efektywnie na 8 wątkach CPU; sumy niepowtarzalne bitowo → nieużywane |
| RAM prób VP/RP (100 konfiguracji) | ograniczenie konfiguracji w locie | 17.5 → ~4 GB bez zmiany przepustowości |

- Wybory: jedna warstwa równoległości (wątki po zadaniach, bez zagnieżdżonych pul Numba/BLAS); przy porównaniu metod
  3 niezależne study naraz (`compare4 --reduced`). Generator RP (4,6 s jednowątkowo) i kwantyle binów VP (~3 s na
  konfigurację) to największe pozostałe koszty; kernele generatorów wierne źródłu nie były zmieniane.
- GPU: wymaga przebudowy całej korekty (drzewa na GPU, paczki wariantów, deterministyczne sumowanie) — nieweryfikowane
  zyski, opis w raporcie statusu §3.4. Pandas nie występuje w kodzie v4 (`tests/test_perf_policy.py`).

## 18. v4: precyzja, GPU i krotkie porownanie optymalizatorow (2026-11-09)

Raport: [feature_generators_v4_short_test_20261109.md](../reports/feature_generators_v4_short_test_20261109.md); pomiar
`featgen/prec4.py` -> `data/results/featgen/v4/precision/precision.json` (140 s, limit 600 s); sprzet i wersje jak §17.

| Etap | Wariant | Wynik |
| --- | --- | --- |
| ocena v4 (16 konfiguracji x 4 warianty, 8 watkow) | cpu-f64 (domyslny) / cechy f32 / histogramy f32 / mieszana | 7.69 / 7.54 / 7.37 / 7.67 s; cechy f32 odrzucone (3 przekroczenia tolerancji, VP); hist-f32 w tolerancji (1.1e-11), 1.044x, niewlaczony domyslnie |
| histogram drzewa korekty na GPU (CuPy, RTX 4060 Laptop) | atomiki f32 / porcje f32 w stalej kolejnosci / mieszana | 2.5-3x szybciej niz 1 watek CPU, ale 2.3-2.9x nizsza przepustowosc niz 15 watkow CPU; nieuzywane |
| krotkie porownanie (3 metody naraz, 3 x 5 watkow) | f4_h0 / BASE / MA, ADX, RP / 256 | 1806 s przy limicie 1800 s; RP zatrzymane limitem przy 229-245 ocenach |

- Precyzje dobieramy osobno dla cech, stanu i metryki; priorytetem jest czas calego zadania. Warianty arytmetyki maja
  wlasny `exec_id` i scope (`StageMetric4.set_exec`).

## 19. Kampania zestawów cech v4 (2026-11-10, `featgen/campaign4.py`, kampania `d511f4fafd7e`)

Raport: [feature_generators_v4_campaign_20261110.md](../reports/feature_generators_v4_campaign_20261110.md); sprzęt jak §17.
Komenda: `PYTHONPATH=src .venv/Scripts/python.exe -m trilevel_v1.featgen.campaign4 --run`.

| Etap | Backend / równoległość | Pomiar |
| --- | --- | --- |
| proces z sesji w tle | Windows EcoQoS (bez opt-out) vs `high_qos()` | RP 0,5 vs 1,7 oceny/s; CPU 48% vs 96-100% (burn Numba 30 s: 2,4x) |
| kernele `ma`/`profiles`/`reference` | `nogil=True` (bitowo równe wyjścia/stany/F0) | warunek skalowania wątków |
| wykonanie kampanii | 4 procesy x 5 wątków x 3 Oracle'e (12 aktywnych), wspólne dane tylko do odczytu | RP ~1,9, ADX ~4,6, MACD..MA ~8-11 ocen/s; RAM wolne >= 39 GB |
| precyzja | hist-f32 (2/8 zwycięzców RP poza tolerancją) vs cpu-f64 | cpu-f64 (oczekiwany czas hist-f32 1,21x) |
| całość | 202 800 ocen, 216 etapów | 14,36 h ściennie, w tym 7,18 h uśpienia systemu -> 7,17 h pracy |

## 20. Prości Studenci v1 (2026-11-10, `students/`, run `40994b2729a1`)

Sprzęt: i7-13650HX (20 wątków), 64 GB RAM, Windows 11, Python 3.14.5, NumPy 2.5.4, Polars 2.1.0, Numba 0.68.1,
LightGBM 4.7.0, SciPy 1.18.1. Komenda: `scripts/run_simple_students.ps1` (= `python -m trilevel_v1.students.run --all
--procs 4 --threads 5`). Backend: CPU (GPU nieużywane — brak gotowej ścieżki skracającej całe zadanie; nie badano).

- Wybór równoległości: niezależne Oracle'e w 4 procesach spawn × 5 wątków (LightGBM `num_threads`, BLAS/Numba/Polars
  przez zmienne środowiska przed startem procesów), `high_qos()` w każdym procesie. Replay jednego wariantu sekwencyjny
  w czasie (kernel Numba). Referencje X: 4 procesy × 5 wątków wavefrontu `solve_family`.
- Pomiar (jeden przebieg, zimny start JIT w każdym procesie): referencje 25 Oracle'i 5 min 15 s (najdłuższe f97.4
  314 s, f64 241 s); 144 warianty + f0 w 14 min 30 s (18:36–18:51 UTC; wcześniejszy test techniczny f4_h120 1 proces ×
  20 wątków: 98 s / 6 wariantów). Per wariant: fit Ridge 0,4–9 s, LightGBM 2–16 s (3 głowy × 500 drzew, 0,2–0,6 mln
  wierszy), replay 0,1–4,5 s (kernel ~0,2 s; reszta to book `replay.py` i kontrola predykcji `Booster.predict`).
  Szczyt RSS procesu 2,5–3,8 GB; RAM systemu ≤ ~30%.
- Drzewa LightGBM skompilowane do tablic węzłów i oceniane w Numba w pętli decyzji (predykcja zależy od własnego
  stanu, więc wywołanie `Booster.predict` per minuta byłoby ~100× wolniejsze); kontrola: różnica z `Booster.predict`
  = 0 na wszystkich minutach decyzji każdego wariantu.
- Ograniczenia: LightGBM `deterministic` daje bitowo ten sam model tylko przy tej samej liczbie wątków (inna liczba →
  predykcje ~1e-18); Ridge (wielowątkowy BLAS w `lstsq`) odtwarza transakcje i equity bitowo, predykcje do ~1e-17.

## 21. Studenci v2 — MTM i pilot (2026-11-10, `students/{revalue,teacher,pilot}.py`, run `107aab04d0db`)

Sprzęt i wersje jak §20 (i7-13650HX, 20 wątków, 64 GB, Numba 0.68.1, LightGBM 4.7.0). Backend: CPU (GPU
nieużywane; nie badano — solver i B&B to kernele Numba bez portu GPU, a instrukcja wyklucza nowy port).
Komendy: `scripts/run_students_v2.ps1 -Stage A|B|C|report`.

- `mtm_v2` to flaga w istniejących kernelach (bez nowej ścieżki obliczeń): wycena L + 1 bez opłaty, wstawienie
  wszystkich linii / wyjścia L + 1 niezależnie od h. `close_v1` zachowuje identyczne wyniki (regresja: 72 testy
  solvera / targetów / Studentów v1).
- A: 145 wariantów w 71 s (5 procesów spawn × 3 wątki; kernel decyzji + replay; bez refitu).
- B, nauczyciel (1 worker × 16 wątków Numba, watchdog 2 s, zegar trwały): referencje kalibracji f0.5 / f4_h120 /
  f16: 13 / 107 / 430 s (wcześniej f16 2 741 s przy 8 wątkach); relaksacje 15 / 63 / 228 s; zapytania 1,40 mln /
  0,94 mln / 1,40 mln: 296 / 635 / 1 341 s; szczyt RAM drzewa 9,5 GB (pasmo relaksacji 4,9–6,8 GB). 375
  przepełnionych zapytań f16 (lista żywych pozycji 4096) ponawianych z 32 768 zajęło resztę limitu (~67 min) bez
  wyniku → PARTIAL_BUDGET_LIMIT. Porcja pierwszych 100 tys. zapytań f16 jest ~5× wolniejsza od średniej (wczesne
  wiersze przeszukują cały okres), więc ETA z pierwszej porcji jest zawyżone.
- B, modele: L2 (3 × 500 drzew) i pi0 (375 × 4 drzew, cel własny w Numba `grad_hess`) ~1 min na Oracle przy 16
  wątkach LightGBM; predykcja w replayu = skompilowane drzewa (różnica z `Booster.predict(raw_score=True)` = 0).
- Ograniczenie: retry przepełnień jest jednym wywołaniem bez checkpointu; przy kolejnym użyciu warto go dzielić na
  porcje z własnym limitem czasu (nie zmieniono pod działającym kluczem nauczyciela).

## 22. L2 na własnych stanach — pilot 30 min (2026-11-11, `students/ownstates.py`, run `fa6a529c82f0`)

Sprzęt i wersje jak §20–21 (i7-13650HX, 20 wątków, 64 GB, Numba 0.68.1, LightGBM 4.7.0). Backend: CPU (Numba
B&B + LightGBM; GPU nieużywane — brak portu i instrukcja go wyklucza). Komenda: `scripts/run_l2_own_states.ps1 -Run`.

- Produkcja: 668 s z 1800 s, szczyt RAM drzewa procesów 19,9 GB, 1 uruchomienie workera, bez przerwań watchdoga.
  Wczytanie danych 1,5 s (cache OS; zimny start ~53 s w teście technicznym).
- f0.5_h0 (K = 248, h = 1): granice relaksacji ze wszystkimi warstwami 0..K (12,0 GB) 26 s; 3000 zapytań ze stanów
  Studenta 2,9 s (wszystkie dokładne); refit 15 s, kontrola odtworzenia baseline'u 7 s, replay 3 s.
- f4_h120 (K = 1986, h = 120): pasmo −352 / +32 wokół r_S (16,8 GB) + granice `unlimited` 82 s; zapytania 328 s.
  Stany Studenta mają ~1985 wolnych otwarć: zapytania z wiążącym budżetem przepełniają listę 4096 żywych pozycji
  (szybko, ~1–2 s / 16), a retry 32 768 przekracza 60 s (test techniczny). Dokładna redukcja: r0 ≥ maks. liczby
  otwarć do końca (fill ≤ L co ≥ h) → wartość bez limitu → wyszukiwanie na granicach K = None: 1047 zapytań w
  ~0,01 s / porcję. Pełne pasmo dla f4_h120 wymagałoby ~91 GB (64 B na warstwę × minutę).
- Restart workera po zabiciu porcji kosztuje wczytanie + odbudowę granic (≈ 2,5 min dla f4_h120); dlatego retry ma
  limit jednego timeoutu na Oracle'a. Ograniczenie: dla stanów z wiążącym, dużym nadmiarem budżetu brak tanich
  dokładnych wycen bez nowego projektu solvera (np. wielu pasm lub pasma po krzywych kontynuacji).

## 23. Pilot targetów: imitacja — 45 min (2026-11-11, `students/tp_*.py`, run `b686c9f350af`)

Sprzęt i wersje jak §20–22 (i7-13650HX, 20 wątków, 64 GB, Numba 0.68.1, LightGBM 4.7.0, SciPy 1.18.1, NumPy 2.5.4).
Backend: CPU — LightGBM (16 wątków, deterministic, force_row_wise), Numba nopython (wykonawca pozycji, metryka
dopasowań, objective M2, B&B Oracle'a), NumPy/BLAS (sieć M4, polityka liniowa M5), SciPy L-BFGS (kontrola M5). GPU
nieużywane (małe modele; sklearn / torch nie są zainstalowane i nie były doinstalowywane). Komenda:
`scripts/run_student_target_pilot.ps1 -Run`, kod z commita `1e96e0b`.

- Produkcja: 214 s z 2700 s, szczyt RAM drzewa procesów 15,6 GB (granice relaksacji M4: 12,0 GB), 1 uruchomienie
  workera, bez przerwań watchdoga. Etapy: przygotowanie 10,6 s (dane z cache OS, kontrole referencji, L2_SAVED,
  kontrole stałe), M1–M3 69,8 s (f0.5_h0) i 65,3 s (f4_h120), M4 33,8 s, M5 33,4 s.
- Fity na 671 831 wierszach × 43 / 57 cech: M1 (1500 drzew) 16–19 s, M2 (1500 drzew, objective Numba wywoływany
  co iterację) 31–43 s, M3 (1000 + 498 drzew) 11–14 s; replay i metryki < 1 s na wariant.
- M4: granice wszystkich warstw 0..248 24,8 s; 1536 wartości, z czego 1165 dokładnie z referencji (brak zleceń
  referencji w oknie KEEP → D = 0 bez zapytania), 371 zapytań B&B w 47 porcjach ≈ 1,7 s (wszystkie EXACT, zero
  ponowień). Sieć tanh(32), 3 epoki × 165 partii: ~3 s na wariant.
- M5: kontrola L-BFGS 13,2 s (limit 100 iteracji osiągnięty, zapisane). Pełny przebieg fitness (macierz × wagi na
  671 831 wierszach, wykonawca Numba, metryki) 0,048 s po rozgrzaniu → 397 przebiegów ≈ 19 s; 12 / 12 generacji.
- Decyzja wydajnościowa: predykcje polityk pozycji (M1/M3/M4/M5) zależą tylko od rynku → liczone wsadowo, a jedynie
  legalność i konto idą sekwencyjnym kernelem Numba (to samo dla fitness M5). M2 wymaga kontekstu własnego konta →
  `policy.run_policy_soft` z drzewami skompilowanymi (zgodność z biblioteką sprawdzona: max |Δ| = 0).
- Smoke techniczny poza zegarem: 66 s (scratch). Testy: `tests/test_student_target_pilot.py` (23, ≈ 100 s).

## 24. Ostatni test M1 z kolumną budżetu (2026-11-11, `students/pb_final.py`, run `b804298894fa`)

- Commit kodu `e93d599`, config `configs/student_position_budget_final_20261111.json`, komenda
  `scripts/run_student_position_budget_final.ps1 -Run` (16 wątków LightGBM / Numba, EcoQoS wyłączone). LightGBM 4.7.0,
  Numba 0.68.1, Polars 2.1.0, NumPy 2.5.4, CPU, Windows 11.
- Bez limitów minut (decyzja użytkownika). Rzeczywisty czas całego przebiegu: 169,6 s (f0.5_h0 68,9 s, f4_h120 100,0 s),
  RSS procesu próbkowany po każdym Oracle'u ≤ 2,2 GB. Fit LightGBM 671 831 × 44/58: 13,7 / 21,3 s (pilot M1 bez kolumny:
  ok. 16 / 19 s łącznie z oceną). Zapytań do Oracle'a: 0.
- Własny replay z modelem w pętli: jeden kernel Numba `tp_exec._run_core` (use_model), drzewa skompilowane do tablic
  (`soft.compile_multiclass(n_class=3)`), predykcja per minuta wewnątrz pętli, bez Pythona per minuta. Kalibracja
  715 032 minut: 12,5 s (1500 drzew) / 23,3 s; ocena 135 360 minut: 2,4 / 4,5 s (z pierwszą kompilacją w pierwszym
  wywołaniu, cache Numba). Replay sekwencyjny z natury (zależny stan konta); predykcja offline jest tu niedozwolona,
  bo kolumna budżetu zależy od własnych otwarć.
- Poprawność: kernel vs `Booster.predict(raw_score)` na wszystkich własnych stanach max |Δ| = 0; zalogowane żądania
  przez ścieżkę precomputed tego samego wykonawcy → bitowo te same transakcje i log; zapisany M1 przez zrefaktorowany
  wykonawca → bitowo zapisane transakcje pilota. Wznowienie: 16 s (odczyt, kontrole; bez fitu i replayu).

## 25. Mocni Studenci neuronowi f4_h120 (2026-11-11/12, `students/neural/`, kampania `c4d3541dc211`)

- Commit kodu `feca17f` (+ poprawki A1 / A2 etapu B, `plan_amendments.json`; nie zmieniają obliczeń), config
  `configs/neural_students_f4_h120_20261111.json`, komenda `scripts/run_neural_students.ps1 -Run` (16 wątków Numba /
  Polars). Osobne środowisko `.venv-nn`: Python 3.14.5, PyTorch 2.14.1+cu130, CUDA 13.0, cuDNN 92400, GPU NVIDIA RTX 4060
  Laptop 8 GB, Windows 11; lock `requirements-nn.lock.txt`. Backend treningu faktycznie GPU (CUDA), replay CPU (Numba).
- Precyzja: bf16 autocast tylko w przejściu w przód, strata / logsumexp / redukcje w float32, bez GradScalera; ocena
  (encode do replayu) w float32 bez TF32. Pomiar przed kampanią: prędkość GRU niezależna od precyzji (cuDNN); bf16
  przyjęte jako wspólne ustawienie treningu.
- TCN: ocena tylko ostatniego kroku okna przez „lattice” (niedylatowane konwolucje na podciągach o kroku 2^b) zamiast
  pełnej dylatowanej sieci po całym oknie — zgodność z `forward_full` do ~1e-15 (float64, test), ok. 4,6× szybciej.
- Zmierzona przepustowość treningu (próbki/s, etap A, 386 392 minut × 12 przejść; pełna tabela w raporcie):
  MLP ~60 tys. (75–80 s / fit); transformer L64/L256 23–27 tys., L1024 ~9 tys.; GRU L64 19–26 tys., L256 5,4–8,7 tys.,
  L1024 1,2–2,3 tys.; TCN L64 14–20 tys., L256 3,6–9,1 tys., L1024 1,0–2,3 tys. Szczyt VRAM 5,0 GB (GRU L1024 L), TCN
  L1024 L 3,4 GB; RSS procesu ≤ ~11 GB, RAM systemu ~16 GB w trakcie.
- Czasy: przygotowanie (referencje, nowa tabela Q selekcji 824 488 zapytań ~620–700 s, zbiory) ~14 min; etap A 18,5 h
  zegara = 15,4 h treningu + ~1,7 h ewaluacji 180 checkpointów (replay własnego konta, najdroższe przy L1024 do ~13 min
  z kodowaniem) + ~1,4 h przestoju (restart Windows Update, wznowienie z checkpointu); etap B 36 fitów 3,95 h treningu,
  ~4,5 h zegara z 72 replayami i kontrolami. Najdroższe pojedyncze fity: TCN L1024 L 4 660–4 910 s, GRU L1024 L ~3 870 s.
- Ograniczenie zauważone: wbudowany szacunek czasu (`progress.json`) liczył tylko trening i dla niezmierzonych
  konfiguracji używał krótkiego benchmarku GPU — zaniżał czas dużych okien (TCN / GRU L1024 L) i pomijał ewaluacje.
- Uruchamianie długiego przebiegu z sesji: proces musi być odłączony (np. `Win32_Process.Create`), a kampania jest
  wznawialna z `last.pt` po dowolnym przerwaniu (restart systemu).

## 26. Student z rynku — expanding window, profil i krok bez synchronizacji (2026-11-12, `students/market_only/es.py`)

Raport: [student_training_performance_20261112.md](../reports/student_training_performance_20261112.md), plan i
kosztorys: [student_expanding_plan_20261112.md](../reports/student_expanding_plan_20261112.md). Profil
`data/results/students/expanding/profile/20261112_p1` (komenda `scripts\run_student_expanding.ps1 -Profile`), commit
bazowy `65a024d`; i7-13650HX, 68 GB, RTX 4060 Laptop 8 GB (sterownik 621.14), `.venv-nn` torch 2.14.1+cu130.

| Etap | Przed | Po | Uwagi |
| --- | --- | --- | --- |
| obciążenie CPU obok treningu (16 wątków, jak `--refs` starego runu) | MLP S 8,48 / TCN W64 L 21,6 / GRU W64 S 15,0 ms/krok | 3,49 / 15,2 / 7,6 ms/krok (bez obciążenia) | główna przyczyna historycznych 23 s (MLP) / 62 s (TCN64 L) na epokę; pętla wydaje ≈ 690 kerneli/krok (launch-bound). Zasada: referencje przed treningiem, nie obok |
| synchronizacja co krok (`stack(...).cpu()`) → fused AdamW + `found_inf` na GPU, diagnostyka co 50 kroków | epoka TCN W64 L 46,1 s | 41,1 s (−11 %) | device_fused = sync_fused bitowo; fused vs foreach: rel. L2 parametrów ≤ 5e-6 po 30 krokach (zapisane w sygnaturze `step_mode`) |
| mikrobenchmark kroku, 20 specyfikacji | sync_foreach | device_fused | −16 %…+7 % (rozrzut), raport §5 |
| `cudnn.benchmark` | 14,88 / 12,07 ms | 14,68 / 12,19 ms | bez zysku, nie włączono |
| `torch.compile` / CUDA graphs | — | nie zmierzone | brak Tritona w `.venv-nn`; instalacja = zmiana środowiska (decyzja użytkownika) |
| przygotowanie (siatka, cechy dev, etykiety, preprocessing, H2D) | — | 3,5 s łącznie | pomijalne; walidacja 30 d ≤ 3 s, J 2 ms, checkpoint ≤ 0,04 s |

Backend: CUDA, bf16 autocast forwardu, fused AdamW, walidacja fp32 bez TF32; macierz rynku na GPU (163 MB), okna
gatherem per batch (materializacja N×W×F przy W = 64 = 9,8 GB > VRAM — nie stosowana). Ścieżka CPU (`sync_foreach`)
testowana na CPU. Ograniczenia: launch-bound pętla małych modeli (MLP, GRU W16) — dalszy zysk wymagałby CUDA graphs /
compile; kosztorys zakłada brak równoległego CPU.

## 27. Student z rynku — etap 1 porównania expanding: pomiar rzeczywistego obciążenia (2026-11-12)

Raport: [student_expanding_stage1_20261112.md](../reports/student_expanding_stage1_20261112.md) (§9 czas i cache).
Komenda `scripts\run_student_expanding.ps1 -Stage1`, commit `1d97ac8`, ten sam sprzęt / `.venv-nn` co §26, backend
`device_fused` (CUDA, bf16 forward, fused AdamW), proces bez innych zadań CPU/GPU, EcoQoS wyłączony (`high_qos`).

| Etap | Kosztorys (profil §26) | Pomiar | Uwagi |
| --- | --- | --- | --- |
| 18 referencji foldów (CPU, mtm_v2, K 906…1866 / 120) | ≈ 18 min (9 × 115 s + 9 × 3 s) | 8,2 min | treningowe 22,6…90,7 s (rosną z K i długością), walidacyjne 0,6–0,7 s; przed GPU, nie obok |
| dane (siatka, cechy dev, audyt) | — | 1,1 min | jednorazowo |
| przygotowanie 9 foldów (etykiety, preprocessing, H2D) | 9 × 3 s | 0,2 min | |
| 36 fitów (174 epoki, śr. 4,83 / fit) | 1,11 h przy E = 6 … 2,24 h przy E = 15 (całość) | 42,0 min (trening 40,5, walidacja 1,4, zapisy 0,1) + pełne J treningu 2,7 min | s/epokę zgodne z profilem: pomiar / profil 1,02 (TCN W16 L) … 1,17 (MLP L) |
| całość (zegar) | 1,1 … 2,2 h | 54,4 min | krócej niż kosztorys głównie przez wczesny stop (najlepsza epoka 1 w 23/36) i szybsze referencje |

Szczyt VRAM ≤ 1,0 GB (GRU W16 L), 0 kroków NaN/inf, 0 OOM. Wniosek wydajnościowy: model kosztorysu przepustowości
(§26) trafia z błędem ≤ 17 % na epokę; niepewność całości wynika z liczby epok, nie z przepustowości. Czas
referencji treningowej rośnie szybciej niż liniowo z prefiksem (22,6 s przy K 906 → 90,7 s przy K 1866); stała 115 s w
`plan_es.REF_TRAIN_S` (wcześniejszy pomiar referencji do 2026-06-01, K 1742) zawyża je w tym runie — zostawiona, dotyczy tylko kosztorysu.
## 28. Student z rynku — etap 2 porównania expanding (W32 L): pomiar (2026-11-12)

Raport: [student_expanding_stage2_20261112.md](../reports/student_expanding_stage2_20261112.md) (§12 czas i cache).
Komenda `scripts\run_student_expanding.ps1 -Stage2`, commit `30f3c4e`, ten sam sprzęt / `.venv-nn` / backend
`device_fused` co §27, bez innych zadań CPU/GPU, EcoQoS wyłączony.

| Etap | Kosztorys | Pomiar | Uwagi |
| --- | --- | --- | --- |
| 18 referencji foldów | 0 (cache) | 1,6 s, 18/18 z cache, 0 policzonych | ten sam klucz (granice, Oracle, hash kodu nauczyciela, K, h) co etap 1 |
| dane (siatka, cechy dev, audyt) | — | 1,8 s | cache cech developmentu (etap 1: 1,1 min) |
| przygotowanie 9 foldów | — | 13 s | |
| 27 fitów W32 L (140 epok, śr. 5,19 / fit) | 0,96 h przy 4,83 ep. … 2,99 h przy pułapie (profil × pomiar/profil W16 tej samej architektury) | 54,1 min (trening 51,1, walidacja 3,0) + pełne J treningu 5,4 min | s/epokę: TCN 21,1, GRU 14,0, TRANSFORMER 34,5; pomiar / profil 1,13 / 1,03 / 0,84 |
| całość (zegar) | ≈ 1,0 … 3,0 h | 59,9 min | 0 fitów na pułapie 15 epok, najlepsza epoka 1 w 14/27 |

Szczyt VRAM 1,65 GB (GRU W32 L), 0 kroków NaN/inf, 0 OOM. Okno 32 kosztuje względem W16 na epokę (średnio po fitach, s
z pełnego `seconds_total`): TCN 1,30×, GRU 1,36×, TRANSFORMER 1,56×; kosztorys trafiał w ±16 % na epokę. Wspólna tabela
(`joint_comparison`, 63 pary) czyta tylko zapisane `train.json` — koszt pomijalny.

## 29. Student z rynku — etap 3 porównania expanding (TCN / GRU W64 L): pomiar (2026-11-12)

Notatka: [student_expanding_stage3_20261112.md](../reports/student_expanding_stage3_20261112.md). Komenda
`scripts\run_student_expanding.ps1 -Stage3`, commit `9daf7ba`, ten sam sprzęt / `.venv-nn` / backend `device_fused` co
§27–§28, bez innych zadań CPU/GPU, EcoQoS wyłączony.

| Etap | Kosztorys | Pomiar | Uwagi |
| --- | --- | --- | --- |
| 18 referencji foldów | 0 (cache) | 1,6 s, 18/18 z cache, 0 policzonych | ten sam klucz co etapy 1–2 |
| dane + przygotowanie 9 foldów | < 1 min | 1,9 s + 13,3 s | |
| 18 fitów W64 L (87 epok, śr. 4,83 / fit) | 0,74 h przy 5 ep. … 2,22 h przy pułapie (profil × pomiar/profil W32 tej samej architektury: 1,13 / 1,03) | 39,0 min (trening 36,4, walidacja 2,5) + pełne J treningu 4,9 min | s/epokę: TCN 29,1, GRU 24,6 |
| całość (zegar) | ≈ 0,8 … 2,3 h | 44,2 min | 0 fitów na pułapie 15 epok, najlepsza epoka 1 w 12/18 |

Szczyt VRAM 2,93 GB (GRU W64 L), 0 kroków NaN/inf, 0 OOM. Pomiar / surowy profil na epokę ≈ 0,98 (TCN) i 1,00 (GRU) —
korekta współczynnikiem z W32 zawyżyła kosztorys o ok. 10 %. Okno 64 kosztuje względem W32 na epokę: TCN 1,38×
(głębokość 5, szerokość 256; W32: 4 i 280), GRU 1,76× (sekwencyjna rekurencja po 64 krokach).

## 30. Student z rynku — etap 4 (TRANSFORMER W64 L) i koszt całego porównania expanding (2026-11-12)

Notatka: [student_expanding_stage4_20261112.md](../reports/student_expanding_stage4_20261112.md), podsumowanie:
[student_expanding_summary_20261112.md](../reports/student_expanding_summary_20261112.md). Komenda
`scripts\run_student_expanding.ps1 -Stage4`, commit `8019b42`, ten sam sprzęt / `.venv-nn` / backend `device_fused` (bf16)
co §27–§29, bez innych zadań CPU/GPU, EcoQoS wyłączony.

| Etap | Kosztorys | Pomiar | Uwagi |
| --- | --- | --- | --- |
| 18 referencji foldów | 0 (cache) | 1,6 s, 18/18 z cache | |
| dane + przygotowanie 9 foldów | < 1 min | 1,8 s + 14,4 s | |
| 9 fitów TRANSFORMER W64 L (47 epok, śr. 5,22) | 0,98 h przy 5 ep. … 2,95 h przy pułapie (profil 93,7 s / epokę × 0,84 z W32) | 1 h 10 min (trening 1 h 07, walidacja 2,9 min) + pełne J treningu 5,0 min | 90,5 s / epokę |
| końcowa agregacja (odczyt 90 `train.json`) + raporty | < 1 min | < 1 s + kilka s | bez trenera / inferencji |
| całość (zegar) | ≈ 1,0 … 3,0 h | 1 h 16 min | 0 fitów na pułapie |

Pomiar / surowy profil ≈ 0,97 (współczynnik z TRANSFORMER W32 = 0,84 zaniżył tempo o ok. 15 %; W16 miał 1,12). Okno 64
względem W32 na epokę: TRANSFORMER 2,6× (uwaga O(L²) i 2× więcej tokenów). Szczyt VRAM 2,82 GB, 0 NaN/inf, 0 OOM.

Całe porównanie L (etapy 1–4, 90 fitów, 448 epok): suma zegarów 3 h 54 min (fity 3 h 25 min); od startu etapu 1 do
końca etapu 4 6 h 09 min, w tym 2 h 14 min przerw między etapami (raporty, zgody). Referencje: 18 policzonych raz w
etapie 1 (8,2 min), potem 3 × 18/18 z cache.


## 31. Studenci per Oracle — kalibracja 9 foldów, refit i holdout całej rodziny (2026-11-13, `family_refit.py` / `family_eval.py`)

Raport: [students_per_oracle_refit_holdout_20261112.md](../reports/students_per_oracle_refit_holdout_20261112.md), plan
kosztów: [students_per_oracle_refit_plan_20261112.md](../reports/students_per_oracle_refit_plan_20261112.md). Komenda
`scripts\run_student_family_refit.ps1 -Run` (odłączony proces), commit `45e4351`, RTX 4060 Laptop (sterownik 621.14),
torch 2.14.1+cu130, `.venv-nn`, backend `device_fused` (bf16), referencje Numba 16 wątków, EcoQoS wyłączony, bez innych
zadań. Referencje CPU zawsze przed GPU danego Oracle'a (nigdy równolegle).

| Etap | Kosztorys | Pomiar | Uwagi |
| --- | --- | --- | --- |
| referencje foldów + developmentu (CPU) | ≈ 9,5 h (7,47e-8 s / warstwa × wiersz) | 9,08 h | f97.4 3,86 h, f64 2,10 h, f32 1,05 h; tanie Oracle'e z cache v2 / market_only |
| wspólna kalibracja (23 Oracle'i × 9 foldów = 207 modeli, 123 wspólne epoki) | 2,46 h (stop po 4) … 10,36 h (pułap) | 3,18 h | 93 s / wspólną epokę (9 foldów + walidacja); f4_h120 z krzywych etapu 1 (14 s) |
| 24 refity na całym developmencie (1–10 epok) | — | 0,27 h | ≈ 13 s / epokę (671 832 wiersze) |
| faza A łącznie | ≈ 12–20 h | 12 h 32 min | 0 błędów, 0 wznowień |
| faza B: 1 referencja holdoutu (f97.4, K 9155) + 25 × predykcja / J / replay | ≈ 15 min | 3 min 13 s | referencja 97,6 s, reszta 24/24 z cache; 2,7–5,0 s / członka |

GPU: plan 2,46 h zakładał 4 wspólne epoki / Oracle; faktycznie śr. 5,35 (123 / 23) → przeskalowany plan 3,29 h, pomiar
3,18 h (≈ 0,97). Referencje: plan 8,74 h + 0,72 h = 9,46 h, pomiar 9,08 h (≈ 0,96). Wąskim gardłem całości są referencje CPU dużych f (rosną ~K × długość zakresu), nie trening.

## 32. Target engineering — surowe profile przesunięć zmian pozycji (2026-11-13, `target_eng/shift_profiles.py`)

Obciążenie: development 715 032 min, 31 przesunięć (±15) każdego zdarzenia, gotowe ścieżki nauczyciela (bez solvera /
Q). Sprzęt §1 (i7-13650HX, 63,7 GB), Python 3.14.5 `.venv-nn`, NumPy 2.5.4, Numba 0.68.1 (16 wątków), Polars 2.1.0.
Komenda `scripts\run_target_engineering.ps1 -Bench [-ColdJit]`; rekordy
`data/results/target_engineering/soft_position_v1/bench_20261113T1238{31,37}.json`; drzewo robocze nad `42137f2`.

| Źródło | Zdarzenia / kandydaci | Kernel rozgrzany (7×): mediana [min–max] | 1. wywołanie | Zapis Parquet | Całość źródła |
| --- | --- | --- | --- | --- | --- |
| f0.25_h0 (rzadkie) | 131 / 4 061 | 0,15 ms [0,15–0,25] | 0,4 ms | 0,07 s | ~0,45 s (w tym 0,30 s kontrola wyrównania) |
| funl_h0 (gęste) | 73 715 / 2 285 165 | 92,6 ms [80,4–93,9] (~24,7 mln ocen/s) | 75 ms | 1,33 s | ~2,4 s |

Wspólne: rynek 0,87 s, kompilacja kerneli 2,69 s (zimna) / 0,32 s (cache Numby), całość obu źródeł 6,95 s / 4,65 s,
szczyt RSS 1,8–2,0 GB. Decyzje: Numba nopython `parallel=True` po niezależnych zdarzeniach (wyniki identyczne przy 1 i
16 wątkach), float64 bez fastmath, O(N + M·B) przez prefiksy fundingu i jeden / dwa czynniki transakcji na
kandydata. Pułapka zmierzona: tablice `load_frozen` są read-only, a pola tablicy strukturalnej nieciągłe — bez kopii
Numba kompilowała drugą sygnaturę (2,1 s przy pierwszym źródle); `build_cost_arrays` / `events_of` robią kopie
ciągłe i zapisywalne → jedna sygnatura. GPU nieużyte: kernel < 0,1 s, zysk niemożliwy po transferach (nie mierzono
na GPU). Dominujący koszt gęstego źródła to zapis Parquet 2,3 mln wierszy × 30 kolumn.

## 33. Target engineering v2 — wspólny rozkład przesunięć (forward–backward) i eksport etykiet (2026-11-13, `target_eng/joint_shift.py`)

Obciążenie: development 715 032 min, gotowe ścieżki f0.25_h0 (131 zmian) i funl_h0 (73 715 zmian), B = 31, τ = 0,001
(zatwierdzona decyzja planistyczna). Sprzęt §1, Python 3.14.5 `.venv-nn`, NumPy 2.5.4, Numba 0.68.1 (16 wątków),
Polars 2.1.0. Komenda `scripts\run_target_engineering.ps1 -Bench` (5 rozgrzanych powtórzeń) i `-ExportLabels`
(`-ColdJit` = bez cache Numby); rekordy `data/results/target_engineering/soft_position_v2/bench_20261113T1455{04,37}.json`,
`export_20261113T1455{57,04}.json`; drzewo robocze nad `d55a216`.

| funl_h0 (gęste), mediana 5× | jedna porcja (`chunk_layers` null) | porcje 4096 przejść |
| --- | --- | --- |
| wycena 70,8 mln par (49,5 mln OK) | 0,193 s (~367 mln par/s) | 0,301 s + 0,270 s ponownie w przebiegu wstecz |
| forward (sekwencyjny, log-sum-exp) | 0,322 s | 0,439 s |
| backward + marginały par + minutowe q | 0,505 s | 0,931 s |
| inferencja razem [min–max] | **1,209 s [1,202–1,224]** | 2,150 s [2,076–2,203] |
| szczyt RSS procesu | 1,68 GB | 1,59 GB |

f0.25_h0: 0,020 s. Całość eksportu obu źródeł (rynek 0,83 s, kontrola wyrównania 0,3 s / źródło, Parquet 0,75 s
dla funl_h0): 9,9 s z zimnym JIT (kompilacja 5,5 s) i 4,9 s z cache (0,53 s). Decyzje: wycena par Numba `parallel` po
przejściach (niezależne; bitowo równa dla 1 i 16 wątków i każdej porcji), przebiegi wiadomości sekwencyjne (zależne
warstwy; bez równoleglenia wewnątrz 31-elementowych warstw), float64 bez fastmath, normalizatory warstw sumą Neumaiera
(błąd masy 2e-11 przy 73 715 warstwach). Jedna porcja wybrana pomiarem: 1,8× szybciej przy +0,085 GB (tensor par
567 MB). Etykiety składane w przebiegu wstecz z marginałów par (sumy nieujemne, O(N + M·B²)), bez osobnego przejścia
szeregu. Ograniczenie: pętla Pythona po 73 715 czynnikach źródła (`source_factors_s` 0,08 s) — pominięta jako mała. GPU
nieużyte i nietestowane (cały etap ~1,2 s; brak pomiaru, więc bez wniosku o GPU).

## 34. Pilotaż Studentów soft vs hard — etykiety foldów joint v2 i 18 fitów soft (2026-11-13, `soft_pilot.py`)

Raport: [student_soft_target_pilot_20261113.md](../reports/student_soft_target_pilot_20261113.md). Komenda
`scripts\run_student_soft_target_pilot.ps1 -Plan / -Labels / -Fit / -Evaluate / -Report`, commit kodu `7cb61bd`, RTX
4060 Laptop (sterownik 621.14), torch 2.14.1+cu130, `.venv-nn`, backend `device_fused` (bf16), Numba 16 wątków dla
etykiet, EcoQoS wyłączony, bez innych zadań. Etykiety CPU przed treningiem GPU (nigdy równolegle).

| Etap | Kosztorys (plan) | Pomiar | Uwagi |
| --- | --- | --- | --- |
| plan (DevGrid, cechy, 18 FoldInputs, audyt hard) | — | 35 s | referencje 36/36 z cache, nic nie liczone |
| 18 zestawów etykiet foldów (joint v2) | ≈ joint developmentu / fold | 44 s łącznie | joint 0,02 s (f0.25_h0), 0,55–1,21 s (funl_h0, 30–70 tys. zmian); reszta = cechy / FoldInputs / zapis |
| kalibracja soft (2 × 9 modeli) | 72 / 108 / 270 fold-epok (stop 4 / 6 / pułap) | 117 fold-epok, 19,0 min | mediana 9,6 s / fold-epokę (trening + walidacja + zapis wag epoki ≈ 8 MB), VRAM ≤ 1,34 GB |
| ocena 18 bloków + raport | — | 49 s | predykcje, sha, J, replay mtm_v2, ekonomia referencji |

Ścieżka soft = te same operacje co hard poza lossem (`target_loss_rows` → `soft_ce.soft_loss_rows`): koszt fold-epoki
równy kalibracji hard `refit_20261112` (6–14 s, ta sama receptura / wiersze). Zapis wag każdej epoki (`epoch_weights`)
jest pomijalny wobec epoki. GPU dla buildera etykiet nieużyte i nietestowane (≤ 1,2 s / fold na CPU).

## 35. Rekonstrukcja hard i porównanie sparowane soft vs hard (2026-11-13, `soft_paired.py`, `paired_metrics.py`)

Commit kodu `aa4fec9`; sprzęt i środowisko jak §34 (RTX 4060 Laptop, torch 2.14.1+cu130, `.venv-nn`, EcoQoS
wyłączony przez `high_qos`). Komendy: `scripts/run_student_soft_target_paired.ps1 -Plan / -ReconstructHard /
-Predict / -QVal / -Compare / -Report`.

| Etap | Backend | Czas | Uwagi |
| --- | --- | --- | --- |
| Rekonstrukcja: 18 modeli, 45 fold-epok | GPU, `device_fused`, bf16, TF32 w treningu | 7 min 50 s całość, trening 436 s (9,7 s / fold-epokę) | szacunek z planu 7,6 min; VRAM ≤ 1,34 GB; wynik bitowo zgodny ze starym runem (metryki i ślad loss) |
| Predykcje + wykonanie: 99 wariantów | GPU (inferencja, TF32 off), CPU (tp_exec Numba + replay Polars) | 2 min 6 s | 18 predykcji soft reużytych bez inferencji; replay minutowy tylko dla wariantów ledgera |
| q_val: 18 bloków | CPU, Numba (joint v2) | ~12 s | inferencja 0,005–0,13 s / blok (rozgrzane) |
| Porównanie | NumPy + Numba (segmenty, runy, czynniki transakcji), dopasowanie zdarzeń liniowe (two-pointer) dla 16 tolerancji | 10 s / 18 bloków | brak gęstych macierzy par i wierszowych UDF |

Wąskim gardłem jest trening GPU; reszta poniżej 3 min łącznie. Bez zmian precyzji score (float64) i bez fastmath.

## 36. Rodzina 216 miękkich nauczycieli — eksport developmentu (2026-11-14, `target_eng/family.py`)

Commit kodu `106ae8c`; i7-13650HX (20 wątków logicznych), 64 GB RAM, `.venv-nn` (Python 3.14.5, Numba 0.68.1),
`NUMBA_NUM_THREADS = 16`, EcoQoS wyłączony (`high_qos`). Komendy: `scripts/run_soft_oracle_family.ps1 -Bench -Plan
-Export -Verify -Report`. Backend: CPU Numba (`joint_shift`: prange w kernelu par, forward / backward sekwencyjne),
zapis Polars Parquet; GPU nieużyte i nietestowane (brak buildera GPU).

| Pomiar | Wynik |
| --- | --- |
| Benchmark funl_h0 (M 73 715), τ 0,001, W 15 | warm 1,32 s (pierwsze 1,31 s), kontrole 0,11 s, zapis + hash 0,14 s |
| Benchmark funl_h0, W 30 | warm 4,06 s (pierwsze 4,09 s), kontrole 0,15 s, zapis + hash 0,16 s, tensor par 2,0 GiB, szczyt 3,6 GB |
| W 30 porcjowany (8192 przejść) | 5,38 s, bitowo zgodny → eksport bez porcjowania |
| Pierwsze wywołanie kerneli | ładowanie cache Numby (< 1 s) |
| Eksport 216 (214 computed, 2 reused) | 198 s całość: inferencja 92,7 s (maks. 4,14 s / konfigurację), zapis + hash 61,3 s, reszta = przygotowanie źródeł, diagnostyka, kontrola zgodności |
| Prognoza planu | obliczenia 145 s + zapis 44 s (model liniowy w liczbie par z dwóch punktów benchmarku) |
| Szczyt RSS | 3,17 GB (jeden proces) |
| Miejsce | 4,55 GiB nowych artefaktów (labels ≈ 12–18 MB / konfigurację, marginały skalują się z M·B) |
| Weryfikacja (loader, 216 + przeliczenie 2 centralnych) | 28 s |

Bez cache czynników par między τ (kernel par ≤ 20% czasu inferencji). Jeden proces wystarcza; wiele procesów
mnożyłoby 16-wątkowe kernele bez zysku przy czasie rzędu minut. Precyzja score i inferencji float64 bez fastmath;
q zapisywane float32 po kontroli (maks. błąd konwersji 3,0e-8).

## 37. BASE25 i selekcja cech soft v5 (2026-11-14, `base25.py`, `featgen/gbdt5.py` / `metric5.py` / `select5.py`)

Sprzęt: i7-13650HX (14 rdzeni / 20 wątków), 64 GB RAM, RTX 4060 Laptop 8 GB (nieużywana); Windows 11; `.venv`
(Python 3.14, numpy 2.5.4, polars 2.1.0, numba 0.68.1, optuna 5.0.0); kod `bd908b8` (+ poprawki raportu / weryfikacji
bez zmian modułów score). Dane: development 715 032 min, nauczyciele `f0.25_h0__tau0.001__W15__tev2` i
`funl_h0__tau0.001__W15__tev2`.

- **BASE25**: build 497 partycji dziennych 8,2 s (kernel HTF Numba + kod `base-1.0`, zapis 4 wątki); batch jednym
  wywołaniem 0,29 s; niezależna referencja Polars 0,17 s; cała weryfikacja (porcje, 715 k pojedynczych minut z
  restartami, prefiksy, audyt luk) 22 s.
- **Backend metryki**: własny deterministyczny GBDT soft CE w Numba (2 logity, pełny Hessian 2×2), CPU float64.
  F0: histogramy równolegle po kolumnach (`prange`), 150 rund × 5 foldów: 16–21 s przy 25 kolumnach, 77–104 s przy
  150–160 kolumnach (≈ 14,6 s + 0,55 s × kolumna przygotowania stage, dopasowanie z pilota). Cache F0 na dysku po
  kluczu S / nauczyciel / parametry (EMPTY_ADD i wrażliwość nie liczą F0 ponownie). D_X: 5 foldów równolegle (wątki),
  0,5–5 s. Binowanie X: 0,2–3,5 s (wątki po kolumnach, numpy quantile ≈ 4 ms / 560 k wierszy).
- **Kandydat**: generator raz, potem 5 zadań foldów (wątki; jądra `nogil`); D_XZ szybką ścieżką replay kontroli
  (bitowo = pełne dopasowanie). CPU na kandydata (5 foldów, BASE25): MA ≈ 1,6–1,9 s, RP ≈ 6 s + 2 s generator.
  Przepustowość pilota (1 proces, 10 workerów, 2 procesy równolegle, mediana study): RP 0,56, VP 0,63, ADX 0,87,
  CHAIKIN 0,99, MACD 1,09, KC 1,26, MA 1,49, STOCH 1,74, BB 1,82 ocen/s.
- **Wrażliwość** (432 oceny, 6 stage, 18 workerów): 292 s, szczyt RSS 7,7 GB; koszt głębokości 2 → 4 o ok. +10–40%.
- **Pilot** (2304 oceny, 36 study, 2 procesy × 10 workerów + 10 wątków Numba): sekwencje 2175 s / 2762 s,
  finalizacja ≈ 170 s (z ponowną oceną od zera), szczyt RSS 5,7 / 6,4 GB na proces.
- **Plan rodziny 216** (PREPARED_NOT_RUN, `data/results/featgen/soft_v5/family_plan/plan.json`): budżety 168–544
  ocen / study, 1 340 928 ocen, ≈ 1,95 h na nauczyciela, ≈ 211 h (8,8 dnia) przy 2 procesach.
- Ocenione i nieużyte: GPU (nie mierzone — jądra korekt są małe, sekwencyjne po drzewach; brak deklaracji
  przyspieszenia); float32 histogramów (nie wprowadzone: float64 dla sum i strat zgodnie z kontraktem).
- Komendy: `scripts/run_feature_selection_soft.ps1` (`-Base`, `-Sensitivity`, `-Pilot`, `-Verify`, `-Plan`, `-Report`).

## 38. Naprawa luk MC, BASE25-mc i eksperymentalne porównanie metryk (2026-11-14, `repair_mc.py`, `base25mc.py`, `featgen/mcmp*.py`)

Instrukcja `TRILEVELOPTTRADER_NAPRAWA_LUK_POROWNANIE_METRYK_20261114.md` v1; raporty
`reports/market_gap_repair_mc_20261114.md`, `reports/feature_metric_comparison_20261114.md`. Sprzęt jak w §1
(i7-13650HX 14 / 20, 63,7 GB, RTX 4060 8 GB), `.venv` (numpy 2.5.4, numba 0.68.1, polars 2.1.0). Komenda:
`scripts/run_gap_repair_metric_comparison.ps1`.

- **Naprawa** (NumPy; Polars dla odczytu / zapisu, bez pandas): 112 luk pełnego zakresu w 1,6 s (kalibracja per luka
  z 30 dni = wycinki tablic, histogramy NumPy); pętla Python tylko po minutach syntetycznych (362). Strumień minuta
  po minucie 850 392 min: 10 s. BASE25-mc: jeden przebieg jąder base-2.0 po 715 032 min 0,2–0,5 s; ścieżka per wiersz
  (kontrola) 27 s. Numba tu niepotrzebna (koszt pomijalny).
- **Metoda A** (k-NN): dokładne odległości float64 w jądrze Numba `parallel` (prange po wierszach walidacji,
  `np.partition` per wiersz, ułamkowe wagi remisów); macierz odległości X współdzielona przez kandydatów; Z dodawane
  w tym samym jądrze (bez materializacji D_XZ). Próbka 2 048 × 8 192: przygotowanie 0,05–0,18 s / fold, kandydat
  0,5–1,3 s (20 wywołań). Próbka 8 192 × 32 768: 4–11 s / kandydat. Pełny fold 5 (111 947 × 559 569, 149 + 28 kolumn,
  porcje 512 wierszy, bez pełnej macierzy N×N): 3 076 s dla 3 konfiguracji, szczyt RAM 11,8 GB (szacunek z pomiaru
  porcji: 4 297 s).
- **Metoda B**: BLAS (numpy) dla Φ, ridge (rozwiązanie współdzielone przez kandydatów, niezależne od q), losowe
  cechy Fouriera; próbka 0,1–0,5 s / kandydat; pełny fold 5: 5,5 s przygotowania + 1,5–1,7 s / konfigurację, 8,4 GB.
- **v5 na próbce**: 0,06–0,4 s / kandydat + 2 s F0 / kontroli (BASE25).
- **GPU: niezweryfikowane.** Sonda CuPy (GEMM + `argpartition`) w `.venv` nie wystartowała: `DLL load failed while
  importing cublas` (brak bibliotek cuBLAS w tym środowisku). Brak deklaracji przyspieszenia; wszystkie wyniki CPU.
- Równoległość: jedna warstwa (Numba prange 10–16 wątków; BLAS 4 wątki); przebiegi synthetic i compare
  równolegle tylko podczas pierwszej części (współdzielone 20 wątków logicznych), EcoQoS wyłączone (`high_qos`).

## 39. Próba metryki „zysk reguły-świadka” na 72 konfiguracjach (2026-11-15, `featgen/rwg*.py`)

Instrukcja `TRILEVELOPTTRADER_PROBA_METRYKI_NA_72_KONFIGURACJACH.md`; raport
`reports/feature_rule_gain_trial_72_20261115.md`; pomiar `data/results/featgen/rule_gain_trial/costs.json` (kopia
`reports/rule_gain_trial/costs.json`). Sprzęt jak w §1 (i7-13650HX 14 / 20, 63,7 GB), `.venv` (numpy 2.5.4,
scipy 1.18.1, OpenBLAS). Kod na commicie `ac30b71` + zmiany tej próby. Komenda:
`scripts/run_feature_rule_gain_trial.ps1` (`-Costs` powtarza pomiar).

- **Backend:** NumPy / SciPy na CPU (BLAS GEMM, Cholesky do 518 kolumn projektu, `bincount`); jeden proces, 4 wątki
  BLAS jako jedyna warstwa równoległości. Numba i GPU nieużyte: jądra to małe operacje macierzowe na 2 048–8 192
  wierszach, bez własnych pętli; GPU **niemierzone** (brak deklaracji przyspieszenia). Polars tylko do odczytu
  magazynu cech i zapisu małych tabel; bez pandas.
- **Zgodność z referencją:** port = prototyp na 111 przypadkach, różnica 0 (2 i 8 wątków BLAS).
- **Próbka 8 192 / 2 048 minut na fold** (nie pomiar na wszystkich minutach): przygotowanie foldu (adapter X, część
  X, część q) 0,03 s przy 25 kolumnach, 0,08–0,10 s przy 73–81, 0,17–0,20 s przy 149; współdzielone przez
  wszystkie konfiguracje i przesunięcia. Ocena konfiguracji (5 foldów × prawdziwe minuty + 3 przesunięcia): MA
  0,011 / 0,022 / 0,039 s, ADX 0,024 / 0,035 / 0,053 s, RP 0,076 / 0,087 / 0,106 s (mediany dla 25 / 73–81 / 149
  kolumn; maks. 0,120 s).
- **Cały bank 432 ocen:** 66–77 s, szczyt RAM 4,4 GB; z tego ocena 21,9 s, odczyt kolumn kandydatów 7,7 s,
  konteksty 3,4 s, przygotowanie 30 foldów 3,0 s; ok. 40 s to diagnostyka próby (porównanie kolumn kandydata z
  kontekstem na 672 tys. minut). Większa próba 32 768 / 8 192: 108 ocen w 49 s.
- **Generowanie kolumn** (poza metryką, 715 032 minuty): MA 0,40 s, ADX 2,98 s, RP 1,94 s na konfigurację — 10–100×
  więcej niż ocena.
- **Odtwarzalność:** powtórka banku przerwana po 102 rekordach i wznowiona = 432 / 432 rekordy bitowo równe;
  trzy pojedyncze oceny od zera (0,8 / 1,9 / 3,9 s łącznie z danymi) równe bankowi.
- **Prognoza, nie pomiar:** 1,34 mln ocen przy tej próbce i jednym procesie to 4–40 h samej metryki (+ ok. 1 h
  przygotowań 3 888 study); koszt generowania cech bez zmian. Ograniczenie: pełne minuty i inne rodziny
  generatorów niemierzone.

## 40. Wybór metryki generatorów: RWG vs v5 z wkładem minutowym (2026-11-15, `featgen/mch*.py`)

Instrukcja `TRILEVELOPTTRADER_WYBOR_METRYKI_GENERATOROW.md`; raport `reports/feature_metric_choice_20261115.md`;
pomiar `data/results/featgen/metric_choice/costs.json` (kopia `reports/metric_choice/costs.json`). Sprzęt jak w §1,
`.venv` (numpy 2.5.4, numba 0.68.1). Kod na `0ce437c` + zmiany tej próby. Komenda:
`scripts/run_feature_metric_choice.ps1` (`-Costs` powtarza pomiar).

- **Backend:** RWG — NumPy / SciPy (jak §39); v5 — istniejące kernele Numba `gbdt5` (F0 równolegle po kolumnach,
  korekty jednowątkowo), jeden proces, 8 wątków Numby, 4 BLAS. Statystyki dobowe / tygodniowe i bootstrap blokowy
  (2 000 replik × 2 długości) to `bincount` i indeksowanie tablic, < 0,01 s na ocenę; bez pętli Pythona po
  wierszach. GPU nieużyte i **niemierzone**. Polars tylko do małych tabel; bez pandas.
- **Zgodność:** RWG = bank próby 72 konfiguracji w 46 / 46 ocen (różnica 0); v5 = bank `v5_base` w 46 / 46
  (różnica 0); suma wkładów minutowych = wartość surowa (RWG 0, v5 ≤ 2,6e-8 nata na sumach rzędu 10⁴); `rwg.evaluate`
  dostał tylko opcjonalne wyjścia, pola i arytmetyka bez zmian (testy próby RWG przechodzą).
- **Próbka 8 192 / 2 048, 5 foldów × (prawdziwe minuty + 3 przesunięcia):** przygotowanie wspólne RWG 0,3 s (25
  kolumn) / 1,4 s (149), v5 1,4–1,5 s / 5,8–6,1 s; ocena MA / ADX / RP: RWG 0,017 / 0,03 / 0,08 s i 0,056 / 0,07 /
  0,13 s, v5 0,09 / 0,15 / 0,38 s i 0,02–0,11 / 0,26–0,38 / 0,63 s.
- **Wszystkie dozwolone minuty walidacji (559 664), BASE25, te same dopasowania:** przygotowanie RWG 2,2 s, v5
  1,7–1,8 s; ocena RWG 0,35 / 0,5 / 1,95 s, v5 0,30 / 0,44 / 0,60 s. Szczyt RAM 3,6 GB.
- **Cache:** F0 metody v5 w `metric_choice/cache`, klucz z identyfikatorem (zmodyfikowanego) targetu, haszem q na
  wierszach treningu, wierszami treningu i walidacji; dopasowania wspólne dla scenariuszy o tym samym treningu
  (15 dopasowań foldów na realizację zamiast 70).
- **Całość:** plan 1,7 min, kontrole 3 360 ocen 7,5 min, rynek 1 144 oceny 7,6 min, koszty 1,2 min, uzupełnienie na
  wszystkich minutach 4,5 min. Ograniczenie: trening v5 na 8 192 minutach (ścieżka `mcmp`), nie na wszystkich.

## 41. v5 z korektą uczoną na prognozach z prefiksów (2026-11-15, `featgen/v5pf*.py`)

Instrukcja `TRILEVELOPTTRADER_V5_PROGNOZY_Z_WCZESNIEJSZYCH_MINUT.md`; raport `reports/v5_prefix_forecast_20261115.md`;
pomiar `data/results/featgen/v5_prefix_forecast/costs.json` i `stage1_runs.json` (zestawienie
`reports/v5_prefix_forecast/summary.json`). Sprzęt: i7-13650HX (20 wątków logicznych), 64 GB, `.venv` (numpy 2.5.4,
numba 0.68.1). Kod `fd979ef`. Komenda: `scripts/run_v5_prefix_forecast.ps1` (`-Costs` powtarza pomiar).

- **Backend:** istniejące kernele Numba `gbdt5` bez zmian (F0 `parallel=True` po kolumnach, 8 wątków; korekty
  jednowątkowe `nogil`), jeden proces, bez puli. Przy 25 kolumnach i ≤ 8 192 wierszach F0 trwa około 0,16 s na fold.
  Równoległość po jednostkach nie była potrzebna (cała próba < 10 min). GPU nieużyte i **niemierzone**. Bez pandas.
- **Zgodność:** ścieżka `full` = zapisane rekordy v5 próby `metric_choice` w 48 / 48 (równość dokładna) i
  `mch.V5Fold` w teście syntetycznym. Wznowienie z cache prognoz bazowych odtwarza wyniki dokładnie.
- **Jeden target, 5 foldów:** pełny F0 0,81 s, trzy modele prefiksowe 1,55–1,60 s, korekty 0,10–0,20 s na ścieżkę.
  Ocena kandydata `full` / `ctl6144` / `prefix` 0,041 / 0,026 / 0,005 s (mediana z 5).
- **Całość:** 96 realizacji 587 s (dopasowania bazowe 451 s = 960 foldów × pełny + 3 prefiksy), szczyt RSS 1,16 GB,
  sprawdzenia 51 s. Cache: `cache/base_<key>.npz`, klucz = sygnatura nauczyciela, BASE+, target treningowy, indeksy,
  podział, wersje.

## 42. Mała poprawka do zamrożonej prognozy BASE+ (2026-11-15, `featgen/v5fz*.py`)

Instrukcja `TRILEVELOPTTRADER_TEST_ZAMROZONEJ_PROGNOZY_BASE.md`; raport `reports/v5_frozen_forecast_20261115.md`;
pomiar `data/results/featgen/v5_frozen_forecast/costs.json`, `real.json`, `stage1_runs.json` (zestawienie
`reports/v5_frozen_forecast/summary.json`). Sprzęt: i7-13650HX (20 wątków logicznych), 64 GB, `.venv` (numpy 2.5.4,
numba 0.68.1). Kod `f0c13c4`. Komenda: `scripts/run_v5_frozen_forecast.ps1` (`-Costs`, `-Real` powtarzają pomiar).

- **Backend:** referencja v5 bez zmian (`mch.V5Fold` / `metric5.Stage`, kernele `gbdt5`; F0 `parallel=True`, 8 wątków).
  Nowy solver małej poprawki to jeden kernel Numba `nopython` / `nogil` z sumami sekwencyjnymi (przyspieszony
  gradient z rzutem na kulę L1); skalowanie rang przez `np.searchsorted`. Jeden proces, bez puli po jednostkach
  (cały etap < 10 min). GPU nieużyte i **niemierzone**. Bez pandas.
- **Zgodność:** v5 odtwarza 72 / 72 zapisanych rekordów dokładnie (ścieżka `full` próby prefiksów i oceny v5
  z `fdf62d6`) oraz trzy rekordy `v5_base` bloków rzeczywistych. Solver zgodny z SLSQP na małym przykładzie (test).
  Wznowienie z cache F0 i przebieg bez cache dają wyniki równe bankowi.
- **Jeden target, 5 foldów:** przygotowanie 0,71 s bez cache (F0 0,60 s, korekta kontrolna 0,05 s, biny 0,05 s),
  0,12 s z cache; tablice zamrożonej prognozy 0,004 s. Ocena jednokolumnowego kandydata: v5 0,043 s, mała poprawka
  0,099 s (mediana z 5). Bloki rzeczywiste: MA (1 kolumna) 0,05 / 0,16 s, ADX (5) 0,10 / 0,66 s, RP (28) 0,24 /
  2,33 s; koszt poprawki rośnie z liczbą wejść (225–278 iteracji po 8 192 × 56 wejść przy RP).
- **Całość:** 192 realizacje 500 s (przygotowanie 287 s = 1 920 foldów, oceny v5 53 s, poprawki 143 s), szczyt RSS
  1,16 GB; plan 17 s, kontrole 26 s. Cache: `cache/f0_<key>.npz` na parę (target treningowy, fold).
- **Ograniczenie:** solver jest jednowątkowy; przy szerokich blokach to on dominuje koszt oceny. Nie był
  optymalizowany, bo próba zakończyła się na pierwszym Oracle'u.

## 43. Zewnętrzna optymalizacja Oracle'a (2026-11-15, `extopt/`)

**Uwaga historyczna:** poniższy opis v1 do nagłówka „Korekta izolacji RNG” dotyczy wycofanego przebiegu
TECHNICAL_INVALID. Aktualny wynik i pomiary poprawionego v1.1 są na końcu sekcji, pod „Zakończony przebieg v1.1”.

Instrukcja `docs/oracle_external_opt_instruction.md`, kontrakt `docs/oracle_external_opt_contract.md`, config
`configs/oracle_external_opt_v1.json`. Kod bazowy `2727944`; nowy sterownik używa istniejących silników bez zmiany
ich arytmetyki. Komenda: `scripts/run_oracle_external_opt.ps1 -Plan -Checks`, potem `-FirstFold -Run -CheckWinner -Report`.
Plan przed wynikami w `data/results/extopt/run_20261115/plan.json`, mała kopia w `reports/oracle_external_opt/`.

- Rynek: nowy selektywny adapter Polars/NumPy (`extopt/market.py`), bez materializacji holdoutu. 715 032 minuty,
  pierwszy odczyt 0,47 s; pełny hash tablic równy istniejącemu `CAL_DATA_HASH` (`92ba48aab3a8c1d7`). To pomiar
  odczytu, nie dowód przyspieszenia całej kampanii. Historyczny loader nie jest modyfikowany.
- Oracle: istniejący dokładny solver Numba, ścieżki bez tabel Q; ścieżka unlimited współdzielona wyłącznie gdy
  mieści się w K danego horyzontu. Soft: istniejący joint v2 float64, q eksportowane float32 po bramce kontrolnej.
- v5: istniejące kernele Numba `gbdt5` / `metric5` / `select5`, próbka 8192/2048, pięć wewnętrznych foldów,
  korekty jednowątkowe równolegle po foldach/kandydatach; F0 równolegle po kolumnach. GPU histogramów nie jest
  ponownie wdrażane: wcześniej zmierzony brak korzyści (§ dotyczące v4); ta kampania nie deklaruje wyniku GPU v5.
- Student: `.venv-nn`, PyTorch/CUDA, GRU W16 L, 3 epoki przy horyzoncie LR 15; model i preprocessing od zera
  per fold. Faktyczne czasy i pamięć etapu zapisuje `student/result.json`; pierwszy pełny fold oraz ETA
  `first_fold.json` / `eta.json`. Porównanie CE z torch pominięte w `.venv` jest testem CPU i zostało wykonane
  w `.venv-nn`; faktyczne wykonanie GRU na CUDA i osobny test CUDA zostały sprawdzone na urządzeniu.
- Zasoby są oddzielone od planu samplera; efektywne limity każdej sesji w `sessions.json` i `execution.json`.
  CPU: i7-13650HX (14 rdzeni, 20 wątków), RAM 64 GB, GPU RTX 4060 Laptop 8 GB. Ustawienia można dostosować bez
  zmiany propozycji, budżetów, próbek i kolejności informacji przekazywanej TPE.
- Nowe moduły nie importują pandas; istniejący replay nadal korzysta z minimalnych legacy funkcji księgowania
  wymienionych w `performance_exceptions.md`. Kontrola importów i masowych pętli pozostaje w `test_perf_policy.py`.

Stan i pomiary całego przebiegu są aktualizowane w `reports/oracle_external_opt_20261115.md` i małych tabelach
`reports/oracle_external_opt/`. Nie zastępować nimi brakujących rzeczywistych foldów; brak ukończenia = INCOMPLETE.

Pierwszy rzeczywisty fold t00/fold0: selekcja 399,07 s (18 study × 64 = 1152 poprawne oceny), generowanie
661,43 s i oceny v5 160,78 s sum czasu workerów; 170 kolumn, GRU 3 epoki 19,34 s na 282 792 wierszach,
predykcja 0,54 s, replay 0,40 s, wejścia/preprocessing 3,98 s. RSS teacher/features/student 0,70/2,95/3,03 GiB,
VRAM treningu 0,404 GB. Ścieżki były w zgodnym cache: odczyt 0,16 s, ich pierwotny solve 6,15 + 0,21 s.
Pełny fold 448 s obejmuje starty interpreterów i zamykanie procesów, nie tylko sumy etapów. Odtworzenie obu
rachunków z zapisanych predykcji/ścieżek w `.venv` daje dokładnie te same X/Y foldu (1,59423337845/−1,08597805460).

Po pierwszym foldzie limity wykonania zapisano w `execution.json`: solver 4, 3 procesy cech po 4 workery/4
wątki Numby, 1 proces GRU (4 wątki CPU) — główny budżet 20 wątków logicznych, bez zmiany planu/propozycji.
Pierwszy worker CUDA zgłosił Windows fast-fail 0xC0000409 po ukończeniu i zapisie wyniku; zapis został niezależnie
zweryfikowany. Zakończenie workerów po zapisie używa `TerminateProcess` na własnym procesie (CRT `_exit` nadal
odłącza DLL CUDA); krótka rzeczywista operacja CUDA i zakończenie: exit 0. Nie jest to fallback obliczeń.

Dalszy audyt wykazał, że pierwsze nietypowane wywołanie `TerminateProcess` zwracało błąd 6 (nieważny uchwyt
Win64). Poprawka używa jawnych typów HANDLE/UINT i kończy worker przed niszczeniem buforów, po trwałym zapisie.
Rzeczywisty test CUDA z przejęciem blokady po zakończeniu: zaliczony. Pierwotna przyczyna fast-failu nie jest
ustalona; użytkownik obniżył też OC GPU (dokładne offsety niepodane). Re-inferencja wszystkich 9 zapisanych modeli
t00 po zmianie OC odtwarza score'y i decyzje bitowo (maksymalna różnica 0), bez treningów. Nowe wyniki zapisują
szczyt CUDA allocated/reserved również przez predykcję, a nie tylko epoki treningu. Pierwsza wartość 0,404 GB
wyżej dotyczy treningu; nie jest pełnym szczytem inferencji.

Ostatnia sesja zasobów: 5 procesów cech po 3 workery/3 wątki Numby, solver 4, Student 1 wątek CPU, BLAS 1
(główne pule łącznie 20). Wagi początkowe GRU CPU 1 vs 4 wątki są identyczne dla 25/155/643 wejść. Historia
w `sessions.json` / `resource_adjustment.json`, bez zmiany configu badawczego. Niezależny `extopt.monitor`
próbkuje sumę RSS procesów co 2 s i VRAM urządzenia co 10 s od chwili startu monitora; nie odtwarza wcześniejszych
szczytów, VRAM urządzenia zawiera pulpit/inne aplikacje. Dane per etap i zakres pomiaru opisuje raport.

### Korekta izolacji RNG — v1.1 (2026-11-15)

Wstępny `run_20261115` został zatrzymany jako **TECHNICAL_INVALID**: pełna macierz BASE+ w fingerprintach
study zawierała późniejszą walidację. Zmiana tylko wiersza 326232 przy identycznym treningu zmieniła seed
900447157 → 2900459635. Wycofano 2 pełne wyniki / 21 ukończonych foldów, bez użycia ich do dalszego TPE.
Archiwum małych wyników: `reports/oracle_external_opt_invalid_20261115/`; nie traktować wcześniejszych
pomiarów/rezultatów Studentów jako wyniku poprawionego pilota.

Aktualne: `configs/oracle_external_opt_v1_1.json`, `data/results/extopt/run_20261115_causal/`. Ten sam plan ośmiu
LHS, domeny, seed, budżety i receptury; świeże selekcje/wagi/Optuna. Reużyte są 62 poprawne targety i zgodne
ścieżki. Silnik v5 bez zmian. Adapter podaje tylko prefiks treningu, także do hashów, seedów, F0 i generowania
kandydatów; naprawa dostępna po cutoff jest nieznana. Rozszerzenie zaakceptowanych kolumn na walidację następuje
po zamrożeniu decyzji, z dokładnym porównaniem znanego prefiksu i hashami obu artefaktów. Okno treningowe GRU nie
może zawierać danych niedostępnych na końcu treningu. Kontrola całych dwóch generacji po zmianie przyszłości /
późnej naprawy / globalnego fingerprintu i liczby workerów 2→3 daje identyczne propozycje, score'y i wybór.

Benchmark CPU, i7-13650HX / 64 GB, NumPy 2.5.4 / Numba 0.68.1, 4 wątki Numby, 1 OMP, 2 Polars, na kodzie
`db595da` + poprawka v1.1 (ten sam `metric5/gbdt5/gen3`). Polecenia:

```powershell
$env:PYTHONPATH='src'; $env:NUMBA_NUM_THREADS='4'; $env:OMP_NUM_THREADS='1'; $env:POLARS_MAX_THREADS='2'
.venv/Scripts/python.exe benchmarks/benchmark_extopt_prefix.py --variant full --out data/results/extopt/run_20261115_causal/benchmark_full.json
.venv/Scripts/python.exe benchmarks/benchmark_extopt_prefix.py --variant prefix --out data/results/extopt/run_20261115_causal/benchmark_prefix.json
```

9 stałych konfiguracji (po jednej na generator, seed 37), 3 rozgrzane powtórzenia, rzeczywiste etykiety pierwszego
foldu, zawsze ta sama pełna ocena v5 (5 foldów × 4 warianty). Wszystkie straty i score'y dokładnie równe, także
prefiksy wszystkich dziewięciu generatorów. Mediany i rozrzut w `benchmark_comparison.json`.

| Etap / wejście | Wariant | Bazowy | Nowy | Przyspieszenie | Peak RSS | Zgodność |
| --- | --- | ---: | ---: | ---: | --- | --- |
| cały harness: przygotowanie, rozgrzanie i 27 ocen | generowanie 715 032 → 326 231 min | 31,35 s | 17,14 s | 1,83× | 1,06 → 0,94 GiB | wszystkie straty dokładnie |
| RP: generowanie + v5, mediana 3 | pełny / prefiks | 2,053 s | 1,055 s | 1,95× | jak wyżej | dokładnie |
| VP: generowanie + v5, mediana 3 | pełny / prefiks | 1,108 s | 0,674 s | 1,64× | jak wyżej | dokładnie |
| MACD: generowanie + v5, mediana 3 | pełny / prefiks | 1,499 s | 0,711 s | 2,11× | jak wyżej | dokładnie |

To pomiar reprezentatywnego etapu na jednym foldzie, nie dowód przyspieszenia całej kampanii ani porównanie
wyników wycofanego v1 i poprawionego v1.1. Pełny pierwszy fold v1.1 jest mierzony osobno i wchodzi do ośmiu ocen.

### Zakończony przebieg v1.1 — 8 ocen / 72 foldy

Plan `reports/oracle_external_opt/plan.json`, config `configs/oracle_external_opt_v1_1.json`, wyniki
`data/results/extopt/run_20261115_causal/`, kod obliczeń `32965e8` (hash planu bez zmian), poprawka wyłącznie I/O
`98c9f68`. Komenda wykonania: `scripts/run_oracle_external_opt.ps1 -FirstFold -Run -CheckWinner -Report`;
wznowienie z zapisanych etapów: `-Run -CheckWinner -Report`. Pełny raport i tabele
`reports/oracle_external_opt_20261115.md`, `reports/oracle_external_opt/`.

- **Rzeczywisty zakres:** 8/8 par X/Y, 72 GRU po 3 epoki, 1296 study, 82 944 poprawne konfiguracje (bez
  EMPTY_ADD i technicznych powtórzeń). Do Optuny przekazano osiem par w kolejności ledgeru. Dziewiąta propozycja
  jest z TPE, PENDING, bez wykonania; odtworzenie z ledgeru jest identyczne. Brak holdoutu i danych archiwum 216.
- **Czas całkowity:** przedział od startu pierwszego foldu do ósmego tell to
  15:05:00.351–17:28:40.823 UTC, **8620,472 s = 2,395 h**, ze wznowieniem i współbieżnością.
  Zapisane czasy etapów sumują się do 14,261 h (sumy niezależnych zadań, nie czas ścienny). W trzech wznowionych
  selekcjach `sequence_wall_s` opisuje ostatnią sesję; dodatkowe przerwane sesje workerów to 146+409+195=750 s
  z zaokrąglonych logów, wykazane osobno w tabelach. Wcześniejszy koszt wycofanego v1 i obliczenia reużytych
  ścieżek/62 targetów nie są częścią czasu v1.1.
- **Pierwszy poprawny fold:** 328,282 s z uruchomieniem procesów; cache ścieżek/etykiet 0,164/0,049 s,
  oryginalny solve 6,145+0,206 s i joint 0,425 s w manifestach. Selekcja 287,076 s, generowanie 296,417 s
  i ocena v5 131,727 s sum czasu zadań; 170 kolumn, GRU 18,205 s, inferencja 0,512 s, replay 0,129 s,
  wejścia/rozszerzenie cech 12,692 s. Pierwszy fold wliczony do końcowych ośmiu ocen.
- **Rozkład kosztów:** mediana ostatniej sesji selekcji 636,079 s (maks. 816,107 s); GRU 45,142 s
  (18,205–67,453 s), łącznie 3336,446 s treningu. Zestawy foldowe mają 134–179 kolumn (mediana 163).
  Zimny start interpreterów/JIT pozostaje w czasach ściennych; benchmark rozgrzany powyżej jest osobny.
- **Zasoby:** monitor od 15:04:59 UTC do końca kampanii: szczyt sumy RSS **10,746 GiB**, co 2 s;
  minimum dostępnego RAM hosta 42,929 GiB. GPU całego urządzenia **1593 MiB**, co 10 s, wraz z pulpitem i innymi
  aplikacjami. PyTorch allocated/reserved pojedynczego modelu przez koniec inferencji maks. **1,401/1,441 GB**.
  Sam trening pierwszego modelu 0,404 GB nie jest jego pełnym szczytem (inferencja 1,156/1,208 GB).
- **Efektywne pule:** początkowo 5 procesów cech × 3 workery/3 Numba, solver 4, Student 1 CPU; po ukończeniu
  wszystkich nauczycieli 6 × 3, rezerwowy solver 1, Student 1 (główne pule maks. 20), BLAS 1. Wyłączono EcoQoS
  dla workerów, co potwierdziło API Windows. Restart koordynatora zachował osierocone workery dzięki blokadom OS.
  Historia zasobów i wznowienia w `sessions.json` / `resource_adjustment.json`; nie zmieniają parametrów.
- **Backend:** Polars/NumPy do odczytu i adapterów, istniejące Numba nopython do Oracle'a, joint v2 i v5,
  PyTorch 2.14.1+cu130 / CUDA 13.0 na RTX 4060 Laptop 8 GB do GRU. CPU i7-13650HX 14C/20T, 64 GB RAM,
  NumPy 2.5.4 / Numba 0.68.1, środowiska i sterownik w `environment.json`. GPU v5 nie jest wdrożone ani
  przedstawiane jako przetestowane; historyczne pomiary nie uzasadniały nowego backendu. Bez nowych zależności.
- **Zgodność:** 72 testy CPU zaliczone, 1 Torch skip w `.venv` sprawdzony osobno; 15 testów soft targetów
  w `.venv-nn` zaliczone (1 dawny test pełnego loadera celowo zastąpiony selektywnym), 4 testy wykonania NN/CUDA
  zaliczone. 1260 rozszerzeń kolumn zachowuje znany prefiks dokładnie. Dziewięć modeli zwycięzcy t06 odtwarza
  score'y bitowo (różnica 0), decyzje dokładnie; ich oba rachunki i średnie X/Y odtworzone dokładnie.
- **Trwałość I/O:** trzy WinError 5 przy `os.replace` checkpointu, wszystkie wznowione z trwałego stanu. Dodano
  maks. 9 prób tego samego zapisanego/fsync pliku dla błędów Windows 5/32/33 (łącznie do 2,55 s oczekiwania);
  brak zapisu w miejscu docelowym, trwała odmowa nadal zgłaszana. Trzy testy zachowania starego pliku i błędów
  zaliczone. To poprawka zapisu bez zmian obliczeń; liczba ocen utraconych przed zapisem nie jest znana.
- **Wynik:** t06, f=5.995542783779131, h_min=103, τ=0.0013545232516754028, W=57; X=2,754726,
  Y=−0,902546. Wszystkie 72 foldy Studentów tracą; zwycięzca −53 041,71 USDC na 9 rachunkach po 10 000.
  FLAT ma 0. Wynik wyboru na developmencie, bez modelu do wdrożenia i bez zmiany protokołu po wynikach.

Weryfikacja bez treningu: `scripts/run_oracle_external_opt.ps1 -CheckWinner -Report` i
`.venv/Scripts/python.exe scripts/audit_oracle_external_opt.py`. Kontrola zapisanych wag:
`.venv-nn/Scripts/python.exe -m trilevel_v1.extopt.verify_model --trial 6 --fold 0` (foldy 0…8).
Brak dowodu, że zmiana OC GPU sama usunęła wcześniejszy fast-fail: zmieniono też zakończenie workerów CUDA.
W poprawionym v1.1 nie wystąpiła awaria workerów GPU. Nie deklarujemy przyspieszenia całej kampanii względem v1.


## 44. Storage and retention (2026-11-16)

Baseline: 1187b5846f3c26fc6cde07ef3817945a7740ec5c; Windows 11, i7-13650HX / 64 GB,
Python 3.14.5, NumPy 2.5.4, Arrow 26.0.1. NumPy/zipfile DEFLATE6 for array caches;
Arrow Parquet Zstd1 + byte-stream split for floats. No new dependencies or pandas.
GPU, Numba or Polars GPU do not apply to file compression; no production study/training run.

Initial audit: repository ~196.4 GiB logical; data 191.499 GiB; D: initially 0 bytes free.
Results: extopt 97.840 GiB (training features 52.290, evaluation features 37.999);
featgen 23.175; students 16.649; oracle_targets 13.703; active trilevel 12.045.
Repository size explains only part of the full drive (~953.87 GiB).

Conservative cleanup plan: 5867 files / 20.633 GiB of reproducible caches:
old solver mmap 7.644 GiB, F0/prefix logits 3.490 GiB, completed metric_comparison
diagnostic columns 9.499 GiB. Excludes raw market, exported targets, models,
checkpoints, ledgers, evaluation banks and features referenced by models.
Regenerating a deleted cache on a later authorized rerun incurs computation.

Initial deletion commands were rejected by automatic review (blocked by policy);
no space was reclaimed by those commands. Implementation and initial tests were
prepared on C:. Later D: gained 45.6 GiB externally, allowing deployment.
Final cleanup outcome is recorded in reports/storage_cleanup_20261116.md.

Changes:
- Atomic compressed NPZ streams arrays without pickle; fsync/replace uses existing
  bounded Windows retry. Failed writes remove their temporary file. ENOSPC skips
  only the disposable cache with an explicit warning, preserving computed arrays
  in RAM. Other errors propagate. Durable checkpoints still require free space.
- Sequence retires previous F0 only after durable CONFIG checkpoint, and the last
  F0 after COMPLETE. Incomplete study/checkpoint preserves the current cache.
- Parquet floats: lossless byte-stream split, no float dictionaries, Zstd1;
  other types retain dictionaries. Existing files are not re-encoded, preserving
  all their recorded SHA checksums.
- Exact storage revision witness array_cache_compat.json registers the new full
  selector digest AND helper SHA as equivalent to selector 7a79360e8b3c581b.
  Any unregistered engine/helper edit changes the identity. Existing plan,
  seeds, budgets, selection keys and completed results remain compatible.
- AST policy forbids new raw savez writers. Frozen legacy exceptions are listed
  in performance_exceptions.md. Small audit/config JSON stays readable;
  necessary uncompressed solver mmap is temporary, not an archive.

Real-artifact benchmark: nine-fold F0 (18 arrays), full generated VP Parquet.
Five complete write/read repetitions; scratch C:, source D:. Every roundtrip
compares dtype, shape and exact float bits, including no precision reduction.
Raw measurements, ranges, versions and NPZ SHA: reports/storage_benchmark_20261116.json.

| Artifact | Variant | Bytes | Median write | Median read |
| --- | --- | ---: | ---: | ---: |
| npz | stored | 1,478,992 | 0.0017 s | 0.0101 s |
| npz | deflate6 | 1,348,437 | 0.0316 s | 0.0146 s |
| npz | deflate6_atomic | 1,348,437 | 0.0434 s | 0.0068 s |
| parquet | default | 203,407,925 | 0.8500 s | 0.0665 s |
| parquet | float_bss | 178,621,826 | 0.3536 s | 0.0540 s |
| parquet | float_bss_zstd3 | 177,807,204 | 0.4314 s | 0.0570 s |


Selected BSS/Zstd1: 12.2% smaller, 2.40x faster write on this actual feature file.
Zstd3 only saves another 0.46% and was slower in the repeated comparison.
NPZ DEFLATE6 saves 8.83%, costing ~42 ms extra; DEFLATE1 initially enlarged the
file to 1,487,628 B and was rejected. F0 retention is the larger saving.
Harness peak RSS 1.07 GB (not per-variant memory). This measures full artifact
write/read, not an entire campaign speedup. C:/D: may be different devices;
OS cache was not flushed. No JIT or GPU benchmark applies.

Validation: exact old/new two-generation selection comparison, four studies x
eight configurations, different worker counts. All proposals, L/L_control/s/score,
decisions and accepted columns match exactly. Completed F0 cache files: 4 to 0.
Read-only verification of the saved active v2 plan passes without modifying it.
Tests cover ENOSPC and other errors, atomicity, cache preservation on failed
checkpoint, retention/resume, float bits, empty/strided arrays, dtypes, UTC/nulls.
Initial isolated suite: 58 passed, 3 skipped (Torch absent and two real-data cases
not available in the isolated copy). Final repository suite: 60 passed, 1 skipped
(Torch absent in CPU venv), 45.13 s; git diff --check passes.

Reproduction:

    $env:PYTHONPATH='src'
    .venv/Scripts/python.exe benchmarks/benchmark_storage.py --npz <F0.npz> --parquet <VP.parquet> --scratch C:/Users/philipz/AppData/Local/Temp --out reports/storage_benchmark_20261116.json
    .venv/Scripts/python.exe -m pytest tests/test_storage.py tests/test_feature_generators_soft_v5.py tests/test_oracle_external_opt.py tests/test_trilevel_meta.py tests/test_atomic_io.py tests/test_perf_policy.py -q
    ./scripts/clean_storage.ps1
    # Apply only while project processes are stopped:
    ./scripts/clean_storage.ps1 -Apply

## 45. Resume and explicit v2 budget (2026-11-16)

User authorised completing the initial eight v2 trials and eight further TPE
evaluations (16 total). `scripts/run_trilevel_study.ps1 -TotalEvaluations 16`
persists only the difference from the ledger's current grant. Repeating this
command is idempotent; ordinary resume uses the saved grants. The coordinator
skips completed trials, resumes the first unfinished trial, and asks TPE only
after all earlier results are told. The next proposal after the budget is saved
PENDING. Historical v1.1 remains untouched.

Only orchestration changed: nine-fold v5, selected columns, soft targets, GRU,
stopping, refit, accounts and CPU/CUDA backends retain their existing contracts.
No performance claim or computational benchmark applies to this control-flow
change. The frozen plan is preserved; an exact old/new driver SHA amendment is
required, while every other plan field must match. Tests cover interruption
during TPE, proposal reuse after restart, result ordering, budget persistence,
idempotence, rejection of reduced budgets and unrelated plan changes.

Validation: 63 passed / 1 skipped (Torch absent in CPU venv), 188.10 s;
separate CUDA tensor computation passed on RTX 4060 Laptop GPU. Production
resumed in the background at 03:26 CET; t05 advanced past g2_MACD at 03:28.
Details and exact driver SHA amendment: `reports/trilevel_resume_20261116.md`.

## 46. Profil aktywnego meta-study dziewięciu foldów v3 (2026-11-18)

Profil obejmuje **58 ukończonych prób v3**, t00–t57, z `trilevel_ninefold_student_v3`. t58 jest PENDING.
Każda próba używa jednej selekcji v5 (2048 konfiguracji, dziewięć foldów na konfigurację), dziewięciu modeli GRU
W16 L, wspólnego early stopping i replayu wybranej epoki na dziewięciu rachunkach. Wyniki v2 są historyczne.
Źródła danych v3 z planu to `features=01ea34f890f28f94`, `reference=40446336d1aa1824` i selektor `7a79360e8b3c581b`.
Ostatnia sesja t50–t57 używała commitu `81a4c7c`, 12 workerów selekcji, czterech wątków solvera i jednego
workera PyTorch CUDA z jednym wątkiem CPU. System Windows 11, i7-13650HX (14 rdzeni, 20 wątków), 64 GB RAM,
RTX 4060 Laptop 8188 MiB, sterownik 621.24, Python 3.14.5, NumPy 2.5.4, Polars 2.1.0, Numba 0.68.1,
Optuna 5.0.0, PyTorch 2.14.1+cu130.

| Etap | Mediana 58 prób | Mediana ostatnich 8 | Mediana udziału w czasie ostatnich 8 |
| --- | ---: | ---: | ---: |
| Cała ocena | 18 min 54 s | 21 min 07 s | 100% |
| Kalibracja GRU z przygotowaniem wejść i walidacją | 8 min 16 s | 11 min 07 s | 54% |
| Selekcja cech v5 | 7 min 26 s | 8 min 16 s | 38% |
| Referencje Oracle’a i miękkie targety | 1 min 27 s | 1 min 34 s | 8% |
| Replay wybranej epoki, kontrola rachunków i domknięcie oceny | 15 s | 15 s | 1% |

Czas całej oceny pochodzi z zegara monotonicznego koordynatora, a czas selekcji ze znacznika w artefakcie v5.
Granicę pozostałych etapów odtworzono z logów, manifestów i ledgeru, zwykle z rozdzielczością około 1 s.
`log_selection_interval_s` w CSV obejmuje też czynności przed i po liczniku selekcji, więc to jego używa się
do sumowania przedziałów. Każda kolumna tabeli zawiera mediany liczone osobno. Z sum czasów zadań generowania
i scoringu nie można wyliczyć czasu ściennego, bo zadania zachodzą na siebie. Czasy epok są z checkpointów,
których krzywe J sprawdzono dokładnie względem `early_stopping.json` we wszystkich 58 próbach. Checkpoint zapisuje
czas zapisu poprzednich epok, więc dla ostatniej epoki każdego foldu ta składowa nie jest dostępna.

- Kalibracja była najdłuższym etapem w 39/58 prób, selekcja w 15/58, a referencje i etykiety w 4/58.
  Ostatnie osiem trwało od 16 min 28 s do 24 min 55 s. W t23 kalibracja dochodzi do 22 min 31 s przy 15 epokach.
  W najdłuższej t20 referencje i targety zajęły ok. 28 min 47 s z 42 min 37 s.
- W ostatniej ósemce same kroki treningowe GRU zajmowały medianę 556 s, walidacje J 25 s. Różnica do czasu
  kalibracji wynosiła medianę 83 s. Obejmuje między innymi start workera, złożenie BASE+, dopasowanie scalerów,
  przebudowę wejść w każdej epoce i zapis. Zmierzony szczyt pamięci w kampanii to 7,42 GiB sumy RSS procesów
  i 3443 MiB użycia całego GPU razem z pulpitem i innymi aplikacjami (próbki odpowiednio co 2 s i co 10 s).
- W v5 najdroższe study w ostatniej ósemce to STOCH (66 s w dwóch przejściach), MACD (48 s), KC (48 s),
  CHAIKIN i ADX (po 45 s). Samo dopasowanie bazowego modelu drzew F0 w kolejnych etapach daje około 73 s.
  RP i VP zajmują po ok. 22 s przy aktualnym przydziale konfiguracji.

**Benchmark ponownego użycia wejść GRU.** Na istniejącym t57 (163 kolumny, 326 232–671 832 wierszy na fold)
odtworzono dziewięć wejść z zapisanymi scalerami i targetami. Pomiar obejmuje bieżące `prep.apply`, walidację
etykiet z `TrainData` i transfer na CUDA, z synchronizacją przed i po przebiegu. Po rozgrzaniu (10,43 s)
czasy pięciu przebiegów bazowych to 9,056 / 8,807 / 10,170 / 8,285 / 8,756 s. Jednorazowe utworzenie
dziewięciu wejść w pamięci GPU zajęło 9,344 s, a ich kolejne pobranie 3–6 µs. `X`, `rows` i `y` były bitowo
identyczne w dziewięciu foldach. Szczyt zaalokowanej pamięci samych wejść wzrósł z 0,450 do 3,006 GB
(3,022 GB zarezerwowane przez alokator w wariancie z cache). Pomiary nie obejmują pamięci modeli i optymalizatorów.
Przy sześciu epokach t57 i późniejszym replayu różnica kosztu przygotowania to prognozowane **52 s, ok. 4% całej
oceny t57**. Pełny trening z tym wariantem i szczyt VRAM podczas współistnienia z modelami wymagają osobnego pomiaru.

Opcje według zmierzonego kosztu:

1. Utrzymywać raz zbudowane wejścia foldów w GPU do końca kalibracji i replayu. Rezerwę sprawdzić podczas
   rzeczywistego treningu, porównując per fold krzywe J, wspólną epokę, predykcje i wyniki rachunków.
   Drugim wariantem jest cache macierzy po skalowaniu w RAM i pomiar samego transferu. Po wydzieleniu przygotowania
   największym kosztem pozostaje przejście treningowe. Pomiar CUDA powinien rozdzielić GRU, przygotowanie okien,
   funkcję straty oraz aktualizację wag, zanim zmieni się którąkolwiek operację.
2. Porównać 8/12/16 workerów na tych samych archiwalnych partiach STOCH, MACD i KC, z niezmienionym score.
   Osobno zmierzyć odczyt i ponowne składanie BASE+ oraz binning niezmienionych kolumn. F0 zależy od targetów
   i bieżącego zestawu kolumn, więc każda próba ponownego użycia wymaga identycznych wejść danego foldu.
3. Dla skrajnych czasów Oracle’a porównać 4/8/12 wątków Numba na zapisanym problemie z dużym K, z dokładną
   zgodnością ścieżki i kapitału. Dopiero potem porównać ograniczoną współbieżność niezależnych foldów,
   kontrolując łączny RAM i rozmiary checkpointów solvera. Nie zmienia to budżetu ani granic foldów.

Czasy per próba są w [CSV](../reports/trilevel_v3_trial_profile_20261118.csv). Polecenia z katalogu tego worktree:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.venv-nn/Scripts/python.exe benchmarks/profile_trilevel_trials.py --checkpoints --csv reports/trilevel_v3_trial_profile_20261118.csv
$env:PYTHONPATH = (Resolve-Path '../TrilevelOptTrader-ninefold/src').Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:NUMBA_CACHE_DIR = Join-Path (Get-Location) 'data/.trilevel-benchmark-numba'
$env:NUMBA_NUM_THREADS = '1'
$env:POLARS_MAX_THREADS = '1'
.venv-nn/Scripts/python.exe benchmarks/benchmark_trilevel_fold_inputs.py --trial t57
```

Pomiary oparto na istniejących artefaktach. Benchmark wejść uruchamia tylko przygotowanie macierzy i tensorów.

## 47. Selekcja v5: wczytanie i hashowanie BASE+ raz na kolumnę (2026-11-18)

Poprzednio `Sequence` przed każdym generatorem wczytywał ponownie zaakceptowane bloki z Parquet i składał z nich
macierz. Każdy nowy `Stage` ponownie hashował wszystkie kolumny. Teraz `Sequence` przechowuje zaakceptowane bloki
w pamięci i zapamiętuje ich hashe. `Stage` pobiera potrzebne wiersze bezpośrednio z kolumn. Przy wznowieniu bloki
są odtwarzane z listy już zaakceptowanych konfiguracji. Archiwalne selekcje zachowują swój identyfikator silnika.

Pomiar na `t57` v3, w istniejącej sekwencji `xo_298f6744121d566e`, dane i środowisko jak w §46. 671 831 wierszy,
od 25 do 163 kolumn, 18 etapów i końcowy BASE+. Pomiar obejmuje wczytanie źródeł i obliczenie hashów, z rozgrzanym
cache systemu plików. Pięć powtórzeń po jednym rozgrzewkowym, naprzemienna kolejność. Polars 2 wątki,
Numba i OMP po 4, OpenBLAS 1. Zapisane hashe BASE+ wszystkich 19 zestawów zgodziły się dokładnie.

| Przygotowanie BASE+ | Mediana [min–max] | Szczyt RSS w pomiarze |
| --- | ---: | ---: |
| Odczyt i składanie macierzy od nowa | 37,14 s [36,97–37,37] | 2,59 GiB |
| Kolumny i hashe przechowywane między etapami | 1,89 s [1,81–1,92] | 1,62 GiB |

W osobnej sesji gotowy kod `BasePlusColumns` uzyskał 1,79 s [1,73–1,86], maksimum 1,51 GiB RSS, przy
pięciu powtórzeniach i tej samej kontroli hashów. Odtworzył również straty i score 24 archiwalnych konfiguracji
na 12 workerach. Regresja na dwóch pełnych generacjach syntetycznych porównała z macierzą C kolejność, tożsamość,
score wszystkich propozycji i zaakceptowane parametry. Pula selekcji, cache F0 i logika wznowienia pozostały te same.
Punkt odniesienia v3 ma identyfikator `7a79360e8b3c581b`, bieżący selektor `e718c4cab20a3613`.

Oszczędność wyniosła ok. 35 s dla badanego komponentu. To odtworzenie całej sekwencji przygotowania BASE+,
z zapisanymi decyzjami. Nie mierzy ponownego wyszukiwania, czasu pełnego triala ani szczytu pamięci w trakcie
jednoczesnej oceny kandydatów. Przechowywane bloki są nadal w pamięci podczas oceny kandydatów, więc do pomiaru
szczytu RAM kolejnego pełnego przebiegu trzeba wliczyć ten czas życia danych.

Osobno porównano trzy pule na pierwszych zapisanych partiach `g1_STOCH`, `g1_MACD` i `g1_KC` z t57.
Każda partia obejmowała osiem konfiguracji, każda konfiguracja dziewięć foldów. Po rozgrzaniu wykonano po pięć
powtórzeń. Czasy dotyczą wykonania partii. Lossy i score każdej z 24 konfiguracji zgodziły się dokładnie z archiwum.

| Workery | STOCH [s] | MACD [s] | KC [s] | Suma na powtórzenie, mediana [min–max] |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2,26 | 1,86 | 1,02 | 5,20 s [3,87–5,34] |
| 12 | 2,28 | 1,54 | 1,07 | 4,89 s [3,63–5,24] |
| 16 | 2,25 | 1,40 | 1,08 | 4,78 s [4,72–4,88] |

16 workerów pomagało w MACD. Dla kompletu trzech partii przewaga mediany wobec 12 to 0,12 s, a zakresy są
nałożone. Na podstawie tego pomiaru nie zmieniono liczby workerów w konfiguracji.

Odtworzenie z katalogu repo, na zachowanych artefaktach v3:

```powershell
$env:PYTHONPATH = 'src'
$env:NUMBA_NUM_THREADS = '4'
$env:OMP_NUM_THREADS = '4'
$env:POLARS_MAX_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '1'
.venv/Scripts/python.exe benchmarks/benchmark_trilevel_v5.py assembly
.venv/Scripts/python.exe benchmarks/benchmark_trilevel_v5.py workers
```

Walidacja kodu: 61 testów zaliczonych, jeden pominięty z powodu niedostępnego archiwum rodziny soft Oracle.
Obejmuje zestawy `test_feature_generators_soft_v5`, `test_storage`, `test_perf_policy`, `test_oracle_external_opt`
i `test_trilevel_meta`. SHA-256 planu i ledgeru v3 zgodne ze stanem sprzed pomiarów.

## 48. Ścieżka pojedynczej próby v4 (2026-11-18)

[Protokół v4](trilevel_full_oracle_v4.md) liczy jedną ścieżkę Oracle’a i jeden eksport joint v2 na development.
Selekcja v5 na CPU używa 12 workerów oraz pamięci kolumn BASE+ opisanej w §47. Liczba foldów spada
z dziewięciu do trzech. Łączna liczba wierszy treningowych próbkowanych na konfigurację wynosi 73 728
w obu protokołach. Liczba próbkowanych wierszy walidacji wynosi 12 288 w v4 wobec 18 432 w v3.

Student składa BASE+ raz. Dla każdego z dwóch treningów osobno dopasowuje scaler i tworzy na GPU zestaw
tensorów, używany przez wszystkie epoki. Dwa treningi trzymają zestawy kolejno. Kalibracja i końcowy
trening zapisują czasy epok oraz szczyt alokacji CUDA. `final_refit.json` zapisuje również czas
przygotowania wejść, czasy etapów danej sesji i szczyt pamięci zarezerwowanej przez CUDA po reficie.
Selekcja, eksport etykiet, referencja i replay mają własne liczniki czasu.

Kontrola na rzeczywistym kalendarzu odczytała 715 032 minut developmentu i potwierdziła komplet próbek
we wszystkich trzech foldach oraz 43 200 minut replayu. Test na 128 syntetycznych minutach wykonał dokładne
rozwiązanie Oracle’a, joint v2, dwa treningi i replay na CPU oraz z treningiem na RTX 4060 Laptop.
Weryfikacja porównała źródła etykiet i referencji oraz sprawdziła jednorazowe tworzenie tensorów per trening.
Podgląd planu nie wykonuje selekcji ani treningu. Pełny czas i szczyt pamięci triala v4 są do pomiaru po starcie study.

Korekta próbkowania v5 zastępuje pojedyncze minuty całymi sekwencjami. Sprawdzenie na masce prawidłowych
minut i rzeczywistych granicach trzech foldów potwierdziło pełne budżety, ciągłość sekwencji i zachowanie
granic dla długości 32, 64 i 128 minut. NumPy, `.venv`, sprzęt jak w §46. Pomiar wywołania
`featgen.mcmp.make_folds` po wczytaniu maski, z budżetami 24 576 i 4096 oraz seedem 37.
Siedem powtórzeń po rozgrzewce dało odpowiednio 12,2 ms [11,3–13,7], 10,4 ms [9,9–10,8] i 10,8 ms
[9,6–11,6]. Poprzedni sampler pojedynczych minut miał 7,4 ms [7,0–7,9]. Pomiar obejmuje przygotowanie
indeksów wszystkich foldów. Użytkownik wybrał sekwencje po 128 minut.

### Zapis wspólnych ścieżek Oracle’a

Scalenie 25 referencji po zamknięciu budżetu v4 trwało 1,56 s na maszynie opisanej w §46.
Referencje `K124_h43` i `K124_h99` mają tę samą ścieżkę. Liczba odrębnych plików Parquet
z transakcjami i kapitałem spadła z 50 do 48, o 9 164 252 bajty danych. Każda para zachowała
metadane i nazwy plików. Sprawdzono sumy kontrolne źródeł wszystkich 25 zestawów etykiet,
odczyt obu par przez zwykły loader i powtórzenie scalenia. Operacja nie liczy ponownie Oracle’a.

## 49. Audyt wykorzystania zasobów aktywnego v4 (2026-11-19)

Odczytano 84 ukończone próby t00–t83. Study pozostało uruchomione; nie zmieniano jego kodu,
planu, budżetu ani parametrów wykonania. Sprzęt: i7-13650HX, 14 rdzeni / 20 wątków,
63,67 GiB RAM widocznego dla Windows, RTX 4060 Laptop 8188 MiB, sterownik 621.24.
Szczegóły i ograniczenia: [raport audytu](../reports/trilevel_v4_resources_20261119.md).

Mediany ostatnich ośmiu prób t76–t83: propozycja → zapis wyniku 629,44 s, selekcja 477,07 s,
wejścia Studenta 30,90 s, kalibracja 66,75 s, refit i predykcja 28,71 s. Mediana udziału
selekcji w czasie pojedynczej próby wynosi 74,41%; mediany etapów nie sumują się do mediany całości.
Czas propozycja → wynik może obejmować przerwy i wznowienia, a pola treningu dotyczą sesji.

Próbkowanie selekcji t84 przez 32,83 s: przyrost czasów CPU procesów study odpowiadał 3,37
zajętego logicznego CPU, czyli 16,84% z 20. RAM całego systemu 11,34–12,12 GiB,
zajętość GPU 5–8%, pamięć całego GPU 756–794 MiB. To fragment selekcji, nie średnia całej próby.
Podczas osobnego odczytu treningu t83 zajętość GPU wynosiła 45–82%, pamięć 2445–2481 MiB.
Jest zapas zasobów, lecz pomiar nie ustala przyspieszenia po zmianie równoległości.

Selekcja ma 12 workerów, ale `Evaluator.inflight = workers // 2` dopuszcza sześć konfiguracji
w toku z powodu ograniczania pamięci Z; partia TPE ma osiem propozycji. Warto zmierzyć osiem
konfiguracji w toku na tej samej partii, a osobno pule 12/16/20 na rzeczywistym v4. Nie zmieniać
partii TPE, budżetów, próbek ani batcha treningu w ramach samego strojenia zasobów.
F0 jest liczone kolejno po trzech foldach, z równoległością Numba wewnątrz; to osobny kandydat
do pomiaru. Historyczne porównanie 8/12/16 workerów w §47 nie wykazało jednoznacznego zysku
dla pełnej próbki trzech partii v3.

Nowy entrypoint `next_study` nie wywołuje istniejącego `high_qos()`. Odczyt Windows API
zwrócił ControlMask=0 i StateMask=0, priorytet Normal oraz dostęp do wszystkich 20 CPU;
plan zasilania był Zrównoważony. Nie ma jawnego wyłączenia EcoQoS, ale nie stwierdzono też
włączonego bitu throttlingu. Nie przypisujemy temu zmierzonego spowolnienia.

Odtworzenie odczytu czasów bez uruchamiania study:

```powershell
.venv/Scripts/python.exe benchmarks/profile_trilevel_v4.py --csv reports/trilevel_v4_trial_profile_20261119.csv
```

Walidacja raportu: 84 unikalne ukończone próby, dodatnie czasy selekcji, zgodne ilorazy
udziału i siedem próbek z etapu features. To audyt i narzędzie odczytu artefaktów;
nie wdrożono akceleracji ani nie wykonano benchmarku przed/po.

## 50. Pauza v4 i porównanie zasobów bez zmiany wyników (2026-11-19)

Na polecenie użytkownika zatrzymano study po t85, o 12:32:54 CET. 86 ocen jest COMPLETE,
t86 pozostaje PENDING. Study nie zostało wznowione. Kopia stanu, bazy i źródeł:
`data/.trilevel-resource-benchmark-20261119`. Batch i microbatch treningu bez zmian.
Szczegóły, dane środowiska, komendy i ograniczenia:
[raport pomiarów](../reports/trilevel_v4_resource_improvements_20261119.md).

Porównano 12/16/20 workerów i limit sześciu/ośmiu konfiguracji w toku, bez zmiany
partii TPE. Na sześciu zapisanych partiach t83 (48 konfiguracji × trzy foldy), po
rozgrzewce i pięciu rotowanych powtórzeniach, mediana spadła z 25,927 do 19,878 s
dla 12 workerów i limitu ośmiu. 16/20 workerów dało odpowiednio 19,734/19,831 s;
zakresy się nakładają. Wyniki każdego foldu i score'y dokładnie odtwarzają archiwum.

Pełne odtworzenie 2048 ocen w 18 study t83: limit sześciu 396,023 s, ośmiu 357,069 s
(−9,84%). Po jednej parze długich odtworzeń. Szczyt RSS harnessu 5,725/5,423 GiB,
próbkowany co 25 ms. F0 i BASE+ przygotowano przed porównaniem; pomiar obejmuje
generowanie kandydatów, scoring i TPE, bez I/O checkpointów i treningu. Nie jest
to pomiar przyspieszenia całego triala. Każda propozycja, informacja przekazana do
TPE, strata, score i decyzja zgodziły się dokładnie. Wszystkie 16 przyjętych bloków
(192 kolumny) osobno porównano bitowo z archiwum przy współbieżności sześciu i ośmiu.

Przygotowanie Stage g2_MA z F0, trzy foldy, 216 kolumn: mediana z pięciu powtórzeń
6,121 s na czterech wątkach i 5,457 s na dwunastu. Tablice F0 i kody BASE+ bitowo
zgodne. Osiem wątków nie przyspieszyło tego etapu. Jawne wyłączenie Windows EcoQoS
dało 20,250 s wobec 21,035 s automatycznej polityki na trzech partiach; zakresy się
nakładają. Nie wykazano dużego zysku ani aktywnego throttlingu produkcyjnego study.

Zmian wykonania nie wdrożono do selektora ani F0. Jedyna zmiana w istniejącym `src`
to czytelne wyświetlanie zatrzymanego okna TPE w `next_status.py`. Plan, ledger,
konfiguracje i wybór Studenta zachowują bajty kopii po pauzie, baza zachowuje
wszystkie tabele. Propozycja t86 odtworzona dokładnie z 86 obserwacji.
Nowy harness: `benchmarks/benchmark_trilevel_v4_resources.py`. Wyjątków pandas nie dodano.
Testy kontraktu v4, v5 i polityki wydajności: 30 passed, 3 skipped (Torch/artefakty),
11,56 s, z prywatnym `--basetemp` po odmowie dostępu do domyślnego katalogu tmp.
Nie wykonano nowych treningów GPU.

## 51. Dokładna granica czasowa kontynuacji v4 (2026-11-19)

Sterownik czasowy obsługuje alternatywnie `--hours` lub `--until` z datą ISO-8601
i jawną strefą; launcher przekazuje `-Until`. Pozwala to ustawić dokładne 08:00 CET
20 listopada, bez przeliczania daty na przybliżony budżet godzin przed startem procesu.
Ostatnia dopuszczona próba kończy się, a po granicy nie przyznaje się kolejnych ocen.
Nie zmieniano kodu obliczeń ani zamrożonego planu. Nie ma twierdzenia o przyspieszeniu.
Testy kontraktu v4: 18 passed, 2 skipped (Torch), 5,88 s. Pokrywają względną i absolutną
granicę, normalizację strefy, zakończenie próby dokładnie na granicy lub po niej oraz
odmowę daty bez strefy i daty z przeszłości, zanim sterownik odczyta study.

## RL Hyperliquid — silnik `hlsim` (2026-11-23, gałąź `rl/hyperliquid-env`)

Szczegóły, tabele i komendy: [rl_hyperliquid_env.md](rl_hyperliquid_env.md) §7–§8.

- Backend: Rust (Rayon, PyO3 0.27, toolchain 1.100 `x86_64-pc-windows-gnu`) dla symulacji; Polars do przygotowania
  danych; PyTorch 2.14.1+cu130 / TorchRL 0.15 na GPU (RTX 4060) dla modelu. Symulator na CPU, model na GPU.
- Samo środowisko: 78,5 tys. decyzji/s na 1 wątku → 632 tys. (14 wątków, 8,05×) / 668 tys. (20 wątków, 8,51×)
  przy 4 096 epizodach; batch 1 skaluje ujemnie (narzut puli), więc zrównoleglenie opłaca się od ~64 epizodów.
- Znalezisko wydajnościowe: `Arc::clone` współdzielonego rynku w pętli transakcji = rywalizacja o licznik atomowy;
  po zamianie na pożyczkę wyniki bitowo identyczne (przejścia + ślady), skalowanie z ~0,75× do 8×.
- Pełna iteracja PPO (batch 1 024 × 60): ~100 tys. kroków/s (14 wątków) wobec ~47 tys. (1 wątek); RSS 1,7 GB,
  VRAM ≤ 0,8 GB. Symulator ~20% iteracji → C++/CUDA nieuzasadnione na tym etapie.
## Meta-study v5: selekcja cech — wątki i równoległe próby (2026-12-08)

- Obciążenie: jedna selekcja v5 próby t00 (1 przejście × 1024 konfiguracje, 3 foldy CV), i7-13650HX 14 rdzeni / 20 wątków,
  64 GB, env launchera (Numba 4, OMP 4, Polars 2), skrypt i wyniki `reports/meta5_selector_bench_20261208/`.
- 1 proces × 12 wątków: 282 s, średnio 3,4 rdzenia (partie TPE po 8 + kod pod GIL). 20 wątków: 266 s (−6%).
- 3 selekcje naraz: 389 s (27,8 selekcji/h); 5 naraz: 511 s (35,2/h, ~15 wątków zajętych, RSS ≤ 5 GB każda) wobec 12,8/h.
- Decyzje i score'y wszystkich kroków identyczne we wszystkich wariantach (t00: w12 = w20 = p3 = p5; t02, t03: p3 = p5).
- Wdrożone: `TRILEVEL_META5_PARALLEL_TRIALS=5`, `TRILEVEL_META5_SELECTOR_THREADS=12` (launcher; poza planem). Równolegle
  liczą się tylko ścieżki Oracle'a / etykiety / selekcje prób startowych (`--prepare`); Student i wynik sekwencyjnie,
  TPE bez zmian (jedna propozycja po każdym wyniku).
- Dokładna ścieżka Oracle'a (t29, K 4824, h_min 75, siatka meta5): 4 wątki 547 s (przód 283 s, odtworzenie 263 s),
  14 wątków 307 s (141 + 165 s), pliki transakcji i kapitału bitowo identyczne (także z plikiem study). Wdrożone jako
  osobny proces z własną pulą Numby (`TRILEVEL_META5_SOLVER_THREADS=14`, `meta5 --solve`), bo podniesienie
  `NUMBA_NUM_THREADS` całego koordynatora zmieniłoby pulę równoległych jąder selekcji. Poprawka planu:
  `data/results/trilevel/trilevel_meta_v5/plan_amendments.json`. Wyniki: `reports/meta5_solver_threads_20261208/`.

## Sieci zespołowe `nets2`: kilka ziaren w jednym przebiegu (2026-12-12, gałąź `rl/net-search-v2`)

Sprzęt: RTX 4060 Laptop, torch 2.14.1+cu130, Python 3.14.5, triton-windows 3.9.0.post30 (dla `torch.compile`).
Komenda: `python -m trilevel_v1.nets2.bench [--compile]`. Dane syntetyczne o rozmiarze etapu 2: macierz 200 000 × 211
na GPU, okno 32, partia 512 na ziarno, d = 128, dwa bloki (mikser + SwiGLU × 2, RMSNorm), bf16 autocast.
Krok = zebranie okien, forward, CE osobno na ziarno, backward, `EnsAdamW` (jeden bufor, przycinanie na ziarno).
Pomiar z synchronizacją CUDA po rozgrzaniu; mediana z 3 × 40 kroków. Wyniki: `reports/nets2_bench_v{1,2,3}*.json`.

ms na krok jednego ziarna (E = 8, w nawiasie E = 1):

| Mikser | eager, wersja 1 | eager, wersja 2 | compile |
| --- | --- | --- | --- |
| attn (RoPE, SDPA) | 15,0 (18,2) | 11,1 (8,0) | 5,7 (5,1) |
| Mamba-2 SSD | 33,5 (33,5) | 26,6 (19,5) | 13,5 (11,1) |
| LRU | 14,9 (21,6) | 11,0 (10,6) | 6,0 (5,9) |
| mLSTM | 39,1 (43,8) | 34,2 (25,2) | 16,6 (16,4) |
| sLSTM | 56,1 (89,9) | 51,7 (72,9) | 9,7 (11,7) |
| GRU | 41,0 (56,1) | 11,3 (7,2), cuDNN | 9,4 (11,4) |
| conv | 11,9 (14,4) | 8,1 (5,7) | 4,2 (3,8) |
| TSMixer | 11,3 (14,5) | 7,5 (5,7) | 3,6 (3,3) |

Odniesienie: GRU etapu 2 (`netsearch_nets`, cuDNN, fused AdamW, bez FFN) 3,5 ms na krok.
Wersja 2: AdamW na jednym płaskim buforze (stała liczba jąder zamiast kilkuset), GRU przez cuDNN, `F.rms_norm`.
W eager koszt jednego ziarna rośnie z E (aktywacje E = 1 mieszczą się w 32 MB L2, dla E = 8 już nie); po kompilacji
(fuzja operacji elementowych) koszt na ziarno jest prawie stały, a E = 8 mieści się w 1,2–3,7 GB VRAM. GRU z cuDNN
łamie graf `torch.compile`, więc przy E = 1 eager jest szybszy. Zgodność compile z eager: `python -m
trilevel_v1.nets2.check_compile` (tolerancja z góry 1e-4 + 1e-3·max|eager|, float32, TF32 wyłączone).
Pamięć podręczna kompilacji: `TORCHINDUCTOR_CACHE_DIR` i `TRITON_CACHE_DIR` na D: (`tmp\` kopii roboczej), nie na C:.

### PPO nets2 na kilku ziarnach naraz i replay wsadowy (2026-12-12)

Sprzęt: i7-13650HX (20 wątków), RTX 4060 Laptop 8 GB, torch + triton-windows 3.9, kompilacja `dynamic=False`. Dane: fold 1
etapu 3 (`rl.ppo_n155`: wejścia netsearch5, fragmenty treningowe, env), PPO z `configs/rl_ppo_n155_pilot_v1.json`
(B 1024, H 60, 4 epoki, minibatch 4096). Komenda: `python -m trilevel_v1.nets2.ppo_bench [--small] --ens 1 4 8`.
Decyzje / s na ziarno × liczba ziaren, mediana rozgrzanych rolloutów (pierwszy z kompilacją osobno, 20–80 s):

| Sieć | stary trening, 1 ziarno | E=1 | E=4 | E=8 |
| --- | --- | --- | --- | --- |
| mała (kształt n155: W4, d40, 3 bloki attn) | 17 395 (n155) | 22 170 | 36 392 | 37 025 |
| duża (W32, d128, attn + Mamba-2) | — | 5 608 | 5 177 | 4 087 |

Mała sieć: zysk z wielu ziaren ~2× (ogranicza CPU symulatora). Duża: GPU nasycone już przy jednym ziarnie, wiele ziaren
nie przyspiesza. Pułapki znalezione po drodze (naprawione): rozlewanie VRAM do pamięci współdzielonej (limit z wolnej
pamięci), kernele Triton dla dynamicznych kształtów (misaligned address), cichy powrót do trybu eager po 8 rekompilacjach
jednej funkcji (`recompile_limit` 64 w `nets2/__init__.py`). Kroki silnika ziaren równolegle w wątkach — wynik bitowo
identyczny z krokami po kolei (sprawdzone, 2 rollouty z aktualizacją).

Replay (`nets2.ppo.replay`): wszystkie ziarna × punkty kontrolne w jednym silniku, jeden forward i krok na minutę. Zapisy
bitowo równe pętli referencyjnej (`replay_reference`, struktura `rl.ppo_eval.replay`); 18 polityk × 2 doby: 9,4 s
(0,18 ms na politykę-minutę wobec 1,5 ms w pętli referencyjnej i ~4,6 ms w `ppo_eval` pilota n155).

Uzupełnienie (2026-12-12, później): przy 8 ziarnach procesor był zajęty średnio tylko w 58%. Profil zbierania danych
pokazał, że ponad połowę czasu zajmowało wczytywanie rynków (`make_market`: rozpakowanie ~105 MB `market.npz`
na fragment, ~1 s, 0,74 GB RAM). Rynki ładują się teraz w puli wątków (zlib zwalnia GIL), a silniki następnej rundy
przygotowuje się w tle w trakcie bieżącej (`MarketStore`, `MemberEnv.prepare`). Zbieranie 8 × 1024 × 60 decyzji
(mała sieć): 10,3 → 6,8 s (47,7 tys. → 72,7 tys. decyzji / s), wynik bitowo identyczny (2 rollouty z aktualizacją,
1 wątek kroków = 4 wątki). Śr. obciążenie CPU 43%, więc nadal nie jest to sufit procesora; zostaje sekwencyjna część
w Pythonie (nagrody, statystyki, składanie obserwacji).

### hlsim: leniwy arkusz zleceń w `process_until` (2026-12-13)

Pomiar silnika (8 ziaren × 1024 konta, akcje FLAT, bez pracy w tle, mediana 40 kroków; `tmp/engine_scaling.py`):
krok skalował się słabo z wątkami (1 wątek 95 ms, 20 wątków 14,1 ms). Każde konto co minutę wczytywało ~110 migawek
L2 (20 poziomów × 4 kolumny int64) i ~170 transakcji, czyli ~80 kB na konto na krok (~650 MB na krok); ograniczała
przepustowość pamięci. Zleceń oczekujących nie ma w ogóle (zestaw taker), ~60% kont ma wpis w rejestrze wyczerpania.

Zmiana: gdy konto nie ma zleceń oczekujących, śladu ani flagi likwidacji, migawka w `process_until` aktualizuje tylko
rejestr wyczerpania (ta sama reguła, wymaga jedynie pokazanych poziomów strony z wpisem) i jest zapamiętywana; arkusz
odtwarza się z ostatniej migawki, rejestru z tej chwili i efektów transakcji od niej, przed zdarzeniem ctx / funding i
na końcu wywołania. Wynik: 1 wątek 95 → 39 ms, 20 wątków 14,1 → 7,2 ms na krok. Zgodność: stara i nowa wersja,
8 ziaren × 8 rund z aktualizacjami, 4003 wyjścia kroków / resetów / startów rund identyczne co do bitu (sha256 każdego
pola), te same metryki i wagi; testy Rusta 59/59. W pełnej rundzie PPO zysk mniejszy (~5–10%), bo równolegle w tle
pracują wczytywanie rynków (zlib, ~1 s CPU na fragment, ~5 fragmentów na rundę) i resety kont.

Znalezisko w danych: fragmenty `s3_202511170200_202511240200` (migawki L2 tylko przez 11 h z 168 h),
`s3_202607060200_202607130200` (dziura 24 h) i `s3_202607130200_202607180000` (1 migawka) — reset konta odtwarza tam
arkusz z migawki sprzed wielu godzin / dni przez do 1,6 mln transakcji (13–30 ms na konto).

### hlsim: tryb wykonania `curve` bez arkusza zleceń (2026-12-13)

Decyzja użytkownika 2026-12-12: arkusz l2Book służy tylko do dopasowania modelu fillowania. Etykiety
`trilevel_v1.rl.fillcurve labels` (755 402 minuty developmentu z prawdziwą migawką ≤ 10 s po marku, statyczne przejście
20 poziomów dla 11 wielkości 10 USDC … 1 mln USDC, koszt w bps względem ostatniej transakcji). `exec_model = "curve"`:
zlecenie takera wypełnia się w całości po cenie ostatniej transakcji × (1 + strona · c / 1e4), c = koszt losowej
prawdziwej minuty (100 000 minut sprzed 2026-08-01, losowanie deterministyczne z seeda konta) przy wielkości zlecenia
(interpolacja w log10 wielkości), nigdy poza limitem IOC. Silnik nie odtwarza migawek; gdy konto nie ma zleceń
oczekujących, śladu ani flagi likwidacji i polityka widzi tylko konto, transakcje do następnego zdarzenia mark /
funding są przeskakiwane naraz (zgodność bit w bit z wariantem bez przeskoku: 8 ziaren × 8 rund PPO). Rynek ładuje się
bez tablic poziomów (`make_market(book=False)`, wynik identyczny co do bitu z pełnym rynkiem).

Pomiar (8 ziaren × 1024 konta, akcje FLAT, `tmp/engine_scaling.py`): 1 wątek 95 → 11 ms na krok, 20 wątków
14,1 → 3,4 ms. Runda PPO (8 ziaren, mała sieć, 60 kroków, `tmp/loads.py`): 5,2 → 2,9 s; rozpakowanie rynków
19 → 7 CPU-s na rundę. Stary model `cal` bez zmian (4003 wyjścia identyczne co do bitu).

Porównanie ze starym modelem na tych samych losowych zleceniach (11 fragmentów × 2048 kont × 59 min, dźwignia 5×):
cena wykonania różni się o −0,02 bps obrotu; `cal` wypełniał 93,8% żądanej wartości zleceń (resztę ucinał brak
głębokości w danych), `curve` 100%, stąd 7% większy obrót i opłaty.

## Meta-study v6: szybszy selektor rund i profil Wyroczni (2026-12-14)

Sprzęt: i7-13650HX (20 wątków), RTX 4060 Laptop. Przebiegi z wyłączonym EcoQoS (`high_qos`), plik opłat tymczasowo
w CRLF (procedura meta v5, po każdym przebiegu przywrócony LF, bajty identyczne), Wyrocznia i etykiety zablokowane
strażnikiem. Wyniki robocze: `data/scratch/meta6_perf/` (poza gitem). Szczegóły i tabele:
`reports/meta6_timing.md`, sekcja 7.

**Selektor rund `featgen/rounds6.py`** (moduły v5 `select5`, `metric5`, `gbdt5` bez zmian):
1. konfiguracje puli generowane raz; zapamiętane kody uint8 wierszy treningowych i bloków walidacyjnych 3 foldów
   (to jedyne, co czyta `Stage.evaluate_fold`; foldy należą do nauczyciela, liczba koszy do stałych ustawień
   korekty), w każdej rundzie tylko F0 nowego BASE+ i dopasowania korekty;
2. faza 1: 9 badań generatorów naraz (płytka kopia Stage z własnym zestawem przesunięć, wspólna pula wątków).

Zgodność: 6/6 zapisanych przebiegów (t72/t73/t50 × ziarna 37/38, próg 0,0002) identycznych co do bitu w każdym
badaniu fazy 1, każdej rundzie i liście przyjętych konfiguracji; testy `tests/test_rounds6.py`. Czas: mediana
około 505 → 164 s na dobór (3,1×); t72 s37 zmierzony ponownie w tych samych warunkach: 449 → 169 s. 18 zamiast 12
wątków: −7% na jednym przebiegu (bez zmiany domyślnej).

**Profil Wyroczni** (`oracle_budget.solve_family`, pełny rynek 847 512 wierszy, h_min 4, K 2000, tylko katalog
roboczy): 4/8/14/20 wątków = 304/188/149/129 s, ten sam wynik. Koszt: jedno pełne przejście siatki na warstwę
(1,67 mln zapytań Li Chao), potem drugie pełne przeliczenie przy odtwarzaniu ścieżki (~1,3× przejścia w przód).
Skalowanie ograniczone przepustowością pamięci (5× wątków → 2,4×). 20 zamiast 14 wątków: −13%. Port na Rusta
niewiele da (Numba = LLVM, ograniczenie pamięcią). Relaksacja Lagrange'a budżetu mogłaby dać 50–100×, ale zmienia
metodę (zaokrąglenie lota, inny wybór wśród równych optimów → inne etykiety): decyzja użytkownika.

### Sterownik meta-study v6 (2026-12-14)

`trilevel_v1.extopt.meta6`: koordynator uruchamia osobne procesy (ścieżka Wyroczni + etykiety: 1 naraz, 20 wątków;
przebiegi ziaren: 3 naraz, 6 wątków selektora + 6 wątków Numba). Student trenowany raz na fold (v5 trenował go dwa razy:
CE, potem ponownie do PnL); walidacja odtwarzana tylko dla wybranej pary. Pomiar na 2 próbach z gotowymi ścieżkami:
około 8 min na próbę (2 ziarna). Zgodność: odtworzenie zapisanego przebiegu t70 s38 bit w bit (historia ES, PnL i
transakcje wszystkich par, SQN). Szczegóły: `reports/meta6_timing.md` §7.4.

## GPU trees for the stage-1 selector (prototype, 2026-12-14, not used by any study)

Measured share of a meta6 TPE trial (`reports/meta6_run_timing.csv`, 38 trials, median wall 607 s): rounds selection
71 % (phase 1 30 %, rounds 28 %, pool codes and overhead 12 %), Student 10 %, replay 6 %, Oracle 6 %. Tree fitting
(rounds F0 + correction fits, phase-1 correction fits) is about 200-230 s per trial; the GPU is idle during it.
User decision 2026-12-14: tree fits may move to the GPU in float32 with results that are not bit-identical.

- `featgen/gbdt_gpu.py`: batched boosting in PyTorch (same loss, Newton step with cap, split order and strict rule,
  min_rows, leaves as gbdt5); one scatter pass per level for all nodes, padded rows with weight 0.
- `featgen/stage_gpu.py`: `GpuStage`, the metric5.Stage counterpart (F0 and control of all folds batched, candidates
  batched per fold, scores through `metric5.combine`).
- `tests/test_stage_gpu.py` (torch CPU backend): same splits as `gbdt5.full_fit` in float64 and float32 on synthetic
  data; scores vs `metric5.Stage` within 6e-7 (float64 and float32; the selector threshold is 2e-4). Residual
  float64 difference: gbdt5 builds right-sibling histograms by subtraction, which can break exact ties of the missing
  side in nodes without missing rows.
- Not measured on a GPU yet (no GPU in the cloud container): speed, VRAM and agreement on stored rounds runs are to be
  checked on the laptop after the meta6 study ends, before any use.

## Wyrocznia z relaksacją Lagrange'a (prototyp, 2026-12-14, nieużywana przez żadne study)

`src/trilevel_v1/oracle_lagrange.py`: zamiast twardego limitu K otwarć kara `lam` za każde otwarcie
(maksymalizacja `E * exp(-lam * n)`), jedno przejście O(N log N) na wartość `lam`, wyszukiwanie `lam` dające
największą osiągalną liczbę otwarć <= K (opcjonalnie kilka `lam` naraz w wątkach). Przy `lam = 0` przejście jest
bit w bit solverem bez limitu. Bez zaokrąglenia lotu relaksacja jest dokładna; z zaokrągleniem `certificate()`
podaje górne ograniczenie optimum dla tej samej liczby otwarć. Liczby otwarć spoza wypukłej obwiedni V(K) są
nieosiągalne (luka liczby), wtedy zwracana jest najbliższa liczba poniżej K i najbliższa powyżej.

Kontrola w chmurze (4 rdzenie, dane syntetyczne, przed decyzją o liczeniu tylko na laptopie):
- 54 przypadki (3 rynki po 20 000 minut, mtm_v2 i close_v1, h_min 1/4/15, K = 10/40/80 % liczby bez limitu):
  ścieżka i kapitał końcowy identyczne z `oracle_budget.solve_family` przy zwróconej liczbie otwarć we wszystkich;
  liczba otwarć równa K w 50, w 4 o jedno mniej (luka liczby); certyfikat <= 6.5e-5 względnie.
- 850 000 minut, h_min 4, K 2000: ta sama ścieżka i kapitał co dokładny solver; dokładny 449 s (4 wątki),
  Lagrange 11.4 s sekwencyjnie (20 przejść po ~0.55 s). K 20 000: Lagrange 12.8 s (dokładny nie liczony).

Pomiar na laptopie: `benchmarks/oracle_lagrange_bench.py` (porównanie z zapisanymi dokładnymi referencjami
meta v5/v6 i świeże pary czasów). Testy: `tests/test_oracle_lagrange.py`.

Pomiar na laptopie (i7-13650HX, 14 rdzeni / 20 wątków, 64 GB, Python 3.14, rynek meta v5 847 512 wierszy,
`reports/oracle_lagrange_bench*.json`, 2026-12-14):
- 144 zapisane dokładne referencje: 69 bez wiążącego limitu (identyczne, ~0.4 s); 75 z wiążącym limitem:
  67 z liczbą otwarć = K (65 ścieżek identycznych, 2 różne przy h_min 3: dlog -5.2e-7 i -3.8e-7, 1 i 4 transakcje
  na ~41-52 tys., na początku okresu, gdzie zaokrąglenie lotu przy małym kapitale waży najwięcej), 8 z K-1
  (luka liczby, akceptowana przez użytkownika).
- Czas: 285 s łącznie wobec 27 767 s zapisanych rozwiązań dokładnych; K 40 908 h 4: 7 s wobec 4 298 s;
  świeża para K 2000 h 4: 3.7 s wobec 157.7 s (20 wątków), ta sama ścieżka.
- Wątki wyszukiwania: 8 wątków ~1.16x wobec 1 (przepustowość pamięci), 16 wątków wolniej niż 8.
  Zalecane `threads=1` (pik RAM 0.87 GB) albo kilka niezależnych rozwiązań naraz.
- Błąd przepełnienia przy wielu wątkach poprawiony w 89085d5 (górna granica kary, podpływ zniżki dozwolony).

## Pierwsza runda selekcji na pełnych danych (2026-12-18)

Pomiar na bazie `9ba3565`, Windows, i7-13650HX, RTX 4060 Laptop 8 GiB, Python 3.14.5,
NumPy 2.5.4, Numba 0.68.1, SciPy 1.18.1, CuPy 14.2.0. Odtworzenie z katalogu projektu
w PowerShell po przygotowaniu planu meta8 i zapisanych pul t187:

```powershell
$env:TMP=$env:TEMP=$env:TMPDIR=(New-Item -ItemType Directory -Force .cache/stage1_tmp).FullName
$env:PYTHONPATH="$pwd\src"
$env:NUMBA_CACHE_DIR="$pwd\.cache\numba"
$env:CUDA_CACHE_PATH="$pwd\.cache\cuda"
$env:CUPY_CACHE_DIR="$pwd\.cache\cupy"
$env:TRILEVEL_RL_DATA="$pwd\.worktrees\rl-hyperliquid-env\data\rl"
$env:NUMBA_NUM_THREADS='10'
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
.venv/Scripts/python.exe -u scripts/bench_selector_round.py --config configs/meta8_v1.json --trial t187 --seeds 46 47 48 --shortlist 16 --workers 10
# Osobno dopisać --gpu-root-only dla testu histogramu.
```

Dla każdego ziarna wykorzystano jego 72 zapisane konfiguracje po pierwszej fazie.
Pełna ocena obejmuje wszystkie dopuszczalne wiersze z dotychczasową maską i granicami czasu.
Trening ma kolejno 671 517, 716 145 i 759 337 wierszy, walidacja 44 628, 43 192 i 44 630.
Holdout pozostaje zamknięty. Brak nowego wyszukiwania TPE i treningu Studenta.
Skrypt czyta wynik zwykłej próbki z dysku. W kontroli na ziarnie 46 ponowne obliczenie
dało identyczne wyniki wszystkich kandydatów.

Wariant eksperymentalny ocenia wszystkich na oryginalnych 24 576 wierszach treningowych
na podział i pełnej walidacji. Zachowuje w RAM kolumny bieżących liderów, po czym liczy
dla nich pełną ocenę z nowymi progami wyznaczonymi wyłącznie na pełnym treningu.
Remisy rozstrzyga kolejność w puli. Kontrola liczy niezależnie wszystkie 72 pełne oceny.
W obu wariantach pełny model bazowy i korekta kontrolna dla tych samych etykiet i BASE25
są przygotowywane raz (25,0 s w osobnym pomiarze). Zmieniają się przesunięcia walidacji.
W dalszych rundach po przyjęciu różnych cech nie można zakładać wspólnego modelu.

| Ziarno | Pełne 72 (s) | Lista 16 (s) | Miejsce zwykłego wyboru w pełnym rankingu | Miejsce po liście 16 | Korelacja rang zwykła / pełna walidacja względem pełnej oceny |
|---|---:|---:|---:|---:|---:|
| 46 | 80,68 | 56,45 | 65 | 1 | 0,490 / 0,796 |
| 47 | 53,56 | 38,85 | 1 | 1 | 0,643 / 0,664 |
| 48 | 50,54 | 25,16 | 23 | 3 | 0,264 / 0,584 |

Suma 184,78 → 120,46 s (−34,8%). Czasy obejmują tworzenie cech i ocenę po wczytaniu danych.
W obu sumach uwzględniono ten sam jednorazowy koszt przygotowania 33,74 s, częściowo
równoległy z końcem poprzedniego testu. Bez przygotowania 151,04 → 86,72 s.
Pik pamięci roboczej całego procesu porównawczego 7,23 GB. Po jednym pomiarze na pulę,
lista zawsze pierwsza. Numby użyto z istniejącym cache. Nie mierzono zimnej kompilacji od zera.
Wszystkie 48 powtórzonych ocen było zgodnych dokładnie. Wynik najlepszego kandydata
na ziarnie 48 wynosił 0,021020, po skróceniu listy 0,019461. Najlepsi w pełnej ocenie
zajmowali w rankingu wstępnym miejsca 6, 12 i 20. Wstępny eksperyment z ośmioma
miejscami i ponownym generowaniem cech dał miejsca 1, 2 i 9 w pełnej ocenie.
Rozmiar 16 sprawdzono po obejrzeniu wyników, więc jest to analiza eksploracyjna.
Nie zmieniono konfiguracji study. Nie ma pomiaru czasu wszystkich rund ani wpływu na SQN.

Histogram pierwszego węzła F0, 671 517 × 25, 65 koszyków, FP64. Pierwsze wywołanie
i mediana [min–max] z siedmiu kolejnych w ms, z synchronizacją przez odczyt wyniku:

- Numba CPU 34,58 i 11,77 [10,34–12,12].
- CuPy CUDA z transferami 109,93 i 24,88 [23,14–27,61].
- CUDA z wejściami już na GPU 19,03 i 17,37 [16,36–20,79].

Pula CuPy 43,7 MB (bez kontekstu sterownika, brak pomiaru całkowitego szczytu VRAM).
Liczności identyczne, maksymalna różnica sum 5,04 × 10⁻⁷ lub mniej przy limicie 10⁻⁵.
To mikrobenchmark z atomowym dodawaniem, bez oceny późniejszych podziałów.
Wariant GPU pozostaje wyłącznie w skrypcie diagnostycznym.

## Porównanie całych przebiegów t187 (2026-12-18)

Decyzja użytkownika obejmuje dwa przebiegi dla ziarna 46, po 1024 nowe oceny TPE,
wszystkie rundy selekcji i Studenta. Konfiguracja `configs/stage1_coverage_1.json`.
Polecenie w środowisku jak wyżej, bez automatycznego wznawiania:

```powershell
.venv/Scripts/python.exe -u -m trilevel_v1.extopt.stage1_coverage configs/stage1_coverage_1.json
```

Wariant `full` wykorzystuje pełne zbiory treningowe w TPE. Wariant `sample` zachowuje
24 576 wierszy w sekwencjach po 128 minut. Oba warianty mają pełną walidację, a po TPE
pełny trening we wszystkich rundach, bez skracania listy do 16. Nadal obowiązuje wybór
8 konfiguracji z każdej rodziny oraz próg z meta8. Każdy wariant ma oddzielny proces
i model bazowy. Selekcja działa na CPU (9 wątków puli na przebieg, 6 wątków Numba).
Parametry Studenta, kalendarz i zamknięty holdout bez zmian.

Standardowa funkcja wyznaczania ziarna generatora uwzględnia skrót próbki.
Do porównania użyto zweryfikowanych ziaren rodzin z pierwotnego przebiegu t187.
W zapisach wszystkich 9 rodzin potwierdzono identyczne pierwsze partie propozycji
i przesunięcia walidacji względem oryginału. Późniejsze propozycje mogą zależeć od ocen.
Każdy wariant zapisuje własne klucze ocen i liczebności w katalogu
`data/results/trilevel/stage1_coverage_1/<wariant>/s46/selection`. Zbiorczy
`result.json` powstaje w katalogu eksperymentu po zakończeniu obu procesów.
To próba na jednym ziarnie, bez decyzji o zmianie selektora lub budżecie nowego study.

## Sprawdzenie listy kandydatów i przyrostowej aktualizacji F0 (2026-12-18)

Baza `8303f2b`, Windows, i7-13650HX, Python 3.14.5, NumPy 2.5.4, Numba 0.68.1, CPU float64.
Dane pochodzą z `stage1_coverage_1`, t187, ziarno 46. Dwie różne pule po 72 konfiguracje:
`full` po TPE na pełnym treningu, `sample` po TPE na próbce. Pełny przebieg źródłowy dał
SQN −0,129 (78 min 11 s), mieszany −0,164 (67 min 23 s). W obu po TPE użyto pełnych
danych we wszystkich rundach. To osobne wyniki dla jednego ziarna.

### Co mierzy powtórzenie rund

Przed każdą decyzją odtwarzamy wcześniejsze wybory **z zapisanego przebiegu**.
Porównujemy decyzje lokalnie przy identycznym zbiorze dostępnych kandydatów. Po pierwszej
różnicy swobodny przebieg poszedłby inną drogą. Zgodność z pełnym doborem mierzy wierność
przybliżenia. Nie określa SQN, jakości poza próbą ani stabilności względem innych Oracle’i.
Nie uruchamiano nowego TPE, Studenta ani holdoutu. Metody są wyłącznie eksperymentalne.
Wszystkie podziały mają pełną walidację, oryginalną maskę, granice i przesunięcia.

### Wstępny wybór na 24 576 wierszach treningowych

Sprawdzono próbki 46 i 47 przy stałych pozostałych ziarnach. Końcową ocenę dla każdej
krótkiej listy odczytano z zapisanych pełnych ocen w tej samej rundzie. W 31 rundach
było 29 przyjęć i dwa zatrzymania. Każde przyjęcie sprawdzono dwa razy (58 porównań).

| Pula | Próbka | Trafiony zwycięzca przy limicie 16 | Przedwczesne zatrzymania | Czas samej wstępnej selekcji |
| --- | ---: | ---: | ---: | ---: |
| pełna | 46 | 4/14 | 6 | 226 s |
| pełna | 47 | 2/14 | 6 | 217 s |
| mieszana | 46 | 3/15 | 3 | 172 s |
| mieszana | 47 | 6/15 | 2 | 173 s |

Zmiana próbki zmieniła decyzję w 9/15 i 11/16 rund. Obie próbki poprawnie zatrzymywały się
w obu ostatnich rundach. Przy limitach 16, 32, 48, 64 zgodność wyboru wyniosła kolejno
15, 29, 38, 52 na 58. Przy limicie 64 trzeba wykonać około 96% pełnych ocen.
Dodatkowe sprawdzenie wszystkich pozostałych przed zatrzymaniem daje przy limicie 16
32/58 trafień i 18/31 różnic między próbkami, przy 1956/4014 pełnych ocenach.
Sam wstępny wybór trwał 172–226 s, szczyt pamięci roboczej procesu 2,76 GB.
To koszt dodatkowy. Nie mierzono łącznego czasu z ponownym pełnym treningiem krótkiej listy.
Wcześniejszy pomiar pierwszej rundy na innych pulach nie uogólnił się.

### Przyrostowe F0 na pełnym treningu

Pula po pełnym TPE, wszystkie 15 rund. Pierwszą rundę liczono od zera. Jej 72 wyniki
były identyczne z referencją. W kolejnych rundach do logitów z poprzedniej rundy
dodano predykcje korekty wybranej konfiguracji z referencji. Dla każdej części
treningowej odtworzono drzewa korekty tylko dla zwycięzcy i zastosowano je też
na odpowiedniej walidacji. Kontrolę przeliczono na poszerzonym zestawie cech.
Nie dobierano nowej liczby drzew. Test syntetyczny sprawdza zgodność bitową tej
aktualizacji z niezależnym dopasowaniem korekty na połączonych kolumnach. To zmienia
model względem ponownego trenowania całego F0, więc wynik następnej rundy może się różnić.

- Przygotowanie 15 rund 143,66 s (łącznie z pierwszym F0), oceny 764,12 s.
  Razem 907,78 s wobec 3624,16 s w historycznych rundach, w tym 2378,7 s na
  przygotowanie modelu, kontroli i przedziałów w starej wersji według logu.
- Całe odtworzenie od zainicjowania kolumn 1003,98 s, w tym 37,22 s budowania puli,
  oraz regeneracja przyjmowanych kolumn i pozostałe koszty. Szczyt procesu 8,03 GB.
  Bez wczytania etykiet, fazy TPE i Studenta. Historyczne czasy rund pomijają
  generowanie przyjętych kolumn, tak jak suma 907,78 s.
- Ta sama najlepsza konfiguracja w rundach 1, 3 i 4 (3/14 przyjęć).
  W rundach 7–12 propozycje przyrostowe uzyskały ujemne oceny pełnego modelu.
  W rundzie 14 wariant zatrzymałby się, w osobnej próbie na prefiksie rundy 15
  zaakceptowałby cechę mimo zatrzymania referencji. Łącznie 7 wyborów poniżej progu.
- Zawężenie przyrostowych ocen do 16 pozycji wskazanych przez wstępny wybór dało
  odpowiednio 1/14 i 2/14 zgodnych zwycięzców dla próbek 46 i 47.
  Jest to przeliczenie z zapisanych ocen, bez dodatkowego pomiaru czasu.

Przebiegi obciążały CPU równolegle przez część czasu, końcówka przyrostowego
pracowała samodzielnie. Pomiar historyczny też miał zmienne obciążenie. Każdy długi
przebieg wykonano raz z istniejącym cache Numba. Bez osobnego pomiaru zimnego JIT,
bez GPU. Porównanie czasu jest orientacyjne. Nie wprowadzono nowego domyślnego
selektora. Brak danych, że większa zgodność z referencją poprawia wynik Studenta.

### Odtworzenie

Środowisko, ścieżki i ograniczenia BLAS jak przy pomiarze pierwszej rundy powyżej.
Dwa pierwsze polecenia uruchomiono w oddzielnych procesach (drugi około 79 s później).
Raport korzysta z małych lokalnych plików w `.cache/selector_replay/stage1_coverage_1`.
Zmiana limitu listy w raporcie nie wymaga ponownego liczenia drzew.

```powershell
$env:NUMBA_NUM_THREADS='10'
.venv/Scripts/python.exe -u scripts/bench_selector_replay.py --experiment stage1_coverage_1 --workers 10 --modes full sample --method screen --sample-seeds 46 47
$env:NUMBA_NUM_THREADS='6'
.venv/Scripts/python.exe -u scripts/bench_selector_replay.py --experiment stage1_coverage_1 --workers 9 --modes full --method incremental
.venv/Scripts/python.exe scripts/selector_replay_report.py --experiment stage1_coverage_1 --limit 16
```

## Wspólne cechy w etapie 1 (2026-12-18)

Eksperyment na bazie `6185b96`. Sprawdzamy, czy można porównywać Oracle’e szybko i powtarzalnie,
jeśli podczas tego porównania każdy Student dostaje identyczne dane rynkowe. Zmienia się metoda
wyboru cech. To osobny test, ustawienia meta8 i ścieżka treningu w study pozostają bez zmian.
Nie powstały nowe propozycje Oracle’a ani nowe etykiety. Listopad 2026 nadal jest zamknięty.

W 153 próbach meta8 zachowały się wyniki dla ziaren 42 i 43. W 149 przypadkach oba były dopuszczalne.
Mediana bezwzględnej różnicy SQN po kosztach wyniosła 0,438. Korelacja rang Spearmana między
ziarnami wyniosła 0,010 dla SQN i 0,796 dla średniego z trzech miesięcy minimum błędu entropii
krzyżowej na dwóch tygodniach poprzedzających walidację. Tylko 21 z 447 par wybrało ten sam
punkt treningu i ten sam próg transakcji. Drugie ziarno zależało od wyniku pierwszego, a poza
próbką zmieniały się m.in. TPE i trening Studenta. Dane te nie rozdzielają przyczyn rozrzutu.

### Metoda i zakres

- 25 kolumn podstawowych oraz 51 kolumn z generatorów MA, BB, ADX, MACD i Chaikin dla skal
  5, 15, 60, 240 i 1440 minut dają 76 kolumn. Dodanie profili RP i VP daje 132 kolumny.
  To stałe przepisy do porównania. Bez losowania wierszy i bez TPE generatorów cech.
- Każdy z dwóch procesów oblicza macierz raz i zachowuje ją w pamięci. Dziewięć wątków
  niezależnie wypełnia bloki kolumn. Każdy z trzech okresów ma własne skalowanie dopasowane
  wyłącznie na wierszach treningowych. Ponowne użycie wymaga tych samych wierszy i tego samego
  prefiksu macierzy. Podmiana funkcji skalowania działa tylko na czas treningu w procesie testu.
- Student, reguła wcześniejszego zatrzymania, szukanie progu, symulator i kalendarz pochodzą
  z meta8. Każdy trening kończy się przed dwoma tygodniami wyboru punktu treningu i progu.
  Wynik to SQN ze wszystkich transakcji z walidacji w sierpniu, wrześniu i październiku 2026.
  Zmiana liczby wejść zmienia też wymiary części wag sieci.
- Dodatkowy wariant uśrednia przed przeliczeniem na prawdopodobieństwa prognozy ze wszystkich
  zapisanych punktów danego treningu. Wybiera tylko próg na tych samych dwóch tygodniach.
  Nie łączy prognoz różnych ziaren. Obie metody mogą niezależnie zakończyć ocenę po nieudanym
  miesiącu. Koszt dodatkowej symulacji jest wydzielony.
- Pierwsza grupa to sześć pierwszych losowych propozycji z oboma wynikami w archiwum,
  w kolejności propozycji. W drugiej grupie są pierwsze sześć propozycji, które miały też
  wyniki na ziarnach 44 i 45. Porównujemy tylko te dwa późniejsze ziarna. Druga grupa
  sprawdza przeniesienie wyniku na inne parametry Oracle’a i ziarna w tych samych miesiącach.
  Nie jest to test na nowym okresie.

### Pomocnicza próba predykcji etykiet

Dla wszystkich 25 losowych propozycji z meta8 (t09–t33), w tym odrzuconych po pierwszym ziarnie,
rozwiązano regresję liniową ze wspólną macierzą Grama i osobnymi współczynnikami dla każdego
Oracle’a. Każdy model korzysta z bieżącego wiersza cech i wyrazu wolnego. Mierzymy średnią sumę
kwadratów różnic trzech wyjść i miękkich etykiet na 132 479 minutach z dostępną etykietą.
Wyjścia regresji nie są ograniczone do rozkładów prawdopodobieństwa.

| Kolumny | Mniejszy błąd niż dla 25 kolumn | Mediana względnego spadku błędu |
|---|---:|---:|
| 81, podstawowe i profile | 20/25 | 2,63% |
| 76, podstawowe i wskaźniki | 21/25 | 9,80% |
| 132, wszystkie powyższe | 20/25 | 8,62% |

Wariant 76 wyprzedził 132 w 19 z 25 przypadków łącznie, ale tylko w 7 z 25 w październiku.
Ta obserwacja skłoniła do testu 76 kolumn ze Studentem. Błąd liniowej rekonstrukcji etykiet
nie mierzy wyniku transakcji. Pomiar CPU trwał 22,52 s, szczyt pamięci procesu 5,19 GB.

### Ocena Studenta po kosztach

48 nowych ocen na poziomie ziarna, 24 archiwalne. Każda grupa ma sześć innych Oracle’ów.
Ocena w tabeli jest średnią sześciu wyników według reguły meta8 dla pary ziaren. Jeśli oba
są dopuszczalne, liczy się ich średni SQN, w przeciwnym razie do zestawienia trafia −1.
Niedopuszczalność jest osobnym ograniczeniem przy wyborze lidera. Kolumna „Oba dodatnie”
wymaga dodatniego SQN na każdym ziarnie. W ostatniej kolumnie jest korelacja rang SQN
między ziarnami tylko wśród kompletnych par danego wariantu.

| Grupa | Metoda | Ocena | Kompletne pary | Oba dodatnie | Korelacja rang |
|---|---|---:|---:|---:|---:|
| 42 i 43 | meta8 | −0,554 | 6 | 0 | 0,60 |
| 42 i 43 | 132 | −0,318 | 5 | 3 | 0,70 |
| 42 i 43 | 76 | −0,164 | 6 | 1 | 0,54 |
| 42 i 43 | 76, średnia prognoz | +0,012 | 6 | 4 | −0,03 |
| 44 i 45 | meta8 | +0,093 | 5 | 1 | −0,10 |
| 44 i 45 | 132 | −0,242 | 4 | 2 | 0,40 |
| 44 i 45 | 132, średnia prognoz | −0,564 | 5 | 1 | 0,50 |
| 44 i 45 | 76 | −0,477 | 5 | 3 | 0,70 |
| 44 i 45 | 76, średnia prognoz | −0,062 | 5 | 3 | 0,40 |

Porównanie rozrzutu na **tych samych** Oracle’ach, z pełną parą po obu stronach.
Każdy wpis pokazuje medianę bezwzględnej różnicy SQN między ziarnami w starej i nowej metodzie.

| Metoda | Pierwsza grupa | Druga grupa |
|---|---:|---:|
| 132 | 0,716 → 0,198 (5) | 0,308 → 0,169 (3) |
| 76 | 1,000 → 0,550 (6) | 0,350 → 0,572 (4) |
| 76, średnia prognoz | 1,000 → 0,550 (6) | 0,350 → 0,239 (4) |

Najlepszą łączną ocenę spośród wariantów testowanych w obu grupach dało 76 kolumn
z uśrednianiem, −0,025 wobec −0,231 w meta8. Każda metoda miała po jednej niepełnej parze,
dla różnych Oracle’ów. Z dziesięciu wspólnych par osiem poprawiło średni SQN, siedem zmniejszyło
rozrzut. Mediana rozrzutu na tych dziesięciu spadła z 0,554 do 0,460. Zysk pochodzi głównie
z pierwszej grupy, w której stara metoda miała szczególnie słabe wyniki na drugim ziarnie.
W drugiej grupie na czterech wspólnych parach średni SQN spadł z +0,322 do +0,027.

W pierwszej grupie obie metody wskazały t11. W drugiej uśrednienie na 76 kolumnach wskazało
t35 (+0,648 i +0,384), który w starej metodzie nie uzyskał pełnej pary. Zwycięzca starej metody
t02 (+0,779 i +0,470) był w tym wariancie czwarty (−0,388 i +0,334). Nie wiadomo, który
wybór utrzymałby się w kolejnych próbach. Małe grupy i dobór warunkowany wcześniejszymi
wynikami nie uzasadniają odrzucania kandydatów na podstawie takiego testu. Uśrednianie
przy 76 kolumnach warto sprawdzić jako osobną metodę oceny. Nie zmieniono selektora w study.

### Koszt obliczeń

Czasy dotyczą oceny pojedynczego ziarna na gotowych etykietach. Mediana i zakres w sekundach.
Suma to suma czasów 12 przebiegów z doliczeniem budowy macierzy w obu procesach, bez dodatkowego
sprawdzenia uśredniania. Suma różni się od czasu zegarowego przy równoległej pracy.

| Grupa | Metoda | Mediana | Zakres | Suma | Szczyt RAM / rezerwacja PyTorch na GPU na proces |
|---|---|---:|---:|---:|---:|
| 42 i 43 | meta8 | 549,8 | 322–919 | 6702 | brak pomiaru |
| 42 i 43 | 132 | 112,1 | 86–172 | 1432 | 8,67 / 1,93 GB |
| 42 i 43 | 76 | 111,6 | 67–170 | 1322 | 6,45 / 1,70 GB |
| 44 i 45 | meta8 | 453,3 | 394–637 | 5918 | brak pomiaru |
| 44 i 45 | 132 | 99,3 | 48–187 | 1265 | 8,89 / 1,93 GB |
| 44 i 45 | 76 | 124,4 | 26–166 | 1411 | 6,64 / 1,70 GB |

W meta8 mediana samej selekcji wyniosła 379 i 312 s. Wspólne cechy wymagały 0,96–0,98 s
dla 76 kolumn oraz 3,09–4,30 s dla 132 na proces na całą grupę. Dodatkowa ocena uśredniania
z tych samych treningów kosztowała w sumie 481 i 535 s dla 76 kolumn oraz 509 s dla 132
w drugiej grupie. Łącznie oba sposoby oceny przy 76 kolumnach zajęły 3749 s wobec 12 619 s
w archiwum, około 3,4 razy krócej. Nie zmierzono osobno czasu wyłącznie wariantu uśrednionego.
Czas zegarowy od startu koordynatora do końca grupy wyniósł w przybliżeniu 12 i 16 minut
w pierwszej grupie oraz 15 i 17 minut w drugiej, w kolejności 132 i 76 kolumn.

W obu grupach porównano po jednym wykonaniu danej konfiguracji z archiwum, przy różnym obciążeniu
maszyny i zmiennej liczbie kroków treningu. Niektóre oceny kończą się wcześniej po nieudanym
miesiącu. Nowy pomiar pomija inicjalizację rynku i wczytanie gotowych etykiet, które stary
wlicza w czas ziarna. Użyto istniejących cache Numba bez osobnego pomiaru zimnego JIT.
Czas GPU obejmuje synchronizację i przeniesienie prognoz na CPU. Podano szczyt pamięci
zarezerwowanej przez PyTorch, bez pozostałych alokacji sterownika. Próba liniowa częściowo
pokrywała się z pierwszym pomiarem. Współczynniki przyspieszenia są orientacyjne.
Testy sprawdzają m.in. zgodność bitową z obliczeniami szeregowymi, niezmienność prefiksu
i zgodność skalowania. Dla pierwszego pomiaru 132 kolumn po wydzieleniu klasy FoldCache
ponownie sprawdzono zgodność skrótów wszystkich trzech zestawów parametrów skalowania.

### Odtworzenie pomiarów

Windows, i7-13650HX, RTX 4060 Laptop 8 GiB. Koordynator i regresja liniowa używają Pythona 3.14.5,
NumPy 2.5.4, Numba 0.68.1 i SciPy 1.18.1. Dwa procesy Studenta używają środowiska wskazanego przez
meta8, Pythona 3.14.5, PyTorch 2.14.1+cu130, NumPy 2.5.5, Polars 2.1.0, Numba 0.68.1.
Student korzysta z CUDA, generatory i symulator z CPU. Na każdy proces Studenta przypada
6 wątków symulacji, limity 6 dla Numba, Polars i OpenMP oraz 1 dla OpenBLAS.
Dane wejściowe to zapisany plan, wyniki, etykiety i fragmenty symulatora meta8.
Każdy test Studentów wymaga nowego katalogu wyników. Do powtórki na tej samej maszynie należy
w kopii konfiguracji podać inną wartość pola `name`. Same raporty można przeliczyć ponownie.

~~~powershell
$env:TMP=$env:TEMP=$env:TMPDIR=(New-Item -ItemType Directory -Force .cache/stage1_tmp).FullName
$env:PYTHONPATH="$pwd\src"
$env:PYTHONUTF8='1'
$env:NUMBA_CACHE_DIR="$pwd\.cache\numba"
$env:CUDA_CACHE_PATH="$pwd\.cache\cuda"
$env:TORCHINDUCTOR_CACHE_DIR="$pwd\.cache\torchinductor"
$env:TRITON_CACHE_DIR="$pwd\.cache\triton"
$env:TRILEVEL_RL_DATA="$pwd\.worktrees\rl-hyperliquid-env\data\rl"
$env:NUMBA_NUM_THREADS='6'
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
$env:TRILEVEL_META_LADDER_CONFIG='configs/meta8_v1.json'
.venv/Scripts/python.exe -u -m trilevel_v1.extopt.shared_bench configs/stage1_shared_bench.json
$env:POLARS_MAX_THREADS='3'
.venv/Scripts/python.exe -u scripts/bench_shared_signal.py configs/stage1_shared_bench.json --workers 3
.venv/Scripts/python.exe -u -m trilevel_v1.extopt.shared_bench configs/stage1_compact_bench.json
.venv/Scripts/python.exe -u -m trilevel_v1.extopt.shared_bench configs/stage1_confirmation_bench.json
.venv/Scripts/python.exe -u -m trilevel_v1.extopt.shared_bench configs/stage1_confirmation_compact_bench.json
.venv/Scripts/python.exe scripts/report_shared_bench.py configs/stage1_shared_bench.json configs/stage1_compact_bench.json
.venv/Scripts/python.exe scripts/report_shared_bench.py configs/stage1_confirmation_bench.json configs/stage1_confirmation_compact_bench.json
~~~

## Indywidualna selekcja cech dla różnych Oracle’ów (2026-12-19)

Kod bazowy `0d8b94a`. Eksperyment odtwarza zapisane propozycje z meta8 bez aktualizacji
study, tworzenia nowych propozycji TPE, treningu Studenta ani użycia listopada.
Dotychczasowe ustawienia i pliki objęte skrótem planu meta8 pozostają bez zmian.

### Gdzie powtarza się praca

Na 25 losowych Oracle’ach t09–t33 z archiwum meta8, ziarno 42, mediana czasu wyszukiwania
parametrów generatorów wyniosła 151,9 s, przygotowania puli 20,9 s, a kolejnych rund 176,3 s.
Mediany policzono osobno. Na 25 600 ocen znaleziono 25 462 różne pary (rodzina, klucz
konfiguracji). Powtórzyło się 137 propozycji MA i jedna Chaikin. Tylko 0,047% sumy
zapisanych czasów generowania przypada na powtórki. To czasy zadań wykonywanych równolegle.
Nie ma tu podstaw do zapisywania wyników wszystkich prób na dysku.

[Dokumentacja scikit-learn](https://scikit-learn.org/stable/modules/compose#caching-transformers-avoid-repeated-computation)
opisuje warunki ponownego użycia transformacji. [Opis TPE w Optunie](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html)
rozróżnia początkowe losowanie i późniejsze propozycje zależne od ocen. Stąd pomysł wspólnych
**pierwszych propozycji**. Ich wygenerowane kolumny i podziały na przedziały można obliczyć
raz na tych samych świecach i wierszach treningowych. Każdy Oracle ma własne etykiety, model
bazowy, korekty, oceny i ranking. Dalsza optymalizacja może iść inną drogą dla każdego targetu.
Wspólny start zmienia rozkład zależności między wyszukiwaniami. Nie testowano dalszego biegu
TPE po takiej zmianie. Korzyść wymaga równoczesnej dostępności kilku targetów. Nie wolno
czekać na przyszłą propozycję zależną od wyniku bieżącej.

### Co zmienia rozmieszczenie próbki

Próba 24 576 minut treningu i 4096 walidacji to w meta8 odpowiednio 192 i 32 sekwencje
po 128 minut. Sam wybór sekwencji już jest rozwarstwiony w czasie. Alternatywa używa
istniejącej funkcji `mcmp.strat_sample`. Dzieli uporządkowane dopuszczalne wiersze na
tyle części, ile jest miejsc w próbce, i z każdej losuje jedną minutę. Generatory nadal
przetwarzają po kolei cały przebieg rynku. Drzewa selektora korzystają z gotowych wierszy.
Nie zmieniamy sekwencji wejściowych GRU. To istotne przy skorelowanych sąsiednich obserwacjach,
zgodnie z rozróżnieniem losowania grupowego i warstwowego w [podręczniku Statistics Canada,
rozdział 6](https://www150.statcan.gc.ca/n1/en/pub/12-587-x/12-587-x2003001-eng.pdf#page=117).

Użyto czterech pierwszych losowych propozycji meta8 (t09–t12) i pierwszej zapisanej partii
po osiem konfiguracji z każdej z dziewięciu rodzin dla t09, ziarno 42. Wszystkie 72 oryginalne
oceny dla t09 odtworzono dokładnie. Na kolejnych targetach zmieniają się też przesunięcia
kontrolne zgodnie z regułą meta8. **W obrębie tego samego targetu** zmieniamy tylko wiersze,
zostawiając przesunięcia, parametry generatorów, kolumny bazowe, etykiety i kalendarz bez zmian.
Ziarna losowania 42 i 43. Progi wyznaczane wyłącznie na treningu danego podziału.
Po trzy walidacje od sierpnia do października, z dotychczasową maską i modelowaniem luk.

Zgodnie z [pracą Nogueiry, Sechidisa i Browna](https://www.jmlr.org/papers/volume18/17-514/17-514.pdf)
stabilność wyboru mierzymy osobno od trafności predykcji. Poniżej podajemy własne statystyki
opisowe. Pierwsza korelacja to mediana korelacji rang Spearmana między próbkami dla czterech
targetów. Druga to mediana względem pełnej oceny wszystkich 72 konfiguracji dla ośmiu par
(target, próbka). Trafienia w rodzinach oznaczają zgodność pojedynczego lidera w porównaniach
4 × 2 × 9. Pełna ocena mierzy ten sam błąd entropii krzyżowej z karą za przesunięcia.
Nie jest wzorcem jakości transakcji.

| Trening | Walidacja | Między próbkami | Względem pełnej oceny | Trafienia w rodzinach | Czas 4 targetów na jedno losowanie |
|---|---|---:|---:|---:|---:|
| 24 576, bloki | 4096, bloki | 0,531 | 0,701 | 32/72 | 8,59–8,62 s |
| 24 576, pojedyncze minuty | 4096, bloki | 0,722 | 0,838 | 42/72 | 9,77–9,80 s |
| 24 576, bloki | 4096, pojedyncze minuty | 0,778 | 0,778 | 35/72 | 8,89–8,90 s |
| 24 576, pojedyncze minuty | 4096, pojedyncze minuty | 0,965 | 0,947 | 55/72 | 9,16–9,17 s |
| 24 576, pojedyncze minuty | pełna | 0,969 | 0,951 | 56/72 | 10,64–10,88 s |
| 8192, pojedyncze minuty | 4096, pojedyncze minuty | 0,918 | 0,928 | 49/72 | 4,45–4,49 s |

Pełne obliczenie tej samej partii zajęło 215,32 s. W tabeli zliczamy przygotowanie modeli,
wyznaczenie przedziałów oraz ocenę. Surowe kolumny powstały raz poza tym czasem.
Pełna ocena wskazała wśród 72 propozycji kolejno STOCH, VP, MACD i RP dla t09, t10, t11 i t12.
To informacja o zróżnicowaniu, a nie reguła wyboru pomiędzy rodzinami w fazie TPE.
Przy pełnej walidacji i rozproszonym treningu poprawa nad 4096 rozproszonymi minutami walidacji
to jeden dodatkowy trafiony lider w rodzinie. Na podstawie tak małego testu nie ma powodu
dążyć do pełnego pokrycia za wszelką cenę.

### Koszt generowania i oceny wspólnych propozycji

W każdym wariancie identyczne 72 propozycje, 24 576 i 4096 rozproszonych minut, ziarno 42.
Czas łączny obejmuje przygotowanie próbek, modeli bazowych i korekt, generowanie, kodowanie,
obliczanie skrótów kodów i ocenę. Bez wczytania rynku i etykiet. Przetwarzanie Oracle’ów po kolei.

| Wariant | Generowanie i kodowanie | Łącznie | Szczyt RAM procesu |
|---|---:|---:|---:|
| Cztery osobne obliczenia tej samej partii | 63,08 s | 72,21 s | 2,98 GB |
| Jedno obliczenie partii | 16,13 s | 25,29 s | 3,10 GB |
| Jedno obliczenie z nowym RP | 8,11 s | 17,99 s | 3,47 GB |

`SharedCodes` przechowuje w RAM 133 622 136 bajtów kodów tej partii. Pełne surowe
kolumny w diagnostyce zajmowały 4 393 497 024 bajty. Nie są potrzebne po zakodowaniu.
Przy identycznych wierszach treningowych, przedziałach czasu i liczbie koszyków uzyskano
identyczne skróty tablic kodów i dokładnie te same 288 ocen w każdym wariancie.
Test pierwszej partii nie określa przyspieszenia całego study.

W RP obliczamy siłę reakcji świecy i indeksy poziomów cen raz dla czterech horyzontów.
Wagi zależne wyłącznie od odległości pochodzą z tablicy obliczonej raz na konfigurację.
Każdy horyzont aktualizuje własny stan na każdej minucie. Sumy lokalne potrzebne wyłącznie
na wyjściu liczymy na żądanych wierszach treningu i **całych** blokach walidacji. Dzięki temu
wszystkie przesunięcia kontrolne nadal mają źródła. Testy obejmują puste i częściowe partie,
luki, wznowienie ze stanu, renormalizację, skróconą listę wyjść i porównanie bitowe.
Numba na CPU zachowuje kolejność sumowania. Nie użyto GPU. Dla zależnego w czasie stanu
równoległość dotyczy niezależnych parametrów. Przyspieszenia GPU tu nie zweryfikowano.

### Pomiar 1024 indywidualnych propozycji

W osobnym teście dla t09, ziarno 42, na oryginalnych blokach po 128 minut, odtworzono
wszystkie zapisane partie dziewięciu generatorów w kolejności propozycji wewnątrz rodziny.
Obie implementacje zwróciły dokładnie wszystkie 1024 zapisane oceny. Warianty różniły się
tylko przygotowaniem wejścia RP. Czas równoległego wykonania wszystkich rodzin spadł
ze 107,73 s do 86,86 s (o 19,4%). Szczyt RAM procesu wzrósł z 4,01 do 4,38 GB.
Czas obejmuje obliczenie kolumn, kodowanie i ocenę. Nie obejmuje tworzenia propozycji TPE,
zapisywania checkpointów, przygotowania początkowego modelu, późniejszych rund ani Studenta.
Oba warianty używają tej samej organizacji pracy w teście. To oddzielny pomiar bez wspólnej
partii kilku Oracle’ów. Przyspieszeń z tych doświadczeń nie sumujemy.

Pomiary długich przebiegów wykonano raz dla każdego wariantu. Wykorzystano istniejący cache
Numba, bez oddzielnego pomiaru zimnego JIT. Podczas części testu rund działały też testy
jednostkowe. Porównania czasów są orientacyjne. Proces porównujący próbki na pierwszej
partii wraz z pełnym treningiem osiągnął 8,28 GB RAM.

### Późniejsze decyzje o dodaniu cech

Każdy z czterech Oracle’ów ma **własną** zapisaną pulę po optymalizacji parametrów.
Odtworzyliśmy pierwszą, środkową i ostatnią rundę z jego historycznego przebiegu na ziarnie 42.
Wejściowe zestawy to kolumny wybrane wcześniej w tym przebiegu. Kandydatów ocenia się od nowa
w każdym wariancie. Brak zmian w karze za przesunięcia i progu 0,0002. Kontrola na oryginalnym
losowaniu sprawdza każdą ocenę względem archiwum. Drugie losowanie ma ziarno 43. W wariancie
z uśrednianiem porównano średnie z par 42 i 44 oraz 43 i 45, nadal na tych samych przesunięciach.
Uśredniane są **oceny konfiguracji przed wyborem**, bez łączenia wierszy między podziałami.
Pojedyncze losowanie ma 4096 minut walidacji. Średnia z dwóch próbek ma też dwa losowania walidacji.

| Wariant treningu | Mediana korelacji rang | Ten sam wybrany kandydat | Zgodny stop | Tylko jeden stop | Wybór przekroczył próg na drugiej próbce | Suma czasów |
|---|---:|---:|---:|---:|---:|---:|
| 24 576, bloki w obu zbiorach | 0,249 | 0/12 | 0 | 4 | 6/20 | 124,44 s |
| 24 576, rozproszone w obu zbiorach | 0,668 | 4/12 | 0 | 2 | 14/22 | 131,18 s |
| 8192, rozproszone w obu zbiorach | 0,532 | 2/12 | 0 | 3 | 10/21 | 52,53 s |
| Średnia z 2 × 8192 rozproszonych | 0,711 | 2/12 | 3 | 2 | 11/16 | 105,34 s |

Test progu w obie strony liczy tylko przypadki, gdy próbka wskazała kandydata do dodania.
Czasy obejmują przygotowanie modeli i ocenę puli w 12 rundach dla obu losowań, w ostatnim
wariancie sumę czterech wykonań. Mediany i zakresy dla pojedynczej oceny rundy odpowiednio
5,68 [1,73–12,89], 6,33 [1,89–12,77], 2,40 [0,79–5,34] i 4,87 [1,60–10,32] s.
Generowanie i kodowanie puli są poza tymi czasami. Proces testu rund osiągnął 6,85 GB RAM.

Rozproszenie 24 576 minut powtórzyło wybór w trzech z czterech pierwszych rund i tylko
w jednej z ośmiu pozostałych. Dodatkowo ostatnia runda pierwotnego przebiegu została wybrana
właśnie dlatego, że pierwotny selektor wtedy się zatrzymał. To wpływa na porównanie.
Nie odtworzono całych rozchodzących się ścieżek selekcji. Próba rozproszona ogranicza
jeden rodzaj losowości, ale nie rozstrzyga, czy różne cechy wybrane późno są wymienne.

### Wnioski badawcze

Najbardziej obiecujący podział pracy do dalszej weryfikacji to 8192 rozproszone minuty
przy wyszukiwaniu parametrów, potem 24 576 w rundach, w obu przypadkach 4096 rozproszonych
minut walidacji. To dwa osobne pomiary. Użycie ich razem może zmienić propozycje, pulę
i liczbę rund. Nie zmierzono przyspieszenia takiego połączenia ani wpływu na SQN Studenta.
Ten kierunek jest zbliżony do [wielopoziomowej alokacji budżetu w Hyperband](https://www.jmlr.org/papers/v18/16-558.html).
Nie wprowadzono dodatkowego odcinania listy. Zapisane procedury meta8 nadal obowiązują.
Rozważono też [GOSS z LightGBM](https://proceedings.neurips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf)
oraz [próbkowanie o minimalnej wariancji](https://proceedings.neurips.cc/paper/2019/hash/5c8cb735a1ce65dac514233cbd5576d6-Abstract.html).
Uzależniają wybór wierszy od modelu i wymagają osobnego sprawdzenia wag oraz warunków podziałów.
Nie testowano tych algorytmów. Wspólne rozmieszczenie wierszy ułatwia ponowne użycie
zakodowanych cech bez uzależniania ich od etykiet.

### Jak odtworzyć

Windows, i7-13650HX, 64 GiB RAM, Python 3.14.5, NumPy 2.5.4, Numba 0.68.1, SciPy 1.18.1.
Procesor, bez zmian precyzji. Dziewięć wątków przy generowaniu i ocenie kandydatów,
dziesięć w modelu bazowym, jeden w BLAS. Każdy pomiar wymaga nowej nazwy katalogu pod
`.cache/selector_replay`. Tylko małe raporty trafiają na dysk. Polecenia korzystają z lokalnego
planu, etykiet, zapisanych propozycji i wyników meta8. Pliki źródłowe study pozostają bez zmian.

```powershell
$env:TMP=$env:TEMP=$env:TMPDIR=(New-Item -ItemType Directory -Force .cache/stage1_tmp).FullName
$env:PYTHONPATH="$pwd\src"
$env:PYTHONUTF8='1'
$env:NUMBA_CACHE_DIR="$pwd\.cache\numba"
$env:TRILEVEL_RL_DATA="$pwd\.worktrees\rl-hyperliquid-env\data\rl"
$env:NUMBA_NUM_THREADS='10'
$env:POLARS_MAX_THREADS='3'
$env:OMP_NUM_THREADS=$env:OPENBLAS_NUM_THREADS='1'
$env:TRILEVEL_META_LADDER_CONFIG='configs/meta8_v1.json'
$common = @('--config','configs/meta8_v1.json','--workers','9','--trials','t09','t10','t11','t12','--seeds','42','43')
.venv/Scripts/python.exe -u scripts/bench_selector_sampling.py @common --output sampling1
.venv/Scripts/python.exe -u scripts/bench_selector_sampling.py @common --output sampling_rounds1 --rounds
foreach ($mode in @('separate','shared','fast')) {
    .venv/Scripts/python.exe -u scripts/bench_selector_sampling.py @common --output "sampling_$mode" --batch $mode
}
.venv/Scripts/python.exe -u scripts/bench_selector_sampling.py @common --output sampling_isolate --isolate
.venv/Scripts/python.exe -u scripts/bench_selector_sampling.py @common --output sampling_replicas --replicas 44 45
foreach ($mode in @('original','fast')) {
    .venv/Scripts/python.exe -u scripts/bench_selector_sampling.py --config configs/meta8_v1.json --trials t09 --seeds 42 --workers 9 --output "phase_$mode" --phase $mode
}
.venv/Scripts/python.exe scripts/report_selector_sampling.py --initial sampling1 --rounds sampling_rounds1 --isolate sampling_isolate --replicas sampling_replicas --batches sampling_separate sampling_shared sampling_fast --audit --phases phase_original phase_fast
```

## 2026-12-19. Przydział prób i stabilność rund selektora

Diagnostyka na bazie `d5e0406`, z archiwum meta8. Każdy Oracle ma własne etykiety, oceny,
konfiguracje generatorów i decyzje. Nie zmieniono ustawień study i nie wygenerowano nowych propozycji
TPE. Weryfikacja obejmuje sierpień, wrzesień i październik 2026. Listopad pozostaje zamknięty.

### Czy wyrównywanie czasu daje sensowny podział 1024 prób?

Proporcje pochodzą ze starszego pomiaru czasu pracy generatorów. Optymalizator rozpoczyna
od 32 ocen startowych. Dopiero potem proponuje konfiguracje TPE na podstawie wyników.
Poniżej 25 losowych Oracle’ów meta8 (t09–t33), ziarno 42. Ostatnia kolumna zlicza wszystkie
konfiguracje przyjęte w rundach, także kilka z tej samej rodziny u jednego Oracle’a.

| Rodzina | Próby na Oracle’a | W tym TPE | Przyjęte łącznie |
|---|---:|---:|---:|
| Profil reakcji ceny (RP) | 21 | 0 | 75 |
| Profil wolumenu (VP) | 39 | 7 | 71 |
| ADX | 76 | 44 | 61 |
| MACD | 121 | 89 | 34 |
| Chaikin | 143 | 111 | 65 |
| Kanały Keltnera | 146 | 114 | 29 |
| Wstęgi Bollingera | 145 | 113 | 27 |
| Stochastic | 156 | 124 | 52 |
| Średnie ruchome | 177 | 145 | 19 |

Sam fakt częstego wyboru nie mówi, ile da następna próba. Dlatego porównano pięć sposobów
przydziału przy tej samej sumie ocen. W każdym przypadku odczytano początek zapisanej historii
każdej rodziny. Sprawdzono zgodność list ośmiu najlepszych różnych wyników z archiwum
przy oryginalnym limicie. Ostatnia partia przy ucięciu historii może być niepełna.
Nie symulowano brakujących propozycji. W 25 przypadkach wystarczało historii dla siedmiu rodzin
bez RP i VP, po 392 oceny na Oracle’a. Punkt odniesienia zachowuje stare proporcje w tej grupie.

W wariantach adaptacyjnych każda rodzina dostała 40 ocen (32 startowe i pierwszą partię 8 TPE).
Poziom to średnia ośmiu najlepszych ocen. Postęp to zmiana tej średniej po ostatnich 16 próbach.
W dwóch wariantach jednorazowych podział pozostałych partii jest proporcjonalny do rang poziomu
lub postępu po 40 ocenach. W wariancie wielokrotnym po każdej turze przeliczamy postęp.
Lepsza połowa rodzin, zaokrąglona w górę, dostaje po jednej partii 8 prób, aż zabraknie budżetu.
Remis rozstrzyga mniejsza liczba dotychczasowych ocen, potem kolejność rodzin.
Rodzina pominięta w danej turze może wrócić w kolejnej. Funkcja `next_batches` przyjmuje
wyłącznie dotychczasowe oceny. Dla 9 rodzin i limitu 1024 oznaczałoby to 360 prób na start
i 83 dalsze partie. To propozycja do sprawdzenia.

Po podziale ponownie oceniono lidera każdej rodziny na dwóch próbkach treningu po 24 576
rozproszonych minut i pełnych miesiącach walidacji, ziarna 49 i 50. Średnia obejmuje obie
kontrole i wszystkie rodziny z równą wagą. Wynik to względny spadek entropii krzyżowej
po karze za przesunięcia. Porównanie wygranych dotyczy średniej dla każdego Oracle’a.

| Podział | Kontrola 49 | Kontrola 50 | Średnia | Lepszy / remis / gorszy od starych proporcji |
|---|---:|---:|---:|---:|
| Stare proporcje | 0,0155363 | 0,0153219 | 0,0154291 | 0 / 25 / 0 |
| Po równo | 0,0155732 | 0,0153864 | 0,0154798 | 14 / 1 / 10 |
| Poziom po 40 | 0,0155610 | 0,0153465 | 0,0154538 | 15 / 0 / 10 |
| Postęp po 40 | 0,0156615 | 0,0154505 | 0,0155560 | 14 / 1 / 10 |
| Postęp po każdej turze | 0,0157450 | 0,0155427 | 0,0156438 | 15 / 1 / 9 |

Wariant wielokrotny wygrywa z równym 13 razy, remisuje raz i przegrywa 11 razy.
Po usunięciu Oracle’a, na którym najwięcej zyskał względem starych proporcji, różnica
średnich pozostaje dodatnia (+0,000156). Odtworzenie dawnych wyborów daje inną kolejność.
Na listach najlepszych ósemek zostało 61 z 287 historycznie przyjętych konfiguracji
przy równym podziale, 50 przy przydziale co turę i 37 przy starych proporcjach.
Zbieżność z dawną decyzją nie mierzy jakości predykcji.

Dodatkowa kontrola na jednym Oracle’u z dłuższą historią (t187, ziarna 46–48) pozwala
porównać wszystkie dziewięć rodzin przy 504 ocenach. W kolejności wierszy tabeli średnie
wynoszą 0,010104, 0,011089, 0,011625, 0,010624 i 0,010675. Tu najlepszy był poziom po 40.
To trzy powtórzenia jednego targetu. Brakuje danych do wyboru zwycięzcy przy 1024 ocenach.
Zmiana proporcji może zmienić czas nawet przy stałym limicie prób, zwłaszcza przez koszt RP.

### Trzy przyczyny zmienności

Dla ośmiu pierwszych losowych Oracle’ów (t09–t16) odtworzono pierwszą, środkową i ostatnią
rundę. W każdej zamrożono wcześniejsze wybory, pulę i przesunięcia z ziarna 42.
Przebadano 1496 ocen kandydatów na losowanie. Dwie kontrole używają całej walidacji
oraz dwóch różnych próbek treningu po 24 576 minut (ziarna 46 i 47).
Potwierdzenie oznacza przekroczenie progu 0,0002 przez tę samą konfigurację w obu kontrolach.
Zgodność lidera liczymy przed sprawdzeniem progu. Pokazane mediany dotyczą ośmiu Oracle’ów.

| Miejsce | Korelacja rang Spearmana | Ten sam lider | Liczba potwierdzonych kandydatów (mediana) | Rundy bez potwierdzenia | Najwyższa średnia z kontroli (mediana) |
|---|---:|---:|---:|---:|---:|
| Początek | 0,995 | 7/8 | 66 | 0/8 | 0,033803 |
| Środek | 0,522 | 2/8 | 4 | 1/8 | 0,001057 |
| Koniec | 0,351 | 1/8 | 0 | 5/8 | 0,000291 |

- **Wrażliwość na trening.** Obie kontrole widzą te same minuty walidacyjne. Zmiana
  wierszy treningowych wystarcza do zmiany kolejności, zwłaszcza w późniejszych rundach.
- **Malejący wkład.** Entropia krzyżowa modelu kontrolnego spadła od pierwszej do środkowej
  rundy o 6,54% (mediana), a dalej o 0,35%. Spadek wystąpił odpowiednio u 8 i 7 Oracle’ów.
  W trzech końcowych rundach wciąż były dostępne potwierdzone konfiguracje. Ostatni punkt
  wyznacza zatrzymanie dawnej metody, co wpływa na porównanie.
- **Podobieństwo.** Na pierwszym treningu z 8192 minut dla każdej kolumny kandydata
  obliczono część wariancji jej kodu wyjaśnianą liniowo przez aktualny zestaw, po czym
  uśredniono po kolumnach. Mediana dla zwycięzcy rośnie z 0,42 przez 0,67 do 0,79.
  Dodatkowo dla każdego zestawu szukano dla każdej kolumny najbardziej skorelowanej kolumny
  drugiego zestawu i uśredniano kwadraty korelacji w obie strony. Przy różnych liderach
  dwóch małych próbek (42 i 43) mediana podobieństwa liderów na początku to 0,87 wobec
  0,24 dla typowej pary (4 przypadki). Później to 0,32 wobec 0,29 (13 przypadków).
  Zbieżność z już wybranymi cechami rośnie, ale nie ma podstaw, żeby uznać zmieniających się
  późnych zwycięzców za zamienniki. Pomiar liniowy nie wykrywa wszystkich zależności.

### Próby ograniczenia przypadkowych decyzji

Mała próbka zawiera 8192 minuty treningu, większa 24 576. Każda zawiera 4096 minut
walidacji na miesiąc. Losujemy pojedyncze minuty z kolejnych przedziałów czasu.
Pierwsze porównanie obejmuje 16 środkowych i końcowych decyzji, ziarno 42, powtórzenie 43.
Przy ponownej ocenie 16 najlepszych na większym treningu te same pozostają minuty walidacji.
Wariant powtórzenia na mniejszej próbce uśrednia dwie oceny każdego finalisty.
Kolumny z potwierdzeniem i wynikiem niedodatnim opisują podzbiory decyzji o dodaniu.
Pominięcie oznacza zatrzymanie mimo dostępnego potwierdzonego kandydata. Średnia obejmuje
wszystkie decyzje, z zerem przy zatrzymaniu.

| Reguła | Dodano | Potwierdzono | Średnia z kontroli ≤ 0 | Pominięcia | Średnia ocena |
|---|---:|---:|---:|---:|---:|
| Mała próbka | 13 | 6 | 6 | 3 | −0,000077 |
| Duża próbka | 14 | 5 | 6 | 1 | +0,000132 |
| 16 najlepszych ponownie na dużej | 10 | 5 | 2 | 4 | +0,000359 |
| 16 najlepszych ponownie na małej | 8 | 6 | 2 | 4 | +0,000299 |
| Średnia dwóch małych dla całej puli | 10 | 6 | 4 | 3 | −0,000365 |
| Powtórzenie tylko lidera z wymogiem przekroczenia progu | 5 | 4 | 1 | 6 | +0,000207 |
| Obniżenie oceny o część wyjaśnianą przez obecne cechy | 13 | 4 | 8 | 3 | −0,000178 |
| Wymóg przekroczenia progu przez dolny kwantyl | 0 | 0 | 0 | 10 | 0 |

Wariant adaptacyjny zwiększa próbkę, gdy dolny kwantyl 5% różnicy między dwoma najlepszymi
ocenami nie przekracza zera albo przedział 5–95% oceny lidera zawiera próg. Wymagało tego
24/24 decyzji, również przy zmianie długości bloku z 3 dni na 1 lub 7. Wyniki odpowiadają
stałej ponownej ocenie krótkiej listy. Osobna reguła stopu wymaga dolnego kwantyla lidera
powyżej progu. Odrzuciła wszystkie późniejsze decyzje, w tym 10 z potwierdzonym kandydatem.
Zastosowano 1000 losowań bloków kolejnych dni z zawijaniem wewnątrz miesiąca i wspólnymi
wagami dla całej puli. Kontrola odtworzenia sum strat dziennych ma tolerancje względną
1e−12 i bezwzględną 1e−10, a odtworzenia ocen bezwzględną 1e−12.

Losowanie dni przy zamrożonym modelu nie obejmuje zmienności treningu ani wyboru spośród
wielu kandydatów. Te kwantyle są diagnostyczne. Ponowne używanie tych samych miesięcy
ogranicza wnioskowanie o generalizacji, zgodnie z analizą
[obciążenia przy wyborze modelu](https://www.jmlr.org/papers/v11/cawley10a.html).
Żaden test pojedynczych decyzji nie uwzględnia zmian kolejnych pul po innym wcześniejszym wyborze.

### Student po skróceniu listy

Dla każdego Oracle’a ponownie wytrenowano Studenta na bazie i pierwszej połowie przyjętych
zestawów, zaokrąglając ich liczbę w dół. Ziarno 42, trening, wybór punktu kontrolnego,
koszty i warunek zamknięcia transakcji jak w meta8. Porównanie z oryginalnym Studentem
obejmuje wszystkie trzy miesiące. „Brak” oznacza, że w jednym z miesięcy nie było zamknięcia.

| Oracle | Zestawy zachowane / wszystkie | Kolumny po skróceniu / wszystkie | SQN po skróceniu | SQN oryginalny |
|---|---:|---:|---:|---:|
| t09 | 7 / 14 | 139 / 154 | −0,088 | brak |
| t10 | 15 / 31 | 189 / 347 | −0,317 | brak |
| t11 | 9 / 18 | 131 / 199 | −0,293 | +0,541 |
| t12 | 6 / 12 | 45 / 158 | +0,574 | +0,008 |
| t13 | 7 / 15 | 114 / 185 | −0,852 | −2,647 |
| t14 | 12 / 25 | 219 / 352 | +0,387 | −0,078 |
| t15 | 13 / 26 | 233 / 452 | −0,290 | −2,387 |
| t16 | 7 / 15 | 182 / 305 | −0,323 | −0,387 |

W sześciu parach z wynikiem obu modeli krótsza lista wygrała pięć razy. Mediana zmiany
w parach to +0,516. Średnia wzrosła z −0,825 do −0,133, głównie dzięki t13 i t15.
Mediany liczone osobno dla obu grup wynoszą −0,232 i −0,291. Dwa brakujące wyniki
wyłączono wyłącznie z porównania SQN, bez wstawiania kary w miejsce nieistniejącej miary.
Łącznie modele używają 1252 zamiast 2152 kolumn. Najlepszy po skróceniu był t12
(f = 0,0902583, h_min = 288, tau = 0,0794285, W = 4). Jest to jedno ziarno.
Liczbę zaakceptowanych zestawów znamy dopiero na końcu, więc „połowa” sprawdza skutki
późnych wyborów i nie nadaje się bezpośrednio na regułę zatrzymania. Zmiana liczby
wejść zmienia też inicjalizację sieci mimo zachowania ziarna.

### Powtórzenie decyzji po zmianie ziarna

Dwie serie wyborów, 42 i 43, korzystają z tych samych historii oraz przesunięć. Dodatkowe
małe losowania przy uśrednianiu mają ziarna odpowiednio 44 i 45. Obie kontrole 46 i 47 są
odłożone do oceny. Wariant zmieniający też walidację dobiera większy trening i walidację
z drugiej serii. Zbiory minut mogą się pokrywać. Nie jest to niezależny test na nowych miesiącach.

W pierwszej rundzie większa rozproszona próbka dla całej puli dała identycznego zwycięzcę
w 6 z 8 par i 16 potwierdzeń na 16 wyborów. Średnia kontrolna 0,031525 była najwyższa.
Oryginalne bloki dały 1 zgodną parę, 15 potwierdzeń i średnią 0,024749.

Poniższa tabela obejmuje **16 par** decyzji w połowie i na końcu, czyli **32 decyzje**.
Zgodne dodania oznaczają ten sam zestaw cech. W kolumnie „oba stop” oba losowania wstrzymały
dodanie. Kolumna „różny stop” oznacza, że tylko jedno losowanie zakończyło wybór.

| Metoda | Zgodne dodania | Oba stop | Różny stop | Dodano | Potwierdzono | Wynik ≤ 0 | Pominięcia | Średnia kontrolna |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Oryginalne bloki | 0 | 0 | 8 | 24 | 4 | 13 | 3 | −0,000645 |
| Mała rozproszona | 3 | 1 | 4 | 26 | 10 | 15 | 4 | −0,000506 |
| Duża rozproszona | 4 | 0 | 2 | 30 | 11 | 12 | 1 | +0,000203 |
| Mała, potem 16 najlepszych na dużej | 3 | 5 | 2 | 20 | 12 | 3 | 7 | +0,000395 |
| Jak wyżej, z ponownym losowaniem walidacji | 3 | 3 | 5 | 21 | 12 | 4 | 5 | +0,000401 |
| Mała, potem średnia dla 16 najlepszych | 2 | 4 | 5 | 19 | 11 | 4 | 6 | +0,000041 |
| Średnia dwóch małych dla całej puli | 2 | 4 | 5 | 19 | 11 | 4 | 6 | +0,000041 |

Wariant z 16 finalistami na większym treningu i niezmienioną walidacją ograniczył liczbę
nietrafionych dodań kosztem częstszych pominięć. Liczba potwierdzeń przy listach długości
8, 16 i 24 wyniosła odpowiednio 11, 12 i 12. Wszystkie trzy długości dały trzy zgodne
dodania. W 16 późniejszych rundach było 920 kandydatów na losowanie. Taka reguła potrzebuje
920 ocen na małej próbce i 256 na dużej. Koszt drugiego przygotowania modelu bazowego
pozostaje. Diagnostyka obliczała całą pulę w każdym wariancie, żeby dało się porównać
reguły na identycznych ocenach. Z tych liczb nie wynika czas wykonania nowej selekcji.

### Kandydat do porównania całego etapu

Proponowany eksperyment łączy rozproszone 8192 minuty przy poszukiwaniu parametrów,
przydział według postępu po każdej turze, pełną pulę na 24 576 rozproszonych minutach
w pierwszej rundzie, potem ocenę wszystkich na 8192 i ponowną ocenę 16 najlepszych
na 24 576 z zachowaniem 4096 minut walidacji. Zostaje dotychczasowy próg 0,0002
stosowany do końcowej oceny. Użycie tej reguły od drugiej rundy jest hipotezą,
bo odtworzono tylko trzy punkty na przebieg. Nie wprowadzono tego do konfiguracji.

Dla t34–t45, poza grupami wykorzystanymi w tej diagnostyce, istnieje 21 z 24 archiwalnych
wyników dla ziaren 42 i 43. Brakuje drugiego ziarna t34, t39 i t45. Po zatwierdzeniu
budżetu można porównać 24 nowe przebiegi z dotychczasowymi i uzupełnić 3 brakujące
kontrole. Porównanie czasu wymaga identycznych warunków sprzętowych i wykonania,
a pomiar jakości predykcji wymaga zachowania wyników walidacyjnych Studenta lub
odtworzenia ich dla starych modeli. W archiwalnych plikach transakcji brakuje predykcji
potrzebnych do obliczenia walidacyjnej entropii krzyżowej.

### Odtworzenie diagnostyki

Windows, i7-13650HX, 64 GiB RAM. Python 3.14.5, NumPy 2.5.4, Numba 0.68.1, SciPy 1.18.1.
Skrypty używają ustawień środowiska z poprzedniej sekcji. Wątki BLAS i OpenMP ograniczone do
jednego, Polars do trzech, Numba do dziesięciu dla rund i sześciu dla porównania budżetów.
Oceny na CPU, Student w środowisku projektu z PyTorch 2.14.1+cu130 na RTX 4060 Laptop 8 GB.
Wyniki Studentów trafiają do `data/results/trilevel`, diagnostyka do `.cache/selector_replay`.
Wymagane są oryginalne dane, etykiety, zapisane propozycje, plany i wyniki. Każdy pomiar
wymaga nowej nazwy katalogu. Po przerwaniu procesu zachowano zakończone przypadki,
a dla brakujących użyto kolejnego katalogu. Poniższe polecenia wykonują każdy przypadek raz.

```powershell
$env:CUDA_CACHE_PATH="$pwd\.cache\cuda"
$env:CUPY_CACHE_DIR="$pwd\.cache\cupy"
$env:TORCHINDUCTOR_CACHE_DIR="$pwd\.cache\torchinductor"
$env:TRITON_CACHE_DIR="$pwd\.cache\triton"
$env:NUMBA_NUM_THREADS='6'
foreach ($s in 49,50) {
    .venv/Scripts/python.exe -u scripts/bench_generator_budget.py --config configs/meta8_v1.json --rich configs/stage1_richer_fit_1.json --seed 42 --check $s --pilot 40 --batch 8 --per-family 56 --workers 6 --output "budget_$s"
}
$env:NUMBA_NUM_THREADS='10'
$cases = @('--config','configs/meta8_v1.json','--trials','t09','t10','t11','t12','t13','t14','t15','t16')
.venv/Scripts/python.exe -u scripts/bench_selector_decisions.py @cases --seeds 42 43 46 47 --workers 9 --output rounds_check
.venv/Scripts/python.exe -u scripts/bench_selector_decisions.py @cases --seeds 42 43 44 45 --workers 9 --replicate --output rounds_repeat
.venv/Scripts/python.exe -u scripts/bench_selector_midpoint.py @cases --seed 42 --output student_half
.venv/Scripts/python.exe scripts/report_selector_decisions.py --budgets budget_49 budget_50 --decisions rounds_check --replication rounds_repeat --seed 42 --days 3 --draws 1000 --limit 16 --midpoint student_half
```

Czasy pojedynczych zakończonych przypadków odczytano z raportów. Procesy częściowo działały
równolegle. Czasy uwzględniają pierwsze wywołania kerneli w przypadkach rozpoczynających
dany proces, bez osobnego pomiaru JIT, inicjalizacji programu ani czasu przerwanych prób.
Nie służą do wyznaczania przyspieszenia.

| Diagnostyka | Liczba | Suma czasów | Mediana i zakres [s] | Szczyt RAM procesu [GB] |
|---|---:|---:|---:|---:|
| Budżety, dwie kontrole | 56 | 366 s | 6,5 [3,7–11,9] | 2,48 |
| Pierwsza seria rund z kontrolami | 8 | 1078 s | 122,8 [78,0–220,4] | 7,31 |
| Dalsze losowania | 8 | 693 s | 92,6 [51,7–115,0] | 7,34 |
| Student po skróceniu | 8 | 1301 s | 158,3 [117,5–239,4] | 11,36 |

Szczyt pamięci zarezerwowanej przez PyTorch na GPU wyniósł 6,19 GB. Porównanie z wcześniejszym
pomiarem dla t09–t12 potwierdziło zgodność wszystkich 6016 wspólnych ocen. Ponowne obliczenie
przydziałów z archiwów odtworzyło liczbę prób i identyfikatory liderów dla wszystkich 28 historii.

## 2026-12-19. Porównanie całego selektora na 12 Oracle’ach

Użytkownik zatwierdził 27 przebiegów. Kod `8aef0ce`, konfiguracja
[`stage1_selector_pairs_1.json`](../configs/stage1_selector_pairs_1.json). Każdy Oracle
otrzymuje 1024 oceny konfiguracji generatorów **na każde ziarno i metodę**. Nowa metoda
wykorzystuje 24 przebiegi dla t34–t45 na ziarnach 42 i 43. Metoda z meta8 ma już
21 wyników, uzupełniamy ziarno 43 dla t34, t39 i t45. Zapis wyłącznie w osobnym
katalogu wyników. Bez wznowienia meta8 i bez użycia listopada.

### Kiedy pierwszy raz zmieniać przydział?

32 losowe konfiguracje na rodzinę pochodzą z ustawień optymalizatora meta8.
Osiem to wielkość jednej partii propozycji TPE. Po 40 ocenach porównujemy średnią
ośmiu najlepszych po 40 i po 24 ocenach. Ta różnica obejmuje ostatnie 8 losowych
prób i pierwsze 8 TPE. Mierzy przyrost jakości listy danej rodziny, bez rozdzielenia
wpływu obu sposobów generowania propozycji. Wariant z 48 ocenami porównuje
stan po 48 i 32, więc przyrost obejmuje już tylko propozycje TPE.

Powtórzenie diagnostyki z poprzedniej sekcji z `--pilot 48` zamiast `--pilot 40`,
osobne katalogi `pilot48_49` i `pilot48_50`. Porównano wariant `rolling` na
tych samych pulach, z tymi samymi przesunięciami i próbkami kontrolnymi.
Na 25 losowych Oracle’ach przy 392 ocenach siedmiu rodzin późniejszy podział
poprawił średnią dla 9 Oracle’ów, pogorszył dla 10, dał remis dla 6.
Średnia z kontroli wyniosła 0,015568 wobec 0,015644 dla 40. Zmieniło się 32 ze
175 liderów rodzin. Na dodatkowym pojedynczym targecie z dziewięcioma rodzinami
przy 504 ocenach było po jednej wygranej, przegranej i remisie, średnie odpowiednio
0,011162 i 0,010675. Nie wykazano jednoznacznej przewagi czekania. Żaden z tych
pomiarów nie rozstrzyga, czy 32 jest najlepszą liczbą początkowych prób losowych.
Sprzęt i wersje jak wyżej. Czas 28 przypadków dla ziarna kontrolnego 49 wyniósł
103 s, mediana 3,69 s [2,39–7,06], szczyt RAM 2,29 GB. Dla 50 odpowiednio
155 s, 3,94 s [2,68–17,18], 2,35 GB. Pod koniec równolegle działało porównanie selektorów.

### Uruchomienie i odczyt

Zachowano wariant z pierwszym przydziałem po 40 ocenach. Wszystkie dziewięć
rodzin dostaje po 40, następnie 664 oceny rozdzielamy po 8 zależnie od postępu
dla danego Oracle’a. Przerwana na granicy przydziału partia propozycji pozostaje
w pamięci do kolejnej tury tej rodziny. Powtórzone konfiguracje i odrzucenia
nie zużywają limitu ocen. Zapis po każdej turze zawiera historię przydziałów
i ocen, a po każdej rundzie zapisujemy wybrane zestawy. Pierwsza runda ocenia
całą pulę na 24 576 minutach treningu. W kolejnych oceniamy wszystkich na 8192
minutach, a 16 najlepszych ponownie na 24 576. Losowanie 4096 minut walidacji
jest wspólne dla obu ocen. Końcowy próg pozostaje równy 0,0002.

Środowisko jak wyżej, dwie selekcje równolegle, po 9 wątków do oceny kandydatów,
po 6 dla Numby, BLAS po jednym. Student używa GPU pojedynczo, gdyż jeden proces
zarezerwował w poprzednim pomiarze do 6,19 GB z 8 GB. Oczekiwanie na GPU mierzymy
osobno. Nie wchodzi do czasu selekcji. Porównanie czasów z archiwum ma ograniczenia
ze względu na obciążenie komputera. Dla nowych przebiegów zapisujemy również
entropię krzyżową na walidacji dla punktu kontrolnego wybranego na wcześniejszym
okresie. Tę miarę można porównać w najwyżej trzech parach, bo 21 archiwalnych
wyników nie zawiera potrzebnych predykcji. SQN, liczbę kolumn, czas selekcji
i zmienność między ziarnami można odczytać z obu wersji. Odrzucone przebiegi
nie mają SQN. Ranking między ziarnami porównujemy na wspólnej grupie Oracle’ów
z kompletem czterech poprawnych wyników.

Polecenie startowe tworzy nowy katalog i nie nadpisuje istniejącego.
Raport działa również w trakcie obliczeń. Błąd zatrzymuje uruchamianie kolejnych
przebiegów po zakończeniu bieżących. Brak automatycznego wznowienia.

```powershell
.venv/Scripts/python.exe -m trilevel_v1.extopt.stage1_selector_pairs --check
.venv/Scripts/python.exe -u -m trilevel_v1.extopt.stage1_selector_pairs --start
.venv/Scripts/python.exe scripts/report_stage1_selector_pairs.py
```

Weryfikacja uruchomienia na t34 z ziarnem 42 potwierdziła 1024 różne oceny w obrębie
rodzin. Każda zaczęła od 32 konfiguracji losowych. Wszystkie 17 kolejnych przydziałów
odtworzono z wyników znanych przed daną turą. Profil reakcji ceny otrzymał 120 ocen,
profil wolumenu 88, ADX 160, MACD 104, Chaikin 88, kanały Keltnera 136, wstęgi
Bollingera 112, Stochastic 96, średnie ruchome 120. Wyszukiwanie parametrów wraz
z przygotowaniem danych zajęło 211,25 s, przygotowanie do rund 20,63 s.
Pierwsza runda oceniła 72 zestawy, druga powtórzyła ocenę dla 16 najwyżej ocenionych.
To kontrola wykonania, bez wniosku o przyspieszeniu lub jakości całego etapu.

### Wznowienie z 19 grudnia 2026

Pierwszy proces przestał aktualizować stan o 05:29 czasu polskiego. W dziennikach
nie było przyczyny zakończenia. Po zgodzie użytkownika o 05:38 uruchomiono ponownie
koordynator, niezależnie od sesji terminala. Opcja `--resume` w module
`trilevel_v1.extopt.stage1_selector_pairs` porównuje pierwotny plan i kontrolne
ścieżki z bieżącą konfiguracją. Pomija gotowe wyniki. Wykorzystuje zakończone selekcje
i ich zapisany czas. Przy niepełnym zapisie selekcji odmawia ponownego uruchomienia
prób, żeby uniknąć przekroczenia budżetu. Nie ma automatycznego restartu.

Dwie selekcje t34 pozostały bez zmian. Nowa metoda, ziarno 42, wybrała 11 zestawów
w 331,79 s. Kontrola, ziarno 43, wybrała 12 w 304,50 s. Są to dwa różne ziarna.
Porównanie należy wykonywać w parach dla tego samego ziarna. Czas odtworzony
z `wall_s_session` nie obejmuje ostatniego zapisu pliku selekcji. Wznowienie
zachowuje czas sesji osobno w `resumed_session_s`. Czas całkowity tych dwóch
przebiegów nie obejmuje przerwy ani niedokończonego wcześniej treningu.

Od wersji `09c7c28` zakończony miesiąc Studenta ma osobny zapis transakcji oraz
plik z oceną. Przy wznowieniu można wykorzystać obie części bez ponawiania treningu.
Raport oznacza stan jako niepotwierdzony, gdy kolejka pokazywała aktywne zadania,
ale koordynator nie zapisał nowego stanu od ponad minuty.

### Wynik 27 z 27 przebiegów, 2026-12-19, godz. 07:00:50 czasu polskiego

Koordynator zakończył pracę z kodem 0. Zapisano 24 nowe wyniki i trzy brakujące kontrole.
Sprawdzono 27 × 1024 = 27 648 ocen konfiguracji, w tym zachowane selekcje t34.
W nowych przebiegach sprawdzono przydziały na podstawie historii dostępnej przed daną
turą oraz zgodność list finalistów z ocenami wstępnymi. Wszystkie zapisane tablice
odtworzonego pierwszego miesiąca t34 na ziarnie 43 (w tym transakcje) zgadzają się
bitowo z plikiem sprzed przerwy. Zbadano kompletność ocen i transakcji dla każdego
zapisanego miesiąca. Szczyt RAM pojedynczego procesu wyniósł 15,59 GB, maksymalna
rezerwacja pamięci przez PyTorch na GPU 4,68 GB. Testy powiązanych ścieżek przeszły
w 50 przypadkach.

Poniżej SQN po kosztach. Brak wyniku oznacza niespełnienie wymogu zamknięcia
transakcji w każdym miesiącu walidacji. Zestawienia jakości pomijają parę
z niepoliczalnym SQN tylko w miarach, które go wymagają. Nie podstawiano sztucznego wyniku.

| Oracle | Stara, ziarno 42 | Nowa, ziarno 42 | Stara, ziarno 43 | Nowa, ziarno 43 |
|---|---:|---:|---:|---:|
| t34 | −1,479 | −1,438 | +0,516 | +0,802 |
| t35 | +0,267 | +0,471 | +0,803 | +0,817 |
| t36 | −0,220 | +0,667 | −1,346 | +0,198 |
| t37 | +0,240 | −3,214 | +0,381 | −0,266 |
| t38 | +0,164 | −0,744 | −0,272 | −0,905 |
| t39 | −1,691 | −2,093 | +0,088 | −0,068 |
| t40 | +0,030 | −0,363 | +0,360 | −0,545 |
| t41 | +0,395 | −0,285 | −1,350 | +0,266 |
| t42 | −0,385 | −0,979 | −0,217 | −0,301 |
| t43 | +0,601 | −0,386 | −0,473 | +0,255 |
| t44 | −0,609 | −0,655 | −0,379 | brak |
| t45 | brak | +0,846 | +0,660 | −0,091 |

| Miara | Stara metoda | Nowa metoda |
|---|---:|---:|
| Policzalny SQN | 23/24 | 23/24 |
| Średni SQN w 22 parach | −0,161 | −0,403 |
| Mediana SQN w 22 parach | +0,059 | −0,293 |
| Dodatni SQN w 22 parach | 12 | 7 |
| Średni błąd predykcji, entropia krzyżowa w 3 parach | 0,8134 | 0,8012 |
| Mediana liczby przyjętych zestawów, 24 pary | 13,5 | 5 |
| Mediana liczby kolumn, 24 pary | 241,5 | 103,5 |
| Mediana czasu selekcji, 24 pary | 360,5 s | 225,1 s |
| Średni czas selekcji bez par z uśpieniem, 22 pary | 372,4 s | 234,8 s |
| Średni czas do końca wyszukiwania parametrów w tych 22 parach | 170,5 s | 169,1 s |
| Średni pozostały czas selekcji w tych 22 parach | 202,0 s | 65,7 s |

Nowa metoda wygrała w 8 z 22 porównań SQN, w tym 3 razy na ziarnie 42 i 5 razy na
ziarnie 43. Mediana różnicy w parach to −0,275. Największy spadek to t37 na ziarnie 42.
Po pominięciu tylko tej pary średnia zmiana nadal wynosi −0,089. Błąd predykcji zmalał
w 2 z 3 par, dla których można było go porównać. Wyniki dotyczą konkretnych targetów
wybranych wcześniej przez meta8, w tym większości archiwalnych powtórzeń na drugim
ziarnie wybranych na podstawie pierwszego. Nie jest to losowa próba Oracle’ów.

Dla 10 Oracle’ów z wynikami obu metod na obu ziarnach nowa metoda uzyskała
lepszą średnią z ziaren u 4 Oracle’ów. U 6 różnica SQN między ziarnami zmalała.
Mediana bezwzględnej różnicy spadła z 0,805 do 0,596, a średnia wzrosła z 0,933
do 1,024. Korelacja rang Spearmana między ziarnami wzrosła z −0,261 do +0,309.
To mieszane wyniki przy dwóch ziarnach. W obu metodach najlepszą średnią w tej grupie
uzyskał t35 (f = 0,19429346, h_min = 662, tau = 0,03473568, W = 12), odpowiednio
+0,535 i +0,644. To wynik diagnostyczny, bez zmiany wyboru Oracle’a do etapu 2.

W dwóch zapisach meta8 czas rundy obejmuje uśpienie komputera 16 grudnia od 05:44:22
do 13:23:20 czasu polskiego (dziennik Windows, Power-Troubleshooter, zdarzenie 1).
Runda 18 dla t42 na ziarnie 43 trwała według zapisu 27 555 s, runda 23 dla t43 na
ziarnie 42 trwała 27 559 s. Zachowano wszystkie wyniki w medianach czasu i analizie
jakości. Dodatkowe średnie czasów pomijają obie strony tych dwóch par. W starym
wariancie do czasu poszukiwania parametrów wliczono przygotowanie modelu bazowego,
które nowy wariant już uwzględnia. Pozostały czas obejmuje przygotowanie puli i rundy.
Nowa metoda skończyła selekcję wcześniej w każdej z 22 par bez uśpienia. Niemal cała
oszczędność pochodzi z części po wyszukaniu parametrów. Pomiar nie oddziela wpływu
mniejszej liczby rund od niższego kosztu oceny pojedynczej rundy.

W 20 z 24 ostatnich rund na małej próbce przynajmniej jeden zestaw przekroczył próg,
ale po dokładniejszej ocenie żaden z finalistów go nie utrzymał. Nie znamy ocen reszty
puli na większej próbce. Przy wygranych mediana liczby przyjętych zestawów wynosiła 6,
przy przegranych 5. Korelacja rang między liczbą przyjętych zestawów nowej metody
a zmianą SQN wyniosła +0,27. To za mało, żeby przypisać spadek jakości wyłącznie
wczesnemu zakończeniu selekcji. Zmieniono też generowanie kandydatów i próbkowanie.

**Wniosek.** Nie rekomendujemy wdrożenia całej badanej wersji. Najbliższym testem
może być ocena pominiętych zestawów z ostatnich rund na większej próbce z zachowaniem
tego samego kontekstu. Pozwoliłoby to sprawdzić, czy lista 16 finalistów zbyt wcześnie
kończy selekcję. Nie uruchomiono kolejnego wyszukiwania ani study Oracle’a.

### Rozdzielenie zmian w selektorze (eksperymenty 1–3), 2026-12-19

Po zgodzie użytkownika rozdzielono wpływ trzech zmian wprowadzonych jednocześnie
w `stage1_selector_pairs_1`, bez uruchamiania nowych wyszukiwań TPE i bez nowego study
Oracle’a. Wykorzystano zapisane pule z Fazy 1 wszystkich 24 par (`t34–t45`, ziarna 42 i 43)
oraz dwie metody rund Fazy 2, a następnie oceniono zmienione zestawy cech pełnym Studentem
na GPU (RTX 4060 Laptop, identyczna ścieżka co w `stage1_selector_pairs.py`).

- **Eksperyment 1 (pominięci kandydaci):** dla ostatniej rundy każdego z 24 przebiegów nowej
  metody oceniono na 24 576 rozproszonych minutach wszystkich pozostałych kandydatów (nie
  tylko 16 finalistów). Zgodność bitowa z zapisanymi ocenami 16 finalistów wyniosła `0,0`
  we wszystkich 24 parach.
- **Eksperyment 2 (pełne rundy na nowej puli):** na zapisanych pulach z nowej Fazy 1
  (dynamiczny budżet + rozproszone 8192 min) przeprowadzono pełne rundy na 24 576
  rozproszonych minutach bez filtra 16 finalistów. Runda 1 była identyczna bitowo (`0,0`)
  z zapisanym przebiegiem `new` we wszystkich 24 parach.
- **Eksperyment 3 (stara pula + nowe pełne rundy):** na zapisanych pulach ze starej Fazy 1
  (stary stały budżet + bloki 128 min) przeprowadzono dokładnie te same pełne rundy na 24 576
  rozproszonych minutach co w Eksperymencie 2.
- **Niezależna kontrola GBDT (ziarno 46, pełna walidacja):** dla każdej z 24 par oceniono
  obie pule z Fazy 1 (wszystkie 72 konfiguracje) oraz wszystkie cztery końcowe zestawy cech
  na niezależnej próbce rozproszonej z pełną walidacją (`spread_full`, ziarno 46, bez
  pokrywania z losowaniem walidacji z ziaren 42 i 43).

#### Wyniki Eksperymentu 1 (pominięci kandydaci w ostatniej rundzie wersji dwuetapowej)

- W **20 z 24** przebiegów poza listą 16 finalistów zostali kandydaci przekraczający próg
  `0,0002` na 24 576 minutach (mediana `1,5`, średnia `2,46`, maks. `7` kandydatów na
  przebieg; najlepszy pominięty wynik: mediana `+0,00060`, maks. `+0,00478`).
- Mediana pozycji najlepszego pominiętego zwycięzcy w rankingu małej próbki (8192 min)
  wyniosła aż **45.** miejsce (zakres 18–65). Usunięcie filtra 16 finalistów w Eksperymencie 2
  zmieniło wybrany zestaw cech w **24 z 24** przebiegów (pierwsze rozbieżności od rundy 2–7,
  liczba zestawów wzrosła ze średnio `5,3` do `8,7`, kolumn ze `120` do `220`).

#### Porównanie wszystkich czterech wariantów (CPU + Student GPU)

| Miara | Stara (stara pula + bloki) | Nowa 2-etap (nowa pula + 16 fin.) | Eksp. 2 (nowa pula + pełne 24 576) | Eksp. 3 (stara pula + pełne 24 576) |
|---|---:|---:|---:|---:|
| Średnia / mediana zestawów cech (24) | 15,4 / 13,5 | 5,3 / 5,0 | 8,7 / 8,5 | 8,1 / 7,5 |
| Średnia / mediana kolumn (24) | 246 / 241,5 | 120 / 103,5 | 220 / 204,0 | 182 / 162,0 |
| Średni czas Fazy 2 (przygot. + rundy, 22 pary bez uśpienia) | 155,4 s | 65,6 s | 107,6 s | 96,3 s |
| Niezależny błąd GBDT (ziarno 46, niżej = lepiej) | 0,79740 | 0,77447 | 0,77479 | **0,76331** |
| Poprawa GBDT vs BASE25 (ziarno 46, wyżej = lepiej) | +3,72% | +6,30% | +6,27% | **+7,72%** |
| Dopuszczalni Studenci (zamknięcie w każdym mies.) | 23/24 | 23/24 | **24/24** | 21/24 |
| Średni SQN Studenta (wszystkie dopuszczalne) | −0,170 | −0,348 | −0,428 | **−0,169** |
| Mediana SQN Studenta (wszystkie dopuszczalne) | **+0,030** | −0,285 | −0,304 | −0,215 |
| Najgorszy SQN (skrajna strata) | −1,691 | −3,214 | −4,567 | **−1,115** |
| Średni SQN na 19 wspólnych parach (wszystkie 4 dopuszczalne) | **−0,125** | −0,485 | −0,518 | −0,159 |
| Błąd predykcji Studenta na walidacji (Val CE, niżej = lepiej) | 0,8134 (n=3) | 0,8744 (n=24) | 0,8826 (n=24) | **0,8008** (n=21) |
| Liczba foldów z eksplozją Val CE > 1,10 | — | 5 | 7 | **3** |
| Średni PnL walidacji na miesiąc (dopuszczalne) | −4,7 USDC | −6,5 USDC | −11,2 USDC | **−3,1 USDC** |
| Stabilność ziaren 42–43 (8 wspólnych Oracle’ów): średnia różnica SQN | 0,891 | 1,141 | 1,097 | **0,512** |
| Stabilność ziaren 42–43 (8 wspólnych Oracle’ów): Spearman | −0,119 | +0,190 | +0,310 | **+0,786** |

Na wszystkich parach dopuszczalnych dla danej metody stabilność ziaren wyniosła: Stara
(`n=11`) Spearman `−0,236` (średni rozrzut `0,869`), Nowa 2-etap (`n=11`) `+0,227` (`1,016`),
Eksp. 2 (`n=12`) `+0,140` (`1,071`), Eksp. 3 (`n=9`) **`+0,533`** (`0,559`). Na 21 wspólnych
parach z policzalnym `Val CE` Eksperyment 3 obniżył błąd walidacyjny Studenta względem
Eksperymentu 2 i względem Nowej dwuetapowej w **16 z 21** par (`p = 0,065` i `p = 0,070`).
Na niezależnej pełnej walidacji GBDT Eksperyment 3 pokonał Starą w **21 z 24** par (`p < 0,0001`).

#### Paradoks nowej puli z Fazy 1: lepsza w 1. rundzie, ale utrata różnorodności

Na niezależnej kontroli (ziarno 46, runda 1) nowa pula (dynamiczny budżet + rozproszone
8192 min) wyraźnie wygrała ze starą w **każdej z 9 rodzin** (najlepszy kandydat `20/24`,
średnia top-5 i top-10 `23/24`; np. profil reakcji ceny `+0,0333` vs `+0,0243`, ADX
`+0,0186` vs `+0,0102`, Stochastic `+0,0252` vs `+0,0163`, Chaikin `+0,00124` vs `+0,00016`).

Jednak zwiększenie budżetu TPE dla profilu reakcji ceny (`21 → śr. 130` prób) i profilu
wolumenu (`39 → śr. 114` prób) na mniej zaszumionej próbce spowodowało silne zawężenie
8 najlepszych konfiguracji trafiających do puli — odchylenie standardowe parametrów w top-8
spadło **2× do 5×** względem starej puli (profil reakcji ceny: `short_half_life` do `21%`,
`medium_half_life` do `27%`, `long_half_life` do `31%`, `bin_size` do `59%`; profil wolumenu:
`short_half_life` do `44%`, `long_half_life` do `48%`, `neighbor_bins` do `44%`). W efekcie
po 1. rundzie selektor dobierał niemal identyczne warianty tego samego maksimum, co poprawiało
dopasowanie Studenta do okna wczesnego zatrzymania (`best_es_ce` `0,6788`/`0,6866` vs `0,6900`,
`es_pnl` `+85,9`/`+82,4` vs `+76,1`), ale pogarszało generalizację na miesiącach walidacji
(`Val CE` `0,874`/`0,883` vs `0,801` w Eksp. 3) i wywoływało częstsze skrajne straty.

Dodatkowo przebiegi `t34–t45` były pierwszymi 12 propozycjami TPE ze starego `meta8` (wybranymi
w wąskim obszarze parametrów: mediana `h_min = 628`, `tau = 0,0156`, wobec losowych `t09–t33`:
`h_min = 370`, `tau = 0,0012`, gdzie stara metoda na ziarnie 42 miała średni SQN `−0,534` wobec
`−0,244` na `t34–t45`). Mimo tej przewagi startowej starego study, samo przejście Fazy 2 na
rozproszone 24 576 min (Eksp. 3) wyrównało średni SQN starej metody i znacznie poprawiło
stabilność oraz błąd predykcji — głównym źródłem spadku SQN w `new_2stage` i `exp2` była utrata
różnorodności puli z Fazy 1 oraz pojedyncze przypadki nadmiernego handlu wybranego po ES PnL
(`corr(val_trades, SQN)` od `−0,47` do `−0,76`).

#### Odtworzenie i zasoby (eksperymenty 1–3)

Środowisko jak w poprzedniej sekcji (Windows, i7-13650HX, 64 GiB RAM, RTX 4060 Laptop 8 GB).
Obliczenia CPU uruchomiono w dwóch równoległych procesach (`workers=9`, `NUMBA_NUM_THREADS=6`,
`OMP/MKL/OPENBLAS=1`, `POLARS_MAX_THREADS=3`) po próbie kontrolnej dla `t34` (`NUMBA_NUM_THREADS=10`).
Studenci GPU liczyli się pojedynczo w `.worktrees/rl-hyperliquid-env/.venv-rl/Scripts/python.exe`.
Zapis diagnostyki CPU w `.cache/selector_replay/stage1_ablation_1`, wyników Studentów w
`data/results/trilevel/stage1_selector_ablation_1`.

```powershell
$env:TEMP="$pwd\.cache\tmp"; $env:TMP="$pwd\.cache\tmp"
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:POLARS_MAX_THREADS='3'
$env:NUMBA_NUM_THREADS='10'
.venv/Scripts/python.exe -u scripts/bench_stage1_selector_ablation.py --output stage1_ablation_1 --trials t34 --seeds 42 43 --workers 9 --probe-seed 46
$env:NUMBA_NUM_THREADS='6'
.venv/Scripts/python.exe -u scripts/bench_stage1_selector_ablation.py --output stage1_ablation_1 --trials t35 t36 t37 t38 t39 t40 --seeds 42 43 --workers 9 --probe-seed 46 --resume
.venv/Scripts/python.exe -u scripts/bench_stage1_selector_ablation.py --output stage1_ablation_1 --trials t41 t42 t43 t44 t45 --seeds 42 43 --workers 9 --probe-seed 46 --resume
.venv/Scripts/python.exe -u scripts/bench_stage1_ablation_students.py --ablation-dir stage1_ablation_1 --output stage1_selector_ablation_1 --variants exp2_new_full
.venv/Scripts/python.exe -u scripts/bench_stage1_ablation_students.py --ablation-dir stage1_ablation_1 --output stage1_selector_ablation_1 --variants exp3_old_pool_new_phase2
.venv/Scripts/python.exe scripts/report_stage1_selector_ablation.py
```

| Etap | Przebiegi | Czas całkowity | Mediana i zakres [s] | Szczyt RAM [GB] | Szczyt rezerwacji CUDA [GB] |
|---|---:|---:|---:|---:|---:|
| CPU ablacje (`t34` + 2 równoległe procesy `t35–t45`) | 24 pary | 319 s + max(3372 s, 3404 s) | 266,9 [113,0–609,2] | 11,52 | — |
| Studenci GPU — Eksperyment 2 (`exp2_new_full`) | 24 | 3071 s | 122,6 [78,9–228,6] | 26,29 | 12,83* |
| Studenci GPU — Eksperyment 3 (`exp3_old_pool_new_phase2`) | 24 | 2431 s | 98,7 [43,9–160,4] | 21,49 | 13,88* |

\* Skumulowane `torch.cuda.max_memory_reserved()` w jednym długotrwałym procesie PyTorch na
Windows WDDM (obejmuje współdzieloną pamięć systemową GPU dla największych modeli z ponad 400 kolumnami).

### Zróżnicowane top-8 w Fazie 1 (`D1`, `D2`) i audyt niestacjonarności Profilu reakcji ceny, 2026-12-21

Po zgodzie użytkownika sprawdzono bezparametrową selekcję zróżnicowanego top-8 z już
zapisanych historii 1024 ocen (`search.json` nowej Fazy 1, bez nowych wyszukiwań TPE):
moduł [`pool_diversity.py`](../src/trilevel_v1/featgen/pool_diversity.py) zachowuje
najlepszą konfigurację z TPE na miejscu 1, a kolejne 7 miejsc dobiera zachłannie przez
maksymalizację iloczynu `znormalizowana_jakość × minimalna_odległość_od_wybranych` w
kanonicznej przestrzeni parametrów rodziny (`D1`). Jako dodatkową kontrolę CPU policzono
również wybór top-8 wyłącznie z 32 losowych prób startowych (`D2`, bez TPE).

Obie pule poddano identycznym pełnym rundom Fazy 2 na 24 576 rozproszonych minutach
(zgodność bitowa punktów bazowych `base_probe_diff = 0,0` i `base_large_diff = 0,0` we
wszystkich 24 parach), a dla `D1` przeprowadzono pełne 24 przebiegi Studenta na GPU.

#### Wyniki CPU (`D1`, `D2`) i Studenta GPU (`D1`) na tle dotychczasowych wariantów

| Miara | Stara | Nowa 2-etap | Eksp. 2 (klony) | **D1 (zróżnicowane)** | Eksp. 3 (stara pula) | D2 (32 losowe, CPU) |
|---|---:|---:|---:|---:|---:|---:|
| Średnia / mediana zestawów (24) | 15,4 / 13,5 | 5,3 / 5,0 | 8,7 / 8,5 | 9,1 / 9,0 | 8,1 / 7,5 | 8,0 / 8,0 |
| Średnia / mediana kolumn (24) | 246 / 241,5 | 120 / 103,5 | 220 / 204,0 | 184 / 195,5 | 182 / 162,0 | 176 / 163,5 |
| Niezależny GBDT CE (ziarno 46) | 0,79740 | 0,77447 | 0,77479 | 0,77542 | **0,76331** | 0,77269 |
| Poprawa GBDT vs BASE25 (ziarno 46) | +3,72% | +6,30% | +6,27% | +6,40% | **+7,72%** | +6,51% |
| Dopuszczalni Studenci GPU | 23/24 | 23/24 | **24/24** | 23/24 | 21/24 | — |
| Średni SQN Studenta | −0,170 | −0,348 | −0,428 | −0,267 | **−0,169** | — |
| Mediana SQN Studenta | **+0,030** | −0,285 | −0,304 | −0,094 | −0,215 | — |
| Najgorszy SQN | −1,691 | −3,214 | −4,567 | −2,763 | **−1,115** | — |
| Średni PnL walidacji / mies. | −4,7 USDC | −6,5 USDC | −11,2 USDC | −5,9 USDC | **−3,1 USDC** | — |
| Rozrzut SQN między ziarnami (wszystkie pary) | 0,869 (n=11) | 1,016 (n=11) | 1,071 (n=12) | 0,772 (n=11) | **0,559** (n=9) | — |
| Błąd walidacji Studenta (Val CE) | 0,8134 (n=3) | 0,8744 (n=24) | 0,8826 (n=24) | 0,8923 (n=24) | **0,8008** (n=21) | — |
| Liczba miesięcy z eksplozją Val CE > 1,10 | — | 5 | 7 | 7 | **3** | — |

Usunięcie klonów w `D1` poprawiło średni i medianowy SQN względem wersji z klonami
(`−0,428 → −0,267`, mediana `−0,304 → −0,094`, w 20 wspólnych parach z Eksp. 3 remis
10/20 i mediana różnicy `+0,013`) oraz zmniejszyło liczbę kolumn (`220 → 184`) i rozrzut
między ziarnami (`1,071 → 0,772`), ale **nie zmniejszyło liczby eksplozji `Val CE > 1,10`** (7).

#### Odkrycie: niestacjonarny horyzont `all` w Profilu reakcji ceny (`profiles.py`)

Analiza wszystkich 96 przebiegów Studenta z zapisanym `Val CE` (`new2`, `exp2`, `exp3`, `d1`)
wykazała, że **100% (22 z 22) eksplozji `Val CE > 1,10` wystąpiło wyłącznie w przebiegach
zawierających Profil reakcji ceny (`RP`)**:

| Podzbiór (96 przebiegów: `new2`, `exp2`, `exp3`, `d1`) | Przebiegi | Średni Val CE | Mediana Val CE | Eksplozje `Val CE > 1,10` |
|---|---:|---:|---:|---:|
| Bez Profilu reakcji ceny (`no_RP`) | 25 | **0,7800** | **0,7704** | **0** (0/75 mies.) |
| Z Profilem reakcji ceny (`has_RP`) | 71 | 0,894 | 0,795 | **22** |

W podziale na warianty `no_RP` miało **0** eksplozji w każdym z nich (`new2` 6/24, `exp2` 4/24,
`exp3` 10/24, `d1` 5/24). Ponieważ nowy dynamiczny budżet zwiększył liczbę prób dla `RP` z 21
do średnio 130, selektor włączał `RP` w 18–20/24 przebiegów (wobec 14/24 w `exp3`).

Audyt kodu [`profiles.py`](../src/trilevel_v1/featgen/profiles.py) i dryfu czasowego wszystkich
9 rodzin ujawnił przyczynę matematyczną:
- W **Profilu wolumenu (`VP`)** wszystkie wyjścia są ilorazami (`log(buf/curr)`, `log(above/below)`,
  `curr/lsum`, `curr/lmax`), więc pozostają stacjonarne także dla horyzontu `all` (`decay = 1,0`).
- W **Profilu reakcji ceny (`RP`)** horyzont `all` (`decay = 1,0`, brak zapominania) wypisuje
  **surowe, nieznormalizowane sumy skumulowane** (`all_support_below`, `all_support_above`,
  `all_resistance_above`, `all_resistance_below`, `all_imbalance`), które rosną monotonicznie
  z wiekiem danych (`max |corr(czas)| = 0,752`, średnie przesunięcie w walidacji `+2,16σ`, maks.
  `+5,1σ`). Wszystkie pozostałe 8 rodzin są stacjonarne (`VP`: `0,233`, 7 wskaźników `0,000–0,073`).
- W `t35` ziarno 42 (`D1`, runda 1) aż `63%` zysku GBDT `RP` pochodziło z kolumn `all_*`
  (`+0,03540` łącznie vs `+0,01323` bez `all_*`). W `t38` ziarno 43 (`Eksp. 2`) same kolumny
  `all_*` miały wynik ujemny (`−0,00282`), lecz były dokładane razem z pozostałymi 21 kolumnami.

**Dowód przyczynowy na GPU (bez zmian innych cech ani ziarna):** usunięcie wyłącznie kolumn
`rp_*_all_*` z dwóch największych eksplozji `D1` natychmiast zlikwidowało zapaść:
- `t35`, ziarno 42 (`130 → 123` kolumny, −7): błąd 1. miesiąca `4,179 → 0,902`, **SQN `−2,763 → +0,404`**.
- `t38`, ziarno 43 (`261 → 240` kolumn, −21): błąd 3. miesiąca `2,839 → 0,979`, **SQN `−1,121 → +0,298`**.

Wykryto też lukę optymizmu (double-dipping) między Fazą 1 a Fazą 2: w `Eksp. 3` Faza 1
(bloki 128 min) i Faza 2 (rozproszone 4096 min) miały w ~91% rozłączne próbki walidacyjne
(luka między zyskiem Fazy 2 a niezależną kontrolą ziarna 46 wyniosła `−0,11%`), podczas gdy
w `D1` i `Eksp. 2` obie fazy dzieliły dokładnie te same 4096 minut walidacji (`+0,79%` i `+0,40%`).
Nie zmieniano jeszcze semantyki `rp-2.1` w `profiles.py` — wymaga to decyzji użytkownika.

#### Odtworzenie i zasoby (`D1`, `D2`)

```powershell
$env:TEMP="$pwd\.cache\tmp"; $env:TMP="$pwd\.cache\tmp"
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:POLARS_MAX_THREADS='3'; $env:NUMBA_NUM_THREADS='6'
.venv/Scripts/python.exe -u scripts/bench_stage1_diverse_pool.py --output stage1_diverse_pool_1 --trials t34 t35 t36 t37 t38 t39 --seeds 42 43 --workers 9 --probe-seed 46 --resume
.venv/Scripts/python.exe -u scripts/bench_stage1_diverse_pool.py --output stage1_diverse_pool_1 --trials t40 t41 t42 t43 t44 t45 --seeds 42 43 --workers 9 --probe-seed 46 --resume
.venv/Scripts/python.exe -u scripts/bench_stage1_ablation_students.py --ablation-dir stage1_diverse_pool_1 --output stage1_diverse_pool_students_1 --variants d1_diverse_mult
.venv/Scripts/python.exe scripts/report_stage1_diverse_pool.py
```

| Etap | Przebiegi | Czas całkowity | Mediana i zakres [s] | Szczyt RAM [GB] | Szczyt CUDA [GB] |
|---|---:|---:|---:|---:|---:|
| CPU ablacje `D1` + `D2` (2 równoległe procesy) | 24 pary | max(2800 s, 2559 s) | 207,7 [78,0–345,7] | 7,35 | — |
| Studenci GPU — `D1` (`d1_diverse_mult`) | 24 | 2892 s | 123,0 [71,8–154,3] | 13,38 | 6,29 |
| Kontrola GPU bez `rp_*_all_*` (`t35 s42`, `t38 s43`) | 2 | 232 s | — | — | RTX 4060 |

### Normalizacja horyzontu `all` w Profilu reakcji ceny (`rp-2.2` kandydat) vs usunięcie `all`, 2026-12-21

Zgodnie z decyzją użytkownika zbadano przyczynowe, stacjonarne normalizacje horyzontu `all`
(`decay = 1,0`) w Profilu reakcji ceny (`RP`) zamiast natychmiastowego usuwania tego horyzontu.
Kontrakt historyczny `rp-2.1` w [`profiles.py`](../src/trilevel_v1/featgen/profiles.py) pozostał
nietknięty; eksperymentalny wariant `rp-2.2` zaimplementowano w osobnym module
[`rp_norm.py`](../src/trilevel_v1/featgen/rp_norm.py) z testami zgodności
[`test_rp_norm.py`](../tests/test_rp_norm.py).

#### 1. Audyt stacjonarności i sygnału GBDT (7 kandydatów normalizacji)

Na 8 rzeczywistych konfiguracjach `RP` (okres dev bez holdoutu) zmierzono korelację z czasem
`max |corr(czas)|` oraz średnie przesunięcie walidacyjne `|z|` względem treningu w kolumnach 0–4
horyzontu `all`, a dla czołowych kandydatów niezależny sygnał GBDT (`seed 46`, pełna walidacja)
na 6 parach Oracle’ów z eksplozjami `D1`:

| Wariant normalizacji kolumn `all` (0–4) | `max \|corr(czas)\|` | F1 (VIII) `\|z\|` | F2 (IX) `\|z\|` | F3 (X) `\|z\|` | F3 p99,5 `\|z\|` | GBDT tylko 7 kol. `all` | GBDT pełne 28 kol. (vs 21 kol.) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw` (surowy `rp-2.1`) | 0,814 | 2,15 | 2,35 | 1,73 | 3,41 | −0,00616 | +0,03406 (+0,00756)* |
| `local_share` (udział lokalny w oknie) | 0,342 | **0,31** | **0,28** | **0,23** | 1,23 | −0,00510 | +0,02607 (−0,00044) |
| `per_minute` (średnia na minutę) | **0,333** | 0,68 | 0,34 | 0,35 | 1,27 | — | — |
| `global_share` (udział w łącznej masie) | 0,336 | 0,47 | **0,28** | 0,35 | **1,13** | +0,00242 | +0,02802 (+0,00151) |
| **`global_plus_local_imb`** (udział globalny + lokalna nierównowaga) | **0,336–0,342** | **0,31–0,47** | **0,28** | **0,23–0,35** | **1,13–1,23** | **+0,00425** | **+0,02822 (+0,00171)** |
| `active_bin_mean` | 0,520 | 1,16 | 0,98 | 0,64 | 2,03 | — | — |
| `active_bin_log1p` | 0,548 | 1,11 | 0,95 | 0,65 | 1,77 | — | — |
| `peak_norm` | 0,560 | 1,37 | 1,23 | 0,90 | 2,60 | — | — |
| `peak_log1p_local_imb` | 0,566 | 1,34 | 1,21 | 0,90 | 2,44 | — | — |

\* Wyższy wynik GBDT `raw` w 28 kolumnach pochodzi z przecieku indeksu czasu w treningu drzew.
Kontrola `no_all_21` (`short+medium+long`) osiągnęła `+0,02650`.

Zwycięski wariant **`global_plus_local_imb`** wymaga wyłącznie **1 dodatkowego skalara stanu**
(`total_mass: float64` — suma całej zakumulowanej masy wsparć i oporów do bieżącej minuty),
dzięki czemu jest w pełni przyczynowy, ściśle ograniczony i zgodny bitowo przy dzieleniu na chunki:
- `all_support_below`, `all_resistance_above`, `all_support_above`, `all_resistance_below` dzielone przez `total_mass + eps` (zakres `[0, 1]` — mierzy gęstość reakcji przy bieżącej cenie na tle całej historii);
- `all_imbalance` dzielone przez lokalną sumę `sb + ra + sa + rb + eps` (zakres `[−1, 1]` — mierzy kierunkową przewagę wsparć nad oporami w bieżącym oknie);
- `all_support_center_dist`, `all_resistance_center_dist` bez zmian (już względne odległości).

#### 2. Porównanie Studenta GPU na wszystkich 24 parach (`t34–t45`, ziarna 42 i 43)

Na zarchiwizowanych zestawach cech z `D1` uruchomiono kompletne 48 ocen Studenta GPU:
24 przebiegi dla `global_plus_local_imb` oraz 24 dla kontroli `no_all` (usunięte 7 kolumn
`rp_*_all_*`). W 5 z 24 przebiegów bez `RP` (`t39 s42/s43`, `t41 s42/s43`, `t45 s42`) macierz cech
jest bitowo identyczna z `D1`, więc wynik `D1` przejęto bezpośrednio; w pozostałych 19 parach
wykonano pełny trening 3 miesięcy na GPU RTX 4060.

| Miara (24 pary: `t34–t45`, ziarna 42 i 43) | Stara (bloki) | Eksp. 3 (stara pula + 24k) | D1 surowy (`rp-2.1`) | **D1 + RP znormalizowany (`global+local_imb`)** | D1 + RP bez `all` (`no_all`, 21 kol.) |
|---|---:|---:|---:|---:|---:|
| Dopuszczalni Studenci GPU | 23/24 | 21/24 | 23/24 | **24/24** | **24/24** |
| Dodatnie SQN | 12/23 (52%) | 7/21 (33%) | 9/23 (39%) | **14/24 (58%)** | 13/24 (54%) |
| Średni SQN (wszystkie dop.) | −0,170 | −0,169 | −0,267 | **−0,164** | −0,190 |
| Mediana SQN | +0,030 | −0,215 | −0,094 | +0,032 | **+0,065** |
| Najgorszy SQN | −1,691 | **−1,115** | −2,763 | −3,380 (`t40 s43`*) | −1,797 |
| Średni PnL walidacji / mies. (72 mies.) | −4,7 USDC | −3,1 USDC | −5,9 USDC | **+1,4 USDC (+100,0)** | −2,6 USDC (−186,4) |
| Średni błąd walidacji (`Val CE`) | 0,8134 (n=3) | 0,8008 (n=21) | 0,8923 | **0,7934** | 0,8111 |
| Mediana błędu walidacji (`Val CE`) | 0,8270 (n=3) | 0,7806 (n=21) | 0,7952 | **0,7701** | 0,7857 |
| Najlepszy błąd early-stopping (`ES CE`) | 0,6900 | **0,6858** | 0,6882 | 0,6869 | 0,6898 |
| Miesiące `Val CE > 1,10` (prawdziwe `> baza+0,05`) | — | 3 (3) | 7 (5) | **4 (2 — 0 z dryfu)** | 4 (2) |
| Rozrzut SQN między ziarnami (śr. / med.) | 0,869 / 0,536 (n=11) | **0,559 / 0,491** (n=9) | 0,772 / 0,528 (n=11) | 0,826 / 0,524 (n=12) | 0,730 / 0,809 (n=12) |
| Korelacja rankingu Oracle’ów (Spearman) | −0,236 | **+0,533** | +0,100 | −0,238 | +0,126 |

Porównania parowe na 19 parach zawierających `RP` (test Wilcoxona):
- **`RP znormalizowany` vs `D1 surowy`**: `Val CE 0,7940 vs 0,9189` (wygrane **16/19, `p = 0,0230`** — jedyna istotna statystycznie poprawa błędu predykcji; `no_all` vs `D1`: `0,8163 vs 0,9189`, 12/19, `p = 0,1819`). SQN `−0,156 vs −0,278` (mediana różnicy `+0,152`, wygrane 10/18).
- **`RP znormalizowany` vs `no_all`**: SQN `−0,148 vs −0,181` (różnica `+0,033`, wygrane 10/19), `Val CE 0,7940 vs 0,8163` (10/19), `Val PnL/mies. +3,00 vs −2,02 USDC` (łącznie `+100,0` vs `−186,4 USDC`).
- **`RP znormalizowany` vs `Eksp. 3`** (16 wspólnych par z `RP`): SQN `−0,128 vs −0,230`, mediana różnicy **`+0,239`**, wygrane **11/16** (`p = 0,1439`). Dla `no_all` vs `Eksp. 3`: `−0,238 vs −0,230`, mediana `−0,195`, wygrane 7/16.
- **`RP znormalizowany` vs `Stara`** (23 wspólne pary): wygrane **15/23**, mediana różnicy **`+0,185`** (w 19 parach z `RP`: 13/19). Dla `no_all` vs `Stara`: 11/23, mediana `−0,071`.

Szczegóły eksplozji i obserwacji odstających:
1. Wszystkie 6/6 miesięcy z dryfem `Val CE > 1,10` z `D1 surowy` zeszło poniżej `1,10` po normalizacji (`t35 s42 m1: 4,179 → 1,043`, `t38 s43 m3: 2,839 → 0,835`, `t35 s42 m3: 1,498 → 1,096`, `t40 s43 m3: 1,414 → 0,707`, `t44 s43 m3: 1,145 → 1,003`, `t42 s43 m1: 1,103 → 0,656`). W `no_all` miesiąc `t35 s42 m3` nadal skoczył do `1,767`.
2. Dwa miesiące `> baza+0,05` w `RP znormalizowany` (`t35 s43 m2: 1,490` przy `es_ce = 1,550`; `t36 s42 m3: 1,238` przy `es_ce = 1,224`) nie wynikały z dryfu cech, lecz z wyboru przeuczonego checkpointu przez kryterium PnL na zbiorze early-stopping.
3. \* Pojedyncza skrajna strata `t40 s43` (`SQN = −3,380`) miała dobry błąd predykcji (`Val CE = 0,7741`, lepiej niż `0,9188` w `D1 surowy`), ale niski próg `theta = 0,4` w miesiącu 2 wygenerował 141 zamknięć i `−142,5 USDC` (w tym `59 USDC` prowizji). Bez tej jednej pary `RP znormalizowany` ma średni SQN `−0,024` (mediana `+0,038`), a rozrzut między ziarnami (n=11 bez `t40`) spada do `0,547` (mediana `0,478` vs `0,716` / `0,771` dla `no_all`).
4. **Ograniczenie tego testu:** zamiana `all` była wykonana *post-hoc* na zestawach cech wybranych wcześniej pod surowym `rp-2.1` oraz ze wspólną próbką walidacyjną Fazy 1 i Fazy 2 (w przeciwieństwie do `Eksp. 3`, który zachował najwyższą korelację rankingu Oracle’ów `+0,533` dzięki ~91% rozłącznej walidacji między fazami).

#### 3. Odtworzenie i zasoby (`rp_norm` vs `no_all`)

```powershell
$env:TEMP="$pwd\.cache\tmp"; $env:TMP="$pwd\.cache\tmp"
.venv/Scripts/python.exe -u scripts/bench_stage1_rp_norm.py --modes global_plus_local_imb --pairs t35_42 t38_43 t40_43 t42_43 t44_42 t44_43
.venv/Scripts/python.exe -u scripts/bench_stage1_rp_norm.py --modes global_plus_local_imb
.venv/Scripts/python.exe -u scripts/bench_stage1_rp_norm.py --modes no_all
.venv/Scripts/python.exe scripts/report_stage1_rp_norm.py
.venv/Scripts/python.exe -m pytest tests/test_rp_norm.py tests/test_pool_diversity.py tests/test_stage1_selector_ablation.py tests/test_stage1_selector_pairs.py tests/test_selector_sampling.py tests/test_selector_decisions.py tests/test_perf_policy.py --basetemp=.cache/pytest_tmp -v
```

| Etap (RTX 4060 Laptop 8 GB, `rp_norm.py`) | Świeże / łącznie | Suma czasu [s] | Mediana i zakres [s] | Szczyt RAM [GB] | Szczyt CUDA [GB] |
|---|---:|---:|---:|---:|---:|
| Studenci GPU — `D1 + global_plus_local_imb` | 19 / 24 (5 reuse) | 1802,6 | 95,3 [71,8–117,6] | 13,38 | 6,29 |
| Studenci GPU — `D1 + no_all` (21 kol.) | 19 / 24 (5 reuse) | 1753,2 | 90,1 [72,1–120,9] | 12,91 | 5,98 |

### Zintegrowany kandydat Etapu 1 v2 (`stage1_v2_rp22_1`, pełne 24 przebiegi od zera), 2026-12-21

Po zatwierdzeniu przez użytkownika przyjęcia **`rp-2.2`** (`global_plus_local_imb`) i uruchomienia
**Wariantu A** zaimplementowano jednoprzebiegowy kernel [`ReactionBatchV2`](../src/trilevel_v1/featgen/rp_norm.py)
(zgodny bitowo z `rp-2.1` w horyzontach `short`/`medium`/`long`, z przyczynową normalizacją `all`,
z szybkością `26,1 ms` vs `27,1 ms` w `rp-2.1` na 100 tys. minut / 10 tys. wybranych wierszy) oraz
zintegrowany silnik [`stage1_v2.py`](../src/trilevel_v1/featgen/stage1_v2.py) łączący:
1. **`rp-2.2`** od początku Fazy 1 (osobna przestrzeń kluczy `rp4-3.1(rp-2.2)` — zero kolizji z `rp-2.1`),
2. **dynamiczny budżet 1024 prób** (`40` startowych = `32` losowe + `8` TPE, fale po `8` dla top-5 rodzin),
3. **zróżnicowane top-8 (`D1`, `diverse_top`, `alpha = 1,0`)** w przestrzeni parametrów rodziny,
4. **w 100% rozłączne próbki walidacyjne między Fazą 1 a Fazą 2** (`4096` rozproszonych minut w Fazie 1 i `4096` rozłącznych rozproszonych minut w Fazie 2 na każdy miesiąc, `overlap = 0` w każdym foldzie),
5. **pełne rundy Fazy 2 na 24 576 rozproszonych minutach** (wszyscy kandydaci z puli, bez obcięcia do 16 finalistów).

Wszystkie 24 przebiegi (`t34–t45`, ziarna 42 i 43) — pełna selekcja CPU + trening Studenta GPU +
replay `hlsim` — wykonały się bezbłędnie w **1 h 14 min 7 s** (`24/24`, 2 równoległe procesy z
blokadą GPU, commit kodu `4946b2e`). Wszystkie zamrożone moduły v5/v8 pozostały nietknięte.

#### 1. Zbiorcze porównanie 6 wariantów na 24 parach (`t34–t45`, ziarna 42 i 43)

| Miara | Stara (bloki) | Nowa 2-etap (`rp-2.1`) | Eksp. 3 (stara pula + 24 576) | D1 surowy (`rp-2.1`) | D1 + `rp-2.2` (post-hoc) | **Stage-1 v2 (pełny od zera)** |
|---|---:|---:|---:|---:|---:|---:|
| Czas selekcji (22 pary bez snu) śr. / med. | 372,4 / 349,6 s | 232,5 / 225,1 s | — | — | — | **242,5 / 225,8 s (−34,9%)** |
| Zestawy / kolumny (śr. / med.) | 15,4 / 246 | 5,3 / 120 | 8,1 / 182 | 9,1 / 184 | 9,1 / 184 | **7,5 / 154 (med. 118)** |
| Niezależny GBDT CE (`seed 46`, pełna wal.) | 0,79740 | 0,77447 | 0,76331 | 0,77542 | — | **0,75348** |
| Poprawa GBDT vs `BASE25` (`seed 46`) | +3,72% | +6,30% | +7,72% | +6,40% | — | **+8,83%** (luka opt. +0,47%) |
| Dopuszczalni Studenci GPU | 23/24 | 23/24 | 21/24 | 23/24 | **24/24** | **24/24** |
| Najlepszy błąd early-stopping (`ES CE`) | 0,6900 | 0,6842 | 0,6858 | 0,6882 | 0,6869 | **0,6765** |
| Średni błąd walidacji Studenta (`Val CE`) | 0,8134 (n=3) | 0,8744 | 0,8008 (n=21) | 0,8923 | 0,7934 | **0,7827** (`p=0,0425` vs D1) |
| Miesiące `Val CE > 1,10` (z dryfu OOD) | — | 5 (5) | 3 (3) | 7 (5) | 4 (0) | **1 (0 z dryfu)** |
| Średni SQN (wszystkie dop.) / wspólne 23 vs Stara | −0,170 | −0,348 | −0,169 | −0,267 | **−0,164** | −0,212 / **−0,162** (13/23 vs Stara) |
| Średni SQN (wspólne 8 Oracle’ów) | −0,134 | −0,553 | −0,138 | −0,206 | −0,228 | **−0,108** |
| Rozrzut SQN (wszystkie / wspólne 8) | 0,869 / 0,891 | 1,016 / 1,141 | 0,559 / 0,512 | 0,772 / 0,937 | 0,826 / 1,036 | **0,573 (n=12) / 0,378 (n=8)** |
| **Korelacja rankingu Oracle’ów (wszystkie / wsp. 8)** | −0,236 / −0,119 | +0,227 / +0,190 | +0,533 (n=9) / +0,786 | +0,100 / −0,119 | −0,238 / −0,167 | **`+0,643` (n=12) / `+0,810` (n=8)** |

Najważniejsze obserwacje:
- **Skok powtarzalności rankingu Oracle’ów:** korelacja Spearmana między ziarnami wzrosła z `−0,236` w Starej metodzie do **`+0,643` na pełnych 12 Oracle’ach** (`24/24` dopuszczalne) oraz z `−0,119` do **`+0,810` na wspólnych 8 Oracle’ach** przy **2,4× mniejszym rozrzucie SQN** (`0,378` vs `0,891`).
- **Rekordowa jakość cech i predykcji:** niezależny GBDT (`seed 46`) poprawił się z `+3,72%` (`Stara`) i `+7,72%` (`Eksp. 3`) do **`+8,83%` ponad `BASE25`** (`CE = 0,75348`), a Student GPU osiągnął najniższy średni `Val CE = 0,7827` (istotnie lepszy od `D1 surowy`, `16/24`, `p = 0,0425`) i `ES CE = 0,6765` przy **0/72 eksplozjach dryfu** (jedyny miesiąc `> 1,10` to `t43 s43 m1 = 1,509`, gdzie już `es_ce = 1,445` przy `es_min = 0,470`).
- **Wyraźna separacja dobrych i słabych Oracle’ów:** czołowe 4 Oracle’e (`t40 +0,426`, `t37 +0,403`, `t36 +0,375`, `t38 +0,306`) były dodatnie na obu ziarnach i wypracowały średnio **`+29,3 USDC / miesiąc`** (`+702,5 USDC` łącznie w 24 miesiącach). Dwa najsłabsze (`t34 −1,149`, `t43 −1,181`) były spójnie ujemne na obu ziarnach (`−835,1 USDC` łącznie), co odpowiada za ujemną średnią PnL po całej dwunastce (`−7,7 USDC / mies.`).
- **Profil reakcji ceny (`rp-2.2`):** dynamiczny budżet przydzielił `RP` średnio `130,7` prób (`80–176`), a Faza 2 przyjęła go w **20/24 przebiegach** (średnio `1,79` zestawu/przebieg — najczęściej ze wszystkich 9 rodzin) przy 0 eksplozjach dryfu.

#### 2. Odtworzenie, czasy i zasoby (`stage1_v2_rp22_1`)

```powershell
$env:PYTHONPATH="src"; $env:TEMP="$pwd\.cache\tmp"; $env:TMP="$pwd\.cache\tmp"
.venv/Scripts/python.exe -m pytest tests/test_stage1_v2.py tests/test_rp_norm.py tests/test_featgen_state.py tests/test_perf_policy.py --basetemp=.cache/pytest_tmp -v
.venv/Scripts/python.exe -m trilevel_v1.extopt.stage1_v2_runner --check
.venv/Scripts/python.exe -u -m trilevel_v1.extopt.stage1_v2_runner --start
.venv/Scripts/python.exe scripts/report_stage1_v2_rp22.py
```

| Etap (`stage1_v2_rp22_1`, i7-13650HX + RTX 4060 8 GB, 2 równoległe procesy) | Przebiegi | Czas całkowity | Mediana i zakres [s] | Szczyt RAM [GB] | Szczyt CUDA [GB] |
|---|---:|---:|---:|---:|---:|
| Pełna kolejka: selekcja CPU + Studenci GPU + replay `hlsim` | 24 / 24 | 4447 s (1h 14m) | — | 15,13 (med. 7,66) | 4,51 (med. 1,87) |
| W tym selekcja CPU (Faza 1 + setup + pełna Faza 2) | 24 | śr. 242,5 s | 225,8 [166,6–400,4] | — | — |
| Rozbicie selekcji: Faza 1 / Setup / Rundy Fazy 2 | 24 | śr. 164,9 / 12,2 / 65,4 s | med. 164,6 / — / 43,5 s | — | — |
| Niezależna kontrola GBDT (`seed 46`, pełna walidacja) | 24 | 420,9 s | — | — | — |

### Benchmark statystycznych reguł wyboru ES (`bench_es_rules.py`, 67 przebiegów / 201 foldów), 2026-12-23

Pomiar na zapisanych wyborach cech `trilevel_meta_v9` (`rp-2.2`, i7-13650HX + RTX 4060 Laptop 8 GB, commit `ac5b0ad`, `.venv-rl`, cache poza `C:` w `.cache/es_rule_bench/`):
- **Zakres:** `67` przebiegów (`47` `final7` + `20` `indep10`, `201` foldów, `17` niezależnych Oracle’ów, ~`15 000` par `(checkpoint, θ)` na ES i walidacji). Trening GPU zrównoleglony potokowo z 12-wątkowym replayem CPU `hlsim` (`ThreadPoolExecutor(1)`).
- **Weryfikacja zgodności:** `67 / 67` przebiegów (`201 / 201` foldów) odtworzyło oryginalne wyniki `meta9` **bitowo dokładnie** (`orig == new`, różnica `0,0`).
- **Wynik główny (łączne 67 przebiegów / 201 foldów):**
  - Obecna reguła (`all + es_sqn + cl >= 1`): `65/67` dop., `SQN_pen = +0,081` (med. `+0,246`), `PnL = +14,3 USDC/m`, `Val CE = 0,845`, `seedSD = 0,603`, replay `7,1/7,1 (100%)` checkpointów.
  - **`ce_1se + sharpe_h + cl >= 2`**: **`67/67` (100%)**, **`SQN = +0,333`** (`+0,372` `final7` / `+0,240` `indep10`, med. `+0,372`, `Δ = +0,252`, `95% CI [+0,120, +0,387]`, Wilcoxon `p = 0,0010`), **`PnL = +25,0 USDC/m`**, **`Val CE = 0,775`**, **`seedSD = 0,363` (−40%)**, replay **`3,3/7,1 (46%)` checkpointów (~2,2× mniej replayu ES)**.
  - **`no_patience + log_growth + cl >= 2`**: **`67/67` (100%)**, **`SQN = +0,301`** (`+0,302` `final7` / `+0,297` `indep10`, `Δ = +0,219`, `p = 0,0050`, poprawa **`15/17` Oracle’ów**), `PnL = +24,9 USDC/m`, `seedSD = 0,368`, replay `4,1/7,1 (57%)` checkpointów.
- **Odtworzenie:** `python scripts/bench_es_rules.py --panel all` oraz `python scripts/bench_es_rules.py --eval`.

### Etap 2 (`nets2`) — rzeczywisty benchmark GPU RTX 4060, strażnik VRAM WDDM i wsadowy replay, 2026-12-23

Pomiar na rzeczywistych danych `meta9` (`t60 s49`, `F = 144`, `rp-2.2`, `exec_model = "curve"`, reguła ES `ce_1se + sharpe_h + cl >= 2`), sprzęt: i7-13650HX + NVIDIA RTX 4060 Laptop 8 GB VRAM, PyTorch `2.14.1+cu130` z natywnym `torch.compile` (Triton 3.9, `bf16`, cache wyłącznie w `.cache/`). Skrypt: [scripts/bench_nets2_stage2.py](../scripts/bench_nets2_stage2.py), zapisy: [reports/nets2_stage2_gpu_smoke.json](../reports/nets2_stage2_gpu_smoke.json), [reports/nets2_stage2_rung2_gru.json](../reports/nets2_stage2_rung2_gru.json), [reports/nets2_stage2_rung2_xlstm_v2.json](../reports/nets2_stage2_rung2_xlstm_v2.json).

#### 1. Wszystkie 8 kanonicznych architektur — Rung 1 Fold 1 (`E = 3` ziarna `[60, 61, 62]`, `keep_scores=False`)

| Architektura | Opis | Param. / czł. | `torch.compile` | Czas F1 [s] | Szczyt VRAM [GB] | Spadek CE F1 (`3s`) |
|---|---|---:|:---:|---:|---:|---:|
| `ref_xlstm_w32` | `W32/1m d128 [mlstm, slstm] -> last` | 653 971 | Tak | 187,7 | 6,29 | **+14,87%** |
| `ref_gru_w16` | `W16/1m d128 [gru] -> last` | 151 555 | Nie (cuDNN) | **13,9** | **1,47** | **+14,80%** |
| `ref_convnext_tsmixer_w32` | `W32/1m d128 [(conv+tsmixer:sum)×2] -> mean` | 254 147 | Tak | 104,4 | 3,62 | +9,62% |
| `ref_hybrid_mamba2_attn_w32` | `W32/1m d128 [(mamba2+attn:gate)×2] -> attn` | 635 971 | Tak | 158,1 | 4,50 | +3,90% |
| `ref_rope_attn_w32` | `W32/1m d128 [attn, attn] -> attn` | 382 723 | Tak | 86,5 | 3,22 | +2,98% |
| `ref_patchtst_w64` | `W64/p4 d128 [attn, attn] -> mean` | 439 939 | Tak | 51,8 | 2,00 | +1,40% |
| `ref_lru_conv_w32` | `W32/1m d128 [(lru+conv:sum)×2] -> last` | 317 571 | Tak | 136,4 | 3,62 | +0,12% |
| `ref_mamba2_w32` | `W32/1m d128 [mamba2, mamba2] -> last` | 470 723 | Tak | 142,6 | 4,48 | −2,70% |

Wszystkie 8 rodzin (łącznie z Mamba-2, LRU, mLSTM/sLSTM, RoPE, PatchTST, ConvNeXt, TSMixer i hybrydami) zadziałały poprawnie na RTX 4060 w trybie `torch.compile` (poza cuDNN GRU w eager).

#### 2. Wąskie gardła wykryte w Rung 2 (`E = 6`) i porównanie przed / po

Pierwszy pomiar Rung 2 (`E = 6`, `ref_xlstm_w32`, 3 foldy + replay `hlsim`) ujawnił dwa silne wąskie gardła na Windows 11 + RTX 4060 8 GB:
1. **Cichy spillover WDDM na RAM po PCIe:** alokacja `12,22 GB` na karcie 8 GB nie rzuciła `torch.OutOfMemoryError`, tylko spowolniła trening ~6,5× (`2228,8 s` dla 3 foldów). **Poprawka:** `ensure_vram_guard(fraction=0.85)` (`torch.cuda.set_per_process_memory_fraction(0.85)`) ogranicza alokator PyTorch do ~`6,8 GB` fizycznego GDDR6, dzięki czemu OOM uruchamia automatyczny microbatching (`512 → 256`) z zachowaniem kompilacji Triton, a `predict()` skaluje partię ewaluacji do `max(256, 4096 // E)`.
2. **14 osobnych pętli `replay_many` na fold (`6` członków + `1` zespół × `ES`/`Val`):** narzut 20–44 tys. kroków w Pythonie dawał `120,7 s/fold` (`362,2 s` za 3 foldy). **Poprawka:** `_score_fold_batched` + `_replay_selected_pairs` (`meta5_pnl.trades_of`) łączą cały fold w dokładnie **2 wywołania `hlsim`** (`1` ES + `1` Val) z bitowo identycznym wynikiem (test `test_score_fold_batched_exact_parity_with_per_member`).

| Pomiar Rung 2 (`E = 6`, 3 foldy, `t60 s49`, `ce_1se + sharpe_h + cl>=2`) | Czas całk. [s] | Trening 3f [s] | Replay 3f [s] | Szczyt VRAM [GB] | SQN (`6s`, dop.) | `EnsSQN` (`EnsPnL`) |
|---|---:|---:|---:|---:|---:|---:|
| `ref_xlstm_w32` **przed** (spillover WDDM + 14 wywołań `hlsim`) | 2598,6 | 2228,8 | 362,2 | 12,217 | +0,245 (6/6) | −0,134 (−8,5) |
| `ref_xlstm_w32` **po** (strażnik VRAM `0,85` + wsadowy replay `2` wyw.) | **445,6 (5,83×)** | **344,4 (6,47×)** | **92,6 (3,91×)** | **3,086 (4,0×)** | +0,184 (6/6, 6/6 +) | +0,087 (+9,0) |
| `ref_gru_w16` **po** (punkt odniesienia Stage-1 na `E = 6`) | **170,5** | 69,3 | 93,9 | **0,906** | **+0,477 (6/6, 6/6 +)** | **+0,620 (+47,2)** |

Uwaga merytoryczna do `ref_xlstm_w32` przed vs po: przy `dropout > 0` automatyczne zmniejszenie microbatcha (`512 → 256`) zmienia kształt tensora masek dropoutu (zachowując dokładnie tę samą wartość oczekiwaną gradientu), stąd drobne różnice między dwoma losowymi realizacjami dropoutu (`+0,245` vs `+0,184`, przy `6/6` dodatnich ziaren i wzroście 3-foldowego CE drop z `+0,45%` do `+1,69%`). Testy regresji i polityki: `pytest tests/test_nets2_stage2.py tests/test_nets2.py tests/test_perf_policy.py` — **46/46 zaliczone**.

#### 3. Pełne study produkcyjne Etapu 2: `nets2_stage2_t105_v1` (`128/128` architektur, 2026-12-23/24)

Pomiar pełnego study ([configs/nets2_stage2_t105_v1.json](../configs/nets2_stage2_t105_v1.json), commit `7873d31`, `F = 468` cech z `meta9/t105 s53`, i7-13650HX + RTX 4060 Laptop 8 GB):
- **Czas całkowity (`128/128` architektur, dwa przydziały `64 + 64`):** **`7 h 15 min 45 s`** (`4 h 15 min 43 s` dla `n000–n063` + `3 h 00 min 02 s` dla `n064–n127`; suma czasów samych prób `6,11 h`, reszta to narzut startu/kompilacji; `74` przycięte po Foldzie 1 przez ASHA, `36` pełne Rung 1, `18` pełne Rung 2 na `E = 6` + wsadowy replay `hlsim`).
- **Stabilność pamięci i obliczeń:** **`0/128` błędów OOM i `0/128` NaN** w całym zakresie rozmiarów (`56 tys. – 2,33 mln` parametrów/członka, okna `W4–W128`, `F = 468` = `1,51 GB` dla samego tensora `X`); szczyt VRAM **`7,134 GB`** (mediana **`2,212 GB`**, p90 **`4,704 GB`**), bez spilloveru WDDM na RAM.
- **Wyniki czołówki Rung 2 (`6` świeżych ziaren `60–65`):** `18/18` dodatnich, `104/108` (`96,3%`) pojedynczych ziaren dodatnich; lider SQN `n005` (`+0,746`, `EnsSQN +0,845`, `489 s`, `3,07 GB`, `359k` param.), lider zespołu `n033` (`EnsSQN +0,859`, `+70,2 USDC/m`, CE `+11,42%`, `597 s`, `3,50 GB`, `178k` param.), lider 6-seedowego CE `n044` (`+11,67%`, `351 s`, `3,89 GB`), najniższy rozrzut `n016` (`SQN +0,669`, `sd = 0,075`, `5,70 GB`).
- **Znalezisko merytoryczne (diagnostyka po `128/128`):** `best_ce_score` w `src/trilevel_v1/nets2/asha.py` (linie 63–69) porównywało 1-foldowy `fold1_ce_drop` (mediana `+12,30%` na odrzuconych `PRUNED_FOLD1`) z 3-foldowym `rung1/2_ce_drop` (mediana `+8,83%`), przez co `102/105` rodziców ewolucji pochodziło z `PRUNED_FOLD1` (szczegóły w [docs/nets2_stage2_plan.md](nets2_stage2_plan.md) §4 i §6); naprawione w `nets2_asha-1.1` (commit `0930f21`).

#### 4. Weryfikacja GPU RTX 4060 rozszerzonej przestrzeni Etapu 2 (`nets2-1.1` / `nets2_space-2.0`, 2026-12-26)

Pomiar smoke na rzeczywistej karcie NVIDIA RTX 4060 Laptop 8 GB (`PyTorch 2.14.1+cu130`, `torch.compile` + Triton 3.9, `bf16`, `E = 6` ziaren naraz, `F = 468` cech, syntetyczne okno `N = 4500`, 1 epoka + predykcja ES/Val/keep; test jednostkowy: `50/50` zaliczonych w `13,2 s`):

| Wariant (`E = 6`, `F = 468`) | Tokeny `T` | Param. / czł. | `mb` | Szczyt VRAM [GB] | Czas z kompilacją [s] | Uwagi |
|---|---:|---:|---:|---:|---:|---|
| `W1024/p32` piramida `d[48→96→64]` + `RevIN` + `fd` + `ns` + `dp` + `EMA` (**przed** pre-cap `mb`) | 32 | 219,2k | 128 | 6,55 | 445,7 | 2× OOM w kroku 0 → 3× zimna rekompilacja Triton |
| Ten sam `W1024/p32` (**po** pre-cap `mb` w `train.py`, limit `750 MB` na tensor wejściowy) | 32 | 219,2k | 64 | **2,31 (2,84× mniej)** | **156,3 (2,85× szybciej)** | `0` OOM, 1× kompilacja Triton, `finite=True` |
| `W512/ms4+32` (`LRU+Mamba2`) + `RevIN` + `fd` + `EMA` (`z=64`) | 48 | 292,2k | 256 | 3,35 | 151,0 | `finite=True` |
| `W128/1m` (`LRU+Mamba2`, odblokowane równoległe skany `T = 128`) | 128 | 125,1k | 512 | 4,05 | 103,7 | `finite=True` |
| `W1024/p16` (`mLSTM+Attn:gate`, `T = 64`, `EMA`) | 64 | 243,5k | 256 | 4,15 | 95,4 | `finite=True` |

Optymalizacja pre-cap `mb` w `train.py` (ograniczenie początkowego `E·mb·W·F·4 ≤ 750 MB` przed pierwszą kompilacją Triton) nie zmienia `mb` dla krótkich okien `W ≤ 64` (pełna zgodność z `v1`), a dla skrajnych okien `W = 1024` przyspiesza zimny start **`2,85×`** i zmniejsza szczyt VRAM **`2,84×`** z zachowaniem identycznego efektywnego rozmiaru partii `B`.

#### 5. Drugie study produkcyjne Etapu 2: `nets2_stage2_t105_v2` (`64/64` architektur, 2026-12-26)

Pomiar pełnego study ([configs/nets2_stage2_t105_v2.json](../configs/nets2_stage2_t105_v2.json), commit `02b558d`, `F = 468` cech z `meta9/t105 s53`, rozszerzona przestrzeń `nets2_space-2.0` + naprawiona ewolucja `nets2_asha-1.1`, i7-13650HX + RTX 4060 Laptop 8 GB):
- **Czas całkowity (`64/64` architektur):** **`5 h 50 min 07 s`** (suma czasów prób `18 830,9 s = 5,23 h`; `23` przycięte po Foldzie 1 przez ASHA, `27` pełne Rung 1, `14` pełne Rung 2 na `E = 6` + wsadowy replay `hlsim`).
- **Stabilność pamięci i obliczeń:** **`0/64` błędów OOM i `0/64` NaN** (łącznie **`0/192` błędów** przez całe `v1 + v2`!); szczyt VRAM **`5,705 GB`** (jeszcze niżej niż w `v1` `7,134 GB` dzięki pre-cap `mb`), mediana **`2,692 GB`**, p90 **`4,109 GB`**.
- **Weryfikacja naprawy ewolucji:** `0/44` rodziców z `PRUNED_FOLD1` (`28` `COMPLETE_RUNG2`, `16` `COMPLETE_RUNG1`); nowy rekord 6-seedowego CE `n049 +11,98%` (`W16/ms1+4`, `293k`, `4,50 GB`); liderzy SQN/zespołu po 12 niezależnych ziarnach (`60–71`): `v1:n005 / v2:n000` (`LRU+Conv`, SQN `+0,730`, `12/12+`) i `v1:n000 / v2:n002` (`GRU`, `EnsSQN +0,756`, `12/12+`, `sd = 0,163`).

### Etap 3 (PPO z zamrożonym enkoderem `LRU+Conv`) — pilot diagnostyczny, 2026-12-27

Pomiar pilota diagnostycznego ([configs/ppo_stage3_t105_lruconv_pilot_v1.json](../configs/ppo_stage3_t105_lruconv_pilot_v1.json), `src/trilevel_v1/nets2/ppo_stage3.py` + `FrozenHeadPolicyNet`, commit `8192670`, i7-13650HX + NVIDIA RTX 4060 Laptop 8 GB, `.venv-rl`, `hlsim.HlStepper` + `exec_model = "curve"`):
- **Jednorazowe zamrożenie enkodera `LRU+Conv` (`E = 6` ziaren `60–65`, pełny wycinek `Z_sig` o wymiarze `140`):**
  - Fold 1: `170,4 s` (`train 96,8 s`, `2,82 GB` VRAM, `Z = (759 672, 140)`, błąd zgodności `max |Δz| = 9,5e-7`, `max |Δp| = 1,2e-7`, `CE_drop = +17,19%`).
  - Fold 2: `148,5 s` (`train 71,1 s`, `2,90 GB` VRAM, `Z = (802 872, 140)`, błąd `9,5e-7 / 1,2e-7`, `CE_drop = +8,45%`).
  - Fold 3: `199,7 s` (`train 118,7 s`, `2,99 GB` VRAM, `Z = (847 511, 140)`, błąd `1,4e-6 / 6,0e-8`, `CE_drop = +4,08%`).
  - Zapis atomowy kompresowany przez `hlhist.array_cache.write_npz` (`~250–300 MB/fold`).
- **Trening PPO `FrozenHeadPolicyNet` (`L = 1`, `128×2 SiLU`, `E = 3` seedy `[80, 81, 82]` jednocześnie, `6 021 120` decyzji/seed = `18,06 mln` decyzji/zadanie):**
  - **Czas treningu jednego zadania (`3` seedy × `6,02M`):** **`146,9 – 163,6 s` (`~2,5 min`, mediana `148,8 s`)** — z czego ok. `~74 s` zbieranie `hlsim.HlStepper` (`12` wątków) i `~74 s` aktualizacje PPO na RTX 4060 (`torch.compile` + `bf16`, `0,637 – 0,723 GB` VRAM!). Pierwszy 1M (z kompilacją Triton): `44,1 s`; kolejne po rozgrzaniu: **`23,2 – 25,5 s / 1 mln decyzji na 3 seedy naraz` (~`124 tys. decyzji/s` łącznie)**.
  - **Wsadowy replay ewaluacji (`18` checkpointów naraz na ES + wybrane na Val):** **`45,6 – 53,9 s`** (gdy aktywny handel na F1 `ent0.05` + Val: `149,2 s`).
  - **Cały 9-zadaniowy pilot (`162,6 mln` decyzji PPO + ewaluacje + enkoder F3):** **`35 min 32 s`**, `0/9` błędów OOM/NaN.
- **Znalezisko merytoryczne (diagnostyka wyniku `0/3` dopuszczalnych — ucieczka w FLAT):** szczegóły i pomiary przyczyn (`$167 410/h` prowizji na losowym starcie przy `24,1×` zapadce dźwigni, epizod `60 min` vs `694 min` Oracle’a, ujemna entropia `Beta` w `HybridActionDist.entropy()`) w [docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §4.
- **Odtworzenie:** `python -m trilevel_v1.nets2.ppo_stage3 --config configs/ppo_stage3_t105_lruconv_pilot_v1.json --run` oraz `pytest tests/test_nets2_stage2.py tests/test_perf_policy.py` (`20/20` zaliczonych).

### Etap 3 (PPO v2 — 14-dniowe ciągłe rynki, `normalized_detached`, krok 0 `~2×`), 2026-12-27

Pomiar pilota v2 ([configs/ppo_stage3_t105_lruconv_pilot_v2.json](../configs/ppo_stage3_t105_lruconv_pilot_v2.json), commit `8676416`, `B = 256`, `H = 240`, `episode_days = 14`, i7-13650HX + RTX 4060 8 GB, `.venv-rl`, `55/55` testów `pytest`):
- **Scalanie gotowych fragmentów `curve` w pamięci (`load_fold_continuous_markets`, pomijanie kolumn arkusza i `tr_block/oid`):** Fold 1 (`65` fragm.) `5,3 s`, Fold 2 (`70` fragm.) `6,0 s`, Fold 3 (`74` fragm.) `~6 s`; szczyt RSS procesu `~7,4 GB` RAM (współdzielone przez Rust `Arc<Market>` między wszystkimi seedami i wariantami folda), `0` zapisów na dysk, `0` przeładowań rynku podczas treningu.
- **Trening PPO (`E = 3` seedy × `6,02M` = `18,06 mln` decyzji/zadanie, `B = 256`, `H = 240`):** **`225,7 – 294,5 s`** (mediana `255,7 s`, po rozgrzaniu `~42–45 s / 1M decyzji` na 3 seedy naraz), szczyt VRAM **`0,620 – 0,666 GB`**, wsadowa ewaluacja ES `52,0 – 56,5 s` (`171,7 s` z aktywnym Val). Całe `9/9` zadań (`162,6 mln` decyzji): **`48 min 59 s`**, `0` błędów.
- **Efekt inicjalizacji kroku 0 (61 440 minut-kont, porównanie przed/po):** prowizje **`$167 410 → $4 353` (−38,5×)**, średnia dźwignia **`24,1× → 2,34×`**, `episodes_done` po 4h **`1024 → 0`** (brak sztucznych resetów co 60 min). Wyniki merytoryczne w [docs/ppo_stage3_plan.md](ppo_stage3_plan.md) §5.

### Etap 3 (wspólne study PPO — 5 rodzin sekwencyjnych, optymalizacja i benchmark RTX 4060), 2026-12-28

Pomiar na rzeczywistej karcie NVIDIA RTX 4060 Laptop 8 GB (`PyTorch 2.14.1+cu130`, Triton 3.9, `bf16`, `.venv-rl`, realne dane Foldu 1 `fold1_sig.npz` + ciągły 14-dniowy rynek `hlsim`, `E = 3` równoległe seedy `[90, 91, 92]`, skrypt [scripts/bench_ppo_stage3_families.py](../scripts/bench_ppo_stage3_families.py), surowe wyniki: `reports/bench_ppo_stage3_families_eager.json` i `reports/bench_ppo_stage3_families_compiled.json`, `61/61` testów `pytest`):

**Wdrożone bezstratne optymalizacje (przed → po):**
1. **Bezstratne pakowanie długich okien (`patch < 16` → `T ≤ 16` tokenów, pełna informacja o każdej minucie przez `Linear(p·F, d)`):** skróciło `GRU W32/64` **`2,08–2,18×`** (`229,9 → 110,7 s/1M` przy `F=12` oraz `327,2 → 150,2 s/1M` przy `F=140`) i zbiło szczyt VRAM **`2,98–3,56×`** (`4,45 → 1,25 GB` oraz `3,55 → 1,19 GB`).
2. **Rzadki bootstrap wartości w `_rollout()` (`src/trilevel_v1/nets2/ppo.py`):** zamiast liczyć `critic` dla wszystkich `B·H = 61 440` stanów w każdym rolloucie (wyrzucając 99,6% wyników przy 14-dniowych epizodach) i kompilować dodatkowy kształt `4·micro`, bootstrap wywołuje się tylko dla ostatniego kroku `t = H−1` (już skompilowany kształt `B`) oraz ewentualnych wczesnych `done`. Skróciło zimny start Triton dla `ConvNeXt` z `127,2 s → 77,8 s` (**`1,63×`**) i ograniczyło szczyt VRAM.
3. **Przesuwny bufor enkodera w `PPO.replay()` dla `PolicyNet` (`2048` wierszy / segment):** eliminuje `20 160` osobnych wywołań `enc.embed` z `B = 1` podczas ewaluacji ES/Val — zbiło replay `12` checkpointów `GRU` z **`112,8–117,3 s → 52,9–55,2 s` (`2,1–2,2×`, do poziomu czystej pętli `hlsim`)**, przy zachowaniu pełnej zgodności z `replay_reference` (`test_ens_ppo_replay_matches_reference`).
4. **Utrzymanie pamięci podręcznej rynków w RAM (`FoldResourceCache`, `load_fold_base_markets` + `allocate_continuous_markets`) oraz brak zbędnego `torch._dynamo.reset()` między foldami tej samej próby:** eliminuje przeładowywanie fragmentów z dysku (`~5,5 s/fold`) i powtórną kompilację na Foldach 2–3.

| Konfiguracja (`E = 3`, Fold 1 ciągły 14d) | Wejście `F` | Okna `Wa/Wc` | Tryb | Zimny krok 1 [s] | Ciepło [s / 1M dec.] | Szac. `4M` / `12M` [s] | Replay ES×12 [s] | Szczyt VRAM [GB] |
|---|---:|---|---|---:|---:|---:|---:|---:|
| `anchor_mlp_w16_sig12` (`MLP 2×128`) | 12 | 16 / 32 | Triton | 13,1 | **52,2** (eager: 54,4) | 222 / 639 | 53,9 | **0,60** |
| `anchor_lru_w64_sig12` (`LRU 1b`) | 12 | 64 / 128 | Triton | 52,2 | **97,4** (eager: 185,7, **1,91×**) | 442 / 1221 | 50,1 | **1,25** (eager: 1,76) |
| `anchor_attn_w64_sig12` (`RoPE Attn 1b`) | 12 | 64 / 64 | Triton | 39,5 | **103,4** (eager: 163,0, **1,58×**) | 453 / 1280 | 52,1 | **1,48** (eager: 1,72) |
| `anchor_conv_w64_sig12` (`ConvNeXt 2b`) | 12 | 64 / 64 | Triton | 77,8 | **103,7** (eager: 173,8, **1,68×**) | 492 / 1322 | 54,2 | **1,25** (eager: 1,79) |
| `anchor_gru_w32_sig12` (`GRU 1b`) | 12 | 32 / 64 | cuDNN eager | 8,3 | **110,7** (przed: 229,9, **2,08×**) | 451 / 1337 | 55,2 | **1,25** (przed: 4,45) |
| `anchor_gru_w32_sig140` (`GRU 1b`) | 140 | 32 / 64 | cuDNN eager | 9,0 | **150,2** (przed: 327,2, **2,18×**) | 610 / 1811 | 52,9 | **1,19** (przed: 3,55) |
| `worst_mlp_w16_sig140` (`B=512, 2×192`) | 140 | 16 / 16 | eager | 5,9 | 46,8 | 193 / 567 | 56,1 | **1,33** |
| `worst_conv_w128_sig140` (`2b d=192`) | 140 | 128 / 128 | eager | 25,6 | 417,9 | 1697 / 5041 | 54,4 | **1,64** |
| `worst_attn_w128_sig140` (`B=512, 2b d=192`) | 140 | 128 / 128 | eager | 59,8 | 474,7 | 1959 / 5756 | 53,1 | **1,96** |
| `worst_lru_w128_sig140` (`2b d=192 s=128`) | 140 | 128 / 128 | eager | 32,3 | 526,8 | 2140 / 6354 | 54,0 | **1,96** |
| `worst_gru_w128_sig140` (`2b d=192`) | 140 | 128 / 128 | cuDNN eager | 32,7 | 535,2 | 2173 / 6455 | 66,0 | **1,95** |

- **Stabilność:** `0/11` OOM, `0/11` NaN (`finite=True` w każdym przypadku), szczyt VRAM w całym zakresie (w tym najcięższe `W=128, F=140, d=192, 2 bloki`) nie przekroczył **`1,96 GB`** z `8 GB`.
- **Wybrany backend w kodzie (`_should_compile_policy` w `ppo.py`):** `cuDNN eager` dla `GRU`, `torch.compile(dynamic=False)` (Triton) dla `MLP`, `ConvNeXt`, `LRU` i `RoPE Attention` (`1,58–1,91×` szybciej w ciepłym treningu i niższy VRAM niż eager).
- **Odtworzenie:** `python scripts/bench_ppo_stage3_families.py --device cuda --n-updates 4` oraz `pytest -p no:cacheprovider tests/test_ppo_stage3_study.py tests/test_nets2_stage2.py tests/test_nets2.py tests/test_perf_policy.py` (`61/61`).

### Etap 2 wielozadaniowy (`nets2_stage2_mt3_v1`, 3 głowy `b1/t90 + b2/t77 + b3/t103`, `F = 638`, `2 → 3` ziarna), 2027-01-02

Pomiar rzeczywistego przebiegu smoke na NVIDIA RTX 4060 Laptop 8 GB (`PyTorch 2.14.1+cu130`, Triton 3.9, `bf16`, `.venv-rl`, `src/trilevel_v1/nets2/mt_{inputs,model,train,search}.py`, `configs/nets2_stage2_mt3_v1.json`, `X = (847 511, 638)`, `q = (847 511, 3, 3)`, `rp-2.2`, `exec_model = "curve"`, `replay_threads = 12`):
- **Jednorazowy odczyt unii cech i segmentów `hlsim` (`31` unikalnych generatorów / `638` kolumn + 3 etykiety Wyroczni):** `22,9 s`.
- **Rung 1 (`E = 2` ziarna `[120, 121]`, `torch.compile=True` Triton, 3 foldy, `t105v1:n005` `LRU+Conv W32/1m d128`, `414 601` param.):** `340,7 s` (z zimną kompilacją Triton), szczyt VRAM **`3,439 GB`**, 3-foldowy spadek CE **`+11,10%`** (`b1_t90 +9,86%`, `b2_t77 +12,29%`, `b3_t103 +11,15%`).
- **Pełne Rung 2 (`E = 3` ziarna `[120, 121, 122]`, `cuDNN eager`, `t105v1:n000` `GRU W16/1m d128`, `248 585` param., 3 foldy + wsadowy 2-wywołaniowy replay `hlsim` wszystkich 3 głów × `(3 ziarna + 1 zespół)`):**
  - **Całkowity czas ściany:** **`179,0 s` (`< 3 min`!)** — trening `27,7 / 17,0 / 17,6 s` (`62,3 s` łącznie), 3-głowowy wsadowy replay `hlsim` `23,5 / 26,5 / 28,0 s` (`78,0 s` łącznie dla wszystkich `3 × 4 = 12` strumieni × 3 foldy!), szczyt VRAM **`2,629 GB`**.
  - **Jakość wielozadaniowa:** spadek CE **`+12,57%`** (`b1_t90 +10,44%`, `b2_t77 +14,86%`, `b3_t103 +12,43%`); replay `log_growth_dd`: `b1_t90 +0,0571` (`+168,4 $/3m`, `DD 9,2%`), `b2_t77 −0,1081` (`+48,8 $/3m`, `DD 13,6%`), `b3_t103 +0,0455` (`+127,4 $/3m`, `DD 7,2%`).
- **Zgodność bit-w-bit:** `_score_fold_mt_batched` (2 wywołania `hlsim`/fold) daje wyniki identyczne z osobnym wywołaniem `meta5_pnl.replay_many` + `meta10.choose_pair_v10` per `(głowa, ziarno)` i `(głowa, zespół)` (`test_score_fold_mt_batched_exact_parity_with_independent_replay`); brak zmian w zamrożonych planach `meta10` (`20/20` testów `pytest tests/test_nets2_mt.py tests/test_meta10.py tests/test_perf_policy.py`).
- **Szacowany czas całego 64-próbowego study (`2 → 3` ziarna, ASHA `eta=3`, `prune_fold1 eta=2`):** ok. **`3,5–4,5 h`** na RTX 4060 (vs `5 h 50 m` dla `t105_v2` przy `3 → 6`).







