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
