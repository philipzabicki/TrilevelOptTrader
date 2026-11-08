# Generatory cech i przyrostowa selekcja (pseudo boost gain) — kontrakt i trwałe zasady

Stan: 2026-11-08. Instrukcja: `TRILEVELOPTTRADER_GENERATORY_I_PSEUDO_BOOST_GAIN_20261108.md`. Config:
[`configs/feature_generators.json`](../configs/feature_generators.json). Kod: `src/trilevel_v1/featgen/`
(`ma`, `indicators`, `profiles`, `registry`, `data`, `loss`, `probe`, `search`, `audit_ma`, `report`). Testy:
`tests/test_featgen_*.py`. Skrypt: `scripts/run_feature_selection.ps1` (bez argumentów). Raporty:
[`reports/feature_generators_ma_audit.md`](../reports/feature_generators_ma_audit.md),
[`reports/feature_generators_pilot.md`](../reports/feature_generators_pilot.md).

**Ten dokument jest pamięcią projektu dla kolejnych agentów.** Zasady z §1 obowiązują każdą zmianę generatorów,
selekcji lub cech poza BASE.

## 1. Zasady trwałe (nie zapominać)

1. **Przyczynowość.** Wartość cechy w minucie t zależy tylko od świec ≤ t (decyzja = `bar_end`). Test prefiksu
   z przyszłym skokiem, zerem i wartością ujemną jest obowiązkowy dla każdego nowego kernela i generatora. Żadnego
   globalnego wyboru zależnego od całej serii (np. dawny `GMA_or_SMA` brał minimum całego wejścia).
2. **Stan.** Każdy generator ma jawny stan; batch, porcje i pojedyncze świece idą **tym samym kodem**
   i dają bitowo te same wyniki (testy). Live utrzymuje tylko zaakceptowane generatory i ich stan, nie historię
   świec ani odrzucone mutacje.
3. **Rozgrzewka ≠ odrzucenie.** Rozróżniamy: (1) okno skończone (bufor, dokładne po lookback), (2) rekurencję
   z małym stanem (EMA/RMA: dokładna kontynuacja ze stanu), (3) powolne / niejednolite zapominanie inicjalizacji
   (KAMA, VIDYA, MGD, łańcuchy EMA — mierzone empirycznie), (4) błędy (przyczynowość, przesunięcie,
   niezainicjalizowana pamięć, zależność od granic partii) — naprawiane i wersjonowane, (5) implementacje wymagające
   rosnącej historii — niedopuszczalne. Rozgrzewka generatora = suma wzdłuż łańcuchów grafu (§4).
4. **Wydajność.** Polars do tabel, NumPy do tablic, Numba (nopython, `cache=True`) do pętli; bez pandas w gorącej
   ścieżce; cechy generowane porcjami i zwalniane; zapisywane tylko zaakceptowane (magazyn cech niezależny od
   targetu, współdzielony przez Oracle'e). GPU tylko po pomiarze całego etapu z transferami (§9).
5. **Selekcja przyrostowa per Oracle.** Każdy Oracle ma własny baseline (BASE + stan + jego zaakceptowane cechy),
   własny ranking i własne parametry. Nie ranking korelacji z targetem; liczy się przyrost ponad baseline. Po
   akceptacji baseline jest odświeżany przed kolejną rundą; gainy z jednej rundy nie są addytywne.
6. **Brak przecieku.** Probe dla wcześniejszego bloku nie widzi residuali / targetów późniejszych; biny,
   transformacje i progi tylko z dozwolonej przeszłości; akcje jednej minuty zawsze po tej samej stronie podziału.
   Target zależy od całej przyszłości do końca okresu — wewnętrzne foldy okresu są **foldami deweloperskimi**
   (§7.3); jedyny podział bez przecieku etykiet: kalibracja → wiersze pełnego okresu po 2026-08-01.
7. **Uczciwe statusy.** COMPLETE / PARTIAL / FAILED; status generatora (`REJECTED_WARMUP`, `FAILED_GENERATOR`,
   `DUPLICATE_OUTPUT`, `DEGENERATE`) to status, nie wynik 0. Gain proxy to nie zysk strategii; pilot to nie
   pełne wyszukiwanie.
8. Bez zmian Oracle'a, księgowości, legalności akcji, zakresu danych, dźwigni ≤ 1×; bez handlu i zleceń; problem
   dostępności cech w 2 s odłożony przez użytkownika (przyczynowość nadal wymagana).

## 2. Dane i wersje

- Siatka minut zakresu zamrożonego `[2025-03-22 10:48, 2026-11-03)` (850 392), świece `market-2_parser2.0_cls2.1`
  (362 minuty `source_gap` w 112 przerwach, bez napraw), BASE `base-1.0` (11 + 4 kolumny), targety
  `oracle_action_targets_v1` (50/50 partycji; sha256 każdego pliku i `final_checks.json` sprawdzane przy wczytaniu).
- Źródło generatorów: `5min_up_down_pred` commit `949acb1`, `features/ta_custom_ma.py` blob
  `7526fa01a0d0a941a0def9714e29f30c94d18fd0` (zgodny z instrukcją). Repo źródłowe jest tylko czytane.
- **Luki:** generatory działają na ciągu poprawnych świec: minuta luki ma NaN na wyjściu i nie zmienia stanu
  (wyjątek źródłowy: RP zanika co minutę). Okna wyrównane do zegara (NaN przez cały czas obecności luki w oknie)
  traciłyby do ~26% wierszy przy oknie 2000 — odrzucone.

## 3. Średnie (`ma-2.0`, `featgen/ma.py`)

- 25 rodzajów: SMA, EMA, WMA, KAMA, TRIMA, DEMA, TEMA, T3, LINREG, HMA, RMA, GMA, MGD, FBA, VIDYA, NW_GAUSS,
  NW_EPAN, NW_BIW, NW_COS, ALMA, SWMA, SWMA_INV, HAMMING, FWMA, VWMA. Jeden wektor stanu float64 na instancję
  (bufory pierścieniowe, sumy, wartości rekurencji, liczniki, wagi FIR); `ma_run` = jedna pętla per świeca.
- **Duplikaty usunięte deterministycznie:** LWMA ≡ WMA, LSMA ≡ LINREG, NWMA_UNIF ≡ SMA (wagi stałe dla u<1),
  NWMA_TRIA ≡ WMA (wagi 1−lag/p ∝ liniowe), VWMA_PTA ≡ VWMA, CWMA = FIR z jawnymi wagami.
- **Nieprzeniesione (status, nie wynik):** MAMA (ignoruje period, transformata Hilberta), EHMA / LMA / SHMMA / AHMA
  (`tindicators` niedostępne, semantyki nie da się zweryfikować).
- NaN w kernelu: okno skończone — NaN wchodzi do okna (wyjście NaN do jego wyjścia); rekurencje — NaN pomijany.
  Sumy bieżące odbudowywane dokładnie przy każdym zawinięciu pierścienia (co p kroków): dryf ograniczony, sumy
  wracają po NaN. Domeny: GMA i MGD tylko dla wejść > 0 (naruszenie = NaN), dlatego na wejściach ze znakiem
  (linia MACD, %K) są wyłączone.
- Zgodność z TA-Lib (referencja testowa, TA-Lib 0.8.3 w `.venv`, poza ścieżką produkcyjną): SMA, EMA, WMA, KAMA,
  DEMA, TEMA, T3 (vfactor 0,7), LINEARREG ≤ 1e-12 względnie, te same indeksy pierwszej wartości; TRIMA nieparzysta:
  TA-Lib dryfuje ~1e-11 (jego sumy bieżące), nasz kernel = dokładna konwolucja (~1e-16).
- Wyniki audytu, poprawki źródła i koszty: [raport MA](../reports/feature_generators_ma_audit.md).

## 4. Wskaźniki (`ind-2.0`, `featgen/indicators.py`)

| Rodzina | Wyjścia (jednostka) | Zgodność ze źródłem |
| --- | --- | --- |
| MA | `log(close/MA(src))` (log ceny) | nowa rodzina (prosta dystans-do-średniej) |
| MACD | `hist`, `line`; line = (MA_f − MA_s)/close (ułamek ceny) | **zmieniona skala**: źródło w USD (niestacjonarne); źródło zwracało tylko hist |
| BB | `z = (MA − close)/std` (odch. std.) | ta sama definicja (std_multi pominięty jak w źródle `PROJ ADJUSTED`) |
| KC | `z = (MA − close)/ATR` | ta sama definicja |
| ADX | `adx`, `di_spread`, `di_spread_prev`, `d_plus_di`, `d_minus_di` | bez progu `adx_threshold` (przesunięcie bez znaczenia dla drzew); pierwszy wiersz NaN zamiast 0 |
| STOCH | `slowK − slowD` | jak źródło; %K = TA-Lib STOCHF (deque, O(1)) |
| CHAIKIN | `osc/SMA(V, slow)`, jego różnica | **znormalizowany wolumenem**; tylko MA równoważne na przesunięcie (ADL ma dowolny początek) |

Domeny rodzajów (config `domains`): wygładzanie wielkości nieujemnych (wariancja, TR, DM) tylko rodzajami
zachowującymi nieujemność (bez DEMA/TEMA/T3/LINREG/HMA); sygnał / %D bez GMA/MGD/VWMA. Uwaga ze źródła:
`get_bollinger_bands_features` / `get_keltner_channel_features` odwołują się do nieistniejących `std_multi` /
`atr_multi` (KeyError) — u nas brak tego parametru.

Rozgrzewka grafu (`registry.Warmup`): etap okna skończonego = lookback + 1; etap rekurencyjny = zmierzone W(1e-6)
z audytu (wejścia cenowe: profil ceny; oscylatory / nieujemne: większy z profili ceny i log-zwrotu), interpolacja
przez stosunek W/p sąsiednich okresów (większy); brak zbieżności w audycie → ∞ (niedopuszczalny). Złożenie: MACD
`max(W_f, W_s) + W_sig`, BB `W_ma + W_std`, KC `max(W_ma, 1 + W_atr)`, ADX `1 + max(W_atr, W_+DM, W_−DM) + W_adx + 1`,
STOCH `n + W_K + W_D`, CHAIKIN `max(W_f, W_s, slow) + 1`, VP/RP `half_life·log2(1e6)`. Dopuszczalne tylko
generatory z rozgrzewką ≤ burn-in (30 dni = 43 200 minut); wiersze sprzed burn-in nigdy nie są dopasowywane ani oceniane.

## 5. Profile (`vp-2.0`, `rp-2.0`, `featgen/profiles.py`)

Matematyka per świeca bez zmian względem `vp_fixed_range_v3` / `rp_fixed_grid_v1` (sprawdzone: wynik bitowo
identyczny na poprawnych wierszach). Zmiany: jeden horyzont na generator (parametry), brak horyzontu `all` (bez
zaniku nigdy nie zapomina początku danych), NaN na minucie luki (źródło dawało wartości z binu 0), jawny stan.
VP: 2·neighbor_bins + 3 kolumny; RP: 7 kolumn. Biny w USD (BTC). Ograniczenie pilota: `half_life ≤ 2160`
(rozgrzewka ≈ 20 okresów półtrwania musi zmieścić się w burn-in); dłuższe horyzonty źródła wymagają dłuższego
burn-in.

## 6. Target i strata (`adv-sq-1.0`, `featgen/loss.py`)

- Wiersz decyzyjny: `row_status = 0` i KEEP legalny. Target y[i,a] = `target_delta_log` akcji a ∈ {CLOSE, TO_LONG,
  TO_SHORT}, legalnej i dokładnej, w stanie referencji Oracle'a; KEEP = 0 (referencja zawsze legalna). Nielegalne:
  maska. Jedna minuta = jeden wektorowy przykład (nie kopie niezależne).
- Predykcja f[i,a] = przewaga nad KEEP; decyzja â = argmax po legalnych {KEEP: 0, a: f}.
- Strata Σ w (f − y)², w = 1. Separowalna po akcjach → hesjan **dokładnie diagonalny** (g = 2w(f−y), h = 2w);
  skalarny krok Newtona per akcja jest dokładny, nie przybliżeniem pełnej macierzy. Pochodne sprawdzone różnicami
  skończonymi (także zerowe pochodne mieszane).
- Związek z decyzją: regret(i) = max_a y − y[â] ≤ 2·max_a |f − y| (test), więc błąd przewag ogranicza regret
  polityki argmax. Skala ekonomiczna zachowana (log kapitału końcowego), duże pomyłki kwadratowo; bez normalizacji
  i wag. Q różnych stanów / okresów nigdy nie są porównywane (tylko przewagi w jednym stanie).
- Epsilon: dokładna definicja `relative_log_growth_v2` przez kolumnę `eps_req` (akcja w zbiorze ε ⇔ eps_req ≤ ε);
  raportowana akceptacja â, bez lokalnego progu różnicy Q.
- Metryki decyzji (raportowane, nie optymalizowane): średni regret na decyzję (bez sumowania jako wyniku
  portfela), udział zerowego regretu, akceptacja ε, oraz diagnostyki niezależne od progu KEEP: `switch_auc`
  (czy max f wyróżnia minuty, w których któraś akcja bije KEEP), `pair_order_acc`, regret na tych minutach.
- **Ograniczenie stanu:** stan pochodzi ze ścieżki referencyjnej Oracle'a (kontrakt targetów §8): Oracle jest LONG,
  gdy przyszłość rośnie — stan niesie wiedzę z przyszłości i jest tu tylko warunkiem definiującym wartości akcji
  (`state_side`, `state_hold_left`, `budget_rate = state_left / pozostałe dni`). Przyrost cechy jest mierzony
  warunkowo względem tego samego stanu; nie jest to ocena Studenta w jego własnym stanie.

## 7. Probe i selekcja (`stump-hist-1.0`, `featgen/probe.py`, `featgen/search.py`)

1. **Foldy:** wiersze decyzyjne kalibracji po burn-in, 6 ciągłych bloków; model dla bloku b uczony na blokach < b
   bez ostatnich 1440 minut przed b (embargo); OOF dla bloków 1..5 (blok 0 tylko uczy). Modele i granice zapisane.
2. **Runda:** baseline zamrożony, g/h liczone raz i współdzielone przez kandydatów.
3. **Kandydat:** kolumny całego szeregu (przyczynowe), hash pełnej kolumny (deduplikacja wyjść; nigdy na podstawie
   końcówki), biny = kwantyle z pierwszego okna dopasowania (bloki 1–2), NaN = własny bin z wyuczonym kierunkiem.
   Jeden przebieg buduje G, H [blok, strona, bin, akcja].
4. **Stump:** wspólny próg, wektor liści po akcjach, gain ½Σ_a[G_L²/(H_L+λ) + G_R²/(H_R+λ) − G_P²/(H_P+λ)], λ = 1,
   min. 2000 wierszy na stronę, |δ| ≤ 0,01 (gain liczony dla obciętego δ). Wariant drugi: osobny stump per strona
   referencji (najprostsza interakcja warunkowa; to **nie** jest pełne wykrywanie interakcji).
5. **Ocena chronologiczna:** dopasowanie na blokach {1,2}→ocena 3, {1,2,3}→4, {1..4}→5; zamrożona korekta,
   dokładna zmiana straty kwadratowej z histogramu bloku ocenianego, **minus** zmiana od samego przesunięcia stałą
   (informacja ponad korektę biasu). Score = −ΣdL / Σ strata baseline (względnie); gain w oknie dopasowania jest
   tylko lokalnym proxy.
6. **Budżet:** równy budżet kolumn na rodzinę (48 / runda): kandydatów = ⌊48 / liczba wyjść⌋ — rodziny
   wielokolumnowe nie dostają przewagi z liczby wyjść; każda kolumna oceniana osobno, grupa przyjmowana w całości.
7. **Finaliści:** do 8 najlepszych (≤ 2 na rodzinę) + 2 kandydaci kontrolni z ujemnym proxy (fałszywie ujemne);
   każdy sprawdzany pełnym modelem (te same foldy OOF, cała grupa wyjść). Akceptacja: poprawa OOF ≥ 0,2% i ≥ 3/5
   bloków; najlepszy kwalifikujący się → magazyn cech; baseline odświeżany. Brak kwalifikującego → koniec (COMPLETE
   z powodem).
8. **Walidacja (raz na przebieg):** modele na wszystkich wierszach dev (BASE + stan vs + zaakceptowane) oceniane na
   wierszach pełnego okresu 2026-08-01 … 2026-09-15 (etykiety dev kończą się 2026-08-01). Zakres ten był wcześniej
   pokazywany opisowo (Oracle V1) — to kontrola deweloperska, nie test. 2026-09-15 … 2026-11-03 nieczytane.

### 7.3 Ograniczenie walidacji wewnętrznej

Q(t,a) zależy od całej przyszłości do końca okresu (m.in. przez cenę cienia budżetu K), więc żaden skończony gap
nie usuwa zależności etykiet bloku wcześniejszego od cen bloku późniejszego. Wynik foldów wewnętrznych jest
wynikiem **deweloperskim**. Bez nadpisywania artefaktów Oracle'a jedyny czysty podział to kalibracja → pełny okres
po 2026-08-01; targety z krótszymi okresami (osobne Oracle'e na prefiksach) wymagałyby decyzji użytkownika
(etap Oracle'ów zamknięty).

## 8. Checkpoint i wznowienie

Katalog `data/results/featgen/search/<oracle>/<hash configu>/`: `state.json` (wersje danych / kodu / semantyki,
Oracle, foldy i maski, zaakceptowane, rundy: hash baseline'u, hash planu kandydatów, statusy, koszty, peak RSS),
`baseline_r*.npz` (F_oof + hash), `models_r*/` (modele foldów), `candidates_r*.json`, `finalists_r*.json`,
`validation.json`. Zapisy atomowe. Wznowienie: zgodność wersji (inaczej odmowa), ocenione kandydaty tego samego
baseline'u nie są liczone ponownie, plan rundy deterministyczny (seed 37, (seed, runda, rodzina)). Test:
`tests/test_featgen_search.py` (przerwany + wznowiony = nieprzerwany). Magazyn cech `data/results/featgen/features/`
(klucz = hash kanonicznej specyfikacji z wersją semantyki).

## 9. Wydajność i GPU

Pomiary: [raport pilota](../reports/feature_generators_pilot.md) i [PERFORMANCE.md](PERFORMANCE.md) §featgen.
Rekurencje po czasie zostają na CPU (Numba); równoległość — po kandydatach, nie w obrębie szeregu. GPU nie jest
używane: koszt pilota dominuje generacja O(n) i LightGBM; brak CuPy w głównym `.venv`; nie deklarujemy akceleracji
GPU.
