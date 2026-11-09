# Generatory cech i sekwencyjna selekcja (pseudo boost gain) — kontrakt i trwałe zasady

Stan: 2026-11-09 (wersja 2.0). Instrukcje: `TRILEVELOPTTRADER_INSTRUKCJA_ZBIORCZA_KOREKTA_GENERATOROW_20261109.md`
(nadrzędna; zastępuje sprzeczne części) i `TRILEVELOPTTRADER_GENERATORY_I_PSEUDO_BOOST_GAIN_20261108.md`. Config:
[`configs/feature_generators.json`](../configs/feature_generators.json) (`version` 2.0; dawne ustalenia w sekcji
`superseded_1.0`). Kod: `src/trilevel_v1/featgen/` (`ma`, `indicators`, `profiles`, `state`, `registry`, `data`,
`common`, `loss`, `reference`, `probe`, `seqsearch`, `controls`, audyty `audit_ma`, `audit_profiles`,
`ma_evidence`, raporty `ma_report`, `correction_report`; historyczny eksperyment `experiments/lgbm_pilot_*`).
Testy: `tests/test_featgen_*.py`. Skrypt: `scripts/run_feature_selection.ps1` (bez argumentów). Raporty:
[`reports/feature_generators_correction_20261109.md`](../reports/feature_generators_correction_20261109.md) (bieżący),
[`reports/feature_generators_ma_changes.md`](../reports/feature_generators_ma_changes.md) (każda średnia osobno),
[`reports/feature_generators_pilot_configuration.md`](../reports/feature_generators_pilot_configuration.md)
(faktyczna konfiguracja przebiegów per generator; `featgen/pilot_inventory.py`, eksport
`reports/featgen_pilot_export/`; budżet liczony w konfiguracjach jednego generatora, nie sumą per Oracle),
[`reports/feature_generators_ma_audit.md`](../reports/feature_generators_ma_audit.md) i
[`reports/feature_generators_pilot.md`](../reports/feature_generators_pilot.md) (historyczne, pilot 2026-11-08).

**Ten dokument jest pamięcią projektu dla kolejnych agentów.** Zasady z §1 obowiązują każdą zmianę generatorów,
selekcji lub cech poza BASE.

## 1. Zasady trwałe (nie zapominać)

1. **Przyczynowość.** Wartość cechy w minucie t zależy tylko od świec ≤ t (decyzja = `bar_end`). Test prefiksu
   z przyszłym skokiem, zerem i wartością ujemną jest obowiązkowy dla każdego kernela i generatora. Żadnego
   globalnego wyboru zależnego od całej serii (dawny `GMA_or_SMA`).
2. **Stan od stałego początku.** Każdy generator ma jawny stan (tablice numpy) liczony od **stałego początku
   akumulacji** = pierwsza minuta zamrożonej siatki (2025-03-22 10:48). Batch, porcje i pojedyncze świece idą tym
   samym kodem i dają bitowo te same wyniki; stan zapisuje się i wczytuje (`featgen/state.py`), a live kontynuuje
   zapisany stan — nigdy nie startuje „na zimno”. Live trzyma tylko zaakceptowane generatory i ich stan.
3. **Pamięć ≠ odrzucenie.** Długa lub nieskończona pamięć matematyczna (EMA, RMA, KAMA, VIDYA, MGD, łańcuchy EMA,
   VP/RP z długim okresem półtrwania i `all`) jest dopuszczalna, jeśli mały stan wystarcza do dokładnej
   kontynuacji. Rozgrzewka W(1e-6) jest **informacją** o restarcie bez stanu z krótszej historii, nie regułą
   dopuszczalności. Błędy (przyczynowość, przesunięcie, niezainicjalizowana pamięć, zależność od granic partii)
   naprawiamy z nową wersją semantyki; implementacje wymagające rosnącej historii surowych świec — niedopuszczalne.
4. **VP/RP z pełną semantyką.** Profile akumulują całą przeszłość od początku akumulacji; skończony okres
   półtrwania osłabia dawne wkłady (nie tnie okna), `all` bez zaniku. Nie skracać definicji arbitralną rozgrzewką;
   nie używać profilu o innej siatce / zaniku jako stanu innego kandydata bez dowodu.
5. **Wydajność.** Polars do tabel, NumPy do tablic, Numba (nopython, `cache=True`, `nogil` w kernelach) do pętli;
   bez pandas w gorącej ścieżce; kandydaci porcjami i zwalniani, równolegle po kandydatach (wątki); zapisywane
   tylko zaakceptowane cechy (magazyn niezależny od targetu, współdzielony przez Oracle'e). GPU tylko po pomiarze
   całego etapu z transferami.
6. **Sekwencyjna selekcja per Oracle (§7).** S = BASE+ = BASE + kolumny stanu referencji + wszystkie cechy
   zaakceptowane dla tego Oracle'a. Jeden generator naraz, S i referencja zamrożone w jego etapie, wielu kandydatów,
   akceptacja albo jawne pominięcie, odświeżenie referencji przed następnym generatorem. Nie wyścig rodzin w
   rundach, nie ranking korelacji, nie ranking względem samego BASE.
7. **Bez arbitra-modelu.** Żaden eksperymentalny model (LightGBM, Student) nie jest arbitrem selekcji; nie
   sterujemy akceptacją decyzjami / PnL modelu ani rozrzutem seedów. Referencja jest deterministyczna i jawnie
   wersjonowana (§7.2).
8. **Holdout nieczytany.** Zarejestrowany holdout = fold `T` (`final_test`) w `configs/oracle_population.json`:
   **2026-08-01 … 2026-11-03**. Ten etap czyta wyłącznie tabelę targetów `calibration` (etykiety do 2026-08-01)
   oraz OHLCV / BASE sprzed 2026-08-01 (`data.dev_end_index`, `load_targets` odmawia innego okresu). Holdout służy
   ocenie zamrożonego rozwiązania; przed oceną wymagającą go — decyzja użytkownika. Naruszenie pilota 2026-11-08
   opisane w raporcie korekty §2 (nie usuwać historii, nie przywracać deklaracji „niewidziany”).
9. **Uczciwe statusy.** COMPLETE techniczny ≠ poprawność metryki ≠ gotowość pełnej kampanii. Statusy kandydatów
   (`FAILED_GENERATOR`, `DUPLICATE_OUTPUT`, `DEGENERATE`, `NO_SCORABLE_COLUMN`) i etapów (`ACCEPTED`, `SKIPPED`)
   to statusy, nie wynik 0. Proxy to nie zysk strategii; próba techniczna to nie pełne wyszukiwanie.
10. Bez zmian Oracle'a, legalności akcji, księgowości, zamrożonych danych, ε, dźwigni ≤ 1×; bez handlu; bez
    ponownej naprawy płaskich świec; gotowość cech w 2 s odłożona na koniec projektu (przyczynowość nadal wymagana).

## 2. Dane i wersje

- Siatka minut `[2025-03-22 10:48, 2026-11-03)` (850 392); ten etap czyta prefiks development `[…, 2026-08-01)` =
  715 032 minuty (362 minuty `source_gap` w całym zakresie, bez napraw), BASE `base-1.0` (11 + 4 kolumny), targety
  `oracle_action_targets_v1` partycje `calibration` (sha256 i `final_checks.json` sprawdzane przy wczytaniu).
- Źródło generatorów: `5min_up_down_pred` commit `949acb1`, `features/ta_custom_ma.py` blob `7526fa01…`,
  `volume_profile_fixed_range.py` (`vp_fixed_range_v3`), `reaction_profile_fixed_grid.py` (`rp_fixed_grid_v1`).
  Repo źródłowe jest tylko czytane (kopie do katalogu tymczasowego przy porównaniach).
- **Luki:** wskaźniki działają na ciągu poprawnych świec (minuta luki: NaN, stan bez zmian). VP jak źródło
  (aktualizacja tylko dla świec z wolumenem ≠ 0, bez zaniku dla pustych); RP jak źródło zanika co wiersz siatki.

## 3. Średnie (`ma-2.1`, `featgen/ma.py`)

Każda funkcja źródła rozliczona osobno w [raporcie zmian średnich](../reports/feature_generators_ma_changes.md)
(identyfikacja, stara definicja, problem, zmiana, kategoria, skutek liczbowy, historia, stan live, dowody, status).
Skrót: 25 rodzajów; duplikaty LWMA ≡ WMA, LSMA ≡ LINREG, NWMA_UNIF ≡ SMA, NWMA_TRIA ≡ WMA, VWMA_PTA/VWMAv1 ≡ VWMA;
nieprzeniesione (niezweryfikowane, nie: wadliwe) MAMA, EHMA, LMA, SHMMA, AHMA. **ma-2.1:** VIDYA liczy k = |CMO
TA-Lib| (wygładzanie Wildera), jak udokumentowano w źródle (ma-2.0 miała CMO z prostego okna — zmiana definicji);
rozgrzewka NaN; rekurencja (NaN pomijany). Wyłączenie VIDYA p ≥ 100 z pilota cofnięte. TA-Lib wyłącznie jako
referencja testowa (`requirements-dev.txt`), nie w gorącej ścieżce.

## 4. Wskaźniki (`ind-2.0`, `featgen/indicators.py`)

Bez zmian względem pilota (tabela rodzin MA, MACD, BB, KC, ADX, STOCH, CHAIKIN i ich jednostek: patrz
`indicators.py` docstring). Klucz kandydata zawiera wersje `ind-2.0/ma-2.1`. Domeny rodzajów w config `domains`.
Rozgrzewka grafu (`registry.Warmup`, suma wzdłuż łańcuchów zależności) jest raportowana per kandydat jako
`warmup_restart_without_state` — tylko informacja.

## 5. Profile (`vp-2.1`, `rp-2.1`, `featgen/profiles.py`)

- Matematyka, kolejność aktualizacji i odczytu, siatka ceny, zanik z leniwą skalą i renormalizacją (1e-3), eps
  i reguły poprawnych świec jak w źródle. Jeden horyzont na generator: `half_life` (świece) albo `None` = `all`.
- **Porównania ze źródłem (development, 715 032 wiersze, `featgen/audit_profiles.py`)**: wszystkie 4 domyślne
  horyzonty źródła (VP 1440/10080/43200/all, RP 60/3600/20000/all) — wyjścia na poprawnych świecach i końcowy
  stan profilu **bitowo** równe źródłu; 12 porcji z zapisem / odczytem stanu na dysku = całość; odczyt punktowy po
  restarcie = bez przerwy; zapis / odczyt stanu źródła daje ten sam stan co nasz.
- Zmiany konieczne (osobno): minuta luki → NaN (źródło czytało wartość z nieokreślonego binu); górna granica siatki
  jest granicą pamięci (VP 200 000 jak źródło, RP 400 000 zamiast 2 000 000 — te same biny i wartości, dopóki
  ceny < granicy; cena ≥ granicy = błąd, nie przycięcie); rp-2.1 przywraca `min_reaction_strength` i wiersz „poza
  siatką” źródła.
- Domena wyszukiwania `half_life` ∈ [30, 200 000] log-jednostajnie + 15% `all` (granica losowania, nie definicji).
- Pilot 2026-11-08 ograniczył **domenę parametrów** (`half_life ≤ 2160`) i usunął `all` — nie definicję per świeca
  ani długość historii (profil liczył się od początku danych); oba ograniczenia usunięte.

## 6. Target i strata (`adv-sq-1.0`, `featgen/loss.py`) — EKSPERYMENTALNA

- Wiersz decyzyjny: `row_status = 0` i KEEP legalny; target y[i,a] = `target_delta_log` legalnych akcji CLOSE /
  TO_LONG / TO_SHORT w stanie referencji Oracle'a (log kapitału końcowego), KEEP = 0; nielegalne = maska.
- Strata Σ (f − y)² po legalnych akcjach: mierzy kwadrat błędu przewagi akcji nad KEEP w jednostkach logarytmu
  kapitału, bez normalizacji (duże pomyłki ważą kwadratowo); g = 2(f − y), h = 2 (hesjan dokładnie diagonalny, bo
  strata jest sumą niezależnych składników po akcjach). Związek z decyzją: regret argmax ≤ 2·max błąd przewagi.
- **Status: wybór agenta z pilota, nie zaakceptowany kontrakt użytkownika.** Nie zamieniać automatycznie na Huber
  ani wagi minut przełączenia. Alternatywy do uzgodnienia: raport korekty §4.

## 7. Metryka i sekwencyjne wyszukiwanie

### 7.1 Rdzeń: residualny histogramowy Newton gain (`stump-hist-1.1`, `featgen/probe.py`)

Raz na etap: referencja F z S (§7.2) → g, h straty w F, zamrożone i współdzielone przez kandydatów. Kandydat:
kolumna → biny (kwantyle z bloków 1–2, NaN = własny bin z wyuczonym kierunkiem; 64 binów, 32 porównane), jeden
przebieg buduje G, H [blok, strona, bin, akcja]. Stump: wspólny próg, wektor liści po akcjach, gain
½Σ_a[G_L²/(H_L+λ) + G_R²/(H_R+λ) − G_P²/(H_P+λ)] (diagonalny hesjan — dokładny dla tej straty), λ = 1, ≥ 2000
wierszy na stronę, |δ| ≤ 0,01, wagi 1. Ocena: korekta dopasowana na blokach {1,2} → oceniana na 3, {1,2,3} → 4
(ranking); {1..4} → 5 (potwierdzenie, nie wchodzi do rankingu). Score = −Σ[dL(stump) − dL(stała)] / Σ strata
referencji ocenianych bloków (dokładna zmiana straty z histogramów). Wariant `global` (stump boczny raportowany).
Deterministyczny: stała maska, stałe reguły binów, sekwencyjne sumy; wynik niezależny od liczby wątków i
kolejności kandydatów (test). Każdy wynik wskazuje wersje straty, referencji, S (lista kolumn), maski
(`mask_hash`) i parametrów probe (checkpoint).

### 7.2 Referencja S — TYMCZASOWA (decyzja użytkownika)

`featgen/reference.py`: `hist_gbdt` (`ref-hgb-1.0`) — deterministyczny histogramowy boosting tej samej klasy
korekt (drzewa głębokości 4, wektor liści, 150 rund, lr 0,1, λ = 1, ≥ 1000 wierszy w liściu, co 2. wiersz,
biny z bloku 0), chronologiczny OOF po blokach (embargo 1440 min); `zero` (bez modelu) tylko diagnostycznie. To
propozycja agenta do prób technicznych, **nie** uzgodniony wybór; koszt, ograniczenia i alternatywy: raport
korekty §4. LightGBM nie jest używany.

### 7.3 Wyszukiwanie (`featgen/seqsearch.py`)

Kolejność rodzin z config `search.order` (techniczna kolejność agenta, nie decyzja użytkownika). Etap generatora:
referencja raz; faza `random` (n_random losowań z domeny), fazy `refine` (perturbacje najlepszych; plan zależy
tylko od zapisanych wyników wcześniejszych faz); kandydat = cały generator od początku akumulacji na wierszach
development, każda kolumna oceniana; duplikaty wyjść (hash bajtów, w kolejności planu) i kolumny zdegenerowane
bez wyniku; wynik kandydata = najlepsza kolumna. Jednostka akceptacji: jedna kolumna (`unit = column`).
**Akceptacja TYMCZASOWA**: blok potwierdzenia poprawia stratę ORAZ score > każdego z 20 cyklicznych przesunięć tej
samej kolumny (kontrola autokorelacji, kalibrowana wyłącznie na development); inaczej `SKIPPED`. Brak
wymuszania akceptacji z każdej rodziny.

### 7.4 Ograniczenia, których nie wolno zapominać

- Target zna przyszłość do końca okresu (Oracle z definicji): foldy wewnątrz development są deweloperskie.
- Stan warunkujący pochodzi ze ścieżki referencyjnej Oracle'a (niesie wiedzę z przyszłości) — opis ograniczenia,
  nie obowiązek trenowania Studenta w jego stanie.
- Kontrole (raport korekty §5): duplikaty S mogą dostać dodatni score, gdy referencja nie wykorzystała kolumny
  (niedopasowanie referencji ≠ nowa informacja); wolnozmienne kolumny bez informacji (błądzenia losowe,
  przesunięcia) dostają dodatni score z powodu zmienności w czasie residuali — stąd null z przesunięć; pojedynczy
  stump nie wykrywa czystych interakcji (XOR); wybór najlepszej z wielu kolumn daje przewagę selekcji.

## 8. Checkpoint i wznowienie

`data/results/featgen/seq/<oracle>/<hash configu>/`: `state.json` (wersje danych / kodu / configu / semantyki /
maski, zakresy danych przeczytane, etapy: referencja (hash, wersja, wejścia, straty bloków), S, plany faz
(hash, liczba, done), liczniki statusów, najlepszy kandydat, null, decyzja z powodem; zaakceptowane; koszty;
peak RSS), `reference_s<i>.npz`, `stage<i>_<rodzina>.json` (rekordy kandydatów). Zapisy atomowe; wznowienie
odmawia innych wersji, nie liczy ponownie zapisanych kandydatów; test `tests/test_featgen_seqsearch.py`
(przerwany + wznowiony = nieprzerwany, także przy innej liczbie wątków). Magazyn cech
`data/results/featgen/features_v2/` (tylko wiersze development; klucz = kanoniczna specyfikacja z wersją
semantyki). Stan generatora: `featgen/state.py` (npz + nagłówek: format, specyfikacja, klucz, metadane).

## 9. Zastąpione ustalenia pilota 2026-11-08 (historia, nie obowiązuje)

- LightGBM jako baseline i arbiter akceptacji (OOF ≥ 0,2% i ≥ 3/5 bloków), finaliści sprawdzani pełnym modelem,
  rozrzut seedów jako podłoga szumu, metryki decyzji (regret, ε) w selekcji → usunięte z domyślnego przepływu
  (`featgen/experiments/lgbm_pilot_*`, nieuruchamialne bez otwarcia holdoutu).
- Walidacja na wierszach pełnego okresu 2026-08-01 … 2026-09-15 → zakres leży w zarejestrowanym holdoucie;
  zakaz.
- Rundy z wyścigiem wszystkich rodzin i równym budżetem kolumn → wyszukiwanie sekwencyjne.
- Odrzucanie generatorów z rozgrzewką > burn-in (`REJECTED_WARMUP`), w tym VIDYA p ≥ 100 i VP/RP `half_life > 2160`,
  brak `all` → usunięte (§1.3–1.4).
- Wynik = max(stump globalny, boczny) → wariant `global` (max dwóch wariantów to dodatkowa selekcja).
- Wyniki pilota (f4_h0: strata ocen −16%, decyzje bez zmian; f4_h120: ranking proxy niepotwierdzony) pozostają
  wynikami development; nie dowodzą ani braku informacji w cechach, ani gotowości selektora.
