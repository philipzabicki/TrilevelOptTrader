# Generatory cech i sekwencyjna selekcja per Oracle — kontrakt i trwałe zasady

Stan: 2026-11-09, **wersja 4.0** (score_v4 z trzema stałymi przesunięciami, koszty, kolejność, porównanie
optymalizatorów; §18–§24). Instrukcja nadrzędna: `TRILEVELOPTTRADER_V4_OCENA_KONFIGURACJI_KOSZTY_I_OPTYMALIZATORY_20261109.md`
(zastępuje sprzeczne części v3: 39 dodatkowych wyszukiwań / p_emp / α 0,05 jako domyślny warunek akceptacji, TPE jako
jedyny optymalizator, VP/RP na końcu, równy budżet 128 na generator). Podstawa metryki v3 (§11–§14) **bez zmian**.
Wcześniej: `TRILEVELOPTTRADER_TPE_METRYKA_ZESTAWOW_V3_20261109.md`, `..._INSTRUKCJA_ZBIORCZA_KOREKTA_GENERATOROW_20261109.md`,
`..._GENERATORY_I_PSEUDO_BOOST_GAIN_20261108.md`. Config: [`configs/feature_generators.json`](../configs/feature_generators.json)
(`version` 4.0; sekcje `score_v4`, `optimizers`, `measurement`, `comparison_v4`, `fit_v4`, `superseded_v3`); zamrożona
kopia v3: [`configs/feature_generators_v3.json`](../configs/feature_generators_v3.json) (hash `c47cf6f94d8bb25c`,
`gen3.config_v3()` w `search3` / `controls3` / `report3`); kopia v2: [`configs/feature_generators_v2.json`](../configs/feature_generators_v2.json)
(hash `204ce9ed5147ea50`, czytana przez kod v2 przez `registry.config()`; zawiera też `superseded_1.0`).

Kod v4: `src/trilevel_v1/featgen/` `metric4` (score_v4, stałe przesunięcia, dokładna szybka korekta), `eval4`
(przypadek Oracle + BASE+, równoległa ocena), `opt4` (losowe + perturbacje, TPE, GA), `study4` (study z
checkpointem), `cost4` (koszty), `compare4` (porównanie metod), `controls4`, `search4` (sekwencyjny fit — plan),
`report4`. Kod v3: `gen3` (generatory, pakiety VP/RP 4 horyzonty, przestrzenie, stan), `metric3` (strata, F0,
korekty, score), `tpe3`, `search3`, `controls3`, `report3`; wspólne i niezmienione: `ma`, `indicators`, `profiles`,
`state`, `reference` (kernele), `data`, `common`. Kod v2 (historyczny): `loss`, `probe`, `seqsearch`, `controls`,
`pilot_inventory`, `correction_report`; eksperyment v1: `experiments/lgbm_pilot_*`. Testy: `tests/test_featgen_*.py`
(v4: `test_featgen_v4.py`; v3: `test_featgen_v3.py`, `test_featgen_v3_search.py`). Start:
`scripts/run_feature_selection.ps1` (bez argumentów).

Raporty v4: [`reports/feature_generators_v4.md`](../reports/feature_generators_v4.md) (wnioski),
[`reports/feature_generators_v4_costs.md`](../reports/feature_generators_v4_costs.md) (koszty, kolejność, budżety),
[`reports/feature_generators_v4_optimizers.md`](../reports/feature_generators_v4_optimizers.md) (porównanie metod),
eksport [`reports/featgen_v4_export/`](../reports/featgen_v4_export/).

Raporty v3: [`reports/feature_generators_tpe_v3_pilot.md`](../reports/feature_generators_tpe_v3_pilot.md) (tabela per
Oracle i generator, kontrola przesunięć, porównanie TPE/losowanie, koszt, kampania, ograniczenia),
[`reports/feature_generators_metric_v3_controls.md`](../reports/feature_generators_metric_v3_controls.md) (kontrole
metryki), eksport [`reports/featgen_v3_pilot_export/`](../reports/featgen_v3_pilot_export/). Karty średnich (bez
zmian): [`reports/feature_generators_ma_changes.md`](../reports/feature_generators_ma_changes.md). Historyczne:
[`feature_generators_correction_20261109.md`](../reports/feature_generators_correction_20261109.md),
[`feature_generators_pilot_configuration.md`](../reports/feature_generators_pilot_configuration.md) (v2,
`reports/featgen_pilot_export/`), [`feature_generators_ma_audit.md`](../reports/feature_generators_ma_audit.md),
[`feature_generators_pilot.md`](../reports/feature_generators_pilot.md) (v1, 2026-11-08).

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
6. **Sekwencyjna selekcja per Oracle, całe zestawy (§11–§16, §23).** Każdy Oracle zaczyna od własnego S = BASE;
   kontekst stanu referencji C jest osobny (nie cecha rynkowa), X = [S, C]. Jeden generator naraz przy zamrożonym X
   i F0, nowe study na generator (nic nie przechodzi między generatorami ani Oracle'ami; optymalizator per generator
   z rekomendacji §22, wynik dla optymalizatora = score_v4 §19), kandydat = cała konfiguracja (wszystkie wyjścia;
   VP/RP 4 horyzonty), akceptacja całego zestawu albo jawne pominięcie, odświeżenie F0 przed następnym generatorem.
   Kolejność = zmierzony koszt pełnej oceny v4, od najwolniejszego, także VP/RP (§21). Nie wybieramy najlepszej
   kolumny, horyzontu ani części zestawu.
7. **Bez arbitra-modelu.** Żaden eksperymentalny model (LightGBM, Student) nie jest arbitrem selekcji; nie
   sterujemy akceptacją decyzjami / PnL modelu ani rozrzutem seedów. Referencja jest deterministyczna i jawnie
   wersjonowana (§7.2).
8. **Holdout nieczytany.** Holdout = **2026-08-01 … teraz** (decyzja użytkownika 2026-11-09; częścią zamrożonych
   danych jest fold `T` `configs/oracle_population.json`, 2026-08-01 … 2026-11-03). Nie zmieniać granicy, nazwy
   ani przeznaczenia; nie nazywać go „spalonym” i nie przesuwać początku. Ten etap czyta wyłącznie tabelę
   `calibration` (etykiety do 2026-08-01) oraz OHLCV / BASE sprzed 2026-08-01 (`data.dev_end_index`, `load_targets`
   odmawia innego okresu). Wyniki, które czytały holdout (pilot 2026-11-08), nie są obowiązującym zestawem cech —
   ponowne dopasowanie wyłącznie na development; historia odczytów w raporcie korekty §2.
9. **Uczciwe statusy.** COMPLETE = wykonanie zadeklarowanego przebiegu ≠ sprawdzenie metryki ≠ kalibracja progu ≠
   gotowość dużej kampanii. Próby: `REJECTED` (niedopuszczalna konfiguracja, trial FAIL — nigdy wynik 0),
   `DUPLICATE` (ta sama konfiguracja kanoniczna, liczona osobno), `FAILED_GENERATOR`, `CONTROL_LOSS_ZERO`; etapy v4
   `ACCEPTED_V4` (score_v4 > 0 i potwierdzenie score_v4 > 0 — robocza reguła development), `SKIPPED`; v3 `ACCEPTED`
   / `ACCEPTED_TECHNICAL` są historyczne. score_v4 nie jest prawdopodobieństwem ani p-value. Wynik metryki to nie
   zysk strategii ani wybór Studenta.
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
- v2: domena `half_life` ∈ [30, 200 000] log-jednostajnie + 15% `all`, jeden horyzont na kandydata. **v3: §11** —
  jedna konfiguracja = cztery horyzonty źródła.
- Pilot 2026-11-08 ograniczył **domenę parametrów** (`half_life ≤ 2160`) i usunął `all` — nie definicję per świeca
  ani długość historii (profil liczył się od początku danych); oba ograniczenia usunięte.

## 6. HISTORYCZNE v2: target i strata `adv-sq-1.0` (`featgen/loss.py`) — zastąpione przez §12

- Wiersz decyzyjny: `row_status = 0` i KEEP legalny; target y[i,a] = `target_delta_log` legalnych akcji CLOSE /
  TO_LONG / TO_SHORT w stanie referencji Oracle'a (log kapitału końcowego), KEEP = 0; nielegalne = maska.
- Strata Σ (f − y)² po legalnych akcjach: mierzy kwadrat błędu przewagi akcji nad KEEP w jednostkach logarytmu
  kapitału, bez normalizacji (duże pomyłki ważą kwadratowo); g = 2(f − y), h = 2 (hesjan dokładnie diagonalny, bo
  strata jest sumą niezależnych składników po akcjach). Związek z decyzją: regret argmax ≤ 2·max błąd przewagi.
- **Status: wybór agenta z pilota, nie zaakceptowany kontrakt użytkownika.** Nie zamieniać automatycznie na Huber
  ani wagi minut przełączenia. Alternatywy do uzgodnienia: raport korekty §4.

## 7. HISTORYCZNE v2: metryka stump i wyszukiwanie losowe — zastąpione przez §13–§15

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

## 8. HISTORYCZNE v2: checkpoint `seqsearch`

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

## 10. Wersja 3.0 — przegląd (2026-11-09)

Użytkownik zatwierdził TPE oraz konstrukcję metryki: deterministyczna referencja BASE+, kwadratowa strata przewag
legalnych akcji z równą wagą minut, mała wspólna korekta histogramowa oceniana względem równorzędnej korekty samego
BASE+. Kolejność v3: MA, MACD, BB, KC, ADX, STOCH, CHAIKIN, **VP, RP** (VP i RP ostatnie; końcowe położenie VP/RP
to decyzja użytkownika). STOCH zwraca slowK − slowD jak źródło. Generatory i Studenci to odrębne mechanizmy: nie
trenujemy Studenta, nie dobieramy jego architektury, nie używamy PnL/replayu Studenta jako arbitra, nie handlujemy.

## 11. VP/RP — jedna konfiguracja = cztery horyzonty (`vp4-3.0`, `rp4-3.0`, `featgen/gen3.py`)

- Pakowanie i schemat źródła: horyzonty short, medium, long, all; każdy horyzont to audytowany kernel
  jednohoryzontowy (`vp-2.1` / `rp-2.1`, bitowo jak źródło) z **własnym stanem** od stałego początku akumulacji;
  `all` ma zanik 1 i nie traci wkładów. Zanik, siatka cen, renormalizacja, kolejność aktualizacji/odczytu i reguły
  poprawnych świec bez zmian; brak skończonego okna.
- Parametry jak w źródle: VP wspólne `neighbor_bins`, per horyzont `step`, `local_window`, `sigma_divisor`,
  `min_sigma`, `half_life`; RP wspólne `bin_size`, `neighbor_bins` (+ `wick_power`, `distance_power`,
  `min_reaction_strength` stałe = domyślne źródła), per horyzont `local_window`, `half_life`.
- Wyjścia całej konfiguracji: VP 4 × (2·neighbor_bins + 3) (28 przy 2), RP 4 × 7 = 28; nazwy z horyzontem i
  sufiksami źródła (`vp_<klucz>_<h>_log_density_ratio_to_current_bin_minus_k`, …). Po akceptacji wszystkie kolumny
  trafiają do BASE+ (duplikaty pomijane tylko wewnątrz obliczeń metryki, pełny schemat zachowany).
- Przestrzeń TPE: zakresy `half_life` rozłączne i uporządkowane (VP short [30, 4320], medium [4321, 21600], long
  [21601, 200 000]; RP short [30, 720], medium [721, 10 080], long [10 081, 200 000], log), `all` stały (nigdy nie
  losowany zamiast całej konfiguracji). Domyślne źródła (VP 1440/10080/43200/all, RP 60/3600/20000/all) to test
  zgodności, nie obowiązkowy wynik fitu.
- Dowody: `tests/test_featgen_v3.py` — pakiet = źródło bitowo dla wszystkich 4 horyzontów (domyślny i wariant z
  innymi parametrami per horyzont), porcje z zapisem/odczytem stanu (`gen3.save_state` / `load_state`, npz bez
  pickle) = całość; pełne 28 kolumn. Audyt jednohoryzontowy na 715 032 wierszach development:
  `data/results/featgen/profiles_audit.json` (kod kerneli niezmieniony).

## 12. Strata `adv-sq-minute-1.0` (`featgen/metric3.py`)

- y[i,a] = Q_log(i,a) − Q_log(i,KEEP); KEEP = 0 stała referencja (nie uczone wyjście). A_i = legalne akcje nie-KEEP
  z dokładnym targetem, k_i = |A_i|; wiersze k_i = 0 poza stałą maską (bez sztucznego targetu).
- L_i = (1/k_i)·Σ_{a∈A_i}(F−y)², L = Σ_i L_i (równa waga minut); g = 2m(F−y)/k_i, h = 2m/k_i (hesjan dokładnie
  diagonalny); nielegalne akcje m = 0 (nie target 0). Pochodne sprawdzone różnicami skończonymi.
- Forma sumy wszędzie; λ w jednostkach sumy hesjanu tej straty (suma po legalnych akcjach minuty = 2). Bez Hubera,
  przycinania targetów, wag minut przełączenia i logloss. Raportowany udział top 1% minut w stracie (ciężkie ogony).

## 13. Referencja F0 (`ref-hgb-3.0`) i role danych R → C → V

- `hist_gbdt` z kerneli `featgen/reference.py` (64 biny, głębokość 4, 150 rund, lr 0,1, λ 1, ≥ 1000 minut w liściu,
  co 2. minuta, bez losowania), wagi minut §12, X = [BASE+, C]. Pomocniczy aproksymator selektora, nie Student,
  nie parametr TPE; zamrożony przed oceną kandydatów.
- Schematy na blokach 0..5 po wspólnej rozgrzewce (43 200 min): ranking 1 = R 0–1 → C 2 → V 3; ranking 2 = R 0–2 →
  C 3 → V 4; potwierdzenie = R 0–3 → C 4 → V 5. R kończy się 1440 min przed C, C 1440 min przed V. F0 z R daje
  offset dla C i V; biny X referencji z R, biny korekt (X i Z) z C; na V nic się nie uczy.
- Cache F0 na dysku (`data/results/featgen/v3_cache/`) z kluczem z rzeczywistych wejść: hashe kolumn X, maska,
  y, schemat, wiersze, parametry, wersje straty i referencji — etap pominięty nie wymusza refitu.
- Bloki development służą stabilności wyszukiwania; nie są niezależnym testem (target zależy od przyszłości do
  końca calibration; embargo tego nie usuwa).

## 14. Metryka zestawu (`corr-hist-3.0`, `setgain-3.0`)

- Kontrola F0 + D_X(X), kandydat F0 + D_XZ(X, Z); Z = cały zestaw wyjść. D_X i D_XZ: 8 drzew, głębokość 3, 32 biny,
  lr 0,1, λ 1, ≥ 2000 minut C w liściu, krok liścia ≤ 0,01 na akcję (wartości zapisane przed wynikami); wektor
  liścia 3 akcji z maskami/wagami §12; boosting z offsetem F0 od korekty 0, każde drzewo na gradientach w F0 +
  dotychczasowa korekta; bez losowania; remisy: kolumny X przed Z, progi rosnąco, brak po prawej przed lewą,
  ścisła poprawa. Histogramy: lewe dzieci liczone, prawe = rodzic − lewe; sumy float64; jeden wątek na korektę.
- D_X raz na schemat i etap; X zakodowane raz. Dedup: kolumna Z o kodach (z maską braków) równych kolumnie X lub
  wcześniejszej Z jest usuwana z obliczeń (mapowanie raportowane); bez Z po dedup kandydat = kontrola (score 0).
- score = (Σ_V L_kontrola − Σ_V L_kandydat)/Σ_V L_kontrola po V3 + V4 (te same minuty i wagi); potwierdzenie tą
  samą formułą na V5, liczone dla najlepszego po zakończeniu study (nie wpływa na TPE/ranking). Kontrola zerowa
  (≤ 1e-12 · L(F=0)) → `CONTROL_LOSS_ZERO`, bez score względnego. Raportowane też ΔL i score każdego bloku.
- Znaczenie: przyrostowa użyteczność dla przyjętej klasy korekt, nie dowód informacji niewyprowadzalnej z X.

## 15. TPE (`tpe-3.0`, Optuna 5.0.0, `featgen/tpe3.py`) — w v4 jedna z trzech metod (§22)

- `TPESampler(multivariate=True, group=True, constant_liar=True, n_ei_candidates=24, n_startup_trials=32)`;
  przypięte `optuna==5.0.0` (requirements.txt). Jedno study na (Oracle, etap/generator, hash BASE+, wersja metryki,
  przestrzeń); okresy log-int, typy średnich kategorie, STOCH `slowK_ma_type` warunkowy, kanonizacja (minimalne
  okresy jąder, nieużywany typ przy slowK_period = 1); niedopuszczalna konfiguracja = trial FAIL (`REJECTED`);
  duplikat kanoniczny dostaje zapisany wynik, liczony osobno od unikalnych.
- Partie: koordynator buduje **świeży** sampler z seedem `SeedSequence([37, etap, partia])` i świeże study z
  zakończonymi próbami tego study (w kolejności numerów, rozkłady w JSON) → ask `batch` prób → zapis planu
  **przed** obliczeniami → równoległa ocena bez mutacji samplera → tell po zamknięciu partii w kolejności numerów.
  Stan samplera jest funkcją (seed, etap, partia, zapisane próby), więc wznowienie (także w połowie partii; wyniki
  części partii są zapisywane) daje identyczne propozycje; bez pickle (testy `test_study_resume_mid_batch_and_workers`
  i `test_v3_resume_workers_versions_and_dev_only`). Seed nie zależy od Oracle'a (wspólne wartości cech, osobne
  score).
- Pilot techniczny: 128 unikalnych poprawnych konfiguracji na generator i Oracle (pierwsze 32 zakończone próby =
  losowanie startowe samplera, dalej TPE), partia 8, 8 wątków. To limit próby, nie budżet kampanii.

## 16. HISTORYCZNE v3: akceptacja i kontrola całego wyszukiwania — zastąpione przez §19–§20 (score_v4)

- Replika b: jedno przesunięcie kołowe o_b ∈ [0,1n, 0,9n) (seed `[37, etap, 7919, b]`) wszystkich kolumn każdego
  proponowanego Z łącznie (maska NaN z wartościami; X, targety, maski stałe); nowe study TPE o tym samym budżecie
  i seedach widzi tylko wyniki kontrolne; M_b = maksimum repliki. p_emp = (1 + #{M_b ≥ s})/(B + 1).
- Reguła pełna (ustawienia wykonawcze instrukcji, nie wcześniejsza zgoda użytkownika): s > 0, potwierdzenie > 0,
  p_emp ≤ 0,05 przy B = 39 → `ACCEPTED`. Pilot bez pełnej kalibracji: s > 0 i potwierdzenie > 0 →
  `ACCEPTED_TECHNICAL` (prowizoryczne, nie zestaw docelowy); techniczna próba 3 replik (RP, f4_h0) = test działania
  i kosztu (rozdzielczość 1/4), nie kalibracja. Nie dostrajać progu po obejrzeniu potwierdzenia; brak deklaracji
  globalnej kontroli błędów po generatorach i Oracle'ach. Zmiana budżetu (128 → 10 000) wymaga ponownej kalibracji.

## 17. Checkpoint v3, kampania, ograniczenia

- `data/results/featgen/v3/<oracle>/<hash configu>/state.json` (wersje: dane, config, kod v3, metryka, semantyki,
  Optuna; zakresy danych; etapy: BASE+ przed (hash, kolumny), podsumowanie metryki, klucze study i metryki,
  liczniki, najlepsza próba z wynikami bloków i potwierdzeniem, repliki przesunięć, decyzja z powodem;
  zaakceptowane; koszty; peak RSS) + `stage<i>_<rodzina>[_shift<b>|_randref].json` (próby, plan partii, wyniki).
  Odmowa innych wersji / innego klucza study (brak mieszania wersji metryki w jednym study).
- Duża kampania (wszystkie Oracle'e, 10 000 konfiguracji na generator, B = 39) **nie jest uruchamiana** bez
  osobnej decyzji; konfiguracja `campaign` i koszt w raporcie pilota §7.
- Ograniczenia przybliżonej metryki: raport pilota §8 (zapisane osobno, nie zastępowane przez „testy przechodzą”).

## 18. Wersja 4.0 — przegląd (2026-11-09)

Zaakceptowane przez użytkownika (instrukcja v4 §1), zastępuje sprzeczne części v3:

- optymalizator dostaje **score_v4 = s0 − max(0, s1, s2, s3)** tej samej konfiguracji (§19); 39 dodatkowych
  wyszukiwań, p_emp i próg 0,05 nie są już domyślnym warunkiem akceptacji (kod v3 i raporty zostają jako historia,
  nie blokują ścieżki v4 i nie mnożą jej kosztu);
- porównujemy **losowe + perturbacje, TPE i GA** (pymoo MixedVariableGA ze źródła) na tym samym score_v4; TPE nie jest
  z góry zwycięzcą; rekomendacja per generator (§22);
- **kolejność generatorów = koszt pełnej oceny v4, od najwolniejszego**, także VP/RP (polecenie „VP/RP na końcu” jest
  zastąpione; cztery horyzonty i pełny zestaw bez zmian) (§21);
- **budżet per generator** z czasu: podobny czas etapu → więcej ocen tańszych generatorów (§21, `fit_v4`).

Nie zmieniono (podstawa v3, §11–§14): target y = Q_log(a) − Q_log(KEEP), maski legalności, strata
`adv-sq-minute-1.0` z równą wagą minut, deterministyczne F0 `ref-hgb-3.0` z BASE+ i kontekstu C, korekty
`corr-hist-3.0` (8 drzew, głębokość 3, 32 biny, identyczny budżet kontroli i kandydata), role bloków R → C → V,
score `setgain-3.0` (to jest s0), całe zestawy (VP/RP 4 horyzonty, domyślnie 28 kolumn), STOCH slowK − slowD,
poprawki średnich (VIDYA ze stanem). Zmiana tej podstawy razem z badaniem optymalizatorów jest zabroniona; wyniki
różnych wersji metryki nie są porównywalne jako dowód przewagi metody.

## 19. score_v4 (`setgain-shift4-1.0`, `featgen/metric4.py`)

- Dla parametrów p: Z(p) liczone **raz** (pełny stan, wszystkie wyjścia). s0 = score v3 całego zestawu na właściwych
  minutach (V3 + V4 schematów ranking). s1, s2, s3 = ten sam score tych samych kolumn przesuniętych **wspólnie**
  (kołowo po wierszach development, z maską braków) o trzy stałe odległości. BASE+, targety, kontekst, role bloków,
  maski i wagi zostają na miejscu.
- Każdy wariant dopasowuje własną małą korektę kandydata D_XZ na swojej (przesuniętej) części C — biny z tej części,
  te same reguły — i ocenia ją na swojej części V. F0 i korekta kontrolna D_X są wspólne dla czterech ocen (raz na
  etap). Samo przesunięcie wejść gotowej korekty przy predykcji to inne badanie i go nie zastępuje.
- Wynik ciągły (nie flaga 0/1); wartości ujemne zachowane; gdy wszystkie s1..s3 < 0, kara = 0 (nie premia).
  Brak wyniku któregokolwiek wariantu (CONTROL_LOSS_ZERO) → brak score_v4 (status wariantu).
- Wszystkie cztery oceny są liczone zawsze (bez przerywania po pierwszym niekorzystnym przesunięciu, bez
  przybliżonego score_v4).
- Znaczenie: przybliżona ocena użyteczności odpornej na kontrolę przypadkowej zgodności czasowej. Nie
  prawdopodobieństwo, nie p-value, nie dowód pełnej informacji warunkowej; optymalizator może dopasować się do tej
  oceny (kontrole na szumie w raporcie zbiorczym).
- **Dokładna szybka ścieżka** (wynik bitowo równy `metric3`, testy na danych syntetycznych i rzeczywistych): korekta
  kandydata odtwarza zapisane drzewa kontroli, dopóki żadna kolumna Z nie wygrywa podziału w żadnym węźle (te same
  wiersze, gradienty, liście); histogramy Z budowane w tej samej kolejności i arytmetyce; od pierwszego drzewa z
  wygraną Z — pełny kernel z przeplatanym histogramem (jedna linia cache na (węzeł, kolumna, bin)); binning
  bezgałęziowy z tymi samymi krawędziami (kwantyle numpy). To optymalizacja implementacji, nie zmiana metryki.

## 20. Stałe przesunięcia i zakres wyników

- Trzy różne, niezerowe przesunięcia w [0,1·n, 0,9·n) (reguła v3: min. 10% długości, wykluczony odpowiednik od
  drugiego końca), z ziarna `SeedSequence(sha256(json{reguła v4-shift-1.0, Oracle, sha256 targetów, hash maski,
  liczba wierszy dev, hash BASE+, etap, rola}))`, zapisane w każdym wierszu wyniku. Za mało dopuszczalnych odległości →
  jawny błąd konfiguracji.
- Te same trzy odległości dla wszystkich kandydatów i wszystkich optymalizatorów w identycznym przypadku
  Oracle + BASE+; nie losować ponownie przy ponownej ocenie ani dla innego samplera; nie dobierać pod wyniki.
- Potwierdzenie wybranej konfiguracji: schemat `confirm` (R 0–3 → C 4 → V 5) z **trzema innymi** stałymi
  przesunięciami (rola `confirm`, wykluczone odległości rankingu); s0..s3 i score_v4 raportowane; nie trafia do
  optymalizatora. Robocza reguła przyjęcia: score_v4 > 0 w rankingu i w potwierdzeniu (`ACCEPTED_V4`) — reguła
  development, nie gwarancja wyniku; blok potwierdzający używany wielokrotnie w sekwencji nie jest testem końcowym.
- Przesuwane są gotowe kolumny (nie świece przed generatorem), kołowo; wszystkie kolumny konfiguracji, horyzonty i
  maski braków razem; targety i maski legalności nie są przesuwane. To kontrola offline wyłącznie na development, nie
  przyczynowa cecha live. Oceniane minuty są identyczne między kandydatami; braki → ustalony bin braków.
- Zakres wyniku (`Case.scope`, klucz study): Oracle i sha256 targetów calibration; generator, semantyka i pełne
  kanoniczne parametry (klucz konfiguracji); BASE+ (hash nazw i kolumn) + kontekst + klucze referencji/metryki
  (`StageMetric.key`: hash X, maska, wiersze schematów, parametry F0 i korekt, wersje straty/score); trzy
  przesunięcia rankingu i potwierdzenia; wersja score_v4. Po zmianie BASE+ stary score nie jest reużywany; F0 tylko
  przy identycznych rzeczywistych wejściach (cache po kluczu wejść). Cache kolumn transformacji (Z) może być
  niezależny od targetu, wynik oceny ma zawsze powyższy zakres.

## 21. Koszty, kolejność, budżety (`featgen/cost4.py`, config `measurement`, `fit_v4`)

- Koszt decydujący o kolejności = pełna ocena v4 (generator + 4 warianty), nie sama generacja. Po 100 poprawnych
  unikalnych konfiguracji na generator (pierwsze 10 ⊂ 100; hiperkostki łacińskie 10 + 90, seed 37, zapisane przed
  wynikami), próby 10 i 100 osobno i na zimno (bez gotowego score i Z), JIT i przygotowanie etapu mierzone osobno;
  2 Oracle'e × {BASE, BASEPLUS_V3 = BASE + techniczny zestaw v3 tego samego Oracle'a}; 8 workerów, jeden wątek dla
  prób 10 na BASE, skalowanie 4/8/12/16, korzyść cache; kolejność generatorów przeplatana między przypadkami.
- Koszt jednej ukończonej oceny = czas ścienny próby 100 / 100 (rzeczywista równoległość, nie suma czasów workerów).
  Kolejność: mediana tego kosztu z czterech przypadków, malejąco, remis → stały identyfikator generatora (reguła
  zapisana przed analizą jakości). Niestabilność między przypadkami jest raportowana jako wariant.
- Budżet per generator: n ≈ (T − przygotowanie − potwierdzenie) / (c + o) przy podobnym czasie T na generator
  (warianty 10 / 30 / 60 min w `fit_v4.budgets`; końcowe T nie jest wybrane). Bez mnożnika „każdy następny 2×”.
  Prognozę etapu wolno zaktualizować z jego właściwego BASE+ (zapis zmiany); bez mieszania score między etapami i bez
  zmiany celu w trakcie.

## 22. Porównanie optymalizatorów (`featgen/opt4.py`, `study4.py`, `compare4.py`)

- Metody: `random_refine` (kod v3: 80 losowych, w tym 32 wspólne, potem rundy 8 najlepszych × 3 perturbacje), `tpe`
  (Optuna 5.0.0 jak v3, 32 startowe = wspólny start, partie po 8), `ga` (pymoo 0.6.2 MixedVariableGA z
  `5min_up_down_pred/fit_indicators.py`: MixedVariableSampling, RandomSelection, FitnessSurvival, SBX eta 3, PM eta 7,
  RoundingRepair, UX, ChoiceRandomMutation, eliminacja duplikatów; populacja według reguły źródła
  `compute_indicator_pop_sizes` z base_pop_size 32; liczby całkowite liniowe jak w źródle; minimalizacja −score_v4,
  znak testowany). Ta sama przestrzeń, kanonizacja, reguła duplikatów, score_v4 i przesunięcia; seed zmienia tylko
  propozycje. Nie kopiujemy ze źródła binarnego targetu, starych metryk ani pandas.
- Każda metoda jest deterministyczną funkcją (seed, generator, historia); checkpoint = partie z propozycjami (zapis
  przed oceną), zakończone konfiguracje, zakończone warianty konfiguracji w toku; wznowienie odtwarza partie przez
  optymalizator (porównanie kluczy), więc restart w połowie partii i w trakcie czterech wariantów daje te same
  parametry i score (test). Budżety 128 / 256 / 512 to prefiksy jednego przebiegu; 1024 tylko według zamrożonej
  reguły `comparison_v4.extend_rule`.
- Porównanie per (Oracle, generator, zamrożony BASE+), seedy 37/38/39, jedno study naraz na tej samej puli 8
  workerów, kolejność metod rotowana. Dwa widoki: najlepszy score_v4 vs liczba unikalnych ocen i vs cały czas
  wyszukiwania (proponowanie, duplikaty, oczekiwanie na partie; bezczynność workerów osobno). Potwierdzenie zwycięzcy
  na bloku `confirm` z innymi przesunięciami (nie wraca do algorytmu). Większy BASE+ (f4_h0, BASEPLUS_V3) na
  przedstawicielach wybranych przed wynikami jakości (prosty MA, złożony ADX, profil VP).
- Rekomendacja per generator (metoda, wynik typowy i rozrzut, koszt, przebieg, pewność: wyraźna / słaba /
  niejednoznaczna); bez ogłaszania przewagi z pojedynczego seeda; bez nowych klas optymalizatorów przed rzetelnym
  porównaniem tych trzech.

## 23. Sekwencyjny fit v4 (`featgen/search4.py`, config `fit_v4`) — wykonywany w kampanii §25

    dla konkretnego Oracle:
        S = BASE
        dla generatora w kolejności fit_v4.order:
            nowe study metody fit_v4.methods[g] względem zamrożonego S (własne przesunięcia z hash BASE+ i etapu)
            score_v4 każdej konfiguracji trafia do optymalizatora
            koniec (budżet fit_v4.budgets[wariant]) -> zwycięzca -> potwierdzenie całego zestawu
            przyjęcie (score_v4 > 0 i potwierdzenie > 0) -> S += cały zestaw; pominięcie -> S bez zmian

Każdy generator zaczyna nowe wyszukiwanie z własną historią; nic nie przechodzi między generatorami ani Oracle'ami;
ocena bieżącego generatora nie zmienia S do końca etapu. Wcześniejszych fitów z odczytem holdoutu ani starych
przebiegów porównawczych na BASE nie używać jako etapów ani do wyboru parametrów. (Historycznie, do 2026-11-09:
kampania wymagała decyzji użytkownika — decyzja zapadła, §25.)

## 24. Ograniczenia v4 (nie zapominać)

- score_v4 ocenia tylko przyrost dla przyjętej klasy płytkich korekt przy danym F0; trzy przesunięcia to przybliżona
  kontrola przypadkowej zgodności czasowej, nie kalibracja tła; wybór maksimum z setek konfiguracji nadal zawyża
  wynik, stąd potwierdzenie z innymi przesunięciami.
- Porównanie metod: 2 Oracle'e, 3 seedy, budżety ≤ 512 (wybrane 1024); nie dowód globalnego optimum.
- GPU: zmierzony tylko histogram drzewa korekty (niższa przepustowość niż współbieżne CPU); ścieżka CPU (Numba, wątki)
  jest jedyną wspieraną w kampanii §25.
- Studenci, wybór docelowych (f, h_min, ε), progi wykonania i handel nadal wymagają osobnej decyzji użytkownika.
- **Stan 2026-11-09 (decyzja użytkownika):** pełne porównanie §22 wstrzymane po 9 pełnych study (f4_h0, seed 37: MA,
  MACD, BB × 3 metody) i jednym przerwanym (KC losowe 368/512, wznawialne); bez rozszerzeń do 1024 i bez BASE+.
  Zastępuje je mniejszy plan `comparison_v4.reduced_plan` (f4_h0, seedy 37–38, budżet 256, trzy metody danego
  przypadku równolegle 3 × 5 wątków; opcjonalnie f4_h120 seed 37) — **nie uruchamiać bez decyzji użytkownika**
  (`compare4 --reduced`). Stany i gradienty kontroli trzymane w RAM (dokładne odtwarzanie drzew) są częścią szybkiej
  ścieżki §19. Raport: `reports/feature_generators_v4_status_20261109.md`.

## 25. Kampania zestawów cech per Oracle (2026-11-09, `featgen/campaign4.py`, config `fit_v4.campaign`) — UPOWAŻNIONA

Instrukcja `TRILEVELOPTTRADER_KAMPANIA_ZESTAWY_CECH_PER_ORACLE_20261109.md` (zastępuje wcześniejszy zakaz uruchomienia).

- Oracle'e: 24 pary rejestru targetów (`data/results/oracle_v1/family/registry.json` = partycje calibration
  `final_manifest.json`) — pełny sekwencyjny fit §23; `f0_h0` — kontrola (K = 0, zero legalnych akcji poza KEEP,
  sprawdzane): zestaw BASE bez wyszukiwania, status `CONTROL_FLAT_BASE`. Nie używać 9-elementowej populacji
  `oracle_population.json` jako listy; bez mnożenia przez ε i okresy.
- Kolejność RP → VP → ADX → MACD → CHAIKIN → KC → BB → STOCH → MA; **stałe budżety unikalnych poprawnych ocen**
  RP 170, VP 320, ADX 630, MACD 1000, CHAIKIN 1180, KC 1200, BB 1200, STOCH 1290, MA 1460 (8450 / Oracle, 202 800
  razem). Bez zmian zależnie od wyniku, bez wcześniejszego końca; duplikaty kanoniczne i odrzucone / nieudane
  propozycje nie zużywają budżetu (raportowane osobno); 20 × budżet propozycji bez osiągnięcia budżetu → `STALLED`
  (diagnostyka, nie score). Kontrolna strata zerowa → `NOT_APPLICABLE_CONTROL_LOSS_ZERO`.
- TPE (Optuna 5.0.0, 32 startowe, partie 8, multivariate / group / constant_liar) — bez porównań samplerów. Ziarno
  etapu = sha256(JSON [37, oracle, etap, generator]); wyniki partii przekazywane w kolejności propozycji.
- Wykonanie: `hist-f32` podłączone do sterownika (zwycięzca etapu przeliczany w `cpu-f64` ścieżką tylko-do-odczytu
  `StageMetric4.variant(..., exact=True)`, tolerancja `1e-5 + 1e-3·|ref|`, decyzja na float64, przekroczenie → etap
  raz od nowa w `cpu-f64`) i zmierzone na starcie kampanii: 2 z 8 zwycięzców RP poza tolerancją (przeskoki podziałów
  przy ujemnych s2 / s3) → oczekiwany czas 1,21 × cpu-f64 (zysk tylko 1,044×). **Kampania liczy w `cpu-f64`**
  (najkrótszy czas całego zadania; wartości przekazane TPE = wartości decyzji). Ścieżka weryfikacji zostaje dla
  innych wykonań.
- Procesy uruchamiane z sesji w tle Windows ogranicza EcoQoS do rdzeni E (~48% CPU): `campaign4.high_qos()` wyłącza
  throttling mocy procesu (pomiar: 0,5 → 1,7 oceny RP/s).
- Plan niezmienny `plan.json` (campaign_id = hash planu, w tym hash modułów score v4 `common.V4_SCORE_MODULES`);
  zasoby (`resources.json`: wątki puli, aktywne Oracle'e, globalny limit otwartych konfiguracji, równoległe
  przygotowania) nie są częścią definicji. Jedna pula wątków dla wszystkich aktywnych Oracle'i, wspólne OHLCV/BASE
  tylko do odczytu, przygotowanie etapu (F0, `prange`) pod semaforem z ograniczoną liczbą wątków Numba.
- Wynik per Oracle (`data/results/featgen/v4/campaigns/<id>/oracles/<oracle>/`): `selected_features.json`,
  `stages.csv`, `features_development.parquet` (BASE + wszystkie przyjęte kolumny, klucz row/minute_start, NaN
  bez wypełniania, bez kontekstu Oracle'a i targetów), `generators_state/` (gen3.save_state po ostatniej minucie
  development), `verification.json` (schemat, czas, odtworzenie kolumn, stany końcowe, kontynuacja na odcinku
  wewnątrz development ze stanem zapisanym przed odcinkiem, brak odczytu holdoutu); `shared/` BASE i jego stan na
  końcu development; `manifest.json` 25 Oracle'i z sha256. Małe specyfikacje kopiowane do `reports/featgen_v4_campaign/`.
- Zestawy nie mają potwierdzonej wartości tradingowej ani globalnego optimum; Studenci, (f, h_min, ε) docelowe i
  handel wymagają osobnej decyzji.
