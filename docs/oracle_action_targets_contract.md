# Targety Oracle'ów — oceny akcji dla każdej minuty (kontrakt, 2026-11-04)

Instrukcja: `TRILEVELOPTTRADER_INSTRUKCJA_TARGETY_OCEN_AKCJI_CALY_SZEREG_20261104.md`. Config:
[`configs/oracle_action_targets.json`](../configs/oracle_action_targets.json). Kod: `src/trilevel_v1/oracle_relaxed.py`
(relaksacja wsteczna), `oracle_bnb.py` (dokładne Q), `oracle_action_targets.py` (stany, legalność, przebieg,
tabela), `oracle_targets_check.py` (kontrole wszystkich wierszy), `oracle_targets_report.py`. Testy
`tests/test_oracle_targets.py`. CLI `python -m hlhist oracle-targets --stage run|check|report|all`, skrypt
`scripts/run_oracle_targets.ps1`. Raport [`reports/oracle_action_targets.md`](../reports/oracle_action_targets.md).
Rozszerza [kontrakt rodziny](oracle_family_contract.md) (§2 wykonanie, §3 osie, §4 solver, §5 ε v2 bez zmian).

Zakres: wyłącznie targety (oceny akcji). **Bez** Studentów, modeli, cech, BASE, feature-fit, ESN, RL, strojenia
reguł wykonania i łączenia targetów z cechami.

## 1. Zakres danych i rejestr

- `market-2_parser2.0_cls2.1`, 88 płaskich świec bez zmian; bez pozyskiwania, AWS, napraw świec i handlu.
- Okresy z `configs/oracle_family.json`: pełny `[2025-03-22 10:48, 2026-11-03)` (850 392 minuty) i kalibracja
  `[2025-03-22 10:48, 2026-08-01)` (715 032 minuty) — każdy z **własną** optymalizacją, K = floor(f·D) z jego D,
  własnym G* i stanami konta; kalibracja nie jest wycinkiem pełnej tabeli i nie czyta danych po swoim końcu.
- Rejestr: 24 zamrożone pary (f, h_min) z `registry.json` + kontrola f = 0 — bez zmian, bez 15 propozycji rundy 2.

## 2. Wiersz i stan

- Jeden wiersz na `(period_id, oracle_id, decision_idx)`, `decision_idx` = indeks minuty okresu (każda minuta
  źródłowego szeregu, także nieważna / z luką: wiersz istnieje, ceny nie są wymyślane).
- Stan = stan **referencyjnej ścieżki tego Oracle'a** po fillach na openach ≤ t (decyzja po close t, fill na open
  t+1, `state_source = oracle_reference`), w arytmetyce solvera: kierunek, q, indeks i cena wejścia, gotówka
  (przed wejściem dla pozycji), equity mark (close t, bez prowizji wyjścia, z fundingiem), pozostały hold,
  zużyte / pozostałe otwarcia. Każda akcja w wierszu startuje z tego samego stanu; następny wiersz pochodzi z
  referencji. Nie generujemy wszystkich historii konta.
- `row_status`: 0 decyzja; 1 brak wykonalnego filla na t+1 (luka, settlement, okno taryfy — legalne tylko KEEP);
  2 `BOUNDARY_NO_DECISION` (t ≥ L, brak kolejnego filla; maski = granica, brak targetu).
  `terminal_close_after` = pozycja zamykana terminalnie po close L (nie jest decyzją).

## 3. Akcje

| Akcja | FLAT | LONG | SHORT | wewnętrznie (`oracle_budget`) |
|---|---|---|---|---|
| KEEP | czekaj | utrzymaj | utrzymaj | `wait` / `hold` |
| CLOSE | nie dotyczy | zamknij | zamknij | `close` |
| TO_LONG | otwórz LONG | nie dotyczy | zamknij + otwórz LONG | `open_long` / `reverse` |
| TO_SHORT | otwórz SHORT | zamknij + otwórz SHORT | nie dotyczy | `open_short` / `reverse` |

- Odwrócenie = zamknięcie + nowe otwarcie na tym samym open (dwie prowizje, jedno otwarcie z budżetu). Brak
  dokładania tym samym kierunkiem (TO_<własna strona> nie dotyczy). KEEP wymusza brak zmiany tylko na open t+1.
- Powody (`*_reason`): `legal`, `not_applicable`, `boundary_no_decision`, `fill_not_executable`,
  `budget_exhausted`, `min_hold`, `no_legal_exit_before_end`, `zero_qty` (kolejność sprawdzania jak
  `oracle_budget.legal_actions`). Akcja nielegalna nie ma wartości ani targetu (null), nigdy 0.

## 4. Wartość i target

`Q_log(t,a) = max log(E_T / E_initial)` po legalnych kontynuacjach po wymuszeniu a: E_initial = 10 000 USDC na
początku okresu (wspólne dla wszystkich akcji), T = koniec okresu (zamknięcie terminalne), kontynuacja dziedziczy
gotówkę, q, czas wejścia, pozostały hold i **niewykorzystane sloty budżetu K całego okresu** (bez przeliczania K
na pozostałe dni), pełny kontrakt wykonania, lot 1e-5 BTC.

`target_delta_log(t,a) = Q_log(t,a) − Q_log(t,KEEP)`; KEEP = 0; dodatni = lepszy od KEEP. `100·expm1(target)` =
procent różnicy końcowego kapitału względem KEEP. Target istnieje tylko, gdy obie wartości są dokładne. Brak
dodatniej kontynuacji KEEP → `BASELINE_INFEASIBLE` (brak targetu); błąd / brak obliczenia → `ERROR` / `PENDING`.
Brak przycinania, winsoryzacji, skalowania; float64.

**Algorytm (dokładny, współdzielony).**
1. *Relaksacja* (`oracle_relaxed`): ten sam model bez podłogi lota (q = gotówka / (pe·(1+fee))) jest liniowy w
   gotówce: `V = c · F_r(t)`. Wsteczny DP po warstwach r (pozostałe otwarcia) z drzewem Li Chao po
   `Z = pe(1+fee) − Y` daje F, O (otwarcie), W (po zamknięciu), wskaźniki ścieżki zachłannej i sumę względnych
   zysków G tej ścieżki; wavefront po warstwach (wynik niezależny od liczby wątków). Ponieważ solver nigdy nie
   kupuje więcej niż q relaksacji (+1e-14 BTC, pokryte marginesem), `c · F` ogranicza dokładną wartość z góry.
   Przechowywane jest pasmo warstw `[r_ref(t) − 8, r_ref(t) + 128]` wokół pozostałego budżetu referencji; poza
   nim granica = najbliższa przechowywana warstwa powyżej (więcej otwarć nie szkodzi) i granica Lagrange'a
   `min_λ exp(λr)·V^λ` (V^λ: relaksacja bez limitu z karą exp(−λ) za otwarcie).
2. *Dokładne Q* (`oracle_bnb`): DP w przód dokładnego solvera ograniczony do stanów, które mogą jeszcze poprawić
   wynik: płaskie stany — jedna (najwyższa) gotówka na warstwę (dominacja z kontraktu rodziny §4) i dominacja
   „więcej gotówki i otwarć”; pozycje — osobno, odrzucane tylko gdy inna pozycja tej strony, otwarta nie później, z
   nie mniejszym budżetem daje nie mniej gotówki przy każdej wartości wyjścia z możliwego zakresu; stan odcinany,
   gdy jego górna granica ×(1 + 1e-10) < θ (najlepsza wartość osiągnięta przez kompletną legalną ścieżkę; start
   z wyceny ścieżki zachłannej). Bloki 64 minut są pomijane, gdy maksima blokowe wykluczają poprawę.
   Certyfikowany ogon: stan płaski / tuż po zamknięciu o gotówce tak dużej, że strata z zaokrąglenia jego
   zachłannej kontynuacji ≤ `lot·max(A)·G/c ≤ 1e-10` (względnie), kończy się przedziałem
   `[cV(1 − slack), cV(1 + 1e-10)]`. Wartość zapisana = dolna granica; status `EXACT`, gdy szerokość ≤ 1e-9 w log
   (zadeklarowane przed przebiegiem). Bez ogona wynik jest identyczny z `oracle_budget.solve_family` z tego stanu.
3. *Akcja referencyjna* na dokładnej ścieżce optymalnej ma Q = G* (`EXACT_REFERENCE`; próbkowo sprawdzane
   wyszukiwaniem). Pozostałe legalne akcje: jedno zapytanie każda (≤ 2 na minutę).

## 5. Epsilon

`epsilon_semantics = relative_log_growth_v2`, `G_min = (1 − ε)·G*` tej samej pary i okresu (G* w manifeście
partycji). Akcja w zbiorze ε ⇔ legalna i `Q_log ≥ G_min`; kolumna `*_eps_req = (G* − Q_log)/G*` (null przy
G* ≤ 1e-12: f = 0, degeneracja). ε nie zmienia Q ani targetu; brak kopii danych per ε; akcje spoza ε zostają.

## 6. Punkty dawniej BOUNDS_ONLY (f64_h0, f97.4_h0)

Etap rodziny oznaczył te punkty BOUNDS_ONLY wyłącznie z powodu budżetu obliczeń
(`configs/oracle_family.json` budget.max_layers_per_point = 20 000 < K). Dokładne optimum liczy ten sam warstwowy
DP rodziny (`oracle_budget`: `_layer0`, `_run_stack`, `_walk` — ta sama arytmetyka i te same reguły remisów co
wszystkie zapisane referencje rodziny), uruchomiony przez `oracle_targets_ref.solve_resumable`: checkpointy warstw
na dysku co C = ⌊√K⌋ + 1 warstw, stan rekonstrukcji po każdym segmencie, komunikat postępu z RAM. Warstwa k + 1
zależy tylko od warstwy k, więc wynik po wznowieniu jest identyczny (test). Wynik: replay we wspólnej księgowości
(|replay/G* − 1| ≤ 1e-9), N ≤ K, h_min, G* w przedziale starych granic; zapis
`<okres>/<data_hash>_fill/reference_<oracle>.parquet/json`. Stary punkt BOUNDS_ONLY zostaje bez zmian jako historyczny.

Historia: pierwsza próba (2026-11-05, commit `fbfe3b8`) liczyła referencję przycinanym przeszukiwaniem od startu
okresu i przepełniła się (BLOCKED); przyczyna jak w §6a. Ścieżka przybliżona nigdy nie była podstawiana.

## 6a. Przepełnienia przeszukiwania — przyczyna i naprawa

Statusy niepowodzenia `oracle_bnb` są rozróżnione: `live_positions_capacity` (1, lista żywych pozycji pełna),
`flat_layers_capacity` (3, lista płaskich warstw), `event_buffer_capacity` (4, bufor zdarzeń rekonstrukcji ścieżki),
`nonfinite_arithmetic` (5); każdy jest luką obliczeń (`ERROR`, Q i target = null, nigdy 0). Limit kroków skanu
zachłannej ścieżki nie jest błędem (start theta z prostej ścieżki, `GREEDY_FALLBACK`). Liczniki per zapytanie:
otwarte pozycje, odcięte granicą przy otwarciu, zdominowane, żywe odcięte granicą, płaskie odcięte, certyfikowane
ogony, maks. płaskich warstw (`NOUT = 24`).

Przyczyna wszystkich błędów bazy (wyłącznie `live_positions_capacity`; reproduktory f32/f16): stany przeszukiwania
mające do ~140–270 otwarć **więcej** niż referencja w tej samej minucie leżały powyżej zapisanego pasma relaksacji
(`band_up` = 128 warstw nad budżetem referencji). Poza pasmem granica górna pochodzi tylko z luźnej granicy
Lagrange'a, więc takich stanów nie dało się odciąć; theta była już równa G*, a 95–97% żywych pozycji w chwili przepełnienia było zdominowanych
przez nowsze pozycje. Naprawa: szersze pasmo nad referencją (`fill.band_up`: 256 dla f16/f32, 448 dla f64/f97.4) —
ten sam dokładny DP relaksacji, zapisany dla większej liczby warstw (poprawne granice dla każdego stanu, także po
wymuszonych niekorzystnych akcjach; wartości `EXACT` niezależne od szerokości pasma — test i próbki kontrolne
bit w bit). Samo usuwanie zdominowanych pozycji przy starym paśmie nie wystarczyło (pierwsze zapytanie > 20 min).
Zapytanie, które nadal się przepełnia, dostaje nową zapisaną próbę z szerszym pasmem — nigdy powtórzenie z tymi
samymi parametrami.

## 6b. Uzupełnienie (2026-11-05, `oracle-targets-fill`)

Gotowe wartości nie są liczone ponownie. `inventory_before_fill.json` zapisuje sha256 wszystkich plików bazy
(`<okres>/<data_hash>_a66f781559cda44d/`). Kolejka braków `queue_<oracle>.parquet/json` (`<okres>/<data_hash>_fill/`):
klucz (okres, Oracle, decision_idx, akcja, qid), odtwarzalny stan zapytania (kind, s0, j0, q0, cb0, r0, t0), plik
i sha256 referencji, hash zbioru zapytań, przyczyna i limit poprzedniej próby, historia prób bazy. Próby:
`attempts_<oracle>.json` (parametry, limity, hash kodu, commit, wątki, czasy, wynik per status, liczniki, RAM,
próbka kontrolna, replaye), porcje z checkpointami `_ckpt_fill/<oracle>/<próba>/`, wyniki `fillres_<oracle>.parquet`
(ostatni wynik per zapytanie). Przed pierwszą próbą partycji częściowej: 2000 losowych zapisanych zapytań OK tym
samym kodem i pasmem — wartości muszą się zgadzać (inaczej przerwanie). Scalanie: nowa wersja tabeli z zapisanych
wyników bazy i uzupełnień (`build_table`), porównanie komórka po komórce z tabelą bazy: wiersze bez uzupełnień
identyczne, w pozostałych zmieniają się tylko pola wartości (`qstat`, `q_log`, `target`, `eps_req`) i
`row_complete`, a żadna zapisana skończona wartość nie zmienia się. `final_manifest.json` wskazuje pliki gotowego
zbioru 50 partycji (baza / scalona / nowa) z sha256 i sprawdza niezmienność plików bazy; `final_checks.json` —
kontrole wszystkich wierszy (§9) plus K, h_min, `epsilon_semantics`, status referencji i liczba wierszy okresu.

## 6c. Dokończenie (2026-11-07): reproduktory, próby, wznowienie

- **Reproduktory** `data/results/oracle_targets/v1/reproducers.parquet/json` (`--stage repro`, zapis raz,
  deterministycznie): nieudane zapytania f16_h0 obu okresów (per (kind, akcja) pierwsze / środkowe / ostatnie),
  zapytania f32_h0 nieukończone przy `band_up` 256 (próba a1) i najwcześniejsze zapytanie f32_h0 per (kind, akcja);
  w json starty referencji f64_h0 / f97.4_h0. Każda próba uzupełnienia partycji z reproduktorami liczy je jako
  pierwsze (po próbce kontrolnej, tym samym pasmem, pojedynczo: status, czas, RSS, liczniki otwartych / odciętych /
  zdominowanych / maks. żywych) → `repro_<oracle>_<próba>.parquet`; kolejka rusza tylko, gdy wszystkie się kończą
  (inaczej status próby `aborted_reproducers_failed`).
- **Próby**: próba `running`, której proces się zakończył, a nie jest wznawiana z tymi samymi parametrami, dostaje
  status `stopped` (z liczbą zachowanych porcji); nowa próba zapisuje powód (`reason`). Porcja nowej próby:
  min(`chunk_queries`, max(4·wątki, ⌈n/40⌉)) — komunikat postępu i checkpoint także dla małych kolejek. Wznowienie
  tej samej próby używa jej porcji.
- **f16_h0**: `band_up` 448 (zamiast 256) przed pierwszą ukończoną próbą — przy 256 nadal przepełniało się 41 (full)
  i 26 (calibration) zapytań f32_h0, przy 448 te z full kończyły się z max_live ≤ 7. Pamięć pasma (~25,5 GB) nie
  zależy od K.
- **Wznowienie tylko braków**: `scripts/run_oracle_targets_fill_missing.ps1` (refs → queue → fill → merge per
  partycja, jedno zadanie z pasmem naraz); weryfikacja końcowa: `--stage check` i `--stage report`.
- Kontrola końcowa (`final_checks.json`) obejmuje dodatkowo: niezmienione pliki bazy (inwentarz sha256) dla partycji
  bazowych, wynik kontroli zachowania scalenia dla partycji uzupełnionych i zero niezgodnych replayów.
- `fill_code_hash` prób różni się, bo obejmuje cały plik `oracle_targets_fill.py` (zmiany ewidencji i raportu w
  trakcie); kernele liczące wartości (`oracle_bnb`, `oracle_relaxed`, `oracle_budget`, `oracle_action_targets`,
  `replay`) są identyczne od `a0d4c89`, a każda próba partycji częściowej przeliczyła 2000 zapisanych zapytań bit
  w bit (próbka kontrolna).
- **Wynik (2026-11-08): COMPLETE** — 50/50 partycji, zero ERROR/PENDING/INTERVAL, kontrole wszystkich wierszy
  (`final_checks.json`) bez naruszeń; dokładne referencje f64_h0 / f97.4_h0 obu okresów.

## 7. Zapis

`data/results/oracle_targets/v1/<okres>/<data_hash>_<hash kodu targetów>/` (poza gitem): `targets_<oracle>.parquet`
(format szeroki, zstd), `partition_<oracle>.json` (f, K, h, G*, referencja, liczniki, statusy, czasy, RAM,
weryfikacja), `queries_<oracle>.parquet` (wynik każdego zapytania), `replays_<oracle>.parquet`, `manifest.json`,
`checks.json`, `reference_<oracle>.*` (nowe referencje), `_ckpt/` (porcje zapytań, usuwane po partycji),
`migration.json` (partycje przeniesione z poprzedniego hasha kodu po weryfikacji bit w bit; pole `carried_over` w
`partition_<oracle>.json`).
Kolumny: identyfikacja (`period_id`, `oracle_id`, `decision_idx`, `minute_start`, `decision_time`,
`execution_time`), `row_status`, `terminal_close_after`, stan (`state_*`), `ref_action`, `row_complete`, per akcja
`{keep,close,to_long,to_short}_{reason,qstat,q_log,target,eps_req}`. Stałe partycji (f, K, h_min, G*,
`label_end_time = T`, wersje, hashe, `epsilon_semantics`, `schema_version`) — w manifeście.

## 8. Granice użycia

Target zna przyszłość do T: tabela pełnego okresu (`label_end_time = T`) nie jest dzielona na trening/walidację.
Okres kalibracji ma własną optymalizację do swojego końca; przyszłe foldy — własne okresy (implementacja bierze
granice z configu). Stan z referencji nie jest niezależną cechą rynkową.

## 9. Kontrole

Testy: wymuszone akcje vs pełny przegląd (`oracle_exhaustive`), wyszukiwanie vs `oracle_budget.action_values`,
KEEP = 0 / znaki / maksimum = G*, h_min / budżet / CLOSE vs KEEP / koszty odwrócenia, braki ≠ 0, wątki / porcje /
wznowienie, cutoff kalibracji, klucze i ogromne kwoty, rekonstrukcja referencji. W przebiegu: 153 wiersze audytu
rodziny vs dotychczasowe API, replay próbki 24 akcji na partycję + kontrola Q(akcja ref.) = G*. Po przebiegu:
`--stage check` na wszystkich wierszach (schemat, klucz, kalendarz, maski, stosowalność, granice, KEEP, skończoność,
maksimum, stan, czasy, cutoff).
