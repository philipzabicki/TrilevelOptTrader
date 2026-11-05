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

Dokładne optimum policzone tym samym wyszukiwaniem od startu okresu (bez ogona, ze śledzeniem ścieżki): pasmo
relaksacji wokół ścieżki zastępczej (relaksacja z karą λ dobraną do ≈ K otwarć, pasmo ±96), wynik przez replay,
zapis `reference_<oracle>.parquet/json` w katalogu targetów; stary punkt BOUNDS_ONLY zostaje bez zmian jako
historyczny. Targety liczone wzdłuż nowej referencji z pasmem wokół niej.

**Wynik (2026-11-05): BLOCKED.** Dokładne przeszukiwanie od startu okresu (gotówka 10 000 USDC, K = 37 795 dla
f64_h0) przepełnia się (limit 8192 żywych pozycji; ponowna próba przy 4096). Ponowna próba przy 32 768 została
pominięta decyzją użytkownika wobec dowodów z f32 (wczesne zapytania przepełniają się przy każdym limicie). Bez
dokładnej referencji nie ma stanów, więc nie ma targetów — partycje f64_h0 i f97.4_h0 obu okresów nie istnieją;
ścieżka przybliżona nie jest podstawiana.

## 6a. Przepełnienia przeszukiwania (status ERROR)

Przy małej gotówce (pierwsze miesiące okresu) i dużym K zaokrąglenie lota rozszczepia wartości wielu niemal
równoważnych kontynuacji poniżej luki relaksacji — przycinanie nie zawęża zbioru pozycji i zapytanie przekracza
limit `search.max_live_positions`. Takie zapytanie ma status `ERROR` (Q i target = null, nigdy 0), wiersz nie jest
kompletny. Limit decyduje wyłącznie o tym, czy zapytanie kończy się `EXACT`, czy `ERROR` — wartość `EXACT` od niego
nie zależy (przeszukiwanie jest deterministyczne, limit tylko przerywa). Limity użyte w każdym wywołaniu przebiegu i
liczby przepełnień: `data/results/oracle_targets/v1/run_notes.json` i raport §8a (f16_h0 pełny: 426 zapytań; f32_h0:
limit 32, ~17–20% zapytań, wyłącznie wczesne miesiące — w próbie diagnostycznej każde ukończone zapytanie f32 miało
1 żywą pozycję). Przedziały [dolna, górna granica] dla takich zapytań (status `INTERVAL`) nie są eksportowane.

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
