# Oracle V1 — kontrakt (zamrożony 2026-11-04)

Config maszynowy: [`configs/oracle_v1.json`](../configs/oracle_v1.json); populacja i foldy:
[`configs/oracle_population.json`](../configs/oracle_population.json). Kod: `src/trilevel_v1/` (`market.py`,
`oracle_solver.py`, `oracle_exhaustive.py`, `replay.py`, `oracle_targets.py`, `features_v1.py`, `student.py`,
`population.py`, `pareto.py`). Raporty: [`reports/oracle_v1_solver_audit.md`](../reports/oracle_v1_solver_audit.md),
[`reports/oracle_population_oos.md`](../reports/oracle_population_oos.md).

**Oracle** oznacza tu offline generator docelowych pozycji/transakcji korzystający z przyszłości (hindsight).
Nie jest to cenowy oracle Hyperliquid ani model działający na żywo. Cena oracle Hyperliquid występuje wyłącznie
jako źródło ceny odniesienia fundingu (`price_source = oracle_snapshot`).

Oznaczenia pochodzenia reguł: **[E4]** — przejęte z zaliczonego etapu 4 / wcześniejszych decyzji użytkownika;
**[N]** — nowa decyzja implementacyjna tego etapu (2026-11-04), przyjęta, bo dotychczasowa dokumentacja jej
nie rozstrzygała; nie jest starym uzgodnieniem.

## 1. Dane (zamrożone)

- Świece `market-2_parser2.0_cls2.1`, zakres UTC `[2025-03-22 10:48, 2026-11-03 00:00)`, 850 392 minuty
  (trades 850 030, source_gap 362), niepełny 3 listopada poza zakresem **[E4]**.
- Oryginalne świece; 88 płaskich świec O=H=L=C bez zmian (naprawa anulowana przez użytkownika); bez interpolacji,
  usuwania i losowania **[E4]**. Minuta poprawna = `status == trades` i `quality == valid` **[E4]**.
- Funding: rekordy `funding_events` jak zapisane; cena odniesienia = migawka asset_ctxs ≤ settlement, wiek ≤ 300 s,
  w braku close ostatniej zakończonej poprawnej świecy (flaga `trade_close_proxy`, `proxy_after_gap`) **[E4]**.
- Aktualizacja danych nie jest mieszana ze zmianą Oracle'a: zmiana zbioru zmienia `data_hash` i klucze wyników.

## 2. Kontrakt wykonania

| Obszar | Reguła | Pochodzenie |
| --- | --- | --- |
| Kierunki | FLAT, LONG, SHORT; jeden instrument (BTC perp), jedna pozycja naraz | [N] (kierunki czekały na spec Oracle'a) |
| Decyzja | po close minuty t (poprawnej świecy) | [N] |
| Wykonanie | open minuty t+1, jeśli jest **wykonywalna**; w przeciwnym razie decyzja **wygasa** (bez przenoszenia przez lukę) | [N] |
| Minuta wykonywalna i | `valid(i) ∧ valid(i−1) ∧` brak settlementu fundingu w minucie i `∧` czas filla poza oknem niepewności taryfy; i ≥ 1 | [N] |
| Cena filla | open·(1 ± slippage); nigdy high/low; `slippage_bps = 0`, market impact 0, limity płynności pominięte | [E4] |
| Otwarcie | `q = floor_lot(E / (px·(1+f_wejścia)))`, lot 1e-5 BTC (`sizing.max_increase_qty`): ≤ 1× po opłacie i zaokrągleniu, z bieżącego equity przy wykonaniu | [E4] |
| Utrzymanie | q stałe do wyjścia; ten sam kierunek = hold; bez dokładania, piramidowania, częściowego zamykania i redukcji po dryfie | [E4] |
| Zamknięcie | pełne, oba fille rozliczone | [E4] |
| Odwrócenie | zamknięcie + otwarcie na tym samym open: dwa fille, dwie opłaty; nowe q z gotówki po rozliczeniu zamknięcia | [N] |
| Ponowne wejście tą samą stroną na open wyjścia | zabronione (byłoby zmianą q); możliwe od następnej wykonywalnej minuty jako nowa transakcja | [N] |
| Wiele transakcji | dozwolone, sekwencyjnie; każda ma jedno wejście, stałe q, jedno wyjście | [E4] |
| Początek | FLAT, 10 000 USDC; pierwsze wykonanie najwcześniej na open po pierwszej zakończonej poprawnej świecy | [N] |
| Koniec (terminal) | otwarta pozycja zamykana po **close minuty terminalnej L** (ostatnia poprawna minuta horyzontu bez settlementu, z czasem close poza oknem niepewności taryfy); czas filla = koniec minuty L, opłata wg chwili 1 ms wcześniej (jak wyjście etapu 4); flaga `is_terminal` | [N], reguła ceny jak [E4] |
| Niedodatnie equity | brak wejścia przy E ≤ 0 lub q = 0 (status `entry_refused`, bez pozycji i opłaty); brak resetu konta; likwidacja nie jest modelowana — dodatnie equity nie dowodzi wykonalności na giełdzie | [N] |
| Niepełna wycena | settlement bez ceny → horyzont odrzucony (nigdy zero); okno niepewności taryfy → brak filli | [N] |

Warunek terminalny jest jawny i wspólny dla wszystkich porównywanych wariantów (koniec zakresu, foldu lub
okna). Chunk jest jednostką techniczną: nie zamyka pozycji (§6).

## 3. Koszty i funding

- Prowizja: taker, **poziom 0** datowanej taryfy, przy każdym fillu wg jego czasu; bez staking/referral/builder.
  Poziom nie rośnie z własnym wolumenem — konserwatywnie i niezależnie od ścieżki **[N]** (etap 4: tier 0 dla
  jednego wejścia). Zmiana taryfy w trakcie trzymania nie pobiera opłaty.
- Okno niepewności granicy taryfy (2025-05-05 02:00–06:00 UTC w zakresie): żadnych filli, decyzje wygasają **[N]**.
- Funding: jedna płatność na settlement ściśle wewnątrz (czas filla wejścia, czas filla wyjścia):
  `−q·ref_px·rate` (dodatnia stawka: long płaci) **[E4]**. Ponieważ fille nie występują w minutach z settlementem
  (settlement następuje kilkadziesiąt ms po pełnej godzinie), kolejność fill/settlement wewnątrz minuty nigdy
  nie ma znaczenia **[N]**.

## 4. Funkcja celu i porównywalność

- Oracle referencyjny `O00_ref`: maksimum końcowego equity netto w kontrakcie.
- `economic_pnl = realized_price_pnl − fees + funding_cashflows` — zawsze z replayu (§7).
- `optimization_score = declared_utility(equity_path) − declared_regularization`. Warianty: min. czas utrzymania
  i min. edge to ograniczenia (score = equity końcowe); kara za obrót to wirtualna stawka κ dodana do każdej
  opłaty wewnątrz optymalizacji (także w rezerwie sizingu) — score = końcowe equity „wirtualne”. Kara nie jest
  prowizją giełdową: raportowana osobno, nie odejmowana od ekonomicznego PnL.
- Oś Pareto: wspólna miara ekonomiczna z replayu na wspólnym oknie — `log(E_końcowe/E0)` przy tym samym kapitale
  i okresie (monotoniczna funkcja stopy zwrotu netto); MDD, obrót i koszty obok.

## 5. Targety

Wiersz t = decyzja po close minuty t. `target_position[t]` = pozycja Oracle'a w minucie t+1 (po ewentualnym
wykonaniu na open t+1): FLAT/LONG/SHORT. `target_action` ∈ {flat, entry, hold, exit, reverse, terminal_exit}
porównuje ją z pozycją w minucie t (stan znany z historii targetów, więc −1 nigdy nie oznacza jednocześnie
„zamknij long” i „otwórz short”). Pola: `oracle_id, timestamp, decision_time, execution_time, target_position,
current_position, target_action, trade_id, label_start_time, label_end_time, label_dependency_end, is_terminal,
quality_flags`. Ledger zapisuje osobno fille (`fill_entry`, `fill_exit`, `fill_reverse_close`,
`fill_reverse_open`, `fill_terminal_close`) i zdarzenia `funding`.

Student uczy się `target_position` z cech causalnych w chwili t; nie potrzebuje stanu konta (jego replay liczy q
z własnego equity). `label_dependency_end` = koniec horyzontu, na którym rozwiązano Oracle: rozwiązanie globalne
może zależeć od każdej późniejszej minuty horyzontu, więc etykiety z pełnego przebiegu nie są etykietami
walk-forward.

## 6. Solver

### Równania przejść

Strona s = +1/−1, q = |q|. Transakcja otwarta na open minuty j z gotówki E i zamknięta w e (open wykonywalnej
minuty e ≤ L albo terminal e = L+1):

```
q      = floor_lot(E / (pe_s(j) · (1 + f_j)))                pe_s(j) = open_j·(1 + s·k)
E'     = E + q · (X_s(e) − Y_s(j))
Y_s(j) = s·pe_s(j) + f_j·pe_s(j) − s·G[j+1]
X_s(e) = s·px_s(e) − f_e·px_s(e) − s·G[e]                    px_s(e) = open_e·(1 − s·k)  (terminal: close_L)
G[i]   = Σ ref_px·rate po settlementach w minutach < i
```

Dla ustalonego wejścia wynik jest prostą w x = X_s(e): nachylenie q, wyraz wolny E − q·Y_s(j).

### Minimalny wystarczający stan

- Płaski w minucie k: gotówka + flaga „w k zamknięto stronę s” (blokuje tylko ponowne otwarcie s w tym samym
  open). Zaokrąglenie q i zmienna taryfa wykluczają proste skalowanie przez kapitał, więc gotówka musi być
  pamiętana dokładnie.
- Otwarty: (j, s, q, E − q·Y_s(j)). Nie jest zdominowany przez skalar: większe q jest lepsze wyłącznie przy
  korzystnym ruchu ceny, a najlepszy stan według bieżącego equity nie musi być najlepszy w przyszłości. Dlatego
  wszystkie otwarte pozycje są przechowywane jako proste.
- Ograniczenia: min. czas utrzymania h — prosta z j dostępna dla wyjść e ≥ j+h; min. edge ε — wynik netto na
  jednostkę ≥ ε·pe ⇔ x ≥ Y_s(j) + ε·pe (prosta aktywna tylko na tym przedziale); kara κ — stawka f+κ w X, Y i
  sizingu. Żadne z nich nie wymaga dodatkowego stanu.

### Dominacja (jedyne odrzucanie stanów)

Niech V_k^φ(E) = najlepsze końcowe equity ze stanu płaskiego w k z gotówką E i flagą φ. Twierdzenie: V_k^φ jest
niemalejąca w E. Indukcja wstecz po k: (1) FLAT jest zawsze dozwolony, więc V_k^φ(E) ≥ V_{k'}^∅(E) dla k' > k i
V_k^∅ ≥ V_k^s; (2) transakcja o wyniku na jednostkę r < 0 daje V_e(E + q·r) ≤ V_e(E) ≤ wartość pozostania płasko,
więc istnieje polityka optymalna bez takich transakcji; (3) dla r ≥ 0 wynik E + q(E)·r jest niemalejący w E, bo
q(E) jest niemalejące; złożenie z niemalejącą V_e daje niemalejącą wartość każdej opcji, a maksimum funkcji
niemalejących jest niemalejące. Ograniczenia h, ε, κ dotyczą wyłącznie pojedynczej transakcji (ε ≥ 0 wymusza
r ≥ 0), więc dowód obowiązuje dla każdego wariantu rodziny.

Wniosek: spośród historii płaskich w k z tą samą flagą wystarcza najwyższa gotówka. Forward DP liczy
`D_k = max(D_{k−1}, max_j [a_j + q_j·X_s(k)])` (osobno dla zamknięcia long/short); `D_{L+1}` = optimum: każda
wartość D to gotówka rzeczywistej, dopuszczalnej ścieżki (odtwarzanej przez poprzedniki), a indukcja po
punktach płaskich ścieżki optymalnej bez transakcji r < 0 daje D ≥ OPT. Bieżące equity stanów otwartych nie
jest nigdzie używane do odrzucania.

### Algorytm, remisy, chunki

Maksimum po wszystkich wcześniejszych wejściach w punkcie x = X_s(k) liczy drzewo Li Chao na posortowanej
siatce zapytań (osobno long/short): wstawienie i zapytanie O(log M), wstawienie segmentowe (min. edge)
O(log² M). Złożoność O(N log N) czasu, O(N) pamięci; bez macierzy par wejście/wyjście. Kernel Numba nopython
(`cache=True`), float64. Remisy: wyższa wartość, potem mniej transakcji, potem wcześniejsze wejście; dla stanu
płaskiego: kontynuacja przed zamknięciem long przed zamknięciem short. Przetwarzanie w chunkach przenosi cały
stan (drzewa, proste, tablice poprzedników) — wynik identyczny dla każdego rozmiaru chunka (test).

Status `EXACT` = optimum w zadeklarowanym modelu, w arytmetyce float64 (remisy na poziomie ~1e-14 względnie
rozstrzyga reprezentacja float). Brak przybliżeń (beam, kwantyzacja q, przycinanie stanów). Mały pełny przegląd
(`oracle_exhaustive.py`) jest kontrolą, nie dowodem.

## 7. Replay i tolerancje

Replay (`replay.py`) księguje listę transakcji sprawdzonymi elementami etapu 4: `sizing.max_increase_qty`,
`costs.fill_fee` (polityka `raise`), `sim._apply_fill`, referencja fundingu z `benchmark.funding_reference`;
funding dodawany sekwencyjnie per settlement. Nie korzysta z algebry prostych solvera; pełny przegląd ma
osobną pętlę minutową i osobny odczyt taryfy. Każda transakcja jest sprawdzana względem kontraktu (wykonywalność,
nakładanie, terminal, zakaz zmiany q). Replay odtwarza HOLD_LONG/HOLD_SHORT etapu 4 (≤ 1e-6 USDC).

Tolerancje ustalone przed uruchomieniem: fixture'y — pieniądze |a−b| ≤ 1e-9 + 1e-12·|b| USDC (float64 ~1e-16
względnie, < 100 składników ≤ 1e5), akcje/czasy/ceny/q dokładnie; pełny przebieg — pieniądze 1e-9 względnie.
Dla q na pełnym przebiegu raport pokazuje liczbę różnic i ich mechanizm (kolejność sumowania przy kwotach
> ~5e11 USDC przekracza granicę lota lub odstęp float) — nie jest to przedstawiane jako zgodność dokładna.

## 8. Walk-forward

Kalendarz, rejestr i budżet: `configs/oracle_population.json` (zamrożone przed wynikami walidacji). Oracle jest
regenerowany na każdym dozwolonym prefiksie z własnym zamknięciem terminalnym; etykiety treningowe pochodzą
wyłącznie z horyzontów kończących się nie później niż start ocenianego okna; cechy są causalne; feature-fit,
model i próg τ są dopasowywane na wcześniejszych danych (inner-train/inner-val). Wynik walidacji to model
selection; test końcowy uruchamiany raz z zamrożonego wyboru.
