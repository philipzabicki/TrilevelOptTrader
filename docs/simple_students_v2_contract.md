# Studenci v2 — wycena MTM i ograniczony pilot uczenia (kontrakt, 2026-11-10)

Instrukcja `TRILEVELOPTTRADER_STUDENCI_V2_MTM_PILOT_20261110.md`. Config (zamrożony przed wynikami):
[`configs/simple_students_v2_pilot.json`](../configs/simple_students_v2_pilot.json). Kod: `src/trilevel_v1/students/`
(`v2common`, `revalue` = A, `teacher` = nauczyciel B, `soft` = cel wyboru akcji, `pilot` = modele B i reguła C,
`report_v2`, `v2run` = sterownik) oraz flaga `mtm_v2` w `oracle_solver` / `oracle_budget` / `oracle_relaxed` /
`oracle_bnb` / `oracle_action_targets.legality` / `replay`. Testy: `tests/test_mtm_terminal.py`,
`tests/test_students_v2.py`. Skrypt `scripts/run_students_v2.ps1`. Raport
[`reports/simple_students_v2_pilot_20261110.md`](../reports/simple_students_v2_pilot_20261110.md). Wyniki (poza gitem)
`data/results/students/v2/<run_id>/{A,B,C}`.

Ten kontrakt zastępuje sprzeczne zapisy v1 (`docs/simple_students_contract.md`): wymuszone zamknięcie terminalne,
blokadę wejść „wyjście przed końcem” i zakaz stanów Studenta w zakresie etapu C. Wyniki v1 pozostają historyczne
(semantyka `close_v1`) i nie są zmieniane w miejscu.

## 1. Czas i holdout (UTC, `[start, end)`)

Rozgrzewka 2025-03-22 10:48 … 2025-04-21 10:48 (43 200 min, poza treningiem); trening Studenta … 2026-08-01;
nauczyciel = okres `calibration` (własna optymalizacja do 2026-08-01, K_calibration istniejących partycji; żadna cena
≥ 2026-08-01); ocena 2026-08-01 … 2026-11-03 (135 360 min, 94 dni). Okres oceny był oglądany w v1 i jest użyty
ponownie za zgodą użytkownika; późniejszy test na nim **nie jest niezależny**. Tylko referencje X okresu oceny czytają
jego ceny i nigdy nie trafiają do treningu.

## 2. Semantyka końca `mtm_v2`

- Koniec zakresu (koniec minuty terminalnej L; w obu okresach L = ostatnia minuta) to **zdarzenie wyceny, nie fill**.
  Pozycja nie jest zamykana z powodu końca testu, foldu, pliku ani chunka.
- `PnL_net(T) = realized + unrealized − opłaty faktycznie zapłacone + funding do T`, `Equity(T) = 10 000 + PnL_net`.
  Wycena = close[L] (dotychczasowy proxy mark: ostatnie ważne close), bez hipotetycznej opłaty wyjścia i bez
  poślizgu. Funding jak dotąd: rozliczenia ściśle wewnątrz (fill wejścia, koniec L), bez dublowania na granicy.
- Replay (`replay(..., terminal="mtm_v2")`): trade z flagą terminal pozostaje otwarty — status `open_at_end`, bez
  exit_time / exit_fee / realized, rekord `open_position` (strona, q, wejście, funding, mark, niezrealizowany wynik).
  Raportowane osobno: otwarcia (`n_openings`), rzeczywiste zamknięcia (`n_closes`), pozycja otwarta na T. MDD i
  miesięczne PnL z ciągłego equity z wynikiem niezrealizowanym.
- Legalność: usunięty warunek „h_min musi się skończyć przed T” (`R_NO_EXIT` nie występuje w `mtm_v2`); h_min wiąże
  rzeczywiste zamknięcia / odwrócenia; akcja nadal wymaga wykonalnego filla.
- Oracle: X[:, L + 1] = wartość MTM (bez opłaty); w DP, granicach relaksacji, ścieżce zachłannej, przycinaniu i
  dominacji wycena L + 1 jest dostępna dla każdej otwartej pozycji niezależnie od wieku, a otwarcie nie wymaga
  wyjścia przed końcem. Granice / etykiety `close_v1` nie są wejściem nowego problemu (osobne klucze wersji).
  Testy: pełny przegląd MTM (`oracle_exhaustive`, terminal "mtm") vs solver / B&B / granice, w tym przypadek, w
  którym stare wymuszone zamknięcie zmieniało optimum.

## 3. Etap A — `legacy_model_revalued_mtm`

Wszystkie 144 zapisane modele v1 + f0, bez refitu, te same cechy (stany generatorów kontynuowane przez 1 sierpnia)
i własny kontekst konta; nowa legalność i wycena. Kontrola: decyzje i predykcje identyczne z v1 przed pierwszą
rozbieżnością (rozbieżność możliwa tylko przy końcu; predykcja może być jedynie nowa — wcześniej nielegalna akcja),
replay = kasa kernela. Zapis sparowanej różnicy vs v1, rzeczywistych wyjść, wyniku niezrealizowanego i
zaoszczędzonej fikcyjnej opłaty. Kontrole FLAT / HOLD_LONG / HOLD_SHORT tą samą metodą. Stare X i kolana Pareto —
historyczne, nie łączone z nowym Y.

## 4. Etap B — nauczyciel MTM trzech Oracle'i

Lista zamknięta, stała kolejność: `f0.5_h0`, `f4_h120`, `f16_h0` (zróżnicowanie ograniczeń, nie ranking v1). Dla
każdego: referencja kalibracji (dokładne `solve_family`, mtm, replay |rel| ≤ 1e-9), targety wszystkich legalnych akcji
(`oracle_bnb`, granice `oracle_relaxed` mtm wokół nowej referencji, statusy jak `oracle_action_targets`, float64),
referencja X okresu oceny. **Bezpiecznik**: 2 h czasu ściennego łącznie i 32 GB RAM całego drzewa procesów na
produkcyjne wyznaczanie nowych referencji i targetów B (bez kodu, testów i A); zegar trwały, kumulowany po
wznowieniach, egzekwowany przez watchdog zabijający drzewo workera (`v2common.run_budgeted`). Po limicie: kompletne
partycje i checkpointy zostają, status `PARTIAL_BUDGET_LIMIT`, modele tylko dla kompletnych wejść, C pomijane.
Cechy kampanii `d511f4fafd7e` świadomie zamrożone (pilot na zastanych cechach).

## 5. Modele B (nowe decyzje wykonawcze instrukcji v2)

Wejście obu: zamrożony BASE+ własnego Oracle'a + kontekst v1 (`ctx_is_long`, `ctx_is_short`, `ctx_hold_left_min`,
`ctx_budget_rate`) — w treningu z nowej referencji, w replayu wyłącznie z konta Studenta. Wiersze: decyzje po
rozgrzewce z k_t ≥ 1 legalną akcją ≠ KEEP z dokładną wartością.

- **L2 baseline**: v1 LightGBM-15 (3 głowy, KEEP = 0, wagi 1/k, 500 iteracji, 15 liści, depth 4, lr 0,03,
  min_data_in_leaf 1000, λ2 10, max_bin 63, deterministyczny CPU, seed 37), polityka v1 (akcja tylko przy przewadze
  > 0). Nowo wytrenowany — właściwy komparator, odróżniany od modeli A.
- **pi0** (`students/soft.py`): jeden LightGBM, 4 surowe logity. A_KEEP = 0, A_a = Q_log(a) − Q_log(KEEP),
  g_a = A_a − min_b A_b, G = Σ g, z = g / G (tylko akcje legalne; nielegalne = maska). loss = −u Σ g log p (softmax
  po legalnych), grad = u(G p − g), hess = u G p(1 − p) (diagonalne przybliżenie, nie pełny Hessian), u = 1 / mean(G)
  treningu; G = 0 → grad = hess = 0; brak wag w Dataset. Wymagany kompletny wiersz (wszystkie legalne akcje
  dokładne). 375 rund × 4 klasy = 1500 drzew (ten sam liczbowy budżet drzew co 3 × 500, nie ta sama pojemność),
  pozostałe nastawy jak L2. Predykcja: legalny argmax logitów, remis KEEP, CLOSE, TO_LONG, TO_SHORT; bez progów,
  balansowania klas, wymuszania transakcji i masek ε. Drzewa skompilowane z `dump_model` (klasa = indeks % 4),
  kontrola = `Booster.predict(raw_score=True)` różnica 0. To przybliżenie uczenia decyzji z kosztami błędów — bez
  gwarancji PnL.

Każdy model fitowany raz na całym dozwolonym treningu, zamrożony, pełny samodzielny replay na okresie oceny z MTM
(FLAT / 10 000, K_eval = floor(f · 94)).

## 6. Reguła C (ustalona przed wynikami)

C tylko gdy B jest kompletne (3 pary) i mediana trzech różnic PnL_net(pi0) − PnL_net(L2) jest **ściśle dodatnia**;
inaczej `SKIPPED_NO_PNL_IMPROVEMENT` (lub `SKIPPED_B_PARTIAL`). Eksploracyjna reguła oszczędzania zasobów na
dozwolonej ocenie, nie niezależny dowód; przy przejściu zostają wszystkie trzy Oracle'e. Limity C (gdyby
uruchomiony): ≤ 2 rundy, ≤ 10 000 stanów na Oracle i rundę, ≤ 180 000 wycen, 2 h / 32 GB łącznie, mieszanina 50/50
nauczyciel / własne stany.

## 7. Wersje i wznowienie

`run_id` = hash(config v2, run v1). Klucze kodu per etap (`v2common.MOD_A` / `MOD_TEACHER` / `MOD_PILOT`); wynik
z innym kluczem nie jest używany ponownie. Ta sama komenda wznawia; osiągnięty limit B / C nie jest ponownie
otwierany (komenda odtwarza status i raport).
