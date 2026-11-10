# Prości Studenci v1 — kontrakt (2026-11-10)

> **Historyczne w części końca okresu.** Od instrukcji v2 (2026-11-10) obowiązuje semantyka `mtm_v2` —
> [docs/simple_students_v2_contract.md](simple_students_v2_contract.md): brak wymuszonego zamknięcia na końcu, brak
> blokady wejść „wyjście przed końcem”, wycena MTM otwartej pozycji. Wyniki v1 (run `40994b2729a1`) pozostają w
> semantyce `close_v1` i nie są zmieniane; ich rewaloryzacja MTM to etap A v2 (`legacy_model_revalued_mtm`).

Instrukcja `TRILEVELOPTTRADER_PROSCI_STUDENCI_PARETO_20261110.md`. Config (zamrożony przed wynikami oceny):
[`configs/simple_students_v1.json`](../configs/simple_students_v1.json). Kod: `src/trilevel_v1/students/`
(`common`, `models`, `policy`, `pipeline`, `pareto`, `report`, `run`). Testy `tests/test_simple_students.py`. Skrypt
`scripts/run_simple_students.ps1`. Raport [`reports/simple_students_v1_20261110.md`](../reports/simple_students_v1_20261110.md).
Wyniki (poza gitem) `data/results/students/v1/<run_id>/`.

Student jest **odrębny od metryki generatorów** (score_v4): uczy się targetów Oracle'a na całym treningu, a cechy
są zamrożonymi zestawami kampanii `d511f4fafd7e` — generatorów nie dopasowujemy ani nie wybieramy ponownie.

## 1. Czas (UTC, `[start, end)`)

| Rola | Zakres |
|---|---|
| Historia | zamrożony szereg od 2025-03-22 10:48 (850 392 minuty), bez nowego pozyskiwania |
| Rozgrzewka | 2025-03-22 10:48 … 2025-04-21 10:48 (43 200 minut = `burn_in_minutes` kampanii); liczy cechy, **zero udziału w treningu** |
| Trening | 2025-04-21 10:48 … 2026-08-01 00:00, cały pozostały development (także bloki rankingu/potwierdzeń generatorów — ponowne użycie danych treningowych, nie test) |
| Ocena | 2026-08-01 00:00 … 2026-11-03 00:00 (135 360 minut, D = 94 dni) |

**Okres oceny = dawny holdout.** Użytkownik jawnie zezwolił (2026-11-10) na jego użycie do porównania prostych
Studentów i na późniejszy test końcowy na tych samych danych. Status w planie/manifeście:
`USED_FOR_SIMPLE_STUDENT_COMPARISON`; późniejszy test **nie jest niezależny ani „nigdy nieoglądany”**. Granica
treningu się nie zmienia; generatory nie są dopasowywane na tym okresie.

## 2. Target, wagi, kontekst

- `y[t,a] = Q_log(t,a) − Q_log(t,KEEP)` partycji `calibration` (własna optymalizacja do 2026-08-01, nigdy prefiks
  tabeli `full`), a ∈ CLOSE, TO_LONG, TO_SHORT; KEEP = 0 bez głowy. Bez przycinania/skalowania, float64.
- Wiersze: decyzje (`row_status` 0, KEEP legalne) po rozgrzewce z `k_t ≥ 1`; para (t, a) ma wagę `1/k_t`; akcja
  nielegalna / bez dokładnej wartości nie ma wiersza (nigdy 0). Te same minuty, targety i wagi dla obu ramion i
  trzech modeli danego Oracle'a.
- Kontekst konta (taki sam dla BASE i BASE+): `ctx_is_long`, `ctx_is_short` (one-hot, oba 0 = FLAT),
  `ctx_hold_left_min = max(0, entry + h_eff − (t+1))`, `ctx_budget_rate = (K − użyte otwarcia) / max((n_okresu − t)/1440, 1/1440)`
  (tylko Oracle'e z budżetem; `budget_rate` metryki). W treningu ze stanów referencji nauczyciela
  (`state_source = oracle_reference`), w replayu **wyłącznie z konta Studenta**. Bez q/cash, trade_id, akcji
  referencyjnej, Q, eps_req.
- Uwaga: wśród minut z `k_t ≥ 1` `ctx_hold_left_min` jest w treningu zawsze 0 (przy niezerowym holdzie brak
  legalnych alternatyw) — kolumna stała; legalność w replayu i tak egzekwuje h_min.
- Zakres interpretacji: uczenie na stanach odwiedzanych przez nauczyciela; Student może odwiedzić inne stany (bez
  RL, DAgger, alternatywnych historii konta).

## 3. Modele (bez HPO, bez early stopping, fit raz na całym treningu)

- **Ridge**: głowa na akcję; `(1/N) Σ w (y − b − Zβ)² + 0,01‖β‖²`, N = minuty treningu z `k_t > 0`, intercept
  bez kary → `alpha = 0,01·N` na sumach; mediana + standaryzacja z treningu (kolumna pusta → 0, stała → skala 1);
  `scipy.linalg.lstsq` (gelsy) na układzie rozszerzonym, float64.
- **LightGBM 7 / 15**: regression L2, lr 0,03, 500 iteracji, min_data_in_leaf 1000, λ1 0, λ2 10, max_bin 63,
  bez baggingu i feature_fraction, liście/głębokość 7/3 i 15/4, seed 37 i wszystkie pochodne seedy = 37,
  `deterministic`, `force_row_wise`, stała liczba wątków; NaN natywnie, ±inf → NaN (oba ramiona, wszystkie modele).
- Akcja bez targetów treningowych: brak głowy, nigdy wybierana (nie „0”).
- Predykcja w replayu i w kontrolach = jedna ścieżka Numba (`models.model_row`); drzewa skompilowane z
  `dump_model()` (reguła numeryczna LightGBM) — kontrola: predykcje użyte w decyzjach = `Booster.predict`
  (różnica 0) i model zapisany = model w pamięci.

## 4. Polityka i replay

Po close t: cechy rynku z t + własny stan → legalność (`oracle_action_targets.legality`: fill wykonalny na t+1,
h_min od rzeczywistego wejścia, pozostałe K własne, strona, wyjście przed końcem, q > 0) → przewagi legalnych akcji
z głową (KEEP = 0) → akcja tylko przy przewadze **ściśle > 0**; remis z KEEP → KEEP; remisy między akcjami:
CLOSE, TO_LONG, TO_SHORT. Bez progu, maski ε i ponownego odejmowania kosztów. Fill na open t+1; lista transakcji
księgowana przez `replay.replay` (prowizje, funding, lot, odwrócenie = dwa fille, terminal po L). Każdy wariant:
FLAT, 10 000 USDC na 2026-08-01, konto nie dziedziczy pozycji nauczyciela; stany cech kontynuowane z końca
development (sprawdzone bitowo z przebiegiem nieprzerwanym; bez resetu i podwójnej świecy). K_eval = floor(f·94)
(reguła rodziny, wspólna dla Studenta i referencji). Opóźnienie dostępności 2 s odłożone; 88 płaskich świec bez
naprawy. Log decyzji per minuta: stan przed, powody legalności, predykcje, akcja, kod wyboru, indeks filla.

## 5. Referencja X i kontrole

X = dokładne optimum `oracle_budget.solve_family` tej samej pary (K_eval, h_min) **na samym okresie oceny** (FLAT,
10 000 USDC, te same koszty i terminal), przez replay (|replay/solver − 1| ≤ 1e-9) — nie wycinek ścieżki
full/calibration. Kontrole FLAT, HOLD_LONG, HOLD_SHORT (wejście na pierwszym wykonalnym open ≥ 1, terminal) — tylko
ekonomiczne, nie muszą spełniać ograniczeń Oracle'a. f0: K = 0, brak modelu, replay kontrolny = FLAT.

## 6. Pareto

X = zwrot netto Oracle'a okresu, Y = zwrot netto Studenta, obie osie maksymalizowane; dominacja ≥ na obu i > na
jednej. Front per model na BASE+ (24 punkty + FLAT/f0 (0, 0)), analogicznie BASE, plus wspólny front wszystkich
wariantów z etykietami. Kolano (zamrożone przed wynikami): różne punkty frontu, min-max osi, odległość prostopadła
od odcinka max-X ↔ max-Y, remis → najmniejszy id; brak kolana przy < 3 różnych punktach, zerowym zakresie lub
odległości < 0,05. Wynik to wstępny podgląd prostych Studentów, nie dowód wyboru Oracle'a.

## 7. Wersje i wznowienie

`run_id` = hash (config, kod obliczeń, LightGBM, dane oceny, manifesty targetów/kampanii/BASE, lista Oracle'i).
`plan.json` zapisany przed oceną. Wariant kończy atomowy `result.json` z `run_id`; wznowienie pomija tylko zgodne
kompletne wyniki; zmiana kodu/konfiguracji = nowy run (bez mieszania). Błąd Oracle'a → `errors/<oracle>.json`
(status, nie 0). Artefakty wariantu: model (`model_ridge.npz` / `model/head_*.txt`), `decisions.parquet`,
`trades.parquet`, `ledger.parquet`, `equity.parquet`, `result.json`.
