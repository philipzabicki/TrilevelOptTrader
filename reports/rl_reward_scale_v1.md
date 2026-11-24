# RL BTC-PERP: kontrolowane porównanie skali nagrody (2026-11-24)

Polecenie użytkownika z 2026-11-24, gałąź `rl/hyperliquid-env` od `7a90426` (market taker + Market SL / TP).
Porównujemy starą skalę nagrody (`equity_delta_v1`, ×1e-4) z nagrodą równą zmianie equity netto w USDC na krok
(×1,0, czyli 10 000× więcej). Oba warianty trenowano od zera na tych samych trzech seedach.

Gdzie co jest:
- konfiguracja `configs/rl_reward_scale_v1.json`, kod `src/trilevel_v1/rl/reward_scale.py`;
- testy `tests/test_rl_reward_scale.py`;
- małe tabele w `reports/rl_reward_scale_v1/` (`tables.md` zawiera wszystkie tabele, także z każdym checkpointem);
- duże pliki (checkpointy, przejścia diagnostyczne) w `data/rl/runs/reward_scale_v1/` worktree (561 MB).

Odtworzenie całości (wznawialne):

```powershell
python -m trilevel_v1.rl.reward_scale all --out data/rl/runs/reward_scale_v1
```

Kroki pojedynczo: `freeze`, `train [--variant v --seed s]`, `validate`, `select`, `diag`, `report` (te same
argumenty).

## 1. Najważniejsze wnioski

- **Krytyk po zmianie skali uczy się, przy starej skali nie.**
  - USD: explained variance przed aktualizacją, na świeżo zebranej partii, rośnie do 0,8–0,95. Na walidacji, poza
    próbą, wynosi 0,6–0,8 dla checkpointów od 30 mln decyzji.
  - Stara skala: explained variance zwykle od −8 do +0,2, na walidacji mediana −0,05. Norma gradientu krytyka
    wynosi 1e-5–1e-4, a skala wartości docelowych 1e-4.
  - GAE, maskowanie końca epizodu i clipping wartości sprawdziłem testami (sekcja 4). Są poprawne, więc
    przyczyną była sama skala.
- **Lepszy krytyk nie dał zyskownej polityki.**
  - Polityka USD z działającym krytykiem stopniowo zwiększa obrót: 4–8 tys. USD na godzinę przy 100 USDC, 0,05
    likwidacji na epizod. Na walidacji traci od −1,3 do −3,2 USD na epizod.
  - Przy starej skali straty są mniejsze, bo polityka handluje mniej.
- **Wybór checkpointu według PnL na walidacji wskazał wczesne, mało aktywne checkpointy.**
  - Wybrano: USD 5 / 10 / 5 mln decyzji, stara skala 25 / 15 / 60 mln.
  - Żaden z 84 checkpointów nie ma na walidacji wyniku istotnie dodatniego. Najlepszy to +0,012 ± 0,020 USD na
    epizod (stara skala, seed 39, 60 mln).
- **Diagnostyka na A / B / C (wybrane checkpointy, wariant centralny):**
  - wszystkie 18 kombinacji okres × wariant × seed ma ujemny PnL netto;
  - wynik po kosztach bez ruchu BTC jest ujemny wszędzie;
  - USD jest lepszy od starej skali tylko w A (+0,056 USD na epizod, sparowany przedział 95% [+0,032; +0,079]), bo
    płaci mniej opłat. W B i C różnice nie są istotne.
  - Straty są około 10× mniejsze niż polityki z `7a90426` (−0,6 do −1,1 USD na epizod), głównie dzięki wyborowi
    mało aktywnego checkpointu.
- **Wspólne niezaliczone testy spoza RL:** commit bazowy `cb89449` i gałąź mają identyczny zestaw 52 testów
  (wcześniej podawałem 53; ta liczba się nie powtórzyła). Gałąź dodaje 28 testów RL i wszystkie przechodzą.

## 2. Ustalenia i parametry

**Ustalone przez użytkownika:**
- nagroda = zmiana equity netto w USDC na krok; opłaty i funding wchodzą wyłącznie przez equity, bez osobnej kary
  za obrót ani dźwignię;
- trening od zera, te same trzy seedy, do 69 mln decyzji na przebieg;
- checkpoint co 5 mln decyzji, wybór według PnL netto na walidacji;
- A / B / C tylko do diagnostyki; holdout zamknięty;
- siatki SL / TP i rozmiaru, dźwignia 1–40× i ochrona 1% bez zmian.

**Parametry badania** (techniczne, ustalone i zapisane w `plan.json` o 2026-11-24 12:48:51 UTC, przed startem
pierwszego treningu; sha256 konfiguracji `3d3f6f21…`):
- **Walidacja:** ostatnie 8 tygodni i 1 dzień dotychczasowego okresu treningu, 2026-02-03 → 2026-04-01 (9
  fragmentów, ok. 17% dni). Trening: 2025-05-06 → 2026-02-03 (38 fragmentów). Podział jest chronologiczny i
  używa tych samych fragmentów co `7a90426` (sprawdza to kod).
- **Seedy** 37, 38, 39. Seed wyznacza inicjalizację sieci, kolejność fragmentów i starty epizodów. Dla obu
  wariantów są one identyczne; różni się tylko `reward.scale` (test).
- **Budżet:** 1123 iteracje × 61 440 decyzji = 68 997 120 decyzji na przebieg. Harmonogram: 4 przejścia ×
  38 fragmentów × 8 iteracji, ucięty po budżecie.
- **Kryterium wyboru:** najwyższy średni PnL netto na godzinny epizod (od 100 USDC) na walidacji. Wariant
  wykonania centralny, polityka deterministyczna (moda każdego elementu akcji). Przy remisie wygrywa wcześniejszy
  checkpoint. Kandydaci: 13 checkpointów okresowych i końcowy.
- **Ocena:**
  - walidacja: 256 środowisk × 2 epizody na fragment, seed 5037, 4608 epizodów na checkpoint;
  - diagnostyka: seed 4037, czyli te same starty co ocena `7a90426`.
- **Hiperparametry PPO** bez zmian względem `7a90426`: γ 0,999, λ 0,95, clip 0,2, entropia 0,01, strata krytyka
  smooth L1, bez clippingu wartości, normalizacja przewag.

Trening: 6 przebiegów po 1356–1410 s.

## 3. Wyniki

### Wybrane checkpointy (walidacja, USD na epizod)

| wariant | seed | checkpoint (mln decyzji) | PnL netto | ± SE | ruch BTC | opłaty | obrót USD | EV krytyka (walidacja) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1e-4 | 37 | 25,0 | −0,010 | 0,060 | +0,214 | 0,218 | 485 | −1,66 |
| 1e-4 | 38 | 15,1 | −0,054 | 0,015 | −0,020 | 0,033 | 73 | −0,24 |
| 1e-4 | 39 | 60,0 | +0,012 | 0,020 | +0,092 | 0,076 | 168 | 0,48 |
| USD | 37 | 5,0 | −0,232 | 0,076 | +0,046 | 0,265 | 589 | 0,59 |
| USD | 38 | 10,0 | −0,005 | 0,052 | +0,134 | 0,136 | 302 | 0,07 |
| USD | 39 | 5,0 | −0,002 | 0,013 | +0,033 | 0,033 | 74 | 0,88 |

Średnio dla wszystkich checkpointów na walidacji:
- stara skala −0,26 USD na epizod (końcowe −0,61);
- USD −1,28 (końcowe −2,43);
- obrót końcowych checkpointów: 1,6 tys. wobec 6,8 tys. USD na epizod.

### A / B / C: PnL netto na epizod (USD, średnia z 3 seedów; szczegóły per seed w `tables.md`)

| okres | stara skala | USD | USD − stara (sparowane, 95%) | ruch BTC USD − stara | opłaty USD − stara |
|---|---:|---:|---:|---:|---:|
| A | −0,085 | −0,029 | +0,056 [+0,032; +0,079] | +0,028 | −0,029 |
| B | −0,115 | −0,070 | +0,046 [−0,004; +0,093] | +0,017 | −0,029 |
| C | −0,047 | −0,059 | −0,013 [−0,053; +0,033] | +0,004 | +0,013 |

- PnL z ruchu BTC na epizod jest w przedziale −0,06…+0,08.
- Wynik po kosztach bez ruchu BTC, czyli wykonanie względem mark, opłaty i funding, wynosi od −0,009 do
  −0,20 i jest ujemny we wszystkich 18 kombinacjach.
- Fillów maker jest 0, więc wszystkie transakcje są taker.

### Ekspozycja: wartość pozycji / equity, osobno od ustawionej dźwigni

- W minutach z pozycją mediana ekspozycji wynosi 0,2–2,0, p95 0,7–20, maksimum 20–71.
- Udział minut z ekspozycją > 40 wynosi 0–1,3%. Takie wartości pojawiają się, gdy equity spada przy otwartej
  pozycji, i to one prowadzą do likwidacji.
- Średnia ustawiona dźwignia to 1,2–14×. Ekspozycja jest zwykle dużo niższa (mediana ekspozycja / dźwignia
  0,1–0,8), bo wybierany jest ułamek wolnej siły nabywczej. Przykład: stara skala, seed 39, ustawia średnio 9–14×
  przy medianie ekspozycji 0,5–1.
- Polityki USD z seedów 37 i 39 są w pozycji tylko 14–61% minut, polityki starej skali 82–99%.

### Obrót i opłaty według źródła (na epizod)

- Decyzja agenta: 20–409 USD obrotu, 0,009–0,18 USD opłat.
- SL / TP: 0,1–58 USD obrotu, 0–0,026 USD opłat.
- Likwidacje: 0 poza jednym przypadkiem (stara skala, seed 38, A: 0,55 USD).
- Zamknięcie na końcu epizodu nie występuje: mtm_v2 wycenia otwartą pozycję po mark, bez wymuszonego zamknięcia.
  Kolumna jest raportowana jako 0.

Liczby wyjść SL / TP podaje `tables.md`. Rozkład próg → wykonanie ma to samo ograniczenie rozdzielczości mark (raz
na minutę) co w `reports/rl_taker_tpsl_v1.md`.

## 4. Diagnostyka krytyka i sprawdzenie GAE

Zapisywane co iterację: skala wartości docelowych (średnia, odchylenie, średnia |·|), explained variance przed i po
aktualizacji oraz normy gradientu krytyka i aktora przed clippingiem. Na walidacji liczona jest explained variance
krytyka względem λ-zwrotów epizodów walidacyjnych, tym samym wzorem co w treningu.

Mediany z okien 5 mln decyzji (pełna tabela w `tables.md`):

| | EV przed aktualizacją | odchylenie wartości docelowych | norma gradientu krytyka |
|---|---|---|---|
| 1e-4, 0–20 mln | −7,7 … −1,9 | 1e-4 … 9e-4 | 2e-4 … 3e-3 |
| 1e-4, 20–69 mln | −1,1 … +0,24 | ≤ 4e-4 | ≤ 1e-4 |
| USD, 0–10 mln | ≈ 0 | 0,14–0,43 | 0,12–0,32 |
| USD, od 30–45 mln | 0,8–0,95 | 5–12 | 1–5 |

Przy USD krytyk zaczyna przewidywać zwroty dopiero, gdy polityka zaczyna trzymać większe pozycje. Na początku
zwroty są bliskie zera i niemal nieprzewidywalne, więc EV ≈ 0.

Test `tests/test_rl_reward_scale.py` sprawdza, mimo że krytyk USD się uczy:
- GAE torchrl z treningu na ręcznie zbudowanej partii zgadza się z niezależną rekurencją;
- epizod ucięty jest bootstrapowany wartością końcowej obserwacji, a zakończony ekonomicznie nie;
- ślad λ jest przecinany na każdym końcu epizodu;
- `average_gae` normalizuje tylko przewagę, a nie wartość docelową;
- strata PPO nie obcina wartości (`clip_value=None`);
- oś czasu partii z kolektora jest ostatnim wymiarem o nazwie `time`, a następna obserwacja w kroku t jest
  obserwacją w kroku t+1 poza końcem epizodu.

## 5. Zmiany w kodzie

- **Silnik** (`engine.rs`, `lib.rs`): nowe pola kroku `fees_tpsl`, `turnover_tpsl` (wykonania zleceń SL / TP),
  `fees_liq`, `turnover_liq` (likwidacje) i `lev_after`. Część agenta = suma − oba. Testy Rust sprawdzają przypisanie
  przy wyzwoleniu SL i przy likwidacji: 39/39.
- **`train.py`:**
  - `--max-iterations` i `--ckpt-every`;
  - checkpointy z aktorem i krytykiem (zapis atomowy), `load_critic`;
  - diagnostyka krytyka w `metrics.parquet`;
  - `run.json` zawiera listę checkpointów.
- **`reward_scale.py`:**
  - podział, zamrożenie planu (odmowa zmiany po starcie), trening wariantów;
  - szybka, deterministyczna ocena kolumnowa, bez pętli po wierszach, z λ-zwrotami krytyka;
  - wybór, diagnostyka A / B / C (ekspozycja, źródła obrotu i opłat) i raport.
- **Testy:** `tests/test_rl_reward_scale.py` (6). RL razem: 32/32 (`test_rl_env`, `test_rl_taker_tpsl`,
  `test_perf_policy`, `test_rl_reward_scale`).
- **Pełny zestaw repo:** `reports/rl_reward_scale_v1/test_suite_comparison.json`. Na `cb89449` i na gałęzi pada
  ten sam zestaw 52 testów, m.in. `test_student_expanding` 22, `test_oracle_external_opt` 7, `test_students_v2` 5.
  Żaden nie pada tylko na gałęzi.

## 6. Ograniczenia i otwarte kwestie

- **Testnet nie został wykonany:** brak zasilonego konta (zmienne `HL_TESTNET_*` nieustawione). Reguła marginu przy
  odwróceniu, obniżenie dźwigni i zachowanie progów SL / TP po zamknięciu lub odwróceniu pozostają założeniami
  (config `assumptions` w `configs/rl_env_taker_tpsl_v1.json`).
- **Wybór checkpointu nagradza bezczynność.** Kryterium PnL wybiera checkpoint, który handluje najmniej, bo
  polityka nie ma przewagi pokrywającej opłaty. Wybrane polityki nie są dowodem umiejętności.
- **Walidacja 2026-02..03** leży przed okresami A / B / C. Cechy t221 dobierano na danych przed 2026-06-02, więc
  walidacja nie jest niezależna od wyboru t221.
- **Krytyk USD działa, a polityka i tak zwiększa obrót w stronę strat.** Na walidacji ruch BTC daje +0,4…+1,0 USD
  na epizod przy 2–3 USD opłat. To wynik środowiska i nagrody bez kary za obrót.
- **Do decyzji użytkownika (nic z tego nie uruchomiłem):**
  - kara za obrót lub opłaty w nagrodzie;
  - inne siatki rozmiaru / dźwigni;
  - mniejsza entropia lub krótszy horyzont;
  - większy budżet;
  - inne kryterium wyboru;
  - push i merge.
