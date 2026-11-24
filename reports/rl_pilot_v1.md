# Pilot RL BTC-PERP: zamrożona polityka poza okresem treningu (2026-11-24)

Polecenie użytkownika z 2026-11-24. Model wykonania z `532bfdd` (hyb, kalibracja centralna, `replay_depth`).
Konfiguracja `configs/rl_env_pilot_v1.json`, kod `src/trilevel_v1/rl/pilot.py`, uruchomienie
`scripts/run_rl_env.ps1 -Pilot`. Tabele: `reports/rl_pilot_v1/`. Duże pliki (transitions, checkpoint) są w
`data/rl/runs/pilot_v1/`.

## 1. Konfiguracja pilota

- **Ustalone przez użytkownika:**
  - start 100 USDC, konto isolated;
  - cechy t221, decyzja co minutę;
  - akcja z dwóch niezależnych elementów: zlecenie (typ, strona, krok ceny, ułamek ilości) i dźwignia docelowa;
  - trening na kalibracji centralnej z `replay_depth`.
- **Pola puste (null) w `configs/rl_env_v1.json`** dostały w pilocie jawne wartości (`pilot_values`). Pochodzą z
  `configs/rl_env_exec_hyb_smoke_v1.json` i **nie są decyzjami użytkownika**. Konfiguracja docelowa się nie zmienia.

  | pole | wartość pilota |
  | --- | --- |
  | `obs_delay_ms` / `action_latency_ms` | 200 / 300 (odniesienie z porównania S3 / Tardis, nie pomiar live) |
  | `episode_len_ms` / `warmup_ms` | 3 600 000 (1 h, 60 decyzji) / 300 000 |
  | `cancel_model` | proportional |
  | `max_open_orders` | 4 |
  | `min_equity_terminate_usd` | 1,0 |
  | `close_slippage` | 0,01 |
  | `price_steps` | −1, 0, 1, 5, 20 |
  | `size_fracs` | 0,1; 0,25; 0,5; 1,0 |
  | `leverages` | 1, 2, 3, 5, 10, 20, 40 |

  Test `test_pilot_config_explicit_values_and_policy_input` sprawdza, że pilot wypełnia dokładnie pola null, a
  pozostałe są równe konfiguracji docelowej.
- **Okresy pilota** (wartości techniczne, nieuzgodnione). Wszystkie leżą po granicy dopasowania cech t221
  (2026-06-02) i przed holdoutem (2026-08-01):
  - trening: 2026-06-02 → 06-23 (`btc_20260602_21d`);
  - ocena A: 2026-06-23 → 07-02 (`btc_20260623_9d`), okres tuż po treningu;
  - ocena B: 2026-07-09 → 07-23 (`btc_20260709_14d`).

  **Żaden z okresów oceny nie jest niezależny od wyboru t221.** Okres A to okno wyboru epok Studenta, a okres B
  leży w lipcowym replayu, na którym wygrał trial t221. Kadencja S3: do późnego czerwca ~0,54 s, potem ~5,4 s.
- **Trening (wartości techniczne):** PPO, 1024 epizody × 60 kroków × 300 iteracji (18,4 mln decyzji), seed 37,
  ukryte 128, lr 3e-4, 285 s.
  - Strata kapitału w treningu na iterację (1024 epizody) spadła z −9 360 do −886 USD; opłaty z 7 297 do 701 USD.
  - Polityka po treningu nadal traci.
  - Checkpoint zamrożony: `policy.pt`, sha256 `da5deb37…6ceac` (`reports/rl_pilot_v1/policy.sha256`).

## 2. Wejście polityki

- **Wejście polityki** = 19 pól stanu własnego konta, pozycji i zleceń + 163 kolumny t221, razem 182 wartości.
  - Pola konta: pozycja, wejście, margin, upnl, kapitał, dźwignia, wolne saldo, cena likwidacji, własne zlecenia
    (cena, pozostała ilość), postęp epizodu, własne zdarzenia ostatniego kroku.
  - Ceny są w bp względem ceny mark z danych giełdy, która jest taka sama w każdym wariancie wykonania.
- **Wyłącznie w silniku i diagnostyce kroku zostają:**
  - symulowany bid / ask i poziomy arkusza;
  - wiek migawki S3, źródło estymacji, flaga szerszej grupy kalibracji;
  - symulowana kolejka przed własnym zleceniem.

  Do diagnostyki trafiają pola `est_px`, `est_sz`, `est_source`, `est_wide`, `snapshot_age_s` i
  `arrival_snapshot_age_s`.
- **Maska akcji** zależy tylko od konta i ceny mark. Czy zlecenie przetnie arkusz, rozstrzyga model wykonania
  dopiero w chwili dotarcia (np. odrzucenie ALO_CROSS).
- **Testy niezmienności wejścia:**
  - Rust `account_policy_input_is_identical_across_execution_variants`: ten sam stan konta z pozycją i zleceniem
    oczekującym daje w wariantach S3, cal i simple identyczną obserwację i maskę. Obserwacja silnika w tych
    wariantach się różni, więc test nie jest pusty.
  - Python `test_policy_input_does_not_depend_on_the_execution_variant`: cały tensor z t221 i maski przez 30 minut
    są równe bitowo dla central, adverse i simple.

## 3. Warianty wykonania w ocenie

- **central**, **adverse**: tabela hyb (`configs/rl_exec_table_hyb_v1.json`) z `replay_depth`.
- **simple** (nowe, tylko do oceny):
  - najlepsza cena = ostatnia transakcja ± połowa spreadu;
  - zlecenie przecinające wykonuje się w całości po najlepszej cenie ± poślizg, nigdy poza limitem;
  - brak modelu głębokości;
  - zlecenia oczekujące korzystają z tego samego modelu kolejki co pozostałe warianty.

  Parametry:
  - połowa spreadu = **0,0467 bp**: mediana z dni kalibracyjnych Tardis BBO, minuta + 300 ms, 11 507 próbek
    (`half_spread_calibration_days.json`);
  - poślizg **1,0 bp**: wartość pilota, niemierzona i nieuzgodniona.
- Ta sama polityka, te same seedy i te same starty epizodów: 256 środowisk × 4 epizody = 1024 epizody po 1 h na
  każdy okres i wariant. Polityka deterministyczna (moda rozkładu).

## 4. Wyniki: PnL na epizod (USD, start 100 USDC, 1 h)

Rozkład PnL (tożsamość silnika, reszta ≤ 3e-12 USD):
- **ruch BTC** = pozycja × zmiana mark;
- **wykonanie** = Σ ilość ze znakiem × (mark w chwili filla − cena filla);
- **opłaty**, **funding**.

| okres | wariant | PnL | ruch BTC | wykonanie vs mark | opłaty | funding |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A 06-23…07-02 | central | −0,1048 | −0,0490 | +0,0234 | −0,0788 | −0,0004 |
| A | adverse | −0,0851 | −0,0305 | +0,0242 | −0,0785 | −0,0004 |
| A | simple | −0,0136 | +0,0424 | +0,0202 | −0,0756 | −0,0005 |
| B 07-09…07-23 | central | −0,0681 | −0,0013 | +0,0221 | −0,0895 | +0,0006 |
| B | adverse | −0,0672 | −0,0005 | +0,0221 | −0,0894 | +0,0006 |
| B | simple | −0,1204 | −0,0376 | +0,0209 | −0,1043 | +0,0006 |

Różnice sparowane po epizodach (95% bootstrap):

| okres | porównanie | różnica PnL | 95% CI |
| --- | --- | ---: | --- |
| A | adverse − central | +0,020 | −0,009…+0,050 |
| A | simple − central | +0,091 | −0,023…+0,215 |
| B | adverse − central | +0,001 | −0,002…+0,004 |
| B | simple − central | −0,052 | −0,117…+0,008 |

- Polityka traci w obu okresach i we wszystkich wariantach. **Główny koszt to opłaty**, nie ruch BTC.
- Cena wykonania względem mark jest dodatnia. Pochodzi z filli maker: kupno poniżej mark, sprzedaż powyżej.
- Kalibracja niekorzystna praktycznie nie zmienia wyniku, bo polityka prawie nie bierze płynności. Wypełnione
  zlecenia taker to ~0,8% decyzji w okresie A i 2,5% w okresie B.
- Wszystkie przedziały różnic obejmują zero.
- Różnice simple − central wynikają głównie z ruchu BTC, czyli z innej ścieżki pozycji, a nie z ceny wykonania.
  Przyczynę opisuje rozdział 6.

## 5. Raporty osobne

**Zlecenia powyżej 4 000 USD: 0 we wszystkich wariantach.**
- Przy 100 USDC ilość zlecenia otwierającego to co najwyżej wolne saldo × dźwignia ≤ 4 000 USD.
- Zlecenie odwracające mogłoby przekroczyć 4 000 USD (pozycja + wolne × dźwignia), ale polityka takich nie złożyła.

**Fille zależne od niezweryfikowanej kolejki** (zlecenia oczekujące, model L2 + fille, brak L4):

| okres | wariant | fille maker | nominał maker USD | udział w obrocie | wykonanie maker USD | opłaty maker USD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | central | 4 859 | 302 341 | 79% | +25,2 | 45,4 |
| A | adverse | 5 077 | 303 896 | 80% | +26,1 | 45,6 |
| A | simple | 15 137 | 406 477 | 92% | +22,2 | 61,0 |
| B | central | 3 402 | 373 561 | 83% | +22,8 | 56,0 |
| B | adverse | 3 447 | 374 081 | 83% | +22,8 | 56,1 |
| B | simple | 22 828 | 653 495 | 97% | +21,7 | 98,0 |

- **79–97% obrotu i cały dodatni składnik ceny wykonania zależą od niezweryfikowanego modelu kolejki.**
- Wynik pilota jest więc przede wszystkim oceną modelu kolejki, a nie modelu IOC.
- Wykonania z głębokości replayu poza skalibrowaną najlepszą ofertą: 0 BTC.
- Reszta anulowana z braku danych o głębokości: 0 BTC.
- Ograniczenia danych (`data_limited`): 0.

**Odwrócenia objęte założeniem o marginie** (zlecenie bez reduce-only przeciwne pozycji i większe od niej):

| okres | wariant | zlecenia odwracające | wypełnione | odrzucenia MARGIN |
| --- | --- | ---: | ---: | ---: |
| A | central / adverse / simple | 23 / 22 / 13 | 0 | 0 |
| B | central / adverse / simple | 2 / 2 / 3 | 0 | 0 |

- Żadne odwrócenie się nie wykonało.
- Przy obecnej regule ilości (pozycja + wolne saldo × dźwignia, bez marginu zwalnianego przez zamknięcie)
  odwrócenie z definicji mieści się w marginie, więc odrzuceń MARGIN nie ma.
- Założenie działa więc przez **wielkość** zlecenia odwracającego, a nie przez odrzucenia.

## 6. Zachowanie polityki i uwaga o wariancie simple

Skład decyzji, okres A, central:
- IOC 60% (prawie wyłącznie krok −1, czyli limit po niekorzystnej stronie najlepszej oferty: nigdy nie przecina,
  działa jak „nic nie rób” bez opłaty);
- ALO 35%;
- GTC 2,5%, noop 2,3%, cancel 1%.

Dźwignia docelowa: 1× 35%, 3× 28%, 5× 13%, 10× 11%. Pozycja jest otwarta w 92% minut.

ALO z krokiem −1 to zlecenie jeden krok wewnątrz spreadu:
- w central / adverse 98,7% z nich kończy się odrzuceniem ALO_CROSS, bo kalibrowany spread to zwykle 1 tick;
- w simple ~97% takich zleceń czeka w arkuszu i często się wykonuje. Najlepsza cena simple to ostatnia transakcja
  ± 0,0467 bp, zaokrąglona od tradera, czyli **spread 2 ticki zamiast 1**.

Dlatego wariant simple daje 3–7 razy więcej filli maker i inną ścieżkę pozycji. Jego różnica PnL wobec central to
głównie efekt tej rozbieżności, a nie poślizgu IOC (wypełnione IOC to ~0,2% decyzji). **Prosty model
spreadu z ostatniej transakcji zawyża dostępność pasywnego wejścia wewnątrz spreadu.** Wynik simple nie powinien
służyć do oceny strategii pasywnych.

## 7. Ograniczenia

- Krótki trening techniczny z nieuzgodnionymi hiperparametrami. Polityka traci i wykorzystuje akcje-bezczynności.
- Okresy oceny nie są niezależne od wyboru t221.
- Reguła odwrócenia nie jest potwierdzona na testnecie. Fille maker zależą od modelu kolejki bez L4.
- Mark z danych giełdy aktualizuje się co kilka sekund. Składnik „wykonanie vs mark” zawiera więc też opóźnienie
  mark względem rynku; jest ono takie samo we wszystkich wariantach.

## 8. Testy i komendy

- Rust 30/30, w tym nowe:
  - `simple_ioc_fills_whole_order_at_best_plus_slippage_never_beyond_the_limit`
  - `pnl_decomposition_adds_up_to_the_equity_change`
  - `account_policy_input_is_identical_across_execution_variants`
  - asercja `act_reversal` w teście reguły odwrócenia.
- Python 21/21 (`tests/test_rl_env.py`, `tests/test_perf_policy.py`), w tym:
  - `test_pilot_config_explicit_values_and_policy_input`
  - `test_policy_input_does_not_depend_on_the_execution_variant` (dwa seedy).
- Komendy:

  ```powershell
  scripts/run_rl_env.ps1 -Build -Pilot
  # albo krokami:
  python -m trilevel_v1.rl.train --config configs/rl_env_pilot_v1.json --fragment btc_20260602_21d --batch 1024 --threads 14 --seed 37 --horizon 60 --iterations 300 --out data/rl/runs/pilot_v1/train
  python -m trilevel_v1.rl.pilot eval --config configs/rl_env_pilot_v1.json --policy data/rl/runs/pilot_v1/train/policy.pt --out data/rl/runs/pilot_v1/eval
  python -m trilevel_v1.rl.pilot report --config configs/rl_env_pilot_v1.json --out data/rl/runs/pilot_v1/eval
  ```
