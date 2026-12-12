# TrilevelOptTrader

Badawczy pipeline strategii na **Hyperliquid BTC-PERP**: od surowej historii giełdy, przez optymalnego
„Oracle’a” liczonego offline z wiedzą o przyszłości, do agenta PPO handlującego co minutę w symulatorze
giełdy napisanym w Rust. To repozytorium badawcze. Nie ma tu handlu na żywo.

> **Aktualny stan, decyzje i otwarte pytania: [docs/STAN_PROJEKTU.md](docs/STAN_PROJEKTU.md).**
> Zasady pracy dla agentów: [AGENTS.md](AGENTS.md). Jedyna linia rozwoju to gałąź `main`.
> Porzucone kierunki są w tagach `archive/*`.

## Pipeline

```mermaid
flowchart LR
    subgraph E0["Etap 0 · Dane"]
        RAW["Hyperliquid S3 + API<br/>transakcje, funding, asset_ctxs<br/>Binance spot"]
        GAP["Modelowanie luk<br/>MC repair v2 · ctx_model_v2"]
        BASE["Cechy bazowe<br/>base-2.3-mc"]
        RAW --> GAP --> BASE
    end
    subgraph E1["Etap 1 · Meta-study Oracle’a"]
        OPT["Optuna<br/>losowe → TPE"]
        ORA["Oracle: dokładna ścieżka DP<br/>parametry f, h_min, τ, W"]
        LAB["Miękkie etykiety"]
        SEL["Selekcja generatorów cech v5<br/>(CE, płytkie drzewa)"]
        STU["Student GRU (proxy)<br/>cel: SQN po kosztach"]
        OPT --> ORA --> LAB --> SEL --> STU
        STU -. wynik próby .-> OPT
    end
    subgraph E2["Etap 2 · Sieć sygnałowa"]
        NET["nets2: Transformer RoPE, Mamba-2,<br/>xLSTM, TCN, TSMixer, PatchTST, GRU<br/>ensemble seedów + ASHA"]
    end
    subgraph E3["Etap 3 · PPO"]
        SIM["hlsim (Rust)<br/>arkusz L2, taker, SL/TP,<br/>dźwignia 1–40×, likwidacja"]
        PPO["Aktor + krytyk<br/>nagroda: wzrost logarytmiczny"]
        SIM <--> PPO
    end
    BASE --> E1
    E1 -- "lider Oracle’a + przepis cech" --> E2
    E2 -- "przepis sieci" --> E3
```

Między etapami przechodzi **przepis** (architektura, hiperparametry, konfiguracja generatorów cech), a nie
zamrożone wagi. Szczegóły i stan każdego etapu opisuje [STAN_PROJEKTU.md](docs/STAN_PROJEKTU.md), sekcje 1–5.

| Etap | Stan (2026-12-12) |
|---|---|
| 0 · Dane | zakończony: 2025-03-22 → 2026-12-01, każda luka uzupełniona modelem |
| 1 · Meta-study v5 | 100 prób, cel **SQN**, lider **t70** (f = 59,02, h_min = 6, τ = 6,58e-05, W = 51) |
| 2 · Sieć sygnałowa | `netsearch5` nie pobił Studenta t70; przebudowa `nets2` gotowa, czeka na budżet |
| 3 · PPO | przebieg diagnostyczny PPO na t70 przygotowany, nieuruchomiony |

### Wynik etapu 1

![Sprawdzenie seedów czołowych prób meta-study v5](docs/img/etap1_sqn_seedy.png)

Każdą czołową próbę przeliczono na pięciu seedach Studenta. Tylko t70 ma dodatni średni SQN. Rozrzut między
seedami jest duży, dlatego nowe wyszukiwania od początku trenują wiele seedów naraz. Dane źródłowe:
[reports/meta5_pnl_v2/seeds.json](reports/meta5_pnl_v2/seeds.json).

## Kalendarz danych

```mermaid
gantt
    dateFormat YYYY-MM-DD
    axisFormat %Y-%m
    section Zakres
    Rozgrzewka cech (1. miesiąc)      :done, 2025-03-22, 2025-04-21
    Ścieżka Oracle’a i trening        :active, 2025-04-21, 2026-11-01
    Holdout (zamknięty)               :crit, 2026-11-01, 2026-12-01
    section Foldy (expanding)
    F1 walidacja: sierpień            :2026-08-01, 2026-09-01
    F2 walidacja: wrzesień            :2026-09-01, 2026-10-01
    F3 walidacja: październik         :2026-10-01, 2026-11-01
```

Holdout to zawsze **ostatni miesiąc danych** i żaden etap go nie wczytuje. Przed każdą walidacją są 2 tygodnie
na early stopping. Luk w danych nie wykluczamy, tylko je modelujemy.

## Struktura repozytorium

| Ścieżka | Zawartość |
|---|---|
| `src/hlhist/` | pobieranie i budowa historii Hyperliquid: świece 1m z transakcji, funding, ceny oracle, opłaty |
| `src/trilevel_v1/` | cechy, Oracle (solver DP), naprawa luk MC, `extopt/meta5*` (etap 1) |
| `src/trilevel_v1/nets2/` | etap 2: bloki sieci, ensemble seedów, trening, batch replay |
| `src/trilevel_v1/rl/` | etap 3: środowisko, PPO, model wykonania, diagnostyki |
| `rust/hlsim/` | symulator giełdy BTC-PERP (Rust + Rayon + PyO3) |
| `configs/` | konfiguracje; bieżące decyzje etapów: `pipeline_redesign_v1.json` |
| `docs/` | stan projektu, kontrakty, środowisko RL, wydajność |
| `reports/` | raporty z wynikami (małe pliki; dane i modele są poza gitem w `data/`) |

## Uruchomienie (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt   # + requirements-nn/rl.lock.txt dla sieci i RL
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m hlhist diagnose      # tożsamość AWS, dostęp do S3, publiczne API
.\.venv\Scripts\python.exe -m pytest -q            # testy
cargo test --no-default-features --manifest-path rust/hlsim/Cargo.toml
```

Dostęp do AWS idzie przez lokalny profil `hyperliquid-agent` (można go zmienić przez `HLHIST_AWS_PROFILE`).
W repozytorium nie ma kluczy. Odczyty S3 są typu **requester pays**, więc pełne pobranie (~390 GB) opłaca konto
użytkownika. Dane trafiają do `data/`, które jest poza gitem.

### Budowa historii

| Krok | Polecenie |
|---|---|
| inwentarz źródeł | `python -m hlhist inventory` |
| funding | `python -m hlhist funding` |
| transakcje | `python -m hlhist trades --source node_fills_by_block` |
| ceny oracle | `python -m hlhist oracle` |
| świece 1m | `python -m hlhist bars --build --workers 8`, potem `bars-promote` |
| kontrole | `candles-check`, `audit-events`, `readiness`, `tardis-compare`, `overlap` |

`scripts/run_full.ps1` uruchamia całość. Ponowne uruchomienie wznawia pracę od miejsca przerwania.

```python
from hlhist.bars import load_bars, grid_view
b = load_bars("2025-08-01", "2025-09-01")   # Polars DataFrame; OHLC tylko gdy status == "trades"
g = grid_view(b)                              # jawna polityka uzupełniania, flaga `filled`
```

Status świecy `source_gap` oznacza brak danych źródłowych, a nie spokojny rynek.

## Wydajność

Obliczenia tabelaryczne idą przez Polars, ciężkie pętle przez Numba, a symulator przez Rust. Pomiary i decyzje są
w [docs/PERFORMANCE.md](docs/PERFORMANCE.md), a zasady w [AGENTS.md](AGENTS.md).
