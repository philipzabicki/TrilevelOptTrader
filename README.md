# TrilevelOptTrader

A research pipeline for trading **Hyperliquid BTC-PERP**. It goes from raw exchange history, through an
optimal offline "Oracle" computed with hindsight, to a PPO agent that trades every minute in an exchange
simulator written in Rust. This is a research repository: there is no live trading here.

> **Current state, decisions and open questions: [docs/STAN_PROJEKTU.md](docs/STAN_PROJEKTU.md)** (Polish).
> Working rules for agents: [AGENTS.md](AGENTS.md). `main` is the only development line; abandoned directions
> are kept under the `archive/*` tags.

## Pipeline

```mermaid
flowchart LR
    subgraph S0["Stage 0 · Data"]
        RAW["Hyperliquid S3 + API<br/>trades, funding, asset_ctxs<br/>Binance spot"]
        GAP["Gap modelling<br/>MC repair v2 · ctx_model_v2"]
        BASE["Base features<br/>BASE25 (base-2.3-mc)"]
        RAW --> GAP --> BASE
    end
    subgraph S1["Stage 1 · Oracle meta-study"]
        OPT["Optuna<br/>random → TPE"]
        ORA["Oracle: exact DP path<br/>params f, h_min, τ, W"]
        LAB["Soft labels<br/>FLAT / LONG / SHORT"]
        SEL["Feature-generator<br/>selection v5"]
        STU["GRU Student (proxy)<br/>objective: SQN after costs"]
        OPT --> ORA --> LAB --> SEL --> STU
        STU -. trial score .-> OPT
    end
    subgraph S2["Stage 2 · Signal network"]
        NET["nets2: Transformer RoPE, Mamba-2,<br/>xLSTM, TCN, TSMixer, PatchTST, GRU<br/>seed ensembles + ASHA"]
    end
    subgraph S3["Stage 3 · PPO"]
        SIM["hlsim (Rust)<br/>L2 book, taker orders, SL/TP,<br/>1–40× leverage, liquidation"]
        PPO["Actor + critic<br/>reward: log growth"]
        SIM <--> PPO
    end
    BASE --> S1
    S1 -- "leading Oracle + feature recipe" --> S2
    S2 -- "network recipe" --> S3
```

Stages hand over a **recipe** (architecture, hyperparameters, feature-generator configurations), not frozen
weights.

| Stage | State (2026-12-12) |
|---|---|
| 0 · Data | done: 2025-03-22 → 2026-12-01, every gap filled by a model, never dropped |
| 1 · Meta-study v5 | 100 trials, objective **SQN**, leader **t70** (f = 59.02, h_min = 6, τ = 6.58e-05, W = 51) |
| 2 · Signal network | `netsearch5` did not beat the t70 Student; the `nets2` rebuild is ready and waits for a budget |
| 3 · PPO | diagnostic PPO run on t70 prepared, not started |

## Feature generators

The Student and the later networks see only market data: the **BASE25** columns (15 base features on
1-minute candles plus body return and range of 5m, 15m, 1h, 4h and 1d candles) and the columns added by
**feature generators**. A generator is a causal, stateful indicator whose every stage is configurable:

| Family | Output (scale-free) | Searched parameters |
|---|---|---|
| MA | log(close / MA(source)) | MA type (24 kinds: SMA, EMA, KAMA, HMA, ALMA, NW kernels, ...), period, price source |
| MACD | histogram and line as a fraction of price | three MA types, periods and sources |
| BB | Bollinger z-score | centre MA and deviation MA (type, period, source) |
| KC | Keltner z-score in ATR units | centre MA and ATR MA |
| ADX | ADX, DI spread and their changes | MA type and period of ATR, +DM, −DM and ADX |
| STOCH | slow K − slow D | %K window, K and D smoothing |
| CHAIKIN | oscillator relative to volume, and its change | fast and slow MA of the A/D line |
| VP | volume profile around the price (log ratios, shares) | bin size, half-life, neighbourhood, Gaussian split |
| RP | support / resistance reaction profile | bin size, half-life, wick and distance powers, threshold |

![Feature generators on 1-minute candles](docs/img/feature_generators.png)

*The panels are computed with the project's generators (`trilevel_v1.featgen`) on one illustrative
configuration per family, on real BTC-PERP bars of 6–8 October 2026. Rebuild with
`python scripts/readme_figures.py features --start <date> --end <date>`.*

**Selection v5.** For each Oracle, the selector runs one pass over the nine families. For each family it searches
1024 configurations with TPE. A candidate is scored by how much it lowers the **soft cross-entropy** against the
Oracle's FLAT/LONG/SHORT targets. The score is the gain of a small correction model (8 trees, depth 3) on top of
a GBDT already fitted on the current feature set (BASE+), summed over expanding validation folds. Columns that
help are added to BASE+ before the next family is searched. The chosen recipe for the leader t70 was then refit
richer (2 passes × 10 240 configurations) and gives 211 columns.

## Stage 1 results

![Stage 1 meta-study results](docs/img/stage1_sqn.png)

Each trial is one Oracle configuration: its labels, its selected features and a Student trained on them. The
score is the Student's SQN after fees on the August, September and October 2026 validation folds. The best trials
were then retrained on five Student seeds. Only t70 keeps a positive mean, and the spread between seeds is large.
That is why new searches train several seeds together from the start. Data:
[reports/meta5_pnl_v2/](reports/meta5_pnl_v2/).

## Data calendar

```mermaid
gantt
    dateFormat YYYY-MM-DD
    axisFormat %Y-%m
    section Range
    Feature warm-up (first month)      :done, 2025-03-22, 2025-04-21
    Oracle path and training           :active, 2025-04-21, 2026-11-01
    Holdout (closed)                   :crit, 2026-11-01, 2026-12-01
    section Expanding folds
    F1 validation: August              :2026-08-01, 2026-09-01
    F2 validation: September           :2026-09-01, 2026-10-01
    F3 validation: October             :2026-10-01, 2026-11-01
```

The holdout is always the **last month of data**, and no stage reads it. Each validation month is preceded by
two weeks used for early stopping.

## Repository layout

| Path | Contents |
|---|---|
| `src/hlhist/` | Hyperliquid history: 1-minute candles rebuilt from trades, funding, oracle prices, fee schedules |
| `src/trilevel_v1/` | features, Oracle DP solver, Monte Carlo gap repair, `extopt/meta5*` (stage 1) |
| `src/trilevel_v1/featgen/` | feature generators and selection v5 |
| `src/trilevel_v1/nets2/` | stage 2: network blocks, seed ensembles, training, batched replay |
| `src/trilevel_v1/rl/` | stage 3: environment, PPO, execution model, diagnostics |
| `rust/hlsim/` | BTC-PERP exchange simulator (Rust + Rayon + PyO3) |
| `configs/` | configurations; current stage decisions in `pipeline_redesign_v1.json` |
| `docs/` | project state, contracts, RL environment, performance notes |
| `reports/` | small result files; data and models live outside git in `data/` |

## Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt   # + requirements-nn/rl.lock.txt for networks and RL
$env:PYTHONPATH = "$PWD\src"
.\.venv\Scripts\python.exe -m hlhist diagnose      # AWS identity, S3 access, public API
.\.venv\Scripts\python.exe -m pytest -q
cargo test --no-default-features --manifest-path rust/hlsim/Cargo.toml
```

AWS access uses the local profile `hyperliquid-agent` (override with `HLHIST_AWS_PROFILE`). No keys are stored in
the repository. S3 reads are **requester pays**: the account pays for egress (about 390 GB for a full run).
Data goes to `data/`, which is ignored by git.

### Building the history

| Step | Command |
|---|---|
| source inventory | `python -m hlhist inventory` |
| funding | `python -m hlhist funding` |
| trades | `python -m hlhist trades --source node_fills_by_block` |
| oracle prices | `python -m hlhist oracle` |
| 1-minute candles | `python -m hlhist bars --build --workers 8`, then `bars-promote` |
| checks | `candles-check`, `audit-events`, `readiness`, `tardis-compare`, `overlap` |

`scripts/run_full.ps1` runs everything and resumes where it stopped.

```python
from hlhist.bars import load_bars, grid_view
b = load_bars("2025-08-01", "2025-09-01")   # Polars DataFrame; OHLC only where status == "trades"
g = grid_view(b)                              # explicit fill policy, flagged `filled`
```

A candle with status `source_gap` means missing source data, not a quiet market.

## Performance

Tabular work uses Polars, heavy loops use Numba, and the simulator is Rust. Measurements and backend choices are
in [docs/PERFORMANCE.md](docs/PERFORMANCE.md); the rules are in [AGENTS.md](AGENTS.md).
