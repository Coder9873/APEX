# APEX System Architecture

> **Status:** Milestone 1 (Project Foundation). The directory layout and package boundaries below define the target architecture; domain logic is not yet implemented.

## 1. Overview

APEX is a quantitative motorsport strategy and simulation engine designed to evaluate and optimise Formula 1 race-strategy decisions under uncertainty using historical event data, statistical modelling, probabilistic simulation, and mathematical optimisation.

## 2. Module Responsibilities

### Core Python Package (`src/apex/`)

| Module | Purpose | Key Responsibilities (Planned) |
| :--- | :--- | :--- |
| `apex.ingestion` | Historical data acquisition | Interface with FastF1 to fetch session schedules, lap timing, stint/tyre records, weather streams, and track-status events using local caching. |
| `apex.cleaning` | Data hygiene & validation | Standardise schemas and units, validate invariants, flag/filter anomalies (in-laps, out-laps, Safety Car/VSC laps, deleted laps, timing glitches), and handle missing values explicitly. |
| `apex.database` | Structured persistence | Manage read/write interfaces for curated tabular datasets (e.g., Parquet / local SQL store) and versioned dataset snapshots in `data/processed/`. |
| `apex.features` | Feature engineering | Derive stint-level and lap-level covariates such as tyre age, compound identifiers, fuel-burn proxies, track-evolution indices, traffic/gap indicators, and weather aggregates. |
| `apex.models` | Statistical & ML modelling | Estimate empirical component models—including tyre degradation curves, baseline car/driver pace, pit-lane time loss distributions, and safety-car/neutralisation probabilities—with calibrated uncertainty. |
| `apex.simulation` | Probabilistic race simulation | Roll forward full-race or partial-race trajectories under stochastic disturbances (degradation noise, pit-stop duration variance, neutralisations, traffic interactions) for candidate strategies. |
| `apex.optimization` | Strategy optimisation | Search over the decision space (pit laps, tyre compound sequences, strategic responses) to select policies maximising an explicit objective (e.g., expected finishing time, expected championship points, or risk-adjusted quantiles). |
| `apex.evaluation` | Counterfactual & model evaluation | Backtest models on held-out races, perform counterfactual "what-if" strategy comparisons against historical race outcomes, and check calibration of uncertainty estimates. |

### Supporting Directories

- `configs/`: YAML/JSON configuration files for ingestion scopes, feature definitions, model hyperparameters, and simulation scenarios.
- `data/raw/`: Immutable raw extracts and cached upstream payloads (excluded from Git).
- `data/processed/`: Cleaned, schema-validated tables and feature matrices ready for modelling (excluded from Git).
- `data/sample/`: Small, non-sensitive synthetic or anonymised sample fixtures suitable for version control and unit tests.
- `docs/`: Architecture notes, assumptions register, and research experiment logs.
- `notebooks/`: Exploratory analysis and diagnostic notebooks (kept separate from production package logic).
- `scripts/`: Reproducible CLI entrypoints and batch pipeline runners.
- `tests/`: Automated unit and integration tests executed via `pytest`.

## 3. Intended Data Flow

```text
FastF1 / Upstream Feeds
        │
        ▼
 [1. ingestion] ──► data/raw/ (cached & immutable)
        │
        ▼
 [2. cleaning]  ──► validated lap/stint/weather tables
        │
        ▼
 [3. database]  ◄─► data/processed/
        │
        ▼
 [4. features]  ──► model-ready covariates & targets
        │
        ▼
 [5. models]    ──► calibrated parameter & uncertainty estimates
        │
        ▼
 [6. simulation] ◄───► [7. optimization]
   (forward rollouts)     (policy / decision search)
        │
        ▼
 [8. evaluation] ──► backtests, calibration checks & counterfactuals
```

1. **Ingestion** writes raw session extracts to `data/raw/` without mutating upstream values.
2. **Cleaning** validates types, timestamps, and lap flags, emitting clean relational tables persisted via **database** into `data/processed/`.
3. **Features** constructs leakage-free predictors from historical/pre-decision state.
4. **Models** fits statistical/empirical sub-models (degradation, pit loss, neutralisation hazards) and exposes predictive distributions rather than point estimates alone.
5. **Simulation** consumes fitted model distributions to evaluate candidate strategies across Monte Carlo rollouts.
6. **Optimization** queries the simulator (or surrogate approximations derived from it) to propose optimal or near-optimal pit-window and compound policies.
7. **Evaluation** compares simulated counterfactuals and out-of-sample predictions against observed historical race results.

## 4. Why Simulation and Optimisation Are Separate Modules

Keeping `apex.simulation` and `apex.optimization` decoupled is an intentional architectural boundary:

1. **Forward Physics vs. Decision Search:** The simulator answers *"What is the distribution of race outcomes if strategy $\pi$ is followed?"* (`environment dynamics`). The optimiser answers *"Which feasible strategy $\pi^*$ best satisfies our objective and constraints?"* (`decision policy`). Mixing state-transition dynamics with solver heuristics makes both harder to reason about and debug.
2. **Solver Interchangeability:** Strategy optimisation may use dynamic programming, stochastic programming, mixed-integer linear programming, or simulation-based black-box search. A clean simulator interface allows multiple optimisers to target the same race dynamics without rewriting race rules or degradation logic.
3. **Independent Verification & Counterfactuals:** The simulator must be validated on its own—for example, replaying historical strategies to verify lap-time distributions, pit-loss calibration, and neutralisation frequencies—before any optimiser relies on it. Counterfactual evaluation also invokes the simulator directly on fixed alternative strategies without running optimisation.
4. **Risk & Objective Flexibility:** Separating evaluation of trajectories from the objective function allows the optimiser to swap objectives (expected race time vs. CVaR tail risk vs. undercut probability) without modifying the underlying race mechanics.
