# APEX

**Quantitative Motorsport Strategy and Simulation Engine**

APEX is a research and engineering project investigating how Formula 1 race-strategy decisions can be improved under uncertainty using historical motorsport data, statistical modelling, probabilistic simulation, and mathematical optimisation.

---

## 1. The Research Problem

Formula 1 race strategy is a sequential decision-making problem under high uncertainty. Teams must choose pit-stop windows, tyre compound sequences, and pace targets while key state variables—such as true fuel load, latent tyre degradation rates, track evolution, traffic interactions, and Safety Car/VSC arrivals—are only partially observable or inherently stochastic.

Deterministic lap-time projections fail to capture tail risks (such as an ill-timed neutralisation or sudden tyre cliff). APEX aims to separate empirical estimation of race-dynamics sub-models from Monte Carlo race simulation and formal decision optimisation, enabling rigorous counterfactual evaluation against historical Grand Prix outcomes.

---

## 2. Intended Architecture & Modules

The Python package lives under `src/apex/` and is organised around a modular pipeline:

- `apex.ingestion` — Historical timing, stint, and weather data acquisition via FastF1 with local caching.
- `apex.cleaning` — Schema standardisation, invariant checks, anomaly filtering (pit laps, neutralisations, deleted laps), and missing-data handling.
- `apex.database` — Structured persistence and retrieval interfaces for curated datasets.
- `apex.features` — Lap-level and stint-level feature engineering (tyre age, compound metadata, fuel-burn proxies, traffic and track-condition indicators).
- `apex.models` — Statistical and machine learning models for tyre degradation, baseline pace, pit-loss distributions, and neutralisation hazards.
- `apex.simulation` — Probabilistic forward race simulator over stochastic trajectories.
- `apex.optimization` — Mathematical strategy optimisation decoupled from the simulation engine.
- `apex.evaluation` — Out-of-sample backtesting, calibration diagnostics, and counterfactual strategy analysis.

Supporting workspace directories:

- `configs/` — Scenario, model, and pipeline configuration files.
- `data/raw/` — Raw cached/extracted datasets (gitignored).
- `data/processed/` — Cleaned datasets and feature tables (gitignored).
- `data/sample/` — Small, trackable sample fixtures for development and testing.
- `docs/` — Architectural documentation ([architecture.md](docs/architecture.md)), assumptions register ([assumptions.md](docs/assumptions.md)), and experiment log ([experiment_log.md](docs/experiment_log.md)).
- `notebooks/` — Exploratory research and diagnostic notebooks.
- `scripts/` — Reproducible CLI and pipeline scripts.
- `tests/` — Automated test suite discovered by `pytest`.

---

## 3. Technology Stack

**Currently provisioned in the project environment (Python 3.14+):**

- **Data & Motorsport Feeds:** `fastf1`, `pandas`, `numpy`, `pyarrow`
- **Validation & Configuration:** `pydantic`, `PyYAML`
- **Scientific Computing & Modelling:** `scipy`, `scikit-learn`
- **Visualisation & Exploration:** `matplotlib`, `jupyterlab`, `ipykernel`
- **Testing & Packaging:** `pytest`, `pyproject.toml` (`src/` layout)

**Planned for later milestones (not yet integrated):**

- Dedicated optimisation solvers and structured relational/analytical database backends as modelling and simulation milestones are implemented.

---

## 4. Current Development Status

**Milestone 1 — Project Foundation (Current)**

- Directory structure, `src/apex` package skeleton, `pyproject.toml`, `.gitignore`, `.env.example`, and foundational research documentation are in place.
- Data ingestion pipelines, tyre degradation models, probabilistic race simulators, and strategy optimisers are **not yet implemented**.

---

## 5. Project Setup

### Prerequisites

- Python **3.14** or newer.
- Existing virtual environment at `.venv/` (if already provisioned locally).

### Local Environment Setup

1. **Activate the virtual environment** (Windows PowerShell):

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. **Configure environment variables:**

   Copy `.env.example` to `.env` and adjust local paths as needed:

   ```powershell
   Copy-Item .env.example .env
   ```

3. **Verify package import and test runner:**

   ```powershell
   python -c "import sys; sys.path.insert(0, 'src'); import apex; print(apex.__version__)"
   pytest
   ```

   *(Note: `pyproject.toml` configures `pytest` with `pythonpath = ["src"]` and `testpaths = ["tests"]`. At Milestone 1, no test cases exist yet, so `pytest` will report 0 collected tests.)*
