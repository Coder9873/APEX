# APEX — Engine Readiness & Technical Architecture Audit

> **Status:** Day 8 Audit (Documentation Only — No Code, Model, Data, or Dependency Changes)  
> **Baseline Dataset:** 2024 Bahrain Grand Prix Race (`session_key = 9472`, 1,129 raw/enriched laps; 1,043 complete-case modelling laps)  
> **Verification Baseline:** Latest full test run passing (`110 passed`, 0 failed across 10 test modules / 93 `test_*` functions)

---

## 1. Executive Summary

APEX currently has a well-tested, reproducible **single-race statistical research pipeline** covering OpenF1 API ingestion, lap/pit/stint validation and enrichment, within-stint exploratory OLS, pooled regression Models A–D with driver-stint CR1 inference, residual and influence diagnostics, full-covariance compound-slope uncertainty, and Leave-One-Driver-Out (LODO) robustness checks.

However, the codebase is **not yet ready** to serve directly as a multi-race race-strategy simulation engine or web backend without targeted refactoring and new data ingestion:

- Five core target packages (`database`, `features`, `simulation`, `optimization`, `evaluation`) remain empty scaffolds.
- Modelling modules are coupled to exploratory/plotting modules and private helpers, and omit `session_key` from their grouping/fixed-effect keys.
- All 24 scripts target the 2024 Bahrain GP via hardcoded paths and constants, and `driver_sensitivity.py` assumes `HARD`/`SOFT` compounds only.
- Key physical and strategic covariates (fuel mass proxy calibration, weather, track status / SC / VSC, traffic/gap-to-car-ahead, green-flag vs. neutralised pit-loss variance) are not yet ingested or modelled.

---

## 2. Current Repository Architecture

### 2.1 Directory & Package Status

| Path | Status | Current Contents / Role |
| :--- | :--- | :--- |
| `src/apex/ingestion/` | **Implemented (minimal)** | `openf1_client.py` — HTTP client for OpenF1 REST API (`sessions`, generic `fetch_openf1_json`, `records_to_dataframe`). No caching layer, retry/backoff, rate-limit handling, or FastF1 package integration yet. |
| `src/apex/cleaning/` | **Implemented** | `lap_cleaner.py` — schema validation, composite key `(session_key, driver_number, lap_number)` integrity, positive-duration and sector-sum checks, pit-stop and stint-range enrichment with non-overlap validation. |
| `src/apex/database/` | **Scaffold only** | `__init__.py` only. No database layer, ORM, or versioned dataset catalog. |
| `src/apex/features/` | **Scaffold only** | `__init__.py` only. Feature derivations (`is_lap_one`, `tyre_age_on_lap`, `race_segment`) currently live inside `cleaning/` and `models/`. |
| `src/apex/models/` | **Implemented (Day 4–8 core)** | 7 modules: `within_stint.py`, `within_stint_diagnostics.py`, `pooled_models.py`, `pooled_diagnostics.py`, `residual_diagnostics.py`, `slope_uncertainty.py`, `driver_sensitivity.py`. |
| `src/apex/simulation/` | **Scaffold only** | `__init__.py` only. No forward race simulator exists yet. |
| `src/apex/optimization/` | **Scaffold only** | `__init__.py` only. No strategy optimiser exists yet. |
| `src/apex/evaluation/` | **Scaffold only** | `__init__.py` only. No out-of-sample CV, backtesting, or counterfactual harness exists yet. |
| `scripts/` | **Implemented (24 scripts)** | One-off inspection, profiling, enrichment, validation, analysis, and diagnostic runners (all Bahrain-focused). |
| `tests/` | **Implemented (10 files)** | 93 `test_*` functions (110 collected pytest cases with parametrization) covering all implemented `src/` modules and `analyze_tyre_performance.py`. |
| `configs/` | **Empty** | No YAML/JSON configuration files exist yet. |
| `notebooks/` | **Empty** | No notebooks currently committed. |
| `data/raw/`, `data/processed/` | **Populated (local, gitignored)** | Raw Bahrain lap Parquet, pit/stint-enriched Parquets, summary CSVs, and diagnostic PNGs under `data/processed/figures/`. |
| `docs/` | **Implemented (partial drift)** | `architecture.md`, `assumptions.md`, `data_cleaning_policy.md`, `experiment_log.md` (`architecture.md` and `experiment_log.md` still reflect Milestone 1 status). |

### 2.2 Internal Dependency Graph (`src/apex/`)

```text
ingestion/openf1_client.py     (standalone)
cleaning/lap_cleaner.py        (standalone)

models/within_stint.py         (standalone; defines filter_valid_stint_observations & COMPOUND_COLORS)
  ├── models/within_stint_diagnostics.py  (defines DEFAULT_RACE_SEGMENTS)
  └── models/pooled_models.py             (imports filter_valid_stint_observations)
        ├── models/pooled_diagnostics.py  (imports pooled_models, COMPOUND_COLORS, DEFAULT_RACE_SEGMENTS)
        │     ├── models/residual_diagnostics.py  (imports pooled_models, pooled_diagnostics, COMPOUND_COLORS, DEFAULT_RACE_SEGMENTS)
        │     ├── models/slope_uncertainty.py     (imports pooled_models, pooled_diagnostics, COMPOUND_COLORS)
        │     └── models/driver_sensitivity.py    (imports pooled_models, pooled_diagnostics privates, slope_uncertainty, COMPOUND_COLORS)
```

*(Note: `database`, `features`, `simulation`, `optimization`, and `evaluation` have zero implementations and zero incoming/outgoing imports.)*

### 2.3 Script Inventory (`scripts/`, 24 files)

| Category | Scripts | Purpose |
| :--- | :--- | :--- |
| **Ingestion & Raw Inspection** | `inspect_openf1.py`, `inspect_fastf1.py`, `inspect_pit_stops.py`, `inspect_driver_stints.py`, `inspect_driver_27_pit_context.py`, `inspect_missing_sector_data.py`, `inspect_stint_performance.py`, `investigate_lap_anomalies.py`, `profile_lap_data.py` | Ad-hoc exploration of OpenF1/FastF1 payloads and raw Bahrain lap anomalies. |
| **Validation & Enrichment** | `validate_bahrain_laps.py`, `enrich_bahrain_laps.py`, `enrich_bahrain_stints.py` | Sequential validation (`lap_cleaner`) and creation of pit-enriched and stint-enriched Parquet datasets. |
| **Exploratory & Within-Stint** | `plot_stint_performance.py`, `compare_hard_stints.py`, `analyze_tyre_performance.py`, `analyze_within_stint.py`, `analyze_within_stint_performance.py`, `investigate_within_stint_results.py` | Stint visualisation, compound/driver EDA, within-stint OLS trends, and extreme negative `SOFT` stint investigation. |
| **Pooled Modelling & Robustness** | `run_pooled_models.py`, `investigate_pooled_models.py`, `investigate_lap_one_influence.py`, `run_residual_diagnostics.py`, `analyze_compound_slope_uncertainty.py`, `analyze_driver_sensitivity.py` | Model A–D fitting, clustering/ablation/influence/Lap 1 sensitivity, dedicated residual diagnostics, full-covariance slope uncertainty, and LODO checks. |

### 2.4 Test Organisation (`tests/`)

| Test File | Functions | Scope |
| :--- | ---: | :--- |
| `test_lap_cleaner.py` | 36 | Schema, key integrity, duration/sector sum, pit & stint enrichment edge cases. |
| `test_openf1_client.py` | 12 | URL/query building, HTTP error handling, JSON-to-DataFrame conversion. |
| `test_pooled_diagnostics.py` | 8 | Driver vs. driver-stint CR1, WCB-t, ablation, influence LOO, Lap 1 sensitivity. |
| `test_residual_diagnostics.py` | 8 | Residual identity, distribution/outliers, heteroscedasticity, curvature, AR(1), empty inputs. |
| `test_pooled_models.py` | 7 | Data preparation, Model A–D hierarchy, rank deficiency, CR1 clustering. |
| `test_within_stint.py` | 6 | Filtering, per-stint OLS eligibility, exclusions, representative plotting. |
| `test_slope_uncertainty.py` | 5 | Linear contrast variance/CI, input validation, rank deficiency, Model D parity. |
| `test_driver_sensitivity.py` | 4 | LODO exclusion counts, baseline parity, failed/rank-deficient logging, Lap 1 mode. |
| `test_within_stint_diagnostics.py` | 4 | Extreme `SOFT` stint, slope distribution, race progress/collinearity. |
| `test_tyre_analysis.py` | 3 | Sequential filtering in `scripts/analyze_tyre_performance.py`. |

*(All tests use synthetic in-memory DataFrames; none depend on live API calls or the Bahrain Parquet file.)*

### 2.5 Duplicated Responsibilities & Tight Coupling

1. **Duplicate CLI scripts:** `scripts/analyze_within_stint.py` and `scripts/analyze_within_stint_performance.py` share identical descriptions and overlapping roles.
2. **Duplicated CR1 covariance calculations:** Implemented inline in `pooled_models.py` (`fit_ols_with_cluster_se`), again in `pooled_diagnostics.py` (`_compute_cr1_se`, `_fit_model_d_omitting_lap_one_indicator`, `_compute_implied_compound_slope_stats`), and refactored into a reusable function in `slope_uncertainty.py` (`compute_cr1_covariance_matrix`).
3. **Overlapping residual diagnostic APIs:** `pooled_diagnostics.py` (`compute_residual_diagnostics` + 4 plotting helpers) overlaps with the newer, deeper `residual_diagnostics.py` (`analyze_residual_*` + 4 newer plotting helpers).
4. **Duplicated minor helpers:** `_compound_color()` appears in both `within_stint.py` and `within_stint_diagnostics.py`; race-segment mapping is implemented in `within_stint_diagnostics.py`, `pooled_diagnostics.py`, and inline in `residual_diagnostics.py`; `scripts/analyze_tyre_performance.py` duplicates lap-filtering logic separately from `within_stint.filter_valid_stint_observations()`.
5. **Cross-module coupling & private imports:**
   - `pooled_models.py` depends on `within_stint.py` for row filtering (shared hygiene belongs in `cleaning/` or `features/`).
   - `slope_uncertainty.py` and `driver_sensitivity.py` import private functions (`_ensure_parent_dir`, `_fit_model_d_omitting_lap_one_indicator`) from `pooled_diagnostics.py`.
   - `COMPOUND_COLORS` and `DEFAULT_RACE_SEGMENTS` live in model modules rather than a shared config/constants or plotting layer.
6. **Plotting mixed with modelling:** Every module in `src/apex/models/` imports `matplotlib` directly (`matplotlib.use("Agg")`), coupling headless statistical computation to figure generation.
7. **Documentation drift:** `docs/architecture.md` and `docs/experiment_log.md` still describe Milestone 1 with no executed experiments.

---

## 3. Model D & Supporting Module Interface Audit

### 3.1 Observed Enriched Parquet Schema (`data/processed/2024_bahrain_race_laps_stint_enriched.parquet`)

- **Dimensions:** `1,129` rows × `22` columns (`session_key = [9472]`, `lap_number = 1..57`, `compounds = ['HARD', 'SOFT']`).
- **Columns:** `meeting_key`, `session_key`, `driver_number`, `lap_number`, `date_start`, `duration_sector_1`, `duration_sector_2`, `duration_sector_3`, `i1_speed`, `i2_speed`, `is_pit_out_lap`, `lap_duration`, `segments_sector_1`, `segments_sector_2`, `segments_sector_3`, `st_speed`, `has_pit_stop`, `pit_duration`, `stint_number`, `compound`, `tyre_age_at_start`, `tyre_age_on_lap`.

### 3.2 Model D Input, Preparation & Output Contract

- **Required columns (`REQUIRED_POOLED_COLUMNS` in `pooled_models.py`):** `driver_number`, `stint_number`, `lap_number`, `lap_duration`, `compound`, `tyre_age_on_lap` (plus optional `has_pit_stop` and `is_pit_out_lap` consumed by `filter_valid_stint_observations()`).
- **Preparation (`prepare_pooled_modelling_dataset`):** Sequentially excludes pit-in, pit-out, invalid/non-finite/non-positive durations or negative tyre ages, and missing identifiers; derives `is_lap_one = (lap_number == 1)`; resolves `reference_compound` (`"HARD"` if present, else alphabetically first) and `reference_driver` (lowest numeric ID); returns immutable `PreparedModellingDataset(data, report)`.
- **Specification (`MODEL_DESCRIPTIONS["Model D"]`):**
  `lap_duration ~ tyre_age_on_lap * compound + lap_number + is_lap_one + driver_fe`
- **Fitting (`fit_ols_with_cluster_se`):** Checks matrix rank pre-fit (non-strict mode sets estimates/SEs/metrics to `NaN` on rank deficiency; strict mode raises `ValueError`); uses OLS (`np.linalg.lstsq`) and driver-stint CR1 covariance (`G/(G-1) * (n-1)/(n-k)` with `df = G - 1`); returns `ModelFitResult` containing:
  - `coefficients` DataFrame (`model`, `term`, `estimate`, `classical_se`, `classical_p`, `cluster_se`, `cluster_t`, `cluster_p`, `cluster_ci_lower`, `cluster_ci_upper`)
  - `metrics` (`RegressionMetrics`: `n_observations`, `n_predictors`, `matrix_rank`, `r_squared`, `adj_r_squared`, `rmse`, `mae`, `residual_std`, `aic`, `bic`)
  - `rank_diagnostics` (`MatrixRankDiagnostics`)
  - `cluster_diagnostics` (`ClusterDiagnostics`)
  - `residuals`, `fitted_values` (`np.ndarray`)
- **Gap in `ModelFitResult`:** Does **not** store the full $k \times k$ covariance matrix `cluster_cov` or explicit `degrees_of_freedom` column on `coefficients`; downstream consumers (`slope_uncertainty.py`) must reconstruct `cluster_cov` from `X`, `residuals`, and `cluster_groups`.
- **Diagnostic outputs:** Residual/outlier tables (`residual_diagnostics.py`), clustering robustness & WCB-t (`pooled_diagnostics.py`), ablation (`Model C → D1 → D2 → D3`), influence/Cook's $D$ & Lap 1 sensitivity (`pooled_diagnostics.py`), implied compound slopes (`slope_uncertainty.py`), and LODO stability (`driver_sensitivity.py`).

### 3.3 Current Model D Assumptions & Empirical Limitations

1. **Linearity in tyre age & lap number:** Mild but statistically significant convex residual curvature remains on `HARD` tyres (`p = 0.0343`, $R^2 = 0.0061$) and modest late-stint `SOFT` drift.
2. **Single `is_lap_one` offset:** Leaves large standing-start grid/traffic heterogeneity (`RMSE = 0.6006 s` vs. `0.4532 s` excluding Lap 1; `excess_kurtosis = 29.54`; all 19 Lap 1 rows high-leverage).
3. **Confounded conditional associations (non-causal):** Within a race, `lap_number` bundles fuel burn, track evolution, ambient cooling, and race phase; tyre age cannot be interpreted as pure causal degradation.
4. **Residual serial dependence:** Positive lag-1 within-stint residual autocorrelation (`r = +0.2734` across 981 consecutive pairs) violates classical i.i.d. assumptions.
5. **High compound-differential uncertainty:** In Bahrain, `SOFT − HARD` slope (`+0.0124 s/lap`, `p = 0.3360`; Lap 1 excluded `+0.0194 s/lap`, `p = 0.1179`) is statistically uncertain and crosses `p = 0.05` (`0.0494`) under a single LODO exclusion (Driver 1 without Lap 1).
6. **Single-event scope:** Only 2024 Bahrain (`HARD` and `SOFT`, dry night race, 57 laps) is observed. No `MEDIUM`, wet/inter compounds, Safety Car, or VSC transitions are represented.
7. **In-sample evaluation only:** No held-out race/stint cross-validation or predictive calibration (`CRPS`, interval coverage) exists yet.

### 3.4 Reusability Assessment for a Future Simulation Engine

| Component / Function | Reusability | Notes |
| :--- | :--- | :--- |
| `openf1_client.py` (`fetch_openf1_json`, `records_to_dataframe`, `get_sessions`) | **Reuse (extend)** | Clean HTTP foundation; add retry/backoff, disk caching, and new endpoints (`weather`, `race_control`, `intervals`/`position`). |
| `lap_cleaner.py` (all validators + `enrich_laps_with_pit_stops`, `enrich_laps_with_stints`) | **Reuse directly** | Already race-agnostic via composite key `(session_key, driver_number, lap_number)`. |
| `slope_uncertainty.py` (`compute_cr1_covariance_matrix`, `compute_linear_combination_uncertainty`) | **Reuse directly** | Exact full-covariance foundation for sampling correlated parameter vectors in future Monte Carlo rollouts. |
| `pooled_models.py` (`prepare_pooled_modelling_dataset`, `fit_ols_with_cluster_se`, `check_matrix_rank`) | **Refactor before multi-race** | Good mathematical core; must add `session_key` scoping, persist `cluster_cov`, and decouple filtering from `within_stint.py`. |
| `residual_diagnostics.py` & `pooled_diagnostics.py` | **Reuse for validation** | Strong offline QA tools; decouple Matplotlib plotting from core compute functions. |
| `driver_sensitivity.py` | **Generalise before reuse** | Currently hardcodes `"HARD"` and `"SOFT"` column names; must iterate dynamically over all present compounds. |
| `scripts/*.py` | **Do not import from engine** | Ad-hoc Bahrain CLI scripts; replace with a config-driven CLI / pipeline entrypoint. |

---

## 4. Race Generalisation Audit

### 4.1 Bahrain-Specific Assumptions & Hardcoded Values Found

| Location | Hardcoded Assumption / Value | Impact on Generalisation |
| :--- | :--- | :--- |
| **All 24 `scripts/*.py`** | Hardcoded `2024_bahrain_race_laps.parquet` or `2024_bahrain_race_laps_stint_enriched.parquet` paths | Cannot run on another race without editing source code. |
| `scripts/enrich_bahrain_laps.py`, `enrich_bahrain_stints.py`, `compare_hard_stints.py`, `inspect_pit_stops.py`, `inspect_driver_stints.py`, `inspect_driver_27_pit_context.py` | `SESSION_KEY = 9472` | Locked to 2024 Bahrain Race. |
| `scripts/inspect_openf1.py`, `inspect_fastf1.py` | `year=2024, country_name="Bahrain", session_type="Race"` | Locked to single event query. |
| `src/apex/models/within_stint_diagnostics.py:23–25` | `DEFAULT_RACE_SEGMENTS = [("Early (Laps 1-19)", 1, 19), ("Mid (Laps 20-38)", 20, 38), ("Late (Laps 39-57)", 39, 57)]` | Hardcoded to 57-lap race length (fails to partition Spa 44 laps or Monaco 78 laps evenly). |
| `src/apex/models/within_stint.py:391,478` & `within_stint_diagnostics.py:461,523,592` | Plot titles hardcode `"2024 Bahrain GP"` | Mislabels plots generated from any other event. |
| `src/apex/models/driver_sensitivity.py:65–74` | Explicitly looks up `"HARD"`, `"SOFT"`, and `"compound_SOFT_x_tyre_age"` | Omits `MEDIUM`, `INTERMEDIATE`, and `WET` on other races. |
| `src/apex/models/pooled_models.py:25–32,129–134` | `REQUIRED_POOLED_COLUMNS` omits `session_key` / `meeting_key`; `reference_compound` defaults to `"HARD"` | Multi-race pooling collides driver FEs and `(driver_number, stint_number)` clusters across events; assumes `"HARD"` is always used. |
| `src/apex/models/pooled_models.py` (compound encoding) | Uses nominal labels (`HARD`, `SOFT`) rather than Pirelli allocation (`C1`–`C5`/`C6`) | Same label denotes physically different rubber across circuits (assumption **F-03**). |
| `data/processed/` output filenames | Flat filenames without `session_key` / `event_slug` | Running a second race overwrites Bahrain's processed CSVs and PNGs. |

### 4.2 Changes Required for Multi-Race Support

1. **Event-keyed pipeline & config:** Parameterise all pipelines by `(season, event/meeting_key, session_key)` via YAML/JSON configs in `configs/` or CLI arguments, writing partitioned outputs under `data/raw/{season}/{session_key}/` and `data/processed/{season}/{session_key}/`.
2. **Composite session scoping in modelling:** Include `session_key` in driver fixed effects (`session_driver`), cluster IDs (`(session_key, driver_number, stint_number)`), and baseline pace/circuit offsets — or fit hierarchical/mixed-effects models across events.
3. **Relative race progress:** Replace fixed lap-number buckets (`1–19, 20–38, 39–57`) with normalised race fraction (`lap_number / total_race_laps`, e.g., terciles or quartiles) so circuits with 44–78 laps partition consistently.
4. **Dynamic compound schema:** Map `(season, circuit, compound_label)` to physical Pirelli compound IDs (e.g. `C1`–`C5`) where available, and remove hardcoded `HARD`/`SOFT` lookups in `driver_sensitivity.py`.
5. **Weather & track-status alignment:** Join time-indexed weather, Safety Car, VSC, yellow-flag, and red-flag states onto laps before fitting or pooling dry-green vs. neutralised laps.

---

## 5. Future Simulation Requirements

To build a credible probabilistic race-strategy simulator (rather than a single-race linear pace replay), the following capabilities are required:

| Factor | Required Data | Available Now? | Required Modelling Work |
| :--- | :--- | :--- | :--- |
| **Fuel-load effects** | Race distance, approximate starting fuel (public FIA max 110 kg / circuit fuel-sensitivity estimates) & burn rate | **Partial** (`lap_number` proxy only; exact fuel is private, **F-02**) | Separate fuel-mass burn trend from track evolution using multi-race pooling or physics-informed priors (kg/lap × s/kg) so `lap_number` isn't conflated with grip gain. |
| **Tyre warm-up & degradation** | Multi-race lap times, compound specs (`C1`–`C5`), stint age, scrubbed/new flag, track/air temp | **Partial** (Bahrain `HARD`/`SOFT` linear slopes + pit-out flag only) | Non-linear degradation curves (piecewise/spline/polynomial or thermal+wear state), cold-tyre out-lap warm-up penalty model, informative-censoring awareness, and correlated parameter sampling via full covariance matrix. |
| **Track evolution** | Session timestamps (`date_start`), cumulative laps run, multi-session (FP/Q/R) grip context, track temp | **Partial** (`date_start` exists; no multi-session or track temp) | Estimate smooth session-level baseline grip curve separated from fuel burn across multiple races (e.g., comparing early vs. late pitters at the same lap). |
| **Weather** | Track temp, air temp, humidity, wind speed/direction, rainfall flags (OpenF1 `weather` / FastF1) | **No** (not ingested yet) | Join nearest-timestamp weather streams; model slick vs. inter/wet crossover penalties and thermal degradation sensitivity. |
| **Traffic & clean air** | Car gaps/intervals, overtaking difficulty by circuit, DRS detection/status (OpenF1 `intervals` / `position` / FastF1) | **No** (not ingested yet) | Dirty-air lap-time loss curve (e.g. gap < 1.5 s), overtaking probability/pass-attempt transition model, and blue-flag delay distribution. |
| **Pit-stop losses** | Stationary pit-box duration, pit-lane transit delta, green vs. VSC/SC state | **Partial** (raw `pit_duration` in Bahrain, no green/SC split or transit decomposition) | Separate pit-lane travel delta (circuit-specific) from stationary stop-time distribution (team/noise), conditioned on green vs. VSC vs. SC state. |
| **Safety Car / VSC / Red Flag** | Historical `race_control` / `track_status` flags across many seasons & circuits | **No** (not ingested yet) | Circuit-class and lap-progress conditioned hazard-rate / Markov neutralisation arrival and duration models, plus field-compression logic. |

---

## 6. Proposed Future Web Application Architecture

*Note: All web, API, database, simulation, and optimisation layers below are **proposed target architecture only** — none are installed or implemented yet.*

```text
┌──────────────────────────────────────────────────────────────────────┐
│  5. Frontend Application (React + TypeScript)                        │
│     • Race selector, strategy builder, Monte Carlo distribution      │
│       charts, sensitivity/residual diagnostics, scenario comparison  │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ REST / JSON (OpenAPI contract)
┌───────────────────────────────▼──────────────────────────────────────┐
│  4. Backend API (FastAPI + Pydantic)                                 │
│     • Request validation, auth/rate limits, job submission & status  │
│     • Thin orchestration layer (zero statistical logic in routes)    │
└───────────────┬──────────────────────────────────┬───────────────────┘
                │                                  │
┌───────────────▼──────────────────┐  ┌────────────▼───────────────────┐
│  2. Simulation & Optimisation    │  │  1. Quantitative Research      │
│     Engine (Python workers)      │  │     Engine (src/apex/)         │
│     • apex.simulation (MC roll)  │◄─┤     • ingestion, cleaning,     │
│     • apex.optimization (DP/MILP)│  │       features, models, eval   │
│     • apex.evaluation (backtest) │  │     • Headless (no matplotlib) │
└───────────────┬──────────────────┘  └────────────┬───────────────────┘
                │                                  │
┌───────────────▼──────────────────────────────────▼───────────────────┐
│  3. Persistent Storage (PostgreSQL + Object/Parquet Store)           │
│     • Relational metadata: events, sessions, drivers, stints,        │
│       model_runs, parameter_estimates, simulation_jobs, strategies   │
│     • Columnar lake (Parquet/S3): raw/cleaned telemetry & lap frames │
└──────────────────────────────────────────────────────────────────────┘
```

### Separation Principles
1. **Quantitative research engine (`src/apex/`):** Pure, headless Python library (NumPy/pandas/SciPy). Responsible for ingestion, validation, feature engineering, statistical estimation, uncertainty quantification, and out-of-sample evaluation. No FastAPI or Matplotlib dependencies in core model interfaces.
2. **Simulation & optimisation engine (`apex.simulation`, `apex.optimization`):** Consumes **serialised, versioned model artifacts** (parameter means, full covariance matrices, residual distributions, hazard rates, pit-loss distributions) rather than raw DataFrames or live API calls. Keeps forward dynamics decoupled from solver search policies.
3. **Backend API (FastAPI):** Thin typed contract using Pydantic schemas for strategy requests, parameter sets, and simulation job lifecycles; offloads long Monte Carlo/optimisation jobs to async background workers so HTTP responses stay fast.
4. **Frontend (React + TypeScript):** Visualises interactive strategy timelines, finishing-time uncertainty bands (mean, median, CVaR), compound comparisons, and diagnostic summaries fetched strictly from API contracts.
5. **Persistent storage (PostgreSQL + Parquet):** PostgreSQL stores structured relational metadata, model-run registry, experiment lineage, and cached scenario results; immutable Parquet files (local disk now, object storage later) store bulk lap/telemetry/weather time series.

---

## 7. Prioritised Implementation Roadmap

| Priority | Phase | Concrete Deliverables | Exit Criteria |
| :---: | :--- | :--- | :--- |
| **P0** | **Multi-Race Data & Hygiene Refactor** | Extract shared CR1 covariance, filtering, and config constants; decouple Matplotlib from `src/apex/models/`; add `session_key` scoping to `pooled_models.py`, dynamic compound handling to `driver_sensitivity.py`; ingest `weather`, `race_control`, and `intervals` for 5–10 dry 2024 races via config-driven CLI. | Same pipeline runs unmodified on ≥5 circuits with partitioned `data/raw/` and `data/processed/` outputs and zero hardcoded `9472`/`HARD`/`SOFT` assumptions. |
| **P1** | **Model Artifact Contract & Validation Harness** | Implement `apex.features` and `apex.evaluation`; persist `cluster_cov` and metadata in a versioned JSON/Parquet model artifact; test non-linear tyre-age specs, green-flag vs. neutralised pit-loss models, and Lap 1 handling via leave-one-race-out / stint-grouped CV. | Calibrated out-of-sample RMSE, MAE, CRPS, and 95% interval coverage reported across held-out races; `docs/experiment_log.md` and `docs/architecture.md` updated. |
| **P2** | **Core Simulation & Evaluation MVP** | Implement headless `apex.simulation` (deterministic replay first, then stochastic Monte Carlo sampling full covariance + residual + pit-loss + SC/VSC hazard draws). | Historical Bahrain & multi-race replay matches observed finishing times within calibrated bands without running optimisation. |
| **P3** | **Strategy Optimisation Engine** | Implement `apex.optimization` (exact DP/grid search over feasible 1-, 2-, and 3-stop policies respecting FIA compound rules) targeting the simulator interface. | Optimiser returns reproducible risk-adjusted strategies (expected time, CVaR, undercut windows) with counterfactual evaluation reports. |
| **P4** | **Persistence & Web Application** | Implement `apex.database` (PostgreSQL schema + migrations), FastAPI service wrapping versioned model/simulation jobs, and React/TypeScript frontend. | End-to-end local web app runs a strategy scenario from persisted race/model artifacts with full audit lineage. |

---

## 8. Top Three Immediate Engineering Priorities

1. **Generalise the core engine beyond Bahrain (P0):** Introduce config-driven `(season, session_key)` pipelines, add `session_key` scoping to modelling keys/fixed effects, remove hardcoded `HARD`/`SOFT` and lap-bucket (`1–19/20–38/39–57`) assumptions, and partition processed outputs per session.
2. **Ingest missing strategic context & establish out-of-sample evaluation (P0–P1):** Bring in OpenF1/FastF1 `weather`, `race_control` (SC/VSC/yellow/red), and `intervals` (traffic/dirty air) streams, then implement `apex.evaluation` for cross-race/stint validation before building simulation physics.
3. **Decouple & freeze a clean model-artifact contract (P1):** Consolidate duplicated CR1/filtering helpers, move Matplotlib plotting out of `src/apex/models/`, stop cross-importing private `_` helpers, and persist the full covariance matrix + parameter metadata directly from `ModelFitResult` so `apex.simulation` and a future FastAPI backend consume a stable, headless interface.
