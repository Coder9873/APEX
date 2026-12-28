"""Pooled OLS statistical modelling (Models A-D) for Bahrain GP lap-time analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from apex.models.within_stint import (
    STINT_CLUSTER_KEY_COLUMNS,
    filter_valid_stint_observations,
    validate_session_key_column,
)

ModelName = Literal["Model A", "Model B", "Model C", "Model D"]

MODEL_DESCRIPTIONS: dict[ModelName, str] = {
    "Model A": "lap_duration ~ tyre_age_on_lap",
    "Model B": "lap_duration ~ tyre_age_on_lap + lap_number",
    "Model C": "lap_duration ~ tyre_age_on_lap + lap_number + is_lap_one",
    "Model D": (
        "lap_duration ~ tyre_age_on_lap * compound + lap_number + is_lap_one + driver_fe"
    ),
}

REQUIRED_POOLED_COLUMNS: tuple[str, ...] = (
    "session_key",
    "driver_number",
    "stint_number",
    "lap_number",
    "lap_duration",
    "compound",
    "tyre_age_on_lap",
)


# ---------------------------------------------------------------------------
# 1. Data Preparation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModellingDatasetReport:
    """Audit counts and reference categories for the common complete-case dataset."""

    original_rows: int
    excluded_pit_in: int
    excluded_pit_out: int
    excluded_invalid_values: int
    excluded_missing_identifiers: int
    total_excluded: int
    final_rows: int
    driver_count: int
    cluster_count: int
    compounds: tuple[str, ...]
    reference_compound: str
    reference_driver: int


@dataclass(frozen=True)
class PreparedModellingDataset:
    """Immutable common complete-case dataset shared across Models A-D."""

    data: pd.DataFrame
    report: ModellingDatasetReport


def prepare_pooled_modelling_dataset(
    df: pd.DataFrame,
    *,
    reference_compound: str | None = None,
    reference_driver: int | None = None,
    exclude_pit_laps: bool = True,
) -> PreparedModellingDataset:
    """Build one common complete-case dataset shared by Models A-D.

    Sequentially excludes pit-in laps (``has_pit_stop``), pit-out laps
    (``is_pit_out_lap``), invalid/non-finite/non-positive ``lap_duration`` or
    negative ``tyre_age_on_lap``, and rows with missing identifiers
    (``driver_number``, ``stint_number``, ``lap_number``, ``compound``).
    Neither ``df`` nor any column on ``df`` is mutated.
    """
    missing_cols = [col for col in REQUIRED_POOLED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Input DataFrame is missing required column(s): {missing_cols}"
        )

    original_rows = len(df)
    if original_rows == 0:
        raise ValueError("Input DataFrame is empty; cannot prepare modelling dataset.")

    validate_session_key_column(df, require_non_null=True, context="Input DataFrame")

    # Step 1-3: Exclude pit-in, pit-out, and invalid numeric timing/age rows.
    valid_df, excl_pit_in, excl_pit_out, excl_invalid = filter_valid_stint_observations(
        df,
        exclude_pit_laps=exclude_pit_laps,
    )

    # Step 4: Require complete, finite identifier fields (driver, stint, lap, compound).
    # Convert to NumPy float64 with explicit NaN sentinel so nullable pandas
    # Int64 columns containing pd.NA never produce nullable boolean masks that
    # undercount excluded rows under (~mask).sum().
    numeric_driver = pd.to_numeric(valid_df["driver_number"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    numeric_stint = pd.to_numeric(valid_df["stint_number"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    numeric_lap = pd.to_numeric(valid_df["lap_number"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    clean_compound = valid_df["compound"].astype("string").str.strip().str.upper()
    compound_valid = (
        (clean_compound.notna() & (clean_compound != ""))
        .fillna(False)
        .to_numpy(dtype=bool)
    )

    id_valid_mask = (
        np.isfinite(numeric_driver)
        & np.isfinite(numeric_stint)
        & np.isfinite(numeric_lap)
        & (numeric_lap >= 1)
        & compound_valid
    )
    excluded_missing_ids = int((~id_valid_mask).sum())

    common_df = valid_df.iloc[id_valid_mask].copy()
    if common_df.empty:
        raise ValueError(
            "No complete-case observations remain after exclusions; cannot fit Models A-D."
        )

    common_df["session_key"] = pd.to_numeric(
        common_df["session_key"], errors="raise"
    ).astype("int64")
    common_df["driver_number"] = numeric_driver[id_valid_mask].astype("int64")
    common_df["stint_number"] = numeric_stint[id_valid_mask].astype("int64")
    common_df["lap_number"] = numeric_lap[id_valid_mask].astype("int64")
    common_df["compound"] = clean_compound.iloc[id_valid_mask].astype("object")
    common_df["is_lap_one"] = (common_df["lap_number"] == 1).astype("int64")
    common_df = common_df.sort_values(
        by=["session_key", "driver_number", "lap_number"]
    ).reset_index(drop=True)

    compounds = tuple(sorted(common_df["compound"].unique().tolist()))
    drivers = sorted(int(d) for d in common_df["driver_number"].unique().tolist())

    if reference_compound is None:
        resolved_ref_compound = "HARD" if "HARD" in compounds else compounds[0]
    else:
        resolved_ref_compound = reference_compound.strip().upper()
        if resolved_ref_compound not in compounds:
            raise ValueError(
                f"reference_compound {resolved_ref_compound!r} not present in "
                f"available compounds {compounds}."
            )

    if reference_driver is None:
        resolved_ref_driver = drivers[0]
    else:
        resolved_ref_driver = int(reference_driver)
        if resolved_ref_driver not in drivers:
            raise ValueError(
                f"reference_driver {resolved_ref_driver} not present in "
                f"available drivers {drivers}."
            )

    total_excluded = (
        excl_pit_in + excl_pit_out + excl_invalid + excluded_missing_ids
    )
    expected_excluded = original_rows - len(common_df)
    if total_excluded != expected_excluded:
        raise RuntimeError(
            f"Exclusion accounting mismatch: total_excluded={total_excluded} "
            f"!= original_rows - final_rows ({expected_excluded})."
        )
    report = ModellingDatasetReport(
        original_rows=original_rows,
        excluded_pit_in=excl_pit_in,
        excluded_pit_out=excl_pit_out,
        excluded_invalid_values=excl_invalid,
        excluded_missing_identifiers=excluded_missing_ids,
        total_excluded=total_excluded,
        final_rows=len(common_df),
        driver_count=len(drivers),
        cluster_count=int(
            common_df.groupby(list(STINT_CLUSTER_KEY_COLUMNS), sort=False).ngroups
        ),
        compounds=compounds,
        reference_compound=resolved_ref_compound,
        reference_driver=resolved_ref_driver,
    )
    return PreparedModellingDataset(data=common_df, report=report)


def build_model_design_matrix(
    prepared: PreparedModellingDataset,
    model_name: ModelName,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Construct the design matrix ``X``, response ``y``, and column names for a model.

    Specification hierarchy:
      - Model A: ``intercept``, ``tyre_age_on_lap``
      - Model B: Model A + ``lap_number``
      - Model C: Model B + ``is_lap_one``
      - Model D: Model C + ``driver_<id>`` fixed effects + ``compound_<name>``
        main effects + ``compound_<name>_x_tyre_age`` interaction terms

    In Model D, ``tyre_age_on_lap`` estimates the tyre-age slope for the
    ``reference_compound`` (recorded in ``prepared.report``), each
    ``compound_<name>`` estimates the intercept offset at ``tyre_age_on_lap == 0``
    relative to ``reference_compound``, and each ``compound_<name>_x_tyre_age``
    estimates the incremental tyre-age slope difference relative to
    ``reference_compound``.
    """
    if model_name not in MODEL_DESCRIPTIONS:
        raise ValueError(f"Unsupported model_name: {model_name!r}")

    df = prepared.data
    ref_compound = prepared.report.reference_compound
    ref_driver = prepared.report.reference_driver

    columns: dict[str, np.ndarray] = {
        "intercept": np.ones(len(df), dtype=float),
        "tyre_age_on_lap": df["tyre_age_on_lap"].to_numpy(dtype=float),
    }

    if model_name in ("Model B", "Model C", "Model D"):
        columns["lap_number"] = df["lap_number"].to_numpy(dtype=float)

    if model_name in ("Model C", "Model D"):
        columns["is_lap_one"] = df["is_lap_one"].to_numpy(dtype=float)

    if model_name == "Model D":
        drivers = sorted(int(d) for d in df["driver_number"].unique().tolist())
        for drv in drivers:
            if drv != ref_driver:
                columns[f"driver_{drv}"] = (df["driver_number"] == drv).to_numpy(
                    dtype=float
                )

        non_ref_compounds = [c for c in prepared.report.compounds if c != ref_compound]
        for comp in non_ref_compounds:
            columns[f"compound_{comp}"] = (df["compound"] == comp).to_numpy(dtype=float)

        tyre_age = columns["tyre_age_on_lap"]
        for comp in non_ref_compounds:
            columns[f"compound_{comp}_x_tyre_age"] = (
                columns[f"compound_{comp}"] * tyre_age
            )

    feature_names = list(columns.keys())
    X = np.column_stack([columns[name] for name in feature_names])
    y = df["lap_duration"].to_numpy(dtype=float)
    return X, y, feature_names


# ---------------------------------------------------------------------------
# 2. Diagnostics (Matrix Rank & Cluster-Robust Reliability)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MatrixRankDiagnostics:
    """Numerical rank and collinearity check prior to OLS fitting."""

    n_observations: int
    n_predictors: int
    matrix_rank: int
    is_full_rank: bool
    rank_deficiency: int
    condition_number: float
    zero_variance_columns: tuple[str, ...]
    dependent_columns: tuple[str, ...]


@dataclass(frozen=True)
class ClusterDiagnostics:
    """Diagnostics evaluating driver-stint cluster-robust inference reliability."""

    cluster_count: int
    min_cluster_size: int
    median_cluster_size: float
    max_cluster_size: int
    small_sample_multiplier: float
    single_stint_drivers: tuple[int, ...]
    inference_reliable: bool
    reliability_warnings: tuple[str, ...]


def check_matrix_rank(
    X: np.ndarray,
    feature_names: list[str],
    *,
    tol: float | None = None,
) -> MatrixRankDiagnostics:
    """Inspect design matrix rank and identify zero-variance or dependent columns.

    Does not drop any columns silently.
    """
    n_obs, n_cols = X.shape
    if n_cols != len(feature_names):
        raise ValueError(
            f"Feature name count ({len(feature_names)}) does not match X columns ({n_cols})."
        )

    rank = int(np.linalg.matrix_rank(X, tol=tol))
    is_full_rank = (rank == n_cols) and (n_obs >= n_cols)
    rank_deficiency = max(0, n_cols - rank)
    cond = float(np.linalg.cond(X)) if (n_obs > 0 and n_cols > 0) else float("inf")

    zero_var_cols: list[str] = []
    for idx, name in enumerate(feature_names):
        if name == "intercept":
            continue
        if np.allclose(X[:, idx], X[0, idx]):
            zero_var_cols.append(name)

    dependent_cols: list[str] = []
    if rank < n_cols and n_cols > 0:
        # Incrementally test each column's contribution to rank without dropping it.
        running_cols: list[int] = []
        running_rank = 0
        for idx, name in enumerate(feature_names):
            candidate = [*running_cols, idx]
            cand_rank = int(np.linalg.matrix_rank(X[:, candidate], tol=tol))
            if cand_rank > running_rank:
                running_cols = candidate
                running_rank = cand_rank
            else:
                dependent_cols.append(name)

    return MatrixRankDiagnostics(
        n_observations=n_obs,
        n_predictors=n_cols,
        matrix_rank=rank,
        is_full_rank=is_full_rank,
        rank_deficiency=rank_deficiency,
        condition_number=cond,
        zero_variance_columns=tuple(zero_var_cols),
        dependent_columns=tuple(dependent_cols),
    )


def compute_cluster_diagnostics(
    df: pd.DataFrame,
    *,
    n_observations: int,
    n_predictors: int,
    rank_diagnostics: MatrixRankDiagnostics,
    cluster_se: np.ndarray,
    feature_names: list[str],
    min_recommended_clusters: int = 30,
) -> ClusterDiagnostics:
    """Assess whether session-driver-stint cluster-robust covariance inference is reliable."""
    validate_session_key_column(df, require_non_null=True, context="Cluster diagnostics DataFrame")
    cluster_sizes = df.groupby(list(STINT_CLUSTER_KEY_COLUMNS), sort=False).size()
    cluster_count = int(len(cluster_sizes))
    min_size = int(cluster_sizes.min()) if cluster_count > 0 else 0
    median_size = float(cluster_sizes.median()) if cluster_count > 0 else 0.0
    max_size = int(cluster_sizes.max()) if cluster_count > 0 else 0

    if cluster_count > 1 and n_observations > n_predictors:
        cr1_multiplier = float(
            (cluster_count / (cluster_count - 1))
            * ((n_observations - 1) / (n_observations - n_predictors))
        )
    else:
        cr1_multiplier = float("nan")

    stints_per_driver = (
        df.drop_duplicates(subset=list(STINT_CLUSTER_KEY_COLUMNS))
        .groupby("driver_number", sort=False)
        .size()
    )
    single_stint_drivers = tuple(
        sorted(int(d) for d in stints_per_driver[stints_per_driver <= 1].index.tolist())
    )

    warnings_list: list[str] = []
    if not rank_diagnostics.is_full_rank:
        warnings_list.append(
            f"Design matrix is rank-deficient (rank={rank_diagnostics.matrix_rank} < "
            f"predictors={rank_diagnostics.n_predictors}); coefficients are not uniquely identified."
        )
    if cluster_count < 2:
        warnings_list.append(
            f"Only {cluster_count} cluster(s) available; cluster-robust SEs require >= 2 clusters."
        )
    elif cluster_count < min_recommended_clusters:
        warnings_list.append(
            f"Low cluster count (G={cluster_count} < {min_recommended_clusters}); "
            "asymptotic cluster-robust SEs may underestimate variance."
        )
    if cluster_count <= n_predictors:
        warnings_list.append(
            f"Clusters (G={cluster_count}) do not exceed predictors (k={n_predictors}); "
            "cluster-level degrees of freedom are severely constrained."
        )
    if n_observations <= n_predictors:
        warnings_list.append(
            f"Observations (n={n_observations}) do not exceed predictors (k={n_predictors})."
        )

    has_driver_fe = any(name.startswith("driver_") for name in feature_names)
    if has_driver_fe and single_stint_drivers:
        warnings_list.append(
            f"Driver fixed effects include single-stint driver(s) {list(single_stint_drivers)}; "
            "cluster-level score equals zero for singleton driver dummies, yielding degenerate CR1 SEs."
        )

    near_zero_se = [
        name
        for name, se in zip(feature_names, cluster_se)
        if np.isnan(se) or se <= 1e-12
    ]
    if near_zero_se:
        warnings_list.append(
            f"Degenerate/undefined cluster-robust SEs observed for: {near_zero_se}."
        )

    inference_reliable = (
        rank_diagnostics.is_full_rank
        and cluster_count >= min_recommended_clusters
        and cluster_count > n_predictors
        and n_observations > n_predictors
        and not near_zero_se
        and not (has_driver_fe and bool(single_stint_drivers))
    )

    return ClusterDiagnostics(
        cluster_count=cluster_count,
        min_cluster_size=min_size,
        median_cluster_size=median_size,
        max_cluster_size=max_size,
        small_sample_multiplier=cr1_multiplier,
        single_stint_drivers=single_stint_drivers,
        inference_reliable=inference_reliable,
        reliability_warnings=tuple(warnings_list),
    )


# ---------------------------------------------------------------------------
# 3. Metrics & 4. Model Fitting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegressionMetrics:
    """Goodness-of-fit and information criteria for a fitted OLS model."""

    n_observations: int
    n_predictors: int
    matrix_rank: int
    r_squared: float
    adj_r_squared: float
    rmse: float
    mae: float
    residual_std: float
    aic: float
    bic: float


@dataclass(frozen=True)
class ModelFitResult:
    """Complete result bundle for one fitted pooled OLS specification."""

    model_name: ModelName
    formula_description: str
    reference_compound: str
    reference_driver: int
    coefficients: pd.DataFrame
    metrics: RegressionMetrics
    rank_diagnostics: MatrixRankDiagnostics
    cluster_diagnostics: ClusterDiagnostics
    residuals: np.ndarray
    fitted_values: np.ndarray


def compute_regression_metrics(
    y: np.ndarray,
    y_hat: np.ndarray,
    *,
    n_predictors: int,
    matrix_rank: int,
) -> RegressionMetrics:
    """Compute in-sample fit metrics and Gaussian AIC/BIC (using df_params = matrix_rank)."""
    n_obs = len(y)
    residuals = y - y_hat
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))

    rmse = float(np.sqrt(ss_res / n_obs))
    mae = float(np.mean(np.abs(residuals)))
    r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")

    df_resid = n_obs - matrix_rank
    if df_resid > 0 and ss_tot > 0.0:
        adj_r_squared = float(1.0 - (1.0 - r_squared) * (n_obs - 1) / df_resid)
        residual_std = float(np.sqrt(ss_res / df_resid))
    else:
        adj_r_squared = float("nan")
        residual_std = float("nan")

    if ss_res > 0.0 and n_obs > 0:
        log_lik = -0.5 * n_obs * (np.log(2.0 * np.pi) + np.log(ss_res / n_obs) + 1.0)
        aic = float(2.0 * matrix_rank - 2.0 * log_lik)
        bic = float(matrix_rank * np.log(n_obs) - 2.0 * log_lik)
    else:
        aic = float("nan")
        bic = float("nan")

    return RegressionMetrics(
        n_observations=n_obs,
        n_predictors=n_predictors,
        matrix_rank=matrix_rank,
        r_squared=r_squared,
        adj_r_squared=adj_r_squared,
        rmse=rmse,
        mae=mae,
        residual_std=residual_std,
        aic=aic,
        bic=bic,
    )


def fit_ols_with_cluster_se(
    prepared: PreparedModellingDataset,
    model_name: ModelName,
    *,
    raise_on_rank_deficiency: bool = False,
) -> ModelFitResult:
    """Fit OLS with classical and driver-stint CR1 cluster-robust standard errors.

    Checks matrix rank before fitting and reports any rank deficiency without
    silently dropping predictors.
    """
    X, y, feature_names = build_model_design_matrix(prepared, model_name)
    rank_diag = check_matrix_rank(X, feature_names)

    if raise_on_rank_deficiency and not rank_diag.is_full_rank:
        raise ValueError(
            f"{model_name} design matrix is rank-deficient (rank={rank_diag.matrix_rank} < "
            f"k={rank_diag.n_predictors}); dependent columns: {list(rank_diag.dependent_columns)}"
        )

    n_obs, n_cols = X.shape
    validate_session_key_column(
        prepared.data, require_non_null=True, context="Prepared modelling DataFrame"
    )
    cluster_groups = prepared.data.groupby(
        list(STINT_CLUSTER_KEY_COLUMNS), sort=False
    ).indices
    n_clusters = len(cluster_groups)

    if not rank_diag.is_full_rank:
        nan_vec = np.full(n_cols, np.nan, dtype=float)
        nan_obs = np.full(n_obs, np.nan, dtype=float)
        cluster_diag = compute_cluster_diagnostics(
            prepared.data,
            n_observations=n_obs,
            n_predictors=n_cols,
            rank_diagnostics=rank_diag,
            cluster_se=nan_vec,
            feature_names=feature_names,
        )
        metrics = RegressionMetrics(
            n_observations=n_obs,
            n_predictors=n_cols,
            matrix_rank=rank_diag.matrix_rank,
            r_squared=float("nan"),
            adj_r_squared=float("nan"),
            rmse=float("nan"),
            mae=float("nan"),
            residual_std=float("nan"),
            aic=float("nan"),
            bic=float("nan"),
        )
        coef_df = pd.DataFrame(
            {
                "model": model_name,
                "term": feature_names,
                "estimate": nan_vec,
                "classical_se": nan_vec,
                "classical_p": nan_vec,
                "cluster_se": nan_vec,
                "cluster_t": nan_vec,
                "cluster_p": nan_vec,
                "cluster_ci_lower": nan_vec,
                "cluster_ci_upper": nan_vec,
            }
        )
        return ModelFitResult(
            model_name=model_name,
            formula_description=MODEL_DESCRIPTIONS[model_name],
            reference_compound=prepared.report.reference_compound,
            reference_driver=prepared.report.reference_driver,
            coefficients=coef_df,
            metrics=metrics,
            rank_diagnostics=rank_diag,
            cluster_diagnostics=cluster_diag,
            residuals=nan_obs,
            fitted_values=nan_obs,
        )

    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    residuals = y - y_hat

    metrics = compute_regression_metrics(
        y,
        y_hat,
        n_predictors=n_cols,
        matrix_rank=rank_diag.matrix_rank,
    )

    xtx_inv = np.linalg.inv(X.T @ X)

    df_resid = n_obs - rank_diag.matrix_rank
    if df_resid > 0:
        sigma2 = float(np.sum(residuals**2) / df_resid)
        classical_cov = sigma2 * xtx_inv
        classical_se = np.sqrt(np.maximum(np.diag(classical_cov), 0.0))
    else:
        classical_se = np.full(n_cols, np.nan, dtype=float)

    if n_clusters >= 2 and n_obs > n_cols:
        meat = np.zeros((n_cols, n_cols), dtype=float)
        for row_idx in cluster_groups.values():
            score = X[row_idx].T @ residuals[row_idx]
            meat += np.outer(score, score)
        cr1_mult = (n_clusters / (n_clusters - 1)) * ((n_obs - 1) / (n_obs - n_cols))
        cluster_cov = cr1_mult * (xtx_inv @ meat @ xtx_inv)
        cluster_se = np.sqrt(np.maximum(np.diag(cluster_cov), 0.0))
    else:
        cluster_se = np.full(n_cols, np.nan, dtype=float)

    cluster_diag = compute_cluster_diagnostics(
        prepared.data,
        n_observations=n_obs,
        n_predictors=n_cols,
        rank_diagnostics=rank_diag,
        cluster_se=cluster_se,
        feature_names=feature_names,
    )

    # Compute t-statistics, p-values, and 95% confidence intervals.
    classical_t = np.divide(
        beta,
        classical_se,
        out=np.full_like(beta, np.nan, dtype=float),
        where=np.isfinite(classical_se) & (classical_se > 0),
    )
    if df_resid > 0:
        classical_p = np.where(
            np.isfinite(classical_t),
            2.0 * stats.t.sf(np.abs(classical_t), df=df_resid),
            np.nan,
        )
    else:
        classical_p = np.full(n_cols, np.nan, dtype=float)

    cluster_t = np.divide(
        beta,
        cluster_se,
        out=np.full_like(beta, np.nan, dtype=float),
        where=np.isfinite(cluster_se) & (cluster_se > 0),
    )
    df_cluster = n_clusters - 1
    if df_cluster > 0:
        cluster_p = np.where(
            np.isfinite(cluster_t),
            2.0 * stats.t.sf(np.abs(cluster_t), df=df_cluster),
            np.nan,
        )
        t_crit = float(stats.t.ppf(0.975, df=df_cluster))
        ci_lower = beta - t_crit * cluster_se
        ci_upper = beta + t_crit * cluster_se
    else:
        cluster_p = np.full(n_cols, np.nan, dtype=float)
        ci_lower = np.full(n_cols, np.nan, dtype=float)
        ci_upper = np.full(n_cols, np.nan, dtype=float)

    coef_df = pd.DataFrame(
        {
            "model": model_name,
            "term": feature_names,
            "estimate": beta,
            "classical_se": classical_se,
            "classical_p": classical_p,
            "cluster_se": cluster_se,
            "cluster_t": cluster_t,
            "cluster_p": cluster_p,
            "cluster_ci_lower": ci_lower,
            "cluster_ci_upper": ci_upper,
        }
    )

    return ModelFitResult(
        model_name=model_name,
        formula_description=MODEL_DESCRIPTIONS[model_name],
        reference_compound=prepared.report.reference_compound,
        reference_driver=prepared.report.reference_driver,
        coefficients=coef_df,
        metrics=metrics,
        rank_diagnostics=rank_diag,
        cluster_diagnostics=cluster_diag,
        residuals=residuals,
        fitted_values=y_hat,
    )


def fit_pooled_models_a_to_d(
    prepared: PreparedModellingDataset,
    *,
    raise_on_rank_deficiency: bool = False,
) -> dict[ModelName, ModelFitResult]:
    """Fit Models A, B, C, and D on the exact same prepared complete-case dataset."""
    models: tuple[ModelName, ...] = ("Model A", "Model B", "Model C", "Model D")
    return {
        name: fit_ols_with_cluster_se(
            prepared,
            name,
            raise_on_rank_deficiency=raise_on_rank_deficiency,
        )
        for name in models
    }


def summarize_model_comparison(results: dict[ModelName, ModelFitResult]) -> pd.DataFrame:
    """Build a concise comparison table across Models A-D."""
    rows: list[dict[str, object]] = []
    for name, fit in results.items():
        rows.append(
            {
                "model": name,
                "formula": fit.formula_description,
                "n_observations": fit.metrics.n_observations,
                "n_predictors": fit.metrics.n_predictors,
                "matrix_rank": fit.metrics.matrix_rank,
                "is_full_rank": fit.rank_diagnostics.is_full_rank,
                "r_squared": fit.metrics.r_squared,
                "adj_r_squared": fit.metrics.adj_r_squared,
                "rmse": fit.metrics.rmse,
                "mae": fit.metrics.mae,
                "aic": fit.metrics.aic,
                "bic": fit.metrics.bic,
                "clusters": fit.cluster_diagnostics.cluster_count,
                "cluster_inference_reliable": fit.cluster_diagnostics.inference_reliable,
            }
        )
    return pd.DataFrame(rows)


def extract_combined_coefficients(results: dict[ModelName, ModelFitResult]) -> pd.DataFrame:
    """Concatenate coefficient and uncertainty tables across Models A-D."""
    frames = [fit.coefficients for fit in results.values()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
