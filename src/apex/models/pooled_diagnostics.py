"""Robustness, ablation, residual, and influence diagnostics for APEX pooled models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from apex.models.pooled_models import (
    ClusterDiagnostics,
    MatrixRankDiagnostics,
    ModelFitResult,
    PreparedModellingDataset,
    RegressionMetrics,
    build_model_design_matrix,
    check_matrix_rank,
    compute_cluster_diagnostics,
    compute_regression_metrics,
    fit_ols_with_cluster_se,
    prepare_pooled_modelling_dataset,
)
from apex.models.within_stint import (
    COMPOUND_COLORS,
    STINT_CLUSTER_KEY_COLUMNS,
    validate_session_key_column,
)
from apex.models.within_stint_diagnostics import DEFAULT_RACE_SEGMENTS

DEFAULT_MIN_RECOMMENDED_CLUSTERS = 30


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _ensure_parent_dir(path: Path) -> None:
    """Create parent directories for an output file path if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)


def _compute_cr1_se(
    X: np.ndarray,
    residuals: np.ndarray,
    cluster_groups: dict[object, np.ndarray],
    xtx_inv: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute CR1 cluster-robust standard errors and finite-sample multiplier."""
    n_obs, n_cols = X.shape
    n_clusters = len(cluster_groups)
    if n_clusters < 2 or n_obs <= n_cols:
        return np.full(n_cols, np.nan, dtype=float), float("nan")

    meat = np.zeros((n_cols, n_cols), dtype=float)
    for row_idx in cluster_groups.values():
        score = X[row_idx].T @ residuals[row_idx]
        meat += np.outer(score, score)

    cr1_mult = float((n_clusters / (n_clusters - 1)) * ((n_obs - 1) / (n_obs - n_cols)))
    cluster_cov = cr1_mult * (xtx_inv @ meat @ xtx_inv)
    cluster_se = np.sqrt(np.maximum(np.diag(cluster_cov), 0.0))
    return cluster_se, cr1_mult


def _compute_inference_columns(
    beta: np.ndarray,
    se: np.ndarray,
    *,
    df: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return t-statistics, two-sided p-values, and 95% confidence intervals."""
    t_stat = np.divide(
        beta,
        se,
        out=np.full_like(beta, np.nan, dtype=float),
        where=np.isfinite(se) & (se > 0),
    )
    if df > 0:
        p_val = np.where(
            np.isfinite(t_stat),
            2.0 * stats.t.sf(np.abs(t_stat), df=df),
            np.nan,
        )
        t_crit = float(stats.t.ppf(0.975, df=df))
        ci_lower = beta - t_crit * se
        ci_upper = beta + t_crit * se
    else:
        n_cols = len(beta)
        p_val = np.full(n_cols, np.nan, dtype=float)
        ci_lower = np.full(n_cols, np.nan, dtype=float)
        ci_upper = np.full(n_cols, np.nan, dtype=float)
    return t_stat, p_val, ci_lower, ci_upper


def _safe_pearson_corr(x: pd.Series, y: pd.Series) -> float:
    """Compute Pearson correlation safely when either vector is constant or too short."""
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    x_arr = x.to_numpy(dtype=float)
    y_arr = y.to_numpy(dtype=float)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    if int(valid.sum()) < 2:
        return float("nan")
    xv = x_arr[valid]
    yv = y_arr[valid]
    if np.allclose(xv, xv[0]) or np.allclose(yv, yv[0]):
        return float("nan")
    return float(np.corrcoef(xv, yv)[0, 1])


# ---------------------------------------------------------------------------
# Task 1: Clustering Robustness & Small-Sample Feasibility
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WildClusterBootstrapSummary:
    """Results and feasibility assessment for Rademacher wild cluster bootstrap."""

    feasible_with_existing_deps: bool
    method_description: str
    grouping_variable: str
    n_clusters: int
    n_bootstrap: int
    random_seed: int
    cr2_limitation_note: str
    results: pd.DataFrame


@dataclass(frozen=True)
class ClusterRobustnessResult:
    """Comparison of classical OLS, driver-stint CR1, and driver-level CR1 SEs."""

    comparison_table: pd.DataFrame
    driver_stint_diagnostics: ClusterDiagnostics
    driver_diagnostics: ClusterDiagnostics
    wild_cluster_bootstrap: WildClusterBootstrapSummary


def compute_driver_cluster_diagnostics(
    df: pd.DataFrame,
    *,
    n_observations: int,
    n_predictors: int,
    rank_diagnostics: MatrixRankDiagnostics,
    cluster_se: np.ndarray,
    feature_names: list[str],
    min_recommended_clusters: int = DEFAULT_MIN_RECOMMENDED_CLUSTERS,
) -> ClusterDiagnostics:
    """Evaluate reliability of driver-level CR1 cluster-robust inference."""
    cluster_sizes = df.groupby("driver_number", sort=False).size()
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

    warnings_list: list[str] = []
    if not rank_diagnostics.is_full_rank:
        warnings_list.append(
            f"Design matrix is rank-deficient (rank={rank_diagnostics.matrix_rank} < "
            f"predictors={rank_diagnostics.n_predictors}); coefficients are not uniquely identified."
        )
    if cluster_count < 2:
        warnings_list.append(
            f"Only {cluster_count} driver cluster(s) available; cluster-robust SEs require >= 2 clusters."
        )
    elif cluster_count < min_recommended_clusters:
        warnings_list.append(
            f"Low driver cluster count (G={cluster_count} < {min_recommended_clusters}); "
            "conventional cluster-robust asymptotic inference and t(G-1) critical values can be unreliable."
        )
    if cluster_count <= n_predictors:
        warnings_list.append(
            f"Driver clusters (G={cluster_count}) do not exceed predictors (k={n_predictors}); "
            "the cluster meat matrix has rank at most G-1 < k, leaving full parameter covariance under-identified."
        )
    if n_observations <= n_predictors:
        warnings_list.append(
            f"Observations (n={n_observations}) do not exceed predictors (k={n_predictors})."
        )

    has_driver_fe = any(name.startswith("driver_") for name in feature_names)
    if has_driver_fe:
        warnings_list.append(
            "Driver fixed effects span driver cluster indicators, so OLS residuals sum to zero within "
            "every driver cluster; cluster scores on driver fixed-effect columns (and the intercept) "
            "are identically zero, making driver-level CR1 SEs for fixed-effect terms reflect only "
            "covariate-mean uncertainty (and collapse near zero when covariates match the reference driver)."
        )

    near_zero_se = [
        name
        for name, se in zip(feature_names, cluster_se)
        if np.isnan(se) or se <= 1e-10
    ]
    if near_zero_se:
        warnings_list.append(
            f"Degenerate/near-zero driver-level CR1 SEs observed for: {near_zero_se}."
        )

    inference_reliable = (
        rank_diagnostics.is_full_rank
        and cluster_count >= min_recommended_clusters
        and cluster_count > n_predictors
        and n_observations > n_predictors
        and not near_zero_se
        and not has_driver_fe
    )

    return ClusterDiagnostics(
        cluster_count=cluster_count,
        min_cluster_size=min_size,
        median_cluster_size=median_size,
        max_cluster_size=max_size,
        small_sample_multiplier=cr1_multiplier,
        single_stint_drivers=(),
        inference_reliable=inference_reliable,
        reliability_warnings=tuple(warnings_list),
    )


def run_driver_wild_cluster_bootstrap(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    cluster_groups: dict[object, np.ndarray],
    *,
    beta_full: np.ndarray,
    cr1_se_full: np.ndarray,
    n_bootstrap: int = 999,
    random_seed: int = 42,
) -> WildClusterBootstrapSummary:
    """Assess small-sample driver-cluster inference via null-imposed Rademacher WCB-t.

    Uses only existing NumPy/SciPy dependencies (no additional packages required).
    Evaluates substantive non-fixed-effect predictors with non-degenerate CR1 SEs;
    driver fixed-effect dummies and the intercept have zero within-driver cluster
    scores under OLS and are skipped with an explicit note.
    """
    n_obs, n_cols = X.shape
    cluster_indices = list(cluster_groups.values())
    n_clusters = len(cluster_indices)

    cr2_note = (
        "Bell-McCaffrey CR2 variance adjustment requires inverting (I_g - H_gg), which is "
        "singular along constant driver-level vectors whenever driver fixed effects are included; "
        "custom generalized-inverse CR2 with Satterthwaite df is feasible in NumPy/SciPy, whereas "
        "restricted Rademacher wild cluster bootstrap (WCB-t, Cameron-Gelbach-Miller 2008) avoids "
        "cluster leverage inversion directly and runs in pure NumPy."
    )
    method_desc = (
        "Null-imposed (restricted) Rademacher Wild Cluster Bootstrap (WCB-t) grouped by driver_number"
    )

    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1.")

    if n_clusters < 2 or n_obs <= n_cols or not np.all(np.isfinite(beta_full)):
        return WildClusterBootstrapSummary(
            feasible_with_existing_deps=True,
            method_description=method_desc,
            grouping_variable="driver_number",
            n_clusters=n_clusters,
            n_bootstrap=n_bootstrap,
            random_seed=random_seed,
            cr2_limitation_note=cr2_note,
            results=pd.DataFrame(
                columns=[
                    "term",
                    "estimate",
                    "driver_cr1_se",
                    "driver_cr1_t",
                    "wcb_t_p_value",
                    "wcb_evaluated",
                    "wcb_note",
                ]
            ),
        )

    xtx_inv = np.linalg.inv(X.T @ X)
    cluster_xtx = [X[idx].T @ X[idx] for idx in cluster_indices]
    cr1_mult = (n_clusters / (n_clusters - 1)) * ((n_obs - 1) / (n_obs - n_cols))

    rng = np.random.default_rng(random_seed)
    weights = rng.choice(np.array([-1.0, 1.0]), size=(n_bootstrap, n_clusters))

    rows: list[dict[str, object]] = []
    for col_idx, term in enumerate(feature_names):
        est = float(beta_full[col_idx])
        se_obs = float(cr1_se_full[col_idx])

        is_fe_or_intercept = term == "intercept" or term.startswith("driver_")
        if is_fe_or_intercept or not np.isfinite(se_obs) or se_obs <= 1e-10:
            rows.append(
                {
                    "term": term,
                    "estimate": est,
                    "driver_cr1_se": se_obs,
                    "driver_cr1_t": float("nan"),
                    "wcb_t_p_value": float("nan"),
                    "wcb_evaluated": False,
                    "wcb_note": (
                        "Skipped: within-driver fixed-effect invariance makes cluster score identically zero."
                        if is_fe_or_intercept
                        else "Skipped: degenerate CR1 SE prevents studentized WCB-t."
                    ),
                }
            )
            continue

        # Fit restricted OLS imposing H0: beta[col_idx] = 0.
        keep_cols = [i for i in range(n_cols) if i != col_idx]
        X_res = X[:, keep_cols]
        beta_res, _, _, _ = np.linalg.lstsq(X_res, y, rcond=None)
        e_res = y - X_res @ beta_res

        scores_res = np.vstack([X[idx].T @ e_res[idx] for idx in cluster_indices])  # (G, k)
        # For each bootstrap draw b: sum_g w_{b,g} * score_g -> (B, k)
        weighted_total_scores = weights @ scores_res  # (B, k)
        delta_beta_star = weighted_total_scores @ xtx_inv.T  # (B, k)
        beta_j_star = delta_beta_star[:, col_idx]

        # Exact bootstrap cluster scores: s_g^* = w_g * s_g - (X_g^T X_g) delta_beta^*
        var_j_star = np.zeros(n_bootstrap, dtype=float)
        xtx_inv_row = xtx_inv[col_idx, :]  # (k,)
        for g_idx in range(n_clusters):
            s_g_star = (
                weights[:, [g_idx]] * scores_res[g_idx][None, :]
                - delta_beta_star @ cluster_xtx[g_idx].T
            )  # (B, k)
            proj = s_g_star @ xtx_inv_row  # (B,)
            var_j_star += proj ** 2
        se_j_star = np.sqrt(cr1_mult * np.maximum(var_j_star, 0.0))

        valid_star = np.isfinite(se_j_star) & (se_j_star > 1e-12)
        t_obs = abs(est / se_obs)
        if int(valid_star.sum()) > 0:
            t_star = np.abs(beta_j_star[valid_star] / se_j_star[valid_star])
            wcb_p = float(np.mean(t_star >= t_obs))
            note = "Evaluated (restricted Rademacher WCB-t)"
        else:
            wcb_p = float("nan")
            note = "Undefined bootstrap CR1 variance"

        rows.append(
            {
                "term": term,
                "estimate": est,
                "driver_cr1_se": se_obs,
                "driver_cr1_t": float(est / se_obs),
                "wcb_t_p_value": wcb_p,
                "wcb_evaluated": bool(np.isfinite(wcb_p)),
                "wcb_note": note,
            }
        )

    return WildClusterBootstrapSummary(
        feasible_with_existing_deps=True,
        method_description=method_desc,
        grouping_variable="driver_number",
        n_clusters=n_clusters,
        n_bootstrap=n_bootstrap,
        random_seed=random_seed,
        cr2_limitation_note=cr2_note,
        results=pd.DataFrame(rows),
    )


def compare_model_d_clustering(
    prepared: PreparedModellingDataset,
    model_d_fit: ModelFitResult | None = None,
    *,
    run_wild_bootstrap: bool = True,
    n_bootstrap: int = 999,
    random_seed: int = 42,
) -> ClusterRobustnessResult:
    """Compare Classical OLS, driver-stint CR1, and driver-level CR1 SEs for Model D.

    Uses the exact same Model D design matrix and fitted OLS coefficients across
    all three covariance estimators.
    """
    fit = (
        model_d_fit
        if model_d_fit is not None
        else fit_ols_with_cluster_se(prepared, "Model D")
    )
    if fit.model_name != "Model D":
        raise ValueError(f"Expected Model D fit result, got {fit.model_name!r}.")

    X, y, feature_names = build_model_design_matrix(prepared, "Model D")
    rank_diag = fit.rank_diagnostics
    coef_table = fit.coefficients
    beta = coef_table["estimate"].to_numpy(dtype=float)
    residuals = fit.residuals
    n_obs, n_cols = X.shape

    driver_groups = prepared.data.groupby("driver_number", sort=False).indices
    validate_session_key_column(
        prepared.data, require_non_null=True, context="Prepared modelling DataFrame"
    )
    driver_stint_groups = prepared.data.groupby(
        list(STINT_CLUSTER_KEY_COLUMNS), sort=False
    ).indices

    if rank_diag.is_full_rank:
        xtx_inv = np.linalg.inv(X.T @ X)
        driver_se, driver_mult = _compute_cr1_se(X, residuals, driver_groups, xtx_inv)
    else:
        driver_se = np.full(n_cols, np.nan, dtype=float)
        driver_mult = float("nan")

    driver_diag = compute_driver_cluster_diagnostics(
        prepared.data,
        n_observations=n_obs,
        n_predictors=n_cols,
        rank_diagnostics=rank_diag,
        cluster_se=driver_se,
        feature_names=feature_names,
    )

    df_driver = max(0, driver_diag.cluster_count - 1)
    driver_t, driver_p, driver_ci_lo, driver_ci_hi = _compute_inference_columns(
        beta,
        driver_se,
        df=df_driver,
    )

    if run_wild_bootstrap and rank_diag.is_full_rank:
        wcb_summary = run_driver_wild_cluster_bootstrap(
            X,
            y,
            feature_names,
            driver_groups,
            beta_full=beta,
            cr1_se_full=driver_se,
            n_bootstrap=n_bootstrap,
            random_seed=random_seed,
        )
    else:
        wcb_summary = run_driver_wild_cluster_bootstrap(
            X,
            y,
            feature_names,
            driver_groups,
            beta_full=np.full(n_cols, np.nan, dtype=float),
            cr1_se_full=np.full(n_cols, np.nan, dtype=float),
            n_bootstrap=max(1, n_bootstrap),
            random_seed=random_seed,
        )

    wcb_lookup: dict[str, float] = {}
    if not wcb_summary.results.empty:
        wcb_lookup = dict(
            zip(
                wcb_summary.results["term"],
                wcb_summary.results["wcb_t_p_value"],
            )
        )

    df_resid = n_obs - rank_diag.matrix_rank
    classical_se = coef_table["classical_se"].to_numpy(dtype=float)
    classical_t, classical_p, classical_ci_lo, classical_ci_hi = _compute_inference_columns(
        beta,
        classical_se,
        df=df_resid,
    )

    stint_diag = fit.cluster_diagnostics
    stint_warnings = " | ".join(stint_diag.reliability_warnings)
    driver_warnings = " | ".join(driver_diag.reliability_warnings)

    classical_warning = (
        ""
        if rank_diag.is_full_rank
        else "Design matrix is rank-deficient; classical SEs set to NaN."
    )
    if rank_diag.is_full_rank:
        classical_warning = (
            "Assumes i.i.d. homoscedastic errors across laps; ignores within-stint "
            "and within-driver serial correlation."
        )

    rows: list[dict[str, object]] = []
    for idx, term in enumerate(feature_names):
        est = float(beta[idx])
        rows.append(
            {
                "term": term,
                "estimate": est,
                "covariance_type": "classical_ols",
                "grouping_variable": "none",
                "cluster_count": 0,
                "degrees_of_freedom": int(df_resid),
                "finite_sample_correction": float(n_obs / df_resid) if df_resid > 0 else float("nan"),
                "finite_sample_formula": "s^2 = RSS / (n - k); t_df = n - k",
                "std_error": float(classical_se[idx]),
                "t_statistic": float(classical_t[idx]),
                "p_value": float(classical_p[idx]),
                "ci_lower_95": float(classical_ci_lo[idx]),
                "ci_upper_95": float(classical_ci_hi[idx]),
                "wild_cluster_bootstrap_p": float("nan"),
                "inference_reliable": bool(rank_diag.is_full_rank),
                "reliability_warnings": classical_warning,
            }
        )
        rows.append(
            {
                "term": term,
                "estimate": est,
                "covariance_type": "driver_stint_cr1",
                "grouping_variable": "session_key,driver_number,stint_number",
                "cluster_count": int(len(driver_stint_groups)),
                "degrees_of_freedom": int(max(0, stint_diag.cluster_count - 1)),
                "finite_sample_correction": float(stint_diag.small_sample_multiplier),
                "finite_sample_formula": "G/(G-1) * (n-1)/(n-k); t_df = G - 1",
                "std_error": float(coef_table.loc[idx, "cluster_se"]),
                "t_statistic": float(coef_table.loc[idx, "cluster_t"]),
                "p_value": float(coef_table.loc[idx, "cluster_p"]),
                "ci_lower_95": float(coef_table.loc[idx, "cluster_ci_lower"]),
                "ci_upper_95": float(coef_table.loc[idx, "cluster_ci_upper"]),
                "wild_cluster_bootstrap_p": float("nan"),
                "inference_reliable": bool(stint_diag.inference_reliable),
                "reliability_warnings": stint_warnings,
            }
        )
        rows.append(
            {
                "term": term,
                "estimate": est,
                "covariance_type": "driver_cr1",
                "grouping_variable": "driver_number",
                "cluster_count": int(driver_diag.cluster_count),
                "degrees_of_freedom": int(df_driver),
                "finite_sample_correction": float(driver_mult),
                "finite_sample_formula": "G/(G-1) * (n-1)/(n-k); t_df = G - 1",
                "std_error": float(driver_se[idx]),
                "t_statistic": float(driver_t[idx]),
                "p_value": float(driver_p[idx]),
                "ci_lower_95": float(driver_ci_lo[idx]),
                "ci_upper_95": float(driver_ci_hi[idx]),
                "wild_cluster_bootstrap_p": float(wcb_lookup.get(term, float("nan"))),
                "inference_reliable": bool(driver_diag.inference_reliable),
                "reliability_warnings": driver_warnings,
            }
        )

    return ClusterRobustnessResult(
        comparison_table=pd.DataFrame(rows),
        driver_stint_diagnostics=stint_diag,
        driver_diagnostics=driver_diag,
        wild_cluster_bootstrap=wcb_summary,
    )


# ---------------------------------------------------------------------------
# Task 2: Residual Diagnostics & Figures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResidualDiagnosticsResult:
    """Comprehensive residual distributional, subgroup, and trend diagnostics."""

    summary_table: pd.DataFrame
    observation_residuals: pd.DataFrame
    overall_metrics: dict[str, float]


def _assign_race_segments(
    lap_numbers: pd.Series,
    segments: tuple[tuple[str, int, int], ...],
) -> pd.Series:
    """Assign each lap number to its configured race-progress segment."""
    labels = pd.Series("Other", index=lap_numbers.index, dtype="object")
    for label, start_lap, end_lap in segments:
        mask = (lap_numbers >= start_lap) & (lap_numbers <= end_lap)
        labels.loc[mask] = label
    return labels


def _summarize_residual_slice(
    group_type: str,
    group_value: str,
    slice_df: pd.DataFrame,
) -> dict[str, object]:
    """Compute distributional, error, and correlation statistics for a residual subset."""
    res = slice_df["residual"].to_numpy(dtype=float)
    finite_res = res[np.isfinite(res)]
    n_obs = len(finite_res)
    if n_obs == 0:
        return {
            "group_type": group_type,
            "group_value": group_value,
            "n_observations": len(slice_df),
            "mean_residual": float("nan"),
            "std_residual": float("nan"),
            "median_residual": float("nan"),
            "q05_residual": float("nan"),
            "q25_residual": float("nan"),
            "q75_residual": float("nan"),
            "q95_residual": float("nan"),
            "min_residual": float("nan"),
            "max_residual": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "corr_with_tyre_age": float("nan"),
            "corr_with_lap_number": float("nan"),
        }

    return {
        "group_type": group_type,
        "group_value": group_value,
        "n_observations": int(len(slice_df)),
        "mean_residual": float(np.mean(finite_res)),
        "std_residual": float(np.std(finite_res, ddof=1)) if n_obs >= 2 else float("nan"),
        "median_residual": float(np.median(finite_res)),
        "q05_residual": float(np.quantile(finite_res, 0.05)),
        "q25_residual": float(np.quantile(finite_res, 0.25)),
        "q75_residual": float(np.quantile(finite_res, 0.75)),
        "q95_residual": float(np.quantile(finite_res, 0.95)),
        "min_residual": float(np.min(finite_res)),
        "max_residual": float(np.max(finite_res)),
        "rmse": float(np.sqrt(np.mean(finite_res**2))),
        "mae": float(np.mean(np.abs(finite_res))),
        "corr_with_tyre_age": _safe_pearson_corr(
            slice_df["residual"], slice_df["tyre_age_on_lap"]
        ),
        "corr_with_lap_number": _safe_pearson_corr(
            slice_df["residual"], slice_df["lap_number"]
        ),
    }


def compute_residual_diagnostics(
    prepared: PreparedModellingDataset,
    model_d_fit: ModelFitResult,
    *,
    segments: tuple[tuple[str, int, int], ...] = DEFAULT_RACE_SEGMENTS,
) -> ResidualDiagnosticsResult:
    """Compute overall and subgroup residual summaries for Model D without mutating input."""
    obs_df = prepared.data.copy()
    if len(obs_df) != len(model_d_fit.residuals) or len(obs_df) != len(model_d_fit.fitted_values):
        raise ValueError("Prepared dataset length does not match model residuals length.")

    obs_df["fitted_duration"] = model_d_fit.fitted_values.astype(float)
    obs_df["residual"] = model_d_fit.residuals.astype(float)
    obs_df["race_segment"] = _assign_race_segments(obs_df["lap_number"], segments)

    summary_rows: list[dict[str, object]] = [
        _summarize_residual_slice("overall", "all", obs_df)
    ]

    for comp in sorted(obs_df["compound"].unique().tolist()):
        sub = obs_df.loc[obs_df["compound"] == comp]
        summary_rows.append(_summarize_residual_slice("compound", str(comp), sub))

    for drv in sorted(int(d) for d in obs_df["driver_number"].unique().tolist()):
        sub = obs_df.loc[obs_df["driver_number"] == drv]
        summary_rows.append(_summarize_residual_slice("driver", str(drv), sub))

    segment_order = [label for label, _, _ in segments]
    present_segments = [s for s in segment_order if s in set(obs_df["race_segment"])]
    extra_segments = sorted(set(obs_df["race_segment"]) - set(segment_order))
    for seg in [*present_segments, *extra_segments]:
        sub = obs_df.loc[obs_df["race_segment"] == seg]
        summary_rows.append(_summarize_residual_slice("race_segment", str(seg), sub))

    summary_df = pd.DataFrame(summary_rows)

    res_series = obs_df["residual"]
    abs_res_series = res_series.abs()
    sq_res_series = res_series ** 2
    overall_row = summary_rows[0]
    overall_metrics: dict[str, float] = {
        "mean_residual": float(overall_row["mean_residual"]),
        "std_residual": float(overall_row["std_residual"]),
        "median_residual": float(overall_row["median_residual"]),
        "rmse": float(overall_row["rmse"]),
        "mae": float(overall_row["mae"]),
        "corr_with_tyre_age": float(overall_row["corr_with_tyre_age"]),
        "corr_with_lap_number": float(overall_row["corr_with_lap_number"]),
        "corr_abs_res_with_fitted": _safe_pearson_corr(abs_res_series, obs_df["fitted_duration"]),
        "corr_sq_res_with_fitted": _safe_pearson_corr(sq_res_series, obs_df["fitted_duration"]),
        "corr_sq_res_with_tyre_age": _safe_pearson_corr(sq_res_series, obs_df["tyre_age_on_lap"]),
        "corr_sq_res_with_lap_number": _safe_pearson_corr(sq_res_series, obs_df["lap_number"]),
        "skewness": float(stats.skew(res_series.dropna(), bias=False)) if res_series.notna().sum() >= 3 else float("nan"),
        "excess_kurtosis": float(stats.kurtosis(res_series.dropna(), bias=False)) if res_series.notna().sum() >= 4 else float("nan"),
    }

    return ResidualDiagnosticsResult(
        summary_table=summary_df,
        observation_residuals=obs_df,
        overall_metrics=overall_metrics,
    )


def _plot_residual_scatter_by_compound(
    obs_df: pd.DataFrame,
    *,
    x_col: str,
    x_label: str,
    title: str,
    output_path: Path,
    add_mean_curve: bool = True,
) -> Path:
    """Plot Model D residuals vs a predictor coloured by tyre compound with zero line."""
    _ensure_parent_dir(output_path)
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for comp in sorted(obs_df["compound"].unique().tolist()):
        sub = obs_df.loc[obs_df["compound"] == comp]
        color = COMPOUND_COLORS.get(str(comp), "#1f77b4")
        ax.scatter(
            sub[x_col],
            sub["residual"],
            color=color,
            alpha=0.55,
            s=26,
            edgecolors="none",
            label=f"{comp} (n={len(sub)})",
        )

    if add_mean_curve:
        grouped = obs_df.groupby(x_col, sort=True)["residual"].mean()
        if len(grouped) >= 2:
            ax.plot(
                grouped.index.to_numpy(dtype=float),
                grouped.to_numpy(dtype=float),
                color="#111111",
                linewidth=1.8,
                label="Mean residual at x",
            )

    ax.axhline(0.0, color="#555555", linestyle="--", linewidth=1.2, label="Zero residual (0 s)")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Model D residual: observed - fitted (seconds)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_residuals_vs_tyre_age(obs_df: pd.DataFrame, output_path: Path) -> Path:
    """Save Model D residuals plotted against tyre age on lap."""
    return _plot_residual_scatter_by_compound(
        obs_df,
        x_col="tyre_age_on_lap",
        x_label="Tyre age on lap (laps)",
        title="Model D Residuals vs Tyre Age",
        output_path=output_path,
        add_mean_curve=True,
    )


def plot_residuals_vs_race_lap(obs_df: pd.DataFrame, output_path: Path) -> Path:
    """Save Model D residuals plotted against race lap number."""
    return _plot_residual_scatter_by_compound(
        obs_df,
        x_col="lap_number",
        x_label="Race lap number (laps)",
        title="Model D Residuals vs Race Lap Number",
        output_path=output_path,
        add_mean_curve=True,
    )


def plot_residuals_vs_fitted(obs_df: pd.DataFrame, output_path: Path) -> Path:
    """Save Model D residuals plotted against fitted lap duration."""
    _ensure_parent_dir(output_path)
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for comp in sorted(obs_df["compound"].unique().tolist()):
        sub = obs_df.loc[obs_df["compound"] == comp]
        color = COMPOUND_COLORS.get(str(comp), "#1f77b4")
        ax.scatter(
            sub["fitted_duration"],
            sub["residual"],
            color=color,
            alpha=0.55,
            s=26,
            edgecolors="none",
            label=f"{comp} (n={len(sub)})",
        )

    # Binned mean residual envelope across fitted quantiles for visual structure inspection.
    valid = obs_df[["fitted_duration", "residual"]].dropna()
    if len(valid) >= 20:
        bins = pd.qcut(valid["fitted_duration"], q=min(8, max(2, len(valid) // 15)), duplicates="drop")
        binned = valid.groupby(bins, observed=True).agg(
            fitted_mid=("fitted_duration", "mean"),
            res_mean=("residual", "mean"),
        )
        if len(binned) >= 2:
            ax.plot(
                binned["fitted_mid"],
                binned["res_mean"],
                color="#111111",
                marker="o",
                linewidth=1.6,
                markersize=4,
                label="Binned mean residual",
            )

    ax.axhline(0.0, color="#555555", linestyle="--", linewidth=1.2, label="Zero residual (0 s)")
    ax.set_title("Model D Residuals vs Fitted Lap Duration")
    ax.set_xlabel("Fitted lap duration (seconds)")
    ax.set_ylabel("Model D residual: observed - fitted (seconds)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_residual_distribution(obs_df: pd.DataFrame, output_path: Path) -> Path:
    """Save Model D residual histogram (with normal reference) and Q-Q plot."""
    _ensure_parent_dir(output_path)
    res = obs_df["residual"].dropna().to_numpy(dtype=float)

    fig, (ax_hist, ax_qq) = plt.subplots(1, 2, figsize=(12, 5))

    if len(res) >= 2:
        ax_hist.hist(res, bins="auto", density=True, color="#4C78A8", alpha=0.75, edgecolor="#ffffff")
        mu = float(np.mean(res))
        sigma = float(np.std(res, ddof=1))
        if sigma > 0:
            grid = np.linspace(float(np.min(res)), float(np.max(res)), 300)
            ax_hist.plot(
                grid,
                stats.norm.pdf(grid, loc=mu, scale=sigma),
                color="#D62728",
                linewidth=1.8,
                label=f"Normal(mu={mu:.3f}, sd={sigma:.3f})",
            )

        (osm, osr), (slope, intercept, _) = stats.probplot(res, dist="norm")
        ax_qq.scatter(osm, osr, s=18, alpha=0.65, color="#4C78A8")
        qq_line_x = np.array([float(np.min(osm)), float(np.max(osm))])
        ax_qq.plot(
            qq_line_x,
            slope * qq_line_x + intercept,
            color="#D62728",
            linestyle="--",
            linewidth=1.5,
            label="Normal reference line",
        )
        ax_qq.legend(frameon=True)

    ax_hist.axvline(0.0, color="#222222", linestyle="--", linewidth=1.2, label="Zero residual (0 s)")
    ax_hist.set_title("Model D Residual Distribution")
    ax_hist.set_xlabel("Model D residual (seconds)")
    ax_hist.set_ylabel("Density")
    ax_hist.grid(True, linestyle="--", alpha=0.35)
    ax_hist.legend(frameon=True)

    ax_qq.axhline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    ax_qq.set_title("Model D Normal Q-Q Plot")
    ax_qq.set_xlabel("Theoretical normal quantiles")
    ax_qq.set_ylabel("Observed residual (seconds)")
    ax_qq.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_observed_vs_predicted(obs_df: pd.DataFrame, output_path: Path) -> Path:
    """Save observed vs Model D fitted lap durations with a y = x identity line."""
    _ensure_parent_dir(output_path)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    for comp in sorted(obs_df["compound"].unique().tolist()):
        sub = obs_df.loc[obs_df["compound"] == comp]
        color = COMPOUND_COLORS.get(str(comp), "#1f77b4")
        ax.scatter(
            sub["fitted_duration"],
            sub["lap_duration"],
            color=color,
            alpha=0.55,
            s=26,
            edgecolors="none",
            label=f"{comp} (n={len(sub)})",
        )

    valid = obs_df[["fitted_duration", "lap_duration"]].dropna()
    if not valid.empty:
        lo = float(min(valid["fitted_duration"].min(), valid["lap_duration"].min()))
        hi = float(max(valid["fitted_duration"].max(), valid["lap_duration"].max()))
        pad = 0.03 * max(1.0, hi - lo)
        ax.plot(
            [lo - pad, hi + pad],
            [lo - pad, hi + pad],
            color="#111111",
            linestyle="--",
            linewidth=1.4,
            label="Identity line (observed = fitted)",
        )
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)

    ax.set_title("Model D Observed vs Predicted Lap Duration")
    ax.set_xlabel("Predicted / fitted lap duration (seconds)")
    ax.set_ylabel("Observed lap duration (seconds)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Task 3: Model D Ablation Analysis (Model C, D1, D2, D3 == Model D)
# ---------------------------------------------------------------------------

ABLATION_VARIANTS: tuple[str, ...] = ("Model C", "D1", "D2", "D3")

ABLATION_DESCRIPTIONS: dict[str, str] = {
    "Model C": "lap_duration ~ tyre_age_on_lap + lap_number + is_lap_one",
    "D1": "Model C + driver_fe",
    "D2": "Model C + driver_fe + compound",
    "D3": "Model C + driver_fe + compound + compound x tyre_age_on_lap (equivalent to Model D)",
}


@dataclass(frozen=True)
class AblationModelFit:
    """Single fitted variant from the Model D ablation hierarchy."""

    variant: str
    formula: str
    coefficients: pd.DataFrame
    metrics: RegressionMetrics
    rank_diagnostics: MatrixRankDiagnostics
    fitted_values: np.ndarray
    residuals: np.ndarray


@dataclass(frozen=True)
class AblationComparisonResult:
    """Complete ablation table and equivalence check against Model D."""

    comparison_table: pd.DataFrame
    variants: dict[str, AblationModelFit]
    d3_matches_model_d: bool
    max_abs_coef_diff_d3_vs_d: float
    max_abs_fitted_diff_d3_vs_d: float


def build_ablation_design_matrix(
    prepared: PreparedModellingDataset,
    variant: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build design matrix for Model C or nested Model D ablation variants D1, D2, D3."""
    if variant == "Model C":
        return build_model_design_matrix(prepared, "Model C")
    if variant == "D3":
        return build_model_design_matrix(prepared, "Model D")
    if variant not in ("D1", "D2"):
        raise ValueError(f"Unsupported ablation variant: {variant!r}")

    df = prepared.data
    ref_compound = prepared.report.reference_compound
    ref_driver = prepared.report.reference_driver

    columns: dict[str, np.ndarray] = {
        "intercept": np.ones(len(df), dtype=float),
        "tyre_age_on_lap": df["tyre_age_on_lap"].to_numpy(dtype=float),
        "lap_number": df["lap_number"].to_numpy(dtype=float),
        "is_lap_one": df["is_lap_one"].to_numpy(dtype=float),
    }

    drivers = sorted(int(d) for d in df["driver_number"].unique().tolist())
    for drv in drivers:
        if drv != ref_driver:
            columns[f"driver_{drv}"] = (df["driver_number"] == drv).to_numpy(dtype=float)

    if variant == "D2":
        non_ref_compounds = [c for c in prepared.report.compounds if c != ref_compound]
        for comp in non_ref_compounds:
            columns[f"compound_{comp}"] = (df["compound"] == comp).to_numpy(dtype=float)

    feature_names = list(columns.keys())
    X = np.column_stack([columns[name] for name in feature_names])
    y = df["lap_duration"].to_numpy(dtype=float)
    return X, y, feature_names


def _fit_ablation_variant(
    prepared: PreparedModellingDataset,
    variant: str,
) -> AblationModelFit:
    """Fit one nested ablation variant using the exact same OLS & rank rules."""
    X, y, feature_names = build_ablation_design_matrix(prepared, variant)
    rank_diag = check_matrix_rank(X, feature_names)
    n_obs, n_cols = X.shape

    if not rank_diag.is_full_rank:
        nan_vec = np.full(n_cols, np.nan, dtype=float)
        nan_obs = np.full(n_obs, np.nan, dtype=float)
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
        coef_df = pd.DataFrame({"term": feature_names, "estimate": nan_vec})
        return AblationModelFit(
            variant=variant,
            formula=ABLATION_DESCRIPTIONS[variant],
            coefficients=coef_df,
            metrics=metrics,
            rank_diagnostics=rank_diag,
            fitted_values=nan_obs,
            residuals=nan_obs,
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
    coef_df = pd.DataFrame({"term": feature_names, "estimate": beta})
    return AblationModelFit(
        variant=variant,
        formula=ABLATION_DESCRIPTIONS[variant],
        coefficients=coef_df,
        metrics=metrics,
        rank_diagnostics=rank_diag,
        fitted_values=y_hat,
        residuals=residuals,
    )


def run_model_d_ablation(
    prepared: PreparedModellingDataset,
    model_d_fit: ModelFitResult | None = None,
) -> AblationComparisonResult:
    """Fit nested variants Model C, D1, D2, and D3 on identical observations and compare."""
    ref_compound = prepared.report.reference_compound
    compounds = list(prepared.report.compounds)
    non_ref_compounds = [c for c in compounds if c != ref_compound]

    fits: dict[str, AblationModelFit] = {
        variant: _fit_ablation_variant(prepared, variant)
        for variant in ABLATION_VARIANTS
    }

    d_fit = (
        model_d_fit
        if model_d_fit is not None
        else fit_ols_with_cluster_se(prepared, "Model D")
    )
    d3_fit = fits["D3"]

    if d_fit.rank_diagnostics.is_full_rank and d3_fit.rank_diagnostics.is_full_rank:
        max_coef_diff = float(
            np.max(
                np.abs(
                    d3_fit.coefficients["estimate"].to_numpy(dtype=float)
                    - d_fit.coefficients["estimate"].to_numpy(dtype=float)
                )
            )
        )
        max_fitted_diff = float(np.max(np.abs(d3_fit.fitted_values - d_fit.fitted_values)))
        d3_matches = (
            list(d3_fit.coefficients["term"]) == list(d_fit.coefficients["term"])
            and max_coef_diff <= 1e-10
            and max_fitted_diff <= 1e-10
        )
    else:
        max_coef_diff = float("nan")
        max_fitted_diff = float("nan")
        d3_matches = (
            not d_fit.rank_diagnostics.is_full_rank
            and not d3_fit.rank_diagnostics.is_full_rank
            and d_fit.rank_diagnostics.matrix_rank == d3_fit.rank_diagnostics.matrix_rank
        )

    rows: list[dict[str, object]] = []
    prev_metrics: RegressionMetrics | None = None

    for variant in ABLATION_VARIANTS:
        vfit = fits[variant]
        m = vfit.metrics
        r = vfit.rank_diagnostics
        coef_map = dict(
            zip(
                vfit.coefficients["term"].tolist(),
                vfit.coefficients["estimate"].to_numpy(dtype=float).tolist(),
            )
        )
        tyre_age_coef = float(coef_map.get("tyre_age_on_lap", float("nan")))

        row: dict[str, object] = {
            "variant": variant,
            "formula": vfit.formula,
            "n_observations": m.n_observations,
            "n_predictors": m.n_predictors,
            "matrix_rank": m.matrix_rank,
            "is_full_rank": r.is_full_rank,
            "condition_number": r.condition_number,
            "r_squared": m.r_squared,
            "adj_r_squared": m.adj_r_squared,
            "rmse": m.rmse,
            "mae": m.mae,
            "aic": m.aic,
            "bic": m.bic,
            "delta_r_squared_vs_prev": (
                float(m.r_squared - prev_metrics.r_squared)
                if prev_metrics is not None
                else float("nan")
            ),
            "delta_adj_r_squared_vs_prev": (
                float(m.adj_r_squared - prev_metrics.adj_r_squared)
                if prev_metrics is not None
                else float("nan")
            ),
            "delta_aic_vs_prev": (
                float(m.aic - prev_metrics.aic)
                if prev_metrics is not None
                else float("nan")
            ),
            "delta_bic_vs_prev": (
                float(m.bic - prev_metrics.bic)
                if prev_metrics is not None
                else float("nan")
            ),
            "tyre_age_on_lap_coef": tyre_age_coef,
            "lap_number_coef": float(coef_map.get("lap_number", float("nan"))),
            "is_lap_one_coef": float(coef_map.get("is_lap_one", float("nan"))),
            "reference_compound": ref_compound,
            "d3_matches_model_d": bool(d3_matches) if variant == "D3" else False,
        }

        for comp in non_ref_compounds:
            row[f"compound_{comp}_coef"] = float(
                coef_map.get(f"compound_{comp}", float("nan"))
            )
            row[f"compound_{comp}_x_tyre_age_coef"] = float(
                coef_map.get(f"compound_{comp}_x_tyre_age", float("nan"))
            )

        for comp in compounds:
            if comp == ref_compound:
                row[f"implied_tyre_age_slope_{comp}"] = tyre_age_coef
            elif variant == "D3":
                inter = float(coef_map.get(f"compound_{comp}_x_tyre_age", float("nan")))
                row[f"implied_tyre_age_slope_{comp}"] = tyre_age_coef + inter
            else:
                row[f"implied_tyre_age_slope_{comp}"] = tyre_age_coef

        rows.append(row)
        prev_metrics = m

    return AblationComparisonResult(
        comparison_table=pd.DataFrame(rows),
        variants=fits,
        d3_matches_model_d=bool(d3_matches),
        max_abs_coef_diff_d3_vs_d=max_coef_diff,
        max_abs_fitted_diff_d3_vs_d=max_fitted_diff,
    )


# ---------------------------------------------------------------------------
# Task 4: Influence Diagnostics
# ---------------------------------------------------------------------------

INFLUENTIAL_EXPORT_COLUMNS: tuple[str, ...] = (
    "session_key",
    "driver_number",
    "stint_number",
    "lap_number",
    "compound",
    "tyre_age_on_lap",
    "lap_duration",
    "fitted_duration",
    "residual",
    "leverage",
    "studentised_residual",
    "cooks_distance",
    "internally_studentised_residual",
    "flag_cooks",
    "flag_leverage",
    "flag_studentised",
    "flag_reasons",
)


@dataclass(frozen=True)
class InfluenceDiagnosticsResult:
    """Leverage, externally studentised residuals, Cook's distance, and flagged rows."""

    all_observations: pd.DataFrame
    influential_observations: pd.DataFrame
    studentised_residual_type: str
    leverage_threshold: float
    studentised_threshold: float
    cooks_threshold: float
    available: bool


def compute_influence_diagnostics(
    prepared: PreparedModellingDataset,
    model_d_fit: ModelFitResult,
    *,
    studentised_threshold: float = 3.0,
) -> InfluenceDiagnosticsResult:
    """Calculate leverage, externally studentised residuals, and Cook's distance for Model D.

    Screening thresholds:
      - Leverage: ``h_i > 2 * k / n`` (Belsley, Kuh, and Welsch)
      - Externally studentised residual: ``|t_i| > studentised_threshold`` (default 3.0)
      - Cook's distance: ``D_i > 4 / n``

    Returns flagged potentially influential observations sorted by Cook's distance
    descending, without modifying or removing rows from the primary dataset.
    """
    if model_d_fit.model_name != "Model D":
        raise ValueError(f"Expected Model D fit result, got {model_d_fit.model_name!r}.")

    X, _, _ = build_model_design_matrix(prepared, "Model D")
    n_obs, n_cols = X.shape
    k = model_d_fit.rank_diagnostics.matrix_rank

    leverage_thresh = float(2.0 * k / n_obs) if n_obs > 0 else float("nan")
    cooks_thresh = float(4.0 / n_obs) if n_obs > 0 else float("nan")

    validate_session_key_column(
        prepared.data, require_non_null=True, context="Prepared modelling DataFrame"
    )
    obs_df = pd.DataFrame(
        {
            "session_key": prepared.data["session_key"].to_numpy(),
            "driver_number": prepared.data["driver_number"].to_numpy(),
            "stint_number": prepared.data["stint_number"].to_numpy(),
            "lap_number": prepared.data["lap_number"].to_numpy(),
            "compound": prepared.data["compound"].to_numpy(),
            "tyre_age_on_lap": prepared.data["tyre_age_on_lap"].to_numpy(dtype=float),
            "lap_duration": prepared.data["lap_duration"].to_numpy(dtype=float),
            "fitted_duration": model_d_fit.fitted_values.astype(float),
            "residual": model_d_fit.residuals.astype(float),
        }
    )

    if not model_d_fit.rank_diagnostics.is_full_rank or n_obs <= k:
        nan_col = np.full(n_obs, np.nan, dtype=float)
        false_col = np.zeros(n_obs, dtype=bool)
        obs_df["leverage"] = nan_col
        obs_df["studentised_residual"] = nan_col
        obs_df["cooks_distance"] = nan_col
        obs_df["internally_studentised_residual"] = nan_col
        obs_df["flag_cooks"] = false_col
        obs_df["flag_leverage"] = false_col
        obs_df["flag_studentised"] = false_col
        obs_df["flag_reasons"] = ""
        return InfluenceDiagnosticsResult(
            all_observations=obs_df[list(INFLUENTIAL_EXPORT_COLUMNS)],
            influential_observations=obs_df.iloc[0:0][list(INFLUENTIAL_EXPORT_COLUMNS)].copy(),
            studentised_residual_type="externally_studentised",
            leverage_threshold=leverage_thresh,
            studentised_threshold=studentised_threshold,
            cooks_threshold=cooks_thresh,
            available=False,
        )

    # Thin QR decomposition gives H = Q Q^T and hat diagonal h_i = sum_j Q_{ij}^2.
    q_mat, _ = np.linalg.qr(X, mode="reduced")
    leverage = np.minimum(np.sum(q_mat**2, axis=1), 1.0)

    residuals = obs_df["residual"].to_numpy(dtype=float)
    df_resid = n_obs - k
    sigma_hat = float(np.sqrt(np.sum(residuals**2) / df_resid))

    one_minus_h = 1.0 - leverage
    valid_lev = one_minus_h > 1e-12

    r_internal = np.full(n_obs, np.nan, dtype=float)
    if sigma_hat > 0.0:
        r_internal[valid_lev] = residuals[valid_lev] / (
            sigma_hat * np.sqrt(one_minus_h[valid_lev])
        )

    t_external = np.full(n_obs, np.nan, dtype=float)
    if df_resid > 1 and sigma_hat > 0.0:
        denom_inside = df_resid - r_internal**2
        valid_ext = valid_lev & np.isfinite(r_internal) & (denom_inside > 1e-12)
        t_external[valid_ext] = r_internal[valid_ext] * np.sqrt(
            (df_resid - 1.0) / denom_inside[valid_ext]
        )

    cooks_d = np.full(n_obs, np.nan, dtype=float)
    if sigma_hat > 0.0 and k > 0:
        cooks_d[valid_lev] = (
            (r_internal[valid_lev] ** 2 / float(k))
            * (leverage[valid_lev] / one_minus_h[valid_lev])
        )

    flag_cooks = np.isfinite(cooks_d) & (cooks_d > cooks_thresh)
    flag_leverage = np.isfinite(leverage) & (leverage > leverage_thresh)
    flag_studentised = np.isfinite(t_external) & (np.abs(t_external) > studentised_threshold)

    reasons: list[str] = []
    for fc, fl, fs in zip(flag_cooks, flag_leverage, flag_studentised):
        parts: list[str] = []
        if fc:
            parts.append("cooks_d")
        if fl:
            parts.append("leverage")
        if fs:
            parts.append("studentised_residual")
        reasons.append(",".join(parts))

    obs_df["leverage"] = leverage
    obs_df["studentised_residual"] = t_external
    obs_df["cooks_distance"] = cooks_d
    obs_df["internally_studentised_residual"] = r_internal
    obs_df["flag_cooks"] = flag_cooks
    obs_df["flag_leverage"] = flag_leverage
    obs_df["flag_studentised"] = flag_studentised
    obs_df["flag_reasons"] = reasons

    any_flag = flag_cooks | flag_leverage | flag_studentised
    influential_df = (
        obs_df.loc[any_flag, list(INFLUENTIAL_EXPORT_COLUMNS)]
        .sort_values(
            by=["cooks_distance", "leverage", "session_key", "driver_number", "lap_number"],
            ascending=[False, False, True, True, True],
            na_position="last",
        )
        .reset_index(drop=True)
    )

    return InfluenceDiagnosticsResult(
        all_observations=obs_df[list(INFLUENTIAL_EXPORT_COLUMNS)],
        influential_observations=influential_df,
        studentised_residual_type="externally_studentised",
        leverage_threshold=leverage_thresh,
        studentised_threshold=studentised_threshold,
        cooks_threshold=cooks_thresh,
        available=True,
    )


def plot_influence_diagnostics(
    influence_result: InfluenceDiagnosticsResult,
    output_path: Path,
    *,
    top_annotate: int = 8,
) -> Path:
    """Plot Leverage vs Externally Studentised Residuals and Cook's Distance."""
    _ensure_parent_dir(output_path)
    df = influence_result.all_observations
    fig, (ax_lev, ax_cook) = plt.subplots(1, 2, figsize=(13, 5.5))

    if df.empty or not influence_result.available:
        ax_lev.set_title("Leverage vs Externally Studentised Residuals (Unavailable)")
        ax_cook.set_title("Cook's Distance (Unavailable)")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    cooks_thresh = influence_result.cooks_threshold
    lev_thresh = influence_result.leverage_threshold
    stud_thresh = influence_result.studentised_threshold

    non_infl = df.loc[~df["flag_cooks"]]
    infl_cooks = df.loc[df["flag_cooks"]]

    ax_lev.scatter(
        non_infl["leverage"],
        non_infl["studentised_residual"],
        color="#4C78A8",
        alpha=0.55,
        s=24,
        label="Below Cook's 4/n threshold",
    )
    if not infl_cooks.empty:
        ax_lev.scatter(
            infl_cooks["leverage"],
            infl_cooks["studentised_residual"],
            color="#D62728",
            alpha=0.85,
            s=38,
            label=f"Cook's D > {cooks_thresh:.4f} (n={len(infl_cooks)})",
        )

    ax_lev.axvline(
        lev_thresh,
        color="#555555",
        linestyle="--",
        linewidth=1.1,
        label=f"2k/n = {lev_thresh:.4f}",
    )
    ax_lev.axhline(0.0, color="#777777", linestyle=":", linewidth=1.0)
    ax_lev.axhline(stud_thresh, color="#888888", linestyle="--", linewidth=1.0, label=f"|t| = {stud_thresh:.1f}")
    ax_lev.axhline(-stud_thresh, color="#888888", linestyle="--", linewidth=1.0)
    ax_lev.set_title("Model D Leverage vs Externally Studentised Residuals")
    ax_lev.set_xlabel("Leverage (hat value h_i)")
    ax_lev.set_ylabel("Externally studentised residual (t_i)")
    ax_lev.grid(True, linestyle="--", alpha=0.35)
    ax_lev.legend(frameon=True, fontsize=8)

    obs_idx = np.arange(len(df))
    cooks_vals = df["cooks_distance"].to_numpy(dtype=float)
    ax_cook.vlines(obs_idx, 0.0, np.nan_to_num(cooks_vals, nan=0.0), color="#4C78A8", alpha=0.6, linewidth=0.9)
    if not infl_cooks.empty:
        flagged_idx = df.index[df["flag_cooks"]].to_numpy()
        ax_cook.scatter(
            flagged_idx,
            infl_cooks["cooks_distance"],
            color="#D62728",
            s=28,
            zorder=4,
            label="Exceeds 4/n",
        )
    ax_cook.axhline(
        cooks_thresh,
        color="#D62728",
        linestyle="--",
        linewidth=1.2,
        label=f"Screening threshold 4/n = {cooks_thresh:.4f}",
    )

    top_rows = (
        df.dropna(subset=["cooks_distance"])
        .sort_values(by="cooks_distance", ascending=False)
        .head(top_annotate)
    )
    for row_idx, row in top_rows.iterrows():
        label = f"D{int(row['driver_number'])} L{int(row['lap_number'])}"
        if np.isfinite(row["leverage"]) and np.isfinite(row["studentised_residual"]):
            ax_lev.annotate(
                label,
                (float(row["leverage"]), float(row["studentised_residual"])),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7.5,
            )
        ax_cook.annotate(
            label,
            (float(row_idx), float(row["cooks_distance"])),
            textcoords="offset points",
            xytext=(3, 3),
            fontsize=7.5,
        )

    ax_cook.set_title("Model D Cook's Distance Across Observations")
    ax_cook.set_xlabel("Ordered observation index")
    ax_cook.set_ylabel("Cook's distance (D_i)")
    ax_cook.grid(True, linestyle="--", alpha=0.35)
    ax_cook.legend(frameon=True, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# Task 5: Lap 1 Influence Investigation & Exclusion Sensitivity Analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LapOneInvestigationResult:
    """Lap 1 influence extract, per-driver residual summary, and thresholds."""

    lap_one_observations: pd.DataFrame
    driver_summary: pd.DataFrame
    most_influential: pd.DataFrame
    cooks_threshold: float
    leverage_threshold: float
    studentised_threshold: float
    interpretation_note: str


@dataclass(frozen=True)
class LapOneSensitivityResult:
    """Comparison between Original Model D and Lap 1-excluded sensitivity Model D."""

    original_fit: ModelFitResult
    no_lap1_prepared: PreparedModellingDataset
    no_lap1_fit: ModelFitResult
    unmodified_no_lap1_rank: MatrixRankDiagnostics
    comparison_table: pd.DataFrame
    sensitivity_note: str


def investigate_lap_one_influence(
    prepared: PreparedModellingDataset,
    model_d_fit: ModelFitResult | None = None,
    *,
    influence_result: InfluenceDiagnosticsResult | None = None,
) -> LapOneInvestigationResult:
    """Extract all Lap 1 observations with influence metrics and driver-level summaries.

    Does not mutate ``prepared`` or drop any observations from the primary model.
    Driver-level Lap 1 residual differences are descriptive only and reflect
    standing-start grid position, Turn 1 traffic, and starting tyre-age mix
    rather than causal driver pace.
    """
    fit = (
        model_d_fit
        if model_d_fit is not None
        else fit_ols_with_cluster_se(prepared, "Model D")
    )
    infl = (
        influence_result
        if influence_result is not None
        else compute_influence_diagnostics(prepared, fit)
    )

    all_obs = infl.all_observations
    lap1_obs = (
        all_obs.loc[all_obs["lap_number"] == 1]
        .sort_values(
            by=["cooks_distance", "leverage", "session_key", "driver_number"],
            ascending=[False, False, True, True],
            na_position="last",
        )
        .reset_index(drop=True)
    )

    if lap1_obs.empty:
        raise ValueError("No Lap 1 (lap_number == 1) observations found in prepared dataset.")

    driver_rows: list[dict[str, object]] = []
    for drv, grp in lap1_obs.groupby("driver_number", sort=True):
        res = grp["residual"].to_numpy(dtype=float)
        finite_res = res[np.isfinite(res)]
        compounds = ",".join(sorted({str(c) for c in grp["compound"]}))
        driver_rows.append(
            {
                "driver_number": int(drv),
                "observation_count": int(len(grp)),
                "compound": compounds,
                "tyre_age_on_lap": float(grp["tyre_age_on_lap"].mean()),
                "mean_residual": float(np.mean(finite_res)) if len(finite_res) > 0 else float("nan"),
                "median_residual": float(np.median(finite_res)) if len(finite_res) > 0 else float("nan"),
                "max_abs_residual": float(np.max(np.abs(finite_res))) if len(finite_res) > 0 else float("nan"),
                "max_cooks_distance": float(grp["cooks_distance"].max()),
                "max_leverage": float(grp["leverage"].max()),
                "studentised_residual": float(grp["studentised_residual"].iloc[0])
                if len(grp) == 1
                else float(grp.loc[grp["residual"].abs().idxmax(), "studentised_residual"]),
            }
        )

    driver_summary = (
        pd.DataFrame(driver_rows)
        .sort_values(by=["max_abs_residual", "driver_number"], ascending=[False, True])
        .reset_index(drop=True)
    )

    any_flag = (
        lap1_obs["flag_cooks"]
        | lap1_obs["flag_leverage"]
        | lap1_obs["flag_studentised"]
    )
    most_influential = lap1_obs.loc[any_flag].reset_index(drop=True)

    interpretation_note = (
        "Lap 1 residuals are descriptive only and must not be interpreted as causal driver "
        "effects: a single is_lap_one indicator absorbs standing-start acceleration, starting "
        "grid position, Turn 1 traffic/incidents, and differing qualifying tyre-age mixtures."
    )

    return LapOneInvestigationResult(
        lap_one_observations=lap1_obs,
        driver_summary=driver_summary,
        most_influential=most_influential,
        cooks_threshold=infl.cooks_threshold,
        leverage_threshold=infl.leverage_threshold,
        studentised_threshold=infl.studentised_threshold,
        interpretation_note=interpretation_note,
    )


def _fit_model_d_omitting_lap_one_indicator(
    prepared_no_lap1: PreparedModellingDataset,
) -> ModelFitResult:
    """Fit Model D sensitivity specification (omitting constant zero is_lap_one)."""
    X_full, y, names_full = build_model_design_matrix(prepared_no_lap1, "Model D")
    keep_idx = [i for i, name in enumerate(names_full) if name != "is_lap_one"]
    feature_names = [names_full[i] for i in keep_idx]
    X = X_full[:, keep_idx]

    rank_diag = check_matrix_rank(X, feature_names)
    n_obs, n_cols = X.shape
    validate_session_key_column(
        prepared_no_lap1.data, require_non_null=True, context="Prepared modelling DataFrame"
    )
    cluster_groups = prepared_no_lap1.data.groupby(
        list(STINT_CLUSTER_KEY_COLUMNS), sort=False
    ).indices
    n_clusters = len(cluster_groups)

    formula_desc = (
        "lap_duration ~ tyre_age_on_lap * compound + lap_number + driver_fe "
        "(sensitivity: Lap 1 excluded; is_lap_one omitted)"
    )

    if not rank_diag.is_full_rank:
        nan_vec = np.full(n_cols, np.nan, dtype=float)
        nan_obs = np.full(n_obs, np.nan, dtype=float)
        cluster_diag = compute_cluster_diagnostics(
            prepared_no_lap1.data,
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
                "model": "Model D",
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
            model_name="Model D",
            formula_description=formula_desc,
            reference_compound=prepared_no_lap1.report.reference_compound,
            reference_driver=prepared_no_lap1.report.reference_driver,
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

    cluster_se, _ = _compute_cr1_se(X, residuals, cluster_groups, xtx_inv)
    cluster_diag = compute_cluster_diagnostics(
        prepared_no_lap1.data,
        n_observations=n_obs,
        n_predictors=n_cols,
        rank_diagnostics=rank_diag,
        cluster_se=cluster_se,
        feature_names=feature_names,
    )

    _, classical_p, _, _ = _compute_inference_columns(beta, classical_se, df=df_resid)
    cluster_t, cluster_p, ci_lower, ci_upper = _compute_inference_columns(
        beta, cluster_se, df=max(0, n_clusters - 1)
    )

    coef_df = pd.DataFrame(
        {
            "model": "Model D",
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
        model_name="Model D",
        formula_description=formula_desc,
        reference_compound=prepared_no_lap1.report.reference_compound,
        reference_driver=prepared_no_lap1.report.reference_driver,
        coefficients=coef_df,
        metrics=metrics,
        rank_diagnostics=rank_diag,
        cluster_diagnostics=cluster_diag,
        residuals=residuals,
        fitted_values=y_hat,
    )


def _compute_implied_compound_slope_stats(
    prepared: PreparedModellingDataset,
    fit: ModelFitResult,
    *,
    omit_is_lap_one: bool,
) -> dict[str, tuple[float, float, float, float, float]]:
    """Return implied tyre-age slope (est, cr1_se, ci_lo, ci_hi, p_val) per compound."""
    ref_compound = prepared.report.reference_compound
    compounds = list(prepared.report.compounds)
    coef_df = fit.coefficients.set_index("term")

    if not fit.rank_diagnostics.is_full_rank:
        return {
            comp: (float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))
            for comp in compounds
        }

    X_raw, _, names_raw = build_model_design_matrix(prepared, "Model D")
    if omit_is_lap_one:
        keep_idx = [i for i, name in enumerate(names_raw) if name != "is_lap_one"]
        X = X_raw[:, keep_idx]
        feature_names = [names_raw[i] for i in keep_idx]
    else:
        X = X_raw
        feature_names = names_raw

    validate_session_key_column(
        prepared.data, require_non_null=True, context="Prepared modelling DataFrame"
    )
    cluster_groups = prepared.data.groupby(
        list(STINT_CLUSTER_KEY_COLUMNS), sort=False
    ).indices
    n_obs, n_cols = X.shape
    n_clusters = len(cluster_groups)
    xtx_inv = np.linalg.inv(X.T @ X)

    if n_clusters >= 2 and n_obs > n_cols:
        meat = np.zeros((n_cols, n_cols), dtype=float)
        for row_idx in cluster_groups.values():
            score = X[row_idx].T @ fit.residuals[row_idx]
            meat += np.outer(score, score)
        cr1_mult = (n_clusters / (n_clusters - 1)) * ((n_obs - 1) / (n_obs - n_cols))
        cluster_cov = cr1_mult * (xtx_inv @ meat @ xtx_inv)
    else:
        cluster_cov = np.full((n_cols, n_cols), np.nan, dtype=float)

    age_idx = feature_names.index("tyre_age_on_lap")
    beta_age = float(coef_df.loc["tyre_age_on_lap", "estimate"])
    df_cluster = max(0, n_clusters - 1)
    t_crit = float(stats.t.ppf(0.975, df=df_cluster)) if df_cluster > 0 else float("nan")

    result: dict[str, tuple[float, float, float, float, float]] = {}
    for comp in compounds:
        c_vec = np.zeros(n_cols, dtype=float)
        c_vec[age_idx] = 1.0
        est = beta_age
        if comp != ref_compound:
            inter_term = f"compound_{comp}_x_tyre_age"
            if inter_term in feature_names:
                c_vec[feature_names.index(inter_term)] = 1.0
                est += float(coef_df.loc[inter_term, "estimate"])

        var = float(c_vec @ cluster_cov @ c_vec) if np.all(np.isfinite(cluster_cov)) else float("nan")
        se = float(np.sqrt(max(var, 0.0))) if np.isfinite(var) else float("nan")
        if df_cluster > 0 and np.isfinite(se) and se > 0:
            t_val = abs(est / se)
            p_val = float(2.0 * stats.t.sf(t_val, df=df_cluster))
            ci_lo = float(est - t_crit * se)
            ci_hi = float(est + t_crit * se)
        else:
            p_val = float("nan")
            ci_lo = float("nan")
            ci_hi = float("nan")
        result[comp] = (est, se, ci_lo, ci_hi, p_val)

    return result


def run_lap_one_sensitivity_analysis(
    prepared: PreparedModellingDataset,
    original_model_d_fit: ModelFitResult | None = None,
) -> LapOneSensitivityResult:
    """Fit Model D after excluding Lap 1 and compare with Original Model D.

    Does not mutate ``prepared`` or overwrite original Model D results.
    Excluding Lap 1 is strictly a sensitivity analysis to quantify coefficient and
    standard-error stability, not a claim that Lap 1 observations are invalid.
    """
    orig_fit = (
        original_model_d_fit
        if original_model_d_fit is not None
        else fit_ols_with_cluster_se(prepared, "Model D")
    )
    if orig_fit.model_name != "Model D":
        raise ValueError(f"Expected Model D fit result, got {orig_fit.model_name!r}.")

    no_lap1_source = prepared.data.loc[prepared.data["lap_number"] != 1].copy()
    if no_lap1_source.empty:
        raise ValueError("Excluding Lap 1 leaves zero observations.")

    present_drivers = set(int(d) for d in no_lap1_source["driver_number"].unique().tolist())
    ref_driver = (
        prepared.report.reference_driver
        if prepared.report.reference_driver in present_drivers
        else sorted(present_drivers)[0]
    )
    present_compounds = {str(c).strip().upper() for c in no_lap1_source["compound"].unique().tolist()}
    ref_compound = (
        prepared.report.reference_compound
        if prepared.report.reference_compound in present_compounds
        else None
    )

    no_lap1_prepared = prepare_pooled_modelling_dataset(
        no_lap1_source,
        reference_compound=ref_compound,
        reference_driver=ref_driver,
        exclude_pit_laps=False,
    )

    # Check rank of unmodified Model D (retaining is_lap_one) to document expected zero-variance rank deficiency.
    X_unmod, _, names_unmod = build_model_design_matrix(no_lap1_prepared, "Model D")
    unmod_rank = check_matrix_rank(X_unmod, names_unmod)

    no_lap1_fit = _fit_model_d_omitting_lap_one_indicator(no_lap1_prepared)

    orig_coefs = orig_fit.coefficients.set_index("term")
    sens_coefs = no_lap1_fit.coefficients.set_index("term")

    all_terms = list(orig_fit.coefficients["term"])
    for term in no_lap1_fit.coefficients["term"]:
        if term not in all_terms:
            all_terms.append(term)

    rows: list[dict[str, object]] = []
    metric_pairs = [
        ("n_observations", float(orig_fit.metrics.n_observations), float(no_lap1_fit.metrics.n_observations)),
        ("driver_stint_clusters", float(orig_fit.cluster_diagnostics.cluster_count), float(no_lap1_fit.cluster_diagnostics.cluster_count)),
        ("n_predictors", float(orig_fit.metrics.n_predictors), float(no_lap1_fit.metrics.n_predictors)),
        ("matrix_rank", float(orig_fit.metrics.matrix_rank), float(no_lap1_fit.metrics.matrix_rank)),
        ("is_full_rank", float(orig_fit.rank_diagnostics.is_full_rank), float(no_lap1_fit.rank_diagnostics.is_full_rank)),
        ("condition_number", float(orig_fit.rank_diagnostics.condition_number), float(no_lap1_fit.rank_diagnostics.condition_number)),
        ("inference_reliable", float(orig_fit.cluster_diagnostics.inference_reliable), float(no_lap1_fit.cluster_diagnostics.inference_reliable)),
        ("r_squared", float(orig_fit.metrics.r_squared), float(no_lap1_fit.metrics.r_squared)),
        ("adj_r_squared", float(orig_fit.metrics.adj_r_squared), float(no_lap1_fit.metrics.adj_r_squared)),
        ("rmse", float(orig_fit.metrics.rmse), float(no_lap1_fit.metrics.rmse)),
        ("mae", float(orig_fit.metrics.mae), float(no_lap1_fit.metrics.mae)),
        ("aic", float(orig_fit.metrics.aic), float(no_lap1_fit.metrics.aic)),
        ("bic", float(orig_fit.metrics.bic), float(no_lap1_fit.metrics.bic)),
    ]
    for metric_name, orig_v, no_l1_v in metric_pairs:
        rows.append(
            {
                "section": "model_metric",
                "name": metric_name,
                "original_value": orig_v,
                "original_cluster_se": float("nan"),
                "original_ci_lower": float("nan"),
                "original_ci_upper": float("nan"),
                "original_cluster_p": float("nan"),
                "no_lap1_value": no_l1_v,
                "no_lap1_cluster_se": float("nan"),
                "no_lap1_ci_lower": float("nan"),
                "no_lap1_ci_upper": float("nan"),
                "no_lap1_cluster_p": float("nan"),
                "delta_value": float(no_l1_v - orig_v) if np.isfinite(orig_v) and np.isfinite(no_l1_v) else float("nan"),
                "pct_change": float("nan"),
            }
        )

    for term in all_terms:
        has_orig = term in orig_coefs.index
        has_sens = term in sens_coefs.index
        o_est = float(orig_coefs.loc[term, "estimate"]) if has_orig else float("nan")
        o_se = float(orig_coefs.loc[term, "cluster_se"]) if has_orig else float("nan")
        o_lo = float(orig_coefs.loc[term, "cluster_ci_lower"]) if has_orig else float("nan")
        o_hi = float(orig_coefs.loc[term, "cluster_ci_upper"]) if has_orig else float("nan")
        o_p = float(orig_coefs.loc[term, "cluster_p"]) if has_orig else float("nan")

        s_est = float(sens_coefs.loc[term, "estimate"]) if has_sens else float("nan")
        s_se = float(sens_coefs.loc[term, "cluster_se"]) if has_sens else float("nan")
        s_lo = float(sens_coefs.loc[term, "cluster_ci_lower"]) if has_sens else float("nan")
        s_hi = float(sens_coefs.loc[term, "cluster_ci_upper"]) if has_sens else float("nan")
        s_p = float(sens_coefs.loc[term, "cluster_p"]) if has_sens else float("nan")

        delta = float(s_est - o_est) if np.isfinite(o_est) and np.isfinite(s_est) else float("nan")
        pct = (
            float(100.0 * delta / abs(o_est))
            if np.isfinite(delta) and abs(o_est) > 1e-12
            else float("nan")
        )
        rows.append(
            {
                "section": "coefficient",
                "name": term,
                "original_value": o_est,
                "original_cluster_se": o_se,
                "original_ci_lower": o_lo,
                "original_ci_upper": o_hi,
                "original_cluster_p": o_p,
                "no_lap1_value": s_est,
                "no_lap1_cluster_se": s_se,
                "no_lap1_ci_lower": s_lo,
                "no_lap1_ci_upper": s_hi,
                "no_lap1_cluster_p": s_p,
                "delta_value": delta,
                "pct_change": pct,
            }
        )

    orig_slopes = _compute_implied_compound_slope_stats(
        prepared, orig_fit, omit_is_lap_one=False
    )
    sens_slopes = _compute_implied_compound_slope_stats(
        no_lap1_prepared, no_lap1_fit, omit_is_lap_one=True
    )
    all_compounds = list(prepared.report.compounds)
    for comp in no_lap1_prepared.report.compounds:
        if comp not in all_compounds:
            all_compounds.append(comp)

    for comp in all_compounds:
        o_est, o_se, o_lo, o_hi, o_p = orig_slopes.get(
            comp, (float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))
        )
        s_est, s_se, s_lo, s_hi, s_p = sens_slopes.get(
            comp, (float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))
        )
        delta = float(s_est - o_est) if np.isfinite(o_est) and np.isfinite(s_est) else float("nan")
        pct = (
            float(100.0 * delta / abs(o_est))
            if np.isfinite(delta) and abs(o_est) > 1e-12
            else float("nan")
        )
        rows.append(
            {
                "section": "implied_slope",
                "name": f"implied_tyre_age_slope_{comp}",
                "original_value": o_est,
                "original_cluster_se": o_se,
                "original_ci_lower": o_lo,
                "original_ci_upper": o_hi,
                "original_cluster_p": o_p,
                "no_lap1_value": s_est,
                "no_lap1_cluster_se": s_se,
                "no_lap1_ci_lower": s_lo,
                "no_lap1_ci_upper": s_hi,
                "no_lap1_cluster_p": s_p,
                "delta_value": delta,
                "pct_change": pct,
            }
        )

    sensitivity_note = (
        "Sensitivity analysis only: excluding Lap 1 checks how sensitive Model D estimates "
        "and uncertainty are to standing-start Lap 1 leverage and dispersion. It is NOT a "
        "claim that Lap 1 observations are invalid or erroneous; unmodified Model D with "
        "is_lap_one retained becomes rank-deficient on Lap 1-excluded data (zero variance in "
        "is_lap_one), so the Lap 1-excluded sensitivity model omits is_lap_one."
    )

    return LapOneSensitivityResult(
        original_fit=orig_fit,
        no_lap1_prepared=no_lap1_prepared,
        no_lap1_fit=no_lap1_fit,
        unmodified_no_lap1_rank=unmod_rank,
        comparison_table=pd.DataFrame(rows),
        sensitivity_note=sensitivity_note,
    )


def plot_lap_one_sensitivity_coefficients(
    sensitivity: LapOneSensitivityResult,
    output_path: Path,
) -> Path:
    """Plot Original Model D vs Lap 1-excluded coefficient estimates with 95% CR1 CIs."""
    _ensure_parent_dir(output_path)
    comp_df = sensitivity.comparison_table

    coef_rows = comp_df.loc[comp_df["section"].isin(["coefficient", "implied_slope"])].copy()
    substantive_names = [
        name
        for name in coef_rows["name"]
        if name not in ("intercept", "is_lap_one") and not name.startswith("driver_")
    ]
    driver_names = [name for name in coef_rows["name"] if name.startswith("driver_")]

    sub_df = coef_rows.set_index("name").loc[substantive_names].reset_index()
    drv_df = (
        coef_rows.set_index("name").loc[driver_names].reset_index()
        if driver_names
        else pd.DataFrame(columns=coef_rows.columns)
    )

    n_panels = 2 if not drv_df.empty else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(13.5 if n_panels == 2 else 7.5, max(5.0, 0.36 * max(len(sub_df), len(drv_df)) + 1.8)))
    if n_panels == 1:
        axes = [axes]

    def _draw_panel(ax: plt.Axes, panel_df: pd.DataFrame, title: str, xlabel: str) -> None:
        y_pos = np.arange(len(panel_df), dtype=float)
        offset = 0.16

        orig_est = panel_df["original_value"].to_numpy(dtype=float)
        orig_err = np.vstack(
            [
                np.maximum(orig_est - panel_df["original_ci_lower"].to_numpy(dtype=float), 0.0),
                np.maximum(panel_df["original_ci_upper"].to_numpy(dtype=float) - orig_est, 0.0),
            ]
        )
        sens_est = panel_df["no_lap1_value"].to_numpy(dtype=float)
        sens_err = np.vstack(
            [
                np.maximum(sens_est - panel_df["no_lap1_ci_lower"].to_numpy(dtype=float), 0.0),
                np.maximum(panel_df["no_lap1_ci_upper"].to_numpy(dtype=float) - sens_est, 0.0),
            ]
        )

        ax.errorbar(
            orig_est,
            y_pos - offset,
            xerr=orig_err,
            fmt="o",
            color="#1f77b4",
            ecolor="#1f77b4",
            elinewidth=1.4,
            capsize=3,
            markersize=5,
            label=f"Original Model D (n={sensitivity.original_fit.metrics.n_observations})",
        )
        ax.errorbar(
            sens_est,
            y_pos + offset,
            xerr=sens_err,
            fmt="s",
            color="#D62728",
            ecolor="#D62728",
            elinewidth=1.4,
            capsize=3,
            markersize=5,
            label=f"Lap 1 Excluded Sensitivity (n={sensitivity.no_lap1_fit.metrics.n_observations})",
        )
        ax.axvline(0.0, color="#666666", linestyle="--", linewidth=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(panel_df["name"].tolist(), fontsize=8.5)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel(xlabel)
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=8)

    _draw_panel(
        axes[0],
        sub_df,
        "Substantive Tyre & Lap-Progress Coefficients",
        "Estimate & 95% Driver-Stint CR1 CI",
    )
    if n_panels == 2:
        _draw_panel(
            axes[1],
            drv_df,
            f"Driver Fixed Effects (vs Reference Driver {sensitivity.original_fit.reference_driver})",
            "Estimate (seconds) & 95% Driver-Stint CR1 CI",
        )

    fig.suptitle(
        "Model D Coefficient Sensitivity to Lap 1 Exclusion (Sensitivity Analysis Only)",
        fontsize=11.5,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path

