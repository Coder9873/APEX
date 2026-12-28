"""Compound-specific tyre-age slope uncertainty for pooled Model D.

Calculates implied slopes (e.g. ``beta_age`` for HARD and
``beta_age + beta_interaction`` for SOFT) using the full driver-stint CR1
cluster-robust covariance matrix without modifying Model D or any dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from apex.models.pooled_diagnostics import (
    LapOneSensitivityResult,
    _ensure_parent_dir,
    run_lap_one_sensitivity_analysis,
)
from apex.models.pooled_models import (
    ModelFitResult,
    PreparedModellingDataset,
    build_model_design_matrix,
    fit_ols_with_cluster_se,
)
from apex.models.within_stint import (
    COMPOUND_COLORS,
    STINT_CLUSTER_KEY_COLUMNS,
    validate_session_key_column,
)


# ---------------------------------------------------------------------------
# Data Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LinearCombinationEstimate:
    """Exact estimate, variance decomposition, and t-interval for ``c^T beta``."""

    estimate: float
    variance: float
    std_error: float
    t_statistic: float
    p_value: float
    degrees_of_freedom: int
    confidence_level: float
    t_critical: float
    ci_lower: float
    ci_upper: float


@dataclass(frozen=True)
class CompoundSlopeUncertaintyReport:
    """Comparison of implied compound-specific tyre-age slope uncertainty."""

    comparison_table: pd.DataFrame
    change_summary: pd.DataFrame
    interaction_test_summary: pd.DataFrame
    original_fit: ModelFitResult
    sensitivity_result: LapOneSensitivityResult


# ---------------------------------------------------------------------------
# Full CR1 Covariance & Linear Contrast Inference
# ---------------------------------------------------------------------------


def compute_cr1_covariance_matrix(
    X: np.ndarray,
    residuals: np.ndarray,
    cluster_groups: dict[object, np.ndarray],
) -> tuple[np.ndarray, float, int]:
    """Compute the full ``k x k`` CR1 cluster-robust covariance matrix.

    Returns ``(cov_matrix, cr1_multiplier, degrees_of_freedom)`` where
    ``cr1_multiplier = G/(G-1) * (n-1)/(n-k)`` and ``degrees_of_freedom = G - 1``.
    """
    X_arr = np.asarray(X, dtype=float)
    e_arr = np.asarray(residuals, dtype=float)

    if X_arr.ndim != 2:
        raise ValueError("Design matrix X must be 2-dimensional.")
    if e_arr.ndim != 1 or len(e_arr) != X_arr.shape[0]:
        raise ValueError(
            f"residuals must be 1-dimensional matching X rows ({X_arr.shape[0]})."
        )
    if not np.all(np.isfinite(X_arr)) or not np.all(np.isfinite(e_arr)):
        raise ValueError("X and residuals must contain only finite values.")

    n_obs, n_cols = X_arr.shape
    n_clusters = len(cluster_groups)
    df_cluster = max(0, n_clusters - 1)

    if n_clusters < 2 or n_obs <= n_cols:
        raise ValueError(
            f"Insufficient clusters or observations for CR1 covariance "
            f"(G={n_clusters}, n={n_obs}, k={n_cols})."
        )
    if int(np.linalg.matrix_rank(X_arr)) < n_cols:
        raise ValueError("Design matrix X is rank-deficient; cannot invert X^T X.")

    xtx_inv = np.linalg.inv(X_arr.T @ X_arr)
    meat = np.zeros((n_cols, n_cols), dtype=float)
    for row_idx in cluster_groups.values():
        idx = np.asarray(row_idx, dtype=int)
        if len(idx) == 0:
            continue
        score = X_arr[idx].T @ e_arr[idx]
        meat += np.outer(score, score)

    cr1_mult = float((n_clusters / (n_clusters - 1)) * ((n_obs - 1) / (n_obs - n_cols)))
    cov = cr1_mult * (xtx_inv @ meat @ xtx_inv)
    # Symmetrize floating-point rounding noise.
    cov = 0.5 * (cov + cov.T)
    return cov, cr1_mult, df_cluster


def compute_linear_combination_uncertainty(
    coef_map: dict[str, float],
    cov_matrix: np.ndarray,
    feature_names: list[str],
    weights: dict[str, float],
    *,
    degrees_of_freedom: int,
    confidence_level: float = 0.95,
    psd_tol: float = 1e-12,
    symmetry_tol: float = 1e-8,
) -> LinearCombinationEstimate:
    """Calculate exact point estimate, SE, and two-sided t-CI for ``c^T beta``."""
    if not weights:
        raise ValueError("weights mapping must contain at least one term.")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie strictly between 0 and 1.")
    if degrees_of_freedom < 1:
        raise ValueError("degrees_of_freedom must be >= 1.")

    cov = np.asarray(cov_matrix, dtype=float)
    n_cols = len(feature_names)
    if cov.ndim != 2 or cov.shape != (n_cols, n_cols):
        raise ValueError(
            f"cov_matrix must have shape ({n_cols}, {n_cols}), got {cov.shape}."
        )
    if not np.all(np.isfinite(cov)):
        raise ValueError("cov_matrix must contain only finite values.")
    if not np.allclose(cov, cov.T, atol=symmetry_tol, rtol=symmetry_tol):
        raise ValueError("cov_matrix must be symmetric within tolerance.")

    missing_in_features = [term for term in weights if term not in feature_names]
    if missing_in_features:
        raise ValueError(
            f"Term(s) missing from feature_names/covariance matrix: {missing_in_features}"
        )
    missing_in_coefs = [term for term in weights if term not in coef_map]
    if missing_in_coefs:
        raise ValueError(
            f"Term(s) missing from coefficient estimates: {missing_in_coefs}"
        )

    c_vec = np.zeros(n_cols, dtype=float)
    estimate = 0.0
    for term, weight in weights.items():
        w = float(weight)
        coef_val = float(coef_map[term])
        if not np.isfinite(w) or not np.isfinite(coef_val):
            raise ValueError(f"Non-finite weight or coefficient for term {term!r}.")
        idx = feature_names.index(term)
        c_vec[idx] += w
        estimate += w * coef_val

    variance = float(c_vec @ cov @ c_vec)
    if variance < -psd_tol:
        raise ValueError(
            f"Linear combination variance is negative ({variance:.3e}); "
            "covariance matrix may not be positive semidefinite."
        )
    variance = max(variance, 0.0)
    se = float(np.sqrt(variance))

    alpha = 1.0 - confidence_level
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=degrees_of_freedom))
    if se > 0.0:
        t_stat = float(estimate / se)
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=degrees_of_freedom))
    else:
        t_stat = float("nan")
        p_val = float("nan")

    ci_lower = float(estimate - t_crit * se)
    ci_upper = float(estimate + t_crit * se)

    return LinearCombinationEstimate(
        estimate=estimate,
        variance=variance,
        std_error=se,
        t_statistic=t_stat,
        p_value=p_val,
        degrees_of_freedom=degrees_of_freedom,
        confidence_level=confidence_level,
        t_critical=t_crit,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
    )


def compute_compound_tyre_age_slopes(
    prepared: PreparedModellingDataset,
    fit: ModelFitResult,
    *,
    model_version: str,
    omit_is_lap_one: bool = False,
    confidence_level: float = 0.95,
) -> pd.DataFrame:
    """Compute implied compound-specific tyre-age slopes and full-covariance CR1 CIs."""
    if not fit.rank_diagnostics.is_full_rank:
        raise ValueError(
            f"Model {model_version!r} is rank-deficient; cannot compute unique slope uncertainty."
        )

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
    cov_mat, cr1_mult, df_cluster = compute_cr1_covariance_matrix(
        X, fit.residuals, cluster_groups
    )

    coef_map = dict(
        zip(
            fit.coefficients["term"].astype(str).tolist(),
            fit.coefficients["estimate"].to_numpy(dtype=float).tolist(),
        )
    )
    if "tyre_age_on_lap" not in coef_map or "tyre_age_on_lap" not in feature_names:
        raise ValueError("Required coefficient 'tyre_age_on_lap' is missing.")

    age_idx = feature_names.index("tyre_age_on_lap")
    var_age = float(cov_mat[age_idx, age_idx])
    se_age = float(np.sqrt(max(var_age, 0.0)))
    ref_compound = prepared.report.reference_compound
    n_obs = int(fit.metrics.n_observations)
    n_clusters = int(len(cluster_groups))

    rows: list[dict[str, object]] = []
    for comp in prepared.report.compounds:
        if comp == ref_compound:
            weights = {"tyre_age_on_lap": 1.0}
            formula_terms = "tyre_age_on_lap"
            var_inter = 0.0
            cov_pair = 0.0
            corr_pair = float("nan")
            naive_sum_se = se_age
            is_ref = True
        else:
            inter_term = f"compound_{comp}_x_tyre_age"
            if inter_term not in coef_map or inter_term not in feature_names:
                raise ValueError(
                    f"Required interaction coefficient {inter_term!r} is missing for compound {comp!r}."
                )
            weights = {"tyre_age_on_lap": 1.0, inter_term: 1.0}
            formula_terms = f"tyre_age_on_lap + {inter_term}"
            inter_idx = feature_names.index(inter_term)
            var_inter = float(cov_mat[inter_idx, inter_idx])
            se_inter = float(np.sqrt(max(var_inter, 0.0)))
            cov_pair = float(cov_mat[age_idx, inter_idx])
            denom = se_age * se_inter
            corr_pair = float(cov_pair / denom) if denom > 0.0 else float("nan")
            naive_sum_se = float(se_age + se_inter)
            is_ref = False

        lc = compute_linear_combination_uncertainty(
            coef_map,
            cov_mat,
            feature_names,
            weights,
            degrees_of_freedom=df_cluster,
            confidence_level=confidence_level,
        )

        # Compound-specific observation count inside the modelling dataset.
        comp_n_obs = int((prepared.data["compound"] == comp).sum())
        rows.append(
            {
                "model_version": model_version,
                "compound": str(comp),
                "is_reference_compound": is_ref,
                "formula_terms": formula_terms,
                "n_observations": n_obs,
                "compound_n_observations": comp_n_obs,
                "driver_stint_clusters": n_clusters,
                "degrees_of_freedom": int(lc.degrees_of_freedom),
                "cr1_multiplier": cr1_mult,
                "confidence_level": confidence_level,
                "t_critical": lc.t_critical,
                "slope": lc.estimate,
                "variance": lc.variance,
                "std_error": lc.std_error,
                "var_base_age": var_age,
                "var_interaction": var_inter,
                "cov_age_interaction": cov_pair,
                "corr_age_interaction": corr_pair,
                "naive_sum_se_invalid": naive_sum_se,
                "t_statistic": lc.t_statistic,
                "p_value": lc.p_value,
                "ci_lower": lc.ci_lower,
                "ci_upper": lc.ci_upper,
                "ci_width": float(lc.ci_upper - lc.ci_lower),
                "inference_reliable": bool(fit.cluster_diagnostics.inference_reliable),
            }
        )

    return pd.DataFrame(rows)


def compare_compound_slope_uncertainty(
    prepared: PreparedModellingDataset,
    original_fit: ModelFitResult | None = None,
    *,
    confidence_level: float = 0.95,
) -> CompoundSlopeUncertaintyReport:
    """Compare HARD/SOFT tyre-age slope uncertainty for Original vs Lap 1-excluded Model D."""
    orig_fit = (
        original_fit
        if original_fit is not None
        else fit_ols_with_cluster_se(prepared, "Model D")
    )
    if orig_fit.model_name != "Model D":
        raise ValueError(f"Expected Model D fit result, got {orig_fit.model_name!r}.")

    sensitivity = run_lap_one_sensitivity_analysis(prepared, orig_fit)

    orig_df = compute_compound_tyre_age_slopes(
        prepared,
        orig_fit,
        model_version="Original Model D",
        omit_is_lap_one=False,
        confidence_level=confidence_level,
    )
    sens_df = compute_compound_tyre_age_slopes(
        sensitivity.no_lap1_prepared,
        sensitivity.no_lap1_fit,
        model_version="Model D (Lap 1 Excluded)",
        omit_is_lap_one=True,
        confidence_level=confidence_level,
    )

    comparison_df = pd.concat([orig_df, sens_df], ignore_index=True)

    # Side-by-side uncertainty change table per compound.
    change_rows: list[dict[str, object]] = []
    orig_by_comp = orig_df.set_index("compound")
    sens_by_comp = sens_df.set_index("compound")
    for comp in orig_df["compound"].tolist():
        if comp not in sens_by_comp.index:
            continue
        o_row = orig_by_comp.loc[comp]
        s_row = sens_by_comp.loc[comp]
        d_slope = float(s_row["slope"] - o_row["slope"])
        d_se = float(s_row["std_error"] - o_row["std_error"])
        d_width = float(s_row["ci_width"] - o_row["ci_width"])
        change_rows.append(
            {
                "compound": comp,
                "orig_slope": float(o_row["slope"]),
                "no_lap1_slope": float(s_row["slope"]),
                "delta_slope": d_slope,
                "orig_se": float(o_row["std_error"]),
                "no_lap1_se": float(s_row["std_error"]),
                "delta_se": d_se,
                "pct_change_se": float(100.0 * d_se / o_row["std_error"]) if o_row["std_error"] > 0 else float("nan"),
                "orig_ci_width": float(o_row["ci_width"]),
                "no_lap1_ci_width": float(s_row["ci_width"]),
                "delta_ci_width": d_width,
                "pct_change_ci_width": float(100.0 * d_width / o_row["ci_width"]) if o_row["ci_width"] > 0 else float("nan"),
            }
        )
    change_df = pd.DataFrame(change_rows)

    # Formal Wald test table for the compound x tyre_age interaction term(s).
    # Overlapping CIs are NOT a formal equality test; report beta_interaction directly.
    inter_rows: list[dict[str, object]] = []
    for label, fit_obj in (
        ("Original Model D", orig_fit),
        ("Model D (Lap 1 Excluded)", sensitivity.no_lap1_fit),
    ):
        inter_terms = fit_obj.coefficients.loc[
            fit_obj.coefficients["term"].str.endswith("_x_tyre_age")
        ]
        for _, row in inter_terms.iterrows():
            inter_rows.append(
                {
                    "model_version": label,
                    "term": str(row["term"]),
                    "estimate": float(row["estimate"]),
                    "cluster_se": float(row["cluster_se"]),
                    "cluster_t": float(row["cluster_t"]),
                    "cluster_p": float(row["cluster_p"]),
                    "ci_lower": float(row["cluster_ci_lower"]),
                    "ci_upper": float(row["cluster_ci_upper"]),
                    "degrees_of_freedom": int(max(0, fit_obj.cluster_diagnostics.cluster_count - 1)),
                }
            )
    inter_df = pd.DataFrame(inter_rows)

    return CompoundSlopeUncertaintyReport(
        comparison_table=comparison_df,
        change_summary=change_df,
        interaction_test_summary=inter_df,
        original_fit=orig_fit,
        sensitivity_result=sensitivity,
    )


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------


def plot_compound_slope_uncertainty(
    comparison_table: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot implied tyre-age slopes (95% CR1 CIs) and standard errors by compound."""
    _ensure_parent_dir(output_path)
    fig, (ax_ci, ax_se) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.4, 1.0]})

    if comparison_table.empty:
        ax_ci.set_title("Compound Tyre-Age Slope Uncertainty (No Data)")
        ax_se.set_title("Standard Error Comparison (No Data)")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    compounds = list(dict.fromkeys(comparison_table["compound"].astype(str).tolist()))
    versions = list(dict.fromkeys(comparison_table["model_version"].astype(str).tolist()))
    markers = ["o", "s", "^", "D"]
    offsets = np.linspace(-0.14, 0.14, len(versions)) if len(versions) > 1 else np.array([0.0])

    y_base = np.arange(len(compounds), dtype=float)
    bar_width = 0.34 if len(versions) == 2 else 0.7 / max(1, len(versions))
    version_colors = ["#1f77b4", "#D62728", "#2CA02C", "#9467BD"]

    for v_idx, ver in enumerate(versions):
        sub = comparison_table.loc[comparison_table["model_version"] == ver].set_index("compound")
        ests = np.array([float(sub.loc[c, "slope"]) for c in compounds])
        ci_lo = np.array([float(sub.loc[c, "ci_lower"]) for c in compounds])
        ci_hi = np.array([float(sub.loc[c, "ci_upper"]) for c in compounds])
        ses = np.array([float(sub.loc[c, "std_error"]) for c in compounds])
        xerr = np.vstack([np.maximum(ests - ci_lo, 0.0), np.maximum(ci_hi - ests, 0.0)])

        v_color = version_colors[v_idx % len(version_colors)]
        n_obs = int(sub["n_observations"].iloc[0])
        label = f"{ver} (n={n_obs})"

        ax_ci.errorbar(
            ests,
            y_base + offsets[v_idx],
            xerr=xerr,
            fmt=markers[v_idx % len(markers)],
            color=v_color,
            ecolor=v_color,
            elinewidth=1.8,
            capsize=4,
            markersize=6.5,
            label=label,
        )
        ax_se.bar(
            y_base + (v_idx - (len(versions) - 1) / 2.0) * bar_width,
            ses,
            width=bar_width,
            color=v_color,
            alpha=0.82,
            label=label,
        )

    ax_ci.axvline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    ax_ci.set_yticks(y_base)
    ax_ci.set_yticklabels(compounds, fontsize=10)
    ax_ci.invert_yaxis()
    ax_ci.set_xlabel("Implied tyre-age slope (s / tyre-age lap) & 95% CR1 CI")
    ax_ci.set_title("Compound Tyre-Age Slopes (Full Covariance CR1)")
    ax_ci.grid(True, axis="x", linestyle="--", alpha=0.35)
    ax_ci.legend(frameon=True, fontsize=8.2)

    ax_se.set_xticks(y_base)
    ax_se.set_xticklabels(compounds, fontsize=10)
    ax_se.set_ylabel("Driver-stint CR1 standard error (s / lap)")
    ax_se.set_title("Uncertainty Magnitude by Compound")
    ax_se.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_se.legend(frameon=True, fontsize=8.2)

    # Annotate exact compound colours lightly via y-tick labels for readability.
    for tick_label in ax_ci.get_yticklabels():
        comp_name = tick_label.get_text()
        if comp_name in COMPOUND_COLORS:
            tick_label.set_fontweight("bold")

    fig.suptitle(
        "Model D Compound-Specific Tyre-Age Slope Uncertainty (Original vs Lap 1 Excluded)",
        fontsize=11.5,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
