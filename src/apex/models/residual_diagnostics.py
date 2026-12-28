"""Dedicated residual diagnostic analysis for APEX pooled regression Model D.

Extends the core helpers in ``apex.models.pooled_diagnostics`` with deeper
distributional, heteroscedasticity, non-linearity, tyre-age, and within-stint
autocorrelation diagnostics without modifying Model D's specification or data.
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
    ResidualDiagnosticsResult,
    _ensure_parent_dir,
    _safe_pearson_corr,
    compute_residual_diagnostics,
)
from apex.models.pooled_models import (
    ModelFitResult,
    PreparedModellingDataset,
    fit_ols_with_cluster_se,
)
from apex.models.within_stint import (
    COMPOUND_COLORS,
    STINT_CLUSTER_KEY_COLUMNS,
    validate_session_key_column,
)
from apex.models.within_stint_diagnostics import DEFAULT_RACE_SEGMENTS

REQUIRED_RESIDUAL_COLUMNS: tuple[str, ...] = (
    "session_key",
    "driver_number",
    "stint_number",
    "lap_number",
    "lap_duration",
    "compound",
    "tyre_age_on_lap",
)

DEFAULT_Z_THRESHOLD = 3.0
DEFAULT_IQR_MULTIPLIER = 1.5
DEFAULT_FITTED_BINS = 8


# ---------------------------------------------------------------------------
# Internal Statistical & Validation Helpers
# ---------------------------------------------------------------------------


def _safe_spearman_corr(x: pd.Series, y: pd.Series) -> float:
    """Compute Spearman rank correlation safely, returning NaN when undefined."""
    x_arr = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    y_arr = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    if int(valid.sum()) < 3:
        return float("nan")
    xv = x_arr[valid]
    yv = y_arr[valid]
    if np.allclose(xv, xv[0]) or np.allclose(yv, yv[0]):
        return float("nan")
    corr = stats.spearmanr(xv, yv).statistic
    return float(corr) if np.isfinite(corr) else float("nan")


def _fit_quadratic_residual_check(
    x: pd.Series,
    residuals: pd.Series,
) -> dict[str, float]:
    """Fit ``residual ~ 1 + x_centered + x_centered^2`` to screen for curvature.

    Centering ``x`` reduces collinearity between the linear and quadratic terms.
    Returns NaN statistics when fewer than 5 valid observations or < 3 unique ``x``
    values are available.
    """
    x_arr = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    e_arr = pd.to_numeric(residuals, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(x_arr) & np.isfinite(e_arr)
    xv = x_arr[valid]
    ev = e_arr[valid]

    empty_res = {
        "n_observations": float(len(xv)),
        "linear_coef": float("nan"),
        "quadratic_coef": float("nan"),
        "quadratic_se": float("nan"),
        "quadratic_t": float("nan"),
        "quadratic_p": float("nan"),
        "r_squared": float("nan"),
    }
    if len(xv) < 5 or len(np.unique(xv)) < 3:
        return empty_res

    xc = xv - float(np.mean(xv))
    X = np.column_stack([np.ones(len(xc)), xc, xc**2])
    if int(np.linalg.matrix_rank(X)) < 3:
        return empty_res

    beta, _, _, _ = np.linalg.lstsq(X, ev, rcond=None)
    pred = X @ beta
    err = ev - pred
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((ev - float(np.mean(ev))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")

    df_resid = len(ev) - 3
    if df_resid <= 0:
        return empty_res

    sigma2 = ss_res / df_resid
    cov = sigma2 * np.linalg.inv(X.T @ X)
    quad_se = float(np.sqrt(max(float(cov[2, 2]), 0.0)))
    if quad_se > 0.0:
        quad_t = float(beta[2] / quad_se)
        quad_p = float(2.0 * stats.t.sf(abs(quad_t), df=df_resid))
    else:
        quad_t = float("nan")
        quad_p = float("nan")

    return {
        "n_observations": float(len(xv)),
        "linear_coef": float(beta[1]),
        "quadratic_coef": float(beta[2]),
        "quadratic_se": quad_se,
        "quadratic_t": quad_t,
        "quadratic_p": quad_p,
        "r_squared": r2,
    }


def _compute_breusch_pagan_lm(x: pd.Series, residuals: pd.Series) -> dict[str, float]:
    """Compute a single-predictor Breusch-Pagan LM test of ``e^2 ~ 1 + x``."""
    x_arr = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    e_arr = pd.to_numeric(residuals, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(x_arr) & np.isfinite(e_arr)
    xv = x_arr[valid]
    ev2 = e_arr[valid] ** 2
    n_obs = len(xv)

    if n_obs < 4 or np.allclose(xv, xv[0]) or np.allclose(ev2, ev2[0]):
        return {"lm_statistic": float("nan"), "p_value": float("nan"), "r_squared": float("nan")}

    X = np.column_stack([np.ones(n_obs), xv - float(np.mean(xv))])
    beta, _, _, _ = np.linalg.lstsq(X, ev2, rcond=None)
    pred = X @ beta
    ss_res = float(np.sum((ev2 - pred) ** 2))
    ss_tot = float(np.sum((ev2 - float(np.mean(ev2))) ** 2))
    if ss_tot <= 0.0:
        return {"lm_statistic": float("nan"), "p_value": float("nan"), "r_squared": float("nan")}

    r2 = float(max(0.0, 1.0 - ss_res / ss_tot))
    lm_stat = float(n_obs * r2)
    p_val = float(stats.chi2.sf(lm_stat, df=1))
    return {"lm_statistic": lm_stat, "p_value": p_val, "r_squared": r2}


def _iqr(values: np.ndarray) -> float:
    """Return interquartile range (Q75 - Q25) for finite numeric values."""
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return float("nan")
    return float(np.quantile(finite, 0.75) - np.quantile(finite, 0.25))


def _validate_dataframe_columns(
    df: pd.DataFrame,
    required_cols: tuple[str, ...],
    *,
    allow_empty: bool = True,
) -> None:
    """Validate that required columns exist and reject empty input when disallowed."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required column(s): {missing}")
    if not allow_empty and df.empty:
        raise ValueError("Input DataFrame is empty.")


def build_residual_frame(
    data: pd.DataFrame,
    fitted_values: np.ndarray,
    residuals: np.ndarray,
    *,
    verify_identity: bool = True,
    identity_tol: float = 1e-6,
) -> pd.DataFrame:
    """Return an immutable copy of ``data`` augmented with validated fitted and residual arrays."""
    _validate_dataframe_columns(data, REQUIRED_RESIDUAL_COLUMNS, allow_empty=True)
    validate_session_key_column(data, require_non_null=True, context="Input DataFrame")

    fitted_arr = np.asarray(fitted_values, dtype=float)
    res_arr = np.asarray(residuals, dtype=float)
    if fitted_arr.ndim != 1 or res_arr.ndim != 1:
        raise ValueError("fitted_values and residuals must be 1-dimensional arrays.")
    if len(fitted_arr) != len(data) or len(res_arr) != len(data):
        raise ValueError(
            f"Length mismatch: data={len(data)}, fitted_values={len(fitted_arr)}, "
            f"residuals={len(res_arr)}."
        )

    out = data.copy()
    if not out.empty:
        out["session_key"] = pd.to_numeric(out["session_key"], errors="raise").astype("int64")
    out["lap_duration"] = pd.to_numeric(out["lap_duration"], errors="coerce").astype(float)
    out["tyre_age_on_lap"] = pd.to_numeric(out["tyre_age_on_lap"], errors="coerce").astype(float)
    out["lap_number"] = pd.to_numeric(out["lap_number"], errors="coerce")
    out["fitted_duration"] = fitted_arr
    out["residual"] = res_arr

    if verify_identity and not out.empty:
        obs = out["lap_duration"].to_numpy(dtype=float)
        valid = np.isfinite(obs) & np.isfinite(fitted_arr) & np.isfinite(res_arr)
        if bool(valid.any()):
            max_diff = float(np.max(np.abs((obs[valid] - fitted_arr[valid]) - res_arr[valid])))
            if max_diff > identity_tol:
                raise ValueError(
                    f"Residual identity check failed: max |(observed - fitted) - residual| "
                    f"= {max_diff:.3e} > tolerance {identity_tol:.3e}."
                )

    return out


# ---------------------------------------------------------------------------
# 1. Residual Distribution Analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResidualDistributionReport:
    """Summary statistics, normality checks, and unusually large residuals."""

    stats_summary: dict[str, float]
    unusually_large_residuals: pd.DataFrame
    z_threshold: float
    iqr_multiplier: float
    lower_iqr_fence: float
    upper_iqr_fence: float


def analyze_residual_distribution(
    residuals_df: pd.DataFrame,
    *,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    iqr_multiplier: float = DEFAULT_IQR_MULTIPLIER,
) -> ResidualDistributionReport:
    """Compute residual distribution metrics, normality tests, and large-residual flags.

    Unusually large residuals are identified strictly for inspection and are never
    removed from the input dataset.
    """
    _validate_dataframe_columns(
        residuals_df,
        (*REQUIRED_RESIDUAL_COLUMNS, "fitted_duration", "residual"),
        allow_empty=True,
    )
    if z_threshold <= 0:
        raise ValueError("z_threshold must be strictly positive.")
    if iqr_multiplier <= 0:
        raise ValueError("iqr_multiplier must be strictly positive.")

    empty_flagged_cols = [
        *REQUIRED_RESIDUAL_COLUMNS,
        "fitted_duration",
        "residual",
        "abs_residual",
        "z_score",
        "flag_z",
        "flag_iqr",
        "flag_reasons",
    ]
    res_all = pd.to_numeric(residuals_df["residual"], errors="coerce").to_numpy(dtype=float)
    valid_mask = np.isfinite(res_all)
    res = res_all[valid_mask]
    n_total = len(res_all)
    n_valid = len(res)
    n_missing = n_total - n_valid

    if n_valid == 0:
        summary = {
            "n_total": float(n_total),
            "n_valid": 0.0,
            "n_missing_or_nonfinite": float(n_missing),
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "iqr": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "q01": float("nan"),
            "q05": float("nan"),
            "q10": float("nan"),
            "q25": float("nan"),
            "q50": float("nan"),
            "q75": float("nan"),
            "q90": float("nan"),
            "q95": float("nan"),
            "q99": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "skewness": float("nan"),
            "excess_kurtosis": float("nan"),
            "shapiro_stat": float("nan"),
            "shapiro_p": float("nan"),
            "jarque_bera_stat": float("nan"),
            "jarque_bera_p": float("nan"),
            "n_flagged_z": 0.0,
            "n_flagged_iqr": 0.0,
            "n_flagged_any": 0.0,
        }
        return ResidualDistributionReport(
            stats_summary=summary,
            unusually_large_residuals=pd.DataFrame(columns=empty_flagged_cols),
            z_threshold=z_threshold,
            iqr_multiplier=iqr_multiplier,
            lower_iqr_fence=float("nan"),
            upper_iqr_fence=float("nan"),
        )

    mean_val = float(np.mean(res))
    std_val = float(np.std(res, ddof=1)) if n_valid >= 2 else float("nan")
    q01, q05, q10, q25, q50, q75, q90, q95, q99 = (
        float(v) for v in np.quantile(res, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    )
    iqr_val = float(q75 - q25)
    lower_fence = float(q25 - iqr_multiplier * iqr_val)
    upper_fence = float(q75 + iqr_multiplier * iqr_val)

    skew_val = (
        float(stats.skew(res, bias=False))
        if n_valid >= 3 and np.isfinite(std_val) and std_val > 0.0
        else float("nan")
    )
    kurt_val = (
        float(stats.kurtosis(res, bias=False))
        if n_valid >= 4 and np.isfinite(std_val) and std_val > 0.0
        else float("nan")
    )

    if 3 <= n_valid <= 5000 and np.isfinite(std_val) and std_val > 0.0:
        shapiro_res = stats.shapiro(res)
        shapiro_stat = float(shapiro_res.statistic)
        shapiro_p = float(shapiro_res.pvalue)
    else:
        shapiro_stat = float("nan")
        shapiro_p = float("nan")

    if n_valid >= 3 and np.isfinite(std_val) and std_val > 0.0:
        jb_res = stats.jarque_bera(res)
        jb_stat = float(jb_res.statistic)
        jb_p = float(jb_res.pvalue)
    else:
        jb_stat = float("nan")
        jb_p = float("nan")

    if np.isfinite(std_val) and std_val > 0.0:
        z_scores = (res_all - mean_val) / std_val
    else:
        z_scores = np.full(n_total, np.nan, dtype=float)

    flag_z = np.isfinite(z_scores) & (np.abs(z_scores) > z_threshold)
    flag_iqr = valid_mask & ((res_all < lower_fence) | (res_all > upper_fence))
    flag_any = flag_z | flag_iqr

    reasons: list[str] = []
    for fz, fi in zip(flag_z, flag_iqr):
        parts: list[str] = []
        if fz:
            parts.append("z_score")
        if fi:
            parts.append("iqr_fence")
        reasons.append(",".join(parts))

    flagged_df = residuals_df.loc[flag_any, [*REQUIRED_RESIDUAL_COLUMNS, "fitted_duration", "residual"]].copy()
    if not flagged_df.empty:
        flagged_df["abs_residual"] = np.abs(res_all[flag_any])
        flagged_df["z_score"] = z_scores[flag_any]
        flagged_df["flag_z"] = flag_z[flag_any]
        flagged_df["flag_iqr"] = flag_iqr[flag_any]
        flagged_df["flag_reasons"] = [r for r, keep in zip(reasons, flag_any) if keep]
        flagged_df = flagged_df.sort_values(
            by=["abs_residual", "session_key", "driver_number", "lap_number"],
            ascending=[False, True, True, True],
        ).reset_index(drop=True)
    else:
        flagged_df = pd.DataFrame(columns=empty_flagged_cols)

    summary = {
        "n_total": float(n_total),
        "n_valid": float(n_valid),
        "n_missing_or_nonfinite": float(n_missing),
        "mean": mean_val,
        "std": std_val,
        "median": q50,
        "iqr": iqr_val,
        "min": float(np.min(res)),
        "max": float(np.max(res)),
        "q01": q01,
        "q05": q05,
        "q10": q10,
        "q25": q25,
        "q50": q50,
        "q75": q75,
        "q90": q90,
        "q95": q95,
        "q99": q99,
        "rmse": float(np.sqrt(np.mean(res**2))),
        "mae": float(np.mean(np.abs(res))),
        "skewness": skew_val,
        "excess_kurtosis": kurt_val,
        "shapiro_stat": shapiro_stat,
        "shapiro_p": shapiro_p,
        "jarque_bera_stat": jb_stat,
        "jarque_bera_p": jb_p,
        "n_flagged_z": float(int(flag_z.sum())),
        "n_flagged_iqr": float(int(flag_iqr.sum())),
        "n_flagged_any": float(int(flag_any.sum())),
    }

    return ResidualDistributionReport(
        stats_summary=summary,
        unusually_large_residuals=flagged_df[empty_flagged_cols],
        z_threshold=z_threshold,
        iqr_multiplier=iqr_multiplier,
        lower_iqr_fence=lower_fence,
        upper_iqr_fence=upper_fence,
    )


# ---------------------------------------------------------------------------
# 2. Residuals vs Fitted Values Analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResidualsVsFittedReport:
    """Binned bias, curvature, and heteroscedasticity checks against fitted values."""

    binned_summary: pd.DataFrame
    diagnostics: dict[str, float]


def analyze_residuals_vs_fitted(
    residuals_df: pd.DataFrame,
    *,
    n_bins: int = DEFAULT_FITTED_BINS,
) -> ResidualsVsFittedReport:
    """Screen for over/underprediction, non-linearity, and changing variance vs fitted values."""
    _validate_dataframe_columns(residuals_df, ("fitted_duration", "residual"), allow_empty=True)
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2.")

    empty_cols = [
        "bin_label",
        "n_observations",
        "fitted_min",
        "fitted_max",
        "fitted_mean",
        "residual_mean",
        "residual_median",
        "residual_std",
        "residual_iqr",
        "mean_abs_residual",
        "rmse",
        "pct_positive",
    ]
    work = residuals_df[["fitted_duration", "residual"]].copy()
    work["fitted_duration"] = pd.to_numeric(work["fitted_duration"], errors="coerce")
    work["residual"] = pd.to_numeric(work["residual"], errors="coerce")
    work = work.loc[
        np.isfinite(work["fitted_duration"]) & np.isfinite(work["residual"])
    ].copy()

    if work.empty:
        return ResidualsVsFittedReport(
            binned_summary=pd.DataFrame(columns=empty_cols),
            diagnostics={
                "n_valid": 0.0,
                "pearson_corr": float("nan"),
                "spearman_corr": float("nan"),
                "abs_res_pearson_corr": float("nan"),
                "abs_res_spearman_corr": float("nan"),
                "sq_res_pearson_corr": float("nan"),
                "quad_coef": float("nan"),
                "quad_p": float("nan"),
                "quad_r_squared": float("nan"),
                "bp_lm_stat": float("nan"),
                "bp_p": float("nan"),
                "levene_stat": float("nan"),
                "levene_p": float("nan"),
                "std_ratio_max_to_min_bin": float("nan"),
            },
        )

    eff_bins = min(n_bins, max(1, work["fitted_duration"].nunique()))
    if eff_bins >= 2:
        work["bin"] = pd.qcut(work["fitted_duration"], q=eff_bins, duplicates="drop")
        grouped = work.groupby("bin", observed=True)
    else:
        work["bin"] = "all"
        grouped = work.groupby("bin", sort=False)

    bin_rows: list[dict[str, object]] = []
    levene_groups: list[np.ndarray] = []
    for label, grp in grouped:
        r_vals = grp["residual"].to_numpy(dtype=float)
        f_vals = grp["fitted_duration"].to_numpy(dtype=float)
        std_v = float(np.std(r_vals, ddof=1)) if len(r_vals) >= 2 else float("nan")
        if len(r_vals) >= 2:
            levene_groups.append(r_vals)
        bin_rows.append(
            {
                "bin_label": str(label),
                "n_observations": int(len(grp)),
                "fitted_min": float(np.min(f_vals)),
                "fitted_max": float(np.max(f_vals)),
                "fitted_mean": float(np.mean(f_vals)),
                "residual_mean": float(np.mean(r_vals)),
                "residual_median": float(np.median(r_vals)),
                "residual_std": std_v,
                "residual_iqr": _iqr(r_vals),
                "mean_abs_residual": float(np.mean(np.abs(r_vals))),
                "rmse": float(np.sqrt(np.mean(r_vals**2))),
                "pct_positive": float(100.0 * np.mean(r_vals > 0.0)),
            }
        )

    binned_df = pd.DataFrame(bin_rows, columns=empty_cols)
    valid_stds = binned_df["residual_std"].dropna()
    if len(valid_stds) >= 2 and float(valid_stds.min()) > 0.0:
        std_ratio = float(valid_stds.max() / valid_stds.min())
    else:
        std_ratio = float("nan")

    if len(levene_groups) >= 2:
        lev = stats.levene(*levene_groups, center="median")
        lev_stat = float(lev.statistic) if np.isfinite(lev.statistic) else float("nan")
        lev_p = float(lev.pvalue) if np.isfinite(lev.pvalue) else float("nan")
    else:
        lev_stat = float("nan")
        lev_p = float("nan")

    quad = _fit_quadratic_residual_check(work["fitted_duration"], work["residual"])
    bp = _compute_breusch_pagan_lm(work["fitted_duration"], work["residual"])
    abs_res = work["residual"].abs()
    sq_res = work["residual"] ** 2

    diagnostics = {
        "n_valid": float(len(work)),
        "pearson_corr": _safe_pearson_corr(work["fitted_duration"], work["residual"]),
        "spearman_corr": _safe_spearman_corr(work["fitted_duration"], work["residual"]),
        "abs_res_pearson_corr": _safe_pearson_corr(work["fitted_duration"], abs_res),
        "abs_res_spearman_corr": _safe_spearman_corr(work["fitted_duration"], abs_res),
        "sq_res_pearson_corr": _safe_pearson_corr(work["fitted_duration"], sq_res),
        "quad_coef": quad["quadratic_coef"],
        "quad_p": quad["quadratic_p"],
        "quad_r_squared": quad["r_squared"],
        "bp_lm_stat": bp["lm_statistic"],
        "bp_p": bp["p_value"],
        "levene_stat": lev_stat,
        "levene_p": lev_p,
        "std_ratio_max_to_min_bin": std_ratio,
    }

    return ResidualsVsFittedReport(binned_summary=binned_df, diagnostics=diagnostics)


# ---------------------------------------------------------------------------
# 3. Residuals vs Tyre Age Analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResidualsVsTyreAgeReport:
    """By-age residual summaries and curvature checks overall and per compound."""

    by_age_summary: pd.DataFrame
    curvature_summary: pd.DataFrame
    non_lap_one_curvature_summary: pd.DataFrame


def _compute_tyre_age_curvature_table(df: pd.DataFrame, scope_label: str) -> pd.DataFrame:
    """Evaluate linear/quadratic residual patterns vs tyre age overall and by compound."""
    cols = [
        "scope",
        "compound",
        "n_observations",
        "unique_ages",
        "pearson_corr",
        "spearman_corr",
        "sq_res_pearson_corr",
        "quadratic_coef",
        "quadratic_t",
        "quadratic_p",
        "quadratic_r_squared",
    ]
    if df.empty:
        return pd.DataFrame(columns=cols)

    rows: list[dict[str, object]] = []
    groups: list[tuple[str, pd.DataFrame]] = [("ALL", df)]
    for comp in sorted(df["compound"].dropna().astype(str).unique().tolist()):
        groups.append((comp, df.loc[df["compound"].astype(str) == comp]))

    for comp_label, sub in groups:
        quad = _fit_quadratic_residual_check(sub["tyre_age_on_lap"], sub["residual"])
        rows.append(
            {
                "scope": scope_label,
                "compound": comp_label,
                "n_observations": int(quad["n_observations"]),
                "unique_ages": int(sub["tyre_age_on_lap"].nunique()),
                "pearson_corr": _safe_pearson_corr(sub["tyre_age_on_lap"], sub["residual"]),
                "spearman_corr": _safe_spearman_corr(sub["tyre_age_on_lap"], sub["residual"]),
                "sq_res_pearson_corr": _safe_pearson_corr(
                    sub["tyre_age_on_lap"], sub["residual"] ** 2
                ),
                "quadratic_coef": quad["quadratic_coef"],
                "quadratic_t": quad["quadratic_t"],
                "quadratic_p": quad["quadratic_p"],
                "quadratic_r_squared": quad["r_squared"],
            }
        )

    return pd.DataFrame(rows, columns=cols)


def analyze_residuals_vs_tyre_age(residuals_df: pd.DataFrame) -> ResidualsVsTyreAgeReport:
    """Inspect whether linear tyre-age terms adequately capture residual patterns."""
    _validate_dataframe_columns(
        residuals_df,
        ("compound", "tyre_age_on_lap", "lap_number", "residual"),
        allow_empty=True,
    )

    summary_cols = [
        "compound",
        "tyre_age_on_lap",
        "n_observations",
        "mean_residual",
        "median_residual",
        "std_residual",
        "iqr_residual",
        "rmse",
        "mae",
    ]
    work = residuals_df[["compound", "tyre_age_on_lap", "lap_number", "residual"]].copy()
    work["tyre_age_on_lap"] = pd.to_numeric(work["tyre_age_on_lap"], errors="coerce")
    work["lap_number"] = pd.to_numeric(work["lap_number"], errors="coerce")
    work["residual"] = pd.to_numeric(work["residual"], errors="coerce")
    work = work.loc[
        np.isfinite(work["tyre_age_on_lap"]) & np.isfinite(work["residual"])
    ].copy()

    if work.empty:
        empty_curv = _compute_tyre_age_curvature_table(work, "all_laps")
        return ResidualsVsTyreAgeReport(
            by_age_summary=pd.DataFrame(columns=summary_cols),
            curvature_summary=empty_curv,
            non_lap_one_curvature_summary=_compute_tyre_age_curvature_table(
                work, "excluding_lap_1_inspection"
            ),
        )

    rows: list[dict[str, object]] = []
    for age, grp in work.groupby("tyre_age_on_lap", sort=True):
        r_vals = grp["residual"].to_numpy(dtype=float)
        rows.append(
            {
                "compound": "ALL",
                "tyre_age_on_lap": float(age),
                "n_observations": int(len(grp)),
                "mean_residual": float(np.mean(r_vals)),
                "median_residual": float(np.median(r_vals)),
                "std_residual": float(np.std(r_vals, ddof=1)) if len(r_vals) >= 2 else float("nan"),
                "iqr_residual": _iqr(r_vals),
                "rmse": float(np.sqrt(np.mean(r_vals**2))),
                "mae": float(np.mean(np.abs(r_vals))),
            }
        )
    for (comp, age), grp in work.groupby(["compound", "tyre_age_on_lap"], sort=True):
        r_vals = grp["residual"].to_numpy(dtype=float)
        rows.append(
            {
                "compound": str(comp),
                "tyre_age_on_lap": float(age),
                "n_observations": int(len(grp)),
                "mean_residual": float(np.mean(r_vals)),
                "median_residual": float(np.median(r_vals)),
                "std_residual": float(np.std(r_vals, ddof=1)) if len(r_vals) >= 2 else float("nan"),
                "iqr_residual": _iqr(r_vals),
                "rmse": float(np.sqrt(np.mean(r_vals**2))),
                "mae": float(np.mean(np.abs(r_vals))),
            }
        )

    non_lap1 = work.loc[work["lap_number"] != 1].copy()
    return ResidualsVsTyreAgeReport(
        by_age_summary=pd.DataFrame(rows, columns=summary_cols),
        curvature_summary=_compute_tyre_age_curvature_table(work, "all_laps"),
        non_lap_one_curvature_summary=_compute_tyre_age_curvature_table(
            non_lap1, "excluding_lap_1_inspection"
        ),
    )


# ---------------------------------------------------------------------------
# 4. Residuals vs Lap Number Analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResidualsVsLapNumberReport:
    """Per-lap, race-segment, curvature, and within-stint autocorrelation diagnostics."""

    by_lap_summary: pd.DataFrame
    by_segment_summary: pd.DataFrame
    diagnostics: dict[str, float]


def analyze_residuals_vs_lap_number(
    residuals_df: pd.DataFrame,
    *,
    segments: tuple[tuple[str, int, int], ...] = DEFAULT_RACE_SEGMENTS,
) -> ResidualsVsLapNumberReport:
    """Investigate remaining patterns across race lap progression without causal claims."""
    _validate_dataframe_columns(
        residuals_df,
        (*STINT_CLUSTER_KEY_COLUMNS, "lap_number", "residual"),
        allow_empty=True,
    )
    validate_session_key_column(residuals_df, require_non_null=True, context="Input DataFrame")

    lap_cols = [
        "lap_number",
        "n_observations",
        "mean_residual",
        "median_residual",
        "std_residual",
        "iqr_residual",
        "rmse",
    ]
    seg_cols = [
        "race_segment",
        "n_observations",
        "mean_residual",
        "median_residual",
        "std_residual",
        "iqr_residual",
        "rmse",
        "mae",
    ]

    work = residuals_df[[*STINT_CLUSTER_KEY_COLUMNS, "lap_number", "residual"]].copy()
    work["lap_number"] = pd.to_numeric(work["lap_number"], errors="coerce")
    work["residual"] = pd.to_numeric(work["residual"], errors="coerce")
    work = work.loc[np.isfinite(work["lap_number"]) & np.isfinite(work["residual"])].copy()

    if work.empty:
        return ResidualsVsLapNumberReport(
            by_lap_summary=pd.DataFrame(columns=lap_cols),
            by_segment_summary=pd.DataFrame(columns=seg_cols),
            diagnostics={
                "n_valid": 0.0,
                "pearson_corr": float("nan"),
                "spearman_corr": float("nan"),
                "sq_res_pearson_corr": float("nan"),
                "quadratic_coef": float("nan"),
                "quadratic_p": float("nan"),
                "quadratic_r_squared": float("nan"),
                "consecutive_stint_pairs": 0.0,
                "lag1_within_stint_autocorr": float("nan"),
                "lag1_within_stint_dw": float("nan"),
            },
        )

    lap_rows: list[dict[str, object]] = []
    for lap_num, grp in work.groupby("lap_number", sort=True):
        r_vals = grp["residual"].to_numpy(dtype=float)
        lap_rows.append(
            {
                "lap_number": float(lap_num),
                "n_observations": int(len(grp)),
                "mean_residual": float(np.mean(r_vals)),
                "median_residual": float(np.median(r_vals)),
                "std_residual": float(np.std(r_vals, ddof=1)) if len(r_vals) >= 2 else float("nan"),
                "iqr_residual": _iqr(r_vals),
                "rmse": float(np.sqrt(np.mean(r_vals**2))),
            }
        )

    labels = pd.Series("Other", index=work.index, dtype="object")
    for seg_label, start_lap, end_lap in segments:
        mask = (work["lap_number"] >= start_lap) & (work["lap_number"] <= end_lap)
        labels.loc[mask] = seg_label
    work["race_segment"] = labels

    ordered_segs = [s for s, _, _ in segments if s in set(work["race_segment"])]
    extra_segs = sorted(set(work["race_segment"]) - {s for s, _, _ in segments})
    seg_rows: list[dict[str, object]] = []
    for seg_label in [*ordered_segs, *extra_segs]:
        grp = work.loc[work["race_segment"] == seg_label]
        r_vals = grp["residual"].to_numpy(dtype=float)
        seg_rows.append(
            {
                "race_segment": seg_label,
                "n_observations": int(len(grp)),
                "mean_residual": float(np.mean(r_vals)),
                "median_residual": float(np.median(r_vals)),
                "std_residual": float(np.std(r_vals, ddof=1)) if len(r_vals) >= 2 else float("nan"),
                "iqr_residual": _iqr(r_vals),
                "rmse": float(np.sqrt(np.mean(r_vals**2))),
                "mae": float(np.mean(np.abs(r_vals))),
            }
        )

    # Consecutive within-stint lag-1 pairs (delta lap_number == 1) strictly within each session.
    sorted_w = work.sort_values(by=[*STINT_CLUSTER_KEY_COLUMNS, "lap_number"]).copy()
    sorted_w["prev_lap"] = sorted_w.groupby(list(STINT_CLUSTER_KEY_COLUMNS))["lap_number"].shift(1)
    sorted_w["prev_res"] = sorted_w.groupby(list(STINT_CLUSTER_KEY_COLUMNS))["residual"].shift(1)
    consec = sorted_w.loc[
        (sorted_w["lap_number"] - sorted_w["prev_lap"] == 1.0)
        & np.isfinite(sorted_w["prev_res"])
    ]
    n_pairs = len(consec)
    if n_pairs >= 2:
        e_curr = consec["residual"].to_numpy(dtype=float)
        e_prev = consec["prev_res"].to_numpy(dtype=float)
        lag1_corr = _safe_pearson_corr(pd.Series(e_curr), pd.Series(e_prev))
        denom = float(np.sum(e_curr**2))
        dw_stat = float(np.sum((e_curr - e_prev) ** 2) / denom) if denom > 0.0 else float("nan")
    else:
        lag1_corr = float("nan")
        dw_stat = float("nan")

    quad = _fit_quadratic_residual_check(work["lap_number"], work["residual"])
    diagnostics = {
        "n_valid": float(len(work)),
        "pearson_corr": _safe_pearson_corr(work["lap_number"], work["residual"]),
        "spearman_corr": _safe_spearman_corr(work["lap_number"], work["residual"]),
        "sq_res_pearson_corr": _safe_pearson_corr(work["lap_number"], work["residual"] ** 2),
        "quadratic_coef": quad["quadratic_coef"],
        "quadratic_p": quad["quadratic_p"],
        "quadratic_r_squared": quad["r_squared"],
        "consecutive_stint_pairs": float(n_pairs),
        "lag1_within_stint_autocorr": lag1_corr,
        "lag1_within_stint_dw": dw_stat,
    }

    return ResidualsVsLapNumberReport(
        by_lap_summary=pd.DataFrame(lap_rows, columns=lap_cols),
        by_segment_summary=pd.DataFrame(seg_rows, columns=seg_cols),
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# 5. Orchestrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DetailedResidualDiagnosticsReport:
    """Complete dedicated residual diagnostic bundle for Model D."""

    model_fit: ModelFitResult
    residuals_df: pd.DataFrame
    base_diagnostics: ResidualDiagnosticsResult
    distribution: ResidualDistributionReport
    vs_fitted: ResidualsVsFittedReport
    vs_tyre_age: ResidualsVsTyreAgeReport
    vs_lap_number: ResidualsVsLapNumberReport


def run_model_d_residual_diagnostics(
    prepared: PreparedModellingDataset,
    model_d_fit: ModelFitResult | None = None,
    *,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
    iqr_multiplier: float = DEFAULT_IQR_MULTIPLIER,
    n_fitted_bins: int = DEFAULT_FITTED_BINS,
    segments: tuple[tuple[str, int, int], ...] = DEFAULT_RACE_SEGMENTS,
) -> DetailedResidualDiagnosticsReport:
    """Run all dedicated residual diagnostics for Model D without mutating inputs."""
    fit = (
        model_d_fit
        if model_d_fit is not None
        else fit_ols_with_cluster_se(prepared, "Model D")
    )
    if fit.model_name != "Model D":
        raise ValueError(f"Expected Model D fit result, got {fit.model_name!r}.")

    residuals_df = build_residual_frame(
        prepared.data,
        fit.fitted_values,
        fit.residuals,
        verify_identity=True,
    )
    base_diag = compute_residual_diagnostics(prepared, fit, segments=segments)
    dist_report = analyze_residual_distribution(
        residuals_df,
        z_threshold=z_threshold,
        iqr_multiplier=iqr_multiplier,
    )
    fitted_report = analyze_residuals_vs_fitted(residuals_df, n_bins=n_fitted_bins)
    age_report = analyze_residuals_vs_tyre_age(residuals_df)
    lap_report = analyze_residuals_vs_lap_number(residuals_df, segments=segments)

    return DetailedResidualDiagnosticsReport(
        model_fit=fit,
        residuals_df=residuals_df,
        base_diagnostics=base_diag,
        distribution=dist_report,
        vs_fitted=fitted_report,
        vs_tyre_age=age_report,
        vs_lap_number=lap_report,
    )


# ---------------------------------------------------------------------------
# 6. Dedicated Diagnostic Visualisations
# ---------------------------------------------------------------------------


def plot_residual_histogram(
    residuals_df: pd.DataFrame,
    dist_report: ResidualDistributionReport,
    output_path: Path,
) -> Path:
    """Plot Model D residual histogram with normal overlay, zero line, and Tukey fences."""
    _ensure_parent_dir(output_path)
    res = pd.to_numeric(residuals_df["residual"], errors="coerce").dropna().to_numpy(dtype=float)
    res = res[np.isfinite(res)]

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    if len(res) >= 2:
        ax.hist(
            res,
            bins="auto",
            density=True,
            color="#4C78A8",
            alpha=0.75,
            edgecolor="#ffffff",
            label=f"Residuals (n={len(res)})",
        )
        mu = dist_report.stats_summary["mean"]
        sigma = dist_report.stats_summary["std"]
        if np.isfinite(sigma) and sigma > 0.0:
            grid = np.linspace(float(np.min(res)), float(np.max(res)), 400)
            ax.plot(
                grid,
                stats.norm.pdf(grid, loc=mu, scale=sigma),
                color="#D62728",
                linewidth=1.8,
                label=f"Normal fit (mu={mu:.3f}, sd={sigma:.3f} s)",
            )
        ax.axvline(
            dist_report.stats_summary["median"],
            color="#2CA02C",
            linestyle="-.",
            linewidth=1.3,
            label=f"Median ({dist_report.stats_summary['median']:.3f} s)",
        )
        if np.isfinite(dist_report.lower_iqr_fence) and np.isfinite(dist_report.upper_iqr_fence):
            ax.axvline(
                dist_report.lower_iqr_fence,
                color="#FF7F0E",
                linestyle=":",
                linewidth=1.3,
                label=f"IQR fences [{dist_report.lower_iqr_fence:.2f}, {dist_report.upper_iqr_fence:.2f}] s",
            )
            ax.axvline(
                dist_report.upper_iqr_fence,
                color="#FF7F0E",
                linestyle=":",
                linewidth=1.3,
            )

    ax.axvline(0.0, color="#111111", linestyle="--", linewidth=1.3, label="Zero residual (0 s)")
    ax.set_title("Model D Residual Histogram (Observed - Fitted)")
    ax.set_xlabel("Residual (seconds)")
    ax.set_ylabel("Density")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_model_d_residuals_vs_fitted(
    residuals_df: pd.DataFrame,
    fitted_report: ResidualsVsFittedReport,
    output_path: Path,
) -> Path:
    """Plot residuals vs fitted values with zero reference line and binned mean +/- 1 SD."""
    _ensure_parent_dir(output_path)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))

    if not residuals_df.empty:
        for comp in sorted(residuals_df["compound"].dropna().astype(str).unique().tolist()):
            sub = residuals_df.loc[residuals_df["compound"].astype(str) == comp]
            color = COMPOUND_COLORS.get(comp, "#1f77b4")
            ax.scatter(
                sub["fitted_duration"],
                sub["residual"],
                color=color,
                alpha=0.5,
                s=24,
                edgecolors="none",
                label=f"{comp} (n={len(sub)})",
            )

    bins_df = fitted_report.binned_summary.dropna(subset=["fitted_mean", "residual_mean"])
    if len(bins_df) >= 2:
        ax.errorbar(
            bins_df["fitted_mean"].to_numpy(dtype=float),
            bins_df["residual_mean"].to_numpy(dtype=float),
            yerr=bins_df["residual_std"].fillna(0.0).to_numpy(dtype=float),
            color="#111111",
            marker="o",
            linewidth=1.5,
            markersize=4.5,
            capsize=3,
            label="Binned mean +/- 1 SD",
        )

    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.3, label="Zero residual (0 s)")
    ax.set_title("Model D Residuals vs Fitted Lap Duration")
    ax.set_xlabel("Fitted lap duration (seconds)")
    ax.set_ylabel("Residual: observed - fitted (seconds)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_model_d_residuals_vs_tyre_age(
    residuals_df: pd.DataFrame,
    age_report: ResidualsVsTyreAgeReport,
    output_path: Path,
) -> Path:
    """Plot residuals vs tyre age (all observations and compound-specific mean curves)."""
    _ensure_parent_dir(output_path)
    fig, (ax_scatter, ax_mean) = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=False)

    if not residuals_df.empty:
        for comp in sorted(residuals_df["compound"].dropna().astype(str).unique().tolist()):
            sub = residuals_df.loc[residuals_df["compound"].astype(str) == comp]
            color = COMPOUND_COLORS.get(comp, "#1f77b4")
            ax_scatter.scatter(
                sub["tyre_age_on_lap"],
                sub["residual"],
                color=color,
                alpha=0.5,
                s=22,
                edgecolors="none",
                label=f"{comp} (n={len(sub)})",
            )

    by_age = age_report.by_age_summary
    overall_age = by_age.loc[by_age["compound"] == "ALL"].sort_values("tyre_age_on_lap")
    if len(overall_age) >= 2:
        ax_scatter.plot(
            overall_age["tyre_age_on_lap"],
            overall_age["mean_residual"],
            color="#111111",
            linewidth=1.7,
            label="Overall mean residual",
        )

    for comp in sorted(set(by_age["compound"]) - {"ALL"}):
        sub_age = by_age.loc[by_age["compound"] == comp].sort_values("tyre_age_on_lap")
        color = COMPOUND_COLORS.get(comp, "#1f77b4")
        ax_mean.plot(
            sub_age["tyre_age_on_lap"],
            sub_age["mean_residual"],
            color=color,
            marker="o",
            markersize=3.8,
            linewidth=1.6,
            label=f"{comp} mean residual",
        )

    for ax in (ax_scatter, ax_mean):
        ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.2, label="Zero residual (0 s)")
        ax.set_xlabel("Tyre age on lap (laps)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=8.5)

    ax_scatter.set_title("Model D Residuals vs Tyre Age (All Observations)")
    ax_scatter.set_ylabel("Residual: observed - fitted (seconds)")
    ax_mean.set_title("Mean Residual by Tyre Age & Compound")
    ax_mean.set_ylabel("Mean residual (seconds)")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_model_d_residuals_vs_lap_number(
    residuals_df: pd.DataFrame,
    lap_report: ResidualsVsLapNumberReport,
    output_path: Path,
) -> Path:
    """Plot residuals vs race lap number with per-lap mean and +/- 1 SD envelope."""
    _ensure_parent_dir(output_path)
    fig, ax = plt.subplots(figsize=(10, 5.5))

    if not residuals_df.empty:
        for comp in sorted(residuals_df["compound"].dropna().astype(str).unique().tolist()):
            sub = residuals_df.loc[residuals_df["compound"].astype(str) == comp]
            color = COMPOUND_COLORS.get(comp, "#1f77b4")
            ax.scatter(
                sub["lap_number"],
                sub["residual"],
                color=color,
                alpha=0.45,
                s=20,
                edgecolors="none",
                label=f"{comp} (n={len(sub)})",
            )

    by_lap = lap_report.by_lap_summary.sort_values("lap_number")
    if len(by_lap) >= 2:
        laps = by_lap["lap_number"].to_numpy(dtype=float)
        means = by_lap["mean_residual"].to_numpy(dtype=float)
        stds = by_lap["std_residual"].fillna(0.0).to_numpy(dtype=float)
        ax.plot(laps, means, color="#111111", linewidth=1.6, label="Mean residual per lap")
        ax.fill_between(
            laps,
            means - stds,
            means + stds,
            color="#333333",
            alpha=0.14,
            label="+/- 1 SD across drivers",
        )

    ax.axhline(0.0, color="#444444", linestyle="--", linewidth=1.3, label="Zero residual (0 s)")
    ax.set_title("Model D Residuals vs Race Lap Number")
    ax.set_xlabel("Race lap number (laps)")
    ax.set_ylabel("Residual: observed - fitted (seconds)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
