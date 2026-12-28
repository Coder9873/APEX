"""Leave-One-Driver-Out (LODO) robustness analysis for pooled Model D.

Evaluates whether compound-specific tyre-age slope estimates (HARD and SOFT)
and the SOFT interaction term are disproportionately influenced by individual
drivers, reusing existing APEX preparation, fitting, and full-covariance
uncertainty modules without altering Model D or any input dataset.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from apex.models.pooled_diagnostics import (
    _ensure_parent_dir,
    _fit_model_d_omitting_lap_one_indicator,
)
from apex.models.pooled_models import (
    ModelFitResult,
    PreparedModellingDataset,
    fit_ols_with_cluster_se,
    prepare_pooled_modelling_dataset,
)
from apex.models.slope_uncertainty import compute_compound_tyre_age_slopes
from apex.models.within_stint import COMPOUND_COLORS, STINT_CLUSTER_KEY_COLUMNS


# ---------------------------------------------------------------------------
# Data Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DriverSensitivityResult:
    """Results of a Leave-One-Driver-Out sensitivity run for one Model D variant."""

    model_version: str
    exclude_lap_one: bool
    baseline_row: dict[str, object]
    iterations: pd.DataFrame
    summary: pd.DataFrame
    baseline_prepared: PreparedModellingDataset
    baseline_fit: ModelFitResult


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _extract_slope_and_interaction(
    slopes_df: pd.DataFrame,
    fit: ModelFitResult,
) -> dict[str, float]:
    """Pull HARD slope, SOFT slope, and SOFT interaction stats cleanly."""
    slope_map = slopes_df.set_index("compound")
    hard_slope = float(slope_map.loc["HARD", "slope"]) if "HARD" in slope_map.index else float("nan")
    hard_se = float(slope_map.loc["HARD", "std_error"]) if "HARD" in slope_map.index else float("nan")
    soft_slope = float(slope_map.loc["SOFT", "slope"]) if "SOFT" in slope_map.index else float("nan")
    soft_se = float(slope_map.loc["SOFT", "std_error"]) if "SOFT" in slope_map.index else float("nan")

    coefs = fit.coefficients.set_index("term")
    if "compound_SOFT_x_tyre_age" in coefs.index:
        inter_est = float(coefs.loc["compound_SOFT_x_tyre_age", "estimate"])
        inter_se = float(coefs.loc["compound_SOFT_x_tyre_age", "cluster_se"])
        inter_p = float(coefs.loc["compound_SOFT_x_tyre_age", "cluster_p"])
    else:
        inter_est = float("nan")
        inter_se = float("nan")
        inter_p = float("nan")

    return {
        "hard_slope": hard_slope,
        "hard_se": hard_se,
        "soft_slope": soft_slope,
        "soft_se": soft_se,
        "soft_interaction_estimate": inter_est,
        "soft_interaction_se": inter_se,
        "soft_interaction_p_value": inter_p,
    }


def _summarize_lodo_iterations(
    model_version: str,
    exclude_lap_one: bool,
    baseline_row: dict[str, object],
    iterations_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build descriptive summary metrics across LODO iterations for one dataset variant."""
    n_iter = int(len(iterations_df))
    n_ok = int((iterations_df["status"] == "ok").sum()) if n_iter else 0
    n_bad = n_iter - n_ok
    n_rel = int(iterations_df["inference_reliable"].fillna(False).sum()) if n_iter else 0

    p_col = pd.to_numeric(iterations_df["soft_interaction_p_value"], errors="coerce")
    valid_p = p_col.dropna()
    n_p_sig = int((valid_p < 0.05).sum()) if not valid_p.empty else 0
    min_p = float(valid_p.min()) if not valid_p.empty else float("nan")
    max_p = float(valid_p.max()) if not valid_p.empty else float("nan")

    metric_specs = (
        ("hard_slope", "delta_hard_slope"),
        ("soft_slope", "delta_soft_slope"),
        ("soft_interaction_estimate", "delta_soft_interaction"),
        ("soft_interaction_p_value", None),
    )

    rows: list[dict[str, object]] = []
    for metric_col, delta_col in metric_specs:
        base_val = float(baseline_row.get(metric_col, float("nan")))
        vals = pd.to_numeric(iterations_df[metric_col], errors="coerce")
        valid_vals = vals.dropna()

        if valid_vals.empty:
            rows.append(
                {
                    "model_version": model_version,
                    "exclude_lap_one": exclude_lap_one,
                    "metric": metric_col,
                    "baseline_value": base_val,
                    "n_iterations": n_iter,
                    "n_ok": n_ok,
                    "n_failed_or_rank_deficient": n_bad,
                    "n_reliable": n_rel,
                    "min_value": float("nan"),
                    "max_value": float("nan"),
                    "range_value": float("nan"),
                    "mean_value": float("nan"),
                    "median_value": float("nan"),
                    "std_value": float("nan"),
                    "max_abs_delta": float("nan"),
                    "most_influential_driver": float("nan"),
                    "value_without_most_influential": float("nan"),
                    "n_interaction_p_lt_0_05": n_p_sig,
                    "min_interaction_p": min_p,
                    "max_interaction_p": max_p,
                }
            )
            continue

        if delta_col is not None:
            deltas = pd.to_numeric(iterations_df[delta_col], errors="coerce")
        else:
            deltas = vals - base_val
        abs_deltas = deltas.abs()
        max_idx = abs_deltas.idxmax()
        most_drv = int(iterations_df.loc[max_idx, "excluded_driver"])
        val_most = float(vals.loc[max_idx])
        max_abs_d = float(abs_deltas.loc[max_idx])

        rows.append(
            {
                "model_version": model_version,
                "exclude_lap_one": exclude_lap_one,
                "metric": metric_col,
                "baseline_value": base_val,
                "n_iterations": n_iter,
                "n_ok": n_ok,
                "n_failed_or_rank_deficient": n_bad,
                "n_reliable": n_rel,
                "min_value": float(valid_vals.min()),
                "max_value": float(valid_vals.max()),
                "range_value": float(valid_vals.max() - valid_vals.min()),
                "mean_value": float(valid_vals.mean()),
                "median_value": float(valid_vals.median()),
                "std_value": float(valid_vals.std(ddof=1)) if len(valid_vals) >= 2 else float("nan"),
                "max_abs_delta": max_abs_d,
                "most_influential_driver": most_drv,
                "value_without_most_influential": val_most,
                "n_interaction_p_lt_0_05": n_p_sig,
                "min_interaction_p": min_p,
                "max_interaction_p": max_p,
            }
        )

    return pd.DataFrame(rows)


def _pct_change(delta: float, baseline: float) -> float:
    if not np.isfinite(delta) or not np.isfinite(baseline) or abs(baseline) <= 1e-12:
        return float("nan")
    return float(100.0 * delta / abs(baseline))


# ---------------------------------------------------------------------------
# Core Leave-One-Driver-Out Analysis
# ---------------------------------------------------------------------------


def run_leave_one_driver_out_sensitivity(
    data: pd.DataFrame | PreparedModellingDataset,
    *,
    exclude_lap_one: bool = False,
    confidence_level: float = 0.95,
    model_version: str | None = None,
    fit_func: Callable[[PreparedModellingDataset], ModelFitResult] | None = None,
) -> DriverSensitivityResult:
    """Run Leave-One-Driver-Out (LODO) robustness checks on pooled Model D.

    When ``exclude_lap_one=True``, Lap 1 observations are removed prior to both
    baseline and LODO refits and the constant-zero ``is_lap_one`` indicator is
    omitted via the existing sensitivity-model helper. Failed or rank-deficient
    iterations are recorded explicitly and never silently discarded.
    """
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie strictly between 0 and 1.")

    if isinstance(data, PreparedModellingDataset):
        base_source_df = data.data.copy()
        already_prepared = True
        default_ref_compound = data.report.reference_compound
        default_ref_driver = data.report.reference_driver
    elif isinstance(data, pd.DataFrame):
        base_source_df = data.copy()
        already_prepared = False
        default_ref_compound = None
        default_ref_driver = None
    else:
        raise TypeError(
            f"Expected DataFrame or PreparedModellingDataset, got {type(data).__name__}."
        )

    if base_source_df.empty:
        raise ValueError("Input dataset is empty; cannot run LODO sensitivity analysis.")

    resolved_version = model_version or (
        "Model D (Lap 1 Excluded)" if exclude_lap_one else "Original Model D"
    )

    if exclude_lap_one:
        # Prepare first (when raw) so lap_number is reliably numeric before filtering.
        initial_prep = prepare_pooled_modelling_dataset(
            base_source_df,
            reference_compound=default_ref_compound,
            reference_driver=default_ref_driver,
            exclude_pit_laps=not already_prepared,
        )
        filtered_df = initial_prep.data.loc[initial_prep.data["lap_number"] != 1].copy()
        if filtered_df.empty:
            raise ValueError("Excluding Lap 1 leaves zero observations.")
        present_drvs = set(int(d) for d in filtered_df["driver_number"].unique().tolist())
        ref_drv = (
            initial_prep.report.reference_driver
            if initial_prep.report.reference_driver in present_drvs
            else sorted(present_drvs)[0]
        )
        present_comps = {str(c).strip().upper() for c in filtered_df["compound"].unique().tolist()}
        ref_comp = (
            initial_prep.report.reference_compound
            if initial_prep.report.reference_compound in present_comps
            else None
        )
        baseline_prepared = prepare_pooled_modelling_dataset(
            filtered_df,
            reference_compound=ref_comp,
            reference_driver=ref_drv,
            exclude_pit_laps=False,
        )
    else:
        baseline_prepared = prepare_pooled_modelling_dataset(
            base_source_df,
            reference_compound=default_ref_compound,
            reference_driver=default_ref_driver,
            exclude_pit_laps=not already_prepared,
        )

    def _default_fit(prep: PreparedModellingDataset) -> ModelFitResult:
        if exclude_lap_one:
            return _fit_model_d_omitting_lap_one_indicator(prep)
        return fit_ols_with_cluster_se(prep, "Model D")

    active_fit_func = fit_func if fit_func is not None else _default_fit

    # Step 1: Fit baseline Model D using all available drivers for this variant.
    baseline_fit = active_fit_func(baseline_prepared)
    if not baseline_fit.rank_diagnostics.is_full_rank:
        raise ValueError(
            f"Baseline {resolved_version!r} is rank-deficient "
            f"(rank={baseline_fit.rank_diagnostics.matrix_rank}/"
            f"{baseline_fit.rank_diagnostics.n_predictors}); cannot establish baseline."
        )

    baseline_slopes_df = compute_compound_tyre_age_slopes(
        baseline_prepared,
        baseline_fit,
        model_version=resolved_version,
        omit_is_lap_one=exclude_lap_one,
        confidence_level=confidence_level,
    )
    base_metrics = _extract_slope_and_interaction(baseline_slopes_df, baseline_fit)
    baseline_row: dict[str, object] = {
        "model_version": resolved_version,
        "exclude_lap_one": exclude_lap_one,
        "n_observations": int(baseline_fit.metrics.n_observations),
        "remaining_drivers": int(baseline_prepared.report.driver_count),
        "driver_stint_clusters": int(baseline_fit.cluster_diagnostics.cluster_count),
        "matrix_rank": int(baseline_fit.rank_diagnostics.matrix_rank),
        "n_predictors": int(baseline_fit.rank_diagnostics.n_predictors),
        "is_full_rank": bool(baseline_fit.rank_diagnostics.is_full_rank),
        "inference_reliable": bool(baseline_fit.cluster_diagnostics.inference_reliable),
        "reference_driver_used": int(baseline_prepared.report.reference_driver),
        **base_metrics,
    }

    # Step 2-6: Iterate through every unique driver and refit after removing them.
    base_df = baseline_prepared.data
    unique_drivers = sorted(int(d) for d in base_df["driver_number"].unique().tolist())
    base_hard = base_metrics["hard_slope"]
    base_soft = base_metrics["soft_slope"]
    base_inter = base_metrics["soft_interaction_estimate"]

    iter_rows: list[dict[str, object]] = []
    for drv in unique_drivers:
        sub_df = base_df.loc[base_df["driver_number"] != drv].copy()
        rem_drivers = sorted(int(d) for d in sub_df["driver_number"].unique().tolist())
        rem_comps = {str(c).strip().upper() for c in sub_df["compound"].unique().tolist()}

        ref_drv_used = (
            baseline_prepared.report.reference_driver
            if baseline_prepared.report.reference_driver in rem_drivers
            else (rem_drivers[0] if rem_drivers else None)
        )
        ref_comp_used = (
            baseline_prepared.report.reference_compound
            if baseline_prepared.report.reference_compound in rem_comps
            else None
        )

        # Default failure template ensures every iteration is recorded explicitly.
        row: dict[str, object] = {
            "model_version": resolved_version,
            "excluded_driver": int(drv),
            "status": "failed",
            "error_message": "",
            "n_observations": int(len(sub_df)),
            "remaining_drivers": int(len(rem_drivers)),
            "driver_stint_clusters": int(
                sub_df.groupby(list(STINT_CLUSTER_KEY_COLUMNS), sort=False).ngroups
            )
            if not sub_df.empty
            else 0,
            "matrix_rank": float("nan"),
            "n_predictors": float("nan"),
            "is_full_rank": False,
            "inference_reliable": False,
            "hard_slope": float("nan"),
            "hard_se": float("nan"),
            "soft_slope": float("nan"),
            "soft_se": float("nan"),
            "soft_interaction_estimate": float("nan"),
            "soft_interaction_se": float("nan"),
            "soft_interaction_p_value": float("nan"),
            "delta_hard_slope": float("nan"),
            "delta_soft_slope": float("nan"),
            "delta_soft_interaction": float("nan"),
            "pct_change_hard_slope": float("nan"),
            "pct_change_soft_slope": float("nan"),
            "baseline_hard_slope": base_hard,
            "baseline_soft_slope": base_soft,
            "baseline_soft_interaction": base_inter,
            "reference_driver_used": ref_drv_used if ref_drv_used is not None else float("nan"),
        }

        if sub_df.empty or len(rem_drivers) < 1:
            row["error_message"] = "No remaining observations after driver exclusion."
            iter_rows.append(row)
            continue

        try:
            iter_prep = prepare_pooled_modelling_dataset(
                sub_df,
                reference_compound=ref_comp_used,
                reference_driver=ref_drv_used,
                exclude_pit_laps=False,
            )
            iter_fit = active_fit_func(iter_prep)
            row["n_observations"] = int(iter_fit.metrics.n_observations)
            row["remaining_drivers"] = int(iter_prep.report.driver_count)
            row["driver_stint_clusters"] = int(iter_fit.cluster_diagnostics.cluster_count)
            row["matrix_rank"] = int(iter_fit.rank_diagnostics.matrix_rank)
            row["n_predictors"] = int(iter_fit.rank_diagnostics.n_predictors)
            row["is_full_rank"] = bool(iter_fit.rank_diagnostics.is_full_rank)
            row["inference_reliable"] = bool(iter_fit.cluster_diagnostics.inference_reliable)

            if not iter_fit.rank_diagnostics.is_full_rank:
                row["status"] = "rank_deficient"
                dep = list(iter_fit.rank_diagnostics.dependent_columns)
                zero_v = list(iter_fit.rank_diagnostics.zero_variance_columns)
                row["error_message"] = (
                    f"Rank-deficient ({iter_fit.rank_diagnostics.matrix_rank}/"
                    f"{iter_fit.rank_diagnostics.n_predictors}); "
                    f"zero_variance={zero_v}, dependent={dep}"
                )
                iter_rows.append(row)
                continue

            slopes_df = compute_compound_tyre_age_slopes(
                iter_prep,
                iter_fit,
                model_version=resolved_version,
                omit_is_lap_one=exclude_lap_one,
                confidence_level=confidence_level,
            )
            m = _extract_slope_and_interaction(slopes_df, iter_fit)
            d_hard = float(m["hard_slope"] - base_hard)
            d_soft = float(m["soft_slope"] - base_soft)
            d_inter = float(m["soft_interaction_estimate"] - base_inter)

            row.update(
                {
                    "status": "ok",
                    "error_message": "",
                    **m,
                    "delta_hard_slope": d_hard,
                    "delta_soft_slope": d_soft,
                    "delta_soft_interaction": d_inter,
                    "pct_change_hard_slope": _pct_change(d_hard, base_hard),
                    "pct_change_soft_slope": _pct_change(d_soft, base_soft),
                }
            )
        except (ValueError, np.linalg.LinAlgError, KeyError, RuntimeError) as exc:
            row["status"] = "failed"
            row["error_message"] = str(exc)
            row["is_full_rank"] = False
            row["inference_reliable"] = False

        iter_rows.append(row)

    iterations_df = pd.DataFrame(iter_rows).sort_values("excluded_driver").reset_index(drop=True)
    summary_df = _summarize_lodo_iterations(
        resolved_version,
        exclude_lap_one,
        baseline_row,
        iterations_df,
    )

    return DriverSensitivityResult(
        model_version=resolved_version,
        exclude_lap_one=exclude_lap_one,
        baseline_row=baseline_row,
        iterations=iterations_df,
        summary=summary_df,
        baseline_prepared=baseline_prepared,
        baseline_fit=baseline_fit,
    )


def build_combined_sensitivity_summary(
    original_result: DriverSensitivityResult,
    no_lap1_result: DriverSensitivityResult,
) -> pd.DataFrame:
    """Stack Original and Lap 1-excluded LODO summaries with explicit dataset labels."""
    return pd.concat([original_result.summary, no_lap1_result.summary], ignore_index=True)


# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------


def plot_lodo_compound_slopes(
    original_result: DriverSensitivityResult,
    no_lap1_result: DriverSensitivityResult,
    output_path: Path,
) -> Path:
    """Plot HARD and SOFT implied tyre-age slopes across driver exclusions."""
    _ensure_parent_dir(output_path)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)

    panels = (
        (axes[0], original_result),
        (axes[1], no_lap1_result),
    )

    hard_color = COMPOUND_COLORS.get("HARD", "#1f77b4")
    soft_color = COMPOUND_COLORS.get("SOFT", "#d62728")

    for ax, res in panels:
        df = res.iterations.sort_values("excluded_driver").reset_index(drop=True)
        x = np.arange(len(df))
        labels = [str(int(d)) for d in df["excluded_driver"]]

        base_hard = float(res.baseline_row["hard_slope"])
        base_soft = float(res.baseline_row["soft_slope"])
        base_hard_se = float(res.baseline_row["hard_se"])
        base_soft_se = float(res.baseline_row["soft_se"])

        # Plot baseline lines and subtle +/- 1 baseline CR1 SE reference bands.
        ax.axhline(
            base_hard,
            color=hard_color,
            linestyle="--",
            linewidth=1.3,
            label=f"Baseline HARD ({base_hard:.4f})",
        )
        ax.axhspan(
            base_hard - base_hard_se,
            base_hard + base_hard_se,
            color=hard_color,
            alpha=0.10,
        )
        ax.axhline(
            base_soft,
            color=soft_color,
            linestyle="--",
            linewidth=1.3,
            label=f"Baseline SOFT ({base_soft:.4f})",
        )
        ax.axhspan(
            base_soft - base_soft_se,
            base_soft + base_soft_se,
            color=soft_color,
            alpha=0.10,
        )

        ax.plot(
            x,
            df["hard_slope"],
            color=hard_color,
            marker="o",
            markersize=5,
            linewidth=1.2,
            label="HARD slope (LODO)",
        )
        ax.plot(
            x,
            df["soft_slope"],
            color=soft_color,
            marker="s",
            markersize=5,
            linewidth=1.2,
            label="SOFT slope (LODO)",
        )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel("Excluded driver number")
        ax.set_title(
            f"{res.model_version} (baseline n={res.baseline_row['n_observations']})",
            fontsize=10.5,
        )
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=8, loc="best")

    axes[0].set_ylabel("Implied tyre-age slope (s / tyre-age lap)")
    fig.suptitle(
        "Leave-One-Driver-Out Stability: HARD & SOFT Tyre-Age Slopes (Shaded: +/- 1 Baseline CR1 SE)",
        fontsize=11.5,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_lodo_soft_interaction_changes(
    original_result: DriverSensitivityResult,
    no_lap1_result: DriverSensitivityResult,
    output_path: Path,
) -> Path:
    """Plot change in SOFT interaction estimate (LODO - baseline) across driver exclusions."""
    _ensure_parent_dir(output_path)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)

    panels = (
        (axes[0], original_result, "#1f77b4"),
        (axes[1], no_lap1_result, "#D62728"),
    )

    for ax, res, bar_color in panels:
        df = res.iterations.sort_values("excluded_driver").reset_index(drop=True)
        x = np.arange(len(df))
        labels = [str(int(d)) for d in df["excluded_driver"]]
        deltas = pd.to_numeric(df["delta_soft_interaction"], errors="coerce").fillna(0.0)
        base_inter = float(res.baseline_row["soft_interaction_estimate"])

        ax.bar(x, deltas, color=bar_color, alpha=0.78, edgecolor="#ffffff", linewidth=0.5)
        ax.axhline(
            0.0,
            color="#111111",
            linestyle="--",
            linewidth=1.3,
            label=f"Baseline delta = 0 (beta = {base_inter:+.4f})",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlabel("Excluded driver number")
        ax.set_title(
            f"{res.model_version} (n={res.baseline_row['n_observations']})",
            fontsize=10.5,
        )
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=8.5)

    axes[0].set_ylabel("Change in SOFT x tyre_age estimate (s / lap)")
    fig.suptitle(
        "Change in SOFT x Tyre-Age Interaction Estimate Across Driver Exclusions",
        fontsize=11.5,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
