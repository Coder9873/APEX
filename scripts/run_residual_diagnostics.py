"""Run dedicated residual diagnostics on pooled Model D (2024 Bahrain GP)."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

# Ensure `src/` is on sys.path so `apex.*` imports resolve when run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from apex.models.pooled_models import (  # noqa: E402
    fit_ols_with_cluster_se,
    prepare_pooled_modelling_dataset,
)
from apex.models.residual_diagnostics import (  # noqa: E402
    plot_model_d_residuals_vs_fitted,
    plot_model_d_residuals_vs_lap_number,
    plot_model_d_residuals_vs_tyre_age,
    plot_residual_histogram,
    run_model_d_residual_diagnostics,
)

INPUT_DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "2024_bahrain_race_laps_stint_enriched.parquet"
)
FIGURES_DIR = PROJECT_ROOT / "data" / "processed" / "figures"

HISTOGRAM_PNG = FIGURES_DIR / "model_d_residual_histogram.png"
VS_FITTED_PNG = FIGURES_DIR / "model_d_residuals_vs_fitted.png"
VS_TYRE_AGE_PNG = FIGURES_DIR / "model_d_residuals_vs_tyre_age.png"
VS_LAP_NUMBER_PNG = FIGURES_DIR / "model_d_residuals_vs_lap_number.png"


def main() -> int:
    """Fit existing Model D, execute dedicated residual diagnostics, and save plots."""
    print("APEX - Model D Dedicated Residual Diagnostics (Bahrain GP)")
    print("=" * 64)
    print(f"Input dataset: {INPUT_DATASET_PATH}")

    if not INPUT_DATASET_PATH.exists():
        print(f"Error: input dataset not found at {INPUT_DATASET_PATH}")
        return 1

    try:
        raw_df = pd.read_parquet(INPUT_DATASET_PATH)
    except (ImportError, OSError, ValueError, TypeError) as exc:
        print(f"Error loading input dataset: {exc}")
        return 1

    try:
        prepared = prepare_pooled_modelling_dataset(raw_df)
        model_d_fit = fit_ols_with_cluster_se(prepared, "Model D")
        report = run_model_d_residual_diagnostics(prepared, model_d_fit)
    except ValueError as exc:
        print(f"Residual diagnostics error: {exc}")
        return 1

    rep = prepared.report
    print(
        f"Prepared common dataset: {rep.final_rows} rows "
        f"(excluded {rep.total_excluded} of {rep.original_rows}), "
        f"drivers={rep.driver_count}, stint_clusters={rep.cluster_count}, "
        f"ref_compound={rep.reference_compound}, ref_driver={rep.reference_driver}"
    )
    print(f"Model D formula: {model_d_fit.formula_description}")
    print(
        f"Model D fit: R^2={model_d_fit.metrics.r_squared:.4f}, "
        f"adj_R^2={model_d_fit.metrics.adj_r_squared:.4f}, "
        f"RMSE={model_d_fit.metrics.rmse:.4f} s, MAE={model_d_fit.metrics.mae:.4f} s"
    )

    print("\n--- 1. Residual Distribution ---")
    for key, val in report.distribution.stats_summary.items():
        print(f"  {key}: {val:.6f}")
    print(
        f"  IQR fences ({report.distribution.iqr_multiplier}x IQR): "
        f"[{report.distribution.lower_iqr_fence:.4f}, {report.distribution.upper_iqr_fence:.4f}] s"
    )
    if not report.distribution.unusually_large_residuals.empty:
        print("  Top 10 unusually large residuals (retained, not removed):")
        print(
            report.distribution.unusually_large_residuals.head(10)[
                [
                    "driver_number",
                    "stint_number",
                    "lap_number",
                    "compound",
                    "tyre_age_on_lap",
                    "lap_duration",
                    "fitted_duration",
                    "residual",
                    "z_score",
                    "flag_reasons",
                ]
            ]
            .round(4)
            .to_string(index=False)
        )

    print("\n--- 2. Residuals vs Fitted Values ---")
    for key, val in report.vs_fitted.diagnostics.items():
        print(f"  {key}: {val:.6f}")
    print(report.vs_fitted.binned_summary.round(4).to_string(index=False))

    print("\n--- 3. Residuals vs Tyre Age (Curvature & Adequacy Checks) ---")
    print("All observations:")
    print(report.vs_tyre_age.curvature_summary.round(5).to_string(index=False))
    print("\nDescriptive breakdown excluding Lap 1 (Model D unchanged):")
    print(report.vs_tyre_age.non_lap_one_curvature_summary.round(5).to_string(index=False))

    print("\n--- 4. Residuals vs Race Lap Number (Descriptive Only) ---")
    for key, val in report.vs_lap_number.diagnostics.items():
        print(f"  {key}: {val:.6f}")
    print(report.vs_lap_number.by_segment_summary.round(4).to_string(index=False))

    try:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        plot_residual_histogram(report.residuals_df, report.distribution, HISTOGRAM_PNG)
        plot_model_d_residuals_vs_fitted(report.residuals_df, report.vs_fitted, VS_FITTED_PNG)
        plot_model_d_residuals_vs_tyre_age(report.residuals_df, report.vs_tyre_age, VS_TYRE_AGE_PNG)
        plot_model_d_residuals_vs_lap_number(
            report.residuals_df, report.vs_lap_number, VS_LAP_NUMBER_PNG
        )
    except OSError as exc:
        print(f"Error writing diagnostic figures: {exc}")
        return 1

    print("\nSaved diagnostic figures:")
    for path in (HISTOGRAM_PNG, VS_FITTED_PNG, VS_TYRE_AGE_PNG, VS_LAP_NUMBER_PNG):
        print(f"  {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
