"""Analyse compound-specific tyre-age slope uncertainty in pooled Model D (Bahrain GP)."""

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
from apex.models.slope_uncertainty import (  # noqa: E402
    compare_compound_slope_uncertainty,
    plot_compound_slope_uncertainty,
)

INPUT_DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "2024_bahrain_race_laps_stint_enriched.parquet"
)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROCESSED_DIR / "figures"

OUTPUT_CSV_PATH = PROCESSED_DIR / "compound_tyre_age_slope_uncertainty.csv"
OUTPUT_PNG_PATH = FIGURES_DIR / "compound_slope_uncertainty.png"


def main() -> int:
    """Compute HARD/SOFT tyre-age slope uncertainty for Original vs Lap 1-excluded Model D."""
    print("APEX - Compound-Specific Tyre-Age Slope Uncertainty (Model D)")
    print("=" * 66)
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
        orig_fit = fit_ols_with_cluster_se(prepared, "Model D")
        report = compare_compound_slope_uncertainty(prepared, orig_fit, confidence_level=0.95)
    except ValueError as exc:
        print(f"Uncertainty analysis error: {exc}")
        return 1

    print("\nImplied tyre-age slopes (driver-stint CR1 full covariance matrix, 95% t-CI):")
    cols = [
        "model_version",
        "compound",
        "n_observations",
        "compound_n_observations",
        "driver_stint_clusters",
        "degrees_of_freedom",
        "slope",
        "std_error",
        "cov_age_interaction",
        "corr_age_interaction",
        "naive_sum_se_invalid",
        "ci_lower",
        "ci_upper",
        "ci_width",
        "inference_reliable",
    ]
    print(report.comparison_table[cols].round(6).to_string(index=False))

    print("\nUncertainty change after Lap 1 exclusion (sensitivity check only):")
    print(report.change_summary.round(6).to_string(index=False))

    print("\nFormal interaction test (H0: SOFT slope == HARD slope; beta_SOFT_x_tyre_age == 0):")
    print(
        "Note: Do NOT interpret overlapping compound CIs as a formal equality test; "
        "use the interaction term test below."
    )
    print(report.interaction_test_summary.round(6).to_string(index=False))

    try:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        report.comparison_table.to_csv(OUTPUT_CSV_PATH, index=False)
        plot_compound_slope_uncertainty(report.comparison_table, OUTPUT_PNG_PATH)
    except OSError as exc:
        print(f"Error writing outputs: {exc}")
        return 1

    print("\nSaved outputs:")
    print(f"  {OUTPUT_CSV_PATH}")
    print(f"  {OUTPUT_PNG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
