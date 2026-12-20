"""Investigate Lap 1 influence and exclusion sensitivity for Model D (Bahrain GP)."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

# Ensure `src/` is on sys.path so `apex.*` imports resolve when run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from apex.models.pooled_diagnostics import (  # noqa: E402
    investigate_lap_one_influence,
    plot_lap_one_sensitivity_coefficients,
    run_lap_one_sensitivity_analysis,
)
from apex.models.pooled_models import (  # noqa: E402
    fit_ols_with_cluster_se,
    prepare_pooled_modelling_dataset,
)

INPUT_DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "2024_bahrain_race_laps_stint_enriched.parquet"
)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROCESSED_DIR / "figures"

LAP_ONE_INFLUENCE_CSV = PROCESSED_DIR / "lap_one_influence_investigation.csv"
LAP_ONE_DRIVER_SUMMARY_CSV = PROCESSED_DIR / "lap_one_driver_summary.csv"
LAP_ONE_SENSITIVITY_CSV = PROCESSED_DIR / "lap_one_sensitivity_comparison.csv"
LAP_ONE_SENSITIVITY_PNG = FIGURES_DIR / "lap_one_coefficient_sensitivity.png"


def main() -> int:
    """Run Lap 1 influence, driver summary, and sensitivity analysis on Bahrain data."""
    print("APEX - Day 6: Lap 1 Influence Investigation (Model D)")
    print("=" * 68)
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
    except ValueError as exc:
        print(f"Dataset preparation error: {exc}")
        return 1

    rep = prepared.report
    print(
        f"Prepared dataset: {rep.final_rows} rows (drivers={rep.driver_count}, "
        f"stint_clusters={rep.cluster_count}, ref_compound={rep.reference_compound}, "
        f"ref_driver={rep.reference_driver})"
    )

    model_d_fit = fit_ols_with_cluster_se(prepared, "Model D")

    # Task 1 & 2: Lap 1 observation extraction & driver summary
    lap1_inv = investigate_lap_one_influence(prepared, model_d_fit)
    print("\n--- Task 1: All Lap 1 Observations (Sorted by Cook's Distance Descending) ---")
    print(
        f"Lap 1 count: {len(lap1_inv.lap_one_observations)}; "
        f"flagged above screening thresholds: {len(lap1_inv.most_influential)} "
        f"(h>{lap1_inv.leverage_threshold:.4f}, |t|>{lap1_inv.studentised_threshold:.2f}, "
        f"D>{lap1_inv.cooks_threshold:.4f})"
    )
    print(
        lap1_inv.lap_one_observations[
            [
                "driver_number",
                "compound",
                "tyre_age_on_lap",
                "lap_duration",
                "fitted_duration",
                "residual",
                "leverage",
                "studentised_residual",
                "cooks_distance",
                "flag_reasons",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n--- Task 2: Lap 1 Residual Summary by Driver ---")
    print(f"Note: {lap1_inv.interpretation_note}")
    print(
        lap1_inv.driver_summary[
            [
                "driver_number",
                "observation_count",
                "compound",
                "tyre_age_on_lap",
                "mean_residual",
                "median_residual",
                "max_abs_residual",
                "max_cooks_distance",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    # Task 3: Sensitivity model excluding Lap 1
    sensitivity = run_lap_one_sensitivity_analysis(prepared, model_d_fit)
    print("\n--- Task 3: Sensitivity Model (Lap 1 Excluded vs Original Model D) ---")
    print(f"Note: {sensitivity.sensitivity_note}")
    print(
        "Unmodified Model D rank check without Lap 1: "
        f"rank={sensitivity.unmodified_no_lap1_rank.matrix_rank}/"
        f"{sensitivity.unmodified_no_lap1_rank.n_predictors}, "
        f"full_rank={sensitivity.unmodified_no_lap1_rank.is_full_rank}, "
        f"zero_var_cols={list(sensitivity.unmodified_no_lap1_rank.zero_variance_columns)}"
    )
    print(
        f"Sensitivity Model D (is_lap_one omitted): "
        f"n={sensitivity.no_lap1_fit.metrics.n_observations}, "
        f"clusters={sensitivity.no_lap1_fit.cluster_diagnostics.cluster_count}, "
        f"rank={sensitivity.no_lap1_fit.rank_diagnostics.matrix_rank}/"
        f"{sensitivity.no_lap1_fit.rank_diagnostics.n_predictors}, "
        f"full_rank={sensitivity.no_lap1_fit.rank_diagnostics.is_full_rank}, "
        f"reliable={sensitivity.no_lap1_fit.cluster_diagnostics.inference_reliable}"
    )

    comp = sensitivity.comparison_table
    key_comp = comp.loc[
        (comp["section"] == "model_metric")
        | (comp["section"] == "implied_slope")
        | (
            (comp["section"] == "coefficient")
            & (~comp["name"].str.startswith("driver_"))
        )
    ]
    print(
        key_comp[
            [
                "section",
                "name",
                "original_value",
                "original_cluster_se",
                "no_lap1_value",
                "no_lap1_cluster_se",
                "delta_value",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    # Task 4: Export CSVs and comparison plot
    try:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

        lap1_inv.lap_one_observations.to_csv(LAP_ONE_INFLUENCE_CSV, index=False)
        lap1_inv.driver_summary.to_csv(LAP_ONE_DRIVER_SUMMARY_CSV, index=False)
        sensitivity.comparison_table.to_csv(LAP_ONE_SENSITIVITY_CSV, index=False)
        plot_lap_one_sensitivity_coefficients(sensitivity, LAP_ONE_SENSITIVITY_PNG)
    except OSError as exc:
        print(f"Error writing Lap 1 investigation outputs: {exc}")
        return 1

    print("\nSaved outputs:")
    print(f"  {LAP_ONE_INFLUENCE_CSV}")
    print(f"  {LAP_ONE_DRIVER_SUMMARY_CSV}")
    print(f"  {LAP_ONE_SENSITIVITY_CSV}")
    print(f"  {LAP_ONE_SENSITIVITY_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
