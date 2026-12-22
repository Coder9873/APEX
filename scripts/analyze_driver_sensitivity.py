    """Run Leave-One-Driver-Out (LODO) robustness analysis on pooled Model D (Bahrain GP)."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

# Ensure `src/` is on sys.path so `apex.*` imports resolve when run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from apex.models.driver_sensitivity import (  # noqa: E402
    build_combined_sensitivity_summary,
    plot_lodo_compound_slopes,
    plot_lodo_soft_interaction_changes,
    run_leave_one_driver_out_sensitivity,
)
from apex.models.pooled_models import prepare_pooled_modelling_dataset  # noqa: E402

INPUT_DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "2024_bahrain_race_laps_stint_enriched.parquet"
)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROCESSED_DIR / "figures"

ORIG_CSV_PATH = PROCESSED_DIR / "driver_slope_sensitivity.csv"
NO_LAP1_CSV_PATH = PROCESSED_DIR / "driver_slope_sensitivity_no_lap1.csv"
SUMMARY_CSV_PATH = PROCESSED_DIR / "driver_sensitivity_summary.csv"

SLOPES_PNG_PATH = FIGURES_DIR / "driver_lodo_compound_slopes.png"
INTERACTION_PNG_PATH = FIGURES_DIR / "driver_lodo_soft_interaction_delta.png"


def main() -> int:
    """Execute Original and Lap 1-excluded LODO analyses and save CSVs/figures."""
    print("APEX - Day 8: Leave-One-Driver-Out (LODO) Robustness Analysis (Model D)")
    print("=" * 72)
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
        orig_result = run_leave_one_driver_out_sensitivity(
            prepared,
            exclude_lap_one=False,
            confidence_level=0.95,
        )
        no_lap1_result = run_leave_one_driver_out_sensitivity(
            prepared,
            exclude_lap_one=True,
            confidence_level=0.95,
        )
        combined_summary = build_combined_sensitivity_summary(orig_result, no_lap1_result)
    except ValueError as exc:
        print(f"Driver sensitivity error: {exc}")
        return 1

    for label, res in (
        ("Original Model D (All Observations)", orig_result),
        ("Sensitivity Model D (Lap 1 Excluded; is_lap_one omitted)", no_lap1_result),
    ):
        b = res.baseline_row
        print(f"\n--- {label} ---")
        print(
            f"Baseline: n={b['n_observations']}, drivers={b['remaining_drivers']}, "
            f"clusters={b['driver_stint_clusters']}, rank={b['matrix_rank']}/{b['n_predictors']}, "
            f"reliable={b['inference_reliable']}"
        )
        print(
            f"  HARD slope={b['hard_slope']:.6f} (SE={b['hard_se']:.6f}), "
            f"SOFT slope={b['soft_slope']:.6f} (SE={b['soft_se']:.6f}), "
            f"SOFT inter={b['soft_interaction_estimate']:+.6f} (p={b['soft_interaction_p_value']:.4f})"
        )
        display_cols = [
            "excluded_driver",
            "status",
            "n_observations",
            "driver_stint_clusters",
            "hard_slope",
            "delta_hard_slope",
            "soft_slope",
            "delta_soft_slope",
            "soft_interaction_estimate",
            "soft_interaction_p_value",
            "is_full_rank",
            "inference_reliable",
        ]
        print(res.iterations[display_cols].round(5).to_string(index=False))

    print("\n--- Combined Summary (Separate Dataset Versions) ---")
    print(
        combined_summary[
            [
                "model_version",
                "metric",
                "baseline_value",
                "min_value",
                "max_value",
                "range_value",
                "std_value",
                "max_abs_delta",
                "most_influential_driver",
                "n_interaction_p_lt_0_05",
                "n_failed_or_rank_deficient",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )

    try:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

        orig_result.iterations.to_csv(ORIG_CSV_PATH, index=False)
        no_lap1_result.iterations.to_csv(NO_LAP1_CSV_PATH, index=False)
        combined_summary.to_csv(SUMMARY_CSV_PATH, index=False)

        plot_lodo_compound_slopes(orig_result, no_lap1_result, SLOPES_PNG_PATH)
        plot_lodo_soft_interaction_changes(orig_result, no_lap1_result, INTERACTION_PNG_PATH)
    except OSError as exc:
        print(f"Error writing outputs: {exc}")
        return 1

    print("\nSaved CSV outputs:")
    for path in (ORIG_CSV_PATH, NO_LAP1_CSV_PATH, SUMMARY_CSV_PATH):
        print(f"  {path}")

    print("\nSaved figure outputs:")
    for path in (SLOPES_PNG_PATH, INTERACTION_PNG_PATH):
        print(f"  {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
