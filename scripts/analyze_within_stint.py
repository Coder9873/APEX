"""Run within-stint OLS tyre-performance analysis on the 2024 Bahrain GP dataset."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

# Ensure `src/` is on sys.path so `apex.*` imports resolve when run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from apex.models.within_stint import (  # noqa: E402
    DEFAULT_MIN_DISTINCT_AGES,
    DEFAULT_MIN_OBSERVATIONS,
    analyze_within_stint_performance,
    plot_representative_stint_trends,
    plot_within_stint_slopes_by_compound,
)

INPUT_DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "2024_bahrain_race_laps_stint_enriched.parquet"
)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROCESSED_DIR / "figures"

DEGRADATION_CSV_PATH = PROCESSED_DIR / "within_stint_degradation.csv"
EXCLUSIONS_CSV_PATH = PROCESSED_DIR / "within_stint_exclusions.csv"
COMPOUND_SLOPES_PNG = FIGURES_DIR / "within_stint_degradation_by_compound.png"
EXAMPLE_TRENDS_PNG = FIGURES_DIR / "within_stint_example_trends.png"


def main() -> int:
    """Load stint-enriched laps, fit per-stint OLS trends, and save CSVs and plots."""
    print("APEX - Within-Stint Tyre Performance Analysis")
    print("=" * 55)
    print(f"Input dataset: {INPUT_DATASET_PATH}")
    print(
        f"Eligibility thresholds: min_observations={DEFAULT_MIN_OBSERVATIONS}, "
        f"min_distinct_ages={DEFAULT_MIN_DISTINCT_AGES}"
    )

    if not INPUT_DATASET_PATH.exists():
        print(f"Error: input dataset not found at {INPUT_DATASET_PATH}")
        return 1

    try:
        laps_df = pd.read_parquet(INPUT_DATASET_PATH)
    except (ImportError, OSError, ValueError, TypeError) as exc:
        print(f"Error loading input dataset: {exc}")
        return 1

    try:
        result = analyze_within_stint_performance(
            laps_df,
            min_observations=DEFAULT_MIN_OBSERVATIONS,
            min_distinct_ages=DEFAULT_MIN_DISTINCT_AGES,
        )
    except ValueError as exc:
        print(f"Analysis error: {exc}")
        return 1

    try:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

        result.stint_results.to_csv(DEGRADATION_CSV_PATH, index=False)
        result.excluded_stints.to_csv(EXCLUSIONS_CSV_PATH, index=False)

        plot_within_stint_slopes_by_compound(result.stint_results, COMPOUND_SLOPES_PNG)
        representatives = plot_representative_stint_trends(
            result.stint_results,
            result.valid_observations,
            EXAMPLE_TRENDS_PNG,
        )
    except (OSError, ValueError) as exc:
        print(f"Error writing outputs: {exc}")
        return 1

    print("\nWithin-stint analysis summary:")
    print(f"  Input rows:               {len(laps_df)}")
    print(f"  Eligible stints fitted:   {len(result.stint_results)}")
    print(f"  Excluded stints recorded: {len(result.excluded_stints)}")

    if not result.stint_results.empty:
        print("\nSlope summary by compound (seconds per tyre-age lap):")
        compound_stats = (
            result.stint_results.groupby("compound", as_index=False)
            .agg(
                eligible_stints=("stint_number", "count"),
                median_slope=("slope_seconds_per_lap", "median"),
                mean_slope=("slope_seconds_per_lap", "mean"),
                min_slope=("slope_seconds_per_lap", "min"),
                max_slope=("slope_seconds_per_lap", "max"),
                median_r2=("r_squared", "median"),
            )
            .sort_values(by="compound")
        )
        print(compound_stats.round(4).to_string(index=False))

    if not result.excluded_stints.empty:
        print("\nExcluded stints:")
        print(result.excluded_stints.to_string(index=False))

    if not representatives.empty:
        print("\nRepresentative stints selected (closest to compound median slope):")
        rep_cols = [
            "driver_number",
            "stint_number",
            "compound",
            "lap_count",
            "slope_seconds_per_lap",
            "r_squared",
        ]
        print(representatives[rep_cols].round(4).to_string(index=False))

    print("\nInterpretation note:")
    print(
        "  Within-stint OLS slopes are exploratory associations only, not pure causal "
        "tyre-degradation estimates. Fuel burn, traffic, weather, track evolution, and "
        "driver pace management still influence observed lap times."
    )

    print("\nSaved outputs:")
    print(f"  {DEGRADATION_CSV_PATH}")
    print(f"  {EXCLUSIONS_CSV_PATH}")
    print(f"  {COMPOUND_SLOPES_PNG}")
    print(f"  {EXAMPLE_TRENDS_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
