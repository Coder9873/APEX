"""Run diagnostic investigation on 2024 Bahrain GP within-stint OLS results."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

# Ensure `src/` is on sys.path so `apex.*` imports resolve when run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from apex.models.within_stint_diagnostics import (  # noqa: E402
    investigate_extreme_soft_stint,
    investigate_race_progress,
    investigate_soft_stint_slopes,
    plot_extreme_soft_stint_trend,
    plot_lap_time_by_race_progress,
    plot_most_negative_soft_stints,
)

STINT_RESULTS_PATH = PROJECT_ROOT / "data" / "processed" / "within_stint_degradation.csv"
ENRICHED_LAPS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "2024_bahrain_race_laps_stint_enriched.parquet"
)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROCESSED_DIR / "figures"

EXTREME_OBS_CSV = PROCESSED_DIR / "extreme_soft_stint_observations.csv"
SOFT_SLOPES_CSV = PROCESSED_DIR / "soft_stint_slope_investigation.csv"
RACE_PROGRESS_CSV = PROCESSED_DIR / "race_progress_summary.csv"

EXTREME_TREND_PNG = FIGURES_DIR / "extreme_soft_stint_trend.png"
MOST_NEG_SOFT_PNG = FIGURES_DIR / "most_negative_soft_stints.png"
RACE_PROGRESS_PNG = FIGURES_DIR / "lap_time_by_race_progress.png"


def main() -> int:
    """Execute Tasks 1-3 diagnostics, save CSVs/plots, and print findings."""
    print("APEX - Within-Stint Diagnostic Investigation")
    print("=" * 55)

    for path in (STINT_RESULTS_PATH, ENRICHED_LAPS_PATH):
        if not path.exists():
            print(f"Error: required input file not found at {path}")
            return 1

    try:
        stint_results_df = pd.read_csv(STINT_RESULTS_PATH)
        laps_df = pd.read_parquet(ENRICHED_LAPS_PATH)
    except (ImportError, OSError, ValueError, TypeError) as exc:
        print(f"Error loading input data: {exc}")
        return 1

    try:
        extreme = investigate_extreme_soft_stint(stint_results_df, laps_df)
        soft_inv = investigate_soft_stint_slopes(stint_results_df, laps_df)
        race_prog = investigate_race_progress(laps_df)
    except ValueError as exc:
        print(f"Diagnostic analysis error: {exc}")
        return 1

    try:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

        extreme.observations.to_csv(EXTREME_OBS_CSV, index=False)
        soft_inv.sorted_soft_stints.to_csv(SOFT_SLOPES_CSV, index=False)
        race_prog.segment_summary.to_csv(RACE_PROGRESS_CSV, index=False)

        plot_extreme_soft_stint_trend(extreme, EXTREME_TREND_PNG)
        plot_most_negative_soft_stints(
            soft_inv.most_negative_stints,
            laps_df,
            MOST_NEG_SOFT_PNG,
        )
        plot_lap_time_by_race_progress(race_prog, RACE_PROGRESS_PNG)
    except (OSError, ValueError) as exc:
        print(f"Error writing diagnostic outputs: {exc}")
        return 1

    # --- Task 1 Report ---
    print("\n[Task 1] Extreme Negative SOFT Stint")
    print(f"  Driver / Stint:       Driver {extreme.driver_number}, Stint {extreme.stint_number}")
    print(f"  Compound:             {extreme.compound}")
    print(f"  Valid lap count:      {extreme.lap_count}")
    print(f"  Tyre-age range:       {extreme.min_tyre_age} to {extreme.max_tyre_age} laps")
    print(f"  Race-lap range:       {extreme.min_race_lap} to {extreme.max_race_lap}")
    print(
        f"  Lap duration stats:   min={extreme.min_lap_duration:.3f}s, "
        f"max={extreme.max_lap_duration:.3f}s, mean={extreme.mean_lap_duration:.3f}s, "
        f"median={extreme.median_lap_duration:.3f}s"
    )
    print(
        f"  Original OLS fit:     slope={extreme.slope_seconds_per_lap:+.4f} s/lap, "
        f"R^2={extreme.r_squared:.4f}"
    )
    print("\n  Lap-level observations:")
    print(extreme.observations.to_string(index=False))

    # --- Task 2 Report ---
    print("\n[Task 2] Eligible SOFT Stint Slopes")
    print(f"  Total eligible SOFT stints: {soft_inv.total_soft_stints}")
    print(
        f"  Thresholded (|slope| <= {soft_inv.near_zero_threshold:.2f}): "
        f"positive={soft_inv.positive_count}, negative={soft_inv.negative_count}, "
        f"approx_zero={soft_inv.near_zero_count}"
    )
    print(
        f"  Strict sign counts:         "
        f"positive={soft_inv.strict_positive_count}, negative={soft_inv.strict_negative_count}, "
        f"exact_zero={soft_inv.strict_zero_count}"
    )
    stats_str = ", ".join(
        f"{k}={v:.4f}" if k != "count" else f"{k}={int(v)}"
        for k, v in soft_inv.slope_stats.items()
    )
    print(f"  Slope distribution:         {stats_str}")
    print("\n  Five most negative SOFT stints:")
    top5_cols = [
        c
        for c in (
            "driver_number",
            "stint_number",
            "lap_count",
            "min_tyre_age",
            "max_tyre_age",
            "min_race_lap",
            "max_race_lap",
            "slope_seconds_per_lap",
            "r_squared",
        )
        if c in soft_inv.most_negative_stints.columns
    ]
    print(soft_inv.most_negative_stints[top5_cols].round(4).to_string(index=False))

    # --- Task 3 Report ---
    print("\n[Task 3] Race Progress & Collinearity Diagnostics")
    print("\n  Race-segment summary:")
    print(race_prog.segment_summary.round(3).to_string(index=False))

    print("\n  Linear trends against race lap number (per compound):")
    print(race_prog.compound_progress_trends.round(4).to_string(index=False))

    print(
        f"\n  Pooled corr(lap_number, tyre_age_on_lap): {race_prog.pooled_correlation:.4f}"
    )
    for comp, corr_val in sorted(race_prog.pooled_correlation_by_compound.items()):
        print(f"    {comp:<8} pooled corr: {corr_val:.4f}")

    stint_corrs = race_prog.within_stint_correlations["corr_race_lap_tyre_age"].dropna()
    exact_collinear = int((stint_corrs >= 0.999999).sum())
    print(
        f"  Within-stint corr(lap_number, tyre_age_on_lap): "
        f"min={stint_corrs.min():.6f}, median={stint_corrs.median():.6f}, "
        f"max={stint_corrs.max():.6f} "
        f"({exact_collinear}/{len(stint_corrs)} multi-lap stints have r >= 0.999999)"
    )

    print("\nSaved diagnostic outputs:")
    for out_path in (
        EXTREME_OBS_CSV,
        SOFT_SLOPES_CSV,
        RACE_PROGRESS_CSV,
        EXTREME_TREND_PNG,
        MOST_NEG_SOFT_PNG,
        RACE_PROGRESS_PNG,
    ):
        print(f"  {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
