"""Exploratory analysis of tyre age, compound, and lap performance (2024 Bahrain GP)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "2024_bahrain_race_laps_stint_enriched.parquet"
)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROCESSED_DIR / "figures"

COMPOUND_SUMMARY_CSV = PROCESSED_DIR / "compound_summary.csv"
TYRE_AGE_SUMMARY_CSV = PROCESSED_DIR / "tyre_age_summary.csv"
DRIVER_COMPOUND_SUMMARY_CSV = PROCESSED_DIR / "driver_compound_summary.csv"
TREND_SUMMARY_CSV = PROCESSED_DIR / "compound_tyre_age_trends.csv"

BOXPLOT_PNG = FIGURES_DIR / "lap_duration_by_compound_boxplot.png"
TYRE_AGE_PNG = FIGURES_DIR / "mean_lap_time_by_tyre_age.png"
DRIVER_MEDIAN_PNG = FIGURES_DIR / "driver_median_lap_time_by_compound.png"

REQUIRED_COLUMNS: tuple[str, ...] = (
    "driver_number",
    "lap_number",
    "lap_duration",
    "has_pit_stop",
    "is_pit_out_lap",
    "compound",
    "tyre_age_on_lap",
)

MIN_TREND_OBSERVATIONS = 5
MIN_DISTINCT_TYRE_AGES = 2

COMPOUND_COLORS: dict[str, str] = {
    "SOFT": "#d62728",
    "MEDIUM": "#ffbf00",
    "HARD": "#1f77b4",
    "INTERMEDIATE": "#2ca02c",
    "WET": "#17becf",
}


@dataclass(frozen=True)
class FilterReport:
    """Counts of observations retained and excluded during analysis filtering."""

    original_rows: int
    excluded_pit_in: int
    excluded_pit_out: int
    excluded_invalid_duration: int
    total_excluded: int
    final_rows: int


def load_stint_enriched_laps(path: Path) -> pd.DataFrame:
    """Load the stint-enriched Parquet dataset and verify required columns exist."""
    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found at: {path}")

    df = pd.read_parquet(path)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Input dataset is missing required column(s): {missing_cols}")
    return df


def build_analysis_subset(df: pd.DataFrame) -> tuple[pd.DataFrame, FilterReport]:
    """Sequentially exclude pit-in, pit-out, and invalid duration laps without mutating input.

    Filters are applied in order so exclusion counts are mutually exclusive and
    sum to ``total_excluded``. Retains valid but unusual on-track lap times (no
    automatic IQR outlier removal).
    """
    original_rows = len(df)

    # 1. Exclude pit-in laps.
    pit_in_mask = df["has_pit_stop"].fillna(False).astype(bool)
    excluded_pit_in = int(pit_in_mask.sum())
    remaining_df = df.loc[~pit_in_mask]

    # 2. Exclude pit-out laps from the remaining dataset.
    pit_out_mask = remaining_df["is_pit_out_lap"].fillna(False).astype(bool)
    excluded_pit_out = int(pit_out_mask.sum())
    remaining_df = remaining_df.loc[~pit_out_mask]

    # 3. Exclude missing, non-numeric, infinite, or non-positive lap durations.
    numeric_duration = pd.to_numeric(remaining_df["lap_duration"], errors="coerce")
    valid_duration_mask = np.isfinite(numeric_duration) & (numeric_duration > 0)
    excluded_invalid_duration = int((~valid_duration_mask).sum())

    analysis_df = remaining_df.loc[valid_duration_mask].copy()
    analysis_df["lap_duration"] = numeric_duration.loc[valid_duration_mask].astype("float64")

    total_excluded = excluded_pit_in + excluded_pit_out + excluded_invalid_duration
    report = FilterReport(
        original_rows=original_rows,
        excluded_pit_in=excluded_pit_in,
        excluded_pit_out=excluded_pit_out,
        excluded_invalid_duration=excluded_invalid_duration,
        total_excluded=total_excluded,
        final_rows=len(analysis_df),
    )
    return analysis_df, report


def summarize_by_compound(df: pd.DataFrame) -> pd.DataFrame:
    """Compute compound-level lap counts, lap-time summary stats, and mean tyre age."""
    summary = (
        df.groupby("compound", as_index=False)
        .agg(
            lap_count=("lap_duration", "count"),
            mean_lap_time=("lap_duration", "mean"),
            median_lap_time=("lap_duration", "median"),
            standard_deviation=("lap_duration", "std"),
            mean_tyre_age=("tyre_age_on_lap", "mean"),
        )
        .sort_values(by="compound")
        .reset_index(drop=True)
    )
    return summary


def summarize_by_tyre_age(df: pd.DataFrame) -> pd.DataFrame:
    """Compute lap-time statistics grouped by compound and tyre_age_on_lap."""
    summary = (
        df.groupby(["compound", "tyre_age_on_lap"], as_index=False)
        .agg(
            lap_count=("lap_duration", "count"),
            mean_lap_time=("lap_duration", "mean"),
            median_lap_time=("lap_duration", "median"),
            standard_deviation=("lap_duration", "std"),
        )
        .sort_values(by=["compound", "tyre_age_on_lap"])
        .reset_index(drop=True)
    )
    return summary


def summarize_by_driver_and_compound(df: pd.DataFrame) -> pd.DataFrame:
    """Compute driver- and compound-level lap counts, pace stats, and mean tyre age."""
    summary = (
        df.groupby(["driver_number", "compound"], as_index=False)
        .agg(
            lap_count=("lap_duration", "count"),
            mean_lap_time=("lap_duration", "mean"),
            median_lap_time=("lap_duration", "median"),
            mean_tyre_age=("tyre_age_on_lap", "mean"),
        )
        .sort_values(by=["driver_number", "compound"])
        .reset_index(drop=True)
    )
    return summary


def compute_compound_linear_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Fit descriptive per-compound linear associations between tyre age and lap time.

    These slopes summarize observed raw associations only; they are confounded by
    fuel burn, traffic, track evolution, and driver management, and must not be
    interpreted as causal tyre degradation rates.
    """
    rows: list[dict[str, object]] = []
    for compound, group in df.groupby("compound", sort=True):
        valid = group.dropna(subset=["tyre_age_on_lap", "lap_duration"])
        obs_count = len(valid)
        distinct_ages = int(valid["tyre_age_on_lap"].nunique())

        slope = np.nan
        intercept = np.nan
        eligible = (
            obs_count >= MIN_TREND_OBSERVATIONS
            and distinct_ages >= MIN_DISTINCT_TYRE_AGES
        )
        if eligible:
            x_vals = valid["tyre_age_on_lap"].to_numpy(dtype=float)
            y_vals = valid["lap_duration"].to_numpy(dtype=float)
            fitted_slope, fitted_intercept = np.polyfit(x_vals, y_vals, deg=1)
            slope = float(fitted_slope)
            intercept = float(fitted_intercept)

        rows.append(
            {
                "compound": str(compound),
                "observation_count": obs_count,
                "distinct_tyre_ages": distinct_ages,
                "exploratory_slope_seconds_per_lap": slope,
                "intercept_seconds": intercept,
                "note": "Exploratory association only; not causal tyre degradation.",
            }
        )

    return pd.DataFrame(rows)


def _compound_color(compound: str, fallback_idx: int) -> str:
    """Return a consistent color for each compound."""
    if compound.upper() in COMPOUND_COLORS:
        return COMPOUND_COLORS[compound.upper()]
    cmap = plt.get_cmap("tab10")
    return cmap(fallback_idx % 10)


def plot_lap_duration_boxplot(df: pd.DataFrame, output_path: Path) -> None:
    """Save a boxplot comparing lap-duration distributions across compounds."""
    compounds = sorted(df["compound"].dropna().unique().tolist())
    grouped_values = [
        df.loc[df["compound"] == comp, "lap_duration"].to_numpy(dtype=float)
        for comp in compounds
    ]

    fig, ax = plt.subplots(figsize=(8, 6))
    box = ax.boxplot(grouped_values, tick_labels=compounds, patch_artist=True)
    for idx, (patch, comp) in enumerate(zip(box["boxes"], compounds)):
        patch.set_facecolor(_compound_color(comp, idx))
        patch.set_alpha(0.6)

    ax.set_title("2024 Bahrain GP — Lap Time Distribution by Tyre Compound (Non-Pit Laps)")
    ax.set_xlabel("Tyre Compound")
    ax.set_ylabel("Lap Time (seconds)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_mean_lap_time_vs_tyre_age(
    tyre_age_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save a line plot of mean lap duration vs. tyre_age_on_lap per compound."""
    fig, ax = plt.subplots(figsize=(10, 6))
    compounds = sorted(tyre_age_summary["compound"].dropna().unique().tolist())

    for idx, comp in enumerate(compounds):
        sub = tyre_age_summary.loc[tyre_age_summary["compound"] == comp].sort_values(
            by="tyre_age_on_lap"
        )
        ax.plot(
            sub["tyre_age_on_lap"],
            sub["mean_lap_time"],
            marker="o",
            markersize=4,
            linewidth=1.8,
            color=_compound_color(comp, idx),
            label=comp,
        )

    ax.set_title("2024 Bahrain GP — Mean Lap Time vs. Tyre Age by Compound (Exploratory)")
    ax.set_xlabel("Tyre Age (laps)")
    ax.set_ylabel("Mean Lap Time (seconds)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(title="Compound", loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_driver_median_by_compound(
    driver_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save a grouped chart of driver-level median lap durations by compound."""
    drivers = sorted(driver_summary["driver_number"].unique().tolist())
    compounds = sorted(driver_summary["compound"].dropna().unique().tolist())

    pivot = driver_summary.pivot(
        index="driver_number", columns="compound", values="median_lap_time"
    ).reindex(index=drivers)

    fig, ax = plt.subplots(figsize=(13, 6))
    x_positions = np.arange(len(drivers), dtype=float)
    bar_width = 0.8 / max(len(compounds), 1)

    for idx, comp in enumerate(compounds):
        offsets = x_positions + (idx - (len(compounds) - 1) / 2.0) * bar_width
        values = pivot[comp].to_numpy(dtype=float) if comp in pivot.columns else np.nan
        ax.bar(
            offsets,
            values,
            width=bar_width,
            color=_compound_color(comp, idx),
            alpha=0.85,
            label=comp,
        )

    ax.set_title("2024 Bahrain GP — Driver-Level Median Lap Time by Compound (Non-Pit Laps)")
    ax.set_xlabel("Driver Number")
    ax.set_ylabel("Median Lap Time (seconds)")
    ax.set_xticks(x_positions)
    ax.set_xticklabels([str(d) for d in drivers])

    valid_medians = driver_summary["median_lap_time"].dropna()
    if not valid_medians.empty:
        y_min = float(valid_medians.min()) - 1.5
        y_max = float(valid_medians.max()) + 1.0
        ax.set_ylim(max(0.0, y_min), y_max)

    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(title="Compound", loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> int:
    """Run exploratory tyre-performance summaries and generate diagnostic plots."""
    print("APEX - Exploratory Tyre Performance Analysis")
    print("=" * 50)

    # 1. Load stint-enriched dataset without modifying it.
    try:
        raw_df = load_stint_enriched_laps(INPUT_DATASET_PATH)
    except (FileNotFoundError, ImportError, OSError, ValueError, TypeError) as exc:
        print(f"Error loading input dataset: {exc}")
        return 1

    # 2. Filter out pit-in, pit-out, and invalid duration laps.
    analysis_df, filter_report = build_analysis_subset(raw_df)
    if analysis_df.empty:
        print("Error: no valid lap observations remain after filtering.")
        return 1

    # 3. Build summary tables and exploratory per-compound linear associations.
    compound_summary = summarize_by_compound(analysis_df)
    tyre_age_summary = summarize_by_tyre_age(analysis_df)
    driver_summary = summarize_by_driver_and_compound(analysis_df)
    trend_summary = compute_compound_linear_trends(analysis_df)

    # 4. Save CSV summaries and Matplotlib figures.
    try:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

        compound_summary.to_csv(COMPOUND_SUMMARY_CSV, index=False)
        tyre_age_summary.to_csv(TYRE_AGE_SUMMARY_CSV, index=False)
        driver_summary.to_csv(DRIVER_COMPOUND_SUMMARY_CSV, index=False)
        trend_summary.to_csv(TREND_SUMMARY_CSV, index=False)

        plot_lap_duration_boxplot(analysis_df, BOXPLOT_PNG)
        plot_mean_lap_time_vs_tyre_age(tyre_age_summary, TYRE_AGE_PNG)
        plot_driver_median_by_compound(driver_summary, DRIVER_MEDIAN_PNG)
    except OSError as exc:
        print(f"Error writing analysis outputs: {exc}")
        return 1

    # 5. Print concise terminal report.
    print("\nFiltering summary:")
    print(f"  Original row count:                {filter_report.original_rows}")
    print(f"  Excluded pit-in (has_pit_stop):    {filter_report.excluded_pit_in}")
    print(f"  Excluded pit-out (is_pit_out_lap): {filter_report.excluded_pit_out}")
    print(f"  Excluded invalid lap_duration:     {filter_report.excluded_invalid_duration}")
    print(f"  Total unique rows excluded:        {filter_report.total_excluded}")
    print(f"  Final analysis row count:          {filter_report.final_rows}")

    print("\nCompound summary (exploratory, non-pit laps):")
    print(compound_summary.round(3).to_string(index=False))

    print("\nExploratory linear trends (tyre_age_on_lap vs. lap_duration):")
    print("Note: Descriptive association only; confounded by fuel burn, traffic, and pace management.")
    for row in trend_summary.itertuples(index=False):
        slope_str = (
            f"{row.exploratory_slope_seconds_per_lap:+.4f} s/lap"
            if pd.notna(row.exploratory_slope_seconds_per_lap)
            else "N/A (insufficient data)"
        )
        print(
            f"  {row.compound:<8} | n={row.observation_count:<4} "
            f"| distinct ages={row.distinct_tyre_ages:<3} | slope={slope_str}"
        )

    print("\nDriver-level comparison note:")
    print(
        "  Driver-level median lap times are descriptive only and can reflect driver pace, "
        "traffic, fuel load, and other race conditions rather than tyre performance alone."
    )

    print("\nSaved CSV summaries:")
    for path in (
        COMPOUND_SUMMARY_CSV,
        TYRE_AGE_SUMMARY_CSV,
        DRIVER_COMPOUND_SUMMARY_CSV,
        TREND_SUMMARY_CSV,
    ):
        print(f"  {path}")

    print("\nSaved plots:")
    for path in (BOXPLOT_PNG, TYRE_AGE_PNG, DRIVER_MEDIAN_PNG):
        print(f"  {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
