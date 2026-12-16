"""Compare HARD-tyre stint pace across drivers in the 2024 Bahrain GP."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Ensure the repository root is on sys.path so `src.apex...` imports resolve directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.apex.ingestion.openf1_client import (  # noqa: E402
    OpenF1APIError,
    fetch_openf1_json,
    records_to_dataframe,
)

SESSION_KEY = 9472
TARGET_COMPOUND = "HARD"
MIN_ORDINARY_LAPS_FOR_TREND = 5
MIN_DISTINCT_STINT_LAPS_FOR_TREND = 2

INPUT_LAPS_PATH = PROJECT_ROOT / "data" / "raw" / "2024_bahrain_race_laps.parquet"
OUTPUT_PLOT_PATH = PROJECT_ROOT / "data" / "processed" / "hard_stint_comparison.png"

REQUIRED_LAP_COLUMNS: tuple[str, ...] = (
    "driver_number",
    "lap_number",
    "lap_duration",
    "is_pit_out_lap",
)
REQUIRED_STINT_COLUMNS: tuple[str, ...] = (
    "driver_number",
    "stint_number",
    "compound",
    "lap_start",
    "lap_end",
)


@dataclass(frozen=True)
class StintAnalysis:
    """Per-stint lap partitions and optional descriptive linear trend."""

    driver_number: int
    stint_number: int
    compound: str
    lap_start: int
    lap_end: int
    ordinary_laps: pd.DataFrame
    pit_out_laps: pd.DataFrame
    slope: float | None
    intercept: float | None


def load_raw_laps(path: Path) -> pd.DataFrame:
    """Load and validate the raw Parquet lap dataset in read-only mode."""
    if not path.exists():
        raise FileNotFoundError(f"Raw lap dataset not found at: {path}")

    df = pd.read_parquet(path)
    missing_cols = [col for col in REQUIRED_LAP_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Lap dataset is missing required column(s): {missing_cols}")
    return df


def fetch_hard_stints(session_key: int) -> pd.DataFrame:
    """Retrieve stint metadata from OpenF1 and filter for HARD-compound stints."""
    # Query the shared OpenF1 client without duplicating HTTP or error-handling logic.
    stint_records = fetch_openf1_json("stints", params={"session_key": session_key})
    stints_df = records_to_dataframe(stint_records)

    if stints_df.empty:
        return stints_df

    missing_cols = [col for col in REQUIRED_STINT_COLUMNS if col not in stints_df.columns]
    if missing_cols:
        raise ValueError(f"Stints API response is missing required column(s): {missing_cols}")

    hard_mask = stints_df["compound"].astype("string").str.strip().str.upper() == TARGET_COMPOUND
    hard_stints = stints_df.loc[hard_mask].copy()
    if hard_stints.empty:
        return hard_stints

    return hard_stints.sort_values(by=["driver_number", "stint_number"]).reset_index(drop=True)


def analyze_hard_stints(
    hard_stints_df: pd.DataFrame,
    laps_df: pd.DataFrame,
) -> tuple[list[StintAnalysis], pd.DataFrame]:
    """Match each HARD stint to lap records, separate pit-out laps, and fit per-stint trends."""
    analyses: list[StintAnalysis] = []
    summary_rows: list[dict[str, object]] = []

    for row in hard_stints_df.itertuples(index=False):
        # Skip incomplete stint boundary rows safely rather than guessing boundaries.
        if pd.isna(row.driver_number) or pd.isna(row.stint_number) or pd.isna(row.lap_start) or pd.isna(row.lap_end):
            continue

        driver_number = int(row.driver_number)
        stint_number = int(row.stint_number)
        compound = str(row.compound).strip().upper()
        lap_start = int(row.lap_start)
        lap_end = int(row.lap_end)

        # Match the driver's raw lap records strictly within [lap_start, lap_end].
        match_mask = (
            (laps_df["driver_number"] == driver_number)
            & laps_df["lap_number"].between(lap_start, lap_end)
        )
        stint_laps = laps_df.loc[match_mask].sort_values(by="lap_number").copy()

        # Derive relative lap index within this stint (first stint lap = 1).
        stint_laps["stint_lap_number"] = stint_laps["lap_number"] - lap_start + 1

        # Drop rows without valid lap_duration before splitting or fitting.
        valid_laps = stint_laps.dropna(subset=["lap_duration"]).copy()

        # Separate pit-out laps from ordinary laps so pit-stop traversal and
        # cold-tyre warm-up do not distort the ordinary-lap linear trend.
        pit_out_mask = valid_laps["is_pit_out_lap"].fillna(False).astype(bool)
        pit_out_laps = valid_laps.loc[pit_out_mask].copy()
        ordinary_laps = valid_laps.loc[~pit_out_mask].copy()

        # Compute descriptive lap-time statistics on valid ordinary laps only.
        ordinary_durations = ordinary_laps["lap_duration"]
        ordinary_lap_count = int(len(ordinary_durations))
        mean_lap_time = (
            float(ordinary_durations.mean()) if ordinary_lap_count >= 1 else np.nan
        )
        median_lap_time = (
            float(ordinary_durations.median()) if ordinary_lap_count >= 1 else np.nan
        )
        # Use sample standard deviation (ddof=1); require >= 2 observations.
        std_lap_time = (
            float(ordinary_durations.std(ddof=1)) if ordinary_lap_count >= 2 else np.nan
        )

        # Fit an independent first-degree regression per eligible stint only;
        # never pool observations across different drivers or stints.
        slope: float | None = None
        intercept: float | None = None
        if (
            ordinary_lap_count >= MIN_ORDINARY_LAPS_FOR_TREND
            and ordinary_laps["stint_lap_number"].nunique() >= MIN_DISTINCT_STINT_LAPS_FOR_TREND
        ):
            x_vals = ordinary_laps["stint_lap_number"].to_numpy(dtype=float)
            y_vals = ordinary_durations.to_numpy(dtype=float)
            fitted_slope, fitted_intercept = np.polyfit(x_vals, y_vals, deg=1)
            slope = float(fitted_slope)
            intercept = float(fitted_intercept)

        analyses.append(
            StintAnalysis(
                driver_number=driver_number,
                stint_number=stint_number,
                compound=compound,
                lap_start=lap_start,
                lap_end=lap_end,
                ordinary_laps=ordinary_laps,
                pit_out_laps=pit_out_laps,
                slope=slope,
                intercept=intercept,
            )
        )
        summary_rows.append(
            {
                "driver_number": driver_number,
                "stint_number": stint_number,
                "compound": compound,
                "lap_start": lap_start,
                "lap_end": lap_end,
                "ordinary_lap_count": ordinary_lap_count,
                "pit_out_count": len(pit_out_laps),
                "mean_lap_time_seconds": mean_lap_time,
                "median_lap_time_seconds": median_lap_time,
                "std_lap_time_seconds": std_lap_time,
                "regression_slope_seconds_per_lap": slope if slope is not None else np.nan,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(
            by=["driver_number", "stint_number"]
        ).reset_index(drop=True)
    return analyses, summary_df


def plot_hard_stint_comparison(
    analyses: list[StintAnalysis],
    output_path: Path,
) -> bool:
    """Plot ordinary laps, pit-out markers, and per-stint dashed trends to PNG."""
    plottable = [
        item
        for item in analyses
        if not item.ordinary_laps.empty or not item.pit_out_laps.empty
    ]
    if not plottable:
        return False

    fig, ax = plt.subplots(figsize=(14, 8))
    cmap = plt.get_cmap("tab20")
    pit_out_labelled = False

    for idx, stint in enumerate(plottable):
        color = cmap(idx % 20)
        base_label = f"Driver {stint.driver_number} - Stint {stint.stint_number}"

        if not stint.ordinary_laps.empty:
            ax.plot(
                stint.ordinary_laps["stint_lap_number"],
                stint.ordinary_laps["lap_duration"],
                marker="o",
                markersize=4,
                linewidth=1.4,
                alpha=0.85,
                color=color,
                label=base_label,
                zorder=3,
            )

        if not stint.pit_out_laps.empty:
            ax.scatter(
                stint.pit_out_laps["stint_lap_number"],
                stint.pit_out_laps["lap_duration"],
                marker="D",
                s=45,
                color=color,
                edgecolors="black",
                linewidths=0.7,
                label="Pit-out lap" if not pit_out_labelled else "_nolegend_",
                zorder=4,
            )
            pit_out_labelled = True

        if stint.slope is not None and stint.intercept is not None:
            x_min = float(stint.ordinary_laps["stint_lap_number"].min())
            x_max = float(stint.ordinary_laps["stint_lap_number"].max())
            x_line = np.array([x_min, x_max], dtype=float)
            y_line = stint.slope * x_line + stint.intercept
            ax.plot(
                x_line,
                y_line,
                linestyle="--",
                linewidth=1.5,
                alpha=0.9,
                color=color,
                label=f"{base_label} trend ({stint.slope:+.3f} s/lap)",
                zorder=2,
            )

    ax.set_title(
        f"2024 Bahrain GP (session_key={SESSION_KEY}) — HARD-Tyre Stint Lap-Time Comparison"
    )
    ax.set_xlabel("Stint Lap Number (First Lap of Stint = 1)")
    ax.set_ylabel("Lap Duration (seconds)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        fontsize="x-small",
        ncol=2 if len(plottable) > 12 else 1,
        frameon=True,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def main() -> int:
    """Retrieve HARD stint definitions, match raw laps, summarise, and plot comparison."""
    print("APEX - HARD Stint Comparison")
    print("=" * 40)

    # 1. Load raw lap dataset first to fail fast on missing local file or schema.
    try:
        laps_df = load_raw_laps(INPUT_LAPS_PATH)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error loading raw lap dataset: {exc}")
        return 1

    # 2. Retrieve HARD stint definitions from OpenF1.
    print(f"\nRetrieving stints from OpenF1 for session_key={SESSION_KEY}...")
    try:
        hard_stints_df = fetch_hard_stints(SESSION_KEY)
    except (OpenF1APIError, ValueError) as exc:
        print(f"Error retrieving HARD stints: {exc}")
        return 1

    if hard_stints_df.empty:
        print(f"No {TARGET_COMPOUND} stint records returned for session_key={SESSION_KEY}.")
        return 0

    print(f"Found {len(hard_stints_df)} {TARGET_COMPOUND} stint record(s).")

    # 3. Match stints to raw laps and run per-stint ordinary-lap regressions.
    analyses, summary_df = analyze_hard_stints(hard_stints_df, laps_df)
    if summary_df.empty:
        print("No valid HARD stint entries remained after boundary validation.")
        return 0

    # 4. Print sorted per-stint summary table with lap-time metrics rounded to 3 decimals.
    print("\nHARD Stint Summary (sorted by driver_number, stint_number):")
    metric_cols = [
        "mean_lap_time_seconds",
        "median_lap_time_seconds",
        "std_lap_time_seconds",
    ]
    formatted_summary = summary_df.copy()
    for col in metric_cols:
        formatted_summary[col] = pd.to_numeric(formatted_summary[col], errors="coerce").round(3)
    formatted_summary["regression_slope_seconds_per_lap"] = formatted_summary[
        "regression_slope_seconds_per_lap"
    ].map(lambda val: f"{val:+.3f}" if pd.notna(val) else "NaN")
    print(formatted_summary.to_string(index=False))

    # 5. Generate and save comparison visualisation.
    saved = plot_hard_stint_comparison(analyses, OUTPUT_PLOT_PATH)
    if not saved:
        print("\nInsufficient lap observations to generate comparison plot.")
        return 1

    print(f"\nSaved comparison plot to: {OUTPUT_PLOT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
