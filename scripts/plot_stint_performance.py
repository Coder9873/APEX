"""Visualise Driver 2's HARD-tyre stint (laps 11-28) from the 2024 Bahrain GP."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "2024_bahrain_race_laps.parquet"
OUTPUT_PLOT_PATH = PROJECT_ROOT / "data" / "processed" / "driver_2_stint_2_pace.png"

TARGET_DRIVER_NUMBER = 2
STINT_START_LAP = 11
STINT_END_LAP = 28

REQUIRED_COLUMNS: tuple[str, ...] = (
    "driver_number",
    "lap_number",
    "lap_duration",
    "is_pit_out_lap",
)


def load_raw_laps(path: Path) -> pd.DataFrame:
    """Load the raw Parquet lap dataset without modifying it."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")
    return pd.read_parquet(path)


def validate_required_columns(df: pd.DataFrame) -> None:
    """Ensure all columns needed for filtering, grouping, and plotting exist."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")


def main() -> int:
    """Filter stint 2 laps, fit a descriptive ordinary-lap trend, and save the plot."""
    print("APEX - Stint Performance Visualisation")
    print("=" * 40)

    # 1. Load raw lap data and check schema prerequisites.
    try:
        raw_df = load_raw_laps(INPUT_DATASET_PATH)
        validate_required_columns(raw_df)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1

    # 2. Filter for Driver 2 across laps 11-28 inclusive and derive stint_lap_number.
    stint_mask = (
        (raw_df["driver_number"] == TARGET_DRIVER_NUMBER)
        & raw_df["lap_number"].between(STINT_START_LAP, STINT_END_LAP)
    )
    stint_df = raw_df.loc[stint_mask].copy()

    if stint_df.empty:
        print(
            f"Error: no records found for driver_number={TARGET_DRIVER_NUMBER} "
            f"in laps {STINT_START_LAP}-{STINT_END_LAP}."
        )
        return 1

    stint_df = stint_df.sort_values(by="lap_number").reset_index(drop=True)
    stint_df["stint_lap_number"] = stint_df["lap_number"] - STINT_START_LAP + 1

    # Keep only rows with non-null lap_duration for plotting and regression.
    valid_df = stint_df.dropna(subset=["lap_duration"]).copy()
    if valid_df.empty:
        print("Error: no valid non-null lap_duration observations in selection.")
        return 1

    # 3. Separate pit-out laps from ordinary laps.
    # Pit-out laps include pit-lane traversal, stationary stop time, and cold-tyre
    # warm-up, so they reflect pit-stop mechanics rather than normal on-track pace.
    # Retaining them in the plot preserves full stint context, while excluding them
    # from the linear fit prevents that single high outlier from skewing the slope.
    pit_out_mask = valid_df["is_pit_out_lap"].fillna(False).astype(bool)
    pit_out_df = valid_df.loc[pit_out_mask]
    ordinary_df = valid_df.loc[~pit_out_mask]

    if len(ordinary_df) < 2 or ordinary_df["stint_lap_number"].nunique() < 2:
        print(
            "Error: insufficient ordinary-lap observations "
            f"({len(ordinary_df)}) to fit a first-degree linear regression."
        )
        return 1

    # 4. Fit a descriptive first-degree linear regression on ordinary laps only.
    x_ordinary = ordinary_df["stint_lap_number"].to_numpy(dtype=float)
    y_ordinary = ordinary_df["lap_duration"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x_ordinary, y_ordinary, deg=1)

    x_trend = np.array([x_ordinary.min(), x_ordinary.max()], dtype=float)
    y_trend = slope * x_trend + intercept

    # 5. Build the Matplotlib figure showing ordinary laps, pit-out laps, and trend.
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        ordinary_df["stint_lap_number"],
        ordinary_df["lap_duration"],
        marker="o",
        linewidth=1.8,
        markersize=6,
        color="#1f77b4",
        label="Ordinary laps",
        zorder=3,
    )

    if not pit_out_df.empty:
        ax.scatter(
            pit_out_df["stint_lap_number"],
            pit_out_df["lap_duration"],
            marker="D",
            s=75,
            color="#d62728",
            label="Pit-out lap (excluded from regression)",
            zorder=4,
        )

    ax.plot(
        x_trend,
        y_trend,
        linestyle="--",
        linewidth=2.0,
        color="#ff7f0e",
        label=f"Descriptive linear trend ({slope:+.3f} s/stint lap)",
        zorder=2,
    )

    ax.set_title(
        "2024 Bahrain GP — Driver 2, Stint 2 (HARD, Laps 11–28): Lap Duration by Stint Lap"
    )
    ax.set_xlabel("Stint Lap Number (Lap 11 = Stint Lap 1)")
    ax.set_ylabel("Lap Duration (seconds)")
    ax.set_xticks(range(1, STINT_END_LAP - STINT_START_LAP + 2))
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best")

    fig.tight_layout()

    # 6. Ensure output directory exists and save the figure.
    OUTPUT_PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PLOT_PATH, dpi=150)
    plt.close(fig)

    # 7. Print summary metrics to the console.
    print(f"Ordinary laps used in regression: {len(ordinary_df)}")
    print(f"Pit-out laps highlighted (excluded from regression): {len(pit_out_df)}")
    print(f"Descriptive linear trend slope: {slope:+.4f} seconds per stint lap")
    print(f"Saved plot to: {OUTPUT_PLOT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
