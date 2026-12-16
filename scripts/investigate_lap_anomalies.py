"""Inspect specific anomalous driver/lap windows in the raw 2024 Bahrain GP dataset."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "2024_bahrain_race_laps.parquet"

TARGET_CASES: tuple[tuple[int, int], ...] = (
    (77, 31),
    (2, 10),
    (2, 11),
    (27, 2),
    (10, 13),
    (1, 39),
)

KEY_COLUMNS: tuple[str, ...] = ("driver_number", "lap_number")
DISPLAY_COLUMNS: tuple[str, ...] = (
    "driver_number",
    "lap_number",
    "date_start",
    "lap_duration",
    "duration_sector_1",
    "duration_sector_2",
    "duration_sector_3",
    "is_pit_out_lap",
)


def load_raw_laps(path: Path) -> pd.DataFrame:
    """Load the raw Parquet lap dataset after verifying it exists."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")
    return pd.read_parquet(path)


def validate_columns(df: pd.DataFrame) -> list[str]:
    """Validate required key columns and return available display columns."""
    missing_keys = [col for col in KEY_COLUMNS if col not in df.columns]
    if missing_keys:
        raise ValueError(f"Missing required key column(s): {missing_keys}")

    missing_display = [col for col in DISPLAY_COLUMNS if col not in df.columns]
    if missing_display:
        print(f"Warning: missing display column(s) will be skipped: {missing_display}")

    return [col for col in DISPLAY_COLUMNS if col in df.columns]


def group_targets_by_driver(
    cases: tuple[tuple[int, int], ...],
) -> dict[int, list[int]]:
    """Group target lap numbers by driver while preserving driver order."""
    grouped: dict[int, list[int]] = defaultdict(list)
    for driver_number, lap_number in cases:
        grouped[driver_number].append(lap_number)
    return dict(grouped)


def investigate_anomalies(
    df: pd.DataFrame,
    display_cols: list[str],
    cases: tuple[tuple[int, int], ...] = TARGET_CASES,
) -> None:
    """Print each target lap with its preceding and following laps, grouped by driver."""
    grouped = group_targets_by_driver(cases)

    for driver_number, target_laps in grouped.items():
        print(f"\n=== Driver {driver_number} (target laps: {target_laps}) ===")
        driver_df = df.loc[df["driver_number"] == driver_number]

        if driver_df.empty:
            print(f"  No records found for driver_number={driver_number}.")
            continue

        for target_lap in target_laps:
            window_laps = [target_lap - 1, target_lap, target_lap + 1]
            window_df = (
                driver_df.loc[driver_df["lap_number"].isin(window_laps), display_cols]
                .sort_values(by="lap_number")
            )

            print(f"\n  Target lap {target_lap} (window: {target_lap - 1}..{target_lap + 1}):")
            if window_df.empty:
                print("    No matching laps found in window.")
                continue

            if target_lap not in window_df["lap_number"].tolist():
                print(f"    Note: target lap {target_lap} is missing from the dataset.")

            print(window_df.to_string(index=False))


def main() -> int:
    """Load raw laps and print anomaly context windows."""
    print("APEX - Lap Anomaly Investigation")
    print("=" * 40)
    print(f"Dataset path: {DEFAULT_DATASET_PATH}")

    try:
        df = load_raw_laps(DEFAULT_DATASET_PATH)
        display_cols = validate_columns(df)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1

    investigate_anomalies(df, display_cols)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
