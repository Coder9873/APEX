"""Read-only investigation of rows with missing duration_sector_1 in the raw dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "2024_bahrain_race_laps.parquet"

REQUIRED_COLUMNS: tuple[str, ...] = (
    "driver_number",
    "lap_number",
    "duration_sector_1",
)
DISPLAY_COLUMNS: tuple[str, ...] = (
    "driver_number",
    "lap_number",
    "lap_duration",
    "duration_sector_1",
    "duration_sector_2",
    "duration_sector_3",
    "is_pit_out_lap",
)


def load_raw_laps(path: Path) -> pd.DataFrame:
    """Load the raw Parquet lap dataset in read-only mode."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")
    return pd.read_parquet(path)


def main() -> int:
    """Locate missing duration_sector_1 laps and print their surrounding context."""
    print("APEX - Missing Sector 1 Investigation")
    print("=" * 40)
    print(f"Dataset path: {RAW_DATASET_PATH}")

    # 1. Load raw data and validate required lookup columns without modifying the file.
    try:
        df = load_raw_laps(RAW_DATASET_PATH)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1

    missing_required = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_required:
        print(f"Error: missing required column(s): {missing_required}")
        return 1

    missing_display = [col for col in DISPLAY_COLUMNS if col not in df.columns]
    if missing_display:
        print(f"Warning: missing display column(s) will be skipped: {missing_display}")
    display_cols = [col for col in DISPLAY_COLUMNS if col in df.columns]

    # 2. Identify all rows where duration_sector_1 is missing.
    missing_mask = df["duration_sector_1"].isna()
    affected_rows = (
        df.loc[missing_mask]
        .sort_values(by=["driver_number", "lap_number"])
        .reset_index(drop=True)
    )

    print(f"\nRows with missing duration_sector_1: {len(affected_rows)}")
    if affected_rows.empty:
        print("No missing duration_sector_1 records found.")
        return 0

    print("\nAffected rows:")
    print(affected_rows[display_cols].to_string(index=False))

    # 3. For each affected row, inspect the immediately preceding and following laps
    # for the same driver to see whether the missing sector aligns with a pit stop
    # or an isolated timing dropout.
    print("\nContext windows (previous, target, next lap per affected driver/lap):")
    for row in affected_rows.itertuples(index=False):
        if pd.isna(row.driver_number) or pd.isna(row.lap_number):
            print("\nSkipping row with missing driver_number or lap_number.")
            continue

        driver_number = int(row.driver_number)
        target_lap = int(row.lap_number)
        window_laps = [target_lap - 1, target_lap, target_lap + 1]

        context_df = (
            df.loc[
                (df["driver_number"] == driver_number)
                & df["lap_number"].isin(window_laps),
                display_cols,
            ]
            .sort_values(by="lap_number")
        )

        print(f"\n--- Driver {driver_number}, target lap {target_lap} (window {target_lap - 1}..{target_lap + 1}) ---")
        print(context_df.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
