"""Read-only inspection of Driver 2's stint 2 (HARD, laps 11-28) at the 2024 Bahrain GP."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "2024_bahrain_race_laps.parquet"

TARGET_DRIVER_NUMBER = 2
STINT_START_LAP = 11
STINT_END_LAP = 28

REQUIRED_COLUMNS: tuple[str, ...] = ("driver_number", "lap_number")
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
    """Inspect Driver 2's lap-by-lap performance for laps 11 to 28."""
    print("APEX - Stint Performance Inspection")
    print("=" * 40)
    print(f"Dataset path: {DEFAULT_DATASET_PATH}")
    print(
        f"Target: driver_number={TARGET_DRIVER_NUMBER}, "
        f"stint 2 (HARD), laps {STINT_START_LAP}-{STINT_END_LAP}"
    )

    # 1. Load raw lap data and validate required filter columns exist.
    try:
        raw_df = load_raw_laps(DEFAULT_DATASET_PATH)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1

    missing_required = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_required:
        print(f"Error: missing required column(s): {missing_required}")
        return 1

    # 2. Filter for Driver 2 within the inclusive stint lap range (11..28).
    stint_mask = (
        (raw_df["driver_number"] == TARGET_DRIVER_NUMBER)
        & raw_df["lap_number"].between(STINT_START_LAP, STINT_END_LAP)
    )
    stint_df = raw_df.loc[stint_mask].copy()

    if stint_df.empty:
        print(
            f"\nNo records found for driver_number={TARGET_DRIVER_NUMBER} "
            f"in laps {STINT_START_LAP}-{STINT_END_LAP}."
        )
        return 1

    # 3. Sort in lap order and add derived stint_lap_number (lap 11 -> stint lap 1).
    stint_df = stint_df.sort_values(by="lap_number").reset_index(drop=True)
    stint_df["stint_lap_number"] = stint_df["lap_number"] - STINT_START_LAP + 1

    # 4. Validate driver identity and lap-range coverage on the filtered selection.
    if not (stint_df["driver_number"] == TARGET_DRIVER_NUMBER).all():
        print("Validation failed: unexpected driver_number found in filtered records.")
        return 1

    observed_laps = stint_df["lap_number"].tolist()
    expected_laps = list(range(STINT_START_LAP, STINT_END_LAP + 1))
    missing_laps = [lap for lap in expected_laps if lap not in observed_laps]
    actual_min_lap = int(stint_df["lap_number"].min())
    actual_max_lap = int(stint_df["lap_number"].max())

    if actual_min_lap < STINT_START_LAP or actual_max_lap > STINT_END_LAP:
        print(
            f"Validation failed: observed lap range {actual_min_lap}-{actual_max_lap} "
            f"exceeds expected {STINT_START_LAP}-{STINT_END_LAP}."
        )
        return 1

    print("\nValidation summary:")
    print(f"  All records belong to driver_number={TARGET_DRIVER_NUMBER}: True")
    print(f"  Observed lap range: {actual_min_lap} to {actual_max_lap} ({len(stint_df)} rows)")
    print(f"  Missing laps within {STINT_START_LAP}-{STINT_END_LAP}: {missing_laps or 'None'}")

    # 5. Determine available display columns and print the ordered stint table.
    missing_display = [col for col in DISPLAY_COLUMNS if col not in stint_df.columns]
    if missing_display:
        print(f"  Note: missing display column(s) skipped: {missing_display}")

    ordered_cols = [
        col
        for col in (
            "driver_number",
            "lap_number",
            "stint_lap_number",
            "lap_duration",
            "duration_sector_1",
            "duration_sector_2",
            "duration_sector_3",
            "is_pit_out_lap",
        )
        if col in stint_df.columns
    ]

    print("\nLap-by-lap stint performance:")
    print(stint_df[ordered_cols].to_string(index=False))

    # 6. Compute descriptive statistics and data-quality counts for this stint.
    print("\nStint lap_duration descriptive statistics:")
    if "lap_duration" in stint_df.columns:
        valid_durations = stint_df["lap_duration"].dropna()
        missing_duration_count = int(stint_df["lap_duration"].isna().sum())
        if valid_durations.empty:
            print("  No non-null lap_duration values available.")
        else:
            stats = {
                "count": int(valid_durations.count()),
                "mean": float(valid_durations.mean()),
                "median": float(valid_durations.median()),
                "min": float(valid_durations.min()),
                "max": float(valid_durations.max()),
                "std": float(valid_durations.std()),
            }
            for label, val in stats.items():
                formatted = f"{val}" if label == "count" else f"{val:.3f}s"
                print(f"  {label:<8}: {formatted}")
        print(f"\nMissing lap_duration count: {missing_duration_count}")
    else:
        print("  Column 'lap_duration' not found.")

    if "is_pit_out_lap" in stint_df.columns:
        pit_out_count = int(stint_df["is_pit_out_lap"].fillna(False).astype(bool).sum())
        print(f"Pit-out laps in selection:  {pit_out_count}")
    else:
        print("Column 'is_pit_out_lap' not found.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
