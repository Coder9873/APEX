"""Read-only inspection of Driver 27 pit-stop and stint context (session_key=9472)."""

from __future__ import annotations

from pathlib import Path
import sys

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
TARGET_DRIVER_NUMBER = 27
LAP_WINDOW_START = 35
LAP_WINDOW_END = 45

PIT_DISPLAY_COLUMNS: tuple[str, ...] = (
    "driver_number",
    "lap_number",
    "pit_duration",
    "date",
)
STINT_DISPLAY_COLUMNS: tuple[str, ...] = (
    "driver_number",
    "stint_number",
    "compound",
    "lap_start",
    "lap_end",
)


def _fetch_endpoint_df(endpoint: str, session_key: int) -> pd.DataFrame:
    """Query an OpenF1 endpoint for a session and convert records to a DataFrame."""
    records = fetch_openf1_json(endpoint, params={"session_key": session_key})
    return records_to_dataframe(records)


def _filter_driver_records(
    df: pd.DataFrame,
    driver_number: int,
    endpoint_label: str,
) -> pd.DataFrame | None:
    """Filter a DataFrame for ``driver_number`` while handling missing/empty schemas."""
    if df.empty:
        print(f"No {endpoint_label} records returned for session_key={SESSION_KEY}.")
        return None

    if "driver_number" not in df.columns:
        print(
            f"Unexpected {endpoint_label} schema: missing 'driver_number' column. "
            f"Available columns: {df.columns.tolist()}"
        )
        return None

    driver_df = df.loc[df["driver_number"] == driver_number].copy()
    if driver_df.empty:
        print(f"No {endpoint_label} records found for driver_number={driver_number}.")
        return None

    return driver_df


def _select_available_columns(
    df: pd.DataFrame,
    preferred_cols: tuple[str, ...],
    endpoint_label: str,
) -> list[str]:
    """Return available preferred columns, logging any missing expected fields."""
    missing = [col for col in preferred_cols if col not in df.columns]
    if missing:
        print(
            f"Note: {endpoint_label} response is missing field(s) {missing}. "
            f"Available columns: {df.columns.tolist()}"
        )

    available = [col for col in preferred_cols if col in df.columns]
    return available if available else df.columns.tolist()


def main() -> int:
    """Retrieve and display Driver 27 pit-stop and stint metadata around lap 40."""
    print("APEX - Driver 27 Pit & Stint Context Inspection")
    print("=" * 48)
    print(
        f"Session key: {SESSION_KEY} | Target driver: {TARGET_DRIVER_NUMBER} "
        f"| Focus window: laps {LAP_WINDOW_START}-{LAP_WINDOW_END}"
    )

    # 1. Retrieve pit-stop records for session_key=9472 using the shared client.
    print(f"\nRetrieving OpenF1 `pit` records for session_key={SESSION_KEY}...")
    try:
        pit_df = _fetch_endpoint_df("pit", SESSION_KEY)
    except OpenF1APIError as exc:
        print(f"API error while retrieving pit records: {exc}")
        return 1

    driver_pit_df = _filter_driver_records(pit_df, TARGET_DRIVER_NUMBER, "pit")
    if driver_pit_df is not None:
        pit_cols = _select_available_columns(driver_pit_df, PIT_DISPLAY_COLUMNS, "pit")
        if "lap_number" in driver_pit_df.columns:
            driver_pit_df = driver_pit_df.sort_values(by="lap_number")

        print(f"\nAll pit-stop records for driver_number={TARGET_DRIVER_NUMBER}:")
        print(driver_pit_df[pit_cols].to_string(index=False))

        # Check laps around lap 40 neutrally without assuming missing Sector 1
        # implies a pit stop occurred on that lap.
        if "lap_number" in driver_pit_df.columns:
            near_lap_40 = driver_pit_df.loc[
                driver_pit_df["lap_number"].between(LAP_WINDOW_START, LAP_WINDOW_END),
                pit_cols,
            ]
            print(
                f"\nPit-stop records for driver_number={TARGET_DRIVER_NUMBER} "
                f"within laps {LAP_WINDOW_START}-{LAP_WINDOW_END}:"
            )
            if near_lap_40.empty:
                print(
                    f"No pit-stop records found in laps {LAP_WINDOW_START}-{LAP_WINDOW_END}."
                )
            else:
                print(near_lap_40.to_string(index=False))

    # 2. Retrieve stint records for session_key=9472 and filter for Driver 27.
    print(f"\nRetrieving OpenF1 `stints` records for session_key={SESSION_KEY}...")
    try:
        stints_df = _fetch_endpoint_df("stints", SESSION_KEY)
    except OpenF1APIError as exc:
        print(f"API error while retrieving stint records: {exc}")
        return 1

    driver_stints_df = _filter_driver_records(stints_df, TARGET_DRIVER_NUMBER, "stints")
    if driver_stints_df is not None:
        stint_cols = _select_available_columns(
            driver_stints_df, STINT_DISPLAY_COLUMNS, "stints"
        )
        sort_cols = [c for c in ("stint_number", "lap_start") if c in driver_stints_df.columns]
        if sort_cols:
            driver_stints_df = driver_stints_df.sort_values(by=sort_cols)

        print(f"\nAll stint records for driver_number={TARGET_DRIVER_NUMBER}:")
        print(driver_stints_df[stint_cols].to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
