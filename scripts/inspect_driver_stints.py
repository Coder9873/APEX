"""Read-only inspection of OpenF1 stint records for session_key=9472."""

from __future__ import annotations

from pathlib import Path
import sys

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
TARGET_DRIVER_NUMBER = 2


def main() -> int:
    """Fetch and inspect stint records for session_key=9472 without writing files."""
    print("APEX - OpenF1 Driver Stints Inspection")
    print("=" * 40)

    # 1. Query the OpenF1 `stints` endpoint and convert records to a DataFrame.
    print(f"\nQuerying OpenF1 `stints` endpoint for session_key={SESSION_KEY}...")
    try:
        stint_records = fetch_openf1_json("stints", params={"session_key": SESSION_KEY})
        stints_df = records_to_dataframe(stint_records)
    except OpenF1APIError as exc:
        print(f"API error while retrieving stint records: {exc}")
        return 1

    # 2. Handle an empty API response gracefully before inspecting columns or rows.
    if stints_df.empty:
        print(f"No stint records returned for session_key={SESSION_KEY}.")
        return 0

    # 3. Print total stint count and available columns.
    print(f"\nStint records returned: {len(stints_df)}")
    print(f"Available columns: {stints_df.columns.tolist()}")

    # 4. Filter and print all stint records for Driver 2.
    print(f"\nStint records for driver_number={TARGET_DRIVER_NUMBER}:")
    if "driver_number" not in stints_df.columns:
        print("Column 'driver_number' not found in returned data.")
    else:
        driver_df = stints_df.loc[stints_df["driver_number"] == TARGET_DRIVER_NUMBER]
        if driver_df.empty:
            print(f"No stint records found for driver_number={TARGET_DRIVER_NUMBER}.")
        else:
            sort_cols = [c for c in ("stint_number", "lap_start") if c in driver_df.columns]
            display_df = driver_df.sort_values(by=sort_cols) if sort_cols else driver_df
            print(display_df.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
