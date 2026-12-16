"""Read-only inspection of OpenF1 pit-stop records for session_key=9472."""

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
MAX_FULL_PRINT_ROWS = 100


def main() -> int:
    """Fetch and inspect pit-stop records for session_key=9472 without writing files."""
    print("APEX - OpenF1 Pit-Stop Inspection")
    print("=" * 40)

    # 1. Query the OpenF1 `pit` endpoint using the shared client and error handling.
    print(f"\nQuerying OpenF1 `pit` endpoint for session_key={SESSION_KEY}...")
    try:
        pit_records = fetch_openf1_json("pit", params={"session_key": SESSION_KEY})
        pit_df = records_to_dataframe(pit_records)
    except OpenF1APIError as exc:
        print(f"API error while retrieving pit-stop records: {exc}")
        return 1

    # 2. Handle an empty API response gracefully before inspecting columns or rows.
    if pit_df.empty:
        print(f"No pit-stop records returned for session_key={SESSION_KEY}.")
        return 0

    # 3. Print overall record count and available columns.
    print(f"\nPit-stop records returned: {len(pit_df)}")
    print(f"Available columns: {pit_df.columns.tolist()}")

    # 4. Inspect all pit-stop records for driver number 2.
    print(f"\nPit-stop records for driver_number={TARGET_DRIVER_NUMBER}:")
    if "driver_number" not in pit_df.columns:
        print("Column 'driver_number' not found in returned data.")
    else:
        driver_df = pit_df.loc[pit_df["driver_number"] == TARGET_DRIVER_NUMBER]
        if driver_df.empty:
            print(f"No pit-stop records found for driver_number={TARGET_DRIVER_NUMBER}.")
        else:
            print(driver_df.to_string(index=False))

    # 5. Print all session pit-stop records when the table size is reasonable.
    if len(pit_df) <= MAX_FULL_PRINT_ROWS:
        print(f"\nAll pit-stop records for session_key={SESSION_KEY}:")
        sort_cols = [c for c in ("lap_number", "driver_number", "date") if c in pit_df.columns]
        display_df = pit_df.sort_values(by=sort_cols) if sort_cols else pit_df
        print(display_df.to_string(index=False))
    else:
        print(
            f"\nSession returned {len(pit_df)} pit-stop records (exceeds {MAX_FULL_PRINT_ROWS} rows); "
            "skipping full table dump."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
