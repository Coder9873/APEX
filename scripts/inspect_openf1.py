"""Inspect 2024 Bahrain Grand Prix Race session and lap data via the OpenF1 client."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from apex.ingestion.openf1_client import (  # noqa: E402
    OpenF1APIError,
    fetch_openf1_json,
    get_sessions,
    records_to_dataframe,
)

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_FILE = RAW_DATA_DIR / "2024_bahrain_race_laps.parquet"


def main() -> int:
    """Retrieve, inspect, and persist 2024 Bahrain GP Race lap data from OpenF1."""
    print("APEX - OpenF1 Data Inspection")
    print("=" * 40)

    print("\nQuerying OpenF1 for 2024 Bahrain Race session...")
    try:
        sessions_df = get_sessions(
            year=2024,
            country_name="Bahrain",
            session_type="Race",
        )
    except OpenF1APIError as exc:
        print(f"Error retrieving session metadata: {exc}")
        return 1

    print("\nSession metadata returned:")
    if sessions_df.empty:
        print("(no rows)")
    else:
        print(sessions_df.to_string(index=False))

    if len(sessions_df) != 1:
        print(
            f"\nExpected exactly 1 matching Race session, but found {len(sessions_df)}. "
            "Stopping without guessing a session."
        )
        return 1

    if "session_key" not in sessions_df.columns or sessions_df["session_key"].isna().iloc[0]:
        print("\nReturned session metadata does not contain a valid 'session_key'. Stopping.")
        return 1

    session_key = int(sessions_df["session_key"].iloc[0])
    print(f"\nValidated unique session_key: {session_key}")

    print(f"\nRetrieving lap records for session_key={session_key}...")
    try:
        lap_records = fetch_openf1_json("laps", params={"session_key": session_key})
        laps_df = records_to_dataframe(lap_records)
    except OpenF1APIError as exc:
        print(f"Error retrieving lap records: {exc}")
        return 1

    if laps_df.empty:
        print(f"\nNo lap records returned for session_key={session_key}. Stopping.")
        return 1

    print("\nLap dataset summary:")
    print(f"Session key: {session_key}")
    print(f"Total lap records: {len(laps_df)}")
    print(f"Number of columns: {len(laps_df.columns)}")

    print("\nColumn names:")
    print(laps_df.columns.tolist())

    print("\nFirst 5 rows:")
    print(laps_df.head(5).to_string(index=False))

    print("\nMissing values per column:")
    print(laps_df.isna().sum().to_string())

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    laps_df.to_parquet(OUTPUT_FILE, index=False)

    print("\nDataset saved successfully.")
    print(f"Location: {OUTPUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
