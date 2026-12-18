"""Enrich the raw 2024 Bahrain GP lap dataset with OpenF1 pit-stop metadata."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


# Ensure `src/` is on sys.path so `apex.*` imports resolve when run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from apex.cleaning.lap_cleaner import enrich_laps_with_pit_stops  # noqa: E402
from apex.ingestion.openf1_client import (  # noqa: E402
    OpenF1APIError,
    fetch_openf1_json,
    records_to_dataframe,
)

SESSION_KEY = 9472
RAW_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "2024_bahrain_race_laps.parquet"
PROCESSED_DATASET_PATH = (
    PROJECT_ROOT / "data" / "processed" / "2024_bahrain_race_laps_enriched.parquet"
)


def main() -> int:
    """Load raw laps, join OpenF1 pit records, verify counts, and save Parquet output."""
    print("APEX - Enrich 2024 Bahrain GP Laps with Pit-Stop Data")
    print("=" * 55)
    print(f"Input dataset:  {RAW_DATASET_PATH}")
    print(f"Output dataset: {PROCESSED_DATASET_PATH}")

    # 1. Load the raw lap dataset without modifying it.
    if not RAW_DATASET_PATH.exists():
        print(f"Error: raw dataset not found at {RAW_DATASET_PATH}")
        return 1

    try:
        laps_df = pd.read_parquet(RAW_DATASET_PATH)
    except ImportError as exc:
        print(f"Missing Parquet engine dependency while reading {RAW_DATASET_PATH}: {exc}")
        return 1
    except (OSError, ValueError, TypeError) as exc:
        print(f"Error reading raw Parquet dataset ({RAW_DATASET_PATH}): {exc}")
        return 1

    # 2. Retrieve pit-stop records from OpenF1 for session_key=9472.
    print(f"\nRetrieving OpenF1 `pit` records for session_key={SESSION_KEY}...")
    try:
        pit_records = fetch_openf1_json("pit", params={"session_key": SESSION_KEY})
        pit_df = records_to_dataframe(pit_records)
    except OpenF1APIError as exc:
        print(f"API error while retrieving pit-stop records: {exc}")
        return 1

    # 3. Enrich lap records with pit flags and durations; abort if any pit record is unmatched.
    try:
        enriched_df = enrich_laps_with_pit_stops(
            laps_df,
            pit_df,
            on_unmatched="raise",
        )
    except ValueError as exc:
        print(f"Validation/enrichment error: {exc}")
        return 1

    # 4. Verify row count preservation before writing any processed file.
    if len(enriched_df) != len(laps_df):
        print(
            "Error: row count mismatch after enrichment "
            f"(original={len(laps_df)}, enriched={len(enriched_df)}). Aborting save."
        )
        return 1

    # 5. Ensure processed directory exists and save the enriched Parquet file.
    try:
        PROCESSED_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        enriched_df.to_parquet(PROCESSED_DATASET_PATH, index=False)
    except ImportError as exc:
        print(
            f"Missing Parquet engine dependency while writing {PROCESSED_DATASET_PATH}: {exc}"
        )
        return 1
    except (OSError, ValueError, TypeError) as exc:
        print(f"Error writing enriched Parquet dataset ({PROCESSED_DATASET_PATH}): {exc}")
        return 1

    # 6. Print concise summary metrics.
    pit_true_count = int(enriched_df["has_pit_stop"].sum())
    pit_false_count = int((~enriched_df["has_pit_stop"]).sum())
    non_null_pit_duration = int(enriched_df["pit_duration"].notna().sum())

    print("\nEnrichment summary:")
    print(f"  Original dataset shape:       {laps_df.shape}")
    print(f"  Pit records retrieved:        {len(pit_df)}")
    print(f"  Enriched dataset shape:       {enriched_df.shape}")
    print(f"  has_pit_stop=True count:      {pit_true_count}")
    print(f"  has_pit_stop=False count:     {pit_false_count}")
    print(f"  Non-null pit_duration count:  {non_null_pit_duration}")
    print(f"  Saved enriched dataset to:    {PROCESSED_DATASET_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
