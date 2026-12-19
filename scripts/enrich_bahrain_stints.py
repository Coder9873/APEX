"""Enrich the pit-enriched 2024 Bahrain GP lap dataset with OpenF1 stint metadata."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

# Ensure `src/` is on sys.path so `apex.*` imports resolve when run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from apex.cleaning.lap_cleaner import enrich_laps_with_stints  # noqa: E402
from apex.ingestion.openf1_client import (  # noqa: E402
    OpenF1APIError,
    fetch_openf1_json,
    records_to_dataframe,
)

SESSION_KEY = 9472
INPUT_DATASET_PATH = (
    PROJECT_ROOT / "data" / "processed" / "2024_bahrain_race_laps_enriched.parquet"
)
OUTPUT_DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "2024_bahrain_race_laps_stint_enriched.parquet"
)


def main() -> int:
    """Load pit-enriched laps, join OpenF1 stints, verify counts, and save Parquet."""
    print("APEX - Enrich 2024 Bahrain GP Laps with Stint Data")
    print("=" * 55)
    print(f"Input dataset:  {INPUT_DATASET_PATH}")
    print(f"Output dataset: {OUTPUT_DATASET_PATH}")

    # 1. Load the pit-enriched lap dataset without modifying it.
    if not INPUT_DATASET_PATH.exists():
        print(f"Error: input dataset not found at {INPUT_DATASET_PATH}")
        return 1

    try:
        laps_df = pd.read_parquet(INPUT_DATASET_PATH)
    except ImportError as exc:
        print(f"Missing Parquet engine dependency while reading {INPUT_DATASET_PATH}: {exc}")
        return 1
    except (OSError, ValueError, TypeError) as exc:
        print(f"Error reading Parquet dataset ({INPUT_DATASET_PATH}): {exc}")
        return 1

    # 2. Retrieve stint records from OpenF1 for session_key=9472.
    print(f"\nRetrieving OpenF1 `stints` records for session_key={SESSION_KEY}...")
    try:
        stint_records = fetch_openf1_json("stints", params={"session_key": SESSION_KEY})
        stints_df = records_to_dataframe(stint_records)
    except OpenF1APIError as exc:
        print(f"API error while retrieving stint records: {exc}")
        return 1

    # 3. Enrich lap records with stint metadata and calculated tyre age.
    try:
        enriched_df = enrich_laps_with_stints(laps_df, stints_df)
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

    # 5. Ensure processed directory exists and save the stint-enriched Parquet file.
    try:
        OUTPUT_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
        enriched_df.to_parquet(OUTPUT_DATASET_PATH, index=False)
    except ImportError as exc:
        print(
            f"Missing Parquet engine dependency while writing {OUTPUT_DATASET_PATH}: {exc}"
        )
        return 1
    except (OSError, ValueError, TypeError) as exc:
        print(f"Error writing enriched Parquet dataset ({OUTPUT_DATASET_PATH}): {exc}")
        return 1

    # 6. Print concise summary metrics.
    print("\nStint enrichment summary:")
    print(f"  Original dataset shape:  {laps_df.shape}")
    print(f"  Stint records retrieved: {len(stints_df)}")
    print(f"  Enriched dataset shape:  {enriched_df.shape}")

    print("\n  Compound distribution:")
    print(enriched_df["compound"].value_counts().sort_index().to_string())

    print("\n  Stint-number distribution:")
    print(enriched_df["stint_number"].value_counts().sort_index().to_string())

   valid_ages = enriched_df["tyre_age_on_lap"].dropna()

if not valid_ages.empty:
    min_age = int(valid_ages.min())
    max_age = int(valid_ages.max())
    print(f"\n  Tyre age on lap range:   {min_age} to {max_age}")

    print(f"  Saved enriched dataset to: {OUTPUT_DATASET_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
