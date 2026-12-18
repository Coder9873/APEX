"""Run baseline validation checks against the raw 2024 Bahrain GP lap dataset."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import sys

import pandas as pd

# Ensure the repository root is on sys.path so `src.apex...` imports resolve directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.apex.cleaning.lap_cleaner import (  # noqa: E402
    validate_key_integrity,
    validate_positive_durations,
    validate_required_columns,
    validate_sector_sum,
)

RAW_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "2024_bahrain_race_laps.parquet"


def main() -> int:
    """Load the raw Bahrain GP Parquet dataset and run sequential validation checks."""
    print("APEX - Raw Bahrain Lap Validation")
    print("=" * 40)
    print(f"Dataset path: {RAW_DATASET_PATH}")

    if not RAW_DATASET_PATH.exists():
        print(f"Error: raw dataset not found at {RAW_DATASET_PATH}")
        return 1

    df = pd.read_parquet(RAW_DATASET_PATH)
    print(f"Loaded dataset: {len(df)} rows, {len(df.columns)} columns\n")

    checks: tuple[tuple[str, Callable[[pd.DataFrame], None]], ...] = (
        ("Required columns", validate_required_columns),
        ("Key integrity", validate_key_integrity),
        ("Positive durations", validate_positive_durations),
        ("Sector sum", validate_sector_sum),
    )

    for label, check_fn in checks:
        try:
            check_fn(df)
        except ValueError as exc:
            print(f"FAIL [{label}]: {exc}")
            return 1
        print(f"PASS [{label}]")

    print("\nAll validation checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
