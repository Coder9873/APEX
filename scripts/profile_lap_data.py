"""Profile the raw 2024 Bahrain GP OpenF1 lap dataset without modifying it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "2024_bahrain_race_laps.parquet"
COMPOSITE_KEY_COLUMNS = ("session_key", "driver_number", "lap_number")
DURATION_COLUMNS = (
    "lap_duration",
    "duration_sector_1",
    "duration_sector_2",
    "duration_sector_3",
)
SPEED_COLUMNS_TO_INVESTIGATE = ("i1_speed", "st_speed")


@dataclass(frozen=True)
class ProfilingSummary:
    """Collected findings from read-only profiling checks for final reporting."""

    row_count: int
    column_count: int
    columns_with_missing: dict[str, int]
    exact_duplicate_rows: int
    composite_key_duplicates: int
    non_positive_duration_counts: dict[str, int]
    outlier_duration_counts: dict[str, int]
    sector_sum_mismatch_count: int
    missing_speed_counts: dict[str, int]
    unhashable_columns: list[str]


def _make_hashable(value: Any) -> Any:
    """Recursively convert list/ndarray values into tuples for duplicate checks."""
    if isinstance(value, np.ndarray):
        return tuple(_make_hashable(item) for item in value.tolist())
    if isinstance(value, list):
        return tuple(_make_hashable(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _make_hashable(v)) for k, v in value.items()))
    return value


def load_lap_dataset(path: Path) -> pd.DataFrame:
    """Load the raw Parquet lap dataset from disk in read-only fashion."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")
    return pd.read_parquet(path)


def report_dimensions_and_schema(df: pd.DataFrame) -> list[str]:
    """Print dataset dimensions, column names, and dtypes; return sequence columns."""
    print("\n1. Dataset Dimensions & Schema")
    print("-" * 40)
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    schema_df = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(dtype) for dtype in df.dtypes],
        }
    )
    print("\nColumns and data types:")
    print(schema_df.to_string(index=False))

    unhashable_cols: list[str] = []
    for col in df.columns:
        non_null = df[col].dropna()
        if not non_null.empty and isinstance(non_null.iloc[0], (np.ndarray, list, dict)):
            unhashable_cols.append(col)
    return unhashable_cols


def report_missing_values(df: pd.DataFrame) -> dict[str, int]:
    """Print missing-value counts and percentages for every column."""
    print("\n2. Missing Values per Column")
    print("-" * 40)
    row_count = len(df)
    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / row_count * 100.0) if row_count > 0 else 0.0

    missing_df = pd.DataFrame(
        {
            "column": missing_counts.index,
            "missing_count": missing_counts.values,
            "missing_pct": missing_pct.round(2).values,
        }
    )
    print(missing_df.to_string(index=False))

    return {
        str(col): int(cnt)
        for col, cnt in missing_counts.items()
        if int(cnt) > 0
    }


def report_exact_duplicates(df: pd.DataFrame) -> int:
    """Check for completely duplicated rows, handling array-valued columns safely."""
    print("\n3. Exact Duplicate Row Check")
    print("-" * 40)
    hashable_df = df.copy()
    for col in hashable_df.columns:
        if hashable_df[col].dtype == "object":
            hashable_df[col] = hashable_df[col].map(_make_hashable)

    dup_mask = hashable_df.duplicated(keep=False)
    extra_dup_count = int(hashable_df.duplicated(keep="first").sum())
    print(f"Completely duplicated extra rows: {extra_dup_count}")

    if extra_dup_count > 0:
        print("Sample duplicated rows (first 10):")
        print(df.loc[dup_mask].head(10).to_string(index=False))

    return extra_dup_count


def report_composite_key_uniqueness(df: pd.DataFrame) -> int:
    """Check uniqueness of (session_key, driver_number, lap_number)."""
    print("\n4. Composite Key Uniqueness Check")
    print("-" * 40)
    missing_keys = [col for col in COMPOSITE_KEY_COLUMNS if col not in df.columns]
    if missing_keys:
        print(f"Cannot check uniqueness; missing key column(s): {missing_keys}")
        return -1

    dup_mask = df.duplicated(subset=list(COMPOSITE_KEY_COLUMNS), keep=False)
    extra_dup_count = int(df.duplicated(subset=list(COMPOSITE_KEY_COLUMNS), keep="first").sum())
    is_unique = extra_dup_count == 0

    print(f"Key columns: {list(COMPOSITE_KEY_COLUMNS)}")
    print(f"Is composite key unique? {is_unique}")
    print(f"Extra duplicate key rows: {extra_dup_count}")

    if not is_unique:
        cols_to_show = [c for c in [*COMPOSITE_KEY_COLUMNS, "date_start", "lap_duration"] if c in df.columns]
        print("Duplicate composite key records:")
        print(df.loc[dup_mask, cols_to_show].to_string(index=False))

    return extra_dup_count


def report_driver_and_lap_coverage(df: pd.DataFrame) -> None:
    """Display unique driver count and lap-number range."""
    print("\n5. Driver & Lap Coverage")
    print("-" * 40)
    if "driver_number" in df.columns:
        unique_drivers = sorted(df["driver_number"].dropna().unique().tolist())
        print(f"Unique drivers: {len(unique_drivers)}")
        print(f"Driver numbers: {unique_drivers}")
    else:
        print("Column 'driver_number' not found.")

    if "lap_number" in df.columns and not df["lap_number"].dropna().empty:
        min_lap = int(df["lap_number"].min())
        max_lap = int(df["lap_number"].max())
        unique_laps = int(df["lap_number"].nunique())
        print(f"Lap-number range: {min_lap} to {max_lap} ({unique_laps} distinct lap numbers)")
    else:
        print("Column 'lap_number' missing or empty.")


def report_numeric_descriptive_stats(df: pd.DataFrame) -> None:
    """Print count, mean, std, min, median, 75th percentile, and max for numeric columns."""
    print("\n6. Numerical Descriptive Statistics")
    print("-" * 40)
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        print("No numerical columns found.")
        return

    summary = numeric_df.describe(percentiles=[0.5, 0.75]).T
    stats = summary[["count", "mean", "std", "min", "50%", "75%", "max"]].rename(
        columns={"50%": "median"}
    )
    print(stats.round(3).to_string())


def report_duration_anomalies(df: pd.DataFrame) -> tuple[dict[str, int], dict[str, int], int]:
    """Investigate non-positive, missing, and outlier values in lap and sector durations."""
    print("\n7. Duration Columns Investigation (lap_duration & sectors)")
    print("-" * 40)
    non_positive_counts: dict[str, int] = {}
    outlier_counts: dict[str, int] = {}

    context_cols = [
        col
        for col in ("driver_number", "lap_number", "is_pit_out_lap", *DURATION_COLUMNS)
        if col in df.columns
    ]

    for col in DURATION_COLUMNS:
        if col not in df.columns:
            print(f"\n[{col}] Column not found.")
            continue

        series = df[col]
        valid = series.dropna()
        non_pos_mask = series <= 0
        non_pos_count = int(non_pos_mask.sum())
        non_positive_counts[col] = non_pos_count

        missing_mask = series.isna()
        missing_count = int(missing_mask.sum())

        print(f"\n[{col}]")
        print(f"  Missing: {missing_count} | Non-positive (<= 0): {non_pos_count}")

        if missing_count > 0 and "lap_number" in df.columns:
            missing_laps = sorted(df.loc[missing_mask, "lap_number"].dropna().unique().tolist())
            print(f"  Missing occurs on lap numbers: {missing_laps}")

        if non_pos_count > 0:
            print("  Non-positive rows:")
            print(df.loc[non_pos_mask, context_cols].to_string(index=False))

        if len(valid) >= 4:
            q1 = float(valid.quantile(0.25))
            q3 = float(valid.quantile(0.75))
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            low_mask = series < lower_bound
            high_mask = series > upper_bound
            total_outliers = int((low_mask | high_mask).sum())
            outlier_counts[col] = total_outliers

            print(
                f"  IQR bounds: [{lower_bound:.3f}s, {upper_bound:.3f}s] | "
                f"Low outliers: {int(low_mask.sum())}, High outliers: {int(high_mask.sum())}"
            )
            if total_outliers > 0:
                outlier_rows = df.loc[low_mask | high_mask, context_cols].sort_values(
                    by=col, ascending=False
                )
                print("  Top 5 most extreme IQR-flagged rows (by value desc):")
                print(outlier_rows.head(5).to_string(index=False))
                if int(low_mask.sum()) > 0:
                    print("  Low-outlier rows:")
                    print(df.loc[low_mask, context_cols].to_string(index=False))
        else:
            outlier_counts[col] = 0

    mismatch_count = 0
    if all(col in df.columns for col in DURATION_COLUMNS):
        complete_mask = df[list(DURATION_COLUMNS)].notna().all(axis=1)
        sector_sum = (
            df.loc[complete_mask, "duration_sector_1"]
            + df.loc[complete_mask, "duration_sector_2"]
            + df.loc[complete_mask, "duration_sector_3"]
        )
        diff = (df.loc[complete_mask, "lap_duration"] - sector_sum).abs()
        mismatch_mask = diff > 0.01
        mismatch_count = int(mismatch_mask.sum())
        print(
            f"\n[Consistency] Rows with all durations present where "
            f"|lap_duration - sum(sectors)| > 0.01s: {mismatch_count} / {int(complete_mask.sum())}"
        )
        if mismatch_count > 0:
            sample_idx = diff[mismatch_mask].index[:5]
            print(df.loc[sample_idx, context_cols].to_string(index=False))

    return non_positive_counts, outlier_counts, mismatch_count


def report_missing_speeds(df: pd.DataFrame) -> dict[str, int]:
    """Investigate missing i1_speed and st_speed values by driver and lap number."""
    print("\n8. Missing Speed Measurements (i1_speed & st_speed)")
    print("-" * 40)
    missing_speed_counts: dict[str, int] = {}

    for col in SPEED_COLUMNS_TO_INVESTIGATE:
        if col not in df.columns:
            print(f"\n[{col}] Column not found.")
            continue

        missing_mask = df[col].isna()
        missing_count = int(missing_mask.sum())
        missing_speed_counts[col] = missing_count
        pct = (missing_count / len(df) * 100.0) if len(df) > 0 else 0.0
        print(f"\n[{col}] Total missing: {missing_count} / {len(df)} ({pct:.2f}%)")

        if missing_count == 0:
            continue

        missing_rows = df.loc[missing_mask]

        if "driver_number" in df.columns:
            by_driver = (
                missing_rows.groupby("driver_number")["lap_number"]
                .agg(missing_count="count", lap_numbers=lambda s: sorted(s.tolist()))
                .reset_index()
                .sort_values(by=["missing_count", "driver_number"], ascending=[False, True])
            )
            print("  Missing by driver_number:")
            print(by_driver.to_string(index=False))

        if "lap_number" in df.columns:
            by_lap = (
                missing_rows.groupby("lap_number")["driver_number"]
                .agg(missing_count="count", driver_numbers=lambda s: sorted(s.tolist()))
                .reset_index()
                .sort_values(by=["missing_count", "lap_number"], ascending=[False, True])
            )
            print("  Missing by lap_number (top 15 laps):")
            print(by_lap.head(15).to_string(index=False))

        if "is_pit_out_lap" in df.columns:
            pit_out_missing = int(missing_rows["is_pit_out_lap"].sum())
            print(f"  Missing rows flagged as is_pit_out_lap=True: {pit_out_missing} / {missing_count}")

    if all(col in df.columns for col in SPEED_COLUMNS_TO_INVESTIGATE):
        both_missing = int((df["i1_speed"].isna() & df["st_speed"].isna()).sum())
        print(f"\nRows missing BOTH i1_speed and st_speed simultaneously: {both_missing}")

    return missing_speed_counts


def report_quality_summary(summary: ProfilingSummary) -> None:
    """Print a concise synthesis of observed data-quality considerations."""
    print("\n9. Summary of Potential Data-Quality Concerns")
    print("-" * 40)
    concerns: list[str] = []

    if summary.columns_with_missing:
        formatted = ", ".join(
            f"{col} ({cnt})" for col, cnt in summary.columns_with_missing.items()
        )
        concerns.append(f"Missing values present in {len(summary.columns_with_missing)} columns: {formatted}.")
    else:
        concerns.append("No missing values detected in any column.")

    if summary.exact_duplicate_rows > 0:
        concerns.append(f"Found {summary.exact_duplicate_rows} exact duplicate row(s).")
    if summary.composite_key_duplicates > 0:
        concerns.append(
            f"Composite key (session_key, driver_number, lap_number) has "
            f"{summary.composite_key_duplicates} duplicate row(s)."
        )

    non_pos = {k: v for k, v in summary.non_positive_duration_counts.items() if v > 0}
    if non_pos:
        concerns.append(f"Non-positive duration values detected: {non_pos}.")

    outliers = {k: v for k, v in summary.outlier_duration_counts.items() if v > 0}
    if outliers:
        concerns.append(
            f"High/low IQR duration outliers detected (likely pit in/out laps, lap 1, or neutralisations): {outliers}."
        )

    if summary.sector_sum_mismatch_count > 0:
        concerns.append(
            f"{summary.sector_sum_mismatch_count} row(s) have |lap_duration - sum(sectors)| > 0.01s."
        )

    missing_speeds = {k: v for k, v in summary.missing_speed_counts.items() if v > 0}
    if missing_speeds:
        concerns.append(f"Incomplete speed-trap measurements: {missing_speeds}.")

    if summary.unhashable_columns:
        concerns.append(
            f"Nested array/sequence columns {summary.unhashable_columns} require special handling "
            "for hashing, deduplication, and tabular storage."
        )

    for idx, concern in enumerate(concerns, start=1):
        print(f"  {idx}. {concern}")


def profile_dataset(path: Path = DEFAULT_DATASET_PATH) -> ProfilingSummary:
    """Run all read-only profiling checks on the given Parquet file."""
    print("APEX - Raw Lap Data Profiling")
    print("=" * 40)
    print(f"Dataset path: {path}")

    df = load_lap_dataset(path)
    unhashable_cols = report_dimensions_and_schema(df)
    columns_with_missing = report_missing_values(df)
    exact_duplicates = report_exact_duplicates(df)
    composite_duplicates = report_composite_key_uniqueness(df)
    report_driver_and_lap_coverage(df)
    report_numeric_descriptive_stats(df)
    non_positive_counts, outlier_counts, mismatch_count = report_duration_anomalies(df)
    missing_speed_counts = report_missing_speeds(df)

    summary = ProfilingSummary(
        row_count=len(df),
        column_count=len(df.columns),
        columns_with_missing=columns_with_missing,
        exact_duplicate_rows=exact_duplicates,
        composite_key_duplicates=composite_duplicates,
        non_positive_duration_counts=non_positive_counts,
        outlier_duration_counts=outlier_counts,
        sector_sum_mismatch_count=mismatch_count,
        missing_speed_counts=missing_speed_counts,
        unhashable_columns=unhashable_cols,
    )
    report_quality_summary(summary)
    return summary


def main() -> int:
    """Entrypoint for profiling the raw 2024 Bahrain GP lap Parquet file."""
    try:
        profile_dataset(DEFAULT_DATASET_PATH)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
