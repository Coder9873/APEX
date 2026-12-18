"""Initial validation functions for raw Formula 1 lap datasets."""

from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "session_key",
    "driver_number",
    "lap_number",
    "lap_duration",
    "duration_sector_1",
    "duration_sector_2",
    "duration_sector_3",
    "is_pit_out_lap",
)

KEY_COLUMNS: tuple[str, ...] = (
    "session_key",
    "driver_number",
    "lap_number",
)

DURATION_COLUMNS: tuple[str, ...] = (
    "lap_duration",
    "duration_sector_1",
    "duration_sector_2",
    "duration_sector_3",
)


def validate_required_columns(df: pd.DataFrame) -> None:
    """Validate that all columns required for lap cleaning are present.

    Ensures downstream validation and strategy-cleaning steps can rely on a
    consistent base schema before inspecting key integrity or measurements.

    Args:
        df: Raw or staging lap DataFrame. The DataFrame is not modified.

    Raises:
        ValueError: If one or more required columns are missing.
    """
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Lap DataFrame is missing required column(s): {missing_columns}"
        )


def validate_key_integrity(df: pd.DataFrame) -> None:
    """Validate that the composite key ``(session_key, driver_number, lap_number)`` is complete and unique.

    Guarantees each row maps unambiguously to a single driver lap within a
    session before pit-stop or stint metadata is joined.

    Args:
        df: Lap DataFrame containing the composite key columns. The DataFrame
            is not modified.

    Raises:
        ValueError: If any key column is missing, contains null values, or has
            duplicate ``(session_key, driver_number, lap_number)`` entries.
    """
    missing_keys = [col for col in KEY_COLUMNS if col not in df.columns]
    if missing_keys:
        raise ValueError(
            f"Cannot validate key integrity; missing key column(s): {missing_keys}"
        )

    # Reject nulls in any component of the composite primary key.
    null_counts = {
        col: int(df[col].isna().sum())
        for col in KEY_COLUMNS
        if df[col].isna().any()
    }
    if null_counts:
        raise ValueError(
            f"Composite key columns contain null values: {null_counts}"
        )

    # Reject duplicate (session_key, driver_number, lap_number) combinations.
    duplicate_mask = df.duplicated(subset=list(KEY_COLUMNS), keep=False)
    if duplicate_mask.any():
        duplicate_row_count = int(duplicate_mask.sum())
        raise ValueError(
            "Composite key (session_key, driver_number, lap_number) is not unique; "
            f"found {duplicate_row_count} conflicting row(s)."
        )


def validate_positive_durations(df: pd.DataFrame) -> None:
    """Validate that all non-null lap and sector durations are strictly positive.

    Catches corrupt zero or negative timing values while preserving missing
    sector measurements (such as dropped Sector 1 values) as valid ``NaN``s.

    Args:
        df: Lap DataFrame containing ``lap_duration`` and sector duration
            columns. The DataFrame is not modified.

    Raises:
        ValueError: If any duration column is missing or contains a non-null
            value that is less than or equal to zero.
    """
    missing_duration_cols = [col for col in DURATION_COLUMNS if col not in df.columns]
    if missing_duration_cols:
        raise ValueError(
            f"Cannot validate durations; missing column(s): {missing_duration_cols}"
        )

    # Evaluate only non-null values so legitimate missing sector timings pass.
    invalid_counts: dict[str, int] = {}
    for col in DURATION_COLUMNS:
        non_null_values = df[col].dropna()
        non_positive_count = int((non_null_values <= 0).sum())
        if non_positive_count > 0:
            invalid_counts[col] = non_positive_count

    if invalid_counts:
        raise ValueError(
            "Non-null duration values must be strictly positive (> 0); "
            f"found zero or negative value(s): {invalid_counts}"
        )


def validate_sector_sum(df: pd.DataFrame, tolerance: float = 0.01) -> None:
    """Validate that complete sector durations sum to ``lap_duration`` within ``tolerance``.

    Checks timing consistency across rows where ``lap_duration`` and all three
    sector durations are present. Rows missing one or more timing fields are
    skipped without modification or imputation.

    Args:
        df: Lap DataFrame containing ``lap_duration`` and sector duration
            columns. The DataFrame is not modified.
        tolerance: Maximum allowed absolute difference in seconds between
            ``lap_duration`` and the sum of sectors 1–3. Must be non-negative.

    Raises:
        ValueError: If ``tolerance`` is negative, any required duration column
            is missing, or any complete row exceeds ``tolerance``.
    """
    if pd.isna(tolerance) or tolerance < 0:
        raise ValueError(f"tolerance must be non-negative; got {tolerance!r}.")

    missing_duration_cols = [col for col in DURATION_COLUMNS if col not in df.columns]
    if missing_duration_cols:
        raise ValueError(
            f"Cannot validate sector sum; missing column(s): {missing_duration_cols}"
        )

    complete_mask = df[list(DURATION_COLUMNS)].notna().all(axis=1)
    if not complete_mask.any():
        return

    sector_sum = (
        df.loc[complete_mask, "duration_sector_1"]
        + df.loc[complete_mask, "duration_sector_2"]
        + df.loc[complete_mask, "duration_sector_3"]
    )
    differences = (df.loc[complete_mask, "lap_duration"] - sector_sum).abs()
    exceeds_mask = differences > tolerance

    if exceeds_mask.any():
        inconsistent_count = int(exceeds_mask.sum())
        max_diff = float(differences.loc[exceeds_mask].max())
        raise ValueError(
            f"Sector sum differs from lap_duration by more than {tolerance}s in "
            f"{inconsistent_count} row(s); maximum observed difference: {max_diff:.6f}s."
        )
