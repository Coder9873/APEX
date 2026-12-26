"""Initial validation functions for raw Formula 1 lap datasets."""

from __future__ import annotations

import logging
from typing import Literal
import warnings

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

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

PIT_REQUIRED_COLUMNS: tuple[str, ...] = (
    "session_key",
    "driver_number",
    "lap_number",
    "pit_duration",
)

PIT_ENRICHMENT_COLUMNS: tuple[str, ...] = (
    "has_pit_stop",
    "pit_duration",
)

STINT_REQUIRED_COLUMNS: tuple[str, ...] = (
    "session_key",
    "driver_number",
    "stint_number",
    "lap_start",
    "lap_end",
    "compound",
    "tyre_age_at_start",
)

STINT_INTEGER_COLUMNS: tuple[str, ...] = (
    "session_key",
    "driver_number",
    "stint_number",
    "lap_start",
    "lap_end",
    "tyre_age_at_start",
)

STINT_ENRICHMENT_COLUMNS: tuple[str, ...] = (
    "stint_number",
    "compound",
    "tyre_age_at_start",
    "tyre_age_on_lap",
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


def _is_valid_integer_key(series: pd.Series) -> bool:
    """Return True when a Series uses a non-boolean integer dtype."""
    return bool(
        pd.api.types.is_integer_dtype(series.dtype)
        and not pd.api.types.is_bool_dtype(series.dtype)
    )


def _validate_compatible_key_dtypes(
    laps_df: pd.DataFrame,
    pit_df: pd.DataFrame,
) -> None:
    """Verify that composite key columns have compatible non-boolean integer dtypes."""
    for col in KEY_COLUMNS:
        if not laps_df.empty and not _is_valid_integer_key(laps_df[col]):
            raise ValueError(
                f"laps_df key column '{col}' must have an integer dtype; "
                f"got {laps_df[col].dtype}."
            )
        if not pit_df.empty and not _is_valid_integer_key(pit_df[col]):
            raise ValueError(
                f"pit_df key column '{col}' must have an integer dtype; "
                f"got {pit_df[col].dtype}."
            )


def enrich_laps_with_pit_stops(
    laps_df: pd.DataFrame,
    pit_df: pd.DataFrame,
    *,
    on_unmatched: Literal["warn", "raise"] = "warn",
) -> pd.DataFrame:
    """Enrich lap records with pit-stop flags and durations by composite key.

    Matches ``pit_df`` onto ``laps_df`` using ``(session_key, driver_number,
    lap_number)`` without mutating either input DataFrame, altering row order or
    index, or replacing missing ``pit_duration`` values with zero.

    Args:
        laps_df: Lap DataFrame containing the composite key columns and not
            already containing ``has_pit_stop`` or ``pit_duration``.
        pit_df: Pit-stop DataFrame containing the composite key columns and
            ``pit_duration``, or an empty DataFrame (including zero columns).
        on_unmatched: How to handle pit-stop records whose composite key does
            not exist in ``laps_df``: ``"warn"`` (emit warning) or ``"raise"``
            (raise ``ValueError``).

    Returns:
        A new DataFrame preserving all original lap rows, columns, ordering,
        and index, with ``has_pit_stop`` (``bool``) and ``pit_duration``
        (``float64``) appended.

    Raises:
        ValueError: If ``on_unmatched`` is invalid, target columns already
            exist on ``laps_df``, required columns are missing, key integrity or
            dtype compatibility checks fail, ``pit_duration`` is non-numeric, or
            unmatched pit records exist when ``on_unmatched="raise"``.
    """
    if on_unmatched not in {"warn", "raise"}:
        raise ValueError(
            f"on_unmatched must be 'warn' or 'raise'; got {on_unmatched!r}."
        )

    existing_target_cols = [
        col for col in PIT_ENRICHMENT_COLUMNS if col in laps_df.columns
    ]
    if existing_target_cols:
        raise ValueError(
            "laps_df already contains target enrichment column(s): "
            f"{existing_target_cols}"
        )

    validate_key_integrity(laps_df)

    # Handle empty pit DataFrames (including zero-column inputs from empty API responses).
    if pit_df.empty:
        if len(pit_df.columns) > 0:
            missing_pit_cols = [
                col for col in PIT_REQUIRED_COLUMNS if col not in pit_df.columns
            ]
            if missing_pit_cols:
                raise ValueError(
                    f"pit_df is missing required column(s): {missing_pit_cols}"
                )
        _validate_compatible_key_dtypes(laps_df, pit_df)
        enriched = laps_df.copy()
        enriched["has_pit_stop"] = pd.Series(False, index=enriched.index, dtype=bool)
        enriched["pit_duration"] = pd.Series(
            np.nan, index=enriched.index, dtype="float64"
        )
        return enriched

    missing_pit_cols = [col for col in PIT_REQUIRED_COLUMNS if col not in pit_df.columns]
    if missing_pit_cols:
        raise ValueError(
            f"pit_df is missing required column(s): {missing_pit_cols}"
        )

    validate_key_integrity(pit_df)
    _validate_compatible_key_dtypes(laps_df, pit_df)

    pit_projection = pit_df[list(PIT_REQUIRED_COLUMNS)].copy()
    pit_projection["pit_duration"] = pd.to_numeric(
        pit_projection["pit_duration"], errors="raise"
    ).astype("float64")

    # Detect pit records that do not match any row in laps_df so they are never
    # silently discarded by the left join.
    unmatched_check = pit_projection[list(KEY_COLUMNS)].merge(
        laps_df[list(KEY_COLUMNS)],
        on=list(KEY_COLUMNS),
        how="left",
        indicator=True,
    )
    unmatched_rows = unmatched_check.loc[
        unmatched_check["_merge"] == "left_only", list(KEY_COLUMNS)
    ]
    if not unmatched_rows.empty:
        unmatched_keys = [
            tuple(int(val) for val in row)
            for row in unmatched_rows.itertuples(index=False, name=None)
        ]
        message = (
            f"Found {len(unmatched_keys)} unmatched pit-stop record(s) not present in "
            f"laps_df for (session_key, driver_number, lap_number): {unmatched_keys}"
        )
        if on_unmatched == "raise":
            raise ValueError(message)
        logger.warning(message)
        warnings.warn(message, UserWarning, stacklevel=2)

    enriched = pd.merge(
        laps_df,
        pit_projection,
        on=list(KEY_COLUMNS),
        how="left",
        sort=False,
        validate="one_to_one",
        indicator="_pit_match",
    )
    enriched.index = laps_df.index

    # Derive has_pit_stop from successful key match rather than pit_duration.notna()
    # so matched pit stops with missing pit_duration still report True.
    enriched["has_pit_stop"] = (enriched["_pit_match"] == "both").astype(bool)
    enriched["pit_duration"] = enriched["pit_duration"].astype("float64")
    expected_columns = [*laps_df.columns.tolist(), *PIT_ENRICHMENT_COLUMNS]
    return enriched[expected_columns]


def _validate_stint_ranges_no_overlap(stints_df: pd.DataFrame) -> None:
    """Reject overlapping stint lap intervals within the same session and driver."""
    ordered = stints_df.sort_values(
        by=["session_key", "driver_number", "lap_start", "lap_end", "stint_number"]
    )
    for (session_key, driver_number), group in ordered.groupby(
        ["session_key", "driver_number"], sort=False
    ):
        prev_end: int | None = None
        prev_stint: int | None = None
        prev_start: int | None = None
        for row in group.itertuples(index=False):
            curr_start = int(row.lap_start)
            curr_end = int(row.lap_end)
            curr_stint = int(row.stint_number)
            if prev_end is not None and curr_start <= prev_end:
                raise ValueError(
                    "Overlapping stint lap ranges for "
                    f"(session_key={int(session_key)}, driver_number={int(driver_number)}): "
                    f"stint {prev_stint} ({prev_start}-{prev_end}) overlaps "
                    f"stint {curr_stint} ({curr_start}-{curr_end})."
                )
            prev_start = curr_start
            prev_end = curr_end
            prev_stint = curr_stint


STINT_UNMATCHED_POLICIES: tuple[str, ...] = ("raise", "allow_incomplete")


def _format_lap_key_sample(
    laps_df: pd.DataFrame,
    positions: np.ndarray,
    limit: int = 5,
) -> list[tuple[int, int, int]]:
    """Return up to ``limit`` (session_key, driver_number, lap_number) tuples."""
    return [
        tuple(int(v) for v in row)
        for row in laps_df.iloc[positions[:limit]][list(KEY_COLUMNS)].itertuples(
            index=False, name=None
        )
    ]


def _validate_unmatched_laps_policy(
    laps_df: pd.DataFrame,
    unmatched_positions: np.ndarray,
    on_unmatched: Literal["raise", "allow_incomplete"],
) -> None:
    """Enforce ``on_unmatched`` policy for laps with no matching stint."""
    if len(unmatched_positions) == 0:
        return

    unmatched_sample = _format_lap_key_sample(laps_df, unmatched_positions)
    if on_unmatched == "raise":
        raise ValueError(
            f"{len(unmatched_positions)} lap(s) had no matching stint for "
            f"(session_key, driver_number, lap_number); sample: {unmatched_sample}"
        )

    if "lap_duration" not in laps_df.columns:
        raise ValueError(
            f"Cannot apply on_unmatched='allow_incomplete' to "
            f"{len(unmatched_positions)} unmatched lap(s) because laps_df is "
            f"missing the 'lap_duration' column; sample: {unmatched_sample}"
        )

    unmatched_durations = laps_df.iloc[unmatched_positions]["lap_duration"]
    complete_mask = unmatched_durations.notna().to_numpy()
    if complete_mask.any():
        complete_positions = unmatched_positions[complete_mask]
        complete_sample = _format_lap_key_sample(laps_df, complete_positions)
        raise ValueError(
            f"{len(complete_positions)} unmatched lap(s) have non-null lap_duration "
            "and cannot be retained under on_unmatched='allow_incomplete'; "
            f"sample: {complete_sample}"
        )


def enrich_laps_with_stints(
    laps_df: pd.DataFrame,
    stints_df: pd.DataFrame,
    *,
    on_unmatched: Literal["raise", "allow_incomplete"] = "raise",
) -> pd.DataFrame:
    """Enrich lap records with stint metadata and calculated lap-level tyre age.

    Matches each lap in ``laps_df`` to a unique stint in ``stints_df`` where
    ``session_key`` and ``driver_number`` match and
    ``lap_start <= lap_number <= lap_end``. Preserves input DataFrames, row
    order, index, and existing columns.

    Args:
        laps_df: Lap DataFrame containing ``(session_key, driver_number,
            lap_number)`` and not already containing any stint enrichment columns.
            When ``on_unmatched="allow_incomplete"`` and any lap is unmatched,
            ``lap_duration`` must also be present.
        stints_df: Stint DataFrame containing ``session_key``, ``driver_number``,
            ``stint_number``, ``lap_start``, ``lap_end``, ``compound``, and
            ``tyre_age_at_start``.
        on_unmatched: Policy for laps matching zero stints:
            - ``"raise"`` (default): Raise ``ValueError`` for any unmatched lap.
            - ``"allow_incomplete"``: Retain unmatched laps only if their
              ``lap_duration`` is missing/null, leaving all four stint enrichment
              columns missing (nullable ``Int64`` for integer columns, ``None``
              for ``compound``). Unmatched laps with non-null ``lap_duration``
              still raise ``ValueError``.

    Returns:
        A new DataFrame with original columns preserved in order, followed by
        ``stint_number``, ``compound``, ``tyre_age_at_start``, and
        ``tyre_age_on_lap``. When all laps match, integer enrichment columns
        retain ``int64`` dtype; when unmatched incomplete laps are retained,
        they use nullable ``Int64`` dtype with ``pd.NA`` for unmatched rows.

    Raises:
        ValueError: If ``on_unmatched`` is invalid, target columns already exist,
            required columns are missing, keys contain nulls/duplicates or
            incompatible dtypes, stint boundaries are invalid or overlapping,
            any lap matches multiple stints, or an unmatched lap violates the
            selected ``on_unmatched`` policy.
    """
    if on_unmatched not in STINT_UNMATCHED_POLICIES:
        raise ValueError(
            f"Invalid on_unmatched policy: {on_unmatched!r}. "
            f"Expected one of {list(STINT_UNMATCHED_POLICIES)}."
        )

    existing_target_cols = [
        col for col in STINT_ENRICHMENT_COLUMNS if col in laps_df.columns
    ]
    if existing_target_cols:
        raise ValueError(
            "laps_df already contains target enrichment column(s): "
            f"{existing_target_cols}"
        )

    validate_key_integrity(laps_df)
    if not laps_df.empty:
        for col in KEY_COLUMNS:
            if not _is_valid_integer_key(laps_df[col]):
                raise ValueError(
                    f"laps_df key column '{col}' must have an integer dtype; "
                    f"got {laps_df[col].dtype}."
                )

    if stints_df.empty:
        if len(stints_df.columns) > 0:
            missing_stint_cols = [
                col for col in STINT_REQUIRED_COLUMNS if col not in stints_df.columns
            ]
            if missing_stint_cols:
                raise ValueError(
                    f"stints_df is missing required column(s): {missing_stint_cols}"
                )
        if laps_df.empty:
            enriched = laps_df.copy()
            enriched["stint_number"] = pd.Series(dtype="int64")
            enriched["compound"] = pd.Series(dtype="object")
            enriched["tyre_age_at_start"] = pd.Series(dtype="int64")
            enriched["tyre_age_on_lap"] = pd.Series(dtype="int64")
            return enriched
        if on_unmatched == "raise":
            raise ValueError(
                f"stints_df is empty; {len(laps_df)} lap(s) have no matching stint."
            )
        _validate_unmatched_laps_policy(
            laps_df,
            np.arange(len(laps_df), dtype=np.int64),
            on_unmatched,
        )
        enriched = laps_df.copy()
        enriched["stint_number"] = pd.Series(pd.NA, index=laps_df.index, dtype="Int64")
        enriched["compound"] = pd.Series(None, index=laps_df.index, dtype="object")
        enriched["tyre_age_at_start"] = pd.Series(
            pd.NA, index=laps_df.index, dtype="Int64"
        )
        enriched["tyre_age_on_lap"] = pd.Series(
            pd.NA, index=laps_df.index, dtype="Int64"
        )
        expected_columns = [*laps_df.columns.tolist(), *STINT_ENRICHMENT_COLUMNS]
        return enriched[expected_columns]

    missing_stint_cols = [
        col for col in STINT_REQUIRED_COLUMNS if col not in stints_df.columns
    ]
    if missing_stint_cols:
        raise ValueError(
            f"stints_df is missing required column(s): {missing_stint_cols}"
        )

    null_counts = {
        col: int(stints_df[col].isna().sum())
        for col in STINT_REQUIRED_COLUMNS
        if stints_df[col].isna().any()
    }
    if null_counts:
        raise ValueError(f"stints_df contains null values: {null_counts}")

    for col in STINT_INTEGER_COLUMNS:
        if not _is_valid_integer_key(stints_df[col]):
            raise ValueError(
                f"stints_df column '{col}' must have an integer dtype; "
                f"got {stints_df[col].dtype}."
            )

    stint_key_cols = ["session_key", "driver_number", "stint_number"]
    dup_stints = stints_df.duplicated(subset=stint_key_cols, keep=False)
    if dup_stints.any():
        raise ValueError(
            "Composite stint key (session_key, driver_number, stint_number) is not "
            f"unique; found {int(dup_stints.sum())} conflicting row(s)."
        )

    if (stints_df["stint_number"] <= 0).any():
        raise ValueError("stints_df 'stint_number' values must be positive (>= 1).")
    if (stints_df["lap_start"] <= 0).any() or (stints_df["lap_end"] <= 0).any():
        raise ValueError("stints_df 'lap_start' and 'lap_end' must be positive (>= 1).")
    if (stints_df["tyre_age_at_start"] < 0).any():
        raise ValueError("stints_df 'tyre_age_at_start' must be non-negative (>= 0).")
    if (stints_df["lap_start"] > stints_df["lap_end"]).any():
        raise ValueError("stints_df contains rows where lap_start > lap_end.")

    _validate_stint_ranges_no_overlap(stints_df)

    if laps_df.empty:
        enriched = laps_df.copy()
        enriched["stint_number"] = pd.Series(dtype="int64")
        enriched["compound"] = pd.Series(dtype="object")
        enriched["tyre_age_at_start"] = pd.Series(dtype="int64")
        enriched["tyre_age_on_lap"] = pd.Series(dtype="int64")
        return enriched

    # Match each lap row (tracked by _orig_pos) to stint intervals.
    laps_lookup = laps_df[list(KEY_COLUMNS)].copy()
    laps_lookup["_orig_pos"] = np.arange(len(laps_df), dtype=np.int64)

    stints_projection = stints_df[list(STINT_REQUIRED_COLUMNS)].copy()
    candidates = laps_lookup.merge(
        stints_projection,
        on=["session_key", "driver_number"],
        how="left",
    )
    in_range_mask = (
        candidates["lap_start"].notna()
        & (candidates["lap_number"] >= candidates["lap_start"])
        & (candidates["lap_number"] <= candidates["lap_end"])
    )
    matched = candidates.loc[in_range_mask].copy()

    match_counts = matched.groupby("_orig_pos").size().reindex(
        laps_lookup["_orig_pos"], fill_value=0
    )

    unmatched_positions = match_counts[match_counts == 0].index.to_numpy(dtype=np.int64)
    _validate_unmatched_laps_policy(laps_df, unmatched_positions, on_unmatched)

    multi_positions = match_counts[match_counts > 1].index.to_numpy(dtype=np.int64)
    if len(multi_positions) > 0:
        multi_sample = _format_lap_key_sample(laps_df, multi_positions)
        raise ValueError(
            f"{len(multi_positions)} lap(s) matched multiple stints for "
            f"(session_key, driver_number, lap_number); sample: {multi_sample}"
        )

    matched = matched.sort_values(by="_orig_pos").reset_index(drop=True)

    enriched = laps_df.copy()
    if len(unmatched_positions) == 0:
        enriched["stint_number"] = matched["stint_number"].to_numpy(dtype="int64")
        enriched["compound"] = matched["compound"].to_numpy()
        enriched["tyre_age_at_start"] = matched["tyre_age_at_start"].to_numpy(
            dtype="int64"
        )
        enriched["tyre_age_on_lap"] = matched["tyre_age_at_start"].to_numpy(
            dtype="int64"
        ) + (
            matched["lap_number"].to_numpy(dtype="int64")
            - matched["lap_start"].to_numpy(dtype="int64")
        )
    else:
        matched_pos = matched["_orig_pos"].to_numpy(dtype=np.int64)
        n_rows = len(laps_df)

        stint_number_arr = pd.array([pd.NA] * n_rows, dtype="Int64")
        tyre_age_start_arr = pd.array([pd.NA] * n_rows, dtype="Int64")
        tyre_age_lap_arr = pd.array([pd.NA] * n_rows, dtype="Int64")
        compound_arr = np.full(n_rows, None, dtype=object)

        stint_vals = matched["stint_number"].to_numpy(dtype="int64")
        age_start_vals = matched["tyre_age_at_start"].to_numpy(dtype="int64")
        lap_num_vals = matched["lap_number"].to_numpy(dtype="int64")
        lap_start_vals = matched["lap_start"].to_numpy(dtype="int64")
        age_lap_vals = age_start_vals + (lap_num_vals - lap_start_vals)

        stint_number_arr[matched_pos] = stint_vals
        tyre_age_start_arr[matched_pos] = age_start_vals
        tyre_age_lap_arr[matched_pos] = age_lap_vals
        compound_arr[matched_pos] = matched["compound"].to_numpy()

        enriched["stint_number"] = pd.Series(
            stint_number_arr, index=laps_df.index, dtype="Int64"
        )
        enriched["compound"] = pd.Series(
            compound_arr, index=laps_df.index, dtype="object"
        )
        enriched["tyre_age_at_start"] = pd.Series(
            tyre_age_start_arr, index=laps_df.index, dtype="Int64"
        )
        enriched["tyre_age_on_lap"] = pd.Series(
            tyre_age_lap_arr, index=laps_df.index, dtype="Int64"
        )

    expected_columns = [*laps_df.columns.tolist(), *STINT_ENRICHMENT_COLUMNS]
    return enriched[expected_columns]
