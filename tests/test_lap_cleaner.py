"""Unit tests for initial lap validation functions in ``apex.cleaning.lap_cleaner``."""

from __future__ import annotations

import pandas as pd
import pytest

from apex.cleaning.lap_cleaner import (
    validate_key_integrity,
    validate_positive_durations,
    validate_required_columns,
    validate_sector_sum,
)


def _make_valid_lap_df() -> pd.DataFrame:
    """Build a minimal valid synthetic lap DataFrame for independent test cases."""
    return pd.DataFrame(
        {
            "session_key": [9472, 9472],
            "driver_number": [1, 2],
            "lap_number": [10, 10],
            "lap_duration": [95.4, 98.1],
            "duration_sector_1": [30.1, 31.2],
            "duration_sector_2": [41.5, 42.6],
            "duration_sector_3": [23.8, 24.3],
            "is_pit_out_lap": [False, False],
        }
    )


def test_validate_required_columns_passes_when_all_required_columns_exist() -> None:
    df = _make_valid_lap_df()
    validate_required_columns(df)


def test_validate_required_columns_raises_when_columns_missing() -> None:
    df = _make_valid_lap_df().drop(columns=["duration_sector_1", "is_pit_out_lap"])

    with pytest.raises(ValueError, match="missing required column"):
        validate_required_columns(df)


def test_validate_key_integrity_passes_for_complete_unique_keys() -> None:
    df = pd.DataFrame(
        {
            "session_key": [9472, 9472, 9472],
            "driver_number": [1, 1, 2],
            "lap_number": [1, 2, 1],
        }
    )
    validate_key_integrity(df)


def test_validate_key_integrity_raises_when_key_contains_null() -> None:
    df = pd.DataFrame(
        {
            "session_key": [9472, 9472],
            "driver_number": [1, None],
            "lap_number": [1, 2],
        }
    )

    with pytest.raises(ValueError, match="null"):
        validate_key_integrity(df)


def test_validate_key_integrity_raises_when_duplicate_keys_exist() -> None:
    df = pd.DataFrame(
        {
            "session_key": [9472, 9472],
            "driver_number": [2, 2],
            "lap_number": [11, 11],
        }
    )

    with pytest.raises(ValueError, match="not unique"):
        validate_key_integrity(df)


def test_validate_positive_durations_passes_when_all_non_null_durations_positive() -> None:
    df = _make_valid_lap_df()
    validate_positive_durations(df)


def test_validate_positive_durations_passes_when_sector_durations_contain_nan() -> None:
    df = pd.DataFrame(
        {
            "lap_duration": [97.088, 170.266],
            "duration_sector_1": [float("nan"), float("nan")],
            "duration_sector_2": [42.126, 42.630],
            "duration_sector_3": [24.051, 23.793],
        }
    )
    validate_positive_durations(df)


def test_validate_positive_durations_raises_when_duration_is_zero() -> None:
    df = pd.DataFrame(
        {
            "lap_duration": [95.0],
            "duration_sector_1": [0.0],
            "duration_sector_2": [41.0],
            "duration_sector_3": [24.0],
        }
    )

    with pytest.raises(ValueError, match="strictly positive"):
        validate_positive_durations(df)


def test_validate_positive_durations_raises_when_duration_is_negative() -> None:
    df = pd.DataFrame(
        {
            "lap_duration": [95.0],
            "duration_sector_1": [30.0],
            "duration_sector_2": [-1.2],
            "duration_sector_3": [24.0],
        }
    )

    with pytest.raises(ValueError, match="strictly positive"):
        validate_positive_durations(df)


def test_validate_sector_sum_passes_within_default_tolerance() -> None:
    df = pd.DataFrame(
        {
            "lap_duration": [95.400, 98.105],
            "duration_sector_1": [30.100, 31.200],
            "duration_sector_2": [41.500, 42.600],
            "duration_sector_3": [23.800, 24.300],
        }
    )
    validate_sector_sum(df)


def test_validate_sector_sum_passes_at_exact_tolerance_boundary() -> None:
    df = pd.DataFrame(
        {
            "lap_duration": [0.02],
            "duration_sector_1": [0.005],
            "duration_sector_2": [0.003],
            "duration_sector_3": [0.002],
        }
    )

    sector_sum = (
        df["duration_sector_1"]
        + df["duration_sector_2"]
        + df["duration_sector_3"]
    )
    tolerance = abs(df["lap_duration"].iloc[0] - sector_sum.iloc[0])

    validate_sector_sum(df, tolerance=tolerance)

def test_validate_sector_sum_raises_when_difference_exceeds_tolerance() -> None:
    df = pd.DataFrame(
        {
            "lap_duration": [95.02],
            "duration_sector_1": [30.00],
            "duration_sector_2": [40.00],
            "duration_sector_3": [25.00],
        }
    )

    with pytest.raises(ValueError, match="more than 0.01s"):
        validate_sector_sum(df)


def test_validate_sector_sum_skips_rows_with_missing_sector_values() -> None:
    df = pd.DataFrame(
        {
            "lap_duration": [95.000, 97.088],
            "duration_sector_1": [30.000, float("nan")],
            "duration_sector_2": [40.000, 42.126],
            "duration_sector_3": [25.000, 24.051],
        }
    )
    validate_sector_sum(df)


def test_validate_sector_sum_passes_when_no_complete_timing_rows_exist() -> None:
    df = pd.DataFrame(
        {
            "lap_duration": [97.088, float("nan")],
            "duration_sector_1": [float("nan"), 31.000],
            "duration_sector_2": [42.126, 42.000],
            "duration_sector_3": [24.051, 24.000],
        }
    )
    validate_sector_sum(df)


def test_validate_sector_sum_raises_for_negative_tolerance() -> None:
    df = _make_valid_lap_df()

    with pytest.raises(ValueError, match="non-negative"):
        validate_sector_sum(df, tolerance=-0.01)


def test_validate_sector_sum_raises_for_nan_tolerance() -> None:
    df = _make_valid_lap_df()

    with pytest.raises(ValueError, match="non-negative"):
        validate_sector_sum(df, tolerance=float("nan"))


def test_validate_sector_sum_raises_when_duration_columns_missing() -> None:
    df = _make_valid_lap_df().drop(columns=["duration_sector_2"])

    with pytest.raises(ValueError, match="missing column"):
        validate_sector_sum(df)
