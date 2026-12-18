"""Unit tests for initial lap validation functions in ``apex.cleaning.lap_cleaner``."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from apex.cleaning.lap_cleaner import (
    enrich_laps_with_pit_stops,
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


def _make_enrichment_laps_df() -> pd.DataFrame:
    """Build a small multi-driver synthetic lap DataFrame for pit-enrichment tests."""
    return pd.DataFrame(
        {
            "session_key": [9472, 9472, 9472, 9472],
            "driver_number": [2, 1, 2, 1],
            "lap_number": [11, 17, 10, 18],
            "lap_duration": [132.438, 99.896, 161.860, 114.200],
            "extra_note": ["out_2", "in_1", "in_2", "out_1"],
        },
        index=pd.Index(["row_a", "row_b", "row_c", "row_d"], name="lap_row_id"),
    )


def _make_enrichment_pit_df() -> pd.DataFrame:
    """Build a matching synthetic pit DataFrame across multiple drivers."""
    return pd.DataFrame(
        {
            "session_key": [9472, 9472],
            "driver_number": [1, 2],
            "lap_number": [17, 10],
            "pit_duration": [25.0, 35.7],
        }
    )


def test_enrich_laps_with_pit_stops_matches_multiple_drivers_and_preserves_layout() -> None:
    laps_df = _make_enrichment_laps_df()
    pit_df = _make_enrichment_pit_df()
    laps_snapshot = laps_df.copy(deep=True)
    pit_snapshot = pit_df.copy(deep=True)

    enriched = enrich_laps_with_pit_stops(laps_df, pit_df)

    # Original DataFrames are untouched.
    assert laps_df.equals(laps_snapshot)
    assert pit_df.equals(pit_snapshot)

    # Original rows, ordering, index, and columns are preserved.
    assert enriched.index.equals(laps_df.index)
    assert enriched.index.name == "lap_row_id"
    assert enriched["lap_number"].tolist() == [11, 17, 10, 18]
    assert enriched["driver_number"].tolist() == [2, 1, 2, 1]
    assert enriched["extra_note"].tolist() == ["out_2", "in_1", "in_2", "out_1"]
    assert list(enriched.columns) == [
        *laps_df.columns.tolist(),
        "has_pit_stop",
        "pit_duration",
    ]

    # Matched pit flags and durations (missing values stay NaN, never 0.0).
    assert enriched["has_pit_stop"].dtype == bool
    assert enriched["pit_duration"].dtype == np.float64
    assert enriched["has_pit_stop"].tolist() == [False, True, True, False]
    assert pd.isna(enriched.loc["row_a", "pit_duration"])
    assert enriched.loc["row_b", "pit_duration"] == pytest.approx(25.0)
    assert enriched.loc["row_c", "pit_duration"] == pytest.approx(35.7)
    assert pd.isna(enriched.loc["row_d", "pit_duration"])


def test_enrich_laps_with_pit_stops_preserves_flag_when_pit_duration_is_missing() -> None:
    laps_df = _make_enrichment_laps_df()
    pit_df = pd.DataFrame(
        {
            "session_key": [9472],
            "driver_number": [2],
            "lap_number": [10],
            "pit_duration": [float("nan")],
        }
    )

    enriched = enrich_laps_with_pit_stops(laps_df, pit_df)

    assert enriched.loc["row_c", "has_pit_stop"] == True  # noqa: E712
    assert pd.isna(enriched.loc["row_c", "pit_duration"])
    assert enriched.loc["row_a", "has_pit_stop"] == False  # noqa: E712


def test_enrich_laps_with_pit_stops_handles_empty_and_zero_column_pit_dataframes() -> None:
    laps_df = _make_enrichment_laps_df()

    for empty_pit in (
        pd.DataFrame(),
        pd.DataFrame(
            columns=["session_key", "driver_number", "lap_number", "pit_duration"]
        ),
    ):
        enriched = enrich_laps_with_pit_stops(laps_df, empty_pit)
        assert enriched.index.equals(laps_df.index)
        assert enriched["has_pit_stop"].dtype == bool
        assert enriched["pit_duration"].dtype == np.float64
        assert not enriched["has_pit_stop"].any()
        assert enriched["pit_duration"].isna().all()


def test_enrich_laps_with_pit_stops_reports_unmatched_pit_records_in_warn_and_raise_modes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    laps_df = _make_enrichment_laps_df()
    pit_df = pd.DataFrame(
        {
            "session_key": [9472, 9472],
            "driver_number": [1, 99],
            "lap_number": [17, 45],
            "pit_duration": [25.0, 26.5],
        }
    )

    with caplog.at_level(logging.WARNING), pytest.warns(UserWarning, match="unmatched"):
        enriched = enrich_laps_with_pit_stops(laps_df, pit_df, on_unmatched="warn")

    assert "unmatched" in caplog.text.lower()
    assert "(9472, 99, 45)" in caplog.text
    assert enriched.loc["row_b", "has_pit_stop"] == True  # noqa: E712
    assert enriched.loc["row_b", "pit_duration"] == pytest.approx(25.0)

    with pytest.raises(ValueError, match="unmatched"):
        enrich_laps_with_pit_stops(laps_df, pit_df, on_unmatched="raise")


def test_enrich_laps_with_pit_stops_raises_on_invalid_on_unmatched_option() -> None:
    with pytest.raises(ValueError, match="on_unmatched"):
        enrich_laps_with_pit_stops(
            _make_enrichment_laps_df(),
            _make_enrichment_pit_df(),
            on_unmatched="ignore",  # type: ignore[arg-type]
        )


def test_enrich_laps_with_pit_stops_raises_when_required_columns_missing() -> None:
    laps_df = _make_enrichment_laps_df()
    pit_df = _make_enrichment_pit_df()

    with pytest.raises(ValueError, match="missing key column"):
        enrich_laps_with_pit_stops(laps_df.drop(columns=["lap_number"]), pit_df)

    with pytest.raises(ValueError, match="missing required column"):
        enrich_laps_with_pit_stops(laps_df, pit_df.drop(columns=["pit_duration"]))

    empty_bad_pit = pd.DataFrame(columns=["session_key", "driver_number"])
    with pytest.raises(ValueError, match="missing required column"):
        enrich_laps_with_pit_stops(laps_df, empty_bad_pit)


def test_enrich_laps_with_pit_stops_raises_on_duplicate_or_null_keys() -> None:
    laps_df = _make_enrichment_laps_df()
    pit_df = _make_enrichment_pit_df()

    dup_pit = pd.concat([pit_df, pit_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="not unique"):
        enrich_laps_with_pit_stops(laps_df, dup_pit)

    null_pit = pd.DataFrame(
        {
            "session_key": [9472],
            "driver_number": [None],
            "lap_number": [17],
            "pit_duration": [25.0],
        }
    )
    with pytest.raises(ValueError, match="null"):
        enrich_laps_with_pit_stops(laps_df, null_pit)

    dup_laps = pd.concat([laps_df, laps_df.iloc[[0]]], ignore_index=False)
    with pytest.raises(ValueError, match="not unique"):
        enrich_laps_with_pit_stops(dup_laps, pit_df)


@pytest.mark.parametrize(
    "bad_driver_values",
    [
        ["1", "2"],
        [1.0, 2.0],
        [True, False],
    ],
)
def test_enrich_laps_with_pit_stops_raises_on_incompatible_key_dtypes(
    bad_driver_values: list[object],
) -> None:
    laps_df = _make_enrichment_laps_df()
    bad_pit_df = pd.DataFrame(
        {
            "session_key": [9472, 9472],
            "driver_number": bad_driver_values,
            "lap_number": [17, 10],
            "pit_duration": [25.0, 35.7],
        }
    )

    with pytest.raises(ValueError, match="integer dtype"):
        enrich_laps_with_pit_stops(laps_df, bad_pit_df)


@pytest.mark.parametrize("existing_col", ["has_pit_stop", "pit_duration"])
def test_enrich_laps_with_pit_stops_raises_when_target_column_already_exists(
    existing_col: str,
) -> None:
    laps_df = _make_enrichment_laps_df()
    laps_df[existing_col] = None
    pit_df = _make_enrichment_pit_df()

    with pytest.raises(ValueError, match="already contains"):
        enrich_laps_with_pit_stops(laps_df, pit_df)
