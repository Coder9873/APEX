"""Unit tests for initial lap validation functions in ``apex.cleaning.lap_cleaner``."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from apex.cleaning.lap_cleaner import (
    enrich_laps_with_pit_stops,
    enrich_laps_with_stints,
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


def _make_stint_enrichment_laps_df() -> pd.DataFrame:
    """Build a synthetic multi-driver, out-of-order lap DataFrame for stint tests."""
    return pd.DataFrame(
        {
            "session_key": [9472, 9472, 9472, 9472, 9472],
            "driver_number": [2, 1, 2, 1, 2],
            "lap_number": [12, 1, 11, 18, 1],
            "lap_duration": [98.493, 110.2, 132.438, 97.1, 112.0],
            "has_pit_stop": [False, False, False, False, False],
        },
        index=pd.Index(["l_a", "l_b", "l_c", "l_d", "l_e"], name="row_id"),
    )


def _make_stints_df() -> pd.DataFrame:
    """Build synthetic OpenF1 stint definitions across two drivers."""
    return pd.DataFrame(
        {
            "session_key": [9472, 9472, 9472, 9472],
            "driver_number": [1, 1, 2, 2],
            "stint_number": [1, 2, 1, 2],
            "lap_start": [1, 18, 1, 11],
            "lap_end": [17, 57, 10, 28],
            "compound": ["SOFT", "HARD", "SOFT", "HARD"],
            "tyre_age_at_start": [0, 3, 2, 0],
        }
    )


def test_enrich_laps_with_stints_matches_multiple_drivers_and_calculates_tyre_age() -> None:
    laps_df = _make_stint_enrichment_laps_df()
    stints_df = _make_stints_df()
    laps_snapshot = laps_df.copy(deep=True)
    stints_snapshot = stints_df.copy(deep=True)

    enriched = enrich_laps_with_stints(laps_df, stints_df)

    # Input DataFrames remain unchanged.
    assert laps_df.equals(laps_snapshot)
    assert stints_df.equals(stints_snapshot)

    # Row count, row order, index, and column order are preserved.
    assert len(enriched) == len(laps_df)
    assert enriched.index.equals(laps_df.index)
    assert enriched.index.name == "row_id"
    assert enriched["lap_number"].tolist() == [12, 1, 11, 18, 1]
    assert list(enriched.columns) == [
        *laps_df.columns.tolist(),
        "stint_number",
        "compound",
        "tyre_age_at_start",
        "tyre_age_on_lap",
    ]

    # Driver 2 lap 11 (stint 2, start=11, age_at_start=0) -> age_on_lap=0.
    assert enriched.loc["l_c", "stint_number"] == 2
    assert enriched.loc["l_c", "compound"] == "HARD"
    assert enriched.loc["l_c", "tyre_age_at_start"] == 0
    assert enriched.loc["l_c", "tyre_age_on_lap"] == 0

    # Driver 2 lap 12 (stint 2, start=11, age_at_start=0) -> age_on_lap=1.
    assert enriched.loc["l_a", "tyre_age_on_lap"] == 1

    # Driver 2 lap 1 (stint 1, start=1, age_at_start=2) -> age_on_lap=2 (non-zero start).
    assert enriched.loc["l_e", "stint_number"] == 1
    assert enriched.loc["l_e", "compound"] == "SOFT"
    assert enriched.loc["l_e", "tyre_age_at_start"] == 2
    assert enriched.loc["l_e", "tyre_age_on_lap"] == 2

    # Driver 1 lap 18 (stint 2, start=18, age_at_start=3) -> age_on_lap=3.
    assert enriched.loc["l_d", "stint_number"] == 2
    assert enriched.loc["l_d", "compound"] == "HARD"
    assert enriched.loc["l_d", "tyre_age_at_start"] == 3
    assert enriched.loc["l_d", "tyre_age_on_lap"] == 3


def test_enrich_laps_with_stints_raises_when_required_columns_missing() -> None:
    laps_df = _make_stint_enrichment_laps_df()
    stints_df = _make_stints_df()

    with pytest.raises(ValueError, match="missing key column"):
        enrich_laps_with_stints(laps_df.drop(columns=["lap_number"]), stints_df)

    with pytest.raises(ValueError, match="missing required column"):
        enrich_laps_with_stints(laps_df, stints_df.drop(columns=["tyre_age_at_start"]))


def test_enrich_laps_with_stints_raises_on_null_and_duplicate_keys() -> None:
    laps_df = _make_stint_enrichment_laps_df()
    stints_df = _make_stints_df()

    null_laps = laps_df.copy()
    null_laps.loc["l_a", "driver_number"] = None
    with pytest.raises(ValueError, match="null"):
        enrich_laps_with_stints(null_laps, stints_df)

    dup_laps = pd.concat([laps_df, laps_df.iloc[[0]]], ignore_index=False)
    with pytest.raises(ValueError, match="not unique"):
        enrich_laps_with_stints(dup_laps, stints_df)

    null_stints = stints_df.copy()
    null_stints.loc[0, "compound"] = None
    with pytest.raises(ValueError, match="null"):
        enrich_laps_with_stints(laps_df, null_stints)

    dup_stints = pd.concat([stints_df, stints_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="not unique"):
        enrich_laps_with_stints(laps_df, dup_stints)


@pytest.mark.parametrize(
    ("column", "bad_value"),
    [
        ("driver_number", "1"),
        ("lap_start", 1.0),
        ("tyre_age_at_start", True),
    ],
)
def test_enrich_laps_with_stints_raises_on_invalid_dtypes(
    column: str,
    bad_value: object,
) -> None:
    laps_df = _make_stint_enrichment_laps_df()
    bad_stints = _make_stints_df().copy()
    bad_stints[column] = bad_value

    with pytest.raises(ValueError, match="integer dtype"):
        enrich_laps_with_stints(laps_df, bad_stints)


@pytest.mark.parametrize(
    ("updates", "expected_msg"),
    [
        ({"stint_number": 0}, "stint_number"),
        ({"lap_start": 0}, "lap_start"),
        ({"lap_end": -1}, "lap_end"),
        ({"tyre_age_at_start": -1}, "tyre_age_at_start"),
        ({"lap_start": 20, "lap_end": 10}, "lap_start > lap_end"),
    ],
)
def test_enrich_laps_with_stints_raises_on_invalid_lap_boundaries(
    updates: dict[str, int],
    expected_msg: str,
) -> None:
    laps_df = _make_stint_enrichment_laps_df()
    bad_stints = _make_stints_df().copy()
    for col, val in updates.items():
        bad_stints.loc[0, col] = val

    with pytest.raises(ValueError, match=expected_msg):
        enrich_laps_with_stints(laps_df, bad_stints)


def test_enrich_laps_with_stints_raises_on_overlapping_stint_ranges() -> None:
    laps_df = _make_stint_enrichment_laps_df()
    overlapping_stints = _make_stints_df().copy()
    # Driver 1 stint 1 (1-17) overlaps stint 2 (15-57).
    overlapping_stints.loc[1, "lap_start"] = 15

    with pytest.raises(ValueError, match="Overlapping stint lap ranges"):
        enrich_laps_with_stints(laps_df, overlapping_stints)


def test_enrich_laps_with_stints_raises_when_lap_has_no_matching_stint() -> None:
    laps_df = _make_stint_enrichment_laps_df()
    incomplete_stints = _make_stints_df().iloc[:2].copy()  # Only Driver 1 stints

    with pytest.raises(ValueError, match="no matching stint"):
        enrich_laps_with_stints(laps_df, incomplete_stints)


def test_enrich_laps_with_stints_raises_when_lap_matches_multiple_stints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import apex.cleaning.lap_cleaner as lc

    laps_df = _make_stint_enrichment_laps_df()
    overlapping_stints = _make_stints_df().copy()
    # Driver 1 lap 1 falls inside both stint 1 (1-17) and stint 2 (1-57).
    overlapping_stints.loc[1, "lap_start"] = 1

    monkeypatch.setattr(lc, "_validate_stint_ranges_no_overlap", lambda _df: None)
    with pytest.raises(ValueError, match="matched multiple stints"):
        enrich_laps_with_stints(laps_df, overlapping_stints)


def test_enrich_laps_with_stints_handles_empty_stints_dataframe() -> None:
    laps_df = _make_stint_enrichment_laps_df()

    with pytest.raises(ValueError, match="stints_df is empty"):
        enrich_laps_with_stints(laps_df, pd.DataFrame())

    empty_laps = laps_df.iloc[0:0].copy()
    enriched_empty = enrich_laps_with_stints(empty_laps, pd.DataFrame())
    assert enriched_empty.empty
    assert list(enriched_empty.columns) == [
        *empty_laps.columns.tolist(),
        "stint_number",
        "compound",
        "tyre_age_at_start",
        "tyre_age_on_lap",
    ]


@pytest.mark.parametrize(
    "existing_col",
    ["stint_number", "compound", "tyre_age_at_start", "tyre_age_on_lap"],
)
def test_enrich_laps_with_stints_raises_when_target_column_already_exists(
    existing_col: str,
) -> None:
    laps_df = _make_stint_enrichment_laps_df()
    laps_df[existing_col] = None
    stints_df = _make_stints_df()

    with pytest.raises(ValueError, match="already contains"):
        enrich_laps_with_stints(laps_df, stints_df)


def test_enrich_laps_with_stints_all_matched_preserves_int64_dtypes() -> None:
    laps_df = _make_stint_enrichment_laps_df()
    stints_df = _make_stints_df()

    enriched = enrich_laps_with_stints(laps_df, stints_df)
    assert enriched["stint_number"].dtype == "int64"
    assert enriched["tyre_age_at_start"].dtype == "int64"
    assert enriched["tyre_age_on_lap"].dtype == "int64"

    enriched_allow = enrich_laps_with_stints(
        laps_df, stints_df, on_unmatched="allow_incomplete"
    )
    pd.testing.assert_frame_equal(enriched_allow, enriched)


def test_enrich_laps_with_stints_explicit_raise_rejects_unmatched_incomplete_lap() -> None:
    laps_df = _make_stint_enrichment_laps_df().copy()
    laps_df.loc["l_f"] = {
        "session_key": 9472,
        "driver_number": 2,
        "lap_number": 29,
        "lap_duration": np.nan,
        "has_pit_stop": False,
    }
    stints_df = _make_stints_df()

    with pytest.raises(ValueError, match="no matching stint"):
        enrich_laps_with_stints(laps_df, stints_df)

    with pytest.raises(ValueError, match="no matching stint"):
        enrich_laps_with_stints(laps_df, stints_df, on_unmatched="raise")


def test_enrich_laps_with_stints_allow_incomplete_retains_unmatched_null_duration_lap() -> None:
    laps_df = _make_stint_enrichment_laps_df().copy()
    # Add unmatched incomplete lap (e.g., retirement lap past final stint lap_end).
    extra = pd.DataFrame(
        {
            "session_key": [9472],
            "driver_number": [2],
            "lap_number": [29],
            "lap_duration": [np.nan],
            "has_pit_stop": [False],
        },
        index=pd.Index(["l_ret"], name="row_id"),
    )
    # Place it in the middle to verify row order and index preservation.
    laps_df = pd.concat([laps_df.iloc[:2], extra, laps_df.iloc[2:]])
    stints_df = _make_stints_df()

    laps_snapshot = laps_df.copy(deep=True)
    stints_snapshot = stints_df.copy(deep=True)

    enriched = enrich_laps_with_stints(
        laps_df, stints_df, on_unmatched="allow_incomplete"
    )

    # Inputs untouched.
    pd.testing.assert_frame_equal(laps_df, laps_snapshot)
    pd.testing.assert_frame_equal(stints_df, stints_snapshot)

    # Row count, row order, index, and column order preserved.
    assert len(enriched) == len(laps_df)
    assert enriched.index.equals(laps_df.index)
    assert list(enriched.columns) == [
        *laps_df.columns.tolist(),
        "stint_number",
        "compound",
        "tyre_age_at_start",
        "tyre_age_on_lap",
    ]

    # Nullable Int64 used when unmatched incomplete rows are present.
    assert str(enriched["stint_number"].dtype) == "Int64"
    assert str(enriched["tyre_age_at_start"].dtype) == "Int64"
    assert str(enriched["tyre_age_on_lap"].dtype) == "Int64"

    # Unmatched incomplete lap keeps missing stint fields.
    for col in ("stint_number", "compound", "tyre_age_at_start", "tyre_age_on_lap"):
        assert pd.isna(enriched.loc["l_ret", col])

    # Matched laps remain accurately populated.
    assert enriched.loc["l_c", "stint_number"] == 2
    assert enriched.loc["l_c", "compound"] == "HARD"
    assert enriched.loc["l_c", "tyre_age_at_start"] == 0
    assert enriched.loc["l_c", "tyre_age_on_lap"] == 0
    assert enriched.loc["l_a", "tyre_age_on_lap"] == 1
    assert enriched.loc["l_e", "stint_number"] == 1
    assert enriched.loc["l_e", "compound"] == "SOFT"
    assert enriched.loc["l_e", "tyre_age_on_lap"] == 2


def test_enrich_laps_with_stints_allow_incomplete_handles_multiple_unmatched_laps() -> None:
    laps_df = _make_stint_enrichment_laps_df()
    extra = pd.DataFrame(
        {
            "session_key": [9472, 9472],
            "driver_number": [2, 1],
            "lap_number": [29, 58],
            "lap_duration": [np.nan, np.nan],
            "has_pit_stop": [False, False],
        },
        index=pd.Index(["l_r1", "l_r2"], name="row_id"),
    )
    laps_df = pd.concat([laps_df, extra])
    stints_df = _make_stints_df()

    enriched = enrich_laps_with_stints(
        laps_df, stints_df, on_unmatched="allow_incomplete"
    )
    assert len(enriched) == len(laps_df)
    assert int(enriched["stint_number"].isna().sum()) == 2
    assert int(enriched["compound"].isna().sum()) == 2
    assert int(enriched["tyre_age_at_start"].isna().sum()) == 2
    assert int(enriched["tyre_age_on_lap"].isna().sum()) == 2


def test_enrich_laps_with_stints_allow_incomplete_rejects_unmatched_complete_lap() -> None:
    laps_df = _make_stint_enrichment_laps_df()
    extra = pd.DataFrame(
        {
            "session_key": [9472],
            "driver_number": [2],
            "lap_number": [29],
            "lap_duration": [99.5],
            "has_pit_stop": [False],
        },
        index=pd.Index(["l_complete_unmatched"], name="row_id"),
    )
    laps_df = pd.concat([laps_df, extra])
    stints_df = _make_stints_df()

    with pytest.raises(ValueError, match="non-null lap_duration"):
        enrich_laps_with_stints(laps_df, stints_df, on_unmatched="allow_incomplete")

    with pytest.raises(ValueError, match="no matching stint"):
        enrich_laps_with_stints(laps_df, stints_df, on_unmatched="raise")


def test_enrich_laps_with_stints_matched_incomplete_lap_gets_stint_fields() -> None:
    laps_df = _make_stint_enrichment_laps_df().copy()
    laps_df.loc["l_a", "lap_duration"] = np.nan  # Still matches Driver 2 stint 2.
    stints_df = _make_stints_df()

    enriched = enrich_laps_with_stints(
        laps_df, stints_df, on_unmatched="allow_incomplete"
    )
    assert pd.isna(enriched.loc["l_a", "lap_duration"])
    assert enriched.loc["l_a", "stint_number"] == 2
    assert enriched.loc["l_a", "compound"] == "HARD"
    assert enriched.loc["l_a", "tyre_age_at_start"] == 0
    assert enriched.loc["l_a", "tyre_age_on_lap"] == 1
    assert enriched["stint_number"].dtype == "int64"


def test_enrich_laps_with_stints_allow_incomplete_requires_lap_duration_column() -> None:
    laps_df = _make_stint_enrichment_laps_df().drop(columns=["lap_duration"])
    extra = pd.DataFrame(
        {
            "session_key": [9472],
            "driver_number": [2],
            "lap_number": [29],
            "has_pit_stop": [False],
        },
        index=pd.Index(["l_ret"], name="row_id"),
    )
    laps_df = pd.concat([laps_df, extra])
    stints_df = _make_stints_df()

    with pytest.raises(ValueError, match="missing the 'lap_duration' column"):
        enrich_laps_with_stints(laps_df, stints_df, on_unmatched="allow_incomplete")


def test_enrich_laps_with_stints_allow_incomplete_with_empty_stints_df() -> None:
    incomplete_laps = pd.DataFrame(
        {
            "session_key": [9472, 9472],
            "driver_number": [1, 2],
            "lap_number": [1, 1],
            "lap_duration": [np.nan, np.nan],
        },
        index=pd.Index(["a", "b"], name="row_id"),
    )

    with pytest.raises(ValueError, match="stints_df is empty"):
        enrich_laps_with_stints(incomplete_laps, pd.DataFrame())

    enriched = enrich_laps_with_stints(
        incomplete_laps, pd.DataFrame(), on_unmatched="allow_incomplete"
    )
    assert len(enriched) == 2
    assert enriched.index.equals(incomplete_laps.index)
    assert str(enriched["stint_number"].dtype) == "Int64"
    assert int(enriched["stint_number"].isna().sum()) == 2
    assert int(enriched["compound"].isna().sum()) == 2

    mixed_laps = incomplete_laps.copy()
    mixed_laps.loc["a", "lap_duration"] = 95.0
    with pytest.raises(ValueError, match="non-null lap_duration"):
        enrich_laps_with_stints(
            mixed_laps, pd.DataFrame(), on_unmatched="allow_incomplete"
        )


@pytest.mark.parametrize("bad_policy", ["warn", "ignore", "", "ALLOW_INCOMPLETE"])
def test_enrich_laps_with_stints_rejects_invalid_on_unmatched_policy(
    bad_policy: str,
) -> None:
    laps_df = _make_stint_enrichment_laps_df()
    stints_df = _make_stints_df()

    with pytest.raises(ValueError, match="Invalid on_unmatched policy"):
        enrich_laps_with_stints(
            laps_df,
            stints_df,
            on_unmatched=bad_policy,  # type: ignore[arg-type]
        )
