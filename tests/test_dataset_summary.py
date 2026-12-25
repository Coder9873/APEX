"""Unit tests for reusable race dataset inspection in ``apex.cleaning.dataset_summary``."""

from __future__ import annotations

from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from apex.cleaning.dataset_summary import (
    OPTIONAL_SUMMARY_COLUMNS,
    RaceDatasetSummary,
    summarize_race_dataset,
)


def _make_enriched_sample() -> pd.DataFrame:
    """Create a small synthetic enriched race dataset."""
    return pd.DataFrame(
        {
            "session_key": [9001, 9001, 9001, 9001, 9001],
            "driver_number": [1, 1, 2, 2, 3],
            "lap_number": [1, 2, 1, 2, 1],
            "lap_duration": [95.0, 96.0, 95.5, 96.5, 97.0],
            "duration_sector_1": [30.0, 30.5, 30.2, 30.7, 31.0],
            "duration_sector_2": [35.0, 35.5, 35.3, 35.8, 36.0],
            "duration_sector_3": [30.0, 30.0, 30.0, 30.0, 30.0],
            "is_pit_out_lap": [False, True, False, False, False],
            "has_pit_stop": [True, False, False, True, False],
            "pit_duration": [23.5, np.nan, np.nan, 24.0, np.nan],
            "stint_number": [1, 2, 1, 1, 1],
            "compound": ["SOFT", "MEDIUM", "HARD", "HARD", "MEDIUM"],
            "tyre_age_at_start": [0, 0, 1, 1, 2],
            "tyre_age_on_lap": [0, 1, 1, 2, 5],
        }
    )


def test_summarize_valid_enriched_race_dataset() -> None:
    df = _make_enriched_sample()
    summary = summarize_race_dataset(df)

    assert isinstance(summary, RaceDatasetSummary)
    assert summary.row_count == 5
    assert summary.column_count == 14
    assert summary.unique_driver_count == 3
    assert summary.unique_session_keys == (9001,)
    assert summary.duplicate_lap_key_count == 0
    assert summary.pit_stop_lap_count == 2
    assert summary.compound_distribution == {"HARD": 2, "MEDIUM": 2, "SOFT": 1}
    assert summary.min_tyre_age == pytest.approx(0.0)
    assert summary.max_tyre_age == pytest.approx(5.0)
    assert summary.mean_tyre_age == pytest.approx(1.8)
    assert summary.missing_optional_columns == ()
    assert summary.missing_values["pit_duration"] == 3
    assert summary.missing_values["lap_duration"] == 0


def test_summarize_empty_dataframe_with_required_columns() -> None:
    empty_df = pd.DataFrame(columns=list(_make_enriched_sample().columns))
    summary = summarize_race_dataset(empty_df)

    assert summary.row_count == 0
    assert summary.column_count == 14
    assert summary.unique_driver_count == 0
    assert summary.unique_session_keys == ()
    assert summary.duplicate_lap_key_count == 0
    assert summary.pit_stop_lap_count == 0
    assert summary.compound_distribution == {}
    assert summary.min_tyre_age is None
    assert summary.max_tyre_age is None
    assert summary.mean_tyre_age is None
    assert summary.missing_optional_columns == ()
    assert all(count == 0 for count in summary.missing_values.values())


def test_missing_required_columns_and_invalid_type_raise() -> None:
    df = _make_enriched_sample().drop(columns=["driver_number", "lap_number"])
    with pytest.raises(ValueError, match="missing required column"):
        summarize_race_dataset(df)

    with pytest.raises(ValueError, match="missing required column"):
        summarize_race_dataset(pd.DataFrame())

    with pytest.raises(TypeError, match="pandas DataFrame"):
        summarize_race_dataset({"session_key": [1]})  # type: ignore[arg-type]


def test_summarize_reports_missing_values_accurately() -> None:
    df = _make_enriched_sample()
    df.loc[0, "duration_sector_1"] = np.nan
    df.loc[2, "lap_duration"] = np.nan
    df.loc[4, "compound"] = None
    df.loc[3, "tyre_age_on_lap"] = np.nan
    df["has_pit_stop"] = df["has_pit_stop"].astype("boolean")
    df.loc[1, "has_pit_stop"] = pd.NA

    summary = summarize_race_dataset(df)
    assert summary.row_count == 5
    assert summary.missing_values["duration_sector_1"] == 1
    assert summary.missing_values["lap_duration"] == 1
    assert summary.missing_values["compound"] == 1
    assert summary.missing_values["tyre_age_on_lap"] == 1
    assert summary.missing_values["has_pit_stop"] == 1
    assert summary.pit_stop_lap_count == 2
    assert summary.compound_distribution == {"HARD": 2, "MEDIUM": 1, "SOFT": 1}
    # Remaining finite tyre ages: [0, 1, 1, 5] -> mean = 1.75
    assert summary.min_tyre_age == pytest.approx(0.0)
    assert summary.max_tyre_age == pytest.approx(5.0)
    assert summary.mean_tyre_age == pytest.approx(1.75)


def test_summarize_detects_duplicate_composite_lap_keys() -> None:
    df = _make_enriched_sample()
    dup_row = df.iloc[[0]].copy()
    df_with_dup = pd.concat([df, dup_row], ignore_index=True)

    summary = summarize_race_dataset(df_with_dup)
    assert summary.row_count == 6
    # keep=False counts both conflicting rows sharing (9001, 1, 1).
    assert summary.duplicate_lap_key_count == 2


def test_summarize_multiple_session_keys_and_compounds() -> None:
    df = pd.DataFrame(
        {
            "session_key": [9500, 9472, 9500, 9472],
            "driver_number": [4, 4, 16, 16],
            "lap_number": [1, 1, 1, 1],
            "compound": ["INTERMEDIATE", "wet", " Medium ", "HARD"],
            "tyre_age_on_lap": [0, 2, 3, 7],
            "has_pit_stop": [False, True, False, False],
        }
    )

    summary = summarize_race_dataset(df)
    assert summary.unique_session_keys == (9472, 9500)
    assert summary.unique_driver_count == 2
    assert summary.duplicate_lap_key_count == 0
    assert summary.compound_distribution == {
        "HARD": 1,
        "INTERMEDIATE": 1,
        "MEDIUM": 1,
        "WET": 1,
    }
    assert summary.min_tyre_age == pytest.approx(0.0)
    assert summary.max_tyre_age == pytest.approx(7.0)
    assert summary.mean_tyre_age == pytest.approx(3.0)


def test_summarize_handles_missing_optional_columns_explicitly() -> None:
    minimal_df = pd.DataFrame(
        {
            "session_key": [100, 100],
            "driver_number": [1, 2],
            "lap_number": [1, 1],
        }
    )

    summary = summarize_race_dataset(minimal_df)
    assert summary.row_count == 2
    assert summary.column_count == 3
    assert summary.unique_driver_count == 2
    assert summary.unique_session_keys == (100,)
    assert summary.duplicate_lap_key_count == 0
    assert summary.pit_stop_lap_count is None
    assert summary.compound_distribution is None
    assert summary.min_tyre_age is None
    assert summary.max_tyre_age is None
    assert summary.mean_tyre_age is None
    assert summary.missing_optional_columns == OPTIONAL_SUMMARY_COLUMNS
    assert list(summary.missing_values.keys()) == [
        "session_key",
        "driver_number",
        "lap_number",
    ]


def test_summarize_does_not_mutate_input_dataframe() -> None:
    df = _make_enriched_sample()
    df.loc[0, "compound"] = "  soft "
    df_copy = df.copy(deep=True)

    summary_a = summarize_race_dataset(df)
    summary_b = summarize_race_dataset(df)

    pd.testing.assert_frame_equal(df, df_copy)
    assert summary_a == summary_b


def test_summary_mappings_are_deeply_immutable() -> None:
    summary = summarize_race_dataset(_make_enriched_sample())

    assert isinstance(summary.missing_values, MappingProxyType)
    assert isinstance(summary.compound_distribution, MappingProxyType)

    with pytest.raises(TypeError):
        summary.missing_values["lap_duration"] = 999  # type: ignore[index]

    assert summary.compound_distribution is not None
    with pytest.raises(TypeError):
        summary.compound_distribution["SOFT"] = 999  # type: ignore[index]

    # Direct construction with plain dicts also wraps them as read-only proxies.
    src_missing = {"session_key": 0}
    src_compounds = {"HARD": 1}
    direct = RaceDatasetSummary(
        row_count=1,
        column_count=3,
        unique_driver_count=1,
        unique_session_keys=(9001,),
        missing_values=src_missing,
        missing_optional_columns=(),
        duplicate_lap_key_count=0,
        pit_stop_lap_count=0,
        compound_distribution=src_compounds,
        min_tyre_age=0.0,
        max_tyre_age=0.0,
        mean_tyre_age=0.0,
    )
    src_missing["session_key"] = 5
    src_compounds["HARD"] = 9
    assert direct.missing_values["session_key"] == 0
    assert direct.compound_distribution is not None
    assert direct.compound_distribution["HARD"] == 1
    with pytest.raises(TypeError):
        direct.missing_values["session_key"] = 1  # type: ignore[index]


@pytest.mark.parametrize(
    "bad_tyre_age",
    [
        [0, "bad", 2, 3, 4],
        [0, True, 2, 3, 4],
        [0, np.inf, 2, 3, 4],
        [0, -np.inf, 2, 3, 4],
    ],
)
def test_invalid_non_null_tyre_age_values_raise_value_error(
    bad_tyre_age: list[object],
) -> None:
    df = _make_enriched_sample()
    df["tyre_age_on_lap"] = pd.Series(bad_tyre_age, dtype="object")

    with pytest.raises(ValueError, match="tyre_age_on_lap"):
        summarize_race_dataset(df)


def test_all_null_tyre_age_returns_none_stats() -> None:
    df = _make_enriched_sample()
    df["tyre_age_on_lap"] = [np.nan] * len(df)

    summary = summarize_race_dataset(df)
    assert summary.missing_values["tyre_age_on_lap"] == len(df)
    assert summary.min_tyre_age is None
    assert summary.max_tyre_age is None
    assert summary.mean_tyre_age is None
