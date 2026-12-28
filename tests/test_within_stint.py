"""Unit tests for within-stint OLS tyre-performance analysis in ``apex.models.within_stint``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apex.models.within_stint import (
    analyze_within_stint_performance,
    filter_valid_stint_observations,
    plot_representative_stint_trends,
    plot_within_stint_slopes_by_compound,
    select_representative_stints,
    validate_session_key_column,
)


def test_within_stint_positive_and_negative_slopes_exact_ols_and_immutability() -> None:
    # Driver 1 Stint 1 (HARD): y = 95.0 + 0.25 * age (perfect positive slope)
    # Driver 2 Stint 1 (SOFT): y = 98.0 - 0.10 * age (perfect negative slope)
    df = pd.DataFrame(
        {
            "session_key": [1001] * 10,
            "driver_number": [1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
            "stint_number": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            "compound": ["HARD"] * 5 + ["SOFT"] * 5,
            "tyre_age_on_lap": [0, 1, 2, 3, 4, 1, 2, 3, 4, 5],
            "lap_duration": [95.0, 95.25, 95.5, 95.75, 96.0, 97.9, 97.8, 97.7, 97.6, 97.5],
        }
    )
    snapshot = df.copy(deep=True)

    result = analyze_within_stint_performance(df)

    # Input DataFrame must remain untouched.
    assert df.equals(snapshot)
    assert result.excluded_stints.empty
    assert len(result.stint_results) == 2

    hard_row = result.stint_results.loc[result.stint_results["driver_number"] == 1].iloc[0]
    assert hard_row["compound"] == "HARD"
    assert hard_row["lap_count"] == 5
    assert hard_row["min_tyre_age"] == 0
    assert hard_row["max_tyre_age"] == 4
    assert hard_row["slope_seconds_per_lap"] == pytest.approx(0.25)
    assert hard_row["intercept_seconds"] == pytest.approx(95.0)
    assert hard_row["r_squared"] == pytest.approx(1.0)

    soft_row = result.stint_results.loc[result.stint_results["driver_number"] == 2].iloc[0]
    assert soft_row["compound"] == "SOFT"
    assert soft_row["lap_count"] == 5
    assert soft_row["min_tyre_age"] == 1
    assert soft_row["max_tyre_age"] == 5
    assert soft_row["slope_seconds_per_lap"] == pytest.approx(-0.10)
    assert soft_row["intercept_seconds"] == pytest.approx(98.0)
    assert soft_row["r_squared"] == pytest.approx(1.0)


def test_within_stint_records_exclusions_for_insufficient_obs_and_unique_ages() -> None:
    df = pd.DataFrame(
        {
            "session_key": [1001] * 9,
            # Stint 1: only 4 observations (< 5)
            "driver_number": [1, 1, 1, 1, 2, 2, 2, 2, 2],
            "stint_number": [1, 1, 1, 1, 1, 1, 1, 1, 1],
            "compound": ["SOFT"] * 4 + ["HARD"] * 5,
            # Stint 2: 5 observations, but only 2 distinct tyre ages (< 3)
            "tyre_age_on_lap": [0, 1, 2, 3, 1, 1, 1, 2, 2],
            "lap_duration": [95.0, 95.1, 95.2, 95.3, 96.0, 96.1, 96.2, 96.3, 96.4],
        }
    )

    result = analyze_within_stint_performance(df, min_observations=5, min_distinct_ages=3)

    assert result.stint_results.empty
    assert len(result.excluded_stints) == 2

    excl_1 = result.excluded_stints.loc[result.excluded_stints["driver_number"] == 1].iloc[0]
    assert excl_1["valid_lap_count"] == 4
    assert "Insufficient valid observations" in excl_1["exclusion_reason"]

    excl_2 = result.excluded_stints.loc[result.excluded_stints["driver_number"] == 2].iloc[0]
    assert excl_2["valid_lap_count"] == 5
    assert excl_2["distinct_tyre_ages"] == 2
    assert "Insufficient distinct tyre ages" in excl_2["exclusion_reason"]


def test_within_stint_configurable_thresholds_allow_smaller_stints_when_lowered() -> None:
    df = pd.DataFrame(
        {
            "session_key": [1001] * 3,
            "driver_number": [1, 1, 1],
            "stint_number": [2, 2, 2],
            "compound": ["HARD", "HARD", "HARD"],
            "tyre_age_on_lap": [0, 1, 2],
            "lap_duration": [96.0, 96.2, 96.4],
        }
    )

    strict = analyze_within_stint_performance(df, min_observations=5, min_distinct_ages=3)
    assert strict.stint_results.empty
    assert len(strict.excluded_stints) == 1

    relaxed = analyze_within_stint_performance(df, min_observations=3, min_distinct_ages=2)
    assert len(relaxed.stint_results) == 1
    assert relaxed.stint_results.iloc[0]["slope_seconds_per_lap"] == pytest.approx(0.2)


def test_within_stint_handles_invalid_values_pit_laps_and_retains_unusual_valid_laps() -> None:
    # 10 rows for Driver 1 Stint 1:
    # - 1 pit-in lap (excluded)
    # - 1 pit-out lap (excluded)
    # - 3 invalid rows: NaN duration, +inf duration, non-numeric duration, plus negative age -> 4 invalid
    # - 5 valid rows: ages [1..5], including one valid unusual 160.0s lap (no IQR removal!)
    df = pd.DataFrame(
        {
            "session_key": [1001] * 11,
            "driver_number": [1] * 11,
            "stint_number": [1] * 11,
            "compound": ["HARD"] * 11,
            "tyre_age_on_lap": [0, 6, 1, 2, 3, -1, 1, 2, 3, 4, 5],
            "lap_duration": [
                130.0,
                105.0,
                float("nan"),
                np.inf,
                "bad",
                95.0,
                95.0,
                95.2,
                160.0,
                95.6,
                95.8,
            ],
            "has_pit_stop": [False, True, False, False, False, False, False, False, False, False, False],
            "is_pit_out_lap": [True, False, False, False, False, False, False, False, False, False, False],
        }
    )

    result = analyze_within_stint_performance(df)

    assert len(result.stint_results) == 1
    assert result.excluded_stints.empty
    row = result.stint_results.iloc[0]
    assert row["lap_count"] == 5
    # Unusual 160.0s lap at age=3 is retained, producing a slight positive slope rather than being dropped.
    assert 160.0 in result.valid_observations["lap_duration"].tolist()


def test_within_stint_validates_missing_columns_and_invalid_thresholds() -> None:
    df = pd.DataFrame(
        {
            "session_key": [1001],
            "driver_number": [1],
            "stint_number": [1],
            "compound": ["HARD"],
            "tyre_age_on_lap": [0],
        }
    )

    with pytest.raises(ValueError, match="missing required column"):
        analyze_within_stint_performance(df)

    valid_df = df.assign(lap_duration=[95.0])
    with pytest.raises(ValueError, match="min_observations"):
        analyze_within_stint_performance(valid_df, min_observations=1)

    with pytest.raises(ValueError, match="min_distinct_ages"):
        analyze_within_stint_performance(valid_df, min_distinct_ages=1)


def test_representative_selection_and_plots(tmp_path: Path) -> None:
    # Build 3 HARD stints with slopes 0.1, 0.2, 0.5 -> median is 0.2 (driver 2).
    rows: list[dict[str, object]] = []
    for driver, slope in [(1, 0.1), (2, 0.2), (3, 0.5)]:
        for age in range(5):
            rows.append(
                {
                    "session_key": 1001,
                    "driver_number": driver,
                    "stint_number": 1,
                    "compound": "HARD",
                    "tyre_age_on_lap": age,
                    "lap_duration": 95.0 + slope * age,
                }
            )
    df = pd.DataFrame(rows)

    result = analyze_within_stint_performance(df)
    reps = select_representative_stints(result.stint_results, n_per_compound=1)
    assert len(reps) == 1
    assert reps.iloc[0]["driver_number"] == 2

    slopes_png = tmp_path / "within_stint_degradation_by_compound.png"
    trends_png = tmp_path / "within_stint_example_trends.png"
    plot_within_stint_slopes_by_compound(result.stint_results, slopes_png)
    plot_representative_stint_trends(
        result.stint_results,
        result.valid_observations,
        trends_png,
        n_per_compound=1,
    )
    assert slopes_png.exists() and slopes_png.stat().st_size > 0
    assert trends_png.exists() and trends_png.stat().st_size > 0


def test_filter_valid_stint_observations_handles_nullable_int64_and_counts_exclusions() -> None:
    # Mirrors Saudi processed output: nullable Int64 columns containing pd.NA,
    # missing lap_duration, and valid observations that must be retained.
    df = pd.DataFrame(
        {
            "driver_number": [1, 1, 1, 1, 1],
            "stint_number": pd.array([1, 1, pd.NA, 1, 1], dtype="Int64"),
            "compound": ["HARD", "HARD", None, "HARD", "HARD"],
            "tyre_age_on_lap": pd.array([0, 1, pd.NA, pd.NA, 2], dtype="Int64"),
            "lap_duration": [95.0, np.nan, np.nan, 95.5, 96.0],
            "has_pit_stop": [False, False, False, False, False],
            "is_pit_out_lap": [False, False, False, False, False],
        }
    )
    snapshot = df.copy(deep=True)

    valid_df, excl_pit_in, excl_pit_out, excl_invalid = filter_valid_stint_observations(df)

    # Input untouched.
    pd.testing.assert_frame_equal(df, snapshot)
    # 3 invalid rows: missing lap_duration (idx 1), missing age+duration (idx 2), missing age (idx 3).
    assert excl_pit_in == 0
    assert excl_pit_out == 0
    assert excl_invalid == 3
    assert len(valid_df) == 2
    assert excl_pit_in + excl_pit_out + excl_invalid == len(df) - len(valid_df)
    assert valid_df["tyre_age_on_lap"].dtype == "float64"
    assert valid_df["lap_duration"].dtype == "float64"
    assert valid_df["tyre_age_on_lap"].tolist() == [0.0, 2.0]
    assert valid_df["lap_duration"].tolist() == [95.0, 96.0]


def test_filter_valid_stint_observations_ordinary_dtypes_and_pit_overlap() -> None:
    df = pd.DataFrame(
        {
            "driver_number": pd.Series([1, 1, 1, 1], dtype="int64"),
            "stint_number": pd.Series([1, 1, 1, 1], dtype="int64"),
            "compound": ["SOFT", "SOFT", "SOFT", "SOFT"],
            "tyre_age_on_lap": pd.Series([0, 1, 2, 3], dtype="int64"),
            "lap_duration": pd.Series([92.0, 93.0, 94.0, -1.0], dtype="float64"),
            "has_pit_stop": [True, False, False, False],
            "is_pit_out_lap": [True, True, False, False],  # row 0 overlaps; counted once as pit-in
        }
    )

    valid_df, excl_pit_in, excl_pit_out, excl_invalid = filter_valid_stint_observations(df)
    assert excl_pit_in == 1
    assert excl_pit_out == 1
    assert excl_invalid == 1
    assert len(valid_df) == 1
    assert excl_pit_in + excl_pit_out + excl_invalid == len(df) - len(valid_df)
    assert valid_df["tyre_age_on_lap"].dtype == "float64"
    assert valid_df["lap_duration"].dtype == "float64"
    assert valid_df["lap_duration"].tolist() == [94.0]


def test_within_stint_separates_same_driver_and_stint_across_sessions() -> None:
    rows: list[dict[str, object]] = []
    # Same driver (1) and stint (1) in two sessions with opposite slopes.
    for age in range(5):
        rows.append(
            {
                "session_key": 1001,
                "driver_number": 1,
                "stint_number": 1,
                "compound": "HARD",
                "tyre_age_on_lap": age,
                "lap_duration": 95.0 + 0.20 * age,
            }
        )
        rows.append(
            {
                "session_key": 1002,
                "driver_number": 1,
                "stint_number": 1,
                "compound": "HARD",
                "tyre_age_on_lap": age,
                "lap_duration": 92.0 - 0.10 * age,
            }
        )
    df = pd.DataFrame(rows)
    res = analyze_within_stint_performance(df)
    assert len(res.stint_results) == 2
    assert res.stint_results["session_key"].tolist() == [1001, 1002]
    assert res.stint_results.iloc[0]["slope_seconds_per_lap"] == pytest.approx(0.20)
    assert res.stint_results.iloc[1]["slope_seconds_per_lap"] == pytest.approx(-0.10)


@pytest.mark.parametrize(
    "bad_values",
    [
        [None, 1001],
        [pd.NA, 1001],
        [0, 1001],
        [-5, 1001],
        [1001.5, 1001.0],
        [True, False],
        ["bad", "1001"],
    ],
)
def test_validate_session_key_column_rejects_invalid_values(bad_values: list[object]) -> None:
    df = pd.DataFrame({"session_key": bad_values})
    with pytest.raises(ValueError, match="session_key"):
        validate_session_key_column(df)


def test_within_stint_rejects_missing_session_key_column() -> None:
    df = pd.DataFrame(
        {
            "driver_number": [1] * 5,
            "stint_number": [1] * 5,
            "compound": ["HARD"] * 5,
            "tyre_age_on_lap": [0, 1, 2, 3, 4],
            "lap_duration": [95.0, 95.1, 95.2, 95.3, 95.4],
        }
    )
    with pytest.raises(ValueError, match="session_key"):
        analyze_within_stint_performance(df)
