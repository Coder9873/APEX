"""Unit tests for exploratory tyre-performance filtering in ``scripts.analyze_tyre_performance``."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_tyre_performance import build_analysis_subset  # noqa: E402


def test_build_analysis_subset_sequential_overlapping_filters_and_immutability() -> None:
    raw_df = pd.DataFrame(
        {
            "driver_number": [1, 1, 2, 2, 3, 3, 4],
            "lap_number": [1, 2, 3, 4, 5, 6, 7],
            "lap_duration": [-5.0, float("nan"), np.inf, -np.inf, 0.0, 95.5, 250.0],
            "has_pit_stop": [True, False, False, False, False, False, False],
            "is_pit_out_lap": [True, True, False, False, False, False, False],
            "compound": ["SOFT", "HARD", "HARD", "HARD", "SOFT", "SOFT", "HARD"],
            "tyre_age_on_lap": [1, 0, 2, 3, 4, 5, 10],
        }
    )
    snapshot = raw_df.copy(deep=True)

    analysis_df, report = build_analysis_subset(raw_df)

    # Input DataFrame remains completely unchanged.
    assert raw_df.equals(snapshot)

    # Mutually exclusive sequential counts:
    # row 0: has_pit_stop=True (also pit_out=True and -5.0) -> excluded_pit_in (1)
    # row 1: has_pit_stop=False, is_pit_out_lap=True (also NaN) -> excluded_pit_out (1)
    # rows 2, 3, 4: inf, -inf, 0.0 -> excluded_invalid_duration (3)
    assert report.original_rows == 7
    assert report.excluded_pit_in == 1
    assert report.excluded_pit_out == 1
    assert report.excluded_invalid_duration == 3
    assert (
        report.total_excluded
        == report.excluded_pit_in
        + report.excluded_pit_out
        + report.excluded_invalid_duration
    )
    assert report.total_excluded == 5
    assert report.final_rows == 2
    assert report.original_rows == report.total_excluded + report.final_rows

    # Only rows 5 and 6 remain, including the valid unusual positive lap time (250.0s).
    assert analysis_df["lap_number"].tolist() == [6, 7]
    assert analysis_df["lap_duration"].tolist() == [95.5, 250.0]


def test_build_analysis_subset_excludes_infinite_and_non_numeric_durations() -> None:
    df = pd.DataFrame(
        {
            "driver_number": [1, 1, 1, 1],
            "lap_number": [1, 2, 3, 4],
            "lap_duration": [np.inf, -np.inf, "bad_value", "96.25"],
            "has_pit_stop": [False, False, False, False],
            "is_pit_out_lap": [False, False, False, False],
            "compound": ["HARD", "HARD", "HARD", "HARD"],
            "tyre_age_on_lap": [1, 2, 3, 4],
        }
    )

    analysis_df, report = build_analysis_subset(df)

    assert report.excluded_pit_in == 0
    assert report.excluded_pit_out == 0
    assert report.excluded_invalid_duration == 3
    assert report.total_excluded == 3
    assert report.final_rows == 1
    assert analysis_df["lap_number"].tolist() == [4]
    assert analysis_df["lap_duration"].tolist() == [96.25]


def test_build_analysis_subset_retains_valid_unusual_lap_times_without_iqr_filtering() -> None:
    df = pd.DataFrame(
        {
            "driver_number": [1, 1, 1, 1, 1],
            "lap_number": [1, 2, 3, 4, 5],
            "lap_duration": [95.0, 95.1, 95.2, 95.3, 420.0],
            "has_pit_stop": [False, False, False, False, False],
            "is_pit_out_lap": [False, False, False, False, False],
            "compound": ["HARD", "HARD", "HARD", "HARD", "HARD"],
            "tyre_age_on_lap": [1, 2, 3, 4, 5],
        }
    )

    analysis_df, report = build_analysis_subset(df)

    assert report.total_excluded == 0
    assert report.final_rows == 5
    assert 420.0 in analysis_df["lap_duration"].tolist()
