"""Unit tests for ``apex.models.within_stint_diagnostics``."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from apex.models.within_stint import analyze_within_stint_performance
from apex.models.within_stint_diagnostics import (
    investigate_extreme_soft_stint,
    investigate_race_progress,
    investigate_soft_stint_slopes,
    plot_extreme_soft_stint_trend,
    plot_lap_time_by_race_progress,
    plot_most_negative_soft_stints,
)


def _make_diagnostic_laps_df() -> pd.DataFrame:
    """Build synthetic multi-stint, multi-compound race data for diagnostic tests."""
    rows: list[dict[str, object]] = []

    # Driver 1, Stint 1 (SOFT, early race laps 1..6): strong negative slope (-0.50 s/lap)
    for idx, lap in enumerate(range(1, 7)):
        rows.append(
            {
                "session_key": 1001,
                "driver_number": 1,
                "stint_number": 1,
                "lap_number": lap,
                "tyre_age_on_lap": idx,
                "lap_duration": 100.0 - 0.5 * idx,
                "compound": "SOFT",
                "has_pit_stop": False,
                "is_pit_out_lap": False,
            }
        )

    # Driver 2, Stint 1 (SOFT, early race laps 1..6): near-zero slope (+0.005 s/lap)
    for idx, lap in enumerate(range(1, 7)):
        rows.append(
            {
                "session_key": 1001,
                "driver_number": 2,
                "stint_number": 1,
                "lap_number": lap,
                "tyre_age_on_lap": idx,
                "lap_duration": 98.0 + 0.005 * idx,
                "compound": "SOFT",
                "has_pit_stop": False,
                "is_pit_out_lap": False,
            }
        )

    # Driver 3, Stint 2 (SOFT, late race laps 40..45): positive slope (+0.20 s/lap)
    for idx, lap in enumerate(range(40, 46)):
        rows.append(
            {
                "session_key": 1001,
                "driver_number": 3,
                "stint_number": 2,
                "lap_number": lap,
                "tyre_age_on_lap": idx + 2,
                "lap_duration": 94.0 + 0.2 * (idx + 2),
                "compound": "SOFT",
                "has_pit_stop": False,
                "is_pit_out_lap": False,
            }
        )

    # Driver 1, Stint 2 (HARD, mid race laps 20..25): positive slope (+0.10 s/lap)
    for idx, lap in enumerate(range(20, 26)):
        rows.append(
            {
                "session_key": 1001,
                "driver_number": 1,
                "stint_number": 2,
                "lap_number": lap,
                "tyre_age_on_lap": idx,
                "lap_duration": 96.0 + 0.1 * idx,
                "compound": "HARD",
                "has_pit_stop": False,
                "is_pit_out_lap": False,
            }
        )

    return pd.DataFrame(rows)


def test_investigate_extreme_soft_stint_identifies_most_negative_stint_and_preserves_inputs() -> None:
    laps_df = _make_diagnostic_laps_df()
    analysis = analyze_within_stint_performance(laps_df)
    results_snapshot = analysis.stint_results.copy(deep=True)
    laps_snapshot = laps_df.copy(deep=True)

    report = investigate_extreme_soft_stint(analysis.stint_results, laps_df)

    assert analysis.stint_results.equals(results_snapshot)
    assert laps_df.equals(laps_snapshot)

    assert report.session_key == 1001
    assert report.driver_number == 1
    assert report.stint_number == 1
    assert report.compound == "SOFT"
    assert report.lap_count == 6
    assert (report.min_tyre_age, report.max_tyre_age) == (0, 5)
    assert (report.min_race_lap, report.max_race_lap) == (1, 6)
    assert report.slope_seconds_per_lap == pytest.approx(-0.5)
    assert report.min_lap_duration == pytest.approx(97.5)
    assert report.max_lap_duration == pytest.approx(100.0)
    assert list(report.observations.columns) == [
        "session_key",
        "driver_number",
        "stint_number",
        "lap_number",
        "tyre_age_on_lap",
        "lap_duration",
        "compound",
    ]


def test_investigate_soft_stint_slopes_classifies_and_sorts_slopes() -> None:
    laps_df = _make_diagnostic_laps_df()
    analysis = analyze_within_stint_performance(laps_df)

    soft_inv = investigate_soft_stint_slopes(
        analysis.stint_results,
        laps_df,
        near_zero_threshold=0.01,
        top_n=2,
    )

    assert soft_inv.total_soft_stints == 3
    assert soft_inv.negative_count == 1
    assert soft_inv.near_zero_count == 1
    assert soft_inv.positive_count == 1
    assert soft_inv.sorted_soft_stints["slope_seconds_per_lap"].is_monotonic_increasing
    assert len(soft_inv.most_negative_stints) == 2
    assert soft_inv.most_negative_stints.iloc[0]["driver_number"] == 1


def test_investigate_race_progress_segments_and_collinearity() -> None:
    laps_df = _make_diagnostic_laps_df()

    race_prog = investigate_race_progress(laps_df)

    assert set(race_prog.segment_summary["race_segment"].unique()) == {
        "Early (Laps 1-19)",
        "Mid (Laps 20-38)",
        "Late (Laps 39-57)",
    }
    # Within each uninterrupted stint, lap_number and tyre_age_on_lap are 100% collinear.
    assert (race_prog.within_stint_correlations["corr_race_lap_tyre_age"] > 0.999999).all()
    # Across pooled SOFT stints (early laps 1..6 and late laps 40..45 starting at age 2),
    # pooled correlation differs from within-stint r = 1.0.
    assert race_prog.pooled_correlation_by_compound["SOFT"] < 0.95


def test_diagnostic_error_handling_and_plots(tmp_path: Path) -> None:
    laps_df = _make_diagnostic_laps_df()
    analysis = analyze_within_stint_performance(laps_df)

    hard_only = analysis.stint_results.loc[analysis.stint_results["compound"] == "HARD"]
    with pytest.raises(ValueError, match="No eligible SOFT stints"):
        investigate_extreme_soft_stint(hard_only, laps_df)

    with pytest.raises(ValueError, match="No eligible SOFT stints"):
        investigate_soft_stint_slopes(hard_only)

    extreme = investigate_extreme_soft_stint(analysis.stint_results, laps_df)
    soft_inv = investigate_soft_stint_slopes(analysis.stint_results, laps_df, top_n=2)
    race_prog = investigate_race_progress(laps_df)

    p1 = tmp_path / "extreme.png"
    p2 = tmp_path / "neg_soft.png"
    p3 = tmp_path / "race_prog.png"
    plot_extreme_soft_stint_trend(extreme, p1)
    plot_most_negative_soft_stints(soft_inv.most_negative_stints, laps_df, p2)
    plot_lap_time_by_race_progress(race_prog, p3)
    assert p1.exists() and p1.stat().st_size > 0
    assert p2.exists() and p2.stat().st_size > 0
    assert p3.exists() and p3.stat().st_size > 0


def test_within_stint_diagnostics_separates_same_driver_stint_across_sessions() -> None:
    laps_a = _make_diagnostic_laps_df()
    laps_b = laps_a.copy()
    laps_b["session_key"] = 1002
    # Give session 1002 an even steeper negative SOFT stint for (driver=1, stint=1).
    mask = (laps_b["driver_number"] == 1) & (laps_b["stint_number"] == 1)
    laps_b.loc[mask, "lap_duration"] = 105.0 - 0.8 * laps_b.loc[mask, "tyre_age_on_lap"]
    combined = pd.concat([laps_a, laps_b], ignore_index=True)

    analysis = analyze_within_stint_performance(combined)
    extreme = investigate_extreme_soft_stint(analysis.stint_results, combined)
    assert extreme.session_key == 1002
    assert extreme.driver_number == 1
    assert extreme.stint_number == 1
    assert extreme.lap_count == 6
    assert (extreme.observations["session_key"] == 1002).all()

    soft_inv = investigate_soft_stint_slopes(analysis.stint_results, combined)
    assert soft_inv.total_soft_stints == 6
    race_prog = investigate_race_progress(combined)
    assert len(race_prog.within_stint_correlations) == 8
    assert set(race_prog.within_stint_correlations["session_key"]) == {1001, 1002}
