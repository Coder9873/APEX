"""Unit tests for dedicated Model D residual diagnostics in ``apex.models.residual_diagnostics``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apex.models.pooled_models import (
    fit_ols_with_cluster_se,
    prepare_pooled_modelling_dataset,
)
from apex.models.residual_diagnostics import (
    REQUIRED_RESIDUAL_COLUMNS,
    analyze_residual_distribution,
    analyze_residuals_vs_fitted,
    analyze_residuals_vs_lap_number,
    analyze_residuals_vs_tyre_age,
    build_residual_frame,
    plot_model_d_residuals_vs_fitted,
    plot_model_d_residuals_vs_lap_number,
    plot_model_d_residuals_vs_tyre_age,
    plot_residual_histogram,
    run_model_d_residual_diagnostics,
)


def _make_synthetic_dataset(*, n_drivers: int = 4, seed: int = 12) -> pd.DataFrame:
    """Build a synthetic multi-driver, multi-stint dataset compatible with Model D."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    for drv in range(1, n_drivers + 1):
        plans = (
            [(1, "SOFT", 1, 14, 0), (2, "HARD", 15, 36, 0)]
            if drv % 2 == 1
            else [(1, "HARD", 1, 18, 0), (2, "SOFT", 19, 36, 1)]
        )
        for stint_num, comp, start, end, start_age in plans:
            for lap in range(start, end + 1):
                age = start_age + (lap - start)
                is_soft = 1.0 if comp == "SOFT" else 0.0
                is_lap1 = 1.0 if lap == 1 else 0.0
                dur = (
                    96.0
                    + 0.08 * age
                    - 0.50 * is_soft
                    + 0.03 * is_soft * age
                    - 0.04 * lap
                    + 4.0 * is_lap1
                    + 0.35 * (drv - 1)
                    + float(rng.normal(0.0, 0.25))
                )
                rows.append(
                    {
                        "session_key": 1001,
                        "driver_number": drv,
                        "stint_number": stint_num,
                        "lap_number": lap,
                        "lap_duration": dur,
                        "compound": comp,
                        "tyre_age_on_lap": age,
                        "has_pit_stop": False,
                        "is_pit_out_lap": False,
                    }
                )
    return pd.DataFrame(rows)


def _make_empty_residual_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=[*REQUIRED_RESIDUAL_COLUMNS, "fitted_duration", "residual"])


def test_build_residual_frame_validates_inputs_and_identity() -> None:
    df = _make_synthetic_dataset(n_drivers=3)
    fitted = df["lap_duration"].to_numpy(dtype=float) - 0.5
    residuals = np.full(len(df), 0.5, dtype=float)

    out = build_residual_frame(df, fitted, residuals)
    assert len(out) == len(df)
    assert np.allclose(out["residual"], 0.5)
    assert "fitted_duration" not in df.columns

    # Missing required column
    with pytest.raises(ValueError, match="missing required column"):
        build_residual_frame(df.drop(columns=["compound"]), fitted, residuals)

    # Non-DataFrame input
    with pytest.raises(TypeError, match="pandas DataFrame"):
        build_residual_frame("not_a_df", fitted, residuals)  # type: ignore[arg-type]

    # Length mismatch
    with pytest.raises(ValueError, match="Length mismatch"):
        build_residual_frame(df, fitted[:-1], residuals)

    # Broken residual identity
    with pytest.raises(ValueError, match="Residual identity check failed"):
        build_residual_frame(df, fitted, residuals + 1.0)

    # Non-1D array
    with pytest.raises(ValueError, match="1-dimensional"):
        build_residual_frame(df, fitted.reshape(-1, 1), residuals)


def test_residual_distribution_calculations_and_outlier_flagging() -> None:
    base_res = np.array([-0.4, -0.2, -0.1, 0.0, 0.0, 0.1, 0.2, 0.4, 5.0])
    n = len(base_res)
    fitted = np.full(n, 95.0)
    obs = fitted + base_res
    df = pd.DataFrame(
        {
            "session_key": np.full(n, 1001, dtype=int),
            "driver_number": np.ones(n, dtype=int),
            "stint_number": np.ones(n, dtype=int),
            "lap_number": np.arange(1, n + 1),
            "lap_duration": obs,
            "compound": ["HARD"] * n,
            "tyre_age_on_lap": np.arange(n, dtype=float),
            "fitted_duration": fitted,
            "residual": base_res,
        }
    )

    rep = analyze_residual_distribution(df, z_threshold=2.0, iqr_multiplier=1.5)
    s = rep.stats_summary
    assert s["n_total"] == n
    assert s["n_valid"] == n
    assert s["n_missing_or_nonfinite"] == 0.0
    assert s["mean"] == pytest.approx(float(np.mean(base_res)), abs=1e-12)
    assert s["std"] == pytest.approx(float(np.std(base_res, ddof=1)), abs=1e-12)
    assert s["median"] == pytest.approx(0.0, abs=1e-12)
    assert s["q25"] == pytest.approx(-0.1, abs=1e-12)
    assert s["q75"] == pytest.approx(0.2, abs=1e-12)
    assert s["iqr"] == pytest.approx(0.3, abs=1e-12)
    assert s["rmse"] == pytest.approx(float(np.sqrt(np.mean(base_res**2))), abs=1e-12)
    assert s["mae"] == pytest.approx(float(np.mean(np.abs(base_res))), abs=1e-12)

    flagged = rep.unusually_large_residuals
    assert len(flagged) >= 1
    assert flagged.iloc[0]["residual"] == pytest.approx(5.0)
    assert bool(flagged.iloc[0]["flag_z"]) is True
    assert bool(flagged.iloc[0]["flag_iqr"]) is True

    # Invalid thresholds rejected
    with pytest.raises(ValueError, match="strictly positive"):
        analyze_residual_distribution(df, z_threshold=0.0)
    with pytest.raises(ValueError, match="strictly positive"):
        analyze_residual_distribution(df, iqr_multiplier=-1.0)


def test_residual_distribution_handles_nonfinite_and_empty_inputs() -> None:
    empty_df = _make_empty_residual_frame()
    empty_rep = analyze_residual_distribution(empty_df)
    assert empty_rep.stats_summary["n_total"] == 0.0
    assert empty_rep.stats_summary["n_valid"] == 0.0
    assert np.isnan(empty_rep.stats_summary["mean"])
    assert empty_rep.unusually_large_residuals.empty

    nonfinite_df = pd.DataFrame(
        {
            "session_key": [1001, 1001, 1001],
            "driver_number": [1, 1, 1],
            "stint_number": [1, 1, 1],
            "lap_number": [1, 2, 3],
            "lap_duration": [95.0, 96.0, 97.0],
            "compound": ["HARD", "HARD", "HARD"],
            "tyre_age_on_lap": [0.0, 1.0, 2.0],
            "fitted_duration": [95.0, 96.0, 97.0],
            "residual": [np.nan, np.inf, -np.inf],
        }
    )
    nf_rep = analyze_residual_distribution(nonfinite_df)
    assert nf_rep.stats_summary["n_valid"] == 0.0
    assert nf_rep.stats_summary["n_missing_or_nonfinite"] == 3.0


def test_residuals_vs_fitted_detects_planted_heteroscedasticity() -> None:
    rng = np.random.default_rng(101)
    n = 400
    fitted = np.linspace(92.0, 102.0, n)
    # Residual spread increases linearly with fitted value.
    scale = 0.05 + 0.12 * (fitted - 92.0)
    res = rng.normal(0.0, scale)
    df = pd.DataFrame({"fitted_duration": fitted, "residual": res})

    rep = analyze_residuals_vs_fitted(df, n_bins=8)
    assert len(rep.binned_summary) == 8
    assert rep.diagnostics["abs_res_pearson_corr"] > 0.3
    assert rep.diagnostics["bp_p"] < 1e-4
    assert rep.diagnostics["levene_p"] < 1e-4
    assert rep.diagnostics["std_ratio_max_to_min_bin"] > 3.0

    with pytest.raises(ValueError, match="n_bins must be >= 2"):
        analyze_residuals_vs_fitted(df, n_bins=1)


def test_residuals_vs_tyre_age_detects_planted_curvature() -> None:
    ages = np.tile(np.arange(0, 20, dtype=float), 4)
    centered = ages - float(np.mean(ages))
    # Clear convex quadratic residual curve.
    res = 0.015 * centered**2
    df = pd.DataFrame(
        {
            "compound": ["HARD"] * len(ages),
            "tyre_age_on_lap": ages,
            "lap_number": np.tile(np.arange(2, 22), 4),
            "residual": res,
        }
    )

    rep = analyze_residuals_vs_tyre_age(df)
    all_row = rep.curvature_summary.loc[rep.curvature_summary["compound"] == "ALL"].iloc[0]
    assert all_row["quadratic_coef"] == pytest.approx(0.015, abs=1e-10)
    assert all_row["quadratic_r_squared"] == pytest.approx(1.0, abs=1e-10)
    assert all_row["quadratic_p"] < 1e-12


def test_residuals_vs_lap_number_detects_within_stint_autocorrelation() -> None:
    rng = np.random.default_rng(7)
    rows: list[dict[str, object]] = []
    for drv in (1, 2):
        prev = 0.0
        for lap in range(1, 31):
            # Strong AR(1) residual process with rho = 0.85
            curr = 0.85 * prev + float(rng.normal(0.0, 0.2))
            prev = curr
            rows.append(
                {
                    "session_key": 1001,
                    "driver_number": drv,
                    "stint_number": 1,
                    "lap_number": lap,
                    "residual": curr,
                }
            )
    df = pd.DataFrame(rows)
    rep = analyze_residuals_vs_lap_number(df)

    assert rep.diagnostics["consecutive_stint_pairs"] == 58.0
    assert rep.diagnostics["lag1_within_stint_autocorr"] > 0.65
    assert rep.diagnostics["lag1_within_stint_dw"] < 0.8
    assert not rep.by_lap_summary.empty
    assert not rep.by_segment_summary.empty


def test_empty_datasets_across_all_diagnostic_functions_and_plots(tmp_path: Path) -> None:
    empty = _make_empty_residual_frame()
    dist = analyze_residual_distribution(empty)
    fitted = analyze_residuals_vs_fitted(empty)
    age = analyze_residuals_vs_tyre_age(empty)
    lap = analyze_residuals_vs_lap_number(empty)

    assert fitted.binned_summary.empty
    assert age.by_age_summary.empty
    assert lap.by_lap_summary.empty
    assert lap.by_segment_summary.empty

    paths = [
        plot_residual_histogram(empty, dist, tmp_path / "hist.png"),
        plot_model_d_residuals_vs_fitted(empty, fitted, tmp_path / "fitted.png"),
        plot_model_d_residuals_vs_tyre_age(empty, age, tmp_path / "age.png"),
        plot_model_d_residuals_vs_lap_number(empty, lap, tmp_path / "lap.png"),
    ]
    for p in paths:
        assert p.exists()
        assert p.stat().st_size > 0


def test_residuals_vs_lap_number_does_not_cross_session_boundaries() -> None:
    # Session 1001 ends at lap 5 and Session 1002 begins at lap 6 for the SAME
    # (driver_number=1, stint_number=1). The boundary pair (5 -> 6) MUST NOT be
    # linked as a consecutive lag-1 residual pair!
    df = pd.DataFrame(
        {
            "session_key": [1001, 1001, 1001, 1002, 1002, 1002],
            "driver_number": [1, 1, 1, 1, 1, 1],
            "stint_number": [1, 1, 1, 1, 1, 1],
            "lap_number": [3, 4, 5, 6, 7, 8],
            "residual": [0.1, 0.2, 0.3, -5.0, -4.9, -4.8],
        }
    )
    rep = analyze_residuals_vs_lap_number(df)
    # Only (3->4), (4->5) in session 1001 and (6->7), (7->8) in session 1002 = 4 pairs (NOT 5).
    assert rep.diagnostics["consecutive_stint_pairs"] == 4.0

    # Pure cross-session boundary only: lap 5 in session 1001, lap 6 in session 1002 -> 0 pairs.
    boundary_only = df.iloc[[2, 3]].copy()
    rep_boundary = analyze_residuals_vs_lap_number(boundary_only)
    assert rep_boundary.diagnostics["consecutive_stint_pairs"] == 0.0
    assert np.isnan(rep_boundary.diagnostics["lag1_within_stint_autocorr"])

    # Missing session_key rejected explicitly.
    with pytest.raises(ValueError, match="session_key"):
        analyze_residuals_vs_lap_number(df.drop(columns=["session_key"]))


def test_end_to_end_model_d_residual_diagnostics_preserves_data_and_plots(tmp_path: Path) -> None:
    raw = _make_synthetic_dataset(n_drivers=5, seed=33)
    raw_copy = raw.copy(deep=True)
    prepared = prepare_pooled_modelling_dataset(raw)
    prep_copy = prepared.data.copy(deep=True)
    model_d_fit = fit_ols_with_cluster_se(prepared, "Model D")

    report = run_model_d_residual_diagnostics(prepared, model_d_fit)

    # Input data completely preserved.
    pd.testing.assert_frame_equal(raw, raw_copy)
    pd.testing.assert_frame_equal(prepared.data, prep_copy)

    # Output structure & OLS residual orthogonality checks.
    assert report.distribution.stats_summary["mean"] == pytest.approx(0.0, abs=1e-10)
    assert report.distribution.stats_summary["rmse"] == pytest.approx(
        model_d_fit.metrics.rmse, abs=1e-12
    )
    assert report.vs_fitted.diagnostics["pearson_corr"] == pytest.approx(0.0, abs=1e-10)
    assert set(report.vs_tyre_age.curvature_summary["compound"]) == {"ALL", "HARD", "SOFT"}
    assert "lag1_within_stint_autocorr" in report.vs_lap_number.diagnostics

    # All 4 diagnostic figures created.
    paths = [
        plot_residual_histogram(report.residuals_df, report.distribution, tmp_path / "h.png"),
        plot_model_d_residuals_vs_fitted(report.residuals_df, report.vs_fitted, tmp_path / "f.png"),
        plot_model_d_residuals_vs_tyre_age(report.residuals_df, report.vs_tyre_age, tmp_path / "a.png"),
        plot_model_d_residuals_vs_lap_number(
            report.residuals_df, report.vs_lap_number, tmp_path / "l.png"
        ),
    ]
    for p in paths:
        assert p.exists()
        assert p.stat().st_size > 0


def test_residuals_vs_lap_number_does_not_cross_session_boundaries() -> None:
    # Session 1001 ends at lap 5 and Session 1002 begins at lap 6 for the SAME
    # (driver_number=1, stint_number=1). The boundary pair (5 -> 6) MUST NOT be
    # linked as a consecutive lag-1 residual pair!
    df = pd.DataFrame(
        {
            "session_key": [1001, 1001, 1001, 1002, 1002, 1002],
            "driver_number": [1, 1, 1, 1, 1, 1],
            "stint_number": [1, 1, 1, 1, 1, 1],
            "lap_number": [3, 4, 5, 6, 7, 8],
            "residual": [0.1, 0.2, 0.3, -5.0, -4.9, -4.8],
        }
    )
    rep = analyze_residuals_vs_lap_number(df)
    # Only (3->4), (4->5) in session 1001 and (6->7), (7->8) in session 1002 = 4 pairs (NOT 5).
    assert rep.diagnostics["consecutive_stint_pairs"] == 4.0

    # Pure cross-session boundary only: lap 5 in session 1001, lap 6 in session 1002 -> 0 pairs.
    boundary_only = df.iloc[[2, 3]].copy()
    rep_boundary = analyze_residuals_vs_lap_number(boundary_only)
    assert rep_boundary.diagnostics["consecutive_stint_pairs"] == 0.0
    assert np.isnan(rep_boundary.diagnostics["lag1_within_stint_autocorr"])

    # Missing session_key rejected explicitly.
    with pytest.raises(ValueError, match="session_key"):
        analyze_residuals_vs_lap_number(df.drop(columns=["session_key"]))
