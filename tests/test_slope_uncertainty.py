"""Unit tests for ``apex.models.slope_uncertainty``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from apex.models.pooled_models import (
    fit_ols_with_cluster_se,
    prepare_pooled_modelling_dataset,
)
from apex.models.slope_uncertainty import (
    compare_compound_slope_uncertainty,
    compute_compound_tyre_age_slopes,
    compute_cr1_covariance_matrix,
    compute_linear_combination_uncertainty,
    plot_compound_slope_uncertainty,
)


def _make_synthetic_dataset(*, n_drivers: int = 5, seed: int = 55) -> pd.DataFrame:
    """Create a synthetic multi-driver, multi-stint dataset for Model D slope tests."""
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
                    + 0.09 * age
                    - 0.45 * is_soft
                    + 0.04 * is_soft * age
                    - 0.05 * lap
                    + 4.5 * is_lap1
                    + 0.30 * (drv - 1)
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


def test_linear_combination_exact_covariance_and_ci() -> None:
    feature_names = ["intercept", "tyre_age_on_lap", "compound_SOFT_x_tyre_age"]
    coef_map = {
        "intercept": 96.0,
        "tyre_age_on_lap": 0.10,
        "compound_SOFT_x_tyre_age": 0.02,
    }
    # Negative off-diagonal covariance must reduce variance below Var(a) + Var(b).
    var_a = 0.0004
    var_b = 0.0009
    cov_ab = -0.0003
    cov_mat = np.array(
        [
            [0.01, 0.0, 0.0],
            [0.0, var_a, cov_ab],
            [0.0, cov_ab, var_b],
        ],
        dtype=float,
    )

    est = compute_linear_combination_uncertainty(
        coef_map,
        cov_mat,
        feature_names,
        {"tyre_age_on_lap": 1.0, "compound_SOFT_x_tyre_age": 1.0},
        degrees_of_freedom=25,
        confidence_level=0.95,
    )
    expected_var = var_a + var_b + 2.0 * cov_ab
    expected_se = float(np.sqrt(expected_var))
    expected_t_crit = float(stats.t.ppf(0.975, df=25))

    assert est.estimate == pytest.approx(0.12, abs=1e-12)
    assert est.variance == pytest.approx(expected_var, abs=1e-12)
    assert est.std_error == pytest.approx(expected_se, abs=1e-12)
    assert est.std_error < float(np.sqrt(var_a) + np.sqrt(var_b))
    assert est.t_critical == pytest.approx(expected_t_crit, abs=1e-12)
    assert est.ci_lower == pytest.approx(0.12 - expected_t_crit * expected_se, abs=1e-12)
    assert est.ci_upper == pytest.approx(0.12 + expected_t_crit * expected_se, abs=1e-12)
    assert est.t_statistic == pytest.approx(0.12 / expected_se, abs=1e-12)
    assert est.p_value == pytest.approx(
        float(2.0 * stats.t.sf(abs(0.12 / expected_se), df=25)), abs=1e-12
    )


def test_linear_combination_rejects_missing_coefficients_and_invalid_covariance() -> None:
    feature_names = ["tyre_age_on_lap", "compound_SOFT_x_tyre_age"]
    coef_map = {"tyre_age_on_lap": 0.10, "compound_SOFT_x_tyre_age": 0.02}
    valid_cov = np.array([[0.01, 0.002], [0.002, 0.02]], dtype=float)

    # Missing term in feature_names
    with pytest.raises(ValueError, match="missing from feature_names"):
        compute_linear_combination_uncertainty(
            coef_map, valid_cov, feature_names, {"unknown_term": 1.0}, degrees_of_freedom=10
        )

    # Missing term in coef_map
    with pytest.raises(ValueError, match="missing from coefficient estimates"):
        compute_linear_combination_uncertainty(
            {"tyre_age_on_lap": 0.10},
            valid_cov,
            feature_names,
            {"tyre_age_on_lap": 1.0, "compound_SOFT_x_tyre_age": 1.0},
            degrees_of_freedom=10,
        )

    # Wrong covariance shape
    with pytest.raises(ValueError, match="cov_matrix must have shape"):
        compute_linear_combination_uncertainty(
            coef_map, np.eye(3), feature_names, {"tyre_age_on_lap": 1.0}, degrees_of_freedom=10
        )

    # Non-symmetric covariance matrix
    asym_cov = np.array([[0.01, 0.005], [0.001, 0.02]], dtype=float)
    with pytest.raises(ValueError, match="symmetric"):
        compute_linear_combination_uncertainty(
            coef_map, asym_cov, feature_names, {"tyre_age_on_lap": 1.0}, degrees_of_freedom=10
        )

    # Non-finite covariance matrix
    nan_cov = np.array([[0.01, np.nan], [np.nan, 0.02]], dtype=float)
    with pytest.raises(ValueError, match="finite"):
        compute_linear_combination_uncertainty(
            coef_map, nan_cov, feature_names, {"tyre_age_on_lap": 1.0}, degrees_of_freedom=10
        )

    # Non-PSD negative linear combination variance
    neg_var_cov = np.array([[0.01, -0.05], [-0.05, 0.01]], dtype=float)
    with pytest.raises(ValueError, match="negative"):
        compute_linear_combination_uncertainty(
            coef_map,
            neg_var_cov,
            feature_names,
            {"tyre_age_on_lap": 1.0, "compound_SOFT_x_tyre_age": 1.0},
            degrees_of_freedom=10,
        )

    # Invalid confidence level / df
    with pytest.raises(ValueError, match="confidence_level"):
        compute_linear_combination_uncertainty(
            coef_map, valid_cov, feature_names, {"tyre_age_on_lap": 1.0}, degrees_of_freedom=10, confidence_level=1.0
        )
    with pytest.raises(ValueError, match="degrees_of_freedom"):
        compute_linear_combination_uncertainty(
            coef_map, valid_cov, feature_names, {"tyre_age_on_lap": 1.0}, degrees_of_freedom=0
        )


def test_cr1_covariance_matrix_validation() -> None:
    X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    e = np.array([0.1, -0.2, 0.15, -0.05])
    groups = {1: np.array([0, 1]), 2: np.array([2, 3])}

    cov, mult, df = compute_cr1_covariance_matrix(X, e, groups)
    assert cov.shape == (2, 2)
    assert np.allclose(cov, cov.T)
    assert df == 1
    assert mult == pytest.approx((2 / 1) * (3 / 2), abs=1e-12)

    # Fewer than 2 clusters rejected
    with pytest.raises(ValueError, match="Insufficient clusters"):
        compute_cr1_covariance_matrix(X, e, {1: np.array([0, 1, 2, 3])})

    # Rank-deficient X rejected
    X_bad = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0]])
    with pytest.raises(ValueError, match="rank-deficient"):
        compute_cr1_covariance_matrix(X_bad, e, groups)


def test_compare_compound_slope_uncertainty_matches_model_d_and_preserves_outputs(
    tmp_path: Path,
) -> None:
    raw = _make_synthetic_dataset(n_drivers=6, seed=19)
    raw_copy = raw.copy(deep=True)
    prepared = prepare_pooled_modelling_dataset(raw)
    prep_copy = prepared.data.copy(deep=True)

    orig_fit = fit_ols_with_cluster_se(prepared, "Model D")
    orig_coefs_copy = orig_fit.coefficients.copy(deep=True)

    report = compare_compound_slope_uncertainty(prepared, orig_fit, confidence_level=0.95)

    # Original inputs and fit result remain completely untouched.
    pd.testing.assert_frame_equal(raw, raw_copy)
    pd.testing.assert_frame_equal(prepared.data, prep_copy)
    pd.testing.assert_frame_equal(orig_fit.coefficients, orig_coefs_copy)

    comp = report.comparison_table
    assert set(comp["model_version"]) == {"Original Model D", "Model D (Lap 1 Excluded)"}
    assert set(comp["compound"]) == {"HARD", "SOFT"}

    # HARD slope & SE in Original Model D must match existing Model D coefficients exactly.
    orig_coefs = orig_fit.coefficients.set_index("term")
    hard_orig = comp.loc[
        (comp["model_version"] == "Original Model D") & (comp["compound"] == "HARD")
    ].iloc[0]
    assert hard_orig["slope"] == pytest.approx(orig_coefs.loc["tyre_age_on_lap", "estimate"], abs=1e-12)
    assert hard_orig["std_error"] == pytest.approx(orig_coefs.loc["tyre_age_on_lap", "cluster_se"], abs=1e-12)
    assert hard_orig["ci_lower"] == pytest.approx(orig_coefs.loc["tyre_age_on_lap", "cluster_ci_lower"], abs=1e-12)
    assert hard_orig["ci_upper"] == pytest.approx(orig_coefs.loc["tyre_age_on_lap", "cluster_ci_upper"], abs=1e-12)

    # SOFT variance must satisfy Var(age) + Var(inter) + 2*Cov(age, inter).
    soft_orig = comp.loc[
        (comp["model_version"] == "Original Model D") & (comp["compound"] == "SOFT")
    ].iloc[0]
    assert soft_orig["slope"] == pytest.approx(
        orig_coefs.loc["tyre_age_on_lap", "estimate"]
        + orig_coefs.loc["compound_SOFT_x_tyre_age", "estimate"],
        abs=1e-12,
    )
    assert soft_orig["variance"] == pytest.approx(
        soft_orig["var_base_age"]
        + soft_orig["var_interaction"]
        + 2.0 * soft_orig["cov_age_interaction"],
        abs=1e-12,
    )
    assert soft_orig["std_error"] == pytest.approx(
        float(np.sqrt(soft_orig["variance"])), abs=1e-12
    )
    assert soft_orig["std_error"] <= soft_orig["naive_sum_se_invalid"] + 1e-12

    # Lap 1 exclusion reduces sample size by 6 (one per driver) and preserves 12 clusters.
    hard_sens = comp.loc[
        (comp["model_version"] == "Model D (Lap 1 Excluded)") & (comp["compound"] == "HARD")
    ].iloc[0]
    assert hard_sens["n_observations"] == hard_orig["n_observations"] - 6
    assert hard_sens["driver_stint_clusters"] == hard_orig["driver_stint_clusters"]

    # Plot creation (populated and empty)
    out_png = plot_compound_slope_uncertainty(comp, tmp_path / "slope_unc.png")
    assert out_png.exists() and out_png.stat().st_size > 0
    empty_png = plot_compound_slope_uncertainty(comp.iloc[0:0], tmp_path / "empty.png")
    assert empty_png.exists() and empty_png.stat().st_size > 0


def test_compute_compound_tyre_age_slopes_rejects_rank_deficient_fit() -> None:
    raw = _make_synthetic_dataset(n_drivers=4, seed=7)
    # Remove Lap 1 so unmodified Model D becomes rank-deficient via zero-variance is_lap_one.
    raw_no_l1 = raw.loc[raw["lap_number"] != 1].copy()
    prepared = prepare_pooled_modelling_dataset(raw_no_l1)
    bad_fit = fit_ols_with_cluster_se(prepared, "Model D")
    assert bad_fit.rank_diagnostics.is_full_rank is False

    with pytest.raises(ValueError, match="rank-deficient"):
        compute_compound_tyre_age_slopes(
            prepared, bad_fit, model_version="Unmodified No Lap 1"
        )


def test_slope_uncertainty_separates_same_driver_stint_clusters_across_sessions() -> None:
    df_a = _make_synthetic_dataset(n_drivers=4, seed=11)
    df_b = _make_synthetic_dataset(n_drivers=4, seed=29)
    df_b["session_key"] = 1002
    combined = pd.concat([df_a, df_b], ignore_index=True)

    prepared = prepare_pooled_modelling_dataset(combined)
    fit = fit_ols_with_cluster_se(prepared, "Model D")
    slopes = compute_compound_tyre_age_slopes(
        prepared, fit, model_version="Two-Session Synthetic"
    )
    # 4 drivers x 2 stints x 2 sessions = 16 distinct clusters (not 8).
    assert (slopes["driver_stint_clusters"] == 16).all()
    assert (slopes["degrees_of_freedom"] == 15).all()
