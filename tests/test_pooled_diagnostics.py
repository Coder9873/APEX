"""Unit tests for ``apex.models.pooled_diagnostics``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apex.models.pooled_diagnostics import (
    compute_influence_diagnostics,
    compute_residual_diagnostics,
    compare_model_d_clustering,
    investigate_lap_one_influence,
    plot_influence_diagnostics,
    plot_lap_one_sensitivity_coefficients,
    plot_observed_vs_predicted,
    plot_residual_distribution,
    plot_residuals_vs_fitted,
    plot_residuals_vs_race_lap,
    plot_residuals_vs_tyre_age,
    run_driver_wild_cluster_bootstrap,
    run_lap_one_sensitivity_analysis,
    run_model_d_ablation,
)
from apex.models.pooled_models import (
    build_model_design_matrix,
    fit_ols_with_cluster_se,
    prepare_pooled_modelling_dataset,
)


def _make_noisy_multi_driver_dataset(*, seed: int = 123, n_drivers: int = 5) -> pd.DataFrame:
    """Create synthetic multi-driver, multi-stint data with known linear + cluster noise."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for drv in range(1, n_drivers + 1):
        drv_offset = 0.4 * (drv - 1)
        # Three stints per driver across staggered lap windows so covariates are well-conditioned.
        if drv % 2 == 1:
            plans = [
                (1, "SOFT", 1, 14, 0),
                (2, "HARD", 15, 34, 0),
                (3, "HARD", 35, 52, 1),
            ]
        else:
            plans = [
                (1, "HARD", 1, 18, 0),
                (2, "SOFT", 19, 36, 2),
                (3, "SOFT", 37, 52, 0),
            ]

        drv_shock = float(rng.normal(0.0, 0.25))
        for stint_num, comp, lap_start, lap_end, start_age in plans:
            stint_shock = float(rng.normal(0.0, 0.15))
            for lap in range(lap_start, lap_end + 1):
                age = start_age + (lap - lap_start)
                is_lap_one = 1.0 if lap == 1 else 0.0
                is_soft = 1.0 if comp == "SOFT" else 0.0
                dur = (
                    95.5
                    + 0.07 * age
                    - 0.65 * is_soft
                    + 0.05 * is_soft * age
                    - 0.04 * lap
                    + 4.50 * is_lap_one
                    + drv_offset
                    + drv_shock
                    + stint_shock
                    + float(rng.normal(0.0, 0.20))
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


def test_driver_vs_driver_stint_clustering_matches_manual_cr1_and_flags_small_clusters() -> None:
    df = _make_noisy_multi_driver_dataset(n_drivers=5)
    prepared = prepare_pooled_modelling_dataset(df)
    model_d_fit = fit_ols_with_cluster_se(prepared, "Model D")

    rob = compare_model_d_clustering(
        prepared,
        model_d_fit,
        run_wild_bootstrap=True,
        n_bootstrap=99,
        random_seed=7,
    )
    comp = rob.comparison_table

    # Same Model D point estimates across all 3 covariance types.
    cls_est = comp.loc[comp["covariance_type"] == "classical_ols", "estimate"].to_numpy()
    ds_est = comp.loc[comp["covariance_type"] == "driver_stint_cr1", "estimate"].to_numpy()
    drv_est = comp.loc[comp["covariance_type"] == "driver_cr1", "estimate"].to_numpy()
    assert np.allclose(cls_est, ds_est)
    assert np.allclose(cls_est, drv_est)

    # Verify manual driver-level CR1 SE calculation.
    X, _, feature_names = build_model_design_matrix(prepared, "Model D")
    e = model_d_fit.residuals
    n_obs, n_cols = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    driver_groups = prepared.data.groupby("driver_number", sort=False).indices
    g_drv = len(driver_groups)
    assert g_drv == 5
    meat = sum(
        np.outer(X[idx].T @ e[idx], X[idx].T @ e[idx])
        for idx in driver_groups.values()
    )
    mult = (g_drv / (g_drv - 1)) * ((n_obs - 1) / (n_obs - n_cols))
    manual_driver_se = np.sqrt(np.maximum(np.diag(mult * (xtx_inv @ meat @ xtx_inv)), 0.0))

    drv_rows = comp.loc[comp["covariance_type"] == "driver_cr1"].reset_index(drop=True)
    assert np.allclose(drv_rows["std_error"].to_numpy(), manual_driver_se)
    assert np.all(drv_rows["cluster_count"] == 5)
    assert np.all(drv_rows["degrees_of_freedom"] == 4)
    assert np.allclose(drv_rows["finite_sample_correction"].to_numpy(), mult)

    # Reliability checks: 5 drivers (< 30) and driver FE alignment must flag unreliable.
    assert rob.driver_diagnostics.inference_reliable is False
    assert any("Low driver cluster count" in w for w in rob.driver_diagnostics.reliability_warnings)
    assert any("Driver fixed effects" in w for w in rob.driver_diagnostics.reliability_warnings)
    assert np.all(~drv_rows["inference_reliable"].to_numpy(dtype=bool))

    # Cluster scores on driver fixed-effect columns and intercept are zero for every driver cluster;
    # drivers sharing the reference driver's covariate schedule (drivers 3 and 5) have ~0 SE.
    for idx in driver_groups.values():
        assert float(np.sum(e[idx])) == pytest.approx(0.0, abs=1e-10)
    matched_schedule_mask = drv_rows["term"].isin(["driver_3", "driver_5"])
    assert np.all(drv_rows.loc[matched_schedule_mask, "std_error"] <= 1e-10)

    # Wild cluster bootstrap evaluated substantive terms cleanly with existing deps.
    assert rob.wild_cluster_bootstrap.feasible_with_existing_deps is True
    wcb_df = rob.wild_cluster_bootstrap.results
    assert wcb_df.loc[wcb_df["term"] == "tyre_age_on_lap", "wcb_evaluated"].item() is True
    assert wcb_df.loc[wcb_df["term"] == "driver_2", "wcb_evaluated"].item() is False


def test_driver_wild_cluster_bootstrap_matches_explicit_loop() -> None:
    df = _make_noisy_multi_driver_dataset(n_drivers=6, seed=99)
    prepared = prepare_pooled_modelling_dataset(df)
    fit = fit_ols_with_cluster_se(prepared, "Model D")
    X, y, feature_names = build_model_design_matrix(prepared, "Model D")
    driver_groups = prepared.data.groupby("driver_number", sort=False).indices
    beta = fit.coefficients["estimate"].to_numpy(dtype=float)

    n_obs, n_cols = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    g_drv = len(driver_groups)
    mult = (g_drv / (g_drv - 1)) * ((n_obs - 1) / (n_obs - n_cols))
    e = fit.residuals
    meat = sum(
        np.outer(X[idx].T @ e[idx], X[idx].T @ e[idx])
        for idx in driver_groups.values()
    )
    cr1_se = np.sqrt(np.maximum(np.diag(mult * (xtx_inv @ meat @ xtx_inv)), 0.0))

    n_boot = 25
    wcb = run_driver_wild_cluster_bootstrap(
        X,
        y,
        feature_names,
        driver_groups,
        beta_full=beta,
        cr1_se_full=cr1_se,
        n_bootstrap=n_boot,
        random_seed=17,
    )

    # Brute-force reference loop for `tyre_age_on_lap`.
    col_idx = feature_names.index("tyre_age_on_lap")
    keep_cols = [i for i in range(n_cols) if i != col_idx]
    X_res = X[:, keep_cols]
    beta_res, _, _, _ = np.linalg.lstsq(X_res, y, rcond=None)
    y_hat_0 = X_res @ beta_res
    e_res = y - y_hat_0

    rng = np.random.default_rng(17)
    weights = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, g_drv))
    cluster_list = list(driver_groups.values())
    t_obs = abs(beta[col_idx] / cr1_se[col_idx])

    exceed = 0
    for b in range(n_boot):
        w_obs = np.empty(n_obs, dtype=float)
        for g_i, idx in enumerate(cluster_list):
            w_obs[idx] = weights[b, g_i]
        y_star = y_hat_0 + w_obs * e_res
        b_star, _, _, _ = np.linalg.lstsq(X, y_star, rcond=None)
        e_star = y_star - X @ b_star
        meat_star = sum(
            np.outer(X[idx].T @ e_star[idx], X[idx].T @ e_star[idx])
            for idx in cluster_list
        )
        se_star = np.sqrt(np.maximum(np.diag(mult * (xtx_inv @ meat_star @ xtx_inv))[col_idx], 0.0))
        if abs(b_star[col_idx] / se_star) >= t_obs:
            exceed += 1

    expected_p = exceed / n_boot
    actual_p = wcb.results.loc[wcb.results["term"] == "tyre_age_on_lap", "wcb_t_p_value"].item()
    assert actual_p == pytest.approx(expected_p, abs=1e-12)


def test_residual_diagnostics_and_plots(tmp_path: Path) -> None:
    df = _make_noisy_multi_driver_dataset(n_drivers=4, seed=5)
    prepared = prepare_pooled_modelling_dataset(df)
    model_d_fit = fit_ols_with_cluster_se(prepared, "Model D")

    res_diag = compute_residual_diagnostics(prepared, model_d_fit)
    summary = res_diag.summary_table
    overall = summary.loc[summary["group_type"] == "overall"].iloc[0]

    assert overall["n_observations"] == len(prepared.data)
    assert overall["mean_residual"] == pytest.approx(0.0, abs=1e-10)
    assert overall["rmse"] == pytest.approx(model_d_fit.metrics.rmse, abs=1e-12)
    assert overall["mae"] == pytest.approx(model_d_fit.metrics.mae, abs=1e-12)
    # OLS orthogonality guarantees zero linear correlation with columns in X.
    assert overall["corr_with_tyre_age"] == pytest.approx(0.0, abs=1e-10)
    assert overall["corr_with_lap_number"] == pytest.approx(0.0, abs=1e-10)

    # All subgroup types present and partition sample counts cleanly.
    comp_rows = summary.loc[summary["group_type"] == "compound"]
    drv_rows = summary.loc[summary["group_type"] == "driver"]
    seg_rows = summary.loc[summary["group_type"] == "race_segment"]
    assert int(comp_rows["n_observations"].sum()) == len(prepared.data)
    assert int(drv_rows["n_observations"].sum()) == len(prepared.data)
    assert int(seg_rows["n_observations"].sum()) == len(prepared.data)

    plot_paths = [
        plot_residuals_vs_tyre_age(res_diag.observation_residuals, tmp_path / "r_age.png"),
        plot_residuals_vs_race_lap(res_diag.observation_residuals, tmp_path / "r_lap.png"),
        plot_residuals_vs_fitted(res_diag.observation_residuals, tmp_path / "r_fit.png"),
        plot_residual_distribution(res_diag.observation_residuals, tmp_path / "r_dist.png"),
        plot_observed_vs_predicted(res_diag.observation_residuals, tmp_path / "obs_pred.png"),
    ]
    for path in plot_paths:
        assert path.exists()
        assert path.stat().st_size > 0


def test_ablation_d3_equals_model_d_and_tracks_nested_improvements() -> None:
    df = _make_noisy_multi_driver_dataset(n_drivers=5, seed=21)
    prepared = prepare_pooled_modelling_dataset(df)
    model_d_fit = fit_ols_with_cluster_se(prepared, "Model D")

    ablation = run_model_d_ablation(prepared, model_d_fit=model_d_fit)
    table = ablation.comparison_table

    assert ablation.d3_matches_model_d is True
    assert ablation.max_abs_coef_diff_d3_vs_d == pytest.approx(0.0, abs=1e-12)
    assert ablation.max_abs_fitted_diff_d3_vs_d == pytest.approx(0.0, abs=1e-12)

    assert list(table["variant"]) == ["Model C", "D1", "D2", "D3"]
    assert table["n_observations"].nunique() == 1
    assert table["n_observations"].iloc[0] == len(prepared.data)

    # Nested variants must strictly increase predictor count and non-decreasing R^2.
    assert np.all(np.diff(table["n_predictors"].to_numpy()) > 0)
    assert np.all(np.diff(table["r_squared"].to_numpy()) >= -1e-12)

    d3_row = table.loc[table["variant"] == "D3"].iloc[0]
    assert d3_row["d3_matches_model_d"]
    assert d3_row["r_squared"] == pytest.approx(model_d_fit.metrics.r_squared, abs=1e-12)
    assert d3_row["aic"] == pytest.approx(model_d_fit.metrics.aic, abs=1e-12)
    assert d3_row["implied_tyre_age_slope_SOFT"] == pytest.approx(
        d3_row["tyre_age_on_lap_coef"] + d3_row["compound_SOFT_x_tyre_age_coef"],
        abs=1e-12,
    )


def test_influence_diagnostics_match_exact_leave_one_out_and_flag_outlier(
    tmp_path: Path,
) -> None:
    df = _make_noisy_multi_driver_dataset(n_drivers=4, seed=42)
    # Inject a deliberate single-lap spike on a high-tyre-age lap.
    target_idx = df.index[(df["driver_number"] == 2) & (df["stint_number"] == 2)][-1]
    df.loc[target_idx, "lap_duration"] = float(df.loc[target_idx, "lap_duration"]) + 18.0

    prepared = prepare_pooled_modelling_dataset(df)
    model_d_fit = fit_ols_with_cluster_se(prepared, "Model D")
    infl = compute_influence_diagnostics(prepared, model_d_fit)

    assert infl.available is True
    assert infl.studentised_residual_type == "externally_studentised"

    all_obs = infl.all_observations
    X, y, _ = build_model_design_matrix(prepared, "Model D")
    n_obs, k = X.shape
    assert np.sum(all_obs["leverage"].to_numpy()) == pytest.approx(float(k), abs=1e-10)

    # Verify exact leave-one-out equivalence on the injected spike row and a typical row.
    target_row_pos = int(
        all_obs.index[
            (all_obs["driver_number"] == 2)
            & (all_obs["lap_number"] == int(df.loc[target_idx, "lap_number"]))
        ][0]
    )
    beta = model_d_fit.coefficients["estimate"].to_numpy(dtype=float)
    sigma2 = float(np.sum(model_d_fit.residuals**2) / (n_obs - k))
    xtx = X.T @ X

    for pos in (0, target_row_pos):
        mask = np.ones(n_obs, dtype=bool)
        mask[pos] = False
        X_loo = X[mask]
        y_loo = y[mask]
        beta_loo, _, _, _ = np.linalg.lstsq(X_loo, y_loo, rcond=None)
        e_loo = y_loo - X_loo @ beta_loo
        sigma_loo = float(np.sqrt(np.sum(e_loo**2) / (n_obs - k - 1)))
        pred_err_loo = float(y[pos] - X[pos] @ beta_loo)
        xtx_loo_inv = np.linalg.inv(X_loo.T @ X_loo)
        se_pred_loo = float(sigma_loo * np.sqrt(1.0 + X[pos] @ xtx_loo_inv @ X[pos]))
        expected_t_ext = pred_err_loo / se_pred_loo

        diff = beta - beta_loo
        expected_cooks = float((diff @ xtx @ diff) / (k * sigma2))

        assert all_obs.loc[pos, "studentised_residual"] == pytest.approx(
            expected_t_ext, rel=1e-7, abs=1e-7
        )
        assert all_obs.loc[pos, "cooks_distance"] == pytest.approx(
            expected_cooks, rel=1e-7, abs=1e-7
        )

    # The +18s spike must be flagged as influential (Cook's D & externally studentised residual).
    flagged = infl.influential_observations
    assert len(flagged) >= 1
    top_flagged = flagged.iloc[0]
    assert top_flagged["driver_number"] == 2
    assert top_flagged["lap_number"] == int(df.loc[target_idx, "lap_number"])
    assert top_flagged["flag_cooks"]
    assert top_flagged["flag_studentised"]

    png_path = plot_influence_diagnostics(infl, tmp_path / "influence.png")
    assert png_path.exists()
    assert png_path.stat().st_size > 0


def test_diagnostics_do_not_mutate_inputs() -> None:
    df = _make_noisy_multi_driver_dataset(n_drivers=4, seed=11)
    df_orig = df.copy(deep=True)
    prepared = prepare_pooled_modelling_dataset(df)
    prep_orig = prepared.data.copy(deep=True)

    model_d_fit = fit_ols_with_cluster_se(prepared, "Model D")
    _ = compare_model_d_clustering(prepared, model_d_fit, n_bootstrap=25)
    _ = compute_residual_diagnostics(prepared, model_d_fit)
    _ = run_model_d_ablation(prepared, model_d_fit=model_d_fit)
    _ = compute_influence_diagnostics(prepared, model_d_fit)
    _ = investigate_lap_one_influence(prepared, model_d_fit)
    _ = run_lap_one_sensitivity_analysis(prepared, model_d_fit)

    pd.testing.assert_frame_equal(df, df_orig)
    pd.testing.assert_frame_equal(prepared.data, prep_orig)


def test_investigate_lap_one_influence_extracts_and_summarizes_by_driver() -> None:
    df = _make_noisy_multi_driver_dataset(n_drivers=5, seed=31)
    # Inject pronounced Lap 1 heterogeneity across drivers without altering later laps.
    df.loc[(df["driver_number"] == 2) & (df["lap_number"] == 1), "lap_duration"] += 4.5
    df.loc[(df["driver_number"] == 1) & (df["lap_number"] == 1), "lap_duration"] -= 2.5

    prepared = prepare_pooled_modelling_dataset(df)
    model_d_fit = fit_ols_with_cluster_se(prepared, "Model D")
    res = investigate_lap_one_influence(prepared, model_d_fit)

    lap1 = res.lap_one_observations
    assert len(lap1) == 5
    assert np.all(lap1["lap_number"] == 1)
    # Must be sorted by Cook's distance descending.
    cooks_vals = lap1["cooks_distance"].to_numpy(dtype=float)
    assert np.all(np.diff(cooks_vals) <= 1e-12)
    assert lap1.iloc[0]["driver_number"] == 2

    required_cols = {
        "driver_number",
        "compound",
        "tyre_age_on_lap",
        "lap_duration",
        "fitted_duration",
        "residual",
        "leverage",
        "studentised_residual",
        "cooks_distance",
    }
    assert required_cols.issubset(set(lap1.columns))

    drv_sum = res.driver_summary
    assert len(drv_sum) == 5
    assert set(drv_sum["driver_number"]) == {1, 2, 3, 4, 5}
    assert np.all(drv_sum["observation_count"] == 1)
    assert drv_sum.iloc[0]["driver_number"] == 2
    assert np.allclose(
        drv_sum["max_abs_residual"].to_numpy(),
        np.abs(drv_sum["mean_residual"].to_numpy()),
    )
    assert "not be interpreted as causal" in res.interpretation_note.lower()


def test_lap_one_sensitivity_analysis_preserves_original_and_plots(tmp_path: Path) -> None:
    df = _make_noisy_multi_driver_dataset(n_drivers=5, seed=77)
    df.loc[(df["driver_number"] == 2) & (df["lap_number"] == 1), "lap_duration"] += 6.0

    prepared = prepare_pooled_modelling_dataset(df)
    orig_fit = fit_ols_with_cluster_se(prepared, "Model D")
    orig_coefs_copy = orig_fit.coefficients.copy(deep=True)

    sens = run_lap_one_sensitivity_analysis(prepared, orig_fit)

    # Original fit and prepared dataset remain unaltered.
    pd.testing.assert_frame_equal(orig_fit.coefficients, orig_coefs_copy)
    assert (prepared.data["lap_number"] == 1).sum() == 5

    # Retaining is_lap_one on Lap-1-excluded data must be detected as rank-deficient.
    assert sens.unmodified_no_lap1_rank.is_full_rank is False
    assert "is_lap_one" in sens.unmodified_no_lap1_rank.zero_variance_columns

    # Fitted sensitivity model omits is_lap_one, achieves full rank, and reduces obs count by 5.
    assert sens.no_lap1_fit.rank_diagnostics.is_full_rank is True
    assert sens.no_lap1_fit.metrics.n_observations == orig_fit.metrics.n_observations - 5
    assert (sens.no_lap1_prepared.data["lap_number"] == 1).sum() == 0
    assert "is_lap_one" not in set(sens.no_lap1_fit.coefficients["term"])

    comp = sens.comparison_table
    assert {"model_metric", "coefficient", "implied_slope"}.issubset(set(comp["section"]))
    assert "sensitivity analysis only" in sens.sensitivity_note.lower()

    soft_slope_row = comp.loc[comp["name"] == "implied_tyre_age_slope_SOFT"].iloc[0]
    age_row = comp.loc[comp["name"] == "tyre_age_on_lap"].iloc[0]
    inter_row = comp.loc[comp["name"] == "compound_SOFT_x_tyre_age"].iloc[0]
    assert soft_slope_row["no_lap1_value"] == pytest.approx(
        age_row["no_lap1_value"] + inter_row["no_lap1_value"], abs=1e-12
    )

    plot_path = plot_lap_one_sensitivity_coefficients(sens, tmp_path / "lap1_sens.png")
    assert plot_path.exists()
    assert plot_path.stat().st_size > 0


def test_pooled_diagnostics_uses_session_aware_cluster_keys() -> None:
    df_a = _make_noisy_multi_driver_dataset(n_drivers=4, seed=14)
    df_b = _make_noisy_multi_driver_dataset(n_drivers=4, seed=28)
    df_b["session_key"] = 1002
    combined = pd.concat([df_a, df_b], ignore_index=True)

    prepared = prepare_pooled_modelling_dataset(combined)
    fit = fit_ols_with_cluster_se(prepared, "Model D")
    rob = compare_model_d_clustering(prepared, fit, run_wild_bootstrap=False)

    ds_rows = rob.comparison_table.loc[
        rob.comparison_table["covariance_type"] == "driver_stint_cr1"
    ]
    # 4 drivers x 3 stints x 2 sessions = 24 clusters (not 12).
    assert (ds_rows["cluster_count"] == 24).all()
    assert (ds_rows["grouping_variable"] == "session_key,driver_number,stint_number").all()

    infl = compute_influence_diagnostics(prepared, fit)
    assert "session_key" in infl.all_observations.columns
    assert set(infl.all_observations["session_key"]) == {1001, 1002}

    sens = run_lap_one_sensitivity_analysis(prepared, fit)
    assert sens.no_lap1_fit.cluster_diagnostics.cluster_count == 24
