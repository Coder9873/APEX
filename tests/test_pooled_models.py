"""Unit tests for pooled statistical Models A-D in ``apex.models.pooled_models``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from apex.models.pooled_models import (
    build_model_design_matrix,
    check_matrix_rank,
    fit_ols_with_cluster_se,
    fit_pooled_models_a_to_d,
    prepare_pooled_modelling_dataset,
    summarize_model_comparison,
)


def _make_pooled_synthetic_laps() -> pd.DataFrame:
    """Create a synthetic multi-driver, multi-stint dataset with known data-generating process.

    True generating equation (reference compound=HARD, reference driver=1):
      lap_duration = 96.0
                   + 0.08 * tyre_age_on_lap
                   - 0.80 * (compound == SOFT)
                   + 0.04 * (compound == SOFT) * tyre_age_on_lap
                   - 0.05 * lap_number
                   + 5.00 * is_lap_one
                   + 0.50 * (driver == 2)
                   + 1.00 * (driver == 3)
    """
    rows: list[dict[str, object]] = []
    driver_offsets = {1: 0.0, 2: 0.5, 3: 1.0}

    # Give each driver 2 stints across staggered pit windows so tyre_age and
    # lap_number are not globally collinear.
    stint_plans = {
        1: [(1, "SOFT", 1, 10, 0), (2, "HARD", 11, 22, 0)],
        2: [(1, "HARD", 1, 12, 0), (2, "SOFT", 13, 22, 2)],
        3: [(1, "SOFT", 1, 8, 1), (2, "HARD", 9, 22, 0)],
    }

    for drv, plans in stint_plans.items():
        for stint_num, comp, lap_start, lap_end, start_age in plans:
            for lap in range(lap_start, lap_end + 1):
                age = start_age + (lap - lap_start)
                is_lap_one = 1.0 if lap == 1 else 0.0
                is_soft = 1.0 if comp == "SOFT" else 0.0
                dur = (
                    96.0
                    + 0.08 * age
                    - 0.80 * is_soft
                    + 0.04 * is_soft * age
                    - 0.05 * lap
                    + 5.00 * is_lap_one
                    + driver_offsets[drv]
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


def test_prepare_pooled_modelling_dataset_reports_exclusions_and_preserves_input() -> None:
    df = _make_pooled_synthetic_laps()
    # Add 4 rows to be excluded sequentially: pit-in, pit-out, inf duration, missing compound.
    extra = pd.DataFrame(
        [
            {
                "session_key": 1001,
                "driver_number": 1,
                "stint_number": 1,
                "lap_number": 25,
                "lap_duration": 102.0,
                "compound": "HARD",
                "tyre_age_on_lap": 5,
                "has_pit_stop": True,
                "is_pit_out_lap": True,  # overlaps pit-in; counted once under pit-in
            },
            {
                "session_key": 1001,
                "driver_number": 1,
                "stint_number": 2,
                "lap_number": 26,
                "lap_duration": 120.0,
                "compound": "HARD",
                "tyre_age_on_lap": 0,
                "has_pit_stop": False,
                "is_pit_out_lap": True,
            },
            {
                "session_key": 1001,
                "driver_number": 2,
                "stint_number": 2,
                "lap_number": 27,
                "lap_duration": np.inf,
                "compound": "SOFT",
                "tyre_age_on_lap": 3,
                "has_pit_stop": False,
                "is_pit_out_lap": False,
            },
            {
                "session_key": 1001,
                "driver_number": 3,
                "stint_number": 2,
                "lap_number": 28,
                "lap_duration": 96.0,
                "compound": None,
                "tyre_age_on_lap": 4,
                "has_pit_stop": False,
                "is_pit_out_lap": False,
            },
        ]
    )
    full_df = pd.concat([df, extra], ignore_index=True)
    snapshot = full_df.copy(deep=True)

    prepared = prepare_pooled_modelling_dataset(full_df)

    assert full_df.equals(snapshot)
    rep = prepared.report
    assert rep.original_rows == len(df) + 4
    assert rep.excluded_pit_in == 1
    assert rep.excluded_pit_out == 1
    assert rep.excluded_invalid_values == 1
    assert rep.excluded_missing_identifiers == 1
    assert rep.total_excluded == 4
    assert rep.final_rows == len(df)
    assert rep.reference_compound == "HARD"
    assert rep.reference_driver == 1
    assert rep.driver_count == 3
    assert rep.cluster_count == 6


def test_model_a_to_d_exact_predictor_hierarchy() -> None:
    df = _make_pooled_synthetic_laps()
    prepared = prepare_pooled_modelling_dataset(
        df,
        reference_compound="HARD",
        reference_driver=1,
    )

    _, _, names_a = build_model_design_matrix(prepared, "Model A")
    _, _, names_b = build_model_design_matrix(prepared, "Model B")
    _, _, names_c = build_model_design_matrix(prepared, "Model C")
    _, _, names_d = build_model_design_matrix(prepared, "Model D")

    assert names_a == ["intercept", "tyre_age_on_lap"]
    assert names_b == ["intercept", "tyre_age_on_lap", "lap_number"]
    assert "is_lap_one" not in names_b
    assert names_c == ["intercept", "tyre_age_on_lap", "lap_number", "is_lap_one"]
    assert "is_lap_one" in names_c
    assert names_d == [
        "intercept",
        "tyre_age_on_lap",
        "lap_number",
        "is_lap_one",
        "driver_2",
        "driver_3",
        "compound_SOFT",
        "compound_SOFT_x_tyre_age",
    ]


def test_models_a_to_d_share_same_observations_and_recover_model_d_truth() -> None:
    df = _make_pooled_synthetic_laps()
    prepared = prepare_pooled_modelling_dataset(
        df,
        reference_compound="HARD",
        reference_driver=1,
    )

    results = fit_pooled_models_a_to_d(prepared)
    comparison = summarize_model_comparison(results)

    assert list(results.keys()) == ["Model A", "Model B", "Model C", "Model D"]
    assert (comparison["n_observations"] == prepared.report.final_rows).all()
    assert comparison["is_full_rank"].all()

    # Model D matches the exact data-generating process with HARD as reference compound.
    model_d = results["Model D"]
    assert model_d.metrics.r_squared == pytest.approx(1.0, abs=1e-10)
    assert model_d.metrics.rmse == pytest.approx(0.0, abs=1e-10)

    coefs = model_d.coefficients.set_index("term")["estimate"]
    assert coefs["intercept"] == pytest.approx(96.0)
    assert coefs["tyre_age_on_lap"] == pytest.approx(0.08)
    assert coefs["compound_SOFT"] == pytest.approx(-0.80)
    assert coefs["compound_SOFT_x_tyre_age"] == pytest.approx(0.04)
    assert coefs["lap_number"] == pytest.approx(-0.05)
    assert coefs["is_lap_one"] == pytest.approx(5.00)
    assert coefs["driver_2"] == pytest.approx(0.50)
    assert coefs["driver_3"] == pytest.approx(1.00)

    # Changing reference_compound to SOFT shifts main tyre_age slope to SOFT's 0.12.
    prepared_soft_ref = prepare_pooled_modelling_dataset(
        df,
        reference_compound="SOFT",
        reference_driver=1,
    )
    model_d_soft = fit_ols_with_cluster_se(prepared_soft_ref, "Model D")
    coefs_soft = model_d_soft.coefficients.set_index("term")["estimate"]
    assert model_d_soft.reference_compound == "SOFT"
    assert coefs_soft["tyre_age_on_lap"] == pytest.approx(0.12)
    assert coefs_soft["compound_HARD"] == pytest.approx(0.80)
    assert coefs_soft["compound_HARD_x_tyre_age"] == pytest.approx(-0.04)


def test_rank_deficiency_in_model_c_sets_outputs_to_nan_without_dropping_predictors() -> None:
    # Remove Lap 1: Model B stays full-rank (no is_lap_one), while Model C becomes
    # rank-deficient because `is_lap_one` is identically zero.
    df = _make_pooled_synthetic_laps()
    no_lap_one = df.loc[df["lap_number"] > 1].copy()
    prepared = prepare_pooled_modelling_dataset(no_lap_one)

    X_b, _, names_b = build_model_design_matrix(prepared, "Model B")
    rank_b = check_matrix_rank(X_b, names_b)
    assert "is_lap_one" not in names_b
    assert rank_b.is_full_rank

    X_c, _, names_c = build_model_design_matrix(prepared, "Model C")
    rank_c = check_matrix_rank(X_c, names_c)
    assert "is_lap_one" in names_c
    assert not rank_c.is_full_rank
    assert rank_c.rank_deficiency == 1
    assert "is_lap_one" in rank_c.zero_variance_columns
    assert "is_lap_one" in rank_c.dependent_columns

    # Fitting in non-strict mode keeps all predictor names but masks all estimates
    # and inferential statistics to NaN.
    fit_c = fit_ols_with_cluster_se(prepared, "Model C")
    assert fit_c.coefficients["term"].tolist() == names_c
    assert not fit_c.rank_diagnostics.is_full_rank
    assert np.isinf(fit_c.rank_diagnostics.condition_number)
    assert not fit_c.cluster_diagnostics.inference_reliable

    numeric_cols = [
        "estimate",
        "classical_se",
        "classical_p",
        "cluster_se",
        "cluster_t",
        "cluster_p",
        "cluster_ci_lower",
        "cluster_ci_upper",
    ]
    assert fit_c.coefficients[numeric_cols].isna().all().all()
    assert np.isnan(fit_c.metrics.r_squared)
    assert np.isnan(fit_c.residuals).all()

    with pytest.raises(ValueError, match="rank-deficient"):
        fit_ols_with_cluster_se(prepared, "Model C", raise_on_rank_deficiency=True)


def test_cluster_robust_se_flags_small_cluster_count_and_single_stint_driver_in_model_d() -> None:
    df = _make_pooled_synthetic_laps()
    # Keep only 1 stint for driver 3 -> singleton driver FE in Model D + G=5 clusters (< 30).
    reduced = df.loc[~((df["driver_number"] == 3) & (df["stint_number"] == 2))].copy()
    prepared = prepare_pooled_modelling_dataset(reduced)

    fit_d = fit_ols_with_cluster_se(prepared, "Model D")
    c_diag = fit_d.cluster_diagnostics

    assert c_diag.cluster_count == 5
    assert c_diag.single_stint_drivers == (3,)
    assert not c_diag.inference_reliable
    assert any("Low cluster count" in msg for msg in c_diag.reliability_warnings)
    assert any("single-stint driver" in msg for msg in c_diag.reliability_warnings)


def test_cluster_grouping_uses_exact_driver_stint_pairs() -> None:
    # Ensure (driver=1, stint=12) and (driver=11, stint=2) are distinct clusters.
    rows = []
    for drv, stint in [(1, 12), (11, 2)]:
        for lap in range(1, 5):
            rows.append(
                {
                    "session_key": 1001,
                    "driver_number": drv,
                    "stint_number": stint,
                    "lap_number": lap,
                    "lap_duration": 95.0 + 0.1 * lap,
                    "compound": "HARD",
                    "tyre_age_on_lap": lap - 1,
                }
            )
    prepared = prepare_pooled_modelling_dataset(pd.DataFrame(rows))
    assert prepared.report.cluster_count == 2
    fit_a = fit_ols_with_cluster_se(prepared, "Model A")
    assert fit_a.cluster_diagnostics.cluster_count == 2


def test_cluster_robust_se_matches_manual_cr1_on_noisy_multi_cluster_data() -> None:
    rng = np.random.default_rng(42)
    rows: list[dict[str, object]] = []
    # 40 independent driver-stint clusters with cluster-level random shocks.
    for cluster_idx in range(40):
        drv = (cluster_idx % 4) + 1
        stint = (cluster_idx // 4) + 1
        comp = "HARD" if cluster_idx % 2 == 0 else "SOFT"
        shock = rng.normal(0.0, 0.4)
        for age in range(6):
            lap = (stint - 1) * 6 + age + 1
            dur = (
                95.0
                + 0.1 * age
                - 0.5 * (comp == "SOFT")
                + shock
                + rng.normal(0.0, 0.05)
            )
            rows.append(
                {
                    "session_key": 1001,
                    "driver_number": drv,
                    "stint_number": stint,
                    "lap_number": lap,
                    "lap_duration": dur,
                    "compound": comp,
                    "tyre_age_on_lap": age,
                }
            )
    df = pd.DataFrame(rows)
    prepared = prepare_pooled_modelling_dataset(df)
    fit_a = fit_ols_with_cluster_se(prepared, "Model A")

    assert fit_a.cluster_diagnostics.cluster_count == 40
    assert fit_a.cluster_diagnostics.inference_reliable

    # Verify cluster_se numerically matches the manual CR1 sandwich formula.
    X, y, _ = build_model_design_matrix(prepared, "Model A")
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n_obs, n_cols = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    meat = np.zeros((n_cols, n_cols), dtype=float)
    groups = prepared.data.groupby(
        ["session_key", "driver_number", "stint_number"], sort=False
    ).indices
    for row_idx in groups.values():
        score = X[row_idx].T @ resid[row_idx]
        meat += np.outer(score, score)
    g = len(groups)
    manual_cr1_cov = (g / (g - 1)) * ((n_obs - 1) / (n_obs - n_cols)) * (xtx_inv @ meat @ xtx_inv)
    manual_cr1_se = np.sqrt(np.diag(manual_cr1_cov))
    assert np.allclose(fit_a.coefficients["cluster_se"].to_numpy(), manual_cr1_se)

    # With cluster-level shocks, cluster-robust SE on intercept should
    # exceed naive homoskedastic classical SE.
    intercept_row = fit_a.coefficients.loc[
        fit_a.coefficients["term"] == "intercept"
    ].iloc[0]
    assert intercept_row["cluster_se"] > intercept_row["classical_se"]


def test_prepare_pooled_modelling_dataset_handles_nullable_int64_and_reconciles_exclusions() -> None:
    # Reproduce Saudi-style nullable Int64 columns containing pd.NA across
    # stint_number, tyre_age_on_lap, driver_number, and lap_number.
    df = pd.DataFrame(
        {
            "session_key": [1001] * 9,
            "driver_number": pd.array([1, 1, 2, 10, 18, 3, 4, pd.NA, 5], dtype="Int64"),
            "stint_number": pd.array([1, 1, 1, pd.NA, pd.NA, pd.NA, 1, 1, 1], dtype="Int64"),
            "lap_number": pd.array([1, 2, 1, 2, 6, 3, 4, 5, pd.NA], dtype="Int64"),
            "lap_duration": [95.0, 95.5, 96.0, np.nan, np.nan, 95.2, 95.8, 96.1, 96.2],
            "compound": ["HARD", "HARD", "MEDIUM", None, None, "SOFT", "HARD", "HARD", "HARD"],
            "tyre_age_on_lap": pd.array([0, 1, 0, pd.NA, pd.NA, 2, pd.NA, 3, 4], dtype="Int64"),
            "has_pit_stop": [False] * 9,
            "is_pit_out_lap": [False] * 9,
        }
    )
    snapshot = df.copy(deep=True)

    prepared = prepare_pooled_modelling_dataset(df)

    # Input DataFrame remains completely untouched.
    pd.testing.assert_frame_equal(df, snapshot)

    rep = prepared.report
    # Sequential mutually exclusive exclusion counts:
    # - excluded_invalid_values (Step 3): rows with missing lap_duration/tyre_age
    #   -> (driver=10, lap=2), (driver=18, lap=6), (driver=4, lap=4) = 3
    # - excluded_missing_identifiers (Step 4): rows with valid timing/age but missing IDs
    #   -> (driver=3, stint=<NA>), (driver=<NA>, lap=5), (driver=5, lap=<NA>) = 3
    # - retained valid rows: (driver=1, lap=1), (driver=1, lap=2), (driver=2, lap=1) = 3
    assert rep.original_rows == 9
    assert rep.excluded_pit_in == 0
    assert rep.excluded_pit_out == 0
    assert rep.excluded_invalid_values == 3
    assert rep.excluded_missing_identifiers == 3
    assert rep.total_excluded == 6
    assert rep.final_rows == 3
    assert (
        rep.excluded_pit_in
        + rep.excluded_pit_out
        + rep.excluded_invalid_values
        + rep.excluded_missing_identifiers
        == rep.total_excluded
        == rep.original_rows - rep.final_rows
    )

    out = prepared.data
    assert out["driver_number"].dtype == "int64"
    assert out["stint_number"].dtype == "int64"
    assert out["lap_number"].dtype == "int64"
    assert out["tyre_age_on_lap"].dtype == "float64"
    assert out["lap_duration"].dtype == "float64"
    assert out["is_lap_one"].dtype == "int64"
    for col in ("driver_number", "stint_number", "lap_number", "compound", "tyre_age_on_lap", "lap_duration"):
        assert not out[col].isna().any()


def test_prepare_pooled_modelling_dataset_ordinary_dtypes_unchanged() -> None:
    df = _make_pooled_synthetic_laps()
    prepared = prepare_pooled_modelling_dataset(df)
    rep = prepared.report
    assert rep.total_excluded == rep.original_rows - rep.final_rows == 0
    assert prepared.data["driver_number"].dtype == "int64"
    assert prepared.data["stint_number"].dtype == "int64"
    assert prepared.data["lap_number"].dtype == "int64"
    assert prepared.data["tyre_age_on_lap"].dtype == "float64"
    assert prepared.data["lap_duration"].dtype == "float64"


def test_cluster_grouping_separates_same_driver_stint_across_sessions() -> None:
    rows: list[dict[str, object]] = []
    # Exact same (driver_number, stint_number) in two distinct sessions -> 4 clusters, not 2.
    for sess in (1001, 1002):
        for drv, stint in ((1, 1), (1, 2)):
            for age in range(4):
                rows.append(
                    {
                        "session_key": sess,
                        "driver_number": drv,
                        "stint_number": stint,
                        "lap_number": (stint - 1) * 4 + age + 1,
                        "lap_duration": (
                            94.0
                            + (0.12 if sess == 1001 else 0.08) * age
                            + (2.0 if sess == 1001 else 0.0)
                        ),
                        "compound": "HARD",
                        "tyre_age_on_lap": age,
                    }
                )
    df = pd.DataFrame(rows)
    # Shuffle rows to verify deterministic sorting by (session_key, driver_number, lap_number).
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    prepared = prepare_pooled_modelling_dataset(shuffled)

    assert prepared.report.cluster_count == 4
    expected_order = (
        shuffled.sort_values(by=["session_key", "driver_number", "lap_number"])
        [["session_key", "driver_number", "lap_number"]]
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        prepared.data[["session_key", "driver_number", "lap_number"]].reset_index(drop=True),
        expected_order,
    )

    fit_a = fit_ols_with_cluster_se(prepared, "Model A")
    assert fit_a.cluster_diagnostics.cluster_count == 4
    assert fit_a.cluster_diagnostics.min_cluster_size == 4
    assert fit_a.cluster_diagnostics.max_cluster_size == 4
    assert fit_a.cluster_diagnostics.single_stint_drivers == ()

    # Verify manual CR1 SE computed on 3-tuple clusters matches exactly.
    X, y, _ = build_model_design_matrix(prepared, "Model A")
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n_obs, n_cols = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    groups = prepared.data.groupby(
        ["session_key", "driver_number", "stint_number"], sort=False
    ).indices
    meat = sum(np.outer(X[idx].T @ resid[idx], X[idx].T @ resid[idx]) for idx in groups.values())
    mult = (4 / 3) * ((n_obs - 1) / (n_obs - n_cols))
    manual_se = np.sqrt(np.maximum(np.diag(mult * (xtx_inv @ meat @ xtx_inv)), 0.0))
    assert np.all(manual_se > 0.0)
    assert np.allclose(fit_a.coefficients["cluster_se"].to_numpy(), manual_se)


def test_prepare_pooled_modelling_dataset_rejects_missing_or_invalid_session_key() -> None:
    df = _make_pooled_synthetic_laps()
    with pytest.raises(ValueError, match="session_key"):
        prepare_pooled_modelling_dataset(df.drop(columns=["session_key"]))

    bad_null = df.copy()
    bad_null.loc[0, "session_key"] = pd.NA
    with pytest.raises(ValueError, match="session_key"):
        prepare_pooled_modelling_dataset(bad_null)

    bad_zero = df.copy()
    bad_zero.loc[0, "session_key"] = 0
    with pytest.raises(ValueError, match="session_key"):
        prepare_pooled_modelling_dataset(bad_zero)
