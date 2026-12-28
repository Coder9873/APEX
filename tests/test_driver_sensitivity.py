"""Unit tests for Leave-One-Driver-Out analysis in ``apex.models.driver_sensitivity``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apex.models.driver_sensitivity import (
    build_combined_sensitivity_summary,
    plot_lodo_compound_slopes,
    plot_lodo_soft_interaction_changes,
    run_leave_one_driver_out_sensitivity,
)
from apex.models.pooled_models import (
    ModelFitResult,
    PreparedModellingDataset,
    fit_ols_with_cluster_se,
    prepare_pooled_modelling_dataset,
)
from apex.models.slope_uncertainty import compute_compound_tyre_age_slopes


def _make_synthetic_dataset(*, n_drivers: int = 5, seed: int = 41) -> pd.DataFrame:
    """Create synthetic multi-driver, multi-stint data with HARD and SOFT stints."""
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
                    + 0.03 * is_soft * age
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


def test_lodo_driver_exclusion_counts_and_baseline_agreement() -> None:
    raw = _make_synthetic_dataset(n_drivers=5, seed=10)
    prepared = prepare_pooled_modelling_dataset(raw)
    existing_fit = fit_ols_with_cluster_se(prepared, "Model D")
    existing_slopes = compute_compound_tyre_age_slopes(
        prepared, existing_fit, model_version="Original Model D"
    ).set_index("compound")

    res = run_leave_one_driver_out_sensitivity(prepared, exclude_lap_one=False)

    # Baseline must match existing Model D slope estimates exactly.
    assert res.baseline_row["hard_slope"] == pytest.approx(
        float(existing_slopes.loc["HARD", "slope"]), abs=1e-12
    )
    assert res.baseline_row["hard_se"] == pytest.approx(
        float(existing_slopes.loc["HARD", "std_error"]), abs=1e-12
    )
    assert res.baseline_row["soft_slope"] == pytest.approx(
        float(existing_slopes.loc["SOFT", "slope"]), abs=1e-12
    )
    assert res.baseline_row["soft_se"] == pytest.approx(
        float(existing_slopes.loc["SOFT", "std_error"]), abs=1e-12
    )

    iters = res.iterations
    assert list(iters["excluded_driver"]) == [1, 2, 3, 4, 5]
    assert np.all(iters["status"] == "ok")
    assert np.all(iters["is_full_rank"])

    # Verify exact observation and cluster counts and manual refit for Driver 1 (reference driver) & Driver 2.
    for drv in (1, 2):
        row = iters.loc[iters["excluded_driver"] == drv].iloc[0]
        sub = prepared.data.loc[prepared.data["driver_number"] != drv].copy()
        expected_n = len(sub)
        expected_clusters = int(
            sub.groupby(["session_key", "driver_number", "stint_number"]).ngroups
        )
        assert row["n_observations"] == expected_n
        assert row["remaining_drivers"] == 4
        assert row["driver_stint_clusters"] == expected_clusters

        ref_drv = 2 if drv == 1 else 1
        assert row["reference_driver_used"] == ref_drv
        manual_prep = prepare_pooled_modelling_dataset(
            sub, reference_compound="HARD", reference_driver=ref_drv, exclude_pit_laps=False
        )
        manual_fit = fit_ols_with_cluster_se(manual_prep, "Model D")
        manual_slopes = compute_compound_tyre_age_slopes(
            manual_prep, manual_fit, model_version="manual"
        ).set_index("compound")

        assert row["hard_slope"] == pytest.approx(float(manual_slopes.loc["HARD", "slope"]), abs=1e-12)
        assert row["soft_slope"] == pytest.approx(float(manual_slopes.loc["SOFT", "slope"]), abs=1e-12)
        assert row["delta_hard_slope"] == pytest.approx(
            row["hard_slope"] - res.baseline_row["hard_slope"], abs=1e-12
        )
        assert row["delta_soft_slope"] == pytest.approx(
            row["soft_slope"] - res.baseline_row["soft_slope"], abs=1e-12
        )


def test_lodo_records_rank_deficient_and_failed_fits_explicitly() -> None:
    raw = _make_synthetic_dataset(n_drivers=5, seed=22)
    prepared = prepare_pooled_modelling_dataset(raw)

    # Custom hook: fail Driver 2 with ValueError, return rank-deficient fit for Driver 3.
    def _hook(prep: PreparedModellingDataset) -> ModelFitResult:
        present = set(int(d) for d in prep.data["driver_number"].unique().tolist())
        if 2 not in present:
            raise ValueError("Synthetic convergence failure when driver 2 excluded.")
        if 3 not in present:
            # Drop Lap 1 on a copy inside fit to force rank deficiency via is_lap_one.
            no_l1 = prepare_pooled_modelling_dataset(
                prep.data.loc[prep.data["lap_number"] != 1].copy(),
                reference_compound=prep.report.reference_compound,
                reference_driver=prep.report.reference_driver,
                exclude_pit_laps=False,
            )
            return fit_ols_with_cluster_se(no_l1, "Model D")
        return fit_ols_with_cluster_se(prep, "Model D")

    res = run_leave_one_driver_out_sensitivity(prepared, fit_func=_hook)
    iters = res.iterations.set_index("excluded_driver")

    assert len(iters) == 5
    assert iters.loc[2, "status"] == "failed"
    assert "Synthetic convergence failure" in str(iters.loc[2, "error_message"])
    assert bool(iters.loc[2, "is_full_rank"]) is False
    assert np.isnan(iters.loc[2, "hard_slope"])

    assert iters.loc[3, "status"] == "rank_deficient"
    assert "is_lap_one" in str(iters.loc[3, "error_message"])
    assert bool(iters.loc[3, "is_full_rank"]) is False
    assert np.isnan(iters.loc[3, "soft_slope"])

    for ok_drv in (1, 4, 5):
        assert iters.loc[ok_drv, "status"] == "ok"
        assert bool(iters.loc[ok_drv, "is_full_rank"]) is True

    hard_summary = res.summary.loc[res.summary["metric"] == "hard_slope"].iloc[0]
    assert hard_summary["n_iterations"] == 5
    assert hard_summary["n_ok"] == 3
    assert hard_summary["n_failed_or_rank_deficient"] == 2


def test_lodo_lap_one_excluded_omits_indicator_and_separates_summaries(
    tmp_path: Path,
) -> None:
    raw = _make_synthetic_dataset(n_drivers=5, seed=88)
    raw_copy = raw.copy(deep=True)
    prepared = prepare_pooled_modelling_dataset(raw)
    prep_copy = prepared.data.copy(deep=True)

    orig_res = run_leave_one_driver_out_sensitivity(prepared, exclude_lap_one=False)
    no_l1_res = run_leave_one_driver_out_sensitivity(prepared, exclude_lap_one=True)

    # Input immutability.
    pd.testing.assert_frame_equal(raw, raw_copy)
    pd.testing.assert_frame_equal(prepared.data, prep_copy)

    # Lap 1 excluded baseline removes 5 rows and omits is_lap_one.
    assert no_l1_res.baseline_row["n_observations"] == orig_res.baseline_row["n_observations"] - 5
    assert "is_lap_one" not in set(no_l1_res.baseline_fit.coefficients["term"])
    assert "is_lap_one" in set(orig_res.baseline_fit.coefficients["term"])
    assert np.all(no_l1_res.iterations["n_predictors"] == orig_res.iterations["n_predictors"] - 1)
    assert np.all(no_l1_res.iterations["status"] == "ok")

    combined = build_combined_sensitivity_summary(orig_res, no_l1_res)
    assert set(combined["model_version"]) == {"Original Model D", "Model D (Lap 1 Excluded)"}
    assert set(combined["exclude_lap_one"]) == {False, True}

    slopes_png = plot_lodo_compound_slopes(orig_res, no_l1_res, tmp_path / "lodo_slopes.png")
    delta_png = plot_lodo_soft_interaction_changes(orig_res, no_l1_res, tmp_path / "lodo_delta.png")
    assert slopes_png.exists() and slopes_png.stat().st_size > 0
    assert delta_png.exists() and delta_png.stat().st_size > 0


def test_lodo_rejects_invalid_inputs() -> None:
    empty_df = pd.DataFrame()
    with pytest.raises(ValueError, match="empty"):
        run_leave_one_driver_out_sensitivity(empty_df)

    with pytest.raises(TypeError, match="DataFrame or PreparedModellingDataset"):
        run_leave_one_driver_out_sensitivity("bad")  # type: ignore[arg-type]

    raw = _make_synthetic_dataset(n_drivers=4)
    with pytest.raises(ValueError, match="confidence_level"):
        run_leave_one_driver_out_sensitivity(raw, confidence_level=1.5)


def test_lodo_counts_session_aware_clusters_across_two_sessions() -> None:
    df_a = _make_synthetic_dataset(n_drivers=4, seed=12)
    df_b = _make_synthetic_dataset(n_drivers=4, seed=34)
    df_b["session_key"] = 1002
    combined = pd.concat([df_a, df_b], ignore_index=True)

    res = run_leave_one_driver_out_sensitivity(combined, exclude_lap_one=False)
    # 4 drivers x 2 stints x 2 sessions = 16 baseline clusters; excluding 1 driver leaves 12.
    assert res.baseline_row["driver_stint_clusters"] == 16
    assert (res.iterations["driver_stint_clusters"] == 12).all()
