"""Run robustness, residual, ablation, and influence diagnostics on Model D (Bahrain GP)."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

# Ensure `src/` is on sys.path so `apex.*` imports resolve when run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from apex.models.pooled_diagnostics import (  # noqa: E402
    compare_model_d_clustering,
    compute_influence_diagnostics,
    compute_residual_diagnostics,
    plot_influence_diagnostics,
    plot_observed_vs_predicted,
    plot_residual_distribution,
    plot_residuals_vs_fitted,
    plot_residuals_vs_race_lap,
    plot_residuals_vs_tyre_age,
    run_model_d_ablation,
)
from apex.models.pooled_models import (  # noqa: E402
    fit_ols_with_cluster_se,
    prepare_pooled_modelling_dataset,
)

INPUT_DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "2024_bahrain_race_laps_stint_enriched.parquet"
)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROCESSED_DIR / "figures"

CLUSTER_ROBUSTNESS_CSV = PROCESSED_DIR / "pooled_cluster_robustness.csv"
RESIDUAL_SUMMARY_CSV = PROCESSED_DIR / "pooled_residual_summary.csv"
ABLATION_COMPARISON_CSV = PROCESSED_DIR / "pooled_ablation_comparison.csv"
INFLUENTIAL_OBS_CSV = PROCESSED_DIR / "pooled_influential_observations.csv"

RESIDUALS_VS_TYRE_AGE_PNG = FIGURES_DIR / "pooled_residuals_vs_tyre_age.png"
RESIDUALS_VS_RACE_LAP_PNG = FIGURES_DIR / "pooled_residuals_vs_race_lap.png"
RESIDUALS_VS_FITTED_PNG = FIGURES_DIR / "pooled_residuals_vs_fitted.png"
RESIDUAL_DIST_PNG = FIGURES_DIR / "pooled_residual_distribution.png"
OBS_VS_PRED_PNG = FIGURES_DIR / "pooled_observed_vs_predicted.png"
INFLUENCE_DIAG_PNG = FIGURES_DIR / "pooled_influence_diagnostics.png"


def main() -> int:
    """Execute Tasks 1-4 pooled diagnostics on the Bahrain dataset and export artifacts."""
    print("APEX - Pooled Statistical Models: Robustness & Diagnostic Investigation")
    print("=" * 72)
    print(f"Input dataset: {INPUT_DATASET_PATH}")

    if not INPUT_DATASET_PATH.exists():
        print(f"Error: input dataset not found at {INPUT_DATASET_PATH}")
        return 1

    try:
        raw_df = pd.read_parquet(INPUT_DATASET_PATH)
    except (ImportError, OSError, ValueError, TypeError) as exc:
        print(f"Error loading input dataset: {exc}")
        return 1

    try:
        prepared = prepare_pooled_modelling_dataset(raw_df)
    except ValueError as exc:
        print(f"Dataset preparation error: {exc}")
        return 1

    rep = prepared.report
    print(
        f"Prepared common dataset: {rep.final_rows} rows "
        f"(excluded {rep.total_excluded} of {rep.original_rows}), "
        f"drivers={rep.driver_count}, stint_clusters={rep.cluster_count}, "
        f"ref_compound={rep.reference_compound}, ref_driver={rep.reference_driver}"
    )

    model_d_fit = fit_ols_with_cluster_se(prepared, "Model D")

    # Task 1: Clustering robustness & small-sample feasibility
    cluster_rob = compare_model_d_clustering(
        prepared,
        model_d_fit,
        run_wild_bootstrap=True,
        n_bootstrap=999,
        random_seed=42,
    )
    print("\n--- Task 1: Clustering Robustness (Model D) ---")
    print(
        f"Driver-stint CR1 clusters: {cluster_rob.driver_stint_diagnostics.cluster_count}, "
        f"reliable={cluster_rob.driver_stint_diagnostics.inference_reliable}, "
        f"mult={cluster_rob.driver_stint_diagnostics.small_sample_multiplier:.4f}"
    )
    for warn in cluster_rob.driver_stint_diagnostics.reliability_warnings:
        print(f"  [driver-stint warning] {warn}")
    print(
        f"Driver-level CR1 clusters: {cluster_rob.driver_diagnostics.cluster_count}, "
        f"reliable={cluster_rob.driver_diagnostics.inference_reliable}, "
        f"mult={cluster_rob.driver_diagnostics.small_sample_multiplier:.4f}"
    )
    for warn in cluster_rob.driver_diagnostics.reliability_warnings:
        print(f"  [driver-level warning] {warn}")
    print(f"WCB feasible with existing deps: {cluster_rob.wild_cluster_bootstrap.feasible_with_existing_deps}")
    print(f"CR2 note: {cluster_rob.wild_cluster_bootstrap.cr2_limitation_note}")

    key_rob = cluster_rob.comparison_table.loc[
        ~cluster_rob.comparison_table["term"].str.startswith("driver_")
    ]
    print(
        key_rob[
            [
                "term",
                "covariance_type",
                "estimate",
                "std_error",
                "t_statistic",
                "p_value",
                "ci_lower_95",
                "ci_upper_95",
                "wild_cluster_bootstrap_p",
                "inference_reliable",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    # Task 2: Residual diagnostics
    res_diag = compute_residual_diagnostics(prepared, model_d_fit)
    print("\n--- Task 2: Residual Diagnostics (Model D) ---")
    for key, val in res_diag.overall_metrics.items():
        print(f"  {key}: {val:.6f}")

    # Task 3: Model D ablation analysis
    ablation = run_model_d_ablation(prepared, model_d_fit=model_d_fit)
    print("\n--- Task 3: Model D Ablation Comparison ---")
    print(
        f"D3 matches Model D: {ablation.d3_matches_model_d} "
        f"(max |coef diff|={ablation.max_abs_coef_diff_d3_vs_d:.3e}, "
        f"max |fitted diff|={ablation.max_abs_fitted_diff_d3_vs_d:.3e})"
    )
    print(ablation.comparison_table.round(4).to_string(index=False))

    # Task 4: Influence diagnostics
    infl = compute_influence_diagnostics(prepared, model_d_fit)
    print("\n--- Task 4: Influence Diagnostics (Model D) ---")
    print(
        f"Studentised type: {infl.studentised_residual_type}; "
        f"thresholds: h > {infl.leverage_threshold:.4f}, "
        f"|t| > {infl.studentised_threshold:.2f}, D > {infl.cooks_threshold:.4f}"
    )
    print(f"Total flagged potentially influential observations: {len(infl.influential_observations)}")
    if not infl.influential_observations.empty:
        print("Top 10 influential observations by Cook's distance:")
        print(
            infl.influential_observations.head(10)[
                [
                    "driver_number",
                    "stint_number",
                    "lap_number",
                    "compound",
                    "tyre_age_on_lap",
                    "lap_duration",
                    "fitted_duration",
                    "residual",
                    "leverage",
                    "studentised_residual",
                    "cooks_distance",
                    "flag_reasons",
                ]
            ]
            .round(4)
            .to_string(index=False)
        )

    # Export CSVs and figures
    try:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

        cluster_rob.comparison_table.to_csv(CLUSTER_ROBUSTNESS_CSV, index=False)
        res_diag.summary_table.to_csv(RESIDUAL_SUMMARY_CSV, index=False)
        ablation.comparison_table.to_csv(ABLATION_COMPARISON_CSV, index=False)
        infl.influential_observations.to_csv(INFLUENTIAL_OBS_CSV, index=False)

        plot_residuals_vs_tyre_age(res_diag.observation_residuals, RESIDUALS_VS_TYRE_AGE_PNG)
        plot_residuals_vs_race_lap(res_diag.observation_residuals, RESIDUALS_VS_RACE_LAP_PNG)
        plot_residuals_vs_fitted(res_diag.observation_residuals, RESIDUALS_VS_FITTED_PNG)
        plot_residual_distribution(res_diag.observation_residuals, RESIDUAL_DIST_PNG)
        plot_observed_vs_predicted(res_diag.observation_residuals, OBS_VS_PRED_PNG)
        plot_influence_diagnostics(infl, INFLUENCE_DIAG_PNG)
    except OSError as exc:
        print(f"Error writing diagnostic outputs: {exc}")
        return 1

    print("\nSaved CSV outputs:")
    for path in (
        CLUSTER_ROBUSTNESS_CSV,
        RESIDUAL_SUMMARY_CSV,
        ABLATION_COMPARISON_CSV,
        INFLUENTIAL_OBS_CSV,
    ):
        print(f"  {path}")

    print("\nSaved figure outputs:")
    for path in (
        RESIDUALS_VS_TYRE_AGE_PNG,
        RESIDUALS_VS_RACE_LAP_PNG,
        RESIDUALS_VS_FITTED_PNG,
        RESIDUAL_DIST_PNG,
        OBS_VS_PRED_PNG,
        INFLUENCE_DIAG_PNG,
    ):
        print(f"  {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
