"""Run pooled statistical Models A-D on the 2024 Bahrain GP stint-enriched dataset."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

# Ensure `src/` is on sys.path so `apex.*` imports resolve when run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from apex.models.pooled_models import (  # noqa: E402
    extract_combined_coefficients,
    fit_pooled_models_a_to_d,
    prepare_pooled_modelling_dataset,
    summarize_model_comparison,
)

INPUT_DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "2024_bahrain_race_laps_stint_enriched.parquet"
)
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
COMPARISON_CSV_PATH = PROCESSED_DIR / "pooled_models_comparison.csv"
COEFFICIENTS_CSV_PATH = PROCESSED_DIR / "pooled_models_coefficients.csv"


def main() -> int:
    """Prepare common complete-case dataset, fit Models A-D, and report diagnostics."""
    print("APEX - Pooled Statistical Modelling (Models A-D)")
    print("=" * 55)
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
    print("\nCommon complete-case modelling dataset summary:")
    print(f"  Original rows:                  {rep.original_rows}")
    print(f"  Excluded pit-in (has_pit_stop): {rep.excluded_pit_in}")
    print(f"  Excluded pit-out:               {rep.excluded_pit_out}")
    print(f"  Excluded invalid values:        {rep.excluded_invalid_values}")
    print(f"  Excluded missing identifiers:   {rep.excluded_missing_identifiers}")
    print(f"  Total excluded:                 {rep.total_excluded}")
    print(f"  Final common dataset rows:      {rep.final_rows}")
    print(f"  Drivers / Stint clusters:       {rep.driver_count} / {rep.cluster_count}")
    print(f"  Compounds present:              {list(rep.compounds)}")
    print(f"  Reference compound:             {rep.reference_compound}")
    print(f"  Reference driver:               {rep.reference_driver}")

    results = fit_pooled_models_a_to_d(prepared)
    comparison_df = summarize_model_comparison(results)
    coefficients_df = extract_combined_coefficients(results)

    print("\nModel comparison (Models A-D):")
    print(comparison_df.round(4).to_string(index=False))

    print("\nRank & cluster-robust inference diagnostics:")
    for model_name, fit in results.items():
        r_diag = fit.rank_diagnostics
        c_diag = fit.cluster_diagnostics
        print(
            f"  {model_name}: rank={r_diag.matrix_rank}/{r_diag.n_predictors}, "
            f"full_rank={r_diag.is_full_rank}, cond={r_diag.condition_number:.2f}, "
            f"clusters={c_diag.cluster_count} (size {c_diag.min_cluster_size}..{c_diag.max_cluster_size}), "
            f"reliable={c_diag.inference_reliable}"
        )
        if not r_diag.is_full_rank:
            print(f"    Rank-deficient columns: {list(r_diag.dependent_columns)}")
        for warn in c_diag.reliability_warnings:
            print(f"    Warning: {warn}")

    print("\nKey substantive terms (non-driver coefficients):")
    key_terms = coefficients_df.loc[
        ~coefficients_df["term"].str.startswith("driver_")
    ]
    print(key_terms.round(4).to_string(index=False))

    try:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(COMPARISON_CSV_PATH, index=False)
        coefficients_df.to_csv(COEFFICIENTS_CSV_PATH, index=False)
    except OSError as exc:
        print(f"Error writing model outputs: {exc}")
        return 1

    print("\nSaved outputs:")
    print(f"  {COMPARISON_CSV_PATH}")
    print(f"  {COEFFICIENTS_CSV_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
