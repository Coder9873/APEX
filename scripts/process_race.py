"""Configuration-driven raw-to-enriched race lap processing pipeline.

Example:
    python scripts/process_race.py --config configs/2024_bahrain_race.yaml
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Literal

import pandas as pd

# Ensure `src/` is on sys.path so `apex.*` imports resolve when run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from apex.cleaning.lap_cleaner import (  # noqa: E402
    enrich_laps_with_pit_stops,
    enrich_laps_with_stints,
    validate_key_integrity,
    validate_positive_durations,
    validate_required_columns,
    validate_sector_sum,
)
from apex.config import RaceConfig, load_race_config  # noqa: E402

RAW_LAPS_FILENAME = "laps.parquet"
RAW_PIT_FILENAME = "pit_stops.parquet"
RAW_STINTS_FILENAME = "stints.parquet"
OUTPUT_FILENAME = "race_laps_enriched.parquet"
DEFAULT_SECTOR_SUM_TOLERANCE = 0.01


@dataclass(frozen=True)
class RaceProcessingResult:
    """Summary of one completed raw-to-enriched race processing run."""

    config: RaceConfig
    laps_path: Path
    pit_stops_path: Path
    stints_path: Path
    output_path: Path
    input_laps_shape: tuple[int, int]
    input_pit_rows: int
    input_stint_rows: int
    output_shape: tuple[int, int]
    pit_stop_true_count: int
    pit_stop_false_count: int
    non_null_pit_duration_count: int
    compound_counts: dict[str, int]
    min_tyre_age: int | None
    max_tyre_age: int | None
    unmatched_stint_lap_count: int = 0


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for configuration-driven race processing."""
    parser = argparse.ArgumentParser(
        description=(
            "Validate raw laps, enrich with pit-stop and stint/tyre data, and save "
            "race_laps_enriched.parquet under the configured processed directory."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the race YAML configuration file (e.g. configs/2024_bahrain_race.yaml).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly allow overwriting an existing race_laps_enriched.parquet file.",
    )
    parser.add_argument(
        "--sector-sum-tolerance",
        type=float,
        default=DEFAULT_SECTOR_SUM_TOLERANCE,
        help=(
            "Maximum allowed |lap_duration - sum(sectors)| in seconds "
            f"(default: {DEFAULT_SECTOR_SUM_TOLERANCE})."
        ),
    )
    parser.add_argument(
        "--on-unmatched-stint",
        choices=("raise", "allow_incomplete"),
        default="raise",
        help=(
            "Policy for laps with no matching stint: 'raise' (default, strict) or "
            "'allow_incomplete' (retain only unmatched laps with missing lap_duration)."
        ),
    )
    return parser


def _validate_session_key_matches(
    df: pd.DataFrame,
    expected_session_key: int,
    dataset_name: str,
) -> None:
    """Ensure non-empty input datasets belong to ``expected_session_key``."""
    if df.empty or "session_key" not in df.columns:
        return
    observed_keys = sorted(
        {int(v) for v in df["session_key"].dropna().unique().tolist()}
    )
    if observed_keys and observed_keys != [expected_session_key]:
        raise ValueError(
            f"{dataset_name} contains session_key value(s) {observed_keys}, "
            f"expected [{expected_session_key}] from configuration."
        )


def process_race_datasets(
    config: RaceConfig,
    *,
    project_root: Path = PROJECT_ROOT,
    overwrite: bool = False,
    sector_sum_tolerance: float = DEFAULT_SECTOR_SUM_TOLERANCE,
    on_unmatched_stint: Literal["raise", "allow_incomplete"] = "raise",
) -> RaceProcessingResult:
    """Load raw Parquet inputs, validate, enrich with pit & stint metadata, and persist.

    Reuses the existing tested validators and enrichment functions in
    ``apex.cleaning.lap_cleaner`` without modifying raw input files or making
    any network/API calls.
    """
    raw_dir = config.resolve_raw_data_dir(project_root)
    processed_dir = config.resolve_processed_data_dir(project_root)

    laps_path = raw_dir / RAW_LAPS_FILENAME
    pit_path = raw_dir / RAW_PIT_FILENAME
    stints_path = raw_dir / RAW_STINTS_FILENAME
    output_path = processed_dir / OUTPUT_FILENAME

    # 1. Protect existing processed output before doing work.
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Existing processed dataset detected: {output_path}. "
            "Pass --overwrite to replace it explicitly."
        )

    # 2. Ensure all three required raw Parquet inputs exist.
    missing_inputs = [
        path for path in (laps_path, pit_path, stints_path) if not path.exists()
    ]
    if missing_inputs:
        missing_str = ", ".join(str(p) for p in missing_inputs)
        raise FileNotFoundError(
            f"Required raw input file(s) not found: {missing_str}"
        )

    # 3. Read raw datasets (read-only; never mutated on disk).
    laps_df = pd.read_parquet(laps_path)
    pit_df = pd.read_parquet(pit_path)
    stints_df = pd.read_parquet(stints_path)

    if laps_df.empty:
        raise ValueError(f"Raw laps dataset is empty: {laps_path}")

    # 4. Validate raw lap schema, keys, durations, sector sums, and session alignment.
    validate_required_columns(laps_df)
    validate_key_integrity(laps_df)
    validate_positive_durations(laps_df)
    validate_sector_sum(laps_df, tolerance=sector_sum_tolerance)

    _validate_session_key_matches(laps_df, config.session_key, RAW_LAPS_FILENAME)
    _validate_session_key_matches(pit_df, config.session_key, RAW_PIT_FILENAME)
    _validate_session_key_matches(stints_df, config.session_key, RAW_STINTS_FILENAME)

    # 5. Reuse existing pit-stop and stint enrichment functions.
    pit_enriched_df = enrich_laps_with_pit_stops(
        laps_df,
        pit_df,
        on_unmatched="raise",
    )
    enriched_df = enrich_laps_with_stints(
        pit_enriched_df,
        stints_df,
        on_unmatched=on_unmatched_stint,
    )

    # 6. Verify row count, index, and original column preservation before saving.
    if len(enriched_df) != len(laps_df):
        raise ValueError(
            f"Row count changed during enrichment "
            f"(input={len(laps_df)}, output={len(enriched_df)}). Aborting save."
        )
    if not enriched_df.index.equals(laps_df.index):
        raise ValueError("Lap index was not preserved during enrichment. Aborting save.")

    orig_cols = laps_df.columns.tolist()
    if enriched_df.columns[: len(orig_cols)].tolist() != orig_cols:
        raise ValueError(
            "Original lap columns or order were not preserved during enrichment. "
            "Aborting save."
        )

    # 7. Persist enriched dataset under the configured processed directory.
    processed_dir.mkdir(parents=True, exist_ok=True)
    enriched_df.to_parquet(output_path, index=False)

    valid_ages = enriched_df["tyre_age_on_lap"].dropna()
    min_age = int(valid_ages.min()) if not valid_ages.empty else None
    max_age = int(valid_ages.max()) if not valid_ages.empty else None
    compound_counts = {
        str(k): int(v)
        for k, v in enriched_df["compound"].value_counts().sort_index().items()
    }

    return RaceProcessingResult(
        config=config,
        laps_path=laps_path,
        pit_stops_path=pit_path,
        stints_path=stints_path,
        output_path=output_path,
        input_laps_shape=(int(laps_df.shape[0]), int(laps_df.shape[1])),
        input_pit_rows=int(len(pit_df)),
        input_stint_rows=int(len(stints_df)),
        output_shape=(int(enriched_df.shape[0]), int(enriched_df.shape[1])),
        pit_stop_true_count=int(enriched_df["has_pit_stop"].sum()),
        pit_stop_false_count=int((~enriched_df["has_pit_stop"]).sum()),
        non_null_pit_duration_count=int(enriched_df["pit_duration"].notna().sum()),
        compound_counts=compound_counts,
        min_tyre_age=min_age,
        max_tyre_age=max_age,
        unmatched_stint_lap_count=int(enriched_df["stint_number"].isna().sum()),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for configuration-driven raw-to-enriched processing."""
    args = build_arg_parser().parse_args(argv)

    print("APEX - Configuration-Driven Race Processing Pipeline")
    print("=" * 56)
    print(f"Config file: {args.config}")

    try:
        config = load_race_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Configuration error: {exc}")
        return 1

    print(f"Season / Event: {config.season} {config.event_name} ({config.session_type})")
    print(f"Session key:    {config.session_key}")
    print(f"Raw dir:        {config.resolve_raw_data_dir(PROJECT_ROOT)}")
    print(f"Processed dir:  {config.resolve_processed_data_dir(PROJECT_ROOT)}")
    print(f"Overwrite mode: {args.overwrite}")
    print(f"Stint policy:   {args.on_unmatched_stint}")

    try:
        result = process_race_datasets(
            config,
            project_root=PROJECT_ROOT,
            overwrite=args.overwrite,
            sector_sum_tolerance=args.sector_sum_tolerance,
            on_unmatched_stint=args.on_unmatched_stint,
        )
    except FileExistsError as exc:
        print(f"\nOverwrite protection triggered: {exc}")
        return 1
    except FileNotFoundError as exc:
        print(f"\nMissing input dataset: {exc}")
        return 1
    except ImportError as exc:
        print(f"\nMissing Parquet dependency: {exc}")
        return 1
    except (OSError, ValueError, TypeError) as exc:
        print(f"\nProcessing error: {exc}")
        return 1

    print("\nProcessing summary:")
    print(f"  Input laps shape:            {result.input_laps_shape}")
    print(f"  Input pit-stop rows:         {result.input_pit_rows}")
    print(f"  Input stint rows:            {result.input_stint_rows}")
    print(f"  Output enriched shape:       {result.output_shape}")
    print(f"  has_pit_stop=True / False:   {result.pit_stop_true_count} / {result.pit_stop_false_count}")
    print(f"  Non-null pit_duration count: {result.non_null_pit_duration_count}")
    print(f"  Compound distribution:       {result.compound_counts}")
    print(f"  Unmatched incomplete laps:   {result.unmatched_stint_lap_count}")
    if result.min_tyre_age is not None and result.max_tyre_age is not None:
        print(f"  Tyre age on lap range:       {result.min_tyre_age} to {result.max_tyre_age}")
    print(f"  Saved enriched dataset to:   {result.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
