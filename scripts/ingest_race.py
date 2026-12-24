"""Configuration-driven raw OpenF1 race ingestion entry point.

Example:
    python scripts/ingest_race.py --config configs/2024_bahrain_race.yaml
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
import sys

import pandas as pd
import requests

# Ensure `src/` is on sys.path so `apex.*` imports resolve when run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from apex.config import RaceConfig, load_race_config  # noqa: E402
from apex.ingestion.openf1_client import (  # noqa: E402
    DEFAULT_TIMEOUT_SECONDS,
    OpenF1APIError,
    fetch_openf1_json,
    records_to_dataframe,
)

# OpenF1 endpoint name -> raw Parquet filename under config.raw_data_dir.
RAW_STREAMS: tuple[tuple[str, str], ...] = (
    ("laps", "laps.parquet"),
    ("pit", "pit_stops.parquet"),
    ("stints", "stints.parquet"),
)


@dataclass(frozen=True)
class StreamIngestionResult:
    """Outcome summary for one ingested raw OpenF1 stream."""

    endpoint: str
    filename: str
    row_count: int
    column_count: int
    status: str  # "saved" or "empty"
    output_path: Path | None


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for configuration-driven raw ingestion."""
    parser = argparse.ArgumentParser(
        description=(
            "Retrieve raw OpenF1 laps, pit-stop, and stint datasets for a race "
            "session defined by a YAML RaceConfig file."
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
        help="Explicitly allow overwriting existing raw Parquet files.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"HTTP request timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    return parser


def _find_existing_outputs(raw_dir: Path) -> list[Path]:
    """Return target stream output paths that already exist on disk."""
    return [
        raw_dir / filename
        for _, filename in RAW_STREAMS
        if (raw_dir / filename).exists()
    ]


def ingest_race_streams(
    config: RaceConfig,
    *,
    project_root: Path = PROJECT_ROOT,
    overwrite: bool = False,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    session: requests.Session | None = None,
) -> list[StreamIngestionResult]:
    """Fetch raw laps, pit stops, and stints from OpenF1 and persist as Parquet.

    - Performs a pre-flight check for existing files before issuing API calls.
    - Fetches all three streams before writing to disk so a mid-run API failure
      does not leave a partially written session directory.
    - Preserves raw API fields verbatim (no cleaning or feature engineering).
    - Never silently converts API errors into empty datasets.
    """
    if timeout <= 0:
        raise ValueError("timeout must be a positive number of seconds.")

    raw_dir = config.resolve_raw_data_dir(project_root)

    if not overwrite:
        existing = _find_existing_outputs(raw_dir)
        if existing:
            existing_list = ", ".join(str(p) for p in existing)
            raise FileExistsError(
                f"Existing raw dataset file(s) detected: {existing_list}. "
                "Aborting before making API calls to prevent overwriting. "
                "Pass --overwrite to replace them explicitly."
            )

    params = {"session_key": config.session_key}
    fetched: list[tuple[str, str, pd.DataFrame]] = []

    # Reuse one HTTP session across the three stream calls when not supplied.
    session_ctx = nullcontext(session) if session is not None else requests.Session()
    with session_ctx as active_session:
        for endpoint, filename in RAW_STREAMS:
            records = fetch_openf1_json(
                endpoint,
                params=params,
                timeout=timeout,
                session=active_session,
            )
            df = records_to_dataframe(records)
            fetched.append((endpoint, filename, df))

    results: list[StreamIngestionResult] = []
    has_data_to_write = any(not df.empty for _, _, df in fetched)
    if has_data_to_write:
        raw_dir.mkdir(parents=True, exist_ok=True)

    for endpoint, filename, df in fetched:
        if df.empty:
            results.append(
                StreamIngestionResult(
                    endpoint=endpoint,
                    filename=filename,
                    row_count=0,
                    column_count=0,
                    status="empty",
                    output_path=None,
                )
            )
            continue

        output_path = raw_dir / filename
        df.to_parquet(output_path, index=False)
        results.append(
            StreamIngestionResult(
                endpoint=endpoint,
                filename=filename,
                row_count=int(len(df)),
                column_count=int(len(df.columns)),
                status="saved",
                output_path=output_path,
            )
        )

    return results


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for configuration-driven OpenF1 raw data ingestion."""
    args = build_arg_parser().parse_args(argv)

    print("APEX - Configuration-Driven Race Ingestion (OpenF1)")
    print("=" * 56)
    print(f"Config file: {args.config}")

    try:
        config = load_race_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Configuration error: {exc}")
        return 1

    raw_dir = config.resolve_raw_data_dir(PROJECT_ROOT)
    print(f"Season / Event: {config.season} {config.event_name} ({config.session_type})")
    print(f"Session key:    {config.session_key}")
    if config.meeting_key is not None:
        print(f"Meeting key:    {config.meeting_key}")
    print(f"Target raw dir: {raw_dir}")
    print(f"Overwrite mode: {args.overwrite}")

    try:
        results = ingest_race_streams(
            config,
            project_root=PROJECT_ROOT,
            overwrite=args.overwrite,
            timeout=args.timeout,
        )
    except FileExistsError as exc:
        print(f"\nOverwrite protection triggered: {exc}")
        return 1
    except OpenF1APIError as exc:
        print(f"\nOpenF1 API error (no files written): {exc}")
        return 1
    except ImportError as exc:
        print(f"\nMissing Parquet dependency: {exc}")
        return 1
    except (OSError, ValueError, TypeError) as exc:
        print(f"\nIngestion error: {exc}")
        return 1

    print("\nIngestion summary:")
    empty_streams: list[str] = []
    for item in results:
        if item.status == "saved":
            print(
                f"  [{item.endpoint}] SAVED  rows={item.row_count}, "
                f"cols={item.column_count} -> {item.output_path}"
            )
        else:
            empty_streams.append(item.endpoint)
            print(
                f"  [{item.endpoint}] EMPTY  rows=0 (no file written)"
            )

    if empty_streams:
        print(
            f"\nNotice: empty API response received for stream(s): {empty_streams}. "
            "No Parquet files were written for empty streams."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
