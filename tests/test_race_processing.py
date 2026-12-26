"""Unit tests for configuration-driven race processing in ``scripts.process_race``."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.process_race as process_race  # noqa: E402


def _write_config_yaml(
    path: Path,
    *,
    season: int = 2025,
    session_key: int = 7001,
    event_name: str = "Synthetic Grand Prix",
) -> Path:
    path.write_text(
        "\n".join(
            [
                f"season: {season}",
                f"event_name: '{event_name}'",
                "session_type: Race",
                f"session_key: {session_key}",
                "meeting_key: 500",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _make_synthetic_raw_tables(
    session_key: int = 7001,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create minimal valid synthetic laps, pit-stop, and stint DataFrames."""
    laps = pd.DataFrame(
        {
            "session_key": pd.Series([session_key] * 6, dtype="int64"),
            "driver_number": pd.Series([1, 1, 1, 2, 2, 2], dtype="int64"),
            "lap_number": pd.Series([1, 2, 3, 1, 2, 3], dtype="int64"),
            "lap_duration": [95.0, 96.0, 97.0, 95.5, 96.5, 97.5],
            "duration_sector_1": [30.0, 30.5, 31.0, 30.2, 30.7, 31.2],
            "duration_sector_2": [35.0, 35.5, 36.0, 35.3, 35.8, 36.3],
            "duration_sector_3": [30.0, 30.0, 30.0, 30.0, 30.0, 30.0],
            "is_pit_out_lap": [False, False, True, False, False, False],
        }
    )
    pit = pd.DataFrame(
        {
            "session_key": pd.Series([session_key], dtype="int64"),
            "driver_number": pd.Series([1], dtype="int64"),
            "lap_number": pd.Series([2], dtype="int64"),
            "pit_duration": pd.Series([23.4], dtype="float64"),
        }
    )
    stints = pd.DataFrame(
        {
            "session_key": pd.Series([session_key, session_key, session_key], dtype="int64"),
            "driver_number": pd.Series([1, 1, 2], dtype="int64"),
            "stint_number": pd.Series([1, 2, 1], dtype="int64"),
            "lap_start": pd.Series([1, 3, 1], dtype="int64"),
            "lap_end": pd.Series([2, 3, 3], dtype="int64"),
            "compound": ["MEDIUM", "HARD", "SOFT"],
            "tyre_age_at_start": pd.Series([0, 1, 2], dtype="int64"),
        }
    )
    return laps, pit, stints


def _write_raw_session(
    root: Path,
    season: int,
    session_key: int,
    laps: pd.DataFrame,
    pit: pd.DataFrame,
    stints: pd.DataFrame,
) -> Path:
    raw_dir = root / "data" / "raw" / str(season) / str(session_key)
    raw_dir.mkdir(parents=True, exist_ok=True)
    laps.to_parquet(raw_dir / "laps.parquet", index=False)
    pit.to_parquet(raw_dir / "pit_stops.parquet", index=False)
    stints.to_parquet(raw_dir / "stints.parquet", index=False)
    return raw_dir


def test_process_race_enriches_pit_and_stints_and_preserves_raw_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    laps, pit, stints = _make_synthetic_raw_tables(session_key=7001)
    raw_dir = _write_raw_session(tmp_path, 2025, 7001, laps, pit, stints)
    cfg_path = _write_config_yaml(tmp_path / "race.yaml", season=2025, session_key=7001)

    raw_bytes_before = {
        name: (raw_dir / name).read_bytes()
        for name in ("laps.parquet", "pit_stops.parquet", "stints.parquet")
    }

    monkeypatch.setattr(process_race, "PROJECT_ROOT", tmp_path)
    exit_code = process_race.main(["--config", str(cfg_path)])
    assert exit_code == 0

    output_path = tmp_path / "data" / "processed" / "2025" / "7001" / "race_laps_enriched.parquet"
    assert output_path.exists()

    enriched = pd.read_parquet(output_path)
    expected_cols = [
        *laps.columns.tolist(),
        "has_pit_stop",
        "pit_duration",
        "stint_number",
        "compound",
        "tyre_age_at_start",
        "tyre_age_on_lap",
    ]
    assert enriched.columns.tolist() == expected_cols
    assert len(enriched) == len(laps)

    # Pit-stop enrichment verification (Driver 1 lap 2 has pit stop).
    assert enriched["has_pit_stop"].tolist() == [False, True, False, False, False, False]
    assert enriched.loc[1, "pit_duration"] == pytest.approx(23.4)
    assert pd.isna(enriched.loc[0, "pit_duration"])

    # Stint & tyre-age enrichment verification (starting age preserved on first lap of stint).
    assert enriched["stint_number"].tolist() == [1, 1, 2, 1, 1, 1]
    assert enriched["compound"].tolist() == ["MEDIUM", "MEDIUM", "HARD", "SOFT", "SOFT", "SOFT"]
    assert enriched["tyre_age_on_lap"].tolist() == [0, 1, 1, 2, 3, 4]

    # Raw input files remain byte-for-byte unchanged.
    for name, before in raw_bytes_before.items():
        assert (raw_dir / name).read_bytes() == before


def test_missing_input_files_and_invalid_schemas_fail_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(process_race, "PROJECT_ROOT", tmp_path)
    cfg_path = _write_config_yaml(tmp_path / "race.yaml", season=2025, session_key=7002)

    # Missing raw input files
    assert process_race.main(["--config", str(cfg_path)]) == 1

    # Invalid laps schema (missing required duration_sector_1)
    laps, pit, stints = _make_synthetic_raw_tables(session_key=7002)
    _write_raw_session(
        tmp_path, 2025, 7002, laps.drop(columns=["duration_sector_1"]), pit, stints
    )
    assert process_race.main(["--config", str(cfg_path)]) == 1

    # Sector-sum mismatch exceeds tolerance
    bad_laps = laps.copy()
    bad_laps.loc[0, "duration_sector_1"] = 35.0
    _write_raw_session(tmp_path, 2025, 7002, bad_laps, pit, stints)
    assert process_race.main(["--config", str(cfg_path)]) == 1

    # Session key mismatch between config and raw data
    wrong_laps, wrong_pit, wrong_stints = _make_synthetic_raw_tables(session_key=9999)
    _write_raw_session(tmp_path, 2025, 7002, wrong_laps, wrong_pit, wrong_stints)
    assert process_race.main(["--config", str(cfg_path)]) == 1


def test_overwrite_protection_and_explicit_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    laps, pit, stints = _make_synthetic_raw_tables(session_key=7003)
    _write_raw_session(tmp_path, 2025, 7003, laps, pit, stints)
    cfg_path = _write_config_yaml(tmp_path / "race.yaml", season=2025, session_key=7003)
    monkeypatch.setattr(process_race, "PROJECT_ROOT", tmp_path)

    out_path = tmp_path / "data" / "processed" / "2025" / "7003" / "race_laps_enriched.parquet"
    out_path.parent.mkdir(parents=True)
    pd.DataFrame({"sentinel": [123]}).to_parquet(out_path, index=False)

    # Without --overwrite: must abort and preserve sentinel.
    assert process_race.main(["--config", str(cfg_path)]) == 1
    assert list(pd.read_parquet(out_path).columns) == ["sentinel"]

    # With --overwrite: must replace sentinel with enriched dataset.
    assert process_race.main(["--config", str(cfg_path), "--overwrite"]) == 0
    replaced = pd.read_parquet(out_path)
    assert "has_pit_stop" in replaced.columns
    assert "tyre_age_on_lap" in replaced.columns


def test_different_session_configs_produce_distinct_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(process_race, "PROJECT_ROOT", tmp_path)

    for season, key in ((2024, 8001), (2025, 8002)):
        laps, pit, stints = _make_synthetic_raw_tables(session_key=key)
        _write_raw_session(tmp_path, season, key, laps, pit, stints)
        cfg_path = _write_config_yaml(
            tmp_path / f"cfg_{season}_{key}.yaml",
            season=season,
            session_key=key,
        )
        assert process_race.main(["--config", str(cfg_path)]) == 0

    out_a = tmp_path / "data" / "processed" / "2024" / "8001" / "race_laps_enriched.parquet"
    out_b = tmp_path / "data" / "processed" / "2025" / "8002" / "race_laps_enriched.parquet"
    assert out_a.exists() and out_b.exists()
    assert out_a != out_b
    assert pd.read_parquet(out_a)["session_key"].unique().tolist() == [8001]
    assert pd.read_parquet(out_b)["session_key"].unique().tolist() == [8002]


def test_unmatched_pit_record_raises_and_writes_no_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    laps, pit, stints = _make_synthetic_raw_tables(session_key=7004)
    unmatched_pit = pd.concat(
        [
            pit,
            pd.DataFrame(
                {
                    "session_key": pd.Series([7004], dtype="int64"),
                    "driver_number": pd.Series([99], dtype="int64"),
                    "lap_number": pd.Series([10], dtype="int64"),
                    "pit_duration": pd.Series([np.nan], dtype="float64"),
                }
            ),
        ],
        ignore_index=True,
    )
    _write_raw_session(tmp_path, 2025, 7004, laps, unmatched_pit, stints)
    cfg_path = _write_config_yaml(tmp_path / "race.yaml", season=2025, session_key=7004)
    monkeypatch.setattr(process_race, "PROJECT_ROOT", tmp_path)

    assert process_race.main(["--config", str(cfg_path)]) == 1
    out_path = tmp_path / "data" / "processed" / "2025" / "7004" / "race_laps_enriched.parquet"
    assert not out_path.exists()


def test_unmatched_incomplete_stint_lap_policy_default_strict_and_opt_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    laps, pit, stints = _make_synthetic_raw_tables(session_key=7005)
    # Add an incomplete lap past driver 2's final stint boundary (lap_end=3).
    retirement_lap = pd.DataFrame(
        {
            "session_key": pd.Series([7005], dtype="int64"),
            "driver_number": pd.Series([2], dtype="int64"),
            "lap_number": pd.Series([4], dtype="int64"),
            "lap_duration": [np.nan],
            "duration_sector_1": [np.nan],
            "duration_sector_2": [np.nan],
            "duration_sector_3": [np.nan],
            "is_pit_out_lap": [False],
        }
    )
    laps_with_dnf = pd.concat([laps, retirement_lap], ignore_index=True)
    _write_raw_session(tmp_path, 2025, 7005, laps_with_dnf, pit, stints)
    cfg_path = _write_config_yaml(tmp_path / "race.yaml", season=2025, session_key=7005)
    monkeypatch.setattr(process_race, "PROJECT_ROOT", tmp_path)

    out_path = tmp_path / "data" / "processed" / "2025" / "7005" / "race_laps_enriched.parquet"

    # Default policy remains strict and writes no output.
    assert process_race.main(["--config", str(cfg_path)]) == 1
    assert not out_path.exists()

    # Explicit opt-in allows the incomplete unmatched lap and preserves row count.
    assert (
        process_race.main(
            ["--config", str(cfg_path), "--on-unmatched-stint", "allow_incomplete"]
        )
        == 0
    )
    assert out_path.exists()
    enriched = pd.read_parquet(out_path)
    assert len(enriched) == len(laps_with_dnf)
    last_row = enriched.iloc[-1]
    assert int(last_row["driver_number"]) == 2
    assert int(last_row["lap_number"]) == 4
    assert pd.isna(last_row["lap_duration"])
    for col in ("stint_number", "compound", "tyre_age_at_start", "tyre_age_on_lap"):
        assert pd.isna(last_row[col])
    assert int(enriched["stint_number"].isna().sum()) == 1
