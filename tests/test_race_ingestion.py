"""Unit tests for configuration-driven OpenF1 ingestion in ``scripts.ingest_race``."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import scripts.ingest_race as ingest_race  # noqa: E402
from apex.config import RaceConfig  # noqa: E402
from apex.ingestion.openf1_client import OpenF1APIError  # noqa: E402


def _write_test_config(
    path: Path,
    *,
    season: int = 2025,
    session_key: int = 12345,
    raw_data_dir: Path | None = None,
) -> Path:
    lines = [
        f"season: {season}",
        "event_name: Synthetic Grand Prix",
        "session_type: Race",
        f"session_key: {session_key}",
        "meeting_key: 777",
    ]
    if raw_data_dir is not None:
        lines.append(f'raw_data_dir: "{raw_data_dir.as_posix()}"')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _sample_payloads(session_key: int = 12345) -> dict[str, list[dict[str, Any]]]:
    return {
        "laps": [
            {
                "session_key": session_key,
                "driver_number": 1,
                "lap_number": 1,
                "lap_duration": 95.123,
                "raw_custom_field": "kept_verbatim",
            },
            {
                "session_key": session_key,
                "driver_number": 1,
                "lap_number": 2,
                "lap_duration": None,  # raw nulls preserved without cleaning
                "raw_custom_field": "row2",
            },
        ],
        "pit": [
            {
                "session_key": session_key,
                "driver_number": 1,
                "lap_number": 15,
                "pit_duration": 24.5,
            }
        ],
        "stints": [
            {
                "session_key": session_key,
                "driver_number": 1,
                "stint_number": 1,
                "compound": "MEDIUM",
                "lap_start": 1,
                "lap_end": 15,
                "tyre_age_at_start": 0,
            }
        ],
    }


def test_ingest_race_streams_fetches_all_three_and_preserves_raw_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, Any] | None]] = []
    payloads = _sample_payloads(session_key=8888)

    def _fake_fetch(
        endpoint: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float = 10.0,
        session: Any = None,
    ) -> list[dict[str, Any]]:
        assert timeout == 12.0
        calls.append((endpoint, params))
        return payloads[endpoint]

    monkeypatch.setattr(ingest_race, "fetch_openf1_json", _fake_fetch)

    cfg = RaceConfig(
        season=2025,
        event_name="Test GP",
        session_type="Race",
        session_key=8888,
    )
    results = ingest_race.ingest_race_streams(
        cfg,
        project_root=tmp_path,
        overwrite=False,
        timeout=12.0,
    )

    assert calls == [
        ("laps", {"session_key": 8888}),
        ("pit", {"session_key": 8888}),
        ("stints", {"session_key": 8888}),
    ]

    expected_dir = tmp_path / "data" / "raw" / "2025" / "8888"
    assert [r.status for r in results] == ["saved", "saved", "saved"]
    assert [r.output_path for r in results] == [
        expected_dir / "laps.parquet",
        expected_dir / "pit_stops.parquet",
        expected_dir / "stints.parquet",
    ]

    laps_df = pd.read_parquet(expected_dir / "laps.parquet")
    assert len(laps_df) == 2
    assert "raw_custom_field" in laps_df.columns
    assert pd.isna(laps_df.loc[1, "lap_duration"])

    pit_df = pd.read_parquet(expected_dir / "pit_stops.parquet")
    assert len(pit_df) == 1
    assert pit_df.loc[0, "pit_duration"] == pytest.approx(24.5)

    stints_df = pd.read_parquet(expected_dir / "stints.parquet")
    assert len(stints_df) == 1
    assert stints_df.loc[0, "compound"] == "MEDIUM"


def test_empty_response_handled_explicitly_without_writing_empty_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payloads = _sample_payloads(session_key=9001)
    payloads["pit"] = []

    def _fake_fetch(endpoint: str, params: Any = None, **kwargs: Any) -> list[dict[str, Any]]:
        return payloads[endpoint]

    monkeypatch.setattr(ingest_race, "fetch_openf1_json", _fake_fetch)

    cfg_path = _write_test_config(tmp_path / "cfg.yaml", season=2024, session_key=9001)
    monkeypatch.setattr(ingest_race, "PROJECT_ROOT", tmp_path)

    exit_code = ingest_race.main(["--config", str(cfg_path)])
    assert exit_code == 0

    raw_dir = tmp_path / "data" / "raw" / "2024" / "9001"
    assert (raw_dir / "laps.parquet").exists()
    assert not (raw_dir / "pit_stops.parquet").exists()
    assert (raw_dir / "stints.parquet").exists()


def test_api_failure_aborts_without_creating_partial_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payloads = _sample_payloads(session_key=9002)

    def _fake_fetch(endpoint: str, params: Any = None, **kwargs: Any) -> list[dict[str, Any]]:
        if endpoint == "stints":
            raise OpenF1APIError("Simulated HTTP 500 error", status_code=500)
        return payloads[endpoint]

    monkeypatch.setattr(ingest_race, "fetch_openf1_json", _fake_fetch)

    cfg_path = _write_test_config(tmp_path / "cfg.yaml", season=2024, session_key=9002)
    monkeypatch.setattr(ingest_race, "PROJECT_ROOT", tmp_path)

    exit_code = ingest_race.main(["--config", str(cfg_path)])
    assert exit_code == 1

    raw_dir = tmp_path / "data" / "raw" / "2024" / "9002"
    assert not raw_dir.exists()


def test_existing_file_protection_and_explicit_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_calls: list[str] = []
    payloads = _sample_payloads(session_key=9003)

    def _fake_fetch(endpoint: str, params: Any = None, **kwargs: Any) -> list[dict[str, Any]]:
        api_calls.append(endpoint)
        return payloads[endpoint]

    monkeypatch.setattr(ingest_race, "fetch_openf1_json", _fake_fetch)
    monkeypatch.setattr(ingest_race, "PROJECT_ROOT", tmp_path)

    cfg_path = _write_test_config(tmp_path / "cfg.yaml", season=2024, session_key=9003)
    raw_dir = tmp_path / "data" / "raw" / "2024" / "9003"
    raw_dir.mkdir(parents=True)
    sentinel_path = raw_dir / "laps.parquet"
    sentinel_df = pd.DataFrame({"sentinel": [42]})
    sentinel_df.to_parquet(sentinel_path, index=False)

    # Without --overwrite: must fail BEFORE calling API and leave sentinel untouched.
    assert ingest_race.main(["--config", str(cfg_path)]) == 1
    assert api_calls == []
    assert list(pd.read_parquet(sentinel_path).columns) == ["sentinel"]

    # With --overwrite: must fetch all 3 streams and replace existing file.
    assert ingest_race.main(["--config", str(cfg_path), "--overwrite"]) == 0
    assert api_calls == ["laps", "pit", "stints"]
    replaced_df = pd.read_parquet(sentinel_path)
    assert "raw_custom_field" in replaced_df.columns
    assert (raw_dir / "pit_stops.parquet").exists()
    assert (raw_dir / "stints.parquet").exists()


def test_cli_reports_missing_config_and_invalid_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ingest_race, "PROJECT_ROOT", tmp_path)
    assert ingest_race.main(["--config", str(tmp_path / "missing.yaml")]) == 1

    cfg_path = _write_test_config(tmp_path / "cfg.yaml", season=2024, session_key=9004)
    assert ingest_race.main(["--config", str(cfg_path), "--timeout", "0"]) == 1
