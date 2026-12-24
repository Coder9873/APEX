"""Unit tests for validated YAML race/session configuration loading."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from apex.config import (
    RaceConfig,
    build_session_data_paths,
    load_race_config,
    parse_race_config,
)


def _write_yaml(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_load_valid_yaml_with_default_paths(tmp_path: Path) -> None:
    cfg_path = _write_yaml(
        tmp_path / "synthetic_race.yaml",
        "\n".join(
            [
                "season: 2025",
                "event_name: '  Example Grand Prix  '",
                "session_type: ' Race '",
                "session_key: 10001",
                "meeting_key: 2001",
            ]
        ),
    )

    cfg = load_race_config(cfg_path)
    assert cfg.season == 2025
    assert cfg.event_name == "Example Grand Prix"
    assert cfg.session_type == "Race"
    assert cfg.session_key == 10001
    assert cfg.meeting_key == 2001
    assert cfg.raw_data_dir == Path("data/raw/2025/10001")
    assert cfg.processed_data_dir == Path("data/processed/2025/10001")


def test_load_valid_yaml_with_explicit_paths_and_optional_meeting_key(tmp_path: Path) -> None:
    cfg_path = _write_yaml(
        tmp_path / "explicit.yaml",
        "\n".join(
            [
                "season: 2024",
                "event_name: Test Circuit GP",
                "session_type: Sprint",
                "session_key: 5555",
                "raw_data_dir: custom/raw/5555",
                "processed_data_dir: custom/processed/5555",
            ]
        ),
    )

    cfg = load_race_config(cfg_path)
    assert cfg.meeting_key is None
    assert cfg.raw_data_dir == Path("custom/raw/5555")
    assert cfg.processed_data_dir == Path("custom/processed/5555")

    root = tmp_path / "project"
    assert cfg.resolve_raw_data_dir(root) == root / "custom/raw/5555"
    assert cfg.resolve_processed_data_dir(root) == root / "custom/processed/5555"

    abs_dir = (tmp_path / "abs_raw").resolve()
    abs_cfg = RaceConfig(
        season=2024,
        event_name="Abs GP",
        session_type="Race",
        session_key=5556,
        raw_data_dir=abs_dir,
    )
    assert abs_cfg.resolve_raw_data_dir(root) == abs_dir


def test_different_sessions_produce_distinct_paths() -> None:
    raw_a, proc_a = build_session_data_paths(2024, 9472)
    raw_b, proc_b = build_session_data_paths(2024, 9480)
    raw_c, proc_c = build_session_data_paths(2025, 9472)

    assert raw_a == Path("data/raw/2024/9472")
    assert proc_a == Path("data/processed/2024/9472")
    assert len({raw_a, raw_b, raw_c}) == 3
    assert len({proc_a, proc_b, proc_c}) == 3


@pytest.mark.parametrize(
    "missing_field",
    ["season", "event_name", "session_type", "session_key"],
)
def test_missing_required_fields_raise_value_error(missing_field: str) -> None:
    payload = {
        "season": 2024,
        "event_name": "Synthetic GP",
        "session_type": "Race",
        "session_key": 1234,
    }
    payload.pop(missing_field)

    with pytest.raises(ValueError, match=missing_field):
        parse_race_config(payload)


def test_unknown_field_rejected() -> None:
    payload = {
        "season": 2024,
        "event_name": "Synthetic GP",
        "session_type": "Race",
        "session_key": 1234,
        "session_kye": 1234,  # typo
    }
    with pytest.raises(ValueError, match="Unknown field"):
        parse_race_config(payload)


@pytest.mark.parametrize("bad_key", [0, -10, True, False, 12.5, "9472"])
def test_invalid_session_key_rejected(bad_key: object) -> None:
    with pytest.raises(ValueError, match="session_key"):
        parse_race_config(
            {
                "season": 2024,
                "event_name": "Synthetic GP",
                "session_type": "Race",
                "session_key": bad_key,
            }
        )


@pytest.mark.parametrize("bad_meeting", [0, -1, True, 1229.0, "1229"])
def test_invalid_meeting_key_rejected(bad_meeting: object) -> None:
    with pytest.raises(ValueError, match="meeting_key"):
        parse_race_config(
            {
                "season": 2024,
                "event_name": "Synthetic GP",
                "session_type": "Race",
                "session_key": 1001,
                "meeting_key": bad_meeting,
            }
        )


@pytest.mark.parametrize("bad_season", [1949, 2101, 0, -2024, True, 2024.0, "2024"])
def test_invalid_season_rejected(bad_season: object) -> None:
    with pytest.raises(ValueError, match="season"):
        parse_race_config(
            {
                "season": bad_season,
                "event_name": "Synthetic GP",
                "session_type": "Race",
                "session_key": 1001,
            }
        )


def test_missing_empty_directory_and_malformed_yaml_files(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError, match="not found"):
        load_race_config(missing_path)

    with pytest.raises(ValueError, match="not a file"):
        load_race_config(tmp_path)

    empty_path = _write_yaml(tmp_path / "empty.yaml", "   \n# comment only\n")
    with pytest.raises(ValueError, match="empty"):
        load_race_config(empty_path)

    bad_yaml = _write_yaml(tmp_path / "bad.yaml", "season: [2024\n")
    with pytest.raises(ValueError, match="Malformed YAML"):
        load_race_config(bad_yaml)

    list_yaml = _write_yaml(tmp_path / "list.yaml", "- item1\n- item2\n")
    with pytest.raises(ValueError, match="mapping"):
        load_race_config(list_yaml)


def test_blank_strings_and_invalid_paths_rejected() -> None:
    with pytest.raises(ValueError, match="event_name"):
        RaceConfig(season=2024, event_name="   ", session_type="Race", session_key=1001)

    with pytest.raises(ValueError, match="session_type"):
        RaceConfig(season=2024, event_name="GP", session_type="", session_key=1001)

    with pytest.raises(ValueError, match="raw_data_dir"):
        RaceConfig(
            season=2024,
            event_name="GP",
            session_type="Race",
            session_key=1001,
            raw_data_dir="   ",
        )

    with pytest.raises(ValueError, match="null characters"):
        RaceConfig(
            season=2024,
            event_name="GP",
            session_type="Race",
            session_key=1001,
            processed_data_dir="data/processed/\x00bad",
        )


def test_race_config_is_immutable() -> None:
    cfg = RaceConfig(
        season=2024,
        event_name="Synthetic GP",
        session_type="Race",
        session_key=1234,
        meeting_key=567,
    )
    with pytest.raises(FrozenInstanceError):
        cfg.session_key = 9999  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        cfg.raw_data_dir = Path("other/path")  # type: ignore[misc]


def test_load_repo_bahrain_config_file() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_race_config(repo_root / "configs" / "2024_bahrain_race.yaml")

    assert cfg.season == 2024
    assert cfg.event_name == "Bahrain Grand Prix"
    assert cfg.session_type == "Race"
    assert cfg.session_key == 9472
    assert cfg.meeting_key == 1229
    assert cfg.raw_data_dir == Path("data/raw/2024/9472")
    assert cfg.processed_data_dir == Path("data/processed/2024/9472")
