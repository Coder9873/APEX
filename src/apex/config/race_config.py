"""Validated, immutable race/session configuration loading from YAML."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_RAW_BASE_DIR = Path("data/raw")
DEFAULT_PROCESSED_BASE_DIR = Path("data/processed")

MIN_VALID_SEASON = 1950
MAX_VALID_SEASON = 2100

REQUIRED_CONFIG_FIELDS: tuple[str, ...] = (
    "season",
    "event_name",
    "session_type",
    "session_key",
)

ALLOWED_CONFIG_FIELDS: tuple[str, ...] = (
    *REQUIRED_CONFIG_FIELDS,
    "meeting_key",
    "raw_data_dir",
    "processed_data_dir",
)


# ---------------------------------------------------------------------------
# Validation Helpers
# ---------------------------------------------------------------------------


def _validate_positive_int(value: Any, field_name: str) -> int:
    """Validate that ``value`` is a strict positive integer (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Field '{field_name}' must be a positive integer, got {type(value).__name__}: {value!r}."
        )
    if value <= 0:
        raise ValueError(
            f"Field '{field_name}' must be a positive integer (> 0), got {value}."
        )
    return value


def _validate_season(value: Any) -> int:
    """Validate that ``season`` is a realistic Formula 1 World Championship year."""
    season = _validate_positive_int(value, "season")
    if season < MIN_VALID_SEASON or season > MAX_VALID_SEASON:
        raise ValueError(
            f"Field 'season' must be between {MIN_VALID_SEASON} and {MAX_VALID_SEASON}, got {season}."
        )
    return season


def _validate_non_empty_str(value: Any, field_name: str) -> str:
    """Validate and strip a required non-empty string field."""
    if not isinstance(value, str):
        raise ValueError(
            f"Field '{field_name}' must be a non-empty string, got {type(value).__name__}: {value!r}."
        )
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"Field '{field_name}' must not be empty or whitespace.")
    return cleaned


def _validate_path_value(value: Any, field_name: str) -> Path:
    """Validate and normalize a filesystem directory path."""
    if not isinstance(value, (str, Path)):
        raise ValueError(
            f"Field '{field_name}' must be a path string or Path object, "
            f"got {type(value).__name__}: {value!r}."
        )
    raw_str = str(value).strip()
    if not raw_str:
        raise ValueError(f"Field '{field_name}' must not be empty or whitespace.")
    if "\x00" in raw_str:
        raise ValueError(f"Field '{field_name}' must not contain null characters.")
    return Path(raw_str)


# ---------------------------------------------------------------------------
# Path Construction
# ---------------------------------------------------------------------------


def build_session_data_paths(
    season: int,
    session_key: int,
    *,
    raw_base_dir: Path | str = DEFAULT_RAW_BASE_DIR,
    processed_base_dir: Path | str = DEFAULT_PROCESSED_BASE_DIR,
) -> tuple[Path, Path]:
    """Build standard event-scoped ``(raw_data_dir, processed_data_dir)`` paths.

    Follows the convention:
      - ``{raw_base_dir}/{season}/{session_key}``
      - ``{processed_base_dir}/{season}/{session_key}``
    """
    valid_season = _validate_season(season)
    valid_session_key = _validate_positive_int(session_key, "session_key")
    raw_base = _validate_path_value(raw_base_dir, "raw_base_dir")
    proc_base = _validate_path_value(processed_base_dir, "processed_base_dir")

    return (
        raw_base / str(valid_season) / str(valid_session_key),
        proc_base / str(valid_season) / str(valid_session_key),
    )


# ---------------------------------------------------------------------------
# Configuration Model & Loaders
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RaceConfig:
    """Immutable, validated configuration describing one race/session dataset scope."""

    season: int
    event_name: str
    session_type: str
    session_key: int
    meeting_key: int | None = None
    raw_data_dir: Path | None = None
    processed_data_dir: Path | None = None

    def __post_init__(self) -> None:
        valid_season = _validate_season(self.season)
        valid_event = _validate_non_empty_str(self.event_name, "event_name")
        valid_session_type = _validate_non_empty_str(self.session_type, "session_type")
        valid_session_key = _validate_positive_int(self.session_key, "session_key")
        valid_meeting_key = (
            _validate_positive_int(self.meeting_key, "meeting_key")
            if self.meeting_key is not None
            else None
        )

        default_raw_dir, default_processed_dir = build_session_data_paths(
            valid_season,
            valid_session_key,
        )
        valid_raw_dir = (
            _validate_path_value(self.raw_data_dir, "raw_data_dir")
            if self.raw_data_dir is not None
            else default_raw_dir
        )
        valid_processed_dir = (
            _validate_path_value(self.processed_data_dir, "processed_data_dir")
            if self.processed_data_dir is not None
            else default_processed_dir
        )

        object.__setattr__(self, "season", valid_season)
        object.__setattr__(self, "event_name", valid_event)
        object.__setattr__(self, "session_type", valid_session_type)
        object.__setattr__(self, "session_key", valid_session_key)
        object.__setattr__(self, "meeting_key", valid_meeting_key)
        object.__setattr__(self, "raw_data_dir", valid_raw_dir)
        object.__setattr__(self, "processed_data_dir", valid_processed_dir)

    def resolve_raw_data_dir(self, base_dir: Path | str | None = None) -> Path:
        """Return ``raw_data_dir``, resolved against ``base_dir`` if relative."""
        assert self.raw_data_dir is not None
        if base_dir is not None and not self.raw_data_dir.is_absolute():
            return Path(base_dir) / self.raw_data_dir
        return self.raw_data_dir

    def resolve_processed_data_dir(self, base_dir: Path | str | None = None) -> Path:
        """Return ``processed_data_dir``, resolved against ``base_dir`` if relative."""
        assert self.processed_data_dir is not None
        if base_dir is not None and not self.processed_data_dir.is_absolute():
            return Path(base_dir) / self.processed_data_dir
        return self.processed_data_dir


def parse_race_config(
    raw_mapping: Mapping[str, Any],
    *,
    source: str | Path | None = None,
) -> RaceConfig:
    """Validate a raw mapping (e.g. parsed YAML) and construct a ``RaceConfig``."""
    context = f" ({source})" if source is not None else ""
    if not isinstance(raw_mapping, Mapping):
        raise ValueError(
            f"Race configuration{context} must be a YAML mapping/dictionary, "
            f"got {type(raw_mapping).__name__}."
        )

    unknown_fields = sorted(set(raw_mapping.keys()) - set(ALLOWED_CONFIG_FIELDS))
    if unknown_fields:
        raise ValueError(
            f"Unknown field(s) in race configuration{context}: {unknown_fields}. "
            f"Allowed fields: {list(ALLOWED_CONFIG_FIELDS)}."
        )

    missing_fields = [
        field
        for field in REQUIRED_CONFIG_FIELDS
        if field not in raw_mapping or raw_mapping[field] is None
    ]
    if missing_fields:
        raise ValueError(
            f"Missing required field(s) in race configuration{context}: {missing_fields}."
        )

    return RaceConfig(
        season=raw_mapping["season"],
        event_name=raw_mapping["event_name"],
        session_type=raw_mapping["session_type"],
        session_key=raw_mapping["session_key"],
        meeting_key=raw_mapping.get("meeting_key"),
        raw_data_dir=raw_mapping.get("raw_data_dir"),
        processed_data_dir=raw_mapping.get("processed_data_dir"),
    )


def load_race_config(config_path: Path | str) -> RaceConfig:
    """Load, parse, and validate a race/session YAML configuration file.

    Raises:
        FileNotFoundError: If ``config_path`` does not exist.
        ValueError: If the path is not a file, YAML is malformed, or validation fails.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Race configuration file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Race configuration path is not a file: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Could not read race configuration file ({path}): {exc}") from exc

    try:
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Malformed YAML in race configuration file ({path}): {exc}") from exc

    if parsed is None:
        raise ValueError(f"Race configuration file is empty: {path}")

    return parse_race_config(parsed, source=path)
