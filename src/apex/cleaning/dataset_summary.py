"""Reusable, deterministic summary inspection for race lap datasets."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd

from apex.cleaning.lap_cleaner import KEY_COLUMNS

REQUIRED_SUMMARY_COLUMNS: tuple[str, ...] = KEY_COLUMNS

OPTIONAL_SUMMARY_COLUMNS: tuple[str, ...] = (
    "lap_duration",
    "duration_sector_1",
    "duration_sector_2",
    "duration_sector_3",
    "is_pit_out_lap",
    "has_pit_stop",
    "pit_duration",
    "stint_number",
    "compound",
    "tyre_age_at_start",
    "tyre_age_on_lap",
)


@dataclass(frozen=True)
class RaceDatasetSummary:
    """Immutable, structured inspection summary for a single- or multi-session dataset."""

    row_count: int
    column_count: int
    unique_driver_count: int
    unique_session_keys: tuple[int | str, ...]
    missing_values: Mapping[str, int]
    missing_optional_columns: tuple[str, ...]
    duplicate_lap_key_count: int
    pit_stop_lap_count: int | None
    compound_distribution: Mapping[str, int] | None
    min_tyre_age: float | None
    max_tyre_age: float | None
    mean_tyre_age: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.missing_values, MappingProxyType):
            object.__setattr__(
                self,
                "missing_values",
                MappingProxyType(dict(self.missing_values)),
            )
        if self.compound_distribution is not None and not isinstance(
            self.compound_distribution, MappingProxyType
        ):
            object.__setattr__(
                self,
                "compound_distribution",
                MappingProxyType(dict(self.compound_distribution)),
            )


def _extract_sorted_session_keys(series: pd.Series) -> tuple[int | str, ...]:
    """Return unique non-null session keys in deterministic sorted order."""
    non_null = series.dropna()
    if non_null.empty:
        return ()

    unique_vals = non_null.unique().tolist()
    if all(
        not isinstance(v, (bool, np.bool_))
        and (
            isinstance(v, (int, np.integer))
            or (
                isinstance(v, (float, np.floating))
                and np.isfinite(v)
                and float(v).is_integer()
            )
        )
        for v in unique_vals
    ):
        return tuple(sorted(int(v) for v in unique_vals))

    return tuple(sorted(str(v) for v in unique_vals))


def _count_pit_stop_laps(df: pd.DataFrame) -> int | None:
    """Count rows where ``has_pit_stop`` is True, or None if the column is absent."""
    if "has_pit_stop" not in df.columns:
        return None
    col = df["has_pit_stop"]
    if col.empty:
        return 0
    return int(col.astype("boolean").fillna(False).sum())


def _compute_compound_distribution(df: pd.DataFrame) -> Mapping[str, int] | None:
    """Return an immutable sorted compound count mapping, or None if absent."""
    if "compound" not in df.columns:
        return None
    non_null = df["compound"].dropna().astype("string").str.strip().str.upper()
    non_empty = non_null.loc[non_null != ""]
    if non_empty.empty:
        return MappingProxyType({})
    counts = non_empty.value_counts().sort_index()
    return MappingProxyType({str(label): int(count) for label, count in counts.items()})


def _compute_tyre_age_stats(
    df: pd.DataFrame,
) -> tuple[float | None, float | None, float | None]:
    """Return ``(min, max, mean)`` for non-null numeric ``tyre_age_on_lap`` values.

    Genuine missing values (``NaN``, ``None``, ``pd.NA``) are ignored.
    Non-null non-numeric values, booleans, and non-finite values raise ``ValueError``.
    """
    if "tyre_age_on_lap" not in df.columns:
        return None, None, None

    non_null = df["tyre_age_on_lap"].dropna()
    if non_null.empty:
        return None, None, None

    if pd.api.types.is_bool_dtype(non_null.dtype):
        raise ValueError(
            "Column 'tyre_age_on_lap' uses boolean dtype; expected numeric tyre ages."
        )

    values: list[float] = []
    invalid_samples: list[object] = []
    for raw_val in non_null:
        if isinstance(raw_val, (bool, np.bool_)):
            raise ValueError(
                "Column 'tyre_age_on_lap' contains boolean value "
                f"{raw_val!r}; expected numeric tyre ages."
            )
        try:
            numeric_val = float(raw_val)
        except (TypeError, ValueError):
            if len(invalid_samples) < 5:
                invalid_samples.append(raw_val)
            continue
        if not np.isfinite(numeric_val):
            raise ValueError(
                "Column 'tyre_age_on_lap' contains non-finite value "
                f"{raw_val!r}; expected finite numeric tyre ages."
            )
        values.append(numeric_val)

    if invalid_samples:
        raise ValueError(
            "Column 'tyre_age_on_lap' contains non-null, non-numeric value(s): "
            f"{invalid_samples}."
        )

    arr = np.asarray(values, dtype=float)
    return float(np.min(arr)), float(np.max(arr)), float(np.mean(arr))


def summarize_race_dataset(df: pd.DataFrame) -> RaceDatasetSummary:
    """Compute a deterministic, read-only inspection summary of a race lap DataFrame.

    Does not modify ``df``, drop rows, or impute missing values.

    Required columns:
        ``session_key``, ``driver_number``, ``lap_number``.

    Optional columns (summarized when present; listed in
    ``missing_optional_columns`` when absent):
        ``lap_duration``, ``duration_sector_1``, ``duration_sector_2``,
        ``duration_sector_3``, ``is_pit_out_lap``, ``has_pit_stop``,
        ``pit_duration``, ``stint_number``, ``compound``, ``tyre_age_at_start``,
        ``tyre_age_on_lap``.

    Args:
        df: Raw or enriched race lap DataFrame.

    Returns:
        An immutable ``RaceDatasetSummary`` with read-only ``MappingProxyType``
        mappings for ``missing_values`` and ``compound_distribution``.

    Raises:
        TypeError: If ``df`` is not a pandas DataFrame.
        ValueError: If required columns are missing or ``tyre_age_on_lap``
            contains non-null non-numeric, boolean, or non-finite values.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    missing_required = [col for col in REQUIRED_SUMMARY_COLUMNS if col not in df.columns]
    if missing_required:
        raise ValueError(
            f"Race DataFrame is missing required column(s): {missing_required}"
        )

    present_optional = tuple(
        col for col in OPTIONAL_SUMMARY_COLUMNS if col in df.columns
    )
    missing_optional = tuple(
        col for col in OPTIONAL_SUMMARY_COLUMNS if col not in df.columns
    )

    missing_values = MappingProxyType(
        {
            col: int(df[col].isna().sum())
            for col in (*REQUIRED_SUMMARY_COLUMNS, *present_optional)
        }
    )

    duplicate_lap_key_count = (
        int(df.duplicated(subset=list(KEY_COLUMNS), keep=False).sum())
        if not df.empty
        else 0
    )

    min_age, max_age, mean_age = _compute_tyre_age_stats(df)

    return RaceDatasetSummary(
        row_count=int(df.shape[0]),
        column_count=int(df.shape[1]),
        unique_driver_count=int(df["driver_number"].dropna().nunique()),
        unique_session_keys=_extract_sorted_session_keys(df["session_key"]),
        missing_values=missing_values,
        missing_optional_columns=missing_optional,
        duplicate_lap_key_count=duplicate_lap_key_count,
        pit_stop_lap_count=_count_pit_stop_laps(df),
        compound_distribution=_compute_compound_distribution(df),
        min_tyre_age=min_age,
        max_tyre_age=max_age,
        mean_tyre_age=mean_age,
    )
