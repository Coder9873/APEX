"""Within-stint exploratory OLS analysis of tyre age versus lap duration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_MIN_OBSERVATIONS = 5
DEFAULT_MIN_DISTINCT_AGES = 3

STINT_CLUSTER_KEY_COLUMNS: tuple[str, ...] = (
    "session_key",
    "driver_number",
    "stint_number",
)

REQUIRED_WITHIN_STINT_COLUMNS: tuple[str, ...] = (
    "session_key",
    "driver_number",
    "stint_number",
    "compound",
    "tyre_age_on_lap",
    "lap_duration",
)

RESULT_COLUMNS: tuple[str, ...] = (
    "session_key",
    "driver_number",
    "stint_number",
    "compound",
    "lap_count",
    "min_tyre_age",
    "max_tyre_age",
    "slope_seconds_per_lap",
    "intercept_seconds",
    "r_squared",
)

EXCLUSION_COLUMNS: tuple[str, ...] = (
    "session_key",
    "driver_number",
    "stint_number",
    "compound",
    "total_lap_count",
    "valid_lap_count",
    "distinct_tyre_ages",
    "excluded_pit_in",
    "excluded_pit_out",
    "excluded_invalid_values",
    "exclusion_reason",
)

COMPOUND_COLORS: dict[str, str] = {
    "SOFT": "#d62728",
    "MEDIUM": "#ffbf00",
    "HARD": "#1f77b4",
    "INTERMEDIATE": "#2ca02c",
    "WET": "#17becf",
}


@dataclass(frozen=True)
class WithinStintAnalysisResult:
    """Container for within-stint OLS estimates, excluded stints, and valid laps."""

    stint_results: pd.DataFrame
    excluded_stints: pd.DataFrame
    valid_observations: pd.DataFrame


def _compound_color(compound: str, fallback_idx: int = 0) -> str:
    """Return a consistent color for a tyre compound."""
    key = compound.strip().upper()
    if key in COMPOUND_COLORS:
        return COMPOUND_COLORS[key]
    cmap = plt.get_cmap("tab10")
    return cmap(fallback_idx % 10)


def validate_session_key_column(
    df: pd.DataFrame,
    *,
    require_non_null: bool = True,
    context: str = "Input DataFrame",
) -> None:
    """Validate that ``session_key`` exists and contains valid positive integers.

    Shared validator for session-aware ``(session_key, driver_number, stint_number)``
    grouping and cluster construction across ``apex.models``. Rejects missing
    column, booleans, non-numeric/non-finite values, fractional values,
    non-positive identifiers (``<= 0``), and (when ``require_non_null=True``)
    null/missing values.
    """
    if "session_key" not in df.columns:
        raise ValueError(
            f"{context} is missing required column 'session_key' for "
            "session-aware driver-stint identification."
        )
    if df.empty:
        return

    series = df["session_key"]
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(
            f"{context} column 'session_key' must contain positive integers, not booleans."
        )

    if require_non_null and series.isna().any():
        missing_count = int(series.isna().sum())
        raise ValueError(
            f"{context} column 'session_key' contains {missing_count} missing/null value(s)."
        )

    non_null = series.dropna()
    if non_null.empty:
        return

    if non_null.dtype == object and non_null.map(lambda v: isinstance(v, bool)).any():
        raise ValueError(
            f"{context} column 'session_key' must contain positive integers, not booleans."
        )

    numeric = pd.to_numeric(non_null, errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    if not np.all(np.isfinite(numeric)):
        raise ValueError(
            f"{context} column 'session_key' contains non-numeric or non-finite values."
        )
    if not np.all(numeric == np.floor(numeric)):
        raise ValueError(
            f"{context} column 'session_key' must contain integer values (no fractional part)."
        )
    if np.any(numeric <= 0):
        raise ValueError(
            f"{context} column 'session_key' values must be positive integers (>= 1)."
        )


def validate_within_stint_inputs(
    df: pd.DataFrame,
    *,
    min_observations: int,
    min_distinct_ages: int,
) -> None:
    """Validate input DataFrame schema and eligibility threshold parameters."""
    if min_observations < 2:
        raise ValueError(
            f"min_observations must be at least 2 for linear regression; got {min_observations}."
        )
    if min_distinct_ages < 2:
        raise ValueError(
            f"min_distinct_ages must be at least 2 for linear regression; got {min_distinct_ages}."
        )

    missing_cols = [col for col in REQUIRED_WITHIN_STINT_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Input DataFrame is missing required column(s): {missing_cols}"
        )
    validate_session_key_column(df, require_non_null=True, context="Input DataFrame")


def filter_valid_stint_observations(
    stint_df: pd.DataFrame,
    *,
    exclude_pit_laps: bool = True,
) -> tuple[pd.DataFrame, int, int, int]:
    """Filter valid, finite, positive observations for a single stint without mutating input.

    Pit-in and pit-out laps are excluded sequentially when ``has_pit_stop`` or
    ``is_pit_out_lap`` columns are present and ``exclude_pit_laps`` is True.
    Valid but unusual on-track lap times are preserved (no IQR filtering).

    Returns:
        Tuple of ``(valid_df, excluded_pit_in, excluded_pit_out, excluded_invalid)``.
    """
    remaining = stint_df

    excluded_pit_in = 0
    if exclude_pit_laps and "has_pit_stop" in remaining.columns:
        pit_in_mask = remaining["has_pit_stop"].fillna(False).astype(bool).to_numpy(dtype=bool)
        excluded_pit_in = int(pit_in_mask.sum())
        remaining = remaining.iloc[~pit_in_mask]

    excluded_pit_out = 0
    if exclude_pit_laps and "is_pit_out_lap" in remaining.columns:
        pit_out_mask = remaining["is_pit_out_lap"].fillna(False).astype(bool).to_numpy(dtype=bool)
        excluded_pit_out = int(pit_out_mask.sum())
        remaining = remaining.iloc[~pit_out_mask]

    # Convert to NumPy float64 with explicit NaN sentinel so nullable pandas
    # dtypes (e.g. Int64 containing pd.NA) never produce nullable boolean masks.
    numeric_age = pd.to_numeric(remaining["tyre_age_on_lap"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )
    numeric_duration = pd.to_numeric(remaining["lap_duration"], errors="coerce").to_numpy(
        dtype=float,
        na_value=np.nan,
    )

    valid_mask = (
        np.isfinite(numeric_age)
        & (numeric_age >= 0)
        & np.isfinite(numeric_duration)
        & (numeric_duration > 0)
    )
    excluded_invalid = int((~valid_mask).sum())

    valid_df = remaining.iloc[valid_mask].copy()
    valid_df["tyre_age_on_lap"] = numeric_age[valid_mask]
    valid_df["lap_duration"] = numeric_duration[valid_mask]

    return valid_df, excluded_pit_in, excluded_pit_out, excluded_invalid


def fit_ols_stint_trend(
    tyre_ages: np.ndarray,
    lap_durations: np.ndarray,
) -> tuple[float, float, float]:
    """Fit ordinary least-squares linear regression of lap duration on tyre age.

    Returns:
        Tuple of ``(slope_seconds_per_lap, intercept_seconds, r_squared)``.
    """
    slope, intercept = np.polyfit(tyre_ages, lap_durations, deg=1)
    y_pred = slope * tyre_ages + intercept
    ss_res = float(np.sum((lap_durations - y_pred) ** 2))
    ss_tot = float(np.sum((lap_durations - np.mean(lap_durations)) ** 2))
    r_squared = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0.0 else float("nan")
    return float(slope), float(intercept), r_squared


def _resolve_stint_compound(stint_df: pd.DataFrame) -> str | None:
    """Extract and validate a single non-empty compound label for a stint."""
    raw_compounds = stint_df["compound"].dropna().astype(str).str.strip()
    non_empty = [val for val in raw_compounds.unique().tolist() if val != ""]
    if not non_empty:
        return None
    if len(non_empty) > 1:
        raise ValueError(
            f"Stint contains multiple compound labels: {sorted(non_empty)}"
        )
    return non_empty[0].upper()


def _build_exclusion_reason(
    *,
    compound: str | None,
    valid_count: int,
    distinct_ages: int,
    min_observations: int,
    min_distinct_ages: int,
) -> str | None:
    """Return a clear exclusion reason if a stint fails eligibility rules, else None."""
    reasons: list[str] = []
    if compound is None:
        reasons.append("Missing compound label")
    if valid_count < min_observations:
        reasons.append(f"Insufficient valid observations ({valid_count} < {min_observations})")
    if distinct_ages < min_distinct_ages:
        reasons.append(f"Insufficient distinct tyre ages ({distinct_ages} < {min_distinct_ages})")
    return "; ".join(reasons) if reasons else None


def analyze_within_stint_performance(
    df: pd.DataFrame,
    *,
    min_observations: int = DEFAULT_MIN_OBSERVATIONS,
    min_distinct_ages: int = DEFAULT_MIN_DISTINCT_AGES,
    exclude_pit_laps: bool = True,
) -> WithinStintAnalysisResult:
    """Estimate exploratory within-stint OLS lap-time trends by session, driver, and stint.

    Observations are grouped by ``(session_key, driver_number, stint_number)``.
    Ineligible stints are recorded with explicit reasons in ``excluded_stints``
    rather than being silently discarded. Neither ``df`` nor any input column is
    mutated.

    Args:
        df: Stint-enriched lap DataFrame.
        min_observations: Minimum number of valid observations required per stint.
        min_distinct_ages: Minimum number of distinct ``tyre_age_on_lap`` values
            required per stint.
        exclude_pit_laps: Whether to exclude pit-in (``has_pit_stop``) and
            pit-out (``is_pit_out_lap``) laps when those columns are present.

    Returns:
        ``WithinStintAnalysisResult`` containing ``stint_results``,
        ``excluded_stints``, and ``valid_observations`` for eligible stints.
    """
    validate_within_stint_inputs(
        df,
        min_observations=min_observations,
        min_distinct_ages=min_distinct_ages,
    )

    if df.empty:
        return WithinStintAnalysisResult(
            stint_results=pd.DataFrame(columns=list(RESULT_COLUMNS)),
            excluded_stints=pd.DataFrame(columns=list(EXCLUSION_COLUMNS)),
            valid_observations=df.iloc[0:0].copy(),
        )

    valid_group_mask = df["driver_number"].notna() & df["stint_number"].notna()
    grouped_source = df.loc[valid_group_mask]

    result_rows: list[dict[str, object]] = []
    exclusion_rows: list[dict[str, object]] = []
    eligible_frames: list[pd.DataFrame] = []

    for (session_id_raw, driver_num, stint_num), group in grouped_source.groupby(
        list(STINT_CLUSTER_KEY_COLUMNS), sort=True
    ):
        session_id = int(session_id_raw)
        driver_id = int(driver_num)
        stint_id = int(stint_num)
        compound = _resolve_stint_compound(group)

        valid_df, excl_pit_in, excl_pit_out, excl_invalid = filter_valid_stint_observations(
            group,
            exclude_pit_laps=exclude_pit_laps,
        )
        valid_count = len(valid_df)
        distinct_ages = int(valid_df["tyre_age_on_lap"].nunique()) if valid_count > 0 else 0

        exclusion_reason = _build_exclusion_reason(
            compound=compound,
            valid_count=valid_count,
            distinct_ages=distinct_ages,
            min_observations=min_observations,
            min_distinct_ages=min_distinct_ages,
        )

        if exclusion_reason is not None:
            exclusion_rows.append(
                {
                    "session_key": session_id,
                    "driver_number": driver_id,
                    "stint_number": stint_id,
                    "compound": compound if compound is not None else "UNKNOWN",
                    "total_lap_count": len(group),
                    "valid_lap_count": valid_count,
                    "distinct_tyre_ages": distinct_ages,
                    "excluded_pit_in": excl_pit_in,
                    "excluded_pit_out": excl_pit_out,
                    "excluded_invalid_values": excl_invalid,
                    "exclusion_reason": exclusion_reason,
                }
            )
            continue

        assert compound is not None
        x_vals = valid_df["tyre_age_on_lap"].to_numpy(dtype=float)
        y_vals = valid_df["lap_duration"].to_numpy(dtype=float)
        slope, intercept, r_squared = fit_ols_stint_trend(x_vals, y_vals)

        min_age_raw = float(valid_df["tyre_age_on_lap"].min())
        max_age_raw = float(valid_df["tyre_age_on_lap"].max())
        min_age = int(min_age_raw) if min_age_raw.is_integer() else min_age_raw
        max_age = int(max_age_raw) if max_age_raw.is_integer() else max_age_raw

        result_rows.append(
            {
                "session_key": session_id,
                "driver_number": driver_id,
                "stint_number": stint_id,
                "compound": compound,
                "lap_count": valid_count,
                "min_tyre_age": min_age,
                "max_tyre_age": max_age,
                "slope_seconds_per_lap": slope,
                "intercept_seconds": intercept,
                "r_squared": r_squared,
            }
        )
        eligible_frames.append(valid_df)

    stint_results = (
        pd.DataFrame(result_rows, columns=list(RESULT_COLUMNS))
        .sort_values(by=list(STINT_CLUSTER_KEY_COLUMNS))
        .reset_index(drop=True)
        if result_rows
        else pd.DataFrame(columns=list(RESULT_COLUMNS))
    )

    excluded_stints = (
        pd.DataFrame(exclusion_rows, columns=list(EXCLUSION_COLUMNS))
        .sort_values(by=list(STINT_CLUSTER_KEY_COLUMNS))
        .reset_index(drop=True)
        if exclusion_rows
        else pd.DataFrame(columns=list(EXCLUSION_COLUMNS))
    )

    valid_observations = (
        pd.concat(eligible_frames, ignore_index=False)
        if eligible_frames
        else df.iloc[0:0].copy()
    )

    return WithinStintAnalysisResult(
        stint_results=stint_results,
        excluded_stints=excluded_stints,
        valid_observations=valid_observations,
    )


def select_representative_stints(
    stint_results: pd.DataFrame,
    *,
    n_per_compound: int = 2,
) -> pd.DataFrame:
    """Select eligible stints closest to each compound's median slope deterministically.

    Ties in distance from the median slope are broken by larger ``lap_count``,
    then ascending ``driver_number`` and ``stint_number`` to prevent cherry-picking.
    """
    if stint_results.empty or n_per_compound <= 0:
        return stint_results.iloc[0:0].copy()

    selected: list[pd.DataFrame] = []
    for _, group in stint_results.groupby("compound", sort=True):
        median_slope = float(group["slope_seconds_per_lap"].median())
        ranked = group.copy()
        ranked["_median_dist"] = (ranked["slope_seconds_per_lap"] - median_slope).abs()
        sort_cols = ["_median_dist", "lap_count", *STINT_CLUSTER_KEY_COLUMNS] if "session_key" in ranked.columns else ["_median_dist", "lap_count", "driver_number", "stint_number"]
        sort_asc = [True, False] + [True] * (len(sort_cols) - 2)
        ranked = ranked.sort_values(
            by=sort_cols,
            ascending=sort_asc,
        )
        selected.append(ranked.head(n_per_compound).drop(columns=["_median_dist"]))

    return pd.concat(selected, ignore_index=True)


def plot_within_stint_slopes_by_compound(
    stint_results: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save a boxplot comparing within-stint OLS slope distributions across compounds."""
    if stint_results.empty:
        raise ValueError("Cannot plot within-stint slope distribution: no eligible stints.")

    compounds = sorted(stint_results["compound"].dropna().unique().tolist())
    grouped_slopes = [
        stint_results.loc[
            stint_results["compound"] == comp, "slope_seconds_per_lap"
        ].to_numpy(dtype=float)
        for comp in compounds
    ]

    fig, ax = plt.subplots(figsize=(8, 6))
    box = ax.boxplot(grouped_slopes, tick_labels=compounds, patch_artist=True)
    for idx, (patch, comp) in enumerate(zip(box["boxes"], compounds)):
        color = _compound_color(comp, idx)
        patch.set_facecolor(color)
        patch.set_alpha(0.55)

        # Overlay individual stint slope estimates for transparency of sample spread.
        y_pts = grouped_slopes[idx]
        x_pts = np.full(len(y_pts), idx + 1, dtype=float)
        ax.scatter(x_pts, y_pts, color=color, edgecolors="black", s=30, alpha=0.85, zorder=4)

    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_title(
        "2024 Bahrain GP — Distribution of Within-Stint OLS Slopes by Compound\n"
        "(Exploratory within-stint associations; not causal tyre degradation)"
    )
    ax.set_xlabel("Tyre Compound")
    ax.set_ylabel("Estimated Slope (seconds / tyre-age lap)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_representative_stint_trends(
    stint_results: pd.DataFrame,
    valid_observations: pd.DataFrame,
    output_path: Path,
    *,
    n_per_compound: int = 2,
) -> pd.DataFrame:
    """Plot representative median-slope stints per compound with fitted OLS trend lines."""
    representatives = select_representative_stints(
        stint_results,
        n_per_compound=n_per_compound,
    )
    if representatives.empty:
        raise ValueError("Cannot plot representative stint trends: no eligible stints.")

    compounds = sorted(representatives["compound"].unique().tolist())
    fig, axes = plt.subplots(
        1,
        len(compounds),
        figsize=(7 * len(compounds), 6),
        squeeze=False,
    )

    line_styles = ("-", "--", "-.", ":")
    markers = ("o", "s", "^", "D")

    for col_idx, comp in enumerate(compounds):
        ax = axes[0, col_idx]
        comp_reps = representatives.loc[representatives["compound"] == comp]
        base_color = _compound_color(comp, col_idx)

        for rep_idx, row in enumerate(comp_reps.itertuples(index=False)):
            obs_mask = (
                (valid_observations["driver_number"] == row.driver_number)
                & (valid_observations["stint_number"] == row.stint_number)
            )
            if "session_key" in valid_observations.columns and hasattr(row, "session_key"):
                obs_mask = obs_mask & (valid_observations["session_key"] == row.session_key)
            stint_obs = valid_observations.loc[obs_mask].sort_values(by="tyre_age_on_lap")

            x_obs = stint_obs["tyre_age_on_lap"].to_numpy(dtype=float)
            y_obs = stint_obs["lap_duration"].to_numpy(dtype=float)
            marker = markers[rep_idx % len(markers)]
            linestyle = line_styles[rep_idx % len(line_styles)]
            alpha = 0.9 if rep_idx == 0 else 0.65

            ax.scatter(
                x_obs,
                y_obs,
                marker=marker,
                s=36,
                color=base_color if rep_idx == 0 else "#333333",
                alpha=alpha,
                label=(
                    f"Driver {row.driver_number} Stint {row.stint_number} "
                    f"(slope={row.slope_seconds_per_lap:+.3f} s/lap, R²={row.r_squared:.2f})"
                ),
            )

            x_line = np.array([x_obs.min(), x_obs.max()], dtype=float)
            y_line = row.slope_seconds_per_lap * x_line + row.intercept_seconds
            ax.plot(
                x_line,
                y_line,
                linestyle=linestyle,
                linewidth=2.0,
                color=base_color if rep_idx == 0 else "#333333",
                alpha=alpha,
            )

        ax.set_title(f"{comp} — Representative Median-Slope Stints")
        ax.set_xlabel("Tyre Age (laps)")
        ax.set_ylabel("Lap Time (seconds)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", fontsize="small")

    fig.suptitle(
        "2024 Bahrain GP — Representative Within-Stint Lap-Time Trends (Exploratory OLS)",
        fontsize=12,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return representatives
