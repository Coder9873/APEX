"""Diagnostic investigation tools for within-stint OLS tyre-performance results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from apex.models.within_stint import (
    COMPOUND_COLORS,
    STINT_CLUSTER_KEY_COLUMNS,
    filter_valid_stint_observations,
    fit_ols_stint_trend,
    validate_session_key_column,
)

DEFAULT_NEAR_ZERO_SLOPE_THRESHOLD = 0.01
DEFAULT_RACE_SEGMENTS: tuple[tuple[str, int, int], ...] = (
    ("Early (Laps 1-19)", 1, 19),
    ("Mid (Laps 20-38)", 20, 38),
    ("Late (Laps 39-57)", 39, 57),
)

EXTREME_OBSERVATION_COLUMNS: tuple[str, ...] = (
    "session_key",
    "driver_number",
    "stint_number",
    "lap_number",
    "tyre_age_on_lap",
    "lap_duration",
    "compound",
)


@dataclass(frozen=True)
class ExtremeStintReport:
    """Summary metrics and lap observations for the most negative SOFT stint."""

    driver_number: int
    stint_number: int
    compound: str
    lap_count: int
    min_tyre_age: int
    max_tyre_age: int
    min_race_lap: int
    max_race_lap: int
    min_lap_duration: float
    max_lap_duration: float
    mean_lap_duration: float
    median_lap_duration: float
    slope_seconds_per_lap: float
    intercept_seconds: float
    r_squared: float
    observations: pd.DataFrame
    session_key: int


@dataclass(frozen=True)
class SoftSlopeInvestigation:
    """Distribution and ranking summary across all eligible SOFT stints."""

    total_soft_stints: int
    positive_count: int
    negative_count: int
    near_zero_count: int
    strict_positive_count: int
    strict_negative_count: int
    strict_zero_count: int
    near_zero_threshold: float
    slope_stats: dict[str, float]
    sorted_soft_stints: pd.DataFrame
    most_negative_stints: pd.DataFrame


@dataclass(frozen=True)
class RaceProgressInvestigation:
    """Race-progress summary, per-compound trends, and collinearity diagnostics."""

    segment_summary: pd.DataFrame
    compound_progress_trends: pd.DataFrame
    pooled_correlation: float
    pooled_correlation_by_compound: dict[str, float]
    within_stint_correlations: pd.DataFrame
    valid_laps: pd.DataFrame


def _compound_color(compound: str, fallback_idx: int = 0) -> str:
    """Return a consistent color for each compound."""
    key = compound.strip().upper()
    if key in COMPOUND_COLORS:
        return COMPOUND_COLORS[key]
    cmap = plt.get_cmap("tab10")
    return cmap(fallback_idx % 10)


def _validate_columns(df: pd.DataFrame, required: tuple[str, ...], name: str) -> None:
    """Raise a clear ValueError if any required column is missing."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required column(s): {missing}")


def investigate_extreme_soft_stint(
    stint_results: pd.DataFrame,
    laps_df: pd.DataFrame,
    *,
    exclude_pit_laps: bool = True,
) -> ExtremeStintReport:
    """Identify the SOFT stint with the most negative slope and extract its observations."""
    _validate_columns(
        stint_results,
        (
            *STINT_CLUSTER_KEY_COLUMNS,
            "compound",
            "slope_seconds_per_lap",
            "intercept_seconds",
            "r_squared",
        ),
        "stint_results",
    )
    validate_session_key_column(stint_results, require_non_null=True, context="stint_results")
    _validate_columns(
        laps_df,
        (*STINT_CLUSTER_KEY_COLUMNS, "lap_number", "tyre_age_on_lap", "lap_duration", "compound"),
        "laps_df",
    )
    validate_session_key_column(laps_df, require_non_null=True, context="laps_df")

    soft_stints = stint_results.loc[
        stint_results["compound"].astype(str).str.strip().str.upper() == "SOFT"
    ]
    if soft_stints.empty:
        raise ValueError("No eligible SOFT stints found in stint_results.")

    extreme_idx = soft_stints["slope_seconds_per_lap"].idxmin()
    extreme_row = soft_stints.loc[extreme_idx]

    session_key = int(extreme_row["session_key"])
    driver_number = int(extreme_row["driver_number"])
    stint_number = int(extreme_row["stint_number"])
    compound = str(extreme_row["compound"]).strip().upper()

    stint_mask = (
        (laps_df["session_key"] == session_key)
        & (laps_df["driver_number"] == driver_number)
        & (laps_df["stint_number"] == stint_number)
    )
    stint_raw = laps_df.loc[stint_mask]
    valid_df, _, _, _ = filter_valid_stint_observations(
        stint_raw,
        exclude_pit_laps=exclude_pit_laps,
    )
    if valid_df.empty:
        raise ValueError(
            f"No valid observations found for extreme SOFT stint "
            f"(session={session_key}, driver={driver_number}, stint={stint_number})."
        )

    obs = (
        valid_df[list(EXTREME_OBSERVATION_COLUMNS)]
        .sort_values(by="lap_number")
        .reset_index(drop=True)
    )
    obs["session_key"] = obs["session_key"].astype("int64")
    obs["driver_number"] = obs["driver_number"].astype("int64")
    obs["stint_number"] = obs["stint_number"].astype("int64")
    obs["lap_number"] = obs["lap_number"].astype("int64")
    obs["tyre_age_on_lap"] = obs["tyre_age_on_lap"].astype("int64")
    obs["lap_duration"] = obs["lap_duration"].astype("float64")

    return ExtremeStintReport(
        session_key=session_key,
        driver_number=driver_number,
        stint_number=stint_number,
        compound=compound,
        lap_count=len(obs),
        min_tyre_age=int(obs["tyre_age_on_lap"].min()),
        max_tyre_age=int(obs["tyre_age_on_lap"].max()),
        min_race_lap=int(obs["lap_number"].min()),
        max_race_lap=int(obs["lap_number"].max()),
        min_lap_duration=float(obs["lap_duration"].min()),
        max_lap_duration=float(obs["lap_duration"].max()),
        mean_lap_duration=float(obs["lap_duration"].mean()),
        median_lap_duration=float(obs["lap_duration"].median()),
        slope_seconds_per_lap=float(extreme_row["slope_seconds_per_lap"]),
        intercept_seconds=float(extreme_row["intercept_seconds"]),
        r_squared=float(extreme_row["r_squared"]),
        observations=obs,
    )


def investigate_soft_stint_slopes(
    stint_results: pd.DataFrame,
    laps_df: pd.DataFrame | None = None,
    *,
    near_zero_threshold: float = DEFAULT_NEAR_ZERO_SLOPE_THRESHOLD,
    top_n: int = 5,
) -> SoftSlopeInvestigation:
    """Analyse slope distribution across all eligible SOFT stints."""
    if near_zero_threshold < 0:
        raise ValueError("near_zero_threshold must be non-negative.")
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    _validate_columns(
        stint_results,
        (
            *STINT_CLUSTER_KEY_COLUMNS,
            "compound",
            "lap_count",
            "min_tyre_age",
            "max_tyre_age",
            "slope_seconds_per_lap",
            "r_squared",
        ),
        "stint_results",
    )
    validate_session_key_column(stint_results, require_non_null=True, context="stint_results")

    soft_stints = stint_results.loc[
        stint_results["compound"].astype(str).str.strip().str.upper() == "SOFT"
    ].copy()
    if soft_stints.empty:
        raise ValueError("No eligible SOFT stints found in stint_results.")

    if laps_df is not None and not laps_df.empty:
        _validate_columns(
            laps_df,
            (*STINT_CLUSTER_KEY_COLUMNS, "lap_number"),
            "laps_df",
        )
        validate_session_key_column(laps_df, require_non_null=True, context="laps_df")
        valid_laps, _, _, _ = filter_valid_stint_observations(laps_df, exclude_pit_laps=True)
        lap_bounds = (
            valid_laps.groupby(list(STINT_CLUSTER_KEY_COLUMNS), as_index=False)
            .agg(
                min_race_lap=("lap_number", "min"),
                max_race_lap=("lap_number", "max"),
            )
        )
        soft_stints = soft_stints.merge(
            lap_bounds,
            on=list(STINT_CLUSTER_KEY_COLUMNS),
            how="left",
        )

    sorted_soft = soft_stints.sort_values(
        by=["slope_seconds_per_lap", *STINT_CLUSTER_KEY_COLUMNS],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)

    slopes = sorted_soft["slope_seconds_per_lap"]
    near_zero_mask = slopes.abs() <= near_zero_threshold
    positive_mask = slopes > near_zero_threshold
    negative_mask = slopes < -near_zero_threshold

    slope_stats = {
        "count": float(len(slopes)),
        "mean": float(slopes.mean()),
        "std": float(slopes.std(ddof=1)) if len(slopes) >= 2 else float("nan"),
        "min": float(slopes.min()),
        "q25": float(slopes.quantile(0.25)),
        "median": float(slopes.median()),
        "q75": float(slopes.quantile(0.75)),
        "max": float(slopes.max()),
    }

    return SoftSlopeInvestigation(
        total_soft_stints=len(sorted_soft),
        positive_count=int(positive_mask.sum()),
        negative_count=int(negative_mask.sum()),
        near_zero_count=int(near_zero_mask.sum()),
        strict_positive_count=int((slopes > 0).sum()),
        strict_negative_count=int((slopes < 0).sum()),
        strict_zero_count=int((slopes == 0).sum()),
        near_zero_threshold=near_zero_threshold,
        slope_stats=slope_stats,
        sorted_soft_stints=sorted_soft,
        most_negative_stints=sorted_soft.head(top_n).copy(),
    )


def _assign_race_segment(
    lap_numbers: pd.Series,
    segments: tuple[tuple[str, int, int], ...],
) -> pd.Series:
    """Map race lap numbers onto configured race-progress segment labels."""
    labels = pd.Series("Other", index=lap_numbers.index, dtype="object")
    for label, start_lap, end_lap in segments:
        mask = (lap_numbers >= start_lap) & (lap_numbers <= end_lap)
        labels.loc[mask] = label
    return labels


def investigate_race_progress(
    laps_df: pd.DataFrame,
    *,
    segments: tuple[tuple[str, int, int], ...] = DEFAULT_RACE_SEGMENTS,
    exclude_pit_laps: bool = True,
) -> RaceProgressInvestigation:
    """Examine lap duration vs. race progress and collinearity with tyre age.

    Does not fit a combined regression of both ``lap_number`` and
    ``tyre_age_on_lap`` within stints due to structural collinearity.
    """
    _validate_columns(
        laps_df,
        (*STINT_CLUSTER_KEY_COLUMNS, "lap_number", "tyre_age_on_lap", "lap_duration", "compound"),
        "laps_df",
    )
    validate_session_key_column(laps_df, require_non_null=True, context="laps_df")

    valid_laps, _, _, _ = filter_valid_stint_observations(
        laps_df,
        exclude_pit_laps=exclude_pit_laps,
    )
    if valid_laps.empty:
        raise ValueError("No valid lap observations available for race-progress investigation.")

    working = valid_laps.copy()
    working["compound"] = working["compound"].astype(str).str.strip().str.upper()
    working["race_segment"] = _assign_race_segment(working["lap_number"], segments)

    segment_order = [label for label, _, _ in segments]
    segment_summary = (
        working.groupby(["compound", "race_segment"], as_index=False)
        .agg(
            lap_count=("lap_duration", "count"),
            mean_lap_time=("lap_duration", "mean"),
            median_lap_time=("lap_duration", "median"),
            std_lap_time=("lap_duration", "std"),
            min_lap_time=("lap_duration", "min"),
            max_lap_time=("lap_duration", "max"),
            mean_race_lap=("lap_number", "mean"),
            mean_tyre_age=("tyre_age_on_lap", "mean"),
        )
    )
    segment_summary["_seg_order"] = segment_summary["race_segment"].map(
        {label: idx for idx, label in enumerate(segment_order)}
    ).fillna(len(segment_order))
    segment_summary = (
        segment_summary.sort_values(by=["compound", "_seg_order"])
        .drop(columns=["_seg_order"])
        .reset_index(drop=True)
    )

    trend_rows: list[dict[str, object]] = []
    pooled_corr_by_compound: dict[str, float] = {}
    for comp, group in working.groupby("compound", sort=True):
        x_lap = group["lap_number"].to_numpy(dtype=float)
        y_dur = group["lap_duration"].to_numpy(dtype=float)
        if len(group) >= 2 and group["lap_number"].nunique() >= 2:
            slope, intercept, r_squared = fit_ols_stint_trend(x_lap, y_dur)
        else:
            slope, intercept, r_squared = float("nan"), float("nan"), float("nan")

        if group["lap_number"].nunique() >= 2 and group["tyre_age_on_lap"].nunique() >= 2:
            comp_corr = float(group["lap_number"].corr(group["tyre_age_on_lap"]))
        else:
            comp_corr = float("nan")
        pooled_corr_by_compound[str(comp)] = comp_corr

        trend_rows.append(
            {
                "compound": str(comp),
                "lap_count": len(group),
                "min_race_lap": int(group["lap_number"].min()),
                "max_race_lap": int(group["lap_number"].max()),
                "slope_seconds_per_race_lap": slope,
                "intercept_seconds": intercept,
                "r_squared": r_squared,
                "corr_race_lap_tyre_age": comp_corr,
            }
        )

    compound_progress_trends = pd.DataFrame(trend_rows)

    if working["lap_number"].nunique() >= 2 and working["tyre_age_on_lap"].nunique() >= 2:
        pooled_correlation = float(working["lap_number"].corr(working["tyre_age_on_lap"]))
    else:
        pooled_correlation = float("nan")

    stint_corr_rows: list[dict[str, object]] = []
    for (session_id, driver_num, stint_num), group in working.groupby(
        list(STINT_CLUSTER_KEY_COLUMNS), sort=True
    ):
        if group["lap_number"].nunique() >= 2 and group["tyre_age_on_lap"].nunique() >= 2:
            corr_val = float(group["lap_number"].corr(group["tyre_age_on_lap"]))
        else:
            corr_val = float("nan")
        stint_corr_rows.append(
            {
                "session_key": int(session_id),
                "driver_number": int(driver_num),
                "stint_number": int(stint_num),
                "compound": str(group["compound"].iloc[0]),
                "lap_count": len(group),
                "corr_race_lap_tyre_age": corr_val,
            }
        )

    within_stint_correlations = pd.DataFrame(stint_corr_rows)

    return RaceProgressInvestigation(
        segment_summary=segment_summary,
        compound_progress_trends=compound_progress_trends,
        pooled_correlation=pooled_correlation,
        pooled_correlation_by_compound=pooled_corr_by_compound,
        within_stint_correlations=within_stint_correlations,
        valid_laps=working,
    )


def plot_extreme_soft_stint_trend(
    report: ExtremeStintReport,
    output_path: Path,
) -> None:
    """Plot actual lap times vs. tyre age and fitted OLS trend for the extreme SOFT stint."""
    obs = report.observations.sort_values(by="tyre_age_on_lap")
    x_vals = obs["tyre_age_on_lap"].to_numpy(dtype=float)
    y_vals = obs["lap_duration"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(
        x_vals,
        y_vals,
        color=_compound_color("SOFT"),
        s=55,
        zorder=3,
        label="Observed non-pit laps",
    )
    ax.plot(
        x_vals,
        y_vals,
        color=_compound_color("SOFT"),
        linewidth=1.2,
        alpha=0.5,
        zorder=2,
    )

    for row in obs.itertuples(index=False):
        ax.annotate(
            f"L{row.lap_number}",
            (row.tyre_age_on_lap, row.lap_duration),
            textcoords="offset points",
            xytext=(4, 5),
            fontsize=8,
            alpha=0.85,
        )

    x_line = np.array([x_vals.min(), x_vals.max()], dtype=float)
    y_line = report.slope_seconds_per_lap * x_line + report.intercept_seconds
    ax.plot(
        x_line,
        y_line,
        linestyle="--",
        linewidth=2.0,
        color="#222222",
        label=(
            f"OLS trend: {report.slope_seconds_per_lap:+.4f} s/lap "
            f"(R²={report.r_squared:.3f})"
        ),
        zorder=4,
    )

    ax.set_title(
        f"2024 Bahrain GP — Extreme Negative SOFT Stint: "
        f"Driver {report.driver_number}, Stint {report.stint_number}\n"
        f"(Race Laps {report.min_race_lap}–{report.max_race_lap}; exploratory OLS)"
    )
    ax.set_xlabel("Tyre Age (laps)")
    ax.set_ylabel("Lap Duration (seconds)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_most_negative_soft_stints(
    most_negative_stints: pd.DataFrame,
    laps_df: pd.DataFrame,
    output_path: Path,
    *,
    exclude_pit_laps: bool = True,
) -> None:
    """Plot lap-time progression vs. tyre age for the five most negative SOFT stints."""
    if most_negative_stints.empty:
        raise ValueError("Cannot plot negative SOFT stints: input table is empty.")

    valid_laps, _, _, _ = filter_valid_stint_observations(
        laps_df,
        exclude_pit_laps=exclude_pit_laps,
    )

    fig, ax = plt.subplots(figsize=(11, 6.5))
    cmap = plt.get_cmap("tab10")

    for idx, stint_row in enumerate(most_negative_stints.itertuples(index=False)):
        session_id = int(stint_row.session_key)
        driver_id = int(stint_row.driver_number)
        stint_id = int(stint_row.stint_number)
        stint_obs = valid_laps.loc[
            (valid_laps["session_key"] == session_id)
            & (valid_laps["driver_number"] == driver_id)
            & (valid_laps["stint_number"] == stint_id)
        ].sort_values(by="tyre_age_on_lap")

        if stint_obs.empty:
            continue

        color = cmap(idx % 10)
        label = (
            f"Driver {driver_id} Stint {stint_id} "
            f"(slope={stint_row.slope_seconds_per_lap:+.3f} s/lap, "
            f"R²={stint_row.r_squared:.2f}, n={int(stint_row.lap_count)})"
        )
        ax.plot(
            stint_obs["tyre_age_on_lap"],
            stint_obs["lap_duration"],
            marker="o",
            markersize=4.5,
            linewidth=1.8,
            color=color,
            label=label,
        )

    ax.set_title(
        "2024 Bahrain GP — Five Most Negative Eligible SOFT Stints\n"
        "(Lap duration vs. tyre age on valid non-pit laps)"
    )
    ax.set_xlabel("Tyre Age (laps)")
    ax.set_ylabel("Lap Duration (seconds)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize="small")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_lap_time_by_race_progress(
    race_progress: RaceProgressInvestigation,
    output_path: Path,
) -> None:
    """Plot lap duration against race lap number by compound with per-compound trends."""
    valid = race_progress.valid_laps
    trends = race_progress.compound_progress_trends

    fig, ax = plt.subplots(figsize=(11, 6.5))
    compounds = sorted(valid["compound"].unique().tolist())

    for idx, comp in enumerate(compounds):
        sub = valid.loc[valid["compound"] == comp]
        color = _compound_color(comp, idx)

        ax.scatter(
            sub["lap_number"],
            sub["lap_duration"],
            s=18,
            alpha=0.35,
            color=color,
            label=f"{comp} laps (n={len(sub)})",
        )

        # Overlay per-lap compound mean for clear visual progression across race distance.
        per_lap_mean = (
            sub.groupby("lap_number", as_index=False)["lap_duration"]
            .mean()
            .sort_values(by="lap_number")
        )
        ax.plot(
            per_lap_mean["lap_number"],
            per_lap_mean["lap_duration"],
            linewidth=2.0,
            color=color,
            alpha=0.95,
            label=f"{comp} lap mean",
        )

        trend_row = trends.loc[trends["compound"] == comp]
        if not trend_row.empty and pd.notna(trend_row.iloc[0]["slope_seconds_per_race_lap"]):
            slope = float(trend_row.iloc[0]["slope_seconds_per_race_lap"])
            intercept = float(trend_row.iloc[0]["intercept_seconds"])
            x_line = np.array([sub["lap_number"].min(), sub["lap_number"].max()], dtype=float)
            y_line = slope * x_line + intercept
            ax.plot(
                x_line,
                y_line,
                linestyle="--",
                linewidth=1.8,
                color=color,
                label=f"{comp} linear trend ({slope:+.4f} s/race lap)",
            )

    ax.set_title(
        "2024 Bahrain GP — Lap Duration vs. Race Lap Number by Compound\n"
        "(Race lap number is a proxy for race progress/time-varying effects, not direct fuel load)"
    )
    ax.set_xlabel("Race Lap Number (laps)")
    ax.set_ylabel("Lap Duration (seconds)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", fontsize="small", ncol=2)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
