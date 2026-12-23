#!/usr/bin/env python
"""Stage 2.4: Build the widespread drought episode catalog (>=5 of 12 regions) and extent timeline.

Reads the 12-region daily drought flags from Stage 2.1, counts how many
reporting regions are simultaneously in drought each day, extracts uninterrupted
widespread episodes (>=5 affected regions) and identifies each episode's peak
day (the first day attaining the episode's maximum regional count).

Typical runtime: < 15 seconds interactively (< 2 GB RAM).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common import load_catalog

WIDESPREAD_MIN_REGIONS = 5


EPISODE_COLUMNS = [
    "episode_id",
    "start_date",
    "end_date",
    "duration_days",
    "peak_regions",
    "peak_date",
    "mean_regions",
]


def extract_widespread_episodes(
    dates: pd.DatetimeIndex,
    affected_count: np.ndarray,
    complete: np.ndarray,
    *,
    min_regions: int = WIDESPREAD_MIN_REGIONS,
) -> pd.DataFrame:
    """Identify uninterrupted runs of complete days with ``affected_count >= min_regions``."""
    complete_mask = np.asarray(complete, dtype=bool)
    counts = np.asarray(affected_count, dtype=float)
    active = complete_mask & np.isfinite(counts) & (counts >= min_regions)
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    ends = np.flatnonzero(active & ~np.r_[active[1:], False])
    rows = []
    for idx, (s, e) in enumerate(zip(starts, ends), start=1):
        seg = counts[s : e + 1]
        peak_rel = int(np.argmax(seg))
        rows.append(
            {
                "episode_id": idx,
                "start_date": dates[s],
                "end_date": dates[e],
                "duration_days": int(e - s + 1),
                "peak_regions": int(seg[peak_rel]),
                "peak_date": dates[s + peak_rel],
                "mean_regions": float(np.mean(seg)),
            }
        )
    return pd.DataFrame(rows, columns=EPISODE_COLUMNS)


def build_widespread_tables(
    daily,
    *,
    threshold_family: str = "annual_p25",
    min_regions: int = WIDESPREAD_MIN_REGIONS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the daily national extent timeline and widespread episode catalog."""
    dates = pd.DatetimeIndex(daily.time.values)
    timeline_parts = []
    episode_parts = []
    for resource in ("wind", "solar", "compound"):
        arr = daily.drought_flag.sel(threshold_family=threshold_family, resource=resource).values
        complete = np.isfinite(arr).all(axis=1)
        counts = np.where(complete, np.sum(arr == 1, axis=1), np.nan).astype(float)
        timeline_parts.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "resource": resource,
                    "threshold_family": threshold_family,
                    "affected_regions": counts,
                    "complete_national_day": complete.astype(bool),
                }
            )
        )
        eps = extract_widespread_episodes(dates, counts, complete, min_regions=min_regions)
        eps.insert(0, "resource", resource)
        episode_parts.append(eps)
    timeline_df = pd.concat(timeline_parts, ignore_index=True)
    non_empty_eps = [df for df in episode_parts if not df.empty]
    episodes_df = (
        pd.concat(non_empty_eps, ignore_index=True)
        if non_empty_eps
        else pd.DataFrame(columns=["resource", *EPISODE_COLUMNS])
    )
    return timeline_df, episodes_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cat = load_catalog(args.config)
    daily = cat.open("daily")
    tl_df, ep_df = build_widespread_tables(daily)

    tl_path = cat.path("timeline")
    ep_path = cat.path("widespread_events")
    tl_path.parent.mkdir(parents=True, exist_ok=True)
    tl_df.to_parquet(tl_path, index=False)
    ep_df.to_parquet(ep_path, index=False)
    for res, grp in ep_df.groupby("resource"):
        print(f"  {res:9s}: {len(grp):4d} widespread episodes (max duration {grp.duration_days.max()} d)")


if __name__ == "__main__":
    main()
