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


def extract_widespread_episodes(
    dates: pd.DatetimeIndex,
    affected_count: np.ndarray,
    complete: np.ndarray,
    *,
    min_regions: int = WIDESPREAD_MIN_REGIONS,
) -> pd.DataFrame:
    """Identify uninterrupted runs of complete days with ``affected_count >= min_regions``."""
    active = complete & (affected_count >= min_regions)
    starts = np.flatnonzero(active & ~np.r_[False, active[:-1]])
    ends = np.flatnonzero(active & ~np.r_[active[1:], False])
    rows = []
    for idx, (s, e) in enumerate(zip(starts, ends), start=1):
        seg = affected_count[s : e + 1]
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
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()

    cat = load_catalog(args.config)
    daily = cat.open("daily")
    dates = pd.DatetimeIndex(daily.time.values)

    timeline_parts = []
    episode_parts = []
    for resource in ("wind", "solar", "compound"):
        arr = daily.drought_flag.sel(threshold_family="annual_p25", resource=resource).values
        complete = np.isfinite(arr).all(axis=1)
        counts = np.where(complete, np.nansum(arr == 1, axis=1), 0).astype(int)
        timeline_parts.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "resource": resource,
                    "threshold_family": "annual_p25",
                    "affected_regions": counts,
                    "complete_all_regions": complete,
                }
            )
        )
        eps = extract_widespread_episodes(dates, counts, complete)
        eps.insert(0, "resource", resource)
        episode_parts.append(eps)

    tl_path = cat.path("timeline")
    ep_path = cat.path("widespread_events")
    tl_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(timeline_parts, ignore_index=True).to_parquet(tl_path, index=False)
    ep_df = pd.concat(episode_parts, ignore_index=True)
    ep_df.to_parquet(ep_path, index=False)
    for res, grp in ep_df.groupby("resource"):
        print(f"  {res:9s}: {len(grp):4d} widespread episodes (max duration {grp.duration_days.max()} d)")


if __name__ == "__main__":
    main()
