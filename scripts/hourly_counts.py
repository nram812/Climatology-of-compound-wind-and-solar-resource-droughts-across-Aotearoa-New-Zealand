"""Expensive preparation only. Normal figure runs use the bundled counts."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from renewable_figures.catalog import Catalog, ROOT
from renewable_figures.hourly import month_counts, merge_counts

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--index", type=int, choices=range(348), metavar="0..347")
    mode.add_argument("--regional-cycle", action="store_true",
                      help="prepare the regional monthly and seasonal climatologies from existing shards")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--config", type=Path, default=ROOT / "config/datasets.yaml")
    args = parser.parse_args()
    cat = Catalog(args.config)
    local = cat.path("hourly_counts").parent
    shards = local / "monthly_counts_gt080"
    shards.mkdir(parents=True, exist_ok=True)
    if args.regional_cycle:
        from renewable_figures.regional_seasons import write_regional_cycle

        write_regional_cycle(cat, shards)
    elif args.index is None:
        merge_counts(shards, cat.path("hourly_counts"))
    else:
        year, month = 1990 + args.index // 12, args.index % 12 + 1
        output = shards / f"{year}{month:02d}.nc"
        if not output.exists():
            legacy = local / "monthly_counts" / output.name
            ds = month_counts(cat, year, month, args.workers, legacy if legacy.exists() else None)
            tmp = output.with_suffix(".partial.nc")
            ds.to_netcdf(tmp)
            tmp.replace(output)
