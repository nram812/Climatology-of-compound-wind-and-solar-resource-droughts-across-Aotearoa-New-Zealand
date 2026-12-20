#!/usr/bin/env python
"""Stage 4.2: Extract NZRA daily series, climatologies and drought metrics at infrastructure and urban sites.

Extracts 1990--2018 NZRA daily wind, irradiance, temperature and rainfall at:
  - 19 operating onshore wind farms (LINZ-derived turbine medoids)
  - 22 utility-scale/commercial solar farms
  - 31 non-redundant physical hydroelectric schemes (plus complete July--June annual rainfall)
  - 32 New Zealand urban areas with population > 20,000 (Stats NZ / LINZ Gazetteer)

Typical runtime: ~45 seconds interactively (< 6 GB RAM).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    args = parser.parse_args()

    for rel in ("scripts/build_verified_sites.py", "scripts/write_supplemental_locations.py"):
        cmd = [sys.executable, str(REPO_ROOT / rel)]
        print("+", " ".join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
