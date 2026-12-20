#!/usr/bin/env python
"""Stage 4.3: Evaluate 1990--2018 NZRA climatologies and 2011/2013 daily series against VCSN (rain_bc).

Computes national 1990--2018 climatological comparisons (10-m wind, daily mean
air temperature, bias-corrected annual rainfall ``rain_bc`` and downward
shortwave irradiance) together with daily paired comparisons at 4 wind farms,
4 high-elevation points and 5 urban locations.

Typical runtime: ~2 minutes interactively (< 6 GB RAM).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print command without executing")
    args = parser.parse_args()

    cmd = [sys.executable, str(REPO_ROOT / "scripts/build_vcsn_rainbc_evaluation.py")]
    print("+", " ".join(cmd), flush=True)
    if not args.dry_run:
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
