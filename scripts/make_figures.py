"""Render one or more figure IDs, or a collection: main, supplement, climate, all."""

import argparse
import subprocess
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from renewable_figures.catalog import Catalog, ROOT
from renewable_figures.registry import FIGURES
from renewable_figures.style import plt, style

SUPPLEMENT_WITH_ORIGINAL_IDS = {
    "f04_05_operating_conditions", "f06_intermittency",
}
GROUPS = {
    "main": [k for k in FIGURES if k.startswith("f") and k not in SUPPLEMENT_WITH_ORIGINAL_IDS],
    "supplement": [k for k in FIGURES if k.startswith("s") or k in SUPPLEMENT_WITH_ORIGINAL_IDS],
    "climate": [k for k in FIGURES if k.startswith("c")],
    "all": list(FIGURES),
}


def select(names):
    result = []
    for name in names:
        if name in GROUPS:
            result.extend(GROUPS[name])
        elif name in FIGURES:
            result.append(name)
        else:
            raise ValueError(f"Unknown figure {name!r}. Use --list for IDs.")
    return list(dict.fromkeys(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", default=["all"])
    parser.add_argument("--list", action="store_true", help="list figure IDs")
    parser.add_argument("--config", type=Path, default=ROOT / "config/datasets.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    if args.list:
        print("\n".join(FIGURES))
        return
    try:
        ids = select(args.figures)
    except ValueError as e:
        parser.error(str(e))
    args.out.mkdir(parents=True, exist_ok=True)
    if len(ids) > 1:
        # Release the native HDF5 and raster-rendering memory after each figure.
        for key in ids:
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    key,
                    "--config",
                    str(args.config),
                    "--out",
                    str(args.out),
                ],
                check=True,
            )
        return
    key = ids[0]
    print(key, flush=True)
    style()
    fig = FIGURES[key](Catalog(args.config))
    try:
        with TemporaryDirectory(dir=args.out, prefix=".render-") as tmp:
            for suffix in ("pdf", "png"):
                fig.savefig(
                    Path(tmp) / f"{key}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=0.04
                )
            for file in Path(tmp).iterdir():
                file.replace(args.out / file.name)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()
