"""Assemble the figure PDFs in the same order as the catalogue, with bookmarks."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from renewable_figures.registry import FIGURES


def main():
    figures = ROOT / "figures"
    inputs = [figures / (name + ".pdf") for name in FIGURES]
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise SystemExit("Render missing figures first: " + ", ".join(missing))
    with TemporaryDirectory(dir=figures) as dirname:
        tmp = Path(dirname)
        marks = tmp / "bookmarks.ps"
        marks.write_text(
            "\n".join(
                f"[ /Title ({p.stem.replace('_',' ')}) /Page {i} /OUT pdfmark"
                for i, p in enumerate(inputs, 1)
            )
            + "\n"
        )
        output = tmp / "figure_atlas.pdf"
        subprocess.run(
            [
                "gs",
                "-q",
                "-dBATCH",
                "-dNOPAUSE",
                "-dAutoRotatePages=/None",
                "-sDEVICE=pdfwrite",
                "-dCompatibilityLevel=1.6",
                f"-sOutputFile={output}",
                *map(str, inputs),
                str(marks),
            ],
            check=True,
        )
        output.replace(figures / output.name)


if __name__ == "__main__":
    main()
