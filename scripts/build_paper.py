"""Typeset the historical manuscript from Markdown into PDF and editable Word."""

import argparse
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"


def pandoc(source, args, program):
    return subprocess.run(
        [program, "--from=markdown", *args],
        input=source,
        text=True,
        stdout=subprocess.PIPE,
        cwd=PAPER,
        check=True,
    ).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pandoc", default="pandoc", help="Pandoc executable")
    args = parser.parse_args()
    source = (PAPER / "climate_signal.md").read_text()
    word_break = '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```'
    with TemporaryDirectory(dir=PAPER) as directory:
        tmp = Path(directory)
        docx = tmp / "climate_signal.docx"
        pandoc(source.replace("<!-- page -->", word_break), ["-o", str(docx)], args.pandoc)
        ms_source = source.replace("<!-- page -->", "```{=ms}\n.bp\n```")
        for before, after in {
            "m⁻¹": "m^-1^",
            "s⁻¹": "s^-1^",
            "m⁻²": "m^-2^",
            "G₉₉": "G~99~",
        }.items():
            ms_source = ms_source.replace(before, after)
        ms = pandoc(
            ms_source,
            ["-s", "-t", "ms", "-V", "pointsize=11p", "-V", "lineheight=13.4p"],
            args.pandoc,
        )
        for name, val in {"LL": "6.5i", "PO": "1i", "HM": ".75i", "FM": ".7i"}.items():
            ms = re.sub(rf"(?m)^\.nr {name} [\d.]+i$", f".nr {name} {val}", ms)
        lines = []
        for line in ms.splitlines():
            if '.IMAGE "' in line or line.startswith("[IMAGE:"):
                match = re.search(r'"([^"]+\.png)" "([\d.]+)p"', line)
                if match is None:
                    raise ValueError(f"Unexpected Pandoc figure instruction {line}")
                path = (PAPER / match[1]).with_suffix(".pdf")
                eps = tmp / (path.stem + ".eps")
                subprocess.run(
                    [
                        "gs",
                        "-q",
                        "-dBATCH",
                        "-dNOPAUSE",
                        "-sDEVICE=eps2write",
                        f"-sOutputFile={eps}",
                        str(path),
                    ],
                    check=True,
                )
                # groff's PSPIC includes the vector artwork at its authored aspect ratio.
                lines.append(f".PSPIC -C {eps} {match[2]}p")
            else:
                lines.append(line)
        manuscript = tmp / "manuscript.ms"
        manuscript.write_text("\n".join(lines) + "\n")
        pdf = tmp / "climate_signal.pdf"
        with pdf.open("wb") as output:
            subprocess.run(
                ["pdfroff", "-mpspic", "-mpdfmark", "-ms", str(manuscript)],
                stdout=output,
                check=True,
            )
        for product in [docx, pdf]:
            product.replace(PAPER / product.name)


if __name__ == "__main__":
    main()
