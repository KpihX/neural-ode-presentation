"""Export the built deck to PDF, PNGs and 6-up contact sheets for visual QA.

Unlike the reference deck's re-drawing preview, this uses the real office
renderer: LibreOffice exports the PPTX to PDF and ``pdftoppm`` rasterises every
page. What you inspect is therefore what the audience sees, including the
exact font substitution, figure placement and embedded video posters.

    uv run python scripts/preview.py [first] [last]

Outputs:
    build/Neural_ODE_Presentation.pdf
    build/preview/slide-NN.png
    build/preview/contact_sheet_KK.png   (6 slides per sheet)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
DECK = BUILD / "Neural_ODE_Presentation.pptx"
PDF = BUILD / "Neural_ODE_Presentation.pdf"
OUT = BUILD / "preview"
DPI = 110
COLS, ROWS = 2, 3
PER_SHEET = COLS * ROWS


def run(cmd: list[str]) -> None:
    print("  $", " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True)


def clean_preview() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for pattern in ("slide-*.png", "contact_sheet_*.png"):
        for old in OUT.glob(pattern):
            old.unlink()


def export_pdf() -> None:
    if not DECK.exists():
        raise SystemExit(f"Missing deck: {DECK} (run: uv run python render.py deck)")
    if PDF.exists():
        PDF.unlink()
    profile = "file:///tmp/lo_neural_ode_presentation"
    run([
        "soffice", f"-env:UserInstallation={profile}", "--headless",
        "--convert-to", "pdf", "--outdir", BUILD, DECK,
    ])
    if not PDF.exists():
        raise SystemExit(f"LibreOffice did not produce {PDF}")


def rasterise(first: int, last: int) -> list[Path]:
    run([
        "pdftoppm", "-png", "-r", str(DPI), "-f", str(first), "-l", str(last),
        PDF, OUT / "slide",
    ])
    pages = sorted(OUT.glob("slide-*.png"))
    if not pages:
        raise SystemExit(f"pdftoppm produced no PNGs in {OUT}")
    return pages


def contact_sheets(pages: list[Path]) -> list[Path]:
    sheets = []
    thumb_w, thumb_h = 640, 360
    label_h = 22
    pad = 8
    for start in range(0, len(pages), PER_SHEET):
        group = pages[start:start + PER_SHEET]
        sheet = Image.new(
            "RGB",
            (COLS * (thumb_w + pad) + pad, ROWS * (thumb_h + label_h + pad) + pad),
            (236, 239, 242),
        )
        draw = ImageDraw.Draw(sheet)
        for pos, page in enumerate(group):
            row, col = divmod(pos, COLS)
            x = pad + col * (thumb_w + pad)
            y = pad + row * (thumb_h + label_h + pad)
            thumb = Image.open(page).convert("RGB")
            thumb.thumbnail((thumb_w, thumb_h), Image.LANCZOS)
            sheet.paste(thumb, (x + (thumb_w - thumb.width) // 2, y))
            draw.text((x + 4, y + thumb_h + 3), f"Slide {start + pos + 1:02d}", fill=(60, 66, 72))
        target = OUT / f"contact_sheet_{start // PER_SHEET + 1:02d}.png"
        sheet.save(target, optimize=True)
        sheets.append(target)
    return sheets


def main() -> None:
    clean_preview()
    export_pdf()
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    last = int(sys.argv[2]) if len(sys.argv) > 2 else 999
    pages = rasterise(first, last)
    sheets = contact_sheets(pages)
    print(f"OK: {len(pages)} slide PNGs + {len(sheets)} contact sheets in {OUT}")
    print(f"PDF: {PDF}")


if __name__ == "__main__":
    main()
