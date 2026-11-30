"""Single entry point for the whole presentation pipeline.

    uv run python render.py [check|figs|anims|deck|preview|all]

``all`` regenerates figures, animations, validates the contract, assembles the
PPTX and exports the PDF/PNG proof sheets. Run with the project environment
created by ``uv sync``; never pip.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"


def run(script: Path) -> None:
    print(f"==> {script.relative_to(ROOT)}")
    subprocess.run([sys.executable, str(script)], check=True, cwd=ROOT)


def check() -> None:
    print("==> scripts/check-dashes.sh")
    subprocess.run(["sh", str(SCRIPTS / "check-dashes.sh")], check=True, cwd=ROOT)
    run(SCRIPTS / "check_keys.py")


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode not in {"check", "figs", "anims", "deck", "preview", "all"}:
        raise SystemExit(f"unknown mode {mode!r}; use check|figs|anims|deck|preview|all")
    if mode in ("figs", "all"):
        run(SCRIPTS / "figures" / "neural_ode_figs.py")
    if mode in ("anims", "all"):
        run(SCRIPTS / "figures" / "anims.py")
    if mode in ("check", "all"):
        check()
    if mode in ("deck", "all"):
        run(SCRIPTS / "deck.py")
    if mode in ("preview", "all"):
        run(SCRIPTS / "preview.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
