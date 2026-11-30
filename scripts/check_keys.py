"""Bidirectional validator for the one-shared-string coupling.

Every ``figure:``, ``steps:`` and ``movie:`` key declared in slides/*.md must
have (a) exactly one builder in the figure / animation modules and (b) its
artifact on disk. Conversely, no builder and no rendered artifact may be an
orphan. This kills the reference deck's class of stale PNG/MP4 residue.

    uv run python scripts/check_keys.py [--final]

``--final`` additionally fails while any ``kind: todo`` or ``status: draft``
slide is still in the deck (the presentation-time gate).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from slides import KINDS, load  # noqa: E402

BUILD = ROOT.parent / "build"
FIGS = BUILD / "figs"
ANIM = BUILD / "anim"
FIG_MODULE = ROOT / "figures" / "neural_ode_figs.py"
ANIM_MODULE = ROOT / "figures" / "anims.py"


def registry(path: Path, name: str) -> set[str]:
    """Read a module-level ``NAME = (...)`` literal without importing the module."""
    if not path.exists():
        raise SystemExit(f"Missing builder module: {path}")
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return set(ast.literal_eval(node.value))
    raise SystemExit(f"{path}: no module-level {name} registry found")


def main() -> int:
    errors: list[str] = []
    slides = load()
    declared_fig, declared_mov = set(), set()
    declared_all: set[str] = set()

    for slide in slides:
        prefix = slide.path.name
        if slide.kind not in KINDS:
            errors.append(f"{prefix}: unknown kind {slide.kind!r}")
        if not slide.notes.strip():
            errors.append(f"{prefix}: missing ## Notes speaker script")
        if slide.kind == "build" and not slide.steps:
            errors.append(f"{prefix}: kind build needs steps:")
        if slide.kind == "figure" and not slide.figure:
            errors.append(f"{prefix}: kind figure needs figure:")
        if slide.kind == "movie" and not slide.movie:
            errors.append(f"{prefix}: kind movie needs movie:")
        if slide.kind == "todo" and (not slide.meta.get("owner") or not slide.meta.get("part")):
            errors.append(f"{prefix}: kind todo needs owner: and part:")
        for key in slide.steps:
            declared_fig.add(key)
        if slide.figure:
            declared_fig.add(slide.figure)
        if slide.movie:
            declared_mov.add(slide.movie)
        for key in slide.steps + ([slide.figure] if slide.figure else []) + (
            [slide.movie] if slide.movie else []
        ):
            if key in declared_all:
                errors.append(f"{prefix}: key {key!r} declared more than once")
            declared_all.add(key)

    builders_fig = registry(FIG_MODULE, "FIGURE_KEYS")
    builders_mov = registry(ANIM_MODULE, "MOVIE_KEYS")
    builders = builders_fig | builders_mov

    artifact_fig = {p.stem for p in FIGS.glob("*.png")} if FIGS.exists() else set()
    artifact_mov = {p.stem for p in ANIM.glob("*.mp4")} if ANIM.exists() else set()

    for key in sorted(declared_fig):
        if key not in builders_fig:
            errors.append(f"declared figure/step key {key!r} has NO builder in {FIG_MODULE.name}")
        if key not in artifact_fig:
            errors.append(f"declared figure/step key {key!r} has NO artifact {FIGS / (key + '.png')}")
    for key in sorted(declared_mov):
        if key not in builders_mov:
            errors.append(f"declared movie key {key!r} has NO builder in {ANIM_MODULE.name}")
        if key not in artifact_mov:
            errors.append(f"declared movie key {key!r} has NO artifact {ANIM / (key + '.mp4')}")
        if not (ANIM / f"{key}.png").exists():
            errors.append(f"declared movie key {key!r} has NO poster {ANIM / (key + '.png')}")

    for key in sorted(builders_fig - declared_fig):
        errors.append(f"orphan figure builder {key!r}: built but never declared in slides/")
    for key in sorted(builders_mov - declared_mov):
        errors.append(f"orphan movie builder {key!r}: built but never declared in slides/")
    for key in sorted(artifact_fig - declared_fig):
        errors.append(f"orphan figure artifact {key!r}: delete {FIGS / (key + '.png')}")
    for key in sorted(artifact_mov - declared_mov):
        errors.append(f"orphan movie artifact {key!r}: delete {ANIM / (key + '.mp4')}")

    todos = [s for s in slides if s.kind == "todo" or s.status == "draft"]
    if "--final" in sys.argv[1:]:
        for slide in todos:
            errors.append(f"{slide.path.name}: still draft/todo; not presentation-ready")

    if errors:
        print(f"check_keys FAILED ({len(errors)} issue(s)):")
        for err in errors:
            print("  -", err)
        return 1

    print(
        f"check_keys OK: {len(slides)} slides, "
        f"{len(declared_fig)} figure/step keys + {len(declared_mov)} movie keys, "
        f"zero orphan builders or artifacts"
    )
    if todos:
        print(f"  note: {len(todos)} intentional teammate TODO placeholder(s) "
              f"(run with --final to gate them)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
