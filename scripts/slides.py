"""Read the deck out of ``slides/*.md``.

Markdown is the single source of truth for every word that appears on a slide:
heads, sub-heads, captions, column text and speaker notes. This module only
parses; it draws nothing and decides nothing.

Slide grammar
-------------
    ---
    kind: build
    steps: s04_chasm_1, s04_chasm_2, s04_chasm_3
    caption: what the reader should notice
    ---

    # The head, drawn by the assembler

    > the grey sub-head under it

    ## Notes

    Click 1: ... Click 2: ... Click 3: ...

``## Column {colour}`` opens a column on a ``kind: columns`` slide; the brace is
the colour and may be omitted. ``## Notes`` starts the speaker-note script.
HTML comments are stripped before parsing, so a commented-out panel disappears
completely instead of gluing its ``>`` lines onto the previous sub-head.

``figure:`` / ``movie:`` / ``steps:`` are the ONLY coupling to the Python side:
one string names one builder and one artifact under build/. ``check_keys.py``
validates that coupling in both directions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
SLIDES = HERE.parent / "slides"

#: Colour words usable in a column heading, resolved by the renderer.
COLOURS = ("blue", "blue_d", "ink", "grey", "teal", "coral", "amber", "violet")
KINDS = ("title", "section", "statement", "columns", "build", "figure", "movie", "todo")


@dataclass
class Column:
    head: str
    colour: str
    body: str


@dataclass
class Slide:
    number: int
    path: Path
    kind: str
    meta: dict[str, str]
    #: One entry per ``#`` line: [head, sub]. A statement reads as one block.
    heads: list[list[str]] = field(default_factory=list)
    notes: str = ""
    columns: list[Column] = field(default_factory=list)

    @property
    def head(self) -> str:
        return self.heads[0][0] if self.heads else ""

    @property
    def sub(self) -> str:
        return self.heads[0][1] if self.heads else ""

    @property
    def head_block(self) -> str:
        """Every ``#`` line, joined: a title or statement reads as one block."""
        return "\n".join(h[0] for h in self.heads if h[0])

    @property
    def sub_block(self) -> str:
        return "\n".join(h[1] for h in self.heads if h[1])

    @property
    def figure(self) -> str:
        return self.meta.get("figure", "")

    @property
    def image(self) -> str:
        return self.meta.get("image", "")

    @property
    def movie(self) -> str:
        return self.meta.get("movie", "")

    @property
    def caption(self) -> str:
        return self.meta.get("caption", "")

    @property
    def chrome(self) -> bool:
        """True when the figure carries no head of its own and the slide draws one."""
        return self.meta.get("chrome", "").lower() in ("1", "true", "yes")

    @property
    def annexe(self) -> bool:
        """True for a page bound in after the talk, numbered A1, A2, ..."""
        return self.meta.get("annexe", "").lower() in ("1", "true", "yes")

    @property
    def status(self) -> str:
        """``draft`` for teammate placeholders, ``final`` for audience-ready slides."""
        return self.meta.get("status", "final").lower()

    @property
    def steps(self) -> list[str]:
        return [s.strip() for s in self.meta.get("steps", "").split(",") if s.strip()]


def _front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    _, block, body = text.split("---", 2)
    meta: dict[str, str] = {}
    for line in block.splitlines():
        if ":" in line and not line.lstrip().startswith("#"):
            key, value = line.split(":", 1)
            value = value.strip()
            # Quotes are syntax: they let a value contain a colon.
            if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            meta[key.strip()] = value
    return meta, body


_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def parse(path: Path) -> Slide:
    meta, body = _front_matter(_COMMENT.sub("", path.read_text(encoding="utf-8")))
    slide = Slide(number=0, path=path, kind=meta.get("kind", "figure"), meta=meta)

    section, buffer, column = "body", [], None

    def flush() -> None:
        nonlocal buffer
        text = "\n".join(buffer).strip("\n")
        if section == "notes":
            slide.notes = text.strip()
        elif column is not None:
            column.body = text.strip("\n")
        buffer = []

    for line in body.splitlines():
        if line.startswith("## "):
            flush()
            label = line[3:].strip()
            if label.lower() == "notes":
                section, column = "notes", None
                continue
            match = re.match(r"^(.*?)\s*\{(\w+)\}\s*$", label)
            head, colour = (match.group(1), match.group(2)) if match else (label, "blue")
            column = Column(head=head.strip(), colour=colour, body="")
            slide.columns.append(column)
            section = "column"
            continue
        if section == "body" and line.startswith("# "):
            slide.heads.append([line[2:].strip(), ""])
            continue
        if section == "body" and line.startswith("> "):
            if not slide.heads:
                slide.heads.append(["", ""])
            slide.heads[-1][1] = (slide.heads[-1][1] + "\n" + line[2:].strip()).strip()
            continue
        buffer.append(line)
    flush()
    return slide


def load() -> list[Slide]:
    """Every slide in file-name order, numbered by where it lands.

    Leading digits are *sort keys*, not page numbers: ``04b_…`` inserts between
    ``04`` and ``05`` without renaming anything. ``number`` is the built position.
    """
    files = sorted(SLIDES.glob("*.md"))
    if not files:
        raise SystemExit(f"no slides under {SLIDES}")
    deck = [parse(path) for path in files]
    for position, slide in enumerate(deck, start=1):
        slide.number = position
    return deck


def heads() -> dict[str, list[list[str]]]:
    """``{figure key: [[head, sub], ...]}`` for figures that do not draw their own chrome."""
    return {s.figure: s.heads for s in load() if s.figure and not s.chrome}


def metas() -> dict[str, dict[str, str]]:
    """``{figure key: front matter}``: words that are not ``#`` lines but still belong to a figure."""
    return {s.figure: s.meta for s in load() if s.figure}
