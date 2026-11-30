"""Assemble the Neural ODE PPTX from slides/*.md.

The deck is assembled with python-pptx on a 16:9 blank canvas. It reproduces
the proven animation architecture of the reference deck:

  * native OOXML ``<p:timing>`` click-reveal entrance animations, one click per
    conceptual layer (build slides, extra columns, column outcome);
  * embedded MP4s whose ``cMediaNode`` timing is patched to auto-play and loop
    indefinitely, with a crisp middle-frame poster.

This module places shapes only: every sentence comes from the markdown files.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from lxml import etree  # noqa: F401  (documented OOXML dependency, kept for parity)
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml import parse_xml
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from slides import load  # noqa: E402

FIGS = ROOT.parent / "build" / "figs"
ANIM = ROOT.parent / "build" / "anim"
TARGET = ROOT.parent / "build" / "Neural_ODE_Presentation.pptx"

PALETTE = {
    "blue": RGBColor(0x00, 0x55, 0xB8),
    "blue_d": RGBColor(0x00, 0x39, 0x7D),
    "blue_p": RGBColor(0xD6, 0xE4, 0xF5),
    "blue_l": RGBColor(0x5B, 0x9B, 0xD9),
    "ink": RGBColor(0x1B, 0x1F, 0x24),
    "grey": RGBColor(0x58, 0x59, 0x5B),
    "grey_l": RGBColor(0x9A, 0xA0, 0xA6),
    "coral": RGBColor(0xD6, 0x45, 0x50),
    "amber": RGBColor(0xE8, 0xA3, 0x3D),
    "teal": RGBColor(0x0E, 0x93, 0x84),
    "violet": RGBColor(0x7A, 0x5E, 0xA8),
    "paper": RGBColor(0xFF, 0xFF, 0xFF),
}
BLUE, BLUE_D, INK, GREY, GREY_L, PAPER = (
    PALETTE[k] for k in ("blue", "blue_d", "ink", "grey", "grey_l", "paper")
)

HEAD, BODY = "Maven Pro", "Roboto"
BOX_FIG = (Inches(0.42), Inches(1.06), Inches(9.16), Inches(4.02))
_BOLD = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"


# -------------------------------------------------------------------------
# Native OOXML animation primitives
# -------------------------------------------------------------------------
def add_onclick_appear_animations(slide, shape_groups: list[list[int]]) -> None:
    """Attach native on-click Appear animations to groups of shape IDs.

    Each element of ``shape_groups`` is revealed together on ONE click. The
    first shape of a group carries ``clickEffect``; the rest ``withEffect``.
    """
    if not shape_groups:
        return

    sld = slide._element
    for existing in sld.findall(f"{{{P_NS}}}timing"):
        sld.remove(existing)

    counter = [2]

    def nid() -> int:
        value = counter[0]
        counter[0] += 1
        return value

    click_pars = []
    for spids in shape_groups:
        effects = []
        for spid in spids:
            effects.append(f"""
                <p:par>
                  <p:cTn id="{nid()}" presetID="1" presetClass="entr" presetSubtype="0"
                         fill="hold" nodeType="{'clickEffect' if len(effects) == 0 else 'withEffect'}">
                    <p:stCondLst><p:cond delay="0"/></p:stCondLst>
                    <p:childTnLst>
                      <p:set>
                        <p:cBhvr>
                          <p:cTn id="{nid()}" dur="1" fill="hold">
                            <p:stCondLst><p:cond delay="0"/></p:stCondLst>
                          </p:cTn>
                          <p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl>
                          <p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst>
                        </p:cBhvr>
                        <p:to><p:strVal val="visible"/></p:to>
                      </p:set>
                    </p:childTnLst>
                  </p:cTn>
                </p:par>
            """)
        click_pars.append(f"""
            <p:par>
              <p:cTn id="{nid()}" fill="hold">
                <p:stCondLst><p:cond delay="indefinite"/></p:stCondLst>
                <p:childTnLst>
                  <p:par>
                    <p:cTn id="{nid()}" fill="hold">
                      <p:stCondLst><p:cond delay="0"/></p:stCondLst>
                      <p:childTnLst>{''.join(effects)}</p:childTnLst>
                    </p:cTn>
                  </p:par>
                </p:childTnLst>
              </p:cTn>
            </p:par>
        """)

    timing = f"""
    <p:timing xmlns:p="{P_NS}">
      <p:tnLst>
        <p:par>
          <p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot">
            <p:childTnLst>
              <p:seq concurrent="1" nextAc="seek">
                <p:cTn id="{nid()}" dur="indefinite" nodeType="mainSeq">
                  <p:childTnLst>{''.join(click_pars)}</p:childTnLst>
                </p:cTn>
                <p:prevCondLst>
                  <p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond>
                </p:prevCondLst>
                <p:nextCondLst>
                  <p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond>
                </p:nextCondLst>
              </p:seq>
            </p:childTnLst>
          </p:cTn>
        </p:par>
      </p:tnLst>
    </p:timing>
    """
    sld.append(parse_xml(timing))


def set_movie_autoplay_loop(slide, movie_shape_id: int) -> None:
    """Patch an embedded MP4's ``cMediaNode`` to auto-play immediately and loop forever."""
    timing = slide._element.find(f"{{{P_NS}}}timing")
    if timing is None:
        return
    for ctn in timing.iter(f"{{{P_NS}}}cTn"):
        if ctn.get("nodeType") == "tmRoot":
            continue
        parent = ctn.getparent()
        if parent is not None and parent.tag == f"{{{P_NS}}}cMediaNode":
            ctn.set("repeatCount", "indefinite")
            ctn.set("dur", "indefinite")
            cond_list = ctn.find(f"{{{P_NS}}}stCondLst")
            if cond_list is not None:
                for cond in cond_list.findall(f"{{{P_NS}}}cond"):
                    cond.set("delay", "0")
                    if "evt" in cond.attrib:
                        del cond.attrib["evt"]


# -------------------------------------------------------------------------
# Drawing helpers
# -------------------------------------------------------------------------
def set_bg(page, colour=PAPER):
    fill = page.background.fill
    fill.solid()
    fill.fore_color.rgb = colour


def textbox(slide, left, top, width, height, text, *, size=14, colour=INK, font=BODY,
            bold=False, align=PP_ALIGN.LEFT, spacing=1.05):
    box = slide.shapes.add_textbox(left, top, width, height)
    frame = box.text_frame
    frame.word_wrap = True
    for k, line in enumerate(text.split("\n")):
        para = frame.paragraphs[0] if k == 0 else frame.add_paragraph()
        para.alignment = align
        para.line_spacing = spacing
        pieces = _BOLD.split(line)
        for index, piece in enumerate(pieces):
            if not piece:
                continue
            run = para.add_run()
            run.text = piece
            run.font.size = Pt(size)
            run.font.name = font
            run.font.bold = bold or (index % 2 == 1)
            run.font.color.rgb = colour
    return box


def rule(slide, left, top, width, colour=BLUE, height=Inches(0.045)):
    bar = slide.shapes.add_textbox(left, top, width, height)
    bar.fill.solid()
    bar.fill.fore_color.rgb = colour
    bar.line.fill.background()
    return bar


def fit(path: Path, box, anchor: str = "centre") -> tuple[int, int, int, int]:
    left, top, width, height = box
    iw, ih = Image.open(path).size
    scale = min(width / iw, height / ih)
    w, h = int(iw * scale), int(ih * scale)
    offset = 0 if anchor == "top" else int((height - h) / 2)
    return int(left + (width - w) / 2), int(top + offset), w, h


# -------------------------------------------------------------------------
# Slide builders: one kind, one filler, no sentences authored here
# -------------------------------------------------------------------------
def kind_title(deck, slide):
    page = deck.slides.add_slide(deck.slide_layouts[6])
    set_bg(page)
    rule(page, Inches(0.55), Inches(1.18), Inches(1.4), BLUE, Inches(0.07))
    textbox(page, Inches(0.55), Inches(1.45), Inches(8.9), Inches(1.85), slide.head_block,
            size=28, colour=INK, font=HEAD, bold=True)
    textbox(page, Inches(0.55), Inches(3.34), Inches(8.9), Inches(0.55), slide.sub_block,
            size=14, colour=BLUE)
    rule(page, Inches(0.55), Inches(3.92), Inches(8.9), PALETTE["blue_p"], Inches(0.02))
    body = slide.columns[0].body if slide.columns else ""
    textbox(page, Inches(0.55), Inches(4.22), Inches(8.9), Inches(0.95), body,
            size=12, colour=GREY, spacing=1.35)
    return page, 0


def kind_section(deck, slide):
    page = deck.slides.add_slide(deck.slide_layouts[6])
    set_bg(page)
    textbox(page, Inches(0.6), Inches(1.65), Inches(1.3), Inches(1.0),
            slide.meta.get("number", ""), size=54, colour=PALETTE["blue_l"], font=HEAD, bold=True)
    textbox(page, Inches(1.95), Inches(1.75), Inches(7.5), Inches(1.25), slide.head,
            size=27, colour=INK, font=HEAD, bold=True, spacing=1.12)
    rule(page, Inches(1.95), Inches(3.02), Inches(1.8), BLUE, Inches(0.05))
    textbox(page, Inches(1.95), Inches(3.22), Inches(7.4), Inches(1.5), slide.sub,
            size=14, colour=GREY, spacing=1.4)
    return page, 0


def kind_statement(deck, slide):
    page = deck.slides.add_slide(deck.slide_layouts[6])
    set_bg(page)
    textbox(page, Inches(0.8), Inches(1.45), Inches(8.4), Inches(1.8), slide.head_block,
            size=27, colour=INK, font=HEAD, bold=True, spacing=1.25)
    rule(page, Inches(0.8), Inches(3.30), Inches(1.4), BLUE, Inches(0.06))
    if slide.sub_block:
        textbox(page, Inches(0.8), Inches(3.60), Inches(8.4), Inches(1.3), slide.sub_block,
                size=14.5, colour=BLUE_D, spacing=1.4)
    return page, 0


def kind_columns(deck, slide):
    page = deck.slides.add_slide(deck.slide_layouts[6])
    set_bg(page)
    textbox(page, Inches(0.42), Inches(0.24), Inches(9.16), Inches(0.48), slide.head,
            size=20, colour=INK, font=HEAD, bold=True)
    if slide.sub:
        textbox(page, Inches(0.42), Inches(0.70), Inches(9.16), Inches(0.32), slide.sub,
                size=11.5, colour=BLUE)
    rule(page, Inches(0.42), Inches(1.02), Inches(9.16), PALETTE["blue_p"], Inches(0.015))

    n = max(len(slide.columns), 1)
    width = Inches(9.16 / n - 0.22)
    outcome = slide.meta.get("outcome", "").strip()
    body_h = Inches(2.55 if outcome else 3.2)

    click_groups = []
    for k, col in enumerate(slide.columns):
        left = Inches(0.42 + k * (9.16 / n))
        head_box = textbox(page, left, Inches(1.32), width, Inches(0.42), col.head,
                           size=14.5, colour=PALETTE.get(col.colour, BLUE), font=HEAD, bold=True)
        body_box = textbox(page, left, Inches(1.80), width, body_h, col.body,
                           size=11.5, colour=GREY, spacing=1.42)
        if k > 0:  # Column 1 is visible; the rest arrive on click.
            click_groups.append([head_box.shape_id, body_box.shape_id])

    if outcome:
        arrow = page.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(0.42), Inches(4.55),
                                      Inches(2.90), Inches(0.56))
        arrow.fill.solid()
        arrow.fill.fore_color.rgb = PALETTE["blue_p"]
        arrow.line.color.rgb = BLUE
        arrow.line.width = Pt(1.25)
        arrow.text_frame.text = ""
        out_size = 22 if len(outcome) <= 34 else 18
        out_box = textbox(page, Inches(3.55), Inches(4.53), Inches(5.8), Inches(0.62), outcome,
                          size=out_size, colour=BLUE_D, font=HEAD, bold=True)
        click_groups.append([arrow.shape_id, out_box.shape_id])

    add_onclick_appear_animations(page, click_groups)
    return page, len(click_groups)


def kind_build(deck, slide):
    """Progressive multi-layer visual slide: first layer visible, one reveal per click."""
    page = deck.slides.add_slide(deck.slide_layouts[6])
    set_bg(page)
    textbox(page, Inches(0.42), Inches(0.22), Inches(9.16), Inches(0.45), slide.head,
            size=19.5, colour=INK, font=HEAD, bold=True)
    if slide.sub:
        textbox(page, Inches(0.42), Inches(0.66), Inches(9.16), Inches(0.30), slide.sub,
                size=11.5, colour=BLUE)
    rule(page, Inches(0.42), Inches(0.98), Inches(9.16), PALETTE["blue_p"], Inches(0.015))

    steps = slide.steps
    click_groups = []
    for i, name in enumerate(steps):
        img = FIGS / f"{name}.png"
        if not img.exists():
            raise SystemExit(f"Missing build layer: {img} (run: uv run python render.py figs)")
        pic = page.shapes.add_picture(str(img), *fit(img, BOX_FIG))
        if i > 0:
            click_groups.append([pic.shape_id])

    if slide.caption:
        textbox(page, Inches(0.42), Inches(5.16), Inches(7.7), Inches(0.32), slide.caption,
                size=9, colour=GREY_L)
    textbox(page, Inches(8.15), Inches(5.16), Inches(0.85), Inches(0.32),
            f"▶ {len(steps)} steps", size=8.5, colour=BLUE, align=PP_ALIGN.RIGHT)

    add_onclick_appear_animations(page, click_groups)
    return page, len(click_groups)


def kind_figure(deck, slide):
    page = deck.slides.add_slide(deck.slide_layouts[6])
    set_bg(page)
    if not slide.chrome:
        textbox(page, Inches(0.42), Inches(0.22), Inches(9.16), Inches(0.45), slide.head,
                size=19, colour=INK, font=HEAD, bold=True)
        if slide.sub:
            textbox(page, Inches(0.42), Inches(0.66), Inches(9.16), Inches(0.30), slide.sub,
                    size=11.5, colour=BLUE)
        rule(page, Inches(0.42), Inches(0.98), Inches(9.16), PALETTE["blue_p"], Inches(0.015))

    img = FIGS / f"{slide.figure}.png"
    if not img.exists():
        raise SystemExit(f"Missing figure: {img} (run: uv run python render.py figs)")
    page.shapes.add_picture(str(img), *fit(img, BOX_FIG))
    if slide.caption:
        textbox(page, Inches(0.42), Inches(5.16), Inches(8.4), Inches(0.32), slide.caption,
                size=9, colour=GREY_L)
    return page, 0


def kind_movie(deck, slide):
    page = deck.slides.add_slide(deck.slide_layouts[6])
    set_bg(page)
    textbox(page, Inches(0.42), Inches(0.20), Inches(9.16), Inches(0.44), slide.head,
            size=19, colour=INK, font=HEAD, bold=True)
    formula = slide.meta.get("formula", "")
    if formula:
        textbox(page, Inches(0.42), Inches(0.62), Inches(9.16), Inches(0.28), formula,
                size=10.5, colour=BLUE_D, font=HEAD, bold=True)
    if slide.sub:
        textbox(page, Inches(0.42), Inches(0.90 if formula else 0.66), Inches(9.16), Inches(0.28),
                slide.sub, size=10.5, colour=GREY)

    top_y = Inches(1.22) if formula else Inches(1.02)
    box_h = Inches(3.88) if formula else Inches(4.08)
    mp4 = ANIM / f"{slide.movie}.mp4"
    poster = ANIM / f"{slide.movie}.png"
    if not mp4.exists() or not poster.exists():
        raise SystemExit(f"Missing animation: {mp4} / {poster} (run: uv run python render.py anims)")

    left, top, w, h = fit(poster, (Inches(0.42), top_y, Inches(9.16), box_h))
    movie = page.shapes.add_movie(str(mp4), left, top, w, h,
                                  poster_frame_image=str(poster), mime_type="video/mp4")
    set_movie_autoplay_loop(page, movie.shape_id)

    if slide.caption:
        textbox(page, Inches(0.42), Inches(5.16), Inches(7.4), Inches(0.32), slide.caption,
                size=9, colour=GREY_L)
    textbox(page, Inches(7.85), Inches(5.16), Inches(1.15), Inches(0.32),
            "⟳ auto-loop MP4", size=8.5, colour=PALETTE["teal"], align=PP_ALIGN.RIGHT)
    return page, 0


def kind_todo(deck, slide):
    """Minimalist TODO placeholder: topic and owner only, technical content intentionally pending."""
    page = deck.slides.add_slide(deck.slide_layouts[6])
    set_bg(page)
    bar = page.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.42), Inches(1.55),
                                Inches(0.10), Inches(2.45))
    bar.fill.solid()
    bar.fill.fore_color.rgb = PALETTE["amber"]
    bar.line.fill.background()

    badge = page.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(1.58),
                                  Inches(1.05), Inches(0.34))
    badge.fill.solid()
    badge.fill.fore_color.rgb = PALETTE["amber"]
    badge.line.fill.background()
    para = badge.text_frame.paragraphs[0]
    para.alignment = PP_ALIGN.CENTER
    run = para.add_run()
    run.text = "TODO"
    run.font.size = Pt(11)
    run.font.name = HEAD
    run.font.bold = True
    run.font.color.rgb = PAPER

    part = slide.meta.get("part", "")
    if part:
        textbox(page, Inches(1.94), Inches(1.60), Inches(7.5), Inches(0.32),
                part.upper(), size=11, colour=BLUE_D, font=HEAD, bold=True)
    textbox(page, Inches(0.75), Inches(2.08), Inches(8.8), Inches(0.70), slide.head,
            size=25, colour=INK, font=HEAD, bold=True)
    if slide.sub:
        textbox(page, Inches(0.75), Inches(2.82), Inches(8.8), Inches(0.42), slide.sub,
                size=14, colour=GREY)
    owner = slide.meta.get("owner", "")
    if owner:
        textbox(page, Inches(0.75), Inches(3.52), Inches(8.8), Inches(0.40),
                owner, size=14.5, colour=BLUE, font=HEAD, bold=True)
    return page, 0


KINDS = {
    "todo": kind_todo,
    "title": kind_title,
    "section": kind_section,
    "statement": kind_statement,
    "columns": kind_columns,
    "build": kind_build,
    "figure": kind_figure,
    "movie": kind_movie,
}


def build() -> Path:
    deck = Presentation()
    deck.slide_width = Inches(10.0)
    deck.slide_height = Inches(5.625)

    cp = deck.core_properties
    cp.title = "Neural Ordinary Differential Equations"
    cp.subject = "Continuous-Depth Learning Through Optimal Control"
    cp.author = "Ivann KAMDEM POUOKAM, Hamed Sare, Hamza Guelzim"
    cp.last_modified_by = "KpihX"

    everything = load()
    page_num = annex_num = total_clicks = 0
    for slide in everything:
        if slide.kind not in KINDS:
            raise SystemExit(f"{slide.path.name}: unknown kind `{slide.kind}`")
        page, clicks = KINDS[slide.kind](deck, slide)
        total_clicks += clicks
        if slide.notes:
            page.notes_slide.notes_text_frame.text = slide.notes
        if slide.annexe:
            annex_num += 1
            label = f"A{annex_num}"
        else:
            page_num += 1
            label = str(page_num)
        if slide.kind not in ("title", "section", "statement"):
            textbox(page, Inches(9.05), Inches(5.16), Inches(0.55), Inches(0.32), label,
                    size=9, colour=GREY_L, align=PP_ALIGN.RIGHT)

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    deck.save(str(TARGET))
    words = sum(len(s.notes.split()) for s in everything if not s.annexe)
    movies = sum(1 for s in everything if s.kind == "movie")
    print(f"SUCCESS: {page_num} main slides + {annex_num} proof annexes "
          f"({total_clicks} on-click animations + {movies} looping MP4s)")
    print(f"Output : {TARGET}")
    print(f"Speaker notes: {words} words (~{words / 140:.1f} min read aloud)")
    return TARGET


if __name__ == "__main__":
    build()
