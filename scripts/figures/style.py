"""One source of truth for the deck's visual identity.

Editorial light palette, Maven Pro heads / Roboto body shipped as TTFs in
``fonts/``. Every figure, animation and contact sheet imports this module so a
colour or font is defined exactly once.

Figure titles are NOT retyped here: ``title_for(key)`` reads them back from the
markdown heads (``slides.py``), so the slide and its figure can never disagree.
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager as fm

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "build"
FIGS = BUILD / "figs"
ANIM = BUILD / "anim"
for _d in (FIGS, ANIM):
    _d.mkdir(parents=True, exist_ok=True)

if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from slides import heads as _slide_heads, load as _load  # noqa: E402

for _font in sorted(glob.glob(str(ROOT / "fonts" / "*.ttf"))):
    fm.fontManager.addfont(_font)

BLUE = "#0055B8"
BLUE_D = "#00397D"
BLUE_L = "#5B9BD9"
BLUE_P = "#D6E4F5"
INK = "#1B1F24"
GREY = "#58595B"
GREY_L = "#9AA0A6"
GREY_P = "#E8EBEE"
PAPER = "#FFFFFF"
WASH = "#F4F7FA"
CORAL = "#D64550"
AMBER = "#E8A33D"
TEAL = "#0E9384"
VIOLET = "#7A5EA8"

HEAD = "Maven Pro"
BODY = "Roboto"
FALLBACK = "DejaVu Sans"
REGULAR = [BODY, FALLBACK]
MEDIUM = ["Roboto Medium", FALLBACK]
HEAD_MEDIUM = ["Maven Pro Medium", FALLBACK]

mpl.rcParams.update({
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "savefig.dpi": 200,
    "savefig.bbox": "standard",
    "savefig.pad_inches": 0.02,
    "font.family": REGULAR,
    "font.size": 11,
    "axes.edgecolor": GREY_L,
    "axes.linewidth": 0.8,
    "mathtext.fontset": "cm",
})

# Wire the markdown to the figures: figure:, steps: and movie: keys all resolve
# to the head of the slide that declares them.
_KEY_HEADS: dict[str, str] = {}
_KEY_SUBS: dict[str, str] = {}
for _s in _load():
    _keys = list(_s.steps) + ([_s.figure] if _s.figure else []) + ([_s.movie] if _s.movie else [])
    for _k in _keys:
        _KEY_HEADS[_k] = _s.head
        _KEY_SUBS[_k] = _s.sub
# ``heads()`` remains the documented figure-title source; merge it so a
# chrome-free figure keeps its exact [head, sub] from the markdown.
for _k, _h in _slide_heads().items():
    if _h and _h[0][0]:
        _KEY_HEADS[_k] = _h[0][0]


def title_for(key: str, fallback: str = "") -> str:
    """The slide head that declared ``key`` (one shared string, no duplication)."""
    return _KEY_HEADS.get(key, fallback)


def sub_for(key: str, fallback: str = "") -> str:
    """The grey sub-head that declared ``key``, also read from the markdown."""
    return _KEY_SUBS.get(key, fallback)


def slide_canvas(figsize=(9.16, 4.55)):
    import matplotlib.pyplot as plt
    return plt.figure(figsize=figsize, facecolor=PAPER, dpi=200)


def save_fig(fig, name: str) -> Path:
    """Save at the exact target box size, never with ``bbox_inches='tight'``."""
    import matplotlib.pyplot as plt
    target = FIGS / f"{name}.png"
    fig.savefig(target, dpi=200, facecolor=PAPER)
    plt.close(fig)
    return target
