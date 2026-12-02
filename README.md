# Neural ODE Presentation

Visual-first, 100% English deck for **Neural Ordinary Differential Equations**
(Chen, Rubanova, Bettencourt and Duvenaud, NeurIPS 2018), built with the
`k-presentation` doctrine. It replicates and elevates the animated architecture
of the APM_51178 decentralisation and privacy presentation.

## What is in the built deck

- **17 main slides** and **5 proof annexes** (A1 to A5), including 3 TODO placeholders for Parts II, III, and IV.
- **Native OOXML click reveals**: 20 on-click animations across build and progressive column slides. Space or right arrow advances each layer.
- **2 embedded auto-looping MP4s** at 1280x720 and 24 fps: forward plus reverse adjoint sweep (`ODESolve`), and the real 3-way Lab 2 pendulum rollout with mechanical energy `E(t)`.
- Every number is read at build time from `../nbs/figures_out/metrics.json` or
  transcribed from `refs/chen2018_neural_ode.pdf`. None is invented.

## Commands

```sh
uv sync                        # install the locked environment, never pip
sh scripts/check-dashes.sh     # prose dash gate, runs first in the check target
uv run python render.py all    # figures, animations, check, deck, preview
uv run python render.py check  # bidirectional key validator + dash gate
make build                     # sync, figs, anims, check, deck, preview
```

`render.py check` validates both directions: every `figure:`, `steps:` and
`movie:` key has a builder and an artifact, and no builder or rendered file is
an orphan. Add `--final` to `check_keys.py` to fail while any `kind: todo`
placeholder remains.

## Layout contract

```
slides/*.md                 every word, one file per slide
scripts/slides.py           markdown parser, draws nothing
scripts/deck.py             python-pptx assembler, places only
scripts/check_keys.py       bidirectional key and artifact validator
scripts/preview.py          LibreOffice PDF, pdftoppm PNGs, 6-up contact sheets
scripts/figures/style.py    palette, fonts, markdown-derived titles
scripts/figures/neural_ode_figs.py   metrics-synced progressive step PNGs
scripts/figures/anims.py    three seamless looping MP4s
build/                      100% regenerable; only PPTX and PDF are versioned
```

## Teammate merge

Drop a teammate's `slides/*.md` into `slides/`, add its builder key to the
registry if it needs a figure, then run `uv run python render.py all`. Speaker
notes are the only prose; the note word count gives the speaking time at 140
words per minute. Presentation controls: Space or right arrow reveals layers,
movie slides loop on their own.

## Presentation controls and closing

The final statement slide stays visible through questions. There is no
"Thank you" or "Questions" slide, per the academic profile.
