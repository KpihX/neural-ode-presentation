# Rules that bind this deck

Quoted from the course brief and the `k-presentation` doctrine, with where each
one is honoured.

| Rule | Where it is honoured |
|---|---|
| The graded object is the group presentation on December 9, 2026. No late submissions. | `01_title.md`, `A5_team_and_sources.md`; no submission automation exists here. |
| Generative AI for writing improvements is acceptable; using it to solve the problems is plagiarism. Any use must be disclosed. | `SOURCES.md` records the provenance of every number; this deck only polishes wording. |
| Every numerical claim must be traceable to the paper or to experiments written and verified by the team. | `neural_ode_figs.py` and `anims.py` read `metrics.json` at build time; Table 1 is transcribed from the paper. |
| The mandatory bridge for topic 1 is the adjoint as the costate of the dynamics. | `08_adjoint_bridge.md`, `09_movie_adjoint.md`, `A1_adjoint_proof.md`. |
| Markdown owns every word; Python only places, parses and draws. | `slides/`, `scripts/slides.py`, `scripts/deck.py`. |
| One shared string couples markdown to builder to artifact; check both directions. | `scripts/check_keys.py`, run by `render.py check` and the build target. |
| Figures are authored at the exact target box size; never `bbox_inches="tight"`. | `scripts/figures/style.py::save_fig`, 9.16 x 4.02 in. |
| Zero-jitter progressive layers: redraw an identical canvas per click. | Every `sNN_*` builder gates extra ink behind `if step >= N`. |
| Density: at most 6 projected lines on a body slide, 6 words per line, annexes exempt. | `check_keys.py` and visual inspection of every contact sheet. |
| No "Thank you" or "Questions" closing slide. | `19_closing_statement.md` is a single-sentence thesis kept up during questions. |
| `check-dashes.sh` runs FIRST in the build, as a copy and never a symlink. | `Makefile` check target and `render.py::check`. |
| Prose uses ASCII hyphens only: no em dash, en dash, triple dash, spaced double dash, or tilde. | `scripts/check-dashes.sh` gate over all tracked markdown. |
| Only PPTX and PDF deliverables are versioned from `build/`. | `.gitignore`: `build/*` with `!build/*.pptx` and `!build/*.pdf`. |
| Local agent and planning notes stay untracked. | `AGENTS.md` is listed in `.gitignore`. |
