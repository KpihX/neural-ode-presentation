SHELL := /bin/zsh

.PHONY: help sync check figs anims deck preview build status

help:  ## Show this help
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-9s %s\n", $$1, $$2}'

sync:  ## Install the locked environment with uv (never pip)
	uv sync

check:  ## Dash hygiene gate FIRST, then bidirectional key validator
	sh scripts/check-dashes.sh
	uv run python scripts/check_keys.py

figs:  ## Regenerate all metrics-synced progressive step PNGs and annex figures
	uv run python scripts/figures/neural_ode_figs.py

anims:  ## Regenerate the 3 seamless 1280x720 looping MP4s and posters
	uv run python scripts/figures/anims.py

deck:  ## Assemble the PPTX (native click reveals + looping MP4s)
	uv run python scripts/deck.py

preview:  ## LibreOffice PDF export, pdftoppm PNGs and 6-up contact sheets
	uv run python scripts/preview.py

build: sync figs anims check deck preview  ## Full reproducible pipeline

status:  ## Git status
	@git status -sb
