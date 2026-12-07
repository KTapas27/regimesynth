# RegimeSynth — the commands a reader needs, in the order they need them.
#
#   make doctor     what this machine has and what it is missing
#   make setup      install pinned dependencies
#   make verify     check that this checkout reproduces the published results
#   make deep       the same, plus re-score the sealed holdout (slower)
#   make test       the unit tests
#   make serve      the scenario service at http://127.0.0.1:8800/
#   make figures    rebuild the figures from committed artifacts
#
# Training targets need the option cache, which is not redistributable.
# `make verify` and `make serve` do not. See DEPLOY.md.

PY      ?= python3
PORT    ?= 8800
HOST    ?= 127.0.0.1
ENGINE  ?= $(HOME)/banknifty-backtest
QLAB    ?= $(HOME)/quantlab

export RS_ENGINE_DIR   = $(ENGINE)
export RS_QUANTLAB_DIR = $(QLAB)

.PHONY: help setup serve-deps doctor verify deep test serve figures train-nifty score-nifty

help:
	@sed -n '2,12p' Makefile | sed 's/^# \{0,1\}//'

setup:
	$(PY) -m pip install -r requirements.txt

serve-deps:
	$(PY) -m pip install -r requirements-serve.txt

doctor:
	@echo "python     : $$($(PY) --version 2>&1)"
	@echo "engine dir : $(ENGINE) $$(test -d $(ENGINE) && echo '[found]' || echo '[MISSING — nothing will import]')"
	@echo "quantlab   : $(QLAB) $$(test -d $(QLAB) && echo '[found]' || echo '[missing — /stress disabled]')"
	@echo "checkpoints: $$(ls out/runs/tcn_gan_seed7.pt out/runs_v2/nifty_2020/tcn_gan_seed7.pt 2>/dev/null | wc -l | tr -d ' ')/2 present"
	@$(PY) -c "import numpy,scipy,torch;print('deps       : numpy',numpy.__version__,'scipy',scipy.__version__,'torch',torch.__version__)" 2>/dev/null \
	  || echo "deps       : MISSING — run 'make setup'"

verify:
	$(PY) verify.py

deep:
	$(PY) verify.py --deep

# -t tests, not -t . : the suite has no __init__.py and each module puts the
# repo root on sys.path itself, so discovery has to root at the tests folder.
test:
	$(PY) -m unittest discover -s tests -t tests

serve:
	@echo "open http://$(HOST):$(PORT)/"
	$(PY) scenario_api.py --port $(PORT) --host $(HOST)

figures:
	$(PY) make_figures.py

# --- training: needs the option cache, which is not shipped -----------------
train-nifty:
	$(PY) train_run.py --dataset nifty_2020

score-nifty:
	$(PY) evaluate_v2.py --dataset nifty_2020
