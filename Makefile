.PHONY: help setup fetch lint format test clean pipeline-pin

PYTHON  ?= python3.12
VENV    ?= .venv
PY      ?= $(VENV)/bin/python
PIPELINE_REPO := https://github.com/nvidia-isaac/video_to_data
PIPELINE_PIN  := 8c778f905cb35f76f8e6cd6e2ea486da4fb9e0ef
# Multi-view SAM 3D, run inside the pipeline's SAM 3D image by v2d-build-mesh-candidates.
MV_SAM3D_REPO := https://github.com/devinli123/MV-SAM3D
MV_SAM3D_PIN  := abb04b5e8af5bc33b0265bdf19937e76bbb6bcdd
# The kit zip is downloaded from the challenge page into external/.
KIT_ZIP    ?= external/v2d_submission_kit.zip
KIT_SHA256 := 8d2bce64ecab6da4eee938fe2859bd60e767535af30068b386e2dc20a72cf43e
DATASET    := nvidia/video_to_data_challenge
DATASET_REVISION := 5f68335f3acc802033d1e80728c1633197521de8
KIT_ADAPTER := src/v2d_t3/scoring/kit.py

help:
	@echo "v2d-2026-track3"
	@echo "  setup   create $(VENV), install the package with dev tools, put the kit on the path"
	@echo "  fetch   clone the pinned pipeline and MV-SAM3D, verify and unpack the kit, get the data"
	@echo "  lint    black, isort, ruff and pylint"
	@echo "  format  apply black and isort"
	@echo "  test    unit and repository tests, CPU only"
	@echo "  clean   remove tool caches"

setup:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install -q -e ".[dev]"
	@if [ -d external/v2d_submission_kit ]; then \
	  $(PY) -m pip install -q -r external/v2d_submission_kit/requirements.txt && \
	  $(PY) -c "from v2d_t3.config import load_paths; from v2d_t3.scoring.kit import install_path; print(install_path(load_paths().kit_root))"; \
	else echo "kit not unpacked yet: run make fetch, then make setup again"; fi

fetch: external/video_to_data external/MV-SAM3D external/v2d_submission_kit data/v2d/track_3

external/video_to_data:
	git clone -q $(PIPELINE_REPO) $@
	git -C $@ checkout -q $(PIPELINE_PIN)
	git -C $@ lfs install --local

external/MV-SAM3D:
	git clone -q $(MV_SAM3D_REPO) $@
	git -C $@ checkout -q $(MV_SAM3D_PIN)

external/v2d_submission_kit: $(KIT_ZIP)
	echo "$(KIT_SHA256)  $(KIT_ZIP)" | sha256sum -c -
	unzip -q -o $(KIT_ZIP) -d external/

data/v2d/track_3:
	$(VENV)/bin/hf download $(DATASET) --repo-type dataset --revision $(DATASET_REVISION) \
		--include "track_3/*" --local-dir data/v2d

lint:
	$(PY) -m black --check src tests
	$(PY) -m isort --check-only src tests
	$(PY) -m ruff check src tests
	$(PY) -m pylint src tests --ignore=kit.py
	# The kit adapter is the one module allowed to call the kit's private scoring functions.
	$(PY) -m pylint $(KIT_ADAPTER) --disable=protected-access

format:
	$(PY) -m black src tests
	$(PY) -m isort src tests

test:
	$(PY) -m pytest -q

pipeline-pin:
	@echo $(PIPELINE_PIN)

clean:
	rm -rf .pytest_cache/ .ruff_cache/
