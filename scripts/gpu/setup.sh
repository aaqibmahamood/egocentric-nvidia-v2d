#!/usr/bin/env bash
# One-time, idempotent setup of a GPU machine; steps and environment in the README.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PIPE="${REPO}/external/video_to_data"
PIN="$(make -s -C "${REPO}" pipeline-pin)"
MIN_FREE_GB=120
STEPS="${STEPS:-check,python,pipeline,images,weights,mano,grounding,flashchord}"
PYP="${REPO}/.venv-pipeline/bin/python"
# Slow or shared links time out at pip's 15 s default; wait longer and retry.
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-180}" PIP_RETRIES="${PIP_RETRIES:-20}"
has() { [[ ",${STEPS}," == *",$1,"* ]]; }
say() { printf '\n== %s\n' "$*"; }

if has check; then
  say "checks"
  nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader
  docker info --format '{{json .Runtimes}}' | grep -q nvidia || { echo "Docker has no nvidia runtime"; exit 1; }
  docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi -L
  for tool in git-lfs ffmpeg python3; do command -v "$tool" >/dev/null || { echo "missing $tool"; exit 1; }; done
  FREE_GB=$(df -BG --output=avail "${REPO}" | tail -1 | tr -dc 0-9)
  echo "free disk: ${FREE_GB} GB"; [ "${FREE_GB}" -ge "${MIN_FREE_GB}" ] || echo "WARNING: under ${MIN_FREE_GB} GB free"
fi

if has python; then
  say "python environments"
  make -C "${REPO}" setup PYTHON=python3
  [ -x "${PYP}" ] || python3 -m venv "${REPO}/.venv-pipeline"
  "${PYP}" -m pip install -q --upgrade pip
  "${PYP}" -m pip install -q -e "${REPO}"
fi

if has pipeline; then
  say "pipeline checkout at ${PIN}"
  [ "$(git -C "${PIPE}" rev-parse HEAD)" = "${PIN}" ] || { echo "pipeline is not at ${PIN}"; exit 1; }
  git -C "${PIPE}" lfs install --local
  git -C "${PIPE}" lfs pull --include "reconstruction/assets/airplane.mp4,robotic_grounding/source/robotic_grounding/robotic_grounding/assets/**,robotic_grounding/flash_chord/src/flash_chord/assets/**"
  (cd "${PIPE}/reconstruction" && PYTHON="${PYP}" bash scripts/install_ego_reconstruction_packages.sh)
  (cd "${PIPE}/reconstruction" && "${PYP}" -m pip install -q -e modules/v2d_task_library_loader/docker)
fi

if has images; then
  say "reconstruction images (HaMeR mode)"
  (cd "${PIPE}/reconstruction" && PYTHON="${PYP}" bash scripts/build_ego_reconstruction_packages.sh --mode hamer)
  # The pinned SAM 3D image ships open3d without libusb, which open3d loads at import; add it.
  printf 'FROM v2d_sam3d:latest\nUSER root\nRUN apt-get update && apt-get install -y --no-install-recommends libusb-1.0-0 && rm -rf /var/lib/apt/lists/*\n' \
    | docker build -q -t v2d_sam3d:latest -
  # Unpinned warp-lang now resolves to CUDA 13 wheels, which need driver 580; keep the CUDA 12 build.
  printf 'FROM v2d_foundation_pose:latest\nRUN pip install --no-cache-dir -q warp-lang==1.10.1\n' \
    | docker build -q -t v2d_foundation_pose:latest -
fi

if has weights; then
  say "weights"
  : "${HF_TOKEN:?set HF_TOKEN (SAM 3D licence accepted on Hugging Face)}"
  [ "${ACCEPT_NVIDIA_MODEL_EULA:-0}" = 1 ] || { echo "set ACCEPT_NVIDIA_MODEL_EULA=1 after reading the licence"; exit 1; }
  (cd "${PIPE}/reconstruction" && HF_TOKEN="${HF_TOKEN}" PYTHON="${PYP}" \
     bash scripts/download_ego_reconstruction_weights.sh --mode hamer_prompt --accept-nvidia-model-eula)
fi

if has mano; then
  say "MANO models"
  : "${MANO_DIR:?set MANO_DIR to the folder holding models/MANO_{LEFT,RIGHT}.pkl}"
  for side in LEFT RIGHT; do [ -f "${MANO_DIR}/models/MANO_${side}.pkl" ] || { echo "missing MANO_${side}.pkl"; exit 1; }; done
  # Copied, not linked: each weights folder is mounted alone, so a link out of it dangles. Readers:
  # hand (default), hamer/_DATA/data/mano (HaMeR), */models (manotorch), wilor (wilor_mini).
  W="${PIPE}/reconstruction/data/weights"
  for dest in hand/models hamer/_DATA/data/mano hamer/_DATA/data/models \
              wilor/pretrained_models wilor/pretrained_models/models; do
    mkdir -p "${W}/${dest}"
    for side in LEFT RIGHT; do
      rm -f "${W}/${dest}/MANO_${side}.pkl"
      install -m 644 "${MANO_DIR}/models/MANO_${side}.pkl" "${W}/${dest}/MANO_${side}.pkl"
    done
  done
fi

if has grounding; then
  say "loader and Robotic Grounding images"
  # The pipeline's setup_deps.sh needs sudo for git-lfs, which the check step already requires.
  (cd "${PIPE}/reconstruction" && "${PYP}" modules/v2d_task_library_loader/docker/build.py)
  (cd "${PIPE}/robotic_grounding" && bash workflow/run.sh build latest 0)
  # The image's Isaac Sim python ships numpy 1.26 with a pyarrow that needs numpy 2; pin both.
  printf 'FROM robotic-grounding:latest\nRUN /workspace/isaaclab/_isaac_sim/python.sh -m pip install -q "pyarrow==19.0.1" "pandas==2.2.3"\n' \
    | docker build -q -t robotic-grounding:latest -
fi

if has flashchord; then
  say "FlashCHORD image"
  (cd "${PIPE}/robotic_grounding/flash_chord" && bash docker/run.sh build latest)
fi

say "setup done"
