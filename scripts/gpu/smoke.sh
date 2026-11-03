#!/usr/bin/env bash
# Smoke tests after setup: STEPS=recon (airplane sample) and fc (tissue-box FlashSAC).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PIPE="${REPO}/external/video_to_data"
FC="${PIPE}/robotic_grounding/flash_chord"
PYP="${REPO}/.venv-pipeline/bin/python"
STEPS="${STEPS:-recon,fc}"
OUT="${REPO}/outputs/smoke"
mkdir -p "${OUT}"
has() { [[ ",${STEPS}," == *",$1,"* ]]; }

if has recon; then
  echo "== airplane reconstruction (log: ${OUT}/recon.log)"
  (cd "${PIPE}/reconstruction" && "${PYP}" modules/v2d_pipelines/run_ego_reconstruction.py \
     --video assets/airplane.mp4 --object_prompt "A toy airplane" \
     --output_dir "${OUT}/airplane_hamer" --reference_frame 0 --undistort \
     --hand_tracking hamer --run_droid_slam --run_gravity_alignment --export_threejs_result \
     > "${OUT}/recon.log" 2>&1)
  ls -la "${OUT}/airplane_hamer/result_slam_gravity_aligned/"
fi

if has fc; then
  echo "== FlashCHORD tissue-box smoke (log: ${OUT}/fc.log)"
  CONTAINER=flash_chord-latest-gpu0
  if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER}"; then
    (cd "${FC}" && bash docker/run.sh start latest 0 < /dev/null > /dev/null 2>&1) || true
  fi
  docker ps --format '{{.Names}}' | grep -qx "${CONTAINER}" || { echo "container did not start"; exit 1; }
  docker exec "${CONTAINER}" nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  "${REPO}/.venv/bin/v2d-run-recipe-study" --name smoke_tissue_box \
    --set world_count=1024 --set total_environment_steps=4194304 \
    --set save_interval_environment_steps=1048576 > "${OUT}/fc.log" 2>&1
  tail -1 "${OUT}/fc.log"
fi
