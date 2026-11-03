#!/usr/bin/env bash
# Train each run of a runs file in turn in the FlashCHORD container; trained runs are skipped.
# Usage: bash scripts/gpu/train_queue.sh [runs file]; outputs/train/train_queue.stop stops it.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO}" || exit 1
RUNS_FILE="${1:-config/runs_eval.txt}"
BIN="${BIN:-.venv/bin}"
ASSETS="${V2D_ASSETS_DIR:-outputs/ground/assets}"
PROCESSED="${ASSETS}/human_motion_data/ego_recon/processed"
STUDY=external/video_to_data/robotic_grounding/flash_chord/runs/study
STOP=outputs/train/train_queue.stop
LOG=outputs/train/train_queue.log
MIN_FREE_GB="${MIN_FREE_GB:-8}"
mkdir -p outputs/train

log() { echo "$(date '+%F %T') $*" | tee -a "${LOG}"; }

grep -v -e '^#' -e '^[[:space:]]*$' "${RUNS_FILE}" | while read -r episode name; do
  [[ -e "${STOP}" ]] && { log "stop file ${STOP}"; break; }
  run="${STUDY}/${name}"
  [[ -e "${run}/selection.csv" ]] && { log "skip ${name}: trained"; continue; }
  free_gb=$(df --output=avail -BG . | tail -1 | tr -dc 0-9)
  (( free_gb < MIN_FREE_GB )) && { log "skip ${name}: ${free_gb} GB free"; continue; }
  id=$(printf 'episode_%06d' "${episode}")
  parquet="sequence_id=${id}/robot_name=sharpa_wave/${id}-0.parquet"
  log "start ${name} reference $(md5sum < "${PROCESSED}/${parquet}" | cut -c1-8)"
  mkdir -p "${run}"
  cp "${PROCESSED}"/ep"$(printf %06d "${episode}")"_*_rigid.urdf "${run}/"
  "${BIN}/v2d-run-recipe-study" --name "${name}" \
    --reference "/v2d/assets/human_motion_data/ego_recon/processed/${parquet}" < /dev/null
  log "study exit $? ${name}"
  cp "${PROCESSED}/${parquet}" "${run}/reference.parquet"
  # Trainer states are only needed to resume; the last one is kept.
  find "${run}" -maxdepth 1 -name 'state_*.safetensors' | sort -V | head -n -1 | xargs -r rm -f
  log "done ${name}"
done
