#!/usr/bin/env bash
# Evaluate, collect meshes, pack, preflight and dry-run a Track 3 submission; never uploads.
set -euo pipefail

SPLIT="${1:-eval}"
: "${COMMIT_URL:?set COMMIT_URL to the GitHub /commit/<sha> URL of the producing code}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KIT="${REPO}/external/v2d_submission_kit"
BIN="${REPO}/.venv/bin"
OUT="${REPO}/outputs/submission/${SPLIT}"

"${BIN}/v2d-check-upload" --split "${SPLIT}"
"${BIN}/v2d-evaluate-selected" --split "${SPLIT}"
"${BIN}/v2d-collect-meshes" --split "${SPLIT}" --out "${OUT}/meshes"
cd "${KIT}"
"${BIN}/python" tools/pack_submission.py --track track_3 --results "${OUT}/results" \
  --meshes "${OUT}/meshes" --code-commit "${COMMIT_URL}" -o "${OUT}/track3_submission.parquet"
"${BIN}/python" tools/preflight.py --track track_3 --results "${OUT}/results"
"${BIN}/python" submit/v2d_submit.py "${OUT}/track3_submission.parquet" --track track_3 \
  --dry-run 2>&1 | tee "${OUT}/dry_run.log"
echo "Packed ${OUT}/track3_submission.parquet; upload it with the kit's submit/v2d_submit.py."
