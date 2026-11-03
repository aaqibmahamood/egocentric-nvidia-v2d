#!/usr/bin/env bash
# Copy the repo, pinned inputs and data to a GPU machine, or pull its outputs back.
set -euo pipefail

MODE="${1:?push or pull}"
REMOTE="${2:?user@host:/path}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
EXCLUDES=(--exclude .venv --exclude .venv-pipeline --exclude __pycache__ --exclude .ruff_cache
          --exclude .pytest_cache --exclude outputs --exclude .kaggle --exclude '*token*'
          --exclude external/reference)
# Machine-local excludes, kept outside the repo.
[ -n "${SYNC_EXCLUDE_FILE:-}" ] && EXCLUDES+=(--exclude-from "${SYNC_EXCLUDE_FILE}")

case "${MODE}" in
  push)
    rsync -a --partial --info=progress2 "${EXCLUDES[@]}" "${REPO}/" "${REMOTE}/"
    ;;
  pull)
    SUB="${3:-}"
    mkdir -p "${REPO}/outputs/${SUB}"
    rsync -a --info=progress2 "${REMOTE}/outputs/${SUB}/" "${REPO}/outputs/${SUB}/"
    ;;
  *)
    echo "usage: $0 push|pull user@host:/path [outputs subdir]" >&2; exit 2 ;;
esac
