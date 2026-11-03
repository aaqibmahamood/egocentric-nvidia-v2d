#!/usr/bin/env bash
# Recipe study on the shipped tissue-box reference, one variant at a time; a failure moves on.
set -uo pipefail

BIN="${BIN:-.venv/bin}"
LOG=outputs/study/study.log
mkdir -p outputs/study

study() {
  echo "$(date '+%F %T') start $*" >> "${LOG}"
  if "${BIN}/v2d-run-recipe-study" "$@" >> "${LOG}" 2>&1; then
    echo "$(date '+%F %T') done $1 $2" >> "${LOG}"
  else
    echo "$(date '+%F %T') FAILED $1 $2" >> "${LOG}"
  fi
}

study --name fc_40m --set total_environment_steps=40265728
study --name fc_80m --set save_interval_environment_steps=8388608
study --name fc_250m --set total_environment_steps=250003456 \
  --set save_interval_environment_steps=16777216 --set train_timeout_s=43200
echo "$(date '+%F %T') queue finished" >> "${LOG}"
