#!/usr/bin/env bash
# Experiment 2: write C2 skill files with local Qwen writers (no API needed), all 3 variants.
#   GPU=1 bash scripts/skill_writers.sh [demos_root=data/oracle]
# Output: skills/<root>_<writer>_<variant>/<persona>/<skill>.md, e.g. skills/oracle_qwen32b_habits/alice/calendar.md
# Long-task skill files: bash scripts/skill_writers.sh data/oracle_long
set -u
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-1}
ROOT=${1:-data/oracle}
for W in ${WRITERS:-qwen7b qwen32b}; do
  case $W in
    qwen7b)  M=models/Qwen2.5-VL-7B-Instruct;  Q=() ;;
    qwen32b) M=models/Qwen2.5-VL-32B-Instruct; Q=(--load-4bit) ;;
  esac
  while pgrep -f "hf download Qwen/$(basename $M)" >/dev/null; do sleep 60; done  # download still running
  [ -f $M/config.json ] || { echo "missing $M"; continue; }
  for V in ${VARIANTS:-full shots habits}; do
    echo "[$(date +%H:%M)] $W $V"
    uv run python -m agent.skillfile --demos-root $ROOT --writer local:$M ${Q[@]+"${Q[@]}"} --variant $V --tag ${W}_$V 2>&1 | grep -v -i warn
  done
done
