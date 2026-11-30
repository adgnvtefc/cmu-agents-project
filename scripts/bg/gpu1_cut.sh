#!/usr/bin/env bash
# Shortened plan (deadline): Experiment 3 for Carol on long_followup only (Bob is done).
source "$(dirname "$0")/common.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log "== Experiment 3: carol long_followup"
GPU=1 BASE=http://127.0.0.1:8918 bash scripts/long_horizon.sh carol long_followup > logs/long_horizon_carol_long_followup.log 2>&1
log "== gpu1_cut finished"; touch logs/.gpu1_more_done
