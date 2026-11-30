#!/usr/bin/env bash
# Runs on GPU 0 next to the C3 training (inference ~17 GB + training ~27 GB fit in 48 GB with
# expandable segments): C0 and C1 need no adapters, so they need not wait for training.
source "$(dirname "$0")/common.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_pid ${WAIT_PIDS:-}
sleep 180  # let the next training job allocate first
GPU=0 BASE=http://127.0.0.1:8919 ARMS="C0 C1" bash scripts/eval_arms.sh && touch logs/.eval_c0c1_done
log "C0/C1 eval finished"
