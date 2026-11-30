#!/usr/bin/env bash
# Offload Carol's C6 evaluation to GPU 1 once it is free; gpu0_cut skips pairs already marked done.
source "$(dirname "$0")/common.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_file logs/.gpu1_more_done
wait_file adapters/torch_dated/C6/ALL/ALL/seed0/adapter_model.safetensors
GPU=1 BASE=http://127.0.0.1:8918 ARMS="C6" bash scripts/eval_arms.sh carol
log "== C6 carol eval on GPU 1 finished"
