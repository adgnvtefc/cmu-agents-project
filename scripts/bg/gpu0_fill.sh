#!/usr/bin/env bash
# After gpu0.sh: re-run every arm once more; eval_arms.sh skips finished (arm, pair) runs, so this
# only redoes runs that failed (e.g. OOM, or the agent crash on an unknown key name).
source "$(dirname "$0")/common.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_file logs/.gpu0_done
GPU=0 ARMS="C0 C1 C3 C2@qwen7b_full C2@qwen32b_full C2@qwen32b_shots C2@qwen32b_habits C4@qwen32b_full C5 C6" bash scripts/eval_arms.sh
log "== gpu0_fill finished"; touch logs/.gpu0_fill_done
