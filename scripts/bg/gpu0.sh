#!/usr/bin/env bash
# GPU 0: Experiment 1 (C3 for all pairs + eval), Experiment 2 eval, then C5/C6 controls.
source "$(dirname "$0")/common.sh"
export PROMPT_DATE=1 CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_pid ${WAIT_PIDS:-}
log "== C3 for all 12 pairs";   uv run python -m train.train_adapters --condition C3 --demos-root data/torch_dated --epochs 4 2>&1 | grep -v -i warn
log "== wait for parallel C0/C1 eval"; wait_file logs/.eval_c0c1_done
log "== eval C0 C1 C3";        GPU=0 ARMS="C0 C1 C3" bash scripts/eval_arms.sh
log "== wait for skill files"; wait_file logs/.skills_atomic_done
log "== eval C2/C4";           GPU=0 ARMS="C2@qwen7b_full C2@qwen32b_full C2@qwen32b_shots C2@qwen32b_habits C4@qwen32b_full" bash scripts/eval_arms.sh
log "== C5 controls";          uv run python -m train.train_adapters --condition C5 --demos-root data/torch_dated --epochs 4 2>&1 | grep -v -i warn
log "== C6 pooled";            uv run python -m train.train_adapters --condition C6 --demos-root data/torch_dated --epochs 4 2>&1 | grep -v -i warn
log "== eval C5 C6";           GPU=0 ARMS="C5 C6" bash scripts/eval_arms.sh
log "== GPU 0 pipeline finished"; touch logs/.gpu0_done
