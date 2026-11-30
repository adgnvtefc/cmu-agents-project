#!/usr/bin/env bash
# GPU 1: C3-short (N1) for Alice, Experiment 2 skill files, then Experiment 3 on long tasks.
source "$(dirname "$0")/common.sh"
export PROMPT_DATE=1 CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_pid ${WAIT_PIDS:-}
log "== N1 alice (C3-short)"; uv run python -m train.train_adapters --condition N1 --demos-root data/oracle --personas alice --epochs 4 2>&1 | grep -v -i warn
log "== writer models (7B now; 32B keeps downloading in the background while the 7B writes)"
uv run hf download Qwen/Qwen2.5-VL-7B-Instruct --local-dir models/Qwen2.5-VL-7B-Instruct > logs/dl_qwen7b.log 2>&1
uv run hf download Qwen/Qwen2.5-VL-32B-Instruct --local-dir models/Qwen2.5-VL-32B-Instruct > logs/dl_qwen32b.log 2>&1 &
log "== skill files (atomic)"; GPU=1 bash scripts/skill_writers.sh data/oracle && touch logs/.skills_atomic_done
log "== wait for long demos";  wait_file logs/.long_demos_done
log "== skill files (long)";   GPU=1 WRITERS=qwen32b VARIANTS=full bash scripts/skill_writers.sh data/oracle_long
for T in long_mixed long_finance long_followup; do
  log "== Experiment 3: alice $T"
  GPU=1 BASE=http://127.0.0.1:8918 bash scripts/long_horizon.sh alice $T > logs/long_horizon_alice_$T.log 2>&1
done
log "== GPU 1 pipeline finished"; touch logs/.gpu1_done
