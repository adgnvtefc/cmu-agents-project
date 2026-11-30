#!/usr/bin/env bash
# After gpu1.sh: write the long-task skill files (Qwen2.5-VL-32B) and re-run Experiment 3 so the
# arms that needed them (C2long, C4) run; finished arms are skipped via their .done markers.
source "$(dirname "$0")/common.sh"
export PROMPT_DATE=1 CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_file logs/.gpu1_done
log "== skill files (long)"; GPU=1 WRITERS=qwen32b VARIANTS=full bash scripts/skill_writers.sh data/oracle_long
ls skills/oracle_long_qwen32b_full/*/ 2>/dev/null | head
for T in long_mixed long_finance long_followup; do
  log "== Experiment 3 (missing arms): alice $T"
  GPU=1 BASE=http://127.0.0.1:8918 bash scripts/long_horizon.sh alice $T >> logs/long_horizon_alice_$T.log 2>&1
done
log "== gpu1_post finished"; touch logs/.gpu1_post_done
