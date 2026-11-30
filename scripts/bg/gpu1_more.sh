#!/usr/bin/env bash
# GPU 1, after gpu1_post: Experiment 3 for the other personas (template-major, so each template gets
# all three users early). Each call trains that persona's N1 once and a C3long per template.
source "$(dirname "$0")/common.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
wait_file logs/.gpu1_post_done
for T in long_followup long_mixed long_finance; do for P in bob carol; do
  log "== Experiment 3: $P $T"
  GPU=1 BASE=http://127.0.0.1:8918 bash scripts/long_horizon.sh $P $T > logs/long_horizon_${P}_$T.log 2>&1
done; done
log "== gpu1_more finished"; touch logs/.gpu1_more_done
