#!/usr/bin/env bash
# Shortened plan (deadline): C5 only for send_email + calendar, C6 with 1 epoch, then evaluate both.
# Replaces gpu0.sh from its C5 step: waits for the C5 adapter in progress, then stops gpu0.sh.
source "$(dirname "$0")/common.sh"
export PROMPT_DATE=1 CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ -n "${WAIT_FILE:-}" ]; then
  wait_file "$WAIT_FILE"
  tmux kill-window -t rakshanda-exp:gpu0 2>/dev/null; sleep 5
  for p in $(pgrep -f "train.lora_torch"); do grep -q "CUDA_VISIBLE_DEVICES=0" /proc/$p/environ 2>/dev/null && kill $p; done
  sleep 10
fi
log "== C5 (send_email, calendar)"; uv run python -m train.train_adapters --condition C5 --demos-root data/torch_dated --skills send_email calendar --epochs 4 2>&1 | grep -v -i warn
log "== C6 pooled (1 epoch)";      uv run python -m train.train_adapters --condition C6 --demos-root data/torch_dated --epochs 1 2>&1 | grep -v -i warn
log "== eval C5 C6";                GPU=0 ARMS="C5" bash scripts/eval_arms.sh "alice bob carol" "send_email calendar"
GPU=0 ARMS="C6" bash scripts/eval_arms.sh
log "== gpu0_cut finished"; touch logs/.gpu0_done
