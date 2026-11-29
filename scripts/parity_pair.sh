#!/usr/bin/env bash
# Phase 0.5 parity check on CUDA: reproduce STATUS.md §7 (dated prompt, dev split) with the torch
# backend. Trains C3, then evaluates C0, C1, C3 offline + online on the dev tasks.
#   GPU=0 bash scripts/parity_pair.sh alice calendar
# Results: results/{offline_dev,online_dev}/torch_dated/... (never overwrite the MLX runs).
set -u
cd "$(dirname "$0")/.."
export PROMPT_DATE=1 CUDA_VISIBLE_DEVICES=${GPU:-0}
P=$1; S=$2; BASE=${BASE:-http://127.0.0.1:8917}
[ -e data/torch_dated ] || ln -s oracle data/torch_dated
ROOT=data/torch_dated; PAIR=${P}_${S}; A=adapters/torch_dated
DEV=$(uv run python -c "from apps.tasks import task_ids; print(' '.join(t for t in task_ids('dev') if t.startswith('$S')))")
CTX=results/contexts/oracle_${PAIR}_C1.md
mkdir -p results/contexts
[ -s $CTX ] || uv run python -m agent.context data/oracle $P $S > $CTX
log() { echo "[$(date +%H:%M)] $*"; }

log "== $PAIR: train C3 (torch, dated prompt)"
uv run python -m train.train_adapters --condition C3 --demos-root $ROOT --personas $P --skills $S --epochs 4 2>&1 | grep -v -i warn

for C in C0 C1 C3; do
  case $C in
    C0) ARGS=(); RARGS=() ;;
    C1) ARGS=(--context-from data/oracle); RARGS=(--context-file $CTX) ;;
    *)  [ -f $A/$C/$P/$S/seed0/adapter_model.safetensors ] || { log "skip $C (no adapter)"; continue; }
        ARGS=(--adapter $A/$C/$P/$S/seed0); RARGS=(--adapter $A/$C/$P/$S/seed0) ;;
  esac
  OFF=results/offline_dev/torch_dated/$C/$PAIR.jsonl
  [ -s $OFF ] || uv run python -m eval.offline --demos data/oracle/$P --skill $S --split dev ${ARGS[@]+"${ARGS[@]}"} --out $OFF 2>&1 | grep -v -i warn | tail -1
  ON=results/online_dev/torch_dated/$PAIR/$C
  [ -d $ON ] || uv run python -m agent.run --persona $P --tasks $DEV --base $BASE --max-steps 24 ${RARGS[@]+"${RARGS[@]}"} --out $ON 2>&1 | grep -v -i warn
  log "done $C"
done

log "== summary"
uv run python -m eval.summarize results/offline_dev/torch_dated --demos-root data/oracle
uv run python -m eval.summarize_online results/online_dev/torch_dated/$PAIR
