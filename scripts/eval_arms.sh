#!/usr/bin/env bash
# Offline + online test-split evaluation of any arms on the atomic tasks (Experiments 1 and 2).
#   GPU=0 BASE=http://127.0.0.1:8917 ARMS="C0 C1 C3" bash scripts/eval_arms.sh [personas] [skills]
# Arms: C0 | C1 | C3 | C5 | C6 | C2@<tag> | C4@<tag>, where <tag> names a skill-file set
# skills/oracle_<tag>/ (e.g. C2@qwen32b_full; C4@tag = C3 adapter + that skill file).
# Idempotent: skips any (arm, pair) whose results already exist. Dated prompt throughout.
# Results: results/offline/torch_dated/<arm>/<persona>_<skill>.jsonl, results/online/torch_dated/<arm>/...
set -u
cd "$(dirname "$0")/.."
export PROMPT_DATE=1 CUDA_VISIBLE_DEVICES=${GPU:-0}
BASE=${BASE:-http://127.0.0.1:8917}; ARMS=${ARMS:-"C0 C1 C3"}
PERSONAS=${1:-"alice bob carol"}; SKILLS=${2:-"send_email file_email calendar organize_files"}
A=adapters/torch_dated; CTX=results/contexts; mkdir -p $CTX
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }

for P in $PERSONAS; do for S in $SKILLS; do
  PAIR=${P}_$S
  TEST=$(uv run python -c "from apps.tasks import task_ids; print(' '.join(t for t in task_ids('test') if t.rsplit('_',1)[0]=='$S'))")
  [ -s $CTX/oracle_${PAIR}_C1.md ] || uv run python -m agent.context data/oracle $P $S > $CTX/oracle_${PAIR}_C1.md
  for ARM in $ARMS; do
    BASEARM=${ARM%@*}; TAG=${ARM#*@}; [ "$TAG" = "$ARM" ] && TAG=""
    OFF=(); ON=()
    case $BASEARM in
      C0) ;;
      C1) OFF=(--context-from data/oracle); ON=(--context-file $CTX/oracle_${PAIR}_C1.md) ;;
      C3|C5) OFF=(--adapter $A/$BASEARM/$P/$S/seed0); ON=("${OFF[@]}") ;;
      C6) OFF=(--adapter $A/C6/ALL/ALL/seed0); ON=("${OFF[@]}") ;;
      C2|C4)
        MD=skills/oracle_$TAG/$P/$S.md
        [ -s $MD ] || { log "skip $ARM $PAIR (no $MD)"; continue; }
        { echo "## Skill notes for this user"; cat $MD; } > $CTX/oracle_${PAIR}_$TAG.md
        OFF=(--skills-dir skills/oracle_$TAG); ON=(--context-file $CTX/oracle_${PAIR}_$TAG.md)
        if [ $BASEARM = C4 ]; then OFF+=(--adapter $A/C3/$P/$S/seed0); ON+=(--adapter $A/C3/$P/$S/seed0); fi ;;
      *) log "unknown arm $ARM"; continue ;;
    esac
    for a in "${OFF[@]}"; do case $a in adapters/*) [ -f $a/adapter_model.safetensors ] || { log "skip $ARM $PAIR (no adapter $a)"; continue 2; } ;; esac; done
    O=results/offline/torch_dated/$ARM/$PAIR.jsonl
    if [ ! -s $O ]; then
      mkdir -p $(dirname $O)
      if uv run python -m eval.offline --demos data/oracle/$P --skill $S --split test ${OFF[@]+"${OFF[@]}"} --out $O.tmp > $O.log 2>&1; then
        mv $O.tmp $O; tail -1 $O.log
      else log "FAILED offline $ARM $PAIR (see $O.log)"; fi
    fi
    D=results/online/torch_dated/$ARM
    if [ ! -f $D/.done_$PAIR ]; then
      mkdir -p $D
      if uv run python -m agent.run --persona $P --tasks $TEST --base $BASE --max-steps 30 ${ON[@]+"${ON[@]}"} --out $D > $D/$PAIR.log 2>&1; then
        touch $D/.done_$PAIR; grep -E "success=" $D/$PAIR.log
      else log "FAILED online $ARM $PAIR (see $D/$PAIR.log)"; fi
    fi
    log "done $ARM $PAIR"
  done
done; done
