#!/usr/bin/env bash
# Experiment 3: LoRA vs skill file on long-trajectory tasks (apps/long_tasks.py).
#   GPU=0 BASE=http://127.0.0.1:8918 bash scripts/long_horizon.sh alice long_mixed
# Arms (all with the dated prompt):
#   C0        base model
#   C1        the user's 5 long train demos as text in the prompt
#   C2long    skill file written (WRITER, default Qwen2.5-VL-32B) from the 5 long demos
#   C2short   the user's 4 atomic skill files (from atomic demos), concatenated
#   C3long    LoRA trained on the 5 long demos
#   C3short   per-user LoRA trained on the atomic demos of all 4 skills (N1): compositional transfer
#   C4        C3long + C2long
# Online eval on the 3 long test tasks (step cap 90); offline eval on the long test demos.
set -u
cd "$(dirname "$0")/.."
export PROMPT_DATE=1 CUDA_VISIBLE_DEVICES=${GPU:-0}
P=$1; T=$2; BASE=${BASE:-http://127.0.0.1:8918}; MAX=${MAX_STEPS:-90}
LONG=data/oracle_long; ATOM=data/oracle
A=adapters; SK=skills; PAIR=${P}_${T}
TEST=$(uv run python -c "from apps.long_tasks import long_task_ids; print(' '.join(long_task_ids('test', ['$T'])))")
CTX=results/contexts; mkdir -p $CTX
log() { echo "[$(date +%H:%M)] $*"; }

log "== contexts"
[ -s $CTX/long_${PAIR}_C1.md ] || uv run python -m agent.context $LONG $P $T > $CTX/long_${PAIR}_C1.md
# skill files come from scripts/skill_writers.sh (WRITER tag, default the Qwen2.5-VL-32B full variant)
W=${WRITER:-qwen32b_full}
[ -s $SK/oracle_long_$W/$P/$T.md ] && { echo "## Skill notes for this user"; cat $SK/oracle_long_$W/$P/$T.md; } > $CTX/long_${PAIR}_C2long.md
if ls $SK/oracle_$W/$P/*.md >/dev/null 2>&1; then
  { echo "## Skill notes for this user"; for f in $SK/oracle_$W/$P/*.md; do cat $f; echo; done; } > $CTX/long_${PAIR}_C2short.md
fi

log "== adapters"
uv run python -m train.train_adapters --condition C3 --demos-root $LONG --personas $P --skills $T --epochs 4 2>&1 | grep -v -i warn
uv run python -m train.train_adapters --condition N1 --demos-root $ATOM --personas $P --epochs 4 2>&1 | grep -v -i warn
C3L=$A/oracle_long/C3/$P/$T/seed0; C3S=$A/oracle/N1/$P/ALL/seed0

for C in C0 C1 C2long C2short C3long C3short C4; do
  ARGS=(); case $C in
    C1)      ARGS=(--context-file $CTX/long_${PAIR}_C1.md) ;;
    C2long)  ARGS=(--context-file $CTX/long_${PAIR}_C2long.md) ;;
    C2short) ARGS=(--context-file $CTX/long_${PAIR}_C2short.md) ;;
    C3long)  ARGS=(--adapter $C3L) ;;
    C3short) ARGS=(--adapter $C3S) ;;
    C4)      ARGS=(--adapter $C3L --context-file $CTX/long_${PAIR}_C2long.md) ;;
  esac
  for a in "${ARGS[@]}"; do case $a in --*) ;; *) [ -e "$a" ] || { log "skip $C (missing $a)"; continue 2; } ;; esac; done
  ON=results/online_long/oracle/$PAIR/$C
  if [ ! -f $ON/.done ]; then
    mkdir -p $ON
    uv run python -m agent.run --persona $P --tasks $TEST --base $BASE --max-steps $MAX ${ARGS[@]+"${ARGS[@]}"} --out $ON > $ON/run.log 2>&1 \
      && touch $ON/.done || log "FAILED $C (see $ON/run.log)"
    grep -E "success=" $ON/run.log
  fi
  log "done online $C"
done

log "== summary"
uv run python -m eval.summarize_online results/online_long/oracle/$PAIR
