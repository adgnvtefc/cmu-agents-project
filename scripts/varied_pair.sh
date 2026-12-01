#!/usr/bin/env bash
# Does the per-user LoRA's lead over in-context demos survive demos that vary like a person's?
# Same pair, same backend, same test tasks; only the demo set changes:
#   oracle_fixed = scripted, one fixed procedure, re-recorded after the recorder fix (data/oracle_fixed)
#   varied       = scripts/make_varied_demos.py (data/varied)
#   bash scripts/varied_pair.sh alice calendar            # both sets
#   SETS=varied bash scripts/varied_pair.sh carol file_email
# Per set: train C3 on its 5 train demos, then C1 (those demos in the prompt) and C3 on the test split,
# offline (against that set's own test demos) and online (live agent, checker on the final state).
# Dated prompt throughout. Idempotent. Results: results/{offline,online}/<set>_dated/<arm>/.
set -u
cd "$(dirname "$0")/.."
export PROMPT_DATE=1
P=$1; S=$2; SETS=${SETS:-"oracle_fixed varied"}; BASE=${BASE:-http://127.0.0.1:8918}
PAIR=${P}_${S}
ADAPTER_FILE=$(uv run python -c "from train.train_adapters import ADAPTER_FILE; print(ADAPTER_FILE)")
TEST=$(uv run python -c "from apps.tasks import task_ids; print(' '.join(t for t in task_ids('test') if t.rsplit('_',1)[0]=='$S'))")
mkdir -p results/contexts
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }

for SET in $SETS; do
  DEMOS=data/$SET; TAG=${SET}_dated
  [ -e data/$TAG ] || ln -s $SET data/$TAG          # alias so adapters land in adapters/<set>_dated/
  [ -d $DEMOS/$P ] || { log "skip $SET (no $DEMOS/$P)"; continue; }
  A=adapters/$TAG/C3/$P/$S/seed0
  log "== $PAIR / $SET: train C3"
  uv run python -m train.train_adapters --condition C3 --demos-root data/$TAG --personas $P --skills $S --epochs 4 2>&1 | grep -v -i warn
  CTX=results/contexts/${SET}_${PAIR}_C1.md
  [ -s $CTX ] || uv run python -m agent.context $DEMOS $P $S > $CTX
  for ARM in C1 C3; do
    case $ARM in
      C1) OFF=(--context-from $DEMOS); ON=(--context-file $CTX) ;;
      C3) [ -f $A/$ADAPTER_FILE ] || { log "skip C3 $PAIR $SET (no adapter)"; continue; }
          OFF=(--adapter $A); ON=(--adapter $A) ;;
    esac
    O=results/offline/$TAG/$ARM/$PAIR.jsonl
    if [ ! -s $O ]; then
      mkdir -p "$(dirname $O)"
      if uv run python -m eval.offline --demos $DEMOS/$P --skill $S --split test "${OFF[@]}" --out $O.tmp > $O.log 2>&1; then
        mv $O.tmp $O; tail -1 $O.log
      else log "FAILED offline $ARM $PAIR $SET (see $O.log)"; fi
    fi
    D=results/online/$TAG/$ARM
    if [ ! -f $D/.done_$PAIR ]; then
      mkdir -p $D
      if uv run python -m agent.run --persona $P --tasks $TEST --base $BASE --max-steps 30 "${ON[@]}" --out $D > $D/$PAIR.log 2>&1; then
        touch $D/.done_$PAIR; grep -E "success=" $D/$PAIR.log
      else log "FAILED online $ARM $PAIR $SET (see $D/$PAIR.log)"; fi
    fi
    log "done $ARM $PAIR $SET"
  done
done
