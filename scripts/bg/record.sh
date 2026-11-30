#!/usr/bin/env bash
# Finish re-recording the long demos (idempotent: existing demos are skipped).
source "$(dirname "$0")/common.sh"
wait_pid ${WAIT_PIDS:-}
if [ -n "${WAIT_PIDS:-}" ]; then  # hand port 8918 over to the tmux server loop
  fuser -k 8918/tcp 2>/dev/null; sleep 5
  until curl -s -o /dev/null http://127.0.0.1:8918/; do sleep 5; done
fi
log "re-record long demos (resume)"
bash scripts/rerecord_demos.sh logs/rerecord_long.json data/oracle_long http://127.0.0.1:8918
n=$(find data/oracle_long -name meta.json | wc -l)
log "long demos: $n/180"
[ "$n" -ge 180 ] && touch logs/.long_demos_done
