# Shared setup for the tmux background pipelines (scripts/bg/start.sh).
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH=/data2/bin:$PATH
unset VIRTUAL_ENV
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
# wait until a process (e.g. a job started before the pipeline existed) has exited
wait_pid() { for p in "$@"; do while [ -n "$p" ] && kill -0 "$p" 2>/dev/null; do sleep 30; done; done; }
wait_file() { while [ ! -e "$1" ]; do sleep 60; done; }
