#!/usr/bin/env bash
# Launch every pipeline in a detached tmux session that survives the chat/terminal closing.
#   bash scripts/bg/start.sh            # optional: GPU0_WAIT=<pids> GPU1_WAIT=<pids> RECORD_WAIT=<pids>
#   tmux attach -t rakshanda-exp        # watch (Ctrl-b d to detach); logs in logs/bg_*.log
source "$(dirname "$0")/common.sh"
S=rakshanda-exp
tmux has-session -t $S 2>/dev/null && { echo "session $S already exists"; exit 1; }
R=$(pwd)
tmux new-session -d -s $S -n srv8917 -c $R "bash scripts/bg/server_loop.sh 8917 2>&1 | tee -a logs/bg_srv8917.log"
tmux new-window -t $S -n srv8918 -c $R "bash scripts/bg/server_loop.sh 8918 2>&1 | tee -a logs/bg_srv8918.log"
tmux new-window -t $S -n srv8919 -c $R "bash scripts/bg/server_loop.sh 8919 2>&1 | tee -a logs/bg_srv8919.log"
tmux new-window -t $S -n record  -c $R "WAIT_PIDS='${RECORD_WAIT:-}' bash scripts/bg/record.sh 2>&1 | tee -a logs/bg_record.log; exec bash"
tmux new-window -t $S -n gpu0    -c $R "WAIT_PIDS='${GPU0_WAIT:-}' bash scripts/bg/gpu0.sh 2>&1 | tee -a logs/bg_gpu0.log; exec bash"
# eval_c0c1.sh (C0/C1 eval next to training on GPU 0) is disabled: it hit CUDA OOM next to the
# organize_files training (28.5 GB). gpu0.sh runs those evals itself after training.
touch logs/.eval_c0c1_done
tmux new-window -t $S -n gpu1    -c $R "WAIT_PIDS='${GPU1_WAIT:-}' bash scripts/bg/gpu1.sh 2>&1 | tee -a logs/bg_gpu1.log; exec bash"
tmux new-window -t $S -n watchdog -c $R "bash scripts/bg/watchdog.sh"
tmux ls | grep $S
