#!/usr/bin/env bash
# Keep a mock workspace server up on PORT (restarts it if it exits; waits while the port is taken).
source "$(dirname "$0")/common.sh"
PORT=$1
while true; do
  if curl -s -o /dev/null "http://127.0.0.1:$PORT/"; then sleep 30; continue; fi  # someone else serves it
  log "starting server on $PORT"
  uv run uvicorn apps.server:app --port $PORT >> logs/server$PORT.log 2>&1
  log "server $PORT exited ($?)"; sleep 5
done
