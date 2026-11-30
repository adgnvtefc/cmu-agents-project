#!/usr/bin/env bash
# Every 30 min: append a health line to logs/watchdog.log (servers, demos, adapters, GPUs, errors).
source "$(dirname "$0")/common.sh"
while true; do
  s1=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8917/); s2=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8918/)
  c3=$(ls adapters/torch_dated/C3/*/*/seed0/adapter_model.safetensors 2>/dev/null | wc -l)
  lg=$(find data/oracle_long -name meta.json | wc -l)
  gpu=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr '\n' ';')
  err=$(grep -l -E "Traceback|FAILED|loss=nan|diverged=True" logs/bg_*.log logs/long_horizon_*.log 2>/dev/null | tr '\n' ' ')
  echo "[$(date '+%m-%d %H:%M')] servers=$s1/$s2 C3=$c3/12 long_demos=$lg/180 gpu=$gpu disk=$(df -h /data2 | awk 'NR==2{print $5}') errors_in=[$err]" >> logs/watchdog.log
  for w in gpu0 gpu1 record; do echo "    $w: $(tail -1 logs/bg_$w.log 2>/dev/null | cut -c1-150)" >> logs/watchdog.log; done
  sleep 1800
done
