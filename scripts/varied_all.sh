#!/usr/bin/env bash
# Run scripts/varied_pair.sh over (user, skill) pairs, one demo set at a time, skills interleaved so
# partial results cover every skill. Idempotent: finished adapters and evaluations are skipped.
#   SETS=varied bash scripts/varied_all.sh                 # all 12 pairs
#   SETS=oracle_fixed bash scripts/varied_all.sh 0 4       # pairs 0..3 of the order below
set -u
cd "$(dirname "$0")/.."
PAIRS=("alice calendar" "bob send_email" "carol file_email" "alice organize_files"
       "bob calendar" "carol send_email" "alice file_email" "bob organize_files"
       "carol calendar" "alice send_email" "bob file_email" "carol organize_files")
FROM=${1:-0}; TO=${2:-${#PAIRS[@]}}
for ((i = FROM; i < TO; i++)); do
  bash scripts/varied_pair.sh ${PAIRS[$i]}
done
