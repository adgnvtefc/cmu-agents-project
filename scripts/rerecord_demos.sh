#!/usr/bin/env bash
# Re-record oracle demos listed in a JSON file {persona: [task ids]} (e.g. demos whose clicks were
# inconsistent, moved aside first), into OUT through the server at BASE.
#   bash scripts/rerecord_demos.sh list.json data/oracle_long http://127.0.0.1:8918
set -u
cd "$(dirname "$0")/.."
LIST=$1; OUT=$2; BASE=${3:-http://127.0.0.1:8917}; PAUSE=${PAUSE:-0.5}
for P in alice bob carol; do
  T=$(python3 -c "import json;print(' '.join(json.load(open('$LIST')).get('$P',[])))")
  [ -n "$T" ] && uv run python -m scripts.make_oracle_demos --out "$OUT" --personas $P --tasks $T --pause $PAUSE --base "$BASE" 2>/dev/null
done
uv run python -m scripts.check_demos "$OUT" | tail -1
