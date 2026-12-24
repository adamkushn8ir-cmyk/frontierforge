#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CONFIG=${1:-configs/tiny-distributed.json}
WORLD=${2:-2}
PIDS=()

for ((RANK_ID=0; RANK_ID<WORLD; RANK_ID++)); do
  (
    export WORLD_SIZE="$WORLD"
    export RANK="$RANK_ID"
    export LOCAL_RANK="$RANK_ID"
    dotnet run --project src/FrontierForge -- train --config "$CONFIG" --device cpu
  ) &
  PIDS+=("$!")
done

STATUS=0
for PID in "${PIDS[@]}"; do
  wait "$PID" || STATUS=$?
done
exit "$STATUS"
