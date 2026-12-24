#!/usr/bin/env bash
# Trains the Shakespeare model from nothing: fetches the plays, prepares them, trains, and writes a page
# showing how it went. About half an hour on a laptop.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CONFIG="configs/shakespeare.json"
TEXT="data/raw/shakespeare"

if [[ ! -f "$TEXT/plays.txt" ]]; then
  echo "Fetching the plays (1 MB, public domain)..."
  mkdir -p "$TEXT"
  curl --fail --silent --show-error --location \
    --output "$TEXT/plays.txt" \
    https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
fi

dotnet run -c Release --project src/FrontierForge -- prepare --config "$CONFIG" --input "$TEXT"
dotnet run -c Release --project src/FrontierForge -- train --config "$CONFIG"
dotnet run -c Release --project src/FrontierForge -- report --run checkpoints/shakespeare
dotnet run -c Release --project src/FrontierForge -- generate --model checkpoints/shakespeare --prompt "ROMEO:" --tokens 120
