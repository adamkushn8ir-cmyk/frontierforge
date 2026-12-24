#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CONFIG="configs/mac-demo.json"
MODEL="checkpoints/frontierforge-mac-demo"

echo "Step 1 of 3: Turning the sample stories into training data..."
dotnet run --project src/FrontierForge -- prepare --config "$CONFIG" --input data/raw

echo
echo "Step 2 of 3: Training the little demo model..."
dotnet run --project src/FrontierForge -- train --config "$CONFIG"

echo
echo "Step 3 of 3: Asking the new model to write..."
dotnet run --project src/FrontierForge -- generate --model "$MODEL" --prompt "Once upon a time" --tokens 80

echo
echo "Done. The model has only read a few short stories, so expect it to mix them up."
echo "To see how training went, run: dotnet run --project src/FrontierForge -- report --run $MODEL"
