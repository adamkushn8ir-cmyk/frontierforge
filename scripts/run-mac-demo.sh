#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CONFIG="configs/mac-demo.json"
CHECKPOINT="checkpoints/frontierforge-mac-demo-step-0000000600.dat"

echo "Step 1 of 4: Turning the sample story into training data..."
dotnet run --project src/FrontierForge -- prepare --config "$CONFIG" --input data/raw

echo
echo "Step 2 of 4: Showing the model size..."
dotnet run --project src/FrontierForge -- estimate --config "$CONFIG"

echo
echo "Step 3 of 4: Training the little demo model..."
dotnet run --project src/FrontierForge -- train --config "$CONFIG"

echo
echo "Step 4 of 4: Asking the new model to write..."
dotnet run --project src/FrontierForge -- generate   --config "$CONFIG"   --checkpoint "$CHECKPOINT"   --prompt "Once upon a time"   --tokens 80

echo
echo "Done. The model has only read a few short stories, so expect it to mix them up."
