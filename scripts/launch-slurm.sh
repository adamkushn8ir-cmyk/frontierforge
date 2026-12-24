#!/usr/bin/env bash
set -euo pipefail
# This launcher uses the reference shared-filesystem reducer. Keep the default model small.
# Replace the reducer with NCCL before using a multi-billion-parameter configuration.
CONFIG=${1:-configs/tiny-distributed.json}
export WORLD_SIZE=${SLURM_NTASKS}
export RANK=${SLURM_PROCID}
export LOCAL_RANK=${SLURM_LOCALID}
dotnet run --project src/FrontierForge -- train --config "$CONFIG"
